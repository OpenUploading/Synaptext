//! Method cards of the dev layer (docs/design/dev-layer.md 3.3): `pipeline/zoo/<method>/method.toml`, one per method the
//! bench has run and measured that a researcher can build on. `synaptext check` validates every card in the same pass as
//! `experiments.toml`: the experiments that measured it, its upstream pins, env lock and setup, its knobs and protected
//! keys, its controls, and the protocols it allows (`protocol.rs`).
//!
//! A card with `status = "planned"` (written by `synaptext method new`) describes a method the bench has not measured yet:
//! `synaptext check` reports its gaps as warnings, `synaptext method check` lists them with what `synaptext measure` still needs, and the
//! dev layer does not build on it.
//!
//! A card with `status = "example"` is one of the bench's own small baselines, not a published method
//! (`pipeline/zoo/linear_eeg_example`, `synaptext/examples/`): its code is the bench's (no upstream), it runs in the core env on
//! local protocols only, it may fit on CPU (`gpus_per_seed = 0`, a light linear fit; no other card may), it is never
//! measured and never enters results/, and `synaptext measure` refuses it.

use crate::config::Config;
use crate::protocol::{self, Protocol};
use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub const DIR: &str = "pipeline/zoo";
pub const CARD: &str = "method.toml";
/// The adapter API versions this `synaptext` understands.
pub const ADAPTER_API: [u32; 1] = [1];
/// The prefix of a knob or protected key that names a key of the method's YAML config (`yaml:optimizer.config.lr`),
/// for upstream code configured by a file rather than by flags (LibriBrain's hpo.py, M4).
pub const YAML_KEY: &str = "yaml:";

fn first_version() -> u32 {
    1
}

/// A native flag (`--lr`, `-b`) or a YAML key path (`yaml:<key>.<key>...`, each key lower-case letters, digits and `_`).
pub fn native_key(k: &str) -> bool {
    match k.strip_prefix(YAML_KEY) {
        Some(path) => {
            !path.is_empty()
                && path.split('.').all(|s| {
                    !s.is_empty() && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
                })
        }
        None => k.starts_with('-'),
    }
}

/// Whether writing one of two native keys changes the other: the same flag, or YAML key paths of which one holds the
/// other (`yaml:data` and `yaml:data.datasets`).
fn same_setting(a: &str, b: &str) -> bool {
    let holds = |outer: &str, inner: &str| {
        outer.starts_with(YAML_KEY) && inner.strip_prefix(outer).is_some_and(|rest| rest.starts_with('.'))
    };
    a == b || holds(a, b) || holds(b, a)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub id: String,
    pub family: String,
    pub title: String,
    pub paper: String,
    pub adapter_api: u32,
    /// The card's version (docs/stability.md): what its anchors measure (upstream, knobs, controls, seeds, env lock)
    /// is fixed per version in pipeline/frozen.toml, so a change to any of them is a new version. 1 when absent.
    #[serde(default = "first_version")]
    pub version: u32,
    /// `measured` (the default), `planned` (not run yet; written by `synaptext method new`) or `example` (the bench's
    /// own example baseline, never measured).
    #[serde(default)]
    pub status: CardStatus,
    /// Experiments whose results/ records are our measured runs of this method.
    #[serde(default)]
    pub measured_in: Vec<String>,
    /// Bench runs of this method on other protocols (controls).
    #[serde(default)]
    pub control_runs: Vec<String>,
    /// The seeds of the measured runs, which a starter config pairs anchor and variant by; empty: E2.5's
    /// (dev::project::DEFAULT_SEEDS). LibriBrain's hpo.py takes seeds 0-9 only (E4.1 ran 0, 1, 2).
    #[serde(default)]
    pub seeds: Vec<i64>,
    /// Source trees by name (e.g. `wang`); none for an example card, whose code is the bench's.
    #[serde(default)]
    pub upstream: BTreeMap<String, Upstream>,
    pub env: Env,
    #[serde(default)]
    pub driver: Option<Driver>,
    /// bench knob name -> [native flag, the value of our measured run].
    #[serde(default)]
    pub knobs: BTreeMap<String, toml::Value>,
    #[serde(default)]
    pub hooks: Hooks,
    #[serde(default)]
    pub protected: Protected,
    /// Control name -> its versioned definition, e.g. `zero = "zero@1"`.
    pub controls: BTreeMap<String, String>,
    pub protocols: Protocols,
    pub resources: Resources,
    /// What local datasets the method runs on, and the view builder that writes its native view of one
    /// (docs/design/extensibility.md §4.2). Without it, the card runs on the protocols it allows only.
    #[serde(default)]
    pub data: Option<Data>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    /// The datasets it accepts, by modality and task (`synaptext data add --modality --task`).
    pub accepts: Vec<Accept>,
    /// `module:function` of the view builder, run in the method env (e.g.
    /// `families.listening_meg.dev.views:libribrain_h5`).
    pub view_builder: String,
    pub view_builder_version: u32,
    /// What the built view must offer the model (channels, sampling rate, preprocessing): free-form, read by the driver.
    #[serde(default)]
    pub needs: BTreeMap<String, toml::Value>,
    /// `module:function` that writes the protocol's split manifest from the built view, when the method cuts its own
    /// samples from whole runs (LibriBrain's windows).
    #[serde(default)]
    pub manifest_builder: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Accept {
    pub modality: String,
    pub task: String,
}

/// `module.path:function`, as the card names Python code.
fn python_ref(s: &str) -> bool {
    let ident = |x: &str| {
        !x.is_empty()
            && !x.starts_with(|c: char| c.is_ascii_digit())
            && x.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    s.split_once(':').is_some_and(|(m, f)| m.split('.').all(ident) && ident(f))
}

impl Data {
    fn problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        if self.accepts.is_empty() {
            p.push("data.accepts is empty: name the modality and task of the datasets it runs on".into());
        }
        for a in &self.accepts {
            if !crate::data::MODALITIES.contains(&a.modality.as_str()) {
                p.push(format!(
                    "data.accepts: modality {:?} is not one of {}",
                    a.modality,
                    crate::data::MODALITIES.join(", ")
                ));
            }
            if !crate::data::TASKS.contains(&a.task.as_str()) {
                p.push(format!("data.accepts: task {:?} is not one of {}", a.task, crate::data::TASKS.join(", ")));
            }
        }
        for (k, v) in [("view_builder", Some(&self.view_builder)), ("manifest_builder", self.manifest_builder.as_ref())]
        {
            if let Some(v) = v {
                if !python_ref(v) {
                    p.push(format!("data.{k} {v:?} is not <module>:<function>"));
                }
            }
        }
        if self.view_builder_version == 0 {
            p.push("data.view_builder_version must be at least 1".into());
        }
        p
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CardStatus {
    /// The bench has run and measured the method (`measured_in` names the experiments).
    #[default]
    Measured,
    /// Scaffolded, not run yet: problems are warnings until it is measured.
    Planned,
    /// The bench's own example baseline (not a published method): never measured, never in results/.
    Example,
}

/// The ids of the example cards under pipeline/zoo/ (`status = "example"`); cards that do not load are left out.
pub fn example_ids(repo: &Path) -> Vec<String> {
    let mut ids: Vec<String> = std::fs::read_dir(repo.join(DIR))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| Card::load(&e.path().join(CARD)).ok())
        .filter(|c| c.status == CardStatus::Example)
        .map(|c| c.id)
        .collect();
    ids.sort();
    ids
}

/// The family of every example card.
pub const EXAMPLE_FAMILY: &str = "example";
/// The env an example card runs in, and the file that pins it.
pub const EXAMPLE_ENV: (&str, &str) = ("core", "pyproject.toml");

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upstream {
    /// `<owner>/<repo>` as pinned in families/<family>/upstream.lock (the pin is read there, never retyped).
    pub lock_key: String,
    /// The patch series of our measured run, applied in order to the pinned commit.
    #[serde(default)]
    pub series: Vec<String>,
    /// The git tree of the pinned commit with the series applied.
    pub upstream_tree: String,
    /// The upstream licence; "none" when the repository states none (an export then ships diffs only).
    pub licence: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Env {
    pub name: String,
    pub lock: String,
    /// [setup script, experiment]: the call that builds the env.
    pub setup: Vec<String>,
    pub python: String,
    pub torch: String,
    #[serde(default)]
    pub cuda_archs: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Driver {
    pub module: String,
    pub shim: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hooks {
    #[serde(default)]
    pub replace: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
    #[serde(default)]
    pub key_audit_allow_missing: Vec<String>,
    /// Test batches carry the reference text, so a blind pass is required (read by the blind-pass guard, M2).
    #[serde(default)]
    #[allow(dead_code)]
    pub reference_at_test: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protected {
    /// Native flags set by the protocol or the harness; a config cannot set them.
    #[serde(default)]
    pub keys: Vec<String>,
    /// The upstream parser's other spellings of a flag, each with the spelling this card uses (`"--cuda" = "-cuda"`),
    /// so that a knob cannot set a protected flag, or another knob's, under a second name.
    #[serde(default)]
    pub aliases: BTreeMap<String, String>,
    /// Upstream files that hold the split, targets and decoding; an edit must be declared.
    #[serde(default)]
    pub paths: Vec<String>,
    /// generate() kwargs of our measured run, checked at run time.
    #[serde(default)]
    pub generate: BTreeMap<String, toml::Value>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocols {
    pub allowed: Vec<String>,
    pub default: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Resources {
    pub gpus_per_seed: u32,
    pub gpu_mem_mib: u64,
}

/// What `synaptext check` found: the number of cards and protocols it read, and every problem (a planned card's are
/// warnings).
pub struct Checked {
    pub cards: usize,
    pub protocols: usize,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl Card {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Every problem with this card; `dir` is its directory name under pipeline/zoo/.
    pub fn problems(
        &self,
        repo: &Path,
        cfg: &Config,
        protocols: &BTreeMap<String, Protocol>,
        dir: &str,
    ) -> Vec<String> {
        let mut p = Vec::new();
        if self.id != dir {
            p.push(format!("id {:?} is not the directory name ({dir})", self.id));
        }
        if let Some(d) = &self.data {
            p.extend(d.problems());
        }
        if !protocol::name(&self.id) {
            p.push(format!("id {:?} is not a lower-case name", self.id));
        }
        if self.title.trim().is_empty() || self.paper.trim().is_empty() {
            p.push("title and paper must be set".into());
        }
        if !ADAPTER_API.contains(&self.adapter_api) {
            p.push(format!("adapter_api {} is not one this bench understands ({ADAPTER_API:?})", self.adapter_api));
        }
        if self.version == 0 {
            p.push("version 0: a card's version starts at 1 (docs/stability.md)".into());
        }
        if self.status == CardStatus::Example {
            p.extend(self.example_problems(repo, cfg));
        } else if !cfg.experiments.iter().any(|e| e.family == self.family) {
            p.push(format!("family {:?} has no experiment in pipeline/experiments.toml", self.family));
        }
        for id in self.measured_in.iter().chain(&self.control_runs) {
            match cfg.experiments.iter().find(|e| &e.id == id) {
                None => p.push(format!("experiment {id:?} is not in pipeline/experiments.toml")),
                Some(e) if e.family != self.family => {
                    p.push(format!("experiment {id} is in family {}, not {}", e.family, self.family))
                }
                Some(_) => {}
            }
        }
        if self.measured_in.is_empty() && self.status != CardStatus::Example {
            p.push("measured_in is empty: a card describes a method the bench has run and measured".into());
        }
        let distinct: BTreeSet<i64> = self.seeds.iter().copied().collect();
        if distinct.len() != self.seeds.len() || self.seeds.iter().any(|s| *s < 0) {
            p.push(format!("seeds {:?} must be distinct and non-negative", self.seeds));
        }
        if self.status != CardStatus::Example {
            p.extend(self.upstream_problems(repo));
            p.extend(self.env_problems(repo, cfg));
        }
        if let Some(d) = &self.driver {
            let module = repo.join(d.module.replace('.', "/")).with_extension("py");
            if !module.is_file() {
                p.push(format!("driver.module {} has no file {}", d.module, rel(repo, &module)));
            }
            if !repo.join(&d.shim).is_file() {
                p.push(format!("driver.shim {} not found", d.shim));
            }
        }
        p.extend(self.knob_problems());
        for (field, list) in [("replace", &self.hooks.replace), ("deny", &self.hooks.deny)] {
            for h in list {
                let ok = h.rsplit_once('.').is_some_and(|(m, s)| !m.is_empty() && !s.is_empty());
                if !ok {
                    p.push(format!("hooks.{field} {h:?} is not <module>.<symbol>"));
                }
            }
        }
        for k in self.hooks.key_audit_allow_missing.iter().filter(|k| k.trim().is_empty()) {
            p.push(format!("hooks.key_audit_allow_missing has an empty pattern {k:?}"));
        }
        for (k, v) in &self.protected.generate {
            if v.is_array() || v.is_table() {
                p.push(format!("protected.generate.{k} must be a scalar"));
            }
        }
        for path in &self.protected.paths {
            if path.is_empty() || path.starts_with('/') || path.split('/').any(|c| c == "..") {
                p.push(format!("protected.paths {path:?} must be a path inside the upstream tree"));
            }
        }
        for (name, def) in &self.controls {
            if !protocol::name(name) {
                p.push(format!("control {name:?} is not a lower-case name"));
            }
            if !protocol::versioned(def) {
                p.push(format!("controls.{name} {def:?} is not <definition>@<version>"));
            }
        }
        if self.status != CardStatus::Example {
            p.extend(self.protocol_problems(cfg, protocols));
        }
        if self.resources.gpus_per_seed == 0 && self.status != CardStatus::Example {
            p.push("resources.gpus_per_seed must be at least 1 (0, a fit on CPU, is for example cards only)".into());
        }
        if self.resources.gpu_mem_mib == 0 && self.resources.gpus_per_seed > 0 {
            p.push("resources.gpu_mem_mib must be positive".into());
        }
        p
    }

    /// The rules of an example card (`status = "example"`): the bench's own code in the core env, on local protocols
    /// only, never measured.
    fn example_problems(&self, repo: &Path, cfg: &Config) -> Vec<String> {
        let mut p = Vec::new();
        let listed: Vec<&str> =
            cfg.experiments.iter().filter(|e| e.methods.contains(&self.id)).map(|e| e.id.as_str()).collect();
        if !listed.is_empty() {
            p.push(format!(
                "experiment(s) {} list example card {} in `methods`: an example is never measured",
                listed.join(", "),
                self.id
            ));
        }
        if self.family != EXAMPLE_FAMILY {
            p.push(format!("an example card's family is {EXAMPLE_FAMILY:?}, not {:?}", self.family));
        }
        if !self.measured_in.is_empty() || !self.control_runs.is_empty() {
            p.push("an example card is never measured: measured_in and control_runs must be empty".into());
        }
        if !self.upstream.is_empty() {
            p.push("an example card's code is the bench's own (its [driver]): it has no [upstream]".into());
        }
        let e = &self.env;
        if (e.name.as_str(), e.lock.as_str()) != EXAMPLE_ENV || !e.setup.is_empty() || !e.cuda_archs.is_empty() {
            p.push(format!(
                "an example card runs in the core env: env.name {:?}, env.lock {:?}, env.setup [] and no cuda_archs",
                EXAMPLE_ENV.0, EXAMPLE_ENV.1
            ));
        }
        if !repo.join(&e.lock).is_file() {
            p.push(format!("env.lock {} not found", e.lock));
        }
        if self.driver.is_none() {
            p.push("an example card needs a [driver]: the dev layer runs it".into());
        }
        if self.data.is_none() {
            p.push("an example card runs on local protocols: it needs a [data] section".into());
        }
        if !self.protocols.allowed.is_empty() || !self.protocols.default.is_empty() {
            p.push("an example card runs on local protocols only: protocols.allowed = [] and default = \"\"".into());
        }
        if self.resources.gpus_per_seed > 1 {
            p.push("resources.gpus_per_seed: 0 (a fit on CPU) or 1".into());
        }
        p
    }

    fn upstream_problems(&self, repo: &Path) -> Vec<String> {
        let mut p = Vec::new();
        if self.upstream.is_empty() {
            p.push("no [upstream.<name>] source tree".into());
        }
        let lock = repo.join("families").join(&self.family).join("upstream.lock");
        let pins: BTreeSet<String> = std::fs::read_to_string(&lock)
            .unwrap_or_default()
            .lines()
            .filter_map(|l| l.split_whitespace().next())
            .filter(|w| !w.starts_with('#'))
            .filter_map(|w| w.split_once('@').map(|(k, _)| k.to_string()))
            .collect();
        for (name, u) in &self.upstream {
            if !pins.contains(&u.lock_key) {
                p.push(format!(
                    "upstream.{name}.lock_key {:?} is not pinned in families/{}/upstream.lock",
                    u.lock_key, self.family
                ));
            }
            for s in u.series.iter().filter(|s| !repo.join(s).is_file()) {
                p.push(format!("upstream.{name}.series: {s} not found"));
            }
            if !(u.upstream_tree.len() == 40 && u.upstream_tree.chars().all(|c| c.is_ascii_hexdigit())) {
                p.push(format!("upstream.{name}.upstream_tree {:?} is not a git tree id", u.upstream_tree));
            }
            if u.licence.trim().is_empty() {
                p.push(format!("upstream.{name}.licence is empty (\"none\" when the repository states none)"));
            }
        }
        p
    }

    fn env_problems(&self, repo: &Path, cfg: &Config) -> Vec<String> {
        let mut p = Vec::new();
        let e = &self.env;
        if !repo.join(&e.lock).is_file() {
            p.push(format!("env.lock {} not found", e.lock));
        } else if Path::new(&e.lock).file_stem().is_none_or(|s| s.to_string_lossy() != e.name) {
            p.push(format!("env.lock {} is not the lock of env {} ({}.txt)", e.lock, e.name, e.name));
        }
        match e.setup.as_slice() {
            [script, exp] => {
                if !repo.join(script).is_file() {
                    p.push(format!("env.setup script {script} not found"));
                }
                if !cfg.experiments.iter().any(|x| &x.id == exp && x.family == self.family) {
                    p.push(format!("env.setup experiment {exp:?} is not an experiment of family {}", self.family));
                }
            }
            _ => p.push("env.setup must be [setup script, experiment]".into()),
        }
        if e.python.is_empty() || e.torch.is_empty() {
            p.push("env.python and env.torch must be set".into());
        }
        for a in e.cuda_archs.iter().filter(|a| !(a.starts_with("sm_") && a[3..].chars().all(|c| c.is_ascii_digit()))) {
            p.push(format!("env.cuda_archs {a:?} is not sm_<digits>"));
        }
        p
    }

    /// The card's own spelling of a native flag; a YAML key path has one spelling.
    fn spelling<'a>(&'a self, flag: &'a str) -> &'a str {
        self.protected.aliases.get(flag).map_or(flag, String::as_str)
    }

    fn knob_problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        for (from, to) in &self.protected.aliases {
            if !(from.starts_with('-') && to.starts_with('-') && from != to) {
                p.push(format!("protected.aliases {from:?} = {to:?} must name two spellings of one flag"));
            } else if self.protected.aliases.contains_key(to) {
                p.push(format!(
                    "protected.aliases {from:?} = {to:?}: {to} is itself an alias; name the card's spelling"
                ));
            }
        }
        let mut flags: Vec<(&str, &String)> = Vec::new();
        for (name, v) in &self.knobs {
            if !protocol::name(name) {
                p.push(format!("knob {name:?} is not a lower-case name"));
            }
            let pair = v.as_array().filter(|a| a.len() == 2);
            let flag = pair.and_then(|a| a[0].as_str()).filter(|f| native_key(f));
            let value_ok = pair.is_some_and(|a| !(a[1].is_array() || a[1].is_table()));
            match flag {
                Some(f) if value_ok => {
                    let own = self.spelling(f);
                    if let Some((_, other)) = flags.iter().find(|(g, _)| same_setting(g, own)) {
                        p.push(format!("knobs {other} and {name} set the same flag {f}"));
                    }
                    flags.push((own, name));
                    if let Some(k) = self.protected.keys.iter().find(|k| same_setting(self.spelling(k), own)) {
                        let also = if k == f { String::new() } else { format!(" (protected as {k})") };
                        p.push(format!("knob {name} sets {f}, a protected key{also}"));
                    }
                }
                _ => p.push(format!(
                    "knob {name} must be [\"--flag\", value] or [\"yaml:<key path>\", value] with a scalar value"
                )),
            }
        }
        p
    }

    fn protocol_problems(&self, cfg: &Config, protocols: &BTreeMap<String, Protocol>) -> Vec<String> {
        let mut p = Vec::new();
        let pr = &self.protocols;
        if pr.allowed.is_empty() {
            p.push("protocols.allowed is empty".into());
        }
        if !pr.allowed.contains(&pr.default) {
            p.push(format!("protocols.default {:?} is not in protocols.allowed", pr.default));
        }
        let datasets: BTreeSet<&String> = cfg
            .experiments
            .iter()
            .filter(|e| self.measured_in.contains(&e.id) || self.control_runs.contains(&e.id))
            .flat_map(|e| &e.datasets)
            .collect();
        for id in &pr.allowed {
            let Some(proto) = protocols.get(id) else {
                p.push(format!("protocol {id} is not in {}/", protocol::DIR));
                continue;
            };
            for c in proto.controls.required.iter().filter(|c| !self.controls.contains_key(*c)) {
                p.push(format!("protocol {id} requires control {c:?}, which [controls] does not define"));
            }
            for d in proto.datasets.iter().filter(|d| !datasets.contains(d)) {
                p.push(format!("protocol {id} uses dataset {d}, which no experiment of this card uses"));
            }
            if let Some(drift) = &proto.drift {
                if !drift.cells.contains_key(&self.id) {
                    p.push(format!("protocol {id}: drift.cells has no entry for {}", self.id));
                }
            }
        }
        p
    }
}

/// Validates every protocol and every card. A repository without pipeline/zoo/ and pipeline/protocols/ has nothing
/// to check.
pub fn check_all(repo: &Path, cfg: &Config) -> Checked {
    let (protocols, mut errors) = protocol::check_all(repo, cfg);
    let mut warnings = Vec::new();
    let mut cards = 0;
    let mut dirs: Vec<_> = std::fs::read_dir(repo.join(DIR))
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    dirs.sort();
    for d in &dirs {
        let name = d.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let path = d.join(CARD);
        let at = rel(repo, &path);
        if !path.is_file() {
            errors.push(format!("{}: no {CARD}", rel(repo, d)));
            continue;
        }
        cards += 1;
        match Card::load(&path) {
            Err(e) => errors.push(format!("{at}: {e:#}")),
            Ok(c) => {
                let found = c.problems(repo, cfg, &protocols, &name).into_iter();
                match c.status {
                    CardStatus::Measured => errors.extend(found.map(|m| format!("{at}: {m}"))),
                    CardStatus::Planned => warnings.extend(found.map(|m| format!("{at} (planned): {m}"))),
                    CardStatus::Example => errors.extend(found.map(|m| format!("{at} (example): {m}"))),
                }
            }
        }
    }
    Checked { cards, protocols: protocols.len(), errors, warnings }
}

fn rel(repo: &Path, p: &Path) -> String {
    p.strip_prefix(repo).unwrap_or(p).display().to_string()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::protocol::tests::{fixture_with_protocol, PROTOCOL};
    use crate::report::testutil::Fixture;

    pub const CARD_TOML: &str = r#"
id = "wang_bart"
family = "fam"
title = "EEG-To-Text: BrainTranslator on BART-large"
paper = "arXiv:2112.02690"
adapter_api = 1
measured_in = ["E2.2"]
control_runs = ["E2.5"]

[upstream.wang]
lock_key = "MikeWangWZHL/EEG-To-Text"
series = []
upstream_tree = "44a922ee5919f589cb3684fef8e81765872bc134"
licence = "none"

[env]
name = "fam_wang"
lock = "families/fam/lock/fam_wang.txt"
setup = ["families/fam/setup.sh", "E2.2"]
python = "3.8.20"
torch = "1.9.0+cu111"
cuda_archs = ["sm_80", "sm_86"]

[knobs]
lr2 = ["-lr2", 5e-7]
batch = ["-b", 32]

[hooks]
replace = ["model_decoding.BrainTranslator"]
reference_at_test = true

[protected]
keys = ["--task_name", "-s", "-cuda"]
paths = ["data.py", "eval_decoding.py"]
generate = { num_beams = 5, repetition_penalty = 5.0, max_length = 100 }

[controls]
noise = "wang_rand_like@1"
zero = "zero@1"
shuffled = "derange_within_participant@1"

[protocols]
allowed = ["zuco1-srnrtsr-disjoint@1"]
default = "zuco1-srnrtsr-disjoint@1"

[resources]
gpus_per_seed = 1
gpu_mem_mib = 15360
"#;

    const UPSTREAM: &str = r#"[upstream.wang]
lock_key = "MikeWangWZHL/EEG-To-Text"
series = []
upstream_tree = "44a922ee5919f589cb3684fef8e81765872bc134"
licence = "none"
"#;

    /// The protocol fixture plus a card and the files it names.
    pub fn setup(card: &str) -> Fixture {
        let f = fixture_with_protocol(PROTOCOL);
        let repo = &f.paths.repo;
        for (path, body) in [
            (
                "families/fam/upstream.lock",
                "# pins\nMikeWangWZHL/EEG-To-Text@a07cf91452a4ee67eb413c38ff7bab56c6987545  dir\n",
            ),
            ("families/fam/lock/fam_wang.txt", "torch==1.9.0+cu111\n"),
            ("families/fam/setup.sh", "exit 0\n"),
        ] {
            std::fs::create_dir_all(repo.join(path).parent().unwrap()).unwrap();
            std::fs::write(repo.join(path), body).unwrap();
        }
        std::fs::create_dir_all(repo.join("pipeline/zoo/wang_bart")).unwrap();
        std::fs::write(repo.join("pipeline/zoo/wang_bart/method.toml"), card).unwrap();
        f
    }

    #[test]
    fn a_valid_card_passes() {
        let f = setup(CARD_TOML);
        let c = check_all(&f.paths.repo, &f.cfg);
        assert!(c.errors.is_empty(), "{:?}", c.errors);
        assert_eq!((c.cards, c.protocols), (1, 1));
    }

    const DATA: &str = "\n[data]\naccepts = [{ modality = \"meg\", task = \"speech\" }]\n\
                        view_builder = \"families.fam.dev.views:build\"\nview_builder_version = 1\n\
                        manifest_builder = \"families.fam.dev.prep:manifest\"\n\
                        needs = { channels = 306, sampling_hz = 250 }\n";

    #[test]
    fn a_card_may_name_the_datasets_it_accepts_and_its_view_builder() {
        let f = setup(&format!("{CARD_TOML}{DATA}"));
        let c = check_all(&f.paths.repo, &f.cfg);
        assert!(c.errors.is_empty(), "{:?}", c.errors);
        for (from, to, needle) in [
            ("modality = \"meg\"", "modality = \"mri\"", "modality \"mri\" is not one of"),
            ("task = \"speech\"", "task = \"poems\"", "task \"poems\" is not one of"),
            ("accepts = [{ modality = \"meg\", task = \"speech\" }]", "accepts = []", "data.accepts is empty"),
            ("\"families.fam.dev.views:build\"", "\"families/fam/views.py\"", "data.view_builder"),
            ("\"families.fam.dev.prep:manifest\"", "\"prep:\"", "data.manifest_builder \"prep:\""),
            ("view_builder_version = 1", "view_builder_version = 0", "must be at least 1"),
            ("view_builder_version = 1", "view_builder_version = 1\nreader = 1", "unknown field"),
        ] {
            let f = setup(&format!("{CARD_TOML}{}", DATA.replacen(from, to, 1)));
            let errs = check_all(&f.paths.repo, &f.cfg).errors;
            assert!(errs.iter().any(|m| m.contains(needle)), "{to:?}: want {needle:?} in {errs:?}");
        }
        assert!(python_ref("a.b_c:d1") && !python_ref("a:") && !python_ref(":f") && !python_ref("a.1b:f"));
    }

    #[test]
    fn a_knob_may_name_a_yaml_key() {
        assert!(native_key("--lr") && native_key("-b") && native_key("yaml:optimizer.config.lr"));
        assert!(!native_key("lr") && !native_key("yaml:") && !native_key("yaml:a..b") && !native_key("yaml:A.b"));
        let f = setup(&CARD_TOML.replace("batch = [\"-b\", 32]", "batch = [\"yaml:data.dataloader.batch_size\", 256]"));
        let c = check_all(&f.paths.repo, &f.cfg);
        assert!(c.errors.is_empty(), "{:?}", c.errors);
    }

    #[test]
    fn each_card_rule_fails_alone() {
        let cases: &[(&str, &str, &str)] = &[
            ("id = \"wang_bart\"", "id = \"wang\"", "is not the directory name"),
            ("adapter_api = 1", "adapter_api = 2", "adapter_api 2"),
            ("measured_in = [\"E2.2\"]", "measured_in = [\"E9.9\"]", "\"E9.9\" is not in pipeline/experiments.toml"),
            ("measured_in = [\"E2.2\"]", "measured_in = []", "measured_in is empty"),
            ("adapter_api = 1", "adapter_api = 1\nseeds = [0, 0]", "must be distinct and non-negative"),
            ("adapter_api = 1", "adapter_api = 1\nseeds = [-1]", "must be distinct and non-negative"),
            ("family = \"fam\"", "family = \"other\"", "family \"other\" has no experiment"),
            ("lock_key = \"MikeWangWZHL/EEG-To-Text\"", "lock_key = \"x/y\"", "\"x/y\" is not pinned"),
            (
                "upstream_tree = \"44a922ee5919f589cb3684fef8e81765872bc134\"",
                "upstream_tree = \"abc\"",
                "not a git tree id",
            ),
            ("series = []", "series = [\"families/fam/patches/x.diff\"]", "x.diff not found"),
            ("lock = \"families/fam/lock/fam_wang.txt\"", "lock = \"families/fam/lock/none.txt\"", "env.lock"),
            ("name = \"fam_wang\"", "name = \"fam_other\"", "is not the lock of env fam_other"),
            (
                "setup = [\"families/fam/setup.sh\", \"E2.2\"]",
                "setup = [\"families/fam/setup.sh\"]",
                "env.setup must be",
            ),
            ("cuda_archs = [\"sm_80\", \"sm_86\"]", "cuda_archs = [\"80\"]", "is not sm_<digits>"),
            ("batch = [\"-b\", 32]", "batch = [\"-s\", 32]", "sets -s, a protected key"),
            ("batch = [\"-b\", 32]", "batch = [\"-lr2\", 32]", "set the same flag -lr2"),
            ("batch = [\"-b\", 32]", "batch = 32", "must be [\"--flag\", value]"),
            ("batch = [\"-b\", 32]", "batch = [\"yaml:data..batch\", 32]", "must be [\"--flag\", value]"),
            ("batch = [\"-b\", 32]", "batch = [\"yaml:Data.batch\", 32]", "must be [\"--flag\", value]"),
            ("batch = [\"-b\", 32]", "batch = [\"data.batch\", 32]", "must be [\"--flag\", value]"),
            ("replace = [\"model_decoding.BrainTranslator\"]", "replace = [\"BrainTranslator\"]", "<module>.<symbol>"),
            ("paths = [\"data.py\", \"eval_decoding.py\"]", "paths = [\"../data.py\"]", "inside the upstream tree"),
            ("zero = \"zero@1\"", "zero = \"zero\"", "controls.zero \"zero\""),
            ("zero = \"zero@1\"\n", "", "requires control \"zero\""),
            ("default = \"zuco1-srnrtsr-disjoint@1\"", "default = \"other@1\"", "protocols.default"),
            ("allowed = [\"zuco1-srnrtsr-disjoint@1\"]", "allowed = [\"other@1\"]", "protocol other@1 is not in"),
            ("gpus_per_seed = 1", "gpus_per_seed = 0", "gpus_per_seed must be at least 1"),
            ("paper = \"arXiv:2112.02690\"", "paper = \"\"", "title and paper must be set"),
            ("reference_at_test = true", "reference_at_test = true\ndeny = [\"x\"]", "hooks.deny \"x\""),
            ("max_length = 100 }", "max_length = [100] }", "protected.generate.max_length must be a scalar"),
            ("paper = \"arXiv:2112.02690\"", "paper = \"arXiv:2112.02690\"\nnotes = 1", "unknown field"),
            (
                "[resources]",
                "[driver]\nmodule = \"families.fam.dev.wang\"\nshim = \"families/fam/shim.py\"\n\n[resources]",
                "has no file families/fam/dev/wang.py",
            ),
            (
                "[resources]",
                "[driver]\nmodule = \"families.fam.dev.wang\"\nshim = \"families/fam/shim.py\"\n\n[resources]",
                "driver.shim families/fam/shim.py not found",
            ),
            ("id = \"wang_bart\"", "id = \"Wang\"", "\"Wang\" is not a lower-case name"),
            ("title = \"EEG-To-Text: BrainTranslator on BART-large\"", "title = \" \"", "title and paper must be set"),
            ("adapter_api = 1", "adapter_api = 1\nversion = 0", "version starts at 1"),
            ("control_runs = [\"E2.5\"]", "control_runs = [\"E9.9\"]", "\"E9.9\" is not in pipeline/experiments.toml"),
            (UPSTREAM, "", "no [upstream.<name>] source tree"),
            ("licence = \"none\"", "licence = \" \"", "upstream.wang.licence is empty"),
            (
                "[\"families/fam/setup.sh\", \"E2.2\"]",
                "[\"families/fam/no.sh\", \"E2.2\"]",
                "script families/fam/no.sh not found",
            ),
            (
                "[\"families/fam/setup.sh\", \"E2.2\"]",
                "[\"families/fam/setup.sh\", \"E9.9\"]",
                "env.setup experiment \"E9.9\"",
            ),
            ("python = \"3.8.20\"", "python = \"\"", "env.python and env.torch must be set"),
            ("torch = \"1.9.0+cu111\"", "torch = \"\"", "env.python and env.torch must be set"),
            ("batch = [\"-b\", 32]", "Batch = [\"-b\", 32]", "knob \"Batch\" is not a lower-case name"),
            ("batch = [\"-b\", 32]", "batch = [\"-b\", [32]]", "with a scalar value"),
            (
                "reference_at_test = true",
                "reference_at_test = true\nkey_audit_allow_missing = [\" \"]",
                "key_audit_allow_missing has an empty pattern",
            ),
            ("zero = \"zero@1\"", "zero = \"zero@1\"\nZero = \"zero@1\"", "control \"Zero\" is not a lower-case name"),
            ("allowed = [\"zuco1-srnrtsr-disjoint@1\"]", "allowed = []", "protocols.allowed is empty"),
            ("gpu_mem_mib = 15360", "gpu_mem_mib = 0", "resources.gpu_mem_mib must be positive"),
        ];
        for (from, to, needle) in cases {
            assert!(CARD_TOML.contains(from), "{from}");
            let f = setup(&CARD_TOML.replacen(from, to, 1));
            let errs = check_all(&f.paths.repo, &f.cfg).errors;
            assert!(errs.iter().any(|m| m.contains(needle)), "{to:?}: want {needle:?} in {errs:?}");
        }
        // an experiment of another family, named as the card's measurement or as its control run
        for id in ["E2.2", "E2.5"] {
            let mut f = setup(CARD_TOML);
            f.cfg.experiments.iter_mut().find(|e| e.id == id).unwrap().family = "other".into();
            let errs = check_all(&f.paths.repo, &f.cfg).errors;
            let want = format!("experiment {id} is in family other, not fam");
            assert!(errs.iter().any(|m| m.contains(&want)), "want {want:?} in {errs:?}");
        }
    }

    /// The upstream parser reads `-cuda` and `--cuda` as one flag, and a YAML key holds the keys under it.
    #[test]
    fn a_knob_sets_no_protected_flag_under_another_name() {
        let aliases = |a: &str| CARD_TOML.replacen("[protected]\n", &format!("[protected]\naliases = {{ {a} }}\n"), 1);
        let knob = |card: &str, flag: &str| card.replacen("[\"-b\", 32]", &format!("[\"{flag}\", 32]"), 1);
        let errors = |card: &str| {
            let f = setup(card);
            check_all(&f.paths.repo, &f.cfg).errors
        };
        let both = aliases("\"--cuda\" = \"-cuda\", \"--learning_rate_step2\" = \"-lr2\"");
        assert_eq!(errors(&both), Vec::<String>::new());
        for (card, needle) in [
            (knob(&both, "--cuda"), "knob batch sets --cuda, a protected key (protected as -cuda)"),
            (knob(&both, "--learning_rate_step2"), "knobs batch and lr2 set the same flag -lr2"),
            (
                knob(&aliases("\"-t\" = \"--task_name\""), "-t"),
                "knob batch sets -t, a protected key (protected as --task_name)",
            ),
            (aliases("\"--cuda\" = \"--cuda\""), "must name two spellings of one flag"),
            (aliases("\"cuda\" = \"-cuda\""), "must name two spellings of one flag"),
            (aliases("\"--cuda\" = \"-c\", \"-c\" = \"-cuda\""), "-c is itself an alias"),
        ] {
            let errs = errors(&card);
            assert!(errs.iter().any(|m| m.contains(needle)), "want {needle:?} in {errs:?}");
        }

        let yaml = CARD_TOML.replacen("keys = [", "keys = [\"yaml:data.datasets\", ", 1);
        assert_eq!(errors(&knob(&yaml, "yaml:data.datasets_dir")), Vec::<String>::new());
        for flag in ["yaml:data.datasets", "yaml:data.datasets.train", "yaml:data"] {
            let errs = errors(&knob(&yaml, flag));
            assert!(
                errs.iter().any(|m| m.contains(&format!("knob batch sets {flag}, a protected key"))),
                "{flag}: {errs:?}"
            );
        }
    }

    #[test]
    fn a_card_must_cover_its_protocols_drift_and_datasets() {
        let f = setup(CARD_TOML);
        let drift = PROTOCOL.replace("cells = { wang_bart = ", "cells = { other = ");
        crate::protocol::tests::write(&f, &drift, &crate::protocol::tests::manifest());
        let errs = check_all(&f.paths.repo, &f.cfg).errors;
        assert!(errs.iter().any(|m| m.contains("drift.cells has no entry for wang_bart")), "{errs:?}");

        let f = setup(
            &CARD_TOML.replace("measured_in = [\"E2.2\"]\ncontrol_runs = [\"E2.5\"]", "measured_in = [\"E3.1\"]"),
        );
        let errs = check_all(&f.paths.repo, &f.cfg).errors;
        assert!(
            errs.iter().any(|m| m.contains("uses dataset zuco1, which no experiment of this card uses")),
            "{errs:?}"
        );
    }

    /// `status = "planned"` turns a card's problems into warnings; an unknown status is refused.
    #[test]
    fn a_planned_cards_problems_are_warnings() {
        let bad = CARD_TOML.replacen("paper = \"arXiv:2112.02690\"", "paper = \"\"", 1);
        let f = setup(&bad.replacen("adapter_api = 1", "adapter_api = 1\nstatus = \"planned\"", 1));
        let c = check_all(&f.paths.repo, &f.cfg);
        assert!(c.errors.is_empty(), "{:?}", c.errors);
        assert!(
            c.warnings.iter().any(|w| w == "pipeline/zoo/wang_bart/method.toml (planned): title and paper must be set"),
            "{:?}",
            c.warnings
        );
        let f = setup(&bad.replacen("adapter_api = 1", "adapter_api = 1\nstatus = \"measured\"", 1));
        let c = check_all(&f.paths.repo, &f.cfg);
        assert!(c.warnings.is_empty() && c.errors.iter().any(|m| m.contains("title and paper must be set")));
        let f = setup(&CARD_TOML.replacen("adapter_api = 1", "adapter_api = 1\nstatus = \"draft\"", 1));
        let errs = check_all(&f.paths.repo, &f.cfg).errors;
        assert!(errs.iter().any(|m| m.contains("unknown variant `draft`")), "{errs:?}");
    }

    const EXAMPLE_TOML: &str = r#"
id = "ex_card"
family = "example"
title = "Example baseline (not a published method)"
paper = "none"
adapter_api = 1
status = "example"

[env]
name = "core"
lock = "pyproject.toml"
setup = []
python = "3.10"
torch = "none"

[driver]
module = "synaptext.examples.ex"
shim = "synaptext/examples/ex.py"

[knobs]
c = ["--c", 1.0]

[controls]
noise = "example_gauss@1"

[protocols]
allowed = []
default = ""

[resources]
gpus_per_seed = 0
gpu_mem_mib = 0

[data]
accepts = [{ modality = "eeg", task = "classes" }]
view_builder = "synaptext.examples.ex:epochs"
view_builder_version = 1
"#;

    /// The fixture with the valid card plus an example card `ex_card`.
    fn setup_example(card: &str) -> Fixture {
        let f = setup(CARD_TOML);
        let repo = &f.paths.repo;
        std::fs::write(repo.join("pyproject.toml"), "[project]\nname = \"x\"\n").unwrap();
        std::fs::create_dir_all(repo.join("synaptext/examples")).unwrap();
        std::fs::write(repo.join("synaptext/examples/ex.py"), "def epochs(spec, out, knobs): pass\n").unwrap();
        std::fs::create_dir_all(repo.join("pipeline/zoo/ex_card")).unwrap();
        std::fs::write(repo.join("pipeline/zoo/ex_card/method.toml"), card).unwrap();
        f
    }

    #[test]
    fn an_example_card_fits_on_cpu_and_no_other_card_may() {
        let f = setup_example(EXAMPLE_TOML);
        let c = check_all(&f.paths.repo, &f.cfg);
        assert!(c.errors.is_empty() && c.warnings.is_empty(), "{:?} {:?}", c.errors, c.warnings);
        assert_eq!(example_ids(&f.paths.repo), vec!["ex_card".to_string()]);
        // the same card as measured, or planned, may not fit on CPU
        for (status, planned) in [("measured", false), ("planned", true)] {
            let f = setup_example(&EXAMPLE_TOML.replace("status = \"example\"", &format!("status = \"{status}\"")));
            let c = check_all(&f.paths.repo, &f.cfg);
            let all = if planned { c.warnings } else { c.errors };
            assert!(all.iter().any(|m| m.contains("gpus_per_seed must be at least 1")), "{status}: {all:?}");
            assert!(example_ids(&f.paths.repo).is_empty());
        }
    }

    #[test]
    fn each_example_card_rule_fails_alone() {
        let cases: &[(&str, &str, &str)] = &[
            ("family = \"example\"", "family = \"fam\"", "an example card's family is \"example\""),
            ("adapter_api = 1", "adapter_api = 1\nmeasured_in = [\"E2.2\"]", "an example card is never measured"),
            ("adapter_api = 1", "adapter_api = 1\ncontrol_runs = [\"E2.2\"]", "an example card is never measured"),
            (
                "[env]",
                "[upstream.x]\nlock_key = \"a/b\"\nupstream_tree = \"44a922ee5919f589cb3684fef8e81765872bc134\"\n\
                 licence = \"MIT\"\n\n[env]",
                "it has no [upstream]",
            ),
            ("name = \"core\"", "name = \"fam_wang\"", "an example card runs in the core env"),
            ("setup = []", "setup = [\"families/fam/setup.sh\", \"E2.2\"]", "an example card runs in the core env"),
            ("lock = \"pyproject.toml\"", "lock = \"nope.toml\"", "env.lock nope.toml not found"),
            ("allowed = []", "allowed = [\"zuco1-srnrtsr-disjoint@1\"]", "local protocols only"),
            ("gpus_per_seed = 0", "gpus_per_seed = 2", "0 (a fit on CPU) or 1"),
            (
                "[driver]\nmodule = \"synaptext.examples.ex\"\nshim = \"synaptext/examples/ex.py\"\n",
                "",
                "needs a [driver]",
            ),
        ];
        for (from, to, needle) in cases {
            assert!(EXAMPLE_TOML.contains(from), "{from:?}");
            let f = setup_example(&EXAMPLE_TOML.replacen(from, to, 1));
            let errs = check_all(&f.paths.repo, &f.cfg).errors;
            assert!(
                errs.iter().any(|m| m.contains("(example)") && m.contains(needle)),
                "{to:?}: want {needle:?} in {errs:?}"
            );
        }
        let data = EXAMPLE_TOML.find("[data]").unwrap();
        let f = setup_example(&EXAMPLE_TOML[..data]);
        assert!(check_all(&f.paths.repo, &f.cfg).errors.iter().any(|m| m.contains("needs a [data] section")));
        let mut f = setup_example(EXAMPLE_TOML);
        f.cfg.experiments[0].methods.push("ex_card".into());
        let errs = check_all(&f.paths.repo, &f.cfg).errors;
        assert!(errs.iter().any(|m| m.contains("list example card ex_card")), "{errs:?}");
    }

    #[test]
    fn a_directory_without_a_card_fails() {
        let f = setup(CARD_TOML);
        std::fs::create_dir_all(f.paths.repo.join("pipeline/zoo/empty")).unwrap();
        assert!(check_all(&f.paths.repo, &f.cfg).errors.iter().any(|m| m == "pipeline/zoo/empty: no method.toml"));
    }

    #[test]
    fn the_cards_and_protocols_of_this_checkout_pass() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&crate::paths::Paths::for_tests(repo.clone(), tmp.path().to_path_buf())).unwrap();
        let c = check_all(&repo, &cfg);
        assert!(c.errors.is_empty(), "{:?}", c.errors);
        assert!(c.cards >= 1 && c.protocols >= 1, "pipeline/zoo/wang_bart and its protocol are in the checkout");
    }
}
