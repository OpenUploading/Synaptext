//! A dev config resolved against its card and protocol (docs/design/dev-layer.md 3.12): the checks of `synaptext dev check`, and
//! the `resolved.json` (schema `synaptext.dev_resolved/1`) the card's driver reads. Nothing here starts a process other
//! than git.

use super::fork::{self, Pin};
use super::project::{Loaded, TuneBlock};
use crate::paths::Paths;
use crate::protocol::{sha256_hex, Protocol};
use crate::submit::MAX_STRING;
use crate::zoo::{self, Card};
use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const SCHEMA: &str = "synaptext.dev_resolved/1";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arm {
    /// The card's measurement recipe on the pinned tree: the config's delta is dropped.
    Anchor,
    Variant,
}

impl Arm {
    pub fn as_str(self) -> &'static str {
        match self {
            Arm::Anchor => "anchor",
            Arm::Variant => "variant",
        }
    }
}

/// The resolved config and what checking it found. `problems` refuse a run; `warnings` do not.
pub struct Resolved {
    pub value: Value,
    pub card: Card,
    pub protocol: Protocol,
    pub problems: Vec<String>,
    pub warnings: Vec<String>,
    /// A local protocol's view (docs/views.md); None for the bench's protocols.
    pub local: Option<LocalView>,
}

/// Where `synaptext dev setup` builds a card's view of a local protocol, and what it found there.
#[derive(Debug, Clone)]
pub struct LocalView {
    /// `<workspace>/views/<method>/<protocol name@v>/v<builder version>/`
    pub root: PathBuf,
    /// The protocol's dataset (`local:<name>`), its modality and task.
    pub dataset: String,
    pub modality: String,
    pub task: String,
    /// `setup.json` when it is there and still matches the protocol, the card and the files; else why not.
    pub setup: std::result::Result<Value, String>,
}

pub const SETUP_SCHEMA: &str = "synaptext.view_setup/1";
pub const SETUP_FILE: &str = "setup.json";

impl Resolved {
    pub fn anchor_key(&self) -> &str {
        self.value["anchor_key"].as_str().unwrap_or_default()
    }
}

pub fn load_card(repo: &Path, id: &str) -> Result<Card> {
    if !super::project::segment(id) {
        bail!("base {id:?} is not a method id");
    }
    let p = repo.join(zoo::DIR).join(id).join(zoo::CARD);
    if !p.is_file() {
        bail!("no method card {} (base = {id:?})", p.strip_prefix(repo).unwrap_or(&p).display());
    }
    let card = Card::load(&p)?;
    if card.status == zoo::CardStatus::Planned {
        bail!("method card {id} is planned: the bench has not measured it yet, so a dev run cannot build on it (synaptext method check {id})");
    }
    Ok(card)
}

pub fn load_protocol(repo: &Path, id: &str) -> Result<(Protocol, String, PathBuf)> {
    if !crate::protocol::versioned(id) {
        bail!("protocol {id:?} is not <name>@<version>");
    }
    let p = repo.join(crate::protocol::DIR).join(format!("{id}.toml"));
    let bytes = std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
    Ok((Protocol::load(&p)?, sha256_hex(&bytes), p))
}

/// A protocol a dev config may name: the bench's (`pipeline/protocols/<id>.toml`), or a local one (`local:<name>@<v>`, in
/// `<workspace>/protocols/local/`, made by `synaptext protocol new`).
pub fn load_protocol_at(paths: &Paths, id: &str) -> Result<(Protocol, String, PathBuf)> {
    let Some(stem) = id.strip_prefix("local:") else {
        return load_protocol(&paths.repo, id);
    };
    if !crate::protocol::versioned(stem) {
        bail!("protocol {id:?} is not local:<name>@<version>");
    }
    let p = crate::data::workspace(paths)?.join("protocols").join("local").join(format!("{stem}.toml"));
    let bytes = std::fs::read(&p)
        .with_context(|| format!("reading {} (local protocols: synaptext protocol list)", p.display()))?;
    let protocol = Protocol::load(&p)?;
    if protocol.scope() != "local" || protocol.id != id {
        bail!("{}: not the local protocol {id} (id {}, scope {})", p.display(), protocol.id, protocol.scope());
    }
    Ok((protocol, sha256_hex(&bytes), p))
}

/// The split manifest a protocol names: relative to a local protocol's file (<workspace>/protocols/local/), for a
/// checkout protocol to the checkout's pipeline/.
pub fn manifest_path(repo: &Path, protocol: &Protocol, file: &Path) -> PathBuf {
    if protocol.scope() == "local" {
        file.parent().unwrap_or(Path::new(".")).join(&protocol.split.manifest)
    } else {
        repo.join(crate::protocol::BASE).join(&protocol.split.manifest)
    }
}

/// The modality, task and content_sha256 of a local dataset (`<workspace>/datasets/local/<name>/dataset.toml`).
pub fn local_dataset(workspace: &Path, dataset: &str) -> Result<(String, String, String)> {
    let name = dataset.strip_prefix("local:").unwrap_or(dataset);
    let p = workspace.join("datasets").join("local").join(name).join("dataset.toml");
    let v: toml::Value = toml::from_str(
        &std::fs::read_to_string(&p).with_context(|| format!("reading {} (synaptext data list)", p.display()))?,
    )
    .with_context(|| format!("parsing {}", p.display()))?;
    let get = |k: &str| {
        v.get(k).and_then(|x| x.as_str()).map(String::from).with_context(|| format!("{}: no {k}", p.display()))
    };
    Ok((get("modality")?, get("task")?, get("content_sha256")?))
}

/// Whether a card runs on a local protocol over a dataset of this modality and task: its `[data] accepts`.
pub fn card_accepts(card: &Card, modality: &str, task: &str) -> Result<()> {
    let Some(d) = &card.data else {
        bail!(
            "card {} has no [data] section, so it runs only on the protocols it lists ({})",
            card.id,
            card.protocols.allowed.join(", ")
        );
    };
    if !d.accepts.iter().any(|a| a.modality == modality && a.task == task) {
        bail!(
            "card {} does not accept {modality} {task} datasets (it accepts: {})",
            card.id,
            d.accepts.iter().map(|a| format!("{} {}", a.modality, a.task)).collect::<Vec<_>>().join(", ")
        );
    }
    Ok(())
}

/// The directory `synaptext dev setup` builds the card's view of a local protocol in.
pub fn view_root(workspace: &Path, card: &Card, protocol_id: &str) -> PathBuf {
    let version = card.data.as_ref().map_or(0, |d| d.view_builder_version);
    workspace
        .join("views")
        .join(&card.id)
        .join(protocol_id.strip_prefix("local:").unwrap_or(protocol_id))
        .join(format!("v{version}"))
}

/// `setup.json` of a view root, checked: written for this protocol (sha256), the card's builders and their version,
/// and its view map and manifest still hold the bytes it names. Err says why it does not serve.
pub fn read_setup(root: &Path, card: &Card, protocol_sha: &str) -> std::result::Result<Value, String> {
    let p = root.join(SETUP_FILE);
    let v: Value = match std::fs::read(&p) {
        Ok(b) => serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", p.display()))?,
        Err(_) => return Err(format!("no view yet ({} is missing)", p.display())),
    };
    let d = card.data.as_ref().ok_or_else(|| format!("card {} has no [data]", card.id))?;
    let want = [
        ("schema", json!(SETUP_SCHEMA)),
        ("protocol_sha256", json!(protocol_sha)),
        ("view_builder", json!(d.view_builder)),
        ("view_builder_version", json!(d.view_builder_version)),
        ("manifest_builder", json!(d.manifest_builder)),
    ];
    for (k, w) in want {
        if v[k] != w {
            return Err(format!("{}: {k} is {}, not {w}", p.display(), v[k]));
        }
    }
    for (file, sha) in [("view_map", "view_map_sha256"), ("manifest", "manifest_sha256")] {
        let f = PathBuf::from(v[file].as_str().unwrap_or_default());
        match file_sha(&f) {
            Ok(s) if v[sha].as_str() == Some(s.as_str()) => {}
            Ok(s) => return Err(format!("{}: sha256 {s}, not the {} setup.json names", f.display(), v[sha])),
            Err(e) => return Err(format!("{e:#}")),
        }
    }
    Ok(v)
}

fn file_sha(p: &Path) -> Result<String> {
    Ok(sha256_hex(&std::fs::read(p).with_context(|| format!("reading {}", p.display()))?))
}

pub fn toml_to_json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

/// The resolved knobs (card value, with the config's override), the changed ones, and problems.
pub(crate) fn knobs(
    card: &Card,
    overrides: &BTreeMap<String, toml::Value>,
) -> (Map<String, Value>, Map<String, Value>, Vec<String>) {
    let mut out = Map::new();
    let mut changed = Map::new();
    let mut p = Vec::new();
    for (name, pair) in &card.knobs {
        if let Some(v) = pair.as_array().and_then(|a| a.get(1)) {
            out.insert(name.clone(), toml_to_json(v));
        }
    }
    for (name, v) in overrides {
        if name.starts_with('-') || name.starts_with(crate::zoo::YAML_KEY) || card.protected.keys.contains(name) {
            p.push(format!(
                "knobs.{name}: a native flag; set card knobs by name, never a flag (protected: {:?})",
                card.protected.keys
            ));
            continue;
        }
        let Some(measured) = card.knobs.get(name).and_then(|a| a.as_array()).and_then(|a| a.get(1)) else {
            p.push(format!(
                "knobs.{name}: card {} has no such knob (knobs: {})",
                card.id,
                card.knobs.keys().cloned().collect::<Vec<_>>().join(", ")
            ));
            continue;
        };
        let value = match (measured, v) {
            (toml::Value::Float(_), toml::Value::Integer(i)) => toml::Value::Float(*i as f64),
            (a, b) if std::mem::discriminant(a) == std::mem::discriminant(b) => b.clone(),
            _ => {
                p.push(format!("knobs.{name} = {v}: the card's value {measured} has another type"));
                continue;
            }
        };
        if &value != measured {
            changed.insert(name.clone(), json!({"measured": toml_to_json(measured), "config": toml_to_json(&value)}));
        }
        out.insert(name.clone(), toml_to_json(&value));
    }
    (out, changed, p)
}

/// The anchor key: what makes two anchors interchangeable (method, its tree, env lock, protocol, seeds, recipe).
pub fn anchor_key(
    method: &str,
    tree: &str,
    lock_sha: &str,
    protocol: &str,
    protocol_sha: &str,
    seeds: &[i64],
    knobs: &Map<String, Value>,
) -> String {
    let mut s = seeds.to_vec();
    s.sort_unstable();
    let doc = json!({"method": method, "upstream_tree": tree, "lock_sha256": lock_sha, "protocol": protocol,
                     "protocol_sha256": protocol_sha, "seeds": s, "knobs": knobs});
    let h = sha256_hex(serde_json::to_string(&doc).unwrap_or_default().as_bytes());
    let p: String = protocol.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect();
    format!("{method}_{p}_{}", &h[..12])
}

/// sha256 of a [compare] block in canonical JSON: what the first test evaluation freezes.
pub fn compare_sha(c: &super::project::CompareChoice) -> String {
    sha256_hex(serde_json::to_string(&serde_json::to_value(c).unwrap_or(Value::Null)).unwrap_or_default().as_bytes())
}

/// Resolves `loaded` for `arm`. `workspace` false is `synaptext dev check --static`: no workspace is needed, and the pinned
/// clone is neither looked for nor checked.
pub fn resolve(paths: &Paths, loaded: &Loaded, arm: Arm, workspace: bool) -> Result<Resolved> {
    resolve_with(paths, loaded, arm, workspace, false)
}

/// `setup`: resolving for `synaptext dev setup`, which builds the view a local protocol still lacks.
pub fn resolve_with(paths: &Paths, loaded: &Loaded, arm: Arm, workspace: bool, setup: bool) -> Result<Resolved> {
    let repo = &paths.repo;
    let c = &loaded.cfg;
    let card = load_card(repo, &c.base)?;
    let mut problems = card.problems_for_dev();
    let mut warnings = Vec::new();
    let is_local = c.protocol.starts_with("local:");
    if !is_local && !card.protocols.allowed.contains(&c.protocol) {
        bail!(
            "card {} does not allow protocol {} (allowed: {})",
            card.id,
            c.protocol,
            card.protocols.allowed.join(", ")
        );
    }
    let (protocol, protocol_sha, protocol_file) = load_protocol_at(paths, &c.protocol)?;
    let manifest = manifest_path(repo, &protocol, &protocol_file);
    match file_sha(&manifest) {
        Ok(s) if s == protocol.split.sha256 => {}
        Ok(s) => problems
            .push(format!("{}: sha256 {s} is not the protocol's {}", protocol.split.manifest, protocol.split.sha256)),
        Err(e) => problems.push(format!("{e:#}")),
    }
    let local = if is_local {
        let ws = crate::data::workspace(paths)?;
        let (dataset,) = match protocol.datasets.as_slice() {
            [d] => (d.clone(),),
            ds => bail!("local protocol {} names {} datasets; a view is built from one", protocol.id, ds.len()),
        };
        let (modality, task, content) = local_dataset(&ws, &dataset)?;
        card_accepts(&card, &modality, &task)?;
        if protocol.dataset_sha256.as_ref().and_then(|m| m.get(&dataset)) != Some(&content) {
            problems.push(format!(
                "{dataset} changed since {} was made (its content_sha256 is not the protocol's); make a new protocol",
                protocol.id
            ));
        }
        let root = view_root(&ws, &card, &protocol.id);
        let setup_state = read_setup(&root, &card, &protocol_sha);
        if let (Err(why), false) = (&setup_state, setup) {
            problems.push(format!(
                "the view of {} for {}: {why}; build it with `synaptext dev setup {}`",
                protocol.id,
                card.id,
                loaded.path.display()
            ));
        }
        Some(LocalView { root, dataset, modality, task, setup: setup_state })
    } else {
        None
    };
    let example = card.status == zoo::CardStatus::Example;
    let pin = if example { Pin::bench(repo, &card)? } else { Pin::of(repo, &card)? };
    let lock_sha = file_sha(&repo.join(&card.env.lock))?;
    if card.driver.is_none() {
        problems.push(format!("card {} has no [driver]: the dev layer cannot run it yet", card.id));
    }

    // the delta
    let variant = arm == Arm::Variant;
    let none = BTreeMap::new();
    let (knob_values, changed, kp) = knobs(&card, if variant { &c.knobs } else { &none });
    problems.extend(kp);
    let (anchor_knobs, _, _) = knobs(&card, &none);
    let replace: BTreeMap<String, String> = if variant { c.code.replace.clone() } else { BTreeMap::new() };
    for (target, with) in &replace {
        if !card.hooks.replace.contains(target) {
            problems.push(format!(
                "code.replace {target:?}: not a replaceable symbol of {} (hooks.replace: {:?})",
                card.id, card.hooks.replace
            ));
        }
        let ok = with.split_once(':').is_some_and(|(m, s)| !m.is_empty() && !s.is_empty() && !s.contains(':'));
        if !ok {
            problems.push(format!("code.replace {target:?} = {with:?}: not <module>:<symbol>"));
        }
    }
    if c.run.seeds.is_empty() {
        problems.push("run.seeds is empty".into());
    }
    let mut seeds = c.run.seeds.clone();
    seeds.sort_unstable();
    seeds.dedup();
    if seeds.len() != c.run.seeds.len() {
        problems.push("run.seeds repeats a seed".into());
    }
    warnings.extend(seeds_warning(seeds.len(), protocol.compare.seeds_min, c.tune.as_ref()));
    if variant {
        warnings.extend(description_warning(&c.description));
    }
    if !matches!(c.checkpoints.keep.as_str(), "best" | "all") {
        problems.push(format!(
            "checkpoints.keep {:?}: best or all (synaptext test evaluates the kept checkpoint)",
            c.checkpoints.keep
        ));
    }
    if c.compare.against != "anchor" {
        problems.push(format!("compare.against {:?}: M1a compares against the anchor only", c.compare.against));
    }
    if let Some(h) = &c.compare.headline {
        if !protocol.metrics.primary.contains(h) {
            problems.push(format!(
                "compare.headline {h:?} is not one of the protocol's primary metrics {:?}",
                protocol.metrics.primary
            ));
        }
    }

    // the code
    // the anchor's source: the pinned clone, or the patched worktree when the card has a patch series
    let pristine = if workspace && !example { Some(fork::anchor_dir(&paths.root()?, &pin)) } else { None };
    let mut code = Map::new();
    let src: Option<PathBuf> = match (&c.code.fork, variant) {
        (Some(_), true) if example => {
            problems.push(format!(
                "code.fork: {} is an example card, its code is the bench's own; a variant of it changes its knobs",
                card.id
            ));
            None
        }
        (_, _) if example => {
            // the bench's checkout is the example's source
            code.insert("commit".into(), json!(pin.commit));
            code.insert("protected_paths_touched".into(), json!([]));
            Some(repo.clone())
        }
        (Some(f), true) => {
            let dir = loaded.project.dir.join(f);
            match fork::inspect(&dir) {
                Ok(s) => {
                    if s.upstream_tree != pin.upstream.upstream_tree {
                        problems.push(format!(
                            "fork {}: tag {} has tree {}, not the card's upstream_tree {}",
                            dir.display(),
                            fork::upstream_tag(&dir),
                            s.upstream_tree,
                            pin.upstream.upstream_tree
                        ));
                    }
                    if !s.clean {
                        problems.push(format!(
                            "fork {}: uncommitted changes ({}); commit them, so the run names its code",
                            dir.display(),
                            fork::dirty_summary(&s.dirty)
                        ));
                    }
                    let touched = fork::protected_touched(&s.changed, &card.protected.paths);
                    let undeclared: Vec<&String> = touched.iter().filter(|t| !c.code.declare.contains(t)).collect();
                    if !undeclared.is_empty() {
                        problems.push(format!(
                            "fork {}: edits protected paths {undeclared:?} without declaring them (code.declare)",
                            dir.display()
                        ));
                    }
                    code.insert("fork".into(), json!(f));
                    code.insert("commit".into(), json!(s.commit));
                    code.insert("commits_on_upstream".into(), json!(s.commits));
                    code.insert("diff_sha256".into(), json!(s.diff_sha256));
                    code.insert("changed".into(), json!(s.changed));
                    code.insert("protected_paths_touched".into(), json!(touched));
                }
                Err(e) => problems.push(format!("fork: {e:#}")),
            }
            Some(dir)
        }
        _ => {
            if variant && !replace.is_empty() {
                warnings.push("code.replace without code.fork: the replacement must exist in the pinned tree".into());
            }
            if let Some(p) = &pristine {
                if !p.join(".git").exists() {
                    problems.push(format!(
                        "the pinned clone {} is missing (families/{}/setup.sh builds it)",
                        p.display(),
                        card.family
                    ));
                } else {
                    match fork::anchor_tree(p, &pin) {
                        Ok(t) if t == pin.upstream.upstream_tree => {}
                        Ok(t) => problems.push(format!(
                            "the pinned clone {} has tree {t}, not {}",
                            p.display(),
                            pin.upstream.upstream_tree
                        )),
                        Err(e) => problems.push(format!("{e:#}")),
                    }
                    // a patched worktree holds the series staged: anchor_tree has checked it against its index
                    if pin.upstream.series.is_empty()
                        && fork::git(p, &["status", "--porcelain", "--untracked-files=no"]).is_ok_and(|s| !s.is_empty())
                    {
                        problems.push(format!("the pinned clone {} has local changes", p.display()));
                    }
                }
            }
            code.insert("commit".into(), json!(pin.commit));
            code.insert("protected_paths_touched".into(), json!([]));
            pristine.clone()
        }
    };
    code.insert("src".into(), json!(src.as_ref().map(|p| p.display().to_string())));
    code.insert("declared".into(), json!(if variant { c.code.declare.clone() } else { vec![] }));

    // a local protocol's anchors are interchangeable only on the same view and manifest as well
    let ready = local.as_ref().and_then(|l| l.setup.as_ref().ok());
    let key_sha = match ready {
        Some(v) => sha256_hex(
            format!(
                "{protocol_sha}:{}:{}",
                v["manifest_sha256"].as_str().unwrap_or_default(),
                v["view_map_sha256"].as_str().unwrap_or_default()
            )
            .as_bytes(),
        ),
        None => protocol_sha.clone(),
    };
    let key =
        anchor_key(&card.id, &pin.upstream.upstream_tree, &lock_sha, &protocol.id, &key_sha, &seeds, &anchor_knobs);
    let rel = |p: &Path| p.strip_prefix(repo).unwrap_or(p).display().to_string();
    let value = json!({
        "schema": SCHEMA,
        "kind": arm.as_str(),
        "project": loaded.project.file.name,
        "config": if variant { loaded.name.clone() } else { "anchor".into() },
        "config_file": loaded.path.display().to_string(),
        "description": if variant {
            c.description.clone()
        } else if example {
            format!("anchor: the default recipe of the example card {} (never measured)", card.id)
        } else {
            format!("anchor: the measurement recipe of {}", card.id)
        },
        "method": {
            "id": card.id, "family": card.family, "upstream": pin.label(), "upstream_tree": pin.upstream.upstream_tree,
            "env": {"name": card.env.name, "lock": card.env.lock, "lock_sha256": lock_sha},
            "controls": card.controls,
            "generate": card.protected.generate.iter().map(|(k, v)| (k.clone(), toml_to_json(v))).collect::<Map<_, _>>(),
            "hooks_replace": card.hooks.replace,
            "driver": card.driver.as_ref().map(|d| json!({"module": d.module, "shim": d.shim})),
        },
        "protocol": {
            "id": protocol.id, "file": rel(&protocol_file), "sha256": protocol_sha, "datasets": protocol.datasets,
            "view": protocol.view, "exclude": protocol.exclude.as_ref().map(|e| e.units.clone()).unwrap_or_default(),
            "roles": protocol.roles, "manifest": protocol.split.manifest, "manifest_sha256": protocol.split.sha256,
            "held_out_unit": protocol.held_out_unit, "decoding": protocol.decoding, "attestation": protocol.attestation,
            "metrics": {"headline": protocol.metrics.headline, "primary": protocol.metrics.primary,
                        "report": protocol.metrics.report},
            "controls": {"required": protocol.controls.required},
        },
        "knobs": knob_values,
        "changed_knobs": changed,
        "replace": replace,
        "seeds": seeds,
        "smoke": false,
        "checkpoints": c.checkpoints.keep,
        "code": code,
        "anchor_key": key,
        "compare": c.compare,
        "compare_sha256": Value::Null,
    });
    let mut value = value;
    if let Some(t) = &c.tune {
        // only a tuned config carries it, so the resolved configs of earlier runs stay as they were
        value["tune"] = json!(t);
    }
    if let Some(d) = &card.data {
        value["method"]["data"] = json!({"view_builder": d.view_builder, "view_builder_version": d.view_builder_version,
                                         "manifest_builder": d.manifest_builder});
    }
    if let Some(l) = &local {
        // the bench's protocols resolve as before; a local one names its scope, dataset and (once set up) its view
        let p = &mut value["protocol"];
        p["scope"] = json!("local");
        p["dataset_sha256"] = json!(protocol.dataset_sha256);
        p["view_root"] = json!(l.root.display().to_string());
        match &l.setup {
            Ok(v) => {
                for k in ["view", "view_map", "view_map_sha256", "manifest", "manifest_sha256"] {
                    p[k] = v[k].clone();
                }
            }
            Err(_) => p["manifest"] = json!(manifest.display().to_string()),
        }
    }
    Ok(Resolved { value, card, protocol, problems, warnings, local })
}

impl Card {
    /// The card checks a dev run depends on that `synaptext check` does not make (it validates cards on its own).
    fn problems_for_dev(&self) -> Vec<String> {
        let mut p = Vec::new();
        let cpu_example = self.status == zoo::CardStatus::Example && self.resources.gpus_per_seed == 0;
        if self.resources.gpus_per_seed != 1 && !cpu_example {
            p.push(format!(
                "card {}: resources.gpus_per_seed {} (M1a runs one card per seed; 0, a fit on CPU, is for example \
                 cards only)",
                self.id, self.resources.gpus_per_seed
            ));
        }
        p
    }
}

/// The warning for a config with fewer seeds than the protocol's comparison needs. A tune trial gets none: it is
/// scored on val only and never compared (`dev/tune.rs`); the chosen config runs at the card's seeds.
fn seeds_warning(seeds: usize, seeds_min: u32, tune: Option<&TuneBlock>) -> Option<String> {
    if (seeds as u32) >= seeds_min || tune.is_some_and(|t| t.trial.is_some()) {
        return None;
    }
    Some(format!(
        "{seeds} seed(s): the protocol's comparison needs {seeds_min} (compare reports inconclusive with fewer)"
    ))
}

/// The warning for a description longer than a submission may hold: the resolved config carries it into one. The config
/// still trains and tests; a run made with it cannot be submitted.
fn description_warning(description: &str) -> Option<String> {
    let n = description.chars().count();
    (n > MAX_STRING).then(|| {
        format!(
            "description has {n} characters: `synaptext submit` takes at most {MAX_STRING}, and a run keeps the \
             description it was trained with"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card() -> Card {
        toml::from_str(
            "id = \"m\"\nfamily = \"fam\"\ntitle = \"t\"\npaper = \"p\"\nadapter_api = 1\nmeasured_in = [\"E1\"]\n\
             [upstream.u]\nlock_key = \"o/r\"\nupstream_tree = \"0000000000000000000000000000000000000000\"\nlicence = \"none\"\n\
             [env]\nname = \"e\"\nlock = \"l.txt\"\nsetup = [\"s\", \"E1\"]\npython = \"3.8\"\ntorch = \"1.9\"\n\
             [knobs]\nmodel_name = [\"--model_name\", \"BrainTranslator\"]\nepochs = [\"--num_epoch_step2\", 30]\nlr2 = [\"-lr2\", 5e-7]\n\
             [protected]\nkeys = [\"--task_name\"]\n\
             [controls]\nzero = \"zero@1\"\n[protocols]\nallowed = [\"p@1\"]\ndefault = \"p@1\"\n\
             [resources]\ngpus_per_seed = 1\ngpu_mem_mib = 1\n",
        )
        .unwrap()
    }

    #[test]
    fn a_tune_trial_gets_no_warning_for_its_seeds() {
        let block = |trial, chosen| TuneBlock {
            name: "lr".into(),
            space_sha256: "s".into(),
            trial,
            chosen,
            result_sha256: None,
        };
        let w = seeds_warning(1, 3, None).unwrap();
        assert_eq!(w, "1 seed(s): the protocol's comparison needs 3 (compare reports inconclusive with fewer)");
        assert_eq!(seeds_warning(3, 3, None), None);
        assert_eq!(seeds_warning(1, 3, Some(&block(Some(2), None))), None, "a trial is scored on val only");
        assert_eq!(seeds_warning(1, 3, Some(&block(None, Some(2)))), Some(w), "the chosen config is compared");
    }

    #[test]
    fn a_description_too_long_to_submit_is_reported_before_the_training() {
        assert_eq!(description_warning(&"é".repeat(MAX_STRING)), None);
        let w = description_warning(&"é".repeat(MAX_STRING + 1)).unwrap();
        assert!(w.contains("has 501 characters") && w.contains("at most 500"), "{w}");
    }

    #[test]
    fn knobs_take_the_card_values_and_refuse_flags_unknown_names_and_types() {
        let c = card();
        let (v, changed, p) = knobs(&c, &BTreeMap::new());
        assert!(p.is_empty() && changed.is_empty());
        assert_eq!(v["epochs"], json!(30));
        assert_eq!(v["lr2"], json!(5e-7));
        let o: BTreeMap<String, toml::Value> =
            toml::from_str("epochs = 40\nlr2 = 1\nmodel_name = \"BrainTranslator\"").unwrap();
        let (v, changed, p) = knobs(&c, &o);
        assert!(p.is_empty(), "{p:?}");
        assert_eq!((v["epochs"].clone(), v["lr2"].clone()), (json!(40), json!(1.0)), "an integer for a float knob");
        assert_eq!(
            changed.keys().cloned().collect::<Vec<_>>(),
            vec!["epochs".to_string(), "lr2".into()],
            "same value: unchanged"
        );
        for (bad, want) in [
            ("\"--task_name\" = \"x\"", "native flag"),
            ("nope = 1", "no such knob"),
            ("epochs = 1.5", "another type"),
            ("model_name = 3", "another type"),
        ] {
            let o: BTreeMap<String, toml::Value> = toml::from_str(bad).unwrap();
            let (_, _, p) = knobs(&c, &o);
            assert!(p.len() == 1 && p[0].contains(want), "{bad}: {p:?}");
        }
    }

    fn data_card() -> Card {
        let mut c = card();
        c.data = Some(
            toml::from_str(
                "accepts = [{ modality = \"meg\", task = \"speech\" }]\nview_builder = \"fam.views:build\"\n\
                 view_builder_version = 2\nmanifest_builder = \"fam.views:manifest\"\n",
            )
            .unwrap(),
        );
        c
    }

    #[test]
    fn a_local_protocol_needs_a_card_that_accepts_its_dataset() {
        let e = card_accepts(&card(), "meg", "speech").unwrap_err().to_string();
        assert!(e.contains("has no [data] section") && e.contains("p@1"), "{e}");
        let c = data_card();
        assert!(card_accepts(&c, "meg", "speech").is_ok());
        let e = card_accepts(&c, "eeg", "sentences").unwrap_err().to_string();
        assert!(e.contains("does not accept eeg sentences") && e.contains("meg speech"), "{e}");
        let ws = tempfile::tempdir().unwrap();
        let d = ws.path().join("datasets/local/talk");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("dataset.toml"), "modality = \"meg\"\ntask = \"speech\"\ncontent_sha256 = \"abc\"\n")
            .unwrap();
        assert_eq!(local_dataset(ws.path(), "local:talk").unwrap(), ("meg".into(), "speech".into(), "abc".into()));
        assert!(local_dataset(ws.path(), "local:other").unwrap_err().to_string().contains("synaptext data list"));
        assert_eq!(view_root(ws.path(), &c, "local:talk-run@1"), ws.path().join("views/m/talk-run@1/v2"));
    }

    #[test]
    fn setup_json_serves_only_for_its_protocol_builders_and_files() {
        let c = data_card();
        let root = tempfile::tempdir().unwrap();
        let r = root.path();
        assert!(read_setup(r, &c, "ps").unwrap_err().contains("no view yet"));
        std::fs::write(r.join("view.json"), "{}").unwrap();
        std::fs::write(r.join("m.json"), "[]").unwrap();
        let sha = |f: &str| file_sha(&r.join(f)).unwrap();
        let good = json!({"schema": SETUP_SCHEMA, "protocol_sha256": "ps", "view_builder": "fam.views:build",
                          "view_builder_version": 2, "manifest_builder": "fam.views:manifest",
                          "view": r.display().to_string(),
                          "view_map": r.join("view.json").display().to_string(), "view_map_sha256": sha("view.json"),
                          "manifest": r.join("m.json").display().to_string(), "manifest_sha256": sha("m.json")});
        let write = |v: &Value| std::fs::write(r.join(SETUP_FILE), v.to_string()).unwrap();
        write(&good);
        assert_eq!(read_setup(r, &c, "ps").unwrap(), good);
        assert!(read_setup(r, &c, "other").unwrap_err().contains("protocol_sha256"));
        for (k, v, want) in [
            ("view_builder_version", json!(1), "view_builder_version"),
            ("view_builder", json!("fam.views:old"), "view_builder"),
            ("manifest_sha256", json!("0"), "not the"),
        ] {
            let mut bad = good.clone();
            bad[k] = v;
            write(&bad);
            let e = read_setup(r, &c, "ps").unwrap_err();
            assert!(e.contains(want), "{k}: {e}");
        }
        write(&good);
        std::fs::write(r.join("m.json"), "[1]").unwrap();
        assert!(read_setup(r, &c, "ps").unwrap_err().contains("not the"), "a manifest changed after setup");
    }

    #[test]
    fn only_an_example_card_runs_without_a_gpu_and_its_pin_is_the_drivers_file() {
        let mut c = card();
        assert!(c.problems_for_dev().is_empty());
        c.resources.gpus_per_seed = 0;
        assert!(c.problems_for_dev()[0].contains("for example cards only"), "a measured card on CPU");
        assert!(!super::super::on_cpu(&c));
        c.status = zoo::CardStatus::Example;
        assert!(c.problems_for_dev().is_empty() && super::super::on_cpu(&c));
        c.resources.gpus_per_seed = 2;
        assert!(!c.problems_for_dev().is_empty() && !super::super::on_cpu(&c));

        let repo = tempfile::tempdir().unwrap();
        c.driver = Some(toml::from_str("module = \"pkg.ex\"\nshim = \"pkg/ex.py\"\n").unwrap());
        assert!(Pin::bench(repo.path(), &c).err().unwrap().to_string().contains("the driver"));
        std::fs::create_dir_all(repo.path().join("pkg")).unwrap();
        std::fs::write(repo.path().join("pkg/ex.py"), "x = 1\n").unwrap();
        let pin = Pin::bench(repo.path(), &c).unwrap();
        assert_eq!(pin.upstream.upstream_tree, sha256_hex(b"x = 1\n"));
        assert_eq!(
            (pin.label(), pin.commit.clone()),
            (format!("synaptext@{}", &pin.commit[..7]), pin.upstream.upstream_tree.clone())
        );
        std::fs::write(repo.path().join("pkg/ex.py"), "x = 2\n").unwrap();
        assert_ne!(
            Pin::bench(repo.path(), &c).unwrap().upstream.upstream_tree,
            pin.upstream.upstream_tree,
            "an edit is a new tree"
        );
    }

    #[test]
    fn the_anchor_key_ignores_seed_order_and_follows_every_input() {
        let k = Map::new();
        let a = anchor_key("m", "t", "l", "p@1", "s", &[312, 1312], &k);
        assert_eq!(a, anchor_key("m", "t", "l", "p@1", "s", &[1312, 312], &k));
        assert!(a.starts_with("m_p_1_") && super::super::project::segment(&a), "{a}");
        for other in [
            anchor_key("m", "t2", "l", "p@1", "s", &[312, 1312], &k),
            anchor_key("m", "t", "l2", "p@1", "s", &[312, 1312], &k),
            anchor_key("m", "t", "l", "p@1", "s2", &[312, 1312], &k),
            anchor_key("m", "t", "l", "p@1", "s", &[312], &k),
        ] {
            assert_ne!(a, other);
        }
    }
}
