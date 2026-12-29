//! Protocols of the dev layer (docs/design/dev-layer.md 3.4): `pipeline/protocols/<id>.toml`, the locked evaluation unit, and
//! its split manifest `pipeline/protocols/splits/<id>.json` (ids, roles and text hashes, never text). A protocol names
//! its manifest relative to `pipeline/` (`manifest = "protocols/splits/<id>.json"`), so the versioned files keep their
//! bytes wherever the checkout keeps `pipeline/`. `synaptext check` validates both here; the method cards that allow a
//! protocol are checked in `zoo.rs`.

use crate::config::Config;
use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The directory, relative to the checkout, that the paths written in a checkout protocol and the keys of
/// `pipeline/frozen.toml` are relative to.
pub const BASE: &str = "pipeline";
/// The checkout's protocols, relative to the checkout.
pub const DIR: &str = "pipeline/protocols";
/// The split manifests, relative to the checkout.
pub const SPLITS_DIR: &str = "pipeline/protocols/splits";
/// The split manifests as a checkout protocol's `split.manifest` names them: relative to [`BASE`].
pub const MANIFEST_DIR: &str = "protocols/splits";
/// The protocol templates `synaptext protocol new` builds from (pipeline/protocols/templates/README.md).
pub const TEMPLATES_DIR: &str = "pipeline/protocols/templates";
/// The roles a split manifest assigns, as the protocol names them.
pub const ROLES: [&str; 3] = ["train", "val", "test"];
pub const MANIFEST_SCHEMA: &str = "synaptext.split_manifest/1";
/// The manifest of a protocol built from a dataset (`synaptext protocol new`, docs/protocols-local.md): the dataset's item
/// index rows with a role, and the excluded items with their reasons.
pub const MANIFEST_SCHEMA_2: &str = "synaptext.split_manifest/2";
/// Where a protocol lives: `public` (the bench's, the default), `local` (<workspace>/protocols/local/, built by
/// `synaptext protocol new`) or `shared` (a local protocol exported into the repository by `synaptext protocol export`).
pub const SCOPES: [&str; 3] = ["public", "local", "shared"];
/// What a template keeps apart besides the held-out unit (pipeline/protocols/templates/README.md).
pub const DISJOINT_ON: [&str; 3] = ["text", "story", "none"];
/// Attestation levels, lowest first (§3.11, P3).
pub const ATTESTATION: [&str; 3] = ["none", "counts", "ids"];
/// The decodings a comparison outcome can be on (§3.11): text generated token by token, or one class label per sample.
pub const DECODINGS: [&str; 2] = ["autoregressive", "classify"];
/// The real input when a protocol names none (the reading-EEG protocols).
pub const DEFAULT_INPUT: &str = "eeg";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    pub id: String,
    /// `public` when not set (SCOPES).
    #[serde(default)]
    pub scope: Option<String>,
    /// The protocol template a local or shared protocol was built from (pipeline/protocols/templates/), and its
    /// file's sha256.
    #[serde(default)]
    pub template: Option<String>,
    #[serde(default)]
    pub template_sha256: Option<String>,
    pub datasets: Vec<String>,
    /// Dataset -> its card's content_sha256 (`synaptext data add`), for a protocol built from a dataset.
    #[serde(default)]
    pub dataset_sha256: Option<BTreeMap<String, String>>,
    /// What the template keeps apart besides the held-out unit (DISJOINT_ON).
    #[serde(default)]
    pub disjoint_on: Option<String>,
    /// The plugin contributions a local protocol uses (its template, splitter or metrics), each with its provenance
    /// (docs/plugins.md §3). Shared and public protocols use built-in contributions only.
    #[serde(default)]
    pub plugins: Vec<PluginRef>,
    /// The prepared view under the data root, in upstream format.
    pub view: String,
    /// Units of the view the protocol leaves out, by id. Each is set to None in place, so the upstream loader skips it
    /// and its slot keeps its position (the loader's file-order cut does not move).
    #[serde(default)]
    pub exclude: Option<Exclude>,
    pub held_out_unit: String,
    /// The decoding of the cells that enter the comparison outcome: `autoregressive` (text, `ar_*` cells) or
    /// `classify` (one label per sample, `cls_*` cells). Teacher-forced cells are only shown.
    pub decoding: String,
    /// The real input, the second part of the real cell's name (`ar_eeg`, `cls_meg`); `eeg` when not set.
    #[serde(default)]
    pub input: Option<String>,
    /// The lowest attestation level a run may have (none < counts < ids).
    #[serde(default)]
    pub attestation: Option<String>,
    pub split: SplitRef,
    /// Protocol role -> the native loader's phase.
    pub roles: BTreeMap<String, String>,
    pub labels: Labels,
    pub metrics: Metrics,
    pub controls: Controls,
    pub compare: Compare,
    #[serde(default)]
    pub drift: Option<Drift>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exclude {
    pub reason: String,
    pub units: Vec<String>,
}

/// A plugin contribution as `synaptext plugins list` gives its provenance.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PluginRef {
    pub name: String,
    pub kind: String,
    pub source: String,
    pub dist: String,
    #[serde(default)]
    pub version: String,
    pub sha256: String,
}

impl PluginRef {
    /// `example:cer.example@1 (synaptext-example-plugin 0.1.0)`.
    pub fn label(&self) -> String {
        format!(
            "{} ({}{})",
            self.name,
            self.dist,
            if self.version.is_empty() { String::new() } else { format!(" {}", self.version) }
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitRef {
    pub manifest: String,
    pub sha256: String,
    /// The splitter that assigned the roles (`session@1`), for a protocol built from a dataset.
    #[serde(default)]
    pub splitter: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labels {
    /// Where the label store is built from: `view`.
    pub source: String,
    /// The manifest field that keys the store: `id`.
    pub key: String,
    /// What a label is, in the view's terms (ZuCo: the sentence `content` of the subject at the slot).
    pub text: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    /// The metric the verdict is on; one of `primary`.
    pub headline: String,
    pub primary: Vec<String>,
    #[serde(default)]
    pub report: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Controls {
    pub required: Vec<String>,
    #[serde(default)]
    pub null: Option<Null>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Null {
    pub kind: String,
    pub within: String,
    pub n: u64,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compare {
    pub unit: String,
    pub test: String,
    pub n: u64,
    pub alpha: f64,
    pub correction: String,
    pub seeds_min: u32,
    pub brain_specific: Vec<String>,
    pub per_participant: String,
}

/// The measured record (our run) an anchor must stay within `tolerance_points` of.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Drift {
    pub experiment: String,
    pub tolerance_points: f64,
    /// Protocol metric key -> the field the record's summary cells hold.
    pub metric: BTreeMap<String, String>,
    /// Method card id -> the record's cell name, with `{input}` and `{decoding}` (e.g. `wang_{input}_{decoding}`), or
    /// a fixed summary key of a record without cells (E4.1's `all`), which only the real cell is compared with.
    pub cells: BTreeMap<String, String>,
}

/// One unit of a split manifest.
#[derive(Debug, Clone, Deserialize)]
pub struct Unit {
    /// `<dataset>/<task>/<slot: four digits>/<subject>` (schema `synaptext.split_manifest/1`).
    pub id: String,
    pub participant: String,
    pub role: String,
    pub label_sha256: String,
    /// The sha256 of the label's loose form, the key of the leak check.
    pub text_key_sha256: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub protocol: String,
    /// The dataset the unit ids name; one of the protocol's datasets.
    pub dataset: String,
    /// Protocol role -> native phase; must equal the protocol's.
    pub roles: BTreeMap<String, String>,
    pub source: ManifestSource,
    pub counts: ManifestCounts,
    /// The protocol's `exclude.units`, each with the role its slot would have had.
    #[serde(default)]
    pub excluded: Vec<Excluded>,
    pub units: Vec<Unit>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Excluded {
    pub id: String,
    pub role: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestSource {
    /// Task -> its slots in the view and the slot range of each role.
    pub tasks: BTreeMap<String, SourceTask>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SourceTask {
    pub n_slots: usize,
    /// Role -> [first slot, end slot): the native file-order cut.
    pub slots: BTreeMap<String, (usize, usize)>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ManifestCounts {
    pub units: usize,
    pub by_role: BTreeMap<String, usize>,
    /// Task -> role -> units.
    pub by_task: BTreeMap<String, BTreeMap<String, usize>>,
    /// Role -> excluded units whose slot has that role.
    pub excluded: BTreeMap<String, usize>,
}

/// The parts of a unit id: dataset, task, slot and subject. None when `id` is not
/// `<dataset>/<task>/<slot: four digits>/<subject>`.
pub fn parse_unit_id(id: &str) -> Option<(&str, &str, usize, &str)> {
    let parts: Vec<&str> = id.split('/').collect();
    match parts.as_slice() {
        [d, t, slot, subject]
            if !d.is_empty()
                && !t.is_empty()
                && !subject.is_empty()
                && slot.len() == 4
                && slot.bytes().all(|b| b.is_ascii_digit()) =>
        {
            Some((d, t, slot.parse().ok()?, subject))
        }
        _ => None,
    }
}

impl Protocol {
    /// The input of the real cell: `input`, or `eeg` when the protocol names none.
    pub fn real_input(&self) -> &str {
        self.input.as_deref().unwrap_or(DEFAULT_INPUT)
    }

    /// The prefix of this protocol's cells (`<prefix>_<input>`): `ar` for autoregressive, `cls` for classify. The one
    /// place the bench derives it, for compare, drift and submit.
    pub fn cell_prefix(&self) -> &'static str {
        if self.decoding == "classify" {
            "cls"
        } else {
            "ar"
        }
    }

    /// The real cell: the decoding's prefix and the real input.
    pub fn real_cell(&self) -> String {
        format!("{}_{}", self.cell_prefix(), self.real_input())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// Every problem with this protocol file, its manifest included; `stem` is the file name without `.toml`.
    /// `public`, `local` or `shared`.
    pub fn scope(&self) -> &str {
        self.scope.as_deref().unwrap_or("public")
    }

    /// Every problem with this protocol file, its manifest included; `stem` is the file name without `.toml`.
    /// `repo` is the checkout (a checkout protocol's manifest path is relative to its `pipeline/`), or for a local
    /// protocol the directory of the protocol file (<workspace>/protocols/local/), which its manifest path is
    /// relative to.
    pub fn problems(&self, repo: &Path, cfg: &Config, stem: &str) -> Vec<String> {
        self.problems_with(repo, cfg, stem, None)
    }

    /// As `problems`, with the manifest's bytes given (a manifest not yet written, as `synaptext protocol export` checks
    /// one) instead of read from `split.manifest`.
    pub fn problems_with(&self, repo: &Path, cfg: &Config, stem: &str, manifest: Option<&[u8]>) -> Vec<String> {
        let mut p = Vec::new();
        let scope = self.scope();
        let local = scope == "local";
        if !SCOPES.contains(&scope) {
            p.push(format!("scope {scope:?} is not one of {}", SCOPES.join(", ")));
        }
        let want_id = if local { format!("local:{stem}") } else { stem.to_string() };
        if self.id != want_id {
            p.push(format!("id {:?} is not the file name ({want_id:?} for {stem}.toml)", self.id));
        }
        if !versioned(self.id.strip_prefix("local:").unwrap_or(&self.id)) || (!local && self.id.starts_with("local:")) {
            p.push(format!("id {:?} is not <name>@<version>{}", self.id, if local { " after local:" } else { "" }));
        }
        for d in &self.datasets {
            if local {
                if !d.starts_with("local:") {
                    p.push(format!("dataset {d:?} of a local protocol is not local:<name> (synaptext data list)"));
                }
            } else if !cfg.datasets.contains_key(d) {
                p.push(format!(
                    "dataset {d:?} is not in pipeline/datasets/{}",
                    if scope == "shared" { " (a shared protocol's dataset needs its fetch source there)" } else { "" }
                ));
            }
        }
        p.extend(self.plugin_problems());
        if scope != "public" {
            if self.template.as_deref().is_none_or(|t| !versioned(unprefixed(t))) {
                p.push(
                    "template is missing or not <name>@<version> (a protocol built from a dataset names its template)"
                        .into(),
                );
            }
            let shas = self.dataset_sha256.clone().unwrap_or_default();
            for d in self.datasets.iter().filter(|d| !shas.get(*d).is_some_and(|s| sha256_like(s))) {
                p.push(format!("dataset_sha256 has no sha256 for {d:?}"));
            }
            if self.split.splitter.is_none() {
                p.push("split.splitter is missing".into());
            }
            if !self.template_sha256.as_deref().is_some_and(sha256_like) {
                p.push("template_sha256 is missing or not a sha256".into());
            }
        }
        if let Some(k) = &self.disjoint_on {
            if !DISJOINT_ON.contains(&k.as_str()) {
                p.push(format!("disjoint_on {k:?} is not one of {}", DISJOINT_ON.join(", ")));
            }
        }
        if self.datasets.is_empty() {
            p.push("datasets is empty".into());
        }
        if self.held_out_unit.trim().is_empty() {
            p.push(
                "held_out_unit is empty: every number names its held-out unit (evaluation rule 1, docs/protocol.md §3)"
                    .into(),
            );
        }
        if self.labels.text.trim().is_empty() {
            p.push("labels.text is empty: say what a label is in the view's terms".into());
        }
        if let Some(n) = &self.controls.null {
            if n.kind != "pairing_derangement" {
                p.push(format!("controls.null.kind {:?} is not one of pairing_derangement", n.kind));
            }
            if !name(&n.within) {
                p.push(format!("controls.null.within {:?} is not a lower-case name", n.within));
            }
            if n.n < 100 {
                p.push(format!("controls.null.n {} must be at least 100", n.n));
            }
        }
        if !relative(&self.view) {
            p.push(format!("view {:?} must be a relative path under the data root", self.view));
        }
        if !DECODINGS.contains(&self.decoding.as_str()) {
            p.push(format!(
                "decoding {:?} is not one of {} (teacher-forced numbers never enter the comparison outcome)",
                self.decoding,
                DECODINGS.join(", ")
            ));
        }
        if let Some(i) = &self.input {
            if !name(i) || self.controls.required.contains(i) || self.compare.brain_specific.contains(i) {
                p.push(format!("input {i:?} must be a lower-case name that is not a control"));
            }
        }
        if let Some(a) = &self.attestation {
            if !ATTESTATION.contains(&a.as_str()) {
                p.push(format!("attestation {a:?} is not one of {}", ATTESTATION.join(", ")));
            }
        }
        let roles: BTreeSet<&str> = self.roles.keys().map(String::as_str).collect();
        if roles != ROLES.into_iter().collect::<BTreeSet<&str>>() {
            p.push(format!("roles must be exactly {} (protocol role = native phase)", ROLES.join(", ")));
        }
        let sources: &[&str] = if scope == "public" { &["view"] } else { &["view", "dataset"] };
        if !sources.contains(&self.labels.source.as_str()) {
            p.push(format!("labels.source {:?}: only {}", self.labels.source, sources.join(" or ")));
        }
        if self.labels.key != "id" {
            p.push(format!("labels.key {:?}: only \"id\" (the manifest's unit id)", self.labels.key));
        }
        if let Some(x) = &self.exclude {
            if x.reason.trim().is_empty() {
                p.push("exclude.reason is empty: say why the units are left out".into());
            }
            if x.units.is_empty() {
                p.push("exclude.units is empty: leave [exclude] out instead".into());
            }
            let mut seen = BTreeSet::new();
            for u in &x.units {
                if u.trim().is_empty() || !seen.insert(u.as_str()) {
                    p.push(format!("exclude.units: {u:?} is empty or repeated"));
                }
            }
        }
        p.extend(self.metric_problems(local));
        p.extend(self.control_problems());
        if let Some(d) = &self.drift {
            if !cfg.experiments.iter().any(|e| e.id == d.experiment) {
                p.push(format!("drift.experiment {:?} is not in pipeline/experiments.toml", d.experiment));
            }
            if !(d.tolerance_points.is_finite() && d.tolerance_points > 0.0) {
                p.push(format!("drift.tolerance_points {} must be a positive number", d.tolerance_points));
            }
            let known: BTreeSet<&String> = self.metrics.primary.iter().chain(&self.metrics.report).collect();
            for k in d.metric.keys().filter(|k| !known.contains(k)) {
                p.push(format!("drift.metric {k:?} is not one of the protocol's metrics"));
            }
            for (m, c) in &d.cells {
                let both = c.contains("{input}") && c.contains("{decoding}");
                let fixed = !c.contains('{') && !c.contains('}') && !c.trim().is_empty();
                if !(both || fixed) {
                    p.push(format!(
                        "drift.cells.{m} {c:?} needs both {{input}} and {{decoding}}, or neither (a record with one \
                         summary key, compared on the real cell only)"
                    ));
                }
            }
        }
        p.extend(self.split_problems(repo, manifest));
        p
    }

    /// Plugin names (`<plugin>:<name>`) appear in local protocols only, and each is listed in `plugins` with its
    /// provenance.
    fn plugin_problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        let used: Vec<(&str, &str)> =
            [("template", self.template.as_deref()), ("splitter", self.split.splitter.as_deref())]
                .into_iter()
                .filter_map(|(k, n)| n.map(|n| (k, n)))
                .chain(self.metrics.primary.iter().chain(&self.metrics.report).map(|m| ("metric", m.as_str())))
                .filter(|(_, n)| n.contains(':'))
                .collect();
        if self.scope() != "local" {
            if !used.is_empty() || !self.plugins.is_empty() {
                p.push(format!(
                    "a {} protocol uses built-in contributions only, not plugins ({})",
                    self.scope(),
                    used.iter()
                        .map(|(_, n)| *n)
                        .chain(self.plugins.iter().map(|r| r.name.as_str()))
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            return p;
        }
        for (kind, n) in &used {
            if !self.plugins.iter().any(|r| r.name == *n && r.kind == *kind) {
                p.push(format!("{kind} {n:?} is a plugin's but `plugins` has no {kind} of that name"));
            }
        }
        for r in &self.plugins {
            if !r.name.contains(':')
                || !sha256_like(&r.sha256)
                || r.dist.is_empty()
                || !matches!(r.source.as_str(), "entry_point" | "toml")
            {
                p.push(format!(
                    "plugins: {:?} needs a <plugin>:<name>, a source (entry_point or toml), its distribution and a sha256",
                    r.name
                ));
            }
        }
        p
    }

    fn metric_problems(&self, local: bool) -> Vec<String> {
        let mut p = Vec::new();
        let m = &self.metrics;
        if m.primary.is_empty() {
            p.push("metrics.primary is empty".into());
        }
        if !m.primary.contains(&m.headline) {
            p.push(format!("metrics.headline {:?} is not one of metrics.primary", m.headline));
        }
        let mut seen = BTreeSet::new();
        for k in m.primary.iter().chain(&m.report) {
            if !metric_key(if local { unprefixed(k) } else { k }) {
                p.push(format!("metric {k:?} is not <metric>.<implementation>@<version>"));
            }
            if !seen.insert(k) {
                p.push(format!("metric {k:?} is listed twice"));
            }
        }
        p
    }

    fn control_problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        let (c, cmp) = (&self.controls, &self.compare);
        if c.required.is_empty() {
            p.push("controls.required is empty".into());
        }
        for x in c.required.iter().filter(|x| !name(x)) {
            p.push(format!("control {x:?} is not a lower-case name"));
        }
        if cmp.brain_specific.is_empty() {
            p.push("compare.brain_specific is empty: the verdict needs at least one brain-specific control".into());
        }
        for x in cmp.brain_specific.iter().filter(|x| !c.required.contains(x)) {
            p.push(format!("compare.brain_specific {x:?} is not in controls.required"));
        }
        if cmp.seeds_min < 2 {
            p.push(format!("compare.seeds_min {} must be at least 2 (a seed SD needs two seeds)", cmp.seeds_min));
        }
        if !(cmp.alpha > 0.0 && cmp.alpha < 1.0) {
            p.push(format!("compare.alpha {} must be between 0 and 1", cmp.alpha));
        }
        if cmp.n < 1000 {
            p.push(format!("compare.n {} must be at least 1000", cmp.n));
        }
        for (field, got, allowed) in [
            ("unit", &cmp.unit, &["sample", "text"][..]),
            ("test", &cmp.test, &["swap"][..]),
            ("correction", &cmp.correction, &["holm"][..]),
            ("per_participant", &cmp.per_participant, &["bh"][..]),
        ] {
            if !allowed.contains(&got.as_str()) {
                p.push(format!("compare.{field} {got:?} is not one of {}", allowed.join(", ")));
            }
        }
        p
    }

    fn split_problems(&self, repo: &Path, given: Option<&[u8]>) -> Vec<String> {
        let (want, base) = match self.id.strip_prefix("local:") {
            Some(stem) if self.scope() == "local" => (format!("splits/{stem}.json"), repo.to_path_buf()),
            _ => (format!("{MANIFEST_DIR}/{}.json", self.id), repo.join(BASE)),
        };
        if self.split.manifest != want && self.earlier_manifest().is_none() {
            return vec![format!("split.manifest {:?} must be {want:?} or an earlier version's", self.split.manifest)];
        }
        let bytes =
            match given.map(<[u8]>::to_vec).map(Ok).unwrap_or_else(|| std::fs::read(base.join(&self.split.manifest))) {
                Ok(b) => b,
                Err(e) => return vec![format!("split.manifest {}: {e}", self.split.manifest)],
            };
        let got = sha256_hex(&bytes);
        if got != self.split.sha256 {
            return vec![format!(
                "split.sha256 {} is not the sha256 of {} ({got})",
                self.split.sha256, self.split.manifest
            )];
        }
        let schema = serde_json::from_slice::<serde_json::Value>(&bytes)
            .ok()
            .and_then(|v| v["schema"].as_str().map(String::from));
        let found = if schema.as_deref().map(crate::legacy::current) == Some(MANIFEST_SCHEMA_2) {
            serde_json::from_slice::<Manifest2>(&bytes).map(|m| m.problems(self))
        } else {
            serde_json::from_slice::<Manifest>(&bytes).map(|m| m.problems(self))
        };
        match found {
            Err(e) => vec![format!("{}: {e}", self.split.manifest)],
            Ok(ps) => ps.into_iter().map(|x| format!("{}: {x}", self.split.manifest)).collect(),
        }
    }
}

impl Protocol {
    /// The version whose split manifest this one names, when that is an earlier version of the same protocol: a new
    /// version that keeps the split points at the file there is instead of copying it. None for its own manifest.
    pub fn earlier_manifest(&self) -> Option<&str> {
        let id = self.split.manifest.strip_prefix(MANIFEST_DIR)?.strip_prefix('/')?.strip_suffix(".json")?;
        let ((name, v), (own, own_v)) = (id.rsplit_once('@')?, self.id.rsplit_once('@')?);
        let earlier = v.parse::<u32>().ok()? < own_v.parse::<u32>().ok()?;
        (versioned(id) && name == own && earlier).then_some(id)
    }
}

impl Manifest {
    /// What `synaptext check` can verify without the data:
    /// - the header against the protocol (schema, protocol, dataset, roles);
    /// - each task's role ranges in `source.tasks` (every role, inside the task's slots, no slot in two roles);
    /// - each unit: a unique `<dataset>/<task>/<slot>/<subject>` id whose subject is its participant, a role, a
    ///   label and a text-key sha256, and a slot inside its role's range; the same for each excluded entry's id and
    ///   role; no (task, slot) with two roles. When every slot lies in its role's range and the ranges do not
    ///   overlap, this last rule cannot fail; it stays as a direct message naming the slot;
    /// - the counts (units, by role, by task, excluded by role) against the tallies, and every role present;
    /// - no text key in two roles (the leak profile).
    ///
    /// A check of the units against the view on a server was planned (`protocol verify`) and not built.
    pub fn problems(&self, protocol: &Protocol) -> Vec<String> {
        let mut p = Vec::new();
        if crate::legacy::current(&self.schema) != MANIFEST_SCHEMA {
            p.push(format!("schema {:?} is not {MANIFEST_SCHEMA:?}", self.schema));
        }
        let of = protocol.earlier_manifest().unwrap_or(&protocol.id);
        if self.protocol != of {
            p.push(format!("protocol {:?} is not {of:?}", self.protocol));
        }
        if !protocol.datasets.contains(&self.dataset) {
            p.push(format!("dataset {:?} is not one of the protocol's datasets", self.dataset));
        }
        if self.roles != protocol.roles {
            p.push(format!("roles {:?} are not the protocol's {:?}", self.roles, protocol.roles));
        }
        p.extend(self.source_problems());
        let mut ids = BTreeSet::new();
        let mut by_role: BTreeMap<&str, usize> = BTreeMap::new();
        let mut by_task: BTreeMap<String, BTreeMap<String, usize>> = self.zero_tally();
        let mut roles_of_text: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        let mut role_of_slot: BTreeMap<(&str, usize), &str> = BTreeMap::new();
        let mut bad = Vec::new();
        for u in &self.units {
            if u.id.is_empty() || !ids.insert(u.id.as_str()) {
                bad.push(format!("unit id {:?} is empty or repeated", u.id));
            }
            if !ROLES.contains(&u.role.as_str()) {
                bad.push(format!("{}: role {:?} is not one of {}", u.id, u.role, ROLES.join(", ")));
            }
            if u.participant.is_empty() {
                bad.push(format!("{}: no participant", u.id));
            }
            if !sha256_like(&u.label_sha256) {
                bad.push(format!("{}: label_sha256 is not a sha256", u.id));
            }
            if !sha256_like(&u.text_key_sha256) {
                bad.push(format!("{}: text_key_sha256 is not a sha256", u.id));
            }
            if let Some((_, task, _, subject)) = self.place(&u.id, &u.role, &mut role_of_slot, &mut bad) {
                if subject != u.participant {
                    bad.push(format!("{}: participant {:?} is not the id's subject", u.id, u.participant));
                }
                *by_task.entry(task.to_string()).or_default().entry(u.role.clone()).or_default() += 1;
            }
            *by_role.entry(u.role.as_str()).or_default() += 1;
            roles_of_text.entry(u.text_key_sha256.as_str()).or_default().insert(u.role.as_str());
        }
        let mut excluded_by_role: BTreeMap<String, usize> = ROLES.iter().map(|r| (r.to_string(), 0)).collect();
        for x in &self.excluded {
            self.place(&x.id, &x.role, &mut role_of_slot, &mut bad);
            *excluded_by_role.entry(x.role.clone()).or_default() += 1;
        }
        let shown = bad.len().min(5);
        p.extend(bad.iter().take(shown).cloned());
        if bad.len() > shown {
            p.push(format!("... and {} more unit problems", bad.len() - shown));
        }
        if self.counts.units != self.units.len() {
            p.push(format!("counts.units {} but {} units listed", self.counts.units, self.units.len()));
        }
        for r in ROLES {
            let n = by_role.get(r).copied().unwrap_or(0);
            if n == 0 {
                p.push(format!("no unit has role {r}"));
            }
            if self.counts.by_role.get(r).copied() != Some(n) {
                p.push(format!("counts.by_role.{r} {:?} but {n} units listed", self.counts.by_role.get(r)));
            }
        }
        if self.counts.by_task != by_task {
            p.push(format!("counts.by_task {:?} but the units give {by_task:?}", self.counts.by_task));
        }
        if self.counts.excluded != excluded_by_role {
            p.push(format!("counts.excluded {:?} but excluded lists {excluded_by_role:?}", self.counts.excluded));
        }
        let shared = roles_of_text.values().filter(|r| r.len() > 1).count();
        if shared > 0 {
            p.push(format!("{shared} texts are in two roles (a train/val/test leak)"));
        }
        p.extend(self.excluded_problems(protocol, &ids));
        p
    }

    /// Each task of `source.tasks` has a range for every role, inside its slots, and no slot in two ranges.
    fn source_problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        if self.source.tasks.is_empty() {
            p.push("source.tasks is empty".into());
        }
        for (task, t) in &self.source.tasks {
            let roles: Vec<&str> = t.slots.keys().map(String::as_str).collect();
            let mut want = ROLES.to_vec();
            want.sort_unstable();
            if roles != want {
                p.push(format!("source.tasks.{task}.slots has roles {roles:?}, not {}", ROLES.join(", ")));
            }
            let mut ranges: Vec<(usize, usize, &str)> =
                t.slots.iter().map(|(r, &(lo, hi))| (lo, hi, r.as_str())).collect();
            ranges.sort_unstable();
            for &(lo, hi, r) in &ranges {
                if lo > hi {
                    p.push(format!("source.tasks.{task}.slots.{r} [{lo}, {hi}) is inverted"));
                } else if hi > t.n_slots {
                    p.push(format!(
                        "source.tasks.{task}.slots.{r} [{lo}, {hi}) ends past the task's {} slots",
                        t.n_slots
                    ));
                }
            }
            for w in ranges.windows(2) {
                if w[1].0 < w[0].1 {
                    p.push(format!(
                        "source.tasks.{task}.slots.{} and .{} overlap: a slot in two roles",
                        w[0].2, w[1].2
                    ));
                }
            }
        }
        p
    }

    /// Every task of `source.tasks` with every role at zero.
    fn zero_tally(&self) -> BTreeMap<String, BTreeMap<String, usize>> {
        let roles: BTreeMap<String, usize> = ROLES.iter().map(|r| (r.to_string(), 0)).collect();
        self.source.tasks.keys().map(|t| (t.clone(), roles.clone())).collect()
    }

    /// Parses a unit or excluded id and checks that its dataset is the manifest's, its task is in `source.tasks`, its
    /// slot lies in `role`'s range there, and no other entry gives its (task, slot) another role. The parts, or None
    /// when the id does not parse.
    fn place<'a>(
        &self,
        id: &'a str,
        role: &'a str,
        role_of_slot: &mut BTreeMap<(&'a str, usize), &'a str>,
        bad: &mut Vec<String>,
    ) -> Option<(&'a str, &'a str, usize, &'a str)> {
        let Some(parts @ (dataset, task, slot, _)) = parse_unit_id(id) else {
            bad.push(format!("{id:?} is not <dataset>/<task>/<slot: four digits>/<subject>"));
            return None;
        };
        if dataset != self.dataset {
            bad.push(format!("{id}: dataset {dataset:?} is not the manifest's {:?}", self.dataset));
        }
        match self.source.tasks.get(task).map(|t| t.slots.get(role)) {
            None => bad.push(format!("{id}: task {task:?} is not in source.tasks")),
            Some(None) => {} // an unknown role: reported with the unit or the excluded entry
            Some(Some(&(lo, hi))) if !(lo..hi).contains(&slot) => {
                bad.push(format!("{id}: slot {slot} is outside source.tasks.{task}.slots.{role} [{lo}, {hi})"))
            }
            Some(Some(_)) => {}
        }
        match role_of_slot.insert((task, slot), role) {
            Some(other) if other != role => bad.push(format!("{task} slot {slot} has two roles ({other}, {role})")),
            _ => {}
        }
        Some(parts)
    }

    /// The manifest's `excluded` is exactly the protocol's `exclude.units`, none of them is listed as a unit, and each
    /// names the role its slot would have had.
    fn excluded_problems(&self, protocol: &Protocol, units: &BTreeSet<&str>) -> Vec<String> {
        let mut p = Vec::new();
        let want: BTreeSet<&str> = protocol.exclude.iter().flat_map(|x| &x.units).map(String::as_str).collect();
        let got: BTreeSet<&str> = self.excluded.iter().map(|x| x.id.as_str()).collect();
        if got.len() != self.excluded.len() {
            p.push("excluded lists a unit twice".into());
        }
        let missing: Vec<&&str> = want.difference(&got).collect();
        let extra: Vec<&&str> = got.difference(&want).collect();
        if !missing.is_empty() {
            p.push(format!("excluded lacks {} of the protocol's exclude.units, e.g. {:?}", missing.len(), missing[0]));
        }
        if !extra.is_empty() {
            p.push(format!("excluded has {} units the protocol does not exclude, e.g. {:?}", extra.len(), extra[0]));
        }
        for x in &self.excluded {
            if units.contains(x.id.as_str()) {
                p.push(format!("{}: excluded but listed as a unit", x.id));
            }
            if !ROLES.contains(&x.role.as_str()) {
                p.push(format!("excluded {}: role {:?} is not one of {}", x.id, x.role, ROLES.join(", ")));
            }
        }
        p
    }
}

/// A `synaptext.split_manifest/2`: the rows of a dataset's item index that have a role (no text).
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest2 {
    pub schema: String,
    pub protocol: String,
    pub dataset: String,
    pub roles: BTreeMap<String, String>,
    pub counts: Counts2,
    #[serde(default)]
    pub excluded: Vec<Excluded2>,
    pub units: Vec<Unit2>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Counts2 {
    pub units: usize,
    pub by_role: BTreeMap<String, usize>,
    /// Role -> items excluded from it (roles with none may be left out).
    #[serde(default)]
    pub excluded: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Excluded2 {
    pub id: String,
    pub role: String,
    #[serde(default)]
    pub reason: String,
}

/// One row: the `/1` fields, the dataset's session and run, and any grouping columns (extra fields are allowed, as
/// in `/1`: a driver may keep its own).
#[derive(Debug, Clone, Deserialize)]
pub struct Unit2 {
    pub id: String,
    pub participant: String,
    #[serde(default)]
    pub session: String,
    #[serde(default)]
    pub run: String,
    pub role: String,
    pub label_sha256: String,
    pub text_key_sha256: String,
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl Unit2 {
    fn field(&self, k: &str) -> Option<String> {
        self.extra.get(k).and_then(|v| v.as_str()).map(String::from)
    }

    /// The unit's value of a held-out unit, as `synaptext protocol new` assigns it; None for a free-text unit.
    pub fn held_out_value(&self, unit: &str) -> Option<String> {
        match unit {
            "participant" => Some(self.participant.clone()),
            "session" => Some(self.session.clone()),
            "run" => Some(format!("{}/{}", self.session, self.run)),
            "story" => self.field("story"),
            "sentence" => self.field("sentence").or_else(|| Some(self.text_key_sha256.clone())),
            "trial" => self.field("trial").or_else(|| Some(self.id.clone())),
            other => self.field(other), // a plugin splitter's unit: a grouping column
        }
    }
}

impl Manifest2 {
    /// The header against the protocol; each unit (unique id, a role, sha256s); the counts against the tallies,
    /// every role present; no value of the held-out unit, and none of `disjoint_on`'s key, in two roles.
    pub fn problems(&self, protocol: &Protocol) -> Vec<String> {
        let mut p = Vec::new();
        if crate::legacy::current(&self.schema) != MANIFEST_SCHEMA_2 {
            p.push(format!("schema {:?} is not {MANIFEST_SCHEMA_2:?}", self.schema));
        }
        if self.protocol != protocol.id {
            p.push(format!("protocol {:?} is not {:?}", self.protocol, protocol.id));
        }
        if !protocol.datasets.contains(&self.dataset) {
            p.push(format!("dataset {:?} is not one of the protocol's datasets", self.dataset));
        }
        if self.roles != protocol.roles {
            p.push(format!("roles {:?} are not the protocol's {:?}", self.roles, protocol.roles));
        }
        let mut ids = BTreeSet::new();
        let mut by_role: BTreeMap<String, usize> = ROLES.iter().map(|r| (r.to_string(), 0)).collect();
        let mut bad = Vec::new();
        for u in &self.units {
            if u.id.is_empty() || !ids.insert(u.id.as_str()) {
                bad.push(format!("unit id {:?} is empty or repeated", u.id));
            }
            if !ROLES.contains(&u.role.as_str()) {
                bad.push(format!("{}: role {:?} is not one of {}", u.id, u.role, ROLES.join(", ")));
            } else {
                *by_role.entry(u.role.clone()).or_default() += 1;
            }
            if u.participant.is_empty() {
                bad.push(format!("{}: no participant", u.id));
            }
            if !sha256_like(&u.label_sha256) || !sha256_like(&u.text_key_sha256) {
                bad.push(format!("{}: label_sha256 or text_key_sha256 is not a sha256", u.id));
            }
        }
        if let Some(first) = bad.first() {
            p.push(format!("{} unit problems, e.g. {first}", bad.len()));
        }
        if self.counts.units != self.units.len() {
            p.push(format!("counts.units {} is not the {} units listed", self.counts.units, self.units.len()));
        }
        if self.counts.by_role != by_role {
            p.push(format!("counts.by_role {:?} is not the tally {by_role:?}", self.counts.by_role));
        }
        for (r, n) in &by_role {
            if *n == 0 {
                p.push(format!("role {r} has no units"));
            }
        }
        let mut ex: BTreeMap<String, usize> = BTreeMap::new();
        for x in &self.excluded {
            if ids.contains(x.id.as_str()) {
                p.push(format!("{}: excluded but listed as a unit", x.id));
            }
            if x.reason.trim().is_empty() {
                p.push(format!("excluded {}: no reason", x.id));
            }
            *ex.entry(x.role.clone()).or_default() += 1;
        }
        let stated: BTreeMap<String, usize> =
            self.counts.excluded.iter().filter(|(_, n)| **n > 0).map(|(r, n)| (r.clone(), *n)).collect();
        if stated != ex {
            p.push(format!("counts.excluded {stated:?} is not the tally {ex:?}"));
        }
        let key = |what: &str, u: &Unit2| -> Option<String> {
            match what {
                "the held-out unit" => u.held_out_value(&protocol.held_out_unit),
                "the text key" => Some(u.text_key_sha256.clone()),
                _ => u.field("story"),
            }
        };
        let mut keys = vec!["the held-out unit"];
        match protocol.disjoint_on.as_deref() {
            Some("text") => keys.push("the text key"),
            Some("story") => keys.push("the story"),
            _ => {}
        }
        for what in keys {
            let mut roles: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
            for u in &self.units {
                if let Some(v) = key(what, u) {
                    roles.entry(v).or_default().insert(u.role.as_str());
                }
            }
            let shared = roles.values().filter(|r| r.len() > 1).count();
            if shared > 0 {
                p.push(format!("{shared} values of {what} are in more than one role"));
            }
        }
        p
    }
}

impl Protocol {
    /// A shared protocol's template: present in pipeline/protocols/templates/ with the sha256 the protocol names, so a
    /// reviewer reads the rules it was built with.
    pub fn template_problems(&self, repo: &Path) -> Vec<String> {
        let Some(t) = self.template.as_deref().filter(|_| self.scope() == "shared") else { return vec![] };
        let path = repo.join(TEMPLATES_DIR).join(format!("{t}.toml"));
        match std::fs::read(&path) {
            Err(_) => vec![format!("template {t:?} is not in {TEMPLATES_DIR}/")],
            Ok(b) if Some(sha256_hex(&b).as_str()) != self.template_sha256.as_deref() => {
                vec![format!("template_sha256 is not the sha256 of {TEMPLATES_DIR}/{t}.toml (the template changed)")]
            }
            Ok(_) => vec![],
        }
    }
}

/// Every <workspace>/protocols/local/*.toml: how many there are, and their problems, each prefixed by its path.
/// `synaptext check` reports them as warnings: they are the user's files, not the repository's.
pub fn check_local(dir: &Path, cfg: &Config) -> (usize, Vec<String>) {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
        .unwrap_or_default();
    files.sort();
    let mut out = Vec::new();
    for f in &files {
        let stem = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        match Protocol::load(f) {
            Err(e) => out.push(format!("{}: {e:#}", f.display())),
            Ok(pr) => {
                if pr.scope() != "local" {
                    out.push(format!("{}: scope {:?} is not local", f.display(), pr.scope()));
                }
                out.extend(pr.problems(dir, cfg, &stem).into_iter().map(|m| format!("{}: {m}", f.display())));
            }
        }
    }
    (files.len(), out)
}

/// What `synaptext protocol export` does with a local protocol (docs/protocols-local.md §3).
pub struct Export<'a> {
    pub repo: &'a Path,
    pub cfg: &'a Config,
    /// <workspace>: its protocols/local/ and datasets/local/ are read, never changed.
    pub workspace: &'a Path,
    /// `local:<name>@<v>`.
    pub id: &'a str,
    /// The dataset in pipeline/datasets/ whose fetch source gives the same recordings.
    pub dataset: &'a str,
    /// The shared protocol's name; the local one's when not given. Its version is the next free one.
    pub name: Option<&'a str>,
    pub dry_run: bool,
}

impl Export<'_> {
    /// Writes pipeline/protocols/<name>@<v>.toml and pipeline/protocols/splits/<name>@<v>.json (`scope = "shared"`),
    /// checked as `synaptext check` checks them. Refuses, writing nothing, when the local protocol has problems, its
    /// dataset is private or changed since the protocol was made, the dataset is not in pipeline/datasets/, or the
    /// shared files would have problems.
    pub fn run(&self) -> Result<serde_json::Value> {
        let Some(stem) = self.id.strip_prefix("local:") else {
            anyhow::bail!("{} is not a local protocol id (local:<name>@<version>; synaptext protocol list)", self.id)
        };
        let local_dir = self.workspace.join("protocols").join("local");
        let path = local_dir.join(format!("{stem}.toml"));
        if !path.is_file() {
            anyhow::bail!("no local protocol {} in {}", self.id, local_dir.display());
        }
        let pr = Protocol::load(&path)?;
        let found = pr.problems(&local_dir, self.cfg, stem);
        if pr.scope() != "local" || !found.is_empty() {
            anyhow::bail!("{} is not a valid local protocol: {}", self.id, found.join("; "));
        }
        let [local_ds] = &pr.datasets[..] else { anyhow::bail!("{}: exports one dataset at a time", self.id) };
        if !pr.plugins.is_empty() {
            let names: Vec<String> = pr.plugins.iter().map(PluginRef::label).collect();
            anyhow::bail!(
                "{} uses plugins ({}); a shared protocol uses built-in contributions only, so it stays local",
                self.id,
                names.join(", ")
            );
        }
        let dname = local_ds.trim_start_matches("local:");
        let card_path = self.workspace.join("datasets").join("local").join(dname).join("dataset.toml");
        let card: toml::Value = toml::from_str(
            &std::fs::read_to_string(&card_path).with_context(|| format!("reading {}", card_path.display()))?,
        )
        .with_context(|| format!("parsing {}", card_path.display()))?;
        let access = card.get("about").and_then(|a| a.get("access")).and_then(|a| a.as_str()).unwrap_or("");
        if access == "private" {
            anyhow::bail!(
                "{local_ds} is private (its card's [about] access): a protocol on it is not shared; change access \
                 only if the data may be fetched by others"
            );
        }
        let sha = card.get("content_sha256").and_then(|s| s.as_str()).unwrap_or("");
        let want = pr.dataset_sha256.as_ref().and_then(|m| m.get(local_ds)).map(String::as_str).unwrap_or("");
        if sha != want {
            anyhow::bail!("{local_ds} changed since {} was made (content_sha256 {sha}, not {want})", self.id);
        }
        if !self.cfg.datasets.contains_key(self.dataset) {
            anyhow::bail!(
                "dataset {:?} is not in pipeline/datasets/: add its fetch source there first, so others can get the \
                 recordings",
                self.dataset
            );
        }
        let name = self.name.unwrap_or_else(|| stem.split('@').next().unwrap_or(stem));
        let mut v = 1;
        while self.repo.join(DIR).join(format!("{name}@{v}.toml")).exists() {
            v += 1;
        }
        let id = format!("{name}@{v}");
        if !versioned(&id) {
            anyhow::bail!("{id:?} is not <name>@<version> (lower case, digits, - and _)");
        }
        // as the protocol names it (relative to pipeline/), and as the checkout holds it
        let manifest_rel = format!("{MANIFEST_DIR}/{id}.json");
        let manifest_path = format!("{SPLITS_DIR}/{id}.json");
        let local_manifest = local_dir.join(&pr.split.manifest);
        let mut m: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&local_manifest).with_context(|| format!("reading {}", local_manifest.display()))?,
        )?;
        m["protocol"] = id.clone().into();
        m["dataset"] = self.dataset.into();
        let mut bytes = serde_json::to_vec_pretty(&m)?;
        bytes.push(b'\n');
        let mut t: toml::Table = toml::from_str(&std::fs::read_to_string(&path)?)?;
        t.insert("id".into(), id.clone().into());
        t.insert("scope".into(), "shared".into());
        t.insert("datasets".into(), toml::Value::Array(vec![self.dataset.into()]));
        t.insert(
            "dataset_sha256".into(),
            toml::Value::Table([(self.dataset.to_string(), sha.into())].into_iter().collect()),
        );
        if let Some(toml::Value::Table(split)) = t.get_mut("split") {
            split.insert("manifest".into(), manifest_rel.clone().into());
            split.insert("sha256".into(), sha256_hex(&bytes).into());
        }
        let text = format!(
            "# A shared protocol, exported by `synaptext protocol export` from {} (docs/protocols-local.md). Locked: a change \
             is a new version.\n{}",
            self.id,
            toml::to_string(&t)?
        );
        let shared: Protocol = toml::from_str(&text).context("the exported protocol")?;
        let mut problems = shared.problems_with(self.repo, self.cfg, &id, Some(&bytes));
        problems.extend(shared.template_problems(self.repo));
        if !problems.is_empty() {
            anyhow::bail!("the exported {id} would have problems: {}", problems.join("; "));
        }
        let (toml_path, json_path) = (self.repo.join(DIR).join(format!("{id}.toml")), self.repo.join(&manifest_path));
        if json_path.exists() {
            anyhow::bail!("{manifest_path} exists already and no protocol names it; remove it first");
        }
        // pipeline/frozen.toml's keys are relative to pipeline/, as the manifest field is
        let toml_key = format!("protocols/{id}.toml");
        let mut frozen = Vec::new();
        if !self.dry_run {
            std::fs::create_dir_all(self.repo.join(SPLITS_DIR))?;
            std::fs::write(&json_path, &bytes)?;
            std::fs::write(&toml_path, text)?;
            // a versioned file is fixed once merged (docs/stability.md): the PR carries its frozen lines
            frozen = crate::frozen::add_files(self.repo, &[toml_key.as_str(), manifest_rel.as_str()])?;
        }
        Ok(serde_json::json!({
            "ok": true, "id": id, "from": self.id, "dataset": self.dataset, "access": access, "written": !self.dry_run,
            "frozen": frozen,
            "path": format!("{DIR}/{id}.toml"), "manifest": manifest_path, "units": m["counts"]["units"],
            "by_role": m["counts"]["by_role"],
        }))
    }
}

/// Loads every `pipeline/protocols/*.toml`. Returns the protocols that parse (by id) and the problems of all of them.
pub fn check_all(repo: &Path, cfg: &Config) -> (BTreeMap<String, Protocol>, Vec<String>) {
    let mut out = BTreeMap::new();
    let mut err = Vec::new();
    let dir = repo.join(DIR);
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
        .unwrap_or_default();
    files.sort();
    let mut referenced = BTreeSet::new();
    for f in &files {
        let rel = f.strip_prefix(repo).unwrap_or(f).display().to_string();
        let stem = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        match Protocol::load(f) {
            Err(e) => err.push(format!("{rel}: {e:#}")),
            Ok(pr) => {
                err.extend(pr.problems(repo, cfg, &stem).into_iter().map(|m| format!("{rel}: {m}")));
                err.extend(pr.template_problems(repo).into_iter().map(|m| format!("{rel}: {m}")));
                referenced.insert(pr.split.manifest.clone());
                out.insert(pr.id.clone(), pr);
            }
        }
    }
    if let Ok(rd) = std::fs::read_dir(repo.join(SPLITS_DIR)) {
        let mut extra: Vec<String> = rd
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| !referenced.contains(&format!("{MANIFEST_DIR}/{name}")) && name != ".DS_Store")
            .map(|name| format!("{SPLITS_DIR}/{name}"))
            .collect();
        extra.sort();
        err.extend(extra.into_iter().map(|rel| format!("{rel}: no protocol names this split manifest")));
    }
    (out, err)
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// `<name>@<version>`: lower-case name, digits, `-` and `_`; a positive version.
pub fn versioned(id: &str) -> bool {
    match id.split_once('@') {
        Some((n, v)) => {
            !n.is_empty()
                && n.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
                && v.parse::<u32>().is_ok_and(|v| v > 0)
        }
        None => false,
    }
}

/// `<metric>.<implementation>@<version>`, e.g. `bleu1.torchmetrics_word@1`.
/// A plugin's name without its `<plugin>:` prefix (docs/plugins.md); a built-in name as it is.
fn unprefixed(n: &str) -> &str {
    match n.split_once(':') {
        Some((plugin, rest))
            if !plugin.is_empty()
                && plugin.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-') =>
        {
            rest
        }
        _ => n,
    }
}

fn metric_key(k: &str) -> bool {
    k.split_once('.').is_some_and(|(m, rest)| name(m) && versioned(rest))
}

pub fn name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn relative(p: &str) -> bool {
    !p.is_empty() && !p.starts_with('/') && !p.split('/').any(|c| c == ".." || c.is_empty())
}

fn sha256_like(s: &str) -> bool {
    s.len() == 64 && s.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::report::testutil::{fixture, Fixture};

    pub const EXPS: &str = r#"
[[experiment]]
id = "E2.2"
title = "Wang"
family = "fam"
env = "core"
module = "families.fam.run"
procs = 1
datasets = ["zuco1"]
status = "planned"

[[experiment]]
id = "E2.5"
title = "controls"
family = "fam"
env = "core"
module = "families.fam.run"
procs = 1
datasets = ["zuco1"]
status = "planned"
"#;
    pub const DS: &str =
        "name = \"zuco1\"\ndescription = \"ZuCo 1.0, 31 GB\"\nlicense = \"CC BY 4.0\"\ndest = \"zuco\"\n\
                          [[source]]\nkind = \"osf\"\nnode = \"q3zws\"\nfolder = \"f\"\n";
    pub const ID: &str = "zuco1-srnrtsr-disjoint@1";

    /// A protocol whose manifest sha256 is filled in by `write`.
    pub const PROTOCOL: &str = r#"
id = "zuco1-srnrtsr-disjoint@1"
datasets = ["zuco1"]
view = "zuco/derived/wang_disjoint"
held_out_unit = "sentence, disjoint across tasks"
decoding = "autoregressive"
attestation = "ids"

[split]
manifest = "protocols/splits/zuco1-srnrtsr-disjoint@1.json"
sha256 = "SHA"

[roles]
train = "train"
val = "dev"
test = "test"

[labels]
source = "view"
key = "id"
text = "content"

[metrics]
headline = "bleu1.torchmetrics_word@1"
primary = ["bleu1.torchmetrics_word@1"]
report = ["wer.jiwer@1"]

[controls]
required = ["zero", "shuffled"]

[compare]
unit = "sample"
test = "swap"
n = 10000
alpha = 0.05
correction = "holm"
seeds_min = 3
brain_specific = ["zero", "shuffled"]
per_participant = "bh"

[drift]
experiment = "E2.5"
tolerance_points = 2.0
metric = { "bleu1.torchmetrics_word@1" = "bleu1" }
cells = { wang_bart = "wang_{input}_{decoding}" }
"#;

    fn h(c: char) -> String {
        std::iter::repeat_n(c, 64).collect()
    }

    /// A manifest of four units of one task with ten slots (train 0-7, val 8, test 9): two train, one val, one test,
    /// each with its own text.
    pub fn manifest() -> serde_json::Value {
        let u = |id: &str, role: &str, t: char| {
            serde_json::json!({"id": id, "participant": "ZAB", "role": role, "label_sha256": h(t),
                               "text_key_sha256": h(t)})
        };
        serde_json::json!({
            "schema": MANIFEST_SCHEMA, "protocol": ID, "dataset": "zuco1",
            "roles": {"train": "train", "val": "dev", "test": "test"},
            "source": {"tasks": {"task1-SR": {"n_slots": 10, "slots": {"train": [0, 8], "val": [8, 9], "test": [9, 10]}}}},
            "counts": {"units": 4, "by_role": {"train": 2, "val": 1, "test": 1},
                       "by_task": {"task1-SR": {"train": 2, "val": 1, "test": 1}},
                       "excluded": {"train": 0, "val": 0, "test": 0}},
            "units": [u("zuco1/task1-SR/0000/ZAB", "train", 'a'), u("zuco1/task1-SR/0001/ZAB", "train", 'b'),
                      u("zuco1/task1-SR/0008/ZAB", "val", 'c'), u("zuco1/task1-SR/0009/ZAB", "test", 'd')],
        })
    }

    /// Writes the protocol (with `edit` applied to its text) and the manifest into the fixture, the sha256 filled in.
    pub fn write(f: &Fixture, protocol: &str, manifest: &serde_json::Value) {
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join(SPLITS_DIR)).unwrap();
        let text = serde_json::to_string_pretty(manifest).unwrap();
        std::fs::write(repo.join(SPLITS_DIR).join(format!("{ID}.json")), &text).unwrap();
        let body = protocol.replace("\"SHA\"", &format!("{:?}", sha256_hex(text.as_bytes())));
        std::fs::write(repo.join(DIR).join(format!("{ID}.toml")), body).unwrap();
    }

    /// The two experiments, the dataset, and `protocol` with the four-unit manifest.
    pub fn fixture_with_protocol(protocol: &str) -> Fixture {
        let f = fixture(EXPS, &[("zuco1", DS)]);
        write(&f, protocol, &manifest());
        f
    }

    fn setup() -> Fixture {
        fixture_with_protocol(PROTOCOL)
    }

    fn problems(f: &Fixture) -> Vec<String> {
        check_all(&f.paths.repo, &f.cfg).1
    }

    #[test]
    fn a_valid_protocol_and_manifest_pass() {
        let f = setup();
        let (got, err) = check_all(&f.paths.repo, &f.cfg);
        assert!(err.is_empty(), "{err:?}");
        assert_eq!(got.keys().collect::<Vec<_>>(), [ID]);
        assert_eq!(got[ID].compare.brain_specific, ["zero", "shuffled"]);
    }

    #[test]
    fn a_new_version_may_keep_the_split_manifest_of_an_earlier_one() {
        let f = setup();
        let sha = sha256_hex(&std::fs::read(f.paths.repo.join(SPLITS_DIR).join(format!("{ID}.json"))).unwrap());
        let body = PROTOCOL.replace("\"SHA\"", &format!("{sha:?}")).replace("unit = \"sample\"", "unit = \"text\"");
        let write_as = |id: &str, body: &str| {
            let text = body.replacen(&format!("id = \"{ID}\""), &format!("id = \"{id}\""), 1);
            std::fs::write(f.paths.repo.join(DIR).join(format!("{id}.toml")), &text).unwrap();
            toml::from_str::<Protocol>(&text).unwrap()
        };
        let v2 = write_as("zuco1-srnrtsr-disjoint@2", &body);
        assert_eq!((v2.earlier_manifest(), v2.compare.unit.as_str()), (Some(ID), "text"));
        assert_eq!(problems(&f), Vec::<String>::new());
        assert_eq!(toml::from_str::<Protocol>(PROTOCOL).unwrap().earlier_manifest(), None, "its own");

        // another protocol's manifest, or a later version's, is refused
        std::fs::remove_file(f.paths.repo.join(DIR).join("zuco1-srnrtsr-disjoint@2.toml")).unwrap();
        for (id, manifest) in [("zuco1-other@2", ID), ("zuco1-srnrtsr-disjoint@3", "zuco1-srnrtsr-disjoint@4")] {
            let p = write_as(id, &body.replace(&format!("splits/{ID}.json"), &format!("splits/{manifest}.json")));
            assert_eq!(p.earlier_manifest(), None);
            assert!(problems(&f).iter().any(|m| m.contains("or an earlier version's")), "{id}: {:?}", problems(&f));
            std::fs::remove_file(f.paths.repo.join(DIR).join(format!("{id}.toml"))).unwrap();
        }
    }

    #[test]
    fn each_protocol_rule_fails_alone() {
        let cases: &[(&str, &str, &str)] = &[
            ("brain_specific = [\"zero\", \"shuffled\"]", "brain_specific = []", "compare.brain_specific is empty"),
            ("brain_specific = [\"zero\", \"shuffled\"]", "brain_specific = [\"noise\"]", "\"noise\" is not in"),
            ("seeds_min = 3", "seeds_min = 1", "seeds_min 1 must be at least 2"),
            ("decoding = \"autoregressive\"", "decoding = \"teacher_forced\"", "is not one of autoregressive, classify"),
            ("decoding = \"autoregressive\"\n", "decoding = \"autoregressive\"\ninput = \"zero\"\n", "input \"zero\" must be"),
            ("decoding = \"autoregressive\"\n", "decoding = \"autoregressive\"\ninput = \"MEG\"\n", "input \"MEG\" must be"),
            ("attestation = \"ids\"", "attestation = \"some\"", "attestation \"some\""),
            ("headline = \"bleu1.torchmetrics_word@1\"", "headline = \"wer.jiwer@1\"", "not one of metrics.primary"),
            ("report = [\"wer.jiwer@1\"]", "report = [\"wer\"]", "\"wer\" is not <metric>"),
            ("report = [\"wer.jiwer@1\"]", "report = [\"bleu1.torchmetrics_word@1\"]", "listed twice"),
            ("datasets = [\"zuco1\"]", "datasets = [\"zuco9\"]", "\"zuco9\" is not in pipeline/datasets/"),
            ("view = \"zuco/derived/wang_disjoint\"", "view = \"../x\"", "relative path"),
            ("val = \"dev\"\n", "", "roles must be exactly"),
            ("source = \"view\"", "source = \"variant\"", "labels.source"),
            ("alpha = 0.05", "alpha = 1.5", "between 0 and 1"),
            ("test = \"swap\"", "test = \"t\"", "compare.test \"t\""),
            ("unit = \"sample\"", "unit = \"reader\"", "compare.unit \"reader\""),
            ("required = [\"zero\", \"shuffled\"]", "required = []", "controls.required is empty"),
            ("held_out_unit = \"sentence, disjoint across tasks\"", "held_out_unit = \"\"", "held_out_unit is empty"),
            ("text = \"content\"", "text = \" \"", "labels.text is empty"),
            ("required = [\"zero\", \"shuffled\"]\n", "required = [\"zero\", \"shuffled\"]\nnull = { kind = \"x\", within = \"participant\", n = 1000 }\n",
             "controls.null.kind \"x\""),
            ("required = [\"zero\", \"shuffled\"]\n", "required = [\"zero\", \"shuffled\"]\nnull = { kind = \"pairing_derangement\", within = \"participant\", n = 10 }\n",
             "controls.null.n 10"),
            ("experiment = \"E2.5\"", "experiment = \"E9.9\"", "drift.experiment \"E9.9\""),
            ("tolerance_points = 2.0", "tolerance_points = 0.0", "positive number"),
            ("wang_{input}_{decoding}", "wang_{input}", "needs both {input} and {decoding}"),
            ("wang_{input}_{decoding}", "", "needs both {input} and {decoding}"),
            ("id = \"zuco1-srnrtsr-disjoint@1\"", "id = \"zuco1-other@1\"", "is not the file name"),
            ("decoding = \"autoregressive\"\n", "decoding = \"autoregressive\"\nextra = 1\n", "unknown field"),
            ("[split]", "[exclude]\nreason = \" \"\nunits = [\"a\"]\n\n[split]", "exclude.reason is empty"),
            ("[split]", "[exclude]\nreason = \"r\"\nunits = []\n\n[split]", "exclude.units is empty"),
            ("[split]", "[exclude]\nreason = \"r\"\nunits = [\"a\", \"a\"]\n\n[split]", "\"a\" is empty or repeated"),
            ("id = \"zuco1-srnrtsr-disjoint@1\"", "id = \"zuco1-srnrtsr-disjoint\"", "is not <name>@<version>"),
            ("id = \"zuco1-srnrtsr-disjoint@1\"", "id = \"zuco1-srnrtsr-disjoint@0\"", "is not <name>@<version>"),
            ("id = \"zuco1-srnrtsr-disjoint@1\"", "id = \"ZuCo1@1\"", "is not <name>@<version>"),
            ("datasets = [\"zuco1\"]", "datasets = []", "datasets is empty"),
            ("required = [\"zero\", \"shuffled\"]\n", "required = [\"zero\", \"shuffled\"]\nnull = { kind = \"pairing_derangement\", within = \"Participant\", n = 1000 }\n",
             "controls.null.within \"Participant\""),
            ("required = [\"zero\", \"shuffled\"]", "required = [\"zero\", \"shuffled\", \"Noise\"]", "control \"Noise\" is not a lower-case name"),
            ("key = \"id\"", "key = \"slot\"", "labels.key \"slot\""),
            ("primary = [\"bleu1.torchmetrics_word@1\"]", "primary = []", "metrics.primary is empty"),
            ("n = 10000", "n = 999", "compare.n 999 must be at least 1000"),
            ("correction = \"holm\"", "correction = \"none\"", "compare.correction \"none\""),
            ("per_participant = \"bh\"", "per_participant = \"holm\"", "compare.per_participant \"holm\""),
            ("metric = { \"bleu1.torchmetrics_word@1\" = \"bleu1\" }", "metric = { \"cer.jiwer@1\" = \"cer\" }", "drift.metric \"cer.jiwer@1\""),
            ("protocols/splits/zuco1-srnrtsr-disjoint@1.json", "protocols/other/zuco1-srnrtsr-disjoint@1.json", "split.manifest \"protocols/other/"),
            ("decoding = \"autoregressive\"\n", "decoding = \"autoregressive\"\nscope = \"open\"\n", "scope \"open\" is not one of"),
            ("decoding = \"autoregressive\"\n", "decoding = \"autoregressive\"\ndisjoint_on = \"author\"\n", "disjoint_on \"author\" is not one of"),
        ];
        for (from, to, needle) in cases {
            let f = fixture(EXPS, &[("zuco1", DS)]);
            assert!(PROTOCOL.contains(from), "{from}");
            write(&f, &PROTOCOL.replacen(from, to, 1), &manifest());
            let p = problems(&f);
            assert!(p.iter().any(|m| m.contains(needle)), "{to:?}: want {needle:?} in {p:?}");
        }
    }

    #[test]
    fn a_classifier_protocol_names_its_real_input() {
        let f = fixture(EXPS, &[("zuco1", DS)]);
        let text =
            PROTOCOL.replacen("decoding = \"autoregressive\"\n", "decoding = \"classify\"\ninput = \"meg\"\n", 1);
        write(&f, &text, &manifest());
        assert_eq!(problems(&f), Vec::<String>::new());
        let p: Protocol = toml::from_str(&text).unwrap();
        assert_eq!((p.decoding.as_str(), p.real_input()), ("classify", "meg"));
        let p: Protocol = toml::from_str(PROTOCOL).unwrap();
        assert_eq!(p.real_input(), "eeg");
    }

    #[test]
    fn each_manifest_rule_fails_alone() {
        type Edit = fn(&mut serde_json::Value);
        let cases: &[(Edit, &str)] = &[
            (|m| m["units"][1]["id"] = m["units"][0]["id"].clone(), "is empty or repeated"),
            (|m| m["units"][3]["text_key_sha256"] = m["units"][0]["text_key_sha256"].clone(), "texts are in two roles"),
            (|m| m["units"][3]["role"] = "dev".into(), "role \"dev\" is not one of"),
            (|m| m["units"][2]["role"] = "train".into(), "no unit has role val"),
            (|m| m["units"][0]["label_sha256"] = "x".into(), "label_sha256 is not a sha256"),
            (|m| m["units"][0]["participant"] = "".into(), "no participant"),
            (|m| m["counts"]["units"] = 5.into(), "counts.units 5 but 4"),
            (|m| m["counts"]["by_role"]["test"] = 2.into(), "counts.by_role.test Some(2) but 1"),
            (|m| m["protocol"] = "other@1".into(), "protocol \"other@1\" is not"),
            (|m| m["roles"]["val"] = "val".into(), "are not the protocol's"),
            (|m| m["schema"] = "x".into(), "schema \"x\""),
            (
                |m| _ = m["units"][0].as_object_mut().unwrap().remove("text_key_sha256"),
                "missing field `text_key_sha256`",
            ),
            (|m| m["units"][0]["text_key_sha256"] = "x".into(), "text_key_sha256 is not a sha256"),
            (|m| m["dataset"] = "zuco2".into(), "dataset \"zuco2\" is not one of the protocol's datasets"),
            (|m| m["units"][0]["id"] = "zuco1/task1-SR/0/ZAB".into(), "is not <dataset>/<task>/<slot: four digits>"),
            (|m| m["units"][0]["id"] = "zuco2/task1-SR/0000/ZAB".into(), "dataset \"zuco2\" is not the manifest's"),
            (|m| m["units"][0]["participant"] = "ZDM".into(), "participant \"ZDM\" is not the id's subject"),
            (|m| m["units"][0]["id"] = "zuco1/task9-X/0000/ZAB".into(), "task \"task9-X\" is not in source.tasks"),
            (
                |m| m["units"][3]["id"] = "zuco1/task1-SR/0005/ZAB".into(),
                "slot 5 is outside source.tasks.task1-SR.slots.test [9, 10)",
            ),
            (
                |m| m["excluded"] = serde_json::json!([{"id": "zuco1/task1-SR/0008/ZDM", "role": "train"}]),
                "task1-SR slot 8 has two roles (val, train)",
            ),
            (|m| m["source"]["tasks"] = serde_json::json!({}), "source.tasks is empty"),
            (
                |m| _ = m["source"]["tasks"]["task1-SR"]["slots"].as_object_mut().unwrap().remove("val"),
                "source.tasks.task1-SR.slots has roles",
            ),
            (
                |m| m["source"]["tasks"]["task1-SR"]["slots"]["test"] = serde_json::json!([9, 11]),
                "slots.test [9, 11) ends past the task's 10 slots",
            ),
            (
                |m| m["source"]["tasks"]["task1-SR"]["slots"]["val"] = serde_json::json!([9, 8]),
                "slots.val [9, 8) is inverted",
            ),
            (
                |m| m["source"]["tasks"]["task1-SR"]["slots"]["train"] = serde_json::json!([0, 9]),
                "overlap: a slot in two roles",
            ),
            (|m| m["counts"]["by_task"]["task1-SR"]["test"] = 2.into(), "counts.by_task"),
            (|m| m["counts"]["excluded"]["val"] = 1.into(), "counts.excluded"),
        ];
        for (edit, needle) in cases {
            let f = fixture(EXPS, &[("zuco1", DS)]);
            let mut m = manifest();
            edit(&mut m);
            write(&f, PROTOCOL, &m);
            let p = problems(&f);
            assert!(p.iter().any(|x| x.contains(needle)), "want {needle:?} in {p:?}");
        }
    }

    /// Five unit problems are written out, the rest counted.
    #[test]
    fn many_unit_problems_are_counted_not_listed() {
        for (n, more) in [(5, None), (7, Some("... and 2 more unit problems"))] {
            let f = fixture(EXPS, &[("zuco1", DS)]);
            let mut m = manifest();
            // each unit past the first repeats its id, so it is one problem
            let unit = m["units"][0].clone();
            m["units"].as_array_mut().unwrap().extend(std::iter::repeat_n(unit, n));
            write(&f, PROTOCOL, &m);
            let p = problems(&f);
            assert_eq!(p.iter().filter(|x| x.contains("is empty or repeated")).count(), 5, "{p:?}");
            assert_eq!(p.iter().any(|x| x.contains("more unit problems")), more.is_some(), "{p:?}");
            assert!(more.is_none_or(|want| p.iter().any(|x| x.contains(want))), "{p:?}");
        }
    }

    /// A protocol that excludes units: the manifest lists exactly those, with the role their slot would have had, and
    /// none of them among its units.
    #[test]
    fn excluded_units_match_the_protocol_and_are_not_units() {
        let excl = "[exclude]\nreason = \"a participant's labels are another slot's sentence\"\n\
                    units = [\"zuco1/task1-SR/0002/ZAB\", \"zuco1/task1-SR/0008/ZDM\"]\n\n[split]";
        let protocol = PROTOCOL.replacen("[split]", excl, 1);
        let with = |m: &mut serde_json::Value| {
            m["excluded"] = serde_json::json!([{"id": "zuco1/task1-SR/0002/ZAB", "role": "train"},
                                               {"id": "zuco1/task1-SR/0008/ZDM", "role": "val"}]);
            m["counts"]["excluded"] = serde_json::json!({"train": 1, "val": 1, "test": 0});
        };
        let f = fixture(EXPS, &[("zuco1", DS)]);
        let mut m = manifest();
        with(&mut m);
        write(&f, &protocol, &m);
        assert!(problems(&f).is_empty(), "{:?}", problems(&f));
        assert_eq!(check_all(&f.paths.repo, &f.cfg).0[ID].exclude.as_ref().unwrap().units.len(), 2);

        type Edit = fn(&mut serde_json::Value);
        let cases: &[(Edit, &str)] = &[
            (|m| m["excluded"].as_array_mut().unwrap().truncate(1), "excluded lacks 1 of the protocol's exclude.units"),
            (
                |m| m["excluded"][1]["id"] = "zuco1/task1-SR/0009/ZDM".into(),
                "excluded has 1 units the protocol does not",
            ),
            (|m| m["excluded"][1]["role"] = "dev".into(), "role \"dev\" is not one of"),
            (|m| m["excluded"][0]["id"] = m["excluded"][1]["id"].clone(), "excluded lists a unit twice"),
            (
                |m| m["excluded"][1]["role"] = "train".into(),
                "zuco1/task1-SR/0008/ZDM: slot 8 is outside source.tasks.task1-SR.slots.train [0, 8)",
            ),
            (|m| m["excluded"][0]["id"] = "x".into(), "\"x\" is not <dataset>/<task>/<slot: four digits>/<subject>"),
            (|m| m["counts"]["excluded"]["train"] = 0.into(), "counts.excluded"),
        ];
        for (edit, needle) in cases {
            let f = fixture(EXPS, &[("zuco1", DS)]);
            let mut m = manifest();
            with(&mut m);
            edit(&mut m);
            write(&f, &protocol, &m);
            let p = problems(&f);
            assert!(p.iter().any(|x| x.contains(needle)), "want {needle:?} in {p:?}");
        }

        // An excluded id that is still listed as a unit.
        let f = fixture(EXPS, &[("zuco1", DS)]);
        let mut m = manifest();
        m["excluded"] = serde_json::json!([{"id": "zuco1/task1-SR/0000/ZAB", "role": "train"},
                                           {"id": "zuco1/task1-SR/0008/ZDM", "role": "val"}]);
        write(&f, &protocol.replace("0002/ZAB", "0000/ZAB"), &m);
        assert!(problems(&f).iter().any(|x| x.contains("zuco1/task1-SR/0000/ZAB: excluded but listed as a unit")));

        // A manifest that excludes units under a protocol that excludes none.
        let f = fixture(EXPS, &[("zuco1", DS)]);
        let mut m = manifest();
        with(&mut m);
        write(&f, PROTOCOL, &m);
        assert!(problems(&f).iter().any(|x| x.contains("excluded has 2 units the protocol does not exclude")));
    }

    #[test]
    fn a_manifest_that_is_not_the_pinned_one_or_not_named_fails() {
        let f = setup();
        let path = f.paths.repo.join(SPLITS_DIR).join(format!("{ID}.json"));
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push('\n');
        std::fs::write(&path, text).unwrap();
        assert!(problems(&f).iter().any(|m| m.contains("split.sha256") && m.contains("is not the sha256")));

        // the pinned bytes, but not a manifest
        for (body, needle) in
            [("{", "EOF while parsing"), ("[]", "invalid length 0"), ("{\"schema\": 1}", "expected a string")]
        {
            let f = setup();
            std::fs::write(f.paths.repo.join(SPLITS_DIR).join(format!("{ID}.json")), body).unwrap();
            let pinned = PROTOCOL.replace("\"SHA\"", &format!("{:?}", sha256_hex(body.as_bytes())));
            std::fs::write(f.paths.repo.join(DIR).join(format!("{ID}.toml")), pinned).unwrap();
            let p = problems(&f);
            assert!(p.iter().any(|m| m.contains("disjoint@1.json: ") && m.contains(needle)), "{body}: {p:?}");
        }

        let f = setup();
        std::fs::write(f.paths.repo.join(SPLITS_DIR).join("other@1.json"), "{}").unwrap();
        assert!(problems(&f).iter().any(|m| m.contains("other@1.json: no protocol names this split manifest")));

        let f = setup();
        std::fs::remove_file(f.paths.repo.join(SPLITS_DIR).join(format!("{ID}.json"))).unwrap();
        assert!(problems(&f)
            .iter()
            .any(|m| m.starts_with("pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml: split.manifest")));
    }

    #[test]
    fn no_protocols_directory_is_no_problem() {
        let f = fixture(EXPS, &[("zuco1", DS)]);
        assert_eq!(check_all(&f.paths.repo, &f.cfg).0.len(), 0);
        assert!(problems(&f).is_empty());
    }

    #[test]
    fn names_and_versions() {
        assert!(versioned("zuco1-srnrtsr-disjoint@1") && !versioned("zuco1@0") && !versioned("Zuco@1"));
        assert!(metric_key("bleu1.torchmetrics_word@1") && !metric_key("bleu1@1") && !metric_key("BLEU.x@1"));
    }

    // ---- local and shared protocols (synaptext protocol new / export, docs/protocols-local.md)

    const HEX: [&str; 3] = [
        "1111111111111111111111111111111111111111111111111111111111111111",
        "2222222222222222222222222222222222222222222222222222222222222222",
        "3333333333333333333333333333333333333333333333333333333333333333",
    ];

    /// One unit per role, held out by session; `text` gives each unit's text key (index into HEX).
    fn manifest2(protocol: &str, text: [usize; 3]) -> Vec<u8> {
        let units: Vec<serde_json::Value> = ["train", "val", "test"]
            .iter()
            .enumerate()
            .map(|(i, r)| {
                serde_json::json!({"id": format!("rd/p01/ses-{i}/run-1/00000{i}"), "participant": "p01",
                    "session": format!("ses-{i}"), "run": "run-1", "role": r, "label_sha256": HEX[i],
                    "text_key_sha256": HEX[text[i]]})
            })
            .collect();
        let m = serde_json::json!({"schema": MANIFEST_SCHEMA_2, "protocol": protocol, "dataset": "local:rd",
            "roles": {"train": "train", "val": "val", "test": "test"},
            "counts": {"units": 3, "by_role": {"train": 1, "val": 1, "test": 1}, "excluded": {}},
            "excluded": [], "units": units});
        serde_json::to_vec_pretty(&m).unwrap()
    }

    fn local_toml(man_sha: &str, tpl_sha: &str) -> String {
        format!(
            r#"id = "local:rd-session@1"
scope = "local"
template = "sentences-generation@1"
template_sha256 = "{tpl_sha}"
datasets = ["local:rd"]
dataset_sha256 = {{ "local:rd" = "{}" }}
view = "{{method_view}}"
held_out_unit = "session"
disjoint_on = "text"
decoding = "autoregressive"
attestation = "ids"
[split]
manifest = "splits/rd-session@1.json"
sha256 = "{man_sha}"
splitter = "session@1"
[roles]
train = "train"
val = "val"
test = "test"
[labels]
source = "dataset"
key = "id"
text = "the label store of local:rd"
[metrics]
headline = "bleu1.torchmetrics_word@1"
primary = ["bleu1.torchmetrics_word@1"]
[controls]
required = ["noise", "shuffled"]
[compare]
unit = "sample"
test = "swap"
n = 10000
alpha = 0.05
correction = "holm"
seeds_min = 3
brain_specific = ["noise", "shuffled"]
per_participant = "bh"
"#,
            HEX[2]
        )
    }

    /// A checkout with the template, and a workspace with dataset local:rd (`access`) and protocol local:rd-session@1.
    fn local_setup(access: &str, text: [usize; 3]) -> (Fixture, std::path::PathBuf) {
        let f = fixture(EXPS, &[("zuco1", DS)]);
        let tpl = f.paths.repo.join(TEMPLATES_DIR);
        std::fs::create_dir_all(&tpl).unwrap();
        std::fs::write(tpl.join("sentences-generation@1.toml"), "id = \"sentences-generation@1\"\n").unwrap();
        let tpl_sha = sha256_hex(b"id = \"sentences-generation@1\"\n");
        let ws = f.paths.repo.parent().unwrap().join("ws");
        let card = ws.join("datasets/local/rd");
        std::fs::create_dir_all(&card).unwrap();
        std::fs::write(
            card.join("dataset.toml"),
            format!("content_sha256 = \"{}\"\n[about]\naccess = \"{access}\"\n", HEX[2]),
        )
        .unwrap();
        let local = ws.join("protocols/local");
        std::fs::create_dir_all(local.join("splits")).unwrap();
        let m = manifest2("local:rd-session@1", text);
        std::fs::write(local.join("splits/rd-session@1.json"), &m).unwrap();
        std::fs::write(local.join("rd-session@1.toml"), local_toml(&sha256_hex(&m), &tpl_sha)).unwrap();
        (f, ws)
    }

    fn export<'a>(f: &'a Fixture, ws: &'a Path, dataset: &'a str) -> Export<'a> {
        Export {
            repo: &f.paths.repo,
            cfg: &f.cfg,
            workspace: ws,
            id: "local:rd-session@1",
            dataset,
            name: None,
            dry_run: false,
        }
    }

    #[test]
    fn a_local_protocol_is_checked_and_a_leak_of_its_key_is_named() {
        let (f, ws) = local_setup("public", [0, 1, 2]);
        let local = ws.join("protocols/local");
        assert_eq!(check_local(&local, &f.cfg), (1, vec![]));
        // The same text in train and test: the manifest's own check names it.
        let (f, ws) = local_setup("public", [0, 1, 0]);
        let (_, w) = check_local(&ws.join("protocols/local"), &f.cfg);
        assert!(w.iter().any(|m| m.contains("1 values of the text key are in more than one role")), "{w:?}");
        // A local protocol without its template's sha256, or naming a public dataset: refused.
        let text = std::fs::read_to_string(local.join("rd-session@1.toml")).unwrap();
        let bad =
            text.replace("template_sha256 = ", "# ").replace("datasets = [\"local:rd\"]", "datasets = [\"zuco1\"]");
        let p: Protocol = toml::from_str(&bad).unwrap();
        let found = p.problems(&local, &f.cfg, "rd-session@1").join("\n");
        assert!(found.contains("template_sha256 is missing") && found.contains("is not local:<name>"), "{found}");
    }

    /// The rules of a `/2` manifest, each broken alone.
    #[test]
    fn each_rule_of_a_local_manifest_fails_alone() {
        type Edit = fn(&mut serde_json::Value);
        let text = local_toml(HEX[0], HEX[1]);
        let protocol: Protocol = toml::from_str(&text).unwrap();
        let story: Protocol =
            toml::from_str(&text.replace("disjoint_on = \"text\"", "disjoint_on = \"story\"")).unwrap();
        let found = |p: &Protocol, edit: Edit| {
            let mut m: serde_json::Value = serde_json::from_slice(&manifest2(&protocol.id, [0, 1, 2])).unwrap();
            edit(&mut m);
            serde_json::from_value::<Manifest2>(m).unwrap().problems(p)
        };
        // as `synaptext protocol new` writes one, with an item it left out
        let excluded: Edit = |m| {
            m["excluded"] =
                serde_json::json!([{"id": "rd/p01/ses-0/run-1/000009", "role": "val", "reason": "no text"}]);
            m["counts"]["excluded"] = serde_json::json!({"train": 0, "val": 1});
        };
        assert_eq!(found(&protocol, |_| {}), Vec::<String>::new());
        assert_eq!(found(&protocol, excluded), Vec::<String>::new());
        let cases: &[(Edit, &str)] = &[
            (|m| m["schema"] = "synaptext.split_manifest/9".into(), "is not \"synaptext.split_manifest/2\""),
            (|m| m["protocol"] = "local:x@1".into(), "protocol \"local:x@1\" is not \"local:rd-session@1\""),
            (|m| m["dataset"] = "local:x".into(), "dataset \"local:x\" is not one of the protocol's datasets"),
            (|m| m["roles"]["val"] = "dev".into(), "are not the protocol's"),
            (|m| m["units"][1]["id"] = m["units"][0]["id"].clone(), "1 unit problems, e.g. unit id"),
            (|m| m["units"][0]["id"] = "".into(), "unit id \"\" is empty or repeated"),
            (|m| m["units"][0]["role"] = "dev".into(), "role \"dev\" is not one of"),
            (|m| m["units"][0]["participant"] = "".into(), ": no participant"),
            (|m| m["units"][0]["label_sha256"] = "abc".into(), "label_sha256 or text_key_sha256 is not a sha256"),
            (|m| m["units"][0]["text_key_sha256"] = "abc".into(), "label_sha256 or text_key_sha256 is not a sha256"),
            (|m| m["counts"]["units"] = 4.into(), "counts.units 4 is not the 3 units listed"),
            (|m| m["counts"]["by_role"]["val"] = 2.into(), "counts.by_role"),
            (|m| m["units"][1]["role"] = "train".into(), "role val has no units"),
            (|m| m["counts"]["excluded"]["val"] = 1.into(), "counts.excluded {\"val\": 1} is not the tally {}"),
            (|m| m["units"][1]["session"] = "ses-0".into(), "1 values of the held-out unit are in more than one role"),
            (
                |m| {
                    let id = m["units"][0]["id"].clone();
                    m["excluded"] = serde_json::json!([{"id": id, "role": "train", "reason": "no text"}]);
                },
                "excluded but listed as a unit",
            ),
            (
                |m| m["excluded"] = serde_json::json!([{"id": "rd/p01/ses-0/run-1/000009", "role": "val"}]),
                "excluded rd/p01/ses-0/run-1/000009: no reason",
            ),
        ];
        for (edit, needle) in cases {
            let p = found(&protocol, *edit);
            assert!(p.iter().any(|x| x.contains(needle)), "want {needle:?} in {p:?}");
        }
        let one_story: Edit = |m| (0..3).for_each(|i| m["units"][i]["story"] = "s1".into());
        assert_eq!(found(&protocol, one_story), Vec::<String>::new(), "this protocol keeps texts apart, not stories");
        let p = found(&story, one_story);
        assert_eq!(p, ["1 values of the story are in more than one role"]);
    }

    /// A file in protocols/local/ that does not read, or is not a local protocol, is named.
    #[test]
    fn a_file_that_is_no_local_protocol_is_named() {
        let (f, ws) = local_setup("public", [0, 1, 2]);
        let local = ws.join("protocols/local");
        let path = local.join("rd-session@1.toml");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace("scope = \"local\"", "scope = \"shared\"")).unwrap();
        std::fs::write(local.join("broken@1.toml"), "id = ").unwrap();
        let (n, w) = check_local(&local, &f.cfg);
        assert_eq!(n, 2);
        assert!(w.iter().any(|m| m.contains("rd-session@1.toml: scope \"shared\" is not local")), "{w:?}");
        assert!(w[0].contains("broken@1.toml: "), "{w:?}");
    }

    /// A local or shared protocol says where it comes from: its template, the dataset's sha256 and the splitter.
    #[test]
    fn each_provenance_field_of_a_local_protocol_is_required() {
        let (f, ws) = local_setup("public", [0, 1, 2]);
        let local = ws.join("protocols/local");
        let text = std::fs::read_to_string(local.join("rd-session@1.toml")).unwrap();
        let sha = format!("\"local:rd\" = \"{}\"", HEX[2]);
        for (from, to, needle) in [
            ("template = \"sentences-generation@1\"\n", "", "template is missing or not <name>@<version>"),
            ("template = \"sentences-generation@1\"", "template = \"sentences\"", "template is missing or not"),
            (sha.as_str(), "", "dataset_sha256 has no sha256 for \"local:rd\""),
            (sha.as_str(), "\"local:rd\" = \"abc\"", "dataset_sha256 has no sha256 for \"local:rd\""),
            ("splitter = \"session@1\"\n", "", "split.splitter is missing"),
        ] {
            assert!(text.contains(from), "{from}");
            for scope in ["local", "shared"] {
                let bad = text.replacen(from, to, 1).replace("scope = \"local\"", &format!("scope = {scope:?}"));
                let p: Protocol = toml::from_str(&bad).unwrap();
                let found = p.problems(&local, &f.cfg, "rd-session@1");
                assert!(found.iter().any(|m| m.contains(needle)), "{scope} {to:?}: want {needle:?} in {found:?}");
            }
        }
    }

    #[test]
    fn export_writes_a_shared_protocol_that_check_accepts() {
        let (f, ws) = local_setup("on-request", [0, 1, 2]);
        let dry = Export { dry_run: true, ..export(&f, &ws, "zuco1") }.run().unwrap();
        assert_eq!((dry["id"].as_str(), dry["written"].as_bool()), (Some("rd-session@1"), Some(false)));
        assert_eq!(dry["ok"], true, "the --json document's");
        assert!(!f.paths.repo.join("pipeline/protocols/rd-session@1.toml").exists());
        let v = export(&f, &ws, "zuco1").run().unwrap();
        assert_eq!((v["path"].as_str(), v["units"].as_u64()), (Some("pipeline/protocols/rd-session@1.toml"), Some(3)));
        assert_eq!(v["manifest"], "pipeline/protocols/splits/rd-session@1.json");
        let written = std::fs::read_to_string(f.paths.repo.join("pipeline/protocols/rd-session@1.toml")).unwrap();
        assert!(
            written.contains("manifest = \"protocols/splits/rd-session@1.json\""),
            "relative to pipeline/: {written}"
        );
        let (got, err) = check_all(&f.paths.repo, &f.cfg);
        assert!(err.is_empty(), "{err:?}");
        let p = &got["rd-session@1"];
        assert_eq!((p.scope(), p.datasets.clone()), ("shared", vec!["zuco1".to_string()]));
        assert_eq!(p.dataset_sha256.as_ref().unwrap()["zuco1"], HEX[2]);
        // Exporting again gives the next version; a changed template is named by check.
        assert_eq!(export(&f, &ws, "zuco1").run().unwrap()["id"], "rd-session@2");
        // with a pipeline/frozen.toml, the export adds its two files to it (docs/stability.md), keyed relative to
        // pipeline/
        std::fs::write(f.paths.repo.join(crate::frozen::FILE), "[files]\n").unwrap();
        let v = export(&f, &ws, "zuco1").run().unwrap();
        assert_eq!(
            v["frozen"],
            serde_json::json!(["protocols/rd-session@3.toml", "protocols/splits/rd-session@3.json"])
        );
        assert!(!crate::frozen::check(&f.paths.repo).iter().any(|e| e.contains("rd-session@3")));
        std::fs::write(f.paths.repo.join(TEMPLATES_DIR).join("sentences-generation@1.toml"), "changed").unwrap();
        assert!(check_all(&f.paths.repo, &f.cfg).1.iter().any(|e| e.contains("the template changed")));
    }

    #[test]
    fn export_refuses_private_data_unknown_sources_and_changed_datasets() {
        let (f, ws) = local_setup("private", [0, 1, 2]);
        assert!(export(&f, &ws, "zuco1").run().unwrap_err().to_string().contains("is private"));
        let (f, ws) = local_setup("public", [0, 1, 2]);
        assert!(export(&f, &ws, "labdata").run().unwrap_err().to_string().contains("not in pipeline/datasets/"));
        let card = ws.join("datasets/local/rd/dataset.toml");
        std::fs::write(&card, format!("content_sha256 = \"{}\"\n[about]\naccess = \"public\"\n", HEX[0])).unwrap();
        assert!(export(&f, &ws, "zuco1").run().unwrap_err().to_string().contains("changed since"));
        assert!(!f.paths.repo.join(SPLITS_DIR).exists());
    }

    #[test]
    fn a_local_protocol_names_its_plugins_and_a_shared_one_none() {
        let (f, ws) = local_setup("public", [0, 1, 2]);
        let local = ws.join("protocols/local");
        let path = local.join("rd-session@1.toml");
        let base = std::fs::read_to_string(&path).unwrap();
        let entry = format!(
            "plugins = [{{ name = \"example:cer.example@1\", kind = \"metric\", source = \"entry_point\", dist = \
             \"synaptext-example-plugin\", version = \"0.1.0\", sha256 = \"{}\" }}]\n",
            HEX[0]
        );
        let with_metric = base.replace(
            "primary = [\"bleu1.torchmetrics_word@1\"]",
            "primary = [\"bleu1.torchmetrics_word@1\", \"example:cer.example@1\"]",
        );
        // Listed with its provenance: no problem. Not listed: named.
        std::fs::write(&path, format!("{entry}{with_metric}")).unwrap();
        assert_eq!(check_local(&local, &f.cfg), (1, vec![]));
        std::fs::write(&path, &with_metric).unwrap();
        let (_, w) = check_local(&local, &f.cfg);
        assert!(w.iter().any(|m| m.contains("metric \"example:cer.example@1\" is a plugin's")), "{w:?}");
        // Each part of the provenance is needed.
        for (from, to) in [
            ("source = \"entry_point\"", "source = \"wheel\""),
            ("dist = \"synaptext-example-plugin\"", "dist = \"\""),
            (HEX[0], "abc"),
            ("name = \"example:cer.example@1\"", "name = \"cer.example@1\""),
        ] {
            assert!(entry.contains(from), "{from}");
            std::fs::write(&path, format!("{}{with_metric}", entry.replacen(from, to, 1))).unwrap();
            let (_, w) = check_local(&local, &f.cfg);
            assert!(w.iter().any(|m| m.contains("needs a <plugin>:<name>, a source")), "{to}: {w:?}");
        }
        // A local protocol that uses a plugin is not exported.
        std::fs::write(&path, format!("{entry}{with_metric}")).unwrap();
        let e = export(&f, &ws, "zuco1").run().unwrap_err().to_string();
        assert!(e.contains("uses plugins (example:cer.example@1 (synaptext-example-plugin 0.1.0))"), "{e}");
        // A shared protocol naming one is refused.
        let shared: Protocol =
            toml::from_str(&format!("{entry}{with_metric}").replace("scope = \"local\"", "scope = \"shared\""))
                .unwrap();
        assert!(shared.plugin_problems()[0].contains("a shared protocol uses built-in contributions only"));
    }
}
