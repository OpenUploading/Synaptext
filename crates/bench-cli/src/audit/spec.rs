//! The audit spec (`SPEC.toml`): parsed, checked and normalised before any Python runs.
//!
//! Normalising fills every default, turns every path into an absolute one (relative paths are relative to the spec
//! file), and checks the column headers of the input files, so a mistake is reported in one go and up front, not after
//! a permutation null has run. The normalised spec is the JSON document `python -m synaptext.audit` reads on stdin.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    Classification,
    Generation,
    Retrieval,
}

impl Task {
    pub fn as_str(self) -> &'static str {
        match self {
            Task::Classification => "classification",
            Task::Generation => "generation",
            Task::Retrieval => "retrieval",
        }
    }
    pub fn metrics(self) -> &'static [&'static str] {
        match self {
            Task::Classification => &["accuracy", "balanced_accuracy"],
            Task::Generation => &["wer", "cer", "bleu1", "bleu2", "bleu3", "bleu4", "rouge1_f"],
            Task::Retrieval => &["top_k"],
        }
    }
}

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Files,
    Model,
}

#[derive(Debug, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Decoding {
    Autoregressive,
    /// The reference text is fed to the decoder as its previous tokens; `teacher_forced` is the older spelling.
    #[serde(alias = "teacher_forced")]
    TeacherForcing,
    Unknown,
}

#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Columns {
    id: Option<String>,
    y_true: Option<String>,
    y_pred: Option<String>,
    fold: Option<String>,
    seed: Option<String>,
    rank: Option<String>,
    role: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Files {
    predictions: String,
    split: Option<String>,
    #[serde(default)]
    split_from_folds: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Retrieval {
    candidates: u64,
    top_k: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    entry: String,
    data: String,
    x: Option<String>,
    y: Option<String>,
    n_folds: Option<u32>,
    n_refit: Option<u32>,
    controls: Option<Vec<String>>,
    peripheral: Option<Vec<u32>>,
    user_folds: Option<String>,
    fit_within: Option<String>,
    /// GPUs fit_predict needs (default 0: it sees none). `synaptext audit --gpu N` names them, and they pass the same
    /// gates as `synaptext run`'s.
    gpus: Option<u32>,
    /// Expected peak GPU memory per card in MiB: what a shared card must have free (gpu.share), and the cap
    /// `synaptext.gpu.cap_memory()` reads. Only with gpus.
    gpu_mem_mib: Option<u64>,
}

/// How the items of a seed become one score: the score of each fold, then the mean (`per_fold`), within each group
/// of a role (`by`), then the mean over groups. Neither: one score over all items (pooled).
#[derive(Debug, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Aggregate {
    #[serde(default)]
    per_fold: bool,
    by: Option<String>,
}

/// `SPEC.toml` as written by the user. docs/audit.md documents every key.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub label: String,
    pub task: Task,
    pub metric: String,
    pub held_out_unit: String,
    mode: Option<Mode>,
    dataset: Option<String>,
    decoding: Option<Decoding>,
    alpha: Option<f64>,
    n_perm: Option<u32>,
    seed: Option<u64>,
    distinct_warn: Option<f64>,
    same_output_max: Option<f64>,
    /// Metrics-only record: no group value or target text in it (`--no-text` sets it too).
    no_text: Option<bool>,
    /// The role labels are permuted within, or "none".
    perm_within: Option<String>,
    /// The unit whose rows are permuted and swapped together: a role, or "item". Default: chosen from the data
    /// (synaptext/audit.py `units_of`).
    perm_unit: Option<String>,
    per_group: Option<String>,
    #[serde(default)]
    columns: Columns,
    #[serde(default)]
    groups: BTreeMap<String, String>,
    files: Option<Files>,
    #[serde(default)]
    controls: BTreeMap<String, String>,
    retrieval: Option<Retrieval>,
    model: Option<Model>,
    aggregate: Option<Aggregate>,
}

/// Command-line values that replace the spec's.
#[derive(Debug, Default, Clone)]
pub struct Overrides {
    pub n_perm: Option<u32>,
    pub seed: Option<u64>,
    pub alpha: Option<f64>,
    pub n_refit: Option<u32>,
    pub distinct_warn: Option<f64>,
    /// `--no-text`: the record keeps metrics and counts only.
    pub no_text: bool,
}

/// The controls model mode can run; the default is noise and zero, plus peripheral_only when channels are named.
pub const MODEL_CONTROLS: &[&str] = &["noise", "zero", "peripheral_only", "shuffled_input"];
/// At most this many GPUs for one audit (one node).
pub const MAX_GPUS: u32 = 8;

impl Spec {
    /// The GPUs model mode asks for (`[model] gpus`, default 0) and the expected peak per card; (0, None) in files
    /// mode.
    pub fn gpu_request(&self) -> (u32, Option<u64>) {
        self.model.as_ref().map_or((0, None), |m| (m.gpus.unwrap_or(0), m.gpu_mem_mib))
    }
}
/// The most permutations and refits an audit takes; the MCP tool's schema gives the same limits.
pub const MAX_PERM: u32 = 100_000;
pub const MAX_REFIT: u32 = 10_000;

fn is_name(s: &str) -> bool {
    let mut c = s.chars();
    c.next().is_some_and(|f| f.is_ascii_alphanumeric())
        && s.chars().all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
}

pub fn load(path: &Path) -> Result<Spec> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("{} is not a valid audit spec (docs/audit.md)", path.display()))
}

/// The byte-order mark Excel writes before a UTF-8 file; synaptext/audit.py reads past it too.
const BOM: char = '\u{feff}';

/// Header (column names) of a CSV/TSV file, or the keys of the first object of a JSON Lines file.
pub fn header(path: &Path) -> Result<BTreeSet<String>> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    if ext == "jsonl" || ext == "ndjson" {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let first =
            text.lines().find(|l| !l.trim().is_empty()).with_context(|| format!("{}: no rows", path.display()))?;
        let v: Value = serde_json::from_str(first.trim_start_matches(BOM))
            .with_context(|| format!("{}: first line is not JSON", path.display()))?;
        let obj = v.as_object().with_context(|| format!("{}: first line is not a JSON object", path.display()))?;
        return Ok(obj.keys().cloned().collect());
    }
    let delim = if ext == "tsv" || ext == "tab" { b'\t' } else { b',' };
    let mut r = csv::ReaderBuilder::new()
        .delimiter(delim)
        .from_path(path)
        .with_context(|| format!("reading {}", path.display()))?;
    let h = r.headers().with_context(|| format!("{}: no header row", path.display()))?;
    Ok(h.iter().map(|c| c.trim_start_matches(BOM).to_string()).collect())
}

impl Spec {
    /// The spec with defaults filled, paths made absolute and inputs checked; every problem found is listed.
    pub fn normalise(&self, spec_dir: &Path, ov: &Overrides) -> Result<Value> {
        let mut errs: Vec<String> = Vec::new();
        let task = self.task;
        if !is_name(&self.label) {
            errs.push(format!(
                "label {:?}: letters, digits, '.', '_' and '-' only (it names the record's folder)",
                self.label
            ));
        }
        if !task.metrics().contains(&self.metric.as_str()) {
            errs.push(format!(
                "metric {:?} does not fit task {}: use one of {:?}",
                self.metric,
                task.as_str(),
                task.metrics()
            ));
        }
        let mode = match (self.mode, self.model.is_some()) {
            (Some(Mode::Files), true) => {
                errs.push("mode = \"files\" with a [model] section: remove one".into());
                Mode::Files
            }
            (Some(Mode::Model), false) => {
                errs.push("mode = \"model\" needs a [model] section".into());
                Mode::Model
            }
            (_, true) => Mode::Model,
            (_, false) => Mode::Files,
        };
        for (role, col) in &self.groups {
            if !is_name(role) || role == "item" || role == "text" {
                errs.push(format!("groups.{role}: a role is a plain name and not 'item' or 'text'"));
            }
            if col.is_empty() {
                errs.push(format!("groups.{role}: empty column name"));
            }
        }
        if self.held_out_unit != "item" && !self.groups.contains_key(&self.held_out_unit) {
            errs.push(format!(
                "held_out_unit {:?} is neither 'item' nor a role under [groups] ({:?})",
                self.held_out_unit,
                self.groups.keys().collect::<Vec<_>>()
            ));
        }
        let default_role = |r: &Option<String>, key: &str, errs: &mut Vec<String>| -> Option<String> {
            match r {
                Some(v) if !self.groups.contains_key(v) => {
                    errs.push(format!("{key} {v:?} is not a role under [groups]"));
                    None
                }
                Some(v) => Some(v.clone()),
                None => self.groups.contains_key("participant").then(|| "participant".to_string()),
            }
        };
        let none = self.perm_within.as_deref() == Some("none") && !self.groups.contains_key("none");
        let perm_within = if none { None } else { default_role(&self.perm_within, "perm_within", &mut errs) };
        if let Some(u) = self.perm_unit.as_deref().filter(|u| *u != "item" && !self.groups.contains_key(*u)) {
            errs.push(format!("perm_unit {u:?} is neither 'item' nor a role under [groups]"));
        }
        let per_group =
            if task == Task::Retrieval { None } else { default_role(&self.per_group, "per_group", &mut errs) };
        let alpha = ov.alpha.or(self.alpha).unwrap_or(0.05);
        if !(alpha > 0.0 && alpha <= 0.5) {
            errs.push(format!("alpha {alpha}: must be in (0, 0.5]"));
        }
        let n_perm = ov.n_perm.or(self.n_perm).unwrap_or(1000);
        if n_perm == 0 || n_perm > MAX_PERM {
            errs.push(format!("n_perm {n_perm}: must be 1..={MAX_PERM}"));
        } else {
            errs.extend(too_few_draws("n_perm", n_perm, alpha));
        }
        let seed = ov.seed.or(self.seed).unwrap_or(0);
        let distinct_warn = ov.distinct_warn.or(self.distinct_warn).unwrap_or(0.10);
        if !(0.0..=1.0).contains(&distinct_warn) {
            errs.push(format!("distinct_warn {distinct_warn}: must be in [0, 1]"));
        }
        if self.distinct_warn.is_some() && task != Task::Generation {
            errs.push("distinct_warn applies to generation tasks only".into());
        }
        let same_output_max = self.same_output_max.unwrap_or(0.5);
        if !(0.0..=1.0).contains(&same_output_max) {
            errs.push(format!("same_output_max {same_output_max}: must be in [0, 1]"));
        }
        if self.same_output_max.is_some() && task != Task::Generation {
            errs.push("same_output_max applies to generation tasks only".into());
        }
        if ov.n_refit.is_some() && mode == Mode::Files {
            errs.push("--n-refit applies to model mode only".into());
        }
        if self.decoding.is_some() && task != Task::Generation {
            errs.push("decoding applies to generation tasks only".into());
        }
        match (task, &self.retrieval) {
            (Task::Retrieval, None) => errs.push("a retrieval task needs [retrieval] candidates and top_k".into()),
            (Task::Retrieval, Some(r)) if r.candidates < 2 || r.top_k == 0 || r.top_k > r.candidates => {
                errs.push(format!(
                    "retrieval: need candidates >= 2 and 1 <= top_k <= candidates (got {} and {})",
                    r.candidates, r.top_k
                ))
            }
            (Task::Retrieval, Some(_)) => {}
            (_, Some(_)) => errs.push("[retrieval] applies to retrieval tasks only".into()),
            (_, None) => {}
        }

        let agg = self.aggregate.as_ref();
        let agg_by = agg.and_then(|a| a.by.clone());
        let per_fold = agg.is_some_and(|a| a.per_fold);
        if let Some(b) = &agg_by {
            if !self.groups.contains_key(b) {
                errs.push(format!("aggregate.by {b:?} is not a role under [groups]"));
            }
        }
        if task == Task::Retrieval && (per_fold || agg_by.is_some()) {
            errs.push("[aggregate] applies to classification and generation; retrieval is scored pooled".into());
        }

        let c = &self.columns;
        let col = |v: &Option<String>, d: &str| v.clone().unwrap_or_else(|| d.to_string());
        let cols = json!({
            "id": col(&c.id, "id"), "y_true": col(&c.y_true, "y_true"), "y_pred": col(&c.y_pred, "y_pred"),
            "fold": col(&c.fold, "fold"), "seed": col(&c.seed, "seed"), "rank": col(&c.rank, "rank"),
            "role": col(&c.role, "role"),
        });
        let colname = |k: &str| cols[k].as_str().unwrap_or_default().to_string();
        let resolve = |p: &str, what: &str, errs: &mut Vec<String>| -> Option<PathBuf> {
            let pb = if Path::new(p).is_absolute() { PathBuf::from(p) } else { spec_dir.join(p) };
            if pb.is_file() {
                Some(std::fs::canonicalize(&pb).unwrap_or(pb))
            } else {
                errs.push(format!("{what}: no such file {}", pb.display()));
                None
            }
        };
        // Columns a file must have, checked against its header, which is returned (None: it could not be read).
        let need = |path: &Path, what: &str, cols_needed: &[String], errs: &mut Vec<String>| match header(path) {
            Ok(h) => {
                let missing: Vec<&String> = cols_needed.iter().filter(|c| !h.contains(*c)).collect();
                if !missing.is_empty() {
                    errs.push(format!("{what} {}: missing column(s) {:?} (has {:?})", path.display(), missing, h));
                }
                Some(h)
            }
            Err(e) => {
                errs.push(format!("{what}: {e:#}"));
                None
            }
        };
        let group_col = |role: &str| self.groups.get(role).cloned();

        let mut out = Map::new();
        out.insert("label".into(), json!(self.label));
        // The CLI version that ran the audit, copied into the record (synaptext/audit.py run_spec) for --export.
        out.insert("synaptext_version".into(), json!(env!("CARGO_PKG_VERSION")));
        out.insert("mode".into(), json!(if mode == Mode::Model { "model" } else { "files" }));
        out.insert("task".into(), json!(task.as_str()));
        out.insert("metric".into(), json!(self.metric));
        out.insert("held_out_unit".into(), json!(self.held_out_unit));
        out.insert("dataset".into(), json!(self.dataset));
        if task == Task::Generation {
            let d = match self.decoding {
                Some(Decoding::Autoregressive) => "autoregressive",
                Some(Decoding::TeacherForcing) => "teacher_forcing",
                _ => "unknown",
            };
            out.insert("decoding".into(), json!(d));
        }
        out.insert("alpha".into(), json!(alpha));
        out.insert("n_perm".into(), json!(n_perm));
        out.insert("seed".into(), json!(seed));
        out.insert("distinct_warn".into(), json!(distinct_warn));
        if task == Task::Generation {
            out.insert("same_output_max".into(), json!(same_output_max));
        }
        out.insert("no_text".into(), json!(ov.no_text || self.no_text == Some(true)));
        out.insert("perm_within".into(), json!(perm_within));
        out.insert("perm_unit".into(), json!(self.perm_unit));
        out.insert("per_group".into(), json!(per_group));
        out.insert("aggregate".into(), json!({"per_fold": per_fold, "by": agg_by}));
        out.insert("columns".into(), cols.clone());
        out.insert("groups".into(), json!(self.groups));
        if let Some(r) = &self.retrieval {
            out.insert("retrieval".into(), json!({"candidates": r.candidates, "top_k": r.top_k}));
        }

        match mode {
            Mode::Files => {
                if self.model.is_some() {
                    errs.push("[model] is for model mode".into());
                }
                let Some(f) = &self.files else {
                    errs.push("file mode needs [files] predictions = \"...\"".into());
                    bail!(report(errs));
                };
                if f.split.is_some() && f.split_from_folds {
                    errs.push("files: give split or split_from_folds, not both".into());
                }
                let value_cols: Vec<String> = if task == Task::Retrieval {
                    vec![colname("rank")]
                } else {
                    vec![colname("y_true"), colname("y_pred")]
                };
                let mut pred_cols = vec![colname("id")];
                pred_cols.extend(value_cols.iter().cloned());
                let perm_unit = self.perm_unit.clone().filter(|u| u != "item");
                for r in [&perm_within, &perm_unit, &per_group, &agg_by].into_iter().flatten() {
                    pred_cols.extend(group_col(r));
                }
                if per_fold || f.split_from_folds {
                    pred_cols.push(colname("fold"));
                }
                if f.split_from_folds && self.held_out_unit != "item" {
                    pred_cols.extend(group_col(&self.held_out_unit));
                }
                let mut seen = BTreeSet::new();
                pred_cols.retain(|c| seen.insert(c.clone()));
                let mut files = Map::new();
                let mut pred_head = None;
                if let Some(p) = resolve(&f.predictions, "files.predictions", &mut errs) {
                    pred_head = need(&p, "files.predictions", &pred_cols, &mut errs);
                    files.insert("predictions".into(), json!(p));
                }
                let mut split_head = f.split.is_none().then(BTreeSet::new);
                if let Some(s) = &f.split {
                    if let Some(p) = resolve(s, "files.split", &mut errs) {
                        let mut sc = vec![colname("id"), colname("fold"), colname("role")];
                        if self.held_out_unit != "item" {
                            sc.extend(group_col(&self.held_out_unit));
                        }
                        split_head = need(&p, "files.split", &sc, &mut errs);
                        files.insert("split".into(), json!(p));
                    }
                }
                // What the null moves by default (synaptext/audit.py `unit_roles`): in the predictions, or in the split,
                // from which `units_from_split` takes it by id.
                let mut units = Vec::new();
                if self.perm_unit.is_none() && task != Task::Generation {
                    units.push("trial");
                    if task == Task::Classification && self.held_out_unit != "trial" {
                        units.push(self.held_out_unit.as_str());
                    }
                }
                if let (Some(p), Some(s)) = (&pred_head, &split_head) {
                    for role in units {
                        // a column of pred_cols that is missing is reported already
                        let Some(c) = group_col(role).filter(|c| !pred_cols.contains(c)) else { continue };
                        if !p.contains(&c) && !s.contains(&c) {
                            errs.push(format!(
                                "groups.{role}: no column {c:?} in files.predictions or files.split; the null moves \
                                 whole {role}s, so every predicted row needs its {role}"
                            ));
                        }
                    }
                }
                files.insert("split_from_folds".into(), json!(f.split_from_folds));
                out.insert("files".into(), Value::Object(files));
                let mut controls = Map::new();
                for (name, p) in &self.controls {
                    if !is_name(name) {
                        errs.push(format!("controls.{name}: a control name is a plain name"));
                    }
                    if let Some(pb) = resolve(p, &format!("controls.{name}"), &mut errs) {
                        let mut cc = vec![colname("id")];
                        cc.push(if task == Task::Retrieval { colname("rank") } else { colname("y_pred") });
                        need(&pb, &format!("controls.{name}"), &cc, &mut errs);
                        controls.insert(name.clone(), json!(pb));
                    }
                }
                out.insert("controls".into(), Value::Object(controls));
            }
            Mode::Model => {
                if self.files.is_some() || !self.controls.is_empty() {
                    errs.push("model mode writes its own prediction files: remove [files] and [controls]".into());
                }
                if task == Task::Retrieval {
                    errs.push("model mode supports classification and generation; audit retrieval from files".into());
                }
                let m = self.model.as_ref().expect("mode is model only with a [model] section");
                let entry = match m.entry.rsplit_once(':') {
                    Some((file, func)) if file.ends_with(".py") && !func.is_empty() => {
                        resolve(file, "model.entry", &mut errs).map(|p| format!("{}:{func}", p.display()))
                    }
                    Some((module, func))
                        if !func.is_empty()
                            && module
                                .split('.')
                                .all(|p| !p.is_empty() && p.chars().all(|c| c.is_alphanumeric() || c == '_')) =>
                    {
                        Some(m.entry.clone())
                    }
                    _ => {
                        errs.push(format!(
                            "model.entry {:?}: expected 'file.py:function' or 'package.module:function'",
                            m.entry
                        ));
                        None
                    }
                };
                let data = resolve(&m.data, "model.data", &mut errs);
                if let Some(d) = &data {
                    if d.extension().and_then(|e| e.to_str()) != Some("npz") {
                        errs.push(format!("model.data {}: must be a .npz file", d.display()));
                    }
                }
                let controls = m.controls.clone().unwrap_or_else(|| {
                    let mut c = vec!["noise".to_string(), "zero".to_string()];
                    if m.peripheral.is_some() {
                        c.push("peripheral_only".into());
                    }
                    c
                });
                for c in &controls {
                    if !MODEL_CONTROLS.contains(&c.as_str()) {
                        errs.push(format!("model.controls: unknown control {c:?} (known: {MODEL_CONTROLS:?})"));
                    }
                }
                if m.controls.as_ref().is_some_and(|c| c.iter().any(|c| c == "peripheral_only"))
                    && m.peripheral.is_none()
                {
                    errs.push("model.controls has peripheral_only but model.peripheral names no channels".into());
                }
                let n_folds = m.n_folds.unwrap_or(5);
                if n_folds < 2 {
                    errs.push("model.n_folds: at least 2".into());
                }
                let n_refit = ov.n_refit.or(m.n_refit).unwrap_or(100);
                if n_refit > MAX_REFIT {
                    errs.push(format!("model.n_refit: at most {MAX_REFIT}"));
                } else if n_refit > 0 {
                    errs.extend(too_few_draws("model.n_refit", n_refit, alpha));
                }
                if let Some(w) = &m.fit_within {
                    if !self.groups.contains_key(w) {
                        errs.push(format!("model.fit_within {w:?} is not a role under [groups]"));
                    }
                }
                let gpus = m.gpus.unwrap_or(0);
                if gpus > MAX_GPUS {
                    errs.push(format!("model.gpus: at most {MAX_GPUS}"));
                }
                match m.gpu_mem_mib {
                    Some(_) if gpus == 0 => errs.push("model.gpu_mem_mib needs model.gpus of at least 1".into()),
                    Some(0) => errs.push("model.gpu_mem_mib: at least 1 MiB".into()),
                    _ => {}
                }
                out.insert(
                    "model".into(),
                    json!({
                        "entry": entry, "data": data, "x": m.x.clone().unwrap_or_else(|| "X".into()),
                        "y": m.y.clone().unwrap_or_else(|| "y".into()), "n_folds": n_folds, "n_refit": n_refit,
                        "controls": controls, "peripheral": m.peripheral, "user_folds": m.user_folds,
                        "fit_within": m.fit_within, "gpus": gpus, "gpu_mem_mib": m.gpu_mem_mib,
                    }),
                );
            }
        }
        if !errs.is_empty() {
            bail!(report(errs));
        }
        Ok(Value::Object(out))
    }
}

/// The smallest p-value `n` random draws can give is 1 / (n + 1): with too few, no decoder could pass.
fn too_few_draws(key: &str, n: u32, alpha: f64) -> Option<String> {
    ((f64::from(n) + 1.0) * alpha <= 1.0).then(|| {
        format!("{key} {n}: the smallest p-value it can give is 1/{}, not below alpha {alpha}", u64::from(n) + 1)
    })
}

fn report(errs: Vec<String>) -> String {
    let n = errs.len();
    format!("the audit spec has {n} problem{}:\n  - {}", if n == 1 { "" } else { "s" }, errs.join("\n  - "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn spec(text: &str) -> Spec {
        toml::from_str(text).unwrap()
    }

    fn dir_with(files: &[(&str, &str)]) -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        for (n, c) in files {
            fs::write(d.path().join(n), c).unwrap();
        }
        d
    }

    const PRED: &str = "id,y_true,y_pred,fold,trial,subject\n1,a,a,0,t1,s1\n2,b,a,1,t2,s1\n";

    #[test]
    fn file_mode_fills_defaults_and_absolute_paths() {
        let d = dir_with(&[("p.csv", PRED), ("n.csv", "id,y_pred\n1,a\n2,b\n")]);
        let s = spec(
            r#"label = "x"
task = "classification"
metric = "balanced_accuracy"
held_out_unit = "trial"
[groups]
trial = "trial"
participant = "subject"
[files]
predictions = "p.csv"
split_from_folds = true
[controls]
noise = "n.csv"
"#,
        );
        let v = s.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["mode"], "files");
        assert_eq!(v["alpha"], 0.05);
        assert_eq!(v["n_perm"], 1000);
        assert_eq!(v["perm_within"], "participant");
        assert_eq!(v["per_group"], "participant");
        assert_eq!(v["columns"]["role"], "role");
        let p = PathBuf::from(v["files"]["predictions"].as_str().unwrap());
        assert!(p.is_absolute() && p.ends_with("p.csv"));
        assert!(PathBuf::from(v["controls"]["noise"].as_str().unwrap()).is_absolute());
        assert_eq!(v["distinct_warn"], 0.1);
        assert_eq!(v["no_text"], false);
        let no_text = Overrides { no_text: true, ..Default::default() };
        assert_eq!(s.normalise(d.path(), &no_text).unwrap()["no_text"], true, "--no-text");
        let ov = Overrides { n_perm: Some(199), seed: Some(3), alpha: Some(0.01), ..Default::default() };
        let v = s.normalise(d.path(), &ov).unwrap();
        assert_eq!((v["n_perm"].as_u64(), v["seed"].as_u64(), v["alpha"].as_f64()), (Some(199), Some(3), Some(0.01)));
        let ov = Overrides { n_refit: Some(5), ..Default::default() };
        assert!(format!("{:#}", s.normalise(d.path(), &ov).unwrap_err()).contains("--n-refit applies to model mode"));
    }

    /// What is permuted, and with how many draws: a unit that is no role, and a number of draws whose smallest p-value
    /// is not below alpha, are errors before anything runs.
    #[test]
    fn the_permutation_keys_are_checked() {
        let d = dir_with(&[("p.csv", PRED), ("d.npz", "x")]);
        let head = "label = 'x'\ntask = 'classification'\nmetric = 'balanced_accuracy'\nheld_out_unit = 'trial'\n";
        let groups = "[groups]\ntrial = 'trial'\nparticipant = 'subject'\n";
        let files = "[files]\npredictions = 'p.csv'\n";
        let norm = |keys: &str, rest: &str, ov: &Overrides| {
            spec(&format!("{head}{keys}{groups}{rest}")).normalise(d.path(), ov).map_err(|e| format!("{e:#}"))
        };
        let v = norm("", files, &Overrides::default()).unwrap();
        assert_eq!((&v["perm_unit"], &v["perm_within"]), (&Value::Null, &json!("participant")));
        let v = norm("perm_unit = 'trial'\nperm_within = 'none'\n", files, &Overrides::default()).unwrap();
        assert_eq!((&v["perm_unit"], &v["perm_within"]), (&json!("trial"), &Value::Null));
        assert_eq!(norm("perm_unit = 'item'\n", files, &Overrides::default()).unwrap()["perm_unit"], "item");
        let e = norm("perm_unit = 'block'\n", files, &Overrides::default()).unwrap_err();
        assert!(e.contains("perm_unit \"block\" is neither 'item' nor a role"), "{e}");
        // 1 / (19 + 1) is not below 0.05, so no decoder could pass; 1 / (20 + 1) is
        let draws = |n| Overrides { n_perm: Some(n), ..Default::default() };
        let e = norm("", files, &draws(19)).unwrap_err();
        assert!(e.contains("n_perm 19: the smallest p-value it can give is 1/20, not below alpha 0.05"), "{e}");
        assert!(norm("", files, &draws(20)).is_ok());
        let model = "[model]\nentry = 'synaptext.audit_models:logreg'\ndata = 'd.npz'\n";
        let refits = |n| Overrides { n_refit: Some(n), ..Default::default() };
        assert!(norm("", model, &refits(5)).unwrap_err().contains("model.n_refit 5: the smallest p-value"));
        assert!(norm("", model, &refits(0)).is_ok(), "0 skips the refit null");
        assert!(norm("", model, &refits(MAX_REFIT)).is_ok());
        let e = norm("", model, &refits(MAX_REFIT + 1)).unwrap_err();
        assert!(e.contains("model.n_refit: at most 10000"), "{e}");
    }

    /// The column of a unit the null moves may be in the split only. In neither file it is an error, as in
    /// synaptext/audit.py `units_from_split`; a role that is no unit of the task may be missing.
    #[test]
    fn a_unit_column_is_in_the_predictions_or_in_the_split() {
        let d = dir_with(&[
            ("p.csv", "id,y_true,y_pred\n1,a,a\n2,b,a\n"),
            ("r.csv", "id,rank\n1,1\n2,2\n"),
            ("s.csv", "id,fold,role,trial,block\n1,0,test,t1,b1\n2,0,train,t2,b2\n"),
        ]);
        let class = "task = 'classification'\nmetric = 'accuracy'\n";
        let norm = |head: &str, held: &str, trial: &str, files: &str| {
            spec(&format!(
                "label = 'x'\n{head}held_out_unit = '{held}'\n[groups]\ntrial = '{trial}'\nblock = 'block'\n[files]\n{files}"
            ))
            .normalise(d.path(), &Overrides::default())
            .map_err(|e| format!("{e:#}"))
        };
        let split = "predictions = 'p.csv'\nsplit = 's.csv'\n";
        norm(class, "block", "trial", split).unwrap();
        let e = norm(class, "block", "trail_id", split).unwrap_err();
        assert!(e.contains("1 problem:"), "{e}");
        assert!(e.contains("groups.trial: no column \"trail_id\" in files.predictions or files.split"), "{e}");
        let e = norm(class, "block", "trial", "predictions = 'p.csv'\n").unwrap_err();
        assert!(e.contains("2 problems:") && e.contains("groups.trial: ") && e.contains("groups.block: "), "{e}");
        let ranks = "task = 'retrieval'\nmetric = 'top_k'\nretrieval = {candidates = 5, top_k = 1}\n";
        let e = norm(ranks, "block", "trial", "predictions = 'r.csv'\n").unwrap_err();
        assert!(e.contains("1 problem:") && e.contains("groups.trial: "), "{e}");
        norm(&format!("{class}perm_unit = 'item'\n"), "block", "trail_id", split).unwrap();
        norm("task = 'generation'\nmetric = 'wer'\n", "block", "trail_id", split).unwrap();
    }

    /// A UTF-8 file with a byte-order mark, as Excel saves CSV: its first column is found under its own name.
    #[test]
    fn a_byte_order_mark_is_not_part_of_the_first_column() {
        let d = dir_with(&[("p.csv", "\u{feff}id,y\n1,a\n"), ("p.jsonl", "\u{feff}{\"id\": 1, \"y\": 2}\n")]);
        for f in ["p.csv", "p.jsonl"] {
            assert_eq!(header(&d.path().join(f)).unwrap(), BTreeSet::from(["id".to_string(), "y".to_string()]), "{f}");
        }
    }

    #[test]
    fn aggregate_and_fit_within_are_checked() {
        let head = "label = 'x'\ntask = 'classification'\nmetric = 'balanced_accuracy'\nheld_out_unit = 'trial'\n\
                    [groups]\ntrial = 'trial'\nparticipant = 'subject'\n";
        let d = dir_with(&[("p.csv", PRED), ("nofold.csv", "id,y_true,y_pred,trial,subject\n1,a,a,t1,s1\n")]);
        let pooled = spec(&format!("{head}[files]\npredictions = 'p.csv'\n"));
        let v = pooled.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["aggregate"], json!({"per_fold": false, "by": null}));
        let agg =
            spec(&format!("{head}[aggregate]\nper_fold = true\nby = 'participant'\n[files]\npredictions = 'p.csv'\n"));
        let v = agg.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["aggregate"], json!({"per_fold": true, "by": "participant"}));
        let e = format!(
            "{:#}",
            spec(&format!("{head}[aggregate]\nper_fold = true\nby = 'session'\n[files]\npredictions = 'nofold.csv'\n"))
                .normalise(d.path(), &Overrides::default())
                .unwrap_err()
        );
        assert!(e.contains("aggregate.by \"session\"") && e.contains("missing column(s) [\"fold\"]"), "{e}");
        assert!(toml::from_str::<Spec>(&format!("{head}[aggregate]\nmean = true\n")).is_err());
        let r = spec(
            "label='r'\ntask='retrieval'\nmetric='top_k'\nheld_out_unit='item'\n[retrieval]\ncandidates=10\ntop_k=1\n\
             [aggregate]\nper_fold=true\n[files]\npredictions='p.csv'\n",
        );
        let d = dir_with(&[("p.csv", "id,rank,fold\n1,1,0\n"), ("d.npz", "x")]);
        assert!(format!("{:#}", r.normalise(d.path(), &Overrides::default()).unwrap_err())
            .contains("[aggregate] applies to classification and generation"));
        let m = format!("{head}[model]\nentry = 'synaptext.audit_models:riemann_lr'\ndata = 'd.npz'\n");
        let v = spec(&format!("{m}fit_within = 'participant'\n")).normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["model"]["fit_within"], "participant");
        assert_eq!(spec(&m).normalise(d.path(), &Overrides::default()).unwrap()["model"]["fit_within"], Value::Null);
        let e = format!(
            "{:#}",
            spec(&format!("{m}fit_within = 'session'\n")).normalise(d.path(), &Overrides::default()).unwrap_err()
        );
        assert!(e.contains("model.fit_within \"session\""), "{e}");
    }

    #[test]
    fn every_problem_is_listed_at_once() {
        let d = dir_with(&[("p.csv", "id,y_true\n1,a\n")]);
        let s = spec(
            r#"label = "bad label"
task = "classification"
metric = "wer"
held_out_unit = "session"
[files]
predictions = "p.csv"
split = "missing.csv"
split_from_folds = true
"#,
        );
        let e = format!("{:#}", s.normalise(d.path(), &Overrides::default()).unwrap_err());
        for needle in [
            "label",
            "metric \"wer\"",
            "held_out_unit \"session\"",
            "split or split_from_folds",
            "no such file",
            "missing column(s) [\"y_pred\"",
            "fold",
        ] {
            assert!(e.contains(needle), "{needle:?} not in {e}");
        }
    }

    #[test]
    fn generation_takes_teacher_forcing_in_either_spelling_and_same_output_max() {
        let d = dir_with(&[("p.csv", "id,y_true,y_pred,fold\n1,a b,a b,0\n2,c d,c,1\n")]);
        let head = "label='g'\ntask='generation'\nmetric='rouge1_f'\nheld_out_unit='item'\n";
        let files = "[files]\npredictions='p.csv'\nsplit_from_folds=true\n";
        for (dec, want) in [("teacher_forcing", "teacher_forcing"), ("teacher_forced", "teacher_forcing")] {
            let v =
                spec(&format!("{head}decoding='{dec}'\n{files}")).normalise(d.path(), &Overrides::default()).unwrap();
            assert_eq!((v["decoding"].as_str(), v["same_output_max"].as_f64()), (Some(want), Some(0.5)));
        }
        let v =
            spec(&format!("{head}same_output_max=0.2\n{files}")).normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["same_output_max"], 0.2);
        let e = spec(&format!("{head}same_output_max=1.5\n{files}")).normalise(d.path(), &Overrides::default());
        assert!(format!("{:#}", e.unwrap_err()).contains("same_output_max 1.5"));
        let c = "label='c'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='item'\nsame_output_max=0.2\n";
        let e = spec(&format!("{c}{files}")).normalise(d.path(), &Overrides::default()).unwrap_err();
        assert!(format!("{e:#}").contains("same_output_max applies to generation"), "{e:#}");
    }

    #[test]
    fn unknown_keys_are_refused() {
        assert!(toml::from_str::<Spec>("label='x'\ntask='generation'\nmetric='wer'\nheld_out_unit='item'\nfoo=1\n")
            .is_err());
        assert!(toml::from_str::<Spec>("label='x'\ntask='nope'\nmetric='wer'\nheld_out_unit='item'\n").is_err());
    }

    #[test]
    fn jsonl_headers_and_retrieval_rules() {
        let d = dir_with(&[("p.jsonl", "{\"id\": 1, \"rank\": 3}\n")]);
        let s = spec(
            "label='r'\ntask='retrieval'\nmetric='top_k'\nheld_out_unit='item'\n[retrieval]\ncandidates=100\ntop_k=10\n\
             [files]\npredictions='p.jsonl'\n",
        );
        let v = s.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["retrieval"]["candidates"], 100);
        assert_eq!(v["per_group"], Value::Null);
        let s =
            spec("label='r'\ntask='retrieval'\nmetric='top_k'\nheld_out_unit='item'\n[files]\npredictions='p.jsonl'\n");
        assert!(format!("{:#}", s.normalise(d.path(), &Overrides::default()).unwrap_err()).contains("[retrieval]"));
        let s = spec(
            "label='r'\ntask='retrieval'\nmetric='top_k'\nheld_out_unit='item'\n[retrieval]\ncandidates=5\ntop_k=6\n\
             [files]\npredictions='p.jsonl'\n",
        );
        assert!(
            format!("{:#}", s.normalise(d.path(), &Overrides::default()).unwrap_err()).contains("top_k <= candidates")
        );
    }

    #[test]
    fn model_mode_checks_entry_data_and_controls() {
        let d = dir_with(&[("m.py", "def f(a, b, c):\n    return c\n"), ("d.npz", "not really")]);
        let ok = spec(
            "label='m'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='trial'\n[groups]\ntrial='trial'\n\
             [model]\nentry='m.py:f'\ndata='d.npz'\nperipheral=[6, 7]\n",
        );
        let v = ok.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["mode"], "model");
        assert!(v["model"]["entry"].as_str().unwrap().ends_with("m.py:f"));
        assert!(Path::new(v["model"]["entry"].as_str().unwrap()).is_absolute());
        assert_eq!(v["model"]["controls"], json!(["noise", "zero", "peripheral_only"]));
        assert_eq!(v["model"]["n_refit"], 100);
        let ov = Overrides { n_refit: Some(0), ..Default::default() };
        assert_eq!(ok.normalise(d.path(), &ov).unwrap()["model"]["n_refit"], 0);
        let builtin = spec(
            "label='m'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='item'\n\
             [model]\nentry='synaptext.audit_models:logreg'\ndata='d.npz'\n",
        );
        assert_eq!(
            builtin.normalise(d.path(), &Overrides::default()).unwrap()["model"]["entry"],
            "synaptext.audit_models:logreg"
        );
        let shuffled = spec(
            "label='m'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='item'\n\
             [model]\nentry='synaptext.audit_models:logreg'\ndata='d.npz'\ncontrols=['noise', 'shuffled_input']\n",
        );
        let v = shuffled.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!(v["model"]["controls"], json!(["noise", "shuffled_input"]));
        let bad = spec(
            "label='m'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='item'\n\
             [model]\nentry='nofunc'\ndata='d.npz'\ncontrols=['noise', 'peripheral_only', 'magic']\n[files]\npredictions='x'\n",
        );
        let e = format!("{:#}", bad.normalise(d.path(), &Overrides::default()).unwrap_err());
        for needle in ["model.entry", "magic", "peripheral_only but", "remove [files]"] {
            assert!(e.contains(needle), "{needle:?} not in {e}");
        }
    }

    #[test]
    fn model_mode_asks_for_gpus_with_their_expected_peak() {
        let d = dir_with(&[("d.npz", "not really")]);
        let head = "label='m'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='item'\n\
                    [model]\nentry='synaptext.audit_models:logreg'\ndata='d.npz'\n";
        let none = spec(head);
        assert_eq!(none.gpu_request(), (0, None), "no GPU unless the spec asks for one");
        assert_eq!(none.normalise(d.path(), &Overrides::default()).unwrap()["model"]["gpus"], 0);
        let two = spec(&format!("{head}gpus=2\ngpu_mem_mib=12000\n"));
        assert_eq!(two.gpu_request(), (2, Some(12000)));
        let v = two.normalise(d.path(), &Overrides::default()).unwrap();
        assert_eq!((v["model"]["gpus"].clone(), v["model"]["gpu_mem_mib"].clone()), (json!(2), json!(12000)));
        for (bad, needle) in [
            ("gpus=9\n", "model.gpus: at most 8"),
            ("gpu_mem_mib=1000\n", "gpu_mem_mib needs model.gpus"),
            ("gpus=1\ngpu_mem_mib=0\n", "at least 1 MiB"),
        ] {
            let e =
                format!("{:#}", spec(&format!("{head}{bad}")).normalise(d.path(), &Overrides::default()).unwrap_err());
            assert!(e.contains(needle), "{needle:?} not in {e}");
        }
        let files = spec(
            "label='f'\ntask='classification'\nmetric='accuracy'\nheld_out_unit='item'\n[files]\npredictions='p.csv'\n",
        );
        assert_eq!(files.gpu_request(), (0, None));
    }
}
