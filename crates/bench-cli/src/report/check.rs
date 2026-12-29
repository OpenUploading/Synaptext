//! `synaptext check`: `Config::validate` plus the checks that join pipeline/ (its published/ included) with results/.
//!
//! The targets checks stay out of `Config::validate` on purpose: a problem in pipeline/published/targets.csv should
//! fail `synaptext check`, but never block a launch.

use super::records;
use super::targets;
use super::verdict::{effective_criterion, owning_experiment, Criterion, Unit};
use crate::config::{Config, CriterionKind, Experiment};
use crate::paths::Paths;
use anyhow::{bail, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub fn cmd_check(paths: &Paths, cfg: &Config, strict: bool) -> Result<()> {
    println!("{}", paths.env_summary());
    let (mut errors, mut warnings) = cfg.validate(paths, strict);
    let (n_targets, te, tw) = check_results(&paths.repo, cfg);
    errors.extend(te);
    warnings.extend(tw);
    let (n_pipelines, pe) = crate::pipeline::check_all(paths, cfg);
    errors.extend(pe);
    let zoo = crate::zoo::check_all(&paths.repo, cfg);
    // The user's local protocols (<workspace>/protocols/local/, synaptext protocol new): warnings, never errors, since
    // they are not the repository's.
    let local = crate::data::workspace(paths).ok().map(|w| w.join("protocols").join("local"));
    let (n_local, lw) = local.as_deref().map(|d| crate::protocol::check_local(d, cfg)).unwrap_or_default();
    warnings.extend(lw);
    for w in &warnings {
        println!("warning: {w}");
    }
    for e in &errors {
        println!("ERROR: {e}");
    }
    let targets =
        n_targets.map(|n| format!("{n} targets")).unwrap_or_else(|| "no pipeline/published/targets.csv".into());
    println!(
        "{} experiments, {} datasets, {n_pipelines} pipelines, {targets}, {} method cards, {} protocols{}: {} errors, \
         {} warnings",
        cfg.experiments.len(),
        cfg.datasets.len(),
        zoo.cards,
        zoo.protocols,
        if n_local > 0 { format!(" (and {n_local} local)") } else { String::new() },
        errors.len(),
        warnings.len()
    );
    if !errors.is_empty() {
        bail!("pipeline/ has {} errors", errors.len());
    }
    Ok(())
}

/// Checks pipeline/published/targets.csv against the experiments, finished experiments against results/, the method
/// cards and protocols of the dev layer (pipeline/zoo/, pipeline/protocols/), and the community submissions
/// (results/submissions/,
/// docs/submit.md). Returns (number of targets if the file exists and
/// parses, errors, warnings).
pub fn check_results(repo: &Path, cfg: &Config) -> (Option<usize>, Vec<String>, Vec<String>) {
    let mut err = Vec::new();
    let mut warn = Vec::new();
    let mut n = None;
    let path = targets::path(repo);
    if path.exists() {
        match targets::load(&path) {
            Err(e) => err.push(format!("pipeline/published/targets.csv: {e:#}")),
            Ok(ts) => {
                n = Some(ts.len());
                let mut uncovered: BTreeMap<(&str, &str), Vec<&str>> = BTreeMap::new();
                let mut owners: BTreeMap<&str, Vec<&targets::Target>> = BTreeMap::new();
                for t in &ts {
                    let exp = owning_experiment(&cfg.experiments, &t.family, &t.method);
                    match exp {
                        None => uncovered.entry((&t.family, &t.method)).or_default().push(&t.target_id),
                        Some(e) => owners.entry(e.id.as_str()).or_default().push(t),
                    }
                    if t.tolerance_points.is_some() {
                        err.extend(target_tolerance_problem(t, exp));
                    }
                    err.extend(criterion_problem(t, exp));
                    err.extend(runner_criterion_problem(repo, t, exp));
                    err.extend(record_metric_problem(repo, t));
                }
                for e in &cfg.experiments {
                    let owned = owners.get(e.id.as_str()).map(Vec::as_slice).unwrap_or_default();
                    err.extend(experiment_criterion_problems(e, owned));
                }
                for ((fam, m), ids) in uncovered {
                    warn.push(format!(
                        "pipeline/published/targets.csv: method {m} of family {fam} is not in any experiment's methods, \
                         so `synaptext report` has no tolerance for {}",
                        ids.join(", ")
                    ));
                }
            }
        }
    }
    err.extend(results_tree_problems(repo, cfg));
    err.extend(crate::submit::check_all(repo));
    err.extend(crate::frozen::check(repo));
    let zoo = crate::zoo::check_all(repo, cfg);
    err.extend(zoo.errors);
    warn.extend(zoo.warnings);
    for e in cfg.experiments.iter().filter(|e| e.status == "done") {
        for m in &e.methods {
            let dir = records::method_dir(repo, &e.family, m);
            if let Ok(None) = records::latest(&dir) {
                warn.push(format!(
                    "experiment {}: status is done but results/{}/{m}/ has no non-smoke record in this checkout",
                    e.id, e.family
                ));
            }
        }
    }
    (n, err, warn)
}

/// The files the top of results/ may hold: the index and the results page (`synaptext dashboard`) and, in the public
/// repository, the list of redactions its export writes.
const TOP_FILES: [&str; 4] = ["index.json", "index.csv", "README.md", "REDACTIONS.md"];

/// Files an operating system leaves in a directory; skipped. Any other entry is judged.
const OS_CLUTTER: [&str; 3] = [".DS_Store", "Thumbs.db", "desktop.ini"];

/// The directory of a method's per-unit exports (`results/<family>/<method>/units/`, e.g. Tang's per-window scores).
const UNITS_DIR: &str = "units";

/// Where a dev record belongs instead (docs/design/dev-layer.md section 4).
const DEV_HOME: &str =
    "dev records stay in their project's records/ and in $SYNAPTEXT_RUNS/_dev/ (docs/design/dev-layer.md section 4)";

/// What results/ may hold (docs/design/dev-layer.md section 4, Records):
/// * `index.json` / `index.csv` and the results page `README.md` at the top (and `REDACTIONS.md`, which the public
///   repository's export writes), family directories, and the community submissions' `submissions/`, which
///   `synaptext check` checks apart (`submit::check_all`, docs/submit.md);
/// * `<family>/<method>/<run_id>.json` records of a run of the authors' code (lineage `upstream`) of a method that an experiment in
///   pipeline/experiments.toml lists;
/// * `<family>/<method>/units/<run_id>.<what>.json`: per-unit exports of the record `<run_id>.json` beside units/
///   (Tang's per-window scores, decision 4 of docs/design/dev-layer.md section 7). Flat JSON files only; each is checked
///   like a record.
///
/// Everything else is an error, so a dev run copied into results/ never reaches `synaptext report`:
/// * a record or export with `kind` "dev", a `lineage` other than "upstream", a `comparison_dev`, or a
///   `raw_dir` under a `_dev` directory;
/// * a directory other than `units/`, or a non-JSON file, in a method directory (a dev run directory,
///   `units.jsonl.gz`); a directory or a non-JSON file in units/, or an export no record beside it names;
/// * a `_dev` directory, another file at the top or directly under a family, a method directory no experiment lists.
///
/// Only OS clutter (`.DS_Store` and the like) is skipped. JSON is read as `synaptext report` reads it: Python's bare
/// `NaN` is null. Records written before the dev layer have neither `kind` nor `lineage`: they count as
/// upstream runs.
pub fn results_tree_problems(repo: &Path, cfg: &Config) -> Vec<String> {
    let mut err = Vec::new();
    let owned: BTreeSet<(&str, &str)> =
        cfg.experiments.iter().flat_map(|e| e.methods.iter().map(move |m| (e.family.as_str(), m.as_str()))).collect();
    for fam in entries(&repo.join("results")) {
        let fname = file_name(&fam);
        if !fam.is_dir() {
            if !TOP_FILES.contains(&fname.as_str()) {
                err.push(format!(
                    "results/{fname}: the top of results/ holds family directories, submissions/, index.json / \
                                  index.csv, README.md and REDACTIONS.md only"
                ));
            }
            continue;
        }
        if fam == repo.join(crate::submit::DIR) {
            continue;
        }
        for m in entries(&fam) {
            let mname = file_name(&m);
            let rel = format!("results/{fname}/{mname}");
            if fname == "_dev" || mname == "_dev" {
                err.push(format!("{rel}: a `_dev` directory in results/; {DEV_HOME}"));
                continue;
            }
            if !m.is_dir() {
                err.push(format!("{rel}: results/<family>/ holds method directories only"));
                continue;
            }
            if !owned.contains(&(fname.as_str(), mname.as_str())) {
                err.push(format!(
                    "{rel}/: no experiment in pipeline/experiments.toml lists method {mname} of family {fname}"
                ));
            }
            let run_ids: Vec<String> = entries(&m)
                .iter()
                .filter(|f| f.is_file() && is_json(f))
                .filter_map(|f| f.file_stem().map(|s| s.to_string_lossy().into_owned()))
                .collect();
            for f in entries(&m) {
                let name = file_name(&f);
                let rel = format!("{rel}/{name}");
                if f.is_dir() && name == "_dev" {
                    err.push(format!("{rel}: a `_dev` directory in results/; {DEV_HOME}"));
                } else if f.is_dir() && name == UNITS_DIR {
                    err.extend(units_problems(&f, &rel, &run_ids));
                } else if f.is_dir() {
                    err.push(format!(
                        "{rel}/: a directory in a method directory (a run directory?); results/ holds \
                                      only <run_id>.json records; {DEV_HOME}"
                    ));
                } else if !is_json(&f) {
                    err.push(format!("{rel}: not a <run_id>.json record; {DEV_HOME}"));
                } else {
                    err.extend(json_file_problem(&f, &rel));
                    err.extend(rescored_problem(&f, &rel, &m));
                }
            }
        }
    }
    err
}

/// A record that scores a run again (`rescored_from`) names an older run record beside it, and never another
/// re-score, so that the pages can count the run once; nor a smoke run, which no page counts, unless it is named as a
/// smoke record itself.
fn rescored_problem(f: &Path, rel: &str, method_dir: &Path) -> Option<String> {
    let r = records::Record::load(f).ok()?;
    let from = r.rescored_from.as_deref()?;
    if from.is_empty() || from.contains(['/', '\\']) {
        return Some(format!("{rel}: rescored_from {from:?} is not a run id"));
    }
    let smoke = |name: &str| name.ends_with(records::SMOKE_SUFFIX);
    let why = match records::Record::load(&method_dir.join(format!("{from}.json"))) {
        Err(_) => "has no record beside it",
        Ok(o) if o.rescored_from.is_some() => "is itself a re-score; name the run it scored",
        Ok(o) if o.run_id() >= r.run_id() => "is not older than this record",
        Ok(_) if smoke(&format!("{from}.json")) && !smoke(&file_name(f)) => "is a smoke run; score a full run again",
        Ok(_) => return None,
    };
    Some(format!("{rel}: rescored_from {from:?} {why}"))
}

/// The units/ directory of a method: flat `<run_id>.<what>.json` exports of the records beside it (`run_ids`).
fn units_problems(dir: &Path, rel: &str, run_ids: &[String]) -> Vec<String> {
    let mut err = Vec::new();
    for f in entries(dir) {
        let name = file_name(&f);
        let rel = format!("{rel}/{name}");
        if f.is_dir() {
            err.push(format!(
                "{rel}/: a directory in units/; units/ holds flat <run_id>.<what>.json exports of the records \
                 beside it; {DEV_HOME}"
            ));
        } else if !is_json(&f) {
            err.push(format!(
                "{rel}: units/ holds .json exports only (no other per-unit files until a licence decision \
                 allows them); {DEV_HOME}"
            ));
        } else if !run_ids.iter().any(|id| name.starts_with(&format!("{id}."))) {
            err.push(format!(
                "{rel}: no <run_id>.json record beside units/ names this export (expected \
                 <run_id>.<what>.json); {DEV_HOME}"
            ));
        } else {
            err.extend(json_file_problem(&f, &rel));
        }
    }
    err
}

/// A JSON file under results/, read as `synaptext report` reads records (bare `NaN` is null).
fn json_file_problem(f: &Path, rel: &str) -> Option<String> {
    let text = std::fs::read_to_string(f).unwrap_or_default();
    match records::parse_value(&text) {
        Err(e) => Some(format!("{rel}: not JSON ({e})")),
        Ok(v) => dev_record_problem(&v).map(|why| format!("{rel}: {why}; {DEV_HOME}")),
    }
}

fn is_json(p: &Path) -> bool {
    p.extension().and_then(|x| x.to_str()) == Some("json")
}

/// Why a parsed record under results/ is not a record of an upstream run, or None when it is one.
fn dev_record_problem(v: &Value) -> Option<String> {
    let Some(o) = v.as_object() else { return Some("not a JSON object".into()) };
    if o.get("kind").and_then(Value::as_str) == Some("dev") {
        return Some("its kind is \"dev\"".into());
    }
    if let Some(l) = o.get("lineage").filter(|l| !l.is_null()) {
        let kind = l.as_str().or_else(|| l.get("kind").and_then(Value::as_str));
        if kind != Some("upstream") {
            let k = kind.map(|k| format!("\"{k}\"")).unwrap_or_else(|| "missing".into());
            return Some(format!("its lineage kind is {k}, not \"upstream\""));
        }
    }
    if o.contains_key("comparison_dev") {
        return Some("it has a comparison_dev (a dev record)".into());
    }
    if let Some(raw) = o.get("raw_dir").and_then(Value::as_str) {
        if raw.split(['/', '\\']).any(|c| c == "_dev") {
            return Some(format!("its raw_dir {raw} is under a `_dev` directory (a dev run)"));
        }
    }
    None
}

/// The entries of `dir` by name, without OS clutter (`OS_CLUTTER`); empty when `dir` does not exist.
fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| !OS_CLUTTER.contains(&file_name(p).as_str()))
                .collect()
        })
        .unwrap_or_default();
    out.sort();
    out
}

fn file_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// A target's own `tolerance_points` replaces its experiment's abs_gap tolerance (`effective_criterion`), so it
/// needs a points target and an experiment tolerance to replace; otherwise `synaptext report` would silently ignore it.
fn target_tolerance_problem(t: &targets::Target, exp: Option<&Experiment>) -> Option<String> {
    let why = if t.is_count() {
        "it is a count target, which is judged with its experiment's tolerance_count".to_string()
    } else {
        match exp {
            None => format!("no experiment lists method {} of family {}", t.method, t.family),
            Some(e) if e.criterion != CriterionKind::AbsGap => {
                format!(
                    "experiment {} uses criterion {}, which has no tolerance_points to replace",
                    e.id,
                    e.criterion.id()
                )
            }
            Some(e) if e.tolerance_points.is_none() => format!("experiment {} has none to replace", e.id),
            Some(_) => return None,
        }
    };
    Some(format!(
        "pipeline/published/targets.csv line {}: target {} sets tolerance_points, but {why}",
        t.line, t.target_id
    ))
}

/// A relative criterion needs a non-zero published value (its bound is a fraction of it, and its sign is checked),
/// and a range criterion needs an interval for every point target of the experiment.
fn criterion_problem(t: &targets::Target, exp: Option<&Experiment>) -> Option<String> {
    let e = exp?;
    if t.is_count() {
        return None;
    }
    let at = format!("pipeline/published/targets.csv line {}: target {}", t.line, t.target_id);
    match e.criterion {
        CriterionKind::Relative if t.value == 0.0 => {
            Some(format!("{at} is checked with experiment {}'s relative criterion, but its value is 0", e.id))
        }
        CriterionKind::Range if !e.ranges.contains_key(&t.target_id) => Some(format!(
            "{at} is checked with experiment {}'s range criterion, but ranges has no interval for it",
            e.id
        )),
        _ => None,
    }
}

/// A run script that checks a comparison itself writes the tolerance it used on the row (`tolerance`, a fraction
/// of the 0-1 scale, or `tolerance_points`). That rule must be the row's declared criterion: abs_gap with the same
/// tolerance. Only the latest record with a row for the target is read; older runs may predate a
/// change of the declared criterion.
fn runner_criterion_problem(repo: &Path, t: &targets::Target, exp: Option<&Experiment>) -> Option<String> {
    let files = records::all(&records::method_dir(repo, &t.family, &t.method)).ok()?;
    let (rec, row) = files.iter().rev().find_map(|p| {
        let r = records::Record::load(p).ok()?;
        let c = r.row_of(&t.target_id, &t.metric_key)?.clone();
        Some((r, c))
    })?;
    let runner = row.tolerance_points.or(row.tolerance.map(|f| 100.0 * f))?;
    let unit = if t.is_count() { Unit::Count } else { Unit::Points };
    let declared = effective_criterion(t, unit, exp).map(|(c, _)| c);
    let same = matches!(declared, Some(Criterion::AbsGap { tolerance }) if unit == Unit::Points
        && (tolerance - runner).abs() < 1e-6);
    if same {
        return None;
    }
    let declared = declared.map_or_else(|| "none".to_string(), |c| c.text(unit, t.value));
    Some(format!(
        "{}: the run script checked target {} with |gap| ≤ {} pts, but the row declares {declared}: declare the \
         runner's criterion in pipeline/published/targets.csv or pipeline/experiments.toml",
        rel(repo, &rec.path),
        t.target_id,
        super::markdown::num(Some(runner))
    ))
}

/// The latest record with a row for the target must hold the target's metric: after a corrected `metric_key` the record is
/// aggregated again, or `synaptext report` has no value to compare.
fn record_metric_problem(repo: &Path, t: &targets::Target) -> Option<String> {
    let files = records::all(&records::method_dir(repo, &t.family, &t.method)).ok()?;
    let rec =
        files.iter().rev().filter_map(|p| records::Record::load(p).ok()).find(|r| r.row(&t.target_id).is_some())?;
    if rec.row_of(&t.target_id, &t.metric_key).is_some() {
        return None;
    }
    Some(format!(
        "{}: the row for target {} holds metric {:?}, but pipeline/published/targets.csv line {} compares {:?}: aggregate \
         the run again with that metric, or correct metric_key",
        rel(repo, &rec.path),
        t.target_id,
        rec.row(&t.target_id).and_then(|r| r.metric.as_deref()).unwrap_or_default(),
        t.line,
        t.metric_key
    ))
}

/// An experiment that owns comparisons states its setup differences (`["none"]` when there are none; a planned one
/// may leave them for later, as `synaptext method new` does, since nothing runs it until its status changes), and a range
/// criterion's intervals name targets the experiment owns.
fn experiment_criterion_problems(e: &Experiment, owned: &[&targets::Target]) -> Vec<String> {
    let mut err = Vec::new();
    if e.criterion == CriterionKind::MeasuredOnly && !owned.is_empty() {
        let ids: Vec<&str> = owned.iter().map(|t| t.target_id.as_str()).collect();
        err.push(format!(
            "experiment {}: criterion measured_only, but it owns targets in pipeline/published/targets.csv ({}); give it \
             the criterion they are checked with",
            e.id,
            ids.join(", ")
        ));
    }
    if !owned.is_empty() && e.setup_differences.is_empty() && e.status != "planned" {
        err.push(format!(
            "experiment {}: setup_differences is required on an experiment with comparisons ({} in \
             pipeline/published/targets.csv); write [\"none\"] when there are none",
            e.id,
            owned.len()
        ));
    }
    for id in e.ranges.keys() {
        if !owned.iter().any(|t| &t.target_id == id) {
            err.push(format!("experiment {}: ranges.{id} names no target of this experiment", e.id));
        }
    }
    err
}

fn rel(repo: &Path, p: &Path) -> String {
    p.strip_prefix(repo).unwrap_or(p).display().to_string()
}

#[cfg(test)]
mod tests {
    use super::super::testutil::fixture;
    use super::*;

    fn exp(id: &str, family: &str, module: &str, extra: &str) -> String {
        format!(
            "[[experiment]]\nid = \"{id}\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"{family}\"\nenv = \"core\"\n\
             module = \"{module}\"\nprocs = 1\nstatus = \"planned\"\n{extra}\n"
        )
    }

    fn ds(name: &str, dest: &str, sources: &str) -> String {
        format!("name = \"{name}\"\ndescription = \"d\"\nlicense = \"CC0\"\ndest = \"{dest}\"\n{sources}")
    }

    const S3: &str = "[[source]]\nkind = \"s3\"\nbucket_url = \"https://x\"\nprefix = \"p/\"\n";

    fn has(list: &[String], needle: &str) -> bool {
        list.iter().any(|m| m.contains(needle))
    }

    #[test]
    fn an_experiment_needs_a_one_line_display_name() {
        let no_name = exp("E1", "fam", "families.fam.run", "methods = [\"m\"]").replace("name = \"t\"\n", "");
        for (toml, want) in [
            (no_name, "experiment E1: no name"),
            (
                exp("E1", "fam", "families.fam.run", "methods = [\"m\"]").replace("name = \"t\"", "name = \"a | b\""),
                "experiment E1: name must be one line",
            ),
        ] {
            let f = fixture(&toml, &[("a", &ds("a", "a", S3))]);
            let (err, _) = f.cfg.validate(&f.paths, false);
            assert!(has(&err, want), "{err:?}");
        }
    }

    #[test]
    fn clean_pipeline_has_no_layout_findings() {
        let f = fixture(&exp("E1", "fam", "families.fam.run", "methods = [\"m\"]"), &[("a", &ds("a", "a", S3))]);
        let (err, warn) = f.cfg.validate(&f.paths, false);
        assert!(err.is_empty(), "{err:?}");
        // Only the module file and python env (absent in a synthetic checkout) are flagged.
        assert!(warn.iter().all(|w| w.contains("module file") || w.contains("python")), "{warn:?}");
    }

    #[test]
    fn missing_family_directory_warns_once_and_errors_under_strict_when_not_planned() {
        let text = exp("E1", "ghost", "families.ghost.a", "") + &exp("E2", "ghost", "families.ghost.b", "");
        let f = fixture(&text, &[]);
        let (err, warn) = f.cfg.validate(&f.paths, false);
        assert!(err.is_empty(), "{err:?}");
        let hits: Vec<_> = warn.iter().filter(|w| w.contains("families/ghost/ not found")).collect();
        assert_eq!(hits.len(), 1, "{warn:?}");
        assert!(hits[0].contains("(E1, E2)"));
        let (err, _) = f.cfg.validate(&f.paths, true);
        assert!(!has(&err, "families/ghost/"), "all planned: still a warning under --strict");

        let ready = exp("E1", "ghost", "families.ghost.a", "methods = [\"m\"]\ntolerance_points = 0.5")
            .replace("planned", "ready");
        let f = fixture(&ready, &[]);
        let (err, _) = f.cfg.validate(&f.paths, true);
        assert!(has(&err, "families/ghost/ not found"), "{err:?}");
    }

    #[test]
    fn duplicate_nested_and_manifest_dests_are_errors() {
        let f = fixture(
            "",
            &[
                ("a", &ds("a", "shared", S3)),
                ("b", &ds("b", "shared/", S3)),
                ("c", &ds("c", "shared/sub", S3)),
                ("d", &ds("d", "_manifests", S3)),
                ("e", &ds("e", "e", S3)),
            ],
        );
        let (err, _) = f.cfg.validate(&f.paths, false);
        assert!(has(&err, "datasets a and b have the same dest \"shared\""), "{err:?}");
        assert!(has(&err, "datasets a and c have nested dests"), "{err:?}");
        assert!(has(&err, "dataset d: dest \"_manifests\" is the manifest directory"), "{err:?}");
        assert!(!has(&err, "dataset e"), "{err:?}");
    }

    #[test]
    fn experiment_names_modules_threads_and_tolerance() {
        let text = exp("E 1", "fam", "families.fam.run", "")
            + &exp("E2", "../x", "families.x.run", "")
            + &exp("E3", "fam", "families/fam/run.py", "methods = [\"a/b\"]\nthreads = 0\ntolerance_points = 0.0")
            + &exp("E4", "fam", "bench.selftest", "tolerance_points = nan");
        let f = fixture(&text, &[]);
        let (err, warn) = f.cfg.validate(&f.paths, false);
        assert!(has(&err, "experiment \"E 1\": id must be"), "{err:?}");
        assert!(has(&err, "experiment E2: family \"../x\" must be a single path segment"), "{err:?}");
        assert!(has(&err, "experiment E3: method \"a/b\" must be a single path segment"), "{err:?}");
        assert!(
            has(&err, "experiment E3: module \"families/fam/run.py\" is not a dotted Python module name"),
            "{err:?}"
        );
        assert!(has(&err, "experiment E3: threads must be positive"), "{err:?}");
        assert!(has(&err, "experiment E3: tolerance_points must be a positive number, not 0"), "{err:?}");
        assert!(has(&err, "experiment E4: tolerance_points must be a positive number, not NaN"), "{err:?}");
        assert!(has(&warn, "experiment E4: module bench.selftest is outside families/fam/"), "{warn:?}");
    }

    #[test]
    fn two_experiments_writing_one_results_directory() {
        let same = exp("E1", "fam", "families.fam.a", "methods = [\"m\"]\ntolerance_points = 0.5")
            + &exp("E2", "fam", "families.fam.b", "methods = [\"m\"]\ntolerance_points = 0.5")
            + &exp("E3", "other", "families.other.c", "methods = [\"m\"]\ntolerance_points = 1.0");
        let f = fixture(&same, &[]);
        let (err, warn) = f.cfg.validate(&f.paths, false);
        assert!(has(&warn, "results/fam/m/ is written by several experiments (E1, E2)"), "{warn:?}");
        assert!(!has(&err, "results/fam/m/") && !has(&warn, "results/other/m/"), "{err:?} {warn:?}");

        let differ = same.replacen("tolerance_points = 0.5", "tolerance_points = 2.0", 1);
        let f = fixture(&differ, &[]);
        let (err, _) = f.cfg.validate(&f.paths, false);
        assert!(
            has(
                &err,
                "(E1, E2); `synaptext report` cannot tell their records apart, and their criteria or tolerance_points differ"
            ),
            "{err:?}"
        );
    }

    #[test]
    fn http_files_duplicate_paths_bad_checksums_and_unverifiable() {
        let http = "[[source]]\nkind = \"http\"\ndest_subdir = \"raw\"\n\
                    [[source.file]]\nurl = \"https://x/1\"\npath = \"a.bin\"\nsha256 = \"abc\"\n\
                    [[source.file]]\nurl = \"https://x/2\"\npath = \"a.bin\"\nmd5 = \"0123456789abcdef0123456789abcdef\"\n\
                    [[source.file]]\nurl = \"https://x/3\"\npath = \"b.bin\"\n\
                    [[source]]\nkind = \"http\"\n\
                    [[source.file]]\nurl = \"https://x/4\"\npath = \"raw/a.bin\"\nsize = 5\nmd5 = \"xyz\"\n";
        let f = fixture("", &[("h", &ds("h", "h", http))]);
        let (err, warn) = f.cfg.validate(&f.paths, false);
        assert!(has(&err, "dataset h: raw/a.bin: sha256 must be 64 hex characters"), "{err:?}");
        assert_eq!(err.iter().filter(|e| e.contains("two http files write \"raw/a.bin\"")).count(), 2, "{err:?}");
        assert!(has(&err, "dataset h: raw/a.bin: md5 must be 32 hex characters"), "{err:?}");
        assert!(has(&warn, "dataset h: raw/b.bin: no size, sha256 or md5"), "{warn:?}");
    }

    const TARGETS: &str = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
                           a,fam,m,ds,inner,loso,participant,10,0.25,own_prior,src,\n\
                           b,fam,orphan,ds,inner,loso,participant,10,0.25,own_prior,src,\n\
                           c,fam,orphan,ds,pron,loso,participant,10,0.25,own_prior,src,\n";

    #[test]
    fn targets_methods_must_be_covered_and_done_experiments_need_a_record() {
        let done = exp(
            "E1",
            "fam",
            "families.fam.run",
            "methods = [\"m\"]\ntolerance_points = 0.5\nsetup_differences = [\"none\"]",
        )
        .replace("planned", "done");
        let f = fixture(&done, &[]);
        let repo = &f.paths.repo;
        let (n, err, warn) = check_results(repo, &f.cfg);
        assert_eq!(n, None, "no targets.csv yet");
        assert!(err.is_empty());
        assert!(has(&warn, "experiment E1: status is done but results/fam/m/ has no non-smoke record"), "{warn:?}");

        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(targets::path(repo), TARGETS).unwrap();
        let rdir = records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&rdir).unwrap();
        std::fs::write(rdir.join("20261203T000000Z-smoke.json"), "{}").unwrap();
        let (n, err, warn) = check_results(repo, &f.cfg);
        assert_eq!(n, Some(3));
        assert!(err.is_empty(), "{err:?}");
        assert!(has(&warn, "method orphan of family fam is not in any experiment's methods, so `synaptext report` has no tolerance for b, c"), "{warn:?}");
        assert!(has(&warn, "status is done but"), "a smoke record does not count: {warn:?}");

        std::fs::write(rdir.join("20261203T000001Z-h1.json"), "{}").unwrap();
        let (_, _, warn) = check_results(repo, &f.cfg);
        assert!(!has(&warn, "status is done but"), "{warn:?}");
    }

    #[test]
    fn a_target_tolerance_needs_a_points_target_and_an_experiment_tolerance_to_replace() {
        let none = "\nsetup_differences = [\"none\"]";
        let exps = exp("E1", "fam", "families.fam.a", &format!("methods = [\"m\"]\ntolerance_points = 2.0{none}"))
            + &exp("E2", "fam", "families.fam.b", &format!("methods = [\"p\"]{none}"));
        let f = fixture(&exps, &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        let csv = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,tolerance_points,kind,source,notes\n\
                   ok,fam,m,ds,S1,bertscore,story,1 participant,0.8,1.0,published,src,\n\
                   plain,fam,m,ds,S1,bleu1,story,1 participant,0.2,,published,src,\n\
                   count,fam,m,ds,S1,session.n_sig,session,10 participants,1,1.0,published,src,\n\
                   untol,fam,p,ds,S1,bertscore,story,1 participant,0.8,1.0,published,src,\n\
                   orphan,fam,q,ds,S1,bertscore,story,1 participant,0.8,1.0,published,src,\n";
        std::fs::write(targets::path(repo), csv).unwrap();
        let (n, err, _) = check_results(repo, &f.cfg);
        assert_eq!(n, Some(5));
        assert!(has(&err, "line 4: target count sets tolerance_points, but it is a count target"), "{err:?}");
        assert!(
            has(&err, "line 5: target untol sets tolerance_points, but experiment E2 has none to replace"),
            "{err:?}"
        );
        assert!(
            has(&err, "line 6: target orphan sets tolerance_points, but no experiment lists method q of family fam"),
            "{err:?}"
        );
        assert_eq!(err.len(), 3, "ok and plain are valid: {err:?}");
    }

    const CSV_HEAD: &str =
        "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,tolerance_points,kind,source,notes\n";

    #[test]
    fn every_experiment_with_comparisons_states_its_setup_differences() {
        // The helper's experiments are planned, and a planned one may leave setup_differences for later.
        let e1 = exp("E1", "fam", "families.fam.a", "methods = [\"m\"]\ntolerance_points = 2.0");
        let exps = e1.replace("planned", "ready")
            + &exp("E2", "fam", "families.fam.b", "methods = [\"p\"]\nsetup_differences = [\"none\"]")
            + &exp("E3", "fam", "families.fam.c", "methods = [\"z\"]");
        let f = fixture(&exps, &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        let csv = format!(
            "{CSV_HEAD}a,fam,m,ds,S1,bleu1,story,1 participant,0.2,,published,src,\n\
             b,fam,p,ds,S1,bleu1,story,1 participant,0.2,,published,src,\n"
        );
        std::fs::write(targets::path(repo), csv).unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert_eq!(
            err,
            ["experiment E1: setup_differences is required on an experiment with comparisons (1 in \
              pipeline/published/targets.csv); write [\"none\"] when there are none"],
            "E2 says none; E3 owns no comparison"
        );
        let planned = e1 + &exp("E3", "fam", "families.fam.c", "methods = [\"z\"]");
        let f = fixture(&planned, &[]);
        std::fs::create_dir_all(f.paths.repo.join("pipeline/published")).unwrap();
        std::fs::write(
            targets::path(&f.paths.repo),
            format!("{CSV_HEAD}a,fam,m,ds,S1,bleu1,story,1 participant,0.2,,published,src,\n"),
        )
        .unwrap();
        assert_eq!(check_results(&f.paths.repo, &f.cfg).1, Vec::<String>::new(), "E1 is planned");
    }

    #[test]
    fn a_runner_checked_criterion_must_be_the_declared_one() {
        // record_tang2023.py's shape: each row says the tolerance it was checked with, BERTScore 0.01.
        let exps = exp(
            "E5.2",
            "fam",
            "families.fam.a",
            "methods = [\"m\"]\ntolerance_points = 2.0\nsetup_differences = [\"none\"]",
        );
        let f = fixture(&exps, &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        let rdir = records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&rdir).unwrap();
        std::fs::write(
            rdir.join("20261204T000000Z-s1.json"),
            r#"{"run_id":"20261204T000000Z-s1","comparison":[
                {"target_id":"wer","published":0.94,"measured":0.93,"gap_points":-1.0,"tolerance":0.02},
                {"target_id":"bert","published":0.81,"measured":0.80,"gap_points":-1.0,"tolerance":0.01},
                {"target_id":"pts","published":0.5,"measured":0.5,"gap_points":0.0,"tolerance_points":2.0},
                {"target_id":"free","published":0.5,"measured":0.5,"gap_points":0.0,"tolerance":null}]}"#,
        )
        .unwrap();
        let rows = |bert_tol: &str| {
            format!(
                "{CSV_HEAD}wer,fam,m,ds,S1,wer,story,1 participant,0.94,,published,src,\n\
                 bert,fam,m,ds,S1,bertscore,story,1 participant,0.81,{bert_tol},published,src,\n\
                 pts,fam,m,ds,S1,meteor,story,1 participant,0.5,,published,src,\n\
                 free,fam,m,ds,S1,bleu1,story,1 participant,0.5,,published,src,\n"
            )
        };
        std::fs::write(targets::path(repo), rows("1.0")).unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert!(err.is_empty(), "BERTScore's 1 point is declared on its row: {err:?}");

        // The row's own tolerance removed: the runner still checks 1 point, the row would say 2.
        std::fs::write(targets::path(repo), rows("")).unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert_eq!(err.len(), 1, "{err:?}");
        assert!(
            has(&err, "results/fam/m/20261204T000000Z-s1.json: the run script checked target bert with |gap| ≤ 1 pts, but the row declares ±2 pts"),
            "{err:?}"
        );

        // A relative criterion is not the runner's abs_gap either.
        let rel = exps.replace("tolerance_points = 2.0", "criterion = \"relative\"\nrelative_fraction = 0.5");
        let f2 = fixture(&rel, &[]);
        let repo2 = &f2.paths.repo;
        std::fs::create_dir_all(repo2.join("pipeline/published")).unwrap();
        std::fs::create_dir_all(records::method_dir(repo2, "fam", "m")).unwrap();
        std::fs::copy(
            rdir.join("20261204T000000Z-s1.json"),
            records::method_dir(repo2, "fam", "m").join("20261204T000000Z-s1.json"),
        )
        .unwrap();
        std::fs::write(targets::path(repo2), rows("")).unwrap();
        let (_, err, _) = check_results(repo2, &f2.cfg);
        assert_eq!(err.len(), 3, "wer, bert and pts: {err:?}");
        assert!(
            has(&err, "checked target wer with |gap| ≤ 2 pts, but the row declares same sign, within half of 94"),
            "{err:?}"
        );
    }

    /// A corrected metric_key without a new record would put the old metric's value under the new name.
    #[test]
    fn a_records_row_must_hold_the_targets_metric() {
        let exps = exp(
            "E1",
            "fam",
            "families.fam.a",
            "methods = [\"m\"]\ntolerance_points = 2.0\nsetup_differences = [\"none\"]",
        );
        let f = fixture(&exps, &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        let rdir = records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&rdir).unwrap();
        let record = |run: &str, metric: &str| {
            let row = format!(r#"{{"target_id":"a",{metric}"published":0.2,"measured":0.2,"gap_points":0.0}}"#);
            let body = format!(r#"{{"run_id":"{run}","comparison":[{row}]}}"#);
            std::fs::write(rdir.join(format!("{run}.json")), body).unwrap();
        };
        std::fs::write(
            targets::path(repo),
            format!("{CSV_HEAD}a,fam,m,ds,S1,bleu1,story,1 participant,0.2,,published,src,\n"),
        )
        .unwrap();
        record("20261204T000000Z-r", "\"metric\":\"bleu1_sentence\",");
        let err = check_results(repo, &f.cfg).1;
        assert_eq!(err.len(), 1, "{err:?}");
        assert!(
            has(
                &err,
                "results/fam/m/20261204T000000Z-r.json: the row for target a holds metric \"bleu1_sentence\", but"
            ) && has(&err, "line 2 compares \"bleu1\""),
            "{err:?}"
        );
        // A later record with the target's metric, or one that names none, settles it.
        for metric in ["\"metric\":\"bleu1\",", ""] {
            record("20261205T000000Z-r", metric);
            assert_eq!(check_results(repo, &f.cfg).1, Vec::<String>::new(), "{metric:?}");
        }
    }

    #[test]
    fn criterion_fields_are_checked() {
        let base = "methods = [\"m\"]\nsetup_differences = [\"none\"]\n";
        let ready =
            |extra: &str| exp("E1", "fam", "families.fam.a", &format!("{base}{extra}")).replace("planned", "ready");
        let errs = |extra: &str| {
            let f = fixture(&ready(extra), &[]);
            f.cfg.validate(&f.paths, false).0
        };
        assert!(has(&errs("criterion = \"relative\""), "criterion relative needs relative_fraction"));
        assert!(has(&errs("criterion = \"relative\"\nrelative_fraction = 1.5"), "relative_fraction must be in (0, 1]"));
        assert!(has(
            &errs("criterion = \"relative\"\nrelative_fraction = 0.5\ntolerance_points = 2.0"),
            "tolerance_points is not used by criterion relative"
        ));
        assert!(has(
            &errs("tolerance_points = 2.0\nrelative_fraction = 0.5"),
            "relative_fraction is not used by criterion abs_gap"
        ));
        assert!(has(&errs("criterion = \"range\""), "criterion range needs ranges"));
        assert!(has(
            &errs("criterion = \"range\"\n[experiment.ranges]\na = [0.9, 0.6]"),
            "ranges.a must be [low, high]"
        ));
        assert!(has(
            &errs("tolerance_points = 2.0\n[experiment.ranges]\na = [0.6, 0.9]"),
            "ranges is not used by criterion abs_gap"
        ));
        let blank = exp(
            "E1",
            "fam",
            "families.fam.a",
            "methods = [\"m\"]\ntolerance_points = 2.0\nsetup_differences = [\" \"]",
        )
        .replace("planned", "ready");
        let fb = fixture(&blank, &[]);
        assert!(has(&fb.cfg.validate(&fb.paths, false).0, "setup_differences has an empty item"));
        for ok in [
            "tolerance_points = 2.0",
            "criterion = \"relative\"\nrelative_fraction = 0.5",
            "criterion = \"range\"\n[experiment.ranges]\na = [0.6, 0.9]",
        ] {
            assert!(
                !errs(ok).iter().any(|e| e.contains("criterion") || e.contains("tolerance") || e.contains("ranges")),
                "{ok}: {:?}",
                errs(ok)
            );
        }

        // Against targets.csv: a range needs an interval for each point target and names only its own targets; a
        // relative criterion needs a non-zero published value; a target tolerance has nothing to replace.
        let f = fixture(&ready("criterion = \"range\"\n[experiment.ranges]\na = [0.6, 0.9]\nghost = [0.1, 0.2]"), &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        let csv = format!(
            "{CSV_HEAD}a,fam,m,ds,S1,acc,story,1 participant,0.75,,published,src,\n\
             b,fam,m,ds,S1,acc,story,1 participant,0.75,,published,src,\n\
             c,fam,m,ds,S1,session.n_sig,story,1 participant,1,,published,src,\n"
        );
        std::fs::write(targets::path(repo), &csv).unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert!(
            has(&err, "target b is checked with experiment E1's range criterion, but ranges has no interval for it"),
            "{err:?}"
        );
        assert!(has(&err, "experiment E1: ranges.ghost names no target of this experiment"), "{err:?}");
        assert_eq!(err.len(), 2, "c is a count target: {err:?}");

        let f = fixture(&ready("criterion = \"relative\"\nrelative_fraction = 0.5"), &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        let csv = format!(
            "{CSV_HEAD}z,fam,m,ds,S1,acc,story,1 participant,0,,published,src,\n\
             t,fam,m,ds,S1,acc,story,1 participant,0.3,1.0,published,src,\n"
        );
        std::fs::write(targets::path(repo), &csv).unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert!(
            has(&err, "target z is checked with experiment E1's relative criterion, but its value is 0"),
            "{err:?}"
        );
        assert!(has(&err, "target t sets tolerance_points, but experiment E1 uses criterion relative, which has no tolerance_points to replace"), "{err:?}");
    }

    #[test]
    fn measured_only_takes_no_parameter_and_owns_no_target() {
        let base = "methods = [\"m\"]\nsetup_differences = [\"none\"]\ncriterion = \"measured_only\"\n";
        let done =
            |extra: &str| exp("E1", "fam", "families.fam.a", &format!("{base}{extra}")).replace("planned", "done");
        let f = fixture(&done(""), &[]);
        let (err, _) = f.cfg.validate(&f.paths, false);
        assert!(!err.iter().any(|e| e.contains("criterion") || e.contains("tolerance")), "{err:?}");
        let f = fixture(&done("tolerance_points = 2.0"), &[]);
        assert!(has(&f.cfg.validate(&f.paths, false).0, "tolerance_points is not used by criterion measured_only"));

        let f = fixture(&done(""), &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(
            targets::path(repo),
            format!("{CSV_HEAD}a,fam,m,ds,S1,acc,story,1 participant,0.75,,published,src,\n"),
        )
        .unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert!(
            has(
                &err,
                "experiment E1: criterion measured_only, but it owns targets in pipeline/published/targets.csv (a)"
            ),
            "{err:?}"
        );
    }

    #[test]
    fn broken_targets_csv_is_an_error() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(targets::path(repo), "target_id,family\na,b\n").unwrap();
        let (n, err, _) = check_results(repo, &f.cfg);
        assert_eq!(n, None);
        assert!(has(&err, "pipeline/published/targets.csv: parsing") && has(&err, "missing column(s)"), "{err:?}");
    }

    /// A real record of main, copied into a fixture checkout.
    fn real_record() -> Value {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../results/reading_eeg/disjoint_split_e25/20261208T224706Z-e25.json");
        serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap()
    }

    #[test]
    fn results_hold_upstream_records_only() {
        let f = fixture(&exp("E1", "fam", "families.fam.run", "methods = [\"m\"]"), &[]);
        let repo = &f.paths.repo;
        let dir = records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(repo.join("results").join("index.json"), "{}").unwrap();
        let real = real_record();
        assert!(real.get("kind").is_none() && real.get("lineage").is_none(), "main's records have neither field");
        let put = |name: &str, v: &Value| std::fs::write(dir.join(name), serde_json::to_string(v).unwrap()).unwrap();
        put("20261208T224706Z-e25.json", &real);
        let mut lin = real.clone();
        lin["lineage"] = serde_json::json!({"kind": "upstream"});
        put("20261208T224707Z-e25.json", &lin);
        std::fs::write(dir.join(".DS_Store"), "").unwrap();
        std::fs::write(repo.join("results").join(".DS_Store"), "").unwrap();
        // Python's json.dumps writes a bare NaN (E4.3's run_megxl.py can); synaptext report reads it as null, so must check
        let nan = r#"{"run_id": "20261208T224708Z-e25", "x": NaN}"#;
        std::fs::write(dir.join("20261208T224708Z-e25.json"), nan).unwrap();
        // per-unit exports of a record beside units/ (Tang E5.3 per-window scores, with a NaN as main's S3 file has)
        let units = dir.join("units");
        std::fs::create_dir_all(&units).unwrap();
        std::fs::write(units.join("20261208T224706Z-e25.windows.json"), r#"{"windows": [0.1, NaN]}"#).unwrap();
        std::fs::write(units.join(".DS_Store"), "").unwrap();
        assert!(results_tree_problems(repo, &f.cfg).is_empty(), "{:?}", results_tree_problems(repo, &f.cfg));
        assert!(check_results(repo, &f.cfg).1.is_empty());

        // each wrong entry alone, then removed: path under results/, contents (None: a directory), the message
        let alone = |rel: &str, body: Option<&str>, needle: &str| {
            let p = repo.join("results").join(rel);
            match body {
                Some(b) => std::fs::write(&p, b).unwrap(),
                None => std::fs::create_dir_all(&p).unwrap(),
            }
            let err = results_tree_problems(repo, &f.cfg);
            assert!(err.len() == 1 && err[0].contains(needle), "{rel}: {err:?}");
            match body {
                Some(_) => std::fs::remove_file(&p).unwrap(),
                None => std::fs::remove_dir_all(&p).unwrap(),
            }
        };
        alone("fam/m/units/units.jsonl.gz", Some(""), "units/ holds .json exports only");
        alone("fam/m/units/20261208T224706Z-e25.json.gz", Some(""), "units/ holds .json exports only");
        alone("fam/m/units/20261208T224706Z-e25.r3", None, "a directory in units/");
        alone("fam/m/units/20261208T224706Z-e25.dev.json", Some(r#"{"kind": "dev"}"#), "its kind is \"dev\"");
        alone("fam/m/units/20261299T000000Z-x.windows.json", Some("{}"), "no <run_id>.json record beside units/");
        alone("fam/m/_dev", None, "fam/m/_dev: a `_dev` directory in results/");
        alone("fam/m/.cache", None, "fam/m/.cache/: a directory in a method directory");
        alone("notes.txt", Some(""), "results/notes.txt: the top of results/ holds family directories");
        // the public repository's list of redactions is the one Markdown file the top may hold
        std::fs::write(repo.join("results").join("REDACTIONS.md"), "# Redactions\n").unwrap();
        assert!(results_tree_problems(repo, &f.cfg).is_empty(), "REDACTIONS.md is allowed");
        std::fs::remove_file(repo.join("results").join("REDACTIONS.md")).unwrap();

        let one = |name: &str, v: Value, needle: &str| {
            put(name, &v);
            let err = results_tree_problems(repo, &f.cfg);
            assert!(
                err.len() == 1 && err[0].contains(needle) && err[0].contains("design/dev-layer.md"),
                "{needle}: {err:?}"
            );
            assert!(has(&check_results(repo, &f.cfg).1, needle), "synaptext check reports it");
            std::fs::remove_file(dir.join(name)).unwrap();
        };
        let with = |k: &str, x: Value| {
            let mut v = real.clone();
            v[k] = x;
            v
        };
        one("a.json", with("kind", "dev".into()), "results/fam/m/a.json: its kind is \"dev\"");
        one("b.json", with("lineage", serde_json::json!({"kind": "variant"})), "lineage kind is \"variant\"");
        one("c.json", with("lineage", "anchor".into()), "lineage kind is \"anchor\"");
        one("d.json", with("lineage", serde_json::json!({"base": {}})), "lineage kind is missing");
        // the kind's name before the 2026-12-10 rename (no record ever carried it)
        one("h.json", with("lineage", serde_json::json!({"kind": "reproduction"})), "not \"upstream\"");
        one("e.json", with("comparison_dev", serde_json::json!({})), "comparison_dev");
        one("f.json", with("raw_dir", "/w/runs/_dev/p/c/r1".into()), "under a `_dev` directory");
        one("g.json", Value::from(3), "not a JSON object");
        std::fs::write(dir.join("h.json"), "{").unwrap();
        assert!(has(&results_tree_problems(repo, &f.cfg), "h.json: not JSON"));
        std::fs::remove_file(dir.join("h.json")).unwrap();

        // a re-score names an older run record beside it, and not another re-score
        let rescore = |id: &str, from: &str| {
            put(&format!("{id}.json"), &serde_json::json!({"run_id": id, "rescored_from": from}));
            let err = results_tree_problems(repo, &f.cfg);
            std::fs::remove_file(dir.join(format!("{id}.json"))).unwrap();
            err
        };
        assert_eq!(rescore("20261209T000000Z-r", "20261208T224706Z-e25"), Vec::<String>::new());
        for (id, from, why) in [
            ("20261209T000000Z-r", "20261207T000000Z-gone", "has no record beside it"),
            ("20261209T000000Z-r", "../m/20261208T224706Z-e25", "is not a run id"),
            ("20261209T000000Z-r", "", "is not a run id"),
            ("20261201T000000Z-r", "20261208T224706Z-e25", "is not older than this record"),
        ] {
            let err = rescore(id, from);
            assert!(err.len() == 1 && err[0].contains(why) && err[0].contains(id), "{from}: {err:?}");
        }
        put("20261209T000000Z-r.json", &serde_json::json!({"rescored_from": "20261208T224706Z-e25"}));
        let err = rescore("20261210T000000Z-r", "20261209T000000Z-r");
        assert!(err.len() == 1 && err[0].contains("is itself a re-score"), "{err:?}");
        std::fs::remove_file(dir.join("20261209T000000Z-r.json")).unwrap();
        // a smoke run is not scored again as a full one; a smoke record of it is
        put("20261209T000000Z-r-smoke.json", &serde_json::json!({"run_id": "20261209T000000Z-r-smoke"}));
        let err = rescore("20261210T000000Z-r", "20261209T000000Z-r-smoke");
        assert!(err.len() == 1 && err[0].contains("is a smoke run"), "{err:?}");
        assert_eq!(rescore("20261210T000000Z-r-smoke", "20261209T000000Z-r-smoke"), Vec::<String>::new());
        std::fs::remove_file(dir.join("20261209T000000Z-r-smoke.json")).unwrap();

        // a dev run directory copied in, a sidecar, a method no experiment lists, a `_dev` directory
        let run = dir.join("20261220T0812Z-r3");
        std::fs::create_dir_all(&run).unwrap();
        std::fs::write(run.join("record.json"), "{}").unwrap();
        std::fs::write(dir.join("units.jsonl.gz"), "").unwrap();
        std::fs::create_dir_all(repo.join("results/fam/ghost")).unwrap();
        std::fs::create_dir_all(repo.join("results/fam/_dev")).unwrap();
        std::fs::write(repo.join("results/fam/loose.json"), "{}").unwrap();
        let err = results_tree_problems(repo, &f.cfg);
        assert!(has(&err, "results/fam/m/20261220T0812Z-r3/: a directory in a method directory"), "{err:?}");
        assert!(has(&err, "results/fam/m/units.jsonl.gz: not a <run_id>.json record"), "{err:?}");
        assert!(has(&err, "results/fam/ghost/: no experiment in pipeline/experiments.toml lists method ghost"));
        assert!(has(&err, "results/fam/_dev: a `_dev` directory in results/"), "{err:?}");
        assert!(has(&err, "results/fam/loose.json: results/<family>/ holds method directories only"), "{err:?}");
        assert_eq!(err.len(), 5, "{err:?}");
    }

    /// What `synaptext train` / `synaptext test` write (synaptext.records.write_dev_record, through families/reading_eeg/dev/wang.py),
    /// copied into results/: the record alone, or the whole evaluation dir. `synaptext check` fails on either.
    #[test]
    fn a_dev_record_as_the_writer_writes_it_fails_the_check_under_results() {
        let f = fixture(&exp("E1", "fam", "families.fam.run", "methods = [\"m\"]"), &[]);
        let repo = &f.paths.repo;
        let dir = records::method_dir(repo, "fam", "m");
        std::fs::create_dir_all(&dir).unwrap();
        let rec = serde_json::json!({
            "family": "fam", "method": "m", "kind": "dev", "project": "p", "config": "anchor",
            "run_id": "20261220T081200Z-anchor", "split": "val", "seeds": [312, 1312, 2312], "smoke": false,
            "lineage": {"kind": "anchor", "base": {"method": "m", "upstream_tree": "0".repeat(40)},
                        "anchor_key": "m_p-1_000000000000"},
            "method_env": {"name": "e", "lock_sha256": "l", "gpu": "A100"},
            "protocol": {"id": "p@1", "sha256": "s", "manifest_sha256": "m", "labels_sha256": "b",
                         "scorers": {}, "controls": {}},
            "attestation": {"level": "ids"}, "guards": {"ok": true, "failed": [], "checks": {}},
            "units": {"path": "units.jsonl.gz", "sha256": "u", "n": 1,
                      "metrics": {"bleu1.torchmetrics_word@1": {"agg": "corpus_bleu", "order": 1, "higher_is_better": true}}},
            "summary": {"ar_eeg": {"bleu1.torchmetrics_word@1": {"seeds": {"312": 0.1}, "mean": 0.1, "seed_sd": null}}},
            "comparison": [],
        });
        std::fs::write(dir.join("20261220T081200Z-anchor.json"), rec.to_string()).unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert!(has(&err, "20261220T081200Z-anchor.json: its kind is \"dev\""), "{err:?}");
        std::fs::remove_file(dir.join("20261220T081200Z-anchor.json")).unwrap();

        let eval = dir.join("20261220T081200Z-anchor").join("val");
        std::fs::create_dir_all(&eval).unwrap();
        std::fs::write(eval.join("record.json"), rec.to_string()).unwrap();
        std::fs::write(eval.join("units.jsonl.gz"), "").unwrap();
        let (_, err, _) = check_results(repo, &f.cfg);
        assert!(has(&err, "results/fam/m/20261220T081200Z-anchor/: a directory in a method directory"), "{err:?}");
    }

    #[test]
    fn the_results_of_main_pass_the_dev_record_rules() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&Paths::for_tests(repo.clone(), tmp.path().to_path_buf())).unwrap();
        let err = results_tree_problems(&repo, &cfg);
        assert!(err.is_empty(), "{err:?}");
    }
}
