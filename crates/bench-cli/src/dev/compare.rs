//! `synaptext compare`: a dev run against its anchor (docs/design/dev-layer.md 3.9, 3.11 "The call"). Rust finds the two evaluation
//! dirs, builds the request from the locked protocol and the project's test-use ledger, runs
//! `python -m synaptext.compare` in the core env, and shows its result. For an anchor evaluated on test, it adds the
//! drift rows: the anchor's cells against our measured record of the protocol's `[drift]` experiment (E2.5 for
//! `zuco1-srnrtsr-disjoint`), each within or outside the tolerance.

use super::ledger;
use super::prereg;
use super::project::Project;
use super::resolve::{load_protocol_at, manifest_path};
use crate::output;
use crate::paths::Paths;
use crate::protocol::Protocol;
use crate::report::records;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const INPUTS: [&str; 4] = ["eeg", "noise", "zero", "shuffled"];
pub const DECODINGS: [(&str, &str); 2] = [("ar", "ar"), ("tf", "tf")];

pub fn read_json(p: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))
}

/// `<run dir>/<split>` (a run dir given), or the dir itself when it already is an evaluation dir; absolute, since the
/// comparison opens it from the checkout.
pub fn eval_dir(run: &Path, split: &str) -> Result<PathBuf> {
    let run = crate::paths::absolute(run);
    let d = if run.join("record.json").is_file() { run } else { run.join(split) };
    if !d.join("record.json").is_file() {
        bail!("{} has no record.json (expected a run dir <run_dir>/<split>/record.json; split {split})", d.display());
    }
    Ok(d)
}

/// The latest anchor run under `<runs>/_dev/_anchors/<key>/` with an evaluation of `split` whose guards passed.
pub fn find_anchor(runs: &Path, key: &str, split: &str) -> Result<PathBuf> {
    let dir = runs.join("_dev").join("_anchors").join(key);
    let mut found: Vec<PathBuf> =
        std::fs::read_dir(&dir).map(|rd| rd.filter_map(|e| e.ok().map(|e| e.path())).collect()).unwrap_or_default();
    found.sort();
    for run in found.iter().rev() {
        let rec = run.join(split).join("record.json");
        if let Ok(v) = read_json(&rec) {
            if v["guards"]["ok"] == json!(true) {
                return Ok(run.join(split));
            }
        }
    }
    bail!(
        "no anchor {key} with a {split} evaluation whose guards passed under {}; run `synaptext train <config> --anchor`{}",
        dir.display(),
        if split == "test" { " and `synaptext test <config> --anchor --run <run_id>`" } else { "" }
    )
}

/// The request of the comparison contract (docs/design/dev-layer.md 3.11, "The call").
pub fn request(
    variant: &Path,
    against: &Path,
    p: &Protocol,
    (protocol_sha, manifest): (&str, &Path),
    headline: &str,
    test_use: Value,
    exploratory: bool,
) -> Value {
    let c = &p.compare;
    json!({
        "variant": variant.display().to_string(),
        "against": against.display().to_string(),
        "paired": true,
        "protocol": {
            "id": p.id, "sha256": protocol_sha,
            "manifest": {"path": manifest.display().to_string(), "sha256": p.split.sha256},
            "metrics": {"primary": p.metrics.primary, "report": p.metrics.report},
            "headline": headline, "decoding": p.decoding, "input": p.real_input(), "attestation": p.attestation,
            "controls": {"required": p.controls.required},
            "compare": {"unit": c.unit, "test": c.test, "n": c.n, "alpha": c.alpha, "correction": c.correction,
                        "seeds_min": c.seeds_min, "brain_specific": c.brain_specific,
                        "per_participant": c.per_participant},
        },
        "test_use": test_use,
        "exploratory": exploratory,
        "rng_seed": 0,
    })
}

pub fn run_python(paths: &Paths, req: &Value) -> Result<Value> {
    let python = crate::audit::resolve_python(
        None,
        std::env::var_os("SYNAPTEXT_PYTHON").filter(|v| !v.is_empty()).map(PathBuf::from),
        paths.root().ok().as_deref(),
        &paths.repo,
    )?;
    let mut child = Command::new(&python)
        .args(["-m", "synaptext.compare"])
        .current_dir(&paths.repo)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .with_context(|| format!("starting {}", python.display()))?;
    child.stdin.take().context("child stdin")?.write_all(serde_json::to_string(req)?.as_bytes())?;
    let out = child.wait_with_output().context("waiting for python -m synaptext.compare")?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    match stdout.lines().rev().find(|l| !l.trim().is_empty()).and_then(|l| serde_json::from_str::<Value>(l).ok()) {
        Some(d) if d["ok"] == json!(true) => Ok(d),
        Some(d) => bail!("{}", d["error"].as_str().unwrap_or("python -m synaptext.compare failed")),
        None => bail!(
            "python -m synaptext.compare exited {} without a result (messages above)",
            out.status.code().map_or("by a signal".into(), |c| c.to_string())
        ),
    }
}

/// Our measured record of `experiment` in results/<family>/: that of the latest run ([`records::order`]: a re-score
/// takes the place of the run it scores), smoke runs skipped. A record counts, as on the dashboard, when it names the
/// experiment, or when it has no `experiment` field and lies under a method directory that only this experiment lists
/// in pipeline/experiments.toml (E4.1's records name none). A record whose summary has none of `cells` (an
/// input-control record of the experiment) is not the measurement and is skipped; no `cells`, no such rule.
pub fn measured_record(repo: &Path, family: &str, experiment: &str, cells: &[String]) -> Result<(PathBuf, Value)> {
    let fam = repo.join("results").join(family);
    let own = sole_methods(repo, family, experiment);
    let mut best: Option<((String, String), PathBuf, Value)> = None;
    for m in std::fs::read_dir(&fam).with_context(|| format!("reading {}", fam.display()))?.flatten() {
        let method = m.file_name().to_string_lossy().into_owned();
        for p in records::all(&m.path()).unwrap_or_default() {
            // read as `check` and `report` read a record: Python's bare NaN is a missing value
            let v = std::fs::read_to_string(&p).ok().and_then(|t| records::parse_value(&t).ok());
            if let Some(v) = v {
                let place = records::order(&p);
                let named = v.get("experiment").and_then(Value::as_str);
                let ours = named == Some(experiment) || (named.is_none() && own.contains(&method));
                let has_cells = cells.is_empty() || cells.iter().any(|c| !v["summary"][c].is_null());
                if ours && has_cells && best.as_ref().is_none_or(|(b, _, _)| place > *b) {
                    best = Some((place, p, v));
                }
            }
        }
    }
    best.map(|(_, p, v)| (p, v)).with_context(|| {
        let with = if cells.is_empty() { String::new() } else { format!(" with a summary of {}", cells.join(", ")) };
        format!("no record of {experiment}{with} under {}", fam.display())
    })
}

/// The method directories of `family` that `experiment` lists and no other experiment does (empty when
/// pipeline/experiments.toml is missing or unreadable).
fn sole_methods(repo: &Path, family: &str, experiment: &str) -> Vec<String> {
    let text = std::fs::read_to_string(repo.join("pipeline/experiments.toml")).unwrap_or_default();
    let doc: toml::Value = toml::from_str(&text).unwrap_or(toml::Value::Table(Default::default()));
    let exps: Vec<(&str, Vec<&str>)> = doc
        .get("experiment")
        .and_then(toml::Value::as_array)
        .into_iter()
        .flatten()
        .filter(|e| e.get("family").and_then(toml::Value::as_str) == Some(family))
        .map(|e| {
            let id = e.get("id").and_then(toml::Value::as_str).unwrap_or_default();
            let ms = e.get("methods").and_then(toml::Value::as_array).into_iter().flatten();
            (id, ms.filter_map(toml::Value::as_str).collect())
        })
        .collect();
    let mine = exps.iter().find(|(id, _)| *id == experiment).map(|(_, ms)| ms.clone()).unwrap_or_default();
    mine.into_iter().filter(|m| exps.iter().filter(|(_, ms)| ms.contains(m)).count() == 1).map(String::from).collect()
}

/// The cells of an anchor's `native` block (`<decoding>_<input>`, in every seed): the protocol's inputs and decodings
/// first in their usual order, then any other cell the record has, sorted.
pub fn native_cells(anchor: &Value) -> Vec<String> {
    let seeds: Vec<&serde_json::Map<String, Value>> =
        anchor["native"].as_object().map(|m| m.values().filter_map(Value::as_object).collect()).unwrap_or_default();
    let mut all: Vec<String> =
        seeds.iter().flat_map(|s| s.iter().filter(|(_, v)| v.is_object()).map(|(k, _)| k.clone())).collect();
    all.sort();
    all.dedup();
    let mut cells: Vec<String> = DECODINGS
        .iter()
        .flat_map(|(d, _)| INPUTS.iter().map(move |i| format!("{d}_{i}")))
        .filter(|c| all.contains(c))
        .collect();
    cells.extend(all.into_iter().filter(|c| c.contains('_') && !cells.contains(c)).collect::<Vec<_>>());
    cells
}

/// The anchor's drift rows against the protocol's `[drift]` record (docs/design/dev-layer.md 3.9, "Drift check"). For each
/// cell of the anchor's `native` block, a row has:
/// - the anchor's value from upstream's own scorer (`native`, mean over seeds, as the measured record was scored);
/// - its value from the protocol's scorer (`summary`);
/// - the record's value and the gap in points;
/// - within or outside the experiment's tolerance, on the `native` value.
///
/// `state` is `checked` (with `outside`: the cells outside the tolerance) or `unreferenced`, with the reason: the
/// protocol has no `[drift]`, names no record cell for the method, or the checkout has no record of the
/// experiment whose summary has one of those cells.
pub fn drift_rows(repo: &Path, p: &Protocol, method: &str, family: &str, anchor: &Value) -> Value {
    let unreferenced = |reason: String| json!({"state": "unreferenced", "reason": reason});
    let Some(d) = &p.drift else {
        return unreferenced(format!("protocol {} names no [drift] record", p.id));
    };
    let Some(pattern) = d.cells.get(method) else {
        return unreferenced(format!("protocol {}: drift.cells has no entry for {method}", p.id));
    };
    let n_seeds = anchor["native"].as_object().map_or(0, |m| m.len());
    // a fixed key (E4.1's `all`) is the record's real cell: the anchor's real cell only is compared with it
    let fixed = !pattern.contains('{');
    let cells: Vec<String> = native_cells(anchor).into_iter().filter(|c| !fixed || *c == p.real_cell()).collect();
    let record_cell = |cell: &str| {
        let (dec, input) = cell.split_once('_').unwrap_or((cell, ""));
        pattern.replace("{input}", input).replace("{decoding}", dec)
    };
    let theirs: Vec<String> = cells.iter().map(|c| record_cell(c)).collect();
    let (path, rec) = match measured_record(repo, family, &d.experiment, &theirs) {
        Ok(x) => x,
        Err(e) => return unreferenced(format!("{e:#}")),
    };
    let mut rows = Vec::new();
    for (metric, field) in &d.metric {
        for cell in &cells {
            let theirs = record_cell(cell);
            let measured = rec["summary"][&theirs][field].as_f64();
            let seeds: Vec<f64> = anchor["native"]
                .as_object()
                .map(|m| m.values().filter_map(|s| s[&cell][field].as_f64()).collect())
                .unwrap_or_default();
            let native =
                (!seeds.is_empty() && seeds.len() == n_seeds).then(|| seeds.iter().sum::<f64>() / seeds.len() as f64);
            let scorer = anchor["summary"][&cell][metric]["mean"].as_f64();
            let gap = native.zip(measured).map(|(a, b)| (a - b) * 100.0);
            rows.push(json!({
                "cell": cell, "record_cell": theirs, "metric": metric, "record_field": field,
                "anchor_native": native, "anchor_protocol_scorer": scorer, "record": measured,
                "gap_points": gap,
                "state": gap.map(|g| if g.abs() <= d.tolerance_points { "within_tolerance" } else { "outside_tolerance" }),
            }));
        }
    }
    let outside: Vec<&Value> =
        rows.iter().filter(|r| r["state"] == json!("outside_tolerance")).map(|r| &r["cell"]).collect();
    json!({"state": "checked", "experiment": d.experiment,
           "record": path.strip_prefix(repo).unwrap_or(&path).display().to_string(),
           "tolerance_points": d.tolerance_points, "outside": outside, "rows": rows})
}

/// `synaptext dev drift <anchor run>`: the drift rows of an anchor's test evaluation. Exit 1 when a cell is outside the
/// tolerance; 0 when every cell is within it, or the anchor is unreferenced.
pub fn drift_cmd(paths: &Paths, run: &Path) -> Result<(output::Doc, String)> {
    let dir = eval_dir(run, "test")?;
    let rec = read_json(&dir.join("record.json"))?;
    if rec["lineage"]["kind"] != json!("anchor") {
        bail!(
            "{}: not an anchor's record (lineage.kind {}); drift is checked for anchors",
            dir.display(),
            rec["lineage"]["kind"]
        );
    }
    if rec["split"] != json!("test") {
        bail!("{}: a {} evaluation; drift is checked on the test units", dir.display(), rec["split"]);
    }
    let pid = rec["protocol"]["id"].as_str().context("the record names no protocol.id")?;
    let (protocol, _, _) = load_protocol_at(paths, pid)?;
    let method = rec["method"].as_str().unwrap_or_default();
    let family = rec["family"].as_str().unwrap_or_default();
    let drift = drift_rows(&paths.repo, &protocol, method, family, &rec);
    let outside = drift["outside"].as_array().is_some_and(|a| !a.is_empty());
    let code = if outside { output::ERROR } else { output::OK };
    let text = format!("anchor   {}\n{}", dir.display(), render_drift(&drift));
    let value = json!({"command": "dev drift", "ok": !outside, "exit_code": code, "anchor": dir.display().to_string(),
                       "method": method, "protocol": pid, "drift": drift});
    Ok((output::Doc { value, code }, text))
}

fn render_drift(drift: &Value) -> String {
    let mut s = String::new();
    match drift["state"].as_str() {
        Some("unreferenced") => {
            s += &format!("anchor drift: unreferenced ({})\n", drift["reason"].as_str().unwrap_or("?"));
        }
        Some("checked") => {
            s += &format!(
                "anchor vs {} ({}), tolerance {} points, upstream's scorer:\n",
                drift["experiment"].as_str().unwrap_or("?"),
                drift["record"].as_str().unwrap_or("?"),
                drift["tolerance_points"]
            );
            for r in drift["rows"].as_array().into_iter().flatten() {
                s += &format!(
                    "  {:<12} anchor {:>6}  record {:>6}  gap {:>6}  {}   (protocol scorer {})\n",
                    r["cell"].as_str().unwrap_or("?"),
                    pts(&r["anchor_native"]),
                    pts(&r["record"]),
                    r["gap_points"].as_f64().map_or("n/a".into(), |g| format!("{g:+.1}")),
                    r["state"].as_str().unwrap_or("not computed").replace('_', " "),
                    pts(&r["anchor_protocol_scorer"])
                );
            }
            let outside: Vec<&str> =
                drift["outside"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            if !outside.is_empty() {
                s += &format!(
                    "the anchor is outside the tolerance on {}: it no longer matches its measured record; check the env, \
                     the data and the GPU before comparing against it\n",
                    outside.join(", ")
                );
            }
        }
        _ => {}
    }
    s
}

pub struct Args {
    pub run: PathBuf,
    pub split: String,
    pub against: Option<PathBuf>,
    pub exploratory: bool,
}

/// The comparison document and its exit code (compare's: 0, 5 invalid, 6 inconclusive), with the text to show.
pub fn cmd(paths: &Paths, a: &Args) -> Result<(output::Doc, String)> {
    if !matches!(a.split.as_str(), "val" | "test") {
        bail!("--split {}: val or test", a.split);
    }
    let variant = eval_dir(&a.run, &a.split)?;
    let rec = read_json(&variant.join("record.json"))?;
    if rec["kind"] != json!("dev") {
        bail!("{}: not a dev record (kind {})", variant.display(), rec["kind"]);
    }
    let pid = rec["protocol"]["id"].as_str().context("the record names no protocol.id")?;
    let (protocol, protocol_sha, protocol_file) = load_protocol_at(paths, pid)?;
    if rec["protocol"]["sha256"].as_str() != Some(protocol_sha.as_str()) {
        bail!(
            "pipeline/protocols/{pid}.toml has changed since the run (sha256 {protocol_sha}, the run's {}); a locked protocol \
             changes only as a new version",
            rec["protocol"]["sha256"]
        );
    }
    let key = rec["lineage"]["anchor_key"].as_str().unwrap_or_default().to_string();
    let against = match &a.against {
        Some(d) => eval_dir(d, &a.split)?,
        None => find_anchor(&paths.runs()?, &key, &a.split)?,
    };
    let config = rec["config"].as_str().unwrap_or_default().to_string();
    let project = Project::find(&variant).ok();
    let entries = match &project {
        Some(p) => ledger::read(&p.state())?,
        None => vec![],
    };
    let test_use = ledger::counts(&entries, &config, &key);
    let state = project.as_ref().map(|p| p.state());
    // the run's resolved config sits beside its evaluation dirs (synaptext train copies it there)
    let resolved = variant.parent().and_then(|run| read_json(&run.join("resolved.json")).ok());
    let resolved_headline = resolved.as_ref().and_then(|r| r["compare"]["headline"].as_str().map(String::from));
    // how many configs each arm was chosen from on val: a tuned variant its project's trials, the anchor 1
    let tuned = resolved.as_ref().and_then(|r| r["tune"]["name"].as_str().map(String::from));
    let tuning = ledger::tuning(&entries, tuned.as_deref());
    let headline = resolved_headline.unwrap_or_else(|| protocol.metrics.headline.clone());
    let manifest = manifest_path(&paths.repo, &protocol, &protocol_file);
    let exploratory = a.exploratory || a.split == "val";
    let req = request(&variant, &against, &protocol, (&protocol_sha, &manifest), &headline, test_use, exploratory);
    let prereg = match &state {
        Some(s) if rec["lineage"]["kind"] == json!("variant") => prereg::status(s, &entries, &config, &headline)?,
        _ => json!({"state": "none"}),
    };
    let doc = run_python(paths, &req)?;
    let anchor_rec = read_json(&against.join("record.json"))?;
    let drift = if a.split == "test" && anchor_rec["lineage"]["kind"] == json!("anchor") {
        let method = anchor_rec["method"].as_str().unwrap_or_default();
        let family = anchor_rec["family"].as_str().unwrap_or_default();
        drift_rows(&paths.repo, &protocol, method, family, &anchor_rec)
    } else {
        Value::Null
    };
    let code = doc["exit_code"].as_i64().unwrap_or(1) as i32;
    let mut text = render(&doc, &variant, &against, &drift, &prereg);
    text += &render_tuning(&tuning, &a.split);
    let value = json!({
        "command": "compare", "ok": true, "exit_code": code, "variant": variant.display().to_string(),
        "against": against.display().to_string(), "request": req, "result": doc, "drift": drift,
        "preregistration": prereg, "tuning": tuning,
    });
    Ok((output::Doc { value, code }, text))
}

/// How many configs each arm was chosen from on val, and, for a tuned variant on val, that its scores there are
/// selection-affected.
fn render_tuning(t: &Value, split: &str) -> String {
    let n = &t["configs_on_val"];
    let mut s = format!("tried on val     variant {}, anchor {}", n["variant"], n["anchor"]);
    if let Some(name) = t["tuned"].as_str() {
        let tunes: Vec<&str> = t["tunes"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        s += &format!(
            " (the variant's knobs were chosen on val by tune {name}; {} trial(s) started in this project's tune(s) {}, \
             failed ones included)\n",
            t["trials"],
            tunes.join(", ")
        );
        if split == "val" {
            s += "selection        these val scores are selection-affected (val chose the knobs); only test counts\n";
        }
    } else {
        s += "\n";
    }
    s
}

fn pts(x: &Value) -> String {
    x.as_f64().map_or("n/a".into(), |v| format!("{:.1}", v * 100.0))
}

fn render_prereg(p: &Value) -> String {
    match p["state"].as_str() {
        Some("none") | None => {
            "preregistered    no (`synaptext dev prereg <config>` before the first test use)\n".into()
        }
        Some(state) => {
            let mut s = format!(
                "preregistered    {} ({}, sha256 {}): {} on {}: {}\n",
                state.replace('_', " "),
                p["frozen_utc"].as_str().unwrap_or("?"),
                p["sha256"].as_str().map_or("?", |h| &h[..12.min(h.len())]),
                p["direction"].as_str().unwrap_or("?"),
                p["headline"].as_str().unwrap_or("?"),
                p["hypothesis"].as_str().unwrap_or_default()
            );
            if p["headline_matches"] == json!(false) {
                s += "                 the preregistered headline is not the one this comparison decides on\n";
            }
            s
        }
    }
}

fn render(doc: &Value, variant: &Path, against: &Path, drift: &Value, prereg: &Value) -> String {
    let mut s = String::new();
    s += &format!("variant  {}\nagainst  {}\n", variant.display(), against.display());
    let rule = &doc["rule"];
    s += &format!(
        "rule     {} ({}), {} test {} draws, {} over primary metrics, seeds_min {}\n",
        rule["headline"].as_str().unwrap_or("?"),
        rule["decoding"].as_str().unwrap_or("?"),
        rule["test"].as_str().unwrap_or("swap"),
        rule["n"],
        rule["correction"].as_str().unwrap_or("holm"),
        rule["seeds_min"]
    );
    if let Some(cells) = doc["cells"].as_object() {
        let head = rule["headline"].as_str().unwrap_or_default();
        s += &format!("{:<14} {:>14} {:>14} {:>8}   (points, {head})\n", "cell", "against", "variant", "diff");
        for (c, row) in cells {
            let m = &row["metrics"][head];
            let sd = |k: &str| m[k].as_f64().map_or(String::new(), |v| format!(" ± {:.1}", v * 100.0));
            s += &format!(
                "{c:<14} {:>14} {:>14} {:>+8.1}\n",
                format!("{}{}", pts(&m["against"]), sd("against_sd")),
                format!("{}{}", pts(&m["variant"]), sd("variant_sd")),
                m["diff"].as_f64().unwrap_or(f64::NAN) * 100.0
            );
        }
    }
    if let Some(did) = doc["did"].as_object() {
        for (c, d) in did {
            if d["missing"] == json!(true) {
                s += &format!("DiD eeg-{c:<9} missing cell\n");
            } else {
                s += &format!(
                    "DiD eeg-{c:<9} {:>+8.1}   p {:.3}{}\n",
                    d["diff"].as_f64().unwrap_or(f64::NAN) * 100.0,
                    d["p"].as_f64().unwrap_or(f64::NAN),
                    if d["passes"] == json!(true) { "" } else { "  (does not pass)" }
                );
            }
        }
    }
    if let Some(pp) = doc.get("per_participant").filter(|v| v.is_object()) {
        s += &format!(
            "per participant  {} of {} significant (BH): {} better, {} worse   (points, headline)\n",
            pp["k"], pp["n"], pp["k_better"], pp["k_worse"]
        );
        for r in pp["rows"].as_array().into_iter().flatten() {
            s += &format!(
                "  {:<8} {:>5} units  against {:>6}  variant {:>6}  diff {:>+6.1}  q {:.3}{}\n",
                r["participant"].as_str().unwrap_or("?"),
                r["n_units"].as_u64().map_or("?".to_string(), |n| n.to_string()),
                pts(&r["against"]),
                pts(&r["variant"]),
                r["diff"].as_f64().unwrap_or(f64::NAN) * 100.0,
                r["q_bh"].as_f64().unwrap_or(f64::NAN),
                if r["significant"] == json!(true) { "  significant" } else { "" }
            );
        }
    }
    s += &render_prereg(prereg);
    if !doc["test_use"].is_null() {
        s += &format!("test use         {}\n", doc["test_use"]);
    }
    s += &render_drift(drift);
    s += &format!("outcome          {}\n", doc["verdict"].as_str().unwrap_or("?").replace('_', " "));
    for r in doc["reasons"].as_array().into_iter().flatten() {
        s += &format!("                 {}\n", r.as_str().unwrap_or_default());
    }
    if let Some(n) = doc["note"].as_str() {
        s += &format!("note             {n}\n");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dev::resolve::load_protocol;

    fn protocol() -> Protocol {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        load_protocol(&repo, "zuco1-srnrtsr-disjoint@2").unwrap().0
    }

    #[test]
    fn the_request_carries_the_locked_rule() {
        let p = protocol();
        let r = request(
            Path::new("/v/val"),
            Path::new("/a/val"),
            &p,
            ("s", Path::new("/m.json")),
            "bleu1.torchmetrics_word@1",
            json!({"config": 0, "project": 0, "against_this_anchor": 0}),
            true,
        );
        assert_eq!(r["paired"], true);
        assert_eq!(r["protocol"]["compare"]["unit"], "text");
        assert_eq!(r["protocol"]["manifest"], json!({"path": "/m.json", "sha256": p.split.sha256}));
        assert_eq!(r["protocol"]["compare"]["brain_specific"], json!(["zero", "shuffled"]));
        assert_eq!(r["protocol"]["controls"]["required"], json!(["zero", "shuffled"]));
        assert_eq!(
            (r["protocol"]["compare"]["n"].clone(), r["protocol"]["compare"]["seeds_min"].clone()),
            (json!(10000), json!(3))
        );
        assert_eq!(r["protocol"]["attestation"], "ids");
        assert_eq!(
            (r["protocol"]["decoding"].as_str(), r["protocol"]["input"].as_str()),
            (Some("autoregressive"), Some("eeg"))
        );
        assert_eq!(r["protocol"]["metrics"]["report"].as_array().unwrap().len(), 4);
    }

    /// `synaptext compare records/<config>/<run_id>` from the project directory: Python opens the two directories from
    /// the checkout, so the request names them by absolute paths.
    #[test]
    fn a_relative_run_dir_and_against_reach_the_request_as_absolute_paths() {
        let d = tempfile::tempdir().unwrap();
        let base = std::fs::canonicalize(d.path()).unwrap();
        for arm in ["v", "a"] {
            std::fs::create_dir_all(base.join(arm).join("val")).unwrap();
            std::fs::write(base.join(arm).join("val/record.json"), "{}").unwrap();
        }
        let run = eval_dir(&crate::paths::relative(&base.join("v")), "val").unwrap();
        let against = eval_dir(&crate::paths::relative(&base.join("a/val")), "val").unwrap();
        let manifest = ("s", Path::new("/m.json"));
        let r = request(&run, &against, &protocol(), manifest, "bleu1.torchmetrics_word@1", json!({}), true);
        for (k, arm) in [("variant", "v"), ("against", "a")] {
            let p = PathBuf::from(r[k].as_str().unwrap());
            assert!(p.is_absolute(), "{k}: {}", p.display());
            assert_eq!(std::fs::canonicalize(p).unwrap(), base.join(arm).join("val"));
        }
    }

    #[test]
    fn drift_rows_compare_the_anchors_native_cells_with_e25() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let p = protocol();
        let (_, e25) = measured_record(&repo, "reading_eeg", "E2.5", &[]).unwrap();
        let want = e25["summary"]["wang_eeg_ar"]["bleu1"].as_f64().unwrap();
        let native = |d: f64| {
            let mut m = serde_json::Map::new();
            for s in ["312", "1312", "2312"] {
                let mut cells = serde_json::Map::new();
                for (dec, _) in DECODINGS {
                    for i in INPUTS {
                        cells.insert(format!("{dec}_{i}"), json!({"bleu1": want + d}));
                    }
                }
                m.insert(s.into(), Value::Object(cells));
            }
            Value::Object(m)
        };
        let anchor =
            json!({"native": native(0.01), "summary": {"ar_eeg": {"bleu1.torchmetrics_word@1": {"mean": 0.2}}}});
        let d = drift_rows(&repo, &p, "wang_bart", "reading_eeg", &anchor);
        // every cell of the fixture is E2.5's ar_eeg value plus 1 point: the ar cells are within 2.0 points of theirs, the
        // teacher-forced cells (about 24 points in E2.5) are not
        assert_eq!(
            (d["state"].as_str(), d["outside"].clone()),
            (Some("checked"), json!(["tf_eeg", "tf_noise", "tf_zero", "tf_shuffled"]))
        );
        let rows = d["rows"].as_array().unwrap();
        assert_eq!(rows.len(), 8);
        let eeg = rows.iter().find(|r| r["cell"] == "ar_eeg").unwrap();
        assert_eq!(eeg["record_cell"], "wang_eeg_ar");
        assert!((eeg["gap_points"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(eeg["state"], "within_tolerance");
        assert_eq!(eeg["anchor_protocol_scorer"], 0.2);
        let far = drift_rows(&repo, &p, "wang_bart", "reading_eeg", &json!({"native": native(0.05)}));
        assert!(far["rows"].as_array().unwrap().iter().all(|r| r["state"] == "outside_tolerance"));
        assert_eq!(far["outside"].as_array().unwrap().len(), 8);
        assert!(render_drift(&far).contains("the anchor is outside the tolerance on ar_eeg, ar_noise"));
    }

    /// LibriBrain: E4.1's records keep `summary.all`, not cells, and name no experiment, so the protocol maps the
    /// card onto the fixed key `all`, the record is found by its method directory, and only the real cell (`cls_meg`)
    /// is compared with it; the control cells are not. A fixture repo, so a new E4.1 record changes nothing here.
    #[test]
    fn a_fixed_drift_key_compares_the_real_cell_only() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let p = load_protocol(&repo, "libribrain-speech-ses12@1").unwrap().0;
        assert_eq!(p.real_cell(), "cls_meg");
        let fx = tempfile::tempdir().unwrap();
        let dir = fx.path().join("results/listening_meg/libribrain_speech");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(fx.path().join("pipeline")).unwrap();
        let exp = |id: &str| {
            format!("[[experiment]]\nid = \"{id}\"\nfamily = \"listening_meg\"\nmethods = [\"libribrain_speech\"]\n")
        };
        std::fs::write(fx.path().join("pipeline/experiments.toml"), exp("E4.1")).unwrap();
        let rec = |run: &str, f1: f64| json!({"run_id": run, "summary": {"all": {"f1_speech": f1}}}).to_string();
        std::fs::write(dir.join("20261204T000000Z-speech.json"), rec("20261204T000000Z-speech", 0.90)).unwrap();
        // a smoke run is never the reference, even when it is newer
        let smoke = rec("20261205T000000Z-speech-smoke", 0.5);
        std::fs::write(dir.join("20261205T000000Z-speech-smoke.json"), smoke).unwrap();
        let seed = |d: f64| json!({"cls_meg": {"f1_speech": 0.90 + d}, "cls_noise": {"f1_speech": 0.5}});
        let anchor = json!({"native": {"0": seed(0.01), "1": seed(0.01), "2": seed(0.01)}});
        let d = drift_rows(fx.path(), &p, "libribrain_speech", "listening_meg", &anchor);
        let rows = d["rows"].as_array().unwrap();
        assert_eq!((d["state"].as_str(), rows.len()), (Some("checked"), 1), "{d}");
        assert_eq!((rows[0]["cell"].as_str(), rows[0]["record_cell"].as_str()), (Some("cls_meg"), Some("all")));
        assert!((rows[0]["gap_points"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        assert_eq!(rows[0]["state"], "within_tolerance");
        let far = json!({"native": {"0": seed(0.03), "1": seed(0.03), "2": seed(0.03)}});
        assert_eq!(
            drift_rows(fx.path(), &p, "libribrain_speech", "listening_meg", &far)["outside"],
            json!(["cls_meg"])
        );
        // a newer input-control record of the experiment has no `all`: it is not the measurement
        let controls = fx.path().join("results/listening_meg/libribrain_speech_input_controls");
        std::fs::create_dir_all(&controls).unwrap();
        let inputs = json!({"run_id": "20261230T000000Z-input-controls", "experiment": "E4.1",
                            "summary": {"real": {"f1_speech": 0.90}, "noise": {"f1_speech": 0.5}}});
        std::fs::write(controls.join("20261230T000000Z-input-controls.json"), inputs.to_string()).unwrap();
        let d = drift_rows(fx.path(), &p, "libribrain_speech", "listening_meg", &far);
        assert_eq!(d["record"], "results/listening_meg/libribrain_speech/20261204T000000Z-speech.json", "{d}");
        assert_eq!(d["outside"], json!(["cls_meg"]));
        // a re-score of that run, written after a newer run, does not hide the newer run; without the newer run it
        // stands for the run it scores
        let id = |r: Result<(PathBuf, Value)>| r.unwrap().1["run_id"].as_str().unwrap().to_string();
        let again = json!({"run_id": "20261229T000000Z-speech-rescored", "rescored_from": "20261204T000000Z-speech",
                           "summary": {"all": {"f1_speech": 0.90}}});
        let all = ["all".to_string()];
        std::fs::write(dir.join("20261229T000000Z-speech-rescored.json"), again.to_string()).unwrap();
        let newer = dir.join("20261220T000000Z-speech.json");
        std::fs::write(&newer, rec("20261220T000000Z-speech", 0.91)).unwrap();
        assert_eq!(id(measured_record(fx.path(), "listening_meg", "E4.1", &all)), "20261220T000000Z-speech");
        std::fs::remove_file(newer).unwrap();
        assert_eq!(id(measured_record(fx.path(), "listening_meg", "E4.1", &all)), "20261229T000000Z-speech-rescored");
        // a method directory that two experiments list is not enough: the record must name its experiment
        std::fs::write(fx.path().join("pipeline/experiments.toml"), exp("E4.1") + &exp("E4.9")).unwrap();
        assert!(measured_record(fx.path(), "listening_meg", "E4.1", &all).is_err());
    }

    /// The newest record counts when it holds Python's bare NaN too, and not an older one in its place.
    #[test]
    fn a_measured_record_with_a_bare_nan_is_not_passed_over() {
        let fx = tempfile::tempdir().unwrap();
        let dir = fx.path().join("results/fam/m");
        std::fs::create_dir_all(&dir).unwrap();
        for (run, rest) in [("20261204T000000Z-a", ""), ("20261205T000000Z-b", r#","p":NaN"#)] {
            let text = format!(r#"{{"run_id":"{run}","experiment":"E1"{rest}}}"#);
            std::fs::write(dir.join(format!("{run}.json")), text).unwrap();
        }
        let (path, v) = measured_record(fx.path(), "fam", "E1", &[]).unwrap();
        assert!(path.ends_with("20261205T000000Z-b.json"), "{}", path.display());
        assert_eq!(v["p"], Value::Null);
    }

    /// The checkout's own E4.1 record is found (it names no experiment), whichever file holds it.
    #[test]
    fn the_checkout_has_a_record_of_e41() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (path, _) = measured_record(&repo, "listening_meg", "E4.1", &["all".into()]).unwrap();
        assert!(!path.to_string_lossy().ends_with("-smoke.json"), "{}", path.display());
    }

    /// The cells come from the anchor's record: the usual ones first, then any other, sorted; a cell missing in one
    /// seed has no mean.
    #[test]
    fn drift_takes_its_cells_from_the_anchor() {
        let anchor = json!({"native": {
            "1": {"tf_eeg": {"bleu1": 0.2}, "ar_eeg": {"bleu1": 0.1}, "ar_blind": {"bleu1": 0.05}, "metric_impl": "x"},
            "2": {"tf_eeg": {"bleu1": 0.2}, "ar_eeg": {"bleu1": 0.1}},
        }});
        assert_eq!(native_cells(&anchor), ["ar_eeg", "tf_eeg", "ar_blind"]);
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let d = drift_rows(&repo, &protocol(), "wang_bart", "reading_eeg", &anchor);
        let blind = d["rows"].as_array().unwrap().iter().find(|r| r["cell"] == "ar_blind").unwrap();
        assert_eq!(
            (blind["record_cell"].as_str(), blind["anchor_native"].clone()),
            (Some("wang_blind_ar"), Value::Null)
        );
        assert_eq!(blind["state"], Value::Null, "no value on either side: no state");
    }

    #[test]
    fn an_anchor_without_a_drift_record_is_unreferenced() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut p = protocol();
        let a = json!({"native": {}});
        let d = drift_rows(&repo, &p, "neuspeech_bart", "reading_eeg", &a);
        assert_eq!(d["state"], "unreferenced");
        assert!(d["reason"].as_str().unwrap().contains("drift.cells has no entry for neuspeech_bart"));
        let d = drift_rows(&repo, &p, "wang_bart", "no_such_family", &a);
        assert_eq!(d["state"], "unreferenced");
        p.drift = None;
        let d = drift_rows(&repo, &p, "wang_bart", "reading_eeg", &a);
        assert_eq!(
            d,
            json!({"state": "unreferenced", "reason": "protocol zuco1-srnrtsr-disjoint@2 names no [drift] record"})
        );
        assert!(render_drift(&d).starts_with("anchor drift: unreferenced"));
    }

    #[test]
    fn the_text_shows_participants_and_the_preregistration() {
        let doc = json!({"rule": {}, "verdict": "no_detectable_difference", "per_participant": {"k": 1, "n": 2,
            "k_better": 1, "k_worse": 0, "rows": [
                {"participant": "ZAB", "n_units": 98, "against": 0.07, "variant": 0.09, "diff": 0.02, "q_bh": 0.01,
                 "significant": true},
                {"participant": "ZDM", "n_units": 97, "against": 0.07, "variant": 0.07, "diff": 0.0, "q_bh": 1.0,
                 "significant": false}]}});
        let none = render(&doc, Path::new("/v"), Path::new("/a"), &Value::Null, &json!({"state": "none"}));
        assert!(none.contains("per participant  1 of 2 significant (BH): 1 better, 0 worse"), "{none}");
        assert!(
            none.contains("ZAB         98 units  against    7.0  variant    9.0  diff   +2.0  q 0.010  significant"),
            "{none}"
        );
        assert!(none.contains("preregistered    no"), "{none}");
        let p = json!({"state": "after_first_test_use", "sha256": "abcdef0123456789", "frozen_utc": "t",
                       "direction": "better", "headline": "h", "hypothesis": "CTC helps", "headline_matches": false});
        let after = render(&doc, Path::new("/v"), Path::new("/a"), &Value::Null, &p);
        assert!(
            after.contains("preregistered    after first test use (t, sha256 abcdef012345): better on h: CTC helps"),
            "{after}"
        );
        assert!(after.contains("not the one this comparison decides on"), "{after}");
    }

    #[test]
    fn evaluation_dirs_and_anchors_are_found() {
        let d = tempfile::tempdir().unwrap();
        let runs = d.path();
        let a = runs.join("_dev/_anchors/k");
        for (run, ok) in [("20261201T000000Z-anchor", true), ("20261202T000000Z-anchor", false)] {
            std::fs::create_dir_all(a.join(run).join("val")).unwrap();
            std::fs::write(a.join(run).join("val/record.json"), json!({"guards": {"ok": ok}}).to_string()).unwrap();
        }
        assert_eq!(
            find_anchor(runs, "k", "val").unwrap(),
            a.join("20261201T000000Z-anchor/val"),
            "the latest that passed"
        );
        assert!(find_anchor(runs, "k", "test").is_err());
        assert!(find_anchor(runs, "other", "val").is_err());
        assert_eq!(eval_dir(&a.join("20261201T000000Z-anchor"), "val").unwrap(), a.join("20261201T000000Z-anchor/val"));
        assert!(eval_dir(&a.join("20261201T000000Z-anchor"), "test").is_err());
    }
}
