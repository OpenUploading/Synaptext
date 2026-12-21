//! `synaptext recompute`: the `recomputed` tier of a dev submission (docs/submit.md, "Tiers").
//!
//! For each dev submission it runs the comparison again, with the code `synaptext compare` runs
//! (`python -m synaptext.compare` in the core env), on the submission's own files: `record.json` and
//! `units.jsonl.gz`, `anchor/record.json` and `anchor/units.jsonl.gz`, under the rule of the protocol its
//! `compare.json` names (id and sha256), read from this checkout's `pipeline/protocols/`. The comparison first
//! recomputes every (cell, metric, seed) value of each record's summary from the per-unit scores, so a record whose
//! aggregates do not follow from its scores comes out invalid. The result's statistics are then held to
//! `compare.json`'s, value by value. No labels, predictions or GPU are needed.
//!
//! With `--mark`, a submission whose result matches and whose tier is `submitted` is set to `recomputed`: its
//! `submission.toml`, `CHECKLIST.md` and `SHA256SUMS` are written again, and `synaptext check` must pass on it. The
//! test batch runs `synaptext recompute` on every submission in the tree, so a `recomputed` tier stays backed by a
//! recomputation on every later pull request. Audit submissions have no per-unit scores and are not recomputed.

use super::{checklist, entries, listed, name, validate, Manifest, CHECKLIST, DIR, MANIFEST, SUMS};
use crate::dev::{compare, resolve};
use crate::output::{self, Doc};
use crate::paths::Paths;
use crate::protocol::sha256_hex;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The parts of the comparison result held to `compare.json`: the outcome, the rule, the units and seeds it covers, and
/// every statistic (`STATISTICS_KEYS` of synaptext/compare.py). The arms' directories and the reasons' wording are not.
pub const HELD: [&str; 13] = [
    "verdict",
    "exit_code",
    "rule",
    "split",
    "seeds",
    "n_units",
    "n_participants",
    "metrics",
    "did",
    "per_participant",
    "cells",
    "teacher_forced",
    "nulls",
];
/// Relative tolerance of a recomputed number: the same code and draws give the same value, up to the last bits a
/// different numpy build can change.
pub const TOL: f64 = 1e-9;
/// At most this many differences are listed per submission.
const MAX_LISTED: usize = 20;

#[derive(clap::Args, Debug)]
pub struct RecomputeArgs {
    /// Submission directories (default: every one under results/submissions/).
    pub dirs: Vec<PathBuf>,
    /// Set the tier of each dev submission that matches from `submitted` to `recomputed`, and write its
    /// submission.toml, CHECKLIST.md and SHA256SUMS again.
    #[arg(long)]
    pub mark: bool,
}

/// Every `results/submissions/<family>/<slug>/` directory.
pub fn all(repo: &Path) -> Vec<PathBuf> {
    entries(&repo.join(DIR))
        .into_iter()
        .filter(|p| p.is_dir())
        .flat_map(|fam| entries(&fam).into_iter().filter(|p| p.is_dir()))
        .collect()
}

pub fn cmd(paths: &Paths, a: &RecomputeArgs, json_out: bool) -> Result<Doc> {
    let dirs = if a.dirs.is_empty() { all(&paths.repo) } else { a.dirs.clone() };
    let run = |req: &Value| compare::run_python(paths, req);
    let mut rows = Vec::new();
    for d in &dirs {
        let row = match one(&paths.repo, d, a.mark, &run) {
            Ok(r) => r,
            Err(e) => json!({"dir": shown(&paths.repo, d), "status": "error", "error": format!("{e:#}")}),
        };
        if !json_out {
            print!("{}", render(&row));
        }
        rows.push(row);
    }
    let count = |s: &str| rows.iter().filter(|r| r["status"] == json!(s)).count();
    let (matched, differ, na, errors) = (count("match"), count("differs"), count("not_applicable"), count("error"));
    let ok = differ == 0 && errors == 0;
    if !json_out {
        println!(
            "{} submission(s): {matched} match, {differ} differ, {na} audit (not recomputed), {errors} could not be \
             recomputed",
            rows.len()
        );
    }
    Ok(Doc {
        value: json!({
            "command": "recompute", "ok": ok, "submissions": rows,
            "counts": {"match": matched, "differs": differ, "not_applicable": na, "error": errors},
        }),
        code: if ok { output::OK } else { output::ERROR },
    })
}

fn shown(repo: &Path, d: &Path) -> String {
    d.strip_prefix(repo).unwrap_or(d).display().to_string()
}

/// One submission: `{dir, kind, tier, status, differences, reasons, marked}`. `run` takes the comparison request and
/// returns the comparison document (`python -m synaptext.compare`'s).
pub fn one(repo: &Path, dir: &Path, mark: bool, run: &dyn Fn(&Value) -> Result<Value>) -> Result<Value> {
    let text = std::fs::read_to_string(dir.join(MANIFEST)).with_context(|| format!("reading {MANIFEST}"))?;
    let mut m: Manifest = toml::from_str(&text).with_context(|| format!("parsing {MANIFEST}"))?;
    let mut row = json!({"dir": shown(repo, dir), "kind": m.kind, "tier": m.tier});
    if m.kind != "dev" {
        row["status"] = json!("not_applicable");
        row["reasons"] = json!(["an audit submission holds no per-unit scores to recompute"]);
        return Ok(row);
    }
    let stored = compare::read_json(&dir.join("compare.json"))?;
    let Some(req) = stored.get("request").filter(|r| r.get("protocol").is_some()) else {
        bail!("compare.json holds no comparison request (request.protocol)");
    };
    let stage = Stage::new()?;
    let got = run(&request(repo, dir, req, &stage.arm(dir, "", "variant")?, &stage.arm(dir, "anchor", "anchor")?)?)?;
    let diffs = differences(&stored["result"], &got);
    row["status"] = json!(if diffs.is_empty() { "match" } else { "differs" });
    row["differences"] = json!(diffs.iter().take(MAX_LISTED).collect::<Vec<_>>());
    row["n_differences"] = json!(diffs.len());
    if !diffs.is_empty() {
        row["reasons"] = got["reasons"].clone();
    }
    row["marked"] = json!(false);
    if mark && diffs.is_empty() && m.tier == "submitted" {
        m.tier = "recomputed".into();
        set_tier(repo, dir, &m)?;
        row["tier"] = json!(m.tier);
        row["marked"] = json!(true);
    }
    Ok(row)
}

/// The comparison request for the staged arms. Of the stored request only the protocol's id and sha256 and the test-use
/// counts are used: the rule is the checkout's protocol file, which must have that sha256. The headline is the one
/// `synaptext compare` reads, resolved.json's, else the protocol's.
fn request(repo: &Path, dir: &Path, stored: &Value, variant: &Path, against: &Path) -> Result<Value> {
    let named = |k: &str| {
        stored["protocol"][k].as_str().with_context(|| format!("compare.json: its request has no protocol.{k}"))
    };
    let (id, sha) = (named("id")?, named("sha256")?);
    let (protocol, have, path) = resolve::load_protocol(repo, id)?;
    if have != sha {
        bail!("{} has sha256 {have}, not the {sha} that compare.json names", shown(repo, &path));
    }
    let resolved = compare::read_json(&dir.join("resolved.json")).unwrap_or_default();
    let headline = resolved["compare"]["headline"].as_str().unwrap_or(&protocol.metrics.headline);
    let manifest = resolve::manifest_path(repo, &protocol, &path);
    let test_use = stored["test_use"].clone();
    Ok(compare::request(variant, against, &protocol, (sha, &manifest), headline, test_use, false))
}

/// Writes `m` with its checklist and SHA256SUMS; restores the three files when `synaptext check` then fails.
fn set_tier(repo: &Path, dir: &Path, m: &Manifest) -> Result<()> {
    let names = [MANIFEST, CHECKLIST, SUMS];
    let before: Vec<Vec<u8>> = names.iter().map(|n| std::fs::read(dir.join(n)).unwrap_or_default()).collect();
    std::fs::write(dir.join(MANIFEST), toml::to_string(m)?)?;
    std::fs::write(dir.join(CHECKLIST), checklist(m))?;
    let mut sums = String::new();
    for f in listed(dir)?.into_iter().filter(|f| f != SUMS) {
        sums.push_str(&format!("{}  {f}\n", sha256_hex(&std::fs::read(dir.join(&f))?)));
    }
    std::fs::write(dir.join(SUMS), sums)?;
    let place = (dir.parent().map(name).unwrap_or_default(), name(dir));
    let problems = validate(repo, dir, Some((&place.0, &place.1)));
    if !problems.is_empty() {
        for (n, b) in names.iter().zip(before) {
            std::fs::write(dir.join(n), b)?;
        }
        bail!("not marked; `synaptext check` fails on it:\n  - {}", problems.join("\n  - "));
    }
    Ok(())
}

/// Where the arms are laid out as evaluation dirs, each sidecar under the file name its record states.
struct Stage(PathBuf);

impl Stage {
    fn new() -> Result<Self> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("synaptext-recompute-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).with_context(|| format!("creating {}", d.display()))?;
        Ok(Self(d))
    }

    /// Copies `<dir>/<sub>/record.json` and its `units.jsonl.gz` to `<stage>/<as_>/`.
    fn arm(&self, dir: &Path, sub: &str, as_: &str) -> Result<PathBuf> {
        let from = if sub.is_empty() { dir.to_path_buf() } else { dir.join(sub) };
        let rec = compare::read_json(&from.join("record.json"))?;
        let units = rec.pointer("/units/path").and_then(Value::as_str).unwrap_or("units.jsonl.gz");
        if units.is_empty() || units.contains(['/', '\\']) || units == ".." || units == "." {
            bail!("{}: units.path {units:?} is not a file name", from.join("record.json").display());
        }
        let to = self.0.join(as_);
        std::fs::create_dir_all(&to)?;
        std::fs::copy(from.join("record.json"), to.join("record.json"))?;
        std::fs::copy(from.join("units.jsonl.gz"), to.join(units))
            .with_context(|| format!("copying {}", from.join("units.jsonl.gz").display()))?;
        Ok(to)
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The differences of the recomputed result from the stored one, over `HELD`: `{at, stored, recomputed}` with `at`
/// a JSON pointer. A key of `HELD` the stored result lacks is a difference, and so is, inside one, a value that only
/// one of the two has. So a statistic synaptext/compare.py adds later needs an exemption here for older submissions.
pub fn differences(stored: &Value, got: &Value) -> Vec<Value> {
    let mut out = Vec::new();
    if !stored.is_object() {
        out.push(json!({"at": "", "stored": stored, "recomputed": null}));
        return out;
    }
    for k in HELD {
        let at = format!("/{k}");
        match stored.get(k) {
            Some(s) => walk(s, got.get(k).unwrap_or(&Value::Null), &at, &mut out),
            None => out.push(json!({"at": at, "stored": null, "recomputed": got.get(k)})),
        }
    }
    out
}

fn walk(s: &Value, g: &Value, at: &str, out: &mut Vec<Value>) {
    if at == "/rule/description" {
        return; // the rule in words, fixed text of synaptext/compare.py
    }
    match (s, g) {
        (Value::Object(a), Value::Object(b)) => {
            for k in a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))) {
                let at = format!("{at}/{}", k.replace('~', "~0").replace('/', "~1"));
                walk(a.get(k).unwrap_or(&Value::Null), b.get(k).unwrap_or(&Value::Null), &at, out);
            }
        }
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            for (i, (v, w)) in a.iter().zip(b).enumerate() {
                walk(v, w, &format!("{at}/{i}"), out);
            }
        }
        (Value::Number(a), Value::Number(b)) => {
            let (x, y) = (a.as_f64().unwrap_or(f64::NAN), b.as_f64().unwrap_or(f64::NAN));
            let close = (x - y).abs() <= TOL * 1f64.max(x.abs()).max(y.abs());
            if !close {
                out.push(json!({"at": at, "stored": s, "recomputed": g}));
            }
        }
        _ if s != g => out.push(json!({"at": at, "stored": s, "recomputed": g})),
        _ => {}
    }
}

fn render(row: &Value) -> String {
    let dir = row["dir"].as_str().unwrap_or("?");
    let mut s = match row["status"].as_str().unwrap_or("?") {
        "match" if row["marked"] == json!(true) => format!("match           {dir}: tier set to recomputed\n"),
        "match" => format!("match           {dir}\n"),
        "not_applicable" => format!("not recomputed  {dir}: an audit submission\n"),
        "differs" => format!("differs         {dir}: {} value(s)\n", row["n_differences"]),
        _ => format!("error           {dir}: {}\n", row["error"].as_str().unwrap_or("?")),
    };
    let brief = |v: &Value| if v.is_object() { "{…}".to_string() } else { v.to_string() };
    for d in row["differences"].as_array().into_iter().flatten() {
        let (stored, recomputed) = (brief(&d["stored"]), brief(&d["recomputed"]));
        s.push_str(&format!("    {}: {stored} in compare.json, {recomputed} recomputed\n", d["at"]));
    }
    for r in row["reasons"].as_array().into_iter().flatten().filter(|_| row["status"] == json!("differs")) {
        s.push_str(&format!("    reason: {}\n", r.as_str().unwrap_or("?")));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stored result with every held key.
    fn stored() -> Value {
        json!({
            "verdict": "better", "exit_code": 0, "split": "test",
            "seeds": [1, 2, 3], "n_units": 98, "n_participants": 5,
            "rule": {"headline": "b", "brain_specific": ["zero", "shuffled"], "description": "old wording"},
            "metrics": {"b": {"diff": 0.25, "p_raw": 0.002, "per_seed": [{"diff": 0.1}]}},
            "did": {"zero/x": {"p": 0.01}}, "per_participant": {"k": 1}, "cells": {}, "teacher_forced": {}, "nulls": {},
            "reasons": ["old wording"], "arms": {"variant": {"dir": "."}},
        })
    }

    fn at(d: &[Value]) -> Vec<&str> {
        d.iter().map(|d| d["at"].as_str().unwrap()).collect()
    }

    #[test]
    fn equal_results_have_no_differences_and_numbers_are_held_to_a_relative_tolerance() {
        let s = stored();
        let mut g = s.clone();
        g["reasons"] = json!(["new wording"]);
        g["rule"]["description"] = json!("new wording");
        g["arms"]["variant"]["dir"] = json!("/tmp/x/variant");
        g["metrics"]["b"]["diff"] = json!(0.25 + 1e-12);
        g["new_key"] = json!(true);
        assert!(differences(&s, &g).is_empty(), "{:?}", differences(&s, &g));
        g["metrics"]["b"]["p_raw"] = json!(0.0021);
        let d = differences(&s, &g);
        assert_eq!(d, vec![json!({"at": "/metrics/b/p_raw", "stored": 0.002, "recomputed": 0.0021})]);
    }

    #[test]
    fn a_missing_value_an_other_outcome_or_a_changed_list_is_a_difference() {
        let s = stored();
        let mut g = s.clone();
        g["verdict"] = json!("invalid");
        g["exit_code"] = json!(5);
        g["seeds"] = json!([1, 2]);
        g["did"] = json!({});
        g["metrics"]["b"]["per_seed"][0]["diff"] = json!(0.2);
        let d = differences(&s, &g);
        assert_eq!(at(&d), ["/verdict", "/exit_code", "/seeds", "/metrics/b/per_seed/0/diff", "/did/zero~1x"]);
        assert_eq!(differences(&json!(null), &g).len(), 1, "a stored result that is not an object");
    }

    #[test]
    fn what_the_stored_result_lacks_is_a_difference() {
        let g = stored();
        for k in HELD {
            let mut s = g.clone();
            s.as_object_mut().unwrap().remove(k);
            assert_eq!(differences(&s, &g), vec![json!({"at": format!("/{k}"), "stored": null, "recomputed": g[k]})]);
        }
        let mut s = g.clone();
        s["metrics"]["b"].as_object_mut().unwrap().remove("p_raw");
        s["did"] = json!({});
        s["rule"]["brain_specific"] = json!(["zero"]);
        assert_eq!(at(&differences(&s, &g)), ["/rule/brain_specific", "/metrics/b/p_raw", "/did/zero~1x"]);
    }
}
