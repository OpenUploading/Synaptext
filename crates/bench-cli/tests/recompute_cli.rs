//! `synaptext recompute` end to end: the built binary and the core env's `synaptext.compare` on a submission whose
//! arms are tests/test_compare.py's synthetic sidecars, and whose compare.json that same code wrote.
//!
//! Needs a Python with numpy and pytest: $SYNAPTEXT_PYTHON, else $SYNAPTEXT_ROOT/envs/core/bin/python (the core env
//! on a site). Without one the test says so and passes, as tests/audit_cli.rs does.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn python() -> Option<PathBuf> {
    let from = |k: &str| {
        let get = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        synaptext::env::names(k).iter().find_map(|n| get(n))
    };
    from("SYNAPTEXT_PYTHON")
        .or_else(|| from("SYNAPTEXT_ROOT").map(|r| r.join("envs/core/bin/python")))
        .filter(|p| p.exists())
}

/// Writes the two arms (the variant with a gain on the real cell) and compare.json as `synaptext submit` does: the
/// request and the result with the arms' directories made relative. The records and the request name the checkout's
/// protocol, and the request has its rule, with the brain-specific controls of argv[3].
const WRITE: &str = r#"
import hashlib, json, sys
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repo), str(repo / "tests")]
import numpy as np
import test_compare as T
from synaptext import compare as C
try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib
toml = (repo / "pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml").read_bytes()
p, sha = tomllib.loads(toml.decode()), hashlib.sha256(toml).hexdigest()
B1, B4 = "bleu1.nltk_corpus_subword@1", "bleu4.torchmetrics_word@1"  # the protocol's metrics T.arm_rows does not write
metrics = {**T.METRICS, B1: T.METRICS[T.BLEU], B4: {**T.METRICS[T.BLEU], "order": 4}}
def rows(seed, **k):
    rs = T.arm_rows(us, np.random.default_rng(seed), **k)
    for s in (r["scores"] for r in rs):
        m, h, _, ref = s[T.BLEU]
        s[B1] = list(s[T.BLEU])
        s[B4] = [min(m, h - k) for k in range(4)] + [h - k for k in range(4)] + [h, ref]
    return rs
us = T.units(0)
T.write_eval(out, rows(2, gain={"ar_eeg": 0.05}), "variant", metrics=metrics, protocol={"sha256": sha})
T.write_eval(out / "anchor", rows(1), "anchor", metrics=metrics, protocol={"sha256": sha})
rule = {**p["compare"], "brain_specific": json.loads(sys.argv[3])}
req = T.request(out, out / "anchor", p["metrics"]["primary"], p["metrics"]["report"], p["metrics"]["headline"], **rule)
req["protocol"].update(sha256=sha, decoding=p["decoding"], attestation=p["attestation"],
                       controls={"required": p["controls"]["required"]})
res = C.compare(req)
for arm, rel in (("variant", "."), ("against", "anchor")):
    res["arms"][arm]["dir"] = rel
req["variant"], req["against"] = ".", "anchor"
(out / "compare.json").write_text(json.dumps({"request": req, "result": res, "preregistration": {"state": "none"}}))
"#;

const MANIFEST: &str = r#"schema = "synaptext.submission/1"
kind = "dev"
family = "reading_eeg"
slug = "synthetic"
title = "Synthetic arms"
licence = "CC-BY-4.0"
created_utc = "2026-12-11T00:00:00Z"
tier = "submitted"
synaptext_version = "0.1.0"
"#;

fn recompute(py: &Path, dir: &Path) -> (i32, Value) {
    let out = Command::new(env!("CARGO_BIN_EXE_synaptext"))
        .current_dir(repo())
        .env("SYNAPTEXT_PYTHON", py)
        .args(["recompute", "--json"])
        .arg(dir)
        .output()
        .unwrap();
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), serde_json::from_slice(&out.stdout).expect("one JSON document on stdout"))
}

fn edit(p: &Path, f: impl FnOnce(&mut Value)) {
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    f(&mut v);
    std::fs::write(p, serde_json::to_string(&v).unwrap()).unwrap();
}

/// Writes the submission, compared with the DiD against `brain_specific`; returns its compare.json.
fn submission(py: &Path, dir: &Path, brain_specific: &str) -> Value {
    std::fs::create_dir_all(dir).unwrap();
    let st = Command::new(py)
        .current_dir(repo())
        .args(["-c", WRITE])
        .arg(repo())
        .arg(dir)
        .arg(brain_specific)
        .status()
        .unwrap();
    assert!(st.success(), "writing the synthetic arms");
    std::fs::write(dir.join("submission.toml"), MANIFEST).unwrap();
    let stored: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("compare.json")).unwrap()).unwrap();
    assert_eq!(stored["result"]["ok"], json!(true), "{}", stored["result"]);
    stored
}

#[test]
fn a_comparison_under_a_shortened_rule_differs() {
    let Some(py) = python() else {
        eprintln!("skipped: no Python (set SYNAPTEXT_PYTHON or SYNAPTEXT_ROOT)");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("results/submissions/reading_eeg/synthetic");
    submission(&py, &dir, r#"["zero"]"#);
    let (code, doc) = recompute(&py, &dir);
    let row = &doc["submissions"][0];
    assert_eq!((code, row["status"].as_str()), (1, Some("differs")), "{doc}");
    let at: Vec<&str> = row["differences"].as_array().unwrap().iter().map(|d| d["at"].as_str().unwrap()).collect();
    assert!(at.contains(&"/rule/brain_specific") && at.contains(&"/did/shuffled"), "{at:?}");
}

#[test]
fn a_comparison_recomputed_from_the_per_unit_scores_matches_and_a_changed_one_does_not() {
    let Some(py) = python() else {
        eprintln!("skipped: no Python (set SYNAPTEXT_PYTHON or SYNAPTEXT_ROOT)");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("results/submissions/reading_eeg/synthetic");
    let stored = submission(&py, &dir, r#"["zero", "shuffled"]"#);

    let (code, doc) = recompute(&py, &dir);
    let row = &doc["submissions"][0];
    assert_eq!((code, row["status"].as_str()), (0, Some("match")), "{doc}");
    assert_eq!(doc["counts"]["match"], json!(1));

    // a statistic in compare.json that the scores do not give
    let headline = stored["result"]["rule"]["headline"].as_str().unwrap().to_string();
    let p = dir.join("compare.json");
    edit(&p, |c| {
        let d = c["result"]["metrics"][&headline]["diff"].as_f64().unwrap();
        c["result"]["metrics"][&headline]["diff"] = json!(d + 0.01);
    });
    let (code, doc) = recompute(&py, &dir);
    let row = &doc["submissions"][0];
    assert_eq!((code, row["status"].as_str()), (1, Some("differs")), "{doc}");
    assert_eq!(row["differences"][0]["at"], json!(format!("/metrics/{headline}/diff")), "{row}");
    std::fs::write(&p, serde_json::to_string(&stored).unwrap()).unwrap();

    // a record whose aggregate does not follow from its per-unit scores: the comparison is invalid
    edit(&dir.join("record.json"), |r| {
        let v = r["summary"]["ar_eeg"][&headline]["seeds"]["312"].as_f64().unwrap();
        r["summary"]["ar_eeg"][&headline]["seeds"]["312"] = json!(v + 0.1);
    });
    let (code, doc) = recompute(&py, &dir);
    let row = &doc["submissions"][0];
    assert_eq!((code, row["status"].as_str()), (1, Some("differs")), "{doc}");
    assert_eq!(
        row["differences"][0],
        json!({"at": "/verdict", "stored": stored["result"]["verdict"], "recomputed": "invalid"})
    );
    assert!(row["reasons"].to_string().contains("does not match its record"), "{row}");
}
