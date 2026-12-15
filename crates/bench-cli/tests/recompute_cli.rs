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
/// request and the result with the arms' directories made relative.
const WRITE: &str = r#"
import json, sys
from pathlib import Path
repo, out = Path(sys.argv[1]), Path(sys.argv[2])
sys.path[:0] = [str(repo), str(repo / "tests")]
import numpy as np
import test_compare as T
from synaptext import compare as C
us = T.units(0)
T.write_eval(out, T.arm_rows(us, np.random.default_rng(2), gain={"ar_eeg": 0.05}), "variant")
T.write_eval(out / "anchor", T.arm_rows(us, np.random.default_rng(1)), "anchor")
req = T.request(out, out / "anchor")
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

#[test]
fn a_comparison_recomputed_from_the_per_unit_scores_matches_and_a_changed_one_does_not() {
    let Some(py) = python() else {
        eprintln!("skipped: no Python (set SYNAPTEXT_PYTHON or SYNAPTEXT_ROOT)");
        return;
    };
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("results/submissions/reading_eeg/synthetic");
    std::fs::create_dir_all(&dir).unwrap();
    let st = Command::new(&py).current_dir(repo()).args(["-c", WRITE]).arg(repo()).arg(&dir).status().unwrap();
    assert!(st.success(), "writing the synthetic arms");
    std::fs::write(dir.join("submission.toml"), MANIFEST).unwrap();
    let stored: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("compare.json")).unwrap()).unwrap();
    assert_eq!(stored["result"]["ok"], json!(true), "{}", stored["result"]);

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
