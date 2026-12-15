//! Every `--json` document carries `schema_version`, and `report --json` rows carry `state` (schema version 2).
//! Runs the built binary on this checkout with read-only commands.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn json(args: &[&str]) -> (i32, Value) {
    let repo = repo();
    let out = Command::new(env!("CARGO_BIN_EXE_synaptext"))
        .arg("--repo")
        .arg(&repo)
        .arg("--json")
        .args(args)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let doc =
        serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("{args:?}: not one JSON document ({e}): {stdout}"));
    (out.status.code().unwrap_or(-1), doc)
}

#[test]
fn every_json_document_has_the_schema_version() {
    for args in [
        &["list"][..],
        &["check"],
        &["report"],
        &["recompute"],
        &["pipeline", "check", "pipeline/pipelines/brennan.toml"],
    ] {
        let (_, doc) = json(args);
        assert_eq!(doc["schema_version"], 2, "{args:?}: {doc}");
    }
    // An error document too.
    let (rc, doc) = json(&["report", "--out", "x.md"]);
    assert_eq!((rc, doc["ok"].as_bool(), doc["schema_version"].as_u64()), (1, Some(false), Some(2)), "{doc}");
}

#[test]
fn report_rows_have_a_state_and_no_verdict() {
    let (rc, doc) = json(&["report"]);
    assert_eq!(rc, 0, "{doc}");
    let rows = doc["rows"].as_array().unwrap();
    assert!(!rows.is_empty());
    let ids = ["within_tolerance", "outside_tolerance", "stale", "no_comparison_row", "not_run", "no_tolerance"];
    for r in rows {
        assert!(r.get("verdict").is_none(), "{r}");
        assert!(ids.contains(&r["state"].as_str().unwrap()), "{r}");
    }
    let s = &doc["summary"];
    assert!(s.get("reproduced").is_none(), "{s}");
    let total = s["total"].as_u64().unwrap();
    assert_eq!(ids.iter().map(|k| s[*k].as_u64().unwrap()).sum::<u64>(), total, "{s}");
    let by_kind: u64 = ["published", "own_prior"].iter().map(|k| s["by_kind"][*k]["total"].as_u64().unwrap()).sum();
    assert_eq!(by_kind, total, "{s}");
}

#[test]
fn submit_refuses_a_missing_run_with_an_error_document() {
    let (rc, doc) = json(&["submit", "/nonexistent/records/c/r", "--licence", "CC-BY-4.0"]);
    assert_eq!((rc, doc["command"].as_str(), doc["ok"].as_bool()), (1, Some("submit"), Some(false)), "{doc}");
    assert!(doc["error"].as_str().unwrap_or_default().contains("record.json"), "{doc}");
}

#[test]
fn recompute_reports_a_directory_it_cannot_read_and_exits_1() {
    let (rc, doc) = json(&["recompute", "/nonexistent/submissions/f/s"]);
    assert_eq!((rc, doc["command"].as_str(), doc["ok"].as_bool()), (1, Some("recompute"), Some(false)), "{doc}");
    let row = &doc["submissions"][0];
    assert_eq!(row["status"], "error", "{doc}");
    assert!(row["error"].as_str().unwrap_or_default().contains("submission.toml"), "{doc}");
    assert_eq!(doc["counts"]["error"], 1, "{doc}");
}

#[test]
fn stop_refuses_an_unknown_job_with_an_error_document() {
    let (rc, doc) = json(&["stop", "no-such-job"]);
    assert_eq!((rc, doc["command"].as_str(), doc["ok"].as_bool()), (1, Some("stop"), Some(false)), "{doc}");
    assert_eq!(doc["schema_version"], 2, "{doc}");
    assert!(doc["error"].as_str().unwrap_or_default().contains("no-such-job"), "{doc}");
}
