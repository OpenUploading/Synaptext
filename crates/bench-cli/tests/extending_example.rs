//! The worked example of docs/extending.md: `synaptext check` accepts examples/extending/ as a repository, and
//! `synaptext report` finds its one comparison measured and within tolerance. tests/test_extending_example.py checks that
//! the example's run module writes the committed record.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// `synaptext --repo examples/extending <args>` with the repository's local profile, in an empty home and workspace.
fn cli(args: &[&str]) -> (i32, String) {
    let repo = repo();
    let home = tempfile::tempdir().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_synaptext"))
        .arg("--repo")
        .arg(repo.join("examples/extending"))
        .args(args)
        .env("SYNAPTEXT_PROFILE", repo.join("pipeline/profiles/local.toml"))
        .env("HOME", home.path())
        .env("SYNAPTEXT_ROOT", home.path().join("ws"))
        .env_remove("BENCH_ROOT")
        .env_remove("BENCH_PROFILE")
        .output()
        .unwrap();
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
}

#[test]
fn check_accepts_the_example() {
    let (rc, out) = cli(&["check"]);
    assert_eq!(rc, 0, "{out}");
    assert!(out.contains("1 experiments, 0 datasets, 0 pipelines, 1 targets"), "{out}");
    // A fresh workspace has no core env, which `check` reports as a warning, not an error.
    assert!(out.contains(": 0 errors,"), "{out}");
    assert!(!out.contains("has no non-smoke record"), "{out}");
}

#[test]
fn report_finds_the_example_comparison_within_tolerance() {
    let (rc, out) = cli(&["--json", "report"]);
    assert_eq!(rc, 0, "{out}");
    let doc: Value = serde_json::from_str(&out).unwrap();
    let rows = doc["rows"].as_array().unwrap_or_else(|| panic!("no rows array: {out}"));
    assert_eq!(rows.len(), 1, "{out}");
    assert_eq!(rows[0]["target_id"], "example-nc-accuracy");
    assert_eq!(rows[0]["state"], "within_tolerance", "{out}");
}
