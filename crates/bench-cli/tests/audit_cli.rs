//! `synaptext audit` end to end: the built binary on the examples in examples/audit, each with a known result, and
//! `--example`.
//!
//! Needs a Python with numpy, scipy, scikit-learn and pyriemann: $SYNAPTEXT_PYTHON, else
//! $SYNAPTEXT_ROOT/envs/core/bin/python (the core env on a site), each also under its older name BENCH_*.
//! Without one the test says so and passes, unless SYNAPTEXT_AUDIT_E2E=1 (or an older name of it) requires it.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn python() -> Option<PathBuf> {
    // The test process does not adopt older names as the binary does (env.rs), so it reads them itself.
    let from = |k: &str| {
        let get = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        synaptext::env::names(k).iter().find_map(|n| get(n))
    };
    from("SYNAPTEXT_PYTHON")
        .or_else(|| from("SYNAPTEXT_ROOT").map(|r| r.join("envs/core/bin/python")))
        .filter(|p| p.exists())
}

fn bench(args: &[&str]) -> (i32, String) {
    bench_in(None, args)
}

/// With `root`, the workspace is there (SYNAPTEXT_ROOT) and nothing of the caller's workspace is seen.
fn bench_in(root: Option<&Path>, args: &[&str]) -> (i32, String) {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_synaptext"));
    if let Some(r) = root {
        for name in ["SYNAPTEXT_ROOT", "SYNAPTEXT_DATA", "SYNAPTEXT_RUNS"] {
            for n in synaptext::env::names(name) {
                cmd.env_remove(n);
            }
        }
        cmd.env("SYNAPTEXT_ROOT", r);
    }
    let out = cmd.args(args).output().unwrap();
    eprintln!("{}", String::from_utf8_lossy(&out.stderr));
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned())
}

/// (example, verdict, exit code, [(check, status)])
type Case = (&'static str, &'static str, i32, &'static [(&'static str, &'static str)]);

#[test]
fn audit_examples_reach_their_expected_verdicts() {
    let Some(py) = python() else {
        let required =
            synaptext::env::names("SYNAPTEXT_AUDIT_E2E").iter().any(|k| std::env::var(k).as_deref() == Ok("1"));
        assert!(!required, "SYNAPTEXT_AUDIT_E2E=1 but no Python found");
        eprintln!("skipped: no Python (set SYNAPTEXT_PYTHON or SYNAPTEXT_ROOT)");
        return;
    };
    let repo = repo();
    let tmp = tempfile::tempdir().unwrap();
    let ex = tmp.path().join("examples");
    let st =
        Command::new(&py).arg(repo.join("examples/audit/make_synthetic.py")).arg("--out").arg(&ex).status().unwrap();
    assert!(st.success(), "make_synthetic.py failed");
    let out = tmp.path().join("records");
    let (py_s, repo_s, out_s) = (py.to_str().unwrap(), repo.to_str().unwrap(), out.to_str().unwrap());
    let cases: [Case; 7] = [
        ("leaky_windows", "flagged", 5, &[("split_leakage", "fail")]),
        ("peripheral_shortcut", "flagged", 5, &[("control_peripheral_only", "fail")]),
        ("honest", "pass", 0, &[("refit_null", "pass"), ("split_leakage", "pass"), ("control_zero", "pass")]),
        ("planted_leak", "flagged", 5, &[("split_leakage", "fail"), ("control_noise", "fail")]),
        ("generation_collapsed", "flagged", 5, &[("permutation_null", "fail")]),
        ("generation_honest", "pass", 0, &[("control_noise", "pass")]),
        ("generation_teacher_forcing", "flagged", 5, &[("decoding", "fail"), ("same_output", "fail")]),
    ];
    for (name, verdict, code, expect) in cases {
        let spec = ex.join(format!("{name}.toml"));
        let (rc, stdout) =
            bench(&["--repo", repo_s, "audit", spec.to_str().unwrap(), "--json", "--python", py_s, "--out", out_s]);
        let doc: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{name}: stdout is not one JSON document ({e}): {stdout}"));
        println!("{name}: {} {} {}", doc["verdict"], doc["metric"], doc["value"]);
        assert_eq!(doc["command"], "audit");
        assert_eq!(doc["ok"], true, "{name}: {doc}");
        assert_eq!(doc["verdict"], verdict, "{name}: {doc}");
        assert_eq!((rc, doc["exit_code"].as_i64()), (code, Some(code as i64)), "{name}");
        for (check, status) in expect {
            let c = doc["checks"].as_array().unwrap().iter().find(|c| c["id"] == *check);
            let c = c.unwrap_or_else(|| panic!("{name}: no {check}"));
            assert_eq!(c["status"], *status, "{name}: {c}");
        }
        let rec: Value =
            serde_json::from_str(&std::fs::read_to_string(doc["record_path"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!((rec["family"].as_str(), rec["kind"].as_str()), (Some("audit"), Some("audit")));
        assert!(Path::new(doc["record_path"].as_str().unwrap()).starts_with(out.join("audit")));
    }

    // the text report, and an error as a JSON document with exit 1
    let (rc, text) = bench(&[
        "--repo",
        repo_s,
        "audit",
        ex.join("generation_honest.toml").to_str().unwrap(),
        "--python",
        py_s,
        "--out",
        out_s,
        "--n-perm",
        "99",
    ]);
    assert_eq!(rc, 0, "{text}");
    assert!(text.starts_with("audit example-generation-honest (files mode, generation): PASS"), "{text}");
    let bad = ex.join("bad.toml");
    std::fs::write(&bad, "label = 'b'\ntask = 'classification'\nmetric = 'wer'\nheld_out_unit = 'item'\n[files]\npredictions = 'none.csv'\n").unwrap();
    let (rc, stdout) = bench(&["--repo", repo_s, "audit", bad.to_str().unwrap(), "--json", "--python", py_s]);
    let doc: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!((rc, doc["ok"].as_bool(), doc["exit_code"].as_i64()), (1, Some(false), Some(1)));
    assert!(doc["verdict"].is_null(), "{doc}");
    assert!(doc["error"].as_str().unwrap().contains("2 problems"), "{doc}");

    // `--example NAME`: the data goes into the workspace, and a flagged example that is flagged exits 0
    let ws = tmp.path().join("ws");
    let (rc, stdout) =
        bench_in(Some(&ws), &["--repo", repo_s, "audit", "--example", "leaky_windows", "--json", "--python", py_s]);
    let doc: Value = serde_json::from_str(&stdout).unwrap_or_else(|e| panic!("not one JSON document ({e}): {stdout}"));
    assert_eq!((rc, doc["exit_code"].as_i64(), doc["verdict"].as_str()), (0, Some(0), Some("flagged")), "{doc}");
    assert_eq!(
        (doc["example"]["name"].as_str(), doc["example"]["matches"].as_bool()),
        (Some("leaky_windows"), Some(true))
    );
    assert!(ws.join("examples/audit/data/leaky_windows.npz").is_file());
    assert!(Path::new(doc["record_path"].as_str().unwrap()).starts_with(ws.join("audit")), "{doc}");
    let (rc, text) = bench_in(Some(&ws), &["--repo", repo_s, "audit", "--example", "honest", "--python", py_s]);
    assert_eq!(rc, 0, "{text}");
    assert!(text.contains("example honest: pass, the result it was built to give"), "{text}");
}

/// `--example` without a name lists the examples with their known results; it needs no Python.
#[test]
fn audit_example_without_a_name_lists_the_examples() {
    let repo = repo();
    let tmp = tempfile::tempdir().unwrap();
    let r = repo.to_str().unwrap();
    let (rc, text) = bench_in(Some(tmp.path()), &["--repo", r, "audit", "--example"]);
    assert_eq!(rc, 0, "{text}");
    let line = text.lines().find(|l| l.trim_start().starts_with("leaky_windows ")).unwrap_or_else(|| panic!("{text}"));
    assert!(line.trim_end().ends_with(" flagged (split_leakage)"), "{text}");
    let (rc, stdout) = bench_in(Some(tmp.path()), &["--repo", r, "audit", "--example", "--json"]);
    let doc: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!((rc, doc["ok"].as_bool()), (0, Some(true)));
    assert_eq!(doc["examples"].as_array().unwrap().len(), 7, "{doc}");
    // an unknown name is an error that names the examples
    let (rc, stdout) = bench_in(Some(tmp.path()), &["--repo", r, "audit", "--example", "nope", "--json"]);
    let doc: Value = serde_json::from_str(&stdout).unwrap();
    assert_eq!(rc, 1, "{doc}");
    assert!(doc["error"].as_str().unwrap().contains("generation_honest"), "{doc}");
    // a spec and --example together are a usage error
    assert_eq!(bench_in(Some(tmp.path()), &["--repo", r, "audit", "x.toml", "--example", "honest"]).0, 2);
}
