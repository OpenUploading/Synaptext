//! Every `--json` document carries `schema_version`, a usage error and a command without a document give the error
//! document, and `report --json` rows carry `state` (schema version 2). A closed stdout ends a command quietly. Runs
//! the built binary on this checkout with read-only commands.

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

/// `synaptext ARGS`: exit code, stdout, stderr.
fn plain(args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_synaptext")).args(args).output().unwrap();
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (out.status.code().unwrap_or(-1), text(&out.stdout), text(&out.stderr))
}

#[test]
fn a_usage_error_gives_the_error_document_and_keeps_its_message_and_exit_code() {
    for (args, command, says) in [
        (&["list", "--no-such-flag"][..], "list", "--no-such-flag"),
        (&["dev", "check"], "dev check", "<CONFIG>"),
        (&["audit", "--no-such-flag"], "audit", "--no-such-flag"),
        (&["no-such-command"], "synaptext", "no-such-command"),
    ] {
        let (rc, out, err) = plain(args);
        assert_eq!((rc, out.as_str()), (2, ""), "{args:?}: without --json, stdout stays empty");
        let with: Vec<&str> = args.iter().copied().chain(["--json"]).collect();
        let (rc, out, err_json) = plain(&with);
        let doc: Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("{with:?}: {e}: {out}"));
        assert_eq!((rc, doc["exit_code"].as_i64(), doc["ok"].as_bool()), (2, Some(2), Some(false)), "{doc}");
        assert_eq!((doc["command"].as_str(), doc["schema_version"].as_u64()), (Some(command), Some(2)), "{doc}");
        let msg = doc["error"].as_str().unwrap();
        assert!(msg.contains(says) && err_json.ends_with(&format!("error: {msg}\n")), "{doc}\n{err_json}");
        // the usage line below it may name --json, which was given
        assert_eq!(err.lines().next(), err_json.lines().next(), "{args:?}: the message is the one without --json");
    }
    // a group without its subcommand, which clap answers with the group's help
    let (rc, doc) = json(&["dev"]);
    assert_eq!((rc, doc["command"].as_str()), (2, Some("dev")), "{doc}");
    assert!(doc["error"].as_str().unwrap().starts_with("a subcommand is missing"), "{doc}");
    // after `--`, `--json` is the experiment's
    let (rc, out, _) = plain(&["run", "--no-such-flag", "--", "--json"]);
    assert_eq!((rc, out.as_str()), (2, ""));
    // help and version are text with or without --json
    for (flag, says) in [("--help", "Usage: synaptext"), ("--version", env!("CARGO_PKG_VERSION"))] {
        let (rc, out, _) = plain(&["--json", flag]);
        assert!(rc == 0 && out.contains(says) && !out.starts_with('{'), "{flag}: {rc} {out}");
    }
}

#[test]
fn a_command_without_a_document_does_nothing_and_says_so() {
    for args in
        [&["run", "E1.1", "--dry-run"][..], &["fetch", "ds003626", "--dry-run"], &["dashboard", "--check"], &["mcp"]]
    {
        let (rc, doc) = json(args);
        assert_eq!((rc, doc["command"].as_str(), doc["ok"].as_bool()), (1, Some(args[0]), Some(false)), "{doc}");
        assert!(doc["error"].as_str().unwrap().contains("has no JSON document"), "{doc}");
    }
}

#[test]
fn a_closed_stdout_ends_a_command_quietly() {
    let repo = repo();
    for args in [&["list"][..], &["--json", "list"], &["check"]] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_synaptext"));
        let out = cmd.arg("--repo").arg(&repo).args(args).stdout(writer).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(141), "{args:?}: {err}");
        assert!(!err.contains("panicked") && !err.contains("Broken pipe"), "{args:?}: {err}");
    }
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
