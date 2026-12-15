//! `synaptext measure` and its old name `synaptext reproduce`, end to end: the built binary on a synthetic checkout whose one
//! experiment `measure` does not support (its family has no `setup.sh`), so the command stops at the doctor checks
//! with exit 3 before it sets up, downloads or runs anything.
//!
//! The old name prints exactly one note on stderr and is otherwise `measure`: the same document (`"command":
//! "measure"`), the same exit code, the same remaining stderr. Exit codes 0 and 4 and the move of the old state
//! directory are covered by the unit tests in src/measure/mod.rs.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const NOTE: &str = "`reproduce` is now `measure`";

const BENCH: &str = r#"
[cpu]
budget_cores = 32
threads_per_proc = 2
cores_per_proc = 2
nice = 10
[gpu]
reservations = "/nonexistent/GPU_RESERVATIONS.md"
idle_mib = 1000
approved = [0]
note_tag = "test"
[disk]
min_free_gb = 0
[fetch]
jobs = 1
retries = 1
connect_timeout_s = 1
read_timeout_s = 1
"#;

const EXPERIMENTS: &str = r#"
[[experiment]]
id = "X1"
title = "an experiment of a family without setup.sh"
name = "an experiment of a family without setup.sh"
family = "fam"
env = "core"
module = "families.fam.run"
procs = 1
datasets = []
methods = ["m"]
tolerance_points = 0.5
status = "done"
"#;

/// A checkout with pipeline/ only, and a workspace beside it.
fn checkout(dir: &Path) -> PathBuf {
    let repo = dir.join("repo");
    std::fs::create_dir_all(repo.join("pipeline").join("datasets")).unwrap();
    std::fs::write(repo.join("pipeline").join("bench.toml"), BENCH).unwrap();
    std::fs::write(repo.join("pipeline").join("experiments.toml"), EXPERIMENTS).unwrap();
    std::fs::create_dir_all(dir.join("home")).unwrap();
    repo
}

fn bench(dir: &Path, args: &[&str]) -> Output {
    let ws = dir.join("ws");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_synaptext"));
    cmd.arg("--repo")
        .arg(dir.join("repo"))
        .args(args)
        .env("HOME", dir.join("home"))
        .env("SYNAPTEXT_PROFILE", "site")
        .env("SYNAPTEXT_ROOT", &ws)
        .env("SYNAPTEXT_DATA", ws.join("datasets"))
        .env("SYNAPTEXT_RUNS", ws.join("runs"))
        .stdin(Stdio::null());
    // The older names (BENCH_*) a site exports would add a note on stderr (env.rs); these tests compare stderr.
    for name in synaptext::env::READ {
        for old in &synaptext::env::names(name)[1..] {
            cmd.env_remove(old);
        }
    }
    cmd.output().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// Runs `args` with `measure`, then with `reproduce` in its place; checks that the old name only adds the note, and
/// returns measure's output.
fn same_as_measure(dir: &Path, args: &[&str]) -> Output {
    let new = bench(dir, args);
    let old_args: Vec<&str> = args.iter().map(|a| if *a == "measure" { "reproduce" } else { a }).collect();
    let old = bench(dir, &old_args);
    let (new_err, old_err) = (text(&new.stderr), text(&old.stderr));
    assert!(!new_err.contains(NOTE), "measure prints no note: {new_err}");
    assert_eq!(old_err.matches(NOTE).count(), 1, "one note: {old_err}");
    assert_eq!(old_err.lines().next(), Some(NOTE), "the note is the first line: {old_err}");
    assert_eq!(old_err.split_once('\n').map(|(_, rest)| rest), Some(new_err.as_str()), "the rest is measure's stderr");
    assert_eq!(old.status.code(), new.status.code(), "same exit code ({args:?})");
    match (serde_json::from_slice::<Value>(&old.stdout), serde_json::from_slice::<Value>(&new.stdout)) {
        // --json: the old name's document is measure's plus `deprecations` (docs/stability.md)
        (Ok(mut o), Ok(n)) => {
            assert!(n.get("deprecations").is_none(), "measure lists no deprecation: {n}");
            let d = o.as_object_mut().unwrap().remove("deprecations");
            assert_eq!(d, Some(serde_json::json!([{"old": "reproduce", "new": "measure", "since": "0.1.0"}])), "{o}");
            assert_eq!(o, n, "same document ({args:?})");
        }
        _ => assert_eq!(text(&old.stdout), text(&new.stdout), "same stdout ({args:?})"),
    }
    new
}

#[test]
fn reproduce_is_measure_with_one_note_on_stderr() {
    let tmp = tempfile::tempdir().unwrap();
    checkout(tmp.path());

    // --json: the document says "measure"; exit 3, this experiment is not supported
    let out = same_as_measure(tmp.path(), &["--json", "measure", "X1"]);
    assert_eq!(out.status.code(), Some(3), "{}", text(&out.stderr));
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(doc["command"], "measure", "{doc}");
    assert_eq!((doc["ok"].clone(), doc["exit_code"].clone()), (Value::Bool(false), Value::from(3)), "{doc}");
    let error = doc["error"].as_str().unwrap();
    assert!(
        error.contains("`synaptext measure` does not support X1") && error.contains("families/fam/setup.sh"),
        "{doc}"
    );
    assert_eq!(doc["assessment"]["measure"]["supported"], false, "{doc}");
    assert!(doc["assessment"]["readiness"].is_string(), "{doc}");
    assert!(text(&out.stderr).contains("synaptext measure X1: "), "{}", text(&out.stderr));

    // text mode: the same exit code and summary
    let out = same_as_measure(tmp.path(), &["measure", "X1"]);
    assert_eq!(out.status.code(), Some(3));
    assert!(text(&out.stdout).starts_with("measure X1\n"), "{}", text(&out.stdout));

    // an unknown experiment: exit 1, the error document still says "measure"
    let out = same_as_measure(tmp.path(), &["--json", "measure", "NOPE"]);
    assert_eq!(out.status.code(), Some(1));
    let doc: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!((doc["command"].as_str(), doc["exit_code"].as_i64()), (Some("measure"), Some(1)), "{doc}");

    // the arguments are measure's: a bad value is a usage error (2) under both names, reported by the argument
    // parser before the command (or its note) runs
    for name in ["measure", "reproduce"] {
        let out = bench(tmp.path(), &[name, "X1", "--gpu", "x"]);
        assert_eq!(out.status.code(), Some(2), "{name}: {}", text(&out.stderr));
        assert!(!text(&out.stderr).contains(NOTE), "{name}: {}", text(&out.stderr));
    }

    // nothing was set up: the run stopped at the doctor checks
    assert!(!tmp.path().join("ws").join("runs").join("_measure").exists());
}
