//! `synaptext method new` and `synaptext method check` against goldens (tests/fixtures/method_new/).
//!
//! `base/` is a small repository with one family. Each case directory holds the command's arguments (`args`, one per
//! line), what it prints (`stdout.txt`), every file it writes or changes, as the whole file (`changed/`), and what
//! `synaptext method check --json` then reports (`check.json`). The goldens were written by the release binary: copy
//! `base/` to a scratch directory, run `synaptext --repo <copy> $(cat <case>/args)` there and `synaptext --repo <copy> --json
//! method check <id>`, and keep every file that differs from `base/`.

use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

const CASES: [&str; 2] = ["from_card", "new_family"];

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/method_new")
}

fn cli(repo: &Path, args: &[String]) -> (i32, String, String) {
    let home = tempfile::tempdir().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_synaptext"))
        .arg("--repo")
        .arg(repo)
        .args(args)
        .env("SYNAPTEXT_PROFILE", Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pipeline/profiles/local.toml"))
        .env("HOME", home.path())
        .env("SYNAPTEXT_ROOT", home.path().join("ws"))
        .env_remove("BENCH_ROOT")
        .env_remove("BENCH_PROFILE")
        .env_remove("SYNAPTEXT_REPO")
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    eprintln!("{err}");
    (out.status.code().unwrap_or(-1), String::from_utf8_lossy(&out.stdout).into_owned(), err)
}

fn strs(xs: &[&str]) -> Vec<String> {
    xs.iter().map(|s| s.to_string()).collect()
}

/// Every file under `dir`, by its path relative to `dir`, with its bytes.
fn tree(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, d: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                let rel = p.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
                out.insert(rel, std::fs::read(&p).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

fn copy_base() -> tempfile::TempDir {
    let t = tempfile::tempdir().unwrap();
    for (rel, bytes) in tree(&fixtures().join("base")) {
        let p = t.path().join(&rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, bytes).unwrap();
    }
    t
}

fn args_of(case: &str) -> Vec<String> {
    std::fs::read_to_string(fixtures().join(case).join("args")).unwrap().lines().map(str::to_string).collect()
}

/// The files of `now` that are new or differ from `base`.
fn changed(base: &BTreeMap<String, Vec<u8>>, now: &BTreeMap<String, Vec<u8>>) -> BTreeMap<String, Vec<u8>> {
    now.iter().filter(|(k, v)| base.get(*k) != Some(v)).map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn text(m: &BTreeMap<String, Vec<u8>>) -> BTreeMap<String, String> {
    m.iter().map(|(k, v)| (k.clone(), String::from_utf8_lossy(v).into_owned())).collect()
}

#[test]
fn method_new_writes_the_golden_files_and_method_check_lists_the_golden_gaps() {
    let base = tree(&fixtures().join("base"));
    for case in CASES {
        let dir = fixtures().join(case);
        let repo = copy_base();
        let args = args_of(case);
        let (rc, out, _) = cli(repo.path(), &args);
        assert_eq!(rc, 0, "{case}: {out}");
        assert_eq!(out, std::fs::read_to_string(dir.join("stdout.txt")).unwrap(), "{case}: stdout");
        let got = changed(&base, &tree(repo.path()));
        let want = tree(&dir.join("changed"));
        assert_eq!(text(&got), text(&want), "{case}: the files written differ from {case}/changed/");
        let id = &args[2];
        let (rc, out, _) = cli(repo.path(), &strs(&["--json", "method", "check", id]));
        assert_eq!(rc, 1, "{case}: a scaffolded method is not ready to measure: {out}");
        let got: Value = serde_json::from_str(&out).unwrap();
        let want: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("check.json")).unwrap()).unwrap();
        assert_eq!(got, want, "{case}: method check --json");
        assert_eq!(got["ready_to_measure"], false);
    }
}

#[test]
fn method_new_overwrites_nothing_and_a_dry_run_writes_nothing() {
    let repo = copy_base();
    let before = tree(repo.path());
    let mut args = args_of("from_card");
    args.push("--dry-run".into());
    let (rc, out, _) = cli(repo.path(), &args);
    assert_eq!(rc, 0, "{out}");
    assert!(out.starts_with("would scaffold method toy_wide"), "{out}");
    assert_eq!(tree(repo.path()), before, "a dry run wrote files");
    args.pop();
    assert_eq!(cli(repo.path(), &args).0, 0);
    let after = tree(repo.path());
    let (rc, _, err) = cli(repo.path(), &args);
    assert_eq!(rc, 1);
    assert!(err.contains("pipeline/zoo/toy_wide/method.toml exists"), "{err}");
    assert_eq!(tree(repo.path()), after, "a refused second call wrote files");
}

#[test]
fn method_new_refuses_bad_input_before_writing() {
    let repo = copy_base();
    let before = tree(repo.path());
    let cases: [(&[&str], &str); 6] = [
        (&["method", "new", "Bad-Id", "--family", "toy"], "lower case letters, digits and _ only"),
        (&["method", "new", "x", "--family", "fresh"], "give --experiment"),
        (&["method", "new", "x", "--family", "toy", "--experiment", "E7.1"], "E7.1 is already in"),
        (&["method", "new", "x", "--family", "toy", "--dataset", "nope"], "no pipeline/datasets/nope.toml"),
        (&["method", "new", "x", "--family", "toy", "--target", "a/b=0.5"], "--target needs --source"),
        (&["method", "new", "x", "--family", "toy", "--upstream", "o/r@abc"], "40-character commit"),
    ];
    for (args, want) in cases {
        let (rc, _, err) = cli(repo.path(), &strs(args));
        assert_eq!(rc, 1, "{args:?}");
        assert!(err.contains(want), "{args:?}: {err}");
    }
    let (rc, out, _) = cli(repo.path(), &strs(&["--json", "method", "new", "x", "--family", "fresh"]));
    assert_eq!(rc, 1);
    let doc: Value = serde_json::from_str(&out).unwrap();
    assert_eq!((doc["command"].as_str(), doc["ok"].as_bool()), (Some("method new"), Some(false)), "{out}");
    assert_eq!(tree(repo.path()), before);
}

/// A planned card's gaps are warnings for `synaptext check`: the errors after scaffolding are the base's own.
#[test]
fn check_reports_a_planned_card_as_warnings() {
    let errors = |repo: &Path| -> Vec<Value> {
        let (_, out, _) = cli(repo, &strs(&["--json", "check"]));
        let doc: Value = serde_json::from_str(&out).unwrap();
        doc["errors"].as_array().cloned().unwrap_or_default()
    };
    for case in CASES {
        let repo = copy_base();
        let before = errors(repo.path());
        assert_eq!(cli(repo.path(), &args_of(case)).0, 0);
        assert_eq!(errors(repo.path()), before, "{case}");
        let (_, out, _) = cli(repo.path(), &strs(&["--json", "check"]));
        let id = &args_of(case)[2];
        assert!(out.contains(&format!("pipeline/zoo/{id}/method.toml (planned): ")), "{case}: {out}");
    }
}

#[test]
fn the_dev_layer_does_not_build_on_a_planned_card() {
    let repo = copy_base();
    assert_eq!(cli(repo.path(), &args_of("from_card")).0, 0);
    let proj = repo.path().join("proj");
    let (rc, _, err) = cli(repo.path(), &strs(&["dev", "new", proj.to_str().unwrap(), "--from", "toy_wide"]));
    assert_eq!(rc, 1);
    assert!(err.contains("method card toy_wide is planned"), "{err}");
}
