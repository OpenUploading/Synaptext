//! The CLI's names (the Synaptext rename): the binary `synaptext`, with `bench` kept as its older name for now;
//! the `SYNAPTEXT_*` variables, whose older `BENCH_*` names are still read with one note on stderr; and the
//! default workspace `~/.synaptext`. Runs the built binaries. The `bench` binary is built only with the feature
//! `legacy-name` (as the wheel is); `cargo test --features legacy-name --test names` runs the test of both names, and
//! scripts/azure/pytest.sh runs it after the default `cargo test`.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const SYNAPTEXT: &str = env!("CARGO_BIN_EXE_synaptext");
#[cfg(feature = "legacy-name")]
const BENCH: &str = env!("CARGO_BIN_EXE_bench");

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// `exe args` with none of the CLI's variables set under any name, then `vars` set.
fn run(exe: &str, args: &[&str], home: &Path, vars: &[(&str, &Path)]) -> Output {
    let mut cmd = Command::new(exe);
    cmd.args(args).env("HOME", home);
    for name in synaptext::env::READ.iter().chain(synaptext::env::SET_FOR_CHILDREN.iter()) {
        for n in synaptext::env::names(name) {
            cmd.env_remove(n);
        }
    }
    for (k, v) in vars {
        cmd.env(k, v);
    }
    cmd.output().unwrap()
}

#[cfg(feature = "legacy-name")]
#[test]
fn each_binary_shows_the_name_it_was_started_under_and_nothing_else_differs() {
    let home = tempfile::tempdir().unwrap();
    let version = env!("CARGO_PKG_VERSION");
    let repo = repo();
    let list = ["--repo", repo.to_str().unwrap(), "--json", "list"];
    let ws = home.path().join("ws");
    let mut docs = Vec::new();
    for (exe, name) in [(SYNAPTEXT, "synaptext"), (BENCH, "bench")] {
        let out = run(exe, &["--version"], home.path(), &[]);
        assert!(out.status.success(), "{name}: {out:?}");
        assert_eq!(text(&out.stdout), format!("{name} {version}\n"));
        assert_eq!(text(&out.stderr), "", "{name} prints nothing extra");

        let out = run(exe, &["--help"], home.path(), &[]);
        assert!(text(&out.stdout).contains(&format!("Usage: {name} [OPTIONS] <COMMAND>")), "{}", text(&out.stdout));

        // A usage error (exit 2) names the program in its usage line.
        let out = run(exe, &["no-such-command"], home.path(), &[]);
        assert_eq!(out.status.code(), Some(2), "{name}: {out:?}");
        let err = text(&out.stderr);
        assert!(err.starts_with("error: ") && err.contains(&format!("Usage: {name} [OPTIONS] <COMMAND>")), "{err}");

        // The same document from every name, and no note.
        let out = run(exe, &list, home.path(), &[("SYNAPTEXT_ROOT", &ws)]);
        assert!(out.status.success(), "{name}: {out:?}");
        assert!(!text(&out.stderr).contains("note: "), "{name}: {}", text(&out.stderr));
        docs.push(serde_json::from_slice::<serde_json::Value>(&out.stdout).unwrap());
    }
    assert!(docs.windows(2).all(|w| w[0] == w[1]), "both binaries give the same document");
}

#[test]
fn display_name_is_an_older_name_only_when_started_under_it() {
    use std::ffi::OsStr;
    let name = |a: &str| synaptext::display_name(Some(OsStr::new(a)));
    assert_eq!(name("/usr/local/bin/bench"), "bench");
    assert_eq!(name("bench"), "bench");
    assert_eq!(name("/home/u/.local/bin/synaptext"), "synaptext");
    assert_eq!(name("bench-cli"), "synaptext");
    assert_eq!(synaptext::display_name(None), "synaptext");
}

/// `synaptext --json list` in `home` with `vars`: (the document, stderr).
fn list(home: &Path, vars: &[(&str, &Path)]) -> (serde_json::Value, String) {
    let repo = repo();
    let out = run(SYNAPTEXT, &["--repo", repo.to_str().unwrap(), "--json", "list"], home, vars);
    let doc: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("{e}: {out:?}"));
    (doc, text(&out.stderr))
}

#[test]
fn the_older_variable_names_still_work_with_one_note() {
    let tmp = tempfile::tempdir().unwrap();
    let ws = tmp.path().join("ws");
    let (data, runs) = (ws.join("datasets"), ws.join("runs"));

    let (old_doc, old_err) = list(
        tmp.path(),
        &[("BENCH_ROOT", &ws), ("BENCH_DATA", &data), ("BENCH_RUNS", &runs), ("BENCH_PROFILE", Path::new("site"))],
    );
    let notes: Vec<&str> = old_err.lines().filter(|l| l.starts_with("note: read ")).collect();
    assert_eq!(
        notes,
        ["note: read BENCH_ROOT as SYNAPTEXT_ROOT, BENCH_DATA as SYNAPTEXT_DATA, BENCH_RUNS as SYNAPTEXT_RUNS, \
             BENCH_PROFILE as SYNAPTEXT_PROFILE; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be \
             removed in a later minor release"],
        "one note line: {old_err}"
    );
    assert_eq!(old_err.lines().next(), Some(notes[0]), "the note comes first: {old_err}");

    let (new_doc, new_err) = list(
        tmp.path(),
        &[
            ("SYNAPTEXT_ROOT", &ws),
            ("SYNAPTEXT_DATA", &data),
            ("SYNAPTEXT_RUNS", &runs),
            ("SYNAPTEXT_PROFILE", Path::new("site")),
        ],
    );
    assert!(!new_err.contains("note: read "), "{new_err}");
    assert_eq!(old_doc, new_doc, "the older names select the same workspace and profile");

    // SYNAPTEXT_* wins over BENCH_*, without a note.
    let other = tmp.path().join("other");
    let (doc, err) = list(tmp.path(), &[("SYNAPTEXT_ROOT", &ws), ("BENCH_ROOT", &other)]);
    assert!(!err.contains("note: read "), "{err}");
    assert_eq!(doc["workspace"]["root"]["path"], new_doc["workspace"]["root"]["path"], "{doc}");
}

#[test]
fn the_default_workspace_is_synaptext() {
    let path = |home: &Path| {
        let (doc, err) = list(home, &[]);
        assert!(!err.contains("note: read "), "{err}");
        PathBuf::from(doc["workspace"]["root"]["path"].as_str().unwrap_or_else(|| panic!("{doc}")))
    };
    let fresh = tempfile::tempdir().unwrap();
    assert_eq!(path(fresh.path()), fresh.path().join(".synaptext"));
}
