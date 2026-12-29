//! A relative path on the command line or in the environment is taken from the directory `synaptext` was started in, also
//! by the processes it starts in the checkout. The built binary runs in a project directory beside a link to this
//! checkout, with a shell script in place of Python.

use serde_json::Value;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

fn repo() -> PathBuf {
    std::fs::canonicalize(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).unwrap()
}

/// `<t>/project` (the working directory), with `venv/bin/python`, and `<t>/bench`, a link to this checkout. The script
/// prints one document: where it ran, its arguments and the workspace variable it saw.
fn layout(t: &Path) {
    std::fs::create_dir_all(t.join("project/venv/bin")).unwrap();
    std::os::unix::fs::symlink(repo(), t.join("bench")).unwrap();
    let py = t.join("project/venv/bin/python");
    let doc = r#"{"ok": true, "exit_code": 0, "cwd": "%s", "args": "%s", "root": "%s"}\n"#;
    std::fs::write(&py, format!("#!/bin/sh\nprintf '{doc}' \"$(pwd -P)\" \"$*\" \"$SYNAPTEXT_ROOT\"\n")).unwrap();
    std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// `synaptext --json <args>` in `<t>/project` with only the variables of `env`; its document.
fn cli(t: &Path, args: &[&str], env: &[(&str, &str)]) -> Value {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_synaptext"));
    cmd.arg("--json").args(args).current_dir(t.join("project")).env("HOME", t.join("home")).stdin(Stdio::null());
    for name in synaptext::env::READ {
        for n in synaptext::env::names(name) {
            cmd.env_remove(n);
        }
    }
    let o = cmd.env_remove("SYNAPTEXT_REPO").envs(env.iter().copied()).output().unwrap();
    let doc: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("{e}: stdout {} stderr {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    });
    assert_eq!(doc["ok"], Value::Bool(true), "{args:?} {env:?}: {doc}");
    doc
}

#[test]
fn a_relative_repo_and_workspace_are_reported_as_absolute_paths() {
    let t = tempfile::tempdir().unwrap();
    let t = &std::fs::canonicalize(t.path()).unwrap();
    layout(t);
    let roots = [("SYNAPTEXT_ROOT", "../ws"), ("SYNAPTEXT_DATA", "../data"), ("SYNAPTEXT_RUNS", "runs")];
    let flag = cli(t, &["--repo", "../bench", "list"], &roots);
    let mut with_repo = roots.to_vec();
    with_repo.push(("SYNAPTEXT_REPO", "../bench"));
    let env = cli(t, &["list"], &with_repo);
    for (doc, origin) in [(&flag, "flag"), (&env, "env")] {
        let ws = &doc["workspace"];
        assert_eq!(ws["repo_origin"], origin);
        let home = PathBuf::from(ws["repo"].as_str().unwrap());
        assert!(home.is_absolute(), "{}", home.display());
        assert_eq!(std::fs::canonicalize(home).unwrap(), repo());
        for (k, p) in [("root", "../ws"), ("data", "../data"), ("runs", "runs")] {
            assert_eq!(ws[k]["path"], t.join("project").join(p).display().to_string(), "{k}");
        }
    }
}

#[test]
fn a_child_in_the_checkout_gets_the_interpreter_and_the_workspace_of_the_users_directory() {
    let t = tempfile::tempdir().unwrap();
    let t = &std::fs::canonicalize(t.path()).unwrap();
    layout(t);
    let ws = t.join("project/../ws").display().to_string();
    let common = [("SYNAPTEXT_ROOT", "../ws"), ("SYNAPTEXT_REPO", "../bench")];
    let mut with_python = common.to_vec();
    with_python.push(("SYNAPTEXT_PYTHON", "venv/bin/python"));
    for doc in
        [cli(t, &["data", "--python", "venv/bin/python", "list"], &common), cli(t, &["data", "list"], &with_python)]
    {
        assert_eq!(doc["cwd"], repo().display().to_string());
        assert!(doc["args"].as_str().unwrap().ends_with(&format!("--workspace {ws}")), "{doc}");
        assert_eq!(doc["root"], ws, "the child's own variable names the same workspace");
    }
}
