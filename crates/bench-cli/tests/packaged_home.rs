//! The home of a `synaptext` installed by the `synaptext` wheel, end to end: the built binary copied into an
//! install prefix laid out as pip lays out the wheel (`<prefix>/bin/synaptext`, `<prefix>/share/synaptext/snapshot/`), run
//! from a directory with no checkout around (`synaptext list --json`, whose `workspace` names the home). It must take the snapshot as its home, copied once under the workspace,
//! also through a link to the binary (as `uv tool install` makes), and `SYNAPTEXT_REPO` must win over the snapshot.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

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
title = "an experiment"
name = "An experiment"
family = "fam"
env = "core"
module = "families.fam.run"
procs = 1
datasets = []
methods = ["m"]
tolerance_points = 0.5
status = "done"
"#;

/// pipeline/ with one experiment and its module: enough for `list`.
fn home_files(dir: &Path) {
    std::fs::create_dir_all(dir.join("pipeline").join("datasets")).unwrap();
    std::fs::create_dir_all(dir.join("families").join("fam")).unwrap();
    std::fs::write(dir.join("pipeline").join("bench.toml"), BENCH).unwrap();
    std::fs::write(dir.join("pipeline").join("experiments.toml"), EXPERIMENTS).unwrap();
    std::fs::write(dir.join("families").join("fam").join("run.py"), "").unwrap();
}

/// An install prefix with this test's binary and a snapshot at commit `abc1234`; the binary's path.
fn installed(t: &Path) -> PathBuf {
    let prefix = t.join("venv");
    let snap = prefix.join("share/synaptext/snapshot");
    home_files(&snap);
    std::fs::write(snap.join("COMMIT"), "abc1234\n").unwrap();
    std::fs::create_dir_all(prefix.join("bin")).unwrap();
    let exe = prefix.join("bin/synaptext");
    std::fs::copy(env!("CARGO_BIN_EXE_synaptext"), &exe).unwrap();
    exe
}

fn cli(t: &Path, exe: &Path, repo_env: Option<&Path>) -> Output {
    let cwd = t.join("elsewhere");
    std::fs::create_dir_all(&cwd).unwrap();
    let mut cmd = Command::new(exe);
    cmd.args(["--json", "list"])
        .current_dir(&cwd)
        .env("HOME", t.join("home"))
        .env("SYNAPTEXT_PROFILE", "site")
        .env("SYNAPTEXT_ROOT", t.join("ws"))
        .env_remove("SYNAPTEXT_DATA")
        .env_remove("SYNAPTEXT_RUNS")
        .env_remove("SYNAPTEXT_REPO")
        .stdin(Stdio::null());
    for name in synaptext::env::READ {
        for old in &synaptext::env::names(name)[1..] {
            cmd.env_remove(old);
        }
    }
    if let Some(r) = repo_env {
        cmd.env("SYNAPTEXT_REPO", r);
    }
    cmd.output().unwrap()
}

fn workspace(o: &Output) -> Value {
    let d: Value = serde_json::from_slice(&o.stdout).unwrap_or_else(|e| {
        panic!("{e}: stdout {} stderr {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr))
    });
    assert_eq!(d["ok"], Value::Bool(true), "{d}");
    d["workspace"].clone()
}

#[test]
fn an_installed_cli_outside_a_checkout_uses_its_snapshot_copied_once() {
    let t = tempfile::tempdir().unwrap();
    let t = &std::fs::canonicalize(t.path()).unwrap();
    let exe = installed(t);
    let want = t.join("ws/home").join(format!("{}-abc1234", env!("CARGO_PKG_VERSION")));

    let first = cli(t, &exe, None);
    let ws = workspace(&first);
    assert_eq!(ws["repo_origin"], "snapshot");
    assert_eq!(ws["repo"], want.display().to_string());
    assert!(String::from_utf8_lossy(&first.stderr).contains("copied the packaged snapshot"));
    assert_eq!(std::fs::read_to_string(want.join("COMMIT")).unwrap(), "abc1234\n");

    // Through a link from another directory, as `uv tool install` makes: the same copy, nothing copied again.
    std::fs::create_dir_all(t.join("local/bin")).unwrap();
    std::os::unix::fs::symlink(&exe, t.join("local/bin/synaptext")).unwrap();
    let linked = cli(t, &t.join("local/bin/synaptext"), None);
    assert_eq!(workspace(&linked)["repo"], want.display().to_string());
    assert!(!String::from_utf8_lossy(&linked.stderr).contains("copied"), "{}", String::from_utf8_lossy(&linked.stderr));

    // SYNAPTEXT_REPO names another home and wins over the snapshot.
    let other = t.join("other");
    home_files(&other);
    let ws = workspace(&cli(t, &exe, Some(&other)));
    assert_eq!(ws["repo_origin"], "env");
    assert_eq!(ws["repo"], other.display().to_string());
}
