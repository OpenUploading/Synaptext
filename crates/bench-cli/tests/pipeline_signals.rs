//! `synaptext pipeline run` when its terminal closes: the built binary on a synthetic checkout whose one pipeline has one
//! stage that sleeps. The runner's output is closed too, as it is after a hang-up.

use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const BENCH: &str = "[cpu]\nbudget_cores = 8\nthreads_per_proc = 2\ncores_per_proc = 2\nnice = 10\n\
    [gpu]\nreservations = \"/dev/null\"\nidle_mib = 1000\napproved = []\nnote_tag = \"t\"\n\
    [disk]\nmin_free_gb = 0\n[fetch]\njobs = 1\nretries = 0\nconnect_timeout_s = 1\nread_timeout_s = 1\n";

/// The stage writes its pid, then becomes a sleep.
const PIPELINE: &str = "[[stage]]\nname = \"hold\"\n\
    command = [\"sh\", \"-c\", \"echo $$ > pid.tmp && mv pid.tmp pid && exec sleep 60\"]\n";

fn kill(pid: u32, signal: i32) -> bool {
    unsafe { libc::kill(pid as libc::pid_t, signal) == 0 }
}

/// Starts the run with SIGHUP as `hang_up` (SIG_DFL as under a terminal, SIG_IGN as under nohup), waits until its stage
/// runs, and closes the runner's output. Returns the runner and the stage's pid.
fn start(dir: &Path, hang_up: libc::sighandler_t) -> (Child, u32) {
    let repo = dir.join("repo");
    std::fs::create_dir_all(repo.join("pipeline/pipelines")).unwrap();
    std::fs::create_dir_all(dir.join("home")).unwrap();
    std::fs::write(repo.join("pipeline/bench.toml"), BENCH).unwrap();
    std::fs::write(repo.join("pipeline/experiments.toml"), "experiment = []\n").unwrap();
    std::fs::write(repo.join("pipeline/pipelines/hold.toml"), PIPELINE).unwrap();
    let ws = dir.join("ws");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_synaptext"));
    cmd.arg("--repo")
        .arg(&repo)
        .args(["pipeline", "run", "hold"])
        .env("HOME", dir.join("home"))
        .env("SYNAPTEXT_PROFILE", "site")
        .env("SYNAPTEXT_ROOT", &ws)
        .env("SYNAPTEXT_DATA", ws.join("datasets"))
        .env("SYNAPTEXT_RUNS", ws.join("runs"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    unsafe {
        cmd.pre_exec(move || {
            libc::signal(libc::SIGHUP, hang_up);
            Ok(())
        });
    }
    let mut run = cmd.spawn().unwrap();
    let t0 = Instant::now();
    let stage = loop {
        if let Ok(s) = std::fs::read_to_string(repo.join("pid")) {
            break s.trim().parse().unwrap();
        }
        assert!(t0.elapsed() < Duration::from_secs(20), "the stage never started: {:?}", run.try_wait());
        std::thread::sleep(Duration::from_millis(20));
    };
    drop(run.stdout.take());
    (run, stage)
}

/// Waits for the runner and says whether its stage is still there; ends it if so.
fn end(mut run: Child, stage: u32) -> (Option<i32>, bool) {
    let code = run.wait().unwrap().code();
    let left = kill(stage, 0);
    if left {
        kill(stage, libc::SIGKILL);
    }
    (code, left)
}

#[test]
fn a_closed_terminal_stops_the_stages() {
    let t = tempfile::tempdir().unwrap();
    let (run, stage) = start(t.path(), libc::SIG_DFL);
    assert!(kill(run.id(), libc::SIGHUP));
    assert_eq!(end(run, stage), (Some(1), false), "exit code, and whether the stage was left running");
    assert!(!t.path().join("ws/runs/_azure/hold.done").exists(), "a stopped stage is not marked");
}

#[test]
fn under_nohup_the_run_goes_on_and_sigterm_still_stops_it() {
    let t = tempfile::tempdir().unwrap();
    let (mut run, stage) = start(t.path(), libc::SIG_IGN);
    assert!(kill(run.id(), libc::SIGHUP));
    std::thread::sleep(Duration::from_secs(1));
    let goes_on = run.try_wait().unwrap().is_none() && kill(stage, 0);
    kill(run.id(), libc::SIGTERM);
    assert_eq!(end(run, stage), (Some(1), false), "exit code, and whether the stage was left running");
    assert!(goes_on, "a hang-up ended a run started with nohup");
}
