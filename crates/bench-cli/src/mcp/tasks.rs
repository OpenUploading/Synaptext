//! Background tasks of `synaptext mcp`: commands that can take long (`synaptext fetch`, `synaptext audit`) start, return a task id
//! at once, and are followed with `synaptext_task_status`.
//!
//! A task is `<runs>/_mcp/<task_id>/`. The server writes `task.json` (the argv) and starts `synaptext _mcp_task <dir>` in
//! its own session, so the task outlives the server (clients restart their servers often) and no terminal signal
//! reaches it; it notes the wrapper's pid in `wrapper.json`. The wrapper starts the command in its own process group,
//! with stdout to `stdout` and stderr to `stderr.log`, notes its pid in `child.json`, waits, and writes `exit.json`
//! (exit code or signal). So how a task ended is recorded whether or not the server is still there; a task whose
//! wrapper is gone without `exit.json` is `lost`.

use super::exec::tail;
use super::tools::{is_id, TASK_ID_MAX};
use super::Context;
use crate::paths::Paths;
use crate::sys;
use anyhow::{anyhow, bail, Context as _, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

/// Under the runs directory.
pub const DIR_NAME: &str = "_mcp";
/// The hidden subcommand that runs one task (registered in main.rs).
pub const WRAPPER_CMD: &str = "_mcp_task";

const TASK: &str = "task.json";
const WRAPPER: &str = "wrapper.json";
const CHILD: &str = "child.json";
const EXIT: &str = "exit.json";
const STDOUT: &str = "stdout";
const STDERR: &str = "stderr.log";
const WRAPPER_LOG: &str = "wrapper.log";

/// How much of a task's output its status shows.
const TAIL: usize = 8 << 10;
/// A task's stdout is parsed as its JSON result only up to this size.
const RESULT_MAX: u64 = 8 << 20;
/// A task with no wrapper pid yet is `starting` for this long, then `lost`.
const START_GRACE: Duration = Duration::from_secs(30);
/// After SIGKILL, how long `cancel` waits for the wrapper to record the end.
const KILL_WAIT: Duration = Duration::from_secs(5);

#[derive(Debug, Serialize, Deserialize)]
pub struct TaskFile {
    pub id: String,
    pub kind: String,
    /// The bench argv after `--repo <checkout>`.
    pub argv: Vec<String>,
    pub started: String,
}

/// A process we may signal later: its pid and (on Linux) its start time, so a recycled pid is never taken for it.
#[derive(Debug, Serialize, Deserialize)]
struct Proc {
    pid: u32,
    ticks: Option<u64>,
}

impl Proc {
    fn of(pid: u32) -> Self {
        Self { pid, ticks: sys::start_ticks(pid) }
    }
    fn alive(&self) -> bool {
        self.pid > 1 && sys::same_process(self.pid, self.ticks)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ExitFile {
    code: Option<i32>,
    signal: Option<i32>,
    ended: String,
    error: Option<String>,
}

fn stamp(t: DateTime<Utc>) -> String {
    t.format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

/// `<runs>/_mcp`, or why there is none.
pub fn root(ctx: &Context) -> Result<PathBuf> {
    ctx.tasks_root.clone().map_err(|e| anyhow!("background tasks need a runs directory: {e}"))
}

/// Written whole or not at all: a reader never sees half a file.
fn write_json<T: Serialize>(path: &Path, v: &T) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(v)?).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>> {
    match fs::read(path) {
        Ok(b) => Ok(Some(serde_json::from_slice(&b).with_context(|| format!("reading {}", path.display()))?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// The task directory `<root>/<UTC stamp>-<kind>-<target>[-n]/` with its `task.json`.
pub fn create(root: &Path, kind: &str, target: &str, argv: &[String], now: DateTime<Utc>) -> Result<(String, PathBuf)> {
    fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
    let base = format!("{}-{kind}-{target}", now.format("%Y%m%dT%H%M%SZ"));
    for n in 1..1000 {
        let id = if n == 1 { base.clone() } else { format!("{base}-{n}") };
        if !is_id(&id, TASK_ID_MAX) {
            bail!("task id {id:?} is not a plain id");
        }
        let dir = root.join(&id);
        match fs::create_dir(&dir) {
            Ok(()) => {
                let task = TaskFile { id: id.clone(), kind: kind.into(), argv: argv.to_vec(), started: stamp(now) };
                write_json(&dir.join(TASK), &task)?;
                return Ok((id, dir));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e).with_context(|| format!("creating {}", dir.display())),
        }
    }
    bail!("no free task id for {base}")
}

/// Starts `bench <argv>` as a background task and returns its status (normally `starting` or `running`).
pub fn start(ctx: &Context, kind: &str, target: &str, argv: &[String]) -> Result<Value> {
    let root = root(ctx)?;
    let (id, dir) = create(&root, kind, target, argv, Utc::now())?;
    let log = File::create(dir.join(WRAPPER_LOG)).with_context(|| format!("creating {}", dir.display()))?;
    let mut cmd = Command::new(&ctx.exe);
    cmd.arg("--repo")
        .arg(&ctx.repo)
        .arg(WRAPPER_CMD)
        .arg(&dir)
        .current_dir(&ctx.repo)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log);
    unsafe {
        cmd.pre_exec(|| {
            // Own session: no controlling terminal, and the server exiting does not end the task.
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    match cmd.spawn() {
        Ok(mut child) => {
            write_json(&dir.join(WRAPPER), &Proc::of(child.id()))?;
            // Reap the wrapper when it ends, so it never lingers as a zombie of this server.
            std::thread::spawn(move || {
                let _ = child.wait();
            });
        }
        Err(e) => {
            let why = format!("could not start the task wrapper: {e}");
            write_json(
                &dir.join(EXIT),
                &ExitFile { code: None, signal: None, ended: stamp(Utc::now()), error: Some(why) },
            )?;
        }
    }
    status(&root, &id)
}

/// `synaptext _mcp_task <dir>`: runs one task's command and records how it ended. Only directories directly under
/// `<runs>/_mcp` are accepted.
pub fn cmd_wrapper(paths: &Paths, dir: &Path) -> Result<()> {
    let root = paths.runs()?.join(DIR_NAME);
    let dir = dir.canonicalize().with_context(|| format!("resolving {}", dir.display()))?;
    let root = root.canonicalize().with_context(|| format!("resolving {}", root.display()))?;
    if dir.parent() != Some(root.as_path()) {
        bail!("{} is not a task directory of {}", dir.display(), root.display());
    }
    let exe = std::env::current_exe().context("locating the bench executable")?;
    run_wrapped(&dir, &exe, &paths.repo)
}

/// The wrapper's work: `<exe> --repo <repo> <argv>` in its own process group, then `exit.json`.
pub fn run_wrapped(dir: &Path, exe: &Path, repo: &Path) -> Result<()> {
    let task: TaskFile = read_json(&dir.join(TASK))?.with_context(|| format!("{} has no {TASK}", dir.display()))?;
    let out = File::create(dir.join(STDOUT)).with_context(|| format!("creating {}", dir.display()))?;
    let err = File::create(dir.join(STDERR)).with_context(|| format!("creating {}", dir.display()))?;
    let mut cmd = Command::new(exe);
    cmd.arg("--repo").arg(repo).args(&task.argv).current_dir(repo).stdin(Stdio::null()).stdout(out).stderr(err);
    unsafe {
        cmd.pre_exec(|| {
            // Own process group: cancel signals the command and everything it started, not the wrapper.
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let exit = match cmd.spawn() {
        Ok(mut child) => {
            write_json(&dir.join(CHILD), &Proc::of(child.id()))?;
            match child.wait() {
                Ok(st) => ExitFile { code: st.code(), signal: st.signal(), ended: stamp(Utc::now()), error: None },
                Err(e) => ExitFile {
                    code: None,
                    signal: None,
                    ended: stamp(Utc::now()),
                    error: Some(format!("waiting for the command: {e}")),
                },
            }
        }
        Err(e) => ExitFile {
            code: None,
            signal: None,
            ended: stamp(Utc::now()),
            error: Some(format!("could not start {}: {e}", exe.display())),
        },
    };
    write_json(&dir.join(EXIT), &exit)
}

/// The last `max` bytes of a file, as text ("" when it does not exist).
fn read_tail(path: &Path, max: u64) -> String {
    let Ok(mut f) = File::open(path) else { return String::new() };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    if len > max && f.seek(SeekFrom::Start(len - max)).is_err() {
        return String::new();
    }
    let mut b = Vec::new();
    let _ = f.take(max).read_to_end(&mut b);
    let s = String::from_utf8_lossy(&b);
    tail(&s, max as usize).to_string()
}

/// The JSON document a command printed on stdout (with `--json`), when it is complete.
fn read_result(path: &Path) -> Option<Value> {
    let len = fs::metadata(path).ok()?.len();
    if len == 0 || len > RESULT_MAX {
        return None;
    }
    let s = fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(s.trim()).ok().filter(Value::is_object)
}

fn task_dir(root: &Path, id: &str) -> Result<PathBuf> {
    if !is_id(id, TASK_ID_MAX) {
        bail!("invalid task id {id:?}");
    }
    Ok(root.join(id))
}

struct Snapshot {
    task: TaskFile,
    state: &'static str,
    exit: Option<ExitFile>,
    wrapper: Option<Proc>,
    child: Option<Proc>,
}

fn snapshot(dir: &Path, id: &str) -> Result<Snapshot> {
    let task: TaskFile = read_json(&dir.join(TASK))?.with_context(|| format!("no task {id:?}"))?;
    let exit: Option<ExitFile> = read_json(&dir.join(EXIT))?;
    let wrapper: Option<Proc> = read_json(&dir.join(WRAPPER))?;
    let child: Option<Proc> = read_json(&dir.join(CHILD))?;
    let state = match (&exit, &wrapper) {
        (Some(x), _) if x.code == Some(0) || read_result(&dir.join(STDOUT)).is_some_and(|d| d["ok"] == true) => {
            "finished"
        }
        (Some(_), _) => "failed",
        (None, Some(w)) if w.alive() => {
            if child.is_some() {
                "running"
            } else {
                "starting"
            }
        }
        (None, Some(_)) => "lost",
        (None, None) => {
            let age = fs::metadata(dir.join(TASK))
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| SystemTime::now().duration_since(t).ok())
                .unwrap_or_default();
            if age < START_GRACE {
                "starting"
            } else {
                "lost"
            }
        }
    };
    Ok(Snapshot { task, state, exit, wrapper, child })
}

/// `synaptext_task_status`.
pub fn status(root: &Path, id: &str) -> Result<Value> {
    let dir = task_dir(root, id)?;
    let s = snapshot(&dir, id)?;
    let result = read_result(&dir.join(STDOUT));
    let mut v = json!({
        "task_id": s.task.id,
        "kind": s.task.kind,
        "argv": s.task.argv,
        "state": s.state,
        "started": s.task.started,
        "ended": s.exit.as_ref().map(|x| x.ended.clone()),
        "exit_code": s.exit.as_ref().and_then(|x| x.code),
        "signal": s.exit.as_ref().and_then(|x| x.signal),
        "error": s.exit.as_ref().and_then(|x| x.error.clone()),
        "pid": s.child.as_ref().map(|c| c.pid),
        "result": result,
        "stderr_tail": read_tail(&dir.join(STDERR), TAIL as u64),
        "dir": dir,
    });
    if v["result"].is_null() {
        v["stdout_tail"] = json!(read_tail(&dir.join(STDOUT), TAIL as u64));
    }
    if s.state == "lost" {
        v["wrapper_log"] = json!(read_tail(&dir.join(WRAPPER_LOG), TAIL as u64));
    }
    Ok(v)
}

/// `synaptext_task_list`: newest first (ids start with their UTC start time).
pub fn list(root: &Path) -> Result<Value> {
    let mut ids = Vec::new();
    if root.is_dir() {
        for e in fs::read_dir(root).with_context(|| format!("reading {}", root.display()))? {
            let e = e?;
            let name = e.file_name().to_string_lossy().into_owned();
            if e.path().join(TASK).is_file() && is_id(&name, TASK_ID_MAX) {
                ids.push(name);
            }
        }
    }
    ids.sort_unstable_by(|a, b| b.cmp(a));
    let tasks: Vec<Value> = ids
        .iter()
        .filter_map(|id| {
            let s = snapshot(&root.join(id), id).ok()?;
            Some(json!({
                "task_id": id,
                "kind": s.task.kind,
                "argv": s.task.argv,
                "state": s.state,
                "started": s.task.started,
                "exit_code": s.exit.as_ref().and_then(|x| x.code),
            }))
        })
        .collect();
    Ok(json!({"tasks_dir": root, "tasks": tasks}))
}

/// `synaptext_task_cancel`: SIGTERM to the command's process group, SIGKILL after `grace`; then its status.
pub fn cancel(root: &Path, id: &str, grace: Duration) -> Result<Value> {
    let dir = task_dir(root, id)?;
    let s = snapshot(&dir, id)?;
    if !matches!(s.state, "starting" | "running") {
        let mut v = status(root, id)?;
        v["cancel"] = json!(format!("nothing to cancel: the task is {}", s.state));
        return Ok(v);
    }
    // A task that is starting gets a moment to start its command, so the signal reaches the command's group.
    let mut child = s.child;
    let t0 = Instant::now();
    while child.is_none() && t0.elapsed() < KILL_WAIT && s.wrapper.as_ref().is_some_and(Proc::alive) {
        std::thread::sleep(Duration::from_millis(100));
        child = read_json(&dir.join(CHILD))?;
    }
    // The command's group; failing that, the wrapper's own session, which then holds only the wrapper.
    let group = match (&child, &s.wrapper) {
        (Some(c), _) if c.alive() => c.pid,
        (None, Some(w)) if w.alive() => w.pid,
        _ => return status(root, id),
    };
    if group <= 1 {
        bail!("task {id}: refusing to signal process group {group}");
    }
    let exited = || dir.join(EXIT).exists();
    // Where /proc exists: the group has no member left (never signal a group id that may have been reused).
    let gone = || sys::group_members(group).is_some_and(|m| m.is_empty());
    let mut sent = vec!["SIGTERM"];
    sys::kill_group(group, libc::SIGTERM)?;
    let t0 = Instant::now();
    while !exited() && !gone() && t0.elapsed() < grace {
        std::thread::sleep(Duration::from_millis(100));
    }
    if !exited() && !gone() {
        sent.push("SIGKILL");
        sys::kill_group(group, libc::SIGKILL)?;
    }
    let t1 = Instant::now();
    while !exited() && t1.elapsed() < KILL_WAIT {
        std::thread::sleep(Duration::from_millis(100));
    }
    let mut v = status(root, id)?;
    v["cancel"] = json!({"process_group": group, "signals": sent});
    Ok(v)
}
