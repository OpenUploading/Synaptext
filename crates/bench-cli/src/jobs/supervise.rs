//! The supervisor: starts the Python step in its own process group at the configured niceness and thread
//! limits, records pid/start time, waits, and records the outcome. `synaptext run` starts it detached
//! (`setsid`, so closing the ssh session does not reach it); `synaptext run --foreground` runs it inline.

use super::registry::{self, now_stamp, Job, Registry, State};
use super::Sizing;
use crate::config::{Config, Experiment};
use crate::gpu;
use crate::paths::Paths;
use crate::sys;
use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

pub const THREAD_VARS: [&str; 4] =
    ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"];
const POLL: Duration = Duration::from_millis(200);
/// After the main process exits, processes left in its group get this long to finish on their own before
/// SIGTERM. A stop request cuts it short.
#[cfg(not(test))]
pub const ORPHAN_GRACE: Duration = Duration::from_secs(30);
#[cfg(test)]
pub const ORPHAN_GRACE: Duration = Duration::from_secs(3);
/// Between SIGTERM and SIGKILL to processes left in the group (SIGKILL repeats at this interval).
#[cfg(not(test))]
const KILL_GRACE: Duration = Duration::from_secs(30);
#[cfg(test)]
const KILL_GRACE: Duration = Duration::from_secs(1);

/// argv and environment overrides for one launch of `exp`:
/// `<SYNAPTEXT_ROOT>/envs/<env>/bin/python -m <module> <args> <extra>`, run from the repository root. `args` are the
/// experiment's, as `size_launch` resized them. The overrides include the workspace (`Paths::child_env`).
pub fn launch_spec(
    paths: &Paths,
    exp: &Experiment,
    sizing: &Sizing,
    gpus: &[u32],
    extra: &[String],
    job_id: &str,
) -> Result<(Vec<String>, BTreeMap<String, String>)> {
    let py = paths.python(&exp.env)?;
    let mut argv = vec![py.to_string_lossy().into_owned(), "-m".into(), exp.module.clone()];
    argv.extend(sizing.args.iter().cloned());
    argv.extend(extra.iter().cloned());

    let threads = sizing.threads.to_string();
    let granted = gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
    let mut env = BTreeMap::new();
    for k in THREAD_VARS {
        env.insert(k.to_string(), threads.clone());
    }
    // Empty for CPU jobs, so they can never touch a card. PCI bus order makes CUDA's indices match
    // nvidia-smi's (the indices the GPU gate checked).
    env.insert("CUDA_VISIBLE_DEVICES".into(), granted.clone());
    env.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
    // The job's own variables, each also under its older name (BENCH_*), which the run modules of an older branch
    // read, until those names are removed (env.rs).
    env.extend(crate::env::all("SYNAPTEXT_GPU_GRANTED", granted));
    if let (false, Some(m)) = (gpus.is_empty(), exp.gpu_mem_mib) {
        env.extend(crate::env::all("SYNAPTEXT_GPU_MEM_MIB", m.to_string()));
    }
    env.extend(crate::env::all("SYNAPTEXT_JOB_ID", job_id));
    env.insert("PYTHONUNBUFFERED".into(), "1".into());
    // The resolved workspace, also when it is the default (~/.synaptext) and nothing is exported: run modules
    // read os.environ["SYNAPTEXT_ROOT"] (and SYNAPTEXT_DATA, SYNAPTEXT_RUNS) directly, or the older name of them.
    env.extend(paths.child_env()?);
    Ok((argv, env))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Started by `synaptext run` with setsid: SIGHUP is ignored; SIGTERM/SIGINT stop the job.
    Detached,
    /// `synaptext run --foreground`: SIGHUP, SIGTERM and SIGINT (Ctrl-C) stop the job.
    Foreground,
    /// Unit tests: no signal handlers are installed.
    #[cfg(test)]
    Inline,
}

static STOP_SIGNALS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn on_stop_signal(_sig: libc::c_int) {
    STOP_SIGNALS.fetch_add(1, Ordering::SeqCst);
}

fn install_signals(mode: Mode) {
    let handler = on_stop_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
    unsafe {
        libc::signal(libc::SIGHUP, if mode == Mode::Detached { libc::SIG_IGN } else { handler });
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }
}

/// One line with a UTC stamp appended to the job log (best effort: the log is for humans).
pub fn log_line(log: &Path, msg: &str) {
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log) {
        let _ = writeln!(f, "[bench {}] {msg}", now_stamp());
    }
}

pub fn gpu_list(gpus: &[u32]) -> String {
    gpus.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

/// Appends a "took GPU" line per card to the reservations file. On failure the cards already noted are
/// released again, and the error is returned (the job must not start).
pub fn note_take(cfg: &Config, job: &Job) -> Result<()> {
    let g = &cfg.bench.gpu;
    for (n, i) in job.gpus.iter().enumerate() {
        // A job registered before a rename has only an older name.
        let mem = crate::env::names("SYNAPTEXT_GPU_MEM_MIB").into_iter().find_map(|k| job.env.get(&k));
        let peak = mem.map(|m| format!(", expected peak {m} MiB (capped)")).unwrap_or_default();
        let text = format!(
            "took GPU {i} for {}, job {}{peak}, log {}; may share the card with other processes while it is not full \
             (gpu.share); one-shot, no restart",
            job.experiment,
            job.id,
            job.log.display()
        );
        if let Err(e) = gpu::note(g.reservations.as_deref(), &g.note_tag, &text) {
            for j in &job.gpus[..n] {
                let _ = gpu::note(
                    g.reservations.as_deref(),
                    &g.note_tag,
                    &format!("released GPU {j} (job {}): not started", job.id),
                );
            }
            return Err(e);
        }
    }
    Ok(())
}

fn note_release(cfg: &Config, job: &Job, outcome: &str) {
    let g = &cfg.bench.gpu;
    for i in &job.gpus {
        let text = format!("released GPU {i} (job {}, {}): {outcome}", job.id, job.experiment);
        if let Err(e) = gpu::note(g.reservations.as_deref(), &g.note_tag, &text) {
            log_line(&job.log, &format!("ERROR: could not note the release of GPU {i}: {e:#}; add it by hand"));
        }
    }
}

pub fn fmt_secs(s: u64) -> String {
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, (s % 3600) / 60),
    }
}

/// Human summary of a final state, used in the log, the GPU release note and the terminal.
pub fn outcome(job: &Job) -> String {
    let wall = job.wall_secs.map(|s| format!(" after {}", fmt_secs(s))).unwrap_or_default();
    let how = match (job.exit_code, job.signal) {
        (Some(c), _) => format!("exit code {c}"),
        (None, Some(s)) => format!("signal {s}"),
        _ => "no exit status".into(),
    };
    match job.state {
        State::Exited => format!("exited with {how}{wall}"),
        State::Stopped if job.child_pid.is_some() => format!("stopped ({how}){wall}"),
        State::Stopped => "stopped before it started".into(),
        State::FailedToStart => format!("failed to start: {}", job.note.as_deref().unwrap_or("unknown error")),
        s => s.to_string(),
    }
}

/// Records a final state, then releases the job's GPUs. Errors are logged, never returned: this runs on
/// every exit path and must reach the GPU release.
pub fn finalize(reg: &Registry, cfg: &Config, job: &mut Job, state: State, note: Option<String>) {
    job.state = state;
    job.ended = Some(now_stamp());
    if job.note.is_none() {
        job.note = note;
    }
    if job.wall_secs.is_none() {
        if let (Some(a), Some(b)) = (
            job.started.as_deref().and_then(registry::parse_stamp),
            job.ended.as_deref().and_then(registry::parse_stamp),
        ) {
            job.wall_secs = Some((b - a).num_seconds().max(0) as u64);
        }
    }
    if let Err(e) = reg.save(job) {
        log_line(&job.log, &format!("ERROR: could not record the final state: {e:#}"));
    }
    let o = outcome(job);
    log_line(&job.log, &format!("job {} {o}", job.id));
    note_release(cfg, job, &o);
}

fn spawn_child(job: &Job) -> Result<Child> {
    let Some((prog, args)) = job.argv.split_first() else { bail!("empty argv") };
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&job.log)
        .with_context(|| format!("opening {}", job.log.display()))?;
    let mut cmd = Command::new(prog);
    cmd.args(args).current_dir(&job.cwd).envs(&job.env).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
    let nice = job.nice;
    unsafe {
        cmd.pre_exec(move || {
            // Own process group, so `synaptext stop` reaches every worker and nothing else.
            if libc::setpgid(0, 0) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            // An unprivileged process cannot lower its niceness; if it is already nicer, that is fine.
            if libc::setpriority(libc::PRIO_PROCESS, 0, nice) != 0 {
                let e = std::io::Error::last_os_error();
                if !matches!(e.raw_os_error(), Some(libc::EACCES) | Some(libc::EPERM)) {
                    return Err(e);
                }
            }
            Ok(())
        });
    }
    cmd.spawn().with_context(|| format!("spawning {prog}"))
}

/// Runs job `id` to completion and returns its final record. Only a job in state `created` with no live
/// supervisor can be supervised. Errors before the job record is claimed leave it untouched (the caller
/// then records `failed_to_start`); after that every path ends in `finalize`.
pub fn supervise(reg: &Registry, cfg: &Config, id: &str, mode: Mode) -> Result<Job> {
    #[cfg(test)]
    let install = mode != Mode::Inline;
    #[cfg(not(test))]
    let install = true;
    if install {
        install_signals(mode);
    }

    let mut job = reg.load(id)?;
    if job.state != State::Created {
        bail!("job {id} is {}; only a newly registered job can be supervised", job.state);
    }
    let me = std::process::id();
    if let Some(p) = job.supervisor_pid.filter(|&p| p != me) {
        let alive = if registry::supervisor_alive(&job) { "still alive" } else { "now gone" };
        bail!("job {id} was claimed by another supervisor (pid {p}, {alive}); start a new run with `synaptext run`");
    }
    // The gates ran when the job was registered; long afterwards they say nothing about the machine.
    let age = registry::parse_stamp(&job.created).map(|c| (chrono::Utc::now() - c).num_seconds());
    if age.is_none_or(|a| a >= registry::STARTUP_GRACE_SECS) {
        bail!(
            "job {id} was registered at {}, more than {}s ago, so its gates are stale; start a new run with \
             `synaptext run`",
            job.created,
            registry::STARTUP_GRACE_SECS
        );
    }
    job.supervisor_pid = Some(me);
    job.supervisor_start_ticks = sys::start_ticks(me);
    reg.save(&job)?;

    // A stop signal that arrived before the child exists becomes a stop marker: nothing starts.
    if STOP_SIGNALS.load(Ordering::SeqCst) > 0 {
        let _ = std::fs::write(reg.stop_marker(id), format!("{} signal to supervisor {me}\n", now_stamp()));
    }
    if reg.stop_marker(id).exists() {
        finalize(reg, cfg, &mut job, State::Stopped, Some("stop requested before start".into()));
        return Ok(job);
    }

    log_line(&job.log, &format!("job {} starting: {}", job.id, super::shell_join(&job.argv)));
    let t0 = Instant::now();
    let mut child = match spawn_child(&job) {
        Ok(c) => c,
        Err(e) => {
            finalize(reg, cfg, &mut job, State::FailedToStart, Some(format!("{e:#}")));
            return Ok(job);
        }
    };
    let pid = child.id();
    job.child_pid = Some(pid);
    job.child_start_ticks = sys::start_ticks(pid);
    job.started = Some(now_stamp());
    job.state = State::Running;
    if let Err(e) = reg.save(&job) {
        // Keep supervising: the child is running whether or not the record could be written.
        log_line(&job.log, &format!("ERROR: could not record the running state: {e:#}"));
    }
    log_line(&job.log, &format!("pid {pid} (process group {pid}), supervisor {me}"));

    // Poll so a stop signal to the supervisor can be forwarded. Signals go to the child's group only while
    // the child is unreaped, i.e. while its pid (= the group id) is certainly still ours.
    // The first stop signal sends SIGTERM to the group, any further one SIGKILL.
    let mut forwarded = 0;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) => {}
            Err(e) => break Err(e),
        }
        let n = STOP_SIGNALS.load(Ordering::SeqCst);
        if n > forwarded {
            let sig = if forwarded == 0 { libc::SIGTERM } else { libc::SIGKILL };
            if forwarded == 0 {
                let _ = std::fs::write(reg.stop_marker(id), format!("{} signal to supervisor {me}\n", now_stamp()));
            }
            log_line(&job.log, &format!("supervisor got a stop signal; sending signal {sig} to process group {pid}"));
            let _ = sys::kill_group(pid, sig);
            forwarded = n;
        }
        std::thread::sleep(POLL);
    };
    job.wall_secs = Some(t0.elapsed().as_secs());
    match status {
        Ok(st) => {
            job.exit_code = st.code();
            job.signal = st.signal();
        }
        Err(e) => job.note = Some(format!("waiting for the child failed: {e}")),
    }
    if registry::group_alive(pid) {
        // Hold the cores and GPUs (no release note) until the group is empty.
        job.state = State::Finishing;
        if let Err(e) = reg.save(&job) {
            log_line(&job.log, &format!("ERROR: could not record the finishing state: {e:#}"));
        }
        log_line(
            &job.log,
            &format!(
                "main process exited, but processes are left in process group {pid}; the job keeps its cores{} \
                 until they are gone (SIGTERM after {}s, then SIGKILL every {}s)",
                if job.gpus.is_empty() { "" } else { " and GPUs" },
                ORPHAN_GRACE.as_secs(),
                KILL_GRACE.as_secs()
            ),
        );
        let how = drain_group(reg, &job, pid, forwarded);
        log_line(&job.log, &format!("process group {pid} is empty: the processes left in it {how}"));
        if job.note.is_none() {
            job.note = Some(format!("processes left in its process group after the main process exited {how}"));
        }
    }
    let state = if reg.stop_marker(id).exists() { State::Stopped } else { State::Exited };
    finalize(reg, cfg, &mut job, state, None);
    Ok(job)
}

/// Holds a job whose main process exited while processes are left in its group `pgid`: they get ORPHAN_GRACE to
/// finish on their own (a stop request cuts it short), then SIGTERM, then SIGKILL every KILL_GRACE until the
/// group is empty. A further stop signal to the supervisor sends SIGKILL at once. The supervisor watched the
/// group since it started it, and a group id is not reused while any member is left, so the signals reach only
/// the job's processes. Returns how the processes ended.
fn drain_group(reg: &Registry, job: &Job, pgid: u32, mut forwarded: usize) -> &'static str {
    let t0 = Instant::now();
    let (mut termed, mut killed): (Option<Instant>, Option<Instant>) = (None, None);
    loop {
        if !registry::group_alive(pgid) {
            return match (termed, killed) {
                (None, _) => "ended on their own",
                (Some(_), None) => "ended after SIGTERM",
                _ => "ended after SIGKILL",
            };
        }
        let n = STOP_SIGNALS.load(Ordering::SeqCst);
        let escalate = n > forwarded && termed.is_some();
        if n > forwarded {
            let marker = reg.stop_marker(&job.id);
            if !marker.exists() {
                let _ =
                    std::fs::write(&marker, format!("{} signal to supervisor {}\n", now_stamp(), std::process::id()));
            }
            forwarded = n;
        }
        let stop = reg.stop_marker(&job.id).exists();
        if termed.is_none() && (stop || t0.elapsed() >= ORPHAN_GRACE) {
            let why = if stop { "stop requested" } else { "grace period over" };
            log_line(&job.log, &format!("SIGTERM to process group {pgid} ({why})"));
            let _ = sys::kill_group(pgid, libc::SIGTERM);
            termed = Some(Instant::now());
        } else if let Some(t) = termed {
            if escalate || (t.elapsed() >= KILL_GRACE && killed.is_none_or(|k| k.elapsed() >= KILL_GRACE)) {
                log_line(&job.log, &format!("SIGKILL to process group {pgid}"));
                let _ = sys::kill_group(pgid, libc::SIGKILL);
                killed = Some(Instant::now());
            }
        }
        std::thread::sleep(POLL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jobs::tests::TestEnv;

    #[test]
    fn argv_and_env_for_cpu_and_gpu_jobs() {
        let t = TestEnv::new();
        let exp = t.cfg.experiment("T-cpu").unwrap();
        let s = super::super::size_launch(&t.cfg, exp, &[], None).unwrap();
        let (argv, env) = launch_spec(&t.paths, exp, &s, &[], &["--quick".into()], "J1").unwrap();
        let py = t.paths.python("core").unwrap();
        assert_eq!(argv, [py.to_str().unwrap(), "-m", "sleepy", "--seconds", "1", "--quick"]);
        assert_eq!(env["CUDA_VISIBLE_DEVICES"], "", "a CPU job sees no GPU");
        assert_eq!(env["SYNAPTEXT_GPU_GRANTED"], "");
        for k in THREAD_VARS {
            assert_eq!(env[k], "2", "{k} = cpu.threads_per_proc");
        }
        assert_eq!(env["SYNAPTEXT_JOB_ID"], "J1");
        assert_eq!(env["PYTHONUNBUFFERED"], "1");
        // Run modules of older branches read the older names until they are removed (env.rs).
        for name in ["SYNAPTEXT_JOB_ID", "SYNAPTEXT_GPU_GRANTED", "SYNAPTEXT_ROOT"] {
            for old in &crate::env::names(name)[1..] {
                assert_eq!(env.get(name), env.get(old), "{name} / {old}");
            }
        }

        let gexp = t.cfg.experiment("T-gpu2").unwrap();
        let s = super::super::size_launch(&t.cfg, gexp, &[], None).unwrap();
        let (_, env) = launch_spec(&t.paths, gexp, &s, &[4, 5], &[], "J2").unwrap();
        assert_eq!(env["CUDA_VISIBLE_DEVICES"], "4,5");
        assert_eq!(env["SYNAPTEXT_GPU_GRANTED"], "4,5");
        assert_eq!(env["OMP_NUM_THREADS"], "3", "per-experiment threads override the default");
    }

    #[test]
    fn supervisor_records_the_exit_code_and_the_environment() {
        let t = TestEnv::new();
        let job = t.register("T-cpu", &[]);
        let done = supervise(&t.reg, &t.cfg, &job.id, Mode::Inline).unwrap();
        assert_eq!(done.state, State::Exited);
        assert_eq!(done.exit_code, Some(3));
        assert!(done.child_pid.is_some() && done.started.is_some() && done.ended.is_some());
        assert_eq!(t.reg.load(&job.id).unwrap(), done);
        let log = std::fs::read_to_string(&done.log).unwrap();
        assert!(log.contains("threads=2/2/2/2 cuda=[] job="), "{log}");
        assert!(log.contains("exited with exit code 3"), "{log}");
        assert!(supervise(&t.reg, &t.cfg, &job.id, Mode::Inline).is_err(), "a finished job is not supervised again");
    }

    #[test]
    fn stop_marker_before_start_means_nothing_runs() {
        let t = TestEnv::new();
        let job = t.register("T-cpu", &[]);
        std::fs::write(t.reg.stop_marker(&job.id), "test\n").unwrap();
        let done = supervise(&t.reg, &t.cfg, &job.id, Mode::Inline).unwrap();
        assert_eq!((done.state, done.child_pid), (State::Stopped, None));
        assert!(!std::fs::read_to_string(&done.log).unwrap().contains("threads="));
    }

    #[test]
    fn gpus_are_released_even_when_the_spawn_fails() {
        let t = TestEnv::new();
        let mut job = t.register("T-gpu1", &[4]);
        job.argv[0] = t.paths.root().unwrap().join("envs/missing/bin/python").display().to_string();
        t.reg.save(&job).unwrap();
        note_take(&t.cfg, &job).unwrap();
        let done = supervise(&t.reg, &t.cfg, &job.id, Mode::Inline).unwrap();
        assert_eq!(done.state, State::FailedToStart);
        let notes = std::fs::read_to_string(t.cfg.bench.gpu.reservations.as_ref().unwrap()).unwrap();
        let lines: Vec<_> = notes.lines().collect();
        assert_eq!(lines.len(), 2, "{notes}");
        assert!(lines[0].contains("took GPU 4 for T-gpu1") && lines[0].contains("one-shot, no restart"));
        assert!(lines[1].contains("released GPU 4") && lines[1].contains("failed to start"), "{notes}");
    }

    #[test]
    fn a_stale_or_claimed_job_is_not_supervised_by_hand() {
        let t = TestEnv::new();
        let mut old = t.register("T-cpu", &[]);
        old.created = "2026-01-01T00:00:00Z".into();
        t.reg.save(&old).unwrap();
        let e = supervise(&t.reg, &t.cfg, &old.id, Mode::Inline).unwrap_err();
        assert!(format!("{e:#}").contains("synaptext run"), "{e:#}");
        assert_eq!(t.reg.load(&old.id).unwrap().child_pid, None, "nothing started");

        let mut claimed = t.register("T-cpu", &[]);
        claimed.supervisor_pid = Some(registry::dead_pid());
        t.reg.save(&claimed).unwrap();
        let e = supervise(&t.reg, &t.cfg, &claimed.id, Mode::Inline).unwrap_err();
        assert!(format!("{e:#}").contains("another supervisor"), "{e:#}");
        assert_eq!(t.reg.load(&claimed.id).unwrap().child_pid, None, "nothing started");
    }

    #[test]
    fn durations_are_compact() {
        assert_eq!(fmt_secs(42), "42s");
        assert_eq!(fmt_secs(185), "3m05s");
        assert_eq!(fmt_secs(3720), "1h02m");
    }
}
