//! `synaptext run / status / stop / _supervise`: resource gates, supervised launch, job registry.
//!
//! Owner: teammate R2. Contract with the rest of the crate:
//!   * `running_cores` is used by `synaptext list`.
//!   * Jobs live in `Paths::jobs_dir()` ($SYNAPTEXT_RUNS/_jobs/<job_id>/{job.json,log}).
//!   * Only jobs in this registry can be stopped; nothing else is ever signalled.
//!   * GPU rules come from `crate::gpu` (port of synaptext/gpu.py); notes go to cfg.bench.gpu.reservations.
//!
//! Layout: `gate` (resource gates), `registry` (job.json, liveness), `supervise` (launch and supervision).
//! A job counts against the CPU budget from registration until its supervisor records the outcome, so two
//! `synaptext run`s, which evaluate the gates under one lock, can never both take the last cores.

pub(crate) mod gate;
pub(crate) mod registry;
mod status_json;
mod supervise;

pub use status_json::json as status_json;

use crate::config::{card_flag, gpu_flag, worker_flag, worker_values, Config, Experiment};
use crate::output::Doc;
use crate::paths::Paths;
use crate::sys;
use anyhow::{bail, Context, Result};
use chrono::Utc;
use registry::{Job, Live, Registry, State};
use serde_json::json;
use std::fs::OpenOptions;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use supervise::{finalize, fmt_secs, gpu_list, outcome, Mode};

pub struct RunArgs {
    pub experiment: String,
    pub gpus: Vec<u32>,
    pub dry_run: bool,
    pub foreground: bool,
    /// `--procs N`: resize the run (replaces the `--jobs` value in the experiment's args).
    pub procs: Option<u32>,
    pub extra: Vec<String>,
}

/// How big one launch is: what it runs with and what it counts against the CPU budget.
#[derive(Debug, Clone, PartialEq)]
pub struct Sizing {
    pub procs: u32,
    /// Thread cap per BLAS/OpenMP pool (the *_NUM_THREADS variables).
    pub threads: u32,
    pub cores_per_proc: u32,
    /// procs x cores_per_proc: what the CPU gate and the registry count.
    pub cores: u32,
    /// The experiment's args, with the worker count replaced when `--procs` resized the run, then its `gpu_args`.
    pub args: Vec<String>,
}

/// Checks the experiment and the command line before any gate, and sizes the launch. Refuses an experiment that
/// fails its own checks (`Config::launch_errors`), extra arguments that would change the worker count behind the
/// CPU gate, GPU flags for a CPU-only experiment, and a card named in the extra arguments of a GPU experiment.
pub fn size_launch(cfg: &Config, exp: &Experiment, extra: &[String], procs: Option<u32>) -> Result<Sizing> {
    let errs = cfg.launch_errors(exp);
    if !errs.is_empty() {
        bail!(
            "{} fails validation; fix pipeline/experiments.toml (`synaptext check` lists every problem):\n  {}",
            exp.id,
            errs.join("\n  ")
        );
    }
    for a in extra {
        if worker_flag(a).is_some() {
            bail!(
                "extra argument {a:?} would set the worker count behind the CPU gate; change `procs` (and the --jobs \
                 in `args`) in pipeline/experiments.toml, or resize this run with `synaptext run --procs N`"
            );
        }
        if exp.gpus == 0 && gpu_flag(a) {
            bail!(
                "extra argument {a:?} selects a GPU, but {} is CPU-only (gpus = 0); set `gpus` in \
                 pipeline/experiments.toml and name the card with `synaptext run --gpu N`",
                exp.id
            );
        }
        if exp.gpus > 0 && card_flag(a) {
            bail!(
                "extra argument {a:?} names a card, but bench picks the card for {}: pass it as `synaptext run --gpu N` \
                 (the job gets it in SYNAPTEXT_GPU_GRANTED)",
                exp.id
            );
        }
    }
    let cpu = &cfg.bench.cpu;
    let mut args = exp.args.clone();
    let n = match procs {
        None => exp.procs,
        Some(0) => bail!("--procs must be positive"),
        Some(n) => {
            let found = worker_values(&args);
            if found.is_empty() {
                bail!("{} passes no --jobs in its args, so --procs cannot resize it", exp.id);
            }
            for (i, _) in found {
                let flag = args[i].clone();
                if let Some((name, _)) = flag.split_once('=') {
                    args[i] = format!("{name}={n}");
                } else if flag.starts_with("-j") && flag.len() > 2 {
                    args[i] = format!("-j{n}");
                } else {
                    args[i + 1] = n.to_string();
                }
            }
            n
        }
    };
    args.extend(exp.gpu_args.iter().cloned());
    let cores = exp.cores_for(n, cpu).context("procs x cores_per_proc overflows")?;
    Ok(Sizing {
        procs: n,
        threads: exp.threads_or(cpu.threads_per_proc),
        cores_per_proc: exp.cores_per_proc_or(cpu.cores_per_proc),
        cores,
        args,
    })
}

const POLL: Duration = Duration::from_millis(200);
/// How long `synaptext run` waits for the supervisor to report `running` (or a failure).
const START_WAIT: Duration = Duration::from_secs(10);

fn registry(paths: &Paths) -> Result<Registry> {
    Ok(Registry::new(paths.jobs_dir()?))
}

pub fn cmd_run(paths: &Paths, cfg: &Config, args: &RunArgs) -> Result<()> {
    let exp = cfg.experiment(&args.experiment)?;
    println!("synaptext run {}: {}{}", exp.id, exp.title, if args.dry_run { " (dry run)" } else { "" });
    if args.dry_run {
        return dry_run(paths, cfg, exp, args);
    }
    let sizing = size_launch(cfg, exp, &args.extra, args.procs)?;
    let reg = registry(paths)?;
    // Gates and registration happen under one lock: the registered job holds its cores from here on.
    let lock = reg.lock()?;
    let usage = reg.list().map(|jobs| registry::usage(&jobs, Utc::now())).map_err(|e| format!("{e:#}"));
    let gates = gate::evaluate(paths, cfg, exp, &sizing, &args.gpus, &usage);
    gate::print(&gates);
    let failed = gate::failures(&gates);
    if failed > 0 {
        bail!("refused: {failed} gate(s) failed; nothing started");
    }
    let id = reg.new_job_id(&exp.id)?;
    let mut job = build_job(paths, cfg, &reg, exp, &sizing, &args.gpus, &args.extra, &id)?;
    reg.create(&job)?;
    if let Err(e) = supervise::note_take(cfg, &job) {
        job.state = State::FailedToStart;
        job.ended = Some(registry::now_stamp());
        job.note = Some(format!("could not note the GPU in the reservations file: {e:#}"));
        reg.save(&job)?;
        bail!("job {id} not started: {}", job.note.unwrap());
    }

    if args.foreground {
        drop(lock);
        return run_foreground(&reg, cfg, &job);
    }
    let spawned = spawn_supervisor(paths, &job);
    if let Err(e) = &spawned {
        finalize(&reg, cfg, &mut job, State::FailedToStart, Some(format!("could not start the supervisor: {e:#}")));
    }
    drop(lock);
    wait_for_start(&reg, cfg, &id, &mut spawned?)
}

/// One job of an experiment built in memory (a stage of `synaptext train` / `synaptext test`, crates/bench-cli/src/dev): the same
/// sizing, gates under the registry lock, registration, GPU note and supervision as `synaptext run <id> --foreground`, in
/// the calling thread. Gate lines and the job's start go to `say` (stderr under `--json`). Returns the job id once
/// the job exited 0; any other outcome is an error naming its log. Threads may call this at once, one per card:
/// each takes the lock for its own gates, and a stop signal (Ctrl-C) reaches every running job.
pub fn launch_and_wait(
    paths: &Paths,
    cfg: &Config,
    exp: &Experiment,
    gpus: &[u32],
    say: &(dyn Fn(&str) + Sync),
) -> Result<String> {
    let sizing = size_launch(cfg, exp, &[], None)?;
    let reg = registry(paths)?;
    let lock = reg.lock()?;
    let usage = reg.list().map(|jobs| registry::usage(&jobs, Utc::now())).map_err(|e| format!("{e:#}"));
    let gates = gate::evaluate(paths, cfg, exp, &sizing, gpus, &usage);
    for l in gate::lines(&gates) {
        say(&format!("{}{l}", exp.id));
    }
    let failed = gate::failures(&gates);
    if failed > 0 {
        bail!("{}: refused: {failed} gate(s) failed; nothing started", exp.id);
    }
    let id = reg.new_job_id(&exp.id)?;
    let mut job = build_job(paths, cfg, &reg, exp, &sizing, gpus, &[], &id)?;
    reg.create(&job)?;
    if let Err(e) = supervise::note_take(cfg, &job) {
        job.state = State::FailedToStart;
        job.ended = Some(registry::now_stamp());
        job.note = Some(format!("could not note the GPU in the reservations file: {e:#}"));
        reg.save(&job)?;
        bail!("job {id} not started: {}", job.note.unwrap());
    }
    drop(lock);
    say(&format!("{}: job {id} started; log {}", exp.id, job.log.display()));
    let done = match supervise::supervise(&reg, cfg, &id, Mode::Foreground) {
        Ok(d) => d,
        Err(e) => {
            if let Ok(mut j) = reg.load(&id) {
                if j.state == State::Created {
                    finalize(&reg, cfg, &mut j, State::FailedToStart, Some(format!("{e:#}")));
                }
            }
            return Err(e);
        }
    };
    let o = outcome(&done);
    if done.state == State::Exited && done.exit_code == Some(0) {
        say(&format!("{}: job {id} {o}", exp.id));
        Ok(id)
    } else {
        bail!("{}: job {id} {o}; log {}", exp.id, done.log.display())
    }
}

fn dry_run(paths: &Paths, cfg: &Config, exp: &Experiment, args: &RunArgs) -> Result<()> {
    // Read-only: no lock (taking it would create the registry), no job directory, no notes.
    let sizing = size_launch(cfg, exp, &args.extra, args.procs)?;
    let jobs_dir = paths.jobs_dir();
    let usage = match &jobs_dir {
        Ok(d) => Registry::new(d.clone()).list().map(|j| registry::usage(&j, Utc::now())).map_err(|e| format!("{e:#}")),
        Err(e) => Err(format!("{e:#}")),
    };
    let gates = gate::evaluate(paths, cfg, exp, &sizing, &args.gpus, &usage);
    gate::print(&gates);
    let id = registry::make_job_id(Utc::now(), &exp.id);
    match supervise::launch_spec(paths, exp, &sizing, &args.gpus, &args.extra, &id) {
        Ok((argv, env)) => {
            println!("argv  {}", shell_join(&argv));
            println!("cwd   {}", repo_dir(paths).display());
            println!("env   (set on top of the current environment)");
            for (k, v) in &env {
                println!("      {k}={}", shell_quote(v));
            }
        }
        Err(e) => println!("argv  cannot be built: {e:#}"),
    }
    println!("nice  {}", cfg.bench.cpu.nice);
    if let Ok(d) = &jobs_dir {
        println!("job   would be {id}, log {}", d.join(&id).join(registry::LOG_FILE).display());
    }
    let failed = gate::failures(&gates);
    if failed > 0 {
        bail!("dry run: {failed} gate(s) failed, so `synaptext run` would refuse; nothing started, nothing written");
    }
    println!("dry run: all gates pass; nothing started, nothing written");
    Ok(())
}

fn repo_dir(paths: &Paths) -> std::path::PathBuf {
    paths.repo.canonicalize().unwrap_or_else(|_| paths.repo.clone())
}

#[allow(clippy::too_many_arguments)]
fn build_job(
    paths: &Paths,
    cfg: &Config,
    reg: &Registry,
    exp: &Experiment,
    sizing: &Sizing,
    gpus: &[u32],
    extra: &[String],
    id: &str,
) -> Result<Job> {
    let (argv, env) = supervise::launch_spec(paths, exp, sizing, gpus, extra, id)?;
    Ok(Job {
        id: id.into(),
        experiment: exp.id.clone(),
        title: exp.title.clone(),
        issue: exp.issue,
        family: exp.family.clone(),
        argv,
        cwd: repo_dir(paths),
        env,
        procs: sizing.procs,
        threads: sizing.threads,
        cores_per_proc: sizing.cores_per_proc,
        cores: sizing.cores,
        gpus: gpus.to_vec(),
        nice: cfg.bench.cpu.nice,
        log: reg.log_path(id),
        commit: repo_commit(&paths.repo),
        state: State::Created,
        created: registry::now_stamp(),
        supervisor_pid: None,
        supervisor_start_ticks: None,
        child_pid: None,
        child_start_ticks: None,
        started: None,
        ended: None,
        wall_secs: None,
        exit_code: None,
        signal: None,
        note: None,
    })
}

/// `COMMIT` (written next to a tree without .git, such as an Azure ML job's `git archive`), else `git rev-parse --short HEAD` with
/// `-dirty` when tracked files differ from HEAD.
fn repo_commit(repo: &Path) -> String {
    if let Ok(s) = std::fs::read_to_string(repo.join("COMMIT")) {
        if !s.trim().is_empty() {
            return s.trim().to_string();
        }
    }
    let git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(repo)
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    match git(&["rev-parse", "--short", "HEAD"]) {
        Some(head) if !head.is_empty() => {
            let dirty = git(&["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            if dirty {
                format!("{head}-dirty")
            } else {
                head
            }
        }
        _ => "unknown".into(),
    }
}

/// `synaptext --repo <repo> _supervise <id>` in a new session, output appended to the job log.
fn spawn_supervisor(paths: &Paths, job: &Job) -> Result<Child> {
    let exe = std::env::current_exe().context("locating the bench executable")?;
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&job.log)
        .with_context(|| format!("opening {}", job.log.display()))?;
    let mut cmd = Command::new(exe);
    cmd.arg("--repo")
        .arg(repo_dir(paths))
        .arg("_supervise")
        .arg(&job.id)
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    unsafe {
        cmd.pre_exec(|| {
            // New session: no controlling terminal, so the ssh session's SIGHUP never reaches the job.
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    cmd.spawn().context("spawning the supervisor")
}

fn wait_for_start(reg: &Registry, cfg: &Config, id: &str, sup: &mut Child) -> Result<()> {
    let t0 = Instant::now();
    loop {
        let job = reg.load(id)?;
        if job.state != State::Created {
            return report_start(&job);
        }
        if let Ok(Some(st)) = sup.try_wait() {
            // It may have recorded a final state just before exiting.
            let mut job = reg.load(id)?;
            if job.state != State::Created {
                return report_start(&job);
            }
            let why = format!("the supervisor exited ({st}) before starting the job; see {}", job.log.display());
            finalize(reg, cfg, &mut job, State::FailedToStart, Some(why.clone()));
            bail!("job {id}: {why}");
        }
        if t0.elapsed() >= START_WAIT {
            println!("job {id} registered, but its supervisor has not reported within {}s", START_WAIT.as_secs());
            println!("  log  {}", job.log.display());
            println!("  check `synaptext status`");
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

fn report_start(job: &Job) -> Result<()> {
    match job.state {
        State::Running | State::Finishing => {
            println!("started job {}", job.id);
            println!(
                "  pid   {} (own process group; supervisor {})",
                job.child_pid.map_or("?".into(), |p| p.to_string()),
                job.supervisor_pid.map_or("?".into(), |p| p.to_string())
            );
            println!("  log   {}", job.log.display());
            println!("  stop  synaptext stop {}", job.id);
            Ok(())
        }
        State::FailedToStart => bail!("job {} {}; log {}", job.id, outcome(job), job.log.display()),
        State::Exited if job.exit_code == Some(0) => {
            println!("job {} already {}; log {}", job.id, outcome(job), job.log.display());
            Ok(())
        }
        _ => bail!("job {} {}; log {}", job.id, outcome(job), job.log.display()),
    }
}

fn run_foreground(reg: &Registry, cfg: &Config, job: &Job) -> Result<()> {
    println!("job {} in the foreground (Ctrl-C stops it); log {}", job.id, job.log.display());
    match supervise::supervise(reg, cfg, &job.id, Mode::Foreground) {
        Ok(done) => {
            let o = outcome(&done);
            if done.state == State::Exited && done.exit_code == Some(0) {
                println!("job {} {o}", done.id);
                Ok(())
            } else {
                bail!("job {} {o}; log {}", done.id, done.log.display())
            }
        }
        Err(e) => {
            if let Ok(mut j) = reg.load(&job.id) {
                if j.state == State::Created {
                    finalize(reg, cfg, &mut j, State::FailedToStart, Some(format!("{e:#}")));
                }
            }
            Err(e)
        }
    }
}

pub fn cmd_status(paths: &Paths, cfg: &Config, all: bool) -> Result<()> {
    let reg = registry(paths)?;
    let jobs = reg.list()?;
    let now = Utc::now();
    let mut rows =
        vec![["ID", "EXPERIMENT", "STATE", "CORES", "GPUS", "STARTED", "WALL", "EXIT", "LOG"].map(String::from)];
    let mut hidden = 0usize;
    let mut lost_gpus = Vec::new();
    let mut orphaned = Vec::new();
    for j in &jobs {
        let live = registry::liveness(j, now);
        if live == Live::Lost && !j.gpus.is_empty() {
            lost_gpus.push(j);
        }
        if live == Live::Orphaned {
            orphaned.push(j);
        }
        // Finished jobs only with --all; lost ones always, since they need a look.
        if !all && live == Live::Done {
            hidden += 1;
            continue;
        }
        let started = j.started.as_deref().and_then(registry::parse_stamp);
        let wall = match (j.wall_secs, started) {
            (Some(s), _) => fmt_secs(s),
            (None, Some(t)) if matches!(live, Live::Running | Live::Finishing) => {
                fmt_secs((now - t).num_seconds().max(0) as u64)
            }
            _ => "-".into(),
        };
        let exit = match (j.exit_code, j.signal) {
            (Some(c), _) => c.to_string(),
            (None, Some(s)) => format!("sig{s}"),
            _ => "-".into(),
        };
        let gpus = if j.gpus.is_empty() { "-".into() } else { gpu_list(&j.gpus) };
        rows.push([
            j.id.clone(),
            j.experiment.clone(),
            live.label(j).into(),
            j.cores.to_string(),
            gpus,
            j.started.clone().unwrap_or_else(|| "-".into()),
            wall,
            exit,
            j.log.display().to_string(),
        ]);
    }
    if rows.len() == 1 {
        println!("no {}bench jobs in {}", if all { "" } else { "active " }, reg.dir.display());
    } else {
        print_table(&rows);
    }
    if hidden > 0 {
        println!("({hidden} finished job(s) hidden; --all shows them)");
    }
    for j in orphaned {
        println!(
            "warning: job {}: its main process and supervisor are gone, but processes are left in its process group \
             {}; they still count against the budget{}; `synaptext stop {}` ends them",
            j.id,
            j.child_pid.map_or("?".into(), |p| p.to_string()),
            if j.gpus.is_empty() { String::new() } else { format!(" and hold GPU {}", gpu_list(&j.gpus)) },
            j.id
        );
    }
    for j in lost_gpus {
        println!(
            "warning: lost job {} held GPU {}; its release was never noted in {}; check nvidia-smi and note it by hand",
            j.id,
            gpu_list(&j.gpus),
            cfg.bench.gpu.reservations_label()
        );
    }
    println!(
        "bench cores in use: {} of {} (cpu.budget_cores); load average {} (whole machine)",
        running_cores(paths, cfg)?,
        cfg.bench.cpu.budget_cores,
        sys::loadavg().unwrap_or_else(|| "n/a".into())
    );
    println!("note: only jobs started by `synaptext run` are counted; processes started outside bench are not.");
    Ok(())
}

fn print_table(rows: &[[String; 9]]) {
    let mut w = [0usize; 9];
    for r in rows {
        for (i, c) in r.iter().enumerate() {
            w[i] = w[i].max(c.chars().count());
        }
    }
    for r in rows {
        let line: Vec<String> = r
            .iter()
            .enumerate()
            .map(|(i, c)| if i + 1 == r.len() { c.clone() } else { format!("{c:<0$}", w[i]) })
            .collect();
        println!("{}", line.join("  "));
    }
}

pub fn cmd_stop(paths: &Paths, cfg: &Config, job: &str, grace_s: u64) -> Result<()> {
    let reg = registry(paths)?;
    let done = stop_job(&reg, cfg, job, Duration::from_secs(grace_s), false)?;
    println!("job {} {}", done.job.id, outcome(&done.job));
    Ok(())
}

/// `synaptext stop --json`: the job after the stop, the signals sent and whether it ended within the grace period.
/// Progress lines go to stderr, so stdout holds the one document.
pub fn stop_json(paths: &Paths, cfg: &Config, job: &str, grace_s: u64) -> Result<Doc> {
    let reg = registry(paths)?;
    let done = stop_job(&reg, cfg, job, Duration::from_secs(grace_s), true)?;
    let live = registry::liveness(&done.job, Utc::now());
    Ok(Doc::ok(json!({
        "command": "stop",
        "ok": true,
        "job": status_json::job_json(&done.job, live),
        "signals": done.signals,
        "grace_secs": grace_s,
        "ended_within_grace": done.ended_within_grace,
        "warnings": done.warnings,
    })))
}

/// What `stop_job` did: the job as it ended, the signals it sent, and whether no SIGKILL was needed.
#[derive(Debug)]
struct Stopped {
    job: Job,
    signals: Vec<&'static str>,
    ended_within_grace: bool,
    warnings: Vec<String>,
}

/// Stops a registered job: stop marker, SIGTERM to its process group, SIGKILL after `grace`. Only a process
/// whose pid and start time match the record is ever signalled. With `json` the progress lines go to stderr.
fn stop_job(reg: &Registry, cfg: &Config, id: &str, grace: Duration, json: bool) -> Result<Stopped> {
    let say = |line: String| {
        if json {
            eprintln!("{line}");
        } else {
            println!("{line}");
        }
    };
    let mut signals = Vec::new();
    let mut warnings = Vec::new();
    let mut job = reg.load(id)?;
    match registry::liveness(&job, Utc::now()) {
        Live::Done => bail!("job {id} is not running (state {}); nothing to stop", job.state),
        Live::Lost => match job.child_pid.filter(|&p| registry::group_alive(p)) {
            Some(p) => bail!(
                "job {id} is lost: a process group {p} is alive, but neither its leader's start time nor the job id in a \
                 member's environment shows that it is the job's, so nothing was signalled; look at its processes \
                 before you end them yourself"
            ),
            None => bail!(
                "job {id} is lost: neither its process (pid {}) nor its supervisor is alive; nothing to signal",
                job.child_pid.map_or("none".into(), |p| p.to_string())
            ),
        },
        Live::Starting | Live::Running | Live::Finishing | Live::Orphaned => {}
    }
    let marker = reg.stop_marker(id);
    std::fs::write(&marker, format!("{} synaptext stop (pid {})\n", registry::now_stamp(), std::process::id()))
        .with_context(|| format!("writing {}", marker.display()))?;

    if job.state == State::Created {
        // The supervisor checks the marker before it starts the child; wait for its decision.
        let t0 = Instant::now();
        while job.state == State::Created {
            if t0.elapsed() > Duration::from_secs(15) || registry::liveness(&job, Utc::now()) == Live::Lost {
                bail!("job {id} has not started; the stop marker is written, so its supervisor will not start it");
            }
            std::thread::sleep(POLL);
            job = reg.load(id)?;
        }
        if job.state.is_final() {
            return Ok(Stopped { job, signals, ended_within_grace: true, warnings });
        }
    }

    let pid = job.child_pid.context("the job record has no child pid")?;
    // Signal the group while its main process is verified (pid + start time) or, once that exited, while
    // processes of this job are left in it (registry::orphans_alive).
    if registry::verified(Some(pid), job.child_start_ticks) || registry::orphans_alive(&job) {
        say(format!("job {id}: SIGTERM to process group {pid}"));
        sys::kill_group(pid, libc::SIGTERM)?;
        signals.push("SIGTERM");
        let t0 = Instant::now();
        while registry::group_alive(pid) && t0.elapsed() < grace {
            std::thread::sleep(POLL);
        }
        if registry::group_alive(pid) {
            // A process group id is not reused while any member is left, so this reaches only our processes.
            say(format!("job {id}: still running after {}s; SIGKILL to process group {pid}", grace.as_secs()));
            sys::kill_group(pid, libc::SIGKILL)?;
            signals.push("SIGKILL");
            let t1 = Instant::now();
            while registry::group_alive(pid) && t1.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(POLL);
            }
        }
    } else {
        say(format!("job {id}: no process of it is left to signal"));
    }

    // The supervisor records the outcome; if it is gone, record it here.
    let t2 = Instant::now();
    loop {
        job = reg.load(id)?;
        if job.state.is_final() {
            break;
        }
        if !registry::supervisor_alive(&job) {
            finalize(
                reg,
                cfg,
                &mut job,
                State::Stopped,
                Some("stopped by synaptext stop; its supervisor was gone".into()),
            );
            break;
        }
        if t2.elapsed() > Duration::from_secs(10) {
            let w = "the supervisor has not recorded the outcome yet; see `synaptext status`";
            say(format!("warning: {w}"));
            warnings.push(w.to_string());
            break;
        }
        std::thread::sleep(POLL);
    }
    let left = registry::group_alive(pid);
    if left {
        let w = format!("processes are still left in process group {pid}");
        say(format!("warning: {w}"));
        warnings.push(w);
    }
    let ended_within_grace = !signals.contains(&"SIGKILL") && !left;
    Ok(Stopped { job, signals, ended_within_grace, warnings })
}

pub fn cmd_supervise(paths: &Paths, cfg: &Config, job: &str) -> Result<()> {
    let done = supervise::supervise(&registry(paths)?, cfg, job, Mode::Detached)?;
    if done.state == State::FailedToStart {
        bail!("job {} {}", done.id, outcome(&done));
    }
    Ok(())
}

/// Cores (procs x cores_per_proc) of bench jobs that are still alive, counting jobs that are starting, jobs
/// whose supervisor is still waiting or recording the outcome, and orphaned workers.
pub fn running_cores(paths: &Paths, _cfg: &Config) -> Result<u32> {
    Ok(registry::usage(&registry(paths)?.list()?, Utc::now()).cores)
}

fn shell_quote(s: &str) -> String {
    let plain = !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "-_./=:,+@%".contains(c));
    if plain {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', r"'\''"))
    }
}

fn shell_join(argv: &[String]) -> String {
    argv.iter().map(|a| shell_quote(a)).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::process::ExitStatusExt;

    /// A throwaway repository and workspace: budget 8 cores, GPU 4 approved, fake `core` env whose python
    /// prints its thread and GPU variables and exits 3.
    pub struct TestEnv {
        _t: tempfile::TempDir,
        pub paths: Paths,
        pub cfg: Config,
        pub reg: Registry,
    }

    impl TestEnv {
        pub fn new() -> Self {
            let t = tempfile::tempdir().unwrap();
            let repo = t.path().join("repo");
            let root = t.path().join("root");
            std::fs::create_dir_all(repo.join("pipeline")).unwrap();
            std::fs::write(repo.join("sleepy.py"), "").unwrap();
            let reservations = root.join("GPU_RESERVATIONS.md");
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(&reservations, "").unwrap();
            std::fs::write(
                repo.join("pipeline/bench.toml"),
                format!(
                    "[cpu]\nbudget_cores = 8\nthreads_per_proc = 2\ncores_per_proc = 2\nnice = 10\n\
                     [gpu]\nreservations = {:?}\nidle_mib = 1000\napproved = [4]\nnote_tag = \"Bench (test)\"\n\
                     [disk]\nmin_free_gb = 0\n\
                     [fetch]\njobs = 1\nretries = 0\nconnect_timeout_s = 1\nread_timeout_s = 1\n",
                    reservations.display().to_string()
                ),
            )
            .unwrap();
            let exp = |id: &str, extra: &str| {
                format!(
                    "[[experiment]]\nid = \"{id}\"\ntitle = \"test {id}\"\nname = \"test {id}\"\nfamily = \"test\"\nenv = \"core\"\n\
                     module = \"sleepy\"\nargs = [\"--seconds\", \"1\"]\nstatus = \"ready\"\n{extra}\n"
                )
            };
            let experiments = [
                exp("T-cpu", "procs = 2"),
                exp("T-zero", "procs = 2\nthreads = 0"),
                exp("T-gpu1", "procs = 1\ngpus = 1"),
                exp("T-gpu2", "procs = 1\nthreads = 3\ncores_per_proc = 3\ngpus = 2"),
                exp("T-done", "procs = 1\ndatasets = [\"ds-test\"]").replace("\"ready\"", "\"done\""),
            ]
            .concat();
            std::fs::write(repo.join("pipeline/experiments.toml"), experiments).unwrap();
            let bin = root.join("envs/core/bin");
            std::fs::create_dir_all(&bin).unwrap();
            let py = bin.join("python");
            std::fs::write(
                &py,
                "#!/bin/sh\necho \"threads=$OMP_NUM_THREADS/$OPENBLAS_NUM_THREADS/$MKL_NUM_THREADS/$NUMEXPR_NUM_THREADS \
                 cuda=[$CUDA_VISIBLE_DEVICES] job=$SYNAPTEXT_JOB_ID args=$*\"\nexit 3\n",
            )
            .unwrap();
            std::fs::set_permissions(&py, std::fs::Permissions::from_mode(0o755)).unwrap();
            let paths = Paths::for_tests(repo, root);
            let cfg = Config::load(&paths).unwrap();
            let reg = registry(&paths).unwrap();
            Self { _t: t, paths, cfg, reg }
        }

        /// Registers a job the way `synaptext run` does (without starting anything).
        pub fn register(&self, exp: &str, gpus: &[u32]) -> Job {
            let exp = self.cfg.experiment(exp).unwrap();
            let id = self.reg.new_job_id(&exp.id).unwrap();
            let sizing = size_launch(&self.cfg, exp, &[], None).unwrap();
            let job = build_job(&self.paths, &self.cfg, &self.reg, exp, &sizing, gpus, &[], &id).unwrap();
            self.reg.create(&job).unwrap();
            job
        }
    }

    #[test]
    fn stop_refuses_unknown_invalid_and_dead_jobs() {
        let t = TestEnv::new();
        let e = stop_job(&t.reg, &t.cfg, "20261203T000000Z-nope", Duration::from_secs(1), false).unwrap_err();
        assert!(format!("{e:#}").contains("no job"), "{e:#}");
        assert!(stop_job(&t.reg, &t.cfg, "../etc", Duration::from_secs(1), false).is_err());

        let mut job = t.register("T-cpu", &[]);
        let dead = registry::dead_pid();
        job.state = State::Running;
        job.child_pid = Some(dead);
        job.supervisor_pid = Some(dead);
        t.reg.save(&job).unwrap();
        let e = stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(1), false).unwrap_err();
        assert!(format!("{e:#}").contains("lost"), "{e:#}");
        assert!(!t.reg.stop_marker(&job.id).exists(), "nothing is written for a dead job");

        job.state = State::Exited;
        t.reg.save(&job).unwrap();
        let e = stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(1), false).unwrap_err();
        assert!(format!("{e:#}").contains("not running"), "{e:#}");
    }

    /// Registers a running job whose "Python step" is `sh -c <script>` in its own process group (like a step
    /// with joblib workers). Returns the job, the group id and a thread that reaps the group's leader.
    fn fake_running_job(t: &TestEnv, script: &str) -> (Job, u32, std::thread::JoinHandle<std::process::ExitStatus>) {
        let mut job = t.register("T-cpu", &[]);
        let mut child = Command::new("sh").args(["-c", script]).process_group(0).spawn().unwrap();
        let pid = child.id();
        let reaper = std::thread::spawn(move || child.wait().unwrap());
        std::thread::sleep(Duration::from_millis(300));
        job.state = State::Running;
        job.child_pid = Some(pid);
        job.child_start_ticks = sys::start_ticks(pid);
        job.started = Some(registry::now_stamp());
        t.reg.save(&job).unwrap();
        (job, pid, reaper)
    }

    #[test]
    fn stop_kills_the_whole_process_group() {
        let t = TestEnv::new();
        let (job, pid, reaper) = fake_running_job(&t, "sleep 30 & sleep 30 & wait");
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 4);

        let done = stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(5), false).unwrap();
        assert_eq!(done.job.state, State::Stopped);
        assert!(t.reg.stop_marker(&job.id).exists());
        assert!(!registry::group_alive(pid), "every process of the group is gone");
        assert_eq!((done.signals, done.ended_within_grace), (vec!["SIGTERM"], true));
        assert_eq!(reaper.join().unwrap().signal(), Some(libc::SIGTERM));
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 0);
        assert!(
            stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(1), false).is_err(),
            "a stopped job is not stopped twice"
        );
    }

    #[test]
    fn stop_escalates_to_sigkill_after_the_grace_period() {
        let t = TestEnv::new();
        // Ignoring SIGTERM is inherited by the children, so only SIGKILL ends this group.
        let (job, pid, reaper) = fake_running_job(&t, "trap '' TERM; sleep 30 & sleep 30 & wait");
        let t0 = Instant::now();
        let done = stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(1), false).unwrap();
        assert!(t0.elapsed() >= Duration::from_secs(1), "SIGKILL only after the grace period");
        assert_eq!(done.job.state, State::Stopped);
        assert!(!registry::group_alive(pid), "every process of the group is gone");
        assert_eq!((done.signals, done.ended_within_grace), (vec!["SIGTERM", "SIGKILL"], false));
        assert_eq!(reaper.join().unwrap().signal(), Some(libc::SIGKILL));
    }

    /// The recorded pid now names the group of another program: the record has no start time to compare (or another
    /// one), and no process of the group carries the job's id.
    #[test]
    fn stop_does_not_signal_a_group_it_cannot_confirm() {
        let t = TestEnv::new();
        let (mut job, pid, reaper) = fake_running_job(&t, "sleep 30 & sleep 30 & wait");
        for ticks in [None, Some(1)] {
            job.child_start_ticks = ticks;
            t.reg.save(&job).unwrap();
            assert_eq!(registry::liveness(&job, Utc::now()), Live::Lost);
            let e = format!("{:#}", stop_job(&t.reg, &t.cfg, &job.id, Duration::ZERO, false).unwrap_err());
            assert!(
                e.contains(&format!("a process group {pid} is alive")) && e.contains("nothing was signalled"),
                "{e}"
            );
            assert!(registry::group_alive(pid), "the group was left alone");
            assert!(!t.reg.stop_marker(&job.id).exists());
        }
        sys::kill_group(pid, libc::SIGKILL).unwrap();
        reaper.join().unwrap();
    }

    /// `sh -c <script>` in its own process group with the job's SYNAPTEXT_JOB_ID, leader already reaped: a job whose
    /// main process exited and left workers behind. Returns the group id.
    #[cfg(not(target_os = "macos"))]
    fn orphaned_group(id: &str, script: &str) -> u32 {
        let mut c =
            Command::new("sh").args(["-c", script]).env("SYNAPTEXT_JOB_ID", id).process_group(0).spawn().unwrap();
        let pid = c.id();
        c.wait().unwrap();
        pid
    }

    fn reservations(t: &TestEnv) -> String {
        std::fs::read_to_string(t.cfg.bench.gpu.reservations.as_ref().unwrap()).unwrap()
    }

    /// The worker is `sleep`, whose environment macOS hides, so there the group cannot be confirmed as the job's and is left
    /// alone (the test above).
    #[test]
    #[cfg(not(target_os = "macos"))]
    fn a_lost_job_with_live_workers_holds_its_cores_and_can_be_stopped() {
        let t = TestEnv::new();
        let mut job = t.register("T-gpu1", &[4]);
        let pgid = orphaned_group(&job.id, "sleep 30 & exit 0");
        let dead = registry::dead_pid();
        job.state = State::Running;
        job.child_pid = Some(pgid);
        job.child_start_ticks = Some(1);
        job.supervisor_pid = Some(dead);
        t.reg.save(&job).unwrap();
        assert!(registry::group_alive(pgid));
        assert_eq!(registry::liveness(&job, Utc::now()), Live::Orphaned);
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), job.cores, "its workers still hold the cores");
        cmd_status(&t.paths, &t.cfg, false).unwrap();

        let done = stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(2), false).unwrap();
        assert_eq!(done.job.state, State::Stopped);
        assert!(!registry::group_alive(pgid), "the workers are gone");
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 0);
        assert!(reservations(&t).contains("released GPU 4"), "{}", reservations(&t));
    }

    #[test]
    fn supervisor_holds_a_job_while_its_group_lives_then_cleans_it_up() {
        let t = TestEnv::new();
        let mut job = t.register("T-gpu1", &[4]);
        job.argv = ["/bin/sh", "-c", "sleep 30 & echo leader-done; exit 0"].map(String::from).to_vec();
        t.reg.save(&job).unwrap();
        supervise::note_take(&t.cfg, &job).unwrap();
        std::thread::scope(|s| {
            let h = s.spawn(|| supervise::supervise(&t.reg, &t.cfg, &job.id, Mode::Inline).unwrap());
            let held = wait_for_state(&t, &job.id, State::Finishing);
            assert_eq!(registry::liveness(&held, Utc::now()), Live::Finishing);
            assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), held.cores, "cores stay held");
            assert!(!reservations(&t).contains("released"), "no release while its group lives");
            let pgid = held.child_pid.unwrap();
            assert!(registry::group_alive(pgid));

            let done = h.join().unwrap();
            assert_eq!((done.state, done.exit_code), (State::Exited, Some(0)));
            assert!(!registry::group_alive(pgid), "the left-over worker was terminated");
            let log = std::fs::read_to_string(&done.log).unwrap();
            assert!(log.contains("SIGTERM to process group"), "{log}");
            assert!(reservations(&t).contains("released GPU 4"), "{}", reservations(&t));
            assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 0);
        });
    }

    #[test]
    fn stop_ends_a_finishing_job_without_waiting_for_the_grace() {
        let t = TestEnv::new();
        let mut job = t.register("T-cpu", &[]);
        job.argv = ["/bin/sh", "-c", "sleep 30 & exit 0"].map(String::from).to_vec();
        t.reg.save(&job).unwrap();
        std::thread::scope(|s| {
            let h = s.spawn(|| supervise::supervise(&t.reg, &t.cfg, &job.id, Mode::Inline).unwrap());
            let held = wait_for_state(&t, &job.id, State::Finishing);
            let t0 = Instant::now();
            let done = stop_job(&t.reg, &t.cfg, &job.id, Duration::from_secs(5), false).unwrap();
            assert!(t0.elapsed() < supervise::ORPHAN_GRACE, "stop does not wait out the grace");
            assert_eq!(done.job.state, State::Stopped);
            assert!(!registry::group_alive(held.child_pid.unwrap()));
            assert_eq!(h.join().unwrap().state, State::Stopped);
        });
    }

    fn wait_for_state(t: &TestEnv, id: &str, want: State) -> Job {
        let t0 = Instant::now();
        loop {
            let j = t.reg.load(id).unwrap();
            if j.state == want {
                return j;
            }
            assert!(!j.state.is_final(), "reached {} before {want}: {j:?}", j.state);
            assert!(t0.elapsed() < Duration::from_secs(10), "never reached {want}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    #[test]
    fn running_cores_counts_live_jobs_and_status_prints() {
        let t = TestEnv::new();
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 0, "missing registry is empty");
        let fresh = t.register("T-cpu", &[]);
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 4, "a just-registered job already holds its cores");
        let mut j = fresh.clone();
        j.state = State::Exited;
        j.exit_code = Some(0);
        t.reg.save(&j).unwrap();
        assert_eq!(running_cores(&t.paths, &t.cfg).unwrap(), 0);
        cmd_status(&t.paths, &t.cfg, true).unwrap();
        cmd_status(&t.paths, &t.cfg, false).unwrap();
    }

    #[test]
    fn job_record_carries_the_contract_fields() {
        let t = TestEnv::new();
        let j = t.register("T-gpu1", &[4]);
        assert_eq!((j.procs, j.threads, j.cores, j.nice), (1, 2, 2, 10));
        assert_eq!(j.gpus, [4]);
        assert_eq!(j.env["CUDA_VISIBLE_DEVICES"], "4");
        // The workspace goes into the job even when nothing exported it (run modules read BENCH_ROOT, which the job
        // gets as well as SYNAPTEXT_ROOT).
        for (k, v) in t.paths.child_env().unwrap() {
            assert_eq!(j.env.get(&k), Some(&v), "{k}");
        }
        assert!(j.env["SYNAPTEXT_ROOT"].ends_with("/root") && j.env["SYNAPTEXT_RUNS"].ends_with("/root/runs"));
        assert_eq!(j.env["SYNAPTEXT_PROFILE"], "site");
        assert_eq!(j.log, t.reg.job_dir(&j.id).join("log"));
        assert!(!j.commit.is_empty());
        std::fs::write(t.paths.repo.join("COMMIT"), "deadbee\n").unwrap();
        assert_eq!(repo_commit(&t.paths.repo), "deadbee");
        assert_eq!(shell_join(&["a b".into(), "x".into(), "it's".into()]), r"'a b' x 'it'\''s'");
    }

    fn run_args(extra: &[&str]) -> RunArgs {
        RunArgs {
            experiment: String::new(),
            gpus: vec![],
            dry_run: true,
            foreground: false,
            procs: None,
            extra: extra.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn launch_refuses_an_experiment_that_fails_validation() {
        let t = TestEnv::new();
        let exp = t.cfg.experiment("T-zero").unwrap();
        let e = dry_run(&t.paths, &t.cfg, exp, &run_args(&[])).unwrap_err();
        assert!(format!("{e:#}").contains("threads must be positive"), "{e:#}");
    }

    #[test]
    fn extra_args_may_not_set_the_worker_count() {
        let t = TestEnv::new();
        let exp = t.cfg.experiment("T-cpu").unwrap();
        for extra in [
            &["--jobs", "64"][..],
            &["--jobs=64"],
            &["-j", "8"],
            &["-j8"],
            &["-j=8"],
            &["--n-jobs", "3"],
            &["--n_jobs=3"],
            &["--job", "64"],
            &["--seconds", "2", "--jo=9"],
        ] {
            let e = dry_run(&t.paths, &t.cfg, exp, &run_args(extra)).unwrap_err();
            let msg = format!("{e:#}");
            assert!(msg.contains("worker count") && msg.contains("procs"), "{extra:?}: {msg}");
        }
        assert!(dry_run(&t.paths, &t.cfg, exp, &run_args(&["--seconds", "2", "--jobsfile", "x"])).is_ok());
    }

    #[test]
    fn a_cpu_only_experiment_refuses_gpu_flags() {
        let t = TestEnv::new();
        let exp = t.cfg.experiment("T-cpu").unwrap();
        for extra in [&["--device", "cuda"][..], &["--device=cuda"], &["--gpu", "4"], &["--gpu=4"], &["--dev", "cuda"]]
        {
            let e = dry_run(&t.paths, &t.cfg, exp, &run_args(extra)).unwrap_err();
            assert!(format!("{e:#}").contains("CPU-only"), "{extra:?}: {e:#}");
        }
        // A GPU experiment may pass its own device flags.
        let gexp = t.cfg.experiment("T-gpu1").unwrap();
        assert!(size_launch(&t.cfg, gexp, &["--device".into(), "cuda".into()], None).is_ok());
    }

    #[test]
    fn a_gpu_experiment_refuses_a_card_in_its_extra_args() {
        let t = TestEnv::new();
        let exp = t.cfg.experiment("T-gpu1").unwrap();
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for extra in
            [&["--gpu", "4"][..], &["--gpu=4"], &["--gp", "4"], &["--g=4"], &["--device", "cuda", "--gpu", "0"]]
        {
            let e = size_launch(&t.cfg, exp, &args(extra), None).unwrap_err();
            let msg = format!("{e:#}");
            assert!(msg.contains("bench picks the card") && msg.contains("--gpu N"), "{extra:?}: {msg}");
        }
        // The device stays the run script's choice; bench only picks which card it sees.
        for extra in [&["--device", "cuda"][..], &["--device=cuda"], &["--dev", "cuda"], &["--epochs", "5"]] {
            assert!(size_launch(&t.cfg, exp, &args(extra), None).is_ok(), "{extra:?}");
        }
    }

    /// `gpu_args` come after `args` and before the arguments after `--`, so argparse lets the caller's win.
    #[test]
    fn a_gpu_launch_carries_the_experiments_gpu_args() {
        let mut t = TestEnv::new();
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let i = t.cfg.experiments.iter().position(|e| e.id == "T-gpu1").unwrap();
        t.cfg.experiments[i].gpu_args = args(&["--device", "cuda"]);
        let exp = &t.cfg.experiments[i];
        let sizing = size_launch(&t.cfg, exp, &[], None).unwrap();
        assert_eq!(sizing.args, ["--seconds", "1", "--device", "cuda"]);
        let extra = args(&["--device", "cuda:0"]);
        let (argv, _) = supervise::launch_spec(&t.paths, exp, &sizing, &[4], &extra, "job").unwrap();
        assert!(argv.ends_with(&args(&["--seconds", "1", "--device", "cuda", "--device", "cuda:0"])), "{:?}", argv);

        // The rules the arguments after `--` follow, and no gpu_args without a card.
        for (id, bad, needle) in [
            ("T-gpu1", &["--gpu", "4"][..], "names a card"),
            ("T-gpu1", &["--gp=4"], "names a card"),
            ("T-gpu1", &["--jobs", "4"], "sets the worker count"),
            ("T-gpu1", &["-j4"], "sets the worker count"),
            ("T-cpu", &["--device", "cuda"], "gpu_args without gpus"),
        ] {
            let mut e = t.cfg.experiment(id).unwrap().clone();
            e.gpu_args = args(bad);
            let msg = format!("{:#}", size_launch(&t.cfg, &e, &[], None).unwrap_err());
            assert!(msg.contains("fails validation") && msg.contains(needle), "{id} {bad:?}: {msg}");
        }
    }

    /// A run script whose `--device` defaults to the CPU fails on a card, so `synaptext check` asks for gpu_args.
    #[test]
    fn check_warns_when_a_gpu_launch_would_run_on_the_cpu() {
        let mut t = TestEnv::new();
        let script = |body: &str| std::fs::write(t.paths.repo.join("sleepy.py"), body).unwrap();
        let warned = |cfg: &Config| {
            let (_, w) = cfg.validate(&t.paths, false);
            w.iter().filter(|m| m.contains("defaults to --device cpu")).cloned().collect::<Vec<_>>()
        };
        for body in [
            "ap.add_argument(\"--device\", choices=[\"cpu\", \"cuda\"], default=\"cpu\")\n",
            "ap.add_argument(\n    '--device', default='cpu')\n",
        ] {
            script(body);
            let w = warned(&t.cfg);
            assert!(w.len() == 2 && w.iter().all(|m| m.contains("experiment T-gpu")), "{body}: {w:?}");
        }
        for body in [
            "ap.add_argument(\"--device\", choices=[\"cpu\", \"cuda\"], default=\"cuda\")\n",
            "ap.add_argument(\"--device-type\", default=\"cpu\")\n",
            "ap.add_argument(\"--device\", required=True)\nap.add_argument(\"--on\", default=\"cpu\")\n",
        ] {
            script(body);
            assert!(warned(&t.cfg).is_empty(), "{body}");
        }
        script("ap.add_argument(\"--device\", default=\"cpu\")\n");
        for e in &mut t.cfg.experiments {
            if e.id == "T-gpu1" {
                e.gpu_args = vec!["--device".into(), "cuda".into()];
            } else if e.id == "T-gpu2" {
                e.args.push("--device=cuda".into());
            }
        }
        assert!(warned(&t.cfg).is_empty());
    }

    #[test]
    fn procs_flag_resizes_the_run_and_its_core_count() {
        let t = TestEnv::new();
        let mut e = t.cfg.experiment("T-cpu").unwrap().clone();
        e.args = ["--perm", "5", "--jobs", "2"].map(String::from).to_vec();
        let s = size_launch(&t.cfg, &e, &[], None).unwrap();
        assert_eq!((s.procs, s.cores_per_proc, s.cores, s.threads), (2, 2, 4, 2));
        assert_eq!(s.args, e.args);
        let s = size_launch(&t.cfg, &e, &[], Some(3)).unwrap();
        assert_eq!((s.procs, s.cores), (3, 6));
        assert_eq!(s.args, ["--perm", "5", "--jobs", "3"]);
        e.args = vec!["--jobs=2".into()];
        assert_eq!(size_launch(&t.cfg, &e, &[], Some(1)).unwrap().args, ["--jobs=1"]);
        e.args = vec!["-j2".into()];
        assert_eq!(size_launch(&t.cfg, &e, &[], Some(4)).unwrap().args, ["-j4"]);
        assert!(size_launch(&t.cfg, &e, &[], Some(0)).is_err());
        let big = size_launch(&t.cfg, &e, &[], Some(u32::MAX)).unwrap_err();
        assert!(format!("{big:#}").contains("overflows"), "{big:#}");
        e.args = vec!["--seconds".into(), "1".into()];
        let none = size_launch(&t.cfg, &e, &[], Some(2)).unwrap_err();
        assert!(format!("{none:#}").contains("no --jobs"), "{none:#}");

        // The resized run is what the CPU gate counts: budget 8, so --procs 5 (10 cores) fails.
        let mut a = run_args(&[]);
        a.procs = Some(5);
        let u: Result<registry::Usage, String> = Ok(registry::Usage::default());
        e.args = vec!["--jobs".into(), "2".into()];
        let sz = size_launch(&t.cfg, &e, &a.extra, a.procs).unwrap();
        let g = gate::evaluate(&t.paths, &t.cfg, &e, &sz, &[], &u);
        let cpu = g.iter().find(|g| g.name == "cpu").unwrap();
        assert_eq!(cpu.verdict, gate::Verdict::Fail, "{cpu:?}");
        assert!(cpu.detail.contains("5 procs x 2 cores"), "{cpu:?}");
    }

    #[test]
    fn launch_checks_cover_worker_count_cores_and_names() {
        let t = TestEnv::new();
        let has = |e: &Experiment, what: &str| t.cfg.launch_errors(e).iter().any(|m| m.contains(what));
        let base = t.cfg.experiment("T-cpu").unwrap().clone();
        assert!(t.cfg.launch_errors(&base).is_empty(), "{:?}", t.cfg.launch_errors(&base));
        let mut e = base.clone();
        e.args = vec!["--jobs".into(), "4".into()];
        assert!(has(&e, "must agree"));
        let mut e = base.clone();
        e.procs = u32::MAX;
        assert!(has(&e, "overflows"));
        e.procs = 5;
        assert!(has(&e, "more than the whole budget"));
        let mut e = base.clone();
        e.cores_per_proc = Some(1);
        assert!(has(&e, "below the thread cap"));
        let mut e = base.clone();
        e.env = "../core".into();
        assert!(has(&e, "single path segment"));
        let mut e = base.clone();
        e.module = "families/x".into();
        assert!(has(&e, "dotted Python module name"));
    }
}
