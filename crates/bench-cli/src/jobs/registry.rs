//! Job registry: one directory per job, `$SYNAPTEXT_RUNS/_jobs/<job_id>/` holding `job.json`, `log` and, once
//! `synaptext stop` was asked, a `stop` marker. `job.json` is always replaced atomically (write + rename), so a
//! reader never sees half a file. Writers: `synaptext run` creates it; afterwards only the job's supervisor writes
//! it, except when the supervisor is gone and `synaptext run` / `synaptext stop` record the final state instead.

use crate::sys;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, NaiveDateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const JOB_FILE: &str = "job.json";
pub const LOG_FILE: &str = "log";
pub const STOP_FILE: &str = "stop";
/// A registered job whose supervisor has not recorded its pid yet still counts as alive (and holds its cores)
/// for this long after `created`.
pub const STARTUP_GRACE_SECS: i64 = 60;
const STAMP: &str = "%Y-%m-%dT%H:%M:%SZ";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Registered by `synaptext run`; the supervisor has not started the Python process yet.
    Created,
    Running,
    /// The main process exited, but processes are left in its process group; the supervisor holds the job's
    /// cores and GPUs until they are gone (it terminates them after a grace period).
    Finishing,
    Exited,
    Stopped,
    FailedToStart,
}

impl State {
    pub fn as_str(self) -> &'static str {
        match self {
            State::Created => "created",
            State::Running => "running",
            State::Finishing => "finishing",
            State::Exited => "exited",
            State::Stopped => "stopped",
            State::FailedToStart => "failed_to_start",
        }
    }
    pub fn is_final(self) -> bool {
        matches!(self, State::Exited | State::Stopped | State::FailedToStart)
    }
}

impl std::fmt::Display for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `job.json`. Fields up to `created` are written by `synaptext run`; the rest by the supervisor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub experiment: String,
    pub title: String,
    pub issue: Option<u32>,
    pub family: String,
    pub argv: Vec<String>,
    pub cwd: PathBuf,
    /// Variables set on top of the inherited environment.
    pub env: BTreeMap<String, String>,
    pub procs: u32,
    /// Thread cap per BLAS/OpenMP pool.
    pub threads: u32,
    /// Cores one worker process counts (0 in records written before this field existed).
    #[serde(default)]
    pub cores_per_proc: u32,
    /// procs x cores_per_proc: what the job counts against the CPU budget.
    pub cores: u32,
    pub gpus: Vec<u32>,
    pub nice: i32,
    pub log: PathBuf,
    pub commit: String,
    pub state: State,
    pub created: String,
    #[serde(default)]
    pub supervisor_pid: Option<u32>,
    #[serde(default)]
    pub supervisor_start_ticks: Option<u64>,
    #[serde(default)]
    pub child_pid: Option<u32>,
    #[serde(default)]
    pub child_start_ticks: Option<u64>,
    #[serde(default)]
    pub started: Option<String>,
    #[serde(default)]
    pub ended: Option<String>,
    #[serde(default)]
    pub wall_secs: Option<u64>,
    #[serde(default)]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub signal: Option<i32>,
    /// Why the job failed to start, or how it was stopped.
    #[serde(default)]
    pub note: Option<String>,
}

/// What a job is doing right now, from its recorded state plus a liveness check of its processes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Live {
    /// Registered; the supervisor is alive (or still within the startup grace) but has not started the child.
    Starting,
    /// The Python process is alive and is the one we started (pid + start time).
    Running,
    /// The Python process is gone; its supervisor is alive, waiting for processes left in the job's process group
    /// or recording the result.
    Finishing,
    /// The Python process and its supervisor are gone, but processes of the job are left in its process group.
    /// They still hold the job's cores and GPUs; `synaptext stop` ends them.
    Orphaned,
    /// Neither the Python process, its supervisor nor any process of its group is alive, but no final state was
    /// recorded.
    Lost,
    /// A final state was recorded.
    Done,
}

impl Live {
    /// Counted against the CPU budget (conservative: includes jobs that are starting or finishing, and orphaned
    /// workers).
    pub fn holds_resources(self) -> bool {
        matches!(self, Live::Starting | Live::Running | Live::Finishing | Live::Orphaned)
    }
    pub fn label(self, job: &Job) -> &'static str {
        match self {
            Live::Starting => "starting",
            Live::Running => "running",
            Live::Finishing => "finishing",
            Live::Orphaned => "orphaned",
            Live::Lost => "lost",
            Live::Done => job.state.as_str(),
        }
    }
}

/// A pid we may pass to kill(2): never 0 or 1 (0 means "my own group", 1 is init) and never large enough to
/// turn negative as a pid_t (a negative pid means "a whole process group").
pub fn valid_pid(pid: u32) -> bool {
    pid > 1 && pid <= i32::MAX as u32
}

/// `sys::same_process` with the pid sanity check above.
pub fn verified(pid: Option<u32>, ticks: Option<u64>) -> bool {
    pid.is_some_and(|p| valid_pid(p) && sys::same_process(p, ticks))
}

/// True while any running process is left in process group `pgid` (signal 0 only checks; it delivers nothing).
/// Signal 0 also succeeds for a group that holds only zombies, and a container whose PID 1 does not reap orphans
/// keeps those for good (seen on Azure ML), so where /proc exists a member that is not a zombie is required.
pub fn group_alive(pgid: u32) -> bool {
    if !valid_pid(pgid) {
        return false;
    }
    let r = unsafe { libc::kill(-(pgid as libc::pid_t), 0) };
    let signalled = r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    signalled && sys::group_members(pgid).is_none_or(|m| !m.is_empty())
}

pub fn supervisor_alive(job: &Job) -> bool {
    verified(job.supervisor_pid, job.supervisor_start_ticks)
}

/// True while processes of the job are left in its process group (whose id is the main process's pid) after the
/// main process exited. Where /proc exists, a member must also carry the job's `SYNAPTEXT_JOB_ID` (or an older name) in
/// its environment, so a group id reused after the job's group drained is never taken for the job's. Elsewhere (the
/// Mac) only the group is checked.
pub fn orphans_alive(job: &Job) -> bool {
    let Some(pgid) = job.child_pid else { return false };
    if !group_alive(pgid) {
        return false;
    }
    match sys::group_members(pgid) {
        // A job started before a rename carries only an older name (env.rs).
        Some(members) => {
            let names = crate::env::names("SYNAPTEXT_JOB_ID");
            members.iter().any(|&p| names.iter().any(|k| sys::has_env(p, k, &job.id)))
        }
        None => true,
    }
}

pub fn liveness(job: &Job, now: DateTime<Utc>) -> Live {
    match job.state {
        State::Created => {
            let in_grace = job.supervisor_pid.is_none()
                && parse_stamp(&job.created).is_some_and(|c| (now - c).num_seconds() < STARTUP_GRACE_SECS);
            if supervisor_alive(job) || in_grace {
                Live::Starting
            } else {
                Live::Lost
            }
        }
        State::Running | State::Finishing => {
            if job.state == State::Running && verified(job.child_pid, job.child_start_ticks) {
                Live::Running
            } else if supervisor_alive(job) {
                Live::Finishing
            } else if orphans_alive(job) {
                Live::Orphaned
            } else {
                Live::Lost
            }
        }
        _ => Live::Done,
    }
}

/// Resources held by bench jobs that are still alive.
#[derive(Debug, Default, PartialEq)]
pub struct Usage {
    pub cores: u32,
    pub gpus: BTreeSet<u32>,
}

pub fn usage(jobs: &[Job], now: DateTime<Utc>) -> Usage {
    let mut u = Usage::default();
    for j in jobs.iter().filter(|j| liveness(j, now).holds_resources()) {
        u.cores += j.cores;
        u.gpus.extend(&j.gpus);
    }
    u
}

pub fn now_stamp() -> String {
    Utc::now().format(STAMP).to_string()
}

pub fn parse_stamp(s: &str) -> Option<DateTime<Utc>> {
    NaiveDateTime::parse_from_str(s, STAMP).ok().map(|n| n.and_utc())
}

/// `<UTC %Y%m%dT%H%M%SZ>-<experiment id>`.
pub fn make_job_id(now: DateTime<Utc>, experiment: &str) -> String {
    format!("{}-{experiment}", now.format("%Y%m%dT%H%M%SZ"))
}

/// Job ids come from the command line, so they must be a single plain path component.
pub fn check_job_id(id: &str) -> Result<()> {
    let ok_chars = id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'));
    if id.is_empty() || id.starts_with('.') || !ok_chars {
        bail!("invalid job id {id:?}");
    }
    Ok(())
}

pub struct Registry {
    pub dir: PathBuf,
}

impl Registry {
    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn job_dir(&self, id: &str) -> PathBuf {
        self.dir.join(id)
    }
    pub fn stop_marker(&self, id: &str) -> PathBuf {
        self.job_dir(id).join(STOP_FILE)
    }
    pub fn log_path(&self, id: &str) -> PathBuf {
        self.job_dir(id).join(LOG_FILE)
    }

    /// Serialises gate evaluation and registration across concurrent `synaptext run`s. Creates the registry.
    pub fn lock(&self) -> Result<File> {
        sys::lock(&self.dir.join(".lock"))
    }

    /// A fresh job id for `experiment` (waits for the next second if the id is taken). Call under `lock`.
    pub fn new_job_id(&self, experiment: &str) -> Result<String> {
        for _ in 0..3 {
            let id = make_job_id(Utc::now(), experiment);
            check_job_id(&id)?;
            if !self.job_dir(&id).exists() {
                return Ok(id);
            }
            std::thread::sleep(std::time::Duration::from_millis(1000));
        }
        bail!("could not find a free job id for {experiment}")
    }

    /// Creates the job directory (must not exist) and writes `job.json`.
    pub fn create(&self, job: &Job) -> Result<()> {
        check_job_id(&job.id)?;
        let dir = self.job_dir(&job.id);
        std::fs::create_dir_all(&self.dir)?;
        std::fs::create_dir(&dir).with_context(|| format!("creating {}", dir.display()))?;
        self.save(job)
    }

    pub fn save(&self, job: &Job) -> Result<()> {
        check_job_id(&job.id)?;
        let dir = self.job_dir(&job.id);
        let tmp = dir.join(format!(".{JOB_FILE}.tmp.{}", std::process::id()));
        let mut data = serde_json::to_vec_pretty(job)?;
        data.push(b'\n');
        {
            let mut f = File::create(&tmp).with_context(|| format!("writing {}", tmp.display()))?;
            f.write_all(&data)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, dir.join(JOB_FILE)).with_context(|| format!("replacing {}/{JOB_FILE}", dir.display()))
    }

    pub fn load(&self, id: &str) -> Result<Job> {
        check_job_id(id)?;
        let p = self.job_dir(id).join(JOB_FILE);
        if !p.is_file() {
            bail!(
                "no job {id:?} in the registry {} (only jobs started by `synaptext run` are known)",
                self.dir.display()
            );
        }
        read_job(&p)
    }

    /// Every registered job, oldest first. A missing registry is empty; an unreadable job.json is an error,
    /// because skipping it could hide a running job from the CPU gate.
    pub fn list(&self) -> Result<Vec<Job>> {
        if !self.dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut jobs = Vec::new();
        for e in std::fs::read_dir(&self.dir).with_context(|| format!("reading {}", self.dir.display()))? {
            let p = e?.path().join(JOB_FILE);
            if p.is_file() {
                jobs.push(read_job(&p)?);
            }
        }
        jobs.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(jobs)
    }
}

fn read_job(p: &Path) -> Result<Job> {
    let text = std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {} (fix or remove it)", p.display()))
}

#[cfg(test)]
pub fn sample_job(id: &str) -> Job {
    Job {
        id: id.into(),
        experiment: "T1".into(),
        title: "test".into(),
        issue: Some(19),
        family: "test".into(),
        argv: vec!["/x/python".into(), "-m".into(), "m".into()],
        cwd: PathBuf::from("/repo"),
        env: BTreeMap::from([("OMP_NUM_THREADS".into(), "2".into()), ("CUDA_VISIBLE_DEVICES".into(), "".into())]),
        procs: 2,
        threads: 2,
        cores_per_proc: 2,
        cores: 4,
        gpus: vec![],
        nice: 10,
        log: PathBuf::from("/runs/_jobs/x/log"),
        commit: "abc1234".into(),
        state: State::Running,
        created: now_stamp(),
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
    }
}

/// A pid that is certainly not alive: a child we started and reaped.
#[cfg(test)]
pub fn dead_pid() -> u32 {
    let mut c = std::process::Command::new("true").spawn().unwrap();
    let pid = c.id();
    c.wait().unwrap();
    pid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn job_json_round_trip() {
        let mut j = sample_job("20261203T101500Z-T1");
        j.gpus = vec![4, 5];
        j.child_pid = Some(1234);
        j.child_start_ticks = Some(987654);
        j.exit_code = Some(3);
        let text = serde_json::to_string_pretty(&j).unwrap();
        assert!(text.contains("\"state\": \"running\""), "{text}");
        assert_eq!(serde_json::from_str::<Job>(&text).unwrap(), j);

        let t = tempfile::tempdir().unwrap();
        let reg = Registry::new(t.path().join("_jobs"));
        reg.create(&j).unwrap();
        assert!(reg.create(&j).is_err(), "a job directory is created once");
        j.state = State::FailedToStart;
        reg.save(&j).unwrap();
        assert_eq!(reg.load(&j.id).unwrap(), j);
        assert_eq!(reg.list().unwrap(), vec![j]);
        let leftovers: Vec<_> = std::fs::read_dir(reg.job_dir("20261203T101500Z-T1")).unwrap().collect();
        assert_eq!(leftovers.len(), 1, "no temp file left behind");
    }

    #[test]
    fn job_id_format() {
        let now = DateTime::parse_from_rfc3339("2026-12-03T10:15:07Z").unwrap().with_timezone(&Utc);
        assert_eq!(make_job_id(now, "E1.1"), "20261203T101507Z-E1.1");
        let re = regex::Regex::new(r"^\d{8}T\d{6}Z-E1\.6$").unwrap();
        assert!(re.is_match(&make_job_id(Utc::now(), "E1.6")));
        assert!(check_job_id("20261203T101507Z-E1.1").is_ok());
        for bad in ["", "..", ".hidden", "a/b", "../x", "x y", "/abs"] {
            assert!(check_job_id(bad).is_err(), "{bad:?} accepted");
        }
        let stamp = now_stamp();
        assert!(parse_stamp(&stamp).is_some(), "{stamp}");
    }

    #[test]
    fn dead_processes_make_a_job_lost_and_free_its_cores() {
        let now = Utc::now();
        let dead = dead_pid();
        let mut lost = sample_job("a");
        lost.child_pid = Some(dead);
        lost.supervisor_pid = Some(dead);
        assert_eq!(liveness(&lost, now), Live::Lost);

        let me = std::process::id();
        let mut live = sample_job("b");
        live.child_pid = Some(me);
        live.child_start_ticks = sys::start_ticks(me);
        live.gpus = vec![4];
        assert_eq!(liveness(&live, now), Live::Running);

        let mut finishing = sample_job("c");
        finishing.child_pid = Some(dead);
        finishing.supervisor_pid = Some(me);
        finishing.supervisor_start_ticks = sys::start_ticks(me);
        assert_eq!(liveness(&finishing, now), Live::Finishing);

        let mut recycled = sample_job("d");
        recycled.child_pid = Some(me);
        recycled.child_start_ticks = sys::start_ticks(me).map(|t| t + 1);
        if recycled.child_start_ticks.is_some() {
            assert_eq!(liveness(&recycled, now), Live::Lost, "a recycled pid is not our process");
        }

        // Registered moments ago with no supervisor yet: still starting. Long ago: lost.
        let mut fresh = sample_job("e");
        fresh.state = State::Created;
        assert_eq!(liveness(&fresh, now), Live::Starting);
        let mut stale = fresh.clone();
        stale.created = "2020-01-01T00:00:00Z".into();
        assert_eq!(liveness(&stale, now), Live::Lost);

        let mut done = sample_job("f");
        done.state = State::Exited;
        done.child_pid = Some(me);
        assert_eq!(liveness(&done, now), Live::Done);

        for p in [0, 1, u32::MAX] {
            let mut bogus = sample_job("g");
            bogus.child_pid = Some(p);
            assert_eq!(liveness(&bogus, now), Live::Lost, "pid {p} must never count as ours");
        }

        let u = usage(&[lost, live, finishing, fresh, stale, done], now);
        assert_eq!(u, Usage { cores: 12, gpus: BTreeSet::from([4]) });
    }

    #[test]
    fn group_alive_rejects_bad_pids() {
        assert!(!group_alive(0));
        assert!(!group_alive(1));
        assert!(!group_alive(u32::MAX));
        assert!(!group_alive(dead_pid()));
    }
}
