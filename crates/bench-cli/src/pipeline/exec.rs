//! The pipeline scheduler: runs every ready stage at once, one GPU stage per card, marks finished stages, skips the
//! dependents of a failed one, forwards stop signals to the children.

use super::{log, marker, say, Launch};
use crate::sys;
use anyhow::{Context, Result};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

/// One stage that runs. `needs` index into the job list, which is in dependency order.
pub struct Job<'a> {
    pub name: String,
    pub needs: Vec<usize>,
    pub gpu: bool,
    pub start_delay: Duration,
    /// The launch on a card (None for stages that take no card).
    pub launch: Box<dyn Fn(Option<u32>) -> Result<Launch> + 'a>,
}

pub struct Options {
    /// Working directory of every child (the repository root).
    pub cwd: PathBuf,
    /// $SYNAPTEXT_RUNS: markers go to its _azure/, failure logs are looked for under it.
    pub runs: PathBuf,
    /// The approved cards, in the order they are handed out.
    pub cards: Vec<u32>,
    pub card_stagger: Duration,
    pub poll: Duration,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    /// Exited 0 and marked.
    Ok { card: Option<u32>, wall: Duration },
    /// Exited non-zero, was killed, could not start, or could not be marked.
    Failed(String),
    /// Not started: a stage it needs failed.
    Skipped(String),
    /// Running when a stop signal came; never marked.
    Interrupted,
    /// Not started before a stop signal came.
    NotStarted,
}

/// The approved cards. Card k (position in the list) is first handed out k x `stagger` after the start; a card is
/// held by one stage at a time.
pub struct CardPool {
    cards: Vec<u32>,
    busy: Vec<bool>,
    stagger: Duration,
}

impl CardPool {
    pub fn new(cards: Vec<u32>, stagger: Duration) -> Self {
        let busy = vec![false; cards.len()];
        Self { cards, busy, stagger }
    }

    /// A free card that is open at `elapsed`: one of `prefer` if possible (a stage stays on the card of the stage
    /// it follows), else the first in list order.
    pub fn take(&mut self, elapsed: Duration, prefer: &[u32]) -> Option<u32> {
        let open = |k: usize| !self.busy[k] && elapsed >= self.stagger.saturating_mul(k as u32);
        let k = (0..self.cards.len())
            .find(|&k| open(k) && prefer.contains(&self.cards[k]))
            .or_else(|| (0..self.cards.len()).find(|&k| open(k)))?;
        self.busy[k] = true;
        Some(self.cards[k])
    }

    pub fn release(&mut self, card: u32) {
        if let Some(k) = self.cards.iter().position(|&c| c == card) {
            self.busy[k] = false;
        }
    }
}

enum State {
    Waiting { ready_since: Option<Instant>, told_no_card: bool },
    Running { child: Child, card: Option<u32>, started: Instant, signalled: bool },
    Finished(Outcome),
}

fn prefix(name: &str, card: Option<u32>) -> String {
    match card {
        Some(c) => format!("[{name} gpu{c}]"),
        None => format!("[{name}]"),
    }
}

/// Starts a launch in its own process group (so a signal sent to the pipeline's group reaches it only through
/// the pipeline, once), with stdout and stderr line-prefixed on our stdout.
fn spawn(l: &Launch, cwd: &Path, tag: String) -> Result<(Child, JoinHandle<()>)> {
    let (prog, args) = l.argv.split_first().context("empty argv")?;
    let (reader, writer) = std::io::pipe().context("creating a pipe")?;
    let mut cmd = Command::new(prog);
    cmd.args(args).current_dir(cwd).stdin(Stdio::null()).stdout(writer.try_clone()?).stderr(writer).process_group(0);
    for k in &l.env_remove {
        cmd.env_remove(k);
    }
    for (k, v) in &l.env {
        cmd.env(k, v);
    }
    let child = cmd.spawn().with_context(|| format!("spawning {prog}"))?;
    drop(cmd); // our copies of the write end: the reader sees EOF once the child's side closes
    let t = std::thread::spawn(move || {
        let mut r = BufReader::new(reader);
        let mut buf = Vec::new();
        loop {
            buf.clear();
            match r.read_until(b'\n', &mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf);
                    let mut out = std::io::stdout().lock();
                    let _ = writeln!(out, "{tag} {}", line.trim_end_matches(['\n', '\r']));
                }
            }
        }
    });
    Ok((child, t))
}

fn describe(st: ExitStatus) -> String {
    match (st.code(), st.signal()) {
        (Some(c), _) => format!("exit {c}"),
        (None, Some(s)) => format!("signal {s}"),
        _ => format!("{st}"),
    }
}

fn write_marker(runs: &Path, name: &str) -> Result<()> {
    let m = marker(runs, name);
    if let Some(d) = m.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    std::fs::write(&m, format!("{}\n", super::stamp())).with_context(|| format!("writing {}", m.display()))
}

/// Logs (`log` or `*.log`) under `dir` modified within `max_age`, newest first, at most `limit`. Symlinks are not
/// followed (as `find` does not).
pub fn recent_logs(dir: &Path, max_age: Duration, limit: usize) -> Vec<PathBuf> {
    let now = SystemTime::now();
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            let p = e.path();
            if ft.is_dir() {
                stack.push(p);
            } else if ft.is_file() {
                let name = e.file_name().to_string_lossy().to_string();
                if name != "log" && !name.ends_with(".log") {
                    continue;
                }
                let Ok(m) = e.metadata().and_then(|m| m.modified()) else { continue };
                if now.duration_since(m).map_or(true, |age| age <= max_age) {
                    found.push((m, p));
                }
            }
        }
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    found.into_iter().take(limit).map(|(_, p)| p).collect()
}

/// The last `n` lines of a file (reads at most its last 256 KiB), each cut to 400 characters.
pub fn tail(path: &Path, n: usize) -> Vec<String> {
    let Ok(mut f) = std::fs::File::open(path) else { return Vec::new() };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(256 * 1024)));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].iter().map(|l| l.chars().take(400).collect()).collect()
}

/// Most run scripts keep their output in a log under $SYNAPTEXT_RUNS, which cannot be read from outside while an
/// Azure job runs: show the end of every log written in the last two minutes (scripts/azure/lib.sh did the same).
fn print_failure_logs(runs: &Path, name: &str) {
    for l in recent_logs(runs, Duration::from_secs(120), 4) {
        say(&format!("----- {name}: last lines of {}", l.display()));
        for line in tail(&l, 40) {
            say(&line);
        }
    }
}

/// Runs the jobs (in dependency order) to the end and returns one outcome per job. Stops launching and forwards
/// SIGTERM to every running child each time `stop` grows.
pub fn execute(jobs: &[Job], opts: &Options, stop: &AtomicUsize) -> Vec<Outcome> {
    let t0 = Instant::now();
    let mut pool = CardPool::new(opts.cards.clone(), opts.card_stagger);
    let mut states: Vec<State> =
        jobs.iter().map(|_| State::Waiting { ready_since: None, told_no_card: false }).collect();
    let mut readers: Vec<JoinHandle<()>> = Vec::new();
    let mut seen_stop = stop.load(Ordering::SeqCst);
    let mut stopping = seen_stop > 0;
    let mut cards_used: Vec<Option<u32>> = vec![None; jobs.len()];
    loop {
        // 1. Reap.
        let mut failed_now = Vec::new();
        for (i, st) in states.iter_mut().enumerate() {
            let State::Running { child, card, started, signalled } = st else { continue };
            let status = match child.try_wait() {
                Ok(Some(s)) => s,
                Ok(None) => continue,
                Err(e) => {
                    log(&format!("cannot wait for {}: {e}", jobs[i].name));
                    continue;
                }
            };
            let (card, wall, signalled) = (*card, started.elapsed(), *signalled);
            if let Some(c) = card {
                pool.release(c);
            }
            let outcome = if signalled {
                log(&format!("stopped {} ({}); not marked", jobs[i].name, describe(status)));
                Outcome::Interrupted
            } else if status.success() {
                match write_marker(&opts.runs, &jobs[i].name) {
                    Ok(()) => {
                        log(&format!("done {} ({})", jobs[i].name, fmt_wall(wall)));
                        Outcome::Ok { card, wall }
                    }
                    Err(e) => {
                        log(&format!("FAILED {}: it exited 0, but {e:#}", jobs[i].name));
                        failed_now.push(i);
                        Outcome::Failed(format!("{e:#}"))
                    }
                }
            } else {
                log(&format!("FAILED {} ({})", jobs[i].name, describe(status)));
                print_failure_logs(&opts.runs, &jobs[i].name);
                failed_now.push(i);
                Outcome::Failed(describe(status))
            };
            cards_used[i] = card;
            *st = State::Finished(outcome);
        }
        for i in failed_now {
            skip_dependents(jobs, &mut states, i);
        }

        // 2. Stop signals: forwarded once per signal received.
        let s = stop.load(Ordering::SeqCst);
        if s > seen_stop {
            seen_stop = s;
            stopping = true;
            // Every stage first, then the lines: a blocked output must not keep a stage from its signal.
            let mut told = Vec::new();
            for (i, st) in states.iter_mut().enumerate() {
                if let State::Running { child, signalled, .. } = st {
                    let _ = sys::kill_group(child.id(), libc::SIGTERM);
                    *signalled = true;
                    told.push((i, child.id()));
                }
            }
            for (i, group) in told {
                log(&format!("stop signal: SIGTERM to {} (process group {group})", jobs[i].name));
            }
        }

        // 3. Launch every ready stage, in dependency order.
        let now = Instant::now();
        for i in 0..jobs.len() {
            if stopping {
                break;
            }
            let ready = jobs[i].needs.iter().all(|&n| matches!(states[n], State::Finished(Outcome::Ok { .. })));
            let State::Waiting { ready_since, told_no_card } = &mut states[i] else { continue };
            if !ready {
                continue;
            }
            let since = *ready_since.get_or_insert(now);
            if now < since + jobs[i].start_delay {
                continue;
            }
            let card = if jobs[i].gpu {
                let prefer: Vec<u32> = jobs[i].needs.iter().filter_map(|&n| cards_used[n]).collect();
                match pool.take(t0.elapsed(), &prefer) {
                    Some(c) => Some(c),
                    None => {
                        if !*told_no_card {
                            log(&format!("{} waits for a free card", jobs[i].name));
                            *told_no_card = true;
                        }
                        continue;
                    }
                }
            } else {
                None
            };
            let started = (jobs[i].launch)(card).and_then(|l| {
                log(&format!(
                    "start {}{}: {}",
                    jobs[i].name,
                    card.map_or(String::new(), |c| format!(" on gpu{c}")),
                    l.argv.join(" ")
                ));
                spawn(&l, &opts.cwd, prefix(&jobs[i].name, card))
            });
            match started {
                Ok((child, reader)) => {
                    readers.push(reader);
                    states[i] = State::Running { child, card, started: Instant::now(), signalled: false };
                }
                Err(e) => {
                    if let Some(c) = card {
                        pool.release(c);
                    }
                    log(&format!("FAILED {}: could not start: {e:#}", jobs[i].name));
                    states[i] = State::Finished(Outcome::Failed(format!("could not start: {e:#}")));
                    skip_dependents(jobs, &mut states, i);
                }
            }
        }

        // 4. Done?
        let running = states.iter().any(|s| matches!(s, State::Running { .. }));
        let waiting = states.iter().any(|s| matches!(s, State::Waiting { .. }));
        if !running && (stopping || !waiting) {
            break;
        }
        std::thread::sleep(opts.poll);
    }
    // Let the output readers drain what the children wrote last (a reader whose pipe a left-over grandchild holds
    // open is left behind).
    let t = Instant::now();
    while readers.iter().any(|r| !r.is_finished()) && t.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(20));
    }
    states
        .into_iter()
        .map(|s| match s {
            State::Finished(o) => o,
            State::Waiting { .. } => Outcome::NotStarted,
            State::Running { .. } => Outcome::Interrupted, // unreachable: the loop ends with nothing running
        })
        .collect()
}

/// Marks every waiting stage that (transitively) needs `failed` as skipped. Jobs are in dependency order.
fn skip_dependents(jobs: &[Job], states: &mut [State], failed: usize) {
    let mut bad = vec![false; jobs.len()];
    bad[failed] = true;
    for j in failed + 1..jobs.len() {
        if let Some(&n) = jobs[j].needs.iter().find(|&&n| bad[n]) {
            if matches!(states[j], State::Waiting { .. }) {
                bad[j] = true;
                let why = format!("needs {}, which failed or was skipped", jobs[n].name);
                log(&format!("skip {}: {why}", jobs[j].name));
                states[j] = State::Finished(Outcome::Skipped(why));
            }
        }
    }
}

fn fmt_wall(d: Duration) -> String {
    let s = d.as_secs();
    format!("{}h{:02}m{:02}s", s / 3600, s / 60 % 60, s % 60)
}

pub fn print_summary(jobs: &[Job], outcomes: &[Outcome]) {
    log("summary:");
    for (j, o) in jobs.iter().zip(outcomes) {
        let what = match o {
            Outcome::Ok { card, wall } => {
                format!("done in {}{}", fmt_wall(*wall), card.map_or(String::new(), |c| format!(" on gpu{c}")))
            }
            Outcome::Failed(why) => format!("FAILED ({why})"),
            Outcome::Skipped(why) => format!("not run: {why}"),
            Outcome::Interrupted => "stopped by a signal; not marked".into(),
            Outcome::NotStarted => "not started (stop signal)".into(),
        };
        say(&format!("  {:<28} {what}", j.name));
    }
}
