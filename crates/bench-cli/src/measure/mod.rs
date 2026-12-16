//! `synaptext measure <experiment>`: from a fresh clone to a measured value next to the published one, in one command.
//!
//! 1. The doctor checks of the experiment (`doctor::assess`): stop with exit code 3 if this machine cannot run it,
//!    or if `measure` does not support it yet (`recipes::support` says why).
//! 2. The steps, each skipped when its check says it is already done, so a second invocation resumes:
//!    * `workspace`: the workspace directories (and, for the local profile, its reservations file);
//!    * `env:core`: the core Python env, built with uv from pypi.org (mirror variables removed);
//!    * `setup:env` (a family with `families/<family>/setup.sh`, families/SETUP.md): `setup.sh env <id>`, the
//!      family's upstream code, envs and weights; done when `setup.sh env <id> --check` exits 0;
//!    * `data:<dataset>`: `synaptext fetch --dry-run` shows the size, then licence and destination are printed and the
//!      download needs `--yes` (or a "y" on a terminal); then `synaptext fetch` downloads and verifies, writing the
//!      manifest the run's data gate reads (for a family with `setup.sh`: `setup.sh data <dataset>` with
//!      `SYNAPTEXT_YES=1`, which ends with `synaptext fetch --verify-only`);
//!    * `setup:prepare`: `setup.sh prepare <id>`, the derived files the run reads; done when its `--check` exits 0;
//!    * `run`: `synaptext run <id> --foreground` through every gate; done once it exited 0 and wrote a new record, which
//!      a state file under `$SYNAPTEXT_RUNS/_measure/` remembers ([`migrate_state_dir`] moves the directory of the
//!      command's old name, `_reproduce/`, there once).
//!
//!    A `setup.sh` step that exits 3 (this machine cannot) stops `measure` with exit 3, one that exits 4 with
//!    exit 4; the reason is the line the script wrote to `SYNAPTEXT_REASON_FILE`.
//! 3. The experiment's rows of the published-vs-measured report (the `synaptext report` rules).
//!
//! Exit 0 only when the run finished and wrote a record. Steps run as subprocesses of this binary (`synaptext fetch`,
//! `synaptext run`) or of uv, so `measure` adds no second path around the gates. The plan and the executor are
//! separate from the machine (`Host`) so both are unit tested with fake commands.

pub mod estimate;
pub mod recipes;

use crate::config::{Config, Experiment};
use crate::doctor;
use crate::output::{self, Doc};
use crate::paths::Paths;
use crate::profile::Profile;
use crate::report::json as report_json;
use anyhow::{bail, Context, Result};
use recipes::Support;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub struct Args {
    pub experiment: String,
    pub gpus: Vec<u32>,
    pub yes: bool,
    pub json: bool,
}

/// One command a step runs.
#[derive(Debug, Clone, PartialEq)]
pub struct Cmd {
    pub program: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub env_remove: Vec<String>,
}

impl Cmd {
    fn new(program: impl Into<String>, args: &[&str]) -> Self {
        Self {
            program: program.into(),
            args: args.iter().map(|s| s.to_string()).collect(),
            env: vec![],
            env_remove: vec![],
        }
    }
    fn with_env(mut self, env: &[(String, String)]) -> Self {
        self.env.extend(env.iter().cloned());
        self
    }
    pub fn line(&self) -> String {
        std::iter::once(self.program.as_str()).chain(self.args.iter().map(String::as_str)).collect::<Vec<_>>().join(" ")
    }
}

/// How a step knows it is already done.
#[derive(Debug, Clone, PartialEq)]
pub enum Done {
    /// These paths exist.
    Exist(Vec<PathBuf>),
    /// This command succeeds.
    Command(Cmd),
    /// The dataset's manifest is complete.
    Manifest(String),
    /// The state file names records that all exist.
    Recorded(PathBuf),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Workspace {
        dirs: Vec<PathBuf>,
        touch: Vec<PathBuf>,
    },
    Commands(Vec<Cmd>),
    /// `fetch` is `synaptext fetch`, or the family's `setup.sh data` (then `reason` is its SYNAPTEXT_REASON_FILE). `later`
    /// are the experiment's datasets after this one: the `--yes` given after a stop here downloads them too, so the
    /// question names them as well.
    Fetch {
        download: Download,
        fetch: Cmd,
        reason: Option<PathBuf>,
        later: Vec<Download>,
        /// The family's `setup.sh need`, run here when no earlier step of this invocation ran it (the env was built
        /// before), so a missing data tool stops the run before its first question.
        need: Option<Need>,
    },
    /// A family `setup.sh` step; `reason` is the SYNAPTEXT_REASON_FILE it gets. With `ask`, the step downloads (the
    /// `env` step: upstream code, packages, model weights): it is confirmed first, as a dataset is (see [`Ask`]).
    Setup {
        cmd: Cmd,
        reason: PathBuf,
        ask: Option<Ask>,
    },
    Run {
        cmd: Cmd,
        record_dirs: Vec<PathBuf>,
        state: PathBuf,
    },
}

/// What a family's `env` step shows before its yes: what `need` (`setup.sh need <id>`) says the setup needs, and
/// the experiment's datasets. A `--yes` given after any stop covers every later download, so every question that can
/// stop a run (this one and each `data:` step's) names each dataset not yet downloaded, with its licence,
/// destination and listed size ([`pending`]). At a terminal each dataset still asks again.
#[derive(Debug, Clone, PartialEq)]
pub struct Ask {
    pub need: Need,
    pub downloads: Vec<Download>,
}

/// `setup.sh need <id>` and the reason file it writes its install hint to. Its JSON line covers every tool of the
/// experiment's setup (env, data and prepare: families/SETUP.md), so it runs once per invocation, before the first
/// question, whichever step asks it.
#[derive(Debug, Clone, PartialEq)]
pub struct Need {
    pub cmd: Cmd,
    pub reason: PathBuf,
}

/// A dataset the experiment downloads, as a question names it.
#[derive(Debug, Clone, PartialEq)]
pub struct Download {
    pub dataset: String,
    pub license: String,
    pub description: String,
    pub dest: PathBuf,
    /// `synaptext fetch <dataset> --dry-run`: the remote listing, whose "listed N files, X GB" line is the size shown.
    pub preview: Cmd,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub id: String,
    pub what: String,
    pub done: Done,
    pub action: Action,
}

/// The workspace directories, and the GPU reservation file when it lives in the workspace: the first step of
/// `measure` and of `setup core`.
pub fn workspace_step(paths: &Paths, cfg: &Config) -> Result<Step> {
    let root = paths.root()?;
    let mut touch = Vec::new();
    if let Some(r) =
        cfg.bench.gpu.reservations.as_ref().filter(|r| paths.profile == Profile::Local && r.starts_with(&root))
    {
        touch.push(r.clone());
    }
    let dirs = vec![root.clone(), paths.data()?, paths.runs()?];
    Ok(Step {
        id: "workspace".into(),
        what: format!("workspace {}", root.display()),
        done: Done::Exist(dirs.iter().chain(&touch).cloned().collect()),
        action: Action::Workspace { dirs, touch },
    })
}

/// The core env (`<workspace>/envs/core`), built with uv from pypi.org: the env of the inner-speech runs, of most
/// launchers and of `audit`. The `env:core` step of `measure`, and all that `setup core` builds.
pub fn core_env_step(paths: &Paths) -> Result<Step> {
    let root = paths.root()?;
    let env_dir = root.join("envs").join("core");
    let py = paths.python("core")?.display().to_string();
    let official = |c: Cmd| Cmd {
        env_remove: recipes::MIRROR_VARS.iter().map(|s| s.to_string()).collect(),
        ..c.with_env(&[("UV_PYTHON_INSTALL_DIR".into(), root.join("toolchains").join("python").display().to_string())])
    };
    let mut build = Vec::new();
    if !Path::new(&py).exists() {
        build.push(official(Cmd::new(
            "uv",
            &["venv", "--python", recipes::CORE_PYTHON, &env_dir.display().to_string()],
        )));
    }
    let pyproject = paths.repo.join("pyproject.toml").display().to_string();
    build.push(official(Cmd::new(
        "uv",
        &["pip", "install", "--python", &py, "--index-url", recipes::PYPI, "-r", &pyproject],
    )));
    Ok(Step {
        id: "env:core".into(),
        what: format!("Python env core ({}) from pypi.org", env_dir.display()),
        done: Done::Command(Cmd::new(py, &["-I", "-c", recipes::CORE_IMPORTS])),
        action: Action::Commands(build),
    })
}

/// Optional extras of the core env (pyproject.toml `[project.optional-dependencies]`), each with the module it
/// provides: readers that need them say which extra to add (`synaptext setup core --extra <name>`, docs/data.md).
pub const CORE_EXTRAS: &[(&str, &str)] = &[("nibabel", "nibabel"), ("h5py", "h5py")];

/// The step that adds optional extras to the core env: `uv pip install -r pyproject.toml --extra <name>...`, done
/// when the env imports their modules.
pub fn core_extras_step(paths: &Paths, extras: &[String]) -> Result<Step> {
    let root = paths.root()?;
    let py = paths.python("core")?.display().to_string();
    let mut modules = Vec::new();
    for x in extras {
        match CORE_EXTRAS.iter().find(|(name, _)| name == x) {
            Some((_, m)) => modules.push(*m),
            None => anyhow::bail!(
                "no core extra {x:?} (extras: {})",
                CORE_EXTRAS.iter().map(|(n, _)| *n).collect::<Vec<_>>().join(", ")
            ),
        }
    }
    let pyproject = paths.repo.join("pyproject.toml").display().to_string();
    let mut args = vec!["pip", "install", "--python", &py, "--index-url", recipes::PYPI, "-r", &pyproject];
    for x in extras {
        args.extend(["--extra", x.as_str()]);
    }
    let cmd = Cmd {
        env_remove: recipes::MIRROR_VARS.iter().map(|s| s.to_string()).collect(),
        ..Cmd::new("uv", &args)
            .with_env(&[("UV_PYTHON_INSTALL_DIR".into(), root.join("toolchains").join("python").display().to_string())])
    };
    Ok(Step {
        id: format!("extra:{}", extras.join("+")),
        what: format!("core env extras {} from pypi.org", extras.join(", ")),
        done: Done::Command(Cmd::new(py, &["-I", "-c", &format!("import {}", modules.join(", "))])),
        action: Action::Commands(vec![cmd]),
    })
}

/// The steps for `e`, in order. `exe` is this binary (for `synaptext fetch` / `synaptext run`).
pub fn plan(paths: &Paths, cfg: &Config, e: &Experiment, gpus: &[u32], exe: &Path) -> Result<Vec<Step>> {
    let (data, runs) = (paths.data()?, paths.runs()?);
    let child = paths.child_env()?;
    let repo = paths.repo.display().to_string();
    let mut steps = vec![workspace_step(paths, cfg)?];

    let family = recipes::setup_script(&paths.repo, &e.family);
    if e.env != "core" && family.is_none() {
        bail!("{}: env {} has no recipe (only the core env is built by `synaptext measure`)", e.id, e.env);
    }
    // The core env always: it is the env of the inner-speech runs and of most launchers, and a family's
    // `setup.sh data` verifies with it.
    steps.push(core_env_step(paths)?);

    // A family `setup.sh` step (families/SETUP.md): the workspace, this binary, the profile's disk floor and
    // transfer count, and a file for the reason of an exit 2, 3 or 4.
    let reason = |step: &str| runs.join(STATE_DIR).join(format!("{}.{step}.reason", e.id));
    let setup_cmd = |script: &Path, args: &[&str], reason: &Path| {
        let mut env = child.clone();
        // Each under its older name too (BENCH_*), which the family scripts of older branches read until those names
        // are removed (env.rs).
        env.extend(crate::env::all("SYNAPTEXT_BIN", exe.display().to_string()));
        env.extend(crate::env::all("SYNAPTEXT_MIN_FREE_GB", cfg.bench.disk.min_free_gb.to_string()));
        env.extend(crate::env::all("SYNAPTEXT_JOBS", cfg.bench.fetch.jobs.to_string()));
        env.extend(crate::env::all("SYNAPTEXT_REASON_FILE", reason.display().to_string()));
        let mut all = vec![script.display().to_string()];
        all.extend(args.iter().map(|a| a.to_string()));
        Cmd { program: "bash".into(), args: all, env, env_remove: vec![] }
    };
    let rel = |p: &Path| p.strip_prefix(&paths.repo).unwrap_or(p).display().to_string();
    let downloads = e
        .datasets
        .iter()
        .map(|d| {
            let ds = cfg.dataset(d)?;
            Ok(Download {
                dataset: d.clone(),
                license: ds.license.clone(),
                description: ds.description.clone(),
                dest: data.join(&ds.dest),
                preview: Cmd::new(exe.display().to_string(), &["--repo", &repo, "fetch", d, "--dry-run"])
                    .with_env(&child),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let need = family.as_ref().map(|script| {
        let r = reason("env");
        Need { cmd: setup_cmd(script, &["need", &e.id], &r), reason: r }
    });
    if let (Some(script), Some(need)) = (&family, &need) {
        let r = reason("env");
        steps.push(Step {
            id: "setup:env".into(),
            what: format!("{} env {}: upstream code, the family's Python envs, weights", rel(script), e.id),
            done: Done::Command(setup_cmd(script, &["env", &e.id, "--check"], &r)),
            action: Action::Setup {
                cmd: setup_cmd(script, &["env", &e.id], &r),
                ask: Some(Ask { need: need.clone(), downloads: downloads.clone() }),
                reason: r,
            },
        });
    }

    for (i, dl) in downloads.iter().enumerate() {
        let d = &dl.dataset;
        let (fetch, why) = match &family {
            Some(script) => {
                let r = reason(&format!("data-{d}"));
                let mut c = setup_cmd(script, &["data", d], &r);
                c.env.extend(crate::env::all("SYNAPTEXT_YES", "1"));
                (c, Some(r))
            }
            None => (Cmd::new(exe.display().to_string(), &["--repo", &repo, "fetch", d]).with_env(&child), None),
        };
        steps.push(Step {
            id: format!("data:{d}"),
            what: format!("dataset {d}"),
            done: Done::Manifest(d.clone()),
            action: Action::Fetch {
                download: dl.clone(),
                fetch,
                reason: why,
                later: downloads[i + 1..].to_vec(),
                need: need.clone(),
            },
        });
    }

    if let Some(script) = &family {
        let r = reason("prepare");
        steps.push(Step {
            id: "setup:prepare".into(),
            what: format!("{} prepare {}: derived files the run reads", rel(script), e.id),
            done: Done::Command(setup_cmd(script, &["prepare", &e.id, "--check"], &r)),
            action: Action::Setup { cmd: setup_cmd(script, &["prepare", &e.id], &r), reason: r, ask: None },
        });
    }

    let mut run = vec!["--repo".to_string(), repo.clone(), "run".into(), e.id.clone(), "--foreground".into()];
    for g in gpus {
        run.extend(["--gpu".to_string(), g.to_string()]);
    }
    let extra = recipes::run_args(e);
    if !extra.is_empty() {
        run.push("--".into());
        run.extend(extra.iter().map(|a| a.to_string()));
    }
    steps.push(Step {
        id: "run".into(),
        what: format!("synaptext run {} --foreground (every gate on)", e.id),
        done: Done::Recorded(state_file(&runs, &e.id)),
        action: Action::Run {
            cmd: Cmd { program: exe.display().to_string(), args: run, env: child.clone(), env_remove: vec![] },
            record_dirs: e.methods.iter().map(|m| paths.repo.join("results").join(&e.family).join(m)).collect(),
            state: state_file(&runs, &e.id),
        },
    });
    Ok(steps)
}

pub fn state_file(runs: &Path, id: &str) -> PathBuf {
    runs.join(STATE_DIR).join(format!("{id}.json"))
}

/// Where `measure` keeps its state under $SYNAPTEXT_RUNS: the run step's state file and the reason files of `setup.sh`
/// steps.
pub const STATE_DIR: &str = "_measure";
/// The same directory under the command's old name (`bench reproduce`). Moved once by [`migrate_state_dir`]; the move
/// goes with the `reproduce` alias before v0.1.0.
const OLD_STATE_DIR: &str = "_reproduce";

/// Moves `<runs>/_reproduce/` to `<runs>/_measure/` when only the old one exists, so an experiment started under the
/// old name resumes where it stopped. Returns the line to log when it moved the directory. When both exist, the new
/// one is used and the old one is left as it is.
pub fn migrate_state_dir(runs: &Path) -> Result<Option<String>> {
    let (old, new) = (runs.join(OLD_STATE_DIR), runs.join(STATE_DIR));
    if !old.is_dir() || new.symlink_metadata().is_ok() {
        return Ok(None);
    }
    std::fs::rename(&old, &new).with_context(|| format!("moving {} to {}", old.display(), new.display()))?;
    Ok(Some(format!("moved {} to {} (`reproduce` is now `measure`)", old.display(), new.display())))
}

/// Everything a step does to the machine.
pub trait Host {
    /// Runs `cmd` with its output shown (on stderr in JSON mode); its exit code (-1 when a signal ended it).
    fn run(&mut self, cmd: &Cmd) -> Result<i32>;
    /// Runs `cmd` quietly; (exit 0, stdout and stderr).
    fn capture(&mut self, cmd: &Cmd) -> Result<(bool, String)>;
    fn manifest_complete(&self, dataset: &str) -> bool;
    fn exists(&self, p: &Path) -> bool;
    fn make_workspace(&mut self, dirs: &[PathBuf], touch: &[PathBuf]) -> Result<()>;
    /// Non-smoke records (`*.json`) in these directories.
    fn records(&self, dirs: &[PathBuf]) -> BTreeSet<PathBuf>;
    fn read(&self, p: &Path) -> Option<String>;
    fn write(&mut self, p: &Path, text: &str) -> Result<()>;
    /// Asks a yes/no question; None when nobody can be asked (no terminal, or --json).
    fn confirm(&mut self, question: &str) -> Option<bool>;
    /// A progress message (stderr).
    fn say(&mut self, msg: &str);
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepResult {
    pub id: String,
    pub what: String,
    /// already_done | done | failed | needs_confirmation | cannot_run_here | not_reached
    pub status: &'static str,
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub steps: Vec<StepResult>,
    /// At a stop for confirmation (exit 4): the datasets the `--yes` after it downloads, each with its licence, size
    /// and destination.
    pub downloads: Vec<Value>,
    /// Records of the run (new ones, or those a previous invocation wrote).
    pub records: Vec<PathBuf>,
    pub code: i32,
}

fn recorded(host: &dyn Host, state: &Path) -> Option<Vec<PathBuf>> {
    let v: Value = serde_json::from_str(&host.read(state)?).ok()?;
    let recs: Vec<PathBuf> = v["records"].as_array()?.iter().filter_map(|r| r.as_str().map(PathBuf::from)).collect();
    (!recs.is_empty() && recs.iter().all(|r| host.exists(r))).then_some(recs)
}

pub fn is_done(host: &mut dyn Host, d: &Done) -> bool {
    match d {
        Done::Exist(ps) => ps.iter().all(|p| host.exists(p)),
        Done::Command(c) => host.capture(c).map(|(ok, _)| ok).unwrap_or(false),
        Done::Manifest(ds) => host.manifest_complete(ds),
        Done::Recorded(state) => recorded(host, state).is_some(),
    }
}

/// Per-file lines of a `synaptext fetch --dry-run` listing shown before the rest is summed up in one line.
const LISTING_FILES_SHOWN: usize = 3;

/// The lines of a `synaptext fetch <dataset> --dry-run` listing that `synaptext measure` shows: every line but the per-file
/// `plan` lines past the first few, which one line counts (a dataset of 150 files otherwise fills the screen twice,
/// once before the question and once under `--yes`, and pushes the question out of sight).
pub fn shown_listing(out: &str, dataset: &str) -> Vec<String> {
    let more = |n: usize| format!("... {n} more files (`synaptext fetch {dataset} --dry-run` lists every one)");
    let (mut shown, mut files, mut hidden) = (Vec::new(), 0usize, 0usize);
    for l in out.lines() {
        if l.starts_with("plan ") {
            files += 1;
            if files > LISTING_FILES_SHOWN {
                hidden += 1;
                continue;
            }
        } else if hidden > 0 {
            shown.push(more(hidden));
            hidden = 0;
        }
        shown.push(l.to_string());
    }
    if hidden > 0 {
        shown.push(more(hidden));
    }
    shown
}

/// "listed 150 files, 6.79 GB" from `synaptext fetch --dry-run` output, if present.
pub fn listed_size(out: &str) -> Option<String> {
    out.lines().find_map(|l| l.strip_prefix("listed ")).map(|s| s.trim().to_string())
}

enum Failure {
    Failed(String),
    /// The detail, and the datasets a `--yes` after this stop downloads (the JSON `downloads`).
    Confirm(String, Vec<Value>),
    /// A family `setup.sh` step exited 3: this machine cannot do it.
    Cannot(String),
}

/// Runs a command; without `reason` any exit but 0 is a failure. With `reason` (a family `setup.sh` step), the exit
/// codes of families/SETUP.md: 3 this machine cannot, 4 needs confirmation, 2 a usage error (a bug in bench or the
/// script, since bench builds the arguments); the reason is the line the script wrote to the file.
fn run_cmd(host: &mut dyn Host, c: &Cmd, reason: Option<&Path>) -> Result<(), Failure> {
    if let Some(r) = reason {
        host.write(r, "").map_err(|e| Failure::Failed(format!("{e:#}")))?;
    }
    host.say(&format!("$ {}", c.line()));
    let code = host.run(c).map_err(|e| Failure::Failed(format!("`{}`: {e:#}", c.line())))?;
    if code == 0 {
        return Ok(());
    }
    let Some(r) = reason else {
        return Err(Failure::Failed(format!("`{}` failed", c.line())));
    };
    let why = host.read(r).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let or = |d: &str| why.clone().unwrap_or_else(|| format!("`{}` exited {code}{d}", c.line()));
    Err(match code {
        3 => Failure::Cannot(or(" (this machine cannot do this step; see its output)")),
        4 => Failure::Confirm(or(" (a download needs SYNAPTEXT_YES=1)"), vec![]),
        2 => Failure::Failed(format!("`{}` exited 2 (usage), a bug in bench or the script: {}", c.line(), or(""))),
        _ => Failure::Failed(format!("`{}` failed (exit {code}; see its output)", c.line())),
    })
}

/// What one invocation remembers from step to step.
#[derive(Default)]
struct RunState {
    /// `setup.sh need` has run in this invocation.
    need_checked: bool,
    /// `synaptext fetch <d> --dry-run` output by dataset, from a successful listing. A question that names a later
    /// dataset uses it; a dataset's own step always lists afresh, since its disk verdict changes as the env is built
    /// and earlier datasets download.
    listings: BTreeMap<String, String>,
}

impl RunState {
    /// The dataset's listing for a question that names it as a later download: the kept one, or a new one.
    fn listing(&mut self, host: &mut dyn Host, d: &Download) -> Result<String, String> {
        if let Some(out) = self.listings.get(&d.dataset) {
            return Ok(out.clone());
        }
        self.list(host, d)
    }

    /// Lists the dataset now and keeps the output when the listing succeeds.
    fn list(&mut self, host: &mut dyn Host, d: &Download) -> Result<String, String> {
        self.listings.remove(&d.dataset);
        match host.capture(&d.preview) {
            Ok((true, out)) => {
                self.listings.insert(d.dataset.clone(), out.clone());
                Ok(out)
            }
            Ok((false, out)) => Err(format!("`{}` failed:\n{out}", d.preview.line())),
            Err(e) => Err(format!("`{}`: {e:#}", d.preview.line())),
        }
    }
}

fn act(
    host: &mut dyn Host,
    step: &Step,
    experiment: &str,
    yes: bool,
    st: &mut RunState,
    records: &mut Vec<PathBuf>,
) -> Result<(), Failure> {
    let failed = |m: String| Failure::Failed(m);
    match &step.action {
        Action::Workspace { dirs, touch } => host.make_workspace(dirs, touch).map_err(|e| failed(format!("{e:#}")))?,
        Action::Commands(cmds) => {
            for c in cmds {
                run_cmd(host, c, None)?;
            }
        }
        Action::Setup { cmd, reason, ask } => {
            if let Some(a) = ask {
                let line = check_need(host, &a.need)?;
                st.need_checked = true;
                if !yes {
                    let later = pending(host, st, &a.downloads);
                    let mut what = env_setup_question(line.as_ref(), &a.need, cmd);
                    if !later.is_empty() {
                        let names: Vec<String> = later.iter().map(Pending::line).collect();
                        what.push_str(&format!("; then it downloads the data: {}", names.join("; ")));
                    }
                    confirm(host, &what, later.iter().map(Pending::json).collect())?;
                }
            }
            run_cmd(host, cmd, Some(reason))?
        }
        Action::Fetch { download, fetch, reason, later, need } => {
            if let (Some(n), false) = (need, st.need_checked) {
                check_need(host, n)?;
                st.need_checked = true;
            }
            let Download { dataset, license, description, dest, .. } = download;
            host.say(&format!("dataset {dataset}: {description}"));
            host.say(&format!("  licence      {license}"));
            host.say(&format!("  destination  {}", dest.display()));
            let out = st.list(host, download).map_err(failed)?;
            for l in shown_listing(&out, dataset) {
                host.say(&format!("  | {l}"));
            }
            let size = listed_size(&out);
            if !yes {
                let mut what = format!(
                    "download {dataset} ({}; licence: {license}) into {}",
                    size.as_deref().unwrap_or("size in the listing above"),
                    dest.display()
                );
                let listed = size.map_or(Listed::NoSize, Listed::Size);
                let this = Pending { download: download.clone(), listed };
                let later = pending(host, st, later);
                if !later.is_empty() {
                    let names: Vec<String> = later.iter().map(Pending::line).collect();
                    what.push_str(&format!("; then the run downloads {}", names.join("; ")));
                }
                let all = std::iter::once(&this).chain(&later).map(Pending::json).collect();
                confirm(host, &what, all)?;
            }
            run_cmd(host, fetch, reason.as_deref())?;
        }
        Action::Run { cmd, record_dirs, state } => {
            let before = host.records(record_dirs);
            host.say(&format!("$ {}", cmd.line()));
            match host.run(cmd) {
                Ok(0) => {}
                Ok(_) => {
                    return Err(failed(format!(
                        "`{}` failed (a refused gate or a failed run; see its output)",
                        cmd.line()
                    )))
                }
                Err(e) => return Err(failed(format!("`{}`: {e:#}", cmd.line()))),
            }
            let new: Vec<PathBuf> = host.records(record_dirs).difference(&before).cloned().collect();
            if new.is_empty() {
                return Err(failed(format!(
                    "the run exited 0 but wrote no new record in {}",
                    record_dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
                )));
            }
            let doc = json!({
                "experiment": experiment,
                "records": new.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
                "written_by": "synaptext measure",
            });
            let text = serde_json::to_string_pretty(&doc).unwrap_or_default() + "\n";
            host.write(state, &text).map_err(|e| failed(format!("{e:#}")))?;
            *records = new;
        }
    }
    Ok(())
}

/// Asks before a step that downloads (the caller skips it under `--yes`); without a terminal (or with --json) it
/// stops with exit 4. `downloads` are the datasets the question names, for the JSON document.
fn confirm(host: &mut dyn Host, what: &str, downloads: Vec<Value>) -> Result<(), Failure> {
    match host.confirm(&format!("{what}?")) {
        Some(true) => Ok(()),
        Some(false) => Err(Failure::Confirm(format!("declined: {what}"), downloads)),
        None => Err(Failure::Confirm(
            format!("{what} needs confirmation: re-run with --yes (no prompt without a terminal or with --json)"),
            downloads,
        )),
    }
}

/// What `synaptext fetch <d> --dry-run` gave for a dataset.
enum Listed {
    /// "150 files, 6.79 GB".
    Size(String),
    NoSize,
    Failed,
}

/// A dataset still to download, as a question names it. Without a listed size the question quotes the dataset's
/// description, which names its size (a test checks every dataset of a family with a setup.sh).
struct Pending {
    download: Download,
    listed: Listed,
}

impl Pending {
    /// "zuco2 (36 files, 67.34 GB; licence CC BY 4.0; into /data/zuco2)".
    fn line(&self) -> String {
        let d = &self.download;
        let size = match &self.listed {
            Listed::Size(s) => s.clone(),
            Listed::NoSize => {
                format!("`{}` listed no size; the dataset file says: {}", d.preview.line(), d.description)
            }
            Listed::Failed => format!("`{}` failed; the dataset file says: {}", d.preview.line(), d.description),
        };
        format!("{} ({size}; licence {}; into {})", d.dataset, d.license, d.dest.display())
    }
    fn json(&self) -> Value {
        let d = &self.download;
        let (size, listing) = match &self.listed {
            Listed::Size(s) => (Some(s.as_str()), "ok"),
            Listed::NoSize => (None, "no_size"),
            Listed::Failed => (None, "failed"),
        };
        json!({"dataset": d.dataset, "license": d.license, "size": size, "listing": listing,
               "destination": d.dest, "description": d.description})
    }
}

/// The datasets of `ds` not yet downloaded, each with what its listing gave (listed only when a question is about to
/// be shown, so a run with `--yes` lists each dataset once, at its own step).
fn pending(host: &mut dyn Host, st: &mut RunState, ds: &[Download]) -> Vec<Pending> {
    let todo: Vec<&Download> = ds.iter().filter(|d| !host.manifest_complete(&d.dataset)).collect();
    let mut out = Vec::new();
    for d in todo {
        let listed = match st.listing(host, d) {
            Ok(l) => listed_size(&l).map_or(Listed::NoSize, Listed::Size),
            Err(_) => Listed::Failed,
        };
        out.push(Pending { download: d.clone(), listed });
    }
    out
}

/// Runs the family's `setup.sh need` (families/SETUP.md) and returns its JSON line. A tool it reports missing stops
/// the step with exit 3 before anything is asked, even under `--yes`, with the script's install hint (its reason
/// line; the file is cleared first, so an old line is never shown).
fn check_need(host: &mut dyn Host, need: &Need) -> Result<Option<Value>, Failure> {
    host.write(&need.reason, "").map_err(|e| Failure::Failed(format!("{e:#}")))?;
    let line = match host.capture(&need.cmd) {
        Ok((_, out)) => out.lines().find_map(|l| serde_json::from_str::<Value>(l.trim()).ok().filter(Value::is_object)),
        Err(_) => None,
    };
    if let Some(n) = &line {
        host.say(&format!("  | {n}"));
        if n["ok"] == json!(false) {
            let missing: Vec<&str> =
                n["missing_tools"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            let why = host.read(&need.reason).map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            return Err(Failure::Cannot(why.unwrap_or_else(|| {
                format!("missing on this machine: {} (`{}`)", missing.join(" "), need.cmd.line())
            })));
        }
    }
    Ok(line)
}

/// The question before a family's `setup.sh env` step, from `need`'s line: the envs, the disk the experiment's setup
/// writes in all (envs, weights, data, derived files) and the CUDA version; the caller adds the datasets still to
/// download.
fn env_setup_question(line: Option<&Value>, need: &Need, cmd: &Cmd) -> String {
    let mut q = format!("run `{}`: it downloads upstream code, Python packages and model weights", cmd.line());
    match line {
        None => q.push_str(&format!(" (`{}` gave no sizes)", need.cmd.line())),
        Some(n) => {
            let envs: Vec<&str> = n["envs"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
            if !envs.is_empty() {
                q.push_str(&format!(" and builds env {}", envs.join(", ")));
            }
            if let Some(gb) = n["disk_gb"].as_f64() {
                q.push_str(&format!("; the experiment's setup writes about {gb} GiB in all, data included"));
            }
            if let Some(c) = n["cuda_min"].as_str() {
                q.push_str(&format!("; its torch needs CUDA {c} or newer"));
            }
        }
    }
    q
}

/// Runs the steps in order, skipping those already done. Stops at the first failure (exit 1) or at a download that
/// needs confirmation (exit 4). Exit 1 also when the steps finished without a record of the run.
pub fn execute(host: &mut dyn Host, steps: &[Step], experiment: &str, yes: bool) -> Outcome {
    let mut out = execute_steps(host, steps, experiment, yes);
    if out.code == output::OK && out.records.is_empty() {
        out.code = output::ERROR;
    }
    out
}

/// [`execute`] without the record check, for steps that run nothing (`setup core`).
pub fn execute_steps(host: &mut dyn Host, steps: &[Step], experiment: &str, yes: bool) -> Outcome {
    let mut out = Outcome { steps: Vec::new(), downloads: Vec::new(), records: Vec::new(), code: output::OK };
    let mut st = RunState::default();
    let mut stopped = false;
    for step in steps {
        let mut r = StepResult { id: step.id.clone(), what: step.what.clone(), status: "not_reached", detail: None };
        if stopped {
            out.steps.push(r);
            continue;
        }
        if is_done(host, &step.done) {
            host.say(&format!("[{}] already done: {}", step.id, step.what));
            r.status = "already_done";
            if let Done::Recorded(state) = &step.done {
                out.records = recorded(host, state).unwrap_or_default();
            }
            out.steps.push(r);
            continue;
        }
        host.say(&format!("[{}] {}", step.id, step.what));
        match act(host, step, experiment, yes, &mut st, &mut out.records) {
            Ok(()) if is_done(host, &step.done) => r.status = "done",
            Ok(()) => {
                r.status = "failed";
                r.detail = Some("the step ran, but its check still fails".into());
            }
            Err(Failure::Failed(m)) => {
                r.status = "failed";
                r.detail = Some(m);
            }
            Err(Failure::Confirm(m, downloads)) => {
                r.status = "needs_confirmation";
                r.detail = Some(m);
                out.downloads = downloads;
            }
            Err(Failure::Cannot(m)) => {
                r.status = "cannot_run_here";
                r.detail = Some(m);
            }
        }
        match r.status {
            "done" => {}
            "needs_confirmation" => {
                out.code = output::NEEDS_CONFIRMATION;
                stopped = true;
            }
            "cannot_run_here" => {
                out.code = output::CANNOT_RUN_HERE;
                stopped = true;
            }
            _ => {
                out.code = output::ERROR;
                stopped = true;
            }
        }
        if let Some(d) = &r.detail {
            host.say(&format!("[{}] {}: {d}", step.id, r.status));
        }
        out.steps.push(r);
    }
    out
}

/// The real machine. With `json`, the output of the commands it runs goes to stderr.
pub struct RealHost<'a> {
    pub paths: &'a Paths,
    pub json: bool,
}

impl RealHost<'_> {
    fn command(&self, c: &Cmd) -> Command {
        let mut cmd = Command::new(&c.program);
        cmd.args(&c.args).current_dir(&self.paths.repo);
        for k in &c.env_remove {
            cmd.env_remove(k);
        }
        cmd.envs(c.env.iter().map(|(k, v)| (k, v)));
        cmd
    }
}

impl Host for RealHost<'_> {
    fn run(&mut self, c: &Cmd) -> Result<i32> {
        let mut cmd = self.command(c);
        if self.json {
            // Nothing but the JSON document may reach stdout.
            use std::os::fd::AsFd;
            let err = std::io::stderr().as_fd().try_clone_to_owned()?;
            cmd.stdout(Stdio::from(err));
        }
        Ok(cmd.status().with_context(|| format!("starting {}", c.program))?.code().unwrap_or(-1))
    }
    fn capture(&mut self, c: &Cmd) -> Result<(bool, String)> {
        let o = self.command(c).stdin(Stdio::null()).output().with_context(|| format!("starting {}", c.program))?;
        let mut s = String::from_utf8_lossy(&o.stdout).into_owned();
        s.push_str(&String::from_utf8_lossy(&o.stderr));
        Ok((o.status.success(), s))
    }
    fn manifest_complete(&self, dataset: &str) -> bool {
        crate::fetch::manifest::status(self.paths, dataset).is_ok_and(|s| s.complete())
    }
    fn exists(&self, p: &Path) -> bool {
        p.exists()
    }
    fn make_workspace(&mut self, dirs: &[PathBuf], touch: &[PathBuf]) -> Result<()> {
        for d in dirs {
            std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
        }
        for f in touch {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(f)
                .with_context(|| format!("creating {}", f.display()))?;
        }
        Ok(())
    }
    fn records(&self, dirs: &[PathBuf]) -> BTreeSet<PathBuf> {
        dirs.iter().flat_map(|d| crate::report::records_in(d)).collect()
    }
    fn read(&self, p: &Path) -> Option<String> {
        std::fs::read_to_string(p).ok()
    }
    fn write(&mut self, p: &Path, text: &str) -> Result<()> {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))
    }
    fn confirm(&mut self, question: &str) -> Option<bool> {
        if self.json || !std::io::stdin().is_terminal() {
            return None;
        }
        eprint!("{question} [y/N] ");
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).ok()?;
        Some(matches!(line.trim(), "y" | "Y" | "yes" | "Yes"))
    }
    fn say(&mut self, msg: &str) {
        eprintln!("{msg}");
    }
}

pub fn steps_json(o: &Outcome) -> Value {
    json!(o
        .steps
        .iter()
        .map(|s| json!({"id": s.id, "what": s.what, "status": s.status, "detail": s.detail}))
        .collect::<Vec<_>>())
}

/// `synaptext measure`. Returns the JSON document in both modes; in text mode the caller ignores it and this
/// prints the summary.
pub fn cmd(paths: &Paths, cfg: &Config, args: &Args) -> Result<Doc> {
    let examples = crate::zoo::example_ids(&paths.repo);
    if examples.contains(&args.experiment) {
        bail!(
            "{} is an example card (a baseline of the bench, not a published method): it is never measured and never \
             enters results/; run it with `synaptext dev new <dir> --from {}` on a local protocol",
            args.experiment,
            args.experiment
        );
    }
    let e = cfg.experiment(&args.experiment)?;
    if let Some(m) = e.methods.iter().find(|m| examples.contains(m)) {
        bail!("{} lists the example card {m}: an example card is never measured (synaptext check)", e.id);
    }
    eprintln!("synaptext measure {}: {}", e.id, e.title);
    paths.announce();

    let facts = doctor::Facts::probe(paths, cfg);
    let a = doctor::assess(cfg, e.module_file(paths).is_file(), e, &facts);
    let support = a.measure.clone();
    let refuse = |why: String| -> Result<Doc> {
        Ok(Doc {
            value: json!({
                "command": "measure", "ok": false, "experiment": e.id, "exit_code": output::CANNOT_RUN_HERE,
                "error": why, "assessment": a.to_json(), "steps": [], "downloads": [], "records": [],
                "report": Value::Null, "estimate": Value::Null,
            }),
            code: output::CANNOT_RUN_HERE,
        })
    };
    if let Support::NotWired(why) = &support {
        return finish(args, refuse(format!("`synaptext measure` does not support {} yet: {why}", e.id))?);
    }
    if !a.runnable() {
        return finish(args, refuse(format!("this machine cannot run {}: {}", e.id, a.blockers.join("; ")))?);
    }
    if e.gpus as usize != args.gpus.len() {
        bail!(
            "{} needs {} GPU(s): name the card(s) with --gpu N (`synaptext doctor` lists cards with enough memory)",
            e.id,
            e.gpus
        );
    }
    for w in &a.warnings {
        eprintln!("note: {w}");
    }
    let estimate = run_estimate(paths, cfg, e, &facts, &args.gpus)?;
    if let Some(est) = &estimate {
        eprintln!("note: {}", est.text());
    }

    if let Some(line) = migrate_state_dir(&paths.runs()?)? {
        eprintln!("{line}");
    }
    let exe = std::env::current_exe().context("locating the bench executable")?;
    let steps = plan(paths, cfg, e, &args.gpus, &exe)?;
    let mut host = RealHost { paths, json: args.json };
    let o = execute(&mut host, &steps, &e.id, args.yes);

    let rep = report_json::build(paths, cfg)?;
    let report = report_json::report_value(paths, rep.as_ref(), Some(&e.id))?;
    let records: Vec<String> = o.records.iter().map(|p| p.display().to_string()).collect();
    let mut error = o.steps.iter().find_map(|s| s.detail.clone().filter(|_| s.status != "done"));
    // At a stop for confirmation, the time the run then takes belongs to the question.
    if let (Some(err), Some(est), output::NEEDS_CONFIRMATION) = (&mut error, &estimate, o.code) {
        err.push_str(&format!("; then the {}", est.text()));
    }
    let doc = Doc {
        value: json!({
            "command": "measure",
            "ok": o.code == output::OK,
            "experiment": e.id,
            "exit_code": o.code,
            "error": if o.code == output::OK { None } else { error.or(Some("no record".into())) },
            "assessment": a.to_json(),
            "steps": steps_json(&o),
            "downloads": o.downloads,
            "records": records,
            "report": report,
            "estimate": estimate.as_ref().map(estimate::Estimate::json),
        }),
        code: o.code,
    };
    finish(args, doc)
}

/// The run-time estimate of `e` from its committed records (measure/estimate.rs), matched on the model of the first
/// card named with `--gpu` when nvidia-smi gave one.
fn run_estimate(
    paths: &Paths,
    cfg: &Config,
    e: &Experiment,
    facts: &doctor::Facts,
    gpus: &[u32],
) -> Result<Option<estimate::Estimate>> {
    let Some(rep) = report_json::build(paths, cfg)? else { return Ok(None) };
    let runs: BTreeSet<(String, String, String)> = rep
        .rows
        .iter()
        .filter(|r| r.experiment.as_deref() == Some(e.id.as_str()))
        .flat_map(|r| r.runs.iter().map(|run| (r.target.family.clone(), r.target.method.clone(), run.run_id.clone())))
        .collect();
    let card = gpus.first().and_then(|i| facts.gpus.iter().flatten().find(|g| g.index == *i)).map(|g| g.name.as_str());
    Ok(estimate::estimate(estimate::timed(&paths.repo, &runs), e.gpus, card))
}

/// In text mode, prints the summary and turns the code into an error; in JSON mode returns the document.
fn finish(args: &Args, doc: Doc) -> Result<Doc> {
    if args.json {
        return Ok(doc);
    }
    print!("{}", render_text(&doc.value));
    if doc.code != output::OK {
        let msg = doc.value["error"].as_str().unwrap_or("measure did not finish").to_string();
        return Err(output::coded(doc.code, msg));
    }
    Ok(doc)
}

/// The text summary: steps, records, and the experiment's measured-vs-published rows.
pub fn render_text(v: &Value) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "measure {}", v["experiment"].as_str().unwrap_or("?"));
    for st in v["steps"].as_array().into_iter().flatten() {
        let _ = writeln!(s, "  {:<18} {}", st["status"].as_str().unwrap_or(""), st["id"].as_str().unwrap_or(""));
    }
    for r in v["records"].as_array().into_iter().flatten() {
        let _ = writeln!(s, "  record             {}", r.as_str().unwrap_or(""));
    }
    let rows = v["report"]["rows"].as_array().cloned().unwrap_or_default();
    if !rows.is_empty() {
        let _ = writeln!(s, "\nPublished vs. measured ({} targets)", rows.len());
        // The rows come from every record under results/, the committed ones included: after a stop they are not
        // this machine's, and the run column says which record each row uses.
        let wrote = v["records"].as_array().is_some_and(|r| !r.is_empty());
        let _ = writeln!(
            s,
            "  from the records under results/ ({}); the run column names the record of each row",
            if wrote { "the latest per target, the one written now included" } else { "this call wrote none" }
        );
        let _ = writeln!(
            s,
            "  {:<44} {:>10} {:>10} {:>9} {:>6}  {:<17} run",
            "target", "published", "measured", "gap", "tol", "state"
        );
        let num = |x: &Value| if x.is_null() { "—".to_string() } else { x.to_string() };
        for r in rows {
            let _ = writeln!(
                s,
                "  {:<44} {:>10} {:>10} {:>9} {:>6}  {:<17} {}",
                r["target_id"].as_str().unwrap_or(""),
                num(&r["published"]),
                num(&r["measured"]),
                num(&r["gap"]),
                num(&r["tolerance"]),
                r["state"].as_str().unwrap_or(""),
                r["run_id"].as_str().unwrap_or("—")
            );
        }
        let _ = writeln!(s, "  gap in percentage points, or counts for count targets; tol = tolerance");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn listing_shows_the_first_files_and_counts_the_rest() {
        let mut out = String::from("listed 6 files, 1.00 GB\n");
        for i in 0..6 {
            out.push_str(&format!("plan          sub-{i}/eeg.fif  10 MB md5; fetch\n"));
        }
        out.push_str("plan: 6 files, 60 MB; present 0\ndisk: fits\n");
        let shown = shown_listing(&out, "ds");
        assert_eq!(shown.len(), 1 + 3 + 1 + 2, "{shown:#?}");
        assert!(shown[3].contains("sub-2/"));
        assert_eq!(shown[4], "... 3 more files (`synaptext fetch ds --dry-run` lists every one)");
        assert!(shown[5].starts_with("plan: 6 files"));
        // A listing that ends with the files still counts them; a short one is shown whole.
        let cut: String = out.lines().take(7).map(|l| format!("{l}\n")).collect();
        assert_eq!(
            shown_listing(&cut, "ds").last().unwrap(),
            "... 3 more files (`synaptext fetch ds --dry-run` lists every one)"
        );
        let short: String = out.lines().take(3).map(|l| format!("{l}\n")).collect();
        assert_eq!(shown_listing(&short, "ds"), short.lines().collect::<Vec<_>>());
    }

    /// A machine where nothing happens: commands and checks answer from tables.
    #[derive(Default)]
    struct Fake {
        files: BTreeSet<PathBuf>,
        texts: BTreeMap<PathBuf, String>,
        complete: BTreeSet<String>,
        /// Programs whose capture (the done check) succeeds.
        ok_checks: BTreeSet<String>,
        /// Programs whose run fails.
        failing: BTreeSet<String>,
        /// A family `setup.sh` step (its first two arguments, e.g. "data zuco1") -> exit code and reason line.
        setup_exit: BTreeMap<String, (i32, String)>,
        /// Family `setup.sh` steps whose `--check` passes (e.g. "env E2.2").
        setup_done: BTreeSet<String>,
        answer: Option<bool>,
        ran: Vec<String>,
        /// What a successful `run` of a `bench ... run` command writes.
        run_writes: Option<PathBuf>,
        /// What a successful `bench ... fetch` completes.
        fetch_completes: Option<String>,
        /// What a successful env build makes pass.
        build_makes_ok: Option<String>,
        /// A tool `setup.sh need` reports missing (its JSON line says ok false, its reason line names the tool).
        need_missing: Option<String>,
        /// With `need_missing`: the script writes no reason line.
        need_writes_no_reason: bool,
        /// Datasets whose `synaptext fetch --dry-run` fails.
        listing_fails: BTreeSet<String>,
        /// Datasets whose first `synaptext fetch --dry-run` fails (the next one succeeds).
        listing_fails_once: BTreeSet<String>,
        /// The questions asked.
        asked: Vec<String>,
    }

    impl Host for Fake {
        fn run(&mut self, c: &Cmd) -> Result<i32> {
            self.ran.push(c.line());
            if self.failing.contains(&c.program) {
                return Ok(1);
            }
            if let Some(step) = setup_step(c) {
                if let Some((code, why)) = self.setup_exit.get(&step) {
                    let r = c.env.iter().find(|(k, _)| k == "SYNAPTEXT_REASON_FILE").expect("reason file");
                    self.texts.insert(PathBuf::from(&r.1), format!("{why}\n"));
                    return Ok(*code);
                }
                if let Some(ds) = step.strip_prefix("data ") {
                    assert!(c.env.contains(&("SYNAPTEXT_YES".into(), "1".into())), "data runs only once approved");
                    self.complete.insert(ds.to_string());
                } else {
                    self.setup_done.insert(step);
                }
                return Ok(0);
            }
            if c.args.iter().any(|a| a == "run") {
                if let Some(p) = &self.run_writes {
                    self.files.insert(p.clone());
                }
            }
            if c.args.iter().any(|a| a == "fetch") {
                if let Some(d) = &self.fetch_completes {
                    self.complete.insert(d.clone());
                }
            }
            if c.program == "uv" {
                if let Some(p) = &self.build_makes_ok {
                    self.ok_checks.insert(p.clone());
                }
            }
            Ok(0)
        }
        fn capture(&mut self, c: &Cmd) -> Result<(bool, String)> {
            if c.args.iter().any(|a| a == "--dry-run") {
                self.ran.push(format!("capture {}", c.args[c.args.len() - 2]));
                if c.args.iter().any(|a| self.listing_fails.contains(a)) {
                    return Ok((false, "error: listing failed\n".into()));
                }
                let once = c.args.iter().find(|a| self.listing_fails_once.contains(*a)).cloned();
                if let Some(d) = once {
                    self.listing_fails_once.remove(&d);
                    return Ok((false, "error: listing failed\n".into()));
                }
                return Ok((true, "synaptext fetch ds (dry run)\nlisted 150 files, 6.79 GB\n".into()));
            }
            if let Some(step) = setup_step(c).filter(|s| s.starts_with("need ")) {
                self.ran.push(format!("capture {step}"));
                if let Some(t) = &self.need_missing {
                    let r = c.env.iter().find(|(k, _)| k == "SYNAPTEXT_REASON_FILE").expect("reason file");
                    if !self.need_writes_no_reason {
                        self.texts.insert(PathBuf::from(&r.1), format!("missing on this machine: {t}. Install it\n"));
                    }
                    let line = format!(r#"{{"envs":["reading_eeg_wang"],"missing_tools":["{t}"],"ok":false}}"#);
                    return Ok((false, line));
                }
                let need = concat!(
                    r#"{"family":"reading_eeg","experiment":"E1.1","envs":["reading_eeg_wang"],"datasets":["ds"],"#,
                    r#""disk_gb":48,"cuda_min":"11.1","ok":true}"#
                );
                return Ok((true, format!("progress on stderr\n{need}\n")));
            }
            if let Some(step) = setup_step(c) {
                assert_eq!(c.args.last().map(String::as_str), Some("--check"));
                return Ok((self.setup_done.contains(&step), String::new()));
            }
            Ok((self.ok_checks.contains(&c.program), String::new()))
        }
        fn manifest_complete(&self, d: &str) -> bool {
            self.complete.contains(d)
        }
        fn exists(&self, p: &Path) -> bool {
            self.files.contains(p) || self.texts.contains_key(p)
        }
        fn make_workspace(&mut self, dirs: &[PathBuf], touch: &[PathBuf]) -> Result<()> {
            self.files.extend(dirs.iter().chain(touch).cloned());
            Ok(())
        }
        fn records(&self, dirs: &[PathBuf]) -> BTreeSet<PathBuf> {
            self.files.iter().filter(|f| dirs.iter().any(|d| f.parent() == Some(d.as_path()))).cloned().collect()
        }
        fn read(&self, p: &Path) -> Option<String> {
            self.texts.get(p).cloned()
        }
        fn write(&mut self, p: &Path, text: &str) -> Result<()> {
            self.texts.insert(p.to_path_buf(), text.into());
            Ok(())
        }
        fn confirm(&mut self, q: &str) -> Option<bool> {
            self.asked.push(q.to_string());
            self.answer
        }
        fn say(&mut self, _m: &str) {}
    }

    /// "env E2.2" for `bash .../setup.sh env E2.2 [--check]`.
    fn setup_step(c: &Cmd) -> Option<String> {
        (c.program == "bash" && c.args.first().is_some_and(|a| a.ends_with("/setup.sh")))
            .then(|| c.args[1..3].join(" "))
    }

    const EXPS: &str = "[[experiment]]\nid = \"E1.1\"\ntitle = \"t\"\nname = \"t\"\nfamily = \"inner_speech_eeg\"\nenv = \"core\"\n\
        module = \"families.fam.run\"\nprocs = 1\ndatasets = [\"ds\"]\nmethods = [\"m\"]\ntolerance_points = 0.5\nstatus = \"done\"\n";
    const DS: &str = "name = \"ds\"\ndescription = \"d, 6.8 GB\"\nlicense = \"CC0\"\ndest = \"ds\"\n\
                      [[source]]\nkind = \"s3\"\nbucket_url = \"https://x\"\nprefix = \"p/\"\n";

    fn setup() -> (crate::report::testutil::Fixture, Vec<Step>, PathBuf) {
        let f = crate::report::testutil::fixture(EXPS, &[("ds", DS)]);
        let e = f.cfg.experiment("E1.1").unwrap().clone();
        let steps = plan(&f.paths, &f.cfg, &e, &[], Path::new("/bin/synaptext")).unwrap();
        let record = f.paths.repo.join("results/inner_speech_eeg/m/20261209T000000Z-h1.json");
        (f, steps, record)
    }

    #[test]
    fn plan_has_workspace_env_data_and_run_steps_with_official_sources() {
        let (f, steps, _) = setup();
        let ids: Vec<&str> = steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["workspace", "env:core", "data:ds", "run"]);
        let Action::Commands(build) = &steps[1].action else { panic!() };
        assert_eq!(build.len(), 2, "venv, then install");
        assert!(build[0].line().starts_with("uv venv --python 3.11 "), "{}", build[0].line());
        assert!(build[1].line().contains("--index-url https://pypi.org/simple -r "), "{}", build[1].line());
        assert!(build[1].env_remove.contains(&"UV_PYTHON_INSTALL_MIRROR".to_string()));
        assert!(build[1].env_remove.contains(&"PIP_INDEX_URL".to_string()));
        let Action::Fetch { download, fetch, later, .. } = &steps[2].action else { panic!() };
        assert!(download.preview.line().ends_with("fetch ds --dry-run"));
        assert!(fetch.line().ends_with("fetch ds"));
        assert_eq!(download.license, "CC0");
        assert!(later.is_empty(), "ds is the only dataset");
        assert!(fetch.env.contains(&("SYNAPTEXT_PROFILE".into(), "site".into())), "the child sees the same profile");
        let Action::Run { cmd, record_dirs, state } = &steps[3].action else { panic!() };
        assert!(cmd.line().ends_with("run E1.1 --foreground"), "{}", cmd.line());
        assert_eq!(record_dirs, &[f.paths.repo.join("results/inner_speech_eeg/m")]);
        assert!(state.ends_with("runs/_measure/E1.1.json"));
        let gpu = plan(&f.paths, &f.cfg, f.cfg.experiment("E1.1").unwrap(), &[3], Path::new("/b")).unwrap();
        let Action::Run { cmd, .. } = &gpu[3].action else { panic!() };
        assert!(cmd.line().ends_with("--foreground --gpu 3"));
    }

    fn fake(record: &Path) -> Fake {
        Fake {
            run_writes: Some(record.to_path_buf()),
            fetch_completes: Some("ds".into()),
            build_makes_ok: Some(String::new()),
            ..Default::default()
        }
    }

    #[test]
    fn a_download_without_yes_and_without_a_terminal_stops_with_code_4() {
        let (_f, steps, record) = setup();
        let mut h = fake(&record);
        let py = match &steps[1].done {
            Done::Command(c) => c.program.clone(),
            _ => panic!(),
        };
        h.build_makes_ok = Some(py);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 4);
        let st: Vec<&str> = o.steps.iter().map(|s| s.status).collect();
        assert_eq!(st, ["done", "done", "needs_confirmation", "not_reached"]);
        assert!(
            o.steps[2].detail.as_deref().unwrap().contains("6.79 GB")
                && o.steps[2].detail.as_deref().unwrap().contains("CC0")
        );
        assert!(!h.ran.iter().any(|c| c.ends_with("fetch ds")), "nothing downloaded: {:?}", h.ran);
        h.answer = Some(false);
        assert_eq!(execute(&mut h, &steps, "E1.1", false).code, 4, "declined");
    }

    /// A run that finished under the old name (`_reproduce/`) is found after the move: its run step is done, so
    /// `measure` resumes after it. The directory moves once, and never over an existing `_measure/`.
    #[test]
    fn the_old_state_directory_moves_once_and_a_finished_run_stays_done() {
        let (f, steps, record) = setup();
        let runs = f.paths.runs().unwrap();
        let Done::Recorded(state) = &steps[3].done else { panic!("the run step is done by its state file") };
        std::fs::create_dir_all(record.parent().unwrap()).unwrap();
        std::fs::write(&record, "{}").unwrap();
        let old = runs.join("_reproduce");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("E1.1.json"), json!({"experiment": "E1.1", "records": [record]}).to_string()).unwrap();
        std::fs::write(old.join("E1.1.env.reason"), "needs a GPU\n").unwrap();
        let mut host = RealHost { paths: &f.paths, json: true };
        assert!(!is_done(&mut host, &steps[3].done), "the plan reads _measure/ only");

        let line = migrate_state_dir(&runs).unwrap().expect("the old directory is moved");
        assert!(line.contains("_reproduce") && line.contains("_measure"), "{line}");
        assert!(!old.exists());
        assert!(state.starts_with(runs.join("_measure")) && state.is_file());
        assert!(runs.join("_measure/E1.1.env.reason").is_file(), "the whole directory moves");
        assert!(is_done(&mut host, &steps[3].done), "the finished run is found after the move");
        assert_eq!(recorded(&host, state), Some(vec![record]));

        assert_eq!(migrate_state_dir(&runs).unwrap(), None, "a second call moves and logs nothing");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::write(old.join("E1.1.json"), "stale").unwrap();
        assert_eq!(migrate_state_dir(&runs).unwrap(), None, "never over an existing _measure/");
        assert!(old.join("E1.1.json").is_file() && is_done(&mut host, &steps[3].done));
    }

    #[test]
    fn full_run_then_resume_skips_every_finished_step() {
        let (_f, steps, record) = setup();
        let mut h = fake(&record);
        let py = match &steps[1].done {
            Done::Command(c) => c.program.clone(),
            _ => panic!(),
        };
        h.build_makes_ok = Some(py);
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 0, "{o:?}");
        assert_eq!(o.records, vec![record.clone()]);
        assert!(o.steps.iter().all(|s| s.status == "done"), "{o:?}");
        let n = h.ran.len();
        assert!(h.ran.iter().any(|c| c.ends_with("run E1.1 --foreground")));

        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 0);
        assert!(o.steps.iter().all(|s| s.status == "already_done"), "{o:?}");
        assert_eq!(o.records, vec![record]);
        assert_eq!(h.ran.len(), n, "nothing ran the second time");
    }

    #[test]
    fn a_failed_build_or_a_run_without_a_record_fails_with_code_1() {
        let (_f, steps, record) = setup();
        let mut h = fake(&record);
        h.failing.insert("uv".into());
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 1);
        assert_eq!(o.steps[1].status, "failed");
        assert_eq!(o.steps[2].status, "not_reached");

        let mut h = fake(&record);
        let py = match &steps[1].done {
            Done::Command(c) => c.program.clone(),
            _ => panic!(),
        };
        h.build_makes_ok = Some(py);
        h.run_writes = None;
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 1);
        assert!(o.steps[3].detail.as_deref().unwrap().contains("wrote no new record"), "{o:?}");
    }

    #[test]
    fn text_summary_shows_steps_and_rows() {
        let v = json!({
            "experiment": "E1.1",
            "steps": [{"id": "run", "status": "done"}],
            "records": ["/r/results/x.json"],
            "report": {"summary": {"within_tolerance": 1, "outside_tolerance": 1, "total": 2}, "rows": [
                {"target_id": "a", "published": 0.252, "measured": 0.2516, "gap": -0.04, "tolerance": 0.5,
                 "state": "within_tolerance", "run_id": "20261209T000000Z-h1"},
                {"target_id": "b", "published": 0.295, "measured": 0.3758, "gap": 8.08, "tolerance": 1,
                 "state": "outside_tolerance", "run_id": "20261209T000000Z-h4"}]},
        });
        let t = render_text(&v);
        assert!(t.contains("  done               run"), "{t}");
        assert!(t.contains("     0.252     0.2516     -0.04    0.5  within_tolerance  20261209T000000Z-h1"), "{t}");
        assert!(t.contains("     0.295     0.3758      8.08      1  outside_tolerance 20261209T000000Z-h4"), "{t}");
        // The longest state id still leaves the run column under its header.
        let run = t.lines().find(|l| l.contains("  target ")).and_then(|l| l.rfind("run"));
        for id in ["20261209T000000Z-h1", "20261209T000000Z-h4"] {
            assert_eq!(t.lines().find(|l| l.contains(id)).and_then(|l| l.find(id)), run, "{t}");
        }
        // Each row carries its state; the summary line gives no count by state.
        assert!(t.contains("\n  gap in percentage points, or counts for count targets; tol = tolerance\n"), "{t}");
        assert!(!t.contains(" of 2 "), "{t}");
        // The table says where its rows come from, and whether this call wrote a record (after a stop it did not).
        assert!(t.contains("from the records under results/ (the latest per target, the one written now"), "{t}");
        let stopped = render_text(&json!({"experiment": "E1.1", "records": [], "report": v["report"]}));
        assert!(stopped.contains("from the records under results/ (this call wrote none)"), "{stopped}");
        assert_eq!(listed_size("x\nlisted 150 files, 6.79 GB\n").as_deref(), Some("150 files, 6.79 GB"));
    }

    /// A repository whose reading-EEG family has a setup.sh (only its existence matters: the fake host answers for
    /// it), with E1.1 moved into it as a GPU experiment.
    fn family_setup() -> (crate::report::testutil::Fixture, Vec<Step>, PathBuf) {
        family_setup_with(&[("ds", DS)])
    }

    /// `family_setup` with these datasets, all of them E1.1's, in this order.
    fn family_setup_with(datasets: &[(&str, &str)]) -> (crate::report::testutil::Fixture, Vec<Step>, PathBuf) {
        let names: Vec<String> = datasets.iter().map(|(n, _)| format!("{n:?}")).collect();
        let exps = EXPS
            .replace("inner_speech_eeg", "reading_eeg")
            .replace("env = \"core\"", "env = \"core\"\ngpus = 1")
            .replace("datasets = [\"ds\"]", &format!("datasets = [{}]", names.join(", ")));
        let f = crate::report::testutil::fixture(&exps, datasets);
        let script = f.paths.repo.join("families/reading_eeg/setup.sh");
        std::fs::create_dir_all(script.parent().unwrap()).unwrap();
        std::fs::write(&script, "exit 1\n").unwrap();
        let e = f.cfg.experiment("E1.1").unwrap().clone();
        let steps = plan(&f.paths, &f.cfg, &e, &[0], Path::new("/bin/synaptext")).unwrap();
        let record = f.paths.repo.join("results/reading_eeg/m/20261209T000000Z-h1.json");
        (f, steps, record)
    }

    fn env_of<'a>(c: &'a Cmd, k: &str) -> Option<&'a str> {
        c.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str())
    }

    #[test]
    fn a_family_with_setup_sh_gets_its_env_data_and_prepare_steps() {
        let (f, steps, _) = family_setup();
        let ids: Vec<&str> = steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["workspace", "env:core", "setup:env", "data:ds", "setup:prepare", "run"]);
        let script = f.paths.repo.join("families/reading_eeg/setup.sh").display().to_string();
        let Done::Command(check) = &steps[2].done else { panic!() };
        assert_eq!(check.line(), format!("bash {script} env E1.1 --check"));
        let Action::Setup { cmd, reason, ask } = &steps[2].action else { panic!() };
        assert_eq!(cmd.line(), format!("bash {script} env E1.1"));
        assert_eq!(ask.as_ref().map(|a| a.need.cmd.line()), Some(format!("bash {script} need E1.1")), "env asks first");
        let names: Vec<&str> = ask.as_ref().unwrap().downloads.iter().map(|d| d.dataset.as_str()).collect();
        assert_eq!(names, ["ds"], "the env question lists the datasets the --yes after it covers");
        assert!(reason.ends_with("runs/_measure/E1.1.env.reason"), "{reason:?}");
        for (k, v) in [
            ("SYNAPTEXT_BIN", "/bin/synaptext"),
            ("SYNAPTEXT_MIN_FREE_GB", "1"),
            ("SYNAPTEXT_JOBS", "4"),
            ("SYNAPTEXT_PROFILE", "site"),
        ] {
            assert_eq!(env_of(cmd, k), Some(v), "{k}: {:?}", cmd.env);
            // The family scripts of older branches read the older names until they are removed (env.rs).
            for old in &crate::env::names(k)[1..] {
                assert_eq!(env_of(cmd, old), Some(v), "{old}: {:?}", cmd.env);
            }
        }
        assert_eq!(env_of(cmd, "SYNAPTEXT_REASON_FILE"), Some(reason.to_str().unwrap()));
        assert_eq!(env_of(cmd, "BENCH_REASON_FILE"), Some(reason.to_str().unwrap()));
        assert!(env_of(cmd, "SYNAPTEXT_ROOT").is_some_and(|r| r.ends_with("/root")));
        assert_eq!(env_of(cmd, "SYNAPTEXT_YES"), None, "only the approved download gets SYNAPTEXT_YES");

        let Action::Fetch { fetch, download, reason, .. } = &steps[3].action else { panic!() };
        assert_eq!(fetch.line(), format!("bash {script} data ds"));
        assert_eq!(env_of(fetch, "SYNAPTEXT_YES"), Some("1"));
        assert!(reason.as_ref().unwrap().ends_with("runs/_measure/E1.1.data-ds.reason"));
        assert!(download.preview.line().ends_with("fetch ds --dry-run"), "the size comes from the listing");
        assert_eq!(download.license, "CC0");
        assert_eq!(steps[3].done, Done::Manifest("ds".into()), "done when bench's data gate would pass");

        let Done::Command(check) = &steps[4].done else { panic!() };
        assert_eq!(check.line(), format!("bash {script} prepare E1.1 --check"));
        assert!(matches!(&steps[4].action, Action::Setup { ask: None, .. }), "prepare downloads nothing to ask about");
        let Action::Run { cmd, .. } = &steps[5].action else { panic!() };
        assert!(cmd.line().ends_with("run E1.1 --foreground --gpu 0 -- --device cuda"), "{}", cmd.line());
    }

    fn family_fake(steps: &[Step], record: &Path) -> Fake {
        let mut h = fake(record);
        let Done::Command(c) = &steps[1].done else { panic!() };
        h.ok_checks.insert(c.program.clone());
        h
    }

    #[test]
    fn a_family_setup_runs_in_order_then_resumes_with_nothing_to_do() {
        let (_f, steps, record) = family_setup();
        let mut h = family_fake(&steps, &record);
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 0, "{o:?}");
        let setup: Vec<String> = h
            .ran
            .iter()
            .filter(|c| c.starts_with("bash "))
            .map(|c| c.split_whitespace().skip(2).collect::<Vec<_>>().join(" "))
            .collect();
        assert_eq!(setup, ["env E1.1", "data ds", "prepare E1.1"]);
        assert_eq!(o.records, vec![record]);
        let n = h.ran.len();
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 0);
        assert!(o.steps.iter().all(|s| s.status == "already_done"), "{o:?}");
        assert_eq!(h.ran.len(), n, "the --check answers skip every setup step");
    }

    #[test]
    fn setup_exit_codes_map_to_measure_codes_with_the_reason_line() {
        let (_f, steps, record) = family_setup();
        let run = |step: &str, code: i32| {
            let mut h = family_fake(&steps, &record);
            h.setup_exit.insert(step.into(), (code, format!("why {code}")));
            let o = execute(&mut h, &steps, "E1.1", true);
            let at = o.steps.iter().position(|s| s.status != "done" && s.status != "already_done").unwrap();
            (
                o.code,
                o.steps[at].id.clone(),
                o.steps[at].status,
                o.steps[at].detail.clone().unwrap(),
                o.steps[at + 1].status,
            )
        };
        let (code, id, st, why, next) = run("env E1.1", 3);
        assert_eq!((code, id.as_str(), st, next), (3, "setup:env", "cannot_run_here", "not_reached"));
        assert_eq!(why, "why 3", "the script's line, as agents get it");
        let (code, id, st, why, _) = run("data ds", 4);
        assert_eq!((code, id.as_str(), st, why.as_str()), (4, "data:ds", "needs_confirmation", "why 4"));
        let (code, id, st, why, _) = run("prepare E1.1", 2);
        assert_eq!((code, id.as_str(), st), (1, "setup:prepare", "failed"));
        assert!(why.contains("exited 2 (usage), a bug in bench or the script: why 2"), "{why}");
        let (code, _, st, why, _) = run("prepare E1.1", 1);
        assert_eq!((code, st), (1, "failed"));
        assert!(why.contains("failed (exit 1; see its output)"), "{why}");
    }

    #[test]
    fn a_stale_reason_line_is_not_reported_for_a_plain_failure() {
        let (_f, steps, record) = family_setup();
        let mut h = family_fake(&steps, &record);
        let Action::Setup { reason, .. } = &steps[2].action else { panic!() };
        h.texts.insert(reason.clone(), "an old reason\n".into());
        h.failing.insert("bash".into());
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 1);
        assert!(!o.steps[2].detail.as_deref().unwrap().contains("old reason"), "{o:?}");
    }

    #[test]
    fn the_family_env_step_asks_before_it_downloads_with_the_need_line() {
        let (_f, steps, record) = family_setup();
        let mut h = family_fake(&steps, &record);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 4, "{o:?}");
        assert_eq!((o.steps[2].id.as_str(), o.steps[2].status), ("setup:env", "needs_confirmation"));
        let d = o.steps[2].detail.as_deref().unwrap();
        assert!(d.contains("builds env reading_eeg_wang") && d.contains("about 48 GiB in all"), "{d}");
        assert!(d.contains("CUDA 11.1") && d.contains("re-run with --yes"), "{d}");
        // The --yes that follows this stop also covers the data step, so the dataset's listed size, licence and
        // destination are in this question already, and in the JSON `downloads`.
        let Action::Fetch { download, .. } = &steps[3].action else { panic!() };
        let ds = format!(
            "then it downloads the data: ds (150 files, 6.79 GB; licence CC0; into {})",
            download.dest.display()
        );
        assert!(d.contains(&ds), "{d}");
        assert_eq!(o.downloads.len(), 1, "{o:?}");
        assert_eq!(
            (o.downloads[0]["dataset"].as_str(), o.downloads[0]["license"].as_str(), o.downloads[0]["size"].as_str()),
            (Some("ds"), Some("CC0"), Some("150 files, 6.79 GB"))
        );
        assert!(h.ran.iter().any(|c| c == "capture need E1.1"), "{:?}", h.ran);
        assert!(!h.ran.iter().any(|c| c.ends_with(" env E1.1")), "nothing set up: {:?}", h.ran);
        assert!(o.steps[3..].iter().all(|s| s.status == "not_reached"), "{o:?}");

        h.answer = Some(false);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert!(o.steps[2].detail.as_deref().unwrap().starts_with("declined: run `bash "), "{o:?}");
        assert!(!h.ran.iter().any(|c| c.ends_with(" env E1.1")), "{:?}", h.ran);

        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 0, "--yes sets it up without asking: {o:?}");

        // A dataset already downloaded is not listed again.
        let mut h = family_fake(&steps, &record);
        h.complete.insert("ds".into());
        let o = execute(&mut h, &steps, "E1.1", false);
        let d = o.steps[2].detail.as_deref().unwrap();
        assert!(d.contains("about 48 GiB") && !d.contains("downloads the data"), "{d}");
    }

    #[test]
    fn a_tool_the_need_line_reports_missing_stops_the_env_step_before_it_asks() {
        let (_f, steps, record) = family_setup();
        let mut h = family_fake(&steps, &record);
        h.need_missing = Some("git-lfs".into());
        h.answer = Some(true);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 3, "{o:?}");
        assert_eq!((o.steps[2].id.as_str(), o.steps[2].status), ("setup:env", "cannot_run_here"));
        let d = o.steps[2].detail.as_deref().unwrap();
        assert_eq!(d, "missing on this machine: git-lfs. Install it", "the script's install hint: {o:?}");
        assert!(!h.ran.iter().any(|c| c.ends_with(" env E1.1")), "nothing set up: {:?}", h.ran);
        assert!(h.asked.is_empty(), "nothing asked: {:?}", h.asked);

        // --yes does not get past it either.
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 3, "{o:?}");
        assert!(!h.ran.iter().any(|c| c.ends_with(" env E1.1")), "{:?}", h.ran);
    }

    #[test]
    fn the_family_data_step_asks_before_it_downloads() {
        let (_f, steps, record) = family_setup();
        let mut h = family_fake(&steps, &record);
        h.setup_done.insert("env E1.1".into());
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 4);
        assert_eq!(o.steps[3].status, "needs_confirmation");
        assert!(o.steps[3].detail.as_deref().unwrap().contains("6.79 GB"), "{o:?}");
        assert!(!h.ran.iter().any(|c| c.contains(" data ds")), "nothing downloaded: {:?}", h.ran);
    }

    const DS2: &str = "name = \"ds2\"\ndescription = \"second, 67.34 GB\"\nlicense = \"CC BY 4.0\"\ndest = \"ds2\"\n\
                       [[source]]\nkind = \"s3\"\nbucket_url = \"https://x\"\nprefix = \"q/\"\n";

    /// With the env already built (another experiment of the family built it), the first stop is the first data step.
    /// The --yes after it downloads every later dataset too, so its question, its detail and the JSON `downloads`
    /// name all of them, each with its licence, size and destination.
    #[test]
    fn a_stop_at_the_first_data_step_names_every_dataset_the_yes_after_it_downloads() {
        let (_f, steps, record) = family_setup_with(&[("ds", DS), ("ds2", DS2)]);
        let ids: Vec<&str> = steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["workspace", "env:core", "setup:env", "data:ds", "data:ds2", "setup:prepare", "run"]);
        let Action::Fetch { later, .. } = &steps[3].action else { panic!() };
        assert_eq!(later.iter().map(|d| d.dataset.as_str()).collect::<Vec<_>>(), ["ds2"]);
        let Action::Fetch { download: ds2, .. } = &steps[4].action else { panic!() };

        let mut h = family_fake(&steps, &record);
        h.setup_done.insert("env E1.1".into());
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 4, "{o:?}");
        assert_eq!((o.steps[3].id.as_str(), o.steps[3].status), ("data:ds", "needs_confirmation"));
        let d = o.steps[3].detail.as_deref().unwrap();
        assert!(d.starts_with("download ds (150 files, 6.79 GB; licence: CC0) into "), "{d}");
        let then = format!(
            "; then the run downloads ds2 (150 files, 6.79 GB; licence CC BY 4.0; into {})",
            ds2.dest.display()
        );
        assert!(
            d.contains(&then) && d.ends_with("re-run with --yes (no prompt without a terminal or with --json)"),
            "{d}"
        );
        let got: Vec<(&str, &str)> =
            o.downloads.iter().map(|v| (v["dataset"].as_str().unwrap(), v["license"].as_str().unwrap())).collect();
        assert_eq!(got, [("ds", "CC0"), ("ds2", "CC BY 4.0")]);
        assert_eq!(o.downloads[1]["destination"].as_str(), ds2.dest.to_str());
        assert!(!h.ran.iter().any(|c| c.contains(" data ")), "nothing downloaded: {:?}", h.ran);

        // A later dataset whose listing fails is still named, with the size its dataset file states.
        let mut h = family_fake(&steps, &record);
        h.setup_done.insert("env E1.1".into());
        h.listing_fails.insert("ds2".into());
        let o = execute(&mut h, &steps, "E1.1", false);
        let d = o.steps[3].detail.as_deref().unwrap();
        assert!(
            d.contains("then the run downloads ds2 (`")
                && d.contains(
                    "fetch ds2 --dry-run` failed; the dataset file says: second, 67.34 GB; licence CC BY 4.0"
                ),
            "{d}"
        );
        assert_eq!((&o.downloads[1]["size"], o.downloads[1]["listing"].as_str()), (&Value::Null, Some("failed")));
        assert_eq!(o.downloads[0]["listing"].as_str(), Some("ok"));

        // At a terminal, a yes covers this dataset only: the next one asks again, naming nothing already downloaded.
        let mut h = family_fake(&steps, &record);
        h.setup_done.insert("env E1.1".into());
        h.answer = Some(true);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 0, "{o:?}");
        assert_eq!(h.asked.len(), 2, "{:?}", h.asked);
        assert!(h.asked[0].contains("then the run downloads ds2"), "{:?}", h.asked);
        assert!(h.asked[1].starts_with("download ds2 (") && !h.asked[1].contains("then the run"), "{:?}", h.asked);
        assert!(o.downloads.is_empty());
        // ds2 is listed for data:ds's question, and afresh at its own step (its disk verdict may have changed).
        let listings: Vec<&String> = h.ran.iter().filter(|c| c.starts_with("capture ds")).collect();
        assert_eq!(listings, ["capture ds", "capture ds2", "capture ds2"], "{:?}", h.ran);

        // Under --yes nothing is asked and no later dataset is listed ahead of its own step.
        let mut h = family_fake(&steps, &record);
        h.setup_done.insert("env E1.1".into());
        let o = execute(&mut h, &steps, "E1.1", true);
        assert_eq!(o.code, 0, "{o:?}");
        let listings: Vec<&String> = h.ran.iter().filter(|c| c.starts_with("capture ds")).collect();
        assert_eq!(listings, ["capture ds", "capture ds2"], "{:?}", h.ran);
    }

    /// With the env built before (by hand, or on a shared workspace), `need` runs before the first data step's question:
    /// a missing data tool stops the run with exit 3 and the install hint, before anything is asked or downloaded.
    #[test]
    fn with_the_env_built_need_runs_before_the_first_data_question() {
        let (_f, steps, record) = family_setup_with(&[("ds", DS), ("ds2", DS2)]);
        for yes in [false, true] {
            let mut h = family_fake(&steps, &record);
            h.setup_done.insert("env E1.1".into());
            h.need_missing = Some("flock".into());
            h.answer = Some(true);
            let o = execute(&mut h, &steps, "E1.1", yes);
            assert_eq!(o.code, 3, "--yes {yes}: {o:?}");
            assert_eq!((o.steps[3].id.as_str(), o.steps[3].status), ("data:ds", "cannot_run_here"), "{o:?}");
            assert_eq!(o.steps[3].detail.as_deref(), Some("missing on this machine: flock. Install it"));
            assert!(h.asked.is_empty(), "nothing asked: {:?}", h.asked);
            assert!(!h.ran.iter().any(|c| c.contains(" data ") || c.starts_with("capture ds")), "{:?}", h.ran);
        }

        // With the tools present, need runs once, at the first data step, and not again at the second.
        let mut h = family_fake(&steps, &record);
        h.setup_done.insert("env E1.1".into());
        h.answer = Some(true);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 0, "{o:?}");
        assert_eq!(h.ran.iter().filter(|c| *c == "capture need E1.1").count(), 1, "{:?}", h.ran);
        let first = h.ran.iter().position(|c| c == "capture need E1.1").unwrap();
        assert!(h.ran[..first].iter().all(|c| !c.starts_with("capture ds")), "need first: {:?}", h.ran);
    }

    /// With the env not built, `need` runs once, at setup:env's question; the data steps do not run it again. Each
    /// dataset's own step lists it afresh, and a question that names a later dataset uses the listing already made.
    #[test]
    fn with_the_env_not_built_need_runs_once_and_own_steps_list_afresh() {
        let (_f, steps, record) = family_setup_with(&[("ds", DS), ("ds2", DS2)]);
        let mut h = family_fake(&steps, &record);
        h.answer = Some(true);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 0, "{o:?}");
        assert_eq!(h.asked.len(), 3, "env, ds, ds2: {:?}", h.asked);
        assert_eq!(h.ran.iter().filter(|c| *c == "capture need E1.1").count(), 1, "{:?}", h.ran);
        let need = h.ran.iter().position(|c| c == "capture need E1.1").unwrap();
        let env = h.ran.iter().position(|c| c.contains(" env E1.1") && !c.starts_with("capture")).unwrap();
        assert!(need < env, "{:?}", h.ran);
        let listings: Vec<&String> = h.ran.iter().filter(|c| c.starts_with("capture ds")).collect();
        // env question: ds, ds2; data:ds: ds afresh (ds2 from the env question); data:ds2: ds2 afresh.
        assert_eq!(listings, ["capture ds", "capture ds2", "capture ds", "capture ds2"], "{:?}", h.ran);
    }

    /// A listing that fails at the env question is named as failed there, and the dataset's own step lists it again:
    /// its question then has the listed size.
    #[test]
    fn a_listing_that_fails_at_the_env_question_is_retried_at_the_datasets_own_step() {
        let (_f, steps, record) = family_setup_with(&[("ds", DS)]);
        let mut h = family_fake(&steps, &record);
        h.listing_fails_once.insert("ds".into());
        h.answer = Some(true);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 0, "{o:?}");
        assert_eq!(h.asked.len(), 2, "{:?}", h.asked);
        assert!(
            h.asked[0].contains("fetch ds --dry-run` failed; the dataset file says: d, 6.8 GB; licence CC0"),
            "{:?}",
            h.asked
        );
        assert!(h.asked[1].starts_with("download ds (150 files, 6.79 GB; licence: CC0) into "), "{:?}", h.asked);
        assert_eq!(h.ran.iter().filter(|c| *c == "capture ds").count(), 2, "{:?}", h.ran);
        assert!(h.ran.iter().any(|c| c.contains(" data ds")), "downloaded: {:?}", h.ran);
    }

    /// The env question, when the env is not built, names both datasets too.
    #[test]
    fn the_env_question_names_every_dataset_with_its_listed_size() {
        let (_f, steps, record) = family_setup_with(&[("ds", DS), ("ds2", DS2)]);
        let mut h = family_fake(&steps, &record);
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!((o.code, o.steps[2].id.as_str()), (4, "setup:env"), "{o:?}");
        let d = o.steps[2].detail.as_deref().unwrap();
        assert!(d.contains("then it downloads the data: ds (150 files, 6.79 GB; licence CC0; into "), "{d}");
        assert!(d.contains("; ds2 (150 files, 6.79 GB; licence CC BY 4.0; into "), "{d}");
        assert_eq!(o.downloads.len(), 2, "{o:?}");
    }

    /// The reason file is cleared before `need` runs, so a `need` that reports a missing tool without writing a
    /// reason gets bench's own line, never an old reason.
    #[test]
    fn a_need_without_a_reason_line_gets_the_fallback_not_an_old_reason() {
        let (_f, steps, record) = family_setup();
        let mut h = family_fake(&steps, &record);
        let Action::Setup { reason, ask, .. } = &steps[2].action else { panic!() };
        h.texts.insert(reason.clone(), "an old reason\n".into());
        h.need_missing = Some("git-lfs".into());
        h.need_writes_no_reason = true;
        let o = execute(&mut h, &steps, "E1.1", false);
        assert_eq!(o.code, 3, "{o:?}");
        let d = o.steps[2].detail.as_deref().unwrap();
        let need = ask.as_ref().unwrap().need.cmd.line();
        assert_eq!(d, format!("missing on this machine: git-lfs (`{need}`)"), "{o:?}");
        assert_eq!(h.texts.get(reason).map(String::as_str), Some(""), "cleared before need ran");
        assert!(h.asked.is_empty(), "{:?}", h.asked);
    }

    /// Every dataset of a family with a setup.sh names its size in its description: the question falls back on it
    /// when `synaptext fetch --dry-run` lists no size.
    #[test]
    fn every_dataset_of_a_family_with_setup_sh_names_its_size() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let cfg = Config::load(&Paths::for_tests(repo.clone(), tmp.path().to_path_buf())).unwrap();
        let size = regex::Regex::new(r"\b\d+(\.\d+)? (GB|GiB|TB|MB)\b").unwrap();
        let mut seen = BTreeSet::new();
        for e in cfg.experiments.iter().filter(|e| recipes::setup_script(&repo, &e.family).is_some()) {
            for d in &e.datasets {
                let ds = cfg.dataset(d).unwrap();
                assert!(size.is_match(&ds.description), "{d}: no size in its description: {:?}", ds.description);
                seen.insert(d.clone());
            }
        }
        let want = [
            "angrick2024",
            "brennan2019",
            "brennan2019_elec",
            "decomeg_eeg",
            "ds003626",
            "gwilliams2022",
            "libribrain",
            "tang2023",
            "verwoert2022",
            "zuco1",
            "zuco2",
        ];
        assert_eq!(seen.iter().map(String::as_str).collect::<Vec<_>>(), want);
    }
}
