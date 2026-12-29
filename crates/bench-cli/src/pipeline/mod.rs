//! `synaptext pipeline run | check <file>`: multi-stage pipelines.
//!
//! A pipeline file (`pipeline/pipelines/<name>.toml`) lists stages with their dependencies. A stage either runs an
//! experiment through `synaptext run <id> --gpu <card> --foreground` (a child `synaptext` process, so the gates, the job
//! registry and the memory caps work exactly as for a hand-started run) or a plain command (CPU prepare and
//! aggregate passes, or a GPU command that takes its card as an argument). The executor runs every ready stage at
//! once, one GPU stage per card, and marks each finished stage in `$SYNAPTEXT_RUNS/_azure/<stage>.done`: the same file
//! `az_stage` in scripts/azure/lib.sh writes, so pipelines and step scripts share their progress and a job restarted
//! after a preemption resumes where it stopped.
//!
//! Layout: this file holds the format, its validation, the plan (selection, markers, run ids, placeholders);
//! `exec` holds the scheduler (card pool, child processes, signals, failure logs).

mod exec;

use crate::config::Config;
use crate::output::{self, Doc};
use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Markers and run-id files live in `$SYNAPTEXT_RUNS/<STATE_DIR>/` (scripts/azure/lib.sh: `$SYNAPTEXT_RUNS/_azure`).
pub const STATE_DIR: &str = "_azure";
/// Where the pipeline files live, relative to the repository root.
pub const PIPELINES_DIR: &str = "pipeline/pipelines";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pipeline {
    #[serde(default)]
    pub description: String,
    /// Card k of the approved list (k = 0, 1, ...) is first handed out k x this many seconds after the pipeline
    /// started. Spreads the first launches over time, as the step scripts' per-card workers did.
    #[serde(default)]
    pub card_stagger_s: u64,
    #[serde(default)]
    pub select: Option<Select>,
    #[serde(default, rename = "run_id")]
    pub run_ids: Vec<RunIdSpec>,
    #[serde(default, rename = "stage")]
    pub stages: Vec<Stage>,
}

/// Runs a subset: a stage with `select = "<value>"` runs only when the value is among the words of the
/// environment variable `env` (or of `default` when it is unset or empty). Stages without `select` always run.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Select {
    pub env: String,
    pub default: Vec<String>,
}

/// A run id `<UTC %Y%m%dT%H%M%SZ>-<tag>`, created once and kept in `$SYNAPTEXT_RUNS/_azure/<file>` as a shell
/// assignment `<name>=<value>` (several ids may share one file and then one timestamp: `R3=... R4=... R5=...`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunIdSpec {
    pub name: String,
    pub file: String,
    pub tag: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    /// Unique; also the marker name ($SYNAPTEXT_RUNS/_azure/<name>.done).
    pub name: String,
    #[serde(default)]
    pub needs: Vec<String>,
    /// Run `synaptext run <experiment> [--gpu <card>] [--procs N] --foreground -- <args> <extra>`.
    #[serde(default)]
    pub experiment: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    /// `synaptext run --procs N` (experiment stages only).
    #[serde(default)]
    pub procs: Option<u32>,
    /// Run this command (from the repository root, with SYNAPTEXT_JOB_ID and SYNAPTEXT_GPU_GRANTED removed).
    #[serde(default)]
    pub command: Option<Vec<String>>,
    /// Takes one card. Experiment stages: defaults to the experiment's `gpus = 1` and must agree with it.
    /// Command stages: default false; a GPU command gets its card through `{gpu}`.
    #[serde(default)]
    pub gpu: Option<bool>,
    /// Environment variables set for this stage only (values may hold placeholders).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// The words of this environment variable are appended to the arguments (unset or empty: nothing).
    #[serde(default)]
    pub extra_args_env: Option<String>,
    /// See [`Select`].
    #[serde(default)]
    pub select: Option<String>,
    /// Seconds to wait after the stage's needs are done before it starts.
    #[serde(default)]
    pub start_delay_s: u64,
}

impl Stage {
    fn args_for_validation(&self) -> impl Iterator<Item = &String> {
        self.args.iter().chain(self.command.iter().flatten()).chain(self.env.values())
    }
}

/// What happens to a stage in this run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fate {
    Run,
    /// Its marker exists: done in an earlier attempt.
    Done,
    /// Not marked, but every stage that needs it is done.
    NotNeeded,
    /// Its `select` value is not selected.
    NotSelected,
}

impl Fate {
    /// The name in `--json` documents.
    fn key(self) -> &'static str {
        match self {
            Fate::Run => "run",
            Fate::Done => "done",
            Fate::NotNeeded => "not_needed",
            Fate::NotSelected => "not_selected",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Fate::Run => "run",
            Fate::Done => "done in an earlier attempt",
            Fate::NotNeeded => "not needed: every stage that needs it is done",
            Fate::NotSelected => "not selected",
        }
    }
}

/// A placeholder in an argument: `{run_id:<name>}`, `{python:<env>}`, `{core_python}`, `{repo}`, `{gpu}` or
/// `{env:<VAR>}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placeholder {
    RunId(String),
    Python(String),
    Repo,
    Gpu,
    Env(String),
}

fn is_name(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('.') && s.chars().all(|c| c.is_ascii_alphanumeric() || "._-".contains(c))
}

fn is_var(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Splits `s` into literal text and placeholders. A `{` that does not open a known placeholder is an error.
pub fn parse_placeholders(s: &str) -> Result<Vec<std::result::Result<String, Placeholder>>> {
    let mut out = Vec::new();
    let mut rest = s;
    while let Some(i) = rest.find('{') {
        if i > 0 {
            out.push(Ok(rest[..i].to_string()));
        }
        let Some(j) = rest[i..].find('}') else { bail!("{s:?}: unclosed '{{'") };
        let inner = &rest[i + 1..i + j];
        let ph = match inner.split_once(':') {
            None if inner == "repo" => Placeholder::Repo,
            None if inner == "gpu" => Placeholder::Gpu,
            None if inner == "core_python" => Placeholder::Python("core".into()),
            Some(("run_id", n)) if is_var(n) => Placeholder::RunId(n.into()),
            Some(("python", e)) if is_name(e) => Placeholder::Python(e.into()),
            Some(("env", v)) if is_var(v) => Placeholder::Env(v.into()),
            _ => bail!(
                "{s:?}: unknown placeholder {{{inner}}} (known: {{run_id:NAME}}, {{python:ENV}}, {{core_python}}, \
                 {{repo}}, {{gpu}}, {{env:VAR}})"
            ),
        };
        out.push(Err(ph));
        rest = &rest[i + j + 1..];
    }
    if !rest.is_empty() {
        out.push(Ok(rest.to_string()));
    }
    Ok(out)
}

/// What placeholders expand to.
#[derive(Clone)]
pub struct Ctx {
    pub repo: PathBuf,
    pub bench_root: Option<PathBuf>,
    pub run_ids: BTreeMap<String, String>,
    /// The card of a GPU stage; None in a plan shown before cards are assigned.
    pub gpu: Option<u32>,
    pub vars: BTreeMap<String, String>,
}

impl Ctx {
    pub fn expand(&self, s: &str) -> Result<String> {
        let mut out = String::new();
        for part in parse_placeholders(s)? {
            match part {
                Ok(text) => out.push_str(&text),
                Err(Placeholder::Repo) => out.push_str(&self.repo.display().to_string()),
                Err(Placeholder::Gpu) => match self.gpu {
                    Some(g) => out.push_str(&g.to_string()),
                    None => out.push_str("<card>"),
                },
                Err(Placeholder::Python(env)) => {
                    let root =
                        self.bench_root.as_ref().context("{python:...} needs SYNAPTEXT_ROOT, which is not set")?;
                    out.push_str(&root.join("envs").join(env).join("bin").join("python").display().to_string());
                }
                Err(Placeholder::RunId(n)) => {
                    out.push_str(self.run_ids.get(&n).with_context(|| format!("run id {n} is not resolved"))?)
                }
                Err(Placeholder::Env(v)) => out.push_str(self.vars.get(&v).map(String::as_str).unwrap_or("")),
            }
        }
        Ok(out)
    }

    fn extra_args(&self, stage: &Stage) -> Vec<String> {
        stage
            .extra_args_env
            .as_ref()
            .and_then(|v| self.vars.get(v))
            .map(|v| v.split_whitespace().map(String::from).collect())
            .unwrap_or_default()
    }
}

/// How one stage is started once it has its card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    pub argv: Vec<String>,
    pub env: Vec<(String, String)>,
    pub env_remove: Vec<String>,
}

impl Launch {
    /// The launch with the workspace a child needs (`Paths::child_env`: the resolved roots, the default ones too, and
    /// the profile) before the stage's own variables, which are set later and so win on a clash.
    pub fn with_workspace(mut self, workspace: &[(String, String)]) -> Launch {
        let mut env = workspace.to_vec();
        env.append(&mut self.env);
        self.env = env;
        self
    }
}

/// Variables a command stage never inherits, under both names (env.rs): a plain command is not a `synaptext run`
/// job (lib.sh did the same with `env -u BENCH_JOB_ID -u BENCH_GPU_GRANTED`).
pub const COMMAND_ENV_REMOVE: [&str; 4] =
    ["SYNAPTEXT_JOB_ID", "SYNAPTEXT_GPU_GRANTED", "BENCH_JOB_ID", "BENCH_GPU_GRANTED"];

impl Pipeline {
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        toml::from_str(&s).with_context(|| format!("parsing {}", path.display()))
    }

    fn index(&self) -> BTreeMap<&str, usize> {
        self.stages.iter().enumerate().map(|(i, s)| (s.name.as_str(), i)).collect()
    }

    /// Whether stage `i` takes a card (after validation: never fails for a valid pipeline).
    pub fn gpu(&self, cfg: &Config, i: usize) -> bool {
        let s = &self.stages[i];
        match (&s.experiment, s.gpu) {
            (_, Some(g)) => g,
            (Some(e), None) => cfg.experiment(e).is_ok_and(|e| e.gpus > 0),
            (None, None) => false,
        }
    }

    /// Indices in dependency order; among stages that are ready at the same time, declaration order. Fails on a
    /// cycle or an unknown need.
    pub fn topo_order(&self) -> Result<Vec<usize>> {
        let idx = self.index();
        let mut indeg = vec![0usize; self.stages.len()];
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); self.stages.len()];
        for (i, s) in self.stages.iter().enumerate() {
            for n in &s.needs {
                let j = *idx.get(n.as_str()).with_context(|| format!("stage {}: needs unknown stage {n:?}", s.name))?;
                indeg[i] += 1;
                users[j].push(i);
            }
        }
        let mut ready: BTreeSet<usize> = (0..self.stages.len()).filter(|&i| indeg[i] == 0).collect();
        let mut order = Vec::new();
        while let Some(i) = ready.pop_first() {
            order.push(i);
            for &u in &users[i] {
                indeg[u] -= 1;
                if indeg[u] == 0 {
                    ready.insert(u);
                }
            }
        }
        if order.len() < self.stages.len() {
            let left: Vec<&str> =
                (0..self.stages.len()).filter(|i| indeg[*i] > 0).map(|i| self.stages[i].name.as_str()).collect();
            bail!("the needs form a cycle through: {}", left.join(", "));
        }
        Ok(order)
    }

    /// Static checks against `pipeline/experiments.toml`. Returns every problem found.
    pub fn validate(&self, cfg: &Config) -> Vec<String> {
        let mut err = Vec::new();
        if self.stages.is_empty() {
            err.push("no [[stage]]".into());
        }
        let mut names = BTreeSet::new();
        for s in &self.stages {
            if !is_name(&s.name) {
                err.push(format!("stage name {:?}: use letters, digits, '.', '_' and '-' (it names a file)", s.name));
            }
            if !names.insert(s.name.as_str()) {
                err.push(format!("stage {:?} is defined twice", s.name));
            }
        }
        let mut ids = BTreeMap::new();
        for r in &self.run_ids {
            if !is_var(&r.name) {
                err.push(format!("run id name {:?}: must be a shell variable name", r.name));
            }
            if !is_name(&r.file) {
                err.push(format!("run id {}: file {:?} must be a plain file name", r.name, r.file));
            }
            if !is_name(&r.tag) {
                err.push(format!("run id {}: tag {:?}: use letters, digits, '.', '_' and '-'", r.name, r.tag));
            }
            if ids.insert(r.name.as_str(), r).is_some() {
                err.push(format!("run id {} is defined twice", r.name));
            }
        }
        let selectable: BTreeSet<&str> = self.stages.iter().filter_map(|s| s.select.as_deref()).collect();
        match &self.select {
            Some(sel) => {
                if !is_var(&sel.env) {
                    err.push(format!("[select] env {:?} must be an environment variable name", sel.env));
                }
                for v in &sel.default {
                    if !selectable.contains(v.as_str()) {
                        err.push(format!("[select] default names {v:?}, which no stage selects"));
                    }
                }
            }
            None if !selectable.is_empty() => err.push("stages use `select`, but there is no [select] table".into()),
            None => {}
        }
        let idx = self.index();
        for (i, s) in self.stages.iter().enumerate() {
            let at = |m: String| format!("stage {}: {m}", s.name);
            let mut seen = BTreeSet::new();
            for n in &s.needs {
                if n == &s.name {
                    err.push(at("needs itself".into()));
                } else if !idx.contains_key(n.as_str()) {
                    err.push(at(format!("needs unknown stage {n:?}")));
                } else if !seen.insert(n) {
                    err.push(at(format!("needs {n:?} twice")));
                }
            }
            let gpu = match (&s.experiment, &s.command) {
                (Some(_), Some(_)) | (None, None) => {
                    err.push(at("give exactly one of `experiment` and `command`".into()));
                    continue;
                }
                (Some(e), None) => match cfg.experiment(e) {
                    Err(e) => {
                        err.push(at(format!("{e:#}")));
                        continue;
                    }
                    Ok(exp) => {
                        if exp.gpus > 1 {
                            err.push(at(format!("{} needs {} cards; a stage takes one", exp.id, exp.gpus)));
                        }
                        if let Some(g) = s.gpu {
                            if g != (exp.gpus > 0) {
                                err.push(at(format!("gpu = {g}, but {} has gpus = {}", exp.id, exp.gpus)));
                            }
                        }
                        if s.procs == Some(0) {
                            err.push(at("procs must be positive".into()));
                        } else if s.procs.is_some() && crate::config::worker_values(&exp.args).is_empty() {
                            // what `synaptext run --procs` says on the node (jobs::start); found here instead
                            err.push(at(format!(
                                "{} passes no --jobs in its args, so --procs cannot resize it",
                                exp.id
                            )));
                        }
                        self.gpu(cfg, i)
                    }
                },
                (None, Some(c)) => {
                    if c.is_empty() {
                        err.push(at("empty command".into()));
                    }
                    if !s.args.is_empty() || s.procs.is_some() {
                        err.push(at("`args` and `procs` belong to experiment stages; put them in `command`".into()));
                    }
                    let gpu = s.gpu.unwrap_or(false);
                    let uses_gpu = c
                        .iter()
                        .chain(s.env.values())
                        .any(|a| parse_placeholders(a).is_ok_and(|p| p.iter().any(|x| x == &Err(Placeholder::Gpu))));
                    if gpu && !uses_gpu {
                        err.push(at("gpu = true, but the command never receives its card ({gpu})".into()));
                    }
                    gpu
                }
            };
            for a in s.args_for_validation() {
                match parse_placeholders(a) {
                    Err(e) => err.push(at(format!("{e:#}"))),
                    Ok(parts) => {
                        for p in parts.into_iter().filter_map(|p| p.err()) {
                            match p {
                                Placeholder::RunId(n) if !ids.contains_key(n.as_str()) => {
                                    err.push(at(format!("{{run_id:{n}}}: no [[run_id]] named {n}")))
                                }
                                Placeholder::Gpu if !gpu => err.push(at("{gpu} in a stage that takes no card".into())),
                                Placeholder::Gpu if s.experiment.is_some() => err.push(at(
                                    "{gpu} in an experiment stage: synaptext run passes the card (SYNAPTEXT_GPU_GRANTED)".into(),
                                )),
                                _ => {}
                            }
                        }
                    }
                }
            }
            for k in s.env.keys() {
                if !is_var(k) {
                    err.push(at(format!("env {k:?} is not a variable name")));
                }
            }
            if let Some(v) = &s.extra_args_env {
                if !is_var(v) {
                    err.push(at(format!("extra_args_env {v:?} is not a variable name")));
                }
            }
        }
        if let Err(e) = self.topo_order() {
            if !err.iter().any(|m| m.contains("needs unknown stage")) {
                err.push(format!("{e:#}"));
            }
        }
        err
    }

    /// Which stages are selected, given the selection variable's value (None or blank: the default).
    pub fn selection(&self, value: Option<&str>) -> Result<Vec<bool>> {
        let Some(sel) = &self.select else { return Ok(vec![true; self.stages.len()]) };
        let words: Vec<String> = match value.map(str::trim) {
            Some(v) if !v.is_empty() => v.split_whitespace().map(String::from).collect(),
            _ => sel.default.clone(),
        };
        let selectable: BTreeSet<&str> = self.stages.iter().filter_map(|s| s.select.as_deref()).collect();
        for w in &words {
            if !selectable.contains(w.as_str()) {
                bail!(
                    "{} names {w:?}, which no stage selects (have: {})",
                    sel.env,
                    selectable.into_iter().collect::<Vec<_>>().join(" ")
                );
            }
        }
        Ok(self.stages.iter().map(|s| s.select.as_ref().is_none_or(|v| words.contains(v))).collect())
    }

    /// The fate of every stage. A selected stage runs unless it is marked done, or every selected stage that needs
    /// it is done or not needed itself (a finished aggregate makes its inputs unnecessary, as the step scripts'
    /// `if az_is_done <aggregate>` did). Needs on stages that are not selected are dropped.
    pub fn fates(&self, selected: &[bool], marked: impl Fn(&str) -> bool) -> Result<Vec<Fate>> {
        let order = self.topo_order()?;
        let idx = self.index();
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); self.stages.len()];
        for (i, s) in self.stages.iter().enumerate() {
            for n in &s.needs {
                users[idx[n.as_str()]].push(i);
            }
        }
        let mut fate = vec![Fate::NotSelected; self.stages.len()];
        for &i in order.iter().rev() {
            if !selected[i] {
                continue;
            }
            let active_users: Vec<usize> = users[i].iter().copied().filter(|&u| selected[u]).collect();
            fate[i] = if marked(&self.stages[i].name) {
                Fate::Done
            } else if active_users.is_empty() || active_users.iter().any(|&u| fate[u] == Fate::Run) {
                Fate::Run
            } else {
                Fate::NotNeeded
            };
        }
        Ok(fate)
    }

    /// The run ids that stages which will run use.
    pub fn run_ids_used(&self, fates: &[Fate]) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        for (s, f) in self.stages.iter().zip(fates) {
            if *f != Fate::Run {
                continue;
            }
            for a in s.args_for_validation() {
                for p in parse_placeholders(a).unwrap_or_default() {
                    if let Err(Placeholder::RunId(n)) = p {
                        out.insert(n);
                    }
                }
            }
        }
        out
    }

    /// Reads the run ids in `names` from their files under `dir`; a missing file is created with every run id
    /// declared for it (one timestamp) when `create`, else shown as `<new: ...>`. Returns name -> value.
    pub fn resolve_run_ids(
        &self,
        names: &BTreeSet<String>,
        dir: &Path,
        now: DateTime<Utc>,
        create: bool,
    ) -> Result<BTreeMap<String, String>> {
        let stamp = now.format("%Y%m%dT%H%M%SZ").to_string();
        let mut out = BTreeMap::new();
        for name in names {
            let spec = self.run_ids.iter().find(|r| &r.name == name).with_context(|| format!("no run id {name}"))?;
            let path = dir.join(&spec.file);
            let values = match std::fs::read_to_string(&path) {
                Ok(s) => parse_assignments(&s),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    let same: Vec<&RunIdSpec> = self.run_ids.iter().filter(|r| r.file == spec.file).collect();
                    let line: Vec<String> = same.iter().map(|r| format!("{}={stamp}-{}", r.name, r.tag)).collect();
                    if create {
                        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
                        let tmp = dir.join(format!(".{}.tmp", spec.file));
                        std::fs::write(&tmp, format!("{}\n", line.join(" ")))
                            .with_context(|| format!("writing {}", tmp.display()))?;
                        std::fs::rename(&tmp, &path).with_context(|| format!("writing {}", path.display()))?;
                        parse_assignments(&line.join(" "))
                    } else {
                        same.iter().map(|r| (r.name.clone(), format!("<new: {stamp}-{}>", r.tag))).collect()
                    }
                }
                Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
            };
            let v = values.get(name).with_context(|| {
                format!(
                    "{} exists but does not set {name}; fix or remove it (it was not written by this pipeline)",
                    path.display()
                )
            })?;
            out.insert(name.clone(), v.clone());
        }
        Ok(out)
    }

    /// How stage `i` starts on `card`. `synaptext` is the executable for experiment stages.
    pub fn launch(&self, cfg: &Config, i: usize, ctx: &Ctx, bench: &Path) -> Result<Launch> {
        let s = &self.stages[i];
        let mut env = Vec::new();
        for (k, v) in &s.env {
            env.push((k.clone(), ctx.expand(v)?));
        }
        let extra = ctx.extra_args(s);
        if let Some(exp) = &s.experiment {
            let mut argv =
                vec![bench.display().to_string(), "--repo".into(), ctx.repo.display().to_string(), "run".into()];
            argv.push(exp.clone());
            if self.gpu(cfg, i) {
                argv.push("--gpu".into());
                argv.push(ctx.gpu.map_or("<card>".into(), |g| g.to_string()));
            }
            if let Some(n) = s.procs {
                argv.extend(["--procs".into(), n.to_string()]);
            }
            argv.push("--foreground".into());
            let rest = s.args.iter().map(|a| ctx.expand(a)).collect::<Result<Vec<_>>>()?;
            if !rest.is_empty() || !extra.is_empty() {
                argv.push("--".into());
                argv.extend(rest);
                argv.extend(extra);
            }
            return Ok(Launch { argv, env, env_remove: Vec::new() });
        }
        let cmd = s.command.as_ref().context("stage has neither experiment nor command")?;
        let mut argv = cmd.iter().map(|a| ctx.expand(a)).collect::<Result<Vec<_>>>()?;
        argv.extend(extra);
        Ok(Launch { argv, env, env_remove: COMMAND_ENV_REMOVE.iter().map(|s| s.to_string()).collect() })
    }
}

/// `A=1 B=2` (one or more lines) -> {A: 1, B: 2}. The format the step scripts `source`.
fn parse_assignments(s: &str) -> BTreeMap<String, String> {
    s.split_whitespace().filter_map(|t| t.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

pub fn marker(runs: &Path, stage: &str) -> PathBuf {
    runs.join(STATE_DIR).join(format!("{stage}.done"))
}

/// The pipeline file: as given, else relative to the repository root, else pipeline/pipelines/<name>[.toml].
fn locate(paths: &Paths, file: &Path) -> Result<PathBuf> {
    let mut tries = vec![file.to_path_buf(), paths.repo.join(file)];
    let bare = paths.repo.join(PIPELINES_DIR).join(file);
    tries.push(bare.with_extension("toml"));
    tries.push(bare);
    tries.into_iter().find(|p| p.is_file()).with_context(|| format!("no pipeline file {}", file.display()))
}

fn load_valid(paths: &Paths, cfg: &Config, file: &Path) -> Result<(PathBuf, Pipeline)> {
    let path = locate(paths, file)?;
    let p = Pipeline::load(&path)?;
    let errs = p.validate(cfg);
    if !errs.is_empty() {
        bail!("{} is not valid:\n  {}", path.display(), errs.join("\n  "));
    }
    Ok((path, p))
}

/// Errors of every pipeline file under pipeline/pipelines/ (for `synaptext check`). Returns (files, errors).
pub fn check_all(paths: &Paths, cfg: &Config) -> (usize, Vec<String>) {
    let dir = paths.repo.join(PIPELINES_DIR);
    let Ok(rd) = std::fs::read_dir(&dir) else { return (0, Vec::new()) };
    let mut files: Vec<PathBuf> =
        rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect();
    files.sort();
    let mut err = Vec::new();
    for f in &files {
        let rel = f.strip_prefix(&paths.repo).unwrap_or(f).display().to_string();
        match Pipeline::load(f) {
            Err(e) => err.push(format!("{rel}: {e:#}")),
            Ok(p) => err.extend(p.validate(cfg).into_iter().map(|m| format!("{rel}: {m}"))),
        }
    }
    (files.len(), err)
}

fn stamp() -> String {
    Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

pub fn log(msg: &str) {
    say(&format!("[pipeline {}] {msg}", stamp()));
}

/// Prints a line of a running pipeline. A write error is ignored, where `println!` would end the runner and leave its
/// stages running: after a hang-up the terminal is gone, and a reader may close the pipe.
fn say(line: &str) {
    use std::io::Write;
    let _ = writeln!(std::io::stdout(), "{line}");
}

fn env_vars() -> BTreeMap<String, String> {
    std::env::vars().collect()
}

struct Planned {
    path: PathBuf,
    p: Pipeline,
    order: Vec<usize>,
    fates: Vec<Fate>,
    run_ids: BTreeMap<String, String>,
    ctx: Ctx,
}

fn plan(paths: &Paths, cfg: &Config, file: &Path, create_ids: bool) -> Result<Planned> {
    let (path, p) = load_valid(paths, cfg, file)?;
    let order = p.topo_order()?;
    let vars = env_vars();
    let selected = p.selection(p.select.as_ref().and_then(|s| vars.get(&s.env)).map(String::as_str))?;
    let runs = paths.runs().ok();
    let fates = p.fates(&selected, |n| runs.as_ref().is_some_and(|r| marker(r, n).is_file()))?;
    let used = p.run_ids_used(&fates);
    let run_ids = match &runs {
        Some(r) => p.resolve_run_ids(&used, &r.join(STATE_DIR), Utc::now(), create_ids)?,
        None if create_ids => {
            bail!("SYNAPTEXT_RUNS is not set; source the site's env file, or set SYNAPTEXT_ROOT, first")
        }
        None => used.iter().map(|n| (n.clone(), format!("<{n}: SYNAPTEXT_RUNS unset>"))).collect(),
    };
    let ctx = Ctx {
        repo: paths.repo.canonicalize().unwrap_or_else(|_| paths.repo.clone()),
        bench_root: paths.root().ok(),
        run_ids: run_ids.clone(),
        gpu: None,
        vars,
    };
    Ok(Planned { path, p, order, fates, run_ids, ctx })
}

fn print_plan(cfg: &Config, pl: &Planned, bench: &Path) {
    let p = &pl.p;
    println!(
        "pipeline {}{}",
        pl.path.display(),
        if p.description.is_empty() { String::new() } else { format!(": {}", p.description) }
    );
    if let Some(sel) = &p.select {
        let v = pl.ctx.vars.get(&sel.env).filter(|v| !v.trim().is_empty());
        println!(
            "selection {} = {}",
            sel.env,
            v.cloned().unwrap_or_else(|| format!("(unset: {})", sel.default.join(" ")))
        );
    }
    for (n, v) in &pl.run_ids {
        println!("run id    {n} = {v}");
    }
    for &i in &pl.order {
        let s = &p.stages[i];
        let needs: Vec<&str> = s.needs.iter().map(String::as_str).collect();
        println!(
            "stage {}{}{}: {}",
            s.name,
            if p.gpu(cfg, i) { " [gpu]" } else { "" },
            if needs.is_empty() { String::new() } else { format!(" (needs {})", needs.join(", ")) },
            pl.fates[i].label()
        );
        if pl.fates[i] == Fate::Run {
            match p.launch(cfg, i, &pl.ctx, bench) {
                Ok(l) => {
                    let env: Vec<String> = l.env.iter().map(|(k, v)| format!("{k}={v}")).collect();
                    let pre = if env.is_empty() { String::new() } else { format!("{} ", env.join(" ")) };
                    println!("      {pre}{}", l.argv.join(" "));
                }
                Err(e) => println!("      cannot be built: {e:#}"),
            }
            if s.start_delay_s > 0 {
                println!("      starts {} s after its needs are done", s.start_delay_s);
            }
        }
    }
}

/// The plan as JSON: selection, run ids, and per stage (in run order) its fate and, for a stage that would run, its
/// command or why it cannot be built. Also the names of the stages that would run but cannot be built.
fn plan_json(cfg: &Config, pl: &Planned, bench: &Path) -> (Value, Vec<String>) {
    let p = &pl.p;
    let mut broken = Vec::new();
    let stages: Vec<Value> = pl
        .order
        .iter()
        .map(|&i| {
            let s = &p.stages[i];
            let mut v = json!({
                "name": s.name, "gpu": p.gpu(cfg, i), "needs": s.needs, "fate": pl.fates[i].key(),
                "command": Value::Null, "env": Value::Null, "error": Value::Null, "start_delay_s": s.start_delay_s,
            });
            if pl.fates[i] == Fate::Run {
                match p.launch(cfg, i, &pl.ctx, bench) {
                    Ok(l) => {
                        v["command"] = json!(l.argv);
                        v["env"] = json!(l.env.iter().cloned().collect::<BTreeMap<_, _>>());
                    }
                    Err(e) => {
                        v["error"] = json!(format!("{e:#}"));
                        broken.push(s.name.clone());
                    }
                }
            }
            v
        })
        .collect();
    let selection = p.select.as_ref().map(|sel| {
        json!({"env": sel.env, "value": pl.ctx.vars.get(&sel.env).filter(|v| !v.trim().is_empty()),
               "default": sel.default})
    });
    let doc = json!({
        "file": pl.path.display().to_string(), "description": p.description, "selection": selection,
        "run_ids": pl.run_ids, "stages": stages,
    });
    (doc, broken)
}

fn check_counts(cfg: &Config, pl: &Planned) -> (usize, usize) {
    let n = pl.fates.iter().filter(|f| **f == Fate::Run).count();
    let gpu = (0..pl.p.stages.len()).filter(|&i| pl.fates[i] == Fate::Run && pl.p.gpu(cfg, i)).count();
    (n, gpu)
}

fn broken_error(broken: &[String]) -> String {
    format!("{} stage(s) that would run cannot be built: {}", broken.len(), broken.join(", "))
}

pub fn cmd_check(paths: &Paths, cfg: &Config, file: &Path) -> Result<()> {
    let pl = plan(paths, cfg, file, false)?;
    print_plan(cfg, &pl, Path::new("bench"));
    let (n, gpu) = check_counts(cfg, &pl);
    let (_, broken) = plan_json(cfg, &pl, Path::new("bench"));
    if !broken.is_empty() {
        bail!(broken_error(&broken));
    }
    let cards = cfg.approved_gpus();
    println!("valid: {n} stage(s) would run ({gpu} on a GPU) over {} approved GPU(s); nothing started", cards.len());
    if paths.runs().is_err() {
        println!("note: SYNAPTEXT_RUNS is not set, so no marker was read and every stage shows as one to run");
    }
    Ok(())
}

/// `synaptext pipeline check --json`: the plan; exit 1 when a stage that would run cannot be built.
pub fn check_json(paths: &Paths, cfg: &Config, file: &Path) -> Result<Doc> {
    let pl = plan(paths, cfg, file, false)?;
    let (n, gpu) = check_counts(cfg, &pl);
    let (mut v, broken) = plan_json(cfg, &pl, Path::new("bench"));
    let ok = broken.is_empty();
    v["command"] = json!("pipeline check");
    v["ok"] = json!(ok);
    v["error"] = if ok { Value::Null } else { json!(broken_error(&broken)) };
    v["would_run"] = json!(n);
    v["gpu_stages"] = json!(gpu);
    v["approved_cards"] = json!(cfg.approved_gpus());
    v["markers_read"] = json!(paths.runs().is_ok());
    Ok(Doc { value: v, code: if ok { output::OK } else { output::ERROR } })
}

static STOP_SIGNALS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn on_stop_signal(_sig: libc::c_int) {
    STOP_SIGNALS.fetch_add(1, Ordering::SeqCst);
}

/// What a pipeline run did: the plan (as JSON) and, for each stage that entered the scheduler, its outcome.
struct Ran {
    path: PathBuf,
    plan: Value,
    outcomes: Vec<(String, exec::Outcome)>,
}

impl Ran {
    fn names(&self, f: impl Fn(&exec::Outcome) -> bool) -> Vec<&str> {
        self.outcomes.iter().filter(|(_, o)| f(o)).map(|(n, _)| n.as_str()).collect()
    }
    fn failed(&self) -> Vec<&str> {
        self.names(|o| matches!(o, exec::Outcome::Failed(_)))
    }
    fn not_run(&self) -> Vec<&str> {
        self.names(|o| !matches!(o, exec::Outcome::Ok { .. } | exec::Outcome::Failed(_)))
    }
    /// The error of a run that did not finish every stage, or None.
    fn error(&self) -> Option<String> {
        let (failed, not_run) = (self.failed(), self.not_run());
        if STOP_SIGNALS.load(Ordering::SeqCst) > 0 && !not_run.is_empty() {
            return Some(format!("stopped by a signal; not finished: {}", not_run.join(", ")));
        }
        if !failed.is_empty() {
            return Some(format!(
                "{} stage(s) failed: {}{}; finished stages are marked and are skipped next time",
                failed.len(),
                failed.join(", "),
                if not_run.is_empty() { String::new() } else { format!(" (not run: {})", not_run.join(", ")) }
            ));
        }
        None
    }
}

fn outcome_json(o: &exec::Outcome) -> Value {
    use exec::Outcome as O;
    match o {
        O::Ok { card, wall } => json!({"status": "done", "card": card, "wall_s": wall.as_secs()}),
        O::Failed(why) => json!({"status": "failed", "reason": why}),
        O::Skipped(why) => json!({"status": "skipped", "reason": why}),
        O::Interrupted => json!({"status": "interrupted", "reason": "running when a stop signal came; not marked"}),
        O::NotStarted => json!({"status": "not_started", "reason": "not started before a stop signal came"}),
    }
}

pub fn cmd_run(paths: &Paths, cfg: &Config, file: &Path) -> Result<()> {
    let r = execute_pipeline(paths, cfg, file)?;
    if let Some(e) = r.error() {
        bail!(e);
    }
    log(&format!("pipeline {} finished", r.path.display()));
    Ok(())
}

/// `synaptext pipeline run --json`: the run prints its progress (and the stages' prefixed output) on stderr; stdout gets
/// one document, with every stage's fate and, for those that ran, its outcome. Exit 1 when a stage failed or a stop
/// signal ended the run.
pub fn run_json(paths: &Paths, cfg: &Config, file: &Path) -> Result<Doc> {
    let r = {
        let _quiet = StdoutToStderr::new()?;
        execute_pipeline(paths, cfg, file)?
    };
    let error = r.error();
    let mut v = r.plan.clone();
    if let Some(stages) = v["stages"].as_array_mut() {
        for st in stages {
            let name = st["name"].as_str().unwrap_or_default().to_string();
            if let Some((_, o)) = r.outcomes.iter().find(|(n, _)| *n == name) {
                st["outcome"] = outcome_json(o);
            }
        }
    }
    v["command"] = json!("pipeline run");
    v["ok"] = json!(error.is_none());
    v["error"] = json!(error);
    v["failed"] = json!(r.failed());
    v["not_run"] = json!(r.not_run());
    Ok(Doc { value: v, code: if error.is_none() { output::OK } else { output::ERROR } })
}

/// While alive, file descriptor 1 is the process's stderr, so nothing but the JSON document (written after it is
/// dropped) reaches stdout: neither our own progress lines nor the stages' output, which exec copies to our stdout.
struct StdoutToStderr(libc::c_int);

impl StdoutToStderr {
    fn new() -> Result<Self> {
        use std::io::Write;
        std::io::stdout().flush()?;
        // SAFETY: plain descriptor calls on 1 and 2, checked for errors.
        let saved = unsafe { libc::dup(1) };
        if saved < 0 || unsafe { libc::dup2(2, 1) } < 0 {
            bail!("redirecting stdout to stderr: {}", std::io::Error::last_os_error());
        }
        Ok(Self(saved))
    }
}

impl Drop for StdoutToStderr {
    fn drop(&mut self) {
        use std::io::Write;
        let _ = std::io::stdout().flush();
        // SAFETY: restores the descriptor saved in `new`.
        unsafe {
            libc::dup2(self.0, 1);
            libc::close(self.0);
        }
    }
}

fn execute_pipeline(paths: &Paths, cfg: &Config, file: &Path) -> Result<Ran> {
    let bench = std::env::current_exe().context("locating the bench executable")?;
    let pl = plan(paths, cfg, file, true)?;
    print_plan(cfg, &pl, &bench);
    let (plan_doc, _) = plan_json(cfg, &pl, &bench);
    let runs = paths.runs()?;
    // Every stage sees the workspace this run resolved, as `synaptext run` and `measure` pass it, also when it is the
    // default one and SYNAPTEXT_ROOT is unset.
    let workspace = paths.child_env()?;
    let p = &pl.p;
    for &i in &pl.order {
        match pl.fates[i] {
            Fate::Done => log(&format!("skip {} (done in an earlier attempt)", p.stages[i].name)),
            Fate::NotNeeded => {
                log(&format!("skip {} (not needed: every stage that needs it is done)", p.stages[i].name))
            }
            _ => {}
        }
    }
    // Only stages that run enter the scheduler; needs on stages that are done (or not selected) are satisfied.
    let run: Vec<usize> = pl.order.iter().copied().filter(|&i| pl.fates[i] == Fate::Run).collect();
    let pos: BTreeMap<usize, usize> = run.iter().enumerate().map(|(k, &i)| (i, k)).collect();
    let idx = p.index();
    let mut jobs = Vec::new();
    for &i in &run {
        let s = &p.stages[i];
        let needs = s.needs.iter().filter_map(|n| pos.get(&idx[n.as_str()]).copied()).collect();
        // Build the launch once now, with a stand-in card, so a broken stage fails before anything starts.
        p.launch(cfg, i, &pl.ctx, &bench)?;
        let (ctx, bench, workspace) = (&pl.ctx, &bench, &workspace);
        jobs.push(exec::Job {
            name: s.name.clone(),
            needs,
            gpu: p.gpu(cfg, i),
            start_delay: Duration::from_secs(s.start_delay_s),
            launch: Box::new(move |gpu| {
                p.launch(cfg, i, &Ctx { gpu, ..ctx.clone() }, bench).map(|l| l.with_workspace(workspace))
            }),
        });
    }
    if jobs.is_empty() {
        log("nothing to run: every stage is done");
        return Ok(Ran { path: pl.path.clone(), plan: plan_doc, outcomes: Vec::new() });
    }
    let cards = cfg.approved_gpus();
    if jobs.iter().any(|j| j.gpu) && cards.is_empty() {
        bail!("GPU stages to run, but no approved GPU (SYNAPTEXT_GPU_APPROVED / gpu.approved)");
    }
    let handler = on_stop_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
    unsafe {
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
        // A closed terminal stops the run too, except under nohup, which has SIGHUP ignored.
        if libc::signal(libc::SIGHUP, handler) == libc::SIG_IGN {
            libc::signal(libc::SIGHUP, libc::SIG_IGN);
        }
    }
    let opts = exec::Options {
        cwd: pl.ctx.repo.clone(),
        runs,
        cards,
        card_stagger: Duration::from_secs(p.card_stagger_s),
        poll: Duration::from_millis(200),
    };
    let outcomes = exec::execute(&jobs, &opts, &STOP_SIGNALS);
    exec::print_summary(&jobs, &outcomes);
    let outcomes = jobs.iter().map(|j| j.name.clone()).zip(outcomes).collect();
    Ok(Ran { path: pl.path.clone(), plan: plan_doc, outcomes })
}

#[cfg(test)]
mod tests;
