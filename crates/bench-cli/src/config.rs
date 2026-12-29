//! Declarative inputs under `pipeline/`: resource rules, experiments and datasets.

use crate::paths::{safe_relative, Paths};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchConfig {
    pub cpu: CpuConfig,
    pub gpu: GpuConfig,
    pub disk: DiskConfig,
    pub fetch: FetchConfig,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CpuConfig {
    /// All bench jobs together may use at most this many cores (processes x cores per process).
    pub budget_cores: u32,
    /// Thread cap of each BLAS/OpenMP pool (OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS). Only the cap: one process can
    /// hold several pools, so it says nothing about how many cores the process uses.
    pub threads_per_proc: u32,
    /// Cores one worker process uses, as measured on the reference server. This, not `threads_per_proc`, is what the
    /// budget counts.
    pub cores_per_proc: u32,
    pub nice: i32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuConfig {
    /// The reservations file the machine's users share: each card taken or released is noted there, and its last
    /// `GUARD_RESERVED:` line refuses the cards it names. Unset: no notes and no such check (a machine whose users
    /// keep no such file).
    #[serde(default)]
    pub reservations: Option<PathBuf>,
    pub idle_mib: u64,
    /// Cards that jobs may use. The SYNAPTEXT_GPU_APPROVED environment variable, when set, replaces this list.
    pub approved: Vec<u32>,
    pub note_tag: String,
    /// When set, an approved card that other users' processes are on may be shared if it passes these rules
    /// (decided by the maintainers on 2026-12-04: "use any card that is not full"). Unset: only idle cards pass.
    #[serde(default)]
    pub share: Option<ShareRules>,
}

impl GpuConfig {
    /// The reservations file for a message: its path, or that the profile names none.
    pub fn reservations_label(&self) -> String {
        match &self.reservations {
            Some(p) => p.display().to_string(),
            None => "no reservations file (gpu.reservations is unset)".into(),
        }
    }
}

/// When a card in use by others counts as "not full" (`[gpu.share]` in bench.toml).
#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ShareRules {
    /// Free memory needed at launch, whatever the job: never share a card with less than this free.
    pub min_free_mib: u64,
    /// Added to the experiment's `gpu_mem_mib`: free memory needed = max(min_free_mib, gpu_mem_mib + headroom_mib).
    pub headroom_mib: u64,
    /// The card is full when its mean utilization over the sample is above this.
    pub max_util_pct: u32,
    /// Utilization readings averaged at launch, `util_interval_ms` apart.
    pub util_samples: u32,
    pub util_interval_ms: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiskConfig {
    pub min_free_gb: u64,
}

/// Bytes in one GiB. `disk.min_free_gb` is in GiB, the unit `df -h` shows; `fetch` and `run` share it.
pub const GIB: u64 = 1 << 30;

impl DiskConfig {
    /// The disk floor in bytes.
    pub fn min_free_bytes(&self) -> u64 {
        self.min_free_gb.saturating_mul(GIB)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FetchConfig {
    pub jobs: usize,
    pub retries: u32,
    pub connect_timeout_s: u64,
    pub read_timeout_s: u64,
}

/// The kind of rule a comparison is checked with.
#[derive(Debug, Deserialize, Clone, Copy, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CriterionKind {
    /// |gap| <= tolerance.
    #[default]
    AbsGap,
    /// Same sign as the published value, and |gap| <= a stated fraction of it.
    Relative,
    /// The measured value lies in an interval the paper reports.
    Range,
    /// No published value to compare with: the experiment is measured only and owns no target in
    /// pipeline/published/targets.csv (`synaptext check` refuses one that does), so it takes no criterion parameter.
    MeasuredOnly,
}

impl CriterionKind {
    pub fn id(self) -> &'static str {
        match self {
            CriterionKind::AbsGap => "abs_gap",
            CriterionKind::Relative => "relative",
            CriterionKind::Range => "range",
            CriterionKind::MeasuredOnly => "measured_only",
        }
    }
}

#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    pub id: String,
    pub title: String,
    /// The experiment's display name on every results surface (README, results/README.md, the site, `list`), e.g. "Held-out
    /// unit: trial vs session vs participant". The id stays the key everywhere else. `check` errors without one.
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub issue: Option<u32>,
    pub family: String,
    /// Python environment name: $SYNAPTEXT_ROOT/envs/<env>.
    pub env: String,
    /// Python module run as `python -m <module> <args>` from the repository root.
    pub module: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Worker processes the command starts (e.g. its --jobs value).
    pub procs: u32,
    /// BLAS/OpenMP thread cap per pool; defaults to cpu.threads_per_proc.
    #[serde(default)]
    pub threads: Option<u32>,
    /// Cores one worker process uses; defaults to cpu.cores_per_proc.
    #[serde(default)]
    pub cores_per_proc: Option<u32>,
    #[serde(default)]
    pub gpus: u32,
    /// Expected peak GPU memory per card, in MiB. Sizes the free memory a shared card must have, and is passed to
    /// the job as SYNAPTEXT_GPU_MEM_MIB so it can cap itself (`synaptext.gpu.cap_memory()`).
    #[serde(default)]
    pub gpu_mem_mib: Option<u64>,
    /// Arguments of the GPU launch, after `args` and before the ones given after `--` (e.g. `--device cuda` for a run
    /// script that defaults to the CPU). Only with `gpus`; never a card or a worker count, which bench sets.
    #[serde(default)]
    pub gpu_args: Vec<String>,
    #[serde(default)]
    pub datasets: Vec<String>,
    /// results/<family>/<method>/ directories this experiment writes (used by `synaptext report`).
    #[serde(default)]
    pub methods: Vec<String>,
    /// Tolerance in percentage points, fixed before running; a row of targets.csv may set its own.
    #[serde(default)]
    pub tolerance_points: Option<f64>,
    /// Tolerance for count targets (e.g. `n_sig`), in counts; 0 means the count must match exactly.
    #[serde(default)]
    pub tolerance_count: u32,
    /// The rule the experiment's point comparisons are checked with (`report::verdict::Criterion`): `abs_gap`
    /// (|gap| <= tolerance_points, the default), `relative` (same sign, and |gap| <= relative_fraction x |published|)
    /// or `range` (the measured value lies in the target's interval in `ranges`, for a paper that reports a range).
    #[serde(default)]
    pub criterion: CriterionKind,
    /// For `criterion = "relative"`: the fraction of the published value |gap| may reach, in (0, 1].
    #[serde(default)]
    pub relative_fraction: Option<f64>,
    /// For `criterion = "range"`: target id -> [low, high], in the unit of the target's published value.
    #[serde(default)]
    pub ranges: BTreeMap<String, [f64; 2]>,
    /// How the bench's setup differs from the paper's (device, patches, data host, missing subjects, seeds), one
    /// item per difference; `["none"]` when there are none. Copied to every comparison row of the experiment in
    /// results/index.json, and never part of a state. `synaptext check` requires it on every experiment that owns a
    /// comparison.
    #[serde(default)]
    pub setup_differences: Vec<String>,
    /// For records written before their run script wrote `seed_sd_points` (E4.13, E4.14): a JSON pointer under
    /// each `per_seed/<seed>` of the record to that seed's value of the comparison rows' metric (e.g.
    /// "/real/upstream_own_metrics/bleu-1"). `synaptext report` takes the row's spread across seeds from it, only
    /// when every seed has a value and their mean is the row's measured value.
    #[serde(default)]
    pub seed_values: Option<String>,
    /// planned | ready | done
    pub status: String,
    /// What the result shows, in one or two sentences, written once the experiment is done (shown by
    /// `synaptext dashboard`).
    #[serde(default)]
    pub finding: Option<String>,
}

impl Experiment {
    /// The experiment declares the parameter of its criterion (`tolerance_points`, `relative_fraction` or
    /// `ranges`), so its comparisons can be checked.
    pub fn has_criterion(&self) -> bool {
        match self.criterion {
            CriterionKind::AbsGap => self.tolerance_points.is_some(),
            CriterionKind::Relative => self.relative_fraction.is_some(),
            CriterionKind::Range => !self.ranges.is_empty(),
            CriterionKind::MeasuredOnly => true,
        }
    }
    pub fn threads_or(&self, default: u32) -> u32 {
        self.threads.unwrap_or(default)
    }
    pub fn cores_per_proc_or(&self, default: u32) -> u32 {
        self.cores_per_proc.unwrap_or(default)
    }
    /// Cores `procs` worker processes of this experiment count against the budget; None on overflow.
    pub fn cores_for(&self, procs: u32, cpu: &CpuConfig) -> Option<u32> {
        procs.checked_mul(self.cores_per_proc_or(cpu.cores_per_proc))
    }
    /// Cores the experiment as declared counts against the budget; None on overflow.
    pub fn cores(&self, cpu: &CpuConfig) -> Option<u32> {
        self.cores_for(self.procs, cpu)
    }
    pub fn module_file(&self, paths: &Paths) -> PathBuf {
        paths.repo.join(format!("{}.py", self.module.replace('.', "/")))
    }
}

/// `--name` or `--name=value` -> (name, value).
fn long_option(arg: &str) -> Option<(&str, Option<&str>)> {
    let rest = arg.strip_prefix("--").filter(|r| !r.is_empty())?;
    Some(match rest.split_once('=') {
        Some((n, v)) => (n, Some(v)),
        None => (rest, None),
    })
}

/// argparse accepts any unambiguous prefix of a long option (`--job` for `--jobs`), so a flag is treated as
/// `full` when it is a prefix of it at least `min` characters long.
fn abbreviates(name: &str, full: &str, min: usize) -> bool {
    name.len() >= min && full.starts_with(name)
}

/// If `arg` sets a run script's worker count (`--jobs`, `--n-jobs`, `--n_jobs`, an argparse abbreviation of them,
/// or `-j`), returns its inline value (`--jobs=8`, `-j8`), if any.
pub fn worker_flag(arg: &str) -> Option<Option<&str>> {
    if let Some((name, value)) = long_option(arg) {
        let hit = abbreviates(name, "jobs", 1) || abbreviates(name, "n-jobs", 3) || abbreviates(name, "n_jobs", 3);
        return hit.then_some(value);
    }
    let rest = arg.strip_prefix("-j")?;
    Some((!rest.is_empty()).then(|| rest.strip_prefix('=').unwrap_or(rest)))
}

/// True if `arg` names a card in a run script (`--gpu`, its `=` form and abbreviations). Under bench the card is
/// picked by `synaptext run --gpu N` and passed in `SYNAPTEXT_GPU_GRANTED`.
pub fn card_flag(arg: &str) -> bool {
    long_option(arg).is_some_and(|(name, _)| abbreviates(name, "gpu", 1))
}

/// True if `arg` selects a GPU in a run script (`--device`, `--gpu`, their `=` forms and abbreviations).
pub fn gpu_flag(arg: &str) -> bool {
    card_flag(arg) || long_option(arg).is_some_and(|(name, _)| abbreviates(name, "device", 1))
}

/// True if a run script's `--device` argument defaults to the CPU, which a job granted a card refuses
/// (synaptext/gpu.py `bench_device`). Read from the source text: `add_argument("--device", ..., default="cpu")`.
fn device_defaults_to_cpu(source: &str) -> bool {
    source.split("add_argument(").skip(1).any(|a| {
        let a = a.trim_start();
        (a.starts_with("\"--device\"") || a.starts_with("'--device'"))
            && (a.contains("default=\"cpu\"") || a.contains("default='cpu'"))
    })
}

/// Worker counts that `args` sets: (index of the flag, value), the value inline or in the next argument.
pub fn worker_values(args: &[String]) -> Vec<(usize, Option<String>)> {
    let mut out = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if let Some(inline) = worker_flag(a) {
            out.push((i, inline.map(str::to_string).or_else(|| args.get(i + 1).cloned())));
        }
    }
    out
}

/// Problems with an experiment's criterion fields: a ready experiment needs its criterion's parameter
/// (`tolerance_points` for abs_gap, `relative_fraction` for relative, `ranges` for range), and a parameter of
/// another criterion is refused, so a reader never sees a value that is not used.
fn criterion_errors(e: &Experiment) -> Vec<String> {
    let mut err = Vec::new();
    let kind = e.criterion.id();
    let ready = e.status != "planned";
    match e.criterion {
        CriterionKind::AbsGap => {
            if ready && e.tolerance_points.is_none() {
                err.push("tolerance_points is required once an experiment is ready".to_string());
            }
        }
        CriterionKind::Relative => match e.relative_fraction {
            Some(f) if !(f.is_finite() && f > 0.0 && f <= 1.0) => {
                err.push(format!("relative_fraction must be in (0, 1], not {f}"))
            }
            None if ready => err.push("criterion relative needs relative_fraction once an experiment is ready".into()),
            _ => {}
        },
        CriterionKind::Range => {
            if ready && e.ranges.is_empty() {
                err.push("criterion range needs ranges (target id -> [low, high]) once an experiment is ready".into());
            }
            for (id, [lo, hi]) in &e.ranges {
                if !(lo.is_finite() && hi.is_finite() && lo < hi) {
                    err.push(format!("ranges.{id} must be [low, high] with low < high, not [{lo}, {hi}]"));
                }
            }
        }
        CriterionKind::MeasuredOnly => {}
    }
    if e.criterion != CriterionKind::AbsGap && e.tolerance_points.is_some() {
        err.push(format!("tolerance_points is not used by criterion {kind}"));
    }
    if e.criterion != CriterionKind::Relative && e.relative_fraction.is_some() {
        err.push(format!("relative_fraction is not used by criterion {kind}"));
    }
    if e.criterion != CriterionKind::Range && !e.ranges.is_empty() {
        err.push(format!("ranges is not used by criterion {kind}"));
    }
    if e.setup_differences.iter().any(|d| d.trim().is_empty()) {
        err.push("setup_differences has an empty item".into());
    }
    err
}

fn is_module_name(m: &str) -> bool {
    let ident = |s: &str| {
        let mut c = s.chars();
        c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_')
            && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
    };
    !m.is_empty() && m.split('.').all(ident)
}

/// A single plain path component.
pub fn is_segment(s: &str) -> bool {
    !s.contains('/') && safe_relative(s).is_ok()
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ExperimentsFile {
    experiment: Vec<Experiment>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Dataset {
    pub name: String,
    pub description: String,
    pub license: String,
    /// Directory under $SYNAPTEXT_DATA.
    pub dest: String,
    #[serde(rename = "source")]
    pub sources: Vec<Source>,
}

#[derive(Debug, Deserialize, Clone)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Source {
    /// Anonymous S3 bucket over HTTPS (OpenNeuro), listed with ListObjectsV2.
    S3 {
        bucket_url: String,
        prefix: String,
        #[serde(default)]
        strip_prefix: String,
        #[serde(default)]
        dest_subdir: String,
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
    },
    /// OSF storage folder, listed with the OSF v2 API (md5/sha256 from the API).
    Osf {
        node: String,
        folder: String,
        #[serde(default)]
        dest_subdir: String,
        #[serde(default)]
        recursive: bool,
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
    },
    /// HuggingFace repository at a pinned revision (sha256 for LFS files).
    Hf {
        repo: String,
        #[serde(default = "default_repo_type")]
        repo_type: String,
        revision: String,
        #[serde(default)]
        endpoint: Option<String>,
        #[serde(default)]
        dest_subdir: String,
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
    },
    /// Dryad dataset by DOI: listing is anonymous, downloads need a bearer token from `token_env`, or, when that is
    /// unset, one minted for each download request from the API application's client id and secret in
    /// `client_id_env` and `client_secret_env` (both or neither).
    Dryad {
        doi: String,
        token_env: String,
        #[serde(default)]
        client_id_env: Option<String>,
        #[serde(default)]
        client_secret_env: Option<String>,
        #[serde(default)]
        dest_subdir: String,
        #[serde(default)]
        include: Vec<String>,
        #[serde(default)]
        exclude: Vec<String>,
    },
    /// Explicit URLs.
    Http {
        #[serde(default)]
        dest_subdir: String,
        file: Vec<HttpFile>,
    },
}

fn default_repo_type() -> String {
    "dataset".into()
}

#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct HttpFile {
    pub url: String,
    pub path: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub md5: Option<String>,
}

impl Source {
    pub fn filters(&self) -> (&[String], &[String]) {
        match self {
            Source::S3 { include, exclude, .. }
            | Source::Osf { include, exclude, .. }
            | Source::Hf { include, exclude, .. }
            | Source::Dryad { include, exclude, .. } => (include, exclude),
            Source::Http { .. } => (&[], &[]),
        }
    }
    pub fn dest_subdir(&self) -> &str {
        match self {
            Source::S3 { dest_subdir, .. }
            | Source::Osf { dest_subdir, .. }
            | Source::Hf { dest_subdir, .. }
            | Source::Dryad { dest_subdir, .. }
            | Source::Http { dest_subdir, .. } => dest_subdir,
        }
    }
}

pub struct Config {
    pub bench: BenchConfig,
    pub experiments: Vec<Experiment>,
    pub datasets: BTreeMap<String, Dataset>,
}

impl Config {
    pub fn load(paths: &Paths) -> Result<Self> {
        let dir = paths.repo.join("pipeline");
        let read = |p: PathBuf| std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()));
        let btoml = paths.profile.bench_toml(&paths.repo);
        let mut bench: BenchConfig = toml::from_str(&read(btoml.clone())?)
            .with_context(|| format!("parsing {}", btoml.strip_prefix(&paths.repo).unwrap_or(&btoml).display()))?;
        let root = paths.ws.root.as_ref().map(|(r, _)| r.as_path());
        bench.gpu.reservations = bench.gpu.reservations.map(|p| crate::profile::resolve_reservations(&p, root));
        let experiments: ExperimentsFile =
            toml::from_str(&read(dir.join("experiments.toml"))?).context("parsing pipeline/experiments.toml")?;
        let mut datasets = BTreeMap::new();
        let ddir = dir.join("datasets");
        if ddir.is_dir() {
            let mut files: Vec<_> = std::fs::read_dir(&ddir)?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x == "toml"))
                .collect();
            files.sort();
            for p in files {
                let d: Dataset =
                    toml::from_str(&read(p.clone())?).with_context(|| format!("parsing {}", p.display()))?;
                let stem = p.file_stem().unwrap().to_string_lossy().to_string();
                if d.name != stem {
                    bail!("{}: name {:?} must equal the file name {:?}", p.display(), d.name, stem);
                }
                datasets.insert(d.name.clone(), d);
            }
        }
        Ok(Self { bench, experiments: experiments.experiment, datasets })
    }

    pub fn experiment(&self, id: &str) -> Result<&Experiment> {
        self.experiments.iter().find(|e| e.id == id).with_context(|| {
            let ids: Vec<_> = self.experiments.iter().map(|e| e.id.as_str()).collect();
            format!("no experiment {id:?} in pipeline/experiments.toml (have: {})", ids.join(", "))
        })
    }

    pub fn dataset(&self, name: &str) -> Result<&Dataset> {
        self.datasets.get(name).with_context(|| {
            format!(
                "no dataset {name:?} in pipeline/datasets/ (have: {})",
                self.datasets.keys().cloned().collect::<Vec<_>>().join(", ")
            )
        })
    }

    pub fn approved_gpus(&self) -> Vec<u32> {
        match std::env::var("SYNAPTEXT_GPU_APPROVED") {
            Ok(v) if !v.trim().is_empty() => {
                v.replace(',', " ").split_whitespace().filter_map(|t| t.parse().ok()).collect()
            }
            _ => self.bench.gpu.approved.clone(),
        }
    }

    /// Static validation. Returns (errors, warnings). `strict` turns warnings about files that only exist in a
    /// built workspace or on other branches into errors.
    pub fn validate(&self, paths: &Paths, strict: bool) -> (Vec<String>, Vec<String>) {
        let mut err = Vec::new();
        let mut warn = Vec::new();
        let b = &self.bench;
        if b.cpu.budget_cores == 0 || b.cpu.threads_per_proc == 0 || b.cpu.cores_per_proc == 0 {
            err.push(
                "bench.toml: cpu.budget_cores, cpu.threads_per_proc and cpu.cores_per_proc must be positive".into(),
            );
        }
        if !(0..=19).contains(&b.cpu.nice) {
            err.push("bench.toml: cpu.nice must be 0..=19".into());
        }
        if b.fetch.jobs == 0 || b.fetch.jobs > 16 {
            err.push("bench.toml: fetch.jobs must be 1..=16".into());
        }
        let mut seen = std::collections::BTreeSet::new();
        for e in &self.experiments {
            let at = format!("experiment {}", e.id);
            if e.gpus > 0 && e.status != "planned" && e.gpu_mem_mib.is_none() && b.gpu.share.is_some() {
                warn.push(format!(
                    "{at}: gpu_mem_mib is not set, so a shared card only needs gpu.share.min_free_mib free and the \
                     job gets no SYNAPTEXT_GPU_MEM_MIB cap"
                ));
            }
            if !seen.insert(e.id.clone()) {
                err.push(format!("{at}: duplicate id"));
            }
            if !["planned", "ready", "done"].contains(&e.status.as_str()) {
                err.push(format!("{at}: status must be planned, ready or done"));
            }
            match e.name.as_deref() {
                None => err.push(format!("{at}: no name (the display name the results surfaces show)")),
                Some(n) if n.trim().is_empty() || n.contains(['\n', '\r', '|']) => {
                    err.push(format!("{at}: name must be one line of text without '|'"))
                }
                Some(_) => {}
            }
            err.extend(self.launch_errors(e));
            for d in &e.datasets {
                if !self.datasets.contains_key(d) {
                    err.push(format!("{at}: unknown dataset {d:?}"));
                }
            }
            err.extend(criterion_errors(e).into_iter().map(|p| format!("{at}: {p}")));
            let names_device = e.args.iter().chain(&e.gpu_args).any(|a| gpu_flag(a));
            if e.gpus > 0
                && !names_device
                && std::fs::read_to_string(e.module_file(paths)).is_ok_and(|s| device_defaults_to_cpu(&s))
            {
                warn.push(format!(
                    "{at}: module {} defaults to --device cpu, which a job with a card refuses; set gpu_args = \
                     [\"--device\", \"cuda\"]",
                    e.module
                ));
            }
            if e.status != "planned" && e.methods.is_empty() {
                warn.push(format!("{at}: no methods listed, so `synaptext report` cannot attribute its results"));
            }
            if !e.module_file(paths).is_file() {
                let msg = format!("{at}: module file {} not found in this checkout", e.module_file(paths).display());
                if strict && e.status != "planned" {
                    err.push(msg)
                } else {
                    warn.push(msg)
                }
            }
            // A default workspace that does not exist yet has no envs to check (a fresh machine, or the Mac).
            if let Some(Ok(py)) = paths.has_workspace().then(|| paths.python(&e.env)) {
                if !py.exists() {
                    let msg = format!("{at}: python {} not found", py.display());
                    if strict && e.status != "planned" {
                        err.push(msg)
                    } else {
                        warn.push(msg)
                    }
                }
            }
        }
        for d in self.datasets.values() {
            let at = format!("dataset {}", d.name);
            if let Err(e) = safe_relative(&d.dest) {
                err.push(format!("{at}: dest: {e}"));
            }
            if d.sources.is_empty() {
                err.push(format!("{at}: no [[source]]"));
            }
            for s in &d.sources {
                if !s.dest_subdir().is_empty() {
                    if let Err(e) = safe_relative(s.dest_subdir()) {
                        err.push(format!("{at}: dest_subdir: {e}"));
                    }
                }
                let (inc, exc) = s.filters();
                for r in inc.iter().chain(exc) {
                    if let Err(e) = regex::Regex::new(r) {
                        err.push(format!("{at}: bad regex {r:?}: {e}"));
                    }
                }
                if let Source::Http { file, .. } = s {
                    for f in file {
                        if let Err(e) = safe_relative(&f.path) {
                            err.push(format!("{at}: {e}"));
                        }
                    }
                }
                if let Source::Hf { revision, .. } = s {
                    if revision.len() != 40 || !revision.chars().all(|c| c.is_ascii_hexdigit()) {
                        err.push(format!("{at}: hf revision must be a full 40-hex commit, not {revision:?}"));
                    }
                }
            }
        }
        self.validate_layout(paths, strict, &mut err, &mut warn);
        (err, warn)
    }

    /// The checks of one experiment that `synaptext run` repeats before its gates (`synaptext check` runs them too): a
    /// mistake here would miscount its cores or launch something other than a module of this checkout.
    pub fn launch_errors(&self, e: &Experiment) -> Vec<String> {
        let cpu = &self.bench.cpu;
        let at = format!("experiment {}", e.id);
        let mut err = Vec::new();
        if e.id.is_empty() || e.id.contains('/') || e.id.chars().any(char::is_whitespace) {
            err.push(format!("experiment {:?}: id must be non-empty without '/' or whitespace", e.id));
        }
        if e.procs == 0 {
            err.push(format!("{at}: procs must be positive"));
        }
        if e.threads == Some(0) {
            err.push(format!("{at}: threads must be positive"));
        }
        if e.cores_per_proc == Some(0) {
            err.push(format!("{at}: cores_per_proc must be positive"));
        }
        let (threads, per) = (e.threads_or(cpu.threads_per_proc), e.cores_per_proc_or(cpu.cores_per_proc));
        if per < threads {
            err.push(format!(
                "{at}: cores_per_proc {per} is below the thread cap {threads}; a process uses at least its threads"
            ));
        }
        match e.cores(cpu) {
            None => err.push(format!("{at}: procs x cores_per_proc overflows")),
            Some(n) if n > cpu.budget_cores => {
                err.push(format!("{at}: needs {n} cores, more than the whole budget of {}", cpu.budget_cores))
            }
            Some(_) => {}
        }
        if e.gpus > 8 {
            err.push(format!("{at}: gpus must be at most 8"));
        }
        for (what, v) in [("family", &e.family), ("env", &e.env)] {
            if !is_segment(v) {
                err.push(format!("{at}: {what} {v:?} must be a single path segment"));
            }
        }
        if !is_module_name(&e.module) {
            err.push(format!("{at}: module {:?} is not a dotted Python module name", e.module));
        }
        if e.gpus == 0 && !e.gpu_args.is_empty() {
            err.push(format!("{at}: gpu_args without gpus; a CPU-only experiment has no GPU launch"));
        }
        for a in &e.gpu_args {
            if worker_flag(a).is_some() {
                err.push(format!("{at}: gpu_args {a:?} sets the worker count; put it in args, with procs"));
            }
            if card_flag(a) {
                err.push(format!("{at}: gpu_args {a:?} names a card; the card is `synaptext run --gpu N`'s"));
            }
        }
        for (_, v) in worker_values(&e.args) {
            if v.as_deref().and_then(|v| v.parse::<u32>().ok()) != Some(e.procs) {
                err.push(format!(
                    "{at}: args set the worker count to {}, but procs = {}; they must agree",
                    v.as_deref().unwrap_or("nothing"),
                    e.procs
                ));
            }
        }
        err
    }

    /// Cross-entry checks that catch a broken pipeline before launch: names used as path segments, the
    /// families/<family>/ directory, two experiments writing the same results directory, overlapping dataset
    /// directories, and HTTP files that cannot be verified.
    fn validate_layout(&self, paths: &Paths, strict: bool, err: &mut Vec<String>, warn: &mut Vec<String>) {
        let segment = is_segment;
        let mut families: BTreeMap<&str, Vec<&Experiment>> = BTreeMap::new();
        let mut writers: BTreeMap<(&str, &str), Vec<&Experiment>> = BTreeMap::new();
        for e in &self.experiments {
            let at = format!("experiment {}", e.id);
            for m in &e.methods {
                if !segment(m) {
                    err.push(format!("{at}: method {m:?} must be a single path segment (results/<family>/<method>/)"));
                }
                writers.entry((e.family.as_str(), m.as_str())).or_default().push(e);
            }
            if is_module_name(&e.module) && !e.module.starts_with(&format!("families.{}.", e.family)) {
                warn.push(format!("{at}: module {} is outside families/{}/", e.module, e.family));
            }
            if let Some(t) = e.tolerance_points {
                if !(t.is_finite() && t > 0.0) {
                    err.push(format!("{at}: tolerance_points must be a positive number, not {t}"));
                }
            }
            families.entry(e.family.as_str()).or_default().push(e);
        }
        for (fam, exps) in &families {
            if segment(fam) && !paths.repo.join("families").join(fam).is_dir() {
                let ids: Vec<_> = exps.iter().map(|e| e.id.as_str()).collect();
                let ids = ids.join(", ");
                let msg = format!("family {fam}: directory families/{fam}/ not found in this checkout ({ids})");
                if strict && exps.iter().any(|e| e.status != "planned") {
                    err.push(msg)
                } else {
                    warn.push(msg)
                }
            }
        }
        for ((fam, m), exps) in &writers {
            if exps.len() > 1 {
                let ids: Vec<_> = exps.iter().map(|e| e.id.as_str()).collect();
                let tols: Vec<_> = exps
                    .iter()
                    .map(|e| (e.criterion, e.tolerance_points.map(f64::to_bits), e.relative_fraction.map(f64::to_bits)))
                    .collect();
                let msg = format!(
                    "results/{fam}/{m}/ is written by several experiments ({}); \
                     `synaptext report` cannot tell their records apart",
                    ids.join(", ")
                );
                if tols.windows(2).any(|w| w[0] != w[1]) {
                    err.push(format!("{msg}, and their criteria or tolerance_points differ"));
                } else {
                    warn.push(msg);
                }
            }
        }
        let dests: Vec<(&str, &str)> =
            self.datasets.values().map(|d| (d.name.as_str(), d.dest.trim_end_matches('/'))).collect();
        for (i, (a, da)) in dests.iter().enumerate() {
            if *da == "_manifests" || da.starts_with("_manifests/") {
                err.push(format!("dataset {a}: dest {da:?} is the manifest directory ($SYNAPTEXT_DATA/_manifests)"));
            }
            for (b, db) in &dests[i + 1..] {
                if da == db {
                    err.push(format!("datasets {a} and {b} have the same dest {da:?}"));
                } else if da.starts_with(&format!("{db}/")) || db.starts_with(&format!("{da}/")) {
                    err.push(format!("datasets {a} and {b} have nested dests ({da:?}, {db:?})"));
                }
            }
        }
        let hex = |s: &str, n: usize| s.len() == n && s.chars().all(|c| c.is_ascii_hexdigit());
        for d in self.datasets.values() {
            let at = format!("dataset {}", d.name);
            let mut seen = std::collections::BTreeSet::new();
            for s in &d.sources {
                let Source::Http { dest_subdir, file } = s else { continue };
                for f in file {
                    let rel = if dest_subdir.is_empty() { f.path.clone() } else { format!("{dest_subdir}/{}", f.path) };
                    if !seen.insert(rel.clone()) {
                        err.push(format!("{at}: two http files write {rel:?}"));
                    }
                    if f.sha256.as_deref().is_some_and(|h| !hex(h, 64)) {
                        err.push(format!("{at}: {rel}: sha256 must be 64 hex characters"));
                    }
                    if f.md5.as_deref().is_some_and(|h| !hex(h, 32)) {
                        err.push(format!("{at}: {rel}: md5 must be 32 hex characters"));
                    }
                    if f.size.is_none() && f.sha256.is_none() && f.md5.is_none() {
                        warn.push(format!("{at}: {rel}: no size, sha256 or md5, so it cannot be verified"));
                    }
                }
            }
        }
    }
}
