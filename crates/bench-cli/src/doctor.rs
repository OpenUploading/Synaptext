//! `synaptext doctor`: what this machine has, what it lacks, and which experiments it can run.
//!
//! Probing (`Facts::probe`) runs `<tool> --version` and `nvidia-smi --query-gpu`, reads /proc or sysctl, and checks
//! files. It also asks every family's `setup.sh env|prepare <id> --check` (families/SETUP.md): those download and
//! build nothing, but they source the family's env file, which can create cache directories in the workspace (or in
//! a throwaway one when there is none). The per-experiment readiness (`assess`) is a pure function of the facts, so it
//! is unit tested with made-up machines. `synaptext measure` runs the same assessment for its experiment before it
//! does anything.

use crate::config::{Config, Experiment, Source, GIB};
use crate::fetch::manifest;
use crate::measure::recipes::{self, Support};
use crate::output::Doc;
use crate::paths::Paths;
use crate::sys;
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::process::Command;

/// Tools `synaptext doctor` looks for, with what needs them.
pub const TOOLS: [(&str, &str); 6] = [
    ("git", "the commit each run record names; upstream clones"),
    ("curl", "family download scripts"),
    ("uv", "building the Python environments (`synaptext measure` builds the core env with it)"),
    ("cc", "C compiler: Python packages without a wheel for this platform, and building bench itself"),
    ("aria2c", "listening_meg (hf_fetch.py) and reading_eeg (fetch_weights_modelscope.sh) model downloads"),
    ("nvidia-smi", "the GPU gate of `synaptext run`; GPU experiments only"),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub memory_total_mib: u64,
    pub memory_used_mib: u64,
}

/// What dataset files are on disk, from the manifest.
#[derive(Debug, Clone, PartialEq)]
pub enum DataState {
    Complete,
    /// Manifest missing or incomplete, with a short description.
    Missing(String),
    /// No workspace, so it cannot be known.
    Unknown,
}

/// Everything the readiness of an experiment depends on.
#[derive(Debug, Clone, Default)]
pub struct Facts {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub memory_bytes: Option<u64>,
    /// Free bytes on the filesystem that holds the workspace root (or its nearest existing ancestor).
    pub workspace_free_bytes: Option<u64>,
    /// None: nvidia-smi is missing or failed (`gpu_error` says why). Some(empty): it ran and found no card.
    pub gpus: Option<Vec<Gpu>>,
    pub gpu_error: Option<String>,
    /// Tool name -> first line of `--version`, or None when it is not on PATH.
    pub tools: BTreeMap<String, Option<String>>,
    /// Python env name -> its interpreter exists in the workspace.
    pub envs: BTreeMap<String, bool>,
    pub data: BTreeMap<String, DataState>,
    /// Environment variables that hold dataset download tokens and are set (by name). A token variable counts as
    /// set when the client id and secret its source mints tokens from are both set.
    pub tokens_set: Vec<String>,
    /// Experiment id -> what its family's `setup.sh` says (`env` and `prepare`, `--check`); only for families
    /// that have one.
    pub setup: BTreeMap<String, recipes::SetupState>,
}

impl DataState {
    fn label(&self) -> String {
        match self {
            DataState::Complete => "complete".into(),
            DataState::Missing(s) => s.clone(),
            DataState::Unknown => "unknown (no workspace)".into(),
        }
    }
}

fn first_line(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    let text = if out.stdout.is_empty() { out.stderr } else { out.stdout };
    let line = String::from_utf8_lossy(&text).lines().next().unwrap_or("").trim().to_string();
    (out.status.success() || !line.is_empty()).then_some(line)
}

fn memory_bytes() -> Option<u64> {
    if let Ok(s) = std::fs::read_to_string("/proc/meminfo") {
        let kib: u64 = s.lines().find(|l| l.starts_with("MemTotal:"))?.split_whitespace().nth(1)?.parse().ok()?;
        return Some(kib * 1024);
    }
    first_line("sysctl", &["-n", "hw.memsize"])?.parse().ok()
}

/// `index, name, memory.total, memory.used` rows.
pub fn parse_gpus(csv: &str) -> Vec<Gpu> {
    csv.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            if f.len() != 4 {
                return None;
            }
            Some(Gpu {
                index: f[0].parse().ok()?,
                name: f[1].to_string(),
                memory_total_mib: f[2].parse().ok()?,
                memory_used_mib: f[3].parse().ok()?,
            })
        })
        .collect()
}

impl Facts {
    pub fn probe(paths: &Paths, cfg: &Config) -> Self {
        let mut f = Facts {
            os: format!("{} {}", std::env::consts::OS, first_line("uname", &["-r"]).unwrap_or_default())
                .trim()
                .to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu_cores: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            memory_bytes: memory_bytes(),
            ..Default::default()
        };
        for (t, _) in TOOLS {
            let v = if t == "nvidia-smi" {
                first_line(t, &["--version"]).or_else(|| first_line(t, &["-L"]))
            } else {
                first_line(t, &["--version"])
            };
            f.tools.insert(t.to_string(), v);
        }
        if f.tools.get("nvidia-smi").is_some_and(Option::is_some) {
            let out = Command::new("nvidia-smi")
                .args(["--query-gpu=index,name,memory.total,memory.used", "--format=csv,noheader,nounits"])
                .output();
            match out {
                Ok(o) if o.status.success() => f.gpus = Some(parse_gpus(&String::from_utf8_lossy(&o.stdout))),
                Ok(o) => {
                    f.gpu_error = Some(format!("nvidia-smi failed: {}", String::from_utf8_lossy(&o.stderr).trim()))
                }
                Err(e) => f.gpu_error = Some(format!("nvidia-smi: {e}")),
            }
        } else {
            f.gpu_error = Some("nvidia-smi not found: no NVIDIA GPU usable here".into());
        }
        if let Ok(root) = paths.root() {
            f.workspace_free_bytes = sys::free_bytes(&root).ok();
        }
        for e in &cfg.experiments {
            let ok = paths.python(&e.env).map(|p| p.exists()).unwrap_or(false);
            f.envs.insert(e.env.clone(), ok);
        }
        for d in cfg.datasets.keys() {
            let st = if paths.data().is_err() {
                DataState::Unknown
            } else {
                match manifest::status(paths, d) {
                    Ok(s) if s.complete() => DataState::Complete,
                    Ok(s) if !s.exists => DataState::Missing("not fetched".into()),
                    Ok(s) => DataState::Missing(format!("{} of {} files verified", s.ok, s.total)),
                    Err(e) => DataState::Missing(format!("manifest unreadable: {e:#}")),
                }
            };
            f.data.insert(d.clone(), st);
        }
        for d in cfg.datasets.values() {
            for s in &d.sources {
                if let Source::Dryad { token_env, client_id_env, client_secret_env, .. } = s {
                    let env_set = |v: &str| std::env::var(v).is_ok_and(|t| !t.trim().is_empty());
                    let minted = client_id_env.as_deref().is_some_and(env_set)
                        && client_secret_env.as_deref().is_some_and(env_set);
                    if (env_set(token_env) || minted) && !f.tokens_set.contains(token_env) {
                        f.tokens_set.push(token_env.clone());
                    }
                }
            }
        }
        f.setup = recipes::probe_setup(paths, cfg);
        f
    }

    pub fn has_tool(&self, t: &str) -> bool {
        self.tools.get(t).is_some_and(Option::is_some)
    }
}

/// Whether this machine can run an experiment.
#[derive(Debug, Clone, PartialEq)]
pub struct Assessment {
    pub id: String,
    /// "ready": everything is in place; "needs_setup": only env/data steps are missing; "blocked": this machine
    /// cannot run it (hardware, tools, disk, or the experiment is not runnable yet).
    pub readiness: &'static str,
    pub blockers: Vec<String>,
    /// Steps `synaptext measure` (or the family's scripts) would do first.
    pub setup: Vec<String>,
    pub warnings: Vec<String>,
    pub measure: Support,
    /// The family `setup.sh`'s answers for this experiment, when the family has one.
    pub family_setup: Option<recipes::SetupState>,
}

impl Assessment {
    pub fn runnable(&self) -> bool {
        self.blockers.is_empty()
    }
    pub fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "readiness": self.readiness,
            "blockers": self.blockers,
            "setup": self.setup,
            "warnings": self.warnings,
            "measure": self.measure.to_json(&self.id),
            "family_setup": self.family_setup.as_ref().map(recipes::SetupState::to_json),
        })
    }
}

/// The readiness of one experiment on a machine with `facts`. Pure.
pub fn assess(cfg: &Config, module_present: bool, e: &Experiment, f: &Facts) -> Assessment {
    let mut blockers = Vec::new();
    let mut setup = Vec::new();
    let mut warnings = Vec::new();

    if e.status == "planned" {
        blockers.push("status is planned: its run is not set up in this repository yet (docs/experiments.md)".into());
    }
    if !module_present {
        blockers.push(format!("run module {} is not in this checkout", e.module));
    }
    for err in cfg.launch_errors(e) {
        blockers.push(err);
    }

    if e.gpus > 0 {
        match &f.gpus {
            None => blockers.push(format!(
                "needs {} GPU(s); {}",
                e.gpus,
                f.gpu_error.as_deref().unwrap_or("no NVIDIA GPU found")
            )),
            Some(cards) => {
                let approved = cfg.approved_gpus();
                let need = e.gpu_mem_mib.unwrap_or(0);
                let fit: Vec<&Gpu> =
                    cards.iter().filter(|c| approved.contains(&c.index) && c.memory_total_mib >= need).collect();
                if fit.len() < e.gpus as usize {
                    let largest = cards.iter().map(|c| c.memory_total_mib).max().unwrap_or(0);
                    blockers.push(if need > 0 {
                        format!(
                            "needs {} GPU(s) with at least {need} MiB (gpu_mem_mib); this machine has {} card(s), the \
                             largest with {largest} MiB",
                            e.gpus,
                            cards.len()
                        )
                    } else {
                        format!("needs {} GPU(s); this machine has {} usable card(s)", e.gpus, fit.len())
                    });
                } else {
                    let ids: Vec<String> = fit.iter().map(|c| c.index.to_string()).collect();
                    warnings.push(format!(
                        "cards with enough memory: {}; pass one with --gpu (the gate checks it is idle or not full at launch)",
                        ids.join(", ")
                    ));
                }
            }
        }
    }

    let threads = e.procs.saturating_mul(e.threads_or(cfg.bench.cpu.threads_per_proc)) as usize;
    if f.cpu_cores > 0 && threads > f.cpu_cores {
        warnings.push(format!(
            "starts {} process(es) x {} thread(s) = {threads} threads on {} cores: it runs, slower",
            e.procs,
            e.threads_or(cfg.bench.cpu.threads_per_proc),
            f.cpu_cores
        ));
    }

    let floor = cfg.bench.disk.min_free_bytes();
    match f.workspace_free_bytes {
        Some(free) if free < floor => blockers.push(format!(
            "the workspace disk has {:.1} GiB free, below the profile's floor of {} GiB (disk.min_free_gb)",
            free as f64 / GIB as f64,
            cfg.bench.disk.min_free_gb
        )),
        Some(_) => {}
        None => warnings.push("free disk at the workspace is unknown".into()),
    }

    // `synaptext measure` builds the core env first for every experiment (its plan's env:core step), with uv.
    let core_missing = !f.envs.get("core").copied().unwrap_or(false);
    if !f.envs.get(&e.env).copied().unwrap_or(false) {
        setup.push(format!("build Python env {}", e.env));
    }
    if core_missing && e.env != "core" {
        setup.push("build Python env core (`synaptext measure` builds it for every experiment)".into());
    }
    if core_missing && !f.has_tool("uv") {
        blockers.push(
            "uv is not installed; it builds the core env, which `synaptext measure` builds first for every experiment \
             (https://docs.astral.sh/uv/)"
                .into(),
        );
    }
    for d in &e.datasets {
        match f.data.get(d) {
            Some(DataState::Complete) => {}
            Some(st) => {
                setup.push(format!("fetch dataset {d} ({})", st.label()));
                if let Some(ds) = cfg.datasets.get(d) {
                    for s in &ds.sources {
                        if let Source::Dryad { token_env, client_id_env, client_secret_env, .. } = s {
                            if !f.tokens_set.contains(token_env) {
                                let or = match (client_id_env, client_secret_env) {
                                    (Some(id), Some(sec)) => {
                                        format!(" (or its API client id and secret in ${id}, ${sec})")
                                    }
                                    _ => String::new(),
                                };
                                blockers.push(format!("dataset {d} downloads need a Dryad token in ${token_env}{or}"));
                            }
                        }
                    }
                }
            }
            None => blockers.push(format!("dataset {d} is not in pipeline/datasets/")),
        }
    }

    let st = f.setup.get(&e.id);
    for (step, c) in st.iter().flat_map(|st| [("env", &st.env), ("prepare", &st.prepare)]) {
        let script = st.map(|s| s.script.as_str()).unwrap_or_default();
        match c {
            recipes::Check::Done | recipes::Check::NotCovered(_) => {}
            recipes::Check::NotDone => setup.push(format!("{script} {step} {}", e.id)),
            recipes::Check::Cannot(why) => blockers.push(format!("{script} {step}: {why}")),
            recipes::Check::Unknown(why) => warnings.push(format!("{script} {step} {} --check: {why}", e.id)),
        }
    }

    let readiness = if !blockers.is_empty() {
        "blocked"
    } else if !setup.is_empty() {
        "needs_setup"
    } else {
        "ready"
    };
    Assessment {
        id: e.id.clone(),
        readiness,
        blockers,
        setup,
        warnings,
        measure: recipes::support(e, st),
        family_setup: st.cloned(),
    }
}

pub fn assess_all(paths: &Paths, cfg: &Config, f: &Facts) -> Vec<Assessment> {
    cfg.experiments.iter().map(|e| assess(cfg, e.module_file(paths).is_file(), e, f)).collect()
}

fn facts_json(paths: &Paths, cfg: &Config, f: &Facts) -> Value {
    let tools: Vec<Value> = TOOLS
        .iter()
        .map(|(t, why)| json!({"name": t, "found": f.has_tool(t), "version": f.tools.get(*t).cloned().flatten(), "used_for": why}))
        .collect();
    let gpus: Option<Vec<Value>> = f.gpus.as_ref().map(|g| {
        g.iter()
            .map(|c| json!({"index": c.index, "name": c.name, "memory_total_mib": c.memory_total_mib, "memory_used_mib": c.memory_used_mib}))
            .collect()
    });
    let vars: BTreeMap<&str, bool> = ["SYNAPTEXT_ROOT", "SYNAPTEXT_DATA", "SYNAPTEXT_RUNS", "SYNAPTEXT_PROFILE"]
        .into_iter()
        .map(|k| (k, std::env::var_os(k).is_some_and(|v| !v.is_empty())))
        .collect();
    json!({
        "os": f.os,
        "arch": f.arch,
        "cpu_cores": f.cpu_cores,
        "memory_bytes": f.memory_bytes,
        "workspace": paths.to_json(),
        "env_vars_set": vars,
        "disk": {"workspace_free_bytes": f.workspace_free_bytes, "floor_bytes": cfg.bench.disk.min_free_bytes()},
        "gpus": gpus,
        "gpu_error": f.gpu_error,
        "tools": tools,
        "envs": f.envs,
        "datasets": f.data.iter().map(|(k, v)| (k.clone(), json!(v.label()))).collect::<BTreeMap<_, _>>(),
    })
}

pub fn cmd(paths: &Paths, cfg: &Config) -> Result<()> {
    let f = Facts::probe(paths, cfg);
    print!("{}", render(paths, cfg, &f, &assess_all(paths, cfg, &f)));
    Ok(())
}

pub fn json(paths: &Paths, cfg: &Config) -> Result<Doc> {
    let f = Facts::probe(paths, cfg);
    let a = assess_all(paths, cfg, &f);
    Ok(Doc::ok(json!({
        "command": "doctor",
        "ok": true,
        "machine": facts_json(paths, cfg, &f),
        "experiments": a.iter().map(Assessment::to_json).collect::<Vec<_>>(),
    })))
}

fn gib(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / GIB as f64)
}

pub fn render(paths: &Paths, cfg: &Config, f: &Facts, all: &[Assessment]) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let _ = writeln!(s, "Machine");
    let _ = writeln!(s, "  os        {} ({})", f.os, f.arch);
    let _ = writeln!(s, "  cpu       {} cores", f.cpu_cores);
    let _ = writeln!(s, "  memory    {}", f.memory_bytes.map(gib).unwrap_or_else(|| "unknown".into()));
    match &f.gpus {
        Some(g) if !g.is_empty() => {
            for c in g {
                let _ = writeln!(
                    s,
                    "  gpu {}     {}, {} MiB ({} MiB in use)",
                    c.index, c.name, c.memory_total_mib, c.memory_used_mib
                );
            }
        }
        Some(_) => {
            let _ = writeln!(s, "  gpu       none (nvidia-smi found no card)");
        }
        None => {
            let _ = writeln!(s, "  gpu       none ({})", f.gpu_error.as_deref().unwrap_or("not probed"));
        }
    }
    let _ = writeln!(s, "\nWorkspace");
    for line in paths.env_summary().lines() {
        let _ = writeln!(s, "  {line}");
    }
    let _ = writeln!(
        s,
        "  disk      {} free at the workspace, floor {} GiB",
        f.workspace_free_bytes.map(gib).unwrap_or_else(|| "unknown".into()),
        cfg.bench.disk.min_free_gb
    );
    let _ = writeln!(s, "\nTools");
    for (t, why) in TOOLS {
        let v = f.tools.get(t).cloned().flatten();
        let _ = writeln!(
            s,
            "  {:<11} {}",
            t,
            match v {
                Some(v) => v,
                None => format!("MISSING (needed for: {why})"),
            }
        );
    }
    let _ = writeln!(
        s,
        "\nExperiments (here = can this machine run it; measure = whether `synaptext measure` drives its setup, data \
         and run, and whether that has been run end to end on a fresh machine)"
    );
    for a in all {
        let r = match &a.measure {
            Support::Wired => match recipes::run_end_to_end(&a.id) {
                Some((job, commit)) => format!("yes, run end to end at {commit} (job {job})"),
                None => "yes, not yet run end to end".to_string(),
            },
            Support::NotWired(_) => "no".to_string(),
        };
        let _ = writeln!(s, "  {:<6} here: {:<11} measure: {r}", a.id, a.readiness);
        for b in &a.blockers {
            let _ = writeln!(s, "           blocked: {b}");
        }
        for x in &a.setup {
            let _ = writeln!(s, "           to do:   {x}");
        }
        for w in &a.warnings {
            let _ = writeln!(s, "           note:    {w}");
        }
        if let Support::NotWired(why) = &a.measure {
            let _ = writeln!(s, "           measure: {why}");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::testutil::fixture;

    const EXPS: &str = r#"
[[experiment]]
id = "CPU"
title = "t"
name = "t"
family = "inner_speech_eeg"
env = "core"
module = "families.fam.run"
procs = 10
datasets = ["ds"]
methods = ["m"]
tolerance_points = 0.5
status = "done"

[[experiment]]
id = "BIG"
title = "t"
name = "t"
family = "fam"
env = "famenv"
module = "families.fam.run"
procs = 1
gpus = 1
gpu_mem_mib = 79872
datasets = ["tok"]
methods = ["m2"]
tolerance_points = 2.0
status = "ready"

[[experiment]]
id = "PLAN"
title = "t"
name = "t"
family = "fam"
env = "core"
module = "families.fam.run"
procs = 1
status = "planned"
"#;
    const DS: &str = "name = \"ds\"\ndescription = \"d\"\nlicense = \"CC0\"\ndest = \"ds\"\n\
                      [[source]]\nkind = \"s3\"\nbucket_url = \"https://x\"\nprefix = \"p/\"\n";
    const TOK: &str = "name = \"tok\"\ndescription = \"d\"\nlicense = \"CC0\"\ndest = \"tok\"\n\
                       [[source]]\nkind = \"dryad\"\ndoi = \"doi:x\"\ntoken_env = \"DRYAD_TOKEN\"\n";

    fn machine(gpus: Option<Vec<Gpu>>) -> Facts {
        let mut f = Facts {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_cores: 8,
            workspace_free_bytes: Some(500 * GIB),
            gpus,
            ..Default::default()
        };
        f.tools.insert("uv".into(), Some("uv 0.9".into()));
        f.envs.insert("core".into(), true);
        f.data.insert("ds".into(), DataState::Complete);
        f.data.insert("tok".into(), DataState::Missing("not fetched".into()));
        f
    }

    fn card(index: u32, mib: u64) -> Gpu {
        Gpu { index, name: "A100".into(), memory_total_mib: mib, memory_used_mib: 0 }
    }

    #[test]
    fn cpu_experiment_is_ready_when_env_and_data_are_there() {
        let fx = fixture(EXPS, &[("ds", DS), ("tok", TOK)]);
        let cpu = fx.cfg.experiment("CPU").unwrap();
        let a = assess(&fx.cfg, true, cpu, &machine(None));
        assert_eq!(a.readiness, "ready", "{a:?}");
        assert!(a.warnings.iter().any(|w| w.contains("20 threads on 8 cores")), "{a:?}");
        assert_eq!(a.measure, Support::Wired);

        let mut f = machine(None);
        f.envs.insert("core".into(), false);
        f.data.insert("ds".into(), DataState::Missing("3 of 150 files verified".into()));
        let a = assess(&fx.cfg, true, cpu, &f);
        assert_eq!(a.readiness, "needs_setup");
        assert_eq!(a.setup, ["build Python env core", "fetch dataset ds (3 of 150 files verified)"]);

        f.tools.insert("uv".into(), None);
        f.workspace_free_bytes = Some(GIB / 2);
        let a = assess(&fx.cfg, true, cpu, &f);
        assert_eq!(a.readiness, "blocked");
        assert!(a.blockers.iter().any(|b| b.contains("uv is not installed")), "{a:?}");
        assert!(a.blockers.iter().any(|b| b.contains("below the profile's floor")), "{a:?}");
    }

    #[test]
    fn gpu_experiment_needs_a_card_with_enough_memory_and_its_token() {
        let fx = fixture(EXPS, &[("ds", DS), ("tok", TOK)]);
        let big = fx.cfg.experiment("BIG").unwrap();
        let a = assess(&fx.cfg, true, big, &machine(None));
        assert_eq!(a.readiness, "blocked");
        assert!(a.blockers.iter().any(|b| b.contains("needs 1 GPU(s)")), "{a:?}");

        let a = assess(&fx.cfg, true, big, &machine(Some(vec![card(4, 24576), card(5, 40960)])));
        assert!(
            a.blockers.iter().any(|b| b.contains("at least 79872 MiB") && b.contains("largest with 40960 MiB")),
            "{a:?}"
        );

        let mut f = machine(Some(vec![card(4, 81920)]));
        f.envs.insert("famenv".into(), true);
        // measure builds the core env for every experiment: without it, uv is needed even for famenv's
        let mut g = f.clone();
        g.envs.insert("core".into(), false);
        g.tools.insert("uv".into(), None);
        let a = assess(&fx.cfg, true, big, &g);
        assert!(a.setup.iter().any(|s| s.starts_with("build Python env core")), "{a:?}");
        assert!(a.blockers.iter().any(|b| b.contains("uv is not installed")), "{a:?}");
        let a = assess(&fx.cfg, true, big, &f);
        assert!(!a.blockers.iter().any(|b| b.contains("GPU")), "{a:?}");
        assert!(a.blockers.iter().any(|b| b.contains("$DRYAD_TOKEN")), "missing data needs the token: {a:?}");
        assert!(a.warnings.iter().any(|w| w.contains("cards with enough memory: 4")), "{a:?}");
        f.tokens_set.push("DRYAD_TOKEN".into());
        let a = assess(&fx.cfg, true, big, &f);
        assert_eq!(a.readiness, "needs_setup", "{a:?}");
        assert!(matches!(a.measure, Support::NotWired(_)));
    }

    #[test]
    fn planned_or_missing_module_blocks() {
        let fx = fixture(EXPS, &[("ds", DS), ("tok", TOK)]);
        let a = assess(&fx.cfg, true, fx.cfg.experiment("PLAN").unwrap(), &machine(None));
        assert!(a.blockers.iter().any(|b| b.contains("planned")), "{a:?}");
        let a = assess(&fx.cfg, false, fx.cfg.experiment("CPU").unwrap(), &machine(None));
        assert!(a.blockers.iter().any(|b| b.contains("not in this checkout")), "{a:?}");
        let v = a.to_json();
        assert_eq!(v["readiness"], "blocked");
        assert!(v["measure"]["supported"].is_boolean() && v["measure"]["run_end_to_end"].is_boolean(), "{v}");
        assert!(v.get("verdict").is_none() && v.get("reproduce").is_none(), "the keys' old names are gone: {v}");
    }

    #[test]
    fn parses_nvidia_smi_rows() {
        let g = parse_gpus("0, NVIDIA A100-SXM4-80GB, 81920, 5\n1, NVIDIA A100-SXM4-80GB, 81920, 40000\nbad\n");
        assert_eq!(g.len(), 2);
        assert_eq!(
            g[1],
            Gpu { index: 1, name: "NVIDIA A100-SXM4-80GB".into(), memory_total_mib: 81920, memory_used_mib: 40000 }
        );
    }

    #[test]
    fn render_names_blockers_and_measure_support() {
        let fx = fixture(EXPS, &[("ds", DS), ("tok", TOK)]);
        let f = machine(None);
        let all = assess_all(&fx.paths, &fx.cfg, &f);
        let text = render(&fx.paths, &fx.cfg, &f, &all);
        assert!(text.contains("  BIG    here: blocked     measure: no"), "{text}");
        assert!(text.contains("uv          uv 0.9"), "{text}");
        assert!(text.contains("git         MISSING"), "{text}");
    }
}
