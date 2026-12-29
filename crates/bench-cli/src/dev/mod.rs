//! The development layer's commands (docs/design/dev-layer.md, milestone M1a): `synaptext dev new`, `synaptext dev check`,
//! `synaptext dev setup` (a local protocol's view, docs/views.md), `synaptext train`, `synaptext test`,
//! `synaptext compare` and `synaptext tune` (a val-only search over knobs, `tune.rs`).
//!
//! A dev run is the card's driver (`[driver] module`, e.g. families/reading_eeg/dev/wang.py) started one stage per job
//! from the core env, with the resolved config (`resolve.rs`, docs/design/dev-layer.md 3.12). Every stage is a job of the
//! same registry, behind the same gates, as `synaptext run`: `prepare` and `record` on CPU, one `train` / `test` job per
//! seed, each on one card; with fewer cards than seeds the seeds queue for the cards. Dev records go to the project's
//! `records/` (an anchor's to its run dir under `$SYNAPTEXT_RUNS/_dev/_anchors/`), never to results/.

pub(crate) mod compare;
pub(crate) mod fork;
pub(crate) mod ledger;
pub(crate) mod prereg;
pub(crate) mod project;
pub(crate) mod resolve;
pub(crate) mod tune;

use crate::config::{Config, Experiment};
use crate::output::{self, Doc};
use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use project::Loaded;
use resolve::{Arm, Resolved};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(clap::Subcommand)]
pub enum DevCmd {
    /// Make a project: bench-project.toml, a starter config (the card's recipe under its default protocol),
    /// records/, .gitignore; with --fork, also a fork of the card's upstream tree in fork/.
    New {
        /// The project directory (created; must not exist or be empty).
        dir: PathBuf,
        /// The method card to build on (pipeline/zoo/<method>/method.toml).
        #[arg(long = "from")]
        from: String,
        /// Also make fork/: the pinned upstream tree with the card's patch series, tagged synaptext/upstream, branch dev.
        #[arg(long)]
        fork: bool,
        /// The protocol (default: the card's protocols.default).
        #[arg(long)]
        protocol: Option<String>,
    },
    /// Check a config against its card and protocol (knobs, protected keys, replaced symbols, the fork's tree and
    /// protected paths) and show what `synaptext train` would run. Starts nothing.
    Check {
        /// The dev config (configs/<name>.toml in a project).
        config: PathBuf,
        /// Without a workspace: skip the checks of the pinned clone.
        #[arg(long = "static")]
        static_only: bool,
        /// Check the config's anchor instead (its delta dropped).
        #[arg(long)]
        anchor: bool,
    },
    /// Build the card's view of a config's local protocol (`local:<name>@<v>`; docs/views.md): the view spec, then
    /// the card's view builder and manifest builder in its env, as the driver's `setup` stage: a CPU job that builds
    /// files and fits no model. Once per method, protocol and builder version; train, test and compare then run on it
    /// as on the bench's protocols.
    Setup {
        /// The dev config (configs/<name>.toml in a project) whose local protocol to build the view of.
        config: PathBuf,
    },
    /// Preregister a config's test comparison before its first test use: the hypothesis, the expected direction, the
    /// headline metric, the protocol and the [compare] block, in .bench/prereg/<config>.json. Written once; `synaptext
    /// test` and the ledger check it, and `synaptext compare` reports it.
    Prereg {
        /// The dev config (configs/<name>.toml in a project) to preregister.
        config: PathBuf,
        /// What the change should do, in a sentence (at most 500 characters).
        #[arg(long)]
        hypothesis: String,
        /// better, worse, or different (either way), on the headline metric against the anchor.
        #[arg(long, default_value = "better")]
        direction: String,
    },
    /// An anchor's test cells against our measured record of the protocol's [drift] experiment, each within or
    /// outside its tolerance; `unreferenced` when the protocol names no record for the method. Exit 1 when a cell is
    /// outside the tolerance.
    Drift {
        /// The anchor run dir ($SYNAPTEXT_RUNS/_dev/_anchors/<key>/<run_id>), or its test evaluation dir.
        run: PathBuf,
    },
}

#[derive(clap::Args)]
pub struct TrainArgs {
    /// The dev config (configs/<name>.toml in a project).
    pub config: PathBuf,
    /// Run the config's anchor: the card's measurement recipe on the pinned tree, same protocol and seeds.
    #[arg(long)]
    pub anchor: bool,
    /// GPU index to use (repeat for more; one seed per GPU at a time). An example card that fits on CPU takes none.
    #[arg(long = "gpu")]
    pub gpus: Vec<u32>,
    /// Continue the run with this id (stages already done are skipped by the driver).
    #[arg(long, conflicts_with = "run_id")]
    pub resume: Option<String>,
    /// Use this run id: start the run, or continue it when it exists (for pipelines, which fix their ids up front
    /// and may restart a stage after a preemption).
    #[arg(long)]
    pub run_id: Option<String>,
    /// Resolve and show the plan; start nothing, write nothing.
    #[arg(long)]
    pub dry_run: bool,
}

#[derive(clap::Args)]
pub struct TestArgs {
    /// The dev config (configs/<name>.toml in a project) whose run to evaluate.
    pub config: PathBuf,
    /// The run whose checkpoints to evaluate (its id from `synaptext train`).
    #[arg(long)]
    pub run: String,
    /// The config's anchor run.
    #[arg(long)]
    pub anchor: bool,
    /// The split to evaluate: test (val is evaluated by `synaptext train`).
    #[arg(long, default_value = "test")]
    pub split: String,
    /// GPU index to use (repeat for more; one seed per GPU at a time). An example card that fits on CPU takes none.
    #[arg(long = "gpu")]
    pub gpus: Vec<u32>,
}

/// `synaptext tune`: a grid or random search over a card's knobs, scored on val only (`tune.rs`).
#[derive(clap::Subcommand)]
pub enum TuneCmd {
    /// Write a starter search space for a config, `tunes/<name>.toml` in its project, with the card's knobs as
    /// comments. Edit it before the first `synaptext tune run`, which locks it.
    New {
        /// The base config (configs/<name>.toml in a project).
        config: PathBuf,
        /// The tune's name: letters, digits, '-' or '_'.
        #[arg(long)]
        name: String,
    },
    /// Check the space, lock it at the first trial, train each trial on val (`synaptext train`, one trial per GPU at
    /// a time, every trial counted in the ledger as it starts), then choose on val and write the chosen config, to be
    /// trained again at the card's seeds, preregistered and tested. Resumes a tune that stopped. Never touches test.
    Run {
        /// The space file (tunes/<name>.toml).
        space: PathBuf,
        /// GPU index to use (repeat for more; one trial per GPU at a time).
        #[arg(long = "gpu")]
        gpus: Vec<u32>,
        /// Show the trials and what would run; start nothing, write nothing.
        #[arg(long)]
        dry_run: bool,
        /// Choose among the trials that finished when some failed (the failed ones stay counted).
        #[arg(long)]
        allow_failed: bool,
    },
    /// A tune's state: its lock, its trials with their val scores, the choice and the tuning count.
    Show {
        /// The space file (tunes/<name>.toml).
        space: PathBuf,
    },
}

#[derive(clap::Args)]
pub struct CompareArgs {
    /// A run's records dir (`records/<config>/<run_id>`), or one of its evaluation dirs.
    pub run: PathBuf,
    /// The split whose evaluations to compare: val (always exploratory) or test (after `synaptext test` of both runs).
    #[arg(long, default_value = "val")]
    pub split: String,
    /// Compare against this run dir instead of the anchor.
    #[arg(long)]
    pub against: Option<PathBuf>,
    /// Mark the comparison exploratory (always so on val).
    #[arg(long)]
    pub exploratory: bool,
}

/// Progress lines: stdout in text mode, stderr under --json (stdout then carries only the document).
#[derive(Clone, Copy)]
pub struct Say {
    json: bool,
}

impl Say {
    pub fn new(json: bool) -> Self {
        Say { json }
    }
    pub fn line(&self, s: &str) {
        if self.json {
            eprintln!("{s}");
        } else {
            println!("{s}");
        }
    }
}

/// Runs a dev command; prints its text (or nothing under --json) and returns its document.
pub fn dispatch(paths: &Paths, cfg: &Config, cmd: Command, json: bool) -> Result<Doc> {
    let say = Say::new(json);
    match cmd {
        Command::Dev(DevCmd::New { dir, from, fork, protocol }) => {
            cmd_new(paths, &dir, &from, fork, protocol.as_deref(), say)
        }
        Command::Dev(DevCmd::Check { config, static_only, anchor }) => {
            cmd_check(paths, &config, static_only, anchor, say)
        }
        Command::Dev(DevCmd::Setup { config }) => cmd_setup(paths, cfg, &config, say),
        Command::Dev(DevCmd::Prereg { config, hypothesis, direction }) => {
            cmd_prereg(paths, &config, &hypothesis, &direction, say)
        }
        Command::Dev(DevCmd::Drift { run }) => {
            let (doc, text) = compare::drift_cmd(paths, &run)?;
            if !json {
                print!("{text}");
            }
            Ok(doc)
        }
        Command::Train(a) => cmd_train(paths, cfg, &a, say),
        Command::Tune(t) => cmd_tune(paths, cfg, t, say),
        Command::Test(a) => cmd_test(paths, cfg, &a, say),
        Command::Compare(a) => {
            let (doc, text) = compare::cmd(
                paths,
                &compare::Args { run: a.run, split: a.split, against: a.against, exploratory: a.exploratory },
            )?;
            if !json {
                print!("{text}");
            }
            Ok(doc)
        }
    }
}

pub enum Command {
    Dev(DevCmd),
    Train(TrainArgs),
    Tune(TuneCmd),
    Test(TestArgs),
    Compare(CompareArgs),
}

// -------------------------------------------------------------------------------------------------------- prereg
fn cmd_prereg(paths: &Paths, config: &Path, hypothesis: &str, direction: &str, say: Say) -> Result<Doc> {
    let loaded = project::load_config(config)?;
    let (protocol, protocol_sha, _) = resolve::load_protocol_at(paths, &loaded.cfg.protocol)?;
    let headline = loaded.cfg.compare.headline.clone().unwrap_or_else(|| protocol.metrics.headline.clone());
    if !protocol.metrics.primary.contains(&headline) {
        bail!(
            "compare.headline {headline:?} is not one of the protocol's primary metrics {:?}",
            protocol.metrics.primary
        );
    }
    let state = loaded.project.state();
    let tune = tune::chosen_summary(&loaded, "preregistered")?;
    let doc = prereg::document(
        &prereg::Statement {
            config: &loaded.name,
            hypothesis,
            direction,
            headline: &headline,
            protocol_id: &protocol.id,
            protocol_sha256: &protocol_sha,
            compare_sha256: &resolve::compare_sha(&loaded.cfg.compare),
            compare: serde_json::to_value(&loaded.cfg.compare)?,
            tune,
        },
        &chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
    )?;
    let (written, doc) = prereg::write(&state, &ledger::read(&state)?, doc)?;
    let file = prereg::path(&state, &loaded.name);
    say.line(&format!(
        "{} {} ({}, sha256 {}): {} on {}, {}",
        if written { "preregistered" } else { "already preregistered, unchanged:" },
        loaded.name,
        file.display(),
        doc["sha256"].as_str().map_or("?", |s| &s[..12]),
        doc["direction"].as_str().unwrap_or("?"),
        headline,
        doc["hypothesis"].as_str().unwrap_or_default()
    ));
    Ok(Doc::ok(json!({"command": "dev prereg", "ok": true, "config": loaded.name, "written": written,
                      "path": path_arg(&file), "preregistration": doc})))
}

// ----------------------------------------------------------------------------------------------------------- new
fn cmd_new(paths: &Paths, dir: &Path, method: &str, with_fork: bool, protocol: Option<&str>, say: Say) -> Result<Doc> {
    let card = resolve::load_card(&paths.repo, method)?;
    if card.status == crate::zoo::CardStatus::Example {
        if with_fork {
            bail!(
                "{method} is an example card: its code is the bench's own, so there is no upstream to fork; a \
                   variant of it changes its knobs"
            );
        }
        if protocol.is_none_or(|p| !p.starts_with("local:")) {
            bail!(
                "{method} is an example card: it runs on local protocols only (--protocol local:<name>@<v>; \
                   synaptext protocol list)"
            );
        }
    }
    let protocol = protocol.unwrap_or(&card.protocols.default).to_string();
    if protocol.starts_with("local:") {
        // a local protocol: the card must accept its dataset's modality and task ([data] accepts)
        let (p, _, _) = resolve::load_protocol_at(paths, &protocol)?;
        let ws = crate::data::workspace(paths)?;
        for d in &p.datasets {
            let (modality, task, _) = resolve::local_dataset(&ws, d)?;
            resolve::card_accepts(&card, &modality, &task)?;
        }
    } else if !card.protocols.allowed.contains(&protocol) {
        bail!("card {method} does not allow protocol {protocol} (allowed: {})", card.protocols.allowed.join(", "));
    }
    let name = dir
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| project::segment(n))
        .with_context(|| {
            format!("{}: the directory name is the project name: letters, digits, '.', '-' or '_'", dir.display())
        })?
        .to_string();
    if dir.exists() && std::fs::read_dir(dir)?.next().is_some() {
        bail!("{} exists and is not empty", dir.display());
    }
    std::fs::create_dir_all(dir.join(project::CONFIGS_DIR))?;
    std::fs::create_dir_all(dir.join(project::RECORDS_DIR))?;
    let pf = project::ProjectFile { name: name.clone(), bench: Some(commit(&paths.repo)), note: None };
    std::fs::write(
        dir.join(project::PROJECT_FILE),
        format!("# A dev-layer project (docs/design/dev-layer.md 2.0)\n{}", toml::to_string(&pf)?),
    )?;
    std::fs::write(dir.join(".gitignore"), "fork/\n.bench/\n")?;
    std::fs::write(dir.join(project::RECORDS_DIR).join(".gitkeep"), "")?;
    let cfg_name = format!("{}_{}.toml", method, protocol.replace("local:", "local-").replace('@', "-"));
    let cfg_path = dir.join(project::CONFIGS_DIR).join(&cfg_name);
    let mut starter = project::starter_config(method, &protocol, with_fork, &card.hooks.replace, &card.seeds);
    if card.status == crate::zoo::CardStatus::Example {
        // an example card is never measured: its anchor is the card's default recipe
        starter = starter
            .replace("the measurement recipe of", "the default recipe of the example card")
            .replace("anything unset keeps the measurement value", "anything unset keeps the card's value")
            .replace("the measurement seeds", "the card's seeds");
    }
    std::fs::write(&cfg_path, starter)?;
    let _ = fork::git(dir, &["init", "-q"]);
    say.line(&format!("project {name} in {}: {}", dir.display(), cfg_path.display()));
    let fork_doc = if with_fork {
        let made = fork::create(&paths.repo, paths.root().ok().as_deref(), &card, &dir.join("fork"))?;
        say.line(&format!(
            "fork {} from {} ({}, branch {})",
            dir.join("fork").display(),
            made["source"],
            made["upstream"],
            fork::BRANCH
        ));
        made
    } else {
        Value::Null
    };
    Ok(Doc::ok(json!({
        "command": "dev new", "ok": true, "project": name, "dir": dir.display().to_string(),
        "config": cfg_path.display().to_string(), "method": method, "protocol": protocol, "fork": fork_doc,
    })))
}

fn commit(repo: &Path) -> String {
    fork::git(repo, &["rev-parse", "--short", "HEAD"]).unwrap_or_else(|_| "unknown".into())
}

// ----------------------------------------------------------------------------------------------------------- setup
fn cmd_setup(paths: &Paths, cfg: &Config, config: &Path, say: Say) -> Result<Doc> {
    let loaded = project::load_config(config)?;
    let r = resolve::resolve_with(paths, &loaded, Arm::Anchor, true, true)?;
    let Some(local) = r.local.clone() else {
        bail!(
            "{} is not a local protocol: its view is the bench's ({}); `synaptext dev setup` builds views of local \
             protocols (local:<name>@<v>)",
            r.protocol.id,
            r.protocol.view
        );
    };
    refuse_problems(&r, say)?;
    let data = r.card.data.as_ref().context("the card has no [data]")?;
    if data.manifest_builder.is_none() {
        bail!("card {} names no [data] manifest_builder: its driver has no split manifest to score against", r.card.id);
    }
    let done = |v: &Value, built: bool| {
        Doc::ok(json!({"command": "dev setup", "ok": true, "built": built, "method": r.card.id,
                       "protocol": r.protocol.id, "dataset": local.dataset,
                       "modality": local.modality, "task": local.task, "root": path_arg(&local.root),
                       "setup": v}))
    };
    if let Ok(v) = &local.setup {
        say.line(&format!(
            "the view of {} for {} is built: {} (manifest sha256 {})",
            r.protocol.id,
            r.card.id,
            v["view"].as_str().unwrap_or_default(),
            v["manifest_sha256"].as_str().unwrap_or_default().get(..12).unwrap_or_default()
        ));
        return Ok(done(v, false));
    }
    let root = &local.root;
    std::fs::create_dir_all(root)?;
    let ws = crate::data::workspace(paths)?;
    let spec = root.join("spec.json");
    let args = vec![
        "-m".to_string(),
        "synaptext.datacard".into(),
        "view-spec".into(),
        "--workspace".into(),
        path_arg(&ws),
        "--protocol".into(),
        r.protocol.id.clone(),
        "--out".into(),
        path_arg(&spec),
    ];
    let (doc, code) = crate::data::run_module(paths, None, args)?;
    if code != 0 {
        bail!("the view spec of {}: {}", r.protocol.id, doc["error"].as_str().unwrap_or("refused"));
    }
    say.line(&format!("spec     {} ({} recordings, {})", spec.display(), doc["recordings"], doc["by_role"]));
    let resolved_file = root.join("resolved.json");
    write_json(&resolved_file, &r.value)?;
    let job = format!(
        "dev-setup-{}-{}",
        r.card.id,
        local.root.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()).unwrap_or("view").replace('@', "-")
    );
    let args = vec![
        "setup".to_string(),
        "--resolved".into(),
        path_arg(&resolved_file),
        "--raw".into(),
        path_arg(root),
        "--spec".into(),
        path_arg(&spec),
    ];
    let line = |s: &str| say.line(s);
    crate::jobs::launch_and_wait(paths, cfg, &stage(&r, job, args, false)?, &[], &line)?;
    let stage_doc = compare::read_json(&root.join("stage.json")).context("the setup stage wrote no stage.json")?;
    let v = setup_record(&r, &doc, &stage_doc)?;
    write_json(&root.join(resolve::SETUP_FILE), &v)?;
    let checked = resolve::read_setup(root, &r.card, r.value["protocol"]["sha256"].as_str().unwrap_or_default())
        .map_err(|e| anyhow::anyhow!("the view just built does not check: {e}"))?;
    // the attestation's counts are the builder's own (LibriBrain: runs and windows; the example: items)
    let attested: Vec<String> = checked["attest"]
        .as_object()
        .into_iter()
        .flatten()
        .filter(|(k, v)| k.as_str() != "ok" && v.is_u64())
        .map(|(k, v)| format!("{v} {k}"))
        .collect();
    say.line(&format!(
        "view     {} ({} attested against the items)\nmanifest {} (sha256 {})",
        checked["view"].as_str().unwrap_or_default(),
        if attested.is_empty() { "all".to_string() } else { attested.join(", ") },
        checked["manifest"].as_str().unwrap_or_default(),
        checked["manifest_sha256"].as_str().unwrap_or_default().get(..12).unwrap_or_default()
    ));
    say.line(&format!(
        "next     synaptext train {} --anchor{}",
        config.display(),
        if on_cpu(&r.card) { "" } else { " --gpu N" }
    ));
    Ok(done(&checked, true))
}

/// setup.json: what `synaptext dev setup` built, for resolve to check before every run (resolve::read_setup).
fn setup_record(r: &Resolved, spec: &Value, stage: &Value) -> Result<Value> {
    let d = r.card.data.as_ref().context("the card has no [data]")?;
    if stage["attest"]["ok"] != json!(true) {
        bail!("the manifest builder's attestation did not pass: {}", stage["attest"]);
    }
    let mut v = json!({
        "schema": resolve::SETUP_SCHEMA,
        "method": r.card.id,
        "protocol": r.protocol.id,
        "protocol_sha256": r.value["protocol"]["sha256"],
        "dataset_sha256": spec["dataset_sha256"],
        "spec_sha256": spec["spec_sha256"],
        "view_builder": d.view_builder,
        "view_builder_version": d.view_builder_version,
        "manifest_builder": d.manifest_builder,
        "attest": stage["attest"],
        "counts": stage["counts"],
    });
    for k in ["view", "view_map", "view_map_sha256", "manifest", "manifest_sha256"] {
        if !stage[k].is_string() {
            bail!("the setup stage's stage.json has no {k}");
        }
        v[k] = stage[k].clone();
    }
    Ok(v)
}

// ----------------------------------------------------------------------------------------------------------- check
fn arm(anchor: bool) -> Arm {
    if anchor {
        Arm::Anchor
    } else {
        Arm::Variant
    }
}

fn cmd_check(paths: &Paths, config: &Path, static_only: bool, anchor: bool, say: Say) -> Result<Doc> {
    let loaded = project::load_config(config)?;
    let r = resolve::resolve(paths, &loaded, arm(anchor), !static_only)?;
    for w in &r.warnings {
        say.line(&format!("warning: {w}"));
    }
    for p in &r.problems {
        say.line(&format!("error: {p}"));
    }
    say.line(&format!(
        "{} {} on {} under {}: {} problem(s), {} warning(s); anchor {}",
        r.value["kind"].as_str().unwrap_or_default(),
        r.value["config"].as_str().unwrap_or_default(),
        r.value["method"]["upstream"].as_str().unwrap_or_default(),
        r.protocol.id,
        r.problems.len(),
        r.warnings.len(),
        r.anchor_key()
    ));
    let code = if r.problems.is_empty() { output::OK } else { output::ERROR };
    Ok(Doc {
        value: json!({"command": "dev check", "ok": code == 0, "exit_code": code, "problems": r.problems,
                      "warnings": r.warnings, "resolved": r.value}),
        code,
    })
}

// ----------------------------------------------------------------------------------------------------------- runs
/// Where a run lives: its raw dir (driver outputs) and its records dir (the evaluation dirs).
struct RunDirs {
    raw: PathBuf,
    records: PathBuf,
}

fn run_dirs(paths: &Paths, loaded: &Loaded, r: &Resolved, run_id: &str) -> Result<RunDirs> {
    let dev = paths.runs()?.join("_dev");
    Ok(if r.value["kind"] == json!("anchor") {
        let raw = dev.join("_anchors").join(r.anchor_key()).join(run_id);
        RunDirs { records: raw.clone(), raw }
    } else {
        RunDirs {
            raw: dev.join(&loaded.project.file.name).join(&loaded.name).join(run_id),
            records: loaded.project.dir.join(project::RECORDS_DIR).join(&loaded.name).join(run_id),
        }
    })
}

fn new_run_id(kind: &str) -> String {
    format!("{}-{}", chrono::Utc::now().format("%Y%m%dT%H%M%SZ"), if kind == "anchor" { "anchor" } else { "dev" })
}

/// The job experiment of one stage: the card's driver in the core env, with the protocol's datasets for the data gate.
fn stage(r: &Resolved, id: String, args: Vec<String>, gpu: bool) -> Result<Experiment> {
    let driver = r.card.driver.as_ref().context("the card has no [driver]")?;
    Ok(Experiment {
        title: format!(
            "dev {} {} ({})",
            r.value["kind"].as_str().unwrap_or_default(),
            r.value["config"].as_str().unwrap_or_default(),
            r.card.id
        ),
        id,
        name: None,
        issue: None,
        family: r.card.family.clone(),
        env: "core".into(),
        module: driver.module.clone(),
        args,
        procs: 1,
        threads: None,
        cores_per_proc: None,
        gpus: u32::from(gpu),
        gpu_mem_mib: gpu.then_some(r.card.resources.gpu_mem_mib),
        gpu_args: vec![],
        // a local dataset has no fetch manifest: its view was checked when `synaptext dev setup` built it
        datasets: r.protocol.datasets.iter().filter(|d| !d.starts_with("local:")).cloned().collect(),
        methods: vec![],
        tolerance_points: None,
        tolerance_count: 0,
        criterion: Default::default(),
        relative_fraction: None,
        ranges: Default::default(),
        setup_differences: vec![],
        seed_values: None,
        status: "ready".into(),
        finding: None,
    })
}

fn path_arg(p: &Path) -> String {
    p.display().to_string()
}

/// Runs one stage per seed, the seeds queued for the cards (one at a time per card). Every seed is tried; returns
/// the seeds that failed with their errors.
fn per_seed(
    paths: &Paths,
    cfg: &Config,
    gpus: &[u32],
    seeds: &[i64],
    make: &(dyn Fn(i64) -> Result<Experiment> + Sync),
    say: Say,
) -> Vec<(i64, String)> {
    let queue = Mutex::new(seeds.iter().copied().collect::<VecDeque<i64>>());
    let failed = Mutex::new(Vec::new());
    let line = |s: &str| say.line(s);
    // the guard is dropped inside the call: the queue is never locked while a job runs
    let next = || queue.lock().ok().and_then(|mut q| q.pop_front());
    // no GPU: an example card's fit on CPU, one seed at a time
    let lanes: Vec<Vec<u32>> = if gpus.is_empty() { vec![vec![]] } else { gpus.iter().map(|&g| vec![g]).collect() };
    std::thread::scope(|sc| {
        for g in &lanes {
            let (next, failed, line) = (&next, &failed, &line);
            sc.spawn(move || {
                while let Some(seed) = next() {
                    let r = make(seed).and_then(|exp| crate::jobs::launch_and_wait(paths, cfg, &exp, g, line));
                    if let Err(e) = r {
                        line(&format!("seed {seed}: {e:#}"));
                        if let Ok(mut f) = failed.lock() {
                            f.push((seed, format!("{e:#}")));
                        }
                    }
                }
            });
        }
    });
    let mut f = failed.into_inner().unwrap_or_default();
    f.sort();
    f
}

fn write_json(p: &Path, v: &Value) -> Result<()> {
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    std::fs::write(p, serde_json::to_string_pretty(v)? + "\n").with_context(|| format!("writing {}", p.display()))
}

/// `v` with the paths inside its `code` and `protocol` blocks canonical, where they exist.
fn canonical_paths(v: &Value) -> Value {
    let mut v = v.clone();
    for at in [
        "/code/src",
        "/protocol/file",
        "/protocol/view",
        "/protocol/view_map",
        "/protocol/view_root",
        "/protocol/manifest",
    ] {
        if let Some(x) = v.pointer_mut(at) {
            if let Some(p) = x.as_str().and_then(|s| std::fs::canonicalize(s).ok()) {
                *x = json!(p.display().to_string());
            }
        }
    }
    v
}

/// The resolved config a stored run was made with, checked against the config as it resolves now: the code, recipe
/// and protocol of a run never change under it. The config's location and its [compare] block may: the first test use
/// freezes the block (`ledger::freeze`), and `tested` puts it into the config the test reads. An anchor is shared by
/// every project with its key, so what a project or a config says about itself may differ as well.
/// Two spellings of one directory (a workspace named by a relative path from two projects) are the same path.
fn same_run(stored: &Value, now: &Value) -> Result<()> {
    let (stored, now) = (&canonical_paths(stored), &canonical_paths(now));
    let mut free = vec!["compare", "compare_sha256", "config_file"];
    if now["kind"] == json!("anchor") {
        free.extend(["project", "description", "tune", "checkpoints"]);
    }
    let keys = |v: &Value| v.as_object().into_iter().flatten().map(|(k, _)| k.clone()).collect::<Vec<String>>();
    let mut diff = keys(now);
    diff.extend(keys(stored));
    diff.sort();
    diff.dedup();
    diff.retain(|k| !free.contains(&k.as_str()) && stored.get(k) != now.get(k));
    if !diff.is_empty() {
        bail!("the config no longer resolves to the run's ({}); start a new run", diff.join(", "));
    }
    Ok(())
}

/// Writes a new run's resolved config, or checks that a continued run still has its own (`same_run`), and copies it
/// beside the run's evaluations. A continued run keeps both files: an anchor's records dir is its run dir, where
/// another project's config must not replace the one it was trained with, and a tested variant's copy is the config its
/// test read.
fn store_resolved(dirs: &RunDirs, now: &Value, resume: bool) -> Result<()> {
    let file = dirs.raw.join("resolved.json");
    let doc = if resume {
        let stored = compare::read_json(&file).context("--resume: the run has no resolved.json")?;
        same_run(&stored, now)?;
        stored
    } else {
        write_json(&file, now)?;
        now.clone()
    };
    let copy = dirs.records.join("resolved.json");
    if !resume || !copy.is_file() {
        write_json(&copy, &doc)?;
    }
    Ok(())
}

/// The resolved config a variant's test reads: the run's, with the [compare] block this test use freezes. `synaptext
/// compare`, `submit` and `recompute` take the headline metric from it.
fn tested(stored: &Value, now: &Value, compare_sha: &str) -> Value {
    let mut v = stored.clone();
    v["compare"] = now["compare"].clone();
    v["compare_sha256"] = json!(compare_sha);
    v
}

/// Whether a card fits on CPU: an example card with `gpus_per_seed = 0` (a light linear fit; `synaptext check` refuses 0
/// for every other card).
pub(crate) fn on_cpu(card: &crate::zoo::Card) -> bool {
    card.status == crate::zoo::CardStatus::Example && card.resources.gpus_per_seed == 0
}

/// The devices a stage runs on: none for a card that fits on CPU (`--gpu` is refused), else the `--gpu` cards.
fn need_devices(card: &crate::zoo::Card, gpus: &[u32], what: &str) -> Result<()> {
    if on_cpu(card) {
        if !gpus.is_empty() {
            bail!("{what}: card {} fits on CPU (an example card, gpus_per_seed = 0); drop --gpu", card.id);
        }
        return Ok(());
    }
    need_gpus(gpus, what)
}

fn devices_text(gpus: &[u32]) -> String {
    if gpus.is_empty() {
        "on CPU".into()
    } else {
        format!("on GPU(s) {gpus:?}")
    }
}

fn need_gpus(gpus: &[u32], what: &str) -> Result<()> {
    if gpus.is_empty() {
        bail!("{what} trains or evaluates on GPUs: pass --gpu N (repeat for more cards; one seed per card at a time)");
    }
    let mut g = gpus.to_vec();
    g.sort_unstable();
    g.dedup();
    if g.len() != gpus.len() {
        bail!("--gpu names a GPU twice");
    }
    Ok(())
}

fn refuse_problems(r: &Resolved, say: Say) -> Result<()> {
    for w in &r.warnings {
        say.line(&format!("warning: {w}"));
    }
    if !r.problems.is_empty() {
        bail!("the config does not pass its checks (`synaptext dev check`):\n  {}", r.problems.join("\n  "));
    }
    Ok(())
}

fn record_summary(records: &Path, split: &str) -> Value {
    let p = records.join(split).join("record.json");
    match compare::read_json(&p) {
        Ok(v) => {
            json!({"path": path_arg(&p), "guards": v["guards"]["ok"], "failed": v["guards"]["failed"], "units": v["units"]["n"]})
        }
        Err(e) => json!({"path": path_arg(&p), "error": format!("{e:#}")}),
    }
}

fn cmd_train(paths: &Paths, cfg: &Config, a: &TrainArgs, say: Say) -> Result<Doc> {
    let loaded = project::load_config(&a.config)?;
    if !a.anchor {
        tune::check_train(&loaded, &ledger::read(&loaded.project.state())?)?;
    }
    let r = resolve::resolve(paths, &loaded, arm(a.anchor), true)?;
    refuse_problems(&r, say)?;
    let kind = r.value["kind"].as_str().unwrap_or_default().to_string();
    let run_id = match a.resume.as_ref().or(a.run_id.as_ref()) {
        Some(id) if project::segment(id) => id.clone(),
        Some(id) => bail!("{id:?} is not a run id"),
        None => new_run_id(&kind),
    };
    let dirs = run_dirs(paths, &loaded, &r, &run_id)?;
    let resolved_file = dirs.raw.join("resolved.json");
    // --run-id continues a run that has its resolved config, and starts one that has not
    let resume = a.resume.is_some() || (a.run_id.is_some() && resolved_file.is_file());
    let seeds: Vec<i64> = serde_json::from_value(r.value["seeds"].clone())?;
    let name = r.value["config"].as_str().unwrap_or_default().to_string();
    let common = |stage_name: &str, file: &Path| {
        vec![stage_name.to_string(), "--resolved".into(), path_arg(file), "--raw".into(), path_arg(&dirs.raw)]
    };
    if a.dry_run {
        let plan: Vec<Value> = std::iter::once(json!({"stage": "prepare", "args": common("prepare", &resolved_file)}))
            .chain(seeds.iter().map(|s| {
                let mut args = common("train", &resolved_file);
                args.extend(["--seed".into(), s.to_string()]);
                json!({"stage": format!("train-s{s}"), "gpu": !on_cpu(&r.card), "args": args})
            }))
            .chain(std::iter::once(json!({"stage": "record", "split": "val"})))
            .collect();
        for p in &plan {
            say.line(&format!("would run  {}", p));
        }
        return Ok(Doc::ok(json!({"command": "train", "ok": true, "dry_run": true, "kind": kind, "config": name,
                                 "run_id": run_id, "raw": path_arg(&dirs.raw), "records": path_arg(&dirs.records),
                                 "plan": plan, "resolved": r.value, "warnings": r.warnings})));
    }
    need_devices(&r.card, &a.gpus, "synaptext train")?;
    if !resume && dirs.raw.exists() && a.run_id.is_none() {
        bail!("{} exists; pass --resume {run_id} to continue it", dirs.raw.display());
    }
    store_resolved(&dirs, &r.value, resume)?;
    if resume {
        say.line(&format!("continuing run {run_id}"));
    }
    say.line(&format!("synaptext train: {kind} {name}, run {run_id}, seeds {seeds:?} {}", devices_text(&a.gpus)));
    say.line(&format!("  raw      {}\n  records  {}", dirs.raw.display(), dirs.records.display()));

    let job = |s: &str| format!("dev-{name}-{s}");
    let line = |s: &str| say.line(s);
    crate::jobs::launch_and_wait(
        paths,
        cfg,
        &stage(&r, job("prepare"), common("prepare", &resolved_file), false)?,
        &[],
        &line,
    )?;
    let failed = per_seed(
        paths,
        cfg,
        &a.gpus,
        &seeds,
        &|s| {
            let mut args = common("train", &resolved_file);
            args.extend(["--seed".into(), s.to_string()]);
            stage(&r, job(&format!("train-s{s}")), args, !on_cpu(&r.card))
        },
        say,
    );
    if !failed.is_empty() {
        bail!(
            "seed(s) {:?} failed; no record written. Continue with `synaptext train {}{} --resume {run_id}{}`",
            failed.iter().map(|f| f.0).collect::<Vec<_>>(),
            a.config.display(),
            if on_cpu(&r.card) { "" } else { " --gpu …" },
            if a.anchor { " --anchor" } else { "" }
        );
    }
    let mut args = common("record", &resolved_file);
    args.extend([
        "--records".into(),
        path_arg(&dirs.records),
        "--run-id".into(),
        run_id.clone(),
        "--split".into(),
        "val".into(),
    ]);
    crate::jobs::launch_and_wait(paths, cfg, &stage(&r, job("record-val"), args, false)?, &[], &line)?;
    let rec = record_summary(&dirs.records, "val");
    say.line(&format!(
        "record   {} (guards {})",
        rec["path"].as_str().unwrap_or_default(),
        if rec["guards"] == json!(true) { "ok" } else { "FAILED" }
    ));
    say.line(&format!(
        "next     synaptext compare {} (val), then synaptext test {} --run {run_id}{}",
        dirs.records.display(),
        a.config.display(),
        if a.anchor { " --anchor" } else { "" }
    ));
    Ok(Doc::ok(json!({"command": "train", "ok": true, "kind": kind, "config": name, "run_id": run_id,
                      "raw": path_arg(&dirs.raw), "records": path_arg(&dirs.records), "seeds": seeds, "record": rec,
                      "anchor_key": r.anchor_key()})))
}

fn cmd_test(paths: &Paths, cfg: &Config, a: &TestArgs, say: Say) -> Result<Doc> {
    if a.split != "test" {
        bail!("--split {}: synaptext test evaluates the test split (synaptext train evaluates val)", a.split);
    }
    if !project::segment(&a.run) {
        bail!("--run {:?} is not a run id", a.run);
    }
    let loaded = project::load_config(&a.config)?;
    let r = resolve::resolve(paths, &loaded, arm(a.anchor), true)?;
    need_devices(&r.card, &a.gpus, "synaptext test")?;
    refuse_problems(&r, say)?;
    let dirs = run_dirs(paths, &loaded, &r, &a.run)?;
    let stored =
        compare::read_json(&dirs.raw.join("resolved.json")).with_context(|| format!("run {} of this config", a.run))?;
    same_run(&stored, &r.value)?;
    let kind = r.value["kind"].as_str().unwrap_or_default().to_string();
    let name = r.value["config"].as_str().unwrap_or_default().to_string();
    let mut resolved = stored.clone();
    let state = loaded.project.state();
    let mut prereg_sha = None;
    if kind == "variant" {
        let sha = resolve::compare_sha(&loaded.cfg.compare);
        prereg_sha = prereg::for_test(&state, &loaded.name, &sha)?;
        tune::check_test(&loaded, prereg_sha.is_some())?;
        match &prereg_sha {
            Some(p) => say.line(&format!("preregistered: {} (sha256 {})", loaded.name, &p[..12])),
            None => say.line(&format!(
                "not preregistered: {} has no `synaptext dev prereg` before this test use; compare will say so",
                loaded.name
            )),
        }
        if ledger::freeze(&state, &loaded.name, &sha, &serde_json::to_value(&loaded.cfg.compare)?)? {
            say.line(&format!("froze the [compare] block of {} at its first test use", loaded.name));
        }
        resolved = tested(&stored, &r.value, &sha);
        write_json(&dirs.records.join("resolved.json"), &resolved)?;
    }
    let test_file = dirs.raw.join("resolved.test.json");
    write_json(&test_file, &resolved)?;
    ledger::append(
        &state,
        &ledger::Entry {
            utc: chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string(),
            config: name.clone(),
            run_id: a.run.clone(),
            kind: kind.clone(),
            anchor_key: r.anchor_key().to_string(),
            split: "test".into(),
            prereg_sha256: prereg_sha.clone(),
            tune: None,
        },
    )?;
    let seeds: Vec<i64> = serde_json::from_value(resolved["seeds"].clone())?;
    say.line(&format!(
        "synaptext test: {kind} {name}, run {}, seeds {seeds:?} {} (counted in {})",
        a.run,
        devices_text(&a.gpus),
        state.join(ledger::LEDGER).display()
    ));
    let common =
        |s: &str| vec![s.to_string(), "--resolved".into(), path_arg(&test_file), "--raw".into(), path_arg(&dirs.raw)];
    let job = |s: &str| format!("dev-{name}-{s}");
    let failed = per_seed(
        paths,
        cfg,
        &a.gpus,
        &seeds,
        &|s| {
            let mut args = common("test");
            args.extend(["--seed".into(), s.to_string()]);
            stage(&r, job(&format!("test-s{s}")), args, !on_cpu(&r.card))
        },
        say,
    );
    if !failed.is_empty() {
        bail!("seed(s) {:?} failed; no test record written", failed.iter().map(|f| f.0).collect::<Vec<_>>());
    }
    let mut args = common("record");
    args.extend([
        "--records".into(),
        path_arg(&dirs.records),
        "--run-id".into(),
        a.run.clone(),
        "--split".into(),
        "test".into(),
    ]);
    let line = |s: &str| say.line(s);
    crate::jobs::launch_and_wait(paths, cfg, &stage(&r, job("record-test"), args, false)?, &[], &line)?;
    let rec = record_summary(&dirs.records, "test");
    say.line(&format!(
        "record   {} (guards {})",
        rec["path"].as_str().unwrap_or_default(),
        if rec["guards"] == json!(true) { "ok" } else { "FAILED" }
    ));
    Ok(Doc::ok(json!({"command": "test", "ok": true, "kind": kind, "config": name, "run_id": a.run,
                      "records": path_arg(&dirs.records), "record": rec,
                      "test_use": ledger::counts(&ledger::read(&state)?, &name, r.anchor_key())})))
}

// ----------------------------------------------------------------------------------------------------------- tune
/// Trains a trial as `synaptext train <trial> --run-id <name>-tNNN --gpu G` would.
struct TrainTrial<'a> {
    paths: &'a Paths,
    cfg: &'a Config,
    say: Say,
}

impl tune::Trainer for TrainTrial<'_> {
    fn train(&self, config: &Path, run_id: &str, gpus: &[u32]) -> Result<()> {
        let a = TrainArgs {
            config: config.to_path_buf(),
            anchor: false,
            gpus: gpus.to_vec(),
            resume: None,
            run_id: Some(run_id.to_string()),
            dry_run: false,
        };
        cmd_train(self.paths, self.cfg, &a, self.say).map(|_| ())
    }
}

fn trial_rows(p: &tune::Plan) -> Vec<Value> {
    p.trials
        .iter()
        .map(|t| {
            json!({"trial": t.index, "config": t.config, "run_id": t.run_id, "file": path_arg(&t.path),
                   "knobs": tune::lock_doc(p)["trials"][t.index as usize - 1]["knobs"],
                   "val_record": p.val_record(t).is_file()})
        })
        .collect()
}

fn cmd_tune(paths: &Paths, cfg: &Config, t: TuneCmd, say: Say) -> Result<Doc> {
    match t {
        TuneCmd::New { config, name } => {
            if !project::segment(&name) || name.contains('.') {
                bail!("--name {name:?}: letters, digits, '-' or '_'");
            }
            let loaded = project::load_config(&config)?;
            let card = resolve::load_card(&paths.repo, &loaded.cfg.base)?;
            let (protocol, _, _) = resolve::load_protocol_at(paths, &loaded.cfg.protocol)?;
            let file = loaded.project.dir.join(tune::SPACES_DIR).join(format!("{name}.toml"));
            if file.exists() {
                bail!("{} exists", file.display());
            }
            let rel = loaded.path.strip_prefix(&loaded.project.dir).unwrap_or(&loaded.path).display().to_string();
            std::fs::create_dir_all(file.parent().context("a file has a directory")?)?;
            std::fs::write(&file, tune::starter(&rel, &card, &protocol.metrics.headline))?;
            say.line(&format!(
                "space {}: edit its [knobs], then `synaptext tune run {}`",
                file.display(),
                file.display()
            ));
            Ok(Doc::ok(json!({"command": "tune new", "ok": true, "tune": name, "space": path_arg(&file),
                              "base": loaded.name})))
        }
        TuneCmd::Show { space } => {
            let p = tune::plan(paths, &space)?;
            let locked = tune::check_lock(&p)?;
            let state = p.base.project.state();
            let entries = ledger::read(&state)?;
            let result = compare::read_json(&p.dir.join(tune::RESULT)).ok();
            say.line(&format!(
                "tune {} on {}: {} trial(s) of {} ({}), {} on {} in {}, {}",
                p.name,
                p.base.name,
                p.trials.len(),
                p.max_trials,
                p.search,
                p.goal,
                p.metric,
                p.cell,
                if locked { "locked" } else { "not run yet (the space may still change)" }
            ));
            for r in trial_rows(&p) {
                let started = ledger::trial_started(&entries, &p.name, r["trial"].as_u64().unwrap_or(0) as u32);
                say.line(&format!(
                    "  t{:03} {} {}",
                    r["trial"].as_u64().unwrap_or(0),
                    if r["val_record"] == json!(true) {
                        "val record "
                    } else if started {
                        "started    "
                    } else {
                        "not run    "
                    },
                    r["knobs"]
                ));
            }
            if let Some(r) = &result {
                say.line(&format!(
                    "chosen trial {} (mean {} on val): {}",
                    r["chosen"]["trial"],
                    r["chosen"]["mean"],
                    path_arg(&p.chosen_path())
                ));
            }
            Ok(Doc::ok(json!({"command": "tune show", "ok": true, "tune": p.name, "locked": locked,
                              "space_sha256": p.space_sha256, "lock": tune::lock_doc(&p), "trials": trial_rows(&p),
                              "result": result, "tuning": ledger::tuning(&entries, Some(&p.name))})))
        }
        TuneCmd::Run { space, gpus, dry_run, allow_failed } => {
            let p = tune::plan(paths, &space)?;
            let locked = tune::check_lock(&p)?;
            say.line(&format!(
                "tune {} on {}: {} trial(s) ({}, budget {}), seeds {:?} each, {} {} in {} on val",
                p.name,
                p.base.name,
                p.trials.len(),
                p.search,
                p.max_trials,
                p.seeds,
                p.goal,
                p.metric,
                p.cell
            ));
            if dry_run {
                for r in trial_rows(&p) {
                    say.line(&format!("would run  t{:03} {}", r["trial"].as_u64().unwrap_or(0), r["knobs"]));
                }
                return Ok(Doc::ok(json!({"command": "tune run", "ok": true, "dry_run": true, "tune": p.name,
                                         "locked": locked, "space_sha256": p.space_sha256,
                                         "lock": tune::lock_doc(&p), "trials": trial_rows(&p),
                                         "train_runs": p.trials.len() * p.seeds.len()})));
            }
            need_devices(&resolve::load_card(&paths.repo, &p.base.cfg.base)?, &gpus, "synaptext tune run")?;
            tune::lock(&p)?;
            let line = |s: &str| say.line(s);
            let failed = tune::run_trials(&p, &TrainTrial { paths, cfg, say }, &gpus, &line);
            let state = p.base.project.state();
            let entries = ledger::read(&state)?;
            let result = tune::select(&p, &entries, allow_failed).map_err(|e| {
                if failed.is_empty() {
                    e
                } else {
                    e.context(format!("{} trial(s) failed this time: {:?}", failed.len(), failed))
                }
            })?;
            let (result, sha, chosen) = tune::write_result(&p, result)?;
            say.line(&format!(
                "chosen   trial {} (mean {} {} on val) -> {}",
                result["chosen"]["trial"],
                p.metric,
                result["chosen"]["mean"],
                chosen.display()
            ));
            say.line(&format!(
                "next     synaptext train {c} --gpu …  (seeds {:?}), synaptext dev prereg {c} --hypothesis …, \
                 synaptext test {c} --run <run_id> --gpu …",
                p.final_seeds,
                c = chosen.display()
            ));
            Ok(Doc::ok(json!({"command": "tune run", "ok": true, "tune": p.name, "space_sha256": p.space_sha256,
                              "result": result, "result_sha256": sha, "chosen_config": path_arg(&chosen),
                              "failed_this_time": failed.iter().map(|(t, e)| json!({"trial": t, "error": e}))
                                  .collect::<Vec<_>>(),
                              "tuning": ledger::tuning(&entries, Some(&p.name))})))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_run_must_resolve_the_same() {
        let a = json!({"kind": "variant", "code": {"commit": "a"}, "compare_sha256": null, "config_file": "/x"});
        let mut b = a.clone();
        b["compare_sha256"] = json!("s");
        b["config_file"] = json!("/y");
        assert!(same_run(&a, &b).is_ok(), "the frozen comparison and the file's location may differ");
        b["code"]["commit"] = json!("b");
        assert!(format!("{:#}", same_run(&a, &b).unwrap_err()).contains("code"));
    }

    /// One workspace named `../ws` from two project directories gives its paths in two spellings.
    #[test]
    fn two_spellings_of_one_directory_are_the_same_run() {
        let t = tempfile::tempdir().unwrap();
        for d in ["p1", "p2", "ws/src", "ws/views", "ws2/src"] {
            std::fs::create_dir_all(t.path().join(d)).unwrap();
        }
        for f in ["ws/m.json", "ws/x@1.toml"] {
            std::fs::write(t.path().join(f), "{}").unwrap();
        }
        let of = |ws: &str| {
            let at = |p: &str| t.path().join(ws).join(p).display().to_string();
            json!({"kind": "variant", "code": {"src": at("src"), "commit": "a"},
                   "protocol": {"file": at("x@1.toml"), "view": at("views"), "view_map": at("m.json"),
                                "view_root": at("views"), "manifest": at("m.json")}})
        };
        same_run(&of("p1/../ws"), &of("p2/../ws")).unwrap();
        let e = format!("{:#}", same_run(&of("p1/../ws"), &of("p2/../ws2")).unwrap_err());
        assert!(e.contains("(code, protocol)"), "another directory is another run: {e}");
    }

    /// The anchor's resolved config from the config `text` of a project `name`, on the bench's wang_bart card.
    fn anchor_of(tmp: &Path, name: &str, text: &str) -> Value {
        let dir = tmp.join(name);
        std::fs::create_dir_all(dir.join(project::CONFIGS_DIR)).unwrap();
        std::fs::write(dir.join(project::PROJECT_FILE), format!("name = \"{name}\"\n")).unwrap();
        let config = dir.join(project::CONFIGS_DIR).join("wang.toml");
        std::fs::write(&config, text).unwrap();
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let paths = Paths::for_tests(repo, tmp.join("ws"));
        resolve::resolve(&paths, &project::load_config(&config).unwrap(), Arm::Anchor, false).unwrap().value
    }

    const WANG: &str = "base = \"wang_bart\"\nprotocol = \"zuco1-srnrtsr-disjoint@1\"\n";

    /// Every project whose configs give the same anchor key uses the same anchor run, so a project may test or continue
    /// an anchor that another project, or a tuned config, trained.
    #[test]
    fn an_anchor_is_one_run_for_every_project_and_config_with_its_key() {
        let t = tempfile::tempdir().unwrap();
        let first = anchor_of(t.path(), "one", WANG);
        let tuned = format!(
            "{WANG}description = \"d\"\n[knobs]\nepochs = 20\n[checkpoints]\nkeep = \"all\"\n[compare]\nagainst = \
             \"anchor\"\nheadline = \"bleu1.torchmetrics_word@1\"\n[tune]\nname = \"lr\"\nspace_sha256 = \"s\"\nchosen = 2\n"
        );
        let second = anchor_of(t.path(), "two", &tuned);
        assert_eq!(first["anchor_key"], second["anchor_key"]);
        for k in ["project", "config_file", "compare", "checkpoints", "tune"] {
            assert_ne!(first.get(k), second.get(k), "{k}");
        }
        same_run(&first, &second).unwrap();
        same_run(&second, &first).unwrap();
        // what the run was made with is still checked
        let mut other = second.clone();
        other["knobs"]["epochs"] = json!(1);
        let e = format!("{:#}", same_run(&first, &other).unwrap_err());
        assert!(e.contains("the run's (knobs);"), "{e}");
    }

    /// An anchor's records dir is its run dir: a continued run must not get the config of the project that continues it.
    #[test]
    fn a_continued_run_keeps_the_config_it_was_trained_with() {
        let t = tempfile::tempdir().unwrap();
        let dirs = RunDirs { raw: t.path().join("a"), records: t.path().join("a") };
        // a knob that needs all its 17 digits, so the stored one must be read back exactly
        let doc = |project: &str, headline: Value| {
            json!({"kind": "anchor", "project": project, "knobs": {"lr": 3.1234567890123454e-7},
                   "compare": {"headline": headline}})
        };
        let (first, second) = (doc("one", Value::Null), doc("two", json!("m")));
        assert!(store_resolved(&dirs, &first, true).is_err(), "there is no run to continue");
        store_resolved(&dirs, &first, false).unwrap();
        store_resolved(&dirs, &second, true).unwrap();
        assert_eq!(compare::read_json(&dirs.raw.join("resolved.json")).unwrap(), first);
    }

    /// A config's [compare] block may change until its first test use freezes it. The test, and the comparison that
    /// reads the copy beside the records, then use the frozen block and not the one of the training.
    #[test]
    fn a_headline_changed_before_the_first_test_use_is_the_one_tested() {
        let t = tempfile::tempdir().unwrap();
        let dirs = RunDirs { raw: t.path().join("raw"), records: t.path().join("records") };
        let trained = json!({"kind": "variant", "project": "one", "knobs": {"lr": 1}, "config_file": "/one/c.toml",
                             "compare": {"against": "anchor", "headline": "a"}, "compare_sha256": null});
        store_resolved(&dirs, &trained, false).unwrap();
        let mut now = trained.clone();
        now["compare"]["headline"] = json!("b");
        now["config_file"] = json!("/moved/c.toml");
        same_run(&trained, &now).unwrap();
        let test = tested(&trained, &now, "sha of b");
        let mut want = trained.clone();
        want["compare"]["headline"] = json!("b");
        want["compare_sha256"] = json!("sha of b");
        assert_eq!(test, want, "only the comparison is taken from the config of today");
        // a training continued after the test leaves the tested copy in place
        write_json(&dirs.records.join("resolved.json"), &test).unwrap();
        store_resolved(&dirs, &now, true).unwrap();
        assert_eq!(compare::read_json(&dirs.records.join("resolved.json")).unwrap(), test);
        assert_eq!(compare::read_json(&dirs.raw.join("resolved.json")).unwrap(), trained);
        // a variant is one project's own: what an anchor may differ in, it may not
        for k in ["project", "tune", "checkpoints", "description"] {
            let mut other = now.clone();
            other[k] = json!("other");
            let e = format!("{:#}", same_run(&trained, &other).unwrap_err());
            assert!(e.contains(&format!("({k});")), "{e}");
        }
    }

    #[test]
    fn gpus_are_required_once_each() {
        assert!(need_gpus(&[], "x").is_err());
        assert!(need_gpus(&[0, 0], "x").is_err());
        assert!(need_gpus(&[0, 1], "x").is_ok());
        let id = new_run_id("anchor");
        assert!(id.ends_with("-anchor") && project::segment(&id));
    }
}
