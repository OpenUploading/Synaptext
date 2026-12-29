//! `synaptext tune`: a grid or random search over a card's knobs, scored on val only (docs/design/dev-layer.md 3.9).
//!
//! The search space is a file in the project, `tunes/<name>.toml`, declared before the first run:
//! - its base config;
//! - the knobs to search, a list of values each for a grid, or a distribution each for a random search;
//! - the selection metric (one of the protocol's primary metrics) and its goal (max or min);
//! - the seeds of each trial (a subset of the base's);
//! - a trial budget, `max_trials`.
//!
//! The trial list is drawn once from the file. At the first trial it is locked in `.bench/tune/<name>/space.json`
//! with the file's sha256 and the base config's: a changed space, or a changed base, is refused from then on. Another
//! space is another tune name, and the tuning count adds it to the first.
//!
//! Each trial is an ordinary config, `.bench/tune/<name>/configs/<base>.<name>-tNNN.toml`: the base with the trial's
//! knobs and seeds and a `[tune]` block naming the trial. `synaptext train` runs it with every gate, under the fixed run
//! id `<name>-tNNN`, so a tune that stops resumes where it stopped. Before a trial starts, the ledger gets its line
//! (`kind = "tune"`, split val). A trial that fails or is killed keeps its line: it was a look at val.
//!
//! Selection reads only the val records of the trials (`records/<trial>/<run>/val/record.json`): the mean over the
//! trial's seeds of the metric in the protocol's real cell, best by the goal, ties to the lower trial index. A trial
//! whose guards failed cannot be chosen. The result goes to `.bench/tune/<name>/result.json`. The chosen config,
//! `<configs>/<base>_tuned-<name>.toml`, is the base with the chosen knobs and the card's seeds (they may overlap the
//! trial seeds; test is untouched either way), and a `[tune]` block with the result's sha256.
//!
//! Test stays untouched until the chosen config is trained again, preregistered and tested:
//! - `synaptext train` refuses a trial config that has no ledger line (a trial is trained by `synaptext tune`);
//! - `synaptext test` refuses a trial config at any time, and the chosen config while its result is missing, differs
//!   from the one it names, or has no preregistration;
//! - `synaptext dev prereg` writes the tune into the preregistration.

use super::ledger::{self, Entry, TuneRef};
use super::project::{self, Loaded, TuneBlock};
use super::resolve;
use crate::protocol::sha256_hex;
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub const LOCK_SCHEMA: &str = "synaptext.tune_space/1";
pub const RESULT_SCHEMA: &str = "synaptext.tune_result/1";
/// Under the project's state dir: `.bench/tune/<name>/`.
pub const DIR: &str = "tune";
pub const LOCK: &str = "space.json";
pub const RESULT: &str = "result.json";
/// Where `synaptext tune new` writes a space, in the project.
pub const SPACES_DIR: &str = "tunes";
/// The largest budget a space may declare.
pub const MAX_BUDGET: u32 = 256;
pub const RULE: &str =
    "the best mean over the trial's seeds of the metric in the cell on val, by the goal; ties go to \
                        the lower trial index; a trial whose guards failed is not chosen";

pub type Knobs = BTreeMap<String, toml::Value>;

/// The space file.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Space {
    /// The base config, relative to the project.
    pub base: String,
    /// The trial budget: a space with more trials is refused.
    pub max_trials: u32,
    /// max or min: whether a higher metric is better.
    pub goal: String,
    /// grid or random.
    pub search: String,
    /// One of the protocol's primary metrics; default the base's compare.headline, else the protocol's headline.
    #[serde(default)]
    pub metric: Option<String>,
    /// The seeds of each trial; default the base's.
    #[serde(default)]
    pub seeds: Option<Vec<i64>>,
    /// random: how many trials to draw.
    #[serde(default)]
    pub trials: Option<u32>,
    /// random: the sampler's seed (default 0).
    #[serde(default)]
    pub sampler_seed: Option<u64>,
    pub knobs: Knobs,
}

/// One trial: its index (from 1), knobs, config name and file, and run id.
#[derive(Debug, Clone)]
pub struct Trial {
    pub index: u32,
    pub knobs: Knobs,
    pub config: String,
    pub path: PathBuf,
    pub run_id: String,
}

/// A space checked against its base config, card and protocol, with its trials drawn.
#[derive(Debug, Clone)]
pub struct Plan {
    pub name: String,
    pub space_file: PathBuf,
    pub space_sha256: String,
    pub base: Loaded,
    pub base_sha256: String,
    pub search: String,
    pub max_trials: u32,
    pub metric: String,
    pub cell: String,
    pub goal: String,
    pub seeds: Vec<i64>,
    /// The seeds the chosen config is trained again with: the card's (the base's when the card names none).
    pub final_seeds: Vec<i64>,
    pub trials: Vec<Trial>,
    /// `.bench/tune/<name>/`.
    pub dir: PathBuf,
}

impl Plan {
    pub fn val_record(&self, t: &Trial) -> PathBuf {
        self.base.project.dir.join(project::RECORDS_DIR).join(&t.config).join(&t.run_id).join("val").join("record.json")
    }

    pub fn chosen_path(&self) -> PathBuf {
        let dir = self.base.path.parent().map(Path::to_path_buf).unwrap_or_else(|| self.base.project.dir.clone());
        dir.join(format!("{}_tuned-{}.toml", self.base.name, self.name))
    }

    fn tune_ref(&self, t: &Trial) -> TuneRef {
        TuneRef {
            name: self.name.clone(),
            space_sha256: self.space_sha256.clone(),
            trial: t.index,
            trials_in_space: self.trials.len() as u32,
        }
    }
}

// ------------------------------------------------------------------------------------------------------- drawing

/// splitmix64: a small deterministic sampler, so a random space draws the same trials on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn pick<'a>(&mut self, a: &'a [toml::Value]) -> &'a toml::Value {
        &a[(self.next() % a.len() as u64) as usize]
    }
}

fn num(v: &toml::Value) -> Option<f64> {
    match v {
        toml::Value::Float(f) => Some(*f),
        toml::Value::Integer(i) => Some(*i as f64),
        _ => None,
    }
}

fn pair(k: &str, kind: &str, v: &toml::Value) -> Result<(f64, f64)> {
    match v.as_array().map(|a| a.iter().map(num).collect::<Option<Vec<f64>>>()) {
        Some(Some(p)) if p.len() == 2 && p[0] < p[1] && p.iter().all(|x| x.is_finite()) => Ok((p[0], p[1])),
        _ => bail!("knobs.{k}: {kind} = [low, high], two numbers with low < high"),
    }
}

/// One random value of knob `k`: a list (a choice), or a table with one of choice, uniform, loguniform or int.
fn sample(k: &str, spec: &toml::Value, rng: &mut Rng) -> Result<toml::Value> {
    if let Some(a) = spec.as_array() {
        if a.is_empty() {
            bail!("knobs.{k}: an empty list of values");
        }
        return Ok(rng.pick(a).clone());
    }
    let t = spec.as_table().filter(|t| t.len() == 1).with_context(|| {
        format!("knobs.{k}: a list of values, or one of {{ choice = [..] }}, {{ uniform = [a, b] }}, {{ loguniform = [a, b] }}, {{ int = [a, b] }}")
    })?;
    let (kind, v) = t.iter().next().context("one key")?;
    Ok(match kind.as_str() {
        "choice" => {
            let a = v.as_array().filter(|a| !a.is_empty()).with_context(|| format!("knobs.{k}: choice = [values]"))?;
            rng.pick(a).clone()
        }
        "uniform" => {
            let (lo, hi) = pair(k, kind, v)?;
            toml::Value::Float(lo + rng.unit() * (hi - lo))
        }
        "loguniform" => {
            let (lo, hi) = pair(k, kind, v)?;
            if lo <= 0.0 {
                bail!("knobs.{k}: loguniform needs low > 0");
            }
            toml::Value::Float((lo.ln() + rng.unit() * (hi.ln() - lo.ln())).exp())
        }
        "int" => {
            let p = v.as_array().map(|a| a.iter().map(toml::Value::as_integer).collect::<Option<Vec<i64>>>());
            let Some(Some(p)) = p.filter(|p| p.as_ref().is_some_and(|p| p.len() == 2 && p[0] <= p[1])) else {
                bail!("knobs.{k}: int = [low, high], two integers with low <= high");
            };
            toml::Value::Integer(p[0] + (rng.next() % ((p[1] - p[0]) as u64 + 1)) as i64)
        }
        other => bail!("knobs.{k}: {other:?} is not one of choice, uniform, loguniform, int"),
    })
}

/// The trials of a space, in order: a grid's product (the last knob in name order varies fastest), or a random
/// search's draws. Refused when there are more than `max_trials`.
pub fn draw(s: &Space) -> Result<Vec<Knobs>> {
    if s.knobs.is_empty() {
        bail!("the space has no [knobs] to search");
    }
    if s.max_trials == 0 || s.max_trials > MAX_BUDGET {
        bail!("max_trials = {}: between 1 and {MAX_BUDGET}", s.max_trials);
    }
    let over = |n: u64| -> Result<()> {
        if n > u64::from(s.max_trials) {
            bail!("the space has {n} trials, more than its budget max_trials = {}", s.max_trials);
        }
        Ok(())
    };
    match s.search.as_str() {
        "grid" => {
            if s.trials.is_some() || s.sampler_seed.is_some() {
                bail!("trials and sampler_seed are for search = \"random\"; a grid runs every combination");
            }
            let mut lists = Vec::new();
            for (k, v) in &s.knobs {
                let a = v
                    .as_array()
                    .filter(|a| !a.is_empty())
                    .with_context(|| format!("knobs.{k}: a grid lists the values to try, e.g. {k} = [1, 2]"))?;
                lists.push((k, a));
            }
            over(lists.iter().map(|(_, a)| a.len() as u64).fold(1u64, |n, l| n.saturating_mul(l)))?;
            let mut out: Vec<Knobs> = vec![Knobs::new()];
            for (k, a) in lists {
                out = out
                    .into_iter()
                    .flat_map(|t| {
                        a.iter().map(move |x| {
                            let mut t = t.clone();
                            t.insert(k.clone(), x.clone());
                            t
                        })
                    })
                    .collect();
            }
            Ok(out)
        }
        "random" => {
            let n = s.trials.context("search = \"random\" needs trials = N, the number of draws")?;
            if n == 0 {
                bail!("trials = 0: draw at least one");
            }
            over(u64::from(n))?;
            let mut rng = Rng(s.sampler_seed.unwrap_or(0));
            (0..n).map(|_| s.knobs.iter().map(|(k, v)| Ok((k.clone(), sample(k, v, &mut rng)?))).collect()).collect()
        }
        other => bail!("search = {other:?}: grid or random"),
    }
}

// ---------------------------------------------------------------------------------------------------------- plan

fn sha_file(p: &Path) -> Result<String> {
    Ok(sha256_hex(&std::fs::read(p).with_context(|| format!("reading {}", p.display()))?))
}

/// Reads a space file and checks it against its base config, the card and the protocol; draws the trials. Writes
/// nothing.
pub fn plan(paths: &crate::paths::Paths, space_file: &Path) -> Result<Plan> {
    let text = std::fs::read_to_string(space_file).with_context(|| format!("reading {}", space_file.display()))?;
    let space: Space = toml::from_str(&text).with_context(|| format!("parsing {}", space_file.display()))?;
    let name = space_file.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
    if space_file.extension().and_then(|e| e.to_str()) != Some("toml") || !project::segment(&name) || name.contains('.')
    {
        bail!("{}: a space is <name>.toml, name of letters, digits, '-' or '_'", space_file.display());
    }
    let proj = project::Project::find(space_file)?;
    let base = project::load_config(&proj.dir.join(&space.base))?;
    if base.project.dir != proj.dir {
        bail!("base = {:?} is not a config of the space's project ({})", space.base, proj.dir.display());
    }
    if base.cfg.tune.is_some() {
        bail!("{} came from a tune itself; tune its base config instead", base.name);
    }
    if !matches!(space.goal.as_str(), "max" | "min") {
        bail!("goal = {:?}: max (higher is better) or min", space.goal);
    }
    let card = resolve::load_card(&paths.repo, &base.cfg.base)?;
    let (protocol, _, _) = resolve::load_protocol_at(paths, &base.cfg.protocol)?;
    let metric = space
        .metric
        .clone()
        .or_else(|| base.cfg.compare.headline.clone())
        .unwrap_or_else(|| protocol.metrics.headline.clone());
    if !protocol.metrics.primary.contains(&metric) {
        bail!("metric = {metric:?} is not one of the protocol's primary metrics {:?}", protocol.metrics.primary);
    }
    let seeds = space.seeds.clone().unwrap_or_else(|| base.cfg.run.seeds.clone());
    let mut uniq = seeds.clone();
    uniq.sort_unstable();
    uniq.dedup();
    if seeds.is_empty() || uniq.len() != seeds.len() || seeds.iter().any(|s| !base.cfg.run.seeds.contains(s)) {
        bail!("seeds = {seeds:?}: distinct seeds of the base config's {:?}", base.cfg.run.seeds);
    }
    let drawn = draw(&space)?;
    let mut trials = Vec::new();
    let dir = proj.state().join(DIR).join(&name);
    for (i, k) in drawn.into_iter().enumerate() {
        let index = i as u32 + 1;
        let mut merged = base.cfg.knobs.clone();
        merged.extend(k.clone());
        let (_, _, problems) = resolve::knobs(&card, &merged);
        if !problems.is_empty() {
            bail!("trial {index} ({}): {}", knobs_text(&k), problems.join("; "));
        }
        let config = format!("{}.{name}-t{index:03}", base.name);
        trials.push(Trial {
            index,
            path: dir.join("configs").join(format!("{config}.toml")),
            config,
            run_id: format!("{name}-t{index:03}"),
            knobs: k,
        });
    }
    let final_seeds = if card.seeds.is_empty() { base.cfg.run.seeds.clone() } else { card.seeds.clone() };
    Ok(Plan {
        space_sha256: sha256_hex(text.as_bytes()),
        base_sha256: sha_file(&base.path)?,
        space_file: std::fs::canonicalize(space_file)?,
        cell: format!("{}_{}", protocol.cell_prefix(), protocol.real_input()),
        search: space.search,
        max_trials: space.max_trials,
        metric,
        goal: space.goal,
        seeds,
        final_seeds,
        trials,
        dir,
        name,
        base,
    })
}

fn knobs_json(k: &Knobs) -> Value {
    Value::Object(k.iter().map(|(n, v)| (n.clone(), resolve::toml_to_json(v))).collect::<Map<_, _>>())
}

fn knobs_text(k: &Knobs) -> String {
    k.iter().map(|(n, v)| format!("{n} = {v}")).collect::<Vec<_>>().join(", ")
}

/// The lock document: the space, its base and its trials, as the first trial found them.
pub fn lock_doc(p: &Plan) -> Value {
    let rel = |q: &Path| q.strip_prefix(&p.base.project.dir).unwrap_or(q).display().to_string();
    json!({
        "schema": LOCK_SCHEMA, "tune": p.name, "space_file": rel(&p.space_file), "space_sha256": p.space_sha256,
        "base": p.base.name, "base_file": rel(&p.base.path), "base_sha256": p.base_sha256, "search": p.search,
        "max_trials": p.max_trials, "metric": p.metric, "cell": p.cell, "goal": p.goal, "seeds": p.seeds,
        "trials": p.trials.iter().map(|t| json!({"trial": t.index, "knobs": knobs_json(&t.knobs), "config": t.config,
                                                 "run_id": t.run_id})).collect::<Vec<_>>(),
    })
}

/// Whether the tune is locked, after checking that the lock is this space and base: a changed space or base is
/// refused once a trial has started.
pub fn check_lock(p: &Plan) -> Result<bool> {
    let f = p.dir.join(LOCK);
    let Ok(text) = std::fs::read_to_string(&f) else { return Ok(false) };
    let have: Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", f.display()))?;
    if have["space_sha256"] != json!(p.space_sha256) {
        bail!(
            "tune {} was locked at its first trial to another space (sha256 {}, now {}): a space does not change once \
             it has run. Declare the new space under another name (it is counted with this one)",
            p.name,
            have["space_sha256"].as_str().unwrap_or("?"),
            p.space_sha256
        );
    }
    if have["base_sha256"] != json!(p.base_sha256) {
        bail!(
            "the base config {} has changed since tune {} was locked (sha256 {}, now {}): restore it, or tune it under \
             another name",
            p.base.name,
            p.name,
            have["base_sha256"].as_str().unwrap_or("?"),
            p.base_sha256
        );
    }
    Ok(true)
}

/// A config file: the base with `knobs` merged in, `seeds` and the `[tune]` block.
fn config_text(p: &Plan, knobs: &Knobs, seeds: &[i64], block: &TuneBlock, what: &str) -> Result<String> {
    let mut t: toml::Table = toml::from_str(&std::fs::read_to_string(&p.base.path)?)?;
    let kt = t.entry("knobs").or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let kt = kt.as_table_mut().context("the base config's [knobs] is not a table")?;
    for (k, v) in knobs {
        kt.insert(k.clone(), v.clone());
    }
    let mut run = toml::Table::new();
    run.insert("seeds".into(), toml::Value::Array(seeds.iter().map(|s| toml::Value::Integer(*s)).collect()));
    t.insert("run".into(), toml::Value::Table(run));
    t.insert("tune".into(), toml::Value::try_from(block)?);
    Ok(format!(
        "# Written by synaptext tune ({what}): the base config {} with the knobs below. Do not edit; the tune checks it.\n{}",
        p.base.name,
        toml::to_string(&t)?
    ))
}

/// Writes `text` to `path`, or checks that the file already holds it.
fn write_once(path: &Path, text: &str) -> Result<()> {
    match std::fs::read_to_string(path) {
        Ok(have) if have == text => Ok(()),
        Ok(_) => bail!("{} exists with other content; it is written by synaptext tune and not edited", path.display()),
        Err(_) => {
            std::fs::create_dir_all(path.parent().context("a file has a directory")?)?;
            std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
        }
    }
}

/// Locks the tune (first time only) and writes its trial configs.
pub fn lock(p: &Plan) -> Result<()> {
    if !check_lock(p)? {
        let mut doc = lock_doc(p);
        doc["locked_utc"] = json!(utc());
        std::fs::create_dir_all(&p.dir)?;
        std::fs::write(p.dir.join(LOCK), serde_json::to_string_pretty(&doc)? + "\n")?;
    }
    for t in &p.trials {
        let block = TuneBlock {
            name: p.name.clone(),
            space_sha256: p.space_sha256.clone(),
            trial: Some(t.index),
            chosen: None,
            result_sha256: None,
        };
        write_once(&t.path, &config_text(p, &t.knobs, &p.seeds, &block, &format!("trial {} of {}", t.index, p.name))?)?;
    }
    Ok(())
}

fn utc() -> String {
    chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string()
}

// ----------------------------------------------------------------------------------------------------------- run

/// Trains one trial config under its run id on the given cards (`synaptext train`, or a fake in tests).
pub trait Trainer: Sync {
    fn train(&self, config: &Path, run_id: &str, gpus: &[u32]) -> Result<()>;
}

/// Runs the trials that have no val record yet, one trial per card at a time; each gets its ledger line before it
/// starts. Returns the trials that failed, with their errors.
pub fn run_trials(p: &Plan, trainer: &dyn Trainer, gpus: &[u32], line: &(dyn Fn(&str) + Sync)) -> Vec<(u32, String)> {
    let state = p.base.project.state();
    let pending: VecDeque<&Trial> = p.trials.iter().filter(|t| !p.val_record(t).is_file()).collect();
    let queue = Mutex::new(pending);
    let ledger_lock = Mutex::new(());
    let failed = Mutex::new(Vec::new());
    let next = || queue.lock().ok().and_then(|mut q| q.pop_front());
    // no GPU: an example card's trials on CPU, one at a time
    let lanes: Vec<Vec<u32>> = if gpus.is_empty() { vec![vec![]] } else { gpus.iter().map(|&g| vec![g]).collect() };
    std::thread::scope(|sc| {
        for g in &lanes {
            let (next, failed, ledger_lock, state) = (&next, &failed, &ledger_lock, &state);
            sc.spawn(move || {
                while let Some(t) = next() {
                    let entry = Entry {
                        utc: utc(),
                        config: t.config.clone(),
                        run_id: t.run_id.clone(),
                        kind: ledger::TUNE_KIND.into(),
                        anchor_key: String::new(), // a trial is scored on val, never compared with an anchor
                        split: "val".into(),
                        prereg_sha256: None,
                        tune: Some(p.tune_ref(t)),
                    };
                    let started = ledger_lock
                        .lock()
                        .map_err(|_| anyhow::anyhow!("ledger lock"))
                        .and_then(|_g| ledger::append(state, &entry));
                    let r = started.and_then(|_| {
                        let on = g.first().map_or("on CPU".to_string(), |g| format!("on GPU {g}"));
                        line(&format!("trial {} of {} ({}) {on}", t.index, p.trials.len(), knobs_text(&t.knobs)));
                        trainer.train(&t.path, &t.run_id, g)
                    });
                    if let Err(e) = r {
                        line(&format!("trial {}: {e:#}", t.index));
                        if let Ok(mut f) = failed.lock() {
                            f.push((t.index, format!("{e:#}")));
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

// ------------------------------------------------------------------------------------------------------ selection

/// The choice on val: every trial with its status and val scores, and the chosen one. Reads only val records; a
/// trial without one is `failed` when the ledger shows it started, else `not_run`. Refused while a trial has not run,
/// or has failed unless `allow_failed`.
pub fn select(p: &Plan, entries: &[Entry], allow_failed: bool) -> Result<Value> {
    let mut rows = Vec::new();
    let mut best: Option<(u32, f64)> = None;
    let maxim = p.goal == "max";
    for t in &p.trials {
        let f = p.val_record(t);
        let mut row = json!({"trial": t.index, "knobs": knobs_json(&t.knobs), "config": t.config, "run_id": t.run_id});
        if !f.is_file() {
            row["status"] = json!(if ledger::trial_started(entries, &p.name, t.index) { "failed" } else { "not_run" });
            rows.push(row);
            continue;
        }
        let rec: Value =
            serde_json::from_str(&std::fs::read_to_string(&f)?).with_context(|| format!("parsing {}", f.display()))?;
        if rec["split"] != json!("val") || rec["config"] != json!(t.config) || rec["run_id"] != json!(t.run_id) {
            bail!("{}: not the val record of trial {} ({} run {})", f.display(), t.index, t.config, t.run_id);
        }
        if let Some(h) = rec.pointer(&format!("/units/metrics/{}/higher_is_better", p.metric)).and_then(Value::as_bool)
        {
            if h != maxim {
                bail!(
                    "goal = {:?}, but the record says {} is {} better: fix the space's goal (under another name, as \
                     the space is locked)",
                    p.goal,
                    p.metric,
                    if h { "higher" } else { "lower" }
                );
            }
        }
        let m = &rec["summary"][&p.cell][&p.metric];
        let mean = m["mean"].as_f64().filter(|x| x.is_finite());
        row["seeds"] = m["seeds"].clone();
        row["mean"] = json!(mean);
        let ok = rec.pointer("/guards/ok") == Some(&json!(true));
        row["status"] = json!(match (ok, mean) {
            (true, Some(v)) => {
                if best.is_none_or(|(_, b)| if maxim { v > b } else { v < b }) {
                    best = Some((t.index, v));
                }
                "done"
            }
            (false, _) => "invalid",
            (true, None) => "no_score",
        });
        rows.push(row);
    }
    let count = |s: &str| rows.iter().filter(|r| r["status"] == json!(s)).count();
    let not_run: Vec<u32> =
        p.trials.iter().zip(&rows).filter(|(_, r)| r["status"] == json!("not_run")).map(|(t, _)| t.index).collect();
    if !not_run.is_empty() {
        bail!("trial(s) {not_run:?} of tune {} have not run: run `synaptext tune run` on its space", p.name);
    }
    let failed: Vec<u32> = rows
        .iter()
        .filter(|r| r["status"] == json!("failed"))
        .filter_map(|r| r["trial"].as_u64())
        .map(|x| x as u32)
        .collect();
    if !failed.is_empty() && !allow_failed {
        bail!(
            "trial(s) {failed:?} of tune {} started and have no val record: run the tune again to retry them (each is \
             counted once), or pass --allow-failed to choose among the others (the failed ones stay counted)",
            p.name
        );
    }
    let Some((chosen, mean)) = best else {
        bail!("no trial of tune {} has a val score with its guards passed: nothing to choose", p.name);
    };
    let t = &p.trials[chosen as usize - 1];
    Ok(json!({
        "schema": RESULT_SCHEMA, "tune": p.name, "space_sha256": p.space_sha256, "base": p.base.name,
        "metric": p.metric, "cell": p.cell, "goal": p.goal, "rule": RULE, "split": "val", "trials": rows,
        "chosen": {"trial": chosen, "config": t.config, "run_id": t.run_id, "knobs": knobs_json(&t.knobs), "mean": mean},
        "counts": {"in_space": p.trials.len(), "done": count("done"), "invalid": count("invalid"),
                   "no_score": count("no_score"), "failed": failed.len(),
                   "started": p.trials.iter().filter(|t| ledger::trial_started(entries, &p.name, t.index)).count()},
        "retrain_seeds": p.final_seeds,
    }))
}

/// Writes the result once (a second call keeps the first) and the chosen config; returns the result, its sha256 and
/// the chosen config's path.
pub fn write_result(p: &Plan, result: Value) -> Result<(Value, String, PathBuf)> {
    let f = p.dir.join(RESULT);
    let (doc, bytes) = match std::fs::read(&f) {
        Ok(b) => {
            let have: Value = serde_json::from_slice(&b).with_context(|| format!("parsing {}", f.display()))?;
            if have["space_sha256"] != json!(p.space_sha256) {
                bail!("{} is the result of another space", f.display());
            }
            (have, b)
        }
        Err(_) => {
            let mut doc = result;
            doc["selected_utc"] = json!(utc());
            let b = (serde_json::to_string_pretty(&doc)? + "\n").into_bytes();
            std::fs::create_dir_all(&p.dir)?;
            std::fs::write(&f, &b)?;
            (doc, b)
        }
    };
    let sha = sha256_hex(&bytes);
    let chosen = doc["chosen"]["trial"].as_u64().context("the result chose no trial")? as u32;
    let t = p.trials.get(chosen as usize - 1).context("the chosen trial is not in the space")?;
    let block = TuneBlock {
        name: p.name.clone(),
        space_sha256: p.space_sha256.clone(),
        trial: None,
        chosen: Some(chosen),
        result_sha256: Some(sha.clone()),
    };
    let path = p.chosen_path();
    write_once(&path, &config_text(p, &t.knobs, &p.final_seeds, &block, &format!("the choice of {}", p.name))?)?;
    Ok((doc, sha, path))
}

// ---------------------------------------------------------------------------------------------- the test guards

/// For a config with a `[tune]` block: refuses a trial, and checks that a chosen config is the one its tune's
/// result chose (the result's sha256, the trial and the knobs). Returns the tune's summary for a chosen config, None
/// for an untuned one.
pub fn chosen_summary(loaded: &Loaded, what: &str) -> Result<Option<Value>> {
    let Some(t) = &loaded.cfg.tune else { return Ok(None) };
    if let Some(k) = t.trial {
        bail!(
            "{} is trial {k} of tune {}: a trial is scored on val only and is never {what}. {} the config the tune \
             chose (synaptext tune show)",
            loaded.name,
            t.name,
            if what == "tested" { "Test" } else { "Use" }
        );
    }
    let chosen =
        t.chosen.with_context(|| format!("{}: a [tune] block names a trial or the chosen one", loaded.name))?;
    let f = loaded.project.state().join(DIR).join(&t.name).join(RESULT);
    let bytes = std::fs::read(&f).with_context(|| format!("tune {} has no result ({})", t.name, f.display()))?;
    let sha = sha256_hex(&bytes);
    if t.result_sha256.as_deref() != Some(sha.as_str()) {
        bail!("{}: its tune result {} is not the one it was chosen by (sha256 {sha})", loaded.name, f.display());
    }
    let r: Value = serde_json::from_slice(&bytes)?;
    if r["chosen"]["trial"] != json!(chosen) || r["space_sha256"] != json!(t.space_sha256) {
        bail!("{}: tune {} chose trial {}, not {chosen}", loaded.name, t.name, r["chosen"]["trial"]);
    }
    for (k, v) in r["chosen"]["knobs"].as_object().into_iter().flatten() {
        if loaded.cfg.knobs.get(k).map(resolve::toml_to_json).as_ref() != Some(v) {
            bail!("{}: knobs.{k} is not the value tune {} chose ({v})", loaded.name, t.name);
        }
    }
    Ok(Some(json!({
        "name": t.name, "space_sha256": t.space_sha256, "result_sha256": sha, "chosen": chosen,
        "trials_in_space": r["counts"]["in_space"], "trials_started": r["counts"]["started"], "metric": r["metric"],
        "cell": r["cell"], "goal": r["goal"], "rule": r["rule"],
    })))
}

/// `synaptext train` of a trial config: only after its ledger line (`synaptext tune` writes it first).
pub fn check_train(loaded: &Loaded, entries: &[Entry]) -> Result<()> {
    if let Some(TuneBlock { name, trial: Some(k), .. }) = &loaded.cfg.tune {
        if !ledger::trial_started(entries, name, *k) {
            bail!(
                "{} is trial {k} of tune {name}: it is trained by `synaptext tune run`, which counts it in the ledger first",
                loaded.name
            );
        }
    }
    Ok(())
}

/// `synaptext test` of a variant: a trial never; a chosen config only as its tune chose it and after its
/// preregistration.
pub fn check_test(loaded: &Loaded, preregistered: bool) -> Result<()> {
    if chosen_summary(loaded, "tested")?.is_some() && !preregistered {
        bail!(
            "{} was chosen on val by tune {}: it is tested only after `synaptext dev prereg {}` states the hypothesis",
            loaded.name,
            loaded.cfg.tune.as_ref().map_or("?", |t| t.name.as_str()),
            loaded.path.display()
        );
    }
    Ok(())
}

/// The starter space `synaptext tune new` writes for a config: the card's knobs as comments, to edit before the first
/// run.
pub fn starter(base_rel: &str, card: &crate::zoo::Card, protocol_headline: &str) -> String {
    let mut s = format!(
        "# A tune's search space (docs/design/dev-layer.md 3.9). Edit it before the first `synaptext tune run`: from the first\n\
         # trial on it is locked, and a changed space is a new tune (another file name), counted with this one.\n\
         base = \"{base_rel}\"\n\
         metric = \"{protocol_headline}\"   # one of the protocol's primary metrics, scored on val\n\
         goal = \"max\"                      # max: higher is better; min: lower is better\n\
         search = \"grid\"                   # grid: every combination; random: `trials = N` draws, `sampler_seed = 0`\n\
         max_trials = 8                    # the budget: a space with more trials is refused\n\
         # seeds = [{}]                    # each trial's seeds (default: the base config's)\n\n[knobs]\n\
         # grid: name = [values]; random: name = [values] | {{ uniform = [a, b] }} | {{ loguniform = [a, b] }} | {{ int = [a, b] }}\n",
        card.seeds.first().copied().unwrap_or(project::DEFAULT_SEEDS[0])
    );
    for (k, pair) in &card.knobs {
        if let Some(v) = pair.as_array().and_then(|a| a.get(1)) {
            s += &format!("# {k} = [{v}]\n");
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paths::Paths;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const METRIC: &str = "bleu1.torchmetrics_word@1";

    /// A project with a wang_bart config on the M1a protocol (the bench's card and protocol, from the repo).
    fn project() -> (tempfile::TempDir, Paths, PathBuf) {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("m1a");
        std::fs::create_dir_all(dir.join("configs")).unwrap();
        std::fs::create_dir_all(dir.join("tunes")).unwrap();
        std::fs::write(dir.join(project::PROJECT_FILE), "name = \"m1a\"\n").unwrap();
        std::fs::write(
            dir.join("configs/wang.toml"),
            "base = \"wang_bart\"\nprotocol = \"zuco1-srnrtsr-disjoint@1\"\n\n[knobs]\nbatch = 32\n",
        )
        .unwrap();
        let paths = Paths::for_tests(repo, tmp.path().join("ws"));
        let dir = std::fs::canonicalize(dir).unwrap();
        (tmp, paths, dir)
    }

    fn space(dir: &Path, name: &str, body: &str) -> PathBuf {
        let f = dir.join("tunes").join(format!("{name}.toml"));
        std::fs::write(&f, format!("base = \"configs/wang.toml\"\ngoal = \"max\"\n{body}")).unwrap();
        f
    }

    const GRID: &str =
        "search = \"grid\"\nmax_trials = 4\nseeds = [312]\n[knobs]\nlr2 = [5e-7, 1e-6]\nepochs = [20, 30]\n";

    /// Writes a val record whose score is lr2 * 1e6 + epochs / 100 (best: lr2 1e-6, epochs 30), and a planted test
    /// record that would make trial 1 the best if it were read.
    struct Fake {
        calls: AtomicUsize,
        fail: Option<String>,
    }

    impl Trainer for Fake {
        fn train(&self, config: &Path, run_id: &str, gpus: &[u32]) -> Result<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            assert_eq!(gpus.len(), 1, "one card per trial");
            let l = project::load_config(config).unwrap();
            if self.fail.as_deref() == Some(run_id) {
                bail!("CUDA out of memory");
            }
            let k = |n: &str| l.cfg.knobs.get(n).and_then(num).unwrap();
            let score = k("lr2") * 1e6 + k("epochs") / 100.0;
            let run = l.project.dir.join("records").join(&l.name).join(run_id);
            let rec = |split: &str, s: f64| {
                json!({"kind": "dev", "split": split, "config": l.name, "run_id": run_id, "guards": {"ok": true},
                       "summary": {"ar_eeg": {METRIC: {"seeds": {"312": s}, "mean": s}}},
                       "units": {"metrics": {METRIC: {"higher_is_better": true}}}})
            };
            for (split, s) in [("val", score), ("test", 100.0 - score)] {
                std::fs::create_dir_all(run.join(split)).unwrap();
                std::fs::write(run.join(split).join("record.json"), rec(split, s).to_string()).unwrap();
            }
            Ok(())
        }
    }

    fn quiet(_: &str) {}

    #[test]
    fn a_grid_of_two_knobs_chooses_on_val_counts_every_trial_and_leaves_test_alone() {
        let (_t, paths, dir) = project();
        let f = space(&dir, "lr", GRID);
        let p = plan(&paths, &f).unwrap();
        assert_eq!(p.trials.len(), 4);
        assert_eq!((p.cell.as_str(), p.metric.as_str(), p.seeds.clone()), ("ar_eeg", METRIC, vec![312]));
        assert_eq!(p.trials[1].config, "wang.lr-t002");
        let k2 = &p.trials[1].knobs; // epochs then lr2 (name order), lr2 varying fastest
        assert_eq!((k2["epochs"].as_integer(), k2["lr2"].as_float()), (Some(20), Some(1e-6)));
        lock(&p).unwrap();
        let t2 = project::load_config(&p.trials[1].path).unwrap();
        assert_eq!(t2.cfg.run.seeds, vec![312]);
        assert_eq!(t2.cfg.knobs.get("batch"), Some(&toml::Value::Integer(32)), "the base's knobs stay");
        assert_eq!(t2.cfg.tune.as_ref().and_then(|t| t.trial), Some(2));
        // train refuses a trial config with no ledger line
        let state = dir.join(project::STATE_DIR);
        assert!(format!("{:#}", check_train(&t2, &[]).unwrap_err()).contains("synaptext tune run"));

        let fake = Fake { calls: AtomicUsize::new(0), fail: None };
        assert!(run_trials(&p, &fake, &[0, 1], &quiet).is_empty());
        let entries = ledger::read(&state).unwrap();
        assert_eq!(entries.len(), 4);
        assert!(entries.iter().all(|e| e.kind == "tune" && e.split == "val"));
        assert!(check_train(&t2, &entries).is_ok());
        assert_eq!(ledger::tuning(&entries, Some("lr"))["configs_on_val"], json!({"variant": 4, "anchor": 1}));

        let r = select(&p, &entries, false).unwrap();
        assert_eq!(r["chosen"]["trial"], json!(4), "lr2 1e-6 and epochs 30 are best on val; test would say trial 1");
        assert_eq!(r["counts"]["started"], json!(4));
        let (_, sha, chosen) = write_result(&p, r).unwrap();
        assert_eq!(chosen, dir.join("configs/wang_tuned-lr.toml"));
        let c = project::load_config(&chosen).unwrap();
        assert_eq!(c.cfg.run.seeds, vec![312, 1312, 2312], "retrained at the card's seeds, 312 included");
        assert_eq!(c.cfg.knobs.get("epochs"), Some(&toml::Value::Integer(30)));
        assert_eq!(c.cfg.tune.as_ref().and_then(|t| t.result_sha256.clone()), Some(sha));

        // a second run trains nothing and keeps the result
        assert!(run_trials(&p, &fake, &[0], &quiet).is_empty());
        assert_eq!(fake.calls.load(Ordering::SeqCst), 4);
        let again = select(&p, &ledger::read(&state).unwrap(), false).unwrap();
        assert_eq!(write_result(&p, again).unwrap().2, chosen);

        // test: never a trial; the chosen config only after prereg
        assert!(format!("{:#}", check_test(&t2, true).unwrap_err()).contains("never tested"));
        assert!(format!("{:#}", check_test(&c, false).unwrap_err()).contains("synaptext dev prereg"));
        assert!(check_test(&c, true).is_ok());
        assert_eq!(chosen_summary(&c, "tested").unwrap().unwrap()["trials_started"], json!(4));
        // an edited choice is refused
        let text = std::fs::read_to_string(&chosen).unwrap().replace("epochs = 30", "epochs = 20");
        std::fs::write(&chosen, text).unwrap();
        let c = project::load_config(&chosen).unwrap();
        assert!(format!("{:#}", check_test(&c, true).unwrap_err()).contains("knobs.epochs"));
    }

    /// A random search draws knobs with up to 17 digits. The config's TOML keeps every one, and so must the tune's result
    /// JSON: serde_json's default parser reads this value one unit in the last place off.
    #[test]
    fn a_chosen_knob_with_17_digits_is_the_one_the_tune_wrote() {
        const LR: f64 = 3.1234567890123454e-7;
        assert_eq!(serde_json::from_str::<f64>(&json!(LR).to_string()).unwrap().to_bits(), LR.to_bits());
        let (_t, paths, dir) = project();
        let p =
            plan(&paths, &space(&dir, "lr", &GRID.replace("[5e-7, 1e-6]", "[1e-7, 3.1234567890123454e-7]"))).unwrap();
        lock(&p).unwrap();
        let fake = Fake { calls: AtomicUsize::new(0), fail: None };
        assert!(run_trials(&p, &fake, &[0], &quiet).is_empty());
        let r = select(&p, &ledger::read(&dir.join(project::STATE_DIR)).unwrap(), false).unwrap();
        assert_eq!(r["chosen"]["trial"], json!(4));
        let c = project::load_config(&write_result(&p, r).unwrap().2).unwrap();
        assert_eq!(c.cfg.knobs.get("lr2").and_then(num).map(f64::to_bits), Some(LR.to_bits()));
        // what `synaptext dev prereg` and `synaptext test` check
        assert_eq!(chosen_summary(&c, "preregistered").unwrap().unwrap()["chosen"], json!(4));
        check_test(&c, true).unwrap();
    }

    #[test]
    fn the_space_is_locked_at_the_first_trial() {
        let (_t, paths, dir) = project();
        let f = space(&dir, "lr", GRID);
        let p = plan(&paths, &f).unwrap();
        assert!(!check_lock(&p).unwrap(), "editable until it runs");
        lock(&p).unwrap();
        assert!(check_lock(&p).unwrap());
        space(&dir, "lr", &GRID.replace("[20, 30]", "[20, 40]"));
        let p2 = plan(&paths, &f).unwrap();
        assert!(format!("{:#}", lock(&p2).unwrap_err()).contains("another name"));
        // the base config is locked too
        space(&dir, "lr", GRID);
        let base = dir.join("configs/wang.toml");
        std::fs::write(&base, std::fs::read_to_string(&base).unwrap().replace("32", "16")).unwrap();
        assert!(format!("{:#}", lock(&plan(&paths, &f).unwrap()).unwrap_err()).contains("base config"));
    }

    #[test]
    fn a_failed_trial_is_counted_and_blocks_the_choice_unless_allowed() {
        let (_t, paths, dir) = project();
        let p = plan(&paths, &space(&dir, "lr", GRID)).unwrap();
        lock(&p).unwrap();
        let fake = Fake { calls: AtomicUsize::new(0), fail: Some("lr-t004".into()) };
        let failed = run_trials(&p, &fake, &[0], &quiet);
        assert_eq!(failed.len(), 1);
        assert!(failed[0].1.contains("out of memory"));
        let entries = ledger::read(&dir.join(project::STATE_DIR)).unwrap();
        assert_eq!(ledger::tuning(&entries, Some("lr"))["trials"], json!(4), "the failed trial is a look");
        assert!(format!("{:#}", select(&p, &entries, false).unwrap_err()).contains("--allow-failed"));
        let r = select(&p, &entries, true).unwrap();
        assert_eq!(r["chosen"]["trial"], json!(2), "the best of trials 1-3 on val (1.2)");
        assert_eq!((r["counts"]["failed"].clone(), r["counts"]["started"].clone()), (json!(1), json!(4)));
    }

    #[test]
    fn spaces_that_do_not_fit_are_refused_before_anything_runs() {
        let (_t, paths, dir) = project();
        for (body, why) in [
            ("search = \"grid\"\nmax_trials = 3\n[knobs]\nlr2 = [1e-6, 2e-6]\nepochs = [1, 2]\n", "budget"),
            ("search = \"grid\"\nmax_trials = 4\n[knobs]\nnope = [1]\n", "no such knob"),
            ("search = \"grid\"\nmax_trials = 4\n[knobs]\nepochs = [\"x\"]\n", "another type"),
            ("search = \"grid\"\nmax_trials = 4\nseeds = [7]\n[knobs]\nepochs = [1]\n", "seeds"),
            ("search = \"grid\"\nmax_trials = 4\nmetric = \"wer.jiwer@1\"\n[knobs]\nepochs = [1]\n", "primary"),
            ("search = \"random\"\nmax_trials = 4\n[knobs]\nepochs = { int = [1, 3] }\n", "trials = N"),
            ("search = \"grid\"\nmax_trials = 4\n[knobs]\n", "no [knobs]"),
        ] {
            let e = format!("{:#}", plan(&paths, &space(&dir, "x", body)).unwrap_err());
            assert!(e.contains(why), "{why}: {e}");
        }
    }

    #[test]
    fn a_random_search_draws_the_same_trials_for_the_same_seed() {
        let body = "search = \"random\"\nmax_trials = 6\ntrials = 6\nsampler_seed = 7\n[knobs]\n\
                    lr2 = { loguniform = [1e-7, 1e-5] }\nepochs = { int = [10, 30] }\nbatch = [16, 32]\n";
        let s: Space = toml::from_str(&format!("base = \"b\"\ngoal = \"max\"\n{body}")).unwrap();
        let a = draw(&s).unwrap();
        assert_eq!(a, draw(&s).unwrap());
        assert_eq!(a.len(), 6);
        for t in &a {
            let lr = t["lr2"].as_float().unwrap();
            let ep = t["epochs"].as_integer().unwrap();
            assert!((1e-7..1e-5).contains(&lr) && (10..=30).contains(&ep), "{t:?}");
        }
        let other = Space { sampler_seed: Some(8), ..s };
        assert_ne!(a, draw(&other).unwrap());
    }
}
