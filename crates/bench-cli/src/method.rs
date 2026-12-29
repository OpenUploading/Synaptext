//! `synaptext method new` and `synaptext method check` (docs/extending.md): add a method to the bench, then see what it still
//! needs before `synaptext measure` can run it.
//!
//! `new` writes, and never overwrites:
//! * `pipeline/zoo/<id>/method.toml`, a method card with `status = "planned"` (from `--from`'s card, or with empty fields);
//! * `families/<family>/run_<id>.py`, a run-module stub that `synaptext method check` reports until it is written;
//! * a method section in `families/<family>/SPEC.md` (the file is created for a new family), with the sections every
//!   SPEC has and a marker that stays until they are written;
//! * an `[[experiment]]` entry in `pipeline/experiments.toml`, after the family's last one: a display `name`, the
//!   run module, `status = "planned"` and no tolerance;
//! * rows in `pipeline/published/targets.csv`, only for the values `--target` gives, with their `--source`;
//! * `families/<family>/upstream.lock` with the `--upstream` pin, and `__init__.py` for a new family.
//!
//! `check` reads the repository only (nothing runs, nothing is downloaded) and lists each item `synaptext measure` needs,
//! with what is missing; the card's own problems follow. Exit 0 when nothing `measure` needs is missing, else 1.

use crate::config::{Config, CriterionKind, Experiment};
use crate::output::{self, Doc};
use crate::paths::Paths;
use crate::protocol;
use crate::report::targets;
use crate::zoo::{self, Card, CardStatus};
use anyhow::{bail, Context, Result};
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// Kept in a run-module stub until it is written; `synaptext method check` looks for it.
pub const STUB_MARK: &str = "SYNAPTEXT_METHOD_STUB";
/// Kept in a SPEC section until it is written.
pub const SPEC_MARK: &str = "<!-- synaptext method new: unfinished -->";

#[derive(Subcommand)]
pub enum MethodCmd {
    /// Scaffold a method: its card (status planned), a run-module stub, a SPEC section and an experiment entry;
    /// target rows only for the values --target gives. Overwrites nothing.
    New(Box<NewArgs>),
    /// List what a method still needs before `synaptext measure` can run it; reads the repository only. Exit 1 while
    /// anything is missing.
    Check {
        /// The method id (pipeline/zoo/<id>/method.toml).
        id: String,
    },
}

#[derive(Args, Clone, Debug, Default)]
pub struct NewArgs {
    /// The method id: lower case, digits and _ (pipeline/zoo/<id>/, families/<family>/run_<id>.py, results/<family>/<id>/).
    pub id: String,
    /// The family (families/<family>/); a new name starts a new family.
    #[arg(long)]
    pub family: String,
    /// An existing method card to start from: its upstream pins, env, controls, protocols and resources, and its
    /// experiment's env, GPUs and datasets.
    #[arg(long, value_name = "METHOD")]
    pub from: Option<String>,
    /// The experiment id; default: the next one in the family's phase (E2.6 -> E2.7).
    #[arg(long)]
    pub experiment: Option<String>,
    /// What is run, in a line (the card's and the experiment's `title`); default: the id.
    #[arg(long)]
    pub title: Option<String>,
    /// The short name every results page shows; default: the title.
    #[arg(long)]
    pub display_name: Option<String>,
    /// The paper: an arXiv id or a DOI.
    #[arg(long)]
    pub paper: Option<String>,
    /// A dataset of pipeline/datasets/ the experiment uses (repeat for more).
    #[arg(long = "dataset", value_name = "NAME")]
    pub datasets: Vec<String>,
    /// The Python env (envs/<env>); default: --from's, else the family's first experiment's, else the family name.
    #[arg(long)]
    pub env: Option<String>,
    /// The authors' code, OWNER/REPO@SHA (a full 40-character commit): pinned in families/<family>/upstream.lock.
    #[arg(long, value_name = "OWNER/REPO@SHA")]
    pub upstream: Option<String>,
    /// A published value, CONDITION/METRIC_KEY=VALUE in the unit the run records (repeat for more); needs --source
    /// and --held-out-unit. Without it no target row is written.
    #[arg(long = "target", value_name = "CONDITION/METRIC=VALUE")]
    pub targets: Vec<String>,
    /// The n of the --target values as the paper states it, e.g. "8 participants".
    #[arg(long)]
    pub n: Option<String>,
    /// Where the --target values are printed: the paper and its table or figure.
    #[arg(long)]
    pub source: Option<String>,
    /// The held-out unit of the --target values (trial, session, participant, sentence, ...).
    #[arg(long)]
    pub held_out_unit: Option<String>,
    /// Show the files it would write, and write nothing.
    #[arg(long)]
    pub dry_run: bool,
}

pub fn dispatch(paths: &Paths, cfg: &Config, cmd: MethodCmd, json: bool) -> Result<Doc> {
    match cmd {
        MethodCmd::New(a) => {
            let a = *a;
            let plan = plan_new(&paths.repo, cfg, &a)?;
            if !a.dry_run {
                plan.write(&paths.repo)?;
            }
            let doc = plan.json(a.dry_run);
            if !json {
                print!("{}", plan.text(a.dry_run));
            }
            Ok(Doc::ok(doc))
        }
        MethodCmd::Check { id } => {
            let r = check(&paths.repo, cfg, &id)?;
            if !json {
                print!("{}", r.text());
            }
            let code = if r.ready() { output::OK } else { output::ERROR };
            Ok(Doc { value: r.json(), code })
        }
    }
}

// ----------------------------------------------------------------------------------------------------------- new
/// One file `new` writes: created, or text added to an existing file.
#[derive(Debug, Clone, PartialEq)]
pub struct Write {
    pub path: String,
    /// "create" or "append" (experiments.toml: "insert").
    pub action: &'static str,
    /// The whole file (create) or the text added (append, insert).
    pub text: String,
    /// For "insert": the whole new file.
    pub whole: Option<String>,
}

pub struct Plan {
    pub id: String,
    pub family: String,
    pub experiment: String,
    pub writes: Vec<Write>,
}

impl Plan {
    fn write(&self, repo: &Path) -> Result<()> {
        for w in &self.writes {
            let p = repo.join(&w.path);
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
            }
            let body = match (w.action, &w.whole) {
                ("create", _) => w.text.clone(),
                (_, Some(whole)) => whole.clone(),
                _ => std::fs::read_to_string(&p).unwrap_or_default() + &w.text,
            };
            std::fs::write(&p, body).with_context(|| format!("writing {}", p.display()))?;
        }
        Ok(())
    }

    fn json(&self, dry_run: bool) -> Value {
        json!({"command": "method new", "ok": true, "method": self.id, "family": self.family, "experiment": self.experiment, "dry_run": dry_run,
               "files": self.writes.iter().map(|w| json!({"path": w.path, "action": w.action})).collect::<Vec<_>>(),
               "next": [format!("synaptext method check {}", self.id), "synaptext dashboard".to_string()]})
    }

    fn text(&self, dry_run: bool) -> String {
        let mut s = format!(
            "{} method {} (family {}, experiment {}):\n",
            if dry_run { "would scaffold" } else { "scaffolded" },
            self.id,
            self.family,
            self.experiment
        );
        for w in &self.writes {
            s += &format!("  {:6}  {}\n", w.action, w.path);
        }
        s += &format!("next: synaptext method check {}   (what `synaptext measure` still needs)\n", self.id);
        s += "      synaptext dashboard              (the generated pages list the new experiment)\n";
        s
    }
}

/// `OWNER/REPO@SHA` with a full commit.
fn parse_pin(s: &str) -> Result<(String, String)> {
    let (key, sha) = s.split_once('@').context("--upstream is OWNER/REPO@SHA")?;
    let ok_key =
        key.split('/').count() == 2 && key.split('/').all(|p| !p.is_empty() && !p.contains(char::is_whitespace));
    if !ok_key || !full_sha(sha) {
        bail!("--upstream {s:?}: expected OWNER/REPO@<40-character commit>");
    }
    Ok((key.to_string(), sha.to_string()))
}

fn full_sha(s: &str) -> bool {
    s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit())
}

/// `CONDITION/METRIC_KEY=VALUE`.
fn parse_target(s: &str) -> Result<(String, String, String)> {
    let (k, v) = s.split_once('=').with_context(|| format!("--target {s:?}: expected CONDITION/METRIC=VALUE"))?;
    let (cond, metric) =
        k.split_once('/').with_context(|| format!("--target {s:?}: expected CONDITION/METRIC=VALUE"))?;
    if cond.is_empty() || metric.is_empty() || v.trim().parse::<f64>().map_or(true, |x| !x.is_finite()) {
        bail!("--target {s:?}: expected CONDITION/METRIC=VALUE with a finite number");
    }
    Ok((cond.to_string(), metric.to_string(), v.trim().to_string()))
}

/// `E2.6` -> ("E", 2, 6): the letters, the phase and the number.
fn split_id(id: &str) -> Option<(&str, u32, u32)> {
    let digits = id.find(|c: char| c.is_ascii_digit())?;
    let (p, n) = id[digits..].split_once('.')?;
    Some((&id[..digits], p.parse().ok()?, n.parse().ok()?))
}

/// The next experiment id of a family: its latest phase (E2 of E2.6) and one past the largest number of that phase
/// in pipeline/experiments.toml or in the rows of `plan` (docs/experiments.md, which also lists work not wired yet).
pub fn next_experiment(cfg: &Config, family: &str, plan: &str) -> Option<String> {
    let (letters, phase) = cfg
        .experiments
        .iter()
        .filter(|e| e.family == family)
        .filter_map(|e| split_id(&e.id))
        .map(|(l, p, _)| (l, p))
        .max_by_key(|&(l, p)| (p, l))?;
    let planned = plan.lines().filter_map(|l| l.strip_prefix("| ")?.split_whitespace().next());
    let n = cfg
        .experiments
        .iter()
        .map(|e| e.id.as_str())
        .chain(planned)
        .filter_map(split_id)
        .filter(|&(l, p, _)| l == letters && p == phase)
        .map(|(_, _, n)| n)
        .max()?;
    Some(format!("{letters}{phase}.{}", n + 1))
}

fn q(s: &str) -> String {
    toml::Value::String(s.to_string()).to_string()
}

fn list(xs: &[String]) -> String {
    format!("[{}]", xs.iter().map(|x| q(x)).collect::<Vec<_>>().join(", "))
}

pub fn plan_new(repo: &Path, cfg: &Config, a: &NewArgs) -> Result<Plan> {
    if !protocol::name(&a.id) {
        bail!("method id {:?}: lower case letters, digits and _ only", a.id);
    }
    if !protocol::name(&a.family) {
        bail!("family {:?}: lower case letters, digits and _ only", a.family);
    }
    let card_path = format!("{}/{}/{}", zoo::DIR, a.id, zoo::CARD);
    if repo.join(&card_path).exists() {
        bail!("{card_path} exists: `synaptext method new` overwrites nothing");
    }
    if cfg.experiments.iter().any(|e| e.family == a.family && e.methods.contains(&a.id)) {
        bail!("an experiment of family {} already lists method {}", a.family, a.id);
    }
    let from = match &a.from {
        Some(m) => {
            let p = repo.join(zoo::DIR).join(m).join(zoo::CARD);
            let text = std::fs::read_to_string(&p).with_context(|| format!("--from {m}: no card {}", p.display()))?;
            let card: Card = toml::from_str(&text).with_context(|| format!("--from {m}: parsing {}", p.display()))?;
            if card.family != a.family {
                bail!("--from {m} is a method of family {}, not {}", card.family, a.family);
            }
            let value: toml::Table = toml::from_str(&text)?;
            Some((card, value))
        }
        None => None,
    };
    let from_exp: Option<&Experiment> = from
        .as_ref()
        .and_then(|(c, _)| c.measured_in.first())
        .and_then(|id| cfg.experiments.iter().find(|e| &e.id == id));
    let exp_id = match &a.experiment {
        Some(e) => e.clone(),
        None => next_experiment(
            cfg,
            &a.family,
            &std::fs::read_to_string(repo.join("docs/experiments.md")).unwrap_or_default(),
        )
        .with_context(|| {
            format!("family {} has no experiment to number from: give --experiment (e.g. E9.1)", a.family)
        })?,
    };
    if cfg.experiments.iter().any(|e| e.id == exp_id) {
        bail!("experiment {exp_id} is already in pipeline/experiments.toml");
    }
    for d in &a.datasets {
        if !cfg.datasets.contains_key(d) {
            bail!("--dataset {d}: no pipeline/datasets/{d}.toml (docs/extending.md, section 3)");
        }
    }
    let pin = a.upstream.as_deref().map(parse_pin).transpose()?;
    let tgts: Vec<_> = a.targets.iter().map(|t| parse_target(t)).collect::<Result<_>>()?;
    if !tgts.is_empty() && (a.source.is_none() || a.held_out_unit.is_none()) {
        bail!("--target needs --source (the paper and its table or figure) and --held-out-unit");
    }
    let datasets: Vec<String> = if a.datasets.is_empty() {
        from_exp.map(|e| e.datasets.clone()).unwrap_or_default()
    } else {
        a.datasets.clone()
    };
    if !tgts.is_empty() && datasets.is_empty() {
        bail!("--target needs the dataset its values come from: give --dataset");
    }
    let title = a.title.clone().unwrap_or_else(|| a.id.clone());
    let display = a.display_name.clone().unwrap_or_else(|| title.clone());
    let env = a
        .env
        .clone()
        .or_else(|| from_exp.map(|e| e.env.clone()))
        .or_else(|| cfg.experiments.iter().find(|e| e.family == a.family).map(|e| e.env.clone()))
        .unwrap_or_else(|| a.family.clone());
    let fam_dir = repo.join("families").join(&a.family);
    let new_family = !fam_dir.is_dir();
    let mut writes = Vec::new();

    // the card
    writes.push(Write {
        path: card_path,
        action: "create",
        text: card_text(a, &title, &exp_id, &env, pin.as_ref(), from.as_ref().map(|(_, v)| v))?,
        whole: None,
    });
    if new_family {
        writes.push(Write {
            path: format!("families/{}/__init__.py", a.family),
            action: "create",
            text: String::new(),
            whole: None,
        });
    }
    // the pin
    let lock = format!("families/{}/upstream.lock", a.family);
    if let Some((key, sha)) = &pin {
        let have = std::fs::read_to_string(repo.join(&lock)).ok();
        let line = format!("{key}@{sha}  {}\n", key.replace('/', "__"));
        match have {
            None => writes.push(Write {
                path: lock,
                action: "create",
                text: format!(
                    "# Upstream code for the {} family, pinned to exact commits (docs/protocol.md §5).\n\
                     # Format: <owner>/<repo>@<sha>  <clone dir under $SYNAPTEXT_ROOT/upstream/>\n{line}",
                    a.family
                ),
                whole: None,
            }),
            Some(t)
                if t.lines()
                    .any(|l| l.split_whitespace().next().is_some_and(|w| w.starts_with(&format!("{key}@")))) =>
            {
                bail!("{lock} already pins {key}; leave out --upstream, or change the pin there")
            }
            Some(t) => writes.push(Write {
                path: lock,
                action: "append",
                text: if t.ends_with('\n') || t.is_empty() { line } else { format!("\n{line}") },
                whole: None,
            }),
        }
    }
    // the run module
    let module = format!("families/{}/run_{}.py", a.family, a.id);
    if repo.join(&module).exists() {
        bail!("{module} exists: `synaptext method new` overwrites nothing");
    }
    writes.push(Write { path: module, action: "create", text: module_text(a, &title, &exp_id), whole: None });
    // the SPEC section
    let spec = format!("families/{}/SPEC.md", a.family);
    let section = spec_section(&a.id, &exp_id);
    match std::fs::read_to_string(repo.join(&spec)) {
        Ok(t) if t.contains(&format!("\n## Method: {} (", a.id)) => bail!("{spec} already has a section for {}", a.id),
        Ok(t) => writes.push(Write {
            path: spec,
            action: "append",
            text: format!("{}\n{section}", if t.ends_with('\n') { "" } else { "\n" }),
            whole: None,
        }),
        Err(_) => writes.push(Write {
            path: spec,
            action: "create",
            text: format!(
                "# Run specification: {}\n\nThe family's data, upstream code, published values and controls, one \
                 section per method (docs/extending.md).\n\n{section}",
                a.family
            ),
            whole: None,
        }),
    }
    // the experiment entry
    let entry = experiment_text(a, &exp_id, &title, &display, &env, &datasets, from_exp);
    let exp_path = repo.join("pipeline/experiments.toml");
    let old = std::fs::read_to_string(&exp_path).context("reading pipeline/experiments.toml")?;
    let whole = insert_experiment(&old, &a.family, &entry);
    toml::from_str::<toml::Table>(&whole).context("the new pipeline/experiments.toml does not parse (a bug)")?;
    writes.push(Write { path: "pipeline/experiments.toml".into(), action: "insert", text: entry, whole: Some(whole) });
    // the targets
    if !tgts.is_empty() {
        let tp = targets::path(repo);
        let old = std::fs::read_to_string(&tp).context("reading pipeline/published/targets.csv")?;
        let header: Vec<String> = old.lines().next().unwrap_or("").split(',').map(str::to_string).collect();
        let mut text = String::new();
        let mut w = csv::WriterBuilder::new().terminator(csv::Terminator::Any(b'\n')).from_writer(Vec::new());
        for (cond, metric, value) in &tgts {
            let tid = format!("{}-{}-{}", a.id, cond, metric).replace(['_', '.', '/'], "-");
            let row: BTreeMap<&str, String> = BTreeMap::from([
                ("target_id", tid),
                ("family", a.family.clone()),
                ("method", a.id.clone()),
                ("dataset", datasets[0].clone()),
                ("condition", cond.clone()),
                ("metric_key", metric.clone()),
                ("split_unit", a.held_out_unit.clone().unwrap_or_default()),
                ("n", a.n.clone().unwrap_or_default()),
                ("value", value.clone()),
                ("kind", "published".into()),
                ("source", a.source.clone().unwrap_or_default()),
            ]);
            w.write_record(header.iter().map(|h| row.get(h.as_str()).cloned().unwrap_or_default()))?;
        }
        text += &String::from_utf8(w.into_inner()?)?;
        if !old.ends_with('\n') {
            text = format!("\n{text}");
        }
        writes.push(Write { path: targets::REL.into(), action: "append", text, whole: None });
    }
    Ok(Plan { id: a.id.clone(), family: a.family.clone(), experiment: exp_id, writes })
}

/// The card: --from's sections with this method's id, title and experiment, or empty fields to fill in.
fn card_text(
    a: &NewArgs,
    title: &str,
    exp: &str,
    env: &str,
    pin: Option<&(String, String)>,
    from: Option<&toml::Table>,
) -> Result<String> {
    let mut t = toml::Table::new();
    let s = |v: &str| toml::Value::String(v.to_string());
    // The top-level fields in the order of docs/design/dev-layer.md 3.3; the tables follow (toml writes them sorted).
    let top = format!(
        "id = {}\nfamily = {}\ntitle = {}\npaper = {}\nadapter_api = 1\nversion = 1\nstatus = \"planned\"\nmeasured_in = {}\n\n",
        q(&a.id),
        q(&a.family),
        q(title),
        q(a.paper.as_deref().unwrap_or("")),
        list(&[exp.to_string()])
    );
    // The core env is pyproject.toml's (`synaptext setup core`); a family env has its lock under families/<family>/lock/.
    let lock =
        if env == "core" { "pyproject.toml".to_string() } else { format!("families/{}/lock/{env}.txt", a.family) };
    let fresh_env = || -> toml::Table {
        let mut e = toml::Table::new();
        e.insert("name".into(), s(env));
        e.insert("lock".into(), s(&lock));
        e.insert("setup".into(), toml::Value::Array(vec![s(&format!("families/{}/setup.sh", a.family)), s(exp)]));
        e.insert("python".into(), s(""));
        e.insert("torch".into(), s(""));
        e
    };
    let fresh_upstream = |key: &str| -> toml::Table {
        let mut u = toml::Table::new();
        u.insert("lock_key".into(), s(key));
        u.insert("series".into(), toml::Value::Array(vec![]));
        u.insert("upstream_tree".into(), s(""));
        u.insert("licence".into(), s(""));
        u
    };
    match from {
        Some(f) => {
            for k in ["upstream", "env", "driver", "knobs", "hooks", "protected", "controls", "protocols", "resources"]
            {
                if let Some(v) = f.get(k) {
                    t.insert(k.into(), v.clone());
                }
            }
            if let Some(toml::Value::Table(e)) = t.get_mut("env") {
                if let Some(toml::Value::Array(setup)) = e.get_mut("setup") {
                    if setup.len() == 2 {
                        setup[1] = s(exp);
                    }
                }
            }
            if let Some((key, _)) = pin {
                // Another codebase: --from's pins, patches and tree do not apply to it.
                let mut u = toml::Table::new();
                u.insert(upstream_name(key), toml::Value::Table(fresh_upstream(key)));
                t.insert("upstream".into(), toml::Value::Table(u));
            }
        }
        None => {
            let key = pin.map(|(k, _)| k.as_str()).unwrap_or("");
            let mut u = toml::Table::new();
            u.insert(
                if key.is_empty() { "main".into() } else { upstream_name(key) },
                toml::Value::Table(fresh_upstream(key)),
            );
            t.insert("upstream".into(), toml::Value::Table(u));
            t.insert("env".into(), toml::Value::Table(fresh_env()));
            let mut c = toml::Table::new();
            c.insert("noise".into(), s(""));
            c.insert("zero".into(), s(""));
            t.insert("controls".into(), toml::Value::Table(c));
            let mut p = toml::Table::new();
            p.insert("allowed".into(), toml::Value::Array(vec![]));
            p.insert("default".into(), s(""));
            t.insert("protocols".into(), toml::Value::Table(p));
            let mut r = toml::Table::new();
            r.insert("gpus_per_seed".into(), toml::Value::Integer(1));
            r.insert("gpu_mem_mib".into(), toml::Value::Integer(0));
            t.insert("resources".into(), toml::Value::Table(r));
        }
    }
    let head = format!(
        "# Method card (docs/design/dev-layer.md 3.3), written by `synaptext method new`{}. status = \"planned\" until the bench has\n\
         # run and measured the method: `synaptext check` reports the card's gaps as warnings, and `synaptext method check {}`\n\
         # lists what `synaptext measure` still needs. Fill in the empty fields:\n\
         #   paper                   an arXiv id or a DOI\n\
         #   upstream.<name>         lock_key = OWNER/REPO as pinned in families/{}/upstream.lock; series = the numbered\n\
         #                           patches applied in order; upstream_tree = `git rev-parse <sha>^{{tree}}` with them\n\
         #                           applied; licence = the repository's licence, \"none\" when it states none\n\
         #   env                     the Python and torch versions of the env lock\n\
         #   controls                each control the run applies, as \"<definition>@<version>\" (SPEC.md, Controls)\n\
         #   protocols, resources    for the dev layer once the method is measured (docs/design/dev-layer.md)\n\n",
        a.from.as_deref().map(|m| format!(" from {m}'s card")).unwrap_or_default(),
        a.id,
        a.family
    );
    Ok(head + &top + &toml::to_string(&t)?)
}

fn upstream_name(key: &str) -> String {
    let repo = key.rsplit('/').next().unwrap_or(key).to_ascii_lowercase();
    let n: String = repo.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    if n.is_empty() {
        "main".into()
    } else {
        n
    }
}

fn module_text(a: &NewArgs, title: &str, exp: &str) -> String {
    format!(
        r#""""The run module of experiment {exp} (`synaptext run {exp}`): {title}.

Written by `synaptext method new`. Write run(): call the authors' code at the commit pinned in
families/{fam}/upstream.lock, with every change to it as a numbered patch, and return the summary; main() compares
it with pipeline/published/targets.csv and writes the record (docs/extending.md, section 2; examples/extending/
has a run module that works). Delete the {mark} line when run() is written: `synaptext method check {id}` reports
this module as a stub until then.
"""
import argparse

from synaptext.records import new_run_id, write_record
from synaptext.targets import compare

FAMILY, METHOD = "{fam}", "{id}"
{mark} = True


def run(args) -> dict:
    """The measured values by condition, as pipeline/published/targets.csv names them: {{condition: {{metric_key: value}}}}."""
    raise NotImplementedError("families/{fam}/run_{id}.py: write run() (docs/extending.md, section 2)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default=None, help="default: a UTC stamp plus the method id")
    args = ap.parse_args(argv)
    summary = run(args)
    payload = {{
        "dataset": "",          # the dataset and its version
        "metric": "",           # the metric and its unit
        "split_units": {{}},      # condition -> held-out unit
        "summary": summary,
        "comparison": compare(FAMILY, METHOD, summary),
    }}
    print(write_record(FAMILY, METHOD, args.run_id or new_run_id(METHOD), payload))


if __name__ == "__main__":
    main()
"#,
        fam = a.family,
        id = a.id,
        mark = STUB_MARK,
    )
}

pub fn spec_section(id: &str, exp: &str) -> String {
    format!(
        "## Method: {id} ({exp}, planned)\n\n\
         {SPEC_MARK}\n\
         Written by `synaptext method new`. Fill in each part, then delete the line above; `synaptext method check {id}` reports\n\
         this section as unfinished until then.\n\n\
         ### Data and split\n\nThe dataset and its version and licence; the held-out unit and how the folds are made.\n\n\
         ### Upstream code\n\nThe authors' repository, the commit pinned in `upstream.lock`, and each patch with its reason.\n\n\
         ### Published values\n\nEach value the run is compared with: the paper and its table or figure, the condition, the \
         metric and its unit, as in `pipeline/published/targets.csv`.\n\n\
         ### Controls\n\nEach control the run applies (noise, zero, shuffled input, ...) and how, as in the card's \
         `[controls]`.\n\n\
         ### Compute\n\nGPUs, memory per card, disk and wall-clock time.\n\n\
         ### Criterion\n\nThe tolerance, fixed before the run (`tolerance_points` in `pipeline/experiments.toml`, or on a \
         row of `pipeline/published/targets.csv`).\n"
    )
}

#[allow(clippy::too_many_arguments)]
fn experiment_text(
    a: &NewArgs,
    exp: &str,
    title: &str,
    display: &str,
    env: &str,
    datasets: &[String],
    from: Option<&Experiment>,
) -> String {
    let mut s = format!(
        "[[experiment]]\nid = {}\ntitle = {}\nname = {}\nfamily = {}\nenv = {}\nmodule = {}\nargs = []\nprocs = 1\n",
        q(exp),
        q(title),
        q(display),
        q(&a.family),
        q(env),
        q(&format!("families.{}.run_{}", a.family, a.id))
    );
    if let Some(e) = from.filter(|e| e.gpus > 0) {
        s += &format!("gpus = {}\n", e.gpus);
        if let Some(m) = e.gpu_mem_mib {
            s += &format!("gpu_mem_mib = {m}\n");
        }
    }
    s += &format!("datasets = {}\nmethods = {}\n", list(datasets), list(std::slice::from_ref(&a.id)));
    s += &format!(
        "# Before the status leaves \"planned\": tolerance_points, fixed before the run, and\n\
         # setup_differences, one item per way the setup differs from the paper's. `synaptext method check {}` lists the rest.\n\
         status = \"planned\"\n",
        a.id
    );
    s
}

/// The experiments file with `entry` after the family's last experiment (else at the end), one blank line apart. The
/// comment lines just above the next table belong to it, not to the family's block.
pub fn insert_experiment(old: &str, family: &str, entry: &str) -> String {
    let lines: Vec<&str> = old.lines().collect();
    let fam = format!("family = {}", q(family));
    let mut end_of_last: Option<usize> = None;
    let mut i = 0;
    while i < lines.len() {
        if lines[i].trim() == "[[experiment]]" {
            let mut j = i + 1;
            while j < lines.len() && !lines[j].trim_start().starts_with('[') {
                j += 1;
            }
            if lines[i..j].iter().any(|l| l.trim() == fam) {
                let mut end = j;
                while end > i + 1 && (lines[end - 1].trim().is_empty() || lines[end - 1].trim_start().starts_with('#'))
                {
                    end -= 1;
                }
                end_of_last = Some(end);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    let at = end_of_last.unwrap_or(lines.len());
    let mut before: Vec<&str> = lines[..at].to_vec();
    while before.last().is_some_and(|l| l.trim().is_empty()) {
        before.pop();
    }
    let mut out = before.join("\n");
    out += "\n\n";
    out += entry;
    let mut rest = &lines[at..];
    while rest.first().is_some_and(|l| l.trim().is_empty()) {
        rest = &rest[1..];
    }
    if !rest.is_empty() {
        out += "\n";
        out += &rest.join("\n");
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
}

// --------------------------------------------------------------------------------------------------------- check
/// One thing `synaptext measure` needs.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub id: &'static str,
    pub ok: bool,
    pub detail: String,
}

pub struct Checked {
    pub id: String,
    pub status: &'static str,
    pub experiment: Option<String>,
    pub items: Vec<Item>,
    pub card_problems: Vec<String>,
}

impl Checked {
    pub fn ready(&self) -> bool {
        self.items.iter().all(|i| i.ok)
    }

    /// `ready_to_measure` is false for an example card, which `synaptext measure` refuses; nothing is missing from it, so
    /// `ok` stays true.
    pub fn json(&self) -> Value {
        let missing: Vec<Value> =
            self.items.iter().filter(|i| !i.ok).map(|i| json!({"item": i.id, "detail": i.detail})).collect();
        json!({"command": "method check", "ok": self.ready(), "method": self.id, "card_status": self.status, "experiment": self.experiment,
               "ready_to_measure": self.ready() && self.status != "example", "missing": missing,
               "items": self.items.iter().map(|i| json!({"item": i.id, "ok": i.ok, "detail": i.detail})).collect::<Vec<_>>(),
               "card_problems": self.card_problems})
    }

    pub fn text(&self) -> String {
        let n = self.items.iter().filter(|i| !i.ok).count();
        let mut s = format!(
            "method {} ({} card{}): {}\n",
            self.id,
            self.status,
            self.experiment.as_deref().map(|e| format!(", experiment {e}")).unwrap_or_default(),
            if self.status == "example" {
                "an example card, which `synaptext measure` refuses; it runs in the dev layer".to_string()
            } else if n == 0 {
                "nothing missing for `synaptext measure`".to_string()
            } else {
                format!("{n} missing for `synaptext measure`")
            }
        );
        for i in &self.items {
            s += &format!("  {}  {:18} {}\n", if i.ok { "ok  " } else { "MISS" }, i.id, i.detail);
        }
        if !self.card_problems.is_empty() {
            s += &format!(
                "card ({} for `synaptext check`):\n",
                if self.status == "planned" { "warnings" } else { "errors" }
            );
            for p in &self.card_problems {
                s += &format!("  - {p}\n");
            }
        }
        s
    }
}

fn item(id: &'static str, missing: Vec<String>, ok: impl Into<String>) -> Item {
    if missing.is_empty() {
        Item { id, ok: true, detail: ok.into() }
    } else {
        Item { id, ok: false, detail: missing.join("; ") }
    }
}

/// Every pin of upstream.lock: OWNER/REPO -> commit.
fn pins(repo: &Path, family: &str) -> BTreeMap<String, String> {
    std::fs::read_to_string(repo.join("families").join(family).join("upstream.lock"))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.split_whitespace().next())
        .filter(|w| !w.starts_with('#'))
        .filter_map(|w| w.split_once('@').map(|(k, s)| (k.to_string(), s.to_string())))
        .collect()
}

pub fn check(repo: &Path, cfg: &Config, id: &str) -> Result<Checked> {
    let path = repo.join(zoo::DIR).join(id).join(zoo::CARD);
    if !path.is_file() {
        bail!("no method card {}/{id}/{} (synaptext method new {id} --family <family>)", zoo::DIR, zoo::CARD);
    }
    let card = Card::load(&path)?;
    let protocols = protocol::check_all(repo, cfg).0;
    let card_problems = card.problems(repo, cfg, &protocols, id);
    if card.status == CardStatus::Example {
        // an example baseline of the bench: never measured, so no experiment to get ready
        let items = vec![item("example", vec![], "an example card: never measured, never in results/")];
        return Ok(Checked { id: id.into(), status: status_name(card.status), experiment: None, items, card_problems });
    }
    let fam = &card.family;
    let exp = cfg
        .experiments
        .iter()
        .find(|e| e.family == *fam && e.methods.contains(&card.id))
        .or_else(|| card.measured_in.iter().find_map(|m| cfg.experiments.iter().find(|e| &e.id == m)));
    let mut items = Vec::new();
    let Some(e) = exp else {
        items.push(item(
            "experiment",
            vec![format!("no experiment in pipeline/experiments.toml lists method {id} in `methods`")],
            "",
        ));
        return Ok(Checked { id: id.into(), status: status_name(card.status), experiment: None, items, card_problems });
    };
    items.push(item(
        "experiment",
        if e.name.as_deref().is_none_or(|n| n.trim().is_empty()) {
            vec![format!("{} has no display `name`", e.id)]
        } else {
            vec![]
        },
        format!("{} in pipeline/experiments.toml", e.id),
    ));
    let module = repo.join(e.module.replace('.', "/")).with_extension("py");
    let module_rel = module.strip_prefix(repo).unwrap_or(&module).display().to_string();
    items.push(item(
        "run_module",
        match std::fs::read_to_string(&module) {
            Err(_) => vec![format!("{module_rel} (module {}) not found", e.module)],
            Ok(t) if t.contains(STUB_MARK) => {
                vec![format!("{module_rel} is the stub: write run(), then delete {STUB_MARK}")]
            }
            Ok(_) => vec![],
        },
        module_rel.clone(),
    ));
    let setup = repo.join("families").join(fam).join("setup.sh");
    let core = fam == "inner_speech_eeg" && e.env == "core";
    items.push(item(
        "setup",
        match std::fs::read_to_string(&setup) {
            _ if core => vec![],
            Err(_) => vec![format!(
                "families/{fam}/setup.sh does not exist (the entry `synaptext measure` calls: families/SETUP.md)"
            )],
            Ok(t) if !t.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.')).any(|w| w == e.id) => {
                vec![format!("families/{fam}/setup.sh does not name {} (its env, data and prepare steps)", e.id)]
            }
            Ok(_) => vec![],
        },
        if core {
            "the core env (synaptext setup core)".to_string()
        } else {
            format!("families/{fam}/setup.sh covers {}", e.id)
        },
    ));
    let mut data = Vec::new();
    if e.datasets.is_empty() {
        data.push(format!("{} lists no dataset (pipeline/datasets/<name>.toml, then `datasets` in the entry)", e.id));
    }
    for d in &e.datasets {
        match cfg.datasets.get(d) {
            None => data.push(format!("no pipeline/datasets/{d}.toml")),
            Some(ds) if ds.license.trim().is_empty() => data.push(format!("pipeline/datasets/{d}.toml has no license")),
            Some(ds) if ds.sources.is_empty() => data.push(format!("pipeline/datasets/{d}.toml has no [[source]]")),
            Some(_) => {}
        }
    }
    items.push(item("data", data, format!("{} (synaptext fetch checks every file)", e.datasets.join(", "))));
    let pinned = pins(repo, fam);
    let mut pin_miss = Vec::new();
    let mut lic_miss = Vec::new();
    if card.upstream.is_empty() {
        pin_miss.push("the card has no [upstream.<name>]".to_string());
    }
    for (name, u) in &card.upstream {
        match pinned.get(&u.lock_key) {
            _ if u.lock_key.is_empty() => pin_miss.push(format!("upstream.{name}.lock_key is empty")),
            None => pin_miss.push(format!("{} is not pinned in families/{fam}/upstream.lock", u.lock_key)),
            Some(sha) if !full_sha(sha) => {
                pin_miss.push(format!("{}@{sha} in upstream.lock is not a full 40-character commit", u.lock_key))
            }
            Some(_) => {}
        }
        if u.licence.trim().is_empty() {
            lic_miss.push(format!("upstream.{name}.licence is empty (\"none\" when the repository states none)"));
        }
    }
    let keys: Vec<&str> = card.upstream.values().map(|u| u.lock_key.as_str()).collect();
    items.push(item("upstream_pin", pin_miss, format!("{} pinned in families/{fam}/upstream.lock", keys.join(", "))));
    items.push(item("licence", lic_miss, "every upstream licence is stated"));
    items.push(item(
        "env_lock",
        if card.env.name == "core" || repo.join(&card.env.lock).is_file() {
            vec![]
        } else {
            vec![format!("{} not found (the pinned env {})", card.env.lock, card.env.name)]
        },
        if card.env.name == "core" { "the core env".into() } else { card.env.lock.clone() },
    ));
    let mut ctrl = Vec::new();
    if !card.controls.keys().any(|k| k == "noise" || k == "zero") {
        ctrl.push("the card declares neither a noise nor a zero control (docs/protocol.md §3)".to_string());
    }
    for (k, v) in &card.controls {
        if !protocol::versioned(v) {
            ctrl.push(format!("controls.{k} {v:?} is not \"<definition>@<version>\""));
        }
    }
    items.push(item("controls", ctrl, card.controls.keys().cloned().collect::<Vec<_>>().join(", ")));
    let rows: Vec<targets::Target> = targets::load(&targets::path(repo))
        .unwrap_or_default()
        .into_iter()
        .filter(|t| t.family == *fam && e.methods.contains(&t.method))
        .collect();
    let measured_only = e.criterion == CriterionKind::MeasuredOnly;
    let mut tg = Vec::new();
    if !measured_only {
        if rows.is_empty() {
            tg.push(format!(
                "pipeline/published/targets.csv has no row for method {id} (or set criterion = \"measured_only\" for a run with \
                 no published value)"
            ));
        }
        if e.criterion == CriterionKind::AbsGap && e.tolerance_points.is_none() && !rows.is_empty() {
            tg.push(format!("{} has no tolerance_points (fixed before the run, pipeline/experiments.toml)", e.id));
        }
        if !rows.is_empty() && e.setup_differences.is_empty() {
            tg.push(format!("{} has no setup_differences (one item per difference from the paper, or \"none\")", e.id));
        }
    }
    items.push(item(
        "targets",
        tg,
        if measured_only {
            "measured only: no published value".to_string()
        } else {
            format!("{} published value(s)", rows.len())
        },
    ));
    let spec = repo.join("families").join(fam).join("SPEC.md");
    let spec_text = std::fs::read_to_string(&spec).unwrap_or_default();
    let head = format!("## Method: {id} (");
    let spec_miss = match spec_text.find(&head) {
        // A SPEC written before `synaptext method new` names the method or its experiment where it describes them.
        None if spec_text.contains(id) || spec_text.contains(&e.id) => vec![],
        None => vec![format!("families/{fam}/SPEC.md names neither {id} nor {}", e.id)],
        Some(at) => {
            let rest = &spec_text[at + head.len()..];
            let section = &rest[..rest.find("\n## ").unwrap_or(rest.len())];
            if section.contains(SPEC_MARK) {
                vec![format!("families/{fam}/SPEC.md: the {id} section is unfinished (its marker line is still there)")]
            } else {
                vec![]
            }
        }
    };
    items.push(item("spec", spec_miss, format!("families/{fam}/SPEC.md")));
    let plan = std::fs::read_to_string(repo.join("docs/experiments.md")).unwrap_or_default();
    items.push(item(
        "experiments_md",
        if plan.lines().any(|l| l.starts_with(&format!("| {} |", e.id))) {
            vec![]
        } else {
            vec![format!("docs/experiments.md has no row for {} (its source, compute and status)", e.id)]
        },
        format!("docs/experiments.md row {}", e.id),
    ));
    items.push(item(
        "status",
        if e.status == "planned" {
            vec![format!("{} is planned: set status = \"ready\" once the items above are done", e.id)]
        } else {
            vec![]
        },
        format!("{} is {}", e.id, e.status),
    ));
    Ok(Checked {
        id: id.into(),
        status: status_name(card.status),
        experiment: Some(e.id.clone()),
        items,
        card_problems,
    })
}

fn status_name(s: CardStatus) -> &'static str {
    match s {
        CardStatus::Measured => "measured",
        CardStatus::Planned => "planned",
        CardStatus::Example => "example",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_pins_and_targets_parse_strictly() {
        let sha = "a07cf91452a4ee67eb413c38ff7bab56c6987545";
        assert_eq!(parse_pin(&format!("Mike/EEG-To-Text@{sha}")).unwrap().0, "Mike/EEG-To-Text");
        for bad in ["Mike/EEG@a07cf91".to_string(), format!("EEG@{sha}"), format!("a/b/c@{sha}")] {
            assert!(parse_pin(&bad).is_err(), "{bad}");
        }
        assert_eq!(parse_target("ar_eeg/bleu1=0.1302").unwrap(), ("ar_eeg".into(), "bleu1".into(), "0.1302".into()));
        for bad in ["bleu1=0.1", "a/b=x", "a/b=nan", "/b=1"] {
            assert!(parse_target(bad).is_err(), "{bad}");
        }
        assert_eq!(upstream_name("MikeWangWZHL/EEG-To-Text"), "eeg_to_text");
    }

    #[test]
    fn an_example_card_is_never_ready_to_measure() {
        let checked = |status, ok| {
            let items = vec![Item { id: "x", ok, detail: String::new() }];
            Checked { id: "m".into(), status, experiment: None, items, card_problems: vec![] }.json()
        };
        let fields =
            |v: Value| (v["ok"].clone(), v["ready_to_measure"].clone(), v["missing"].as_array().unwrap().len());
        assert_eq!(fields(checked("example", true)), (json!(true), json!(false), 0));
        assert_eq!(fields(checked("measured", true)), (json!(true), json!(true), 0));
        assert_eq!(fields(checked("planned", false)), (json!(false), json!(false), 1));
    }

    #[test]
    fn the_entry_goes_after_the_familys_last_experiment() {
        let old = "# head\n\n[[experiment]]\nid = \"A1.1\"\nfamily = \"a\"\n\n[[experiment]]\nid = \"B1.1\"\nfamily = \"b\"\n\n\
                   [[experiment]]\nid = \"A1.2\"\nfamily = \"a\"\nstatus = \"done\"\n\n# tail\n[[experiment]]\nid = \"C\"\nfamily = \"c\"\n";
        let new = insert_experiment(old, "a", "[[experiment]]\nid = \"A1.3\"\nfamily = \"a\"\n");
        assert!(
            new.contains("status = \"done\"\n\n[[experiment]]\nid = \"A1.3\"\nfamily = \"a\"\n\n# tail\n"),
            "{new}"
        );
        let tail = old.replace("\n\n# tail\n", "\n# tail\n\n");
        assert_eq!(
            insert_experiment(&tail, "a", "[[experiment]]\nid = \"A1.3\"\nfamily = \"a\"\n"),
            new.replace("# tail\n", "# tail\n\n")
        );
        let end = insert_experiment(old, "z", "[[experiment]]\nid = \"Z\"\n");
        assert!(end.ends_with("family = \"c\"\n\n[[experiment]]\nid = \"Z\"\n"), "{end}");
    }
}
