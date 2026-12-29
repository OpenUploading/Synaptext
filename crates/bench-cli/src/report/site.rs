//! `synaptext site --out DIR`: the results site, built from `results/index.json` and the run records.
//!
//! The site shows measured values only (docs/protocol.md §1): each measured quantity with its
//! seeds' spread, held-out unit, n, runs and our own controls, drawn as well as written. It shows no published value,
//! gap, tolerance or within/outside state; published values stay as data in pipeline/published/targets.csv,
//! the records and results/index.json.
//! Those fields are left out at build time: the rows are read into a struct without them, site.json and measured.csv
//! are written from an allowlist, and the run records are not copied (each row links to its record in the
//! repository instead). `the_site_carries_no_published_value_gap_or_tolerance` checks the output.
//!
//! The page is `docs/site/index.html` with its generated parts filled in: the count line, one table row per measured
//! quantity (grouped by family and experiment; the inner-speech leakage audit in a section of its own), the filters
//! and the coverage list. Every value of the tables is in the HTML itself, so they read without JavaScript; the modules
//! under `docs/site/assets/` add the filters, the row drawer and the control charts. Next to the page the build writes
//! `data/site.json` (every row of the tables, its runs, the parts of each run record the drawer shows and the cells the
//! charts draw) and `data/measured.csv` (one line per row).
//!
//! Inputs: results/index.json (written by `synaptext dashboard`), the run records under results/,
//! pipeline/experiments.toml and pipeline/datasets/ (titles and dataset names), pipeline/dashboard.toml (family and
//! experiment names, the leakage audit's title, the repository address) and docs/site/. Nothing else, and no clock: the
//! same commit gives the same files. GitHub Pages serves the result (.github/workflows/pages.yml).

use super::readme::{dataset_names, short_title, Page, OWN_PRIOR};
use super::verdict::{self, Report};
use super::{device, figure, index, plan, records, targets};
use crate::config::Config;
use crate::output::{Doc, SCHEMA_VERSION};
use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// The site's sources, relative to the repository root.
pub const SITE_DIR: &str = "docs/site";
/// Files of docs/site/ that are not copied to the output: the templates (written filled in) and the notes for maintainers.
const NOT_COPIED: [&str; 5] =
    ["index.html", crate::submit::pages::BOARD_PAGE, NOT_FOUND_PAGE, "README.md", super::docs::TEMPLATE];
/// The page GitHub Pages serves for an address the site does not hold, at any depth: its links start from the
/// site's own address (`{{base}}`).
const NOT_FOUND_PAGE: &str = "404.html";
/// The board page's one generated part, in docs/site/community.html.
const BOARD_MARKER: &str = "<!-- synaptext:board -->";

/// The coverage state of an experiment that was run and has no value on the page: no row of results/index.json and
/// no measured-only panel.
const IN_RECORDS: &str = "run; its values are in its run records";

/// What `build` wrote.
#[derive(Debug)]
pub struct Built {
    pub out: PathBuf,
    /// What the page shows, counted from what it renders.
    pub counts: Counts,
    pub commit: Option<String>,
    /// Documentation pages written under docs/ (0 without docs/site/docs.html), and the commands of the CLI reference.
    pub doc_pages: usize,
    pub commands: usize,
    /// docs/*.md pages left out because they show a published value, with what was found (docs.rs).
    pub doc_pages_left_out: super::docs::LeftOut,
}

/// The counts of what the page shows: `synaptext site` prints them, and a test reads the same numbers back from the
/// rendered page.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Counts {
    /// Measured values on the page: the index rows with a value, and the quantities of the measured-only experiments.
    pub measured: usize,
    /// Index rows not yet run.
    pub not_run: usize,
    /// Experiments with at least one measured value on the page.
    pub experiments: usize,
    /// Experiments run whose values are only in their run records (coverage: "run; its values are in its run records").
    pub in_records: usize,
    /// Run records, smoke runs left out.
    pub records: usize,
}

impl Counts {
    /// "191 measured quantities from 23 experiments, 1 not yet run; 4 more experiments run, with their values in
    /// their run records only; 50 run records".
    pub fn line(&self) -> String {
        format!(
            "{} from {}, {} not yet run; {} run, with their values in their run records only; {}",
            count(self.measured, "measured quantity", "measured quantities"),
            count(self.experiments, "experiment", "experiments"),
            self.not_run,
            count(self.in_records, "more experiment", "more experiments"),
            count(self.records, "run record", "run records"),
        )
    }
}

/// `synaptext site --out DIR`.
pub fn cmd_site(paths: &Paths, cfg: &Config, out: &Path) -> Result<()> {
    let b = build(&paths.repo, cfg, out)?;
    eprintln!(
        "wrote the results site to {}: {}; {} documentation pages with {} commands in the CLI reference{}",
        b.out.display(),
        b.counts.line(),
        b.doc_pages,
        b.commands,
        b.commit.as_deref().map(|c| format!(", at commit {}", short_sha(c))).unwrap_or_default()
    );
    for (page, found) in &b.doc_pages_left_out {
        eprintln!("left out of the docs pages, as it shows a published value: {page} ({})", found.join("; "));
    }
    Ok(())
}

/// `synaptext site --out DIR --json`.
pub fn json(paths: &Paths, cfg: &Config, out: &Path) -> Result<Doc> {
    let b = build(&paths.repo, cfg, out)?;
    Ok(Doc::ok(json!({
        "command": "site",
        "ok": true,
        "out": b.out,
        "quantities": b.counts.measured,
        "not_run": b.counts.not_run,
        "experiments": b.counts.experiments,
        "experiments_in_records": b.counts.in_records,
        "records": b.counts.records,
        "doc_pages": b.doc_pages,
        "commands": b.commands,
        "doc_pages_left_out": b.doc_pages_left_out.iter().map(|(p, f)| json!({"page": p, "found": f})).collect::<Vec<_>>(),
        "commit": b.commit,
    })))
}

/// One row of results/index.json, as the site reads it: the measured side only. The published value, gap,
/// tolerance, state and source of a row are not read, so nothing below can show them.
#[derive(Debug, Clone, Deserialize)]
struct IRow {
    target_id: String,
    family: String,
    #[serde(default)]
    experiment: Option<String>,
    method: String,
    #[serde(default)]
    dataset: Option<String>,
    condition: String,
    metric: String,
    #[serde(default)]
    held_out_unit: Option<String>,
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    measured: Option<f64>,
    /// "count" for a count (a number of participants), else a value on the metric's own scale.
    gap_unit: String,
    #[serde(default)]
    seed_sd_points: Option<f64>,
    #[serde(default)]
    run_id: Option<String>,
    #[serde(default)]
    commit: Option<String>,
    kind: String,
    /// How the run's setup differs from the paper's, as notes (the index carries them too); shown as setup notes.
    #[serde(default)]
    setup_differences: Option<Value>,
    /// The runs of the quantity, newest first, as `synaptext report` counts them: a run scored again (`rescored_from`)
    /// once, by its newest record, and no row that holds another metric.
    #[serde(default)]
    runs: Vec<Run>,
}

impl IRow {
    fn is_count(&self) -> bool {
        self.gap_unit == "count"
    }
    fn record_key(&self) -> Option<String> {
        self.run_id.as_ref().map(|id| format!("{}/{}/{id}", self.family, self.method))
    }
    fn experiment_id(&self) -> &str {
        self.experiment.as_deref().unwrap_or("—")
    }
    /// The spread across seeds on the value's own scale (the index gives points for a non-count value).
    fn seed_sd(&self) -> Option<f64> {
        self.seed_sd_points.map(|p| if self.is_count() { p } else { p / 100.0 })
    }
}

/// One run of a measured quantity, from the row's `runs` in the index. Its gap is not read.
#[derive(Debug, Clone, Deserialize)]
struct Run {
    run_id: String,
    #[serde(default)]
    commit: Option<String>,
    /// When the run started; for a run scored again, the run's own start, not the scoring's.
    #[serde(default)]
    date: Option<String>,
    #[serde(default)]
    measured: Option<f64>,
}

/// One experiment's measured quantities.
struct Group<'a> {
    id: String,
    family: String,
    rows: Vec<&'a IRow>,
}

/// Builds the site into `out` (created if needed; files the build writes are replaced, others are left alone).
pub fn build(repo: &Path, cfg: &Config, out: &Path) -> Result<Built> {
    let site_dir = repo.join(SITE_DIR);
    let template_path = site_dir.join("index.html");
    let template =
        std::fs::read_to_string(&template_path).with_context(|| format!("reading {}", template_path.display()))?;
    let ipath = index::json_path(repo);
    let text = std::fs::read_to_string(&ipath)
        .with_context(|| format!("reading {} (written by `synaptext dashboard`)", ipath.display()))?;
    let doc: Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", ipath.display()))?;
    let version = doc.get("schema_version").and_then(Value::as_u64);
    if version != Some(u64::from(SCHEMA_VERSION)) {
        bail!("{} has schema_version {version:?}; this build reads version {SCHEMA_VERSION}", ipath.display());
    }
    let rows: Vec<IRow> = serde_json::from_value(doc.get("rows").cloned().unwrap_or(Value::Null))
        .with_context(|| format!("reading the rows of {}", ipath.display()))?;
    let page = Page::load(repo)?;
    let repository = page.site.as_ref().map(|s| s.repository.trim_end_matches('/').to_string());

    // Every run record, by family/method/run_id.
    let mut recs: BTreeMap<String, (PathBuf, Value)> = BTreeMap::new();
    for (family, method, path) in all_records(repo)? {
        let v = records::parse_value(&std::fs::read_to_string(&path)?)
            .with_context(|| format!("parsing {}", path.display()))?;
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
        let run_id = v.get("run_id").and_then(Value::as_str).unwrap_or(&stem).to_string();
        recs.insert(format!("{family}/{method}/{run_id}"), (path, v));
    }
    // The data join: a row that names a run has its record.
    for r in &rows {
        if let Some(k) = r.record_key() {
            if !recs.contains_key(&k) {
                bail!(
                    "{}: row {} names run {}, but results/{}/{}/ has no record of it",
                    ipath.display(),
                    r.target_id,
                    r.run_id.as_deref().unwrap_or_default(),
                    r.family,
                    r.method
                );
            }
        }
    }

    // Experiments measured only (no published value): no row of results/index.json carries their values, so they come
    // from the README figure's panels, read from their run records as `synaptext dashboard` reads them.
    let (fig, rep) = if repo.join(figure::SPEC).exists() {
        let tpath = targets::path(repo);
        let rep = if tpath.exists() {
            verdict::build(repo, &cfg.experiments, &targets::load(&tpath)?)?
        } else {
            Report::default()
        };
        let phases = plan::load(&plan::path(repo))?;
        (figure::Figure::load(repo, &phases, &cfg.experiments, &cfg.datasets, &rep)?, rep)
    } else {
        (None, Report::default())
    };
    let only = figure::measured_only(fig.as_ref(), &rep);
    let only_ids: BTreeSet<&str> = only.iter().map(|p| p.experiment.as_str()).collect();

    let commit = git(repo, &["rev-parse", "HEAD"]);
    let date = git(repo, &["show", "-s", "--format=%cs", "HEAD"]);
    let (audit, main_rows): (Vec<&IRow>, Vec<&IRow>) = rows.iter().partition(|r| r.kind == OWN_PRIOR);
    let ctx = Ctx { cfg, page: &page, recs: &recs, fig: fig.as_ref() };

    let mut fill: BTreeMap<&str, String> = BTreeMap::new();
    fill.insert("meta", meta_line(&main_rows, &only, &audit, &ctx, commit.as_deref(), date.as_deref()));
    fill.insert("filters", filters(&rows, &only, &ctx));
    fill.insert("measured", families_html(&main_rows, &only, &ctx));
    fill.insert("audit", audit_html(&audit, &ctx));
    // community submissions (results/submissions/, docs/submit.md): apart from the measured values, on a page of their own
    // (docs/site/community.html); the main page links it
    let community = crate::submit::load_all(repo);
    fill.insert("community", crate::submit::pages::link_html(&community));
    fill.insert("coverage", coverage_html(cfg, &page, &rows, &only_ids));
    let mut html = template;
    // the README's quick start, the block tests/quick_start.sh runs, so the page and the README never differ
    if html.contains(QUICKSTART_MARKER) {
        html = html.replacen(QUICKSTART_MARKER, &quickstart_html(repo)?, 1);
    }
    for (k, v) in &fill {
        let marker = format!("<!-- synaptext:{k} -->");
        if html.matches(&marker).count() != 1 {
            bail!("{} needs exactly one `{marker}`", template_path.display());
        }
        html = html.replace(&marker, v);
    }
    let repo_url = repository.clone().unwrap_or_else(|| ".".into());
    let finish = |page: String, path: &Path| -> Result<String> {
        let page = page
            .replace("{{repository}}", &esc(&repo_url))
            .replace("{{commit}}", &esc(commit.as_deref().unwrap_or("main")))
            .replace("{{commit7}}", &esc(commit.as_deref().map(short_sha).unwrap_or("main")));
        if let Some(m) = page.find("<!-- synaptext:").or_else(|| page.find("{{")) {
            bail!("{}: a placeholder is left after the build: {}", path.display(), &page[m..(m + 40).min(page.len())]);
        }
        Ok(page)
    };
    let html = finish(html, &template_path)?;
    // The community board, from docs/site/community.html: every submission, in load_all's order, never ranked.
    let board_path = site_dir.join(crate::submit::pages::BOARD_PAGE);
    let board = std::fs::read_to_string(&board_path).with_context(|| format!("reading {}", board_path.display()))?;
    if board.matches(BOARD_MARKER).count() != 1 {
        bail!("{} needs exactly one `{BOARD_MARKER}`", board_path.display());
    }
    let board = board.replacen(
        BOARD_MARKER,
        &crate::submit::pages::board_html(
            &community,
            "{{repository}}/tree/{{commit}}",
            commit.as_deref().unwrap_or("main"),
        ),
        1,
    );
    let board = finish(board, &board_path)?;
    let not_found_path = site_dir.join(NOT_FOUND_PAGE);
    let not_found = if not_found_path.is_file() {
        let page = std::fs::read_to_string(&not_found_path)
            .with_context(|| format!("reading {}", not_found_path.display()))?;
        let base = pages_url(&repo_url).unwrap_or_default();
        Some(finish(page.replace("{{base}}", &esc(&base)), &not_found_path)?)
    } else {
        None
    };

    // Write: the page, the static files, the data.
    std::fs::create_dir_all(out).with_context(|| format!("creating {}", out.display()))?;
    copy_tree(&site_dir, out, true)?;
    // GitHub Pages serves the files as they are, without Jekyll
    std::fs::write(out.join(".nojekyll"), "")?;
    std::fs::write(out.join("index.html"), &html)?;
    std::fs::write(out.join(crate::submit::pages::BOARD_PAGE), &board)?;
    if let Some(page) = &not_found {
        std::fs::write(out.join(NOT_FOUND_PAGE), page)?;
    }
    let data = out.join("data");
    std::fs::create_dir_all(&data)?;
    let locks = pinned_families(repo);
    let site_json = site_json(&rows, &only, &ctx, &locks, commit.as_deref(), repository.as_deref());
    std::fs::write(data.join("site.json"), serde_json::to_string(&site_json)? + "\n")?;
    std::fs::write(data.join("measured.csv"), measured_csv(&rows, &only, &ctx)?)?;
    // the documentation pages (docs/site/docs.html, docs.rs), then every local link of every page
    let docs = super::docs::build(
        repo,
        out,
        repository.as_deref().unwrap_or("."),
        commit.as_deref().unwrap_or("main"),
        &crate::cli_command(),
    )?;
    let broken = super::docs::check_links(out);
    if !broken.is_empty() {
        bail!("{} local link(s) of the site do not resolve:\n  {}", broken.len(), broken.join("\n  "));
    }

    let with_values: BTreeSet<&str> =
        rows.iter().filter(|r| r.measured.is_some()).map(IRow::experiment_id).chain(only_ids.iter().copied()).collect();
    let counts = Counts {
        measured: rows.iter().filter(|r| r.measured.is_some()).count()
            + only.iter().map(|p| p.rows.len()).sum::<usize>(),
        not_run: rows.iter().filter(|r| r.measured.is_none()).count(),
        experiments: with_values.len(),
        in_records: cfg.experiments.iter().filter(|e| coverage_state(e, &rows, &only_ids) == IN_RECORDS).count(),
        records: recs.len(),
    };
    Ok(Built {
        out: out.to_path_buf(),
        counts,
        commit,
        doc_pages: docs.as_ref().map_or(0, |d| d.pages),
        commands: docs.as_ref().map_or(0, |d| d.commands),
        doc_pages_left_out: docs.map(|d| d.left_out).unwrap_or_default(),
    })
}

struct Ctx<'a> {
    cfg: &'a Config,
    page: &'a Page,
    recs: &'a BTreeMap<String, (PathBuf, Value)>,
    /// The README figure, whose panels hold the controls run on each experiment's split.
    fig: Option<&'a figure::Figure>,
}

impl Ctx<'_> {
    /// The experiment's panel in the README figure; None when it has none, or none that has run.
    fn panel(&self, id: &str) -> Option<&figure::Panel> {
        self.fig?.families.iter().flat_map(|f| &f.panels).find(|p| p.experiment == id && !p.rows.is_empty())
    }
    fn family_name(&self, id: &str) -> String {
        self.page.families.iter().find(|f| f.id == id).map(|f| f.name.clone()).unwrap_or_else(|| id.to_string())
    }
    fn family_rank(&self, id: &str) -> usize {
        self.page.families.iter().position(|f| f.id == id).unwrap_or(usize::MAX)
    }
    /// The experiment's display name (`name` in pipeline/experiments.toml), the id only while it has none.
    fn name(&self, id: &str) -> String {
        self.cfg.experiments.iter().find(|e| e.id == id).and_then(|e| e.name.clone()).unwrap_or_else(|| id.to_string())
    }
    /// "EEG-To-Text, trained on ZuCo 1.0 (Wang & Ji 2022)", or the short form of the experiment's title.
    fn method_label(&self, id: &str) -> String {
        if let Some(m) = self.page.experiments.get(id).and_then(|e| e.method.clone()) {
            return m;
        }
        self.cfg.experiments.iter().find(|e| e.id == id).map(|e| short_title(&e.title)).unwrap_or_default()
    }
    /// "ZuCo 1.0 + ZuCo 2.0": the names of the experiment's datasets, else the rows' dataset ids.
    fn data_label(&self, id: &str, rows: &[&IRow]) -> String {
        let mut names: Vec<String> = self
            .cfg
            .experiments
            .iter()
            .find(|e| e.id == id)
            .map(|e| dataset_names(&e.datasets, &self.cfg.datasets))
            .unwrap_or_default();
        if names.is_empty() {
            let mut seen = BTreeSet::new();
            names = rows.iter().filter_map(|r| r.dataset.clone()).filter(|d| seen.insert(d.clone())).collect();
        }
        names.join(" + ")
    }
    /// What the page calls the row's condition: its label in `conditions` of pipeline/dashboard.toml (a row that is a
    /// difference, not a score, is named one there), else the index's text.
    fn condition<'b>(&'b self, r: &'b IRow) -> &'b str {
        let labels = self.page.experiments.get(r.experiment_id()).map(|e| &e.conditions);
        labels.and_then(|c| c.get(&r.condition)).map_or(r.condition.as_str(), String::as_str)
    }
    /// The family and the first dataset of an experiment, as pipeline/experiments.toml has them.
    fn family_and_dataset(&self, id: &str) -> (&str, &str) {
        let exp = self.cfg.experiments.iter().find(|e| e.id == id);
        (exp.map_or("—", |e| e.family.as_str()), exp.and_then(|e| e.datasets.first()).map_or("", String::as_str))
    }
    fn runs_of<'b>(&self, r: &'b IRow) -> &'b [Run] {
        &r.runs
    }
    fn seeds_of(&self, r: &IRow) -> Option<usize> {
        let (_, v) = self.recs.get(&r.record_key()?)?;
        v.get("seeds")
            .and_then(Value::as_array)
            .map(Vec::len)
            .or_else(|| v.get("n_seeds").and_then(Value::as_u64).map(|n| n as usize))
    }
    /// The distinct runs of `rows`: every run any of them has a record of.
    fn run_count(&self, rows: &[&IRow]) -> usize {
        self.run_keys(rows).len()
    }

    /// The runs of `rows`, as `family/method/run_id`.
    fn run_keys(&self, rows: &[&IRow]) -> BTreeSet<String> {
        rows.iter()
            .flat_map(|r| self.runs_of(r).iter().map(move |x| format!("{}/{}/{}", r.family, r.method, x.run_id)))
            .chain(rows.iter().filter_map(|r| r.record_key()))
            .collect()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Generated parts of the page.

/// "Results at commit abc1234 (2026-12-10) · 13 experiments, 87 quantities: 86 measured, 1 not yet run; 14 runs ·
/// Inner-speech leakage audit (ours): 8 experiments, 98 quantities: 98 measured, 0 not yet run; 9 runs". Counts of what was run only, as
/// docs/protocol.md §1 words them; the numbers count measured quantities (rows, and in the main section the
/// quantities and runs of the measured-only experiments).
fn meta_line(
    main_rows: &[&IRow],
    only: &[&figure::Panel],
    audit: &[&IRow],
    ctx: &Ctx,
    commit: Option<&str>,
    date: Option<&str>,
) -> String {
    let mut parts = Vec::new();
    match (commit, date) {
        (Some(c), Some(d)) => parts.push(format!("Results at commit <code>{}</code> ({})", esc(short_sha(c)), esc(d))),
        (Some(c), None) => parts.push(format!("Results at commit <code>{}</code>", esc(short_sha(c)))),
        _ => {}
    }
    let counts = |rows: &[&IRow], only: &[&figure::Panel]| {
        let m = rows.iter().filter(|r| r.measured.is_some()).count();
        let idle = rows.len() - m;
        let m = m + only.iter().map(|p| p.rows.len()).sum::<usize>();
        let exps: BTreeSet<&str> = rows
            .iter()
            .filter(|r| r.measured.is_some())
            .map(|r| r.experiment_id())
            .chain(only.iter().map(|p| p.experiment.as_str()))
            .collect();
        let panel_runs = only.iter().flat_map(|p| p.rows.iter().map(|r| format!("{}/{}", r.record, r.run_id)));
        let runs: BTreeSet<String> = ctx.run_keys(rows).into_iter().chain(panel_runs).collect();
        format!(
            "{}, {}: {m} measured, {idle} not yet run; {}",
            count(exps.len(), "experiment", "experiments"),
            count(m + idle, "quantity", "quantities"),
            count(runs.len(), "run", "runs"),
        )
    };
    if !main_rows.is_empty() || !only.is_empty() {
        parts.push(counts(main_rows, only));
    }
    if !audit.is_empty() {
        parts.push(format!("{}: {}", esc(&ctx.page.own_prior.title), counts(audit, &[])));
    }
    if parts.is_empty() {
        return "Nothing has been measured yet.".into();
    }
    parts.join(" · ")
}

/// The family, dataset and metric filters, the text search and "Expand all". Every value a row of the page's tables
/// has can be chosen, those of the measured-only experiments (`only`) too.
fn filters(rows: &[IRow], only: &[&figure::Panel], ctx: &Ctx) -> String {
    let of_only: Vec<(&str, &str)> = only.iter().map(|p| ctx.family_and_dataset(&p.experiment)).collect();
    let fams: BTreeSet<&str> = rows.iter().map(|r| r.family.as_str()).chain(of_only.iter().map(|x| x.0)).collect();
    let mut fams: Vec<&str> = fams.into_iter().collect();
    fams.sort_by_key(|f| (ctx.family_rank(f), f.to_string()));
    let datasets: BTreeSet<&str> = rows
        .iter()
        .filter_map(|r| r.dataset.as_deref())
        .chain(of_only.iter().map(|x| x.1).filter(|d| !d.is_empty()))
        .collect();
    let metrics: BTreeSet<&str> = rows
        .iter()
        .map(|r| r.metric.as_str())
        .chain(only.iter().flat_map(|p| p.rows.iter().map(|r| r.metric.as_str())))
        .collect();
    let mut s = String::from("<div class=\"filters\" role=\"search\">");
    let select = |s: &mut String, key: &str, label: &str, all: &str, opts: Vec<(String, String)>| {
        let _ = write!(s, "<label>{label} <select data-filter=\"{key}\"><option value=\"\">{all}</option>");
        for (v, t) in opts {
            let _ = write!(s, "<option value=\"{}\">{}</option>", esc(&v), esc(&t));
        }
        s.push_str("</select></label>");
    };
    select(
        &mut s,
        "family",
        "Family",
        "All families",
        fams.iter().map(|f| (f.to_string(), ctx.family_name(f))).collect(),
    );
    select(
        &mut s,
        "dataset",
        "Dataset",
        "All datasets",
        datasets.iter().map(|d| (d.to_string(), d.to_string())).collect(),
    );
    select(&mut s, "metric", "Metric", "All metrics", metrics.iter().map(|m| (m.to_string(), m.to_string())).collect());
    s.push_str(
        "<label>Search <input type=\"search\" data-filter=\"q\" placeholder=\"experiment, method, condition\"></label>\
         <button type=\"button\" data-expand>Expand all</button><span class=\"shown\" aria-live=\"polite\"></span></div>",
    );
    s
}

/// Section 1: one subsection per family, one collapsed group per experiment, one row per measured quantity.
fn families_html(rows: &[&IRow], only: &[&figure::Panel], ctx: &Ctx) -> String {
    let groups = group(rows);
    let family_of = |id: &str| ctx.cfg.experiments.iter().find(|e| e.id == id).map_or("—", |e| e.family.as_str());
    let mut fams: Vec<&str> = groups
        .iter()
        .map(|g| g.family.as_str())
        .chain(only.iter().map(|p| family_of(&p.experiment)))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    fams.sort_by_key(|f| (ctx.family_rank(f), f.to_string()));
    let mut s = String::new();
    for fam in fams {
        let data = ctx.page.families.iter().find(|f| f.id == fam).and_then(|f| f.data.clone());
        let _ = write!(
            s,
            "<section class=\"family\" id=\"family-{}\" data-family=\"{}\"><h3>{}",
            esc(fam),
            esc(fam),
            esc(&ctx.family_name(fam))
        );
        if let Some(d) = data {
            let _ = write!(s, " <span class=\"data\">· {}</span>", esc(&d));
        }
        s.push_str("</h3>");
        for g in groups.iter().filter(|g| g.family == fam) {
            group_html(&mut s, g, ctx);
        }
        for p in only.iter().filter(|p| family_of(&p.experiment) == fam) {
            measured_only_html(&mut s, p, fam, ctx);
        }
        s.push_str("</section>");
    }
    s
}

/// Section 2: the inner-speech leakage audit, our own experiments, under the title of `[own_prior]`.
fn audit_html(rows: &[&IRow], ctx: &Ctx) -> String {
    let mut s = format!("<h2>{}</h2>", esc(&ctx.page.own_prior.title));
    if rows.is_empty() {
        s.push_str("<p class=\"sub\">Nothing of the audit has been measured yet.</p>");
        return s;
    }
    s.push_str(
        "<p class=\"sub\">Experiments of our own on the same kind of data: the unit held out, permutation nulls, \
         overlapping windows, condition transfer, peripheral channels and frequency bands. The table has the same \
         structure as the one above.</p>",
    );
    s.push_str("<section class=\"family\" data-family=\"own_prior\">");
    for g in group(rows) {
        group_html(&mut s, &g, ctx);
    }
    s.push_str("</section>");
    s
}

/// `rows` by experiment, experiments in id order (E2.6 before E2.10), rows in index order.
fn group<'a>(rows: &[&'a IRow]) -> Vec<Group<'a>> {
    let mut out: Vec<Group<'a>> = Vec::new();
    for r in rows {
        match out.iter_mut().find(|g| g.id == r.experiment_id() && g.family == r.family) {
            Some(g) => g.rows.push(r),
            None => out.push(Group { id: r.experiment_id().to_string(), family: r.family.clone(), rows: vec![r] }),
        }
    }
    out.sort_by_key(|g| exp_key(&g.id));
    out
}

/// "E4.10" -> (4, 10, "E4.10"): numeric order, then the text.
fn exp_key(id: &str) -> (u32, u32, String) {
    let nums: Vec<u32> = id
        .trim_start_matches(|c: char| !c.is_ascii_digit())
        .split('.')
        .map(|p| p.parse().unwrap_or(u32::MAX))
        .collect();
    (nums.first().copied().unwrap_or(u32::MAX), nums.get(1).copied().unwrap_or(0), id.to_string())
}

/// The value axis of a group's strips: 0 to 1 (or to the largest value past 1); when a value of the group is below
/// zero (a difference), symmetric around zero.
fn scale(rows: &[&IRow]) -> (f64, f64) {
    let vals: Vec<(f64, f64)> = rows
        .iter()
        .filter(|r| !r.is_count())
        .filter_map(|r| r.measured.map(|m| (m, r.seed_sd().unwrap_or(0.0))))
        .collect();
    let neg = vals.iter().any(|(m, _)| *m < 0.0);
    let reach = vals.iter().map(|(m, sd)| m.abs() + sd).fold(0.0, f64::max);
    if neg {
        let a = [0.05, 0.1, 0.2, 0.5, 1.0].into_iter().find(|a| *a >= reach).unwrap_or_else(|| reach.ceil());
        (-a, a)
    } else {
        (0.0, if reach > 1.0 { reach.ceil() } else { 1.0 })
    }
}

/// One measured value on its group's axis: the axis, zero, ±1 SD across seeds and the value.
fn strip(m: Option<f64>, sd: Option<f64>, (lo, hi): (f64, f64)) -> String {
    const W: f64 = 120.0;
    const PAD: f64 = 4.0;
    let Some(m) = m else { return String::new() };
    let x = |v: f64| PAD + (v.clamp(lo, hi) - lo) / (hi - lo) * (W - 2.0 * PAD);
    let mut s = format!(
        "<svg class=\"strip\" width=\"{W}\" height=\"16\" viewBox=\"0 0 {W} 16\" role=\"img\" aria-label=\"{} on a scale from {} to {}\">\
         <line class=\"axis\" x1=\"{PAD}\" x2=\"{}\" y1=\"8\" y2=\"8\"/>",
        esc(&fmt_num(m)),
        trim(lo).replace('-', "−"),
        trim(hi),
        W - PAD
    );
    for t in [lo, 0.0, hi] {
        if t >= lo && t <= hi {
            let (y1, y2) = if t == 0.0 && lo < 0.0 { (1, 15) } else { (4, 12) };
            let _ = write!(s, "<line class=\"tick\" x1=\"{0:.1}\" x2=\"{0:.1}\" y1=\"{y1}\" y2=\"{y2}\"/>", x(t));
        }
    }
    if let Some(sd) = sd.filter(|sd| *sd > 0.0) {
        let _ = write!(s, "<line class=\"sd\" x1=\"{:.1}\" x2=\"{:.1}\" y1=\"8\" y2=\"8\"/>", x(m - sd), x(m + sd));
    }
    let _ = write!(s, "<circle class=\"dot\" cx=\"{:.1}\" cy=\"8\" r=\"3.5\"/></svg>", x(m));
    s
}

/// One experiment: a summary line (measured quantities, not yet run, runs) that opens to its table.
fn group_html(s: &mut String, g: &Group, ctx: &Ctx) {
    let measured = g.rows.iter().filter(|r| r.measured.is_some()).count();
    let data = ctx.data_label(&g.id, &g.rows);
    let units: Vec<&str> = {
        let mut seen = BTreeSet::new();
        g.rows.iter().filter_map(|r| r.held_out_unit.as_deref()).filter(|u| !u.is_empty() && seen.insert(*u)).collect()
    };
    let seeds: BTreeSet<usize> = g.rows.iter().filter_map(|r| ctx.seeds_of(r)).filter(|k| *k > 1).collect();
    let _ = write!(
        s,
        "<details class=\"exp\" id=\"exp-{id}\" data-exp=\"{id}\"><summary><span class=\"id\">{id}</span>\
         <span class=\"what\"><b>{name}</b><small>{what}{units}</small></span>\
         <span class=\"n\" title=\"Measured quantities\">{measured}<small>measured</small></span>\
         <span class=\"n\" title=\"Not yet run\">{idle}<small>not yet run</small></span>\
         <span class=\"n\" title=\"Runs with a record\">{runs}<small>{runs_word}</small></span>\
         <span class=\"n\" title=\"Seeds per run\">{seeds}<small>seeds</small></span></summary>",
        id = esc(&g.id),
        name = esc(&ctx.name(&g.id)),
        what =
            esc(&[ctx.method_label(&g.id), data].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join(" · ")),
        units = if units.is_empty() { String::new() } else { format!(" · held-out unit: {}", esc(&units.join(", "))) },
        idle = g.rows.len() - measured,
        runs = ctx.run_count(&g.rows),
        runs_word = if ctx.run_count(&g.rows) == 1 { "run" } else { "runs" },
        seeds = if seeds.is_empty() {
            "—".to_string()
        } else {
            seeds.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
        },
    );
    let sc = scale(&g.rows);
    let _ = write!(
        s,
        "<div class=\"tablewrap\"><table class=\"rows\"><thead><tr><th>Condition</th><th>Metric</th>\
         <th>Held-out unit · n</th><th class=\"r\">Measured ± SD</th><th class=\"mk\">On a scale from {} to {}</th>\
         <th class=\"r\">Runs</th></tr></thead><tbody>",
        trim(sc.0).replace('-', "−"),
        trim(sc.1)
    );
    for r in &g.rows {
        row_html(s, r, ctx, sc);
    }
    s.push_str("</tbody></table></div>");
    if let Some(p) = ctx.panel(&g.id) {
        controls_html(s, &p.rows, true);
    }
    s.push_str("</details>");
}

/// Under an experiment's table: the controls we ran on the same split, one line per quantity of the README figure
/// (`list`; an experiment measured only has them in its table), and what they leave open (`caveat` in
/// pipeline/figure.toml). A list, not a table: the page's filters count the rows of the tables in an experiment.
fn controls_html(s: &mut String, rows: &[figure::Row], list: bool) {
    let mut items = String::new();
    for r in rows.iter().filter(|_| list) {
        let controls: Vec<String> = [figure::controls_text(r), r.above_null_text().unwrap_or_default()]
            .into_iter()
            .filter(|t| !t.is_empty())
            .collect();
        if !controls.is_empty() {
            // A line whose values are a re-score's, not the run record's, links the file that holds them.
            let source = r.source.as_ref().map_or_else(String::new, |f| {
                format!(" (<a href=\"{{{{repository}}}}/blob/{{{{commit}}}}/{}\">re-score</a>)", esc(&f.file))
            });
            let _ = write!(
                items,
                "<li>{} (<code>{}</code>): {}; {}{source}</li>",
                esc(&r.label),
                esc(&r.metric),
                esc(&figure::measured_text(r)),
                esc(&controls.join("; "))
            );
        }
    }
    let mut seen = BTreeSet::new();
    let caveats: Vec<&str> = rows.iter().filter_map(|r| r.caveat.as_deref()).filter(|c| seen.insert(*c)).collect();
    if items.is_empty() && caveats.is_empty() {
        return;
    }
    s.push_str("<div class=\"controls\">");
    if !items.is_empty() {
        let _ = write!(s, "<p><b>Our controls on the same split</b></p><ul>{items}</ul>");
    }
    for c in caveats {
        let _ = write!(s, "<p>What these controls leave open: {}</p>", esc(c));
    }
    s.push_str("</div>");
}

/// An experiment measured only (no published value): its quantities as the README figure draws them from its run
/// record (`pipeline/figure.toml`), each with the controls we ran on the same split under its condition. Each links to
/// its record in the repository, and opens its drawer like any row ([`only_json`]).
fn measured_only_html(s: &mut String, p: &figure::Panel, family: &str, ctx: &Ctx) {
    let id = p.experiment.as_str();
    let (_, dataset) = ctx.family_and_dataset(id);
    let runs: BTreeSet<(&str, &str)> = p.rows.iter().map(|r| (r.record.as_str(), r.run_id.as_str())).collect();
    let what =
        [ctx.method_label(id), ctx.data_label(id, &[])].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>();
    let _ = write!(
        s,
        "<details class=\"exp\" id=\"exp-{id}\" data-exp=\"{id}\"><summary><span class=\"id\">{id}</span>\
         <span class=\"what\"><b>{name}</b><small>{what} · task: {tasks} · held-out unit: {units} · measured only</small></span>\
         <span class=\"n\" title=\"Measured quantities\">{measured}<small>measured</small></span>\
         <span class=\"n\" title=\"Not yet run\">0<small>not yet run</small></span>\
         <span class=\"n\" title=\"Runs with a record\">{runs}<small>{runs_word}</small></span>\
         <span class=\"n\" title=\"Seeds per run\">{seeds}<small>seeds</small></span></summary>",
        id = esc(id),
        name = esc(&ctx.name(id)),
        what = esc(&what.join(" · ")),
        tasks = esc(&p.tasks()),
        units = esc(&p.held_out()),
        measured = p.rows.len(),
        runs = runs.len(),
        runs_word = if runs.len() == 1 { "run" } else { "runs" },
        seeds = p.seeds.filter(|k| *k > 1).map_or_else(|| "—".to_string(), |k| k.to_string()),
    );
    let sc = (0.0, 1.0);
    s.push_str(
        "<div class=\"tablewrap\"><table class=\"rows\"><thead><tr><th>Task</th><th>Condition · our controls</th>\
         <th>Metric</th><th>Held-out unit</th><th class=\"r\">Measured ± SD</th><th class=\"mk\">On a scale from 0 to 1</th>\
         <th class=\"r\">Run</th></tr></thead><tbody>",
    );
    for (i, r) in p.rows.iter().enumerate() {
        let search = format!("{id} {} {} {} {}", ctx.name(id), r.label, r.metric, ctx.method_label(id)).to_lowercase();
        let _ = write!(
            s,
            "<tr data-id=\"{row}\" data-family=\"{f}\" data-dataset=\"{d}\" data-metric=\"{m}\" data-search=\"{q}\" \
             tabindex=\"0\"><td>{task}</td><td>{label}<br><small>{controls}</small></td><td><code>{m}</code></td><td>{held}</td>",
            task = esc(r.task_text()),
            row = esc(&only_id(p, i)),
            f = esc(family),
            d = esc(dataset),
            m = esc(&r.metric),
            q = esc(&search),
            label = esc(&r.label),
            controls = esc(&figure::controls_text(r)),
            held = esc(&r.held_out),
        );
        let _ = write!(s, "<td class=\"r\">{}", esc(&fmt_num(r.measured)));
        if let Some(sd) = r.spread {
            let _ = write!(s, " <small>± {}</small>", esc(&fmt_fixed(sd, 4)));
        }
        let (href, what) = only_source(r);
        let _ = write!(
            s,
            "</td><td class=\"mk\">{}</td><td class=\"r\"><a href=\"{{{{repository}}}}/blob/{{{{commit}}}}/{}\">{what}</a></td></tr>",
            strip(Some(r.measured), r.spread, sc),
            esc(&href),
        );
    }
    s.push_str("</tbody></table></div>");
    controls_html(s, &p.rows, false);
    s.push_str("</details>");
}

/// The id of a measured-only quantity's row: its experiment and its place in the panel, as it has no target id.
fn only_id(p: &figure::Panel, i: usize) -> String {
    format!("{}:{i}", p.experiment)
}

/// The file a measured-only quantity is read from, and what it is: its run record, or for a re-scored row the re-score
/// file, not the record it re-scored.
fn only_source(r: &figure::Row) -> (String, &'static str) {
    match &r.source {
        Some(f) => (f.file.clone(), "re-score"),
        None => (format!("results/{}/{}.json", r.record, r.run_id), "record"),
    }
}

/// The seeds a measured-only quantity is a mean over: the panel's, when the quantity has a spread across them.
fn only_seeds(p: &figure::Panel, r: &figure::Row) -> Option<usize> {
    r.spread.and(p.seeds)
}

fn row_html(s: &mut String, r: &IRow, ctx: &Ctx, sc: (f64, f64)) {
    let search = format!(
        "{} {} {} {} {} {} {}",
        r.experiment_id(),
        ctx.name(r.experiment_id()),
        r.method,
        ctx.condition(r),
        r.metric,
        r.target_id,
        ctx.method_label(r.experiment_id())
    )
    .to_lowercase();
    let _ = write!(
        s,
        "<tr data-id=\"{t}\" data-family=\"{f}\" data-dataset=\"{d}\" data-metric=\"{m}\" data-search=\"{q}\" tabindex=\"0\">",
        t = esc(&r.target_id),
        f = esc(&r.family),
        d = esc(r.dataset.as_deref().unwrap_or_default()),
        m = esc(&r.metric),
        q = esc(&search),
    );
    let _ = write!(s, "<td>{}</td><td><code>{}</code></td>", esc(ctx.condition(r)), esc(&r.metric));
    let held = [r.held_out_unit.as_deref(), r.n.as_deref()]
        .into_iter()
        .flatten()
        .filter(|x| !x.is_empty())
        .collect::<Vec<_>>();
    let _ = write!(s, "<td>{}</td>", esc(&held.join(" · ")));
    match r.measured {
        Some(m) => {
            let sd = r.seed_sd();
            let title = match (sd, ctx.seeds_of(r)) {
                (Some(_), Some(k)) => format!(" title=\"mean ± SD over {k} seeds\""),
                (Some(_), None) => " title=\"mean ± SD over seeds\"".into(),
                _ => String::new(),
            };
            let _ = write!(s, "<td class=\"r\"{title}>{}", esc(&fmt_num(m)));
            if let Some(sd) = sd {
                let _ = write!(s, " <small>± {}</small>", esc(&fmt_fixed(sd, 4)));
            }
            s.push_str("</td>");
            let strip = if r.is_count() { String::new() } else { strip(Some(m), sd, sc) };
            let _ = write!(s, "<td class=\"mk\">{strip}</td>");
        }
        None => s.push_str("<td class=\"r idle\">not yet run</td><td class=\"mk\"></td>"),
    }
    let n_runs = ctx.runs_of(r).len();
    let _ = write!(
        s,
        "<td class=\"r\"><button type=\"button\" class=\"runs\" data-open=\"{}\" aria-label=\"Runs and setup of {}\">{n_runs}</button></td></tr>",
        esc(&r.target_id),
        esc(&r.target_id)
    );
}

/// What the coverage table says of `e`: from its rows, "run" when every one is measured, "partly run (k of n)", "not
/// yet run"; "run" for a measured-only experiment shown on the page; else from its plan status.
fn coverage_state(e: &crate::config::Experiment, rows: &[IRow], only: &BTreeSet<&str>) -> String {
    let mine: Vec<&IRow> = rows.iter().filter(|r| r.experiment.as_deref() == Some(e.id.as_str())).collect();
    let measured = mine.iter().filter(|r| r.measured.is_some()).count();
    match (mine.len(), measured) {
        (0, _) if only.contains(e.id.as_str()) => "run".to_string(),
        (0, _) => match e.status.as_str() {
            "done" => IN_RECORDS.to_string(),
            "ready" => "ready to run".to_string(),
            "planned" => "not yet run".to_string(),
            other => other.to_string(),
        },
        (n, m) if m == n => "run".to_string(),
        (_, 0) => "not yet run".to_string(),
        (n, m) => format!("partly run ({m} of {n} quantities measured)"),
    }
}

/// Section 4: every experiment in pipeline/experiments.toml, with its state ([`coverage_state`]).
fn coverage_html(cfg: &Config, page: &Page, rows: &[IRow], only: &BTreeSet<&str>) -> String {
    let mut exps: Vec<_> = cfg.experiments.iter().collect();
    exps.sort_by_key(|e| exp_key(&e.id));
    let mut s = String::from(
        "<table class=\"coverage\"><thead><tr><th>Experiment</th><th>What it runs</th><th>State</th></tr></thead><tbody>",
    );
    for e in exps {
        let what = page.experiments.get(&e.id).and_then(|x| x.method.clone()).unwrap_or_else(|| short_title(&e.title));
        let state = coverage_state(e, rows, only);
        let _ = write!(
            s,
            "<tr><td>{} <small class=\"id\">{}</small></td><td>{}</td><td>{}</td></tr>",
            esc(e.name.as_deref().unwrap_or(&e.id)),
            esc(&e.id),
            esc(&what),
            esc(&state)
        );
    }
    s.push_str("</tbody></table>");
    s
}

// ---------------------------------------------------------------------------------------------------------------
// data/site.json: what the drawer and the charts read.

fn site_json(
    rows: &[IRow],
    only: &[&figure::Panel],
    ctx: &Ctx,
    locks: &BTreeMap<String, String>,
    commit: Option<&str>,
    repository: Option<&str>,
) -> Value {
    let mut out_rows = Vec::new();
    for r in rows {
        let runs: Vec<Value> = ctx
            .runs_of(r)
            .iter()
            .map(|x| {
                let record = format!("{}/{}/{}", r.family, r.method, x.run_id);
                json!({"run_id": x.run_id, "date": x.date, "commit": x.commit, "measured": x.measured, "record": record})
            })
            .collect();
        // An allowlist: nothing of the comparison with a published value is passed on.
        out_rows.push(json!({
            "id": r.target_id,
            "family": r.family,
            "family_name": ctx.family_name(&r.family),
            "section": if r.kind == OWN_PRIOR { "audit" } else { "main" },
            "experiment": r.experiment,
            "name": r.experiment.as_deref().map(|e| ctx.name(e)),
            "method_label": ctx.method_label(r.experiment_id()),
            "method": r.method,
            "dataset": r.dataset,
            "condition": r.condition,
            "condition_text": ctx.condition(r),
            "metric": r.metric,
            "held_out_unit": r.held_out_unit,
            "n": r.n,
            "count": r.is_count(),
            "measured": r.measured,
            "seed_sd": r.seed_sd(),
            "seeds": ctx.seeds_of(r),
            "run_id": r.run_id,
            "commit": r.commit,
            "record": r.record_key(),
            "setup_notes": setup_notes(r.setup_differences.as_ref()).0,
            "setup_notes_in_record": setup_notes(r.setup_differences.as_ref()).1,
            "runs": runs,
        }));
    }
    out_rows.extend(only.iter().flat_map(|p| p.rows.iter().enumerate().map(|(i, r)| only_json(p, i, r, ctx))));
    // the record of the run a re-score scores; its own time is that of the scoring step
    let scored = |k: &str, v: &Value| {
        let (dir, _) = k.rsplit_once('/')?;
        ctx.recs.get(&format!("{dir}/{}", v.get("rescored_from")?.as_str()?)).map(|(_, r)| r)
    };
    let records: Map<String, Value> = ctx
        .recs
        .iter()
        .map(|(k, (path, v))| (k.clone(), record_summary(k, path, v, scored(k, v).unwrap_or(v), locks)))
        .collect();
    json!({
        "schema_version": SCHEMA_VERSION,
        "generated_by": "synaptext site (crates/bench-cli); do not edit by hand",
        "commit": commit,
        "repository": repository,
        "rows": out_rows,
        "records": records,
    })
}

/// A quantity of a measured-only experiment as a row of site.json, with the keys of the others, `measured_only` and
/// `record_split` ([`has_the_records_split`]). Its runs are those that measured the quantity, newest first; the value is
/// known for the one the row shows. Its setup notes are the experiment's `setup_differences` in
/// pipeline/experiments.toml (the index has no row that carries them).
fn only_json(p: &figure::Panel, i: usize, r: &figure::Row, ctx: &Ctx) -> Value {
    let id = p.experiment.as_str();
    let differences = ctx.cfg.experiments.iter().find(|e| e.id == id).map(|e| json!(e.setup_differences));
    let (notes, left_out) = setup_notes(differences.as_ref());
    let (family, dataset) = ctx.family_and_dataset(id);
    let record = |run: &str| format!("{}/{run}", r.record);
    let of = |run: &str, key: &str| ctx.recs.get(&record(run)).and_then(|(_, v)| str_of(v, key));
    let runs: Vec<Value> = r
        .runs
        .iter()
        .rev()
        .map(|run| {
            let started = of(run, "rescored_from").unwrap_or_else(|| run.clone());
            json!({
                "run_id": run,
                "date": verdict::run_id_date(&started),
                "commit": of(run, "bench_commit"),
                "measured": (*run == r.run_id).then_some(r.measured),
                "record": record(run),
            })
        })
        .collect();
    json!({
        "id": only_id(p, i),
        "family": family,
        "family_name": ctx.family_name(family),
        "section": "main",
        "measured_only": true,
        "experiment": id,
        "name": ctx.name(id),
        "method_label": ctx.method_label(id),
        "method": r.record.rsplit('/').next(),
        "dataset": dataset,
        "condition": r.label,
        "condition_text": r.label,
        "metric": r.metric,
        "held_out_unit": r.held_out,
        "n": null,
        "count": false,
        "measured": r.measured,
        "seed_sd": r.spread,
        "seeds": only_seeds(p, r),
        "run_id": r.run_id,
        "commit": of(&r.run_id, "bench_commit"),
        "record": record(&r.run_id),
        "setup_notes": notes,
        "setup_notes_in_record": left_out,
        "record_split": has_the_records_split(p, r, ctx),
        "runs": runs,
    })
}

/// Whether the split its record states (`split_units`) is that of a measured-only quantity. A record can hold quantities
/// with different held-out units and state one split (E9.1: sentences held out, and participants held out for one of
/// the values); there it is the split of the quantities whose held-out unit it names.
fn has_the_records_split(p: &figure::Panel, r: &figure::Row, ctx: &Ctx) -> bool {
    if p.rows.iter().all(|x| x.record != r.record || x.held_out == r.held_out) {
        return true;
    }
    let units = ctx.recs.get(&format!("{}/{}", r.record, r.run_id)).and_then(|(_, v)| v.get("split_units"));
    let named = |v: &Value| v.as_str().is_some_and(|s| s.contains(r.held_out.as_str()));
    units.and_then(Value::as_object).is_some_and(|m| m.values().any(named))
}

/// The families whose authors' code is pinned: family -> its `upstream.lock`, when that file has a pin.
fn pinned_families(repo: &Path) -> BTreeMap<String, String> {
    let Ok(dirs) = std::fs::read_dir(repo.join("families")) else { return BTreeMap::new() };
    dirs.filter_map(|e| {
        let family = e.ok()?.file_name().to_string_lossy().into_owned();
        let lock = format!("families/{family}/upstream.lock");
        let text = std::fs::read_to_string(repo.join(&lock)).ok()?;
        text.lines().any(|l| !l.trim_start().starts_with('#') && l.contains('@')).then_some((family, lock))
    })
    .collect()
}

/// The setup notes of a row (`setup_differences` of the index), as shown on a results page: each note that cites the
/// paper, a table, a figure or a published value is left out, since such notes carry the paper's numbers (docs/protocol.md
/// §1: results pages show measured values only); they stay in results/index.json.
/// Returns the notes shown and how many were left out.
pub(super) fn setup_notes(v: Option<&Value>) -> (Vec<String>, usize) {
    let cites = Regex::new(
        r"(?i)\bpaper(?:'s|s)?\b|\bpublished (?:value|values|recipe|run)\b|\b(?:table|fig\.?|figure) \d|\bet al\.",
    )
    .expect("valid regex");
    let all: Vec<String> = match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| match x {
                Value::String(s) => Some(s.clone()),
                Value::Object(m) => m.get("text").or_else(|| m.get("note")).and_then(Value::as_str).map(str::to_string),
                _ => None,
            })
            .collect(),
        _ => vec![],
    };
    let all: Vec<String> = all.into_iter().filter(|s| !s.trim().is_empty()).collect();
    let shown: Vec<String> = all.iter().filter(|s| !cites.is_match(s)).cloned().collect();
    let left_out = all.len() - shown.len();
    (shown, left_out)
}

/// data/measured.csv: one line per row of the page's tables, the measured side only. `condition` is the row's key,
/// `condition_text` what the page calls it.
fn measured_csv(rows: &[IRow], only: &[&figure::Panel], ctx: &Ctx) -> Result<String> {
    let mut w = csv::Writer::from_writer(Vec::new());
    w.write_record([
        "id",
        "family",
        "experiment",
        "method",
        "dataset",
        "condition",
        "metric",
        "held_out_unit",
        "n",
        "measured",
        "seed_sd",
        "seeds",
        "run_id",
        "commit",
        "record",
        "condition_text",
    ])?;
    let num = |v: Option<f64>| v.map(fmt_num).unwrap_or_default();
    let round = |x: f64| (x * 1e6).round() / 1e6;
    for r in rows {
        let record = r
            .record_key()
            .and_then(|k| ctx.recs.get(&k))
            .and_then(|(p, _)| p.file_name().and_then(|f| f.to_str()).map(str::to_string))
            .map(|f| format!("results/{}/{}/{f}", r.family, r.method))
            .unwrap_or_default();
        w.write_record([
            r.target_id.as_str(),
            &r.family,
            r.experiment.as_deref().unwrap_or(""),
            &r.method,
            r.dataset.as_deref().unwrap_or(""),
            &r.condition,
            &r.metric,
            r.held_out_unit.as_deref().unwrap_or(""),
            r.n.as_deref().unwrap_or(""),
            &num(r.measured),
            &num(r.seed_sd().map(round)),
            &ctx.seeds_of(r).map(|k| k.to_string()).unwrap_or_default(),
            r.run_id.as_deref().unwrap_or(""),
            r.commit.as_deref().unwrap_or(""),
            &record,
            ctx.condition(r),
        ])?;
    }
    for (p, i, r) in only.iter().flat_map(|p| p.rows.iter().enumerate().map(move |(i, r)| (p, i, r))) {
        let (family, dataset) = ctx.family_and_dataset(&p.experiment);
        let commit = ctx.recs.get(&format!("{}/{}", r.record, r.run_id)).and_then(|(_, v)| str_of(v, "bench_commit"));
        w.write_record([
            only_id(p, i).as_str(),
            family,
            &p.experiment,
            r.record.rsplit('/').next().unwrap_or_default(),
            dataset,
            &r.label,
            &r.metric,
            &r.held_out,
            "",
            &num(Some(r.measured)),
            &num(r.spread.map(round)),
            &only_seeds(p, r).map(|k| k.to_string()).unwrap_or_default(),
            &r.run_id,
            commit.as_deref().unwrap_or(""),
            &only_source(r).0,
            &r.label,
        ])?;
    }
    Ok(String::from_utf8(w.into_inner()?)?)
}

/// How long a run took, in seconds: the time during which at least one of its `invocations` ran (each ends at its
/// `written_utc`; they can overlap, on separate cards, and after a resume the top-level `wall_secs` covers the resume
/// only), else the record's `wall_secs`. An invocation that does not say when it ended counts in full. None for a record
/// that a step on a CPU wrote after the run (`record_written_on`, E4.3 and E4.12): its `wall_secs` is that step's time.
fn wall_secs(v: &Value) -> Option<f64> {
    let (mut spans, mut total) = (Vec::new(), 0.0);
    for i in v.get("invocations").and_then(Value::as_array).into_iter().flatten() {
        let Some(secs) = i.get("wall_secs").and_then(Value::as_f64).filter(|w| *w > 0.0) else { continue };
        let end = i.get("written_utc").and_then(Value::as_str);
        match end.and_then(|t| chrono::DateTime::parse_from_rfc3339(t).ok()) {
            Some(t) => spans.push((t.timestamp() as f64 - secs, t.timestamp() as f64)),
            None => total += secs,
        }
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut until = f64::NEG_INFINITY;
    for (start, end) in spans {
        if end > until {
            total += end - start.max(until);
            until = end;
        }
    }
    let own = (v["record_written_on"] != "cpu").then(|| v.get("wall_secs").and_then(Value::as_f64)).flatten();
    (total > 0.0).then_some(total).or(own.filter(|w| *w > 0.0))
}

/// The parts of a run record the drawer shows (code, patches, data, split, seeds, hardware, wall time) and the cells
/// the control charts draw. Nothing of the record's comparison, criteria or criterion is taken. The wall time is that
/// of `run`: the record itself, or for a re-score the record of the run it scores. The hardware is what the index says
/// of the record (device.rs), null when the record says nothing. A record that names no upstream code gets its family's
/// pin file from `locks` ([`pinned_families`]) as `upstream_lock`.
fn record_summary(key: &str, path: &Path, v: &Value, run: &Value, locks: &BTreeMap<String, String>) -> Value {
    let mut parts = key.splitn(3, '/');
    let (fam, method) = (parts.next().unwrap_or_default(), parts.next().unwrap_or_default());
    let file = path.file_name().and_then(|f| f.to_str()).unwrap_or_default();
    let upstream: Vec<String> = match v.get("upstream") {
        Some(Value::String(s)) => vec![pin(s).to_string()],
        Some(Value::Object(m)) => m
            .iter()
            .map(|(k, x)| format!("{k}: {}", x.as_str().map_or_else(|| x.to_string(), |s| pin(s).to_string())))
            .collect(),
        _ => vec![],
    };
    let patches: Vec<String> = v
        .get("patches")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|p| match p {
                    Value::String(s) => s.clone(),
                    Value::Object(m) => {
                        let name = m
                            .get("file")
                            .or_else(|| m.get("name"))
                            .or_else(|| m.get("path"))
                            .and_then(Value::as_str)
                            .unwrap_or("?");
                        match m.get("sha256").and_then(Value::as_str) {
                            Some(h) => format!("{name} (sha256 {})", &h[..h.len().min(12)]),
                            None => name.to_string(),
                        }
                    }
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    let seeds = v.get("seeds").filter(|s| s.is_array()).cloned();
    let device = device::Device::of_record(v);
    let mut out = json!({
        "source_path": format!("results/{fam}/{method}/{file}"),
        "family": fam,
        "method": method,
        "run_id": str_of(v, "run_id"),
        "experiment": str_of(v, "experiment"),
        "commit": str_of(v, "bench_commit"),
        "written": str_of(v, "written_utc"),
        "dataset": str_of(v, "dataset"),
        "upstream_lock": upstream.is_empty().then(|| locks.get(fam)).flatten(),
        "upstream": upstream,
        "patches": patches,
        "split": split_of(v),
        "seeds": seeds,
        "hardware": (!device.is_empty()).then(|| device.text()),
        "wall_secs": wall_secs(run),
        "pipeline": str_of(v, "pipeline"),
    });
    if let Some(c) = chart_cells(v) {
        out["cells"] = c;
    }
    out
}

/// The split a record states, as (part, text) pairs: its `split_units`, then as "all" its `split`, which is one text (E9.1,
/// E10.1) or names what each part holds (E4.13: the held-out unit and the stories of each part). Any other `split`
/// object is the data preparation's and is left out (E2.5).
fn split_of(v: &Value) -> Vec<Value> {
    let units = v.get("split_units").and_then(Value::as_object).into_iter().flatten();
    let mut out: Vec<Value> =
        units.map(|(k, x)| json!([k, x.as_str().map_or_else(|| x.to_string(), str::to_string)])).collect();
    let part = |k: &str| -> Option<String> {
        let names: Vec<&str> = v["split"][k].as_array()?.iter().filter_map(Value::as_str).collect();
        (!names.is_empty()).then(|| format!("{k}: {}", names.join(", ")))
    };
    let text = str_of(v, "split").or_else(|| {
        let unit = v["split"]["held_out_unit"].as_str()?.to_string();
        Some(
            [Some(unit), part("train"), part("val"), part("test")].into_iter().flatten().collect::<Vec<_>>().join("; "),
        )
    });
    out.extend(text.map(|t| json!(["all", t])));
    out
}

/// "owner/repo@sha" from a pin that some records write with the repository twice ("owner/repo@owner/repo@sha").
fn pin(s: &str) -> &str {
    s.split_once('@')
        .filter(|(repo, rest)| rest.strip_prefix(repo).is_some_and(|r| r.starts_with('@')))
        .map_or(s, |x| x.1)
}

/// Measured cells of a record that the control charts draw and that are not rows of the index:
/// - `bleu1`: per decoding mode and input (`tf_eeg`, `ar_noise_minus`…), BLEU-1 on BART subwords, mean and SD over
///   seeds, from `summary.<cell>.bleu1_nltk_bpe` (EEG-To-Text, E2.2 and E2.3);
/// - `shuffle_z`: per subject and metric, the story-level z of the shuffled-story control, from
///   `<subject>.shuffle.metrics.<metric>.z` (Tang et al. 2023 controls, E5.5).
fn chart_cells(v: &Value) -> Option<Value> {
    let mut cells = Map::new();
    if let Some(sum) = v.get("summary").and_then(Value::as_object) {
        let mut b = Map::new();
        for (k, x) in sum {
            if let Some(m) = x.get("bleu1_nltk_bpe").and_then(Value::as_f64) {
                b.insert(k.clone(), json!({"m": m, "sd": x.get("bleu1_nltk_bpe_seed_sd").and_then(Value::as_f64)}));
            }
        }
        if !b.is_empty() {
            cells.insert("bleu1".into(), Value::Object(b));
        }
    }
    let mut z = Map::new();
    for subj in v.get("subjects").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
        let Some(ms) = v.pointer(&format!("/{subj}/shuffle/metrics")).and_then(Value::as_object) else { continue };
        let per: Map<String, Value> =
            ms.iter().filter_map(|(m, x)| x.get("z").and_then(Value::as_f64).map(|z| (m.clone(), json!(z)))).collect();
        if !per.is_empty() {
            z.insert(subj.to_string(), Value::Object(per));
        }
    }
    if !z.is_empty() {
        cells.insert("shuffle_z".into(), Value::Object(z));
        cells.insert("subjects".into(), v.get("subjects").cloned().unwrap_or(Value::Null));
    }
    (!cells.is_empty()).then_some(Value::Object(cells))
}

// ---------------------------------------------------------------------------------------------------------------
// Small helpers.

/// Every non-smoke record under results/<family>/<method>/, as (family, method, path). The community submissions
/// (results/submissions/) are not the bench's records: they have a page of their own.
fn all_records(repo: &Path) -> Result<Vec<(String, String, PathBuf)>> {
    let root = repo.join("results");
    let mut out = Vec::new();
    let Ok(fams) = std::fs::read_dir(&root) else { return Ok(out) };
    let submissions = repo.join(crate::submit::DIR);
    let mut fams: Vec<PathBuf> =
        fams.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir() && *p != submissions).collect();
    fams.sort();
    for f in fams {
        let mut methods: Vec<PathBuf> =
            std::fs::read_dir(&f)?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.is_dir()).collect();
        methods.sort();
        for m in methods {
            for p in records::all(&m)? {
                out.push((name_of(&f), name_of(&m), p));
            }
        }
    }
    Ok(out)
}

fn name_of(p: &Path) -> String {
    p.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string()
}

/// Where GitHub Pages serves a GitHub repository's site: `https://<owner>.github.io/<repo>/`. None for another host.
fn pages_url(repository: &str) -> Option<String> {
    let rest = repository.trim_end_matches('/').strip_prefix("https://github.com/")?;
    let (owner, name) = rest.split_once('/')?;
    (!owner.is_empty() && !name.is_empty() && !name.contains('/'))
        .then(|| format!("https://{}.github.io/{name}/", owner.to_lowercase()))
}

/// Copies `from` into `to`, recursively; at the top level, leaves out NOT_COPIED.
const QUICKSTART_MARKER: &str = "<!-- synaptext:quickstart -->";

/// The commands of README.md's quick start (between `<!-- quick-start:start` and `<!-- quick-start:end -->`, the block
/// tests/quick_start.sh runs), as a code block for the page.
fn quickstart_html(repo: &Path) -> Result<String> {
    let readme = std::fs::read_to_string(repo.join("README.md")).context("reading README.md for the quick start")?;
    let block = readme
        .split_once("<!-- quick-start:start")
        .and_then(|(_, rest)| rest.split_once("<!-- quick-start:end -->"))
        .map(|(b, _)| b)
        .context("README.md has no quick-start block (<!-- quick-start:start ... <!-- quick-start:end -->)")?;
    let lines: Vec<&str> = block.lines().skip(1).filter(|l| !l.trim_start().starts_with("```")).collect();
    let code = lines.join("\n");
    if code.trim().is_empty() {
        bail!("README.md's quick-start block is empty");
    }
    Ok(format!("<pre class=\"quickstart\"><code>{}</code></pre>", esc(code.trim_end())))
}

fn copy_tree(from: &Path, to: &Path, top: bool) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from).with_context(|| format!("reading {}", from.display()))? {
        let e = e?;
        let name = e.file_name();
        if top && NOT_COPIED.iter().any(|n| name == *n) {
            continue;
        }
        let (src, dst) = (e.path(), to.join(&name));
        if e.file_type()?.is_dir() {
            copy_tree(&src, &dst, false)?;
        } else {
            std::fs::copy(&src, &dst).with_context(|| format!("copying {}", src.display()))?;
        }
    }
    Ok(())
}

fn git(repo: &Path, args: &[&str]) -> Option<String> {
    let o = std::process::Command::new("git").arg("-C").arg(repo).args(args).output().ok()?;
    let s = String::from_utf8(o.stdout).ok()?.trim().to_string();
    (o.status.success() && !s.is_empty()).then_some(s)
}

fn str_of(v: &Value, k: &str) -> Option<String> {
    v.get(k).and_then(Value::as_str).map(str::to_string)
}

fn short_sha(c: &str) -> &str {
    &c[..c.len().min(7)]
}

/// 0.5 -> "0.5", 2.0 -> "2", 16.9 -> "16.9".
fn trim(x: f64) -> String {
    let s = format!("{x:.2}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// The shortest text that reads back as `x` (0.2224, 0.63, 12).
fn fmt_num(x: f64) -> String {
    format!("{x}")
}

fn fmt_fixed(x: f64, digits: usize) -> String {
    format!("{x:.digits$}")
}

fn count(k: usize, one: &str, many: &str) -> String {
    format!("{k} {}", if k == 1 { one } else { many })
}

/// Text for HTML content and attribute values.
pub(super) fn esc(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            c => o.push(c),
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::super::testutil::fixture;
    use super::*;
    use regex::Regex;

    const TEMPLATE: &str = "<!DOCTYPE html><html><body><p><!-- synaptext:meta --></p><!-- synaptext:filters -->\
        <section id=\"measured\"><!-- synaptext:measured --></section><section id=\"audit\"><!-- synaptext:audit --></section><section id=\"community\"><!-- synaptext:community --></section>\
        <section id=\"coverage\"><!-- synaptext:coverage --></section><a href=\"{{repository}}/tree/{{commit}}\">code</a>\
        <script type=\"module\" src=\"assets/main.js\"></script></body></html>\n";
    const BOARD_TEMPLATE: &str =
        "<!DOCTYPE html><html><body><a href=\"index.html\">back</a><!-- synaptext:board --></body></html>\n";

    /// Keys of the comparison with published values; none of them may reach the site's data.
    const COMPARISON_KEYS: [&str; 15] = [
        "published",
        "published_text",
        "computed_from",
        "gap",
        "gap_points",
        "gap_unit",
        "tolerance",
        "tolerance_points",
        "tolerance_source",
        "state",
        "criterion",
        "criteria",
        "comparison",
        "meets_criterion",
        "source",
    ];

    /// A checkout with a docs/site/ template, two families, three rows (one not yet run) and their records. The published
    /// values (0.7777, 0.3931, 0.1234), the gaps and the records' criteria carry numbers that appear nowhere else.
    fn checkout() -> super::super::testutil::Fixture {
        checkout_with("")
    }

    /// The checkout, with `extra` experiments after its own.
    fn checkout_with(extra: &str) -> super::super::testutil::Fixture {
        let exps = "[[experiment]]\nid = \"E1\"\ntitle = \"Audit: something\"\nname = \"Audit name\"\nfamily = \"fam\"\nenv = \"core\"\nmodule = \"m\"\nprocs = 1\n\
                    methods = [\"m1\"]\ntolerance_points = 0.5\nstatus = \"done\"\n\
                    [[experiment]]\nid = \"E2.10\"\ntitle = \"Decoder on Data: details\"\nname = \"Decoder name\"\nfamily = \"read\"\nenv = \"core\"\nmodule = \"m\"\n\
                    procs = 1\nmethods = [\"m2\"]\ntolerance_points = 2\nstatus = \"planned\"\n";
        let f = fixture(&format!("{exps}{extra}"), &[]);
        let repo = &f.paths.repo;
        std::fs::create_dir_all(repo.join("docs/site/assets")).unwrap();
        std::fs::write(repo.join("docs/site/index.html"), TEMPLATE).unwrap();
        std::fs::write(repo.join("docs/site/community.html"), BOARD_TEMPLATE).unwrap();
        std::fs::write(repo.join("docs/site/README.md"), "notes").unwrap();
        std::fs::write(repo.join("docs/site/assets/main.js"), "export {};\n").unwrap();
        for (fam, m, file, body) in [
            (
                "fam",
                "m1",
                "20261201T000000Z-a.json",
                r#"{"run_id":"20261201T000000Z-a","bench_commit":"aaaaaaa","comparison":[{"target_id":"a","published":0.7777,"measured":0.25,"gap_points":-52.77}]}"#,
            ),
            (
                "fam",
                "m1",
                "20261202T000000Z-a.json",
                r#"{"run_id":"20261202T000000Z-a","bench_commit":"bbbbbbb","written_utc":"2026-12-02T00:00:00Z","upstream":"o/r@abc","patches":["0001-x.patch"],"seeds":[1,2,3],"split_units":{"loso":"participant"},"comparison":[{"target_id":"a","published":0.7777,"measured":0.2516,"gap_points":-52.61}]}"#,
            ),
            (
                "read",
                "m2",
                "20261203T000000Z-b.json",
                r#"{"run_id":"20261203T000000Z-b","bench_commit":"ccccccc","wall_secs":26397,"criterion":"BLEU-1 within 2 points of 39.31","criteria":{"b_within_2_points_of_39.31":false},"reproduced":false,"summary":{"tf_eeg":{"bleu1_nltk_bpe":0.30,"bleu1_nltk_bpe_seed_sd":0.01}},"comparison":[{"target_id":"b","published":0.3931,"measured":0.30,"gap_points":-9.31,"tolerance_points":2}]}"#,
            ),
            ("read", "m2", "20261203T000000Z-b-smoke.json", r#"{"run_id":"x","comparison":[]}"#),
        ] {
            let d = records::method_dir(repo, fam, m);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join(file), body).unwrap();
        }
        let row = |id: &str,
                   fam: &str,
                   exp: &str,
                   m: &str,
                   cond: &str,
                   metric: &str,
                   kind: &str,
                   p: f64,
                   meas: Option<f64>,
                   gap: Option<f64>,
                   state: &str,
                   run: Option<&str>| {
            json!({"target_id": id, "family": fam, "experiment": exp, "method": m, "dataset": format!("ds-{fam}"), "condition": cond,
                   "metric": metric, "held_out_unit": "participant", "n": "10 participants", "published": p, "computed_from": null,
                   "measured": meas, "gap": gap, "gap_unit": "points", "tolerance": 2.0, "state": state, "seed_sd_points": null,
                   "run_id": run, "commit": null, "kind": kind, "source": "Someone 2020 Table 2",
                   "tolerance_source": {"file": "pipeline/experiments.toml"},
                   "setup_differences": ["seeds 1, 2 and 3", "our test split has 1,428 segments (paper: 1,363)",
                                         "the published value is Someone 2020, Table 3: 71.22"]})
        };
        let mut index = json!({"schema_version": SCHEMA_VERSION, "rows": [
            row("a", "fam", "E1", "m1", "inner", "loso", "own_prior", 0.7777, Some(0.2516), Some(-52.61), "outside_tolerance", Some("20261202T000000Z-a")),
            row("b", "read", "E2.10", "m2", "eeg", "bleu1", "paper", 0.3931, Some(0.30), Some(-9.31), "outside_tolerance", Some("20261203T000000Z-b")),
            row("c", "read", "E2.10", "m2", "noise", "bleu1", "paper", 0.1234, None, None, "not_run", None),
        ]});
        index["rows"][0]["runs"] = json!([
            {"run_id": "20261202T000000Z-a", "commit": "bbbbbbb", "measured": 0.2516, "gap": -52.61},
            {"run_id": "20261201T000000Z-a", "commit": "aaaaaaa", "measured": 0.25, "gap": -52.77}]);
        index["rows"][1]["runs"] =
            json!([{"run_id": "20261203T000000Z-b", "commit": "ccccccc", "measured": 0.30, "gap": -9.31}]);
        std::fs::write(index::json_path(repo), serde_json::to_string_pretty(&index).unwrap()).unwrap();
        std::fs::write(
            repo.join(super::super::readme::PAGE),
            "[site]\nurl = \"https://example.org/site/\"\nrepository = \"https://example.org/repo\"\n\
             [own_prior]\ntitle = \"Our audit\"\nnote = \"Compared with our own values.\"\n\
             [[family]]\nid = \"read\"\nname = \"Reading\"\ndata = \"Some corpus\"\n\
             [experiment.\"E2.10\"]\nmethod = \"Decoder (Someone 2020)\"\n",
        )
        .unwrap();
        f
    }

    /// Every key of `v`, at any depth.
    fn keys(v: &Value, out: &mut BTreeSet<String>) {
        match v {
            Value::Object(m) => {
                for (k, x) in m {
                    out.insert(k.clone());
                    keys(x, out);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| keys(x, out)),
            _ => {}
        }
    }

    /// The counts as the rendered page shows them: each experiment's summary (measured, not yet run), the coverage
    /// table's "run; its values are in its run records" and the records of data/site.json. Checks on the way that the
    /// count line at the top of the page sums to the same numbers. `build`'s [`Counts`], which `synaptext site`
    /// prints, must equal what this returns.
    fn page_counts(out: &Path) -> Counts {
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        let summary = Regex::new(
            r#"<details class="exp" id="exp-([^"]+)"[^>]*><summary>.*?title="Measured quantities">(\d+)<.*?title="Not yet run">(\d+)<"#,
        )
        .unwrap();
        let (mut measured, mut not_run, mut exps) = (0, 0, BTreeSet::new());
        for c in summary.captures_iter(&html) {
            let (m, idle): (usize, usize) = (c[2].parse().unwrap(), c[3].parse().unwrap());
            measured += m;
            not_run += idle;
            if m > 0 {
                exps.insert(c[1].to_string());
            }
        }
        let line = Regex::new(r"(\d+) measured, (\d+) not yet run").unwrap();
        let top = line
            .captures_iter(&html)
            .fold((0, 0), |(m, i), c| (m + c[1].parse::<usize>().unwrap(), i + c[2].parse::<usize>().unwrap()));
        assert_eq!(top, (measured, not_run), "the page's count line and its experiments' summaries differ");
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        Counts {
            measured,
            not_run,
            experiments: exps.len(),
            in_records: html.matches(&format!("<td>{IN_RECORDS}</td>")).count(),
            records: site["records"].as_object().unwrap().len(),
        }
    }

    /// No published value, gap, tolerance, criterion or within/outside state in what the build wrote.
    fn assert_measured_only(out: &Path, forbidden_text: &[&str]) {
        let mut files = walk(&out.join("data"));
        files.push(out.join("index.html"));
        files.push(out.join("community.html"));
        for f in &files {
            let text = std::fs::read_to_string(f).unwrap();
            let lower = text.to_lowercase();
            for word in ["tolerance", "published value", "within_", "outside_", "verdict"] {
                assert!(!lower.contains(word), "{}: contains {word}", f.display());
            }
            for t in forbidden_text {
                assert!(!text.contains(t), "{}: contains {t}", f.display());
            }
        }
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        let mut ks = BTreeSet::new();
        keys(&site, &mut ks);
        for k in COMPARISON_KEYS {
            assert!(!ks.contains(k), "site.json has the key {k}");
        }
        assert!(!out.join("data/records").exists() && !out.join("data/index.json").exists());
    }

    #[test]
    fn the_pages_address_of_a_github_repository() {
        assert_eq!(
            pages_url("https://github.com/OpenUploading/Synaptext/").as_deref(),
            Some("https://openuploading.github.io/Synaptext/")
        );
        assert_eq!(pages_url("https://example.org/repo"), None);
        assert_eq!(pages_url("https://github.com/OpenUploading"), None);
        assert_eq!(pages_url("."), None);
    }

    #[test]
    fn every_row_is_in_the_page_and_every_run_has_its_record() {
        let f = checkout();
        let out = f.paths.repo.join("../out");
        let b = build(&f.paths.repo, &f.cfg, &out).unwrap();
        // Two measured, one not yet run, in two experiments; three records (the smoke record left out).
        let want = Counts { measured: 2, not_run: 1, experiments: 2, in_records: 0, records: 3 };
        assert_eq!((b.counts, page_counts(&out)), (want, want));
        assert_eq!(
            b.counts.line(),
            "2 measured quantities from 2 experiments, 1 not yet run; 0 more experiments run, with their values in \
             their run records only; 3 run records"
        );
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        for id in ["a", "b", "c"] {
            assert_eq!(html.matches(&format!("<tr data-id=\"{id}\"")).count(), 1, "{id}");
        }
        // The measured values, drawn and written; the row not yet run; the leakage audit apart.
        assert!(html.contains(">0.2516<") && html.contains(">0.3<") && html.contains("not yet run"), "{html}");
        assert!(html.contains("aria-label=\"0.3 on a scale from 0 to 1\""), "{html}");
        let (main, audit) = html.split_once("<section id=\"audit\">").unwrap();
        assert!(main.contains("data-id=\"b\"") && !main.contains("data-id=\"a\""));
        assert!(audit.contains("<h2>Our audit</h2>") && audit.contains("data-id=\"a\""));
        assert!(
            html.contains("Decoder (Someone 2020)")
                && html.contains("Reading <span class=\"data\">· Some corpus</span>")
        );
        // Counts of what was run, and of runs.
        assert!(html.contains("1 experiment, 2 quantities: 1 measured, 1 not yet run; 1 run"), "{html}");
        assert!(html.contains("Our audit: 1 experiment, 1 quantity: 1 measured, 0 not yet run; 2 runs"), "{html}");
        assert!(!html.contains('%'));
        assert!(html.contains("href=\"https://example.org/repo/tree/"));
        // Coverage from the rows: E1 has its one measured, E2.10 one of two.
        assert!(
            html.contains("<td>Audit name <small class=\"id\">E1</small></td><td>Audit</td><td>run</td>"),
            "{html}"
        );
        // Each experiment's headline is its display name; the id is a small tag.
        assert!(html.contains("<b>Decoder name</b><small>Decoder (Someone 2020) · "), "{html}");
        assert!(html.contains("<td>partly run (1 of 2 quantities measured)</td>"));
        assert!(!html.contains("<!-- synaptext:") && !html.contains("{{"));
        // The template's notes are not copied; the assets are.
        assert!(!out.join("README.md").exists() && out.join("assets/main.js").exists());
        // The community board is a page of its own, linked from the main page; with no submission it says so.
        assert!(html.contains("<a href=\"community.html\">The community board: no submissions yet</a>"), "{html}");
        let board = std::fs::read_to_string(out.join("community.html")).unwrap();
        assert!(board.contains("<h1>Community results</h1>") && board.contains("No community results yet."), "{board}");
        assert!(board.contains("href=\"https://example.org/repo/tree/") && !board.contains("{{"), "{board}");
        // Every run a row or a run list names has its record summary; smoke records are left out.
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        let recs = site["records"].as_object().unwrap();
        assert_eq!(recs.len(), 3);
        for r in site["rows"].as_array().unwrap() {
            let ks = r["runs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x["record"].as_str().unwrap().to_string())
                .chain(r["record"].as_str().map(str::to_string));
            for k in ks {
                let path = recs[&k]["source_path"].as_str().unwrap();
                assert!(f.paths.repo.join(path).is_file(), "{path}");
            }
        }
        let a = site["rows"].as_array().unwrap().iter().find(|r| r["id"] == "a").unwrap();
        assert_eq!(a["runs"].as_array().unwrap().len(), 2);
        assert_eq!(a["runs"][0]["run_id"], "20261202T000000Z-a"); // newest first
        assert_eq!((a["seeds"].as_u64(), a["section"].as_str()), (Some(3), Some("audit")));
        let ra = &recs["fam/m1/20261202T000000Z-a"];
        assert_eq!((ra["upstream"][0].as_str(), ra["patches"][0].as_str()), (Some("o/r@abc"), Some("0001-x.patch")));
        // The chart cells of a record: BLEU-1 per cell.
        assert_eq!(recs["read/m2/20261203T000000Z-b"]["cells"]["bleu1"]["tf_eeg"]["m"], 0.30);
        // measured.csv: a header and one line per row.
        let csv = std::fs::read_to_string(out.join("data/measured.csv")).unwrap();
        assert_eq!(csv.lines().count(), 4);
        assert!(csv.contains("b,read,E2.10,m2,ds-read,eeg,bleu1,participant,10 participants,0.3,,,20261203T000000Z-b,,results/read/m2/20261203T000000Z-b.json,eeg"), "{csv}");
    }

    /// The runs come from the index, which counts a run scored again once; the records alone would give two, and the
    /// first one's value under another metric.
    #[test]
    fn a_run_scored_again_is_shown_once() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::write(
            records::method_dir(repo, "read", "m2").join("20261209T000000Z-b2.json"),
            r#"{"run_id":"20261209T000000Z-b2","rescored_from":"20261203T000000Z-b","wall_secs":58,"bench_commit":"ddddddd","written_utc":"2026-12-09T00:00:00Z","comparison":[{"target_id":"b","metric":"bleu1","published":0.3931,"measured":0.31,"gap_points":-8.31}]}"#,
        )
        .unwrap();
        let mut index: Value = serde_json::from_str(&std::fs::read_to_string(index::json_path(repo)).unwrap()).unwrap();
        index["rows"][1]["measured"] = json!(0.31);
        index["rows"][1]["run_id"] = json!("20261209T000000Z-b2");
        index["rows"][1]["runs"] = json!([{"run_id": "20261209T000000Z-b2", "commit": "ddddddd", "date": "2026-12-03T00:00:00Z", "measured": 0.31}]);
        std::fs::write(index::json_path(repo), index.to_string()).unwrap();
        let out = repo.join("../out");
        build(repo, &f.cfg, &out).unwrap();
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        assert!(html.contains("1 experiment, 2 quantities: 1 measured, 1 not yet run; 1 run"), "{html}");
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        let b = site["rows"].as_array().unwrap().iter().find(|r| r["id"] == "b").unwrap();
        assert_eq!(
            b["runs"],
            json!([{"run_id": "20261209T000000Z-b2", "date": "2026-12-03T00:00:00Z", "commit": "ddddddd",
                    "measured": 0.31, "record": "read/m2/20261209T000000Z-b2"}])
        );
        // its date and its wall time are the run's, not the scoring step's
        assert_eq!(site["records"]["read/m2/20261209T000000Z-b2"]["wall_secs"], json!(26397.0));
    }

    /// Two invocations at the same time count once, one after a pause on its own; after a resume the top-level
    /// `wall_secs` is the resume's.
    #[test]
    fn a_runs_wall_time_is_the_time_its_invocations_ran() {
        let inv = |secs: u64, end: &str| json!({"wall_secs": secs, "written_utc": format!("2026-12-09T{end}Z")});
        let overlap = [inv(3600, "01:00:00"), inv(3600, "01:30:00"), inv(60, "03:00:00"), inv(600, "00:50:00")];
        assert_eq!(wall_secs(&json!({"wall_secs": 1, "invocations": overlap})), Some(5460.0));
        let undated = json!([{"wall_secs": 1711}, {"wall_secs": 54}, {"wall_secs": 0}, {}]);
        assert_eq!(wall_secs(&json!({"wall_secs": 54, "invocations": undated})), Some(1765.0));
        assert_eq!(wall_secs(&json!({"wall_secs": 1829, "invocations": []})), Some(1829.0));
        assert_eq!(wall_secs(&json!({"wall_secs": 0})), None);
        assert_eq!(wall_secs(&json!({})), None);
        // The time of a CPU step that wrote the record after the run (E4.12) is not the run's; one the run wrote is.
        assert_eq!(wall_secs(&json!({"record_written_on": "cpu", "wall_secs": 510})), None);
        assert_eq!(wall_secs(&json!({"record_written_on": "cuda", "wall_secs": 1879})), Some(1879.0));
        let run = json!([{"wall_secs": 1711}]);
        assert_eq!(wall_secs(&json!({"record_written_on": "cpu", "wall_secs": 5, "invocations": run})), Some(1711.0));
    }

    #[test]
    fn a_measured_only_experiment_is_shown_from_its_figure_panel() {
        let f = checkout_with(
            "[[experiment]]\nid = \"E9.1\"\ntitle = \"UBM: typing\"\nname = \"UBM name\"\nfamily = \"found\"\nenv = \"core\"\n\
             module = \"m\"\nprocs = 1\nmethods = [\"u\"]\ncriterion = \"measured_only\"\nstatus = \"done\"\n\
             setup_differences = [\"the Base checkpoint, not the paper's Large run\", \"two extra test passes\"]\n\
             [[experiment]]\nid = \"E9.4\"\ntitle = \"UBM: probe\"\nname = \"UBM probe\"\nfamily = \"found\"\nenv = \"core\"\n\
             module = \"m\"\nprocs = 1\nmethods = [\"u\"]\nstatus = \"done\"\n",
        );
        let repo = &f.paths.repo;
        std::fs::write(
            plan::path(repo),
            "## Phase 9: Foundation\n\n| ID | Experiment | Status |\n|---|---|---|\n| E9.1 | UBM | ✅ |\n",
        )
        .unwrap();
        std::fs::write(
            repo.join(figure::SPEC),
            "[[panel]]\nexperiment = \"E9.1\"\ntask = \"keystroke_classification\"\ncaveat = \"No control tests the key timing.\"\nrecord = \"found/u\"\nheld_out = \"sentence\"\n[[panel.row]]\n\
             label = \"probe · sentence held out\"\nmetric = \"balanced accuracy\"\ndirection = \"higher\"\n\
             measured = \"/summary/acc/mean\"\nspread = \"/summary/acc/sd\"\ncontrols = [\
             { kind = \"chance\", value = 0.0344828, note = \"29 keys\" }, { kind = \"null\", at = \"/summary/null\" }, \
             { kind = \"shuffled_labels\", at = \"/summary/shuffled\" }]\n\
             [[panel.row]]\nlabel = \"probe · participant held out · 1 seed\"\nmetric = \"balanced accuracy\"\n\
             direction = \"higher\"\nmeasured = \"/summary/heldout\"\nheld_out = \"participant\"\ncontrols = [\
             { kind = \"chance\", value = 0.0344828, note = \"29 keys\" }]\n",
        )
        .unwrap();
        let d = records::method_dir(repo, "found", "u");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("20261205T000000Z-u.json"),
            r#"{"run_id":"20261205T000000Z-u","bench_commit":"eeeeeee","seeds":[33,34,35],"split_units":{"test":"sentence","val":"sentence"},"summary":{"acc":{"mean":0.0869,"sd":0.0051},"null":0.0643,"shuffled":0.0366,"heldout":0.0456}}"#,
        )
        .unwrap();
        let out = repo.join("../out");
        let b = build(repo, &f.cfg, &out).unwrap();
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        // The counts include its quantity, its experiment and its run, on the page and in what `synaptext site`
        // prints; E9.4, run with no value on the page, is counted apart.
        let want = Counts { measured: 4, not_run: 1, experiments: 3, in_records: 1, records: 4 };
        assert_eq!((b.counts, page_counts(&out)), (want, want));
        assert!(html.contains("2 experiments, 4 quantities: 3 measured, 1 not yet run; 2 runs"), "{html}");
        assert!(html.contains("<td>UBM name <small class=\"id\">E9.1</small></td><td>UBM</td><td>run</td>"), "{html}");
        let sec = &html[html.find("id=\"family-found\"").expect("a section for the family")..];
        let sec = &sec[..sec.find("</section>").unwrap()];
        for want in [
            "<b>UBM name</b>",
            "held-out unit: sentence, participant · measured only",
            "probe · sentence held out<br><small>chance 0.034 · null 0.064 · shuffled-label 0.037</small>",
            "0.0869 <small>± 0.0051</small>",
            "data-family=\"found\"",
            // Its controls are in its table; what they leave open is under it.
            "</table></div><div class=\"controls\"><p>What these controls leave open: No control tests the key timing.</p></div>",
            "href=\"https://example.org/repo/blob/main/results/found/u/20261205T000000Z-u.json\">record</a>",
        ] {
            assert!(sec.contains(want), "{want}: {sec}");
        }
        assert_measured_only(&out, &[]);
        // Its row is in the data files under the id the page gives it, so it opens its drawer. A quantity without a
        // spread across seeds does not say that it is a mean over them.
        assert!(sec.contains("<tr data-id=\"E9.1:0\"") && sec.contains("<tr data-id=\"E9.1:1\""), "{sec}");
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        let row = |id: &str| site["rows"].as_array().unwrap().iter().find(|r| r["id"] == id).unwrap().clone();
        let (a, b) = (row("E9.1:0"), row("E9.1:1"));
        assert_eq!(
            (a["measured"].as_f64(), a["seed_sd"].as_f64(), a["seeds"].as_u64()),
            (Some(0.0869), Some(0.0051), Some(3))
        );
        assert_eq!((b["measured"].as_f64(), &b["seed_sd"], &b["seeds"]), (Some(0.0456), &Value::Null, &Value::Null));
        assert_eq!(
            (a["measured_only"].as_bool(), a["family"].as_str(), a["method"].as_str(), a["name"].as_str()),
            (Some(true), Some("found"), Some("u"), Some("UBM name"))
        );
        // The setup notes are the experiment's, without those that cite the paper; the record's split is that of the
        // value whose held-out unit it names, not of the other one.
        for r in [&a, &b] {
            assert_eq!(
                (&r["setup_notes"], &r["setup_notes_in_record"]),
                (&json!(["two extra test passes"]), &json!(1))
            );
        }
        assert_eq!((&a["record_split"], &b["record_split"]), (&json!(true), &json!(false)));
        // The filters offer what its rows have.
        for value in ["found", "balanced accuracy"] {
            assert!(html.contains(&format!("<option value=\"{value}\">")), "{value}");
        }
        assert_eq!(
            a["runs"],
            json!([{"run_id": "20261205T000000Z-u", "date": "2026-12-05T00:00:00Z", "commit": "eeeeeee",
                    "measured": 0.0869, "record": "found/u/20261205T000000Z-u"}])
        );
        assert!(site["records"].get(a["record"].as_str().unwrap()).is_some(), "{a}");
        // site.json and measured.csv have every row of the page's tables, with the same keys for each.
        assert_eq!(site["rows"].as_array().unwrap().len(), html.matches("<tr data-id=").count());
        for k in row("b").as_object().unwrap().keys() {
            assert!(a.get(k).is_some(), "{k}");
        }
        let csv = std::fs::read_to_string(out.join("data/measured.csv")).unwrap();
        assert_eq!(csv.lines().count(), 1 + html.matches("<tr data-id=").count());
        let line = "E9.1:0,found,E9.1,u,,probe · sentence held out,balanced accuracy,sentence,,0.0869,0.0051,3,20261205T000000Z-u,eeeeeee,\
                    results/found/u/20261205T000000Z-u.json,probe · sentence held out";
        assert!(csv.contains(line), "{csv}");
        // Without a figure, nothing is shown for it (no row of results/index.json carries its values).
        std::fs::remove_file(repo.join(figure::SPEC)).unwrap();
        build(repo, &f.cfg, &out).unwrap();
        assert!(!std::fs::read_to_string(out.join("index.html")).unwrap().contains("UBM name</b>"));
    }

    /// An experiment with rows of its own shows its controls and what they leave open under its table, from the figure's
    /// panel, in a list (the filters count table rows); one without a panel shows neither.
    #[test]
    fn an_experiments_controls_are_listed_under_its_table() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::write(
            plan::path(repo),
            "## Phase 2: Reading\n\n| ID | Experiment | Status |\n|---|---|---|\n| E2.10 | Decoder | ✅ |\n",
        )
        .unwrap();
        std::fs::write(
            repo.join(figure::SPEC),
            "[[panel]]\nexperiment = \"E2.10\"\ntask = \"word_retrieval\"\ncaveat = \"No control tests the word timing.\"\n\
             record = \"read/m2\"\nheld_out = \"sentence\"\n[[panel.row]]\nlabel = \"top-1 of 50\"\nmetric = \"bleu1\"\n\
             direction = \"higher\"\nmeasured = \"/summary/tf_eeg/bleu1_nltk_bpe\"\n\
             spread = \"/summary/tf_eeg/bleu1_nltk_bpe_seed_sd\"\n\
             controls = [{ kind = \"chance\", value = 0.02, note = \"50 words\" }]\n",
        )
        .unwrap();
        let out = repo.join("../out");
        build(repo, &f.cfg, &out).unwrap();
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        let group = |id: &str| {
            let s = &html[html.find(&format!("id=\"exp-{id}\"")).unwrap_or_else(|| panic!("{id}: {html}"))..];
            s[..s.find("</details>").unwrap()].to_string()
        };
        let g = group("E2.10");
        assert!(
            g.contains(
                "</table></div><div class=\"controls\"><p><b>Our controls on the same split</b></p><ul>\
                 <li>top-1 of 50 (<code>bleu1</code>): 0.300 ± 0.010; chance 0.020</li></ul>\
                 <p>What these controls leave open: No control tests the word timing.</p></div>"
            ),
            "{g}"
        );
        assert!(!group("E1").contains("class=\"controls\""), "{html}");
        assert_measured_only(&out, &[]);
    }

    /// A control line whose values are a re-score's links the file under docs/audits/ that holds them.
    #[test]
    fn a_rescored_control_line_links_its_file() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::write(
            plan::path(repo),
            "## Phase 2: Reading\n\n| ID | Experiment | Status |\n|---|---|---|\n| E2.10 | Decoder | ✅ |\n",
        )
        .unwrap();
        std::fs::create_dir_all(repo.join("docs/audits/rs")).unwrap();
        std::fs::write(
            repo.join("docs/audits/rs/rs.json"),
            r#"{"scored_run":"20261203T000000Z-b","cells":{"eeg":0.248,"noise":0.252}}"#,
        )
        .unwrap();
        std::fs::write(
            repo.join(figure::SPEC),
            "[[panel]]\nexperiment = \"E2.10\"\ntask = \"word_retrieval\"\nrecord = \"read/m2\"\nheld_out = \"sentence\"\n\
             [[panel.row]]\nlabel = \"top-1 of 50\"\nmetric = \"bleu1\"\ndirection = \"higher\"\n\
             measured = \"/summary/tf_eeg/bleu1_nltk_bpe\"\ncontrols = [{ kind = \"chance\", value = 0.02, note = \"50 words\" }]\n\
             [[panel.row]]\nlabel = \"kept rows, re-scored\"\nmetric = \"bleu1\"\ndirection = \"higher\"\n\
             rescore = { file = \"docs/audits/rs/rs.json\", run = \"/scored_run\" }\nmeasured = \"/cells/eeg\"\n\
             controls = [{ kind = \"noise\", at = \"/cells/noise\" }]\n",
        )
        .unwrap();
        let out = repo.join("../out");
        build(repo, &f.cfg, &out).unwrap();
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        assert!(html.contains("<li>top-1 of 50 (<code>bleu1</code>): 0.300; chance 0.020</li>"), "{html}");
        assert!(
            html.contains(
                "<li>kept rows, re-scored (<code>bleu1</code>): 0.248; noise 0.252 \
                 (<a href=\"https://example.org/repo/blob/main/docs/audits/rs/rs.json\">re-score</a>)</li>"
            ),
            "{html}"
        );
    }

    /// A row that is a difference is named one (`conditions` in pipeline/dashboard.toml) wherever the page or its data
    /// give its condition; the key stays beside it.
    #[test]
    fn a_rows_condition_has_its_label() {
        let f = checkout();
        let repo = &f.paths.repo;
        let page = repo.join(super::super::readme::PAGE);
        let text = std::fs::read_to_string(&page).unwrap();
        std::fs::write(&page, text + "conditions = { eeg = \"split A minus split B (a difference)\" }\n").unwrap();
        let out = repo.join("../out");
        build(repo, &f.cfg, &out).unwrap();
        let html = std::fs::read_to_string(out.join("index.html")).unwrap();
        assert!(html.contains("<td>split A minus split B (a difference)</td><td><code>bleu1</code></td>"), "{html}");
        assert!(html.contains("<td>noise</td>") && !html.contains("<td>eeg</td>"), "{html}");
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        let b = site["rows"].as_array().unwrap().iter().find(|r| r["id"] == "b").unwrap();
        assert_eq!(
            (b["condition"].as_str(), b["condition_text"].as_str()),
            (Some("eeg"), Some("split A minus split B (a difference)"))
        );
        let csv = std::fs::read_to_string(out.join("data/measured.csv")).unwrap();
        assert!(csv.contains("/20261203T000000Z-b.json,split A minus split B (a difference)\n"), "{csv}");
    }

    /// The hardware is the index's reading of the whole record (each card once, over invocations on separate cards); a
    /// pin written with its repository twice is shown once; a record without upstream code gets its family's pin file,
    /// when that file has a pin.
    #[test]
    fn a_records_hardware_and_upstream_code() {
        let locks = BTreeMap::from([("read".to_string(), "families/read/upstream.lock".to_string())]);
        let sum = |key: &str, v: Value| record_summary(key, Path::new("r.json"), &v, &v, &locks);
        let inv = |card: u64| json!({"device": "cuda", "gpu_granted": [card]});
        let r = sum("read/m/r", json!({"invocations": [inv(7), inv(5), inv(6), inv(5), {"device": "cpu"}]}));
        assert_eq!(
            r["hardware"],
            "CUDA, some steps on CPU; card model not recorded; 3 cards granted (indices 5, 6, 7)"
        );
        assert_eq!((&r["upstream"], r["upstream_lock"].as_str()), (&json!([]), Some("families/read/upstream.lock")));
        let r = sum("fmri/m/r", json!({"decode_run": {"gpu": [{"gpu_name": "NVIDIA A100-SXM4-80GB", "index": 1}]}}));
        assert_eq!(r["hardware"], "CUDA; NVIDIA A100-SXM4-80GB; 1 card granted (index 1)");
        assert_eq!(r["upstream_lock"], Value::Null);
        let r = sum("read/m/r", json!({"upstream": "o/r@o/r@643d7d4"}));
        assert_eq!((&r["upstream"], &r["upstream_lock"]), (&json!(["o/r@643d7d4"]), &Value::Null));
        assert_eq!(r["hardware"], Value::Null);
        // A record states its split per part, as one text, or by naming what each part holds.
        assert_eq!(sum("read/m/r", json!({"split": "KFold(10)"}))["split"], json!([["all", "KFold(10)"]]));
        let r = sum("read/m/r", json!({"split": "KFold(10)", "split_units": {"test": "story"}}));
        assert_eq!(r["split"], json!([["test", "story"], ["all", "KFold(10)"]]));
        let parts = json!({"test": ["c"], "train": ["a", "b"], "held_out_unit": "story", "manifest_sha256": "ba3a"});
        assert_eq!(sum("read/m/r", json!({"split": parts}))["split"], json!([["all", "story; train: a, b; test: c"]]));
        let r = sum("read/m/r", json!({"split": {"manifest": "x", "test": ["c"]}, "split_units": {"all": "sentence"}}));
        assert_eq!(r["split"], json!([["all", "sentence"]]));
        for one in ["o/r@643d7d4", "o/r", "o/r@q/s@643d7d4"] {
            assert_eq!(pin(one), one);
        }

        let dir = tempfile::tempdir().unwrap();
        for (family, text) in [("a", "# pins\no/r@643d7d4  o__r\n"), ("b", "# <owner>/<repo>@<sha>; none yet\n")] {
            std::fs::create_dir_all(dir.path().join("families").join(family)).unwrap();
            std::fs::write(dir.path().join("families").join(family).join("upstream.lock"), text).unwrap();
        }
        std::fs::create_dir_all(dir.path().join("families/c")).unwrap();
        assert_eq!(
            pinned_families(dir.path()),
            BTreeMap::from([("a".to_string(), "families/a/upstream.lock".to_string())])
        );
    }

    #[test]
    fn the_site_carries_no_published_value_gap_or_tolerance() {
        let f = checkout();
        let out = f.paths.repo.join("../out");
        build(&f.paths.repo, &f.cfg, &out).unwrap();
        assert_measured_only(&out, &["0.7777", "0.3931", "0.1234", "52.6", "9.31", "39.31", "1,363", "71.22"]);
        // Setup notes are kept, except those that cite the paper or a published value (they carry its numbers).
        let site: Value = serde_json::from_str(&std::fs::read_to_string(out.join("data/site.json")).unwrap()).unwrap();
        assert_eq!(site["rows"][1]["setup_notes"], json!(["seeds 1, 2 and 3"]));
        assert_eq!(site["rows"][1]["setup_notes_in_record"], 2);
    }

    #[test]
    fn setup_notes_that_cite_the_paper_are_left_out() {
        let v = json!([
            "seeds 0–2 (paper: 10 seeds)",
            "Jo et al. Table 1 prints 1,407 test samples",
            "the published values are Jo et al.'s run",
            "pinned environment (the authors' versions are not published)",
            "3 DataLoader workers (upstream 4)",
            "on Yin et al.'s split (f), EEG2Text scores 24.49",
            "training rows (paper Table 2: 3,391)",
            "",
        ]);
        let (shown, left_out) = setup_notes(Some(&v));
        assert_eq!(
            shown,
            ["pinned environment (the authors' versions are not published)", "3 DataLoader workers (upstream 4)"]
        );
        assert_eq!(left_out, 5);
        assert_eq!(setup_notes(None), (vec![], 0));
    }

    /// Python writes a bare NaN for a value that is not finite; the site reads the record as `check` and `report` do.
    #[test]
    fn a_record_with_a_bare_nan_is_read() {
        let f = checkout();
        let p = records::method_dir(&f.paths.repo, "read", "m2").join("20261203T000000Z-b.json");
        let text = std::fs::read_to_string(&p).unwrap().replacen('{', "{\"probe\":NaN,", 1);
        std::fs::write(&p, text).unwrap();
        let out = f.paths.repo.join("../out");
        let b = build(&f.paths.repo, &f.cfg, &out).unwrap();
        assert_eq!((b.counts.measured, b.counts.records), (2, 3));
    }

    #[test]
    fn a_row_whose_run_has_no_record_stops_the_build() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::remove_file(records::method_dir(repo, "read", "m2").join("20261203T000000Z-b.json")).unwrap();
        let e = build(repo, &f.cfg, &repo.join("../out")).unwrap_err().to_string();
        assert!(e.contains("row b names run 20261203T000000Z-b"), "{e}");
    }

    #[test]
    fn the_template_needs_each_marker_once_and_the_index_its_version() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::write(repo.join("docs/site/index.html"), TEMPLATE.replace("<!-- synaptext:coverage -->", "")).unwrap();
        assert!(build(repo, &f.cfg, &repo.join("../out")).unwrap_err().to_string().contains("synaptext:coverage"));
        std::fs::write(repo.join("docs/site/index.html"), TEMPLATE).unwrap();
        std::fs::write(repo.join("docs/site/community.html"), BOARD_TEMPLATE.replace(BOARD_MARKER, "")).unwrap();
        assert!(build(repo, &f.cfg, &repo.join("../out")).unwrap_err().to_string().contains("synaptext:board"));
        std::fs::write(repo.join("docs/site/community.html"), BOARD_TEMPLATE).unwrap();
        let text = std::fs::read_to_string(index::json_path(repo)).unwrap();
        std::fs::write(
            index::json_path(repo),
            text.replace(&format!("\"schema_version\": {SCHEMA_VERSION}"), "\"schema_version\": 1"),
        )
        .unwrap();
        assert!(build(repo, &f.cfg, &repo.join("../out")).unwrap_err().to_string().contains("schema_version"));
    }

    #[test]
    fn the_strip_places_the_value_on_its_groups_scale() {
        let row = |m: f64, sd: Option<f64>| IRow {
            target_id: "x".into(),
            family: "f".into(),
            experiment: Some("E1".into()),
            method: "m".into(),
            dataset: None,
            condition: "c".into(),
            metric: "k".into(),
            held_out_unit: None,
            n: None,
            measured: Some(m),
            gap_unit: "points".into(),
            seed_sd_points: sd,
            run_id: None,
            commit: None,
            kind: "paper".into(),
            setup_differences: None,
            runs: vec![],
        };
        let (a, b, c) = (row(0.25, None), row(0.9, Some(5.0)), row(-0.03, Some(1.0)));
        assert_eq!(scale(&[&a, &b]), (0.0, 1.0));
        assert_eq!(scale(&[&a, &c]), (-0.5, 0.5));
        assert_eq!(scale(&[&c]), (-0.05, 0.05));
        let s = strip(Some(0.5), Some(0.1), (0.0, 1.0));
        assert!(s.contains("cx=\"60.0\"") && s.contains("x1=\"48.8\" x2=\"71.2\""), "{s}");
        assert!(strip(None, None, (0.0, 1.0)).is_empty());
        assert!(strip(Some(-0.03), None, (-0.05, 0.05)).contains("from −0.05 to 0.05"));
        assert_eq!(exp_key("E4.10").cmp(&exp_key("E4.6")), std::cmp::Ordering::Greater);
        assert_eq!(esc("a<b & \"c\""), "a&lt;b &amp; &quot;c&quot;");
    }

    /// The site as this checkout builds it: every row of results/index.json is in the page, measured values only,
    /// every local link resolves, and the sources carry no artifact runtime (`dash.`) and no claude.ai link.
    #[test]
    fn the_checkout_builds_its_site_with_every_row_and_measured_values_only() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let repo = repo.canonicalize().unwrap();
        if !repo.join(SITE_DIR).join("index.html").exists() || !index::json_path(&repo).exists() {
            return; // a crate outside the repository
        }
        let paths = Paths::for_tests(repo.clone(), repo.join("target-none"));
        let cfg = Config::load(&paths).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let b = build(&repo, &cfg, dir.path()).unwrap();
        let html = std::fs::read_to_string(dir.path().join("index.html")).unwrap();
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(index::json_path(&repo)).unwrap()).unwrap();
        let rows = doc["rows"].as_array().unwrap();
        // What `synaptext site` prints is what the page shows.
        assert_eq!(b.counts, page_counts(dir.path()));
        assert_eq!(b.counts.not_run, rows.iter().filter(|r| r["measured"].is_null()).count());
        for r in rows {
            let id = r["target_id"].as_str().unwrap();
            assert_eq!(html.matches(&format!("<tr data-id=\"{}\"", esc(id))).count(), 1, "{id}");
        }
        assert_measured_only(dir.path(), &[]);
        // The data files have the rows of the page's tables, and each names a run whose summary is there.
        let site: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("data/site.json")).unwrap()).unwrap();
        let ids: Vec<&str> = site["rows"].as_array().unwrap().iter().map(|r| r["id"].as_str().unwrap()).collect();
        assert_eq!(ids.len(), html.matches("<tr data-id=").count());
        assert_eq!(ids.len(), ids.iter().collect::<BTreeSet<_>>().len(), "ids are unique");
        for r in site["rows"].as_array().unwrap() {
            assert!(html.contains(&format!("<tr data-id=\"{}\"", esc(r["id"].as_str().unwrap()))), "{r}");
            for x in r["runs"].as_array().unwrap() {
                assert!(site["records"].get(x["record"].as_str().unwrap()).is_some() && x["date"].is_string(), "{x}");
            }
        }
        let csv = std::fs::read_to_string(dir.path().join("data/measured.csv")).unwrap();
        assert_eq!(csv::Reader::from_reader(csv.as_bytes()).records().count(), ids.len());
        // Every family, dataset and metric of a row can be chosen in the filters.
        for c in Regex::new(r#"<tr [^>]*data-family="([^"]*)" data-dataset="([^"]*)" data-metric="([^"]*)""#)
            .unwrap()
            .captures_iter(&html)
        {
            for v in c.iter().skip(1).flatten().map(|m| m.as_str()).filter(|v| !v.is_empty()) {
                assert!(html.contains(&format!("<option value=\"{v}\">")), "{v} is not in the filters");
            }
        }
        // The quick start is README.md's, command for command.
        let readme = std::fs::read_to_string(repo.join("README.md")).unwrap();
        for cmd in ["cargo install --locked --path crates/bench-cli", "synaptext audit --example"] {
            assert!(readme.contains(cmd) == html.contains(cmd), "{cmd}: the page's quick start is not the README's");
        }
        assert!(html.contains("<pre class=\"quickstart\">") && !html.contains(QUICKSTART_MARKER));
        // Every local link and script of the built page resolves: files in the output, anchors in the page, and the
        // modules' imports.
        // Served from a project path (https://<org>.github.io/<repo>/), so a local link is relative: never
        // root-absolute, and an external one is https. The same for the community board.
        assert!(dir.path().join(".nojekyll").is_file(), "the build writes .nojekyll for GitHub Pages");
        let board = std::fs::read_to_string(dir.path().join("community.html")).unwrap();
        assert!(html.contains("href=\"community.html\"") && board.contains("<h1>Community results</h1>"));
        let (id_re, link_re) =
            (Regex::new(r#"\sid="([^"]+)""#).unwrap(), Regex::new(r#"(?:href|src)="([^"]+)""#).unwrap());
        for page in [&html, &board] {
            let ids: BTreeSet<String> = id_re.captures_iter(page).map(|c| c[1].to_string()).collect();
            for c in link_re.captures_iter(page) {
                let link = &c[1];
                assert!(!link.starts_with('/') && !link.starts_with("http://"), "{link}: not relative and not https");
                assert!(!link.contains("localhost") && !link.starts_with("file:"), "{link}: a local machine's address");
                if link.starts_with("https://") || link == "#" {
                    continue;
                }
                match link.strip_prefix('#') {
                    Some(anchor) => assert!(ids.contains(anchor), "#{anchor} is not an id of the page"),
                    None => {
                        // anchors in other pages are checked by the build itself (docs::check_links)
                        let file = link.split_once('#').map_or(link, |(f, _)| f);
                        assert!(dir.path().join(file).is_file(), "{link} is not in the built site")
                    }
                }
            }
        }
        // The documentation pages: every page of the sidebar, the CLI reference with every command, the Python API.
        assert!(b.doc_pages >= 20 && b.commands >= 40, "{b:?}");
        for page in [
            "docs/index.html",
            "docs/cli.html",
            "docs/cli-guide.html",
            "docs/python-api.html",
            "docs/agents.html",
            "docs/contributing.html",
            "docs/maintainers.html",
        ] {
            assert!(dir.path().join(page).is_file(), "{page}");
        }
        // No page shows a published value, so the check leaves none out: the plan (docs/experiments.md) and the coverage
        // page (docs/COVERAGE.md) show measured values only and are pages of the site. A page that quotes one fails
        // here; reword it, or add the number to docs::ALLOWED when it only looks like one.
        assert!(b.doc_pages_left_out.is_empty(), "{:?}", b.doc_pages_left_out);
        assert!(dir.path().join("docs/COVERAGE.html").is_file());
        assert!(dir.path().join("docs/experiments.html").is_file());
        assert!(!dir.path().join("docs.html").exists(), "the template is not copied");
        assert!(super::super::docs::check_links(dir.path()).is_empty());
        // No docs page loads anything from another host: README's badges are shown as their alt text. Every page
        // carries a description for search results and link previews.
        let remote = Regex::new(r#"\bsrc="(https?:)?//"#).unwrap();
        let description = Regex::new(r#"<meta name="description" content="([^"]{20,})">"#).unwrap();
        for page in walk(&dir.path().join("docs")) {
            if page.extension().is_some_and(|e| e == "html") {
                let text = std::fs::read_to_string(&page).unwrap_or_default();
                assert!(!remote.is_match(&text), "{} loads from another host", page.display());
                assert!(description.is_match(&text), "{} has no description", page.display());
            }
        }
        // The 404 page: every link starts from the site's own address, so it works at any depth.
        let not_found = std::fs::read_to_string(dir.path().join(NOT_FOUND_PAGE)).unwrap();
        let repository = Page::load(&repo).unwrap().site.map(|s| s.repository).unwrap_or_default();
        if let Some(base) = pages_url(&repository) {
            assert!(not_found.contains(&format!("href=\"{base}docs/index.html\"")), "{not_found}");
        }
        assert!(!not_found.contains("href=\"docs/") && !not_found.contains("href=\"index.html"), "{not_found}");
        let import = Regex::new(r#"(?m)^import\s+(?:[^'"]+\s+from\s+)?'([^']+)'"#).unwrap();
        for js in walk(&dir.path().join("assets")).into_iter().chain(walk(&dir.path().join("vendor"))) {
            if js.extension().is_some_and(|e| e == "js") {
                let text = std::fs::read_to_string(&js).unwrap_or_default();
                for c in import.captures_iter(&text) {
                    assert!(
                        js.parent().unwrap().join(&c[1]).is_file(),
                        "{}: import {} does not resolve",
                        js.display(),
                        &c[1]
                    );
                }
            }
        }
        for e in walk(&repo.join(SITE_DIR)) {
            let name = e.to_string_lossy().to_string();
            if name.contains("vendor") || !(name.ends_with(".js") || name.ends_with(".html") || name.ends_with(".css"))
            {
                continue;
            }
            let text = std::fs::read_to_string(&e).unwrap();
            for bad in ["dash.", "dash-", "claude.ai"] {
                assert!(!text.contains(bad), "{name} contains {bad}");
            }
        }
    }

    /// sha256 of docs/site/vendor/d3/d3.min.js: d3 7.9.0's dist/d3.min.js as released (ISC licence).
    const D3_SHA256: &str = "f2094bbf6141b359722c4fe454eb6c4b0f0e42cc10cc7af921fc158fceb86539";

    /// The vendored d3 is the 7.9.0 release, unchanged, with its licence beside it.
    #[test]
    fn the_vendored_d3_is_the_pinned_release() {
        use sha2::{Digest, Sha256};
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/site/vendor/d3");
        let Ok(bytes) = std::fs::read(dir.join("d3.min.js")) else { return };
        assert_eq!(hex::encode(Sha256::digest(&bytes)), D3_SHA256);
        assert!(std::fs::read_to_string(dir.join("LICENSE")).unwrap().contains("Mike Bostock"));
    }

    fn walk(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk(&p));
            } else {
                out.push(p);
            }
        }
        out
    }
}
