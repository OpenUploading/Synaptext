//! `synaptext dashboard`: results/README.md, every value the bench has measured, on one page.
//!
//! Measured values only (docs/protocol.md §1): per family and experiment, each measured
//! quantity with its spread across seeds, held-out unit, n, run and record, with our own controls as rows of their
//! own. The page shows no published value, gap, tolerance or within/outside-tolerance state, and no plan (phases,
//! status, roles: those are in docs/experiments.md). Published values stay as data in pipeline/published/targets.csv,
//! the records and results/index.json, which `synaptext dashboard` also writes. The page has no timestamp, so the same
//! inputs always give the same bytes and `--check` can tell whether the committed page is current.

use super::figure;
use super::index;
use super::markdown::{cell, line, num, NONE};
use super::open_problems;
use super::plan;
use super::provenance;
use super::readme::{self, short_title, OWN_PRIOR};
use super::records;
use super::targets;
use super::verdict::{self, Report, Row, TargetState, Unit};
use crate::config::{Config, Experiment};
use crate::paths::Paths;
use anyhow::{bail, Context, Result};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// The page, in the repository: results/README.md, so the results folder opens on it.
pub const PAGE: &str = "results/README.md";

pub fn path(repo: &Path) -> PathBuf {
    repo.join(PAGE)
}

/// The page's Markdown links as seen from results/, where it lives: `render` writes them from the repository root.
/// A link into results/ loses that prefix, any other relative link gains `../`; anchors, absolute paths and URLs
/// stay as they are.
fn from_results_dir(md: &str) -> String {
    let link = regex::Regex::new(r"\]\(([^)\s]+)\)").expect("valid regex");
    link.replace_all(md, |c: &regex::Captures| {
        let t = &c[1];
        let kept = t.starts_with('#') || t.starts_with('/') || t.contains("://") || t.starts_with("mailto:");
        let t = if kept {
            t.to_string()
        } else {
            match t.strip_prefix("results/") {
                Some("") => "./".to_string(),
                Some(rest) => rest.to_string(),
                None => format!("../{t}"),
            }
        };
        format!("]({t})")
    })
    .into_owned()
}

/// A run record as the page links it: its path in the repository and its number of seeds.
#[derive(Debug, Clone, Default)]
pub struct RecordInfo {
    pub path: String,
    pub seeds: Option<usize>,
}

/// A quantity of pipeline/dashboard.toml as the page shows it: its label, its value, the run it comes from (id and
/// path of the record), and its preregistered bound with whether the value is below it.
#[derive(Debug, Clone, PartialEq)]
pub struct Shown {
    pub label: String,
    pub text: String,
    pub run: String,
    pub path: String,
    pub below: Option<(f64, bool)>,
}

/// "0.46 points", "−0.97 points": 100 times a 0–1 value, signed with a minus sign.
fn points(x: f64) -> String {
    let p = 100.0 * x;
    let s = format!("{:.2}", p.abs());
    if p < 0.0 && s != "0.00" {
        format!("\u{2212}{s} points")
    } else {
        format!("{s} points")
    }
}

/// Each experiment's `[[experiment."<id>".quantity]]` (pipeline/dashboard.toml), read from its latest run record. A
/// pointer that does not resolve to a number is an error, as in pipeline/figure.toml.
/// The record of each quantity is the latest non-smoke record of the experiment's methods (`methods` in
/// pipeline/experiments.toml), or, with `tag`, the latest whose file name ends in `-<tag>.json`.
fn quantities(repo: &Path, cfg: &Config, page: &readme::Page) -> Result<BTreeMap<String, Vec<Shown>>> {
    let mut out = BTreeMap::new();
    for (id, e) in &page.experiments {
        if e.quantities.is_empty() {
            continue;
        }
        let exp = cfg
            .experiments
            .iter()
            .find(|x| &x.id == id)
            .with_context(|| format!("{id}: pipeline/dashboard.toml names quantities of an unknown experiment"))?;
        // Every non-smoke record of the experiment's methods, oldest run first.
        let mut files: Vec<(String, PathBuf)> = Vec::new();
        for m in &exp.methods {
            for p in records::all(&records::method_dir(repo, &exp.family, m))? {
                let name = p.file_name().and_then(|f| f.to_str()).unwrap_or_default().to_string();
                files.push((name, p));
            }
        }
        files.sort_by_cached_key(|(_, p)| (records::order(p), p.clone()));
        let mut cache: BTreeMap<PathBuf, Value> = BTreeMap::new();
        let mut shown = Vec::new();
        for q in &e.quantities {
            let (_, p) = files
                .iter()
                .rev()
                .find(|(name, _)| q.tag.as_deref().is_none_or(|t| name.ends_with(&format!("-{t}.json"))))
                .with_context(|| match &q.tag {
                    Some(t) => format!("{id}: quantity {:?}: no record of the experiment ends in -{t}.json", q.label),
                    None => {
                        format!("{id}: pipeline/dashboard.toml names quantities, but the experiment has no run record")
                    }
                })?;
            if !cache.contains_key(p) {
                let v = records::parse_value(&std::fs::read_to_string(p)?)
                    .with_context(|| format!("parsing {}", p.display()))?;
                cache.insert(p.clone(), v);
            }
            let v = &cache[p];
            let rel = p.strip_prefix(repo).unwrap_or(p).to_string_lossy().replace('\\', "/");
            let run = v
                .get("run_id")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| p.file_stem().and_then(|f| f.to_str()).unwrap_or_default().to_string());
            let x = v.pointer(&q.at).and_then(Value::as_f64).filter(|x| x.is_finite()).with_context(|| {
                format!("{id}: quantity {:?} in pipeline/dashboard.toml: {} is not a number in {rel}", q.label, q.at)
            })?;
            let text = if q.scale == "points" { points(x) } else { format!("{x:.4}") };
            shown.push(Shown { label: q.label.clone(), text, run, path: rel, below: q.below.map(|b| (b, x < b)) });
        }
        out.insert(id.clone(), shown);
    }
    Ok(out)
}

/// "Also in the run record": one row per quantity, with its preregistered bound when it has one, then how many
/// values are at or above their bound.
fn quantities_table(s: &mut String, shown: &[Shown]) {
    let bounded = shown.iter().filter(|q| q.below.is_some()).count();
    if bounded == 0 {
        s.push_str("| quantity | measured | run |\n|---|---:|---|\n");
        for q in shown {
            s.push_str(&line([cell(&q.label), cell(&q.text), cell(&q.run)].into_iter()));
        }
        return;
    }
    s.push_str("| quantity | measured | preregistered bound | run |\n|---|---:|---|---|\n");
    for q in shown {
        let bound = match q.below {
            Some((b, true)) => format!("below {b}: held"),
            Some((b, false)) => format!("below {b}: not held"),
            None => NONE.to_string(),
        };
        s.push_str(&line([cell(&q.label), cell(&q.text), bound, cell(&q.run)].into_iter()));
    }
    let over = shown.iter().filter(|q| matches!(q.below, Some((_, false)))).count();
    let _ = writeln!(s, "\n{over} of {bounded} values with a preregistered bound are at or above it.");
}

/// Every non-smoke run record, by "family/method/run_id".
fn record_infos(repo: &Path, rep: &Report) -> Result<BTreeMap<String, RecordInfo>> {
    let mut out = BTreeMap::new();
    let methods: BTreeSet<(&str, &str)> =
        rep.rows.iter().map(|r| (r.target.family.as_str(), r.target.method.as_str())).collect();
    for (fam, method) in methods {
        let dir = records::method_dir(repo, fam, method);
        if !dir.is_dir() {
            continue;
        }
        for p in records::all(&dir)? {
            let v = records::parse_value(&std::fs::read_to_string(&p)?)
                .with_context(|| format!("parsing {}", p.display()))?;
            let file = p.file_name().and_then(|f| f.to_str()).unwrap_or_default().to_string();
            let stem = p.file_stem().and_then(|f| f.to_str()).unwrap_or_default().to_string();
            let run_id = v.get("run_id").and_then(Value::as_str).map(str::to_string).unwrap_or(stem);
            let seeds = v
                .get("seeds")
                .and_then(Value::as_array)
                .map(Vec::len)
                .or_else(|| v.get("n_seeds").and_then(Value::as_u64).map(|n| n as usize));
            out.insert(
                format!("{fam}/{method}/{run_id}"),
                RecordInfo { path: format!("results/{fam}/{method}/{file}"), seeds },
            );
        }
    }
    Ok(out)
}

/// The experiments that have a non-smoke run record: a record that names the experiment, or one without an
/// `experiment` field under a method that only this experiment lists (E4.3 and E4.10 share a method).
fn experiments_with_records(repo: &Path, experiments: &[Experiment]) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    for e in experiments {
        for m in &e.methods {
            let dir = records::method_dir(repo, &e.family, m);
            if !dir.is_dir() {
                continue;
            }
            let shared = experiments.iter().filter(|x| x.family == e.family && x.methods.contains(m)).count() > 1;
            for p in records::all(&dir)? {
                let v = records::parse_value(&std::fs::read_to_string(&p)?)
                    .with_context(|| format!("parsing {}", p.display()))?;
                let named = v.get("experiment").and_then(Value::as_str);
                if named == Some(e.id.as_str()) || (named.is_none() && !shared) {
                    out.insert(e.id.clone());
                }
            }
        }
    }
    Ok(out)
}

/// Writes results/README.md (or `out`); with `check`, writes nothing and fails if the file differs from what would
/// be written.
pub fn cmd_dashboard(paths: &Paths, cfg: &Config, out: Option<&Path>, check: bool) -> Result<()> {
    let phases = plan::load(&plan::path(&paths.repo))?;
    let tpath = targets::path(&paths.repo);
    let rep = if tpath.exists() {
        verdict::build(&paths.repo, &cfg.experiments, &targets::load(&tpath)?)?
    } else {
        Report::default()
    };
    let page = readme::Page::load(&paths.repo)?;
    let ran = experiments_with_records(&paths.repo, &cfg.experiments)?;
    let fig = figure::Figure::load(&paths.repo, &phases, &cfg.experiments, &cfg.datasets, &rep)?;
    let community = crate::submit::load_all(&paths.repo);
    let recs = record_infos(&paths.repo, &rep)?;
    let extra_quantities = quantities(&paths.repo, cfg, &page)?;
    let md = from_results_dir(&render(cfg, &rep, &page, &recs, &ran, fig.as_ref(), &community, &extra_quantities));
    let dest = out.map(Path::to_path_buf).unwrap_or_else(|| path(&paths.repo));
    // results/index.json and index.csv and README.md's results section come with the page, except when the page goes
    // elsewhere (--out). The README section is text only, so the check needs no browser.
    let with_index = out.is_none();
    if with_index {
        if let Some(why) = provenance::history_unavailable(&paths.repo) {
            eprintln!(
                "warning: tolerance_source: the git history cannot be read ({why}); the commit and date of each \
                 tolerance are kept from the committed results/index.json"
            );
        }
    }
    let extra = if with_index {
        let mut v = readme::outputs(&paths.repo, &phases, &cfg.experiments, &cfg.datasets, &rep)?;
        v.extend(open_problems::outputs(&paths.repo, fig.as_ref())?);
        v
    } else {
        Vec::new()
    };
    let unjudged = unjudged(&rep);
    for m in mismatches(&phases, &cfg.experiments) {
        eprintln!("warning: {m}");
    }
    if check {
        let current = std::fs::read_to_string(&dest).unwrap_or_default();
        if current != md {
            bail!("{} is out of date: run `synaptext dashboard` and commit the result", dest.display());
        }
        if let Some(why) = &unjudged {
            bail!("{why}");
        }
        if with_index {
            let mut stale = index::stale(&paths.repo, &rep)?;
            stale.extend(
                extra
                    .iter()
                    .filter(|(p, text)| std::fs::read_to_string(p).ok().as_deref() != Some(text.as_str()))
                    .map(|(p, _)| p.clone()),
            );
            if !stale.is_empty() {
                let names: Vec<String> =
                    stale.iter().map(|p| p.strip_prefix(&paths.repo).unwrap_or(p).display().to_string()).collect();
                bail!("{} out of date: run `synaptext dashboard` and commit the result", names.join(", "));
            }
        }
        eprintln!(
            "{} is up to date{}",
            dest.display(),
            if with_index {
                ", and so are results/index.{json,csv}, the README section, its figure, the detail figure and \
                 docs/research.md's table"
            } else {
                ""
            }
        );
        return Ok(());
    }
    if let Some(dir) = dest.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    std::fs::write(&dest, &md).with_context(|| format!("writing {}", dest.display()))?;
    eprintln!("wrote {}", dest.display());
    if let Some(why) = &unjudged {
        eprintln!("warning: {why}");
    }
    if with_index {
        for p in index::write(&paths.repo, &rep)? {
            eprintln!("wrote {}", p.display());
        }
        let uncommitted = index::rows(&paths.repo, &rep)?
            .iter()
            .filter(|r| r.tolerance_source.as_ref().is_some_and(|s| s.commit.is_none()))
            .count();
        if uncommitted > 0 && provenance::history_unavailable(&paths.repo).is_none() {
            eprintln!(
                "warning: {uncommitted} comparison(s) have a tolerance that is not committed yet (tolerance_source \
                 without a commit): commit pipeline/published/targets.csv and pipeline/experiments.toml, then run `bench \
                 dashboard` again"
            );
        }
    }
    for (p, text) in &extra {
        if std::fs::read_to_string(p).ok().as_deref() != Some(text.as_str()) {
            if let Some(d) = p.parent() {
                std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
            }
            std::fs::write(p, text).with_context(|| format!("writing {}", p.display()))?;
            eprintln!("wrote {}", p.display());
        }
    }
    Ok(())
}

/// `synaptext dashboard --check` fails while a comparison cannot be judged: stale, no comparison row or no tolerance.
/// Those states are for the CLI only (`synaptext report` says why); no page shows a state.
fn unjudged(rep: &Report) -> Option<String> {
    let off: Vec<&Row> = rep.rows.iter().filter(|r| !r.state.is_public()).collect();
    if off.is_empty() {
        return None;
    }
    let mut by_state: BTreeMap<TargetState, Vec<&str>> = BTreeMap::new();
    for r in &off {
        by_state.entry(r.state).or_default().push(&r.target.target_id);
    }
    let parts: Vec<String> = by_state.iter().map(|(st, ids)| format!("{} ({})", st.label(), ids.join(", "))).collect();
    Some(format!(
        "{} cannot be judged yet: {}; `synaptext report` says why",
        if off.len() == 1 { "1 comparison".to_string() } else { format!("{} comparisons", off.len()) },
        parts.join("; ")
    ))
}

/// Experiments whose status differs between the plan (docs/experiments.md) and the runnable list
/// (pipeline/experiments.toml), or that only the runnable list has. `synaptext dashboard` warns about each.
fn mismatches(phases: &[plan::Phase], experiments: &[Experiment]) -> Vec<String> {
    let items: Vec<&plan::Item> = phases.iter().flat_map(|p| &p.items).collect();
    let mut out = Vec::new();
    for e in experiments {
        match items.iter().find(|i| i.id == e.id) {
            None => out.push(format!("{} is in pipeline/experiments.toml but not in docs/experiments.md", e.id)),
            Some(it) => {
                if (e.status == "done") != (it.status == plan::Status::Done) {
                    out.push(format!(
                        "{}: pipeline/experiments.toml says `{}`, docs/experiments.md says {}",
                        e.id,
                        e.status,
                        it.status.label()
                    ));
                }
            }
        }
    }
    out
}

/// The record key of a row's run.
fn key(r: &Row) -> Option<String> {
    r.run_id.as_ref().map(|id| format!("{}/{}/{id}", r.target.family, r.target.method))
}

/// Every run of a row ("family/method/run_id"): the records with a value for it (`runs`), and the run it shows.
fn run_keys(r: &Row) -> impl Iterator<Item = String> + '_ {
    r.runs.iter().map(|x| format!("{}/{}/{}", r.target.family, r.target.method, x.run_id)).chain(key(r))
}

/// The spread across seeds on the value's own scale (the report holds points for a non-count value).
fn sd(r: &Row) -> Option<f64> {
    r.seed_sd.map(|p| if r.unit == Unit::Count { p } else { p / 100.0 })
}

/// "13 experiments, 87 quantities: 86 measured, 1 not yet run; 14 runs" (docs/protocol.md §1): measured and not yet
/// run count quantities, not experiments (the README figure's footer counts experiments not yet run).
fn counts(rows: &[&Row]) -> String {
    let m = rows.iter().filter(|r| r.measured.is_some()).count();
    let exps: BTreeSet<&str> =
        rows.iter().filter(|r| r.measured.is_some()).map(|r| r.experiment.as_deref().unwrap_or(NONE)).collect();
    let runs: BTreeSet<String> = rows.iter().flat_map(|r| run_keys(r)).collect();
    let s = |k: usize| if k == 1 { "" } else { "s" };
    format!(
        "{} experiment{}, {} quantit{}: {m} measured, {} not yet run; {} run{}",
        exps.len(),
        s(exps.len()),
        rows.len(),
        if rows.len() == 1 { "y" } else { "ies" },
        rows.len() - m,
        runs.len(),
        s(runs.len())
    )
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

const TABLE_HEADER: &str =
    "| condition | metric | held-out unit | n | measured | ± SD across seeds | runs | latest run |\n\
     |---|---|---|---|---:|---:|---:|---|\n";

/// `ran`: the experiments with a run record, so one with nothing in the index is still listed as run. `fig`: the README
/// figure, whose panels give the values of experiments measured only (`figure::measured_only`) and every other
/// experiment's controls on the same split. `extra`: the quantities of pipeline/dashboard.toml, by experiment.
#[allow(clippy::too_many_arguments)]
pub fn render(
    cfg: &Config,
    rep: &Report,
    page: &readme::Page,
    recs: &BTreeMap<String, RecordInfo>,
    ran: &BTreeSet<String>,
    fig: Option<&figure::Figure>,
    community: &[crate::submit::Entry],
    extra: &BTreeMap<String, Vec<Shown>>,
) -> String {
    let panel_of = |id: &str| {
        fig.and_then(|f| f.families.iter().flat_map(|x| &x.panels).find(|p| p.experiment == id && !p.rows.is_empty()))
    };
    let exp_of = |id: &str| cfg.experiments.iter().find(|e| e.id == id);
    // The experiment's display name (`name` in pipeline/experiments.toml); the id only while it has none.
    let name_of = |id: &str| -> String { exp_of(id).and_then(|e| e.name.clone()).unwrap_or_else(|| id.to_string()) };
    let method_label = |id: &str| -> String {
        page.experiments
            .get(id)
            .and_then(|e| e.method.clone())
            .or_else(|| exp_of(id).map(|e| short_title(&e.title)))
            .unwrap_or_default()
    };
    let data_label = |e: Option<&Experiment>| -> String {
        e.map(|e| readme::dataset_names(&e.datasets, &cfg.datasets).join(" + ")).unwrap_or_default()
    };
    let (audit, main_rows): (Vec<&Row>, Vec<&Row>) = rep.rows.iter().partition(|r| r.target.kind == OWN_PRIOR);
    let only = figure::measured_only(fig, rep);
    let family_of = |id: &str| exp_of(id).map_or(NONE, |e| e.family.as_str());
    let null_of = |id: &str| page.experiments.get(id).and_then(|e| e.null.as_deref());
    // Experiments with no published value and no figure panel whose values pipeline/dashboard.toml names (E5.5).
    let named_only: Vec<&str> = extra
        .keys()
        .map(String::as_str)
        .filter(|id| !rep.rows.iter().any(|r| r.experiment.as_deref() == Some(*id)))
        .filter(|id| !only.iter().any(|p| p.experiment == *id))
        .collect();

    let mut s = String::new();
    s.push_str("# Results\n\n");
    s.push_str(
        "<!-- Generated by `synaptext dashboard`; do not edit by hand. Change results/, pipeline/published/targets.csv, \
         pipeline/experiments.toml or pipeline/dashboard.toml, then run `synaptext dashboard`. -->\n\n",
    );
    s.push_str(
        "Every experiment the bench has run, by family: the measured value, its spread across seeds, the held-out \
         unit, n and the run record it comes from. An experiment whose values this page does not list yet is named \
         under [Not in the tables above](#not-in-the-tables-above); its values are in its run records. Our own controls (noise, zeros or shuffled input in \
         place of the brain signal, permutation nulls, stricter held-out units) are rows of their own. Measured values \
         only, as [docs/protocol.md](docs/protocol.md) §1 sets out. Generated by `synaptext dashboard` from the files \
         under [Sources](#sources); `synaptext dashboard --check` fails when this page is out of date. Run records in \
         the public release have the names of internal infrastructure and roles replaced by tokens such as `<host>`; \
         measured values, ids and hashes are unchanged, and results/REDACTIONS.md, in the release, lists every \
         replacement.",
    );
    if let Some(site) = &page.site {
        let _ = write!(s, " The [results site]({}) draws the same values.", site.url);
    }
    if fig.is_some_and(|f| f.rows().next().is_some()) {
        let _ = write!(
            s,
            " README.md's figure draws one headline value per experiment against its strongest control; [the detail \
             figure]({}) draws every quantity in {}, each with its controls.",
            figure::DETAIL_LIGHT,
            figure::SPEC
        );
    }
    if let Some(t) = fig.and_then(figure::shuffled_text) {
        let _ = write!(s, " {t}");
    }
    s.push('\n');

    // At a glance.
    s.push_str("\n## At a glance\n\n");
    if rep.rows.is_empty() && only.is_empty() {
        s.push_str("Nothing has been measured yet.\n");
    }
    if !main_rows.is_empty() {
        let _ = writeln!(s, "- **Measured:** {}.", counts(&main_rows));
    }
    if !only.is_empty() || !named_only.is_empty() {
        // The figure's measured-only experiments, and those whose quantities pipeline/dashboard.toml names (E5.5).
        let named: Vec<&Shown> = named_only.iter().flat_map(|id| extra.get(*id).into_iter().flatten()).collect();
        let runs: BTreeSet<&str> = only
            .iter()
            .flat_map(|p| &p.rows)
            .map(|r| r.run_id.as_str())
            .chain(named.iter().map(|q| q.run.as_str()))
            .collect();
        let (exps, quantities) =
            (only.len() + named_only.len(), only.iter().map(|p| p.rows.len()).sum::<usize>() + named.len());
        let _ = writeln!(
            s,
            "- **Measured, no published value:** {} experiment{}, {} quantit{}; {} run{}.",
            exps,
            if exps == 1 { "" } else { "s" },
            quantities,
            if quantities == 1 { "y" } else { "ies" },
            runs.len(),
            if runs.len() == 1 { "" } else { "s" }
        );
    }
    if !audit.is_empty() {
        let _ = writeln!(s, "- **{}:** {}.", page.own_prior.title, counts(&audit));
    }

    // One section per family, in pipeline/dashboard.toml's order; the leakage audit last.
    let mut fams: Vec<&str> = main_rows
        .iter()
        .map(|r| r.target.family.as_str())
        .chain(only.iter().map(|p| family_of(&p.experiment)))
        .chain(named_only.iter().map(|id| family_of(id)))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    fams.sort_by_key(|f| (page.families.iter().position(|x| x.id == *f).unwrap_or(usize::MAX), f.to_string()));
    type Section<'r> = (String, Option<String>, Vec<&'r Row>, Vec<&'r figure::Panel>, Vec<&'r str>);
    let mut sections: Vec<Section> = fams
        .into_iter()
        .map(|f| {
            let fam = page.families.iter().find(|x| x.id == f);
            (
                fam.map(|x| x.name.clone()).unwrap_or_else(|| f.to_string()),
                fam.and_then(|x| x.data.clone()),
                main_rows.iter().copied().filter(|r| r.target.family == f).collect(),
                only.iter().copied().filter(|p| family_of(&p.experiment) == f).collect(),
                named_only.iter().copied().filter(|id| family_of(id) == f).collect(),
            )
        })
        .collect();
    if !audit.is_empty() {
        sections.push((page.own_prior.title.clone(), None, audit.clone(), Vec::new(), Vec::new()));
    }
    for (name, data, rows, panels, named) in &sections {
        let _ = write!(s, "\n## {name}\n\n");
        if let Some(d) = data {
            let _ = writeln!(s, "Data: {d}.");
        }
        let mut exps: Vec<&str> = rows
            .iter()
            .map(|r| r.experiment.as_deref().unwrap_or(NONE))
            .chain(panels.iter().map(|p| p.experiment.as_str()))
            .chain(named.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        exps.sort_by_key(|e| exp_key(e));
        for e in exps {
            if let Some(p) = panels.iter().find(|p| p.experiment == e) {
                measured_only_experiment(&mut s, p, &name_of(e), &method_label(e), &data_label(exp_of(e)), null_of(e));
                continue;
            }
            let quantities = extra.get(e).map_or(&[][..], Vec::as_slice);
            if named.contains(&e) {
                named_only_experiment(
                    &mut s,
                    e,
                    &name_of(e),
                    &method_label(e),
                    &data_label(exp_of(e)),
                    null_of(e),
                    quantities,
                );
                continue;
            }
            let mine: Vec<&Row> =
                rows.iter().copied().filter(|r| r.experiment.as_deref().unwrap_or(NONE) == e).collect();
            let conditions = page.experiments.get(e).map(|x| &x.conditions);
            let more = Extra { quantities, panel: panel_of(e), null: null_of(e), conditions };
            experiment(&mut s, e, &name_of(e), &method_label(e), &data_label(exp_of(e)), &mine, recs, &more);
        }
    }

    // Experiments with nothing measured yet.
    let mut idle: Vec<&Experiment> = cfg
        .experiments
        .iter()
        .filter(|e| !rep.rows.iter().any(|r| r.experiment.as_deref() == Some(e.id.as_str()) && r.measured.is_some()))
        .filter(|e| !only.iter().any(|p| p.experiment == e.id))
        .filter(|e| !named_only.contains(&e.id.as_str()))
        .collect();
    idle.sort_by_key(|e| exp_key(&e.id));
    if !idle.is_empty() {
        s.push_str("\n## Not in the tables above\n\n| experiment | what it runs | state |\n|---|---|---|\n");
        for e in idle {
            // `done` without a record that names it: a run whose record is a smoke test's (E4.10).
            let state = if ran.contains(&e.id) || e.status == "done" {
                "run; its values are in its run records"
            } else if e.status == "ready" {
                "ready to run"
            } else {
                "not yet run"
            };
            let named = format!("{} {}", cell(&name_of(&e.id)), tag(&e.id));
            s.push_str(&line([named, cell(&method_label(&e.id)), state.to_string()].into_iter()));
        }
    }

    // Community submissions: apart from the bench's own measurements, after them.
    s.push_str(&crate::submit::pages::markdown(community));

    s.push_str(
        "\n## Sources\n\n\
         - Measured values: `results/<family>/<method>/*.json`, for each quantity the latest full run that has a row \
         for it (the `synaptext report` rules). ± is one standard deviation across the run's seeds, on the value's own \
         scale.\n\
         - Experiment titles and datasets: [pipeline/experiments.toml](pipeline/experiments.toml); family names and \
         method labels: [pipeline/dashboard.toml](pipeline/dashboard.toml).\n\
         - Published values are data the toolkit checks each run against: \
         [pipeline/published/targets.csv](pipeline/published/targets.csv), the run records and \
         [results/index.json](results/index.json). This page shows none of them.\n\
         - Community results: `results/submissions/<family>/<slug>/`, checked by `synaptext check` \
         ([docs/submit.md](docs/submit.md)). They are not among the measured values above.\n",
    );
    s
}

/// An experiment with no published value: a heading as `experiment` writes it, a line with what it runs, its data,
/// held-out units, run and seeds, and one row per quantity the figure draws from its run record
/// (`pipeline/figure.toml`), each with the controls we ran on the same split.
fn measured_only_experiment(
    s: &mut String,
    p: &figure::Panel,
    name: &str,
    label: &str,
    data: &str,
    null: Option<&str>,
) {
    let _ = write!(s, "\n<a id=\"{}\"></a>\n\n### {} {}\n\n", p.experiment, cell(name), tag(&p.experiment));
    let mut facts = Vec::new();
    if !label.is_empty() {
        facts.push(format!("Method: {label}"));
    }
    if !data.is_empty() {
        facts.push(format!("Data: {data}"));
    }
    facts.push(format!("held-out unit: {}", p.held_out()));
    facts.push(format!("{} measured, no published value", p.rows.len()));
    let mut seen = BTreeSet::new();
    let runs: Vec<String> = p
        .rows
        .iter()
        .filter(|r| seen.insert((r.record.as_str(), r.run_id.as_str())))
        .map(|r| format!("[{}](results/{}/{}.json)", r.run_id, r.record, r.run_id))
        .collect();
    facts.push(format!("{}: {}", if runs.len() == 1 { "run" } else { "runs" }, runs.join(", ")));
    if let Some(k) = p.seeds.filter(|k| *k > 1) {
        facts.push(format!("{k} seeds"));
    }
    let _ = writeln!(s, "{}.\n", facts.join(" · "));
    null_line(s, null);
    controls_table(s, &p.rows);
    let linked = p.rows.iter().map(|r| format!("{}/{}", r.record, r.run_id)).collect();
    other_records(s, &p.rows, &linked);
    caveats(s, &p.rows);
}

/// "How the null is built: …" (`null` in pipeline/dashboard.toml).
fn null_line(s: &mut String, null: Option<&str>) {
    if let Some(n) = null {
        let _ = writeln!(s, "How the null is built: {}.\n", n.trim_end_matches('.'));
    }
}

/// An experiment with no published value and no figure panel whose measured values pipeline/dashboard.toml names: a
/// heading, a line with what it runs, its data and the run records the values come from, and the values.
fn named_only_experiment(
    s: &mut String,
    id: &str,
    name: &str,
    label: &str,
    data: &str,
    null: Option<&str>,
    shown: &[Shown],
) {
    let _ = write!(s, "\n<a id=\"{id}\"></a>\n\n### {} {}\n\n", cell(name), tag(id));
    let mut facts = Vec::new();
    if !label.is_empty() {
        facts.push(format!("Method: {label}"));
    }
    if !data.is_empty() {
        facts.push(format!("Data: {data}"));
    }
    facts.push(format!("{} measured, no published value", shown.len()));
    let mut seen = BTreeSet::new();
    let runs: Vec<String> =
        shown.iter().filter(|q| seen.insert(q.run.as_str())).map(|q| format!("[{}]({})", q.run, q.path)).collect();
    facts.push(format!("{}: {}", if runs.len() == 1 { "run" } else { "runs" }, runs.join(", ")));
    let _ = writeln!(s, "{}.\n", facts.join(" · "));
    null_line(s, null);
    quantities_table(s, shown);
}

/// Each distinct `caveat` of the rows (pipeline/figure.toml), once, under their controls.
fn caveats(s: &mut String, rows: &[figure::Row]) {
    let mut seen = BTreeSet::new();
    for c in rows.iter().filter_map(|r| r.caveat.as_deref()).filter(|c| seen.insert(*c)) {
        let _ = writeln!(s, "\nWhat these controls leave open: {c}");
    }
}

/// The run records the rows' values and controls come from that the section's heading does not link (`linked`:
/// "family/method/run_id"), so that every value of the table leads to its record.
fn other_records(s: &mut String, rows: &[figure::Row], linked: &BTreeSet<String>) {
    let mut seen = linked.clone();
    let links: Vec<String> = rows
        .iter()
        .flat_map(|r| r.runs.iter().map(|id| (&r.record, id)).chain(r.control_records.iter().map(|(d, id)| (d, id))))
        .filter(|(dir, id)| seen.insert(format!("{dir}/{id}")))
        .map(|(dir, id)| format!("[{id}](results/{dir}/{id}.json)"))
        .collect();
    if !links.is_empty() {
        let _ = writeln!(s, "\nThis table also reads: {}.", links.join(", "));
    }
}

/// One row per figure row (pipeline/figure.toml): the quantity, its measured value and spread, and every control we
/// ran on the same split, with the number of run records that measured it.
pub(super) fn controls_table(s: &mut String, rows: &[figure::Row]) {
    s.push_str(
        "| task | quantity | metric | held-out unit | measured | ± SD across seeds | our controls on the same split | runs |\n\
         |---|---|---|---|---:|---:|---|---:|\n",
    );
    for r in rows {
        let mut controls = figure::controls_text(r);
        if let Some(t) = r.above_null_text() {
            controls = if controls.is_empty() { t } else { format!("{controls}; {t}") };
        }
        s.push_str(&line(
            [
                r.task_text().to_string(),
                cell(&r.label),
                cell(&r.metric),
                cell(&r.held_out),
                format!("{:.4}", r.measured),
                r.spread.map(|x| format!("{x:.4}")).unwrap_or_else(|| NONE.into()),
                if controls.is_empty() { NONE.to_string() } else { cell(&controls) },
                r.runs.len().max(1).to_string(),
            ]
            .into_iter(),
        ));
    }
    // A re-scored row's values are not in its run record: say where they are.
    let mut seen = std::collections::BTreeSet::new();
    for r in rows {
        if let Some(figure::Rescored { file: f, run }) = r.source.as_ref().filter(|x| seen.insert(x.file.as_str())) {
            let _ = writeln!(s, "\nRe-scored from run {run}'s saved outputs, with no retraining: [{f}]({f}).");
        }
    }
}

/// What an experiment with published values shows beside its rows: the quantities of pipeline/dashboard.toml, and the
/// README figure's rows with every control on the same split.
struct Extra<'a> {
    quantities: &'a [Shown],
    panel: Option<&'a figure::Panel>,
    null: Option<&'a str>,
    /// Condition labels from pipeline/dashboard.toml, by targets.csv's condition.
    conditions: Option<&'a BTreeMap<String, String>>,
}

/// The experiment id as a small tag after its name: the name is the headline, the id the key.
fn tag(id: &str) -> String {
    format!("<sub>{}</sub>", cell(id))
}

/// One experiment: a heading with its display name (the id as a small tag and the anchor), a line with what it runs,
/// its data, held-out units, runs and seeds, one row per measured quantity, then the other quantities of its run
/// record that pipeline/dashboard.toml names, and the README figure's rows with every control on the same split.
#[allow(clippy::too_many_arguments)]
fn experiment(
    s: &mut String,
    id: &str,
    name: &str,
    label: &str,
    data: &str,
    rows: &[&Row],
    recs: &BTreeMap<String, RecordInfo>,
    more: &Extra,
) {
    let _ = write!(s, "\n<a id=\"{id}\"></a>\n\n### {} {}\n\n", cell(name), tag(id));
    let units: Vec<&str> = {
        let mut seen = BTreeSet::new();
        rows.iter().map(|r| r.target.split_unit.as_str()).filter(|u| !u.is_empty() && seen.insert(*u)).collect()
    };
    let runs: BTreeSet<String> = rows.iter().flat_map(|r| run_keys(r)).collect();
    let run_links: Vec<String> = runs
        .iter()
        .map(|k| {
            let id = k.rsplit('/').next().unwrap_or(k);
            match recs.get(k) {
                Some(info) => format!("[{id}]({})", info.path),
                None => format!("`{id}`"),
            }
        })
        .collect();
    let seeds: BTreeSet<usize> =
        runs.iter().filter_map(|k| recs.get(k).and_then(|i| i.seeds)).filter(|n| *n > 1).collect();
    let mut facts = Vec::new();
    if !label.is_empty() {
        facts.push(format!("Method: {label}"));
    }
    if !data.is_empty() {
        facts.push(format!("Data: {data}"));
    }
    if !units.is_empty() {
        facts.push(format!("held-out unit: {}", units.join(", ")));
    }
    let m = rows.iter().filter(|r| r.measured.is_some()).count();
    facts.push(if m == rows.len() {
        format!("{m} measured")
    } else {
        format!("{m} measured, {} not yet run", rows.len() - m)
    });
    if !run_links.is_empty() {
        facts.push(format!("{}: {}", if run_links.len() == 1 { "run" } else { "runs" }, run_links.join(", ")));
    }
    if !seeds.is_empty() {
        facts.push(format!("{} seeds", seeds.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")));
    }
    let _ = writeln!(s, "{}.\n", facts.join(" · "));
    null_line(s, more.null);
    s.push_str(TABLE_HEADER);
    for r in rows {
        let t = &r.target;
        let condition = more.conditions.and_then(|c| c.get(&t.condition)).unwrap_or(&t.condition);
        s.push_str(&line(
            [
                cell(condition),
                cell(&t.metric_key),
                cell(&t.split_unit),
                cell(&t.n),
                if r.measured.is_some() { num(r.measured) } else { "not yet run".to_string() },
                sd(r).map(|x| format!("{x:.4}")).unwrap_or_else(|| NONE.into()),
                r.runs.len().to_string(),
                cell(r.run_id.as_deref().unwrap_or(NONE)),
            ]
            .into_iter(),
        ));
    }
    if !more.quantities.is_empty() {
        s.push_str("\nAlso in the run record:\n\n");
        quantities_table(s, more.quantities);
    }
    if let Some(p) = more.panel {
        s.push_str("\nOur controls on the same split, as the README figure and the detail figure draw them:\n\n");
        controls_table(s, &p.rows);
        other_records(s, &p.rows, &runs);
        caveats(s, &p.rows);
    }
    // The experiment's setup notes (`setup_differences`), without those that cite the paper's numbers.
    let mut seen = BTreeSet::new();
    let all: Vec<&String> = rows.iter().flat_map(|r| &r.setup_differences).filter(|n| seen.insert(*n)).collect();
    let (notes, left_out) = super::site::setup_notes(Some(&serde_json::json!(all)));
    if !notes.is_empty() || left_out > 0 {
        s.push_str("\nSetup:\n\n");
        for n in &notes {
            let _ = writeln!(s, "- {}", n.replace('\n', " "));
        }
        if left_out > 0 {
            let _ = writeln!(
                s,
                "- {left_out} more {} the setup with the paper's; {} in results/index.json.",
                if left_out == 1 { "note compares" } else { "notes compare" },
                if left_out == 1 { "it is" } else { "they are" }
            );
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::figure::{Direction, Kind, NoOutput, Row};

    /// A control that gave no output is a cell entry "no output (0 samples)", never a number.
    #[test]
    fn the_controls_table_says_no_output_for_a_control_without_one() {
        let r = Row {
            label: "mel r".into(),
            metric: "r".into(),
            direction: Direction::Higher,
            held_out: "word".into(),
            task: figure::Task::SpeechReconstruction,
            modality: None,
            paradigm: None,
            primary: None,
            method_url: None,
            test_time: None,
            caveat: None,
            missing: None,
            no_primary: None,
            measured: 0.6,
            spread: Some(0.01),
            controls: vec![(Kind::TimeShifted, -0.04)],
            notes: vec![],
            run_id: "r1".into(),
            record: "fam/m".into(),
            source: None,
            runs: vec!["r1".into()],
            control_records: vec![],
            no_output: vec![NoOutput { kind: Kind::Noise, silent: 3, of: 3 }],
            above_null: None,
        };
        let mut s = String::new();
        super::controls_table(&mut s, std::slice::from_ref(&r));
        let line = s.lines().nth(2).unwrap();
        assert!(line.contains("| time-shifted -0.040 · noise: no output (0 samples) |"), "{line}");
        assert!(!line.contains("noise 0"), "{line}");

        // The records the heading does not link are linked once under the table: older runs of the row, and the
        // records its controls come from.
        let more = Row {
            runs: vec!["r0".into(), "r1".into()],
            control_records: vec![("fam/m_controls".into(), "c1".into())],
            ..r.clone()
        };
        let mut s = String::new();
        super::other_records(&mut s, &[more.clone(), more], &["fam/m/r1".to_string()].into());
        assert_eq!(s, "\nThis table also reads: [r0](results/fam/m/r0.json), [c1](results/fam/m_controls/c1.json).\n");
        let mut s = String::new();
        super::other_records(&mut s, std::slice::from_ref(&r), &["fam/m/r1".to_string()].into());
        assert_eq!(s, "");

        // A caveat two rows share is written once; rows without one write nothing.
        let mut s = String::new();
        super::caveats(&mut s, std::slice::from_ref(&r));
        assert_eq!(s, "");
        let with = Row { caveat: Some("No control tests the word timing.".into()), ..r };
        super::caveats(&mut s, &[with.clone(), with]);
        assert_eq!(s, "\nWhat these controls leave open: No control tests the word timing.\n");
    }

    #[test]
    fn the_page_links_from_the_results_folder() {
        let md = "[r](results/read/m/x.json) [p](docs/protocol.md) [s](#sources) [w](https://example.org/a) \
                  [i](results/) [a](/abs)";
        assert_eq!(
            super::from_results_dir(md),
            "[r](read/m/x.json) [p](../docs/protocol.md) [s](#sources) [w](https://example.org/a) [i](./) [a](/abs)"
        );
    }

    use super::super::testutil::fixture;
    use super::*;

    const EXPS: &str = "[[experiment]]\nid = \"E1.1\"\ntitle = \"H1 split unit\"\nname = \"H1 split unit\"\nfamily = \"fam\"\nenv = \"core\"\n\
        module = \"families.fam.run\"\nprocs = 1\nmethods = [\"m\"]\ntolerance_points = 0.5\nstatus = \"done\"\n\
        finding = \"Inner speech is at chance under every split.\"\n\n\
        [[experiment]]\nid = \"E1.2\"\ntitle = \"H2 windows\"\nname = \"H2 windows\"\nfamily = \"fam\"\nenv = \"core\"\n\
        module = \"families.fam.run\"\nprocs = 1\nmethods = [\"m2\"]\ntolerance_points = 0.5\nstatus = \"done\"\n";

    const PLAN: &str = "## Phase 1: Inner speech\n\n| ID | Experiment | Status |\n|---|---|---|\n\
        | E1.1 | H1 split unit: long text | ✅ done |\n| E1.2 | H2 windows | 🟨 |\n\n\
        ## Phase 2: Reading\n\n| ID | Experiment | Prerequisites / blockers | Status |\n|---|---|---|---|\n\
        | E2.0 | Download ZuCo1, checking md5 | — | 🟨 downloading |\n| E2.1 | GLIM official checkpoint, test only | Needs ZuCo2 | ⛔ |\n";

    /// Two own-prior targets and one published one (`p`), whose published value (0.4321) and gap appear nowhere else.
    const TARGETS: &str = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
        a,fam,m,ds,inner,loso,participant,10 participants,0.2520,own_prior,src,\n\
        b,fam,m2,ds,inner,leaky,window,10 participants,0.9777,own_prior,src,\n\
        p,read,m3,ds,eeg,bleu1,sentence,12 participants,0.4321,paper,Someone 2020 Table 2,\n";

    fn checkout() -> super::super::testutil::Fixture {
        let exps = format!(
            "{EXPS}\n[[experiment]]\nid = \"E2.1\"\ntitle = \"GLIM official checkpoint: test only\"\nname = \"GLIM · checkpoint\"\nfamily = \"read\"\n\
             env = \"core\"\nmodule = \"families.read.run\"\nprocs = 1\nmethods = [\"m3\"]\ntolerance_points = 2\nstatus = \"done\"\n\
             setup_differences = [\"seeds 1, 2 and 3\", \"fewer epochs (paper: 200)\"]\n\n\
             [[experiment]]\nid = \"E2.9\"\ntitle = \"Later decoder: details\"\nname = \"Later decoder · details\"\nfamily = \"read\"\nenv = \"core\"\n\
             module = \"families.read.run\"\nprocs = 1\nmethods = [\"m9\"]\ntolerance_points = 2\nstatus = \"planned\"\n"
        );
        let f = fixture(&exps, &[]);
        let repo = &f.paths.repo;
        std::fs::write(plan::path(repo), PLAN).unwrap();
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(targets::path(repo), TARGETS).unwrap();
        for (fam, m, body) in [
            ("fam", "m", r#"{"run_id":"r1","comparison":[{"target_id":"a","measured":0.2516,"gap_points":-0.04}]}"#),
            ("fam", "m2", r#"{"run_id":"r2","comparison":[{"target_id":"b","measured":0.90,"gap_points":-7.77}]}"#),
            (
                "read",
                "m3",
                r#"{"run_id":"r3","seeds":[1,2,3],"criterion":"within 2 points of 43.21","comparison":[{"target_id":"p","measured":0.3456,"gap_points":-8.65,"seed_sd_points":0.5}]}"#,
            ),
        ] {
            let d = super::super::records::method_dir(repo, fam, m);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("20261204T000000Z-x.json"), body).unwrap();
        }
        std::fs::write(
            repo.join(readme::PAGE),
            "[own_prior]\ntitle = \"Our audit\"\n[[family]]\nid = \"read\"\nname = \"Reading\"\ndata = \"Some corpus\"\n\
             [experiment.\"E2.1\"]\nmethod = \"GLIM, released checkpoint (Someone 2020)\"\n",
        )
        .unwrap();
        f
    }

    /// No "reproduc" in any case and no emoji anywhere on a generated page.
    pub(crate) fn assert_clean_wording(text: &str) {
        assert!(!text.to_lowercase().contains("reproduc"), "{text}");
        let pictographic = regex::Regex::new(r"\p{Extended_Pictographic}").unwrap();
        assert!(!pictographic.is_match(text), "{:?} in {text}", pictographic.find(text).map(|m| m.as_str()));
    }

    /// Nothing of the comparison with published values on the page: no published value, gap, tolerance or state.
    /// "within" alone is allowed, since a null can be built within a session or participant; "within 2 points" is not.
    pub(crate) fn assert_measured_only(md: &str, published: &[&str]) {
        let lower = md.to_lowercase();
        for word in ["tolerance", "gap", "outside", "verdict", "| published", "published vs"] {
            assert!(!lower.contains(word), "the page contains {word:?}:\n{md}");
        }
        let state = regex::Regex::new(r"within \d").unwrap();
        assert!(!state.is_match(&lower), "the page contains {:?}:\n{md}", state.find(&lower).map(|m| m.as_str()));
        for v in published {
            assert!(!md.contains(v), "the page contains the published value {v}:\n{md}");
        }
    }

    /// The guard lets a null be described "within session" but still catches every tolerance state.
    #[test]
    fn the_measured_only_guard_catches_tolerance_states_but_not_a_null_within_a_session() {
        assert_measured_only("How the null is built: labels permuted within session (1000 permutations).", &[]);
        for page in [
            "| E2.1 | 0.35 | within tolerance |",
            "| E2.1 | 0.35 | Outside tolerance |",
            "| E2.1 | 0.35 | within 2 points of the paper |",
            "| E2.1 | 0.35 | Within 12 points |",
        ] {
            let caught = std::panic::catch_unwind(|| assert_measured_only(page, &[])).is_err();
            assert!(caught, "the guard let through {page:?}");
        }
    }

    /// A condition label from pipeline/dashboard.toml replaces the condition id in the row's first cell.
    #[test]
    fn a_condition_label_names_what_the_row_measures() {
        let f = checkout();
        let repo = &f.paths.repo;
        let page = std::fs::read_to_string(repo.join(readme::PAGE)).unwrap().replace(
            "method = \"GLIM, released checkpoint (Someone 2020)\"\n",
            "method = \"GLIM, released checkpoint (Someone 2020)\"\n\
             conditions = { eeg = \"EEG input: split A minus split B (a difference)\" }\n",
        );
        std::fs::write(repo.join(readme::PAGE), page).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(path(repo)).unwrap();
        assert!(
            md.contains(
                "| EEG input: split A minus split B (a difference) | bleu1 | sentence | 12 participants | 0.3456 |"
            ),
            "{md}"
        );
        assert!(!md.contains("| eeg | bleu1 |"), "{md}");
    }

    #[test]
    fn renders_measured_values_by_family_and_experiment_and_nothing_published() {
        let f = checkout();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(path(&f.paths.repo)).unwrap();
        assert!(md.starts_with("# Results\n"), "{md}");
        // Counts of what was run (docs/protocol.md §1), our audit on its own line.
        assert!(md.contains("- **Measured:** 1 experiment, 1 quantity: 1 measured, 0 not yet run; 1 run.\n"), "{md}");
        assert!(
            md.contains("- **Our audit:** 2 experiments, 2 quantities: 2 measured, 0 not yet run; 2 runs.\n"),
            "{md}"
        );
        // Families as sections with their data, experiments with their method label, run link and seeds.
        assert!(md.contains("\n## Reading\n\nData: Some corpus.\n"), "{md}");
        // The display name is the heading; the id is a small tag and the anchor.
        assert!(md.contains("\n<a id=\"E2.1\"></a>\n\n### GLIM · checkpoint <sub>E2.1</sub>\n"), "{md}");
        assert!(!md.contains("### E2.1"), "{md}");
        assert!(md.contains("Method: GLIM, released checkpoint (Someone 2020) · "), "{md}");
        assert!(
            md.contains(
                "held-out unit: sentence · 1 measured · run: [r3](read/m3/20261204T000000Z-x.json) · 3 seeds.\n"
            ),
            "{md}"
        );
        assert!(md.contains("| eeg | bleu1 | sentence | 12 participants | 0.3456 | 0.0050 | 1 | r3 |"), "{md}");
        // Setup notes, without the one that cites the paper's numbers.
        assert!(
            md.contains("\nSetup:\n\n- seeds 1, 2 and 3\n- 1 more note compares the setup with the paper's; it is in results/index.json.\n"),
            "{md}"
        );
        assert!(
            md.contains("\n## Our audit\n")
                && md.contains("| inner | leaky | window | 10 participants | 0.9 | — | 1 | r2 |"),
            "{md}"
        );
        // The audit comes after the families of published methods.
        assert!(md.find("## Reading").unwrap() < md.find("## Our audit").unwrap());
        // Experiments with nothing measured are listed; no plan, phases or roles.
        assert!(md.contains("| Later decoder · details <sub>E2.9</sub> | Later decoder | not yet run |"), "{md}");
        // An experiment whose method has a record but no row in the index is run, whatever experiments.toml says.
        let d = super::super::records::method_dir(&f.paths.repo, "read", "m9");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("20261205T000000Z-y.json"), r#"{"run_id":"r9"}"#).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md2 = std::fs::read_to_string(path(&f.paths.repo)).unwrap();
        assert!(
            md2.contains(
                "| Later decoder · details <sub>E2.9</sub> | Later decoder | run; its values are in its run records |"
            ),
            "{md2}"
        );
        assert!(!md.contains("Phase") && !md.contains("Board") && !md.contains("Needs attention"), "{md}");
        assert_measured_only(&md, &["0.4321", "43.21", "8.65", "0.2520", "0.9777", "7.77"]);
        assert_clean_wording(&md);
    }

    #[test]
    fn the_plan_and_the_runnable_list_are_compared() {
        let f = checkout();
        let phases = plan::load(&plan::path(&f.paths.repo)).unwrap();
        let m = mismatches(&phases, &f.cfg.experiments);
        assert!(
            m.contains(
                &"E1.2: pipeline/experiments.toml says `done`, docs/experiments.md says in progress".to_string()
            ),
            "{m:?}"
        );
        assert!(
            m.contains(&"E2.9 is in pipeline/experiments.toml but not in docs/experiments.md".to_string()),
            "{m:?}"
        );
    }

    #[test]
    fn check_fails_while_a_comparison_cannot_be_judged() {
        // Each CLI-only state makes `--check` fail even on a page that is up to date; `synaptext dashboard` still writes
        // the page. Stale: the row was compared against another published value and has no `measured`. No
        // comparison row: the method's record has no row for the target. No tolerance: no experiment gives one.
        let cases: [(&str, &str, &str); 3] = [
            (
                "stale",
                r#"{"run_id":"r1","comparison":[{"target_id":"a","published":0.30,"gap_points":-4.84}]}"#,
                "stale (a)",
            ),
            (
                "no_comparison_row",
                r#"{"run_id":"r1","comparison":[{"target_id":"zz","measured":0.25}]}"#,
                "no comparison row (a)",
            ),
            ("no_tolerance", "", "no tolerance (b)"),
        ];
        for (name, record, want) in cases {
            let f = checkout();
            let repo = &f.paths.repo;
            if record.is_empty() {
                let toml = repo.join("pipeline/experiments.toml");
                let exps = std::fs::read_to_string(&toml)
                    .unwrap()
                    .replace("methods = [\"m2\"]\ntolerance_points = 0.5", "methods = [\"m2\"]");
                std::fs::write(&toml, exps).unwrap();
            } else {
                let d = super::super::records::method_dir(repo, "fam", "m");
                std::fs::write(d.join("20261204T000000Z-x.json"), record).unwrap();
            }
            let cfg = crate::config::Config::load(&f.paths).unwrap();
            let rep = verdict::build(repo, &cfg.experiments, &targets::load(&targets::path(repo)).unwrap()).unwrap();
            assert!(rep.rows.iter().any(|r| r.state.id() == name), "{name}: {:?}", rep.rows);
            cmd_dashboard(&f.paths, &cfg, None, false).unwrap();
            let e = cmd_dashboard(&f.paths, &cfg, None, true).unwrap_err().to_string();
            assert!(e.contains("1 comparison cannot be judged yet") && e.contains(want), "{name}: {e}");
        }
        // With every comparison within or outside tolerance or not yet run, the same check passes.
        let f = checkout();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    #[test]
    fn check_passes_on_a_fresh_page_and_fails_on_a_stale_one() {
        let f = checkout();
        assert!(cmd_dashboard(&f.paths, &f.cfg, None, true).is_err(), "no page yet");
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        // The plan is not on the page: a status change leaves it current.
        std::fs::write(plan::path(&f.paths.repo), PLAN.replace("| 🟨 |", "| ✅ |")).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        // What the page shows is: a family's name.
        let page = f.paths.repo.join(readme::PAGE);
        let text = std::fs::read_to_string(&page).unwrap().replace("name = \"Reading\"", "name = \"Reading EEG\"");
        std::fs::write(&page, text).unwrap();
        let e = cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap_err().to_string();
        assert!(e.contains("results/README.md is out of date"), "{e}");
    }

    #[test]
    fn dashboard_writes_the_results_index_and_check_fails_when_it_is_stale() {
        let f = checkout();
        let repo = &f.paths.repo;
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let j: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(index::json_path(repo)).unwrap()).unwrap();
        assert_eq!(j["rows"].as_array().unwrap().len(), 3);
        assert!(std::fs::read_to_string(index::csv_path(repo)).unwrap().starts_with("target_id,family,experiment,"));
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        std::fs::remove_file(index::csv_path(repo)).unwrap();
        let e = cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap_err().to_string();
        assert!(e.contains("index.csv out of date"), "{e}");
        // --out writes the page elsewhere and leaves the index alone.
        let other = repo.join("other.md");
        cmd_dashboard(&f.paths, &f.cfg, Some(&other), false).unwrap();
        assert!(!index::csv_path(repo).exists());
    }

    #[test]
    fn same_inputs_give_the_same_bytes() {
        let f = checkout();
        let rep =
            verdict::build(&f.paths.repo, &f.cfg.experiments, &targets::load(&targets::path(&f.paths.repo)).unwrap())
                .unwrap();
        let page = readme::Page::load(&f.paths.repo).unwrap();
        let recs = record_infos(&f.paths.repo, &rep).unwrap();
        let ran = experiments_with_records(&f.paths.repo, &f.cfg.experiments).unwrap();
        assert_eq!(
            render(&f.cfg, &rep, &page, &recs, &ran, None, &[], &BTreeMap::new()),
            render(&f.cfg, &rep, &page, &recs, &ran, None, &[], &BTreeMap::new())
        );
    }

    /// A quantity pipeline/dashboard.toml names is read from the experiment's latest run record and shown beside its
    /// rows, in points when asked; one whose pointer does not resolve fails the page.
    #[test]
    fn quantities_of_dashboard_toml_are_read_from_the_latest_record() {
        let f = checkout();
        let repo = &f.paths.repo;
        let d = super::super::records::method_dir(repo, "read", "m3");
        std::fs::write(
            d.join("20261204T000000Z-x.json"),
            r#"{"run_id":"r3","seeds":[1,2,3],"summary":{"drop":{"bleu1":-0.0097},"tf":{"bleu1":0.0046}},
                "comparison":[{"target_id":"p","measured":0.3456,"gap_points":-8.65,"seed_sd_points":0.5}]}"#,
        )
        .unwrap();
        let page = std::fs::read_to_string(repo.join(readme::PAGE)).unwrap()
            + "[[experiment.\"E2.1\".quantity]]\nlabel = \"BART drop\"\nat = \"/summary/drop/bleu1\"\nscale = \"points\"\n\
               [[experiment.\"E2.1\".quantity]]\nlabel = \"tf\"\nat = \"/summary/tf/bleu1\"\n";
        std::fs::write(repo.join(readme::PAGE), &page).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(path(repo)).unwrap();
        assert!(
            md.contains(
                "\nAlso in the run record:\n\n| quantity | measured | run |\n|---|---:|---|\n\
                         | BART drop | \u{2212}0.97 points | r3 |\n| tf | 0.0046 | r3 |\n"
            ),
            "{md}"
        );
        std::fs::write(repo.join(readme::PAGE), page.replace("/summary/tf/bleu1", "/summary/tf/bleu9")).unwrap();
        let e = format!("{:#}", cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap_err());
        assert!(e.contains("/summary/tf/bleu9 is not a number in results/read/m3/20261204T000000Z-x.json"), "{e}");
        // The latest record is that of the latest run: a re-score of an older run, written later, does not replace it;
        // a re-score of the latest run does.
        std::fs::write(repo.join(readme::PAGE), &page).unwrap();
        let shown = |from: &str| {
            let r = format!(
                r#"{{"run_id":"r4","rescored_from":"{from}","summary":{{"drop":{{"bleu1":0.5}},"tf":{{"bleu1":0.0057}}}}}}"#
            );
            std::fs::write(d.join("20261209T000000Z-y.json"), r).unwrap();
            cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
            std::fs::read_to_string(path(repo)).unwrap()
        };
        assert!(shown("20261201T000000Z-w").contains("| tf | 0.0046 | r3 |"));
        assert!(shown("20261204T000000Z-x").contains("| tf | 0.0057 | r4 |"));
    }

    /// Python writes a bare NaN for a value that is not finite; the page reads the record as `check` and `report` do.
    #[test]
    fn a_record_with_a_bare_nan_is_read() {
        let f = checkout();
        let repo = &f.paths.repo;
        let d = super::super::records::method_dir(repo, "read", "m3");
        std::fs::write(
            d.join("20261204T000000Z-x.json"),
            r#"{"run_id":"r3","probe":NaN,"summary":{"tf":{"bleu1":0.0046,"p":NaN}},
                "comparison":[{"target_id":"p","measured":0.3456,"gap_points":-8.65}]}"#,
        )
        .unwrap();
        let page = std::fs::read_to_string(repo.join(readme::PAGE)).unwrap()
            + "[[experiment.\"E2.1\".quantity]]\nlabel = \"tf\"\nat = \"/summary/tf/bleu1\"\n";
        std::fs::write(repo.join(readme::PAGE), &page).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(path(repo)).unwrap();
        assert!(md.contains("| tf | 0.0046 | r3 |\n") && md.contains("0.3456"), "{md}");
        // A named value that is NaN is a missing value: the message names it.
        std::fs::write(repo.join(readme::PAGE), page.replace("/summary/tf/bleu1", "/summary/tf/p")).unwrap();
        let e = format!("{:#}", cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap_err());
        assert!(e.contains("/summary/tf/p is not a number in results/read/m3/20261204T000000Z-x.json"), "{e}");
    }

    #[test]
    fn named_values_of_an_experiment_without_rows_get_a_section_with_bounds_and_its_null() {
        let f = checkout();
        let repo = &f.paths.repo;
        let d = super::super::records::method_dir(repo, "read", "m9");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("20261205T000000Z-ctl-s1.json"), r#"{"run_id":"c1","S1":{"z":2.04}}"#).unwrap();
        std::fs::write(d.join("20261206T000000Z-ctl-s1-seed1.json"), r#"{"run_id":"c2","S1":{"z":0.5}}"#).unwrap();
        let page = std::fs::read_to_string(repo.join(readme::PAGE)).unwrap()
            + "null = \"labels permuted within session (1000 permutations)\"\n\
               [[experiment.\"E2.9\".quantity]]\nlabel = \"S1 · seed 0 · z\"\nat = \"/S1/z\"\ntag = \"ctl-s1\"\nbelow = 2.0\n\
               [[experiment.\"E2.9\".quantity]]\nlabel = \"S1 · seed 1 · z\"\nat = \"/S1/z\"\n";
        std::fs::write(repo.join(readme::PAGE), &page).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(path(repo)).unwrap();
        assert!(md.contains("How the null is built: labels permuted within session (1000 permutations).\n"), "{md}");
        assert!(md.contains("\n<a id=\"E2.9\"></a>\n\n### Later decoder · details <sub>E2.9</sub>\n"), "{md}");
        assert!(
            md.contains("2 measured, no published value · runs: [c1](read/m9/20261205T000000Z-ctl-s1.json), "),
            "{md}"
        );
        // The tag picks seed 0's record; the untagged quantity reads the latest.
        assert!(md.contains("| S1 · seed 0 · z | 2.0400 | below 2: not held | c1 |\n"), "{md}");
        assert!(md.contains(&format!("| S1 · seed 1 · z | 0.5000 | {NONE} | c2 |\n")), "{md}");
        assert!(md.contains("\n1 of 1 values with a preregistered bound are at or above it.\n"), "{md}");
        assert!(!md.contains("| Later decoder · details <sub>E2.9</sub> |"), "{md}");
        assert_measured_only(&md, &["43.21"]);
        // A tag no record has is an error.
        std::fs::write(repo.join(readme::PAGE), page.replace("tag = \"ctl-s1\"", "tag = \"ctl-s7\"")).unwrap();
        let e = format!("{:#}", cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap_err());
        assert!(e.contains("no record of the experiment ends in -ctl-s7.json"), "{e}");
    }

    #[test]
    fn points_are_signed_with_a_minus_sign() {
        assert_eq!(points(0.004610717), "0.46 points");
        assert_eq!(points(-0.0096741), "\u{2212}0.97 points");
        assert_eq!(points(-0.00001), "0.00 points");
    }
}
