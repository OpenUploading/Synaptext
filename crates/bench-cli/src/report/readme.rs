//! The results section of README.md, written by `synaptext dashboard`.
//!
//! The section sits between `<!-- results:start -->` and `<!-- results:end -->` and shows only our own measured
//! values (docs/protocol.md §1): the results figure (`figure`: a text SVG, light and dark, written with the section
//! from `pipeline/figure.toml` and the records: one headline value per experiment against its strongest control), one
//! sentence on how to read it, one line linking to the detail figure (every quantity, every control), the same
//! values as a collapsed table (measured quantity, metric and direction, measured value, our controls, held-out unit,
//! runs), and one line linking
//! to the full results and records (results/README.md, the index, the results site). No published value, gap, tolerance, state or count of
//! comparisons appears in it. The section and the figure come from the same inputs as results/README.md, so
//! `synaptext dashboard --check` can tell when either is out of date. A README without the markers is left alone, and
//! gets no figure.

use super::figure;
use super::markdown::{cell, NONE};
use super::plan::Phase;
use super::verdict::Report;
use crate::config::{Dataset, Experiment};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};

pub const START: &str = "<!-- results:start -->";
pub const END: &str = "<!-- results:end -->";
/// How the results surfaces present the comparisons (the site's address, the title of our own earlier values, family
/// and experiment names), relative to the repository root.
pub const PAGE: &str = "pipeline/dashboard.toml";
/// The `kind` of a comparison with our own earlier values rather than with a published paper.
pub const OWN_PRIOR: &str = "own_prior";

pub fn path(repo: &Path) -> PathBuf {
    repo.join("README.md")
}

/// README.md with its results section as `synaptext dashboard` would write it, when it has one, and the figure the
/// section shows.
pub fn outputs(
    repo: &Path,
    phases: &[Phase],
    experiments: &[Experiment],
    datasets: &BTreeMap<String, Dataset>,
    rep: &Report,
) -> Result<Vec<(PathBuf, String)>> {
    let page = Page::load(repo)?;
    let readme = path(repo);
    let mut out = Vec::new();
    if let Ok(text) = std::fs::read_to_string(&readme) {
        if text.contains(START) || text.contains(END) {
            let fig = figure::Figure::load(repo, phases, experiments, datasets, rep)?;
            let published = super::published::load(repo)?;
            if let Some(new) = splice(&text, &block(fig.as_ref(), &page, published.as_ref()))? {
                out.push((readme, new));
                if let Some(f) = &fig {
                    out.extend(figure::outputs(repo, f));
                }
            }
        }
    }
    Ok(out)
}

/// `pipeline/dashboard.toml`: the results site's address, how the comparisons with our own earlier values are
/// titled, and the names the site gives families and experiments. Every part is optional.
#[derive(Debug, Default)]
pub struct Page {
    pub site: Option<Site>,
    pub own_prior: OwnPrior,
    /// Families in the site's order.
    pub families: Vec<Family>,
    /// By experiment id.
    pub experiments: BTreeMap<String, ExperimentName>,
}

/// The `[site]` table: where the results site is served, and the repository it links records and docs in.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    pub url: String,
    pub repository: String,
}

/// One `[[family]]`: its id (a directory under families/ and results/), its name, and the data its experiments use.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Family {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub data: Option<String>,
}

/// One `[experiment."<id>"]`: what the experiment runs, as the site's group header shows it, and, for an experiment
/// that is in the plan (docs/experiments.md) but not yet in pipeline/experiments.toml, its display name. At least one.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentName {
    #[serde(default)]
    pub method: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    /// Measured quantities results/README.md shows from the experiment's latest run record, beside its rows: values
    /// that have no published value and are not a figure row (E2.5's drops between two splits).
    #[serde(default, rename = "quantity")]
    pub quantities: Vec<Quantity>,
    /// How the experiment's null is built, one line: results/README.md prints it under the experiment's heading.
    #[serde(default)]
    pub null: Option<String>,
    /// What results/README.md writes in the condition cell of the experiment's rows, by the condition as
    /// pipeline/published/targets.csv names it, for a condition id that does not say what it measures (E2.5's
    /// `wang_drop_tf` is a difference between two splits, not a score).
    #[serde(default)]
    pub conditions: BTreeMap<String, String>,
}

/// One `[[experiment."<id>".quantity]]`: a label, a JSON pointer into the experiment's latest run record (RFC 6901),
/// and the scale it is shown on: "value" (as the record has it, 4 decimals) or "points" (100 times it, 2 decimals,
/// signed). A pointer that does not resolve to a number is an error, so `synaptext dashboard --check` fails.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quantity {
    pub label: String,
    pub at: String,
    #[serde(default = "Quantity::value_scale")]
    pub scale: String,
    /// Read the latest record of the experiment whose file name ends in `-<tag>.json`, not its latest record.
    #[serde(default)]
    pub tag: Option<String>,
    /// A control's preregistered bound: the value is expected below it. The page says, per value, whether it held.
    #[serde(default)]
    pub below: Option<f64>,
}

impl Quantity {
    fn value_scale() -> String {
        "value".into()
    }
}

/// The `[own_prior]` table: the title of the comparisons with our own earlier values, a sentence that says what they
/// are compared with, and where those values come from.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OwnPrior {
    pub title: String,
    pub note: Option<String>,
    pub source: Option<String>,
}

impl Default for OwnPrior {
    fn default() -> Self {
        OwnPrior { title: "Comparisons with our own earlier values".into(), note: None, source: None }
    }
}

impl Page {
    /// The defaults when the file is absent.
    pub fn load(repo: &Path) -> Result<Page> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct File {
            site: Option<Site>,
            own_prior: Option<OwnPrior>,
            #[serde(default)]
            family: Vec<Family>,
            #[serde(default)]
            experiment: BTreeMap<String, ExperimentName>,
        }
        let p = repo.join(PAGE);
        let Ok(text) = std::fs::read_to_string(&p) else { return Ok(Page::default()) };
        let f = toml::from_str::<File>(&text).with_context(|| format!("reading {}", p.display()))?;
        let one_address =
            |u: &str| u.starts_with("https://") && !u.contains(char::is_whitespace) && !u.contains(['>', ')']);
        if let Some(s) = &f.site {
            if !one_address(&s.url) || !one_address(&s.repository) {
                bail!("{}: [site] url and repository must each be one https:// address", p.display());
            }
        }
        let one_line = |x: &str| !x.trim().is_empty() && !x.contains(['\n', '\r', '|']);
        if let Some(o) = &f.own_prior {
            if !one_line(&o.title)
                || !o.note.as_deref().is_none_or(one_line)
                || !o.source.as_deref().is_none_or(one_line)
            {
                bail!("{}: [own_prior] title, note and source must each be one line of text without '|'", p.display());
            }
        }
        let mut seen = BTreeSet::new();
        for fam in &f.family {
            if !seen.insert(fam.id.as_str())
                || !one_line(&fam.id)
                || !one_line(&fam.name)
                || !fam.data.as_deref().is_none_or(one_line)
            {
                bail!(
                    "{}: each [[family]] needs a unique id and a name, each one line of text without '|'",
                    p.display()
                );
            }
        }
        if let Some((id, _)) = f.experiment.iter().find(|(id, e)| {
            !one_line(id)
                || (e.method.is_none() && e.name.is_none() && e.null.is_none() && e.quantities.is_empty())
                || !e.method.as_deref().is_none_or(one_line)
                || !e.name.as_deref().is_none_or(one_line)
                || !e.null.as_deref().is_none_or(one_line)
        }) {
            bail!(
                "{}: [experiment.\"{id}\"] needs a method, a name, a null or a quantity; method, name and null are \
                 each one line of text without '|'",
                p.display()
            );
        }
        for (id, e) in &f.experiment {
            if let Some(q) = e.quantities.iter().find(|q| {
                !one_line(&q.label)
                    || !q.at.starts_with('/')
                    || !matches!(q.scale.as_str(), "value" | "points")
                    || !q.tag.as_deref().is_none_or(|t| one_line(t) && !t.contains('/'))
                    || !q.below.is_none_or(f64::is_finite)
            }) {
                bail!(
                    "{}: [[experiment.\"{id}\".quantity]] {:?} needs a one-line label, a JSON pointer starting with \
                     '/' in `at`, a scale of \"value\" or \"points\", and, when given, a one-line tag without '/' and \
                     a finite `below`",
                    p.display(),
                    q.label
                );
            }
        }
        Ok(Page {
            site: f.site,
            own_prior: f.own_prior.unwrap_or_default(),
            families: f.family,
            experiments: f.experiment,
        })
    }
}

/// `readme` with the text between the markers replaced by `block`; None when it has no markers. Exactly one of
/// each, start before end, or it is an error (the section would otherwise be written in the wrong place).
pub fn splice(readme: &str, block: &str) -> Result<Option<String>> {
    splice_between(readme, START, END, "README.md", block)
}

/// `text` (the file `file`) with the text between `start` and `end` replaced by `block`; None when it has neither
/// marker. Exactly one of each, start before end, or it is an error.
pub fn splice_between(text: &str, start: &str, end: &str, file: &str, block: &str) -> Result<Option<String>> {
    let (starts, ends) = (text.matches(start).count(), text.matches(end).count());
    if starts == 0 && ends == 0 {
        return Ok(None);
    }
    let (Some(a), Some(b)) = (text.find(start), text.find(end)) else {
        bail!("{file} has {starts} `{start}` and {ends} `{end}`; it needs one of each");
    };
    if starts != 1 || ends != 1 || b < a {
        bail!("{file} needs exactly one `{start}` followed by one `{end}` ({starts} and {ends} found)");
    }
    Ok(Some(format!("{}{start}\n{block}{end}{}", &text[..a], &text[b + end.len()..])))
}

/// The section's Markdown (without the markers): the figure, one sentence on how to read it, the same values as a
/// collapsed table, and one line linking to the full results and records. Our measured values only (docs/protocol.md
/// §1): no published value, gap or tolerance appears here.
pub fn block(fig: Option<&figure::Figure>, page: &Page, published: Option<&super::published::Exception>) -> String {
    let mut s = String::new();
    s.push_str(
        "<!-- Generated by `synaptext dashboard` from pipeline/figure.toml, results/, pipeline/experiments.toml, \
         pipeline/datasets/, docs/experiments.md and pipeline/dashboard.toml; do not edit by hand. -->\n\n",
    );
    match fig.filter(|f| f.rows().next().is_some()) {
        None => s.push_str("No measured values yet.\n\n"),
        Some(f) => {
            let _ = writeln!(
                s,
                "<picture>\n  <source media=\"(prefers-color-scheme: dark)\" srcset=\"{}\">\n  \
                 <img alt=\"One headline measured value per experiment, grouped by family, each against the \
                 strongest control we ran on the same split, with the difference; every control is in the detail \
                 figure and the table below.\" src=\"{}\">\n</picture>\n",
                figure::DARK,
                figure::LIGHT
            );
            let _ = write!(
                s,
                "Each row is one experiment's headline value (the dot) against the strongest of the controls we ran \
                 on the same split (the ring): the highest of chance, a permutation null, a prediction made without \
                 the recording (a constant, a random test reference), and the model given noise, zero, shuffled or \
                 another recording's input or trained on noise or a synthetic signal, so the ring is the best score with the brain signal \
                 removed or scrambled. The number at the right is the dot minus the ring. The rows use different \
                 metrics, so their differences do not compare with each other. All rows share one axis, {}, higher \
                 is better.",
                figure::axis_words(figure::headline_axis(f).0)
            );
            for p in f.families.iter().flat_map(|x| &x.panels) {
                if let (Some(r), Some(t)) = (p.headline_row(), p.headline_row().and_then(figure::Row::above_null_text))
                {
                    if let Some((k, x)) = figure::strongest(r) {
                        let _ = write!(
                            s,
                            " {}, {}: {} against the {} control; {t}.",
                            p.name,
                            r.label,
                            figure::signed(r.measured - x),
                            k.word()
                        );
                    }
                }
            }
            s.push_str("\n\n");
            let _ = writeln!(
                s,
                "Every measured quantity with its controls: [the detail figure]({}).\n",
                figure::DETAIL_LIGHT
            );
            s.push_str("<details>\n<summary>The same values as tables, by signal, paradigm and task</summary>\n\n");
            grouped_tables(&mut s, f);
            s.push_str("</details>\n\n");
        }
    }
    s.push_str(
        "Every experiment run, with its runs and records: [results/README.md](results/README.md) · the data table of \
         every record: [results/index.csv](results/index.csv)",
    );
    if let Some(site) = &page.site {
        let _ = write!(s, " · [results site]({})", site.url);
    }
    s.push_str(".\n");
    if let Some(e) = published {
        s.push('\n');
        s.push_str(&super::published::block(e));
    }
    s
}

/// What a timing-only control among the "Other controls" tests, below the tables that show one.
const TIMING_ONLY: &str =
    "**timing-only**, among the other controls: the same model trained and tested on a synthetic signal without brain \
     activity that keeps the word timing its overlapping input windows show. A score that is not above it does not show \
     that the words were decoded from brain activity, and does not show that they were not. \"timing-only not yet run\" marks a row that needs this control and \
     does not have it.\n\n";

/// One table per group (signal · paradigm · task), invasive signals and produced speech first, rows in plan order.
/// The group's primary control type is named once above its table when every row shares it; each row shows that
/// control's value and the difference from it (measured minus control, before rounding), or N/A and the run that is
/// missing; its other controls follow. Then the control types the tables use, and how each is made.
fn grouped_tables(s: &mut String, f: &figure::Figure) {
    let rows: Vec<(&figure::Panel, &figure::Row)> = f.rows().collect();
    let mut groups: Vec<_> = rows.iter().map(|(_, r)| r.group()).collect();
    groups.sort_by_key(|(m, p, t)| (m.is_none(), *m, p.is_none(), *p, *t));
    groups.dedup();
    let mut used = BTreeSet::new();
    for g in groups {
        let in_group: Vec<&(&figure::Panel, &figure::Row)> = rows.iter().filter(|(_, r)| r.group() == g).collect();
        let types: BTreeSet<_> = in_group.iter().filter_map(|(_, r)| r.primary.map(|(t, _)| t)).collect();
        used.extend(types.iter().copied());
        let name = [g.0.map(figure::Modality::text), g.1.map(figure::Paradigm::text), Some(g.2.text())]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join(" · ");
        let shared = (types.len() == 1 && in_group.iter().all(|(_, r)| r.primary.is_some()))
            .then(|| types.iter().next().map(|t| t.text()))
            .flatten();
        match shared {
            Some(t) => {
                let _ = writeln!(s, "**{name}** · primary control: {t}\n");
            }
            None => {
                let _ = writeln!(s, "**{name}**\n");
            }
        }
        s.push_str(
            "| Experiment | Measured quantity | Metric | Measured | Primary control | Difference | Other controls \
             | Held out | Test-time information | Method · source | Runs |\n\
             |---|---|---|---:|---|---:|---|---|---|---|---:|\n",
        );
        for (p, r) in in_group {
            let id = match p.phase {
                Some(_) => format!("[{}](results/README.md#{})", cell(&p.name), p.experiment),
                None => cell(&p.name),
            };
            let (control, diff) = match (r.primary, r.primary_value()) {
                (Some((t, _)), Some(x)) => {
                    let v = format!(
                        "{}{}",
                        if shared.is_some() { String::new() } else { format!("{}: ", t.text()) },
                        figure::value(x)
                    );
                    (v, figure::signed(r.measured - x))
                }
                (Some((t, k)), None) => {
                    let why = match &r.no_primary {
                        Some(why) => cell(why),
                        None => format!("no {} run ({}) for this row", t.text(), k.word()),
                    };
                    (format!("N/A: {why}"), "N/A".into())
                }
                (None, _) => (NONE.to_string(), NONE.to_string()),
            };
            let primary_kind = r.primary.map(|(_, k)| k);
            let mut other = figure::controls_text_except(r, primary_kind);
            if let Some(t) = r.above_null_text() {
                other = if other.is_empty() { t } else { format!("{other}; {t}") };
            }
            let mut sources = Vec::new();
            if let Some(u) = &r.method_url {
                sources.push(format!("[method]({u})"));
            }
            sources.push(match &r.source {
                Some(s) => format!("[re-score]({}) of [{}](results/{}/{}.json)", s.file, s.run, r.record, s.run),
                None => format!("[{}](results/{}/{}.json)", r.run_id, r.record, r.run_id),
            });
            let _ = writeln!(
                s,
                "| {id} | {} | {} ({}) | {} | {} | {} | {} | {} | {} | {} | {} |",
                cell(&r.label),
                cell(&r.metric),
                r.direction.text(),
                figure::measured_text(r),
                cell(&control),
                diff,
                if other.is_empty() { NONE.to_string() } else { cell(&other) },
                cell(&r.held_out),
                r.test_time.as_deref().map_or_else(|| NONE.to_string(), cell),
                sources.join(" · "),
                r.runs.len().max(1),
            );
        }
        s.push('\n');
    }
    if !used.is_empty() {
        s.push_str(
            "Primary controls: one per benchmark, split, input condition and scoring protocol, fixed in \
             pipeline/figure.toml. The difference is the measured value minus the control's, before rounding: \
             positive favours the model where higher is better, negative where lower is better (WER).\n\n\
             | Control type | How it is made | What the difference tests |\n|---|---|---|\n",
        );
        for t in used {
            let (how, what) = t.procedure();
            let _ = writeln!(s, "| {} | {how} | {what} |", t.text());
        }
        s.push('\n');
        if let Some(t) = figure::shuffled_text(f) {
            let _ = writeln!(s, "{t}\n");
        }
        let timing = figure::Kind::TimingOnly;
        if rows.iter().any(|(_, r)| r.missing == Some(timing) || r.controls.iter().any(|(k, _)| *k == timing)) {
            s.push_str(TIMING_ONLY);
        }
    }
}

/// A dataset's name: its description up to the first " (", ", " or ": ". "ZuCo 1.0 (Hollenstein et al. 2018), OSF
/// q3zws: ..." -> "ZuCo 1.0".
/// The display names of an experiment's datasets, in order, each once: two dataset entries of one study (E9.3's
/// recordings and its electrode file) share a name.
pub fn dataset_names(ids: &[String], datasets: &BTreeMap<String, Dataset>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    ids.iter()
        .map(|d| datasets.get(d).map_or_else(|| d.clone(), dataset_name))
        .filter(|n| seen.insert(n.clone()))
        .collect()
}

pub fn dataset_name(d: &Dataset) -> String {
    let desc = d.description.trim();
    let cut = [" (", ", ", ": "].iter().filter_map(|sep| desc.find(sep)).min().unwrap_or(desc.len());
    let name = desc[..cut].trim();
    if name.is_empty() || name.starts_with('(') {
        d.name.clone()
    } else {
        name.to_string()
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The report's rows by experiment, in plan order.

/// A title short enough for a table row: the part before the first colon, without parentheticals, up to the
/// first ", ". "EEG-To-Text (Wang & Ji) on ZuCo1 SR+NR+TSR: TF/AR x ..." -> "EEG-To-Text on ZuCo1 SR+NR+TSR".
pub fn short_title(title: &str) -> String {
    let head = title.split(':').next().unwrap_or(title);
    let mut out = String::new();
    let mut depth = 0usize;
    for c in head.chars() {
        match c {
            '(' => depth += 1,
            ')' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    let first = out.split(", ").next().unwrap_or(&out);
    first.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::super::dashboard::cmd_dashboard;
    use super::super::testutil::{fixture, Fixture};
    use super::super::{plan, records, targets};
    use super::*;

    const EXPS: &str = "[[experiment]]\nid = \"E1.1\"\ntitle = \"H1 split unit: long text\"\nname = \"H1 split unit: long text\"\nfamily = \"fam\"\n\
        env = \"core\"\nmodule = \"families.fam.run\"\nprocs = 1\nmethods = [\"m\"]\ntolerance_points = 0.5\n\
        status = \"done\"\n\n[[experiment]]\nid = \"E2.1\"\ntitle = \"EEG-To-Text (Wang & Ji) on ZuCo1: TF/AR\"\nname = \"EEG-To-Text · ZuCo 1.0\"\n\
        family = \"fam\"\nenv = \"core\"\nmodule = \"families.fam.run\"\nprocs = 1\nmethods = [\"m2\", \"m2b\"]\n\
        datasets = [\"zc\"]\ntolerance_points = 2.0\nstatus = \"done\"\n";

    const ZC: &str = "name = \"zc\"\ndescription = \"ZuCo 1.0 (Hollenstein et al. 2018), OSF q3zws: task files\"\n\
        license = \"CC-BY-4.0\"\ndest = \"zc\"\n[[source]]\nkind = \"s3\"\nbucket_url = \"https://x\"\nprefix = \"p/\"\n";

    const PLAN: &str = "## Phase 1: Inner speech (Nieto 2022)\n\n| ID | Experiment | Status |\n|---|---|---|\n\
        | E1.1 | H1 split unit | ✅ |\n\n## Phase 2: Reading\n\n| ID | Experiment | Status |\n|---|---|---|\n\
        | E2.1 | EEG-To-Text | ✅ |\n| E2.2 | GLIM | ⬜ |\n";

    /// Two comparisons with our own earlier values (E1.1), two published comparisons of one published value (E2.1: b measured; b2,
    /// of a method with no record yet, not run; same source and value) and one comparison no experiment owns.
    const TARGETS: &str = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
        a,fam,m,ds,inner,loso,participant,10 participants,0.2520,own_prior,src,\n\
        a2,fam,m,ds,inner,trial_cv,trial,10 participants,0.2224,own_prior,src,\n\
        b,fam,m2,ds,eeg,bleu1,sentence,12 participants,0.3931,paper,Jo Table 2,\n\
        b2,fam,m2b,ds,eeg_ar,bleu1,sentence,12 participants,0.3931,paper,Jo Table 2,\n\
        c,fam,m3,ds,eeg,bleu1,sentence,12 participants,0.40,paper,src,\n";

    const README: &str = "# Bench\n\nIntro.\n\n## Results\n\n<!-- results:start -->\n<!-- results:end -->\n\n## More\n";

    /// The figure: one measured row with a noise control for E2.1 (method m2), and E2.2, whose record does not exist.
    const FIG: &str = "[[panel]]\nexperiment = \"E2.1\"\ntask = \"controlled_sentence_decoding\"\nrecord = \"fam/m2\"\nheld_out = \"sentence\"\n\
        [[panel.row]]\nlabel = \"teacher forcing · BLEU-1\"\nmetric = \"bleu1\"\ndirection = \"higher\"\n\
        measured = \"/summary/eeg/bleu1\"\nspread = \"/summary/eeg/bleu1_seed_sd\"\n\
        controls = [{ kind = \"noise\", at = \"/summary/noise/bleu1\" }]\n\
        [[panel]]\nexperiment = \"E2.2\"\ntask = \"controlled_sentence_decoding\"\nrecord = \"fam/m5\"\nheld_out = \"sentence\"\n";

    /// m2's record: the comparison row `synaptext report` reads, and the summary the figure reads.
    fn m2(comparison: &str, bleu1: f64) -> String {
        format!(
            r#"{{"run_id":"r2","seeds":[1,2,3],"n_participants":12,"comparison":[{comparison}],"summary":{{"eeg":{{"bleu1":{bleu1},"bleu1_seed_sd":0.0107}},"noise":{{"bleu1":0.1056}}}}}}"#
        )
    }
    const B: &str = r#"{"target_id":"b","measured":0.0875,"gap_points":-30.56}"#;

    /// A checkout with both kinds of comparison, one published comparison off by 15 tolerances, a figure and a README
    /// with a results section.
    fn checkout() -> Fixture {
        checkout_with(EXPS)
    }

    fn checkout_with(exps: &str) -> Fixture {
        let f = fixture(exps, &[("zc", ZC)]);
        let repo = &f.paths.repo;
        std::fs::write(plan::path(repo), PLAN).unwrap();
        std::fs::create_dir_all(repo.join("pipeline/published")).unwrap();
        std::fs::write(targets::path(repo), TARGETS).unwrap();
        std::fs::write(repo.join(figure::SPEC), FIG).unwrap();
        for (m, body) in [
            (
                "m",
                r#"{"run_id":"r1","comparison":[{"target_id":"a","measured":0.2516,"gap_points":-0.04},{"target_id":"a2","measured":0.2224,"gap_points":0.0}]}"#.to_string(),
            ),
            ("m2", m2(B, 0.0876)),
        ] {
            let d = records::method_dir(repo, "fam", m);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("20261204T000000Z-x.json"), body).unwrap();
        }
        std::fs::write(path(repo), README).unwrap();
        f
    }

    fn read(f: &Fixture, rel: &str) -> String {
        std::fs::read_to_string(f.paths.repo.join(rel)).unwrap()
    }

    /// The generated part of README.md, between the markers.
    fn section(readme: &str) -> &str {
        &readme[readme.find(START).unwrap()..readme.find(END).unwrap()]
    }

    /// An experiment with no published value (criterion measured_only) and a figure panel: results/README.md shows the panel's
    /// rows with their controls in the experiment's family, the README table and the figure draw them, and it is not
    /// listed as without values.
    #[test]
    fn a_measured_only_experiment_is_shown_from_its_figure_rows() {
        let f = checkout_with(&format!(
            "{EXPS}\n[[experiment]]\nid = \"E2.2\"\ntitle = \"GLIM: test only\"\nname = \"GLIM · measured only\"\n\
             family = \"fam\"\nenv = \"core\"\nmodule = \"families.fam.run\"\nprocs = 1\nmethods = [\"m5\"]\n\
             criterion = \"measured_only\"\nstatus = \"done\"\n"
        ));
        let repo = &f.paths.repo;
        let fig = format!(
            "{FIG}[[panel.row]]\nlabel = \"probe · sentence held out\"\nmetric = \"balanced accuracy\"\n\
             direction = \"higher\"\nmeasured = \"/summary/acc/mean\"\nspread = \"/summary/acc/sd\"\ncontrols = [\
             {{ kind = \"chance\", value = 0.0344828, note = \"29 keys\" }}, {{ kind = \"null\", at = \"/summary/null\" }}, \
             {{ kind = \"shuffled_labels\", at = \"/summary/shuffled\" }}]\n"
        );
        std::fs::write(repo.join(figure::SPEC), fig).unwrap();
        let d = records::method_dir(repo, "fam", "m5");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("20261205T000000Z-u.json"),
            r#"{"run_id":"r5","seeds":[33,34,35],"summary":{"acc":{"mean":0.0869,"sd":0.0051},"null":0.0643,"shuffled":0.0366}}"#,
        )
        .unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(super::super::dashboard::path(repo)).unwrap();
        assert!(md.contains("- **Measured, no published value:** 1 experiment, 1 quantity; 1 run.\n"), "{md}");
        // results/README.md links the detail figure, relative to results/.
        assert!(md.contains("[the detail figure](../docs/figures/results-detail.svg) draws every quantity"), "{md}");
        let at = md.find("### GLIM · measured only <sub>E2.2</sub>").expect("a section of its own");
        assert!(md[..at].contains("\n## "), "under its family's heading");
        assert!(
            md.contains(
                "held-out unit: sentence · 1 measured, no published value · run: [20261205T000000Z-u](fam/m5/20261205T000000Z-u.json) · 3 seeds.\n"
            ),
            "{md}"
        );
        assert!(
            md.contains("| probe · sentence held out | balanced accuracy | sentence | 0.0869 | 0.0051 | chance 0.034 · null 0.064 · shuffled-label 0.037 |"),
            "{md}"
        );
        let idle = &md[md.find("## Not in the tables above").unwrap_or(md.len())..];
        assert!(!idle.contains("E2.2"), "{idle}");
        assert!(section(&read(&f, "README.md")).contains("probe · sentence held out"));
        assert!(read(&f, figure::DETAIL_LIGHT).contains("trained on shuffled labels"));
    }

    /// A control read from another record: results/README.md links that record under the controls table, in a section
    /// with published values and in one without.
    #[test]
    fn a_section_links_the_other_records_its_controls_come_from() {
        let f = checkout_with(&format!(
            "{EXPS}\n[[experiment]]\nid = \"E2.2\"\ntitle = \"GLIM: test only\"\nname = \"GLIM · measured only\"\n\
             family = \"fam\"\nenv = \"core\"\nmodule = \"families.fam.run\"\nprocs = 1\nmethods = [\"m5\"]\n\
             criterion = \"measured_only\"\nstatus = \"done\"\n"
        ));
        let repo = &f.paths.repo;
        let row = |label: &str, dir: &str| {
            format!(
                "[[panel.row]]\nlabel = \"{label}\"\nmetric = \"accuracy\"\ndirection = \"higher\"\nmeasured = \"/acc\"\n\
                 controls = [{{ kind = \"noise\", record = \"{dir}\", at = \"/noise\" }}]\n"
            )
        };
        let panel = |id: &str, dir: &str| {
            format!(
                "[[panel]]\nexperiment = \"{id}\"\ntask = \"controlled_sentence_decoding\"\nrecord = \"fam/{dir}\"\n\
                 held_out = \"sentence\"\n"
            )
        };
        let fig = panel("E2.1", "m2") + &row("a", "fam/ctl-a") + &panel("E2.2", "m5") + &row("b", "fam/ctl-b");
        std::fs::write(repo.join(figure::SPEC), fig).unwrap();
        for (dir, body) in [
            (
                "m2",
                r#"{"run_id":"20261204T000000Z-x","acc":0.4,"comparison":[{"target_id":"b","measured":0.90,"gap_points":-7.77}]}"#,
            ),
            ("m5", r#"{"run_id":"20261204T000000Z-x","acc":0.5}"#),
            ("ctl-a", r#"{"run_id":"20261204T000000Z-x","noise":0.1}"#),
            ("ctl-b", r#"{"run_id":"20261204T000000Z-x","noise":0.2}"#),
        ] {
            let d = records::method_dir(repo, "fam", dir);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("20261204T000000Z-x.json"), body).unwrap();
        }
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let md = std::fs::read_to_string(super::super::dashboard::path(repo)).unwrap();
        for dir in ["ctl-a", "ctl-b"] {
            let line = format!("\nThis table also reads: [20261204T000000Z-x](fam/{dir}/20261204T000000Z-x.json).\n");
            assert_eq!(md.matches(&line).count(), 1, "{dir}: {md}");
        }
    }

    #[test]
    fn dashboard_writes_the_readme_section() {
        let f = checkout();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let readme = read(&f, "README.md");
        // The whole file: the text around the markers is kept, and the section is exactly this.
        let want = "# Bench\n\nIntro.\n\n## Results\n\n<!-- results:start -->\n\
            <!-- Generated by `synaptext dashboard` from pipeline/figure.toml, results/, pipeline/experiments.toml, \
            pipeline/datasets/, docs/experiments.md and pipeline/dashboard.toml; do not edit by hand. -->\n\n\
            <picture>\n  <source media=\"(prefers-color-scheme: dark)\" srcset=\"docs/figures/results-dark.svg\">\n  \
            <img alt=\"One headline measured value per experiment, grouped by family, each against the strongest \
            control we ran on the same split, with the difference; every control is in the detail figure and the \
            table below.\" src=\"docs/figures/results.svg\">\n</picture>\n\n\
            Each row is one experiment's headline value (the dot) against the strongest of the controls we ran on the \
            same split (the ring): the highest of chance, a permutation null, a prediction made without the recording \
            (a constant, a random test reference), and the model given noise, zero, shuffled or another recording's \
            input or trained on noise or a synthetic signal, so the ring is the best score with the brain signal removed or scrambled. The \
            number at the right is the dot minus the ring. The rows use different metrics, so their differences do \
            not compare with each other. All rows share one axis, 0 to 1, higher is better.\n\n\
            Every measured quantity with its controls: [the detail figure](docs/figures/results-detail.svg).\n\n\
            <details>\n<summary>The same values as tables, by signal, paradigm and task</summary>\n\n\
            **controlled sentence decoding**\n\n\
            | Experiment | Measured quantity | Metric | Measured | Primary control | Difference | Other controls \
            | Held out | Test-time information | Method · source | Runs |\n\
            |---|---|---|---:|---|---:|---|---|---|---|---:|\n\
            | [EEG-To-Text · ZuCo 1.0](results/README.md#E2.1) | teacher forcing · BLEU-1 | \
            bleu1 (higher is better) | 0.088 ± 0.011 | — | — | noise 0.106 | sentence | — | \
            [20261204T000000Z-x](results/fam/m2/20261204T000000Z-x.json) | 1 |\n\n</details>\n\n\
            Every experiment run, with its runs and records: [results/README.md](results/README.md) · the data table of \
            every record: [results/index.csv](results/index.csv).\n<!-- results:end -->\n\n## More\n";
        assert_eq!(readme, want);
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    /// Issue Synaptext#27's tables: a group that names its signal and paradigm is headed by them and by the primary control
    /// its rows share; each row shows that control's value and the difference from it, or N/A and the run that is
    /// missing; the control types used are explained once, below the tables.
    #[test]
    fn a_group_names_its_primary_control_and_each_row_its_difference_or_the_missing_run() {
        let grouped = |primary: &str| {
            FIG.replacen(
                "task = \"controlled_sentence_decoding\"\nrecord = \"fam/m2\"",
                &format!(
                    "task = \"controlled_sentence_decoding\"\nmodality = \"eeg\"\nparadigm = \"reading\"\n\
                     primary = {primary}\nmethod_url = \"https://arxiv.org/abs/2112.02690\"\n\
                     test_time = \"the reference prefix (teacher forcing)\"\nrecord = \"fam/m2\""
                ),
                1,
            )
        };
        let f = checkout();
        let run = "[20261204T000000Z-x](results/fam/m2/20261204T000000Z-x.json)";
        std::fs::write(f.paths.repo.join(figure::SPEC), grouped(r#"{ type = "noise_input", kind = "noise" }"#))
            .unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let readme = read(&f, "README.md");
        let s = section(&readme);
        assert!(s.contains("**EEG · reading · controlled sentence decoding** · primary control: noise input\n"), "{s}");
        let row = format!(
            "| [EEG-To-Text · ZuCo 1.0](results/README.md#E2.1) | teacher forcing · BLEU-1 | bleu1 (higher is better) \
             | 0.088 ± 0.011 | 0.106 | \u{2212}0.018 | — | sentence | the reference prefix (teacher forcing) \
             | [method](https://arxiv.org/abs/2112.02690) · {run} | 1 |\n"
        );
        assert!(s.contains(&row), "{s}");
        assert!(s.contains("| Control type | How it is made | What the difference tests |"), "{s}");
        assert!(s.contains("| noise input | "), "{s}");
        assert!(s.contains("negative where lower is better (WER)"), "{s}");
        super::super::dashboard::tests::assert_measured_only(s, &["0.3931"]);
        // No input-shuffle run in the record: N/A, naming it; the noise control moves to the other controls.
        std::fs::write(f.paths.repo.join(figure::SPEC), grouped(r#"{ type = "input_shuffle", kind = "shuffled" }"#))
            .unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let readme = read(&f, "README.md");
        let s = section(&readme);
        assert!(
            s.contains(
                "| 0.088 ± 0.011 | N/A: no input shuffle run (shuffled) for this row | N/A | noise 0.106 | sentence |"
            ),
            "{s}"
        );
        assert!(s.contains("| input shuffle | ") && !s.contains("| noise input | "), "{s}");
        assert!(!s.contains("timing-only"), "{s}");
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        // A row that needs a timing-only control says that it lacks one, and the control is explained below the tables.
        let spec = grouped(r#"{ type = "noise_input", kind = "noise" }"#);
        let spec = spec.replacen(
            "label = \"teacher forcing · BLEU-1\"",
            "label = \"teacher forcing · BLEU-1\"\nmissing = \"timing_only\"",
            1,
        );
        std::fs::write(f.paths.repo.join(figure::SPEC), spec).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let readme = read(&f, "README.md");
        let s = section(&readme);
        assert!(s.contains("| 0.106 | \u{2212}0.018 | timing-only not yet run | sentence |"), "{s}");
        assert!(s.contains("**timing-only**, among the other controls: "), "{s}");
    }

    /// A shuffled input that is the same recording in another order is said below README.md's control types and in
    /// results/README.md's introduction; a figure without one adds nothing. The noise input names both kinds of noise.
    #[test]
    fn both_pages_say_when_a_shuffled_input_is_the_same_recording() {
        let f = checkout();
        let fig = |note: &str| {
            FIG.replacen(
                "record = \"fam/m2\"",
                "primary = { type = \"noise_input\", kind = \"noise\" }\nrecord = \"fam/m2\"",
                1,
            )
            .replacen(
                "at = \"/summary/noise/bleu1\" }]",
                &format!(
                    "at = \"/summary/noise/bleu1\" }}, {{ kind = \"shuffled\", at = \"/summary/noise/bleu1\"{note} }}]"
                ),
                1,
            )
        };
        let pages = |note: &str| {
            std::fs::write(f.paths.repo.join(figure::SPEC), fig(note)).unwrap();
            cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
            (section(&read(&f, "README.md")).to_string(), read(&f, "results/README.md"))
        };
        let (readme, results) = pages(r#", note = "the frames permuted within the fold""#);
        let said = "A *shuffled* input is another test example's, except where it is the same recording in another \
                    order: the frames permuted within the fold (EEG-To-Text · ZuCo 1.0).";
        assert!(readme.contains(&format!("\n\n{said}\n\n")), "{readme}");
        assert!(results.contains(&format!(" {said}\n\n## At a glance\n")), "{results}");
        assert!(readme.contains("Gaussian") && readme.contains("uniform on [0, 1) in the Wang & Ji rows"), "{readme}");
        for page in [&readme, &results] {
            super::super::dashboard::tests::assert_measured_only(page, &["0.3931"]);
        }
        let (readme, results) = pages("");
        assert!(readme.contains("shuffled 0.106") && !readme.contains("*shuffled*"), "{readme}");
        assert!(!results.contains("*shuffled*"), "{results}");
    }

    /// The one exception to the measured-only rule, for issue OpenUploading/Synaptext#27: pipeline/published/comparisons.toml's values are
    /// shown after the measured tables and the links, between their markers, each labelled published with its
    /// source; nothing before the block is published, and without the file there is no block.
    #[test]
    fn the_issue_27_published_block_comes_after_the_measured_tables_and_only_with_its_file() {
        let f = checkout();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(!read(&f, "README.md").contains(super::super::published::START));
        std::fs::write(
            f.paths.repo.join(super::super::published::FILE),
            "issue = \"OpenUploading/Synaptext#27\"\nexception = \"For issue Synaptext#27 only.\"\n[[comparison]]\n\
             modality = \"meg\"\nparadigm = \"listening\"\ntask = \"word_retrieval\"\nmethod = \"Joint decoder\"\n\
             method_url = \"https://doi.org/10.1038/s41467-025-65499-0\"\nlabel = \"joint decoding · top-1 of 50\"\n\
             metric = \"balanced top-1 accuracy\"\ndirection = \"higher\"\nscore = 0.223\ncontrol = 0.220\n\
             control_type = \"synthetic_input\"\nsource = \"Jayalath & Parker Jones 2026, Fig. 1b\"\n\
             source_url = \"https://arxiv.org/abs/2609.40359\"\ntest_time = \"50 candidate words\"\n",
        )
        .unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let readme = read(&f, "README.md");
        let s = section(&readme);
        let (measured, published) = s.split_at(s.find(super::super::published::START).unwrap());
        assert!(measured.trim_end().ends_with("[results/index.csv](results/index.csv)."), "{measured}");
        super::super::dashboard::tests::assert_measured_only(measured, &["0.223", "0.220"]);
        assert!(published.contains(super::super::published::END), "{published}");
        assert_eq!(published.matches("| published: [").count(), 1, "{published}");
        assert!(published.contains("| 0.223 | 0.220 (synthetic input) | +0.003 |"), "{published}");
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    /// The checkout's README: its measured tables show no published value, and the issue Synaptext#27 block shows exactly the
    /// seven comparisons that exception allows, each labelled published and citing its source.
    #[test]
    fn the_checkout_readme_keeps_the_seven_published_values_in_their_labelled_block() {
        let repo = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(readme) = std::fs::read_to_string(path(&repo)) else { return };
        let s = section(&readme);
        let Some(at) = s.find(super::super::published::START) else { panic!("no published block in README.md") };
        let (measured, published) = s.split_at(at);
        super::super::dashboard::tests::assert_measured_only(measured, &[]);
        assert!(published.contains("quoted from the papers (7 values)"), "{published}");
        let rows: Vec<&str> = published.lines().filter(|l| l.contains("| published: [")).collect();
        assert_eq!(rows.len(), 7, "{published}");
        for r in rows {
            assert!(r.trim_end().ends_with(") |") && r.contains("](https://"), "{r}");
        }
        assert!(published.contains("OpenUploading/Synaptext#27"), "{published}");
    }

    #[test]
    fn the_figure_comes_with_the_section_and_the_check_covers_it() {
        let f = checkout();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        // The README figure: E2.1's headline row; E2.2, not yet run, is counted in its footer.
        for rel in [figure::LIGHT, figure::DARK] {
            let svg = read(&f, rel);
            assert!(svg.starts_with("<svg "), "{rel}");
            assert_eq!(svg.matches(r#"<g class="row""#).count(), 1, "{rel}");
            assert!(svg.contains(r#"<g class="row" data-experiment="E2.1">"#), "{rel}");
            assert!(svg.contains(">\u{2212}0.018</text>"), "0.0876 minus noise 0.1056 in {rel}");
        }
        // The detail figure: every row, every panel.
        for rel in [figure::DETAIL_LIGHT, figure::DETAIL_DARK] {
            let svg = read(&f, rel);
            assert!(svg.starts_with("<svg "), "{rel}");
            assert_eq!(svg.matches(r#"<g class="row">"#).count(), 1, "{rel}");
            assert!(svg.contains(r#"<g class="panel" data-experiment="E2.2">"#), "{rel}");
        }
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        // A stale or missing figure fails the check, and `synaptext dashboard` writes it again.
        for (rel, stale) in [
            (figure::LIGHT, Some("<svg/>\n")),
            (figure::DARK, None),
            (figure::DETAIL_LIGHT, None),
            (figure::DETAIL_DARK, Some("<svg/>\n")),
        ] {
            let p = f.paths.repo.join(rel);
            match stale {
                Some(text) => std::fs::write(&p, text).unwrap(),
                None => std::fs::remove_file(&p).unwrap(),
            }
            let err = cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap_err().to_string();
            assert!(err.contains(rel), "{err}");
            cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
            cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        }
        // A value the record does not hold fails `synaptext dashboard`, so nothing is drawn from a guess.
        std::fs::write(f.paths.repo.join(figure::SPEC), FIG.replace("/summary/noise/bleu1", "/summary/zero/bleu1"))
            .unwrap();
        let err = format!("{:#}", cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap_err());
        assert!(err.contains("/summary/zero/bleu1"), "{err}");
    }

    #[test]
    fn a_readme_without_the_markers_gets_no_figure() {
        let f = checkout();
        std::fs::write(path(&f.paths.repo), "# Bench\n").unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(!f.paths.repo.join(figure::LIGHT).exists());
    }

    #[test]
    fn without_a_figure_spec_the_section_is_the_link_line() {
        let f = checkout();
        std::fs::remove_file(f.paths.repo.join(figure::SPEC)).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let readme = read(&f, "README.md");
        let sec = section(&readme);
        assert!(sec.contains("No measured values yet.") && !sec.contains("<picture>"), "{sec}");
        assert!(!f.paths.repo.join(figure::LIGHT).exists());
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    #[test]
    fn the_audit_title_note_and_source_stay_on_the_dashboard() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::write(
            repo.join(PAGE),
            "[own_prior]\ntitle = \"Inner-speech leakage audit (ours)\"\n\
             note = \"These rows compare our runs with our own earlier values.\"\n\
             source = \"unpublished analysis; code in families/fam\"\n",
        )
        .unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(!read(&f, "README.md").contains("Inner-speech leakage audit"), "{}", read(&f, "README.md"));
        let md = read(&f, "results/README.md");
        assert!(
            md.contains(
                "- **Inner-speech leakage audit (ours):** 1 experiment, 2 quantities: 2 measured, 0 not yet run;"
            ),
            "{md}"
        );
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        // A title, note or source that would break the line or a table is refused.
        for bad in
            ["title = \"\"", "title = \"a|b\"", "title = \"t\"\nnote = \"a\\nb\"", "title = \"t\"\nsource = \" \""]
        {
            std::fs::write(repo.join(PAGE), format!("[own_prior]\n{bad}\n")).unwrap();
            assert!(cmd_dashboard(&f.paths, &f.cfg, None, false).is_err(), "{bad}");
        }
    }

    #[test]
    fn the_section_shows_no_published_value_emoji_percent_or_raster_image() {
        let f = checkout();
        let repo = &f.paths.repo;
        std::fs::write(
            repo.join(PAGE),
            "[site]\nurl = \"https://example.org/results\"\nrepository = \"https://example.org/repo\"\n",
        )
        .unwrap();
        // One comparison in each CLI-only state: s is stale (its row was compared with 0.45 and has no measured
        // value), n's condition (eeg_n) is not in m2's summary so it is not yet run, and t's method m4 is owned by no
        // experiment.
        let extra = "s,fam,m2,ds,eeg_s,bleu1,sentence,12 participants,0.50,paper,src2,\n\
                     n,fam,m2,ds,eeg_n,bleu1,sentence,12 participants,0.20,paper,src3,\n\
                     t,fam,m4,ds,eeg_t,bleu1,sentence,12 participants,0.30,paper,src4,\n";
        std::fs::write(targets::path(repo), format!("{TARGETS}{extra}")).unwrap();
        for (m, body) in [
            ("m2", m2(&format!(r#"{B},{{"target_id":"s","published":0.45,"gap_points":1.0}}"#), 0.0876)),
            ("m4", r#"{"run_id":"r4","comparison":[{"target_id":"t","measured":0.31,"gap_points":1.0}]}"#.to_string()),
        ] {
            let d = records::method_dir(repo, "fam", m);
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("20261204T000000Z-x.json"), body).unwrap();
        }
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let index: serde_json::Value = serde_json::from_str(&read(&f, "results/index.json")).unwrap();
        let state = |id: &str| {
            index["rows"].as_array().unwrap().iter().find(|r| r["target_id"] == id).unwrap()["state"].clone()
        };
        assert_eq!([state("s"), state("n"), state("t")], ["stale", "not_run", "no_tolerance"]);
        let readme = read(&f, "README.md");
        let sec = section(&readme);
        assert!(sec.contains("| 0.088 ± 0.011 |"), "{sec}");
        // No published value (b is 0.3931; s, n and t 0.50, 0.20, 0.30), no gap, no count of them.
        for x in ["0.3931", "0.393", "30.56", "0.50", "0.45", "comparisons with"] {
            assert!(!sec.contains(x), "{x} in {sec}");
        }
        let pictographic = regex::Regex::new(r"\p{Extended_Pictographic}").unwrap();
        assert!(!pictographic.is_match(sec), "{sec}");
        assert!(!sec.contains('%') && !sec.contains(".png"), "{sec}");
        let lower = sec.to_lowercase();
        for word in [
            "published",
            "gap",
            "tolerance",
            "reproduc",
            "within",
            "outside",
            "verdict",
            "judged",
            "stale",
            "comparison row",
        ] {
            assert!(!lower.contains(word), "{word} in {sec}");
        }
        for rel in [figure::LIGHT, figure::DARK, figure::DETAIL_LIGHT, figure::DETAIL_DARK] {
            let svg = read(&f, rel).to_lowercase();
            for word in ["published", "gap", "tolerance", "0.3931", "reproduc"] {
                assert!(!svg.contains(word), "{word} in {rel}");
            }
        }
    }

    #[test]
    fn check_needs_no_images_and_ignores_a_leftover_snapshot() {
        // `synaptext dashboard --check` reads only the text inputs: no browser, no PNGs, no docs/dashboard/.
        let f = checkout();
        let repo = &f.paths.repo;
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(!repo.join("docs/dashboard").exists());
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        std::fs::create_dir_all(repo.join("docs/dashboard")).unwrap();
        std::fs::write(repo.join("docs/dashboard/snapshot.json"), "{\"inputs\": {}, \"parts\": []}").unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    #[test]
    fn the_results_site_link_comes_from_dashboard_toml() {
        let f = checkout();
        let repo = &f.paths.repo;
        let site =
            |url: &str| format!("# comment\n[site]\nurl = \"{url}\"\nrepository = \"https://example.org/repo\"\n");
        std::fs::write(repo.join(PAGE), site("https://example.org/x")).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let line =
            "[results/index.csv](results/index.csv) · [results site](https://example.org/x).\n<!-- results:end -->";
        assert!(read(&f, "README.md").contains(line), "{}", read(&f, "README.md"));
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        // The link is part of the section (and of results/README.md's intro): changing it makes both stale until `bench
        // dashboard` runs.
        std::fs::write(repo.join(PAGE), site("https://example.org/y")).unwrap();
        let e = cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap_err().to_string();
        assert!(e.contains("out of date"), "{e}");
        let results = std::fs::read_to_string(repo.join("results/README.md")).unwrap();
        assert!(results.contains("(https://example.org/x)"), "{results}");
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(read(&f, "README.md").contains(" · [results site](https://example.org/y).\n"));
        // A bad address is refused, and so is the retired [live] table; without [site] there is no link.
        for bad in ["http://x", "https://x y", "https://x)"] {
            std::fs::write(repo.join(PAGE), site(bad)).unwrap();
            assert!(cmd_dashboard(&f.paths, &f.cfg, None, false).is_err(), "{bad}");
        }
        std::fs::write(repo.join(PAGE), "[live]\nurl = \"https://example.org/x\"\n").unwrap();
        assert!(cmd_dashboard(&f.paths, &f.cfg, None, false).is_err());
        std::fs::write(repo.join(PAGE), "# no page\n").unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(!read(&f, "README.md").contains("results site"));
    }

    #[test]
    fn families_and_experiment_names_are_checked() {
        let f = checkout();
        let repo = &f.paths.repo;
        let ok = "[[family]]\nid = \"fam\"\nname = \"Family\"\ndata = \"Some data\"\n[experiment.\"E1\"]\nmethod = \"A method (Someone 2020)\"\n";
        std::fs::write(repo.join(PAGE), ok).unwrap();
        let page = Page::load(repo).unwrap();
        assert_eq!(page.families[0].name, "Family");
        assert_eq!(page.experiments["E1"].method.as_deref(), Some("A method (Someone 2020)"));
        // A planned experiment not yet in pipeline/experiments.toml may have only its display name.
        std::fs::write(repo.join(PAGE), "[experiment.\"E9\"]\nname = \"Input controls\"\n").unwrap();
        assert_eq!(Page::load(repo).unwrap().experiments["E9"].name.as_deref(), Some("Input controls"));
        for bad in [
            "[experiment.\"E1\"]\n",
            "[experiment.\"E1\"]\nname = \"a | b\"\n",
            "[[family]]\nid = \"fam\"\nname = \"A\"\n[[family]]\nid = \"fam\"\nname = \"B\"\n",
            "[[family]]\nid = \"fam\"\nname = \"a | b\"\n",
            "[experiment.\"E1\"]\nmethod = \"\"\n",
            "[experiment.\"E1\"]\nmethod = \"m\"\npaper = \"p\"\n",
        ] {
            std::fs::write(repo.join(PAGE), bad).unwrap();
            assert!(Page::load(repo).is_err(), "{bad}");
        }
    }

    #[test]
    fn check_fails_when_the_readme_section_is_stale() {
        let f = checkout();
        let repo = &f.paths.repo;
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
        std::fs::write(path(repo), read(&f, "README.md").replace("0.088 ± 0.011", "0.5")).unwrap();
        let e = cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap_err().to_string();
        assert!(e.contains("README.md out of date"), "{e}");
        // A new record changes the measured value, so the section and the figure are stale until `synaptext dashboard`
        // runs.
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        let d = records::method_dir(repo, "fam", "m2");
        std::fs::write(d.join("20261205T000000Z-y.json"), m2(B, 0.1234)).unwrap();
        assert!(cmd_dashboard(&f.paths, &f.cfg, None, true).is_err());
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert!(read(&f, "README.md").contains("| 0.123 ± 0.011 |"));
        assert!(read(&f, figure::DETAIL_LIGHT).contains(">0.123 ± 0.011</text>"));
        assert!(read(&f, figure::LIGHT).contains(">+0.018</text>"), "0.1234 minus noise 0.1056");
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    #[test]
    fn same_inputs_give_the_same_bytes_in_any_checkout() {
        let (a, b) = (checkout(), checkout());
        for f in [&a, &b] {
            cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        }
        assert_ne!(a.paths.repo, b.paths.repo);
        assert_eq!(read(&a, "README.md"), read(&b, "README.md"));
        assert_eq!(read(&a, figure::LIGHT), read(&b, figure::LIGHT));
        assert_eq!(read(&a, figure::DETAIL_LIGHT), read(&b, figure::DETAIL_LIGHT));
        // Writing again changes nothing.
        let first = read(&a, "README.md");
        cmd_dashboard(&a.paths, &a.cfg, None, false).unwrap();
        assert_eq!(read(&a, "README.md"), first);
    }

    #[test]
    fn out_elsewhere_and_a_readme_without_a_section_are_left_alone() {
        let f = checkout();
        let repo = &f.paths.repo;
        cmd_dashboard(&f.paths, &f.cfg, Some(&repo.join("other.md")), false).unwrap();
        assert_eq!(read(&f, "README.md"), README);
        std::fs::write(path(repo), "# Bench\n\nNo section.\n").unwrap();
        cmd_dashboard(&f.paths, &f.cfg, None, false).unwrap();
        assert_eq!(read(&f, "README.md"), "# Bench\n\nNo section.\n");
        cmd_dashboard(&f.paths, &f.cfg, None, true).unwrap();
    }

    #[test]
    fn short_titles_and_dataset_names_drop_details() {
        assert_eq!(short_title("H1 split unit: Riemannian tangent space + LR (trial-CV / LOSO)"), "H1 split unit");
        assert_eq!(
            short_title("EEG-To-Text (Wang & Ji) on ZuCo1 SR+NR+TSR: TF/AR x EEG/noise/zero/shuffled, 3 seeds"),
            "EEG-To-Text on ZuCo1 SR+NR+TSR"
        );
        assert_eq!(short_title("Tang 2023 S1, perceived speech (wheretheressmoke held out): encoding"), "Tang 2023 S1");
        let ds = |description: &str| Dataset {
            name: "id".into(),
            description: description.into(),
            license: String::new(),
            dest: String::new(),
            sources: Vec::new(),
        };
        for (description, name) in [
            ("ZuCo 1.0 (Hollenstein et al. 2018), OSF q3zws: the Matlab files", "ZuCo 1.0"),
            ("LibriBrain 2025 (PNPL), HF pnpl/LibriBrain at a pinned commit", "LibriBrain 2025"),
            ("Tang et al. 2023 semantic decoding, subjects S1-S3", "Tang et al. 2023 semantic decoding"),
            ("Nieto et al. 2022 inner-speech EEG, OpenNeuro ds003626", "Nieto et al. 2022 inner-speech EEG"),
            ("Gwilliams et al. MEG-MASC (208-channel KIT MEG)", "Gwilliams et al. MEG-MASC"),
            ("(no name first)", "id"),
        ] {
            assert_eq!(dataset_name(&ds(description)), name);
        }
        // Two entries of one study (E9.3: recordings and electrode file) name it once; unknown ids stay as they are.
        let map: BTreeMap<String, Dataset> = [
            ("a".to_string(), ds("Brennan & Hale 2019 EEG (Alice), NEMAR")),
            ("b".to_string(), ds("Brennan & Hale 2019 EEG: the electrode positions")),
            ("c".to_string(), ds("ZuCo 1.0 (Hollenstein et al. 2018)")),
        ]
        .into();
        let ids = ["a", "b", "x", "c"].map(String::from);
        assert_eq!(dataset_names(&ids, &map), ["Brennan & Hale 2019 EEG", "x", "ZuCo 1.0"]);
    }

    #[test]
    fn splice_replaces_only_the_section() {
        let readme = format!("# T\n\nintro\n\n{START}\nold\n{END}\n\n## Rest\n");
        let new = splice(&readme, "new\n").unwrap().unwrap();
        assert_eq!(new, format!("# T\n\nintro\n\n{START}\nnew\n{END}\n\n## Rest\n"));
        // Idempotent: splicing the same block again changes nothing.
        assert_eq!(splice(&new, "new\n").unwrap().unwrap(), new);
    }

    #[test]
    fn a_readme_without_markers_is_left_alone() {
        assert!(splice("# T\n\nno section\n", "x\n").unwrap().is_none());
    }

    #[test]
    fn broken_markers_are_an_error() {
        for bad in [
            format!("{START}\nx\n"),
            format!("x\n{END}\n"),
            format!("{END}\n{START}\n"),
            format!("{START}\n{END}\n{START}\n{END}\n"),
        ] {
            assert!(splice(&bad, "y\n").is_err(), "{bad}");
        }
    }
}
