//! `pipeline/published/comparisons.toml`: published comparisons that README.md's results section shows apart from our
//! measured values, under a heading that says they are quoted from the papers. Synaptext has since measured two of the
//! methods itself (NeuSpeech and MAD, E4.13 and E4.14); those values are on the results pages, never in this block.
//!
//! The results pages show only our own measured values (docs/protocol.md §1). The repository owner made one exception,
//! for issue OpenUploading/Synaptext#27 only: the seven published comparisons of that issue's table may be shown, each
//! labelled as a published value with its citation, in a block of their own. The file names the issue and the
//! exception, and every comparison names its paper, its locator (figure or table) and its control's type. Nothing in it
//! is compared with our values, and no other page shows it.

use super::figure::{ControlType, Direction, Modality, Paradigm, Task};
use super::markdown::cell;
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::fmt::Write;
use std::path::Path;

pub const FILE: &str = "pipeline/published/comparisons.toml";
/// The block's markers in README.md's results section: everything published on the page is between them.
pub const START: &str = "<!-- published-exception:start -->";
pub const END: &str = "<!-- published-exception:end -->";

/// The file: the issue the exception is for, the sentence that states it, and the comparisons.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Exception {
    pub issue: String,
    pub exception: String,
    #[serde(default)]
    pub comparison: Vec<Comparison>,
}

/// One published comparison: a score and the control the paper ran on the same split and metric.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Comparison {
    pub modality: Modality,
    pub paradigm: Paradigm,
    pub task: Task,
    /// The method, and its paper or protocol.
    pub method: String,
    pub method_url: String,
    /// The quantity, as the table shows it ("joint decoding · LibriBrain100 subject 0 · top-1 of 50").
    pub label: String,
    pub metric: String,
    pub direction: Direction,
    pub score: f64,
    pub control: f64,
    pub control_type: ControlType,
    /// Where the two values are printed: "Jayalath & Parker Jones 2026, Fig. 1b", and its address.
    pub source: String,
    pub source_url: String,
    /// What the model is given at test time besides the neural signal.
    pub test_time: String,
}

/// The file, or None when there is none. Every text is one line without '|', every address one https:// address, and
/// every value a finite number.
pub fn load(repo: &Path) -> Result<Option<Exception>> {
    let p = repo.join(FILE);
    let Ok(text) = std::fs::read_to_string(&p) else { return Ok(None) };
    let e: Exception = toml::from_str(&text).with_context(|| format!("reading {FILE}"))?;
    let one_line = |x: &str| !x.trim().is_empty() && !x.contains(['\n', '\r', '|']);
    let address = |u: &str| u.starts_with("https://") && !u.contains(char::is_whitespace) && !u.contains(['>', ')']);
    if !one_line(&e.issue) || !one_line(&e.exception) {
        bail!("{FILE}: `issue` and `exception` must each be one line of text without '|'");
    }
    if e.comparison.is_empty() {
        bail!("{FILE}: no [[comparison]]; delete the file instead");
    }
    for (i, c) in e.comparison.iter().enumerate() {
        let what = || format!("{FILE}: comparison {} ({:?})", i + 1, c.label);
        for t in [&c.method, &c.label, &c.metric, &c.source, &c.test_time] {
            if !one_line(t) {
                bail!("{}: every text must be one line without '|'", what());
            }
        }
        if !address(&c.method_url) || !address(&c.source_url) {
            bail!("{}: method_url and source_url must each be one https:// address", what());
        }
        if !c.score.is_finite() || !c.control.is_finite() {
            bail!("{}: score and control must be numbers", what());
        }
    }
    Ok(Some(e))
}

/// The block README.md's results section shows, between the markers: the exception in words, then one table per
/// group (modality · paradigm · task), every row labelled as published and citing its source.
pub fn block(e: &Exception) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "{START}\n");
    let _ = writeln!(
        s,
        "<details>\n<summary>Published comparisons, quoted from the papers ({} values)</summary>\n",
        e.comparison.len()
    );
    let _ = writeln!(s, "{}\n", e.exception.trim());
    let mut groups: Vec<(Modality, Paradigm, Task)> =
        e.comparison.iter().map(|c| (c.modality, c.paradigm, c.task)).collect();
    groups.sort();
    groups.dedup();
    for g in groups {
        let _ = writeln!(s, "**{} · {} · {}** (published)\n", g.0.text(), g.1.text(), g.2.text());
        s.push_str(
            "| Method | Published quantity | Metric | Published score | Published control (type) | Score minus control \
             | Test-time information | Published in |\n|---|---|---|---:|---|---:|---|---|\n",
        );
        for c in e.comparison.iter().filter(|c| (c.modality, c.paradigm, c.task) == g) {
            let _ = writeln!(
                s,
                "| [{}]({}) | {} | {} ({}) | {} | {} ({}) | {} | {} | published: [{}]({}) |",
                cell(&c.method),
                c.method_url,
                cell(&c.label),
                cell(&c.metric),
                c.direction.text(),
                fixed(c.score, places(c)),
                fixed(c.control, places(c)),
                c.control_type.text(),
                difference(c.score - c.control, places(c)),
                cell(&c.test_time),
                cell(&c.source),
                c.source_url,
            );
        }
        s.push('\n');
    }
    let mut types: Vec<ControlType> = e.comparison.iter().map(|c| c.control_type).collect();
    types.sort();
    types.dedup();
    s.push_str("| Control type (as the paper made it) | How it is made | What the difference tests |\n|---|---|---|\n");
    for t in types {
        let (how, what) = t.procedure();
        let _ = writeln!(s, "| {} | {how} | {what} |", t.text());
    }
    let _ = writeln!(s, "\n</details>\n\n{END}\n");
    s
}

/// The decimal places of the comparison's more precise value, at least 2: the precision the paper printed.
fn places(c: &Comparison) -> usize {
    let p = |x: f64| format!("{x}").split_once('.').map_or(0, |(_, d)| d.len());
    p(c.score).max(p(c.control)).clamp(2, 6)
}

fn fixed(x: f64, places: usize) -> String {
    format!("{x:.places$}")
}

/// "+0.003", "−0.0037": signed, with a minus sign, at the values' precision.
fn difference(d: f64, places: usize) -> String {
    let s = fixed(d.abs(), places);
    if s.trim_start_matches(['0', '.']).is_empty() {
        s
    } else if d > 0.0 {
        format!("+{s}")
    } else {
        format!("\u{2212}{s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ONE: &str = r#"
issue = "OpenUploading/Synaptext#27"
exception = "For issue Synaptext#27 only, these published values are shown here."
[[comparison]]
modality = "meg"
paradigm = "listening"
task = "word_retrieval"
method = "Joint decoder (d'Ascoli et al. 2025)"
method_url = "https://doi.org/10.1038/s41467-025-65499-0"
label = "joint decoding · top-1 of 50"
metric = "balanced top-1 accuracy"
direction = "higher"
score = 0.223
control = 0.220
control_type = "synthetic_input"
source = "Jayalath & Parker Jones 2026, Fig. 1b"
source_url = "https://arxiv.org/abs/2609.40359"
test_time = "50 candidate words"
"#;

    fn load_text(text: &str) -> Result<Option<Exception>> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("pipeline/published")).unwrap();
        std::fs::write(dir.path().join(FILE), text).unwrap();
        load(dir.path())
    }

    #[test]
    fn every_row_is_labelled_published_and_cites_its_source_between_the_markers() {
        let e = load_text(ONE).unwrap().unwrap();
        let b = block(&e);
        assert!(b.starts_with(START) && b.trim_end().ends_with(END), "{b}");
        assert!(b.contains("Published comparisons, quoted from the papers (1 values)"), "{b}");
        assert!(b.contains("For issue Synaptext#27 only"), "{b}");
        assert!(b.contains("**MEG · listening · word retrieval** (published)"), "{b}");
        let row = b.lines().find(|l| l.contains("0.223")).unwrap();
        assert!(row.contains("| 0.223 | 0.220 (synthetic input) | +0.003 |"), "{row}");
        assert_eq!(
            (difference(0.0549 - 0.0586, 4), difference(0.656 - 0.738, 3)),
            ("\u{2212}0.0037".into(), "\u{2212}0.082".into())
        );
        assert!(
            row.ends_with("| published: [Jayalath & Parker Jones 2026, Fig. 1b](https://arxiv.org/abs/2609.40359) |"),
            "{row}"
        );
    }

    #[test]
    fn no_file_is_no_block_and_a_bad_file_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load(dir.path()).unwrap().is_none());
        for (bad, why) in [
            (ONE.replace("https://arxiv.org/abs/2609.40359", "arxiv 2609.40359"), "one https:// address"),
            (ONE.replace("Fig. 1b\"", "Fig. 1b | p.2\""), "one line without '|'"),
            (ONE.replace("synthetic_input", "synthetic"), "unknown variant"),
            (ONE.replace("issue = \"OpenUploading/Synaptext#27\"\n", ""), "missing field `issue`"),
        ] {
            let e = format!("{:#}", load_text(&bad).map(|_| ()).unwrap_err());
            assert!(e.contains(why), "{why}: {e}");
        }
        let empty = "issue = \"x\"\nexception = \"y\"\n";
        assert!(format!("{:#}", load_text(empty).unwrap_err()).contains("no [[comparison]]"));
    }
}
