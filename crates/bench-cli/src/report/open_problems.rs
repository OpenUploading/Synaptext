//! The "Open problems from the measurements" table of docs/research.md, written by `synaptext dashboard` between
//! `<!-- open-problems:start -->` and `<!-- open-problems:end -->`.
//!
//! One row per quantity of the README figure (`pipeline/figure.toml`, read from the records): our measured value,
//! the controls we ran on the same split that it is separated from and those it is not, and a statement of what is
//! still open, built from those two lists and the row's `caveat`. Our measured values and controls only
//! (docs/protocol.md §1): no published value, gap or tolerance, and no judgement of a paper. The rule is a screen,
//! written on the page: a
//! value is separated from a control when it is better by more than its margin, twice the seed SD, and at least
//! 0.01 on the metric's 0–1 scale. The records keep the tests themselves (permutation p-values). A docs/research.md
//! without the markers is left alone; `synaptext dashboard --check` fails when the table is stale.

use super::figure::{self, Direction, Figure, Kind, Row};
use super::markdown::{cell, NONE};
use super::readme;
use anyhow::Result;
use std::fmt::Write;
use std::path::{Path, PathBuf};

pub const START: &str = "<!-- open-problems:start -->";
pub const END: &str = "<!-- open-problems:end -->";
/// The page, relative to the repository root.
pub const PAGE: &str = "docs/research.md";
/// The smallest margin, on the metric's 0–1 scale.
pub const MIN_MARGIN: f64 = 0.01;

/// The margin a value must clear to be separated from a control: twice the seed SD, at least [`MIN_MARGIN`].
pub fn margin(r: &Row) -> f64 {
    r.spread.map_or(MIN_MARGIN, |sd| (2.0 * sd).max(MIN_MARGIN))
}

/// How much better the measured value is than `control`, in the metric's own direction.
fn better_by(r: &Row, control: f64) -> f64 {
    match r.direction {
        Direction::Higher => r.measured - control,
        Direction::Lower => control - r.measured,
    }
}

/// Controls with their values.
type Controls = Vec<(Kind, f64)>;

/// Whether as many participants above their own permutation null (p < 0.05, each) would often be seen with no signal
/// in any of them: the chance of at least `k` of `n` at 5% each is itself 5% or more (1 of 10: 40%). None when the
/// record has no per-participant tests.
fn participants_as_by_chance(r: &Row) -> Option<bool> {
    let (k, n) = r.above_null?;
    let (mut below, mut term) = (0.0, 0.95f64.powi(n as i32));
    for i in 0..k {
        below += term;
        term *= (n - i) as f64 / (i + 1) as f64 * (0.05 / 0.95);
    }
    Some(1.0 - below >= 0.05)
}

/// The controls a row is separated from, and those it is not, in the row's order. Chance and the permutation null
/// also need the participants' own tests, where the record has them: a mean a little above chance with 1 of 10
/// participants above their null is not separated from it.
pub fn split(r: &Row) -> (Controls, Controls) {
    let m = margin(r);
    let few = participants_as_by_chance(r) == Some(true);
    r.controls
        .iter()
        .copied()
        .partition(|(k, c)| better_by(r, *c) > m && !(few && matches!(k, Kind::Chance | Kind::Null)))
}

/// A control on the input or the labels (the same model given other input or labels), rather than a statistical
/// baseline (chance, a permutation null) or a constant prediction.
fn on_input(k: Kind) -> bool {
    matches!(
        k,
        Kind::Noise
            | Kind::Zero
            | Kind::Shuffled
            | Kind::TimeShifted
            | Kind::NoiseTrained
            | Kind::TimingOnly
            | Kind::ShuffledLabels
            | Kind::Substitute
    )
}

fn words(cs: &[(Kind, f64)]) -> String {
    let w: Vec<&str> = cs.iter().map(|(k, _)| k.word()).collect();
    match w.as_slice() {
        [] => String::new(),
        [one] => (*one).to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// "its noise control", "its noise and zero controls": the controls named, never "the others", so a row says which
/// controls it is and is not separated from.
fn its_controls(cs: &[(Kind, f64)]) -> String {
    format!("its {} control{}", words(cs), if cs.len() == 1 { "" } else { "s" })
}

fn values(cs: &[(Kind, f64)]) -> String {
    if cs.is_empty() {
        return NONE.to_string();
    }
    cs.iter().map(|(k, x)| format!("{} {}", k.word(), figure::value(*x))).collect::<Vec<_>>().join(" · ")
}

/// What the row leaves open: from its two lists, then the controls that gave no output to score, then the row's own
/// caveat, which says what the controls run so far cannot show.
pub fn open(r: &Row) -> String {
    let silent: String = r
        .no_output
        .iter()
        .filter(|o| o.is_total())
        .map(|o| format!(" Its {} control gave no output (0 samples).", o.kind.word()))
        .collect();
    let missing = r.missing.map(|k| format!(" No {} control has been run for it yet.", k.word())).unwrap_or_default();
    let caveat = r.caveat.as_ref().map(|c| format!(" {c}")).unwrap_or_default();
    let by_value = if r.controls.is_empty() && !silent.is_empty() {
        "No control gave a value to compare with.".into()
    } else {
        open_by_value(r)
    };
    format!("{by_value}{silent}{missing}{caveat}")
}

fn open_by_value(r: &Row) -> String {
    let (sep, not) = split(r);
    if r.controls.is_empty() {
        return "No control has been run for this quantity yet.".into();
    }
    if !not.is_empty() {
        let tail = if sep.is_empty() { String::new() } else { format!("; separated from {}", its_controls(&sep)) };
        return format!("Not yet separated from {}{tail}.", its_controls(&not));
    }
    if r.controls.iter().any(|(k, _)| on_input(*k)) {
        "Separated from every control listed here.".into()
    } else {
        format!("Separated from {}; no noise, zero or shuffled input has been run for it yet.", its_controls(&sep))
    }
}

/// Where an experiment stands against the controls on its input (noise, zero, shuffled and the like) over all its
/// quantities in the figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standing {
    /// At least one quantity is separated from every input control it was run with.
    Separated,
    /// Input controls were run, and no quantity is separated from all of its own.
    NotSeparated,
    /// No quantity has an input control yet.
    NoInputControl,
}

/// Whether the row was run with a control on its input.
fn has_input(r: &Row) -> bool {
    r.controls.iter().any(|(k, _)| on_input(*k))
}

/// Whether the row is separated from every input control it needs: those it was run with, and none is `missing`.
fn cleared(r: &Row) -> bool {
    has_input(r) && r.missing.is_none() && !split(r).1.iter().any(|(k, _)| on_input(*k))
}

/// One experiment's standing (its rows in the figure). A row that lacks an input control it needs (`missing` in
/// pipeline/figure.toml) does not make its experiment separated.
pub fn standing<'a>(rows: impl IntoIterator<Item = &'a Row>) -> Standing {
    let mut any_input = false;
    for r in rows {
        if cleared(r) {
            return Standing::Separated;
        }
        any_input |= has_input(r);
    }
    if any_input {
        Standing::NotSeparated
    } else {
        Standing::NoInputControl
    }
}

/// A row's reference controls: its permutation null when it has one, else chance; and a constant prediction where one
/// was run, which can score above both (E4.1, E4.2). Random text in place of the prediction (E4.13, E4.14) is not one:
/// those rows' open cells name each control.
fn reference(r: &Row) -> Vec<(Kind, f64)> {
    let null = r.controls.iter().any(|(k, _)| *k == Kind::Null);
    let first = if null { Kind::Null } else { Kind::Chance };
    r.controls.iter().copied().filter(|(k, _)| *k == first || *k == Kind::Constant).collect()
}

/// What a reference control is called: a null by its `note` in pipeline/figure.toml when it has one.
fn reference_name(r: &Row, k: Kind) -> String {
    match k {
        Kind::Null => {
            r.notes.iter().find(|(nk, _)| *nk == k).map(|(_, n)| n.clone()).unwrap_or_else(|| "permutation null".into())
        }
        Kind::Constant => "constant prediction".into(),
        other => other.word().into(),
    }
}

/// " (2 of 3 quantities separated from their reference: pairing null within participant 0.064, 0.066)": how many
/// of an experiment's quantities with a reference are separated from all of it, by the table's own rule ([`split`]), and
/// the reference values of those (of all of them when none is). Empty when no quantity has a reference.
pub fn reference_note(rows: &[Row]) -> String {
    let with: Vec<&Row> = rows.iter().filter(|r| !reference(r).is_empty()).collect();
    if with.is_empty() {
        return String::new();
    }
    let clear: Vec<&Row> = with
        .iter()
        .copied()
        .filter(|r| {
            let not = split(r).1;
            !reference(r).iter().any(|(k, _)| not.iter().any(|(n, _)| n == k))
        })
        .collect();
    let shown = if clear.is_empty() { &with } else { &clear };
    // Each reference name with its distinct values, in first-seen order.
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    for r in shown {
        for (k, x) in reference(r) {
            let (name, v) = (reference_name(r, k), figure::value(x));
            match groups.iter_mut().find(|(n, _)| *n == name) {
                Some((_, vs)) if !vs.contains(&v) => vs.push(v),
                Some(_) => {}
                None => groups.push((name, vec![v])),
            }
        }
    }
    let refs = groups.iter().map(|(n, vs)| format!("{n} {}", vs.join(", "))).collect::<Vec<_>>().join("; ");
    let (m, n) = (with.len(), clear.len());
    if n == 0 {
        return if m == 1 {
            format!(" (its quantity is not separated from its reference: {refs})")
        } else {
            format!(" (none of its {m} quantities is separated from its reference: {refs})")
        };
    }
    let (q, their) = if m == 1 { ("quantity", "its") } else { ("quantities", "their") };
    format!(" ({n} of {m} {q} separated from {their} reference: {refs})")
}

/// ", 2 of 3 quantities": how many of an experiment's quantities with an input control are separated from every input
/// control they need, where some are and some are not.
fn cleared_note(rows: &[Row]) -> String {
    let (k, n) = (rows.iter().filter(|r| cleared(r)).count(), rows.iter().filter(|r| has_input(r)).count());
    if k == 0 || k == n {
        String::new()
    } else {
        format!(", {k} of {n} quantities")
    }
}

/// Three lines naming the experiments by their standing, each with its [`cleared_note`] and [`reference_note`]; a line
/// with none is left out.
fn summary(f: &Figure) -> String {
    let mut by: [Vec<String>; 3] = Default::default();
    for p in f.families.iter().flat_map(|fam| &fam.panels).filter(|p| !p.rows.is_empty()) {
        let i = match standing(&p.rows) {
            Standing::NotSeparated => 0,
            Standing::NoInputControl => 1,
            Standing::Separated => 2,
        };
        by[i].push(format!("{}{}{}", p.name, cleared_note(&p.rows), reference_note(&p.rows)));
    }
    let heads = [
        "No quantity separated from every input control it needs (noise, zero, shuffled or timing-only input)",
        "No input control run yet",
        "At least one quantity separated from every input control run for it",
    ];
    let mut s = String::new();
    for (head, names) in heads.iter().zip(&by) {
        if !names.is_empty() {
            let _ = writeln!(s, "- **{head}:** {}.", names.join("; "));
        }
    }
    s
}

/// The table's Markdown, without the markers. Links go to results/README.md, one level up from docs/.
pub fn block(fig: Option<&Figure>) -> String {
    let mut s = String::from(
        "<!-- Generated by `synaptext dashboard` from pipeline/figure.toml and the records under results/; do not edit by \
         hand. -->\n\n",
    );
    let Some(f) = fig.filter(|f| f.rows().next().is_some()) else {
        s.push_str("No measured values yet.\n");
        return s;
    };
    let _ = writeln!(
        s,
        "A value is *separated* from a control when it is better than the control by more than its margin: twice its \
         seed SD, and at least {MIN_MARGIN} on the metric's 0–1 scale (a single run has no SD, so its margin is \
         {MIN_MARGIN}). Where the record tests each participant, chance and the permutation null also need more \
         participants above their own null than no signal would often give (3 of 10 at p < 0.05). This is a screen, not a test; the records hold the tests. A quantity's *reference* is its \
         permutation null when it has one, else chance, and a constant prediction where one was run: the lines \
         below say how many quantities of each experiment are separated from theirs, so an experiment without input \
         controls is not read as one without signal.\n"
    );
    s.push_str(&summary(f));
    s.push('\n');
    s.push_str(
        "| Experiment | Measured quantity | Measured | Separated from | Not separated from | Open |\n\
         |---|---|---:|---|---|---|\n",
    );
    for (p, r) in f.rows() {
        let exp = match p.phase {
            Some(_) => format!("[{}](../results/README.md#{})", cell(&p.name), p.experiment),
            None => cell(&p.name),
        };
        let (sep, not) = split(r);
        let mut separated = values(&sep);
        if let Some(t) = r.above_null_text() {
            separated = format!("{separated}; {t}");
        }
        let _ = writeln!(
            s,
            "| {exp} | {} ({}, {}) | {} | {} | {} | {} |",
            cell(&r.label),
            cell(&r.metric),
            r.direction.text(),
            figure::measured_text(r),
            separated,
            values(&not),
            open(r),
        );
    }
    s
}

pub fn path(repo: &Path) -> PathBuf {
    repo.join(PAGE)
}

/// docs/research.md with its table as `synaptext dashboard` would write it, when the page has the markers.
pub fn outputs(repo: &Path, fig: Option<&Figure>) -> Result<Vec<(PathBuf, String)>> {
    let page = path(repo);
    let Ok(text) = std::fs::read_to_string(&page) else { return Ok(Vec::new()) };
    Ok(readme::splice_between(&text, START, END, PAGE, &block(fig))?.map(|new| vec![(page, new)]).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(direction: Direction, measured: f64, spread: Option<f64>, controls: &[(Kind, f64)]) -> Row {
        Row {
            label: "q".into(),
            metric: "m".into(),
            direction,
            held_out: "session".into(),
            task: super::super::figure::Task::WordClassification,
            modality: None,
            paradigm: None,
            primary: None,
            method_url: None,
            test_time: None,
            caveat: None,
            missing: None,
            no_primary: None,
            measured,
            spread,
            controls: controls.to_vec(),
            notes: vec![],
            run_id: "r1".into(),
            record: "fam/m".into(),
            source: None,
            runs: vec!["r1".into()],
            control_records: vec![],
            no_output: vec![],
            above_null: None,
        }
    }

    #[test]
    fn a_value_is_separated_only_beyond_twice_its_seed_sd_and_at_least_one_point() {
        // 0.088 ± 0.011 against noise 0.106 and zero 0.080: neither is cleared (margin 0.022).
        let r = row(Direction::Higher, 0.088, Some(0.011), &[(Kind::Noise, 0.106), (Kind::Zero, 0.080)]);
        let (sep, not) = split(&r);
        assert!(sep.is_empty() && not.len() == 2);
        assert_eq!(open(&r), "Not yet separated from its noise and zero controls.");
        // One run, no SD: the margin is 0.01.
        let r = row(Direction::Higher, 0.30, None, &[(Kind::Chance, 0.25), (Kind::Null, 0.295)]);
        assert_eq!(split(&r).0, vec![(Kind::Chance, 0.25)]);
        assert_eq!(open(&r), "Not yet separated from its null control; separated from its chance control.");
        // Below chance is not separated either.
        let r = row(Direction::Higher, 0.222, None, &[(Kind::Chance, 0.25)]);
        assert_eq!(open(&r), "Not yet separated from its chance control.");
    }

    /// 1 of 10 participants above their own null is what no signal gives 40% of the time, so the mean's 0.013 above
    /// chance does not separate the row; 7 of 10 do. A control on the input is not judged by those tests.
    #[test]
    fn chance_and_the_null_also_need_the_participants_own_tests() {
        let mut r =
            row(Direction::Higher, 0.263, None, &[(Kind::Chance, 0.25), (Kind::Null, 0.25), (Kind::Noise, 0.24)]);
        assert_eq!(split(&r).1, vec![], "no per-participant tests: the margin alone");
        for (above, separated) in
            [((0, 10), false), ((1, 10), false), ((2, 10), false), ((3, 10), true), ((7, 10), true)]
        {
            r.above_null = Some(above);
            let (sep, not) = split(&r);
            assert_eq!(not.is_empty(), separated, "{above:?}");
            assert!(sep.contains(&(Kind::Noise, 0.24)), "{above:?}");
        }
        r.above_null = Some((1, 10));
        assert_eq!(open(&r), "Not yet separated from its chance and null controls; separated from its noise control.");
    }

    /// A control that gave no output is named in the Open cell, never read as a control not yet run; a time-shifted
    /// input counts as a control on the input.
    #[test]
    fn a_control_with_no_output_is_named_and_time_shifted_input_is_on_the_input() {
        let silent = figure::NoOutput { kind: Kind::Noise, silent: 3, of: 3 };
        let mut r = row(Direction::Higher, 0.6, Some(0.01), &[]);
        r.no_output = vec![silent];
        assert_eq!(open(&r), "No control gave a value to compare with. Its noise control gave no output (0 samples).");
        let mut r = row(Direction::Higher, 0.6, Some(0.01), &[(Kind::TimeShifted, -0.04)]);
        r.no_output = vec![silent];
        assert_eq!(open(&r), "Separated from every control listed here. Its noise control gave no output (0 samples).");
        // A caveat ends the cell, whatever the controls say, and does not change where the row stands.
        r.caveat = Some("No control tests the word timing.".into());
        assert_eq!(
            open(&r),
            "Separated from every control listed here. Its noise control gave no output (0 samples). No control \
             tests the word timing."
        );
        assert_eq!(standing([&r]), Standing::Separated);
    }

    #[test]
    fn lower_is_better_metrics_are_turned_around() {
        // WER 0.934 against a null of 0.966: better by 0.032.
        let r = row(Direction::Lower, 0.934, None, &[(Kind::Null, 0.966)]);
        assert_eq!(split(&r).0.len(), 1);
        assert_eq!(
            open(&r),
            "Separated from its null control; no noise, zero or shuffled input has been run for it yet."
        );
        let r = row(Direction::Lower, 0.97, None, &[(Kind::Null, 0.966), (Kind::Shuffled, 0.99)]);
        assert_eq!(open(&r), "Not yet separated from its null control; separated from its shuffled control.");
        let r = row(Direction::Higher, 0.9, Some(0.003), &[(Kind::Chance, 0.77), (Kind::Shuffled, 0.5)]);
        assert_eq!(open(&r), "Separated from every control listed here.");
        assert_eq!(open(&row(Direction::Higher, 0.5, None, &[])), "No control has been run for this quantity yet.");
    }

    /// The Open cell names the controls on both sides, never "the others": with one control left on either side, the
    /// reader could not tell which.
    #[test]
    fn the_open_cell_names_the_separated_controls_too() {
        // E4.14's first run, 0.054 ± 0.0016 (margin 0.01): random words 0.011 is cleared; random sentence 0.066 and
        // noise 0.053 are not.
        let r = row(
            Direction::Higher,
            0.054,
            Some(0.0016),
            &[(Kind::RandomSentence, 0.066), (Kind::RandomWords, 0.011), (Kind::Noise, 0.053)],
        );
        assert_eq!(
            open(&r),
            "Not yet separated from its random sentence and noise controls; separated from its random words control."
        );
        // 0.074 ± 0.011 (margin 0.022): random words 0.018 and noise 0.0097 are cleared; random sentence 0.075 is not.
        let r = row(
            Direction::Higher,
            0.074,
            Some(0.011),
            &[(Kind::RandomSentence, 0.075), (Kind::RandomWords, 0.018), (Kind::Noise, 0.0097)],
        );
        assert_eq!(
            open(&r),
            "Not yet separated from its random sentence control; separated from its random words and noise controls."
        );
    }

    #[test]
    fn the_table_holds_measured_values_and_controls_only_and_is_spliced_between_its_markers() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        std::fs::create_dir_all(repo.join("docs")).unwrap();
        std::fs::write(repo.join(PAGE), format!("# Page\n\nbefore\n\n{START}\nold\n{END}\n\nafter\n")).unwrap();
        let out = outputs(repo, None).unwrap();
        assert_eq!(out.len(), 1);
        let text = &out[0].1;
        assert!(text.starts_with("# Page\n\nbefore\n\n<!-- open-problems:start -->\n<!-- Generated"), "{text}");
        assert!(text.contains("No measured values yet.\n<!-- open-problems:end -->\n\nafter\n"), "{text}");
        let lower = block(None).to_lowercase();
        for word in ["published", "tolerance", "reproduc", "verdict"] {
            assert!(!lower.contains(word), "{word}");
        }
        // No markers: the page is left alone. Two start markers: an error.
        std::fs::write(repo.join(PAGE), "# Page\n").unwrap();
        assert!(outputs(repo, None).unwrap().is_empty());
        std::fs::write(repo.join(PAGE), format!("{START}\n{START}\n{END}\n")).unwrap();
        assert!(outputs(repo, None).is_err());
    }

    #[test]
    fn one_row_per_figure_quantity_named_and_linked_to_its_results_anchor() {
        let panel = figure::Panel {
            experiment: "E2.2".into(),
            name: "EEG-To-Text · ZuCo 1.0".into(),
            phase: Some(2),
            datasets: vec![],
            participants: None,
            seeds: Some(3),
            rows: vec![
                row(Direction::Higher, 0.088, Some(0.011), &[(Kind::Noise, 0.106), (Kind::Zero, 0.080)]),
                row(Direction::Higher, 0.377, Some(0.0045), &[(Kind::Noise, 0.30)]),
            ],
            headline: 0,
        };
        let fig = Figure {
            families: vec![figure::Family {
                name: "Reading · EEG → text".into(),
                panels: vec![panel],
                not_started: vec![],
            }],
            elsewhere: vec![],
        };
        let b = block(Some(&fig));
        assert_eq!(b.matches("\n| [EEG-To-Text · ZuCo 1.0](../results/README.md#E2.2) |").count(), 2, "{b}");
        assert!(
            b.contains(
                "| q (m, higher is better) | 0.088 ± 0.011 | — | noise 0.106 · zero 0.080 | Not yet separated from its \
                 noise and zero controls. |"
            ),
            "{b}"
        );
        assert!(b.contains("| 0.377 ± 0.0045 | noise 0.300 | — | Separated from every control listed here. |"), "{b}");
    }

    #[test]
    fn an_experiment_stands_by_its_best_quantity_against_its_input_controls() {
        let not = row(Direction::Higher, 0.088, Some(0.011), &[(Kind::Noise, 0.106), (Kind::Zero, 0.080)]);
        let sep = row(Direction::Higher, 0.30, None, &[(Kind::Shuffled, 0.2), (Kind::Null, 0.295)]);
        let stat = row(Direction::Higher, 0.30, None, &[(Kind::Chance, 0.25)]);
        assert_eq!(standing([&not]), Standing::NotSeparated);
        // Separated from its input control; the null is not an input control.
        assert_eq!(standing([&not, &sep]), Standing::Separated);
        assert_eq!(standing([&stat]), Standing::NoInputControl);
        assert_eq!(standing([&stat, &not]), Standing::NotSeparated);
        // E4.3: 100% of training scores no higher than timing-only input; 13% needs that control and was not given it,
        // so it does not make the experiment separated.
        let full = row(Direction::Higher, 0.617, Some(0.002), &[(Kind::Noise, 0.2), (Kind::TimingOnly, 0.634)]);
        let mut part = row(Direction::Higher, 0.56, Some(0.013), &[(Kind::Noise, 0.2)]);
        assert_eq!(standing([&full, &part]), Standing::Separated);
        part.missing = Some(Kind::TimingOnly);
        assert_eq!(
            open(&part),
            "Separated from every control listed here. No timing-only control has been run for it yet."
        );
        assert_eq!(open(&full), "Not yet separated from its timing-only control; separated from its noise control.");
        assert_eq!(standing([&full, &part]), Standing::NotSeparated);
        assert_eq!(cleared_note(&[full.clone(), part.clone()]), "");
        // E4.12: one decoder's rows are clear of their input controls, the other's is not.
        assert_eq!(cleared_note(&[full, sep.clone(), sep.clone()]), ", 2 of 3 quantities");
        assert_eq!(cleared_note(&[sep, stat]), "");
        // Every control without output: the control the row lacks and its caveat are still named.
        part.controls.clear();
        part.no_output = vec![figure::NoOutput { kind: Kind::Noise, silent: 1, of: 1 }];
        part.caveat = Some("One caveat.".into());
        assert_eq!(
            open(&part),
            "No control gave a value to compare with. Its noise control gave no output (0 samples). No timing-only \
             control has been run for it yet. One caveat."
        );
    }

    #[test]
    fn the_reference_is_the_null_when_there_is_one_named_by_its_note() {
        let mut a = row(Direction::Higher, 0.087, Some(0.005), &[(Kind::Chance, 0.034), (Kind::Null, 0.064)]);
        a.notes = vec![(Kind::Null, "pairing null within participant".into())];
        let mut b = row(Direction::Higher, 0.0865, Some(0.0017), &[(Kind::Chance, 0.034), (Kind::Null, 0.066)]);
        b.notes = a.notes.clone();
        // 0.0456 against 0.037: better by less than 0.01.
        let mut c = row(Direction::Higher, 0.0456, None, &[(Kind::Chance, 0.034), (Kind::Null, 0.037)]);
        c.notes = a.notes.clone();
        assert_eq!(
            reference_note(&[a, b, c]),
            " (2 of 3 quantities separated from their reference: pairing null within participant 0.064, 0.066)"
        );
        // No null: chance, and a constant prediction where there is one.
        let d = row(Direction::Higher, 0.119, Some(0.0002), &[(Kind::Chance, 0.044), (Kind::Constant, 0.103)]);
        assert_eq!(
            reference_note(&[d]),
            " (1 of 1 quantity separated from its reference: chance 0.044; constant prediction 0.103)"
        );
        let e = row(Direction::Higher, 0.222, None, &[(Kind::Chance, 0.25)]);
        assert_eq!(
            reference_note(std::slice::from_ref(&e)),
            " (its quantity is not separated from its reference: chance 0.250)"
        );
        let two = [e.clone(), row(Direction::Higher, 0.24, None, &[(Kind::Chance, 0.25)])];
        assert_eq!(reference_note(&two), " (none of its 2 quantities is separated from its reference: chance 0.250)");
        let f = row(Direction::Higher, 0.3, None, &[(Kind::Noise, 0.2)]);
        assert_eq!(reference_note(&[f]), "");
    }

    /// E4.2's shape: the constant prediction scores above the circular-shift null, so the line names both and a value
    /// between them is not separated.
    #[test]
    fn a_constant_prediction_stays_in_the_reference_beside_a_null() {
        let controls = [(Kind::Chance, 0.044), (Kind::Null, 0.081), (Kind::Constant, 0.103)];
        let mut a = row(Direction::Higher, 0.119, Some(0.0002), &controls);
        a.notes = vec![(Kind::Null, "circular-shift null".into())];
        assert_eq!(
            reference_note(std::slice::from_ref(&a)),
            " (1 of 1 quantity separated from its reference: circular-shift null 0.081; constant prediction 0.103)"
        );
        a.measured = 0.095;
        assert_eq!(
            reference_note(&[a]),
            " (its quantity is not separated from its reference: circular-shift null 0.081; constant prediction 0.103)"
        );
    }

    /// E1.1's shape: a mean 0.013 above the null with 1 of 10 participants above their own is not separated in the
    /// table, so the line above it does not count it either.
    #[test]
    fn the_reference_line_counts_as_the_table_does() {
        let mut few = row(Direction::Higher, 0.263, None, &[(Kind::Chance, 0.25), (Kind::Null, 0.25)]);
        few.above_null = Some((1, 10));
        let mut many = row(Direction::Higher, 0.321, None, &[(Kind::Chance, 0.25), (Kind::Null, 0.25)]);
        many.above_null = Some((7, 10));
        assert_eq!(open(&few), "Not yet separated from its chance and null controls.");
        assert_eq!(
            reference_note(std::slice::from_ref(&few)),
            " (its quantity is not separated from its reference: permutation null 0.250)"
        );
        assert_eq!(
            reference_note(&[few, many]),
            " (1 of 2 quantities separated from their reference: permutation null 0.250)"
        );
    }
}
