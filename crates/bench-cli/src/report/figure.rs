//! The results figures, written by `synaptext dashboard`, each in a light version and a dark one for GitHub's dark
//! theme:
//!
//! - the README figure at the top of README.md's results section (docs/figures/results.svg, results-dark.svg): one
//!   headline value per experiment, a dumbbell on one shared 0–1 axis from the strongest control we ran to our
//!   measured value, with the signed difference written at the right;
//! - the detail figure (docs/figures/results-detail.svg, results-detail-dark.svg), linked from the README and
//!   results/README.md: every measured quantity against every control.
//!
//! Both show only our own measured values, each against the controls we ran ourselves on the same split
//! (docs/protocol.md §1: no human-facing page shows published values). What they
//! draw is declared in `pipeline/figure.toml`: one panel per experiment, one row per measured quantity, each value a
//! JSON pointer into a record under results/. Panels are grouped by family (the plan's phase) in plan order; a panel
//! whose record does not exist yet is "not yet run", and each family lists the plan's experiments that have
//! not started.
//!
//! In the detail figure a row is a strip over its metric's whole scale, 0 to 1 (every metric drawn is a fraction),
//! oriented so that better is to the right (a lower-is-better metric's axis is turned around, and the row says so):
//! the measured value is a dot (with ±1 seed SD where the record has one), each control has its own mark, and the
//! values are written out at the right. The whole scale keeps a small difference looking small; the written values
//! give the detail.
//!
//! In the README figure each experiment has one row, its headline: the row marked `headline = true` in its panel, or
//! the first. A headline row must be higher-is-better, so that one axis serves every row; `pipeline/figure.toml`
//! is refused otherwise. The ring is the row's strongest control, the one with the highest value among all its
//! controls, chance included: the best score with the brain signal removed or scrambled. The filled dot is our measured value; the number at the right is measured minus that
//! control.
//!
//! The SVG is text with no timestamp, so the same inputs give the same bytes and `synaptext dashboard --check` can tell
//! when a committed figure is stale. Text widths are estimated from character counts (no font is read), so long
//! labels are cut with an ellipsis rather than overflowing.

use super::markdown::cell;
use super::plan::{Phase, Status};
use super::readme;
use super::records;
use super::verdict::Report;
use crate::config::{Dataset, Experiment};
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};

/// What the figure draws, relative to the repository root.
pub const SPEC: &str = "pipeline/figure.toml";
/// The README figure for GitHub's light theme, relative to the repository root.
pub const LIGHT: &str = "docs/figures/results.svg";
/// The README figure for GitHub's dark theme.
pub const DARK: &str = "docs/figures/results-dark.svg";
/// The detail figure (every quantity, every control) for GitHub's light theme.
pub const DETAIL_LIGHT: &str = "docs/figures/results-detail.svg";
/// The detail figure for GitHub's dark theme.
pub const DETAIL_DARK: &str = "docs/figures/results-detail-dark.svg";

// ---------------------------------------------------------------------------------------------------------------
// pipeline/figure.toml

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SpecFile {
    /// The plan phases (families) the figure covers; all phases with a panel or a not-started experiment when absent.
    phases: Option<Vec<u32>>,
    #[serde(default)]
    panel: Vec<PanelSpec>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PanelSpec {
    experiment: String,
    record: String,
    tag: Option<String>,
    held_out: String,
    /// The task every row of the panel decodes, unless a row names its own.
    task: Option<Task>,
    /// The recorded signal and the paradigm (a row may name its own paradigm): with the task, the table's group.
    modality: Option<Modality>,
    paradigm: Option<Paradigm>,
    /// The control each row is compared with in the table, fixed for the group (a row may name its own).
    primary: Option<PrimarySpec>,
    /// The method's paper or protocol.
    method_url: Option<String>,
    /// What the model is given at test time besides the neural signal (candidates, a reference prefix, word count).
    test_time: Option<String>,
    /// What the controls run so far leave untested, as one or more sentences, shown wherever the controls are read.
    caveat: Option<String>,
    #[serde(default)]
    row: Vec<RowSpec>,
}

/// A row's primary control: its type, as the table names it, and the control kind of the row it reads.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct PrimarySpec {
    #[serde(rename = "type")]
    ty: ControlType,
    kind: Kind,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RowSpec {
    label: String,
    metric: String,
    direction: Direction,
    measured: Pointer,
    spread: Option<Pointer>,
    held_out: Option<String>,
    /// The task this row decodes (overrides the panel's).
    task: Option<Task>,
    /// The paradigm, primary control and test-time information of this row (each overrides the panel's).
    paradigm: Option<Paradigm>,
    primary: Option<PrimarySpec>,
    test_time: Option<String>,
    /// This row's caveat (overrides the panel's).
    caveat: Option<String>,
    /// A control this row needs, because another quantity of the same model was given it, and that has not been run.
    missing: Option<Kind>,
    /// Why the row has no value for its primary control, when the reason is not that the control was never run.
    no_primary: Option<String>,
    record: Option<String>,
    tag: Option<String>,
    /// The row's values come from a re-score of its record's saved outputs, committed under docs/audits/: `measured`,
    /// `spread` and every control's `at` point into that file instead of the record.
    rescore: Option<RescoreSpec>,
    /// The row reads the latest record whose `summary` has this key (a condition such as `train13`), so two rows of
    /// one directory can read the records of two runs: the rule `synaptext report` applies to a target's condition.
    condition: Option<String>,
    /// The panel's row in the README figure (at most one per panel; the first row when none is marked).
    #[serde(default)]
    headline: bool,
    #[serde(default)]
    controls: Vec<ControlSpec>,
    /// How many participants score above their own permutation null (p < 0.05), read from the row's record.
    above_null: Option<AboveNullSpec>,
}

/// `share` points to the fraction of participants above their permutation null, `of` to the number of participants;
/// their product must be a whole number.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AboveNullSpec {
    share: String,
    of: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ControlSpec {
    kind: Kind,
    at: Option<Pointer>,
    /// A nominal chance level, from the task rather than a run (chance only, with a `note`).
    value: Option<f64>,
    note: Option<String>,
    record: Option<String>,
    tag: Option<String>,
    /// The sample count of each value `at` points to, one pointer for each, in the same order. A value that is null
    /// where its count is 0 is a control that produced nothing to score: shown as "no output (0 samples)", never as a
    /// value. Without `samples`, every value must be a number.
    samples: Option<Pointer>,
}

/// A re-score of a run's saved outputs with no retraining (E2.5 on fewer test rows): `file` is a JSON file under
/// docs/audits/, and `run` points to the run id it re-scored in that file, which must be the run the row reads, or the
/// run that the row's record scores again (`rescored_from`).
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RescoreSpec {
    file: String,
    run: String,
}

/// The directory a re-score file must be in.
pub const AUDITS: &str = "docs/audits/";

/// What a row decodes, so that a reader compares only rows of one task: word retrieval is not sentence decoding, and
/// a teacher-forced sentence score is not an open-vocabulary one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Task {
    /// A closed set of words, each trial one class (inner speech: four words).
    WordClassification,
    /// A closed set of keys, each keystroke one class (EEG typing).
    KeystrokeClassification,
    /// Speech against silence, window by window.
    SpeechDetection,
    /// A closed set of phonemes, window by window.
    PhonemeClassification,
    /// The heard word among a set of candidate words.
    WordRetrieval,
    /// The heard speech segment among a set of candidate audio segments.
    AudioRetrieval,
    /// The read sentence among a set of candidate sentences (GLIM: matched after text generation).
    SentenceRetrieval,
    /// Sentence text scored with the reference fed in as the decoder's prefix (teacher forcing).
    ControlledSentenceDecoding,
    /// Sentence text generated with no reference prefix and no fixed vocabulary.
    OpenVocabularySentenceDecoding,
    /// The meaning of continuous speech, decoded as text against the story (Tang et al.).
    ContinuousSemanticDecoding,
    /// The audio of speech, as a spectrogram or synthesized sound.
    SpeechReconstruction,
}

impl Task {
    /// The words the tables show.
    pub fn text(self) -> &'static str {
        match self {
            Task::WordClassification => "word classification",
            Task::KeystrokeClassification => "keystroke classification",
            Task::SpeechDetection => "speech detection",
            Task::PhonemeClassification => "phoneme classification",
            Task::WordRetrieval => "word retrieval",
            Task::AudioRetrieval => "audio retrieval",
            Task::SentenceRetrieval => "sentence retrieval",
            Task::ControlledSentenceDecoding => "controlled sentence decoding",
            Task::OpenVocabularySentenceDecoding => "open-vocabulary sentence decoding",
            Task::ContinuousSemanticDecoding => "continuous semantic decoding",
            Task::SpeechReconstruction => "speech reconstruction",
        }
    }
}

/// The recorded signal, invasive first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Intracortical,
    Ecog,
    Seeg,
    Eeg,
    Meg,
    Fmri,
}

impl Modality {
    pub fn text(self) -> &'static str {
        match self {
            Modality::Intracortical => "Intracortical",
            Modality::Ecog => "ECoG",
            Modality::Seeg => "sEEG",
            Modality::Eeg => "EEG",
            Modality::Meg => "MEG",
            Modality::Fmri => "fMRI",
        }
    }
}

/// What the participant does: produced speech (attempted, overt, inner) before perception (reading, listening).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Paradigm {
    AttemptedSpeech,
    OvertSpeech,
    InnerSpeech,
    Typing,
    Reading,
    Listening,
}

impl Paradigm {
    pub fn text(self) -> &'static str {
        match self {
            Paradigm::AttemptedSpeech => "attempted speech",
            Paradigm::OvertSpeech => "overt speech",
            Paradigm::InnerSpeech => "inner speech",
            Paradigm::Typing => "typing",
            Paradigm::Reading => "reading",
            Paradigm::Listening => "listening",
        }
    }
}

/// The type of a primary control, as the tables name it. The types that read one of our controls name the control
/// kinds they may read; the others are used only by published comparisons (pipeline/published/comparisons.toml).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlType {
    LabelShuffle,
    InputShuffle,
    PairingShuffle,
    NoiseInput,
    TimeShift,
    LmTiming,
    SyntheticInput,
    LmOnly,
    RandomSentence,
    RandomWords,
}

impl ControlType {
    pub fn text(self) -> &'static str {
        match self {
            ControlType::LabelShuffle => "label shuffle",
            ControlType::InputShuffle => "input shuffle",
            ControlType::PairingShuffle => "pairing shuffle",
            ControlType::NoiseInput => "noise input",
            ControlType::TimeShift => "time shift",
            ControlType::LmTiming => "LM + timing",
            ControlType::SyntheticInput => "synthetic input",
            ControlType::LmOnly => "LM only",
            ControlType::RandomSentence => "random sentence",
            ControlType::RandomWords => "random words",
        }
    }
    /// How the control is made, and what the difference from it tests.
    pub fn procedure(self) -> (&'static str, &'static str) {
        match self {
            ControlType::LabelShuffle => (
                "the class labels permuted within each recording session, many times",
                "performance beyond session-specific chance",
            ),
            ControlType::InputShuffle => (
                "the trained model given the test neural input of another test example",
                "dependence on the correctly paired neural input",
            ),
            ControlType::PairingShuffle => (
                "the saved predictions kept, the true targets permuted among them (within participant or session)",
                "whether the predictions identify the individual targets",
            ),
            ControlType::NoiseInput => (
                "the trained model given noise in place of the test input: Gaussian (the family's SPEC says how it is made and whether it is matched to the recording), or uniform on [0, 1) in the Wang & Ji rows, as in their evaluation code",
                "what remains once the recorded waveform is removed",
            ),
            ControlType::TimeShift => (
                "the neural signal shifted in time against the target",
                "dependence on the time-locked neural signal",
            ),
            ControlType::LmTiming => (
                "the language model and the predicted word times kept, the brain likelihood randomized (200 null sequences)",
                "content beyond the language prior and timing",
            ),
            ControlType::SyntheticInput => (
                "training and testing on synthetic signals cut at the true word onsets, or generated window by window",
                "how much shared timing survives without neural content",
            ),
            ControlType::LmOnly => (
                "the same prompt, vocabulary and known word count as the decoder, with no brain input",
                "the language prior under those constraints",
            ),
            ControlType::RandomSentence => (
                "a test reference (a sentence, or the text of a test window) drawn at random in place of each prediction",
                "text overlap of a random reference",
            ),
            ControlType::RandomWords => (
                "words drawn at random in place of each prediction (the paper's appendix, or the family's SPEC, says how)",
                "text overlap of random words from the same vocabulary",
            ),
        }
    }
    /// The control kinds a row may read for this type; empty for the types of published comparisons only.
    pub fn kinds(self) -> &'static [Kind] {
        match self {
            ControlType::LabelShuffle | ControlType::PairingShuffle | ControlType::LmTiming => &[Kind::Null],
            ControlType::InputShuffle => &[Kind::Shuffled],
            ControlType::NoiseInput => &[Kind::Noise],
            ControlType::TimeShift => &[Kind::Null, Kind::TimeShifted],
            ControlType::RandomSentence => &[Kind::RandomSentence],
            ControlType::RandomWords => &[Kind::RandomWords],
            ControlType::SyntheticInput | ControlType::LmOnly => &[],
        }
    }
}

/// One JSON pointer, or several whose mean is drawn.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Pointer {
    One(String),
    Mean(Vec<String>),
}

/// Which way is better.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Direction {
    Higher,
    Lower,
}

impl Direction {
    pub fn text(self) -> &'static str {
        match self {
            Direction::Higher => "higher is better",
            Direction::Lower => "lower is better",
        }
    }
}

/// A control we ran ourselves. The order is the legend's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Chance,
    Null,
    /// A permutation null within a smaller group than the row's null (E9.1: within participant and typed sentence).
    NullSentence,
    Noise,
    Zero,
    Shuffled,
    /// The same model given its input shifted in time against the target (E10.2: the neural signal against the audio).
    TimeShifted,
    NoiseTrained,
    /// The same model trained and tested on a synthetic signal with no brain activity that keeps the timing of the
    /// words in the input (E4.12: neighbouring word windows share their samples, as in the recording).
    TimingOnly,
    /// The same model trained on shuffled labels.
    ShuffledLabels,
    Constant,
    Substitute,
    /// A test reference (a sentence, or the text of a test window) drawn at random in place of each prediction (E4.13,
    /// E4.14): the text prior, no model.
    RandomSentence,
    /// Words drawn at random in place of each prediction (E4.13, E4.14).
    RandomWords,
}

impl Kind {
    /// The short word written next to the value.
    pub fn word(self) -> &'static str {
        match self {
            Kind::Chance => "chance",
            Kind::Null => "null",
            Kind::NullSentence => "within-sentence null",
            Kind::Noise => "noise",
            Kind::Zero => "zero",
            Kind::Shuffled => "shuffled",
            Kind::TimeShifted => "time-shifted",
            Kind::NoiseTrained => "noise-trained",
            Kind::TimingOnly => "timing-only",
            Kind::ShuffledLabels => "shuffled-label",
            Kind::Constant => "constant",
            Kind::Substitute => "substitute",
            Kind::RandomSentence => "random sentence",
            Kind::RandomWords => "random words",
        }
    }
    /// The legend's words.
    fn legend(self) -> &'static str {
        match self {
            Kind::Chance => "chance",
            Kind::Null => "permutation null mean",
            Kind::NullSentence => "permutation null, pairs shuffled only within a sentence",
            Kind::Noise => "noise input",
            Kind::Zero => "zero input",
            Kind::Shuffled => "shuffled input",
            Kind::TimeShifted => "input shifted in time",
            Kind::NoiseTrained => "trained and tested on noise",
            Kind::TimingOnly => "trained and tested on a synthetic signal with the word timing",
            Kind::ShuffledLabels => "trained on shuffled labels",
            Kind::Constant => "constant prediction",
            Kind::Substitute => "another story's responses",
            Kind::RandomSentence => "a random test reference as the prediction",
            Kind::RandomWords => "random words as the prediction",
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The figure's data, resolved from the records.

/// The control with the best value in the row's better direction (the highest when higher is better), chance
/// included; the first of equal ones. None when the row has no control.
pub fn strongest(r: &Row) -> Option<(Kind, f64)> {
    let better = |a: f64, b: f64| match r.direction {
        Direction::Higher => a > b,
        Direction::Lower => a < b,
    };
    r.controls.iter().copied().fold(None, |best, (k, x)| match best {
        Some((_, b)) if !better(x, b) => best,
        _ => Some((k, x)),
    })
}

/// "+0.689", "−0.004" (a minus sign, not a hyphen), "0.000": a difference on a 0–1 scale, three decimals.
pub fn signed(d: f64) -> String {
    let s = format!("{:.3}", d.abs());
    if s == "0.000" {
        s
    } else if d > 0.0 {
        format!("+{s}")
    } else {
        format!("\u{2212}{s}")
    }
}

/// One measured quantity and its controls.
#[derive(Debug, Clone)]
pub struct Row {
    pub label: String,
    pub metric: String,
    pub direction: Direction,
    pub held_out: String,
    /// What the row decodes.
    pub task: Task,
    /// The recorded signal and the paradigm; None only in a figure that does not give them.
    pub modality: Option<Modality>,
    pub paradigm: Option<Paradigm>,
    /// The control the table compares the row with, and the kind it reads.
    pub primary: Option<(ControlType, Kind)>,
    /// The method's paper or protocol, and what the model is given at test time besides the neural signal.
    pub method_url: Option<String>,
    pub test_time: Option<String>,
    /// What the controls run so far leave untested (`caveat` in pipeline/figure.toml), in full sentences.
    pub caveat: Option<String>,
    /// A control the row needs and does not have (`missing` in pipeline/figure.toml).
    pub missing: Option<Kind>,
    /// Why the primary control has no value here (`no_primary` in pipeline/figure.toml); None: it was not run.
    pub no_primary: Option<String>,
    pub measured: f64,
    pub spread: Option<f64>,
    pub controls: Vec<(Kind, f64)>,
    /// The `note` of each control that has one, by kind (docs/research.md names a null by it; [`shuffled_text`]).
    pub notes: Vec<(Kind, String)>,
    /// The record the measured value comes from: its run id, and its directory under results/ (`<family>/<method>`).
    pub run_id: String,
    pub record: String,
    /// The re-score file under docs/audits/ the values come from, when they are not the record's own.
    pub source: Option<Rescored>,
    /// Every non-smoke run record of that directory (and tag) that measured this quantity: the measured value's
    /// pointer resolves in it (and, with `condition`, its summary has that key). Oldest first; `run_id` is among them.
    /// The "Runs" of the README table and the "runs" of results/README.md count the same thing.
    pub runs: Vec<String>,
    /// The other records its controls come from (`record` of a control): (`<family>/<method>`, run id).
    pub control_records: Vec<(String, String)>,
    /// The controls that produced nothing to score in some or all of the values they average. One with no output at
    /// all has no entry in `controls`; one with output in some has its mean over those there.
    pub no_output: Vec<NoOutput>,
    /// Participants above their own permutation null (p < 0.05), of how many: `above_null` in pipeline/figure.toml.
    pub above_null: Option<(u64, u64)>,
}

/// A file under docs/audits/ and the run whose saved outputs it scores. That run is not the row's `run_id` when the
/// record the row reads scores the run again itself (`rescored_from`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rescored {
    pub file: String,
    pub run: String,
}

/// A control that produced nothing to score (a null value where the sample count is 0) in `silent` of the `of`
/// values it averages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoOutput {
    pub kind: Kind,
    pub silent: usize,
    pub of: usize,
}

impl NoOutput {
    /// No value at all: the control is a labelled mark, never a number.
    pub fn is_total(&self) -> bool {
        self.silent == self.of
    }
    /// "noise: no output (0 samples)".
    pub fn text(&self) -> String {
        format!("{}: no output (0 samples)", self.kind.word())
    }
}

/// One control as text: "noise 0.0066", "noise 0.0066 (mean of 1 of 3; 2 gave no output, 0 samples)", or for a
/// control with no output at all, "noise: no output (0 samples)". Never a number where there was no output.
/// Then a control the row needs and lacks, "timing-only not yet run", and the controls that gave no output.
fn control_entries(r: &Row, glue: &str) -> Vec<String> {
    let mut out: Vec<String> = r
        .controls
        .iter()
        .map(|(k, x)| {
            let base = format!("{}{glue}{}", k.word(), value(*x));
            match r.no_output.iter().find(|o| o.kind == *k && !o.is_total()) {
                Some(o) => {
                    format!("{base} (mean of {} of {}; {} gave no output, 0 samples)", o.of - o.silent, o.of, o.silent)
                }
                None => base,
            }
        })
        .collect();
    out.extend(r.missing.map(|k| [k.word(), "not", "yet", "run"].join(glue)));
    out.extend(r.no_output.iter().filter(|o| o.is_total()).map(NoOutput::text));
    out
}

impl Row {
    /// Where the values are: "record 20261201T000000Z-m", or "re-score of" it when a file under docs/audits/ holds them.
    fn record_text(&self) -> String {
        match &self.source {
            Some(x) => format!("re-score of {}", x.run),
            None => format!("record {}", self.run_id),
        }
    }

    /// "1 of 10 participants above the permutation null (p < 0.05, each)", when the row counts them.
    pub fn above_null_text(&self) -> Option<String> {
        self.above_null.map(|(k, n)| {
            format!(
                "{k} of {n} {} above the permutation null (p < 0.05, each)",
                plural_word(n, "participant", "participants")
            )
        })
    }
}

fn plural_word(n: u64, one: &'static str, many: &'static str) -> &'static str {
    if n == 1 {
        one
    } else {
        many
    }
}

/// One experiment.
#[derive(Debug, Clone)]
pub struct Panel {
    pub experiment: String,
    /// The experiment's display name ("GLIM · released checkpoint"); the id is a small tag beside it.
    pub name: String,
    pub phase: Option<u32>,
    pub datasets: Vec<String>,
    pub participants: Option<u64>,
    pub seeds: Option<usize>,
    /// Empty when the panel's record does not exist yet: not yet run.
    pub rows: Vec<Row>,
    /// The index in `rows` of the README figure's row: the one marked `headline = true`, else 0.
    pub headline: usize,
}

impl Panel {
    /// The README figure's row; None while the panel is not yet run.
    pub fn headline_row(&self) -> Option<&Row> {
        self.rows.get(self.headline)
    }

    /// The run records that measured any of the panel's quantities.
    pub fn runs(&self) -> usize {
        self.rows.iter().flat_map(|r| r.runs.iter().chain([&r.run_id])).collect::<BTreeSet<_>>().len()
    }
    pub fn held_out(&self) -> String {
        let mut seen = BTreeSet::new();
        let units: Vec<&str> = self.rows.iter().map(|r| r.held_out.as_str()).filter(|u| seen.insert(*u)).collect();
        units.join(", ")
    }
    /// The tasks of the panel's rows, in row order, each once.
    pub fn tasks(&self) -> String {
        let mut seen = BTreeSet::new();
        let tasks: Vec<&str> = self.rows.iter().map(|r| r.task).filter(|t| seen.insert(*t)).map(Task::text).collect();
        tasks.join(", ")
    }
}

impl Row {
    /// The row's task as table text.
    pub fn task_text(&self) -> &'static str {
        self.task.text()
    }
    /// The primary control's value, when the row has that control.
    pub fn primary_value(&self) -> Option<f64> {
        let (_, k) = self.primary?;
        self.controls.iter().find(|(c, _)| *c == k).map(|(_, x)| *x)
    }
    /// "EEG · reading · controlled sentence decoding": the table's group.
    pub fn group(&self) -> (Option<Modality>, Option<Paradigm>, Task) {
        (self.modality, self.paradigm, self.task)
    }
}

/// A family: the plan phase, its panels, and the plan's experiments that have not started.
#[derive(Debug, Clone)]
pub struct Family {
    pub name: String,
    pub panels: Vec<Panel>,
    /// Display names of the phase's plan experiments that have not started.
    pub not_started: Vec<String>,
}

/// Everything the figure and the README's measured table show.
#[derive(Debug, Clone, Default)]
pub struct Figure {
    pub families: Vec<Family>,
    /// Display names of the experiments with measured values that the figure does not draw (results/README.md has them).
    pub elsewhere: Vec<String>,
}

impl Figure {
    pub fn rows(&self) -> impl Iterator<Item = (&Panel, &Row)> {
        self.families.iter().flat_map(|f| &f.panels).flat_map(|p| p.rows.iter().map(move |r| (p, r)))
    }

    /// The figure `pipeline/figure.toml` declares, read from the records; None when the file does not exist.
    pub fn load(
        repo: &Path,
        phases: &[Phase],
        experiments: &[Experiment],
        datasets: &BTreeMap<String, Dataset>,
        rep: &Report,
    ) -> Result<Option<Figure>> {
        let p = repo.join(SPEC);
        let Ok(text) = std::fs::read_to_string(&p) else { return Ok(None) };
        let spec: SpecFile = toml::from_str(&text).with_context(|| format!("reading {SPEC}"))?;
        let page = readme::Page::load(repo)?;
        let names = Names::new(phases, experiments, &page);
        let mut cache = Records { repo: repo.to_path_buf(), loaded: BTreeMap::new(), every: BTreeMap::new() };
        let mut panels = Vec::new();
        for ps in &spec.panel {
            let mut p = panel(&mut cache, ps, phases, experiments, datasets)
                .with_context(|| format!("{SPEC}: panel {}", ps.experiment))?;
            p.name = names.experiment(&p.experiment);
            panels.push(p);
        }
        Ok(Some(assemble(phases, spec.phases.as_deref(), rep, panels, &names)))
    }
}

/// The panels with values whose experiment has no measured comparison: experiments measured only (no published
/// value, `criterion = "measured_only"`). No row of results/index.json carries their values, so results/README.md and the site
/// show them from these panels.
pub fn measured_only<'a>(fig: Option<&'a Figure>, rep: &Report) -> Vec<&'a Panel> {
    let compared = |id: &str| rep.rows.iter().any(|r| r.experiment.as_deref() == Some(id) && r.measured.is_some());
    fig.map(|f| {
        f.families.iter().flat_map(|x| &x.panels).filter(|p| !p.rows.is_empty() && !compared(&p.experiment)).collect()
    })
    .unwrap_or_default()
}

/// What the figure calls experiments and families: names, not ids, on the results surfaces.
#[derive(Debug, Default)]
pub struct Names {
    /// Experiment id -> display name: `name` in pipeline/experiments.toml, else `name` in pipeline/dashboard.toml's
    /// `[experiment."<id>"]` (for an experiment that is only in the plan so far).
    experiments: BTreeMap<String, String>,
    /// Phase number -> the name pipeline/dashboard.toml gives the family of the phase's experiments.
    families: BTreeMap<u32, String>,
}

impl Names {
    fn new(phases: &[Phase], experiments: &[Experiment], page: &readme::Page) -> Names {
        let mut names = Names::default();
        for (id, e) in &page.experiments {
            if let Some(n) = &e.name {
                names.experiments.insert(id.clone(), n.clone());
            }
        }
        for e in experiments {
            if let Some(n) = &e.name {
                names.experiments.insert(e.id.clone(), n.clone());
            }
        }
        for ph in phases {
            let family = experiments.iter().find(|e| ph.items.iter().any(|i| i.id == e.id)).map(|e| &e.family);
            if let Some(f) = family.and_then(|f| page.families.iter().find(|x| &x.id == f)) {
                names.families.insert(ph.number, f.name.clone());
            }
        }
        names
    }

    /// The display name of an experiment, its id when it has none.
    pub fn experiment(&self, id: &str) -> String {
        self.experiments.get(id).cloned().unwrap_or_else(|| id.to_string())
    }
}

/// A record's run id and JSON.
type Loaded = (String, serde_json::Value);

/// Records read once each, keyed by directory, tag and condition.
struct Records {
    repo: PathBuf,
    loaded: BTreeMap<(String, Option<String>, Option<String>), Option<Loaded>>,
    /// Every non-smoke record of a directory (and tag), oldest first.
    every: BTreeMap<(String, Option<String>), Vec<Loaded>>,
}

impl Records {
    /// The run ids of the records in results/<dir>/ (with `tag`, as `get`) that measured `p`: it resolves to a number
    /// in them, and, with `condition`, their summary has that key. A run scored again (`rescored_from`) is listed once,
    /// by its newest record. Oldest first.
    fn measured_in(
        &mut self,
        dir: &str,
        tag: Option<&str>,
        condition: Option<&str>,
        p: &Pointer,
    ) -> Result<Vec<String>> {
        let key = (dir.to_string(), tag.map(str::to_string));
        if !self.every.contains_key(&key) {
            let mut all = Vec::new();
            for f in records::all(&self.repo.join("results").join(dir))? {
                if tag.is_some_and(|t| !f.to_string_lossy().ends_with(&format!("-{t}.json"))) {
                    continue;
                }
                let text = std::fs::read_to_string(&f).with_context(|| format!("reading {}", f.display()))?;
                let v = records::parse_value(&text).with_context(|| format!("parsing {}", f.display()))?;
                let id = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                all.push((id, v));
            }
            self.every.insert(key.clone(), all);
        }
        let mut listed = BTreeSet::new();
        let mut ids: Vec<String> = self.every[&key]
            .iter()
            .rev()
            .filter(|(_, v)| condition.is_none_or(|c| v.pointer("/summary").and_then(|s| s.get(c)).is_some()))
            .filter(|(id, v)| resolve(v, p, id).is_ok())
            .filter(|(id, v)| {
                let source = v.get("rescored_from").and_then(serde_json::Value::as_str).unwrap_or(id);
                listed.insert(source.to_string())
            })
            .map(|(id, _)| id.clone())
            .collect();
        ids.reverse();
        Ok(ids)
    }

    /// The latest non-smoke record in results/<dir>/ (with `tag`: whose file name ends in `-<tag>.json`; with
    /// `condition`: whose `summary` has that key), as its run id and JSON; None when there is none.
    fn get(&mut self, dir: &str, tag: Option<&str>, condition: Option<&str>) -> Result<Option<Loaded>> {
        let key = (dir.to_string(), tag.map(str::to_string), condition.map(str::to_string));
        if !self.loaded.contains_key(&key) {
            if dir.contains("..") || dir.starts_with('/') {
                bail!("record {dir:?} must be a directory under results/");
            }
            let files = records::all(&self.repo.join("results").join(dir))?;
            let mut value = None;
            for f in files.iter().rev() {
                if tag.is_some_and(|t| !f.to_string_lossy().ends_with(&format!("-{t}.json"))) {
                    continue;
                }
                let text = std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?;
                let v = records::parse_value(&text).with_context(|| format!("parsing {}", f.display()))?;
                if condition.is_some_and(|c| v.pointer("/summary").and_then(|s| s.get(c)).is_none()) {
                    continue;
                }
                let id = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                value = Some((id, v));
                break;
            }
            self.loaded.insert(key.clone(), value);
        }
        Ok(self.loaded[&key].clone())
    }

    /// A re-score file, as its path and JSON: a `.json` file under docs/audits/.
    fn rescore(&self, r: &RescoreSpec) -> Result<(String, serde_json::Value)> {
        let f = r.file.trim();
        if !f.starts_with(AUDITS) || !f.ends_with(".json") || f.contains("..") {
            bail!("rescore file {f:?} must be a .json file under {AUDITS}");
        }
        let p = self.repo.join(f);
        let text = std::fs::read_to_string(&p).with_context(|| format!("reading {f}"))?;
        let v = records::parse_value(&text).with_context(|| format!("parsing {f}"))?;
        Ok((f.to_string(), v))
    }
}

/// The number at `p` in `v` (the mean of several).
fn resolve(v: &serde_json::Value, p: &Pointer, run: &str) -> Result<f64> {
    let one = |ptr: &str| -> Result<f64> {
        v.pointer(ptr)
            .and_then(serde_json::Value::as_f64)
            .filter(|x| x.is_finite())
            .with_context(|| format!("{ptr} is not a number in record {run}"))
    };
    match p {
        Pointer::One(ptr) => one(ptr),
        Pointer::Mean(ptrs) if ptrs.is_empty() => bail!("an empty list of pointers"),
        Pointer::Mean(ptrs) => {
            let xs = ptrs.iter().map(|q| one(q)).collect::<Result<Vec<f64>>>()?;
            Ok(xs.iter().sum::<f64>() / xs.len() as f64)
        }
    }
}

/// The pointers of `p`, in order.
fn pointers(p: &Pointer) -> Vec<&str> {
    match p {
        Pointer::One(ptr) => vec![ptr.as_str()],
        Pointer::Mean(ptrs) => ptrs.iter().map(String::as_str).collect(),
    }
}

/// A control's value at `at`, reading `samples` to tell a value with no output from a number: the mean over the
/// values with output (None when none has any), with how many of how many had none. A value has no output only when
/// it is null and its sample count is 0; a null with samples, a number with 0 samples, or a null without `samples`
/// is an error, so a missing number is never read as no output, and no output never as a number.
fn resolve_control(
    v: &serde_json::Value,
    at: &Pointer,
    samples: Option<&Pointer>,
    run: &str,
) -> Result<(Option<f64>, usize, usize)> {
    let Some(samples) = samples else {
        let x = resolve(v, at, run)?;
        return Ok((Some(x), 0, 1));
    };
    let (ats, counts) = (pointers(at), pointers(samples));
    if ats.is_empty() || ats.len() != counts.len() {
        bail!("`samples` needs one pointer for each value of `at`: {} for {}", counts.len(), ats.len());
    }
    let mut xs = Vec::new();
    for (ptr, sp) in ats.iter().zip(&counts) {
        let k = v
            .pointer(sp)
            .and_then(serde_json::Value::as_u64)
            .with_context(|| format!("{sp} is not a whole number of samples in record {run}"))?;
        match (v.pointer(ptr), k) {
            (Some(serde_json::Value::Null), 0) => {}
            (Some(serde_json::Value::Null), k) => bail!("{ptr} is null in record {run} although {sp} is {k}"),
            (_, 0) => bail!("{sp} is 0 in record {run}, but {ptr} is not null"),
            _ => xs.push(resolve(v, &Pointer::One((*ptr).to_string()), run)?),
        }
    }
    let silent = ats.len() - xs.len();
    let x = (!xs.is_empty()).then(|| xs.iter().sum::<f64>() / xs.len() as f64);
    Ok((x, silent, ats.len()))
}

/// The index of the panel's headline row: the one marked `headline = true`, else the first. It must be
/// higher-is-better, so that the README figure's one axis serves every row. Checked from the spec alone, so a panel
/// not yet run is checked too.
fn headline(ps: &PanelSpec) -> Result<usize> {
    let marked: Vec<usize> = ps.row.iter().enumerate().filter(|(_, r)| r.headline).map(|(i, _)| i).collect();
    if marked.len() > 1 {
        bail!("{} rows are marked `headline = true`; a panel has at most one headline row", marked.len());
    }
    let i = marked.first().copied().unwrap_or(0);
    if let Some(r) = ps.row.get(i).filter(|r| r.direction != Direction::Higher) {
        bail!(
            "the headline row {:?} is lower-is-better, but the README figure draws every headline on one \
             higher-is-better axis: mark a higher-is-better row of this panel with `headline = true`",
            r.label
        );
    }
    Ok(i)
}

fn panel(
    cache: &mut Records,
    ps: &PanelSpec,
    phases: &[Phase],
    experiments: &[Experiment],
    datasets: &BTreeMap<String, Dataset>,
) -> Result<Panel> {
    let headline = headline(ps)?;
    let exp = experiments.iter().find(|e| e.id == ps.experiment);
    let phase = phases.iter().find(|p| p.items.iter().any(|i| i.id == ps.experiment)).map(|p| p.number);
    let names: Vec<String> = exp.map(|e| readme::dataset_names(&e.datasets, datasets)).unwrap_or_default();
    let mut out = Panel {
        experiment: ps.experiment.clone(),
        name: ps.experiment.clone(),
        phase,
        datasets: names,
        participants: None,
        seeds: None,
        rows: Vec::new(),
        headline,
    };
    let Some((_, main)) = cache.get(&ps.record, ps.tag.as_deref(), None)? else {
        return Ok(out); // not yet run
    };
    out.participants = main.get("n_participants").and_then(serde_json::Value::as_u64);
    out.seeds = main
        .get("seeds")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len)
        .or_else(|| main.get("n_seeds").and_then(serde_json::Value::as_u64).map(|n| n as usize));
    for rs in &ps.row {
        let what = || format!("row {:?}", rs.label);
        let primary = rs.primary.or(ps.primary);
        if let Some(p) = primary {
            if !p.ty.kinds().contains(&p.kind) {
                let kinds: Vec<&str> = p.ty.kinds().iter().map(|k| k.word()).collect();
                let can = if kinds.is_empty() { "no control of ours".to_string() } else { kinds.join(" or ") };
                bail!("{}: primary control {:?} reads {can}, not {}", what(), p.ty.text(), p.kind.word());
            }
        }
        let Some(task) = rs.task.or(ps.task) else {
            bail!(
                "{}: no `task`: give the panel or the row one, so that it is compared only with rows of its task",
                what()
            );
        };
        let caveat = rs.caveat.as_ref().or(ps.caveat.as_ref()).map(|c| c.trim().to_string());
        if let Some(c) = &caveat {
            if !c.ends_with('.') || c.contains('\n') {
                bail!("{}: a `caveat` is one line of full sentences, ending in a full stop", what());
            }
        }
        if let Some(k) = rs.missing.filter(|k| rs.controls.iter().any(|c| c.kind == *k)) {
            bail!("{}: `missing` names its {} control, which the row has", what(), k.word());
        }
        let (dir, tag) = match &rs.record {
            Some(d) => (d.as_str(), rs.tag.as_deref()),
            None => (ps.record.as_str(), ps.tag.as_deref()),
        };
        let cond = rs.condition.as_deref();
        let Some((run, v)) = cache.get(dir, tag, cond)? else {
            match cond {
                Some(c) => bail!("{}: no record in results/{dir} has `{c}` in its summary", what()),
                None => bail!("{}: no record in results/{dir}", what()),
            }
        };
        // A re-scored row reads its values from the re-score file, which must name the run the row reads.
        let (src, source) = match &rs.rescore {
            Some(rsc) => {
                let (file, sv) = cache.rescore(rsc).with_context(what)?;
                let named = sv.pointer(&rsc.run).and_then(serde_json::Value::as_str);
                // The record the row reads can itself score a run again (`rescored_from`): the outputs are that run's.
                let scored = v.get("rescored_from").and_then(serde_json::Value::as_str).unwrap_or(&run);
                if named != Some(scored) {
                    bail!(
                        "{}: {file} re-scored run {:?}, but the row reads run {scored}",
                        what(),
                        named.unwrap_or("none")
                    );
                }
                if rs.controls.iter().any(|c| c.record.is_some()) {
                    bail!(
                        "{}: a re-scored row's controls come from its re-score file, not from another record",
                        what()
                    );
                }
                (sv, Some(Rescored { file, run: scored.to_string() }))
            }
            None => (v.clone(), None),
        };
        let measured = resolve(&src, &rs.measured, &run).with_context(what)?;
        let runs = match &source {
            Some(_) => vec![run.clone()],
            None => cache.measured_in(dir, tag, cond, &rs.measured)?,
        };
        let spread = match &rs.spread {
            Some(p) => Some(resolve(&src, p, &run).with_context(what)?),
            None => None,
        };
        let mut controls = Vec::new();
        let mut notes = Vec::new();
        let mut no_output = Vec::new();
        let mut control_records: Vec<(String, String)> = Vec::new();
        for c in &rs.controls {
            if let Some(n) = c.note.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
                notes.push((c.kind, n.to_string()));
            }
            if c.samples.is_some() && rs.controls.iter().filter(|o| o.kind == c.kind).count() > 1 {
                bail!("{}: a control with `samples` must be the row's only {} control", what(), c.kind.word());
            }
            let (x, silent, of) = match (&c.at, c.value) {
                (Some(p), None) => {
                    let (cdir, ctag, ccond) = match &c.record {
                        Some(d) => (d.as_str(), c.tag.as_deref(), None),
                        None => (dir, tag, cond),
                    };
                    let (crun, cv) = match &source {
                        Some(_) => (run.clone(), src.clone()),
                        None => match cache.get(cdir, ctag, ccond)? {
                            Some(l) => l,
                            None => bail!("{}: no record in results/{cdir} for its {} control", what(), c.kind.word()),
                        },
                    };
                    let from = (cdir.to_string(), crun.clone());
                    if from != (dir.to_string(), run.clone()) && !control_records.contains(&from) {
                        control_records.push(from);
                    }
                    resolve_control(&cv, p, c.samples.as_ref(), &crun)
                        .with_context(|| format!("{}: its {} control", what(), c.kind.word()))?
                }
                (None, Some(x))
                    if c.kind == Kind::Chance
                        && c.samples.is_none()
                        && c.note.as_deref().is_some_and(|n| !n.trim().is_empty())
                        && x.is_finite() =>
                {
                    (Some(x), 0, 1)
                }
                (None, Some(_)) => {
                    bail!("{}: only a chance control may give a `value`, with a `note` and without `samples`", what())
                }
                _ => bail!("{}: a control needs exactly one of `at` and `value`", what()),
            };
            if let Some(x) = x {
                controls.push((c.kind, x));
            }
            if silent > 0 {
                no_output.push(NoOutput { kind: c.kind, silent, of });
            }
        }
        let above_null = match &rs.above_null {
            Some(a) => {
                let share = resolve(&v, &Pointer::One(a.share.clone()), &run).with_context(what)?;
                let of = resolve(&v, &Pointer::One(a.of.clone()), &run).with_context(what)?;
                let k = (share * of).round();
                if !(0.0..=1.0).contains(&share) || of < 1.0 || of.fract() != 0.0 || (share * of - k).abs() > 1e-6 {
                    bail!(
                        "{}: above_null: {} × {} = {} is not a whole number of participants",
                        what(),
                        a.share,
                        a.of,
                        share * of
                    );
                }
                Some((k as u64, of as u64))
            }
            None => None,
        };
        out.rows.push(Row {
            label: rs.label.clone(),
            metric: rs.metric.clone(),
            direction: rs.direction,
            held_out: rs.held_out.clone().unwrap_or_else(|| ps.held_out.clone()),
            task,
            modality: ps.modality,
            paradigm: rs.paradigm.or(ps.paradigm),
            primary: primary.map(|p| (p.ty, p.kind)),
            method_url: ps.method_url.clone(),
            test_time: rs.test_time.clone().or_else(|| ps.test_time.clone()),
            caveat,
            missing: rs.missing,
            no_primary: rs.no_primary.clone(),
            measured,
            spread,
            controls,
            notes,
            run_id: run,
            record: dir.to_string(),
            source,
            runs,
            control_records,
            no_output,
            above_null,
        });
    }
    Ok(out)
}

/// The family's name in pipeline/dashboard.toml, else the phase name without its parentheticals: "Reading EEG → text
/// (ZuCo 1 and 2)" -> "Reading EEG → text".
fn family_name(phases: &[Phase], phase: Option<u32>, names: &Names) -> String {
    if let Some(n) = phase.and_then(|n| names.families.get(&n)) {
        return n.clone();
    }
    phase
        .and_then(|n| phases.iter().find(|p| p.number == n))
        .map(|p| p.name.split(" (").next().unwrap_or(&p.name).trim().to_string())
        .unwrap_or_else(|| "Not in the plan".into())
}

/// The panels in plan order, grouped by phase, with each phase's experiments that have not started.
fn assemble(phases: &[Phase], only: Option<&[u32]>, rep: &Report, mut panels: Vec<Panel>, names: &Names) -> Figure {
    let drawn: BTreeSet<String> = panels.iter().map(|p| p.experiment.clone()).collect();
    let mut families = Vec::new();
    for ph in phases {
        let mut fam = Family { name: family_name(phases, Some(ph.number), names), panels: vec![], not_started: vec![] };
        for it in &ph.items {
            if let Some(i) = panels.iter().position(|p| p.experiment == it.id) {
                fam.panels.push(panels.remove(i));
            } else if it.id.starts_with('E')
                && matches!(it.status, Status::NotStarted | Status::Blocked)
                && only.is_none_or(|o| o.contains(&ph.number))
            {
                fam.not_started.push(names.experiment(&it.id));
            }
        }
        if !fam.panels.is_empty() || !fam.not_started.is_empty() {
            families.push(fam);
        }
    }
    if !panels.is_empty() {
        families.push(Family { name: family_name(phases, None, names), panels, not_started: vec![] });
    }
    let order: Vec<&str> = phases.iter().flat_map(|p| &p.items).map(|i| i.id.as_str()).collect();
    let mut elsewhere: Vec<String> = rep
        .rows
        .iter()
        .filter(|r| r.state.is_measured())
        .filter_map(|r| r.experiment.clone())
        .filter(|e| !drawn.contains(e))
        .collect::<BTreeSet<String>>()
        .into_iter()
        .collect();
    elsewhere.sort_by_key(|e| order.iter().position(|o| o == e).unwrap_or(usize::MAX));
    let elsewhere = elsewhere.iter().map(|e| names.experiment(e)).collect();
    Figure { families, elsewhere }
}

// ---------------------------------------------------------------------------------------------------------------
// The SVG.

// Geometry, in SVG user units (= CSS pixels at 100 %). 880 wide fits GitHub's README column with little scaling.
const W: f64 = 880.0;
const MARGIN: f64 = 16.0;
const LABEL_W: f64 = 214.0;
/// The plot, between the labels of its two ends.
const PLOT_X0: f64 = MARGIN + 238.0;
const PLOT_W: f64 = 270.0;
const VALUES_X: f64 = PLOT_X0 + PLOT_W + 26.0;
const VALUES_W: f64 = W - MARGIN - VALUES_X;
/// A row's text lines: the label and its metric on the left, the measured value and its controls on the right.
const ROW_LINE: f64 = 11.0;
const FAMILY_H: f64 = 26.0;
const PANEL_H: f64 = 17.0;
const DETAIL_H: f64 = 13.0;
const PANEL_GAP: f64 = 8.0;
const LINE_H: f64 = 14.0;

const FONT: &str = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif";

/// GitHub's light or dark theme. The background stays transparent in both; only the inks change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Theme {
    Light,
    Dark,
}

struct Palette {
    ink: &'static str,
    muted: &'static str,
    grid: &'static str,
    measured: &'static str,
}

impl Theme {
    fn palette(self) -> Palette {
        match self {
            Theme::Light => Palette { ink: "#1f2328", muted: "#59636e", grid: "#d1d9e0", measured: "#257de0" },
            Theme::Dark => Palette { ink: "#e6edf3", muted: "#9198a1", grid: "#3d444d", measured: "#338ced" },
        }
    }
}

/// Both figures in both themes, as `synaptext dashboard` writes them.
pub fn outputs(repo: &Path, fig: &Figure) -> Vec<(PathBuf, String)> {
    vec![
        (repo.join(LIGHT), svg(fig, Theme::Light)),
        (repo.join(DARK), svg(fig, Theme::Dark)),
        (repo.join(DETAIL_LIGHT), detail_svg(fig, Theme::Light)),
        (repo.join(DETAIL_DARK), detail_svg(fig, Theme::Dark)),
    ]
}

fn plural(k: usize, one: &str, many: &str) -> String {
    format!("{k} {}", if k == 1 { one } else { many })
}

/// "ZuCo 1.0 + ZuCo 2.0 · held out: sentence · 30 participants · 1 run, 3 seeds".
pub fn details(p: &Panel) -> String {
    let mut parts = Vec::new();
    if !p.datasets.is_empty() {
        parts.push(p.datasets.join(" + "));
    }
    if !p.rows.is_empty() {
        parts.push(format!("held out: {}", p.held_out()));
    }
    if let Some(k) = p.participants {
        parts.push(plural(k as usize, "participant", "participants"));
    }
    if !p.rows.is_empty() {
        let mut runs = plural(p.runs(), "run", "runs");
        if let Some(s) = p.seeds.filter(|s| *s > 1) {
            let _ = write!(runs, ", {s} seeds");
        }
        parts.push(runs);
    }
    parts.join(" · ")
}

/// A value of a 0–1 metric: three decimals, four below 0.01.
pub fn value(x: f64) -> String {
    if x.abs() < 0.01 && x != 0.0 {
        format!("{x:.4}")
    } else {
        format!("{x:.3}")
    }
}

/// "0.263 ± 0.004" (the spread only when there is one).
pub fn measured_text(r: &Row) -> String {
    match r.spread {
        Some(sd) => format!("{} ± {}", value(r.measured), value(sd)),
        None => value(r.measured),
    }
}

/// "chance 0.250 · null 0.250".
/// "chance 0.250 · null 0.250", with each control that gave no output as "noise: no output (0 samples)".
pub fn controls_text(r: &Row) -> String {
    control_entries(r, " ").join(" · ")
}

/// The same, without the controls of kind `except` (the row's primary control, which its table shows apart).
pub fn controls_text_except(r: &Row, except: Option<Kind>) -> String {
    let Some(k) = except else { return controls_text(r) };
    let mut rest = r.clone();
    rest.controls.retain(|(c, _)| *c != k);
    rest.no_output.retain(|o| o.kind != k);
    rest.missing = rest.missing.filter(|m| *m != k);
    controls_text(&rest)
}

/// The sentence below the control types and in results/README.md's introduction that says what a shuffled input is: where
/// a shuffled control has a `note`, it is not another test example's input, and the note and the experiments are
/// named. None when no row has one.
pub fn shuffled_text(f: &Figure) -> Option<String> {
    let mut made: Vec<(&str, Vec<String>)> = Vec::new();
    for (p, r) in f.rows() {
        for (_, how) in r.notes.iter().filter(|(k, _)| *k == Kind::Shuffled) {
            let name = cell(&p.name);
            match made.iter_mut().find(|(h, _)| *h == how.as_str()) {
                Some((_, names)) if !names.contains(&name) => names.push(name),
                Some(_) => {}
                None => made.push((how, vec![name])),
            }
        }
    }
    let list = made
        .iter()
        .map(|(how, names)| match names.split_last() {
            Some((last, rest)) if !rest.is_empty() => format!("{how} ({} and {last})", rest.join(", ")),
            _ => format!("{how} ({})", names.join(", ")),
        })
        .collect::<Vec<_>>();
    (!list.is_empty()).then(|| {
        format!(
            "A *shuffled* input is another test example's, except where it is the same recording in another order: {}.",
            list.join("; ")
        )
    })
}

// ---------------------------------------------------------------------------------------------------------------
// The README figure: one headline row per experiment, a dumbbell on one shared 0–1 axis.

/// The labels: the experiment's name, then its headline quantity in a smaller muted size.
const C_LABEL_W: f64 = 410.0;
const C_PLOT_X0: f64 = 440.0;
const C_PLOT_W: f64 = 240.0;
/// The difference ends here (right-aligned); "vs" and the control's kind start at C_KIND_X, with room for the longest
/// kind ("vs within-sentence null").
const C_DIFF_X: f64 = 742.0;
const C_KIND_X: f64 = 748.0;
const C_ROW_H: f64 = 16.0;
const C_FAMILY_H: f64 = 19.0;
const C_DOT_R: f64 = 4.5;

/// The lower end of an axis: 0, or below 0 when a value drawn on it is negative (a correlation can be), rounded down
/// to a tenth, so no mark lands left of the axis.
fn low_end(values: impl IntoIterator<Item = f64>) -> f64 {
    let min = values.into_iter().fold(0.0_f64, f64::min);
    if min >= 0.0 {
        0.0
    } else {
        // The small nudge keeps an exact tenth (−0.3, stored as −0.30000000000000004 × 10) from dropping a tenth more.
        ((min * 10.0) + 1e-9).floor() / 10.0
    }
}

/// The README figure's shared axis: from 0 (or below, see [`low_end`]) to 1 (or the largest value drawn).
pub fn headline_axis(fig: &Figure) -> (f64, f64) {
    let values: Vec<f64> = fig
        .families
        .iter()
        .flat_map(|f| &f.panels)
        .filter_map(|p| p.headline_row())
        .flat_map(|r| std::iter::once(r.measured).chain(r.controls.iter().map(|(_, x)| *x)))
        .collect();
    (low_end(values.iter().copied()), values.iter().copied().fold(1.0_f64, f64::max))
}

/// "0 to 1", or "−0.1 to 1" when the axis goes below 0.
pub fn axis_words(lo: f64) -> String {
    if lo < 0.0 {
        format!("\u{2212}{:.1} to 1", -lo)
    } else {
        "0 to 1".to_string()
    }
}

/// The README figure as SVG text.
pub fn svg(fig: &Figure, theme: Theme) -> String {
    let pal = theme.palette();
    let title = "Our measured values against the strongest control we ran, one headline value per experiment";
    let explain = format!(
        "Every row shares one axis, {}, with higher better. The dot is our measured value. The ring is the best \
                   score we got with the brain signal removed or scrambled, the strongest of the controls we ran on the \
                   same split (chance, a permutation null, a prediction made without the recording, or the model \
                   given noise, zero, shuffled or another recording's input or trained on noise or a synthetic signal). \
                   The number at the right is the dot minus the ring, and \"vs\" names that control. The rows use \
                   different metrics, so their differences do not compare with each other.",
        axis_words(headline_axis(fig).0)
    );
    let mut head = String::new();
    let mut y = MARGIN + 15.0;
    let _ = writeln!(head, r#"<text class="t1" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y), esc(title));
    for l in wrap(&explain, 11.0, W - 2.0 * MARGIN) {
        y += LINE_H;
        let _ = writeln!(head, r#"<text class="t2" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y), esc(&l));
    }
    // The legend: dot, ring, and the line between them.
    y += 20.0;
    let cy = y - 3.5;
    let mut x = MARGIN;
    let items: [(&str, &str); 3] = [
        ("dot", "our measured value"),
        ("ring", "best score with the brain signal removed or scrambled (strongest control)"),
        ("line", "the difference"),
    ];
    for (what, text) in items {
        match what {
            "dot" => {
                let _ = writeln!(head, r#"<circle class="m" cx="{}" cy="{}" r="{}"/>"#, n(x + 5.0), n(cy), n(C_DOT_R));
            }
            "ring" => {
                let _ =
                    writeln!(head, r#"<circle class="ring" cx="{}" cy="{}" r="{}"/>"#, n(x + 5.0), n(cy), n(C_DOT_R));
            }
            _ => {
                let _ = writeln!(
                    head,
                    r#"<line class="dl" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
                    n(x),
                    n(cy),
                    n(x + 12.0),
                    n(cy)
                );
            }
        }
        let _ = writeln!(head, r#"<text class="lg" x="{}" y="{}">{}</text>"#, n(x + 16.0), n(y), esc(text));
        x += 16.0 + text_w(text, 11.0) * 0.86 + 22.0;
    }

    // The rows, grouped by family; families with nothing measured are only in the "Not yet run" line.
    let (lo, hi) = headline_axis(fig);
    let px = |v: f64, hi: f64| C_PLOT_X0 + C_PLOT_W * (v - lo) / (hi - lo);
    y += 22.0;
    let axis_y = y;
    y += 6.0;
    let rows_top = y;
    let mut rows = String::new();
    let mut drawn = 0usize;
    let mut waiting: Vec<(String, usize)> = Vec::new();
    for fam in &fig.families {
        let measured: Vec<(&Panel, &Row)> =
            fam.panels.iter().filter_map(|p| p.headline_row().map(|r| (p, r))).collect();
        let idle = fam.not_started.len() + fam.panels.iter().filter(|p| p.rows.is_empty()).count();
        if idle > 0 {
            waiting.push((fam.name.clone(), idle));
        }
        if measured.is_empty() {
            continue;
        }
        let _ = writeln!(
            rows,
            r#"<line class="rule" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
            n(MARGIN),
            n(y + 3.0),
            n(W - MARGIN),
            n(y + 3.0)
        );
        let _ = writeln!(rows, r#"<text class="fh" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y + 15.0), esc(&fam.name));
        y += C_FAMILY_H;
        for (p, r) in measured {
            headline_svg(&mut rows, p, r, y, |v| px(v, hi));
            y += C_ROW_H;
            drawn += 1;
        }
    }
    let rows_bottom = y;

    // The shared axis: labels at the top, recessive grid lines through every row.
    let mut axis = String::new();
    if drawn > 0 {
        // 0 and the quarters up to the top; below 0, the lower end too.
        let ticks: Vec<(f64, String)> = (lo < 0.0)
            .then(|| (lo, end_label(lo)))
            .into_iter()
            .chain(
                [0.0, 0.25, 0.5, 0.75, 1.0]
                    .map(|q| (q * hi, if q == 0.0 || q == 1.0 { end_label(q * hi) } else { format!("{}", q * hi) })),
            )
            .collect();
        for (v, label) in ticks {
            let x = px(v, hi);
            let _ = writeln!(
                axis,
                r#"<text class="ax" x="{}" y="{}" text-anchor="middle">{}</text>"#,
                n(x),
                n(axis_y),
                label
            );
            let _ = writeln!(
                axis,
                r#"<line class="grid" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
                n(x),
                n(rows_top),
                n(x),
                n(rows_bottom)
            );
        }
    } else {
        let _ =
            writeln!(axis, r#"<text class="t2" x="{}" y="{}">No measured values yet.</text>"#, n(MARGIN), n(axis_y));
    }

    let mut notes = Vec::new();
    for (p, r) in fig.families.iter().flat_map(|f| &f.panels).filter_map(|p| p.headline_row().map(|r| (p, r))) {
        if let (Some(t), Some((k, x))) = (r.above_null_text(), strongest(r)) {
            notes.push(format!(
                "{}, {}: {} against the {} control; {t}.",
                p.name,
                r.label,
                signed(r.measured - x),
                k.word()
            ));
        }
    }
    if !waiting.is_empty() {
        let list: Vec<String> = waiting.iter().map(|(f, k)| format!("{f} ({k})")).collect();
        notes.push(format!("Not yet run, experiments by family: {}.", list.join(", ")));
    }
    let mut more = format!(
        "Every measured quantity, each with its controls, is in the detail figure, {DETAIL_LIGHT}. Every experiment \
         run, with its run records, is in results/README.md"
    );
    if !fig.elsewhere.is_empty() {
        more.push_str(", including those that neither figure draws");
    }
    more.push('.');
    notes.push(more);
    notes.push(format!("Generated by `synaptext dashboard` from the records under results/, read as {SPEC} declares."));
    let mut fy = rows_bottom + 6.0;
    let mut foot = String::new();
    for note in &notes {
        for l in wrap(note, 10.0, W - 2.0 * MARGIN) {
            fy += 13.0;
            let _ = writeln!(foot, r#"<text class="ft" x="{}" y="{}">{}</text>"#, n(MARGIN), n(fy), esc(&l));
        }
    }
    let height = (fy + MARGIN).ceil();

    let desc = format!(
        "{title}: {}, grouped by family, each on one shared axis from {} where higher is better. For each, the \
         filled dot is our measured value and the ring is the strongest of the controls we ran on the same split, the \
         best score with the brain signal removed or scrambled: the one with the highest value among them, chance \
         included (chance, a permutation null, a prediction made without the recording, or the model given noise, zero, \
         shuffled or another recording's input or trained on noise or a synthetic signal, as each experiment ran them). A line joins the two, and the number at the right \
         is the measured value minus that control, with the control's kind. Every measured quantity with all its \
         controls is in the detail figure, {DETAIL_LIGHT}.",
        plural(drawn, "experiment", "experiments"),
        axis_words(lo),
    );
    let mut s = String::new();
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">"#,
        w = n(W),
        h = n(height)
    );
    let _ = writeln!(s, r#"<title id="title">{}</title>"#, esc(title));
    let _ = writeln!(s, r#"<desc id="desc">{}</desc>"#, esc(&desc));
    let _ = writeln!(
        s,
        "<!-- Generated by `synaptext dashboard` from {SPEC} and the records under results/; do not edit by hand. -->"
    );
    let _ = writeln!(
        s,
        "<style>text{{font-family:{FONT};fill:{ink}}}.t1{{font-size:15px;font-weight:600}}.t2,.lg{{font-size:11px;fill:{mu}}}\
         .fh{{font-size:10.5px;font-weight:600;letter-spacing:.04em;fill:{mu}}}.r{{font-size:10.5px}}.q{{font-size:9.5px;fill:{mu}}}\
         .v{{font-size:10.5px;font-variant-numeric:tabular-nums}}.k{{font-size:9px;fill:{mu}}}\
         .ax{{font-size:8.5px;fill:{mu};font-variant-numeric:tabular-nums}}.ft{{font-size:10px;fill:{mu}}}\
         .rule,.grid{{stroke:{grid};stroke-width:1}}.m{{fill:{me}}}.ring{{fill:none;stroke:{ink};stroke-width:1.5}}\
         .dl{{stroke:{mu};stroke-width:2;stroke-linecap:round}}</style>",
        ink = pal.ink,
        mu = pal.muted,
        grid = pal.grid,
        me = pal.measured,
    );
    s.push_str(&head);
    s.push_str(&axis);
    s.push_str(&rows);
    s.push_str(&foot);
    s.push_str("</svg>\n");
    s
}

/// One headline row at `y`: the experiment's name and headline quantity, the dumbbell from the strongest control
/// (ring) to the measured value (dot), and the signed difference with the control's kind.
fn headline_svg(s: &mut String, p: &Panel, r: &Row, y: f64, px: impl Fn(f64) -> f64) {
    let cy = y + 8.0;
    let strong = strongest(r);
    let silent: Vec<String> = r.no_output.iter().filter(|o| o.is_total()).map(NoOutput::text).collect();
    let tip = format!(
        "{} · {} · {} · {} ({}) · held out: {} · measured {} · {}{}{} · {}",
        p.name,
        r.task_text(),
        r.label,
        r.metric,
        r.direction.text(),
        r.held_out,
        measured_text(r),
        match strong {
            Some((k, x)) =>
                format!("strongest control: {} {} · difference {}", k.word(), value(x), signed(r.measured - x)),
            None if !silent.is_empty() => "no control with a value".to_string(),
            None => "no control in the record".to_string(),
        },
        silent.iter().map(|t| format!(" · {t}")).collect::<String>(),
        r.above_null_text().map(|t| format!(" · {t}")).unwrap_or_default(),
        r.record_text()
    );
    let _ = writeln!(s, r#"<g class="row" data-experiment="{}">"#, esc(&p.experiment));
    let _ = writeln!(s, "<title>{}</title>", esc(&tip));
    // The name first; the quantity in what is left of the column, or not at all when too little is left.
    let name = fit(&p.name, 10.5, C_LABEL_W);
    let left = C_LABEL_W - text_w(&name, 10.5) - 7.0;
    let quantity = if left >= 40.0 {
        format!(r#"<tspan class="q" dx="7">{}</tspan>"#, esc(&fit(&r.label, 9.5, left)))
    } else {
        String::new()
    };
    let _ = writeln!(s, r#"<text class="r" x="{}" y="{}">{}{quantity}</text>"#, n(MARGIN), n(cy + 3.5), esc(&name));
    let xm = px(r.measured);
    match strong {
        Some((k, x)) => {
            let xc = px(x);
            // The line runs between the two marks' edges, and only when there is room for it.
            if (xm - xc).abs() > 2.0 * C_DOT_R + 1.0 {
                let dir = (xm - xc).signum();
                let _ = writeln!(
                    s,
                    r#"<line class="dl" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
                    n(xc + dir * C_DOT_R),
                    n(cy),
                    n(xm - dir * C_DOT_R),
                    n(cy)
                );
            }
            // The ring over the dot, so that its outline shows where the two coincide.
            let _ = writeln!(s, r#"<circle class="m measured" cx="{}" cy="{}" r="{}"/>"#, n(xm), n(cy), n(C_DOT_R));
            let _ = writeln!(s, r#"<circle class="ring" cx="{}" cy="{}" r="{}"/>"#, n(xc), n(cy), n(C_DOT_R));
            let _ = writeln!(
                s,
                r#"<text class="v" x="{}" y="{}" text-anchor="end">{}</text>"#,
                n(C_DIFF_X),
                n(cy + 3.5),
                signed(r.measured - x)
            );
            // "vs" says what the number at its left is measured against.
            let _ =
                writeln!(s, r#"<text class="k" x="{}" y="{}">vs {}</text>"#, n(C_KIND_X), n(cy + 3.5), esc(k.word()));
        }
        None => {
            let _ = writeln!(s, r#"<circle class="m measured" cx="{}" cy="{}" r="{}"/>"#, n(xm), n(cy), n(C_DOT_R));
            let _ = writeln!(
                s,
                r#"<text class="v" x="{}" y="{}" text-anchor="end">{}</text>"#,
                n(C_DIFF_X),
                n(cy + 3.5),
                value(r.measured)
            );
            // A control that gave no output is named as such, not left as a row without controls.
            let what = if silent.is_empty() { "no control" } else { "no output" };
            let _ = writeln!(s, r#"<text class="k" x="{}" y="{}">{what}</text>"#, n(C_KIND_X), n(cy + 3.5));
        }
    }
    s.push_str("</g>\n");
}

// ---------------------------------------------------------------------------------------------------------------
// The detail figure: every quantity, every control.

/// The detail figure as SVG text.
pub fn detail_svg(fig: &Figure, theme: Theme) -> String {
    let pal = theme.palette();
    let mut body = String::new();
    let title = "Every measured quantity, each against its controls on the same split";
    // A row with a negative value (a correlation can be) runs below 0; say so only when one does.
    let below = if fig.rows().any(|(_, r)| range(r).0 < 0.0) { " (below 0 where a value is negative)" } else { "" };
    let explain = format!(
        "Each row is one measured quantity over its metric's whole scale, 0 to 1{below}, with better always to the \
                   right (the axes of lower-is-better metrics are turned around). The dot is our measured value, the \
                   bar ±1 SD over seeds where there are several; the other marks are our controls. The values are \
                   written at the right."
    );
    let mut y = MARGIN + 15.0;
    let _ = writeln!(body, r#"<text class="t1" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y), esc(title));
    for l in wrap(&explain, 11.0, W - 2.0 * MARGIN) {
        y += LINE_H;
        let _ = writeln!(body, r#"<text class="t2" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y), esc(&l));
    }
    y += 22.0;
    y = legend(&mut body, fig, MARGIN, y);
    if fig.rows().next().is_none() {
        y += LINE_H;
        let _ = writeln!(body, r#"<text class="t2" x="{}" y="{}">No measured values yet.</text>"#, n(MARGIN), n(y));
    }
    for fam in &fig.families {
        y = family(&mut body, fam, y);
    }

    let mut notes = Vec::new();
    if fig.elsewhere.is_empty() {
        notes.push("Every experiment run, with its run records, is in results/README.md.".to_string());
    } else {
        notes.push(format!(
            "Also measured, not drawn here: {}. Every experiment run, with its run records, is in results/README.md.",
            fig.elsewhere.join(", ")
        ));
    }
    notes.push(format!(
        "Generated by `synaptext dashboard` from the records under results/, read as {SPEC} declares; a chance level that \
         no record holds comes from the task (the number of classes or candidates)."
    ));
    let mut fy = y + 2.0;
    for note in &notes {
        for l in wrap(note, 10.0, W - 2.0 * MARGIN) {
            fy += 13.0;
            let _ = writeln!(body, r#"<text class="ft" x="{}" y="{}">{}</text>"#, n(MARGIN), n(fy), esc(&l));
        }
    }
    let height = (fy + MARGIN).ceil();

    let measured_panels = fig.families.iter().flat_map(|f| &f.panels).filter(|p| !p.rows.is_empty()).count();
    let desc = format!(
        "{title}: {} in {}, grouped by family. Each row gives the metric, which direction is better, the held-out \
         unit, our measured value and our controls (chance, permutation null, random text as the prediction, noise, zero \
         or shuffled input, as each experiment ran them). The same values are in a table under the figure.",
        plural(fig.rows().count(), "measured quantity", "measured quantities"),
        plural(measured_panels, "experiment", "experiments"),
    );
    let mut s = String::new();
    let _ = writeln!(
        s,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title desc">"#,
        w = n(W),
        h = n(height)
    );
    let _ = writeln!(s, r#"<title id="title">{}</title>"#, esc(title));
    let _ = writeln!(s, r#"<desc id="desc">{}</desc>"#, esc(&desc));
    let _ = writeln!(
        s,
        "<!-- Generated by `synaptext dashboard` from {SPEC} and the records under results/; do not edit by hand. -->"
    );
    let _ = writeln!(
        s,
        "<style>text{{font-family:{FONT};fill:{ink}}}.t1{{font-size:15px;font-weight:600}}.t2,.lg{{font-size:11px;fill:{mu}}}\
         .fh{{font-size:10.5px;font-weight:600;letter-spacing:.04em;fill:{mu}}}.e{{font-size:11.5px;font-weight:600}}.tg{{font-size:9.5px;font-weight:400;fill:{mu}}}\
         .d{{font-size:10px;fill:{mu}}}.r{{font-size:10.5px}}.v{{font-size:10px;font-variant-numeric:tabular-nums}}\
         .nr{{font-size:10px;font-style:italic;fill:{mu}}}\
         .ax{{font-size:8.5px;fill:{mu};font-variant-numeric:tabular-nums}}.ft{{font-size:10px;fill:{mu}}}\
         .rule,.base{{stroke:{grid};stroke-width:1}}.m{{fill:{me}}}.sd{{stroke:{me};stroke-width:2}}\
         .ch{{stroke:{ink};stroke-width:1.6}}.k{{fill:none;stroke:{mu};stroke-width:1.3}}\
         .kd{{fill:none;stroke:{mu};stroke-width:1.3;stroke-dasharray:2 2}}</style>",
        ink = pal.ink,
        mu = pal.muted,
        grid = pal.grid,
        me = pal.measured,
    );
    s.push_str(&body);
    s.push_str("</svg>\n");
    s
}

/// What a legend item shows.
enum Item {
    Measured,
    Control(Kind),
    NoOutput,
}

/// The legend: the measured mark, then each control kind the figure uses, then the no-output mark when a control
/// gave none, wrapping to more lines when needed. Returns the y below it.
fn legend(s: &mut String, fig: &Figure, x0: f64, mut y: f64) -> f64 {
    let kinds: BTreeSet<Kind> = fig.rows().flat_map(|(_, r)| r.controls.iter().map(|(k, _)| *k)).collect();
    let mut items: Vec<(Item, &str)> = vec![(Item::Measured, "our measured value (±1 seed SD)")];
    items.extend(kinds.iter().map(|k| (Item::Control(*k), k.legend())));
    if fig.rows().any(|(_, r)| r.no_output.iter().any(NoOutput::is_total)) {
        items.push((Item::NoOutput, "a control with no output to score, named at the right"));
    }
    let mut x = x0;
    for (k, text) in items {
        let w = 16.0 + text_w(text, 11.0) * 0.86 + 18.0;
        if x > x0 && x + w > W - MARGIN {
            x = x0;
            y += 18.0;
        }
        let cy = y - 3.5;
        match k {
            Item::Measured => {
                let _ = writeln!(
                    s,
                    r#"<line class="sd" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
                    n(x),
                    n(cy),
                    n(x + 12.0),
                    n(cy)
                );
                let _ = writeln!(s, r#"<circle class="m" cx="{}" cy="{}" r="4.2"/>"#, n(x + 6.0), n(cy));
            }
            Item::Control(k) => s.push_str(&mark(k, x + 6.0, cy)),
            Item::NoOutput => s.push_str(&no_output_mark(x + 6.0, cy)),
        }
        let _ = writeln!(s, r#"<text class="lg" x="{}" y="{}">{}</text>"#, n(x + 16.0), n(y), esc(text));
        x += w;
    }
    y + 8.0
}

/// The mark of a control that gave no output: an empty dashed circle struck through, drawn beside its label and never
/// on an axis, where it would read as a value.
fn no_output_mark(x: f64, cy: f64) -> String {
    let r = 4.2;
    let d = r * std::f64::consts::FRAC_1_SQRT_2;
    format!(
        "<g class=\"no-output\"><circle class=\"kd\" cx=\"{}\" cy=\"{}\" r=\"{}\"/><line class=\"k\" x1=\"{}\" y1=\"{}\" \
         x2=\"{}\" y2=\"{}\"/></g>\n",
        n(x),
        n(cy),
        n(r),
        n(x - d),
        n(cy + d),
        n(x + d),
        n(cy - d)
    )
}

/// A control's mark at (x, cy).
fn mark(k: Kind, x: f64, cy: f64) -> String {
    let r = 4.2;
    let tick = |class: &str| {
        format!(r#"<line class="{class}" x1="{}" y1="{}" x2="{}" y2="{}"/>"#, n(x), n(cy - 6.5), n(x), n(cy + 6.5))
    };
    let s = match k {
        Kind::Chance => tick("ch"),
        Kind::Constant => tick("kd"),
        Kind::Null => format!(
            r#"<polygon class="k" points="{},{} {},{} {},{} {},{}"/>"#,
            n(x),
            n(cy - r),
            n(x + r),
            n(cy),
            n(x),
            n(cy + r),
            n(x - r),
            n(cy)
        ),
        Kind::Noise => format!(
            r#"<polygon class="k" points="{},{} {},{} {},{}"/>"#,
            n(x),
            n(cy - r),
            n(x + r),
            n(cy + r * 0.8),
            n(x - r),
            n(cy + r * 0.8)
        ),
        Kind::Zero => {
            format!(r#"<rect class="k" x="{}" y="{}" width="6.8" height="6.8"/>"#, n(x - 3.4), n(cy - 3.4))
        }
        Kind::Shuffled => format!(
            r#"<path class="k" d="M{} {}L{} {}M{} {}L{} {}"/>"#,
            n(x - 3.5),
            n(cy - 3.5),
            n(x + 3.5),
            n(cy + 3.5),
            n(x - 3.5),
            n(cy + 3.5),
            n(x + 3.5),
            n(cy - 3.5)
        ),
        // The zero input's square, sheared sideways: the same input, moved in time.
        Kind::TimeShifted => format!(
            r#"<polygon class="k" points="{},{} {},{} {},{} {},{}"/>"#,
            n(x - 1.6),
            n(cy - 3.4),
            n(x + 4.8),
            n(cy - 3.4),
            n(x + 1.6),
            n(cy + 3.4),
            n(x - 4.8),
            n(cy + 3.4)
        ),
        Kind::NoiseTrained => format!(r#"<circle class="k" cx="{}" cy="{}" r="{}"/>"#, n(x), n(cy), n(r)),
        // A clock: the noise-trained circle with a hand.
        Kind::TimingOnly => format!(
            r#"<path class="k" d="M{} {}A{r} {r} 0 1 0 {} {}A{r} {r} 0 1 0 {} {}M{} {}L{} {}L{} {}"/>"#,
            n(x - r),
            n(cy),
            n(x + r),
            n(cy),
            n(x - r),
            n(cy),
            n(x),
            n(cy - r),
            n(x),
            n(cy),
            n(x + r * 0.6),
            n(cy)
        ),
        // The null's diamond with a bar across it.
        Kind::NullSentence => format!(
            r#"<polygon class="k" points="{},{} {},{} {},{} {},{}"/><line class="k" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
            n(x),
            n(cy - r),
            n(x + r),
            n(cy),
            n(x),
            n(cy + r),
            n(x - r),
            n(cy),
            n(x - r),
            n(cy),
            n(x + r),
            n(cy)
        ),
        // The noise triangle upside down.
        Kind::ShuffledLabels => format!(
            r#"<polygon class="k" points="{},{} {},{} {},{}"/>"#,
            n(x),
            n(cy + r),
            n(x + r),
            n(cy - r * 0.8),
            n(x - r),
            n(cy - r * 0.8)
        ),
        Kind::Substitute => format!(
            r#"<path class="k" d="M{} {}L{} {}M{} {}L{} {}"/>"#,
            n(x - 4.5),
            n(cy),
            n(x + 4.5),
            n(cy),
            n(x),
            n(cy - 4.5),
            n(x),
            n(cy + 4.5)
        ),
        // A text cursor (an I-beam) across the axis, so it shows beside the dot and the SD bar, which lie along it.
        Kind::RandomSentence => format!(
            r#"<path class="k" d="M{} {}L{} {}M{} {}L{} {}M{} {}L{} {}"/>"#,
            n(x),
            n(cy - 6.5),
            n(x),
            n(cy + 6.5),
            n(x - 2.8),
            n(cy - 6.5),
            n(x + 2.8),
            n(cy - 6.5),
            n(x - 2.8),
            n(cy + 6.5),
            n(x + 2.8),
            n(cy + 6.5)
        ),
        // Two bars across the axis: loose words.
        Kind::RandomWords => format!(
            r#"<path class="k" d="M{} {}L{} {}M{} {}L{} {}"/>"#,
            n(x - 2.2),
            n(cy - 5.5),
            n(x - 2.2),
            n(cy + 5.5),
            n(x + 2.2),
            n(cy - 5.5),
            n(x + 2.2),
            n(cy + 5.5)
        ),
    };
    s + "\n"
}

fn family(s: &mut String, fam: &Family, mut y: f64) -> f64 {
    let _ = writeln!(
        s,
        r#"<line class="rule" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
        n(MARGIN),
        n(y + 4.0),
        n(W - MARGIN),
        n(y + 4.0)
    );
    // As written: an upper-cased "FMRI" or "EEG → TEXT" reads worse than the family's own name.
    let name = esc(&fam.name);
    let _ = writeln!(s, r#"<text class="fh" x="{}" y="{}">{name}</text>"#, n(MARGIN), n(y + 18.0));
    y += FAMILY_H;
    for p in &fam.panels {
        y = panel_svg(s, p, y);
    }
    if !fam.not_started.is_empty() {
        // Display names are longer than ids, so the line wraps rather than being cut.
        for line in wrap(&format!("Not yet run: {}", fam.not_started.join(", ")), 10.0, W - 2.0 * MARGIN) {
            y += LINE_H;
            let _ = writeln!(s, r#"<text class="nr" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y - 3.0), esc(&line));
        }
        y += PANEL_GAP;
    }
    y
}

fn panel_svg(s: &mut String, p: &Panel, mut y: f64) -> f64 {
    y += PANEL_H;
    let _ = writeln!(s, r#"<g class="panel" data-experiment="{}">"#, esc(&p.experiment));
    // The display name is the headline; the id follows as a small tag. An experiment without a
    // name yet shows its id once.
    let tag = if p.name == p.experiment {
        String::new()
    } else {
        format!(r#"<tspan class="tg" dx="6">{}</tspan>"#, esc(&p.experiment))
    };
    let tag_w = if tag.is_empty() { 0.0 } else { p.experiment.chars().count() as f64 * 9.5 * 0.58 + 6.0 };
    let title = esc(&fit(&p.name, 11.5, W - 2.0 * MARGIN - tag_w));
    let _ = writeln!(s, r#"<text class="e" x="{}" y="{}">{title}{tag}</text>"#, n(MARGIN), n(y - 4.0));
    for l in wrap(&details(p), 10.0, W - 2.0 * MARGIN) {
        y += DETAIL_H;
        let _ = writeln!(s, r#"<text class="d" x="{}" y="{}">{}</text>"#, n(MARGIN), n(y - 3.0), esc(&l));
    }
    if p.rows.is_empty() {
        y += LINE_H;
        let _ = writeln!(s, r#"<text class="nr" x="{}" y="{}">not yet run</text>"#, n(MARGIN), n(y - 3.0));
    }
    y += 2.0;
    for r in &p.rows {
        y = row(s, r, y);
    }
    s.push_str("</g>\n");
    y + PANEL_GAP
}

/// The row's axis: the metric's whole scale, from 0 to 1 (or to the largest value drawn, should one exceed 1).
/// Every row uses the same scale, so a small difference looks small.
/// It starts below 0 when a value drawn is negative (see [`low_end`]).
fn range(r: &Row) -> (f64, f64) {
    let sd = r.spread.unwrap_or(0.0).abs();
    let hi = r.controls.iter().map(|(_, x)| *x).fold(r.measured + sd, f64::max);
    let lo = low_end(std::iter::once(r.measured - sd).chain(r.controls.iter().map(|(_, x)| *x)));
    (lo, hi.max(1.0))
}

/// An axis end: "0", "1", the largest value when it exceeds 1, or a lower end below 0 ("−0.1", a minus sign).
fn end_label(x: f64) -> String {
    if x < 0.0 {
        format!("\u{2212}{:.1}", -x)
    } else if x == x.round() {
        format!("{x:.0}")
    } else {
        format!("{x:.2}")
    }
}

/// One measured quantity: label (wrapped when long), metric and direction; the strip on the metric's scale; the measured value and,
/// under it, the controls (wrapped to more lines when needed). Returns the y the next row starts at.
fn row(s: &mut String, r: &Row, y: f64) -> f64 {
    let cy = y + 8.0;
    let (lo, hi) = range(r);
    // Better is to the right: a lower-is-better axis runs from hi (left) to lo (right).
    let (left, right) = match r.direction {
        Direction::Higher => (lo, hi),
        Direction::Lower => (hi, lo),
    };
    let px = |v: f64| PLOT_X0 + PLOT_W * (v - left) / (right - left);
    let controls = controls_text(r);
    let tip = format!(
        "{} · {} · {} ({}) · held out: {} · measured {} · {}{} · {}",
        r.task_text(),
        r.label,
        r.metric,
        r.direction.text(),
        r.held_out,
        measured_text(r),
        if controls.is_empty() { "no control in the record" } else { controls.as_str() },
        r.above_null_text().map(|t| format!(" · {t}")).unwrap_or_default(),
        r.record_text()
    );
    let _ = writeln!(s, r#"<g class="row">"#);
    let _ = writeln!(s, "<title>{}</title>", esc(&tip));
    // A long label takes more lines: the figure has every quantity, so none is cut.
    let label = wrap(&r.label, 10.5, LABEL_W);
    for (i, l) in label.iter().enumerate() {
        let ly = cy + 3.5 + ROW_LINE * i as f64;
        let _ = writeln!(s, r#"<text class="r" x="{}" y="{}">{}</text>"#, n(MARGIN), n(ly), esc(l));
    }
    let direction = match r.direction {
        Direction::Higher => "higher is better",
        Direction::Lower => "lower is better, axis reversed",
    };
    let sub = esc(&fit(&format!("{} · {direction}", r.metric), 8.5, LABEL_W));
    let _ = writeln!(
        s,
        r#"<text class="ax" x="{}" y="{}">{sub}</text>"#,
        n(MARGIN),
        n(cy + 3.5 + ROW_LINE * label.len() as f64)
    );
    // The axis, its quarter ticks and its ends.
    let _ = writeln!(
        s,
        r#"<line class="base" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
        n(PLOT_X0),
        n(cy),
        n(PLOT_X0 + PLOT_W),
        n(cy)
    );
    // Ticks at the quarters of 0 to the top, and at 0 itself when the axis starts below it.
    let zero = (lo < 0.0).then_some(0.0);
    for v in zero.into_iter().chain([0.25, 0.5, 0.75].map(|q| q * hi)) {
        let x = px(v);
        let _ = writeln!(
            s,
            r#"<line class="base" x1="{}" y1="{}" x2="{}" y2="{}"/>"#,
            n(x),
            n(cy - 3.0),
            n(x),
            n(cy + 3.0)
        );
    }
    let _ = writeln!(
        s,
        r#"<text class="ax" x="{}" y="{}" text-anchor="end">{}</text>"#,
        n(PLOT_X0 - 6.0),
        n(cy + 3.0),
        end_label(left)
    );
    let _ = writeln!(
        s,
        r#"<text class="ax" x="{}" y="{}">{}</text>"#,
        n(PLOT_X0 + PLOT_W + 6.0),
        n(cy + 3.0),
        end_label(right)
    );
    for (k, x) in &r.controls {
        s.push_str(&mark(*k, px(*x), cy));
    }
    if let Some(sd) = r.spread.filter(|sd| *sd > 0.0) {
        let (a, b) = (px(r.measured - sd), px(r.measured + sd));
        let _ = writeln!(s, r#"<line class="sd" x1="{}" y1="{}" x2="{}" y2="{}"/>"#, n(a), n(cy), n(b), n(cy));
    }
    let _ = writeln!(s, r#"<circle class="m measured" cx="{}" cy="{}" r="4.2"/>"#, n(px(r.measured)), n(cy));
    let _ = writeln!(s, r#"<text class="v" x="{}" y="{}">{}</text>"#, n(VALUES_X), n(cy + 3.5), esc(&measured_text(r)));
    // Lines break between controls, never inside one: each name and its value are joined by a no-break space.
    let mut glued = control_entries(r, "\u{a0}");
    glued.truncate(r.controls.len() + usize::from(r.missing.is_some()));
    let mut lines = if glued.is_empty() { Vec::new() } else { wrap(&glued.join(" · "), 8.5, VALUES_W) };
    for (i, l) in lines.iter().enumerate() {
        let ly = cy + 3.5 + ROW_LINE * (i + 1) as f64;
        let _ = writeln!(s, r#"<text class="ax" x="{}" y="{}">{}</text>"#, n(VALUES_X), n(ly), esc(l));
    }
    // A control with no output at all: its own line, the no-output mark and its label, and nothing on the axis.
    for o in r.no_output.iter().filter(|o| o.is_total()) {
        lines.push(o.text());
        let ly = cy + 3.5 + ROW_LINE * lines.len() as f64;
        s.push_str(&no_output_mark(VALUES_X + 4.2, ly - 3.0));
        let _ = writeln!(s, r#"<text class="ax" x="{}" y="{}">{}</text>"#, n(VALUES_X + 12.0), n(ly), esc(&o.text()));
    }
    s.push_str("</g>\n");
    y + 8.0 + ROW_LINE * (lines.len().max(label.len()) as f64 + 1.0)
}

/// A coordinate with at most one decimal, never "-0".
fn n(x: f64) -> String {
    let s = format!("{x:.1}");
    let s = s.strip_suffix(".0").map(str::to_string).unwrap_or(s);
    if s == "-0" {
        "0".into()
    } else {
        s
    }
}

/// An estimate of a text's width: no font is read, so the estimate is generous (0.58 em per character).
fn text_w(s: &str, size: f64) -> f64 {
    s.chars().count() as f64 * size * 0.58
}

/// `s`, cut with an ellipsis to fit `max` by `text_w`.
fn fit(s: &str, size: f64, max: f64) -> String {
    if text_w(s, size) <= max {
        return s.to_string();
    }
    let keep = ((max / (size * 0.58)) as usize).saturating_sub(1);
    let out: String = s.chars().take(keep).collect();
    format!("{}…", out.trim_end())
}

/// `text` broken at spaces into lines that fit `max` by `text_w`.
fn wrap(text: &str, size: f64, max: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    for w in text.split(' ') {
        let candidate = if cur.is_empty() { w.to_string() } else { format!("{cur} {w}") };
        if cur.is_empty() || text_w(&candidate, size) <= max {
            cur = candidate;
        } else {
            lines.push(std::mem::replace(&mut cur, w.to_string()));
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines.into_iter().map(|l| fit(&l, size, max)).collect()
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    use super::super::plan::Item;
    use super::super::testutil::fixture;
    use super::*;

    fn row(label: &str, direction: Direction, measured: f64, spread: Option<f64>, controls: &[(Kind, f64)]) -> Row {
        Row {
            label: label.into(),
            metric: "acc".into(),
            direction,
            held_out: "session".into(),
            task: Task::WordClassification,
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

    /// The detail figure has every quantity, so a long label takes a second line instead of losing its end, and the
    /// row grows by that line.
    #[test]
    fn a_long_label_wraps_in_the_detail_figure() {
        let height = |label: &str| {
            let mut s = String::new();
            let end = super::row(&mut s, &row(label, Direction::Higher, 0.5, None, &[(Kind::Chance, 0.2)]), 0.0);
            (s, end)
        };
        let (short, a) = height("top-10 of 50");
        let (long, b) = height("A decoder on MEG (CC BY-NC 4.0, non-commercial) · top-10 of 50");
        assert_eq!((short.matches(r#"class="r""#).count(), long.matches(r#"class="r""#).count()), (1, 2), "{long}");
        assert!(long.contains(">A decoder on MEG (CC BY-NC 4.0,</text>"), "{long}");
        assert!(long.contains(">non-commercial) · top-10 of 50</text>"), "{long}");
        assert_eq!(b - a, ROW_LINE);
    }

    fn figure() -> Figure {
        let p = |id: &str, rows: Vec<Row>| Panel {
            experiment: id.into(),
            name: format!("{id} name"),
            phase: Some(4),
            datasets: vec!["LibriBrain & co".into()],
            participants: Some(1),
            seeds: Some(3),
            rows,
            headline: 0,
        };
        Figure {
            families: vec![Family {
                name: "Listening MEG".into(),
                panels: vec![
                    p(
                        "E4.1",
                        vec![
                            row("speech F1", Direction::Higher, 0.90, Some(0.003), &[(Kind::Chance, 0.77)]),
                            row("WER", Direction::Lower, 0.93, None, &[(Kind::Null, 0.97), (Kind::Shuffled, 0.96)]),
                        ],
                    ),
                    p("E4.3", vec![]),
                ],
                not_started: vec!["E4.7".into(), "E4.8".into()],
            }],
            elsewhere: vec!["E4.10".into()],
        }
    }

    /// The text of the first element group that starts with `start`, up to its `</g>`.
    fn group<'a>(svg: &'a str, start: &str) -> &'a str {
        let a = svg.find(start).unwrap();
        &svg[a..a + svg[a..].find("</g>").unwrap()]
    }

    /// Three rows that cover the cases: a large gap (MEG-MASC 0.696 against 0.0074), a small one (Tang S1 BERTScore
    /// 0.807 against 0.790), and a row below its strongest control (0.242 against 0.246). Plus a family with nothing
    /// measured and one panel not yet run.
    fn compact() -> Figure {
        let p = |id: &str, name: &str, rows: Vec<Row>, headline: usize| Panel {
            experiment: id.into(),
            name: name.into(),
            phase: Some(4),
            datasets: vec![],
            participants: None,
            seeds: None,
            rows,
            headline,
        };
        let r = |label: &str, measured: f64, controls: &[(Kind, f64)]| {
            row(label, Direction::Higher, measured, None, controls)
        };
        Figure {
            families: vec![
                Family {
                    name: "Reading · EEG → text".into(),
                    panels: vec![p(
                        "E2.5",
                        "Input controls: zero, shuffled, sentence-disjoint",
                        vec![r("sentence-disjoint · BLEU-1", 0.242, &[(Kind::Zero, 0.246), (Kind::Shuffled, 0.240)])],
                        0,
                    )],
                    not_started: vec![],
                },
                Family { name: "Attempted speech → text".into(), panels: vec![], not_started: vec!["B2T".into()] },
                Family {
                    name: "Listening · MEG / EEG".into(),
                    panels: vec![
                        p(
                            "E4.4",
                            "brainmagick · MEG-MASC segment retrieval",
                            vec![r(
                                "segment retrieval · top-10",
                                0.696,
                                &[(Kind::Chance, 0.0074), (Kind::Null, 0.0071)],
                            )],
                            0,
                        ),
                        p("E4.5", "brainmagick · MOUS", vec![], 0),
                    ],
                    not_started: vec!["d'Ascoli".into()],
                },
                Family {
                    name: "Listening · fMRI → meaning".into(),
                    panels: vec![p(
                        "E5.2",
                        "Semantic decoder · subject S1",
                        vec![
                            row("S1 · WER", Direction::Lower, 0.93, None, &[(Kind::Null, 0.96)]),
                            r("S1 · BERTScore", 0.807, &[(Kind::Null, 0.790), (Kind::Chance, 0.5)]),
                        ],
                        1,
                    )],
                    not_started: vec![],
                },
            ],
            elsewhere: vec!["Class-balanced folds".into()],
        }
    }

    /// The visible text of an SVG: everything outside its tags, each run of white space one space (so a wrapped
    /// line reads on).
    fn visible(svg: &str) -> String {
        let t = regex::Regex::new(r"<[^>]*>").unwrap().replace_all(svg, " ").into_owned();
        t.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn the_readme_figure_has_one_headline_row_per_experiment() {
        let f = compact();
        let s = svg(&f, Theme::Light);
        assert_eq!(s.matches(r#"<g class="row""#).count(), 3, "{s}");
        assert_eq!(s.matches(r#"class="m measured""#).count(), 3);
        assert_eq!(s.matches(r#"<circle class="ring""#).count(), 3 + 1, "one per row and the legend's");
        // Measured minus the strongest control, signed, with the control's kind.
        let row = |id: &str| group(&s, &format!(r#"<g class="row" data-experiment="{id}">"#)).to_string();
        let meg = row("E4.4");
        assert!(meg.contains(">+0.689</text>") && meg.contains(r#"<text class="k" x="748" y="#), "{meg}");
        assert!(meg.contains(">vs chance</text>"), "{meg}");
        let tang = row("E5.2");
        assert!(tang.contains(">+0.017</text>") && tang.contains(">vs null</text>"), "{tang}");
        assert!(tang.contains("S1 · BERTScore") && !tang.contains("WER"), "the marked headline: {tang}");
        let disjoint = row("E2.5");
        assert!(disjoint.contains(">\u{2212}0.004</text>") && disjoint.contains(">vs zero</text>"), "{disjoint}");
        // Grouped by family; a family with nothing measured has no heading, only its count in the footer.
        let text = visible(&s);
        assert!(text.find("Reading · EEG → text").unwrap() < text.find("Listening · MEG / EEG").unwrap());
        assert!(!s.contains(r#">Attempted speech → text</text>"#), "{s}");
        assert!(
            text.contains(
                "Not yet run, experiments by family: Attempted speech → text (1), Listening · MEG / EEG (2)."
            ),
            "{text}"
        );
        assert!(text.contains(&format!("is in the detail figure, {DETAIL_LIGHT}.")), "{text}");
        assert!(text.contains("is in results/README.md, including those that neither figure draws."), "{text}");
        // Display names only: no experiment id is visible, and nothing published.
        for id in ["E2.5", "E4.4", "E4.5", "E5.2"] {
            assert!(!text.contains(id), "{id} in {text}");
        }
        let lower = s.to_lowercase();
        for word in ["published", "tolerance", "gap", "reproduc"] {
            assert!(!lower.contains(word), "{word} in the figure");
        }
        // The title and description say what the ring is: the strongest control, not every control.
        assert!(s.contains("<title id=\"title\">Our measured values against the strongest control we ran"), "{s}");
        assert!(s.contains("the ring is the strongest of the controls we ran on the same split"), "{s}");
        assert!(s.contains("best score with the brain signal removed or scrambled (strongest control)"), "{s}");
    }

    #[test]
    fn the_readme_figure_draws_on_one_axis_and_its_size_fits_the_readme() {
        let s = svg(&compact(), Theme::Light);
        let cx = |id: &str, class: &str| -> f64 {
            let g = group(&s, &format!(r#"<g class="row" data-experiment="{id}">"#));
            let tag = format!(r#"<circle class="{class}" cx=""#);
            let a = g.find(&tag).unwrap() + tag.len();
            g[a..a + g[a..].find('"').unwrap()].parse().unwrap()
        };
        // One shared axis: 0 at C_PLOT_X0, 1 at its other end, for every row.
        assert!((cx("E4.4", "m measured") - (C_PLOT_X0 + C_PLOT_W * 0.696)).abs() < 0.06);
        assert!((cx("E5.2", "ring") - (C_PLOT_X0 + C_PLOT_W * 0.790)).abs() < 0.06);
        assert!(cx("E2.5", "m measured") < cx("E2.5", "ring"), "below its strongest control: left of the ring");
        assert_eq!(s.matches(r#"<line class="grid""#).count(), 5);
        // The themes differ only in style, and the same input gives the same bytes.
        let dark = svg(&compact(), Theme::Dark);
        let body = |s: &str| s.lines().filter(|l| !l.starts_with("<style>")).collect::<Vec<_>>().join("\n");
        assert_eq!(body(&s), body(&dark));
        assert_eq!(s, svg(&compact(), Theme::Light));
        // 16 experiments in 5 families fit in about 450–580 px at 880 wide.
        let mut f = compact();
        let one = f.families[0].panels[0].clone();
        f.families = (0..5)
            .map(|i| Family {
                name: format!("Family {i}"),
                panels: vec![one.clone(); if i == 0 { 4 } else { 3 }],
                not_started: vec!["x".into()],
            })
            .collect();
        let big = svg(&f, Theme::Light);
        let h: f64 = big[big.find("height=\"").unwrap() + 8..].split('"').next().unwrap().parse().unwrap();
        assert!((440.0..=580.0).contains(&h), "height {h}");
    }

    #[test]
    fn the_strongest_control_is_the_best_of_all_chance_included() {
        let r = |d: Direction, cs: &[(Kind, f64)]| row("x", d, 0.5, None, cs);
        assert_eq!(
            strongest(&r(Direction::Higher, &[(Kind::Null, 0.2), (Kind::Chance, 0.25)])),
            Some((Kind::Chance, 0.25))
        );
        assert_eq!(
            strongest(&r(Direction::Lower, &[(Kind::Null, 0.9), (Kind::Shuffled, 0.8)])),
            Some((Kind::Shuffled, 0.8))
        );
        assert_eq!(
            strongest(&r(Direction::Higher, &[(Kind::Noise, 0.3), (Kind::Zero, 0.3)])),
            Some((Kind::Noise, 0.3))
        );
        assert_eq!(strongest(&r(Direction::Higher, &[])), None);
        assert_eq!(
            [signed(0.6886), signed(-0.004), signed(0.0001), signed(-0.0)],
            ["+0.689", "\u{2212}0.004", "0.000", "0.000"]
        );
    }

    #[test]
    fn one_row_per_measured_quantity_and_no_published_value() {
        let f = figure();
        let s = detail_svg(&f, Theme::Light);
        assert_eq!(s.matches(r#"<g class="row">"#).count(), f.rows().count());
        assert_eq!(s.matches(r#"class="m measured""#).count(), 2);
        let lower = s.to_lowercase();
        for word in ["published", "tolerance", "gap", "reproduc"] {
            assert!(!lower.contains(word), "{word} in the figure");
        }
        assert!(s.contains("LibriBrain &amp; co · held out: session · 1 participant · 1 run, 3 seeds"), "{s}");
        assert!(s.contains("0.900 ± 0.003"), "{s}");
        assert!(s.contains("chance\u{a0}0.770"), "{s}");
        assert!(s.contains(">Not yet run: E4.7, E4.8</text>"), "{s}");
        // The display name is the panel's headline, the id a small tag after it.
        assert!(s.contains(r#">E4.1 name<tspan class="tg" dx="6">E4.1</tspan></text>"#), "{s}");
        assert!(s.contains("Also measured, not drawn here: E4.10."), "{s}");
    }

    #[test]
    fn the_bytes_are_deterministic_and_the_themes_differ_only_in_style() {
        let f = figure();
        let (light, dark) = (detail_svg(&f, Theme::Light), detail_svg(&f, Theme::Dark));
        assert_eq!(light, detail_svg(&f, Theme::Light));
        assert_ne!(light, dark);
        let body = |s: &str| s.lines().filter(|l| !l.starts_with("<style>")).collect::<Vec<_>>().join("\n");
        assert_eq!(body(&light), body(&dark));
        assert!(!light.contains("NaN"));
    }

    #[test]
    fn a_panel_not_yet_run_has_no_measured_mark() {
        let s = detail_svg(&figure(), Theme::Light);
        let p = group(&s, r#"<g class="panel" data-experiment="E4.3">"#);
        assert!(p.contains(">not yet run</text>"), "{p}");
        assert!(!p.contains("measured"), "{p}");
        assert!(!p.contains(r#"<g class="row">"#), "{p}");
    }

    #[test]
    fn better_is_always_to_the_right() {
        // Higher is better: the measured 0.90 is right of chance 0.77. Lower is better: the axis turns around, so the
        // measured 0.93 is right of the null 0.97, and the left end is the larger number.
        let s = detail_svg(&figure(), Theme::Light);
        let cx = |r: &str| -> f64 {
            let a = r.find(r#"class="m measured" cx=""#).unwrap() + r#"class="m measured" cx=""#.len();
            r[a..a + r[a..].find('"').unwrap()].parse().unwrap()
        };
        let rows: Vec<&str> = s.split(r#"<g class="row">"#).skip(1).collect();
        // The first number after the tag: a line's x1, or the x of a polygon's first point ("x,y x,y ...").
        let x_of = |r: &str, tag: &str| -> f64 {
            let a = r.find(tag).unwrap() + tag.len();
            r[a..a + r[a..].find(['"', ',']).unwrap()].parse().unwrap()
        };
        assert!(cx(rows[0]) > x_of(rows[0], r#"<line class="ch" x1=""#));
        assert!(cx(rows[1]) > x_of(rows[1], r#"<polygon class="k" points=""#));
        assert!(rows[1].contains("lower is better, axis reversed"), "{}", rows[1]);
        // Every axis is the metric's whole scale: 0 to 1, turned around for lower-is-better.
        assert!(rows[0].contains(r#"text-anchor="end">0</text>"#), "{}", rows[0]);
        assert!(rows[1].contains(r#"text-anchor="end">1</text>"#), "{}", rows[1]);
    }

    #[test]
    fn participants_above_the_null_are_counted_in_words() {
        let mut r = row("x", Direction::Higher, 0.3, None, &[]);
        assert_eq!(r.above_null_text(), None);
        r.above_null = Some((1, 10));
        assert_eq!(
            r.above_null_text().as_deref(),
            Some("1 of 10 participants above the permutation null (p < 0.05, each)")
        );
        r.above_null = Some((1, 1));
        assert_eq!(
            r.above_null_text().as_deref(),
            Some("1 of 1 participant above the permutation null (p < 0.05, each)")
        );
    }

    #[test]
    fn numbers_and_text() {
        assert_eq!(value(0.2633), "0.263");
        assert_eq!(value(0.0007), "0.0007");
        assert_eq!(n(-0.01), "0");
        assert_eq!(n(12.26), "12.3");
        assert_eq!(fit("abcdefghij", 10.0, 30.0), "abcd…");
        assert_eq!(esc("Brennan & Hale <2019>"), "Brennan &amp; Hale &lt;2019&gt;");
        assert_eq!(range(&row("x", Direction::Higher, 0.5, Some(0.01), &[(Kind::Chance, 0.25)])), (0.0, 1.0));
        assert_eq!(range(&row("x", Direction::Lower, 0.9, None, &[(Kind::Null, 1.2)])), (0.0, 1.2));
        assert_eq!((end_label(1.0), end_label(1.2)), ("1".to_string(), "1.20".to_string()));
    }

    const SPEC_OK: &str = r#"
[[panel]]
experiment = "E1.1"
task = "word_classification"
record = "fam/m"
held_out = "session"
[[panel.row]]
label = "acc"
metric = "acc"
direction = "higher"
measured = "/summary/acc"
spread = "/summary/sd"
controls = [
  { kind = "chance", value = 0.25, note = "4 classes" },
  { kind = "null", at = ["/summary/null/0", "/summary/null/1"] },
  { kind = "shuffled", at = "/shuf", record = "fam/ctl", tag = "ctl-a" },
]
[[panel]]
experiment = "E1.2"
task = "word_classification"
record = "fam/none"
held_out = "trial"
"#;

    fn phases() -> Vec<Phase> {
        let item =
            |id: &str, status: Status| Item { id: id.into(), status, note: String::new(), blocker: String::new() };
        vec![Phase {
            number: 1,
            name: "Inner speech (Nieto 2022)".into(),
            items: vec![item("E1.1", Status::Done), item("E1.2", Status::NotStarted), item("E1.3", Status::Blocked)],
        }]
    }

    fn write(repo: &Path, dir: &str, name: &str, body: &str) {
        let d = repo.join("results").join(dir);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(name), body).unwrap();
    }

    #[test]
    fn load_reads_every_value_from_the_records() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        std::fs::write(repo.join(SPEC), SPEC_OK).unwrap();
        write(
            repo,
            "fam/m",
            "20261201T000000Z-a.json",
            r#"{"n_participants": 10, "seeds": [1, 2, 3], "summary": {"acc": 0.4, "sd": 0.01, "null": [0.24, 0.26]}}"#,
        );
        // The latest non-smoke record is read; a smoke record is never read.
        write(
            repo,
            "fam/m",
            "20261202T000000Z-b.json",
            r#"{"n_participants": 10, "seeds": [1, 2, 3], "summary": {"acc": 0.41, "sd": 0.02, "null": [0.24, 0.26]}}"#,
        );
        write(repo, "fam/m", "20261203T000000Z-b-smoke.json", r#"{"summary": {"acc": 0.99}}"#);
        write(repo, "fam/ctl", "20261201T000000Z-ctl-a.json", r#"{"shuf": 0.3}"#);
        write(repo, "fam/ctl", "20261202T000000Z-ctl-b.json", r#"{"shuf": 0.9}"#);
        let fig = Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default()).unwrap().unwrap();
        let fam = &fig.families[0];
        assert_eq!(fam.name, "Inner speech");
        let r = &fam.panels[0].rows[0];
        assert_eq!((r.measured, r.spread, r.run_id.as_str()), (0.41, Some(0.02), "20261202T000000Z-b"));
        let kinds: Vec<Kind> = r.controls.iter().map(|(k, _)| *k).collect();
        assert_eq!(kinds, vec![Kind::Chance, Kind::Null, Kind::Shuffled]);
        // The null is in the row's own record; the shuffled input's record is another one, which the page links.
        assert_eq!(r.control_records, vec![("fam/ctl".to_string(), "20261201T000000Z-ctl-a".to_string())]);
        for ((_, got), want) in r.controls.iter().zip([0.25, 0.25, 0.3]) {
            assert!((got - want).abs() < 1e-12, "{got} {want}");
        }
        assert_eq!((fam.panels[0].participants, fam.panels[0].seeds), (Some(10), Some(3)));
        // E1.2 has a panel but no record: not yet run, and not listed again; E1.3 has no panel and is blocked.
        assert!(fam.panels[1].rows.is_empty());
        assert_eq!(fam.not_started, vec!["E1.3".to_string()]);
        // No spec, no figure.
        std::fs::remove_file(repo.join(SPEC)).unwrap();
        assert!(Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default()).unwrap().is_none());
    }

    /// E10.2's shape: three seeds, a time-shifted input with output in each, and a noise input that gave none (null
    /// value, 0 samples) in two seeds or in all three.
    const NO_OUTPUT_RECORD: &str = r#"{"seeds": [0, 1, 2], "summary": {"r": 0.6, "sd": 0.01, "by_seed": {
        "0": {"noise": {"samples": 94, "r": 0.0066}, "none": {"samples": 0, "r": null}, "shifted": {"samples": 190, "r": -0.04}},
        "1": {"noise": {"samples": 0, "r": null}, "none": {"samples": 0, "r": null}, "shifted": {"samples": 190, "r": -0.05}},
        "2": {"noise": {"samples": 0, "r": null}, "none": {"samples": 0, "r": null}, "shifted": {"samples": 196, "r": -0.03}}}}}"#;

    fn no_output_spec(noise: &str) -> String {
        format!(
            r#"
[[panel]]
experiment = "E1.1"
task = "word_classification"
record = "fam/m"
held_out = "word"
[[panel.row]]
label = "mel r"
metric = "r"
direction = "higher"
measured = "/summary/r"
spread = "/summary/sd"
controls = [
  {{ kind = "time_shifted", at = ["/summary/by_seed/0/shifted/r", "/summary/by_seed/1/shifted/r", "/summary/by_seed/2/shifted/r"] }},
  {{ kind = "noise", at = ["/summary/by_seed/0/{noise}/r", "/summary/by_seed/1/{noise}/r", "/summary/by_seed/2/{noise}/r"], samples =["/summary/by_seed/0/{noise}/samples", "/summary/by_seed/1/{noise}/samples", "/summary/by_seed/2/{noise}/samples"] }},
]
"#
        )
    }

    fn load_no_output(noise: &str) -> Result<Figure> {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        std::fs::write(repo.join(SPEC), no_output_spec(noise)).unwrap();
        write(repo, "fam/m", "20261201T000000Z-a.json", NO_OUTPUT_RECORD);
        Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default()).map(Option::unwrap)
    }

    /// The time-shifted input is a control kind of its own, with its own word, legend entry and mark.
    #[test]
    fn a_time_shifted_input_is_a_control_kind_of_its_own() {
        let fig = load_no_output("noise").unwrap();
        let r = &fig.families[0].panels[0].rows[0];
        assert_eq!(r.controls[0].0, Kind::TimeShifted);
        assert!((r.controls[0].1 + 0.04).abs() < 1e-12, "{}", r.controls[0].1);
        assert!(controls_text(r).starts_with("time-shifted -0.040 · "), "{}", controls_text(r));
        let detail = detail_svg(&fig, Theme::Light);
        assert!(detail.contains("input shifted in time"), "the legend names it");
        let shape = mark(Kind::TimeShifted, 0.0, 0.0);
        let others = [Kind::Noise, Kind::Zero, Kind::Shuffled, Kind::Null, Kind::NoiseTrained, Kind::ShuffledLabels];
        assert!(others.iter().all(|k| mark(*k, 0.0, 0.0) != shape), "a mark of its own");
        assert!(shape.contains(r#"class="k""#), "the controls' muted ink, like the others");
        let clock = mark(Kind::TimingOnly, 0.0, 0.0);
        assert!(clock != shape && others.iter().all(|k| mark(*k, 0.0, 0.0) != clock), "timing-only has its own mark");
        assert_eq!(Kind::TimingOnly.word(), "timing-only");
    }

    /// A negative value (a correlation can be one: E10.2's time-shifted input is about −0.04) moves the axis's lower
    /// end below 0, to a tenth, in both figures and their words, so no mark lands left of the axis; with no negative
    /// value the axis still starts at 0.
    #[test]
    fn a_negative_value_extends_the_axis_below_zero() {
        assert_eq!(low_end([0.2, 0.0, 0.9]), 0.0);
        assert_eq!(low_end([0.6, -0.0425]), -0.1);
        assert_eq!(low_end([-0.3]), -0.3);
        assert_eq!(low_end([-0.31]), -0.4);
        assert_eq!(low_end([-1.0]), -1.0);
        assert_eq!(end_label(-0.1), "\u{2212}0.1");
        let fig = load_no_output("noise").unwrap();
        let r = &fig.families[0].panels[0].rows[0];
        assert_eq!(range(r), (-0.1, 1.0));
        assert_eq!(headline_axis(&fig), (-0.1, 1.0));
        // The marks stay on the axis: the lowest value sits right of the axis start.
        let x = PLOT_X0 + PLOT_W * (-0.04 - -0.1) / 1.1;
        assert!(x > PLOT_X0, "{x}");
        let detail = detail_svg(&fig, Theme::Light);
        assert!(detail.contains(">\u{2212}0.1</text>"), "the lower end is labelled");
        assert!(detail.contains("0 to 1 (below 0 where a value is negative)"));
        let readme = svg(&fig, Theme::Light);
        assert!(readme.contains("one axis, \u{2212}0.1 to 1,") && readme.contains("axis from \u{2212}0.1 to 1 where"));
        assert!(readme.contains(">\u{2212}0.1</text>") && readme.contains(">0</text>"), "both the end and 0");
        // Without a negative value nothing changes.
        assert_eq!(range(&row("x", Direction::Higher, 0.5, Some(0.01), &[(Kind::Chance, 0.25)])), (0.0, 1.0));
        assert!(!detail_svg(&figure(), Theme::Light).contains("below 0"));
        assert!(svg(&figure(), Theme::Light).contains("one axis, 0 to 1,"));
    }

    /// A control with output in some seeds is the mean over those, and says how many gave none.
    #[test]
    fn a_control_with_output_in_some_seeds_is_their_mean_and_says_so() {
        let fig = load_no_output("noise").unwrap();
        let r = &fig.families[0].panels[0].rows[0];
        assert_eq!(r.controls.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![Kind::TimeShifted, Kind::Noise]);
        assert!((r.controls[1].1 - 0.0066).abs() < 1e-12);
        assert_eq!(r.no_output, vec![NoOutput { kind: Kind::Noise, silent: 2, of: 3 }]);
        assert!(
            controls_text(r).ends_with("noise 0.0066 (mean of 1 of 3; 2 gave no output, 0 samples)"),
            "{}",
            controls_text(r)
        );
    }

    /// A control that gave no output in any seed has no value: it is never drawn on the axis, never written as 0,
    /// and never left out as if it had not been run. Every page that lists controls says "no output (0 samples)".
    #[test]
    fn no_output_never_renders_as_zero() {
        let fig = load_no_output("none").unwrap();
        let r = &fig.families[0].panels[0].rows[0];
        assert_eq!(r.controls.iter().map(|(k, _)| *k).collect::<Vec<_>>(), vec![Kind::TimeShifted]);
        assert_eq!(r.no_output, vec![NoOutput { kind: Kind::Noise, silent: 3, of: 3 }]);
        assert_eq!(strongest(r).map(|(k, _)| k), Some(Kind::TimeShifted), "never the strongest control");
        let text = controls_text(r);
        assert!(text.ends_with(" · noise: no output (0 samples)"), "{text}");
        for zero in ["noise 0", "noise\u{a0}0", "noise −0", "noise: 0"] {
            assert!(!text.contains(zero), "{text}");
        }
        // The detail figure: no noise mark on the axis, the no-output mark and its label at the right.
        let detail = detail_svg(&fig, Theme::Light);
        // Two polygons: the time-shifted mark in the legend and on the axis; no noise triangle in either.
        assert_eq!(detail.matches("<polygon").count(), 2);
        assert!(!detail.contains("noise input"), "the legend lists only kinds drawn with a value");
        assert_eq!(detail.matches(r#"<g class="no-output">"#).count(), 2, "one in the legend, one in the row");
        assert!(detail.contains(">noise: no output (0 samples)</text>"));
        assert!(!detail.contains("noise\u{a0}0") && !detail.contains("noise 0"));
        // The README figure: the strongest control with a value, and the no-output control in the row's tip.
        let readme = svg(&fig, Theme::Light);
        assert!(readme.contains("strongest control: time-shifted"));
        assert!(readme.contains(" · noise: no output (0 samples) · record "));
        // No control with a value at all: the README figure says "no output", not "no control".
        let mut only = fig.clone();
        only.families[0].panels[0].rows[0].controls.clear();
        let readme = svg(&only, Theme::Light);
        assert!(readme.contains(">no output</text>") && !readme.contains(">no control</text>"));
        assert_eq!(controls_text(&only.families[0].panels[0].rows[0]), "noise: no output (0 samples)");
    }

    /// No output is read only from a null value whose sample count is 0; anything else is an error, so a missing
    /// number is never shown as no output, and no output never as a number.
    #[test]
    fn no_output_needs_a_null_value_and_zero_samples() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(repo, "fam/m", "20261201T000000Z-a.json", NO_OUTPUT_RECORD);
        let load = |controls: &str| {
            let spec = format!(
                "[[panel]]\nexperiment = \"E1.1\"\ntask = \"word_classification\"\nrecord = \"fam/m\"\nheld_out = \"word\"\n[[panel.row]]\nlabel = \"r\"\n\
                 metric = \"r\"\ndirection = \"higher\"\nmeasured = \"/summary/r\"\ncontrols = [{controls}]\n"
            );
            std::fs::write(repo.join(SPEC), spec).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
                .map(|_| ())
                .map_err(|e| format!("{e:#}"))
        };
        // A null without `samples` is not a number.
        let e = load(r#"{ kind = "noise", at = "/summary/by_seed/1/noise/r" }"#).unwrap_err();
        assert!(e.contains("is not a number"), "{e}");
        // A null whose count is not 0.
        let e = load(
            r#"{ kind = "noise", at = "/summary/by_seed/1/noise/r", samples = "/summary/by_seed/0/noise/samples" }"#,
        )
        .unwrap_err();
        assert!(e.contains("is null in record") && e.contains("is 94"), "{e}");
        // A number whose count is 0.
        let e = load(
            r#"{ kind = "noise", at = "/summary/by_seed/0/noise/r", samples = "/summary/by_seed/1/noise/samples" }"#,
        )
        .unwrap_err();
        assert!(e.contains("is 0 in record") && e.contains("is not null"), "{e}");
        // One count for each value.
        let e = load(
            r#"{ kind = "noise", at = ["/summary/by_seed/0/noise/r", "/summary/by_seed/1/noise/r"], samples = "/summary/by_seed/0/noise/samples" }"#,
        )
        .unwrap_err();
        assert!(e.contains("one pointer for each value"), "{e}");
        // A count that is not a whole number.
        let e =
            load(r#"{ kind = "noise", at = "/summary/by_seed/1/noise/r", samples = "/summary/by_seed/0/noise/r" }"#)
                .unwrap_err();
        assert!(e.contains("is not a whole number of samples"), "{e}");
        // Two controls of one kind, one with `samples`: which one a no-output note belongs to would be unclear.
        let e = load(
            r#"{ kind = "noise", at = "/summary/by_seed/0/noise/r", samples = "/summary/by_seed/0/noise/samples" },
               { kind = "noise", at = "/summary/by_seed/0/shifted/r" }"#,
        )
        .unwrap_err();
        assert!(e.contains("the row's only noise control"), "{e}");
        // A nominal chance value cannot take `samples`.
        let e = load(
            r#"{ kind = "chance", value = 0.5, note = "2 classes", samples = "/summary/by_seed/0/noise/samples" }"#,
        )
        .unwrap_err();
        assert!(e.contains("without `samples`"), "{e}");
        // With output in every value, `samples` changes nothing.
        load(r#"{ kind = "noise", at = "/summary/by_seed/0/noise/r", samples = "/summary/by_seed/0/noise/samples" }"#)
            .unwrap();
    }

    /// The headline is the marked row, else the first; it must be higher-is-better, checked from the file alone (a
    /// panel not yet run too), and at most one row of a panel is marked.
    #[test]
    fn the_headline_row_is_marked_or_first_and_higher_is_better() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(repo, "fam/m", "20261201T000000Z-a.json", r#"{"summary": {"wer": 0.93, "bs": 0.81}}"#);
        let spec = |wer_mark: &str, bs_mark: &str, record: &str| {
            format!(
                r#"
[[panel]]
experiment = "E1.1"
task = "word_classification"
record = "{record}"
held_out = "story"
[[panel.row]]
label = "S1 · WER"
metric = "wer"
direction = "lower"
measured = "/summary/wer"
{wer_mark}
[[panel.row]]
label = "S1 · BERTScore"
metric = "bertscore"
direction = "higher"
measured = "/summary/bs"
{bs_mark}
"#
            )
        };
        let load = |s: String| {
            std::fs::write(repo.join(SPEC), s).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
        };
        let fig = load(spec("", "headline = true", "fam/m")).unwrap().unwrap();
        let p = &fig.families[0].panels[0];
        assert_eq!(p.headline_row().map(|r| r.label.as_str()), Some("S1 · BERTScore"));
        // Unmarked, the first row is the headline: lower-is-better is refused, naming the panel and the row.
        for record in ["fam/m", "fam/none"] {
            let e = format!("{:#}", load(spec("", "", record)).map(|_| ()).unwrap_err());
            assert!(e.contains("pipeline/figure.toml: panel E1.1"), "{e}");
            assert!(e.contains(r#"the headline row "S1 · WER" is lower-is-better"#), "{e}");
            assert!(e.contains("mark a higher-is-better row of this panel with `headline = true`"), "{e}");
        }
        let e = format!("{:#}", load(spec("headline = true", "", "fam/m")).map(|_| ()).unwrap_err());
        assert!(e.contains(r#""S1 · WER" is lower-is-better"#), "{e}");
        let e = format!("{:#}", load(spec("headline = true", "headline = true", "fam/m")).map(|_| ()).unwrap_err());
        assert!(e.contains("2 rows are marked `headline = true`"), "{e}");
    }

    /// Two runs of one directory, each with one condition in its summary (E4.3: `train100`, then `train13`): a row
    /// with `condition` reads the latest record that has it, and so do its controls; without one, the latest record.
    #[test]
    fn a_row_with_a_condition_reads_the_latest_record_that_has_it() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(repo, "fam/m", "20261201T000000Z-m.json", r#"{"summary": {"train100": {"acc": 0.62, "null": 0.2}}}"#);
        write(repo, "fam/m", "20261202T000000Z-m.json", r#"{"summary": {"train13": {"acc": 0.56, "null": 0.21}}}"#);
        let spec = |cond_full: &str, cond_part: &str| {
            format!(
                r#"
[[panel]]
experiment = "E1.1"
task = "word_classification"
record = "fam/m"
held_out = "segment"
[[panel.row]]
label = "full"
metric = "acc"
direction = "higher"
measured = "/summary/train100/acc"
{cond_full}
controls = [{{ kind = "null", at = "/summary/train100/null" }}]
[[panel.row]]
label = "part"
metric = "acc"
direction = "higher"
measured = "/summary/train13/acc"
{cond_part}
"#
            )
        };
        let load = |s: String| {
            std::fs::write(repo.join(SPEC), s).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
        };
        let fig = load(spec(r#"condition = "train100""#, r#"condition = "train13""#)).unwrap().unwrap();
        let rows = &fig.families[0].panels[0].rows;
        let got: Vec<(&str, f64, &str)> =
            rows.iter().map(|r| (r.label.as_str(), r.measured, r.run_id.as_str())).collect();
        assert_eq!(got, vec![("full", 0.62, "20261201T000000Z-m"), ("part", 0.56, "20261202T000000Z-m")]);
        assert_eq!(rows[0].controls, vec![(Kind::Null, 0.2)]);
        // Without a condition the row reads the latest record, which has no `train100`: an error, not the older run.
        let e = load(spec("", r#"condition = "train13""#)).map(|_| ()).unwrap_err();
        assert!(
            format!("{e:#}").contains("/summary/train100/acc is not a number in record 20261202T000000Z-m"),
            "{e:#}"
        );
        // A condition no record has is an error too.
        let e = load(spec(r#"condition = "train50""#, "")).map(|_| ()).unwrap_err();
        assert!(format!("{e:#}").contains("no record in results/fam/m has `train50` in its summary"), "{e:#}");
    }

    /// The pages count a run once when a later record scores it again, and a re-score that lacks a quantity leaves the
    /// run's own record as the one that measured it.
    #[test]
    fn a_run_scored_again_counts_once() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(repo, "fam/m", "20261201T000000Z-a.json", r#"{"summary": {"x": {"acc": 0.4}}}"#);
        write(repo, "fam/m", "20261202T000000Z-b.json", r#"{"summary": {"x": {"acc": 0.5}, "y": {"acc": 0.7}}}"#);
        write(
            repo,
            "fam/m",
            "20261203T000000Z-c.json",
            r#"{"rescored_from": "20261202T000000Z-b", "summary": {"x": {"acc": 0.6}}}"#,
        );
        let row = |label: &str, c: &str| {
            format!(
                "[[panel.row]]\nlabel = \"{label}\"\nmetric = \"acc\"\ndirection = \"higher\"\n\
                 measured = \"/summary/{c}/acc\"\ncondition = \"{c}\"\n"
            )
        };
        let head = "[[panel]]\nexperiment = \"E1.1\"\ntask = \"word_classification\"\nrecord = \"fam/m\"\n\
                    held_out = \"segment\"\n";
        let spec = format!("{head}{}{}", row("x", "x"), row("y", "y"));
        std::fs::write(repo.join(SPEC), spec).unwrap();
        let fig = Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default()).unwrap().unwrap();
        let rows = &fig.families[0].panels[0].rows;
        assert_eq!((rows[0].measured, rows[1].measured), (0.6, 0.7));
        assert_eq!(rows[0].runs, ["20261201T000000Z-a", "20261203T000000Z-c"], "the re-score stands for run b");
        assert_eq!(rows[1].runs, ["20261202T000000Z-b"], "the re-score has no `y`");
    }

    #[test]
    fn a_value_the_record_does_not_have_is_an_error_not_a_guess() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(
            repo,
            "fam/m",
            "20261201T000000Z-a.json",
            r#"{"summary": {"acc": 0.4, "sd": 0.01, "null": [0.24, "x"]}}"#,
        );
        write(repo, "fam/ctl", "20261201T000000Z-ctl-a.json", r#"{"shuf": 0.3}"#);
        let load = |spec: &str| {
            std::fs::write(repo.join(SPEC), spec).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
                .map(|_| ())
                .unwrap_err()
                .to_string()
        };
        // A pointer that is not a number (here, one of the two the null's mean needs).
        let e = load(SPEC_OK);
        assert!(e.contains("E1.1"), "{e}");
        let ok_null = SPEC_OK.replace(r#"["/summary/null/0", "/summary/null/1"]"#, r#""/summary/null/0""#);
        for (bad, why) in [
            (ok_null.replace(r#"measured = "/summary/acc""#, r#"measured = "/summary/accuracy""#), "missing pointer"),
            (
                ok_null.replace(
                    r#"{ kind = "chance", value = 0.25, note = "4 classes" }"#,
                    r#"{ kind = "null", value = 0.25, note = "x" }"#,
                ),
                "value on a non-chance control",
            ),
            (ok_null.replace(r#", note = "4 classes""#, ""), "chance value without a note"),
            (ok_null.replace(r#"tag = "ctl-a""#, r#"tag = "ctl-z""#), "control record missing"),
            (ok_null.replace(r#"direction = "higher""#, r#"direction = "up""#), "unknown direction"),
        ] {
            std::fs::write(repo.join(SPEC), &bad).unwrap();
            assert!(Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default()).is_err(), "{why}");
        }
        std::fs::write(repo.join(SPEC), &ok_null).unwrap();
        assert!(Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default()).is_ok());
    }

    /// Every row says what it decodes (issue Synaptext#27): a row with no task, on its own or from its panel, is an error.
    #[test]
    fn a_row_without_a_task_is_an_error_and_a_row_may_override_its_panels() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(repo, "fam/m", "20261201T000000Z-m.json", r#"{"summary": {"tf": 0.24, "ar": 0.09}}"#);
        let spec = |panel_task: &str| {
            format!(
                r#"
[[panel]]
experiment = "E1.1"
{panel_task}
record = "fam/m"
held_out = "sentence"
[[panel.row]]
label = "teacher forcing"
metric = "bleu1"
direction = "higher"
measured = "/summary/tf"
[[panel.row]]
label = "generation"
task = "open_vocabulary_sentence_decoding"
metric = "bleu1"
direction = "higher"
measured = "/summary/ar"
"#
            )
        };
        let load = |s: String| {
            std::fs::write(repo.join(SPEC), s).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
        };
        let e = format!("{:#}", load(spec("")).map(|_| ()).unwrap_err());
        assert!(e.contains(r#"row "teacher forcing": no `task`"#), "{e}");
        let fig = load(spec(r#"task = "controlled_sentence_decoding""#)).unwrap().unwrap();
        let p = &fig.families[0].panels[0];
        let tasks: Vec<&str> = p.rows.iter().map(Row::task_text).collect();
        assert_eq!(tasks, ["controlled sentence decoding", "open-vocabulary sentence decoding"]);
        assert_eq!(p.tasks(), "controlled sentence decoding, open-vocabulary sentence decoding");
        let e = format!("{:#}", load(spec(r#"task = "sentence decoding""#)).map(|_| ()).unwrap_err());
        assert!(e.contains("unknown variant"), "{e}");
    }

    /// Issue Synaptext#27's grouping: a panel names its signal, paradigm and primary control, a row may override the paradigm
    /// and the primary, the primary's value is the control of its kind (or none, shown as N/A), and a type read
    /// from a kind it cannot be made from is an error.
    #[test]
    fn a_row_has_a_group_and_a_primary_control_of_a_kind_its_type_can_be_made_from() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(repo, "fam/m", "20261201T000000Z-m.json", r#"{"summary": {"tf": 0.24, "ar": 0.09, "sh": 0.20}}"#);
        let spec_with = |primary: &str, caveat: &str| {
            format!(
                r#"
[[panel]]
experiment = "E1.1"
task = "controlled_sentence_decoding"
modality = "eeg"
paradigm = "reading"
primary = {primary}
method_url = "https://arxiv.org/abs/2112.02690"
test_time = "the reference prefix (teacher forcing)"
caveat = "{caveat}"
record = "fam/m"
held_out = "sentence"
[[panel.row]]
label = "teacher forcing"
metric = "bleu1"
direction = "higher"
measured = "/summary/tf"
controls = [{{ kind = "shuffled", at = "/summary/sh" }}]
[[panel.row]]
label = "generation"
task = "open_vocabulary_sentence_decoding"
paradigm = "listening"
primary = {{ type = "noise_input", kind = "noise" }}
test_time = "none (no reference prefix)"
caveat = "The row's own."
missing = "timing_only"
metric = "bleu1"
direction = "higher"
measured = "/summary/ar"
controls = [{{ kind = "shuffled", at = "/summary/sh" }}]
"#
            )
        };
        let spec = |primary: &str| spec_with(primary, "No control tests the timing.");
        let load = |s: String| {
            std::fs::write(repo.join(SPEC), s).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
        };
        let fig = load(spec(r#"{ type = "input_shuffle", kind = "shuffled" }"#)).unwrap().unwrap();
        let p = &fig.families[0].panels[0];
        let (tf, ar) = (&p.rows[0], &p.rows[1]);
        assert_eq!(tf.group(), (Some(Modality::Eeg), Some(Paradigm::Reading), Task::ControlledSentenceDecoding));
        assert_eq!(ar.group(), (Some(Modality::Eeg), Some(Paradigm::Listening), Task::OpenVocabularySentenceDecoding));
        assert_eq!(tf.primary, Some((ControlType::InputShuffle, Kind::Shuffled)));
        assert_eq!(tf.primary_value(), Some(0.20));
        assert_eq!(signed(tf.measured - 0.20), "+0.040");
        assert_eq!(controls_text_except(tf, Some(Kind::Shuffled)), "");
        assert_eq!(tf.method_url.as_deref(), Some("https://arxiv.org/abs/2112.02690"));
        assert_eq!(tf.test_time.as_deref(), Some("the reference prefix (teacher forcing)"));
        // The row's own primary: no noise run, so no value; its shuffled control stays among the others.
        assert_eq!((ar.primary, ar.primary_value()), (Some((ControlType::NoiseInput, Kind::Noise)), None));
        assert_eq!(controls_text_except(ar, Some(Kind::Noise)), controls_text(ar));
        assert_eq!(ar.test_time.as_deref(), Some("none (no reference prefix)"));
        // A control the row lacks is kept; one it has cannot be missing.
        assert_eq!((tf.missing, ar.missing), (None, Some(Kind::TimingOnly)));
        assert_eq!(controls_text(tf), "shuffled 0.200");
        assert_eq!(controls_text(ar), "shuffled 0.200 · timing-only not yet run");
        assert_eq!(controls_text_except(ar, Some(Kind::TimingOnly)), "shuffled 0.200");
        let drawn = detail_svg(&fig, Theme::Light);
        assert!(drawn.contains("timing-only\u{a0}not\u{a0}yet\u{a0}run"), "{drawn}");
        // With a control that gave no output, both are drawn, the missing one first and each once.
        let mut both = ar.clone();
        both.no_output = vec![NoOutput { kind: Kind::Noise, silent: 1, of: 1 }];
        assert_eq!(controls_text(&both), "shuffled 0.200 · timing-only not yet run · noise: no output (0 samples)");
        let mut s = String::new();
        super::row(&mut s, &both, 0.0);
        let drawn = s.split_once("</title>").unwrap().1;
        assert_eq!((drawn.matches("timing-only").count(), drawn.matches("no output").count()), (1, 1), "{drawn}");
        // The panel's caveat, unless the row has its own; one that is not a full sentence is an error.
        assert_eq!(tf.caveat.as_deref(), Some("No control tests the timing."));
        assert_eq!(ar.caveat.as_deref(), Some("The row's own."));
        for bad in ["", "no full stop"] {
            let e = load(spec_with(r#"{ type = "input_shuffle", kind = "shuffled" }"#, bad)).unwrap_err();
            assert!(format!("{e:#}").contains("a `caveat` is one line of full sentences"), "{bad:?}: {e:#}");
        }
        let has = spec(r#"{ type = "input_shuffle", kind = "shuffled" }"#).replace("\"timing_only\"", "\"shuffled\"");
        let e = format!("{:#}", load(has).map(|_| ()).unwrap_err());
        assert!(e.contains("`missing` names its shuffled control, which the row has"), "{e}");
        // A lower-is-better difference keeps its sign: below the control is negative.
        assert_eq!(signed(0.656 - 0.738), "\u{2212}0.082");
        for (bad, why) in [
            (
                r#"{ type = "input_shuffle", kind = "null" }"#,
                r#"primary control "input shuffle" reads shuffled, not null"#,
            ),
            (
                r#"{ type = "label_shuffle", kind = "noise" }"#,
                r#"primary control "label shuffle" reads null, not noise"#,
            ),
            (r#"{ type = "synthetic_input", kind = "null" }"#, "reads no control of ours, not null"),
            (r#"{ type = "input_shuffle" }"#, "missing field `kind`"),
        ] {
            let e = format!("{:#}", load(spec(bad)).map(|_| ()).unwrap_err());
            assert!(e.contains(why), "{why}: {e}");
        }
    }

    /// E2.5's second denominator (issue Synaptext#27): a row may read a re-score of its record's saved outputs from a file
    /// under docs/audits/, which must name the run the row reads; its controls come from the same file.
    #[test]
    fn a_rescored_row_reads_its_values_from_the_rescore_of_the_same_run() {
        let f = fixture("", &[]);
        let repo = &f.paths.repo;
        write(
            repo,
            "fam/m",
            "20261201T000000Z-m.json",
            r#"{"run_id": "20261201T000000Z-m", "summary": {"tf": 0.2424, "shuf": 0.2413}}"#,
        );
        write(repo, "fam/m", "20261202T000000Z-m-smoke.json", r#"{"summary": {"tf": 0.9}}"#);
        let audits = repo.join("docs/audits/rs");
        std::fs::create_dir_all(&audits).unwrap();
        let rescore = |run: &str| {
            std::fs::write(
                audits.join("rs.json"),
                format!(r#"{{"e25_run_id": "{run}", "cells": {{"eeg": {{"bleu1": {{"mean": 0.248, "seed_sd": 0.012}}}}, "shuf": {{"bleu1": {{"mean": 0.2466}}}}}}}}"#),
            )
            .unwrap();
        };
        let spec = |file: &str, control_record: &str| {
            format!(
                r#"
[[panel]]
experiment = "E1.1"
task = "controlled_sentence_decoding"
record = "fam/m"
held_out = "sentence"
[[panel.row]]
label = "all rows"
metric = "bleu1"
direction = "higher"
measured = "/summary/tf"
controls = [{{ kind = "shuffled", at = "/summary/shuf" }}]
[[panel.row]]
label = "844 rows, re-scored"
metric = "bleu1"
direction = "higher"
held_out = "sentence, 844 of 1,068 rows"
rescore = {{ file = "{file}", run = "/e25_run_id" }}
measured = "/cells/eeg/bleu1/mean"
spread = "/cells/eeg/bleu1/seed_sd"
controls = [{{ kind = "shuffled", at = "/cells/shuf/bleu1/mean"{control_record} }}]
"#
            )
        };
        let load = |s: String| {
            std::fs::write(repo.join(SPEC), s).unwrap();
            Figure::load(repo, &phases(), &[], &BTreeMap::new(), &Report::default())
        };
        let ok = "docs/audits/rs/rs.json";
        rescore("20261201T000000Z-m");
        let fig = load(spec(ok, "")).unwrap().unwrap();
        let rows = &fig.families[0].panels[0].rows;
        assert_eq!((rows[0].measured, rows[0].source.as_ref()), (0.2424, None));
        let r = &rows[1];
        assert_eq!((r.measured, r.spread, r.controls.clone()), (0.248, Some(0.012), vec![(Kind::Shuffled, 0.2466)]));
        let by = Rescored { file: ok.into(), run: "20261201T000000Z-m".into() };
        assert_eq!((r.run_id.as_str(), r.source.as_ref()), ("20261201T000000Z-m", Some(&by)));
        assert_eq!(r.runs, ["20261201T000000Z-m"]);
        assert_eq!(r.held_out, "sentence, 844 of 1,068 rows");
        // A re-score of another run is refused, and so are files outside docs/audits/ and controls from a record.
        rescore("20261130T000000Z-old");
        let e = format!("{:#}", load(spec(ok, "")).map(|_| ()).unwrap_err());
        assert!(e.contains(r#"re-scored run "20261130T000000Z-old", but the row reads run 20261201T000000Z-m"#), "{e}");
        rescore("20261201T000000Z-m");
        for bad in ["results/fam/m/20261201T000000Z-m.json", "docs/audits/../../x.json", "docs/audits/rs/rs.md"] {
            let e = format!("{:#}", load(spec(bad, "")).map(|_| ()).unwrap_err());
            assert!(e.contains("must be a .json file under docs/audits/"), "{bad}: {e}");
        }
        let e = format!("{:#}", load(spec(ok, r#", record = "fam/m""#)).map(|_| ()).unwrap_err());
        assert!(e.contains("a re-scored row's controls come from its re-score file"), "{e}");
        // A newer record that scores the same run again (`rescored_from`) keeps the row; one of another run does not.
        let again = |from: &str| {
            let r = format!(r#"{{"rescored_from": "{from}", "summary": {{"tf": 0.2424, "shuf": 0.2413}}}}"#);
            write(repo, "fam/m", "20261203T000000Z-m2.json", &r);
        };
        again("20261201T000000Z-m");
        let fig = load(spec(ok, "")).unwrap().unwrap();
        let r = &fig.families[0].panels[0].rows[1];
        assert_eq!((r.measured, r.run_id.as_str()), (0.248, "20261203T000000Z-m2"));
        // The file scored the first run's outputs, not the newer record.
        assert_eq!(r.source.as_ref(), Some(&by));
        assert_eq!(r.record_text(), "re-score of 20261201T000000Z-m");
        let mut table = String::new();
        super::super::dashboard::controls_table(&mut table, &fig.families[0].panels[0].rows);
        assert!(table.contains("Re-scored from run 20261201T000000Z-m's saved outputs"), "{table}");
        let page = readme::block(Some(&fig), &readme::Page::default(), None);
        assert!(page.contains("[20261201T000000Z-m](results/fam/m/20261201T000000Z-m.json)"), "{page}");
        assert_eq!(fig.families[0].panels[0].runs(), 1);
        again("20261202T000000Z-other");
        let e = format!("{:#}", load(spec(ok, "")).map(|_| ()).unwrap_err());
        assert!(
            e.contains(r#"re-scored run "20261201T000000Z-m", but the row reads run 20261202T000000Z-other"#),
            "{e}"
        );
        // A re-score of an older run, written later, does not replace the newer run.
        again("20261130T000000Z-old");
        assert_eq!(load(spec(ok, "")).unwrap().unwrap().families[0].panels[0].rows[0].run_id, "20261201T000000Z-m");
    }

    /// The checkout's figure as issue Synaptext#27 asks: every row has a task, teacher-forced rows are controlled decoding and
    /// generation rows open-vocabulary, GLIM's 24-way row is a sentence match after text generation, and E2.5 shows
    /// both denominators under the revised split's name, never "disjoint across tasks".
    #[test]
    fn the_checkout_figure_names_each_rows_task_and_e25s_two_denominators() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(text) = std::fs::read_to_string(repo.join(SPEC)) else { return };
        let spec: SpecFile = toml::from_str(&text).unwrap();
        let task = |p: &PanelSpec, r: &RowSpec| r.task.or(p.task);
        for p in &spec.panel {
            for r in &p.row {
                let t = task(p, r).unwrap_or_else(|| panic!("{} {:?} has no task", p.experiment, r.label));
                let tf = r.label.contains("teacher forcing");
                assert_eq!(tf, t == Task::ControlledSentenceDecoding, "{} {:?}: {t:?}", p.experiment, r.label);
                if r.label.starts_with("generation") || r.label.starts_with("BLEU-1 (MTV)") {
                    assert_eq!(t, Task::OpenVocabularySentenceDecoding, "{} {:?}", p.experiment, r.label);
                }
                if r.metric == "nway24" {
                    assert_eq!(t, Task::SentenceRetrieval, "{}", p.experiment);
                    assert_eq!(r.label, "24-way sentence match after text generation");
                }
            }
        }
        let e25 = spec.panel.iter().find(|p| p.experiment == "E2.5").unwrap();
        assert!(!e25.held_out.contains("disjoint across tasks"), "{}", e25.held_out);
        assert!(e25.held_out.contains("27 of the 1,068 test rows") && e25.held_out.contains("197"), "{}", e25.held_out);
        let labels: Vec<&str> = e25.row.iter().map(|r| r.label.as_str()).collect();
        assert_eq!(
            labels,
            [
                "Wang & Ji BART · teacher forcing · word BLEU-1 · all 1,068 test rows",
                "Wang & Ji BART · teacher forcing · word BLEU-1 · 844 test rows, re-scored"
            ]
        );
        let rs = e25.row[1].rescore.as_ref().unwrap();
        assert_eq!(rs.file, "docs/audits/e25-rescore/e25-rescore.json");
        // E2.4's BLEU-1 is NLTK corpus BLEU on subwords, as E2.2's and E2.3's, and says so.
        let e24 = spec.panel.iter().find(|p| p.experiment == "E2.4").unwrap();
        assert!(e24.row.iter().all(|r| r.label.ends_with("BLEU-1, NLTK on subwords")));
    }

    /// Issue Synaptext#27's names: E2.2 and E2.3 run Wang & Ji's model, E2.4 Jo et al.'s BART and T5 (whose code repository is
    /// called NeuSpeech, which is also the name of Yang et al.'s unrelated MEG decoder), E2.5 Wang & Ji's BART on
    /// Synaptext's revised ZuCo split. The ids stay.
    #[test]
    fn the_checkout_names_the_reading_eeg_experiments_after_their_methods() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(text) = std::fs::read_to_string(repo.join("pipeline/experiments.toml")) else { return };
        let doc: toml::Value = toml::from_str(&text).unwrap();
        let name = |id: &str| -> String {
            let exps = doc["experiment"].as_array().unwrap();
            let e = exps.iter().find(|e| e["id"].as_str() == Some(id)).unwrap_or_else(|| panic!("{id}"));
            e["name"].as_str().unwrap().to_string()
        };
        assert!(name("E2.2").starts_with("Wang & Ji EEG-To-Text"));
        assert!(name("E2.3").starts_with("Wang & Ji EEG-To-Text"));
        assert_eq!(name("E2.4"), "Jo et al. · BART and T5 (ZuCo 1.0)");
        assert_eq!(name("E2.5"), "Wang & Ji BART · revised ZuCo split");
        for id in ["E2.2", "E2.3", "E2.4", "E2.5"] {
            let n = name(id);
            assert!(!n.contains("NeuSpeech") && !n.to_lowercase().contains("unseen"), "{id}: {n}");
        }
    }

    /// Each way of making a shuffled input is said once, with the experiments it holds for; a figure whose shuffled
    /// inputs are all another test example's needs no sentence.
    #[test]
    fn a_shuffled_input_in_another_order_names_its_experiments() {
        let mut f = figure();
        let mut r = row("top-1", Direction::Higher, 0.5, None, &[(Kind::Shuffled, 0.2)]);
        let panel = |id: &str, rows: Vec<Row>| Panel {
            experiment: id.into(),
            name: format!("{id} name"),
            phase: Some(4),
            datasets: vec![],
            participants: None,
            seeds: None,
            rows,
            headline: 0,
        };
        f.families[0].panels = vec![panel("E4.4", vec![r.clone()])];
        assert_eq!(shuffled_text(&f), None);
        r.notes = vec![(Kind::Chance, "2 classes".into()), (Kind::Shuffled, "the samples permuted in time".into())];
        let mut other = r.clone();
        other.notes = vec![(Kind::Shuffled, "the frames permuted".into())];
        f.families[0].panels = vec![
            panel("E4.1", vec![r.clone(), r.clone()]),
            panel("E4.2", vec![r.clone()]),
            panel("E4.6", vec![r]),
            panel("E10.1", vec![other]),
        ];
        assert_eq!(
            shuffled_text(&f).unwrap(),
            "A *shuffled* input is another test example's, except where it is the same recording in another order: \
             the samples permuted in time (E4.1 name, E4.2 name and E4.6 name); the frames permuted (E10.1 name)."
        );
    }

    /// What the checkout's pages must be able to say about its controls: how each null is built, for every experiment
    /// whose rows show one (`null` in pipeline/dashboard.toml); how a shuffled input is made, for every row but the
    /// reading ones, whose shuffled input is another test example's; and E4.1's and E4.2's circular-shift null.
    #[test]
    fn the_checkout_says_how_its_nulls_and_shuffled_inputs_are_made() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(text) = std::fs::read_to_string(repo.join(SPEC)) else { return };
        let spec: SpecFile = toml::from_str(&text).unwrap();
        let page = readme::Page::load(&repo).unwrap();
        for p in &spec.panel {
            let of = |k: Kind| p.row.iter().flat_map(|r| &r.controls).filter(move |c| c.kind == k);
            if of(Kind::Null).next().is_some() {
                let null = page.experiments.get(&p.experiment).and_then(|e| e.null.as_deref());
                assert!(null.is_some(), "{}: no `null` in pipeline/dashboard.toml", p.experiment);
            }
            if p.paradigm != Some(Paradigm::Reading) {
                assert!(
                    of(Kind::Shuffled).all(|c| c.note.is_some()),
                    "{}: a shuffled input without a note",
                    p.experiment
                );
            }
            if ["E4.1", "E4.2"].contains(&p.experiment.as_str()) {
                let notes: Vec<_> = of(Kind::Null).map(|c| c.note.as_deref()).collect();
                assert_eq!(notes, [Some("circular-shift null")], "{}", p.experiment);
            }
        }
    }

    /// Issue Synaptext#27's columns: every row of the checkout's figure has a signal, a paradigm, a primary control and a
    /// method link, and every row that gives its test-time information gives it in words.
    #[test]
    fn every_checkout_row_has_a_signal_paradigm_primary_control_and_method_link() {
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Ok(text) = std::fs::read_to_string(repo.join(SPEC)) else { return };
        let spec: SpecFile = toml::from_str(&text).unwrap();
        for p in &spec.panel {
            assert!(p.modality.is_some(), "{}: no modality", p.experiment);
            let url = p.method_url.as_deref().unwrap_or_else(|| panic!("{}: no method_url", p.experiment));
            assert!(url.starts_with("https://") || repo.join(url).exists(), "{}: {url}", p.experiment);
            for r in &p.row {
                let what = format!("{} {:?}", p.experiment, r.label);
                assert!(r.paradigm.or(p.paradigm).is_some(), "{what}: no paradigm");
                assert!(r.primary.as_ref().or(p.primary.as_ref()).is_some(), "{what}: no primary control");
                let tt = r.test_time.as_deref().or(p.test_time.as_deref());
                assert!(tt.is_some_and(|t| !t.trim().is_empty()), "{what}: no test-time information");
            }
        }
    }
}
