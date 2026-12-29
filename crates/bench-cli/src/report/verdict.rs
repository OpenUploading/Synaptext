//! Joins targets with the record that carries their comparison row and their criterion (the owning experiment's
//! `criterion`, with the target's own `tolerance_points` in targets.csv replacing an `abs_gap` tolerance), and assigns
//! each comparison its state. Every record of the method that has a row for the target is kept as one of its runs.

use super::markdown::num;
use super::records::{self, ComparisonRow, Record};
use super::targets::Target;
use crate::config::{CriterionKind, Experiment};
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Absorbs floating-point noise when |gap| is compared with the tolerance (gaps are written to 2 decimals).
const EPS: f64 = 1e-9;

/// The state of one comparison. Three are public (within tolerance, outside tolerance, not yet run); the other
/// three say a comparison cannot be judged yet, are shown by the CLI only, and make `synaptext dashboard --check` fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TargetState {
    /// |gap| <= tolerance.
    WithinTolerance,
    /// |gap| > tolerance.
    OutsideTolerance,
    /// The run compared against a published value that targets.csv no longer has, and its row has no
    /// `measured` to recompute the gap from.
    Stale,
    /// A record exists, but it has no comparison row (or no gap) for this comparison.
    NoComparisonRow,
    /// No record yet.
    NotRun,
    /// No experiment gives this comparison a tolerance.
    NoTolerance,
}

impl TargetState {
    pub const ALL: [TargetState; 6] = [
        TargetState::WithinTolerance,
        TargetState::OutsideTolerance,
        TargetState::Stale,
        TargetState::NoComparisonRow,
        TargetState::NotRun,
        TargetState::NoTolerance,
    ];

    /// The stable identifier written to results/index.* and every `--json` document.
    pub fn id(self) -> &'static str {
        match self {
            TargetState::WithinTolerance => "within_tolerance",
            TargetState::OutsideTolerance => "outside_tolerance",
            TargetState::Stale => "stale",
            TargetState::NoComparisonRow => "no_comparison_row",
            TargetState::NotRun => "not_run",
            TargetState::NoTolerance => "no_tolerance",
        }
    }

    /// The state an identifier names; None for anything else (for tools that read results/index.*; the bench itself
    /// never reads state ids back).
    #[allow(dead_code)]
    pub fn from_id(id: &str) -> Option<TargetState> {
        TargetState::ALL.into_iter().find(|s| s.id() == id)
    }

    /// The words shown to a reader.
    pub fn label(self) -> &'static str {
        match self {
            TargetState::WithinTolerance => "within tolerance",
            TargetState::OutsideTolerance => "outside tolerance",
            TargetState::Stale => "stale",
            TargetState::NoComparisonRow => "no comparison row",
            TargetState::NotRun => "not yet run",
            TargetState::NoTolerance => "no tolerance",
        }
    }

    /// A state a public page may show: within tolerance, outside tolerance or not yet run.
    pub fn is_public(self) -> bool {
        matches!(self, TargetState::WithinTolerance | TargetState::OutsideTolerance | TargetState::NotRun)
    }

    /// The comparison has a measured value: within or outside tolerance, or measured with no tolerance to judge it by.
    /// Stale and no-comparison-row comparisons have none.
    pub fn is_measured(self) -> bool {
        matches!(self, TargetState::WithinTolerance | TargetState::OutsideTolerance | TargetState::NoTolerance)
    }
}

/// The unit of a gap and its tolerance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// Percentage points: 100 x (measured - published); tolerance `tolerance_points`.
    Points,
    /// Absolute counts (count targets such as `n_sig`): measured - published; tolerance `tolerance_count`.
    Count,
}

/// The rule one comparison is checked with, with its parameter resolved for that comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Criterion {
    /// |gap| <= tolerance, in the comparison's unit (points or counts). The default.
    AbsGap { tolerance: f64 },
    /// The measured value has the published value's sign, and |gap| <= fraction x |published|; `tolerance` is that
    /// bound in points.
    Relative { fraction: f64, tolerance: f64 },
    /// low <= measured <= high, in the unit of the published value. Only for a paper that reports a range.
    Range { low: f64, high: f64 },
}

impl Criterion {
    pub fn kind(&self) -> CriterionKind {
        match self {
            Criterion::AbsGap { .. } => CriterionKind::AbsGap,
            Criterion::Relative { .. } => CriterionKind::Relative,
            Criterion::Range { .. } => CriterionKind::Range,
        }
    }

    /// The bound on |gap| in the comparison's unit; None for a range, which bounds the measured value instead.
    pub fn tolerance(&self) -> Option<f64> {
        match *self {
            Criterion::AbsGap { tolerance } | Criterion::Relative { tolerance, .. } => Some(tolerance),
            Criterion::Range { .. } => None,
        }
    }

    /// Whether the criterion holds for a comparison of `measured` against `published` with gap `gap`.
    pub fn holds(&self, gap: f64, measured: f64, published: f64) -> bool {
        match *self {
            Criterion::AbsGap { tolerance } => gap.abs() <= tolerance + EPS,
            Criterion::Relative { tolerance, .. } => measured * published > 0.0 && gap.abs() <= tolerance + EPS,
            Criterion::Range { low, high } => measured >= low - EPS && measured <= high + EPS,
        }
    }

    /// The criterion in words, as a table cell shows it: "2 pts" or "0 counts" (the tolerance, as before criteria
    /// had kinds), "same sign, within half of 33.81" or "same sign, within 0.25 × 33.81" (|gap| bounded by that share
    /// of the published value, in points), "range 0.62–0.92". No `|`, so the text fits a table cell as it is.
    pub fn cell(&self, unit: Unit, published: f64) -> String {
        match *self {
            Criterion::AbsGap { tolerance } => super::markdown::with_unit(Some(tolerance), unit, false),
            Criterion::Relative { fraction, .. } => {
                let p = num(Some(100.0 * published.abs()));
                if (fraction - 0.5).abs() < EPS {
                    format!("same sign, within half of {p}")
                } else {
                    format!("same sign, within {} × {p}", num(Some(fraction)))
                }
            }
            Criterion::Range { low, high } => format!("range {}–{}", num(Some(low)), num(Some(high))),
        }
    }

    /// The criterion in words for results/index.*: "±2 pts", "exact count", "same sign, within half of 33.81",
    /// "range 0.62–0.92".
    pub fn text(&self, unit: Unit, published: f64) -> String {
        match (*self, unit) {
            (Criterion::AbsGap { tolerance: 0.0 }, Unit::Count) => "exact count".into(),
            (Criterion::AbsGap { .. }, _) => format!("±{}", self.cell(unit, published)),
            _ => self.cell(unit, published),
        }
    }
}

/// The state for the furthest stage a comparison reached: a record, then a comparison row with a gap, then a
/// criterion, then the comparison itself. `measured` falls back to published + gap when the row has no `measured`.
pub fn judge(
    has_record: bool,
    gap: Option<f64>,
    criterion: Option<&Criterion>,
    t: &Target,
    unit: Unit,
    measured: Option<f64>,
) -> TargetState {
    match (has_record, gap, criterion) {
        (false, _, _) => TargetState::NotRun,
        (true, None, _) => TargetState::NoComparisonRow,
        (true, Some(_), None) => TargetState::NoTolerance,
        (true, Some(g), Some(c)) => {
            let m = measured.unwrap_or(match unit {
                Unit::Points => t.value + g / 100.0,
                Unit::Count => t.value + g,
            });
            if c.holds(g, m, t.value) {
                TargetState::WithinTolerance
            } else {
                TargetState::OutsideTolerance
            }
        }
    }
}

/// The experiment that writes `results/<family>/<method>/`: its family matches and its `methods` list the
/// method. If several do (`synaptext check` flags that), the first one with a criterion wins.
pub fn owning_experiment<'a>(experiments: &'a [Experiment], family: &str, method: &str) -> Option<&'a Experiment> {
    let matching: Vec<&Experiment> =
        experiments.iter().filter(|e| e.family == family && e.methods.iter().any(|m| m == method)).collect();
    matching.iter().find(|e| e.has_criterion()).or(matching.first()).copied()
}

/// Where a comparison's criterion and tolerance are set: the target's own row in pipeline/published/targets.csv (its
/// `tolerance_points`), or its experiment in pipeline/experiments.toml.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Setting {
    Target(String),
    Experiment(String),
}

/// The criterion a target is checked with, and where it is set. Counts: abs_gap with the experiment's
/// `tolerance_count` (`synaptext check` rejects a `tolerance_points` on a count target, and any other criterion on one).
/// Points: the experiment's criterion; for abs_gap the target's own `tolerance_points` (targets.csv) replaces the
/// experiment's, and an experiment without a tolerance still gives none; for relative the bound is
/// `relative_fraction` x |published| in points; for range the target's interval in the experiment's `ranges`.
pub fn effective_criterion(t: &Target, unit: Unit, exp: Option<&Experiment>) -> Option<(Criterion, Setting)> {
    let e = exp?;
    let at_exp = Setting::Experiment(e.id.clone());
    if unit == Unit::Count {
        return Some((Criterion::AbsGap { tolerance: f64::from(e.tolerance_count) }, at_exp));
    }
    match e.criterion {
        CriterionKind::AbsGap => e.tolerance_points.map(|own| match t.tolerance_points {
            Some(tolerance) => (Criterion::AbsGap { tolerance }, Setting::Target(t.target_id.clone())),
            None => (Criterion::AbsGap { tolerance: own }, at_exp),
        }),
        CriterionKind::Relative => e
            .relative_fraction
            .map(|fraction| (Criterion::Relative { fraction, tolerance: fraction * 100.0 * t.value.abs() }, at_exp)),
        CriterionKind::Range => e.ranges.get(&t.target_id).map(|&[low, high]| (Criterion::Range { low, high }, at_exp)),
        CriterionKind::MeasuredOnly => None,
    }
}

/// One run of a comparison: a record of the method with a row for the target.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    pub run_id: String,
    /// The record's `bench_commit`.
    pub commit: Option<String>,
    /// When the run started, from the `YYYYMMDDTHHMMSSZ` prefix of its run id (for a re-score, of the run it scores),
    /// else the record's `written_utc`; ISO 8601 UTC.
    pub date: Option<String>,
    pub measured: Option<f64>,
    /// The gap against the current published value (None when it cannot be computed: see `TargetState::Stale`).
    pub gap: Option<f64>,
}

/// "2026-12-04T13:29:41Z" from a run id that starts with "20261204T132941Z".
pub fn run_id_date(run_id: &str) -> Option<String> {
    let p = run_id.get(..16)?;
    let b = p.as_bytes();
    let digits = |r: std::ops::Range<usize>| b[r].iter().all(u8::is_ascii_digit);
    if !(digits(0..8) && b[8] == b'T' && digits(9..15) && b[15] == b'Z') {
        return None;
    }
    Some(format!("{}-{}-{}T{}:{}:{}Z", &p[0..4], &p[4..6], &p[6..8], &p[9..11], &p[11..13], &p[13..15]))
}

/// One line of the report.
#[derive(Debug, Clone)]
pub struct Row {
    pub target: Target,
    pub experiment: Option<String>,
    /// The owning experiment's display name (`name` in pipeline/experiments.toml).
    pub experiment_name: Option<String>,
    /// Unit of `gap` and `tolerance`.
    pub unit: Unit,
    /// The bound on |gap| of `criterion` (None for a range, or without a criterion).
    pub tolerance: Option<f64>,
    pub criterion: Option<Criterion>,
    /// Where `criterion` is set (None without one).
    pub setting: Option<Setting>,
    /// The owning experiment's `setup_differences`.
    pub setup_differences: Vec<String>,
    /// Every record of the method with a row for this target, newest first, subset runs left out; the first is
    /// `run_id` when the comparison has a row.
    pub runs: Vec<Run>,
    pub run_id: Option<String>,
    pub measured: Option<f64>,
    pub gap: Option<f64>,
    pub seed_sd: Option<f64>,
    pub state: TargetState,
}

#[derive(Debug, Default)]
pub struct Report {
    pub rows: Vec<Row>,
    /// Things a reader should know that do not fit in a cell (stale targets, recomputed gaps, ...).
    pub notes: Vec<String>,
}

impl Row {
    /// The criterion as a table cell shows it ("—" without one).
    pub fn criterion_cell(&self) -> String {
        self.criterion.map_or_else(|| super::markdown::NONE.to_string(), |c| c.cell(self.unit, self.target.value))
    }
}

impl Report {
    pub fn count(&self, s: TargetState) -> usize {
        self.rows.iter().filter(|r| r.state == s).count()
    }
    fn note(&mut self, s: String) {
        if !self.notes.contains(&s) {
            self.notes.push(s);
        }
    }
}

/// measured - published in the target's unit.
fn gap_from(target: &Target, unit: Unit, measured: f64) -> f64 {
    match unit {
        Unit::Points => 100.0 * (measured - target.value),
        Unit::Count => measured - target.value,
    }
}

/// The gap of a comparison row against the current target, or None for a stale row (see `TargetState::Stale`).
/// Points use the run's own `gap_points` (from the unrounded measurement) unless it is missing or was computed
/// against a published value targets.csv no longer has; counts are recomputed from `measured` (else `gap`).
fn gap_of(rep: &mut Report, t: &Target, unit: Unit, r: &Record, c: &ComparisonRow) -> Result<Option<f64>, ()> {
    let stale = c.published.is_some_and(|p| (p - t.value).abs() > EPS);
    let from_measured = c.measured.map(|m| gap_from(t, unit, m));
    if stale {
        let then = format!(
            "`{}`: run {} compared against {}, but targets.csv now says {}",
            t.target_id,
            r.run_id(),
            c.published.unwrap_or_default(),
            t.value_text
        );
        return match from_measured {
            Some(g) => {
                rep.note(format!("{then}; the gap is recomputed from `measured` against the current target"));
                Ok(Some(g))
            }
            None => {
                rep.note(format!("{then}, and the row has no `measured`: stale until a re-run refreshes it"));
                Err(())
            }
        };
    }
    let written = match unit {
        Unit::Points => c.gap_points,
        Unit::Count => None,
    };
    let fallback = match unit {
        Unit::Points => None,
        Unit::Count => c.gap,
    };
    Ok(match (written, from_measured, fallback) {
        (Some(g), _, _) => Some(g),
        (None, Some(g), _) => {
            if unit == Unit::Points {
                rep.note(format!("`{}`: gap recomputed from `measured` (the row has no gap_points)", t.target_id));
            }
            Some(g)
        }
        (None, None, Some(g)) => Some(g),
        (None, None, None) => {
            rep.note(format!(
                "`{}`: the comparison row in {} has neither a gap nor measured",
                t.target_id,
                r.path.display()
            ));
            None
        }
    })
}

/// The mean over every training seed of a row whose `measured` is one seed (E1.6: the audit trained one seed, so the
/// comparison row holds seed 0's value): the record's `summary/<condition>/<metric>_all_seeds_mean`, or
/// `<metric>_all_seeds` for a difference, to four decimals as comparison rows hold them. The pages show it beside the seeds' SD, never one seed's value as if it were
/// the mean.
fn all_seeds_mean(r: &Record, t: &Target) -> Option<f64> {
    let cond = r.summary.as_ref()?.get(&t.condition)?;
    ["_all_seeds_mean", "_all_seeds"]
        .iter()
        .find_map(|s| cond.get(format!("{}{s}", t.metric_key))?.as_f64())
        .filter(|x| x.is_finite())
        .map(|x| (x * 1e4).round() / 1e4)
}

/// The gap of an older run's row against the current target, without notes: as `gap_of`, None where it gives
/// none or the row is stale.
fn run_gap(t: &Target, unit: Unit, c: &ComparisonRow) -> Option<f64> {
    let stale = c.published.is_some_and(|p| (p - t.value).abs() > EPS);
    let from_measured = c.measured.map(|m| gap_from(t, unit, m));
    if stale {
        return from_measured;
    }
    match unit {
        Unit::Points => c.gap_points.or(from_measured),
        Unit::Count => from_measured.or(c.gap),
    }
}

/// The spread across seeds of a comparison row that has no `seed_sd_points` (E4.3's records): the record's
/// `summary/<condition>/<metric>_seed_sd`, in points (counts as they are). Read only when `summary/<condition>/<metric>`
/// is the row's measured value, so the SD is on the same scale.
fn summary_seed_sd(r: &Record, t: &Target, unit: Unit, measured: f64) -> Option<f64> {
    let cond = r.summary.as_ref()?.get(&t.condition)?;
    let value = cond.get(&t.metric_key)?.as_f64()?;
    let sd = cond.get(format!("{}_seed_sd", t.metric_key))?.as_f64().filter(|x| x.is_finite() && *x >= 0.0)?;
    match unit {
        Unit::Points => ((value - measured).abs() <= 5e-4).then_some(sd * 100.0),
        Unit::Count => ((value - measured).abs() <= 0.5).then_some(sd),
    }
}

/// The spread across seeds of a comparison row from the record's per-seed values, for an experiment whose records
/// predate `seed_sd_points` (`seed_values` in experiments.toml): the sample SD over every seed of
/// `per_seed/<seed><pointer>`, in points (counts as they are). None unless every seed has a value, there are at least
/// two, and their mean is the row's measured value, so the SD is of the same quantity.
fn per_seed_sd(r: &Record, pointer: &str, unit: Unit, measured: f64) -> Option<f64> {
    let vals: Vec<f64> = r
        .per_seed
        .as_ref()?
        .as_object()?
        .values()
        .map(|s| s.pointer(pointer).and_then(serde_json::Value::as_f64).filter(|x| x.is_finite()))
        .collect::<Option<_>>()?;
    if vals.len() < 2 {
        return None;
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    match unit {
        Unit::Points => ((mean - measured).abs() <= 5e-4).then_some(sd * 100.0),
        Unit::Count => ((mean - measured).abs() <= 0.5).then_some(sd),
    }
}

fn run_of(t: &Target, unit: Unit, r: &Record, c: &ComparisonRow) -> Run {
    let run_id = r.run_id();
    Run {
        date: run_id_date(&r.source_run()).or_else(|| r.written_utc.clone()),
        run_id,
        commit: r.bench_commit.clone(),
        measured: all_seeds_mean(r, t).or(c.measured),
        gap: all_seeds_mean(r, t).map(|m| gap_from(t, unit, m)).or_else(|| run_gap(t, unit, c)),
    }
}

/// The non-smoke records of one method, newest first.
fn load_records(rep: &mut Report, repo: &Path, family: &str, method: &str) -> Result<Vec<Record>> {
    let mut recs = Vec::new();
    for p in records::all(&records::method_dir(repo, family, method))?.into_iter().rev() {
        let r = Record::load(&p)?;
        let fam_ok = r.family.as_deref().is_none_or(|f| f == family);
        let meth_ok = r.method.as_deref().is_none_or(|m| m == method);
        if !(fam_ok && meth_ok) {
            rep.note(format!(
                "{} says family {:?} / method {:?}, but it sits in results/{family}/{method}/",
                rel(repo, &r.path),
                r.family.as_deref().unwrap_or(""),
                r.method.as_deref().unwrap_or("")
            ));
        }
        recs.push(r);
    }
    Ok(recs)
}

/// Builds the report for `targets` from the records under `<repo>/results/`. Each target uses the latest
/// non-smoke record of its method that has a row for it, skipping subset runs: records that cover fewer
/// participants than the target (its `n`, else the most any record of the method covers). Participants a record
/// lists in `excluded_recordings` with a reason (stated deviations) count as covered, and a note names them. A
/// record without a row for a target whose `summary` has no entry for the target's condition does not cover that
/// target (it measured other conditions), so with no other record the target is not yet run.
pub fn build(repo: &Path, experiments: &[Experiment], targets: &[Target]) -> Result<Report> {
    let mut rep = Report::default();
    let mut cache: BTreeMap<(String, String), Vec<Record>> = BTreeMap::new();
    // (latest full record's run id, older run id) -> targets the latest one dropped.
    let mut dropped: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for t in targets {
        let key = (t.family.clone(), t.method.clone());
        if !cache.contains_key(&key) {
            let recs = load_records(&mut rep, repo, &t.family, &t.method)?;
            cache.insert(key.clone(), recs);
        }
        let recs = &cache[&key];
        let full = t.participants().or(recs.iter().filter_map(Record::participants).max());
        let unit = if t.is_count() { Unit::Count } else { Unit::Points };
        let mut latest_full: Option<&Record> = None;
        let mut chosen: Option<(&Record, &ComparisonRow)> = None;
        let mut runs = Vec::new();
        // Runs already listed: a run scored again is listed once, by its newest record.
        let mut listed = BTreeSet::new();
        let mut subset_notes = Vec::new();
        for r in recs {
            // Records older than the chosen one only add runs; their notes are not the shown comparison's.
            let shown = chosen.is_none();
            let mut subset_notes = if shown { Some(&mut subset_notes) } else { None };
            if r.row(&t.target_id).is_none() && r.lacks_condition(&t.condition) {
                subset_notes.iter_mut().for_each(|n| {
                    n.push(format!(
                        "{} has no `{}` in its summary, so it does not cover `{}`",
                        r.run_id(),
                        t.condition,
                        t.target_id
                    ))
                });
                continue;
            }
            if let (Some(k), Some(f)) = (r.participants(), full) {
                let stated = r.stated_exclusions();
                if k + stated < f {
                    subset_notes.iter_mut().for_each(|n| {
                        n.push(format!(
                            "{} covers {k} of {f} participants; skipped as a subset run (smoke or --subjects)",
                            r.run_id()
                        ))
                    });
                    continue;
                }
                if k < f {
                    subset_notes.iter_mut().for_each(|n| {
                        n.push(format!(
                            "{} covers {k} of {f} participants; {stated} left out with stated reasons \
                         (`excluded_recordings`), so it is compared",
                            r.run_id()
                        ))
                    });
                }
            }
            latest_full.get_or_insert(r);
            if let (Some(m), None, true) =
                (r.row(&t.target_id).and_then(|c| c.metric.as_deref()), r.row_of(&t.target_id, &t.metric_key), shown)
            {
                rep.note(format!(
                    "{}'s row for `{}` holds `{m}`, not the target's `{}`; it is not compared",
                    r.run_id(),
                    t.target_id,
                    t.metric_key
                ));
            }
            if let Some(c) = r.row_of(&t.target_id, &t.metric_key) {
                if listed.insert(r.source_run()) {
                    runs.push(run_of(t, unit, r, c));
                }
                chosen.get_or_insert((r, c));
            }
        }
        for n in subset_notes {
            rep.note(n);
        }
        if let (Some(latest), Some((r, _))) = (latest_full, chosen) {
            if !std::ptr::eq(latest, r) {
                dropped.entry(latest.run_id()).or_default().push(t.target_id.clone());
            }
        }

        let exp = owning_experiment(experiments, &t.family, &t.method);
        if exp.is_none() {
            rep.note(format!(
                "no experiment in pipeline/experiments.toml lists method `{}` for family `{}`, \
                 so its targets have no tolerance",
                t.method, t.family
            ));
        }
        let (criterion, setting) = effective_criterion(t, unit, exp).unzip();

        let (gap, stale) = match chosen {
            Some((r, _)) if all_seeds_mean(r, t).is_some() => {
                (all_seeds_mean(r, t).map(|m| gap_from(t, unit, m)), false)
            }
            Some((r, c)) => match gap_of(&mut rep, t, unit, r, c) {
                Ok(g) => (g, false),
                Err(()) => (None, true),
            },
            None => (None, false),
        };
        let row = chosen.map(|(_, c)| c);
        let measured = chosen.and_then(|(r, c)| all_seeds_mean(r, t).or(c.measured));
        let state = if stale {
            TargetState::Stale
        } else {
            judge(latest_full.is_some(), gap, criterion.as_ref(), t, unit, measured)
        };
        rep.rows.push(Row {
            target: t.clone(),
            experiment: exp.map(|e| e.id.clone()),
            experiment_name: exp.and_then(|e| e.name.clone()),
            unit,
            tolerance: criterion.and_then(|c| c.tolerance()),
            criterion,
            setting,
            setup_differences: exp.map(|e| e.setup_differences.clone()).unwrap_or_default(),
            runs,
            run_id: chosen.map(|(r, _)| r).or(latest_full).map(Record::run_id),
            measured,
            gap,
            seed_sd: row
                .and_then(|r| r.seed_sd_points)
                .or_else(|| chosen.and_then(|(r, c)| summary_seed_sd(r, t, unit, c.measured?)))
                .or_else(|| {
                    let ptr = exp.and_then(|e| e.seed_values.as_deref())?;
                    chosen.and_then(|(r, c)| per_seed_sd(r, ptr, unit, c.measured?))
                }),
            state,
        });
    }
    for (latest, ids) in dropped {
        rep.note(format!(
            "{latest} has no row for {} target(s) an older record had: {}; they use the older record",
            ids.len(),
            ids.iter().map(|i| format!("`{i}`")).collect::<Vec<_>>().join(", ")
        ));
    }
    Ok(rep)
}

fn rel(repo: &Path, p: &Path) -> String {
    p.strip_prefix(repo).unwrap_or(p).display().to_string()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub fn exp(id: &str, family: &str, methods: &[&str], tol: Option<f64>) -> Experiment {
        Experiment {
            id: id.into(),
            title: format!("{id} title"),
            name: Some(format!("{id} name")),
            issue: None,
            family: family.into(),
            env: "core".into(),
            module: format!("families.{family}.run"),
            args: vec![],
            procs: 1,
            threads: None,
            cores_per_proc: None,
            gpus: 0,
            datasets: vec![],
            methods: methods.iter().map(|m| m.to_string()).collect(),
            tolerance_points: tol,
            tolerance_count: 0,
            criterion: CriterionKind::AbsGap,
            relative_fraction: None,
            ranges: BTreeMap::new(),
            setup_differences: vec![],
            seed_values: None,
            status: "ready".into(),
            finding: None,
            gpu_mem_mib: None,
            gpu_args: vec![],
        }
    }

    pub fn target(id: &str, family: &str, method: &str, value: f64) -> Target {
        Target {
            target_id: id.into(),
            family: family.into(),
            method: method.into(),
            dataset: "ds".into(),
            condition: "inner".into(),
            metric_key: "loso".into(),
            split_unit: "participant".into(),
            n: "10 participants".into(),
            value,
            kind: "own_prior".into(),
            source: "src".into(),
            notes: String::new(),
            tolerance_points: None,
            computed_from: String::new(),
            value_text: value.to_string(),
            line: 2,
        }
    }

    fn write(repo: &Path, family: &str, method: &str, name: &str, body: &str) {
        let d = records::method_dir(repo, family, method);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(name), body).unwrap();
    }

    #[test]
    fn state_ids_round_trip_and_only_three_are_public() {
        let ids: Vec<&str> = TargetState::ALL.iter().map(|s| s.id()).collect();
        assert_eq!(
            ids,
            ["within_tolerance", "outside_tolerance", "stale", "no_comparison_row", "not_run", "no_tolerance"]
        );
        for st in TargetState::ALL {
            assert_eq!(TargetState::from_id(st.id()), Some(st));
            assert!(!st.id().contains(' ') && !st.label().contains('_'));
        }
        for old in ["reproduced", "not run", "Within_tolerance", ""] {
            assert_eq!(TargetState::from_id(old), None, "{old}");
        }
        let public: Vec<&str> = TargetState::ALL.iter().filter(|s| s.is_public()).map(|s| s.label()).collect();
        assert_eq!(public, ["within tolerance", "outside tolerance", "not yet run"]);
        let measured: Vec<_> = TargetState::ALL.iter().filter(|s| s.is_measured()).collect();
        assert_eq!(
            measured,
            [&TargetState::WithinTolerance, &TargetState::OutsideTolerance, &TargetState::NoTolerance]
        );
    }

    #[test]
    fn judge_covers_every_state() {
        let t = target("a", "fam", "m1", 0.3);
        let abs = Criterion::AbsGap { tolerance: 0.5 };
        let j = |rec: bool, gap: Option<f64>, c: Option<&Criterion>| judge(rec, gap, c, &t, Unit::Points, None);
        assert_eq!(j(false, None, Some(&abs)), TargetState::NotRun);
        assert_eq!(j(false, None, None), TargetState::NotRun);
        assert_eq!(j(true, None, Some(&abs)), TargetState::NoComparisonRow);
        assert_eq!(j(true, Some(0.1), None), TargetState::NoTolerance);
        assert_eq!(j(true, Some(0.0), Some(&abs)), TargetState::WithinTolerance);
        assert_eq!(j(true, Some(-0.04), Some(&abs)), TargetState::WithinTolerance);
        assert_eq!(j(true, Some(-0.5), Some(&abs)), TargetState::WithinTolerance, "boundary is inclusive");
        assert_eq!(j(true, Some(0.51), Some(&abs)), TargetState::OutsideTolerance);
        assert_eq!(j(true, Some(-3.2), Some(&Criterion::AbsGap { tolerance: 1.0 })), TargetState::OutsideTolerance);
    }

    #[test]
    fn abs_gap_bounds_the_gap_in_its_unit() {
        let c = Criterion::AbsGap { tolerance: 2.0 };
        assert!(c.holds(-2.0, 0.28, 0.30) && c.holds(1.99, 0.3199, 0.30) && !c.holds(2.01, 0.3201, 0.30));
        assert_eq!(c.tolerance(), Some(2.0));
        assert_eq!((c.cell(Unit::Points, 0.3), c.text(Unit::Points, 0.3)), ("2 pts".into(), "±2 pts".into()));
        let exact = Criterion::AbsGap { tolerance: 0.0 };
        assert_eq!(
            (exact.cell(Unit::Count, 1.0), exact.text(Unit::Count, 1.0)),
            ("0 counts".into(), "exact count".into())
        );
        assert_eq!(Criterion::AbsGap { tolerance: 1.0 }.text(Unit::Count, 1.0), "±1 count");
    }

    #[test]
    fn relative_needs_the_same_sign_and_a_gap_within_the_fraction() {
        // E2.5's shape: published 0.3381 (33.81 points), half of it allowed: |gap| <= 16.905 points.
        let mut e = exp("E2.5", "reading_eeg", &["disjoint_split_e25"], None);
        e.criterion = CriterionKind::Relative;
        e.relative_fraction = Some(0.5);
        let t = target("yin", "reading_eeg", "disjoint_split_e25", 0.3381);
        let (c, setting) = effective_criterion(&t, Unit::Points, Some(&e)).unwrap();
        assert_eq!(setting, Setting::Experiment("E2.5".into()));
        assert!(
            matches!(c, Criterion::Relative { fraction, tolerance } if fraction == 0.5 && (tolerance - 16.905).abs() < 1e-9)
        );
        let at = |m: f64| judge(true, Some(100.0 * (m - t.value)), Some(&c), &t, Unit::Points, Some(m));
        assert_eq!(at(0.0046), TargetState::OutsideTolerance, "the E2.5 record: 0.46 points against 33.81");
        assert_eq!(at(0.16905), TargetState::WithinTolerance, "exactly half");
        assert_eq!(at(0.169), TargetState::OutsideTolerance);
        assert_eq!(at(0.5071), TargetState::WithinTolerance, "the upper bound is published + half");
        assert_eq!(at(0.51), TargetState::OutsideTolerance);
        // Same sign: a fraction of 1 allows |gap| up to the published value, but not a measured value of 0 or below.
        let whole = Criterion::Relative { fraction: 1.0, tolerance: 33.81 };
        assert!(whole.holds(-33.0, 0.0081, 0.3381));
        assert!(!whole.holds(-33.81, 0.0, 0.3381), "zero has no sign");
        let neg = Criterion::Relative { fraction: 1.0, tolerance: 10.0 };
        assert!(neg.holds(5.0, -0.05, -0.10) && !neg.holds(-10.0, 0.0, -0.10));
        assert_eq!(c.cell(Unit::Points, 0.3381), "same sign, within half of 33.81");
        assert_eq!(whole.text(Unit::Points, 0.3381), "same sign, within 1 × 33.81");
        // Without its fraction, the experiment gives no criterion; counts keep abs_gap with tolerance_count.
        e.relative_fraction = None;
        assert!(effective_criterion(&t, Unit::Points, Some(&e)).is_none());
        let n = target("n", "reading_eeg", "disjoint_split_e25", 1.0);
        assert_eq!(effective_criterion(&n, Unit::Count, Some(&e)).unwrap().0, Criterion::AbsGap { tolerance: 0.0 });
    }

    #[test]
    fn range_bounds_the_measured_value() {
        let mut e = exp("E9", "fam", &["m1"], None);
        e.criterion = CriterionKind::Range;
        e.ranges.insert("r".into(), [0.62, 0.92]);
        let t = target("r", "fam", "m1", 0.77);
        let (c, _) = effective_criterion(&t, Unit::Points, Some(&e)).unwrap();
        assert_eq!(c, Criterion::Range { low: 0.62, high: 0.92 });
        assert_eq!(c.tolerance(), None, "a range bounds the value, not the gap");
        let at = |m: f64| judge(true, Some(100.0 * (m - t.value)), Some(&c), &t, Unit::Points, Some(m));
        assert_eq!([at(0.62), at(0.92), at(0.70)], [TargetState::WithinTolerance; 3]);
        assert_eq!([at(0.6199), at(0.93)], [TargetState::OutsideTolerance; 2]);
        // Without `measured`, the value is published + gap.
        assert_eq!(judge(true, Some(10.0), Some(&c), &t, Unit::Points, None), TargetState::WithinTolerance);
        assert_eq!(judge(true, Some(20.0), Some(&c), &t, Unit::Points, None), TargetState::OutsideTolerance);
        assert_eq!(c.text(Unit::Points, 0.77), "range 0.62–0.92");
        assert!(effective_criterion(&target("other", "fam", "m1", 0.5), Unit::Points, Some(&e)).is_none());
    }

    #[test]
    fn a_target_tolerance_is_set_in_targets_csv_and_the_rest_in_the_experiment() {
        let e = exp("E5.2", "semantic_fmri", &["dec"], Some(2.0));
        let mut b = target("bert", "semantic_fmri", "dec", 0.8);
        b.tolerance_points = Some(1.0);
        let (c, s) = effective_criterion(&b, Unit::Points, Some(&e)).unwrap();
        assert_eq!((c, s), (Criterion::AbsGap { tolerance: 1.0 }, Setting::Target("bert".into())));
        let w = target("wer", "semantic_fmri", "dec", 0.9);
        let (c, s) = effective_criterion(&w, Unit::Points, Some(&e)).unwrap();
        assert_eq!((c, s), (Criterion::AbsGap { tolerance: 2.0 }, Setting::Experiment("E5.2".into())));
        assert!(effective_criterion(&w, Unit::Points, None).is_none());
    }

    #[test]
    fn run_dates_come_from_the_run_id() {
        assert_eq!(run_id_date("20261204T132941Z-tang2023-s1").as_deref(), Some("2026-12-04T13:29:41Z"));
        assert_eq!(run_id_date("20261204T132941Z").as_deref(), Some("2026-12-04T13:29:41Z"));
        for bad in ["old", "r", "2026-12-04T13:29:41Z", "20261204X132941Z-x", "20261204T13294Z-x"] {
            assert_eq!(run_id_date(bad), None, "{bad}");
        }
    }

    #[test]
    fn owner_needs_family_and_method_and_prefers_a_tolerance() {
        let exps = vec![
            exp("A", "fam", &["m1"], None),
            exp("B", "fam", &["m1", "m2"], Some(0.5)),
            exp("C", "other", &["m3"], Some(1.0)),
        ];
        assert_eq!(owning_experiment(&exps, "fam", "m1").unwrap().id, "B");
        assert_eq!(owning_experiment(&exps, "fam", "m2").unwrap().tolerance_points, Some(0.5));
        assert!(owning_experiment(&exps, "fam", "m3").is_none(), "family must match");
        assert!(owning_experiment(&exps, "fam", "nope").is_none());
        let only_planned = vec![exp("A", "fam", &["m1"], None)];
        assert_eq!(owning_experiment(&only_planned, "fam", "m1").unwrap().id, "A");
    }

    #[test]
    fn build_assigns_each_state_from_records_on_disk() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(repo, "fam", "m1", "20261201T000000Z-old.json", r#"{"run_id":"old","comparison":[]}"#);
        write(
            repo,
            "fam",
            "m1",
            "20261203T000000Z-h1.json",
            r#"{"family":"fam","method":"m1","run_id":"20261203T000000Z-h1","comparison":[
                {"target_id":"ok","published":0.252,"measured":0.2516,"gap_points":-0.04},
                {"target_id":"far","published":0.3,"measured":0.32,"gap_points":2.0,"seed_sd_points":0.8}]}"#,
        );
        write(repo, "fam", "m1", "20261209T000000Z-smoke.json", r#"{"run_id":"smoke","comparison":[]}"#);
        write(
            repo,
            "fam",
            "m9",
            "20261203T000000Z-x.json",
            r#"{"run_id":"x","comparison":[{"target_id":"untol","gap_points":0.1}]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1", "m2"], Some(0.5))];
        let targets = vec![
            target("ok", "fam", "m1", 0.252),
            target("far", "fam", "m1", 0.3),
            target("norow", "fam", "m1", 0.4),
            target("unrun", "fam", "m2", 0.4),
            target("untol", "fam", "m9", 0.4),
        ];
        let rep = build(repo, &exps, &targets).unwrap();
        let v: Vec<_> = rep.rows.iter().map(|r| (r.target.target_id.as_str(), r.state)).collect();
        assert_eq!(
            v,
            [
                ("ok", TargetState::WithinTolerance),
                ("far", TargetState::OutsideTolerance),
                ("norow", TargetState::NoComparisonRow),
                ("unrun", TargetState::NotRun),
                ("untol", TargetState::NoTolerance),
            ]
        );
        let ok = &rep.rows[0];
        assert_eq!(ok.run_id.as_deref(), Some("20261203T000000Z-h1"), "latest non-smoke record");
        assert_eq!((ok.measured, ok.gap, ok.tolerance), (Some(0.2516), Some(-0.04), Some(0.5)));
        assert_eq!(ok.experiment.as_deref(), Some("E1"));
        assert_eq!(rep.rows[1].seed_sd, Some(0.8));
        assert_eq!(rep.rows[3].run_id, None);
        assert_eq!(rep.rows[4].experiment, None);
        assert!(rep.notes.iter().any(|n| n.contains("method `m9`")), "{:?}", rep.notes);
        assert_eq!(rep.count(TargetState::WithinTolerance), 1);
    }

    /// The value of another metric is never shown as the target's: not as the measured value, and not in the run history.
    #[test]
    fn a_row_with_another_metric_is_not_compared() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        let row = |metric: &str, v: f64| {
            format!(
                r#"{{"target_id":"a","metric":"{metric}","published":0.3,"measured":{v},"gap_points":{}}}"#,
                100.0 * (v - 0.3)
            )
        };
        let record = |run: &str, row: String| {
            write(repo, "fam", "m1", &format!("{run}.json"), &format!(r#"{{"run_id":"{run}","comparison":[{row}]}}"#));
        };
        let exps = vec![exp("E1", "fam", &["m1"], Some(0.5))];
        let targets = vec![target("a", "fam", "m1", 0.3)];

        record("20261201T000000Z-old", row("other", 0.3));
        let rep = build(repo, &exps, &targets).unwrap();
        assert_eq!((rep.rows[0].state, rep.rows[0].measured), (TargetState::NoComparisonRow, None));
        assert!(rep.rows[0].runs.is_empty());
        assert_eq!(
            rep.notes,
            ["20261201T000000Z-old's row for `a` holds `other`, not the target's `loso`; it is not compared"]
        );

        record("20261202T000000Z-new", row("loso", 0.302));
        let rep = build(repo, &exps, &targets).unwrap();
        assert_eq!((rep.rows[0].state, rep.rows[0].measured), (TargetState::WithinTolerance, Some(0.302)));
        assert_eq!(rep.rows[0].runs.len(), 1, "the old row is not a run of this comparison");
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);

        // The newest record with another metric: the older one is used, and the notes say why.
        record("20261203T000000Z-again", row("other", 0.9));
        let rep = build(repo, &exps, &targets).unwrap();
        assert_eq!(rep.rows[0].run_id.as_deref(), Some("20261202T000000Z-new"));
        assert!(rep.notes.iter().any(|n| n.starts_with("20261203T000000Z-again's row for `a` holds `other`")));
    }

    /// A run scored again has two records. The newest one is shown, with the run's own date, and the run counts once.
    #[test]
    fn a_run_scored_again_is_one_run() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        let record = |run: &str, from: &str, v: f64| {
            let row =
                format!(r#"{{"target_id":"a","published":0.3,"measured":{v},"gap_points":{}}}"#, 100.0 * (v - 0.3));
            let body = format!(r#"{{"run_id":"{run}",{from}"comparison":[{row}]}}"#);
            write(repo, "fam", "m1", &format!("{run}.json"), &body);
        };
        let exps = vec![exp("E1", "fam", &["m1"], Some(0.5))];
        let targets = vec![target("a", "fam", "m1", 0.3)];
        let runs = || {
            let rep = build(repo, &exps, &targets).unwrap();
            let r = &rep.rows[0];
            let runs: Vec<_> = r.runs.iter().map(|x| (x.run_id.clone(), x.date.clone().unwrap())).collect();
            (r.measured, runs)
        };
        let row = |id: &str, date: &str| (id.to_string(), date.to_string());
        record("20261201T000000Z-first", "", 0.29);
        record("20261202T000000Z-second", "", 0.31);
        record("20261209T000000Z-again", r#""rescored_from":"20261202T000000Z-second","#, 0.302);
        let first = row("20261201T000000Z-first", "2026-12-01T00:00:00Z");
        assert_eq!(runs(), (Some(0.302), vec![row("20261209T000000Z-again", "2026-12-02T00:00:00Z"), first.clone()]));
        // Scored a third time: still the same run.
        record("20261210T000000Z-third", r#""rescored_from":"20261202T000000Z-second","#, 0.303);
        let third = row("20261210T000000Z-third", "2026-12-02T00:00:00Z");
        assert_eq!(runs(), (Some(0.303), vec![third.clone(), first.clone()]));
        // A run that started after the scored one is the newest, although the re-scores were written later.
        record("20261205T000000Z-newer", "", 0.305);
        let newer = row("20261205T000000Z-newer", "2026-12-05T00:00:00Z");
        assert_eq!(runs(), (Some(0.305), vec![newer, third, first]));
    }

    #[test]
    fn a_stale_published_value_is_recomputed_or_marked_stale() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(
            repo,
            "fam",
            "m1",
            "20261203T000000Z-h1.json",
            r#"{"run_id":"r","comparison":[
                {"target_id":"b","published":0.30,"measured":0.31,"gap_points":1.0},
                {"target_id":"d","published":0.30,"measured":0.30,"gap_points":0.0},
                {"target_id":"e","published":0.30,"gap_points":0.0}]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1"], Some(0.5))];
        // targets.csv changed after the run: b 0.30 -> 0.31, d and e 0.30 -> 0.32.
        let targets =
            vec![target("b", "fam", "m1", 0.31), target("d", "fam", "m1", 0.32), target("e", "fam", "m1", 0.32)];
        let rep = build(repo, &exps, &targets).unwrap();
        let (b, d, e) = (&rep.rows[0], &rep.rows[1], &rep.rows[2]);
        assert!(b.gap.unwrap().abs() < 1e-9, "measured equals the current target: {:?}", b.gap);
        assert_eq!(b.state.label(), "within tolerance");
        assert!((d.gap.unwrap() + 2.0).abs() < 1e-9, "{:?}", d.gap);
        assert_eq!(d.state.label(), "outside tolerance");
        assert_eq!(e.state.label(), "stale", "no measured value to recompute from");
        assert_eq!((b.runs.len(), e.runs.len(), e.runs[0].gap), (1, 1, None), "a stale run is listed without a gap");
        let notes = rep.notes.join("\n");
        assert!(notes.contains("`b`: run r compared against 0.3, but targets.csv now says 0.31"), "{notes}");
        assert!(notes.contains("recomputed from `measured` against the current target"), "{notes}");
    }

    #[test]
    fn each_target_uses_the_latest_full_record_that_has_it() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        let full = r#""n_participants":10,"subjects":[1,2,3,4,5,6,7,8,9,10]"#;
        write(
            repo,
            "fam",
            "m1",
            "20261201T000000Z-h1.json",
            &format!(
                r#"{{"run_id":"20261201T000000Z-h1",{full},"comparison":[
                {{"target_id":"a","published":0.3,"measured":0.3,"gap_points":0.0}},
                {{"target_id":"b","published":0.4,"measured":0.4,"gap_points":0.0}}]}}"#
            ),
        );
        write(
            repo,
            "fam",
            "m1",
            "20261202T000000Z-h1.json",
            &format!(
                r#"{{"run_id":"20261202T000000Z-h1",{full},"comparison":[
                {{"target_id":"a","published":0.3,"measured":0.301,"gap_points":0.1}}]}}"#
            ),
        );
        // An untagged smoke run (--subjects 1): newest, but a subset.
        write(
            repo,
            "fam",
            "m1",
            "20261203T000000Z-h1.json",
            r#"{"run_id":"20261203T000000Z-h1","n_participants":1,"subjects":[1],"comparison":[
                {"target_id":"a","published":0.3,"measured":0.39,"gap_points":9.0},
                {"target_id":"b","published":0.4,"measured":0.49,"gap_points":9.0}]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1"], Some(0.5))];
        let targets = vec![target("a", "fam", "m1", 0.3), target("b", "fam", "m1", 0.4)];
        let rep = build(repo, &exps, &targets).unwrap();
        let (a, b) = (&rep.rows[0], &rep.rows[1]);
        assert_eq!(a.run_id.as_deref(), Some("20261202T000000Z-h1"), "latest full record with a row for a");
        assert_eq!((a.gap, a.state), (Some(0.1), TargetState::WithinTolerance));
        assert_eq!(b.run_id.as_deref(), Some("20261201T000000Z-h1"), "the latest full record dropped b");
        assert_eq!(b.state, TargetState::WithinTolerance);
        let ids = |r: &Row| r.runs.iter().map(|x| x.run_id.clone()).collect::<Vec<_>>();
        assert_eq!(ids(a), ["20261202T000000Z-h1", "20261201T000000Z-h1"], "newest first, the subset run left out");
        assert_eq!(ids(b), ["20261201T000000Z-h1"]);
        assert_eq!(a.runs[1].gap, Some(0.0));
        assert_eq!(a.runs[0].date.as_deref(), Some("2026-12-02T00:00:00Z"));
        let notes = rep.notes.join("\n");
        assert!(notes.contains("20261203T000000Z-h1 covers 1 of 10 participants"), "{notes}");
        assert!(notes.contains("20261202T000000Z-h1 has no row for 1 target(s) an older record had: `b`"), "{notes}");
    }

    #[test]
    fn a_record_whose_summary_lacks_the_condition_does_not_cover_the_target() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        // E4.3's shape: the 100% run measured `train100` only.
        write(
            repo,
            "fam",
            "m1",
            "20261208T000000Z-x.json",
            r#"{"run_id":"20261208T000000Z-x","n_participants":1,"summary":{"train100":{"acc":0.6175}},
                "comparison":[{"target_id":"w100","published":0.63,"measured":0.6175,"gap_points":-1.25}]}"#,
        );
        // A newer record that has `train13` in its summary but forgot its row: still "no comparison row".
        write(
            repo,
            "fam",
            "m2",
            "20261209T000000Z-x.json",
            r#"{"run_id":"20261209T000000Z-x","n_participants":1,"summary":{"train13":{"acc":0.5}},"comparison":[]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1", "m2"], Some(3.0))];
        let mut w100 = target("w100", "fam", "m1", 0.63);
        w100.condition = "train100".into();
        let mut w13 = target("w13", "fam", "m1", 0.573);
        w13.condition = "train13".into();
        let mut w13b = target("w13b", "fam", "m2", 0.573);
        w13b.condition = "train13".into();
        for t in [&mut w100, &mut w13, &mut w13b] {
            t.n = "1 participant".into(); // as the records: not a subset run
        }
        let rep = build(repo, &exps, &[w100, w13, w13b]).unwrap();
        assert_eq!(rep.rows[0].state, TargetState::WithinTolerance);
        assert_eq!(rep.rows[1].state, TargetState::NotRun, "the 100% record does not cover train13");
        assert_eq!(rep.rows[1].run_id, None);
        assert_eq!(rep.rows[2].state, TargetState::NoComparisonRow, "summary has the condition, the row is missing");
        let notes = rep.notes.join("\n");
        assert!(
            notes.contains("20261208T000000Z-x has no `train13` in its summary, so it does not cover `w13`"),
            "{notes}"
        );
    }

    /// E4.3's records give the seed SD in their summary, not in the comparison row: the report reads it there, in
    /// points, but only when the summary's value is the row's measured value (the same scale).
    #[test]
    fn the_seed_sd_falls_back_to_the_summary_on_the_same_scale() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(
            repo,
            "fam",
            "m1",
            "20261208T000000Z-x.json",
            r#"{"run_id":"20261208T000000Z-x","n_participants":1,
                "summary":{"train100":{"acc":0.61749,"acc_seed_sd":0.0022},"pct":{"acc":61.75,"acc_seed_sd":0.22}},
                "comparison":[{"target_id":"a","published":0.63,"measured":0.6175,"gap_points":-1.25},
                              {"target_id":"b","published":0.63,"measured":0.6175,"gap_points":-1.25},
                              {"target_id":"c","published":0.63,"measured":0.6175,"gap_points":-1.25,"seed_sd_points":0.5}]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1"], Some(3.0))];
        let mut ts = Vec::new();
        for (id, cond) in [("a", "train100"), ("b", "pct"), ("c", "train100")] {
            let mut x = target(id, "fam", "m1", 0.63);
            x.condition = cond.into();
            x.metric_key = "acc".into();
            x.n = "1 participant".into();
            ts.push(x);
        }
        let rep = build(repo, &exps, &ts).unwrap();
        assert!((rep.rows[0].seed_sd.unwrap() - 0.22).abs() < 1e-9, "{:?}", rep.rows[0].seed_sd);
        assert_eq!(rep.rows[1].seed_sd, None, "a summary on another scale is not read");
        assert_eq!(rep.rows[2].seed_sd, Some(0.5), "the comparison row's own SD comes first");
    }

    /// E1.6's comparison rows hold the audit's seed only; its summary has the mean over every seed, which is the value
    /// beside the seeds' SD, for the row and for its run.
    #[test]
    fn a_row_of_one_seed_shows_the_mean_over_every_seed() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(
            repo,
            "fam",
            "m1",
            "20261208T000000Z-x.json",
            r#"{"run_id":"20261208T000000Z-x","n_participants":10,
                "summary":{"inner":{"loso":0.2288,"loso_seed_sd":0.0123,"loso_all_seeds_mean":0.2489563492063492,
                                    "gap":-0.0345,"gap_all_seeds":-0.014357142857142874}},
                "comparison":[{"target_id":"a","published":0.24,"measured":0.2288,"gap_points":-1.12,"seed_sd_points":1.23},
                              {"target_id":"g","published":-0.024,"measured":-0.0345,"gap_points":-1.05}]}"#,
        );
        let mut g = target("g", "fam", "m1", -0.024);
        g.metric_key = "gap".into();
        let ts = [target("a", "fam", "m1", 0.24), g];
        let rep = build(repo, &[exp("E1", "fam", &["m1"], Some(3.0))], &ts).unwrap();
        for (row, mean, gap) in [(&rep.rows[0], 0.249, 0.9), (&rep.rows[1], -0.0144, 0.96)] {
            assert_eq!((row.measured, row.runs[0].measured), (Some(mean), Some(mean)));
            assert!((row.gap.unwrap() - gap).abs() < 1e-9, "{:?}", row.gap);
            assert_eq!(row.gap, row.runs[0].gap);
        }
        assert_eq!(rep.rows[0].seed_sd, Some(1.23));
    }

    /// E4.13's record and E4.14's first (20261216T153156Z-mad) keep each seed's value under `per_seed` and write no
    /// `seed_sd_points`: with `seed_values`, the report takes the sample SD over the seeds, only when their mean is the
    /// row's measured value.
    #[test]
    fn the_seed_sd_falls_back_to_the_per_seed_values_the_experiment_points_to() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(
            repo,
            "fam",
            "m1",
            "20261208T000000Z-x.json",
            r#"{"run_id":"20261208T000000Z-x","n_participants":1,
                "per_seed":{"42":{"real":{"m":0.07}},"43":{"real":{"m":0.068}},"44":{"real":{"m":0.072}}},
                "comparison":[{"target_id":"a","published":0.06,"measured":0.07,"gap_points":1.0},
                              {"target_id":"b","published":0.06,"measured":0.09,"gap_points":3.0}]}"#,
        );
        let mut e = exp("E1", "fam", &["m1"], Some(3.0));
        let mut ts = Vec::new();
        for id in ["a", "b"] {
            let mut x = target(id, "fam", "m1", 0.06);
            x.n = "1 participant".into();
            ts.push(x);
        }
        let rep = build(repo, std::slice::from_ref(&e), &ts).unwrap();
        assert_eq!(rep.rows[0].seed_sd, None, "without seed_values nothing is read");
        e.seed_values = Some("/real/m".into());
        let rep = build(repo, &[e.clone()], &ts).unwrap();
        assert!((rep.rows[0].seed_sd.unwrap() - 0.2).abs() < 1e-9, "{:?}", rep.rows[0].seed_sd);
        assert_eq!(rep.rows[1].seed_sd, None, "per-seed values whose mean is not the row's value are not read");
        e.seed_values = Some("/real/missing".into());
        assert_eq!(build(repo, &[e], &ts).unwrap().rows[0].seed_sd, None, "every seed needs a value");
    }

    #[test]
    fn stated_exclusions_count_as_covered_but_unexplained_gaps_do_not() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        // A full run on 31 of the target's 33 participants, the other 2 left out with reasons (E4.6's shape).
        write(
            repo,
            "fam",
            "m1",
            "20261210T000000Z-all.json",
            r#"{"run_id":"20261210T000000Z-all","n_participants":31,
                "excluded_recordings":[{"recording":"S04","reason":"not on NEMAR"},{"recording":"S16","reason":"not on NEMAR"}],
                "comparison":[{"target_id":"a","published":0.052,"measured":0.0481,"gap_points":-0.39}]}"#,
        );
        // Newer, 31 of 33 again, but only one exclusion has a reason: still a subset run.
        write(
            repo,
            "fam",
            "m1",
            "20261211T000000Z-all.json",
            r#"{"run_id":"20261211T000000Z-all","n_participants":31,
                "excluded_recordings":[{"recording":"S04","reason":"not on NEMAR"},{"recording":"S16","reason":" "}],
                "comparison":[{"target_id":"a","published":0.052,"measured":0.09,"gap_points":3.8}]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1"], Some(3.0))];
        let mut a = target("a", "fam", "m1", 0.052);
        a.n = "33 participants".into();
        let rep = build(repo, &exps, &[a]).unwrap();
        let row = &rep.rows[0];
        assert_eq!(row.run_id.as_deref(), Some("20261210T000000Z-all"));
        assert_eq!((row.gap, row.state), (Some(-0.39), TargetState::WithinTolerance));
        let notes = rep.notes.join("\n");
        assert!(
            notes.contains("20261211T000000Z-all covers 31 of 33 participants; skipped as a subset run"),
            "{notes}"
        );
        assert!(notes.contains("20261210T000000Z-all covers 31 of 33 participants; 2 left out with stated reasons (`excluded_recordings`), so it is compared"), "{notes}");
    }

    #[test]
    fn count_targets_compare_in_counts_with_tolerance_count() {
        // Rows copied verbatim from published/targets.csv on inner-speech/phase1-runs (fa08efd).
        let csv = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n\
nieto-h11-inner-trialcv-c1-nsig,inner_speech_eeg,riemann_lr_h11,ds003626,inner,trial_cv_C1.n_sig,trial,10 participants,0,own_prior,same file,count of participants with p < 0.05 against their own 200-permutation null\n\
nieto-h11-inner-session-c1-obs,inner_speech_eeg,riemann_lr_h11,ds003626,inner,session_C1.obs,session,10 participants,0.2633,own_prior,same file,\n\
nieto-h11-inner-session-c1-nsig,inner_speech_eeg,riemann_lr_h11,ds003626,inner,session_C1.n_sig,session,10 participants,1,own_prior,same file,count of participants with p < 0.05 against their own 200-permutation null\n";
        let targets = super::super::targets::parse(csv.as_bytes()).unwrap();
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        // Comparison rows in the format of results/inner_speech_eeg/riemann_lr_h11/20261204T015032Z-h11.json; the
        // session n_sig measurement is raised from 1 to 2 to exercise the tolerance.
        write(
            repo,
            "inner_speech_eeg",
            "riemann_lr_h11",
            "20261204T015032Z-h11.json",
            r#"{"run_id":"20261204T015032Z-h11","n_participants":10,"subjects":[1,2,3,4,5,6,7,8,9,10],"comparison":[
                {"target_id":"nieto-h11-inner-trialcv-c1-nsig","metric":"trial_cv_C1.n_sig","split_unit":"trial","published":0.0,"measured":0,"gap":0,"meets_criterion":true},
                {"target_id":"nieto-h11-inner-session-c1-obs","metric":"session_C1.obs","split_unit":"session","published":0.2633,"measured":0.2633,"gap_points":0.0,"meets_criterion":true},
                {"target_id":"nieto-h11-inner-session-c1-nsig","metric":"session_C1.n_sig","split_unit":"session","published":1.0,"measured":2,"gap":1,"meets_criterion":false}]}"#,
        );
        let mut e = exp("E1.2", "inner_speech_eeg", &["riemann_lr_h11"], Some(0.5));
        let rep = build(repo, std::slice::from_ref(&e), &targets).unwrap();
        let v: Vec<_> = rep.rows.iter().map(|r| (r.gap, r.state)).collect();
        assert_eq!(
            v,
            [
                (Some(0.0), TargetState::WithinTolerance),
                (Some(0.0), TargetState::WithinTolerance),
                (Some(1.0), TargetState::OutsideTolerance)
            ],
            "counts compare exactly by default (tolerance_count = 0)"
        );
        let md = super::super::markdown::render(&rep);
        assert!(md.contains("| 1 | 2 | 1 count | — | 0 counts | outside tolerance |"), "{md}");
        assert!(md.contains("| 0.2633 | 0.2633 | 0.00 pts | — | 0.5 pts | within tolerance |"), "{md}");

        e.tolerance_count = 1;
        let rep = build(repo, std::slice::from_ref(&e), &targets).unwrap();
        assert_eq!(rep.rows[2].state, TargetState::WithinTolerance, "within tolerance_count = 1");
    }

    #[test]
    fn a_target_tolerance_replaces_the_experiment_tolerance_for_that_target_only() {
        // E5.2's criterion: 2 points for the experiment, 1 point for BERTScore. Both gaps are
        // 1.5 points, between the two tolerances, so only the target's own tolerance tells them apart.
        let csv = "target_id,family,method,dataset,condition,metric_key,split_unit,n,value,tolerance_points,kind,source,notes\n\
s1-bleu1,semantic_fmri,dec_s1,tang2023,S1,bleu1,story,1 participant,0.2331,,published,src,\n\
s1-bertscore,semantic_fmri,dec_s1,tang2023,S1,bertscore,story,1 participant,0.8077,1.0,published,src,\n";
        let targets = super::super::targets::parse(csv.as_bytes()).unwrap();
        assert_eq!((targets[0].tolerance_points, targets[1].tolerance_points), (None, Some(1.0)));
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(
            repo,
            "semantic_fmri",
            "dec_s1",
            "20261204T000000Z-s1.json",
            r#"{"run_id":"20261204T000000Z-s1","comparison":[
                {"target_id":"s1-bleu1","published":0.2331,"measured":0.2481,"gap_points":1.5},
                {"target_id":"s1-bertscore","published":0.8077,"measured":0.7927,"gap_points":-1.5}]}"#,
        );
        let exps = vec![exp("E5.2", "semantic_fmri", &["dec_s1"], Some(2.0))];
        let rep = build(repo, &exps, &targets).unwrap();
        let v: Vec<_> = rep.rows.iter().map(|r| (r.tolerance, r.state)).collect();
        assert_eq!(v, [(Some(2.0), TargetState::WithinTolerance), (Some(1.0), TargetState::OutsideTolerance)]);
        let md = super::super::markdown::render(&rep);
        assert!(md.contains("| 0.2331 | 0.2481 | 1.50 pts | — | 2 pts | within tolerance |"), "{md}");
        assert!(md.contains("| 0.8077 | 0.7927 | -1.50 pts | — | 1 pts | outside tolerance |"), "{md}");

        // A target's tolerance only replaces the experiment's: an experiment without one still gives none.
        let planned = vec![exp("E5.2", "semantic_fmri", &["dec_s1"], None)];
        let rep = build(repo, &planned, &targets).unwrap();
        assert!(
            rep.rows.iter().all(|r| r.tolerance.is_none() && r.state == TargetState::NoTolerance),
            "{:?}",
            rep.rows
        );
    }

    #[test]
    fn build_recomputes_missing_gap_and_flags_stale_targets() {
        let t = tempfile::tempdir().unwrap();
        let repo = t.path();
        write(
            repo,
            "fam",
            "m1",
            "20261203T000000Z-h1.json",
            r#"{"run_id":"r","comparison":[{"target_id":"a","measured":0.255},
                                            {"target_id":"b","published":0.30,"measured":0.31,"gap_points":1.0},
                                            {"target_id":"c","published":0.30}]}"#,
        );
        let exps = vec![exp("E1", "fam", &["m1"], Some(0.5))];
        let targets =
            vec![target("a", "fam", "m1", 0.25), target("b", "fam", "m1", 0.31), target("c", "fam", "m1", 0.3)];
        let rep = build(repo, &exps, &targets).unwrap();
        assert!((rep.rows[0].gap.unwrap() - 0.5).abs() < 1e-9);
        assert_eq!(rep.rows[0].state, TargetState::WithinTolerance);
        assert_eq!(rep.rows[2].state, TargetState::NoComparisonRow, "row without gap or measured");
        let notes = rep.notes.join("\n");
        assert!(notes.contains("`a`: gap recomputed"), "{notes}");
        assert!(notes.contains("`b`: run r compared against 0.3, but targets.csv now says 0.31"), "{notes}");
        assert!(notes.contains("`c`: the comparison row"), "{notes}");
        assert_eq!(rep.rows[1].state, TargetState::WithinTolerance, "b is recomputed against the current 0.31");
    }
}
