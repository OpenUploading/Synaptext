//! Run records: `results/<family>/<method>/<run_id>.json`, written by `synaptext/records.py` (docs/protocol.md §4).
//!
//! Only the fields `synaptext report` needs are read; everything else in a record is ignored.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// Run ids start with a UTC stamp (`%Y%m%dT%H%M%SZ-<tag>`), so file names sort by time.
/// Smoke runs (`--tag smoke`) are never compared against published numbers.
pub const SMOKE_SUFFIX: &str = "-smoke.json";

pub fn method_dir(repo: &Path, family: &str, method: &str) -> PathBuf {
    repo.join("results").join(family).join(method)
}

/// The latest non-smoke record in `dir` ([`order`]), or None if there is none or `dir` does not exist.
pub fn latest(dir: &Path) -> Result<Option<PathBuf>> {
    Ok(all(dir)?.pop())
}

/// Every non-smoke record in `dir`, oldest run first ([`order`]); empty if `dir` does not exist.
pub fn all(dir: &Path) -> Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut names: Vec<String> = Vec::new();
    for e in std::fs::read_dir(dir).with_context(|| format!("listing {}", dir.display()))? {
        let e = e?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(".json") && !name.ends_with(SMOKE_SUFFIX) && !name.starts_with('.') && e.path().is_file() {
            names.push(name);
        }
    }
    let mut paths: Vec<PathBuf> = names.into_iter().map(|n| dir.join(n)).collect();
    paths.sort_by_cached_key(|p| order(p));
    Ok(paths)
}

/// A record's place among the runs: the file name of the run it holds (`rescored_from` for a re-score), then its own.
/// A re-score of an older run therefore never hides a newer run.
pub fn order(path: &Path) -> (String, String) {
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let from = Record::load(path).ok().and_then(|r| r.rescored_from);
    (from.map_or_else(|| name.clone(), |f| format!("{f}.json")), name)
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
pub struct ComparisonRow {
    #[serde(default)]
    pub target_id: Option<String>,
    /// The metric the run compared (a copy of the target's `metric_key` at run time). A row without one is taken as the
    /// target's.
    #[serde(default)]
    pub metric: Option<String>,
    /// The published value the run compared against (a copy of targets.csv at run time).
    #[serde(default)]
    pub published: Option<f64>,
    #[serde(default)]
    pub measured: Option<f64>,
    /// 100 x (measured - published), computed by the run script from the unrounded measurement.
    #[serde(default)]
    pub gap_points: Option<f64>,
    /// measured - published in absolute units, written for count targets (e.g. `n_sig`).
    #[serde(default)]
    pub gap: Option<f64>,
    /// Standard deviation across seeds, in points (multi-seed methods only).
    #[serde(default)]
    pub seed_sd_points: Option<f64>,
    /// The tolerance the run script checked this row with, as a fraction of the metric's 0-1 scale (0.01 is 1
    /// point; record_tang2023.py). `synaptext check` requires the row's declared criterion to be the same.
    #[serde(default)]
    pub tolerance: Option<f64>,
    /// The same, in points, for run scripts that write it so.
    #[serde(default)]
    pub tolerance_points: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Record {
    #[serde(default)]
    pub run_id: Option<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub method: Option<String>,
    /// Commit of this repository the run started from (`synaptext/records.py`).
    #[serde(default)]
    pub bench_commit: Option<String>,
    /// When the record was written, ISO 8601 UTC (`synaptext/records.py`).
    #[serde(default)]
    pub written_utc: Option<String>,
    /// The run whose saved outputs this record scores again. The two records are one run: the pages count it once.
    #[serde(default)]
    pub rescored_from: Option<String>,
    #[serde(default)]
    pub comparison: Option<Vec<ComparisonRow>>,
    /// Participants the run covered: a smoke or `--subjects` run covers fewer than the target's full set.
    #[serde(default)]
    pub n_participants: Option<u64>,
    #[serde(default)]
    pub subjects: Option<Vec<serde_json::Value>>,
    /// Participants (recordings) of the target's set that a full run left out, each with its reason, as a stated
    /// deviation (E4.6: `{"recording": "S04", "reason": "not on NEMAR nm000180 ..."}`).
    #[serde(default)]
    pub excluded_recordings: Option<Vec<serde_json::Value>>,
    /// The run's summary, keyed by condition (`inner`, `all`, `train100`, ...). Only its keys are read.
    #[serde(default)]
    pub summary: Option<serde_json::Value>,
    /// The run's values per seed, keyed by seed. Read only through an experiment's `seed_values`.
    #[serde(default)]
    pub per_seed: Option<serde_json::Value>,
    /// File the record was read from (not part of the JSON).
    #[serde(skip)]
    pub path: PathBuf,
}

impl Record {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut r: Record = parse(&text).with_context(|| format!("parsing {}", path.display()))?;
        r.path = path.to_path_buf();
        Ok(r)
    }

    /// The record's run id, falling back to the file stem.
    pub fn run_id(&self) -> String {
        self.run_id.clone().unwrap_or_else(|| self.path.file_stem().unwrap_or_default().to_string_lossy().into_owned())
    }

    /// The run the values come from: `rescored_from`, else the record's own run id.
    pub fn source_run(&self) -> String {
        self.rescored_from.clone().unwrap_or_else(|| self.run_id())
    }

    /// Number of participants the run covered (`subjects`, else `n_participants`), if the record says.
    pub fn participants(&self) -> Option<usize> {
        self.subjects.as_ref().map(Vec::len).or(self.n_participants.map(|n| n as usize))
    }

    /// Number of `excluded_recordings` entries that give a non-empty `reason`: participants a full run left out
    /// as a stated deviation, not because it was a smoke or `--subjects` run.
    pub fn stated_exclusions(&self) -> usize {
        self.excluded_recordings.as_deref().map_or(0, |v| {
            v.iter().filter(|e| e.get("reason").and_then(|r| r.as_str()).is_some_and(|r| !r.trim().is_empty())).count()
        })
    }

    /// True when the record's `summary` is an object with no entry for `condition`: the run did not measure that
    /// condition (E4.3's 100% run has `train100` and no `train13`). False when there is no summary to tell.
    pub fn lacks_condition(&self, condition: &str) -> bool {
        self.summary.as_ref().and_then(|s| s.as_object()).is_some_and(|m| !m.contains_key(condition))
    }

    pub fn row(&self, target_id: &str) -> Option<&ComparisonRow> {
        self.comparison.as_deref()?.iter().find(|r| r.target_id.as_deref() == Some(target_id))
    }

    /// The row for this target when it holds the target's metric. A target whose `metric_key` was corrected after the
    /// run needs a new record: the old row's value is another metric's.
    pub fn row_of(&self, target_id: &str, metric_key: &str) -> Option<&ComparisonRow> {
        self.row(target_id).filter(|r| r.metric.as_deref().is_none_or(|m| m == metric_key))
    }
}

/// Parses a record. Python's `json.dumps` writes `NaN`, `Infinity` and `-Infinity` for non-finite floats,
/// which strict JSON parsers reject; those tokens are read as `null` (a missing value).
pub fn parse(text: &str) -> Result<Record> {
    Ok(serde_json::from_str(&nonfinite_to_null(text))?)
}

/// Parses any JSON document as `parse` does: Python's bare `NaN`, `Infinity` and `-Infinity` become `null`.
pub fn parse_value(text: &str) -> serde_json::Result<serde_json::Value> {
    serde_json::from_str(&nonfinite_to_null(text))
}

/// Replaces bare `NaN`, `Infinity` and `-Infinity` tokens outside strings with `null`.
fn nonfinite_to_null(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_str = false;
    let mut escaped = false;
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if in_str {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
        } else if let Some(tok) = ["-Infinity", "Infinity", "NaN"].into_iter().find(|t| rest.starts_with(t)) {
            out.push_str("null");
            rest = &rest[tok.len()..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), "{}").unwrap();
    }

    #[test]
    fn latest_skips_smoke_and_non_json() {
        let t = tempfile::tempdir().unwrap();
        let d = t.path();
        assert_eq!(latest(&d.join("missing")).unwrap(), None);
        assert_eq!(latest(d).unwrap(), None);
        touch(d, "20261201T000000Z-h1.json");
        touch(d, "20261203T232341Z-h1.json");
        touch(d, "20261204T010101Z-smoke.json");
        touch(d, "20261205T000000Z-h1.json.tmp");
        touch(d, "README.md");
        std::fs::create_dir(d.join("20261206T000000Z-dir.json")).unwrap();
        assert_eq!(latest(d).unwrap(), Some(d.join("20261203T232341Z-h1.json")));
        touch(d, "20261204T000000Z-rerun.json");
        assert_eq!(latest(d).unwrap(), Some(d.join("20261204T000000Z-rerun.json")));
    }

    #[test]
    fn only_smoke_records_count_as_none() {
        let t = tempfile::tempdir().unwrap();
        touch(t.path(), "20261204T010101Z-smoke.json");
        assert_eq!(latest(t.path()).unwrap(), None);
    }

    #[test]
    fn parses_comparison_rows_and_ignores_other_fields() {
        let r = parse(
            r#"{"family":"f","method":"m","run_id":"20261203T232341Z-h1","summary":{"x":{"y":1}},
                "comparison":[{"target_id":"a","published":0.252,"measured":0.2516,"gap_points":-0.04,"source":"s"},
                              {"target_id":"b","measured":0.7,"gap_points":-0.0,"seed_sd_points":0.31}]}"#,
        )
        .unwrap();
        assert_eq!(r.run_id(), "20261203T232341Z-h1");
        let a = r.row("a").unwrap();
        assert_eq!(
            (a.published, a.measured, a.gap_points, a.seed_sd_points),
            (Some(0.252), Some(0.2516), Some(-0.04), None)
        );
        assert_eq!(r.row("b").unwrap().seed_sd_points, Some(0.31));
        assert!(r.row("c").is_none());
    }

    #[test]
    fn missing_or_null_comparison_has_no_rows() {
        assert!(parse(r#"{"run_id":"x"}"#).unwrap().row("a").is_none());
        assert!(parse(r#"{"run_id":"x","comparison":null}"#).unwrap().row("a").is_none());
        assert!(parse(r#"{"comparison":[]}"#).unwrap().row("a").is_none());
    }

    #[test]
    fn python_nonfinite_floats_become_null_outside_strings() {
        let r = parse(
            r#"{"run_id":"NaN-Infinity \"NaN\"","p":NaN,"q":[Infinity,-Infinity],
                "comparison":[{"target_id":"a","measured":NaN,"gap_points":1.5}]}"#,
        )
        .unwrap();
        assert_eq!(r.run_id(), "NaN-Infinity \"NaN\"");
        assert_eq!(r.row("a").unwrap().measured, None);
        assert_eq!(r.row("a").unwrap().gap_points, Some(1.5));
        assert_eq!(nonfinite_to_null(r#"{"a":"é NaN","b":-Infinity}"#), r#"{"a":"é NaN","b":null}"#);
    }

    #[test]
    fn run_id_falls_back_to_file_stem() {
        let t = tempfile::tempdir().unwrap();
        let p = t.path().join("20261203T232341Z-h1.json");
        std::fs::write(&p, r#"{"comparison":[]}"#).unwrap();
        assert_eq!(Record::load(&p).unwrap().run_id(), "20261203T232341Z-h1");
    }
}
