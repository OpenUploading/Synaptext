//! How long an experiment's run step takes, estimated from the wall times its committed records state, so that
//! `synaptext measure` can say it before a long run starts.
//!
//! The records are those the report counts for the experiment (every run of each of its targets), one record per
//! run; for a record that scores a run again (`rescored_from`), the record of that run. A record's run time is the sum
//! of its `invocations[].wall_secs` (a resumed run lists each invocation, and its top-level `wall_secs` then covers the
//! resume only), else the sum of its seeds' times (`seed_invocations`: seeds trained at the same time on separate
//! cards, where `wall_secs` runs from the first start to the last end), else its `wall_secs`, unless a step on a CPU
//! wrote the record after the run (`record_written_on`: it is that step's time); a record that states none of them, or
//! states zero, is left out. Where this machine's card model is known and some records name theirs (`gpu_name`, or
//! "NVIDIA <model>" in a launch line: report/device.rs; `synaptext.records.environment()` writes `gpu_name`), only
//! the records of the same model count. Otherwise every record counts and the line says which: "on cards not
//! recorded" when no record names its model (no model is guessed), else that the models differ or are not recorded.
//! The time covers the run step only, its steps in sequence (as `measure` runs them): not the downloads, the envs
//! or the derived files.

use crate::report::device::Device;
use crate::report::records::{method_dir, parse_value};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// One record's run time and card models.
#[derive(Debug, Clone, PartialEq)]
pub struct Timed {
    pub run_id: String,
    pub secs: u64,
    pub cards: BTreeSet<String>,
}

/// Which records an estimate rests on, as to their card model.
#[derive(Debug, Clone, PartialEq)]
pub enum Basis {
    /// A CPU experiment: no card to match.
    Cpu,
    /// The records of this machine's card model only.
    Matched(String),
    /// No record names its card model: every record counts.
    NotRecorded,
    /// Some records name their card model, none this machine's (or this machine's is unknown): every record counts.
    NotMatched,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Estimate {
    /// The records the estimate uses, oldest first.
    pub used: Vec<Timed>,
    pub basis: Basis,
    /// The cards the experiment takes (`gpus`).
    pub cards: u32,
}

/// The run time a record states, its steps in sequence: the sum of its invocations' `wall_secs`, else of its seeds'
/// times ([`seeds_secs`]), else its own `wall_secs`, when the run wrote it; None for none of them or zero.
pub fn run_secs(record: &Value) -> Option<u64> {
    let secs = |v: &Value| v.as_f64().filter(|s| s.is_finite() && *s > 0.0).map(|s| s.round() as u64);
    let inv: Vec<u64> =
        record["invocations"].as_array().into_iter().flatten().filter_map(|i| secs(&i["wall_secs"])).collect();
    let total = if inv.is_empty() {
        let own = || (record["record_written_on"] != "cpu").then(|| secs(&record["wall_secs"])).flatten();
        seeds_secs(&record["seed_invocations"]).or_else(own)
    } else {
        Some(inv.iter().sum())
    };
    total.filter(|s| *s > 0)
}

/// The sum of the seeds' times (`secs`, else `train_secs` + `eval_secs`) of a record's `seed_invocations`. None for
/// fewer than two seeds, for a seed that states no time, and for seeds that shared a card (`seeds_at_once` above 1),
/// whose times overlap on it.
fn seeds_secs(seeds: &Value) -> Option<u64> {
    let num = |v: &Value| v.as_f64().filter(|s| s.is_finite() && *s > 0.0);
    let seeds = seeds.as_object().filter(|m| m.len() > 1)?;
    let mut total = 0.0;
    for s in seeds.values() {
        if s["seeds_at_once"].as_f64().is_some_and(|n| n > 1.0) {
            return None;
        }
        total += num(&s["secs"]).or_else(|| Some(num(&s["train_secs"])? + num(&s["eval_secs"])?))?;
    }
    Some(total.round() as u64)
}

/// The record files of `runs` ((family, method, run id) of each run the report counts for the experiment), read and
/// timed; unreadable records and records without a run time are left out. A re-score's own time is that of a scoring
/// step, so the run it scores is timed in its place.
pub fn timed(repo: &Path, runs: &BTreeSet<(String, String, String)>) -> Vec<Timed> {
    let mut out: Vec<Timed> = Vec::new();
    for (family, method, run_id) in runs {
        let read = |id: &str| -> Option<Value> {
            let p: PathBuf = method_dir(repo, family, method).join(format!("{id}.json"));
            std::fs::read_to_string(p).ok().and_then(|s| parse_value(&s).ok())
        };
        let Some(mut v) = read(run_id) else { continue };
        let mut run_id = run_id.clone();
        if let Some(from) = v["rescored_from"].as_str().map(str::to_string) {
            let Some(run) = read(&from) else { continue };
            (v, run_id) = (run, from);
        }
        if let Some(secs) = run_secs(&v) {
            out.push(Timed { run_id, secs, cards: Device::of_record(&v).cards });
        }
    }
    out.sort_by(|a, b| a.run_id.cmp(&b.run_id));
    out.dedup_by(|a, b| a.run_id == b.run_id);
    out
}

/// The estimate for a run of an experiment that takes `cards` cards on `card` (this machine's model of the first card
/// named with `--gpu`; None for a CPU experiment or an unknown model). None without any timed record. The card model
/// is never guessed: without one in the records, the line says the cards were not recorded.
pub fn estimate(records: Vec<Timed>, cards: u32, card: Option<&str>) -> Option<Estimate> {
    if records.is_empty() {
        return None;
    }
    if cards == 0 {
        return Some(Estimate { used: records, basis: Basis::Cpu, cards });
    }
    if let Some(c) = card {
        let same: Vec<Timed> = records.iter().filter(|t| t.cards.iter().any(|m| same_model(m, c))).cloned().collect();
        if !same.is_empty() {
            return Some(Estimate { used: same, basis: Basis::Matched(c.to_string()), cards });
        }
    }
    let basis = if records.iter().all(|t| t.cards.is_empty()) { Basis::NotRecorded } else { Basis::NotMatched };
    Some(Estimate { used: records, basis, cards })
}

/// Card names compared without an "NVIDIA " prefix or case: nvidia-smi says "NVIDIA A100-SXM4-80GB", a record may
/// say either.
fn same_model(a: &str, b: &str) -> bool {
    let norm = |s: &str| s.trim().trim_start_matches("NVIDIA ").to_ascii_lowercase();
    norm(a) == norm(b)
}

/// "4 h 19 min", "31 min", "45 s".
pub fn human(secs: u64) -> String {
    match secs {
        s if s < 60 => format!("{s} s"),
        s if s < 3600 => format!("{} min", (s + 30) / 60),
        s => {
            let m = (s + 30) / 60;
            if m % 60 == 0 {
                format!("{} h", m / 60)
            } else {
                format!("{} h {} min", m / 60, m % 60)
            }
        }
    }
}

impl Estimate {
    /// The median of the records' run times (the lower middle one for an even count).
    pub fn median_secs(&self) -> u64 {
        let mut s: Vec<u64> = self.used.iter().map(|t| t.secs).collect();
        s.sort_unstable();
        s[(s.len() - 1) / 2]
    }

    /// One line: "run step: about 4 h 25 min (estimate from 1 record on GPUs not recorded; one GPU, steps in
    /// sequence; downloads, envs and derived files not counted)".
    pub fn text(&self) -> String {
        let n = self.used.len();
        let (lo, hi) = (self.used.iter().map(|t| t.secs).min(), self.used.iter().map(|t| t.secs).max());
        let spread = match (lo, hi) {
            (Some(lo), Some(hi)) if n > 1 && human(lo) != human(hi) => format!(", {} to {}", human(lo), human(hi)),
            _ => String::new(),
        };
        let on = match &self.basis {
            Basis::Cpu => String::new(),
            Basis::Matched(c) => format!(" on {c}, as here"),
            Basis::NotRecorded => " on GPUs not recorded".to_string(),
            Basis::NotMatched => " on GPU models other than this machine's, or not recorded".to_string(),
        };
        let how = match self.cards {
            0 => String::new(),
            1 => "; one GPU, steps in sequence".to_string(),
            k => format!("; {k} GPUs, steps in sequence"),
        };
        format!(
            "run step: about {} (estimate from {n} record{}{on}{spread}{how}; downloads, envs and derived files not \
             counted)",
            human(self.median_secs()),
            if n == 1 { "" } else { "s" }
        )
    }

    pub fn json(&self) -> Value {
        json!({
            "secs": self.median_secs(),
            "n_records": self.used.len(),
            "runs": self.used.iter().map(|t| json!({"run_id": t.run_id, "secs": t.secs})).collect::<Vec<_>>(),
            "card": match &self.basis { Basis::Matched(c) => Some(c.as_str()), _ => None },
            "card_matched": matches!(self.basis, Basis::Matched(_)),
            "cards_recorded": !matches!(self.basis, Basis::NotRecorded),
            "text": self.text(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(id: &str, secs: u64, cards: &[&str]) -> Timed {
        Timed { run_id: id.into(), secs, cards: cards.iter().map(|c| c.to_string()).collect() }
    }

    #[test]
    fn a_record_states_its_run_time_through_its_invocations_or_its_own_wall_time() {
        // A resumed run: the top-level wall time is the resume's, the invocations hold the whole run.
        let resumed = json!({"wall_secs": 0, "invocations": [{"wall_secs": 15852}, {"wall_secs": 19}]});
        assert_eq!(run_secs(&resumed), Some(15871));
        assert_eq!(run_secs(&json!({"wall_secs": 1829})), Some(1829));
        assert_eq!(run_secs(&json!({"wall_secs": 1829, "invocations": []})), Some(1829));
        // Seeds trained at the same time, each on its own card: the sum of their times, not the time from the first
        // start to the last end. Seeds on one card, one seed, or a seed without a time: the record's wall time.
        let seeds = |a: Value, b: Value| json!({"wall_secs": 874, "seed_invocations": {"0": a, "1": b}});
        let one = json!({"secs": 864, "seeds_at_once": 1});
        assert_eq!(run_secs(&seeds(one.clone(), json!({"secs": 873}))), Some(1737));
        assert_eq!(run_secs(&seeds(one.clone(), json!({"train_secs": 800, "eval_secs": 73}))), Some(1737));
        assert_eq!(run_secs(&seeds(one.clone(), json!({"secs": 873, "seeds_at_once": 2}))), Some(874));
        assert_eq!(run_secs(&seeds(one.clone(), json!({"train_secs": 800}))), Some(874));
        assert_eq!(run_secs(&json!({"wall_secs": 874, "seed_invocations": {"0": one}})), Some(874));
        // The time of a CPU step that wrote the record after the run is not the run's.
        assert_eq!(run_secs(&json!({"wall_secs": 510, "record_written_on": "cpu"})), None);
        assert_eq!(run_secs(&json!({"wall_secs": 1879, "record_written_on": "cuda"})), Some(1879));
        // None of them, zero, or not a number: no run time.
        for v in [json!({}), json!({"wall_secs": 0}), json!({"wall_secs": "1829"}), json!({"invocations": [{}]})] {
            assert_eq!(run_secs(&v), None, "{v}");
        }
    }

    /// A record with Python's bare NaN is timed as any other.
    #[test]
    fn a_record_with_a_bare_nan_is_timed() {
        let repo = tempfile::tempdir().unwrap();
        let d = method_dir(repo.path(), "fam", "m");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.json"), r#"{"wall_secs": 60, "summary": {"p": NaN}}"#).unwrap();
        std::fs::write(d.join("b.json"), "{").unwrap();
        let runs = ["a", "b"].map(|r| ("fam".to_string(), "m".to_string(), r.to_string())).into_iter().collect();
        assert_eq!(timed(repo.path(), &runs), vec![t("a", 60, &[])]);
    }

    /// A re-score is not a run: the run it scores is timed, once, also when both are named; without that run's record
    /// there is nothing to time.
    #[test]
    fn a_run_scored_again_is_timed_by_its_own_record() {
        let repo = tempfile::tempdir().unwrap();
        let d = method_dir(repo.path(), "fam", "m");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("a.json"), r#"{"wall_secs": 60}"#).unwrap();
        let again = r#"{"rescored_from": "a", "wall_secs": 60, "invocations": [{"wall_secs": 60}, {"wall_secs": 5}]}"#;
        std::fs::write(d.join("b.json"), again).unwrap();
        std::fs::write(d.join("c.json"), r#"{"rescored_from": "gone", "wall_secs": 5}"#).unwrap();
        let runs = |ids: &[&str]| ids.iter().map(|r| ("fam".to_string(), "m".to_string(), r.to_string())).collect();
        assert_eq!(timed(repo.path(), &runs(&["b"])), vec![t("a", 60, &[])]);
        assert_eq!(timed(repo.path(), &runs(&["a", "b", "c"])), vec![t("a", 60, &[])]);
    }

    #[test]
    fn records_on_this_machines_card_model_are_used_when_there_are_any() {
        let a100 = "NVIDIA A100-SXM4-80GB";
        let recs = vec![t("a", 1000, &[a100]), t("b", 3000, &[]), t("c", 2000, &["NVIDIA H100"])];
        let e = estimate(recs.clone(), 1, Some(a100)).unwrap();
        assert_eq!((e.used.len(), e.median_secs(), &e.basis), (1, 1000, &Basis::Matched(a100.into())));
        assert!(e.text().contains("from 1 record on NVIDIA A100-SXM4-80GB, as here; one GPU"), "{}", e.text());
        assert_eq!(e.json()["card_matched"], json!(true));
        // A model no record names: every record counts, and the line says so.
        let e = estimate(recs.clone(), 1, Some("NVIDIA L4")).unwrap();
        assert_eq!((e.used.len(), e.median_secs(), &e.basis), (3, 2000, &Basis::NotMatched));
        assert!(e.text().contains("on GPU models other than this machine's, or not recorded"), "{}", e.text());
        // No record names a card: every record counts, and the line says the cards were not recorded; no model is
        // guessed.
        let bare = vec![t("a", 1871, &[]), t("b", 1908, &[])];
        for card in [Some(a100), None] {
            let e = estimate(bare.clone(), 1, card).unwrap();
            assert_eq!((e.used.len(), &e.basis), (2, &Basis::NotRecorded));
            assert_eq!(
                e.text(),
                "run step: about 31 min (estimate from 2 records on GPUs not recorded, 31 min to 32 min; one GPU, \
                 steps in sequence; downloads, envs and derived files not counted)"
            );
            assert_eq!((e.json()["cards_recorded"].clone(), e.json()["card"].clone()), (json!(false), Value::Null));
        }
        assert!(estimate(bare.clone(), 8, None).unwrap().text().contains("; 8 GPUs, steps in sequence;"));
        // A CPU experiment: nothing said about GPUs.
        let e = estimate(recs, 0, None).unwrap();
        assert!(e.basis == Basis::Cpu && !e.text().contains("GPU"), "{}", e.text());
        assert_eq!(estimate(Vec::new(), 1, Some("x")), None);
    }

    #[test]
    fn the_line_gives_the_median_the_count_and_the_spread() {
        let e = estimate(vec![t("a", 1871, &[]), t("b", 1908, &[])], 0, None).unwrap();
        assert_eq!(
            e.text(),
            "run step: about 31 min (estimate from 2 records, 31 min to 32 min; downloads, envs and derived files \
             not counted)"
        );
        let one = estimate(vec![t("a", 15871, &[])], 1, None).unwrap();
        assert!(
            one.text().starts_with("run step: about 4 h 25 min (estimate from 1 record on GPUs not recorded; one GPU"),
            "{}",
            one.text()
        );
        assert_eq!(one.json()["n_records"], json!(1));
        assert_eq!(
            (human(45), human(90), human(3600), human(15598)),
            ("45 s".into(), "2 min".into(), "1 h".into(), "4 h 20 min".into())
        );
    }
}
