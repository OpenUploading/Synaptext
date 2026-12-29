//! Preregistration (docs/design/dev-layer.md 3.9 and 5): `synaptext dev prereg <config> --hypothesis TEXT` writes down, before the
//! config's first test use, what its test comparison is for:
//! - the hypothesis, in the researcher's words;
//! - the expected direction;
//! - the headline metric;
//! - the protocol and its sha256;
//! - the sha256 of the config's [compare] block.
//!
//! The file is `.bench/prereg/<config>.json`. Its `sha256` covers everything but the time it was written, so writing
//! the same preregistration again changes nothing. A different one, or one after the config's first test use, is
//! refused: make a new config.
//!
//! The ledger checks it:
//! - `synaptext test` refuses a config whose [compare] block is no longer the preregistered one;
//! - each test use's ledger line carries the preregistration's sha256;
//! - `synaptext compare` reports whether the preregistration was in place at the config's first test use
//!   (`before_first_test_use`), came after it (`after_first_test_use`), or does not exist (`none`).
//!
//! Preregistration is not required: a comparison without one is reported as such. A leaderboard entry (M5) needs one.

use super::ledger::{self, Entry};
use crate::protocol::sha256_hex;
use crate::submit::MAX_STRING;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub const DIR: &str = "prereg";
pub const SCHEMA: &str = "synaptext.prereg/1";
/// The directions a hypothesis may state: the variant is better or worse than its anchor on the headline, or
/// differs in either direction.
pub const DIRECTIONS: [&str; 3] = ["better", "worse", "different"];

pub fn path(state: &Path, config: &str) -> PathBuf {
    state.join(DIR).join(format!("{config}.json"))
}

pub fn read(state: &Path, config: &str) -> Result<Option<Value>> {
    let p = path(state, config);
    match std::fs::read_to_string(&p) {
        Ok(t) => Ok(Some(serde_json::from_str(&t).with_context(|| format!("parsing {}", p.display()))?)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", p.display())),
    }
}

/// What a preregistration states, before its sha256 and time are added.
pub struct Statement<'a> {
    pub config: &'a str,
    pub hypothesis: &'a str,
    pub direction: &'a str,
    pub headline: &'a str,
    pub protocol_id: &'a str,
    pub protocol_sha256: &'a str,
    pub compare_sha256: &'a str,
    pub compare: Value,
    /// For a config a tune chose: the tune, its trial count and its selection rule (`tune::chosen_summary`).
    pub tune: Option<Value>,
}

/// The preregistration document: the statement, its sha256 (of the canonical JSON of the statement) and `utc`.
pub fn document(s: &Statement, utc: &str) -> Result<Value> {
    if s.hypothesis.trim().is_empty() {
        bail!("--hypothesis is empty: state what the change should do, in a sentence");
    }
    if !DIRECTIONS.contains(&s.direction) {
        bail!("--direction {:?}: one of {}", s.direction, DIRECTIONS.join(", "));
    }
    let body = json!({
        "schema": SCHEMA, "config": s.config, "hypothesis": s.hypothesis.trim(), "direction": s.direction,
        "headline": s.headline, "protocol": {"id": s.protocol_id, "sha256": s.protocol_sha256},
        "compare": {"sha256": s.compare_sha256, "block": s.compare},
    });
    let mut body = body;
    if let Some(t) = &s.tune {
        body["tune"] = t.clone(); // only a tuned config has it, so earlier preregistrations keep their sha256
    }
    let sha = sha256_hex(serde_json::to_string(&body)?.as_bytes());
    let mut doc = body;
    doc["sha256"] = json!(sha);
    doc["frozen_utc"] = json!(utc);
    Ok(doc)
}

/// Writes `doc` for its config unless the config already had a test use or another preregistration. Returns the
/// document in place and whether this call wrote it. A new hypothesis fits a submission (`submit::MAX_STRING`), since
/// it cannot be shortened later; one already written stays valid.
pub fn write(state: &Path, entries: &[Entry], doc: Value) -> Result<(bool, Value)> {
    let config = doc["config"].as_str().context("the preregistration names no config")?.to_string();
    if let Some(first) = ledger::first_test(entries, &config) {
        bail!(
            "config {config} had its first test use at {} (run {}); a preregistration comes before it. Make a new \
             config for a preregistered comparison",
            first.utc,
            first.run_id
        );
    }
    if let Some(have) = read(state, &config)? {
        if have["sha256"] == doc["sha256"] {
            return Ok((false, have));
        }
        bail!(
            "config {config} is already preregistered ({}, sha256 {}, {}); a preregistration is not changed. Make a \
             new config for another hypothesis",
            path(state, &config).display(),
            have["sha256"].as_str().unwrap_or("?"),
            have["frozen_utc"].as_str().unwrap_or("?")
        );
    }
    let n = doc["hypothesis"].as_str().unwrap_or_default().chars().count();
    if n > MAX_STRING {
        bail!(
            "--hypothesis has {n} characters; the limit is {MAX_STRING}, the longest text `synaptext submit` packages, and \
             a preregistration cannot be changed later. Nothing was written: state it more briefly"
        );
    }
    let p = path(state, &config);
    std::fs::create_dir_all(p.parent().unwrap_or(state))?;
    std::fs::write(&p, serde_json::to_string_pretty(&doc)? + "\n")
        .with_context(|| format!("writing {}", p.display()))?;
    Ok((true, doc))
}

/// For `synaptext test` of a variant: the preregistration's sha256, after checking that it covers the config's current
/// [compare] block; None when the config has none.
pub fn for_test(state: &Path, config: &str, compare_sha: &str) -> Result<Option<String>> {
    let Some(p) = read(state, config)? else { return Ok(None) };
    if p["compare"]["sha256"].as_str() != Some(compare_sha) {
        bail!(
            "config {config}: its [compare] block is not the one preregistered in {} ({}); restore it, or make a new \
             config",
            path(state, config).display(),
            p["compare"]["block"]
        );
    }
    p["sha256"].as_str().map(|s| Some(s.to_string())).context("the preregistration has no sha256")
}

/// What `synaptext compare` reports: the preregistration and whether the ledger shows it in place at the config's first
/// test use. `headline` is the metric this comparison decides on.
pub fn status(state: &Path, entries: &[Entry], config: &str, headline: &str) -> Result<Value> {
    let Some(p) = read(state, config)? else {
        return Ok(json!({"state": "none"}));
    };
    let sha = p["sha256"].as_str().unwrap_or_default();
    let state_name = match ledger::first_test(entries, config) {
        None => "before_first_test_use",
        Some(e) if e.prereg_sha256.as_deref() == Some(sha) => "before_first_test_use",
        Some(_) => "after_first_test_use",
    };
    Ok(json!({
        "state": state_name, "sha256": sha, "frozen_utc": p["frozen_utc"], "hypothesis": p["hypothesis"],
        "direction": p["direction"], "headline": p["headline"],
        "headline_matches": p["headline"].as_str() == Some(headline),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn statement<'a>(hypothesis: &'a str, compare_sha: &'a str) -> Statement<'a> {
        Statement {
            config: "c",
            hypothesis,
            direction: "better",
            headline: "bleu1.torchmetrics_word@1",
            protocol_id: "p@1",
            protocol_sha256: "ps",
            compare_sha256: compare_sha,
            compare: json!({"against": "anchor"}),
            tune: None,
        }
    }

    fn test_use(prereg: Option<&str>) -> Entry {
        Entry {
            utc: "2026-12-12T00:00:00Z".into(),
            config: "c".into(),
            run_id: "r1".into(),
            kind: "variant".into(),
            anchor_key: "k".into(),
            split: "test".into(),
            prereg_sha256: prereg.map(String::from),
            tune: None,
        }
    }

    #[test]
    fn the_sha256_covers_the_statement_not_the_time() {
        let a = document(&statement("CTC helps", "s"), "t1").unwrap();
        let b = document(&statement("CTC helps", "s"), "t2").unwrap();
        assert_eq!(a["sha256"], b["sha256"]);
        assert_ne!(a["sha256"], document(&statement("CTC hurts", "s"), "t1").unwrap()["sha256"]);
        assert!(document(&statement(" ", "s"), "t").is_err());
        let mut s = statement("x", "s");
        s.direction = "up";
        assert!(format!("{:#}", document(&s, "t").unwrap_err()).contains("better, worse, different"));
    }

    /// A tuned config's preregistration states its tune, inside the sha256; an untuned one's is as before.
    #[test]
    fn a_tuned_config_preregisters_its_tune() {
        let plain = document(&statement("lr helps", "s"), "t").unwrap();
        assert!(plain.get("tune").is_none());
        let mut s = statement("lr helps", "s");
        s.tune = Some(json!({"name": "lr", "trials_started": 4, "chosen": 4}));
        let tuned = document(&s, "t").unwrap();
        assert_eq!(tuned["tune"]["trials_started"], 4);
        assert_ne!(tuned["sha256"], plain["sha256"]);
    }

    #[test]
    fn a_preregistration_is_written_once_and_never_changed() {
        let d = tempfile::tempdir().unwrap();
        let doc = document(&statement("CTC helps", "s"), "t1").unwrap();
        assert!(write(d.path(), &[], doc.clone()).unwrap().0);
        let (wrote, have) = write(d.path(), &[], document(&statement("CTC helps", "s"), "t2").unwrap()).unwrap();
        assert!(!wrote, "the same statement again changes nothing");
        assert_eq!(have["frozen_utc"], "t1");
        let e = write(d.path(), &[], document(&statement("CTC hurts", "s"), "t3").unwrap()).unwrap_err();
        assert!(format!("{e:#}").contains("already preregistered"), "{e:#}");
    }

    /// `synaptext submit` refuses a longer text, and by then the statement cannot be changed.
    #[test]
    fn a_hypothesis_longer_than_a_submission_takes_is_refused_before_it_is_written() {
        let d = tempfile::tempdir().unwrap();
        let long = "é".repeat(MAX_STRING + 1);
        let doc = document(&statement(&long, "s"), "t1").unwrap();
        let e = format!("{:#}", write(d.path(), &[], doc.clone()).unwrap_err());
        assert!(e.contains("has 501 characters") && e.contains("the limit is 500"), "{e}");
        assert!(read(d.path(), "c").unwrap().is_none(), "nothing is written");
        // one written before the limit stays valid, and stating it again changes nothing
        std::fs::create_dir_all(d.path().join(DIR)).unwrap();
        std::fs::write(path(d.path(), "c"), doc.to_string()).unwrap();
        assert!(!write(d.path(), &[], doc).unwrap().0);
        assert!(for_test(d.path(), "c", "s").unwrap().is_some());
        // characters, not bytes, and without the surrounding space
        let d = tempfile::tempdir().unwrap();
        let fits = format!(" {} \n", "é".repeat(MAX_STRING));
        assert!(write(d.path(), &[], document(&statement(&fits, "s"), "t").unwrap()).unwrap().0);
    }

    #[test]
    fn a_preregistration_after_the_first_test_use_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let doc = document(&statement("CTC helps", "s"), "t").unwrap();
        let e = write(d.path(), &[test_use(None)], doc).unwrap_err();
        assert!(format!("{e:#}").contains("had its first test use at 2026-12-12T00:00:00Z (run r1)"), "{e:#}");
        assert!(read(d.path(), "c").unwrap().is_none());
    }

    #[test]
    fn test_checks_the_compare_block_and_compare_reads_the_ledger() {
        let d = tempfile::tempdir().unwrap();
        let state = d.path();
        assert_eq!(for_test(state, "c", "s").unwrap(), None);
        assert_eq!(status(state, &[], "c", "h").unwrap(), json!({"state": "none"}));
        let (_, doc) = write(state, &[], document(&statement("CTC helps", "s"), "t").unwrap()).unwrap();
        let sha = doc["sha256"].as_str().unwrap();
        assert_eq!(for_test(state, "c", "s").unwrap().as_deref(), Some(sha));
        assert!(format!("{:#}", for_test(state, "c", "other").unwrap_err()).contains("not the one preregistered"));

        let head = "bleu1.torchmetrics_word@1";
        let s = status(state, &[], "c", head).unwrap();
        assert_eq!((s["state"].as_str(), s["headline_matches"].as_bool()), (Some("before_first_test_use"), Some(true)));
        let s = status(state, &[test_use(Some(sha))], "c", head).unwrap();
        assert_eq!(s["state"], "before_first_test_use");
        assert_eq!(s["hypothesis"], "CTC helps");
        // a first test use without the preregistration's sha256: the file was made (or replaced) after it
        let s = status(state, &[test_use(None), test_use(Some(sha))], "c", "wer.jiwer@1").unwrap();
        assert_eq!((s["state"].as_str(), s["headline_matches"].as_bool()), (Some("after_first_test_use"), Some(false)));
    }
}
