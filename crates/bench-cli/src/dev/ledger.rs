//! The test-use ledger and the frozen comparison choice (docs/design/dev-layer.md 3.9, "test use"): every `synaptext test` of a
//! project appends one line to `.bench/ledger.jsonl` before its evaluation starts, and a config's first test use
//! freezes its [compare] block in `.bench/frozen/<config>.json`. `synaptext compare` passes the counts to the comparison.
//! A line carries the config's preregistration sha256 when it had one (`prereg.rs`), so the ledger shows that the
//! preregistration came before the first test use.
//!
//! `synaptext tune` (`tune.rs`) appends one line per trial when the trial starts (`kind = "tune"`, `split = "val"`, with
//! a `tune` object). A trial that fails or is killed has its line all the same: it was a look at val. `tuning()` counts
//! them for compare and submit; test-use counts never include them.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;

pub const LEDGER: &str = "ledger.jsonl";
pub const FROZEN_DIR: &str = "frozen";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Entry {
    pub utc: String,
    /// The config name, or "anchor".
    pub config: String,
    pub run_id: String,
    /// "variant" or "anchor".
    pub kind: String,
    pub anchor_key: String,
    pub split: String,
    /// The sha256 of the config's preregistration when this test use started (`prereg.rs`); absent when it had none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prereg_sha256: Option<String>,
    /// A tuning trial's line (`kind = "tune"`): which tune and which trial.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tune: Option<TuneRef>,
}

/// The tune and trial a `kind = "tune"` line belongs to.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TuneRef {
    pub name: String,
    pub space_sha256: String,
    pub trial: u32,
    pub trials_in_space: u32,
}

pub const TUNE_KIND: &str = "tune";

/// Whether the ledger has the start line of trial `trial` of tune `name`.
pub fn trial_started(entries: &[Entry], name: &str, trial: u32) -> bool {
    entries.iter().any(|e| e.kind == TUNE_KIND && e.tune.as_ref().is_some_and(|t| t.name == name && t.trial == trial))
}

/// The tuning count compare shows and submit checks: the trials started on val in this project (every tune, failed
/// and killed trials included; a trial started again after a failure is one trial), how many configs the variant
/// stands for on val (its tune's trials across the project when it is a tuned config, else 1), and the anchor's 1.
pub fn tuning(entries: &[Entry], tuned: Option<&str>) -> Value {
    let mut trials = std::collections::BTreeSet::new();
    let mut attempts = 0usize;
    for t in entries.iter().filter(|e| e.kind == TUNE_KIND).filter_map(|e| e.tune.as_ref()) {
        attempts += 1;
        trials.insert((t.name.as_str(), t.trial));
    }
    let mut tunes: Vec<&str> = trials.iter().map(|(n, _)| *n).collect();
    tunes.dedup();
    json!({
        "tuned": tuned,
        "tunes": tunes,
        "trials": trials.len(),
        "attempts": attempts,
        "configs_on_val": {"variant": if tuned.is_some() { trials.len().max(1) } else { 1 }, "anchor": 1},
    })
}

/// The config's first test use, if any (the order of the ledger is the order of the uses).
pub fn first_test<'a>(entries: &'a [Entry], config: &str) -> Option<&'a Entry> {
    entries.iter().find(|e| e.split == "test" && e.kind == "variant" && e.config == config)
}

pub fn read(state: &Path) -> Result<Vec<Entry>> {
    let p = state.join(LEDGER);
    let text = match std::fs::read_to_string(&p) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(e).with_context(|| format!("reading {}", p.display())),
    };
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, l)| serde_json::from_str(l).with_context(|| format!("{} line {}", p.display(), i + 1)))
        .collect()
}

pub fn append(state: &Path, e: &Entry) -> Result<()> {
    std::fs::create_dir_all(state)?;
    let p = state.join(LEDGER);
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&p)
        .with_context(|| format!("opening {}", p.display()))?;
    writeln!(f, "{}", serde_json::to_string(e)?)?;
    Ok(())
}

/// The counts compare receives: test uses of this config, configs of the project with a test use, and test uses of
/// any config against this anchor. Anchor evaluations are not test uses of a config, and one run evaluated on test
/// again (a stage restarted after a preemption) is one use: entries count once per (config, run).
pub fn counts(entries: &[Entry], config: &str, anchor_key: &str) -> Value {
    let mut seen = std::collections::BTreeSet::new();
    let tests: Vec<&Entry> = entries
        .iter()
        .filter(|e| e.split == "test" && e.kind == "variant")
        .filter(|e| seen.insert((e.config.as_str(), e.run_id.as_str())))
        .collect();
    let mut configs: Vec<&str> = tests.iter().map(|e| e.config.as_str()).collect();
    configs.sort_unstable();
    configs.dedup();
    json!({
        "config": tests.iter().filter(|e| e.config == config).count(),
        "project": configs.len(),
        "against_this_anchor": tests.iter().filter(|e| e.anchor_key == anchor_key).count(),
    })
}

/// Freezes `sha` (the canonical [compare] block) for `config` at its first test use; refuses a different block later.
/// Returns true when this call froze it.
pub fn freeze(state: &Path, config: &str, sha: &str, block: &Value) -> Result<bool> {
    let dir = state.join(FROZEN_DIR);
    let p = dir.join(format!("{config}.json"));
    if let Ok(text) = std::fs::read_to_string(&p) {
        let have: Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", p.display()))?;
        if have["sha256"].as_str() != Some(sha) {
            bail!(
                "config {config}: its [compare] block was frozen at its first test use ({}: {}); it is now {}. Restore \
                 it, or make a new config for another comparison",
                p.display(),
                have["compare"],
                block
            );
        }
        return Ok(false);
    }
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        &p,
        serde_json::to_string_pretty(&json!({"config": config, "sha256": sha, "compare": block}))? + "\n",
    )?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(config: &str, kind: &str, key: &str, split: &str) -> Entry {
        run(config, kind, key, split, "r")
    }

    fn run(config: &str, kind: &str, key: &str, split: &str, run_id: &str) -> Entry {
        Entry {
            utc: "t".into(),
            config: config.into(),
            run_id: run_id.into(),
            kind: kind.into(),
            anchor_key: key.into(),
            split: split.into(),
            prereg_sha256: None,
            tune: None,
        }
    }

    #[test]
    fn counts_are_test_uses_of_variants() {
        let d = tempfile::tempdir().unwrap();
        assert!(read(d.path()).unwrap().is_empty());
        for x in [
            e("a", "variant", "k", "test"),
            run("a", "variant", "k", "test", "r2"),
            run("a", "variant", "k", "test", "r2"), // the same run's test, restarted: one use
            e("b", "variant", "k2", "test"),
            e("anchor", "anchor", "k", "test"),
            e("c", "variant", "k", "val"),
        ] {
            append(d.path(), &x).unwrap();
        }
        let all = read(d.path()).unwrap();
        assert_eq!(all.len(), 6);
        assert_eq!(counts(&all, "a", "k"), json!({"config": 2, "project": 2, "against_this_anchor": 2}));
        assert_eq!(counts(&all, "c", "k2"), json!({"config": 0, "project": 2, "against_this_anchor": 1}));
    }

    /// Every trial start is counted, failed and restarted ones too (a restart is the same trial); test counts are not.
    #[test]
    fn tuning_counts_every_trial_started_across_the_projects_tunes() {
        let t = |name: &str, trial: u32| Entry {
            tune: Some(TuneRef { name: name.into(), space_sha256: "s".into(), trial, trials_in_space: 3 }),
            ..run(&format!("base.{name}-t{trial:03}"), TUNE_KIND, "k1", "val", &format!("{name}-t{trial:03}"))
        };
        let all = vec![t("lr", 1), t("lr", 2), t("lr", 2), t("wd", 1), e("chosen", "variant", "k", "test")];
        assert!(trial_started(&all, "lr", 2) && !trial_started(&all, "lr", 3) && !trial_started(&all, "x", 1));
        let v = tuning(&all, Some("lr"));
        assert_eq!(
            (v["trials"].clone(), v["attempts"].clone(), v["tunes"].clone()),
            (json!(3), json!(4), json!(["lr", "wd"]))
        );
        assert_eq!(v["configs_on_val"], json!({"variant": 3, "anchor": 1}));
        assert_eq!(tuning(&all, None)["configs_on_val"], json!({"variant": 1, "anchor": 1}));
        assert_eq!(counts(&all, "chosen", "k"), json!({"config": 1, "project": 1, "against_this_anchor": 1}));
        let line = serde_json::to_string(&all[0]).unwrap();
        assert_eq!(serde_json::from_str::<Entry>(&line).unwrap(), all[0]);
        let old = r#"{"utc":"t","config":"a","run_id":"r","kind":"variant","anchor_key":"k","split":"test"}"#;
        assert_eq!(serde_json::from_str::<Entry>(old).unwrap().tune, None, "lines written before tune still read");
    }

    #[test]
    fn the_first_test_use_freezes_the_compare_block() {
        let d = tempfile::tempdir().unwrap();
        let b = json!({"against": "anchor"});
        assert!(freeze(d.path(), "a", "s1", &b).unwrap());
        assert!(!freeze(d.path(), "a", "s1", &b).unwrap());
        assert!(format!("{:#}", freeze(d.path(), "a", "s2", &json!({"against": "x"})).unwrap_err()).contains("frozen"));
        assert!(freeze(d.path(), "b", "s2", &b).unwrap(), "per config");
    }
}
