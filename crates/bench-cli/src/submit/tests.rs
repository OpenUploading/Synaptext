//! `synaptext submit` and the submission checks, on a synthetic dev run and audit record (no data, no Python), and on
//! the real M1a test records (job zen_nose_j6pyk8gbl8), which hold no data text.

use super::*;
use crate::dev::project::CompareChoice;
use std::io::Write as _;

const PID: &str = "zuco1-srnrtsr-disjoint@1";
const M1A_VARIANT: &str = include_str!("../../tests/fixtures/submit/m1a_variant_test_record.json");
const M1A_ANCHOR: &str = include_str!("../../tests/fixtures/submit/m1a_anchor_test_record.json");
// The test records of run 2 of the first M4 slice (job amiable_onion_ybybqhwk1r), as the job log carried them, unedited
const LIBRIBRAIN_VARIANT: &str = include_str!("../../tests/fixtures/submit/libribrain_speech_variant_test_record.json");
const LIBRIBRAIN_ANCHOR: &str = include_str!("../../tests/fixtures/submit/libribrain_speech_anchor_test_record.json");

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn gz(rows: &[Value]) -> Vec<u8> {
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    for r in rows {
        writeln!(e, "{}", serde_json::to_string(r).unwrap()).unwrap();
    }
    e.finish().unwrap()
}

fn rows() -> Vec<Value> {
    let mut v = Vec::new();
    for cell in ["ar_eeg", "ar_zero", "ar_shuffled"] {
        for seed in [312, 1312, 2312] {
            for (id, part) in [("u1", "ZAB"), ("u2", "ZDM")] {
                v.push(
                    json!({"id": id, "participant": part, "seed": seed, "cell": cell, "scores": {"b": [3, 5, 4, 6]}}),
                );
            }
        }
    }
    v
}

fn write(p: &Path, b: &[u8]) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, b).unwrap();
}

struct Fx {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    inputs: DevInputs,
    base: Manifest,
}

/// A packaged-ready dev run: variant and anchor test evaluations, resolved config, ledger, frozen block,
/// preregistration and a compare document, all consistent with pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml.
fn fixture() -> Fx {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    // the fixture root is a checkout for check_all: it needs the protocol the records name
    let proto = format!("{}/{PID}.toml", crate::protocol::DIR);
    write(&root.join(&proto), &std::fs::read(repo().join(&proto)).unwrap());
    let (p, psha, _) = resolve::load_protocol(&repo(), PID).unwrap();
    let units = gz(&rows());
    let resolved = br#"{"config": "cfg", "compare_sha256": "SHA"}"#.to_vec();
    let csha = resolve::compare_sha(&CompareChoice::default());
    let resolved = String::from_utf8(resolved).unwrap().replace("SHA", &csha).into_bytes();
    let rec = |kind: &str, run: &str| {
        json!({
            "kind": "dev", "family": "reading_eeg", "method": "wang_bart", "project": "p", "config": "cfg",
            "run_id": run, "split": "test", "seeds": [312, 1312, 2312], "smoke": false,
            "lineage": {"kind": kind, "base": {"method": "wang_bart", "upstream": "o/r@a07cf91", "upstream_tree": "t"},
                        "code": if kind == "variant" { json!({"fork": "fork", "commit": "c0ffee0123", "diff_sha256": sha256_hex(b"diff"),
                                                              "declared": [], "protected_paths_touched": [], "src": "/x/fork"}) } else { json!({}) },
                        "changed_knobs": {}, "anchor_key": "k",
                        "config": {"resolved_sha256": sha256_hex(&resolved), "compare_sha256": csha}},
            "method_env": {"lock_sha256": "e", "gpu": "A100"},
            "protocol": {"id": PID, "sha256": psha, "manifest_sha256": p.split.sha256, "labels_sha256": "l",
                         "held_out_unit": "sentence"},
            "attestation": {"level": "ids"}, "guards": {"ok": true, "failed": [], "checks": {}},
            "units": {"path": "units.jsonl.gz", "sha256": sha256_hex(&units), "n": rows().len()},
            "summary": {"ar_eeg": {}, "ar_zero": {}, "ar_shuffled": {}, "ar_noise": {}},
            "comparison": [],
        })
    };
    let v = root.join("project/records/cfg/r1/test");
    let a = root.join("runs/_dev/_anchors/k/a1/test");
    write(&v.join("record.json"), serde_json::to_string_pretty(&rec("variant", "r1")).unwrap().as_bytes());
    write(&v.join("units.jsonl.gz"), &units);
    write(&a.join("record.json"), serde_json::to_string_pretty(&rec("anchor", "a1")).unwrap().as_bytes());
    write(&a.join("units.jsonl.gz"), &units);
    write(&root.join("project/records/cfg/r1/resolved.json"), &resolved);
    let state = root.join("project/.bench");
    let doc = prereg::document(
        &prereg::Statement {
            config: "cfg",
            hypothesis: "a CTC loss helps",
            direction: "better",
            headline: "bleu1.torchmetrics_word@1",
            protocol_id: PID,
            protocol_sha256: &psha,
            compare_sha256: &csha,
            compare: serde_json::to_value(CompareChoice::default()).unwrap(),
            tune: None,
        },
        "2026-12-11T00:00:00Z",
    )
    .unwrap();
    prereg::write(&state, &[], doc.clone()).unwrap();
    ledger::append(
        &state,
        &ledger::Entry {
            utc: "2026-12-11T01:00:00Z".into(),
            config: "cfg".into(),
            run_id: "r1".into(),
            kind: "variant".into(),
            anchor_key: "k".into(),
            split: "test".into(),
            prereg_sha256: doc["sha256"].as_str().map(String::from),
            tune: None,
        },
    )
    .unwrap();
    ledger::freeze(&state, "cfg", &csha, &serde_json::to_value(CompareChoice::default()).unwrap()).unwrap();
    let compare = json!({
        "request": {"variant": ".", "against": "anchor", "protocol": {"id": PID, "sha256": psha}, "rng_seed": 0},
        "result": {
            "ok": true, "schema": 1, "verdict": "no_detectable_difference", "exit_code": 0, "split": "test",
            "exploratory": false, "test_use": {"config": 1, "project": 1, "against_this_anchor": 1},
            "protocol": {"id": PID, "sha256": psha}, "rule": {"headline": "bleu1.torchmetrics_word@1", "alpha": 0.05},
            "arms": {"variant": {"run_id": "r1", "gpu": "NVIDIA A100 80GB"}, "against": {"run_id": "a1"}},
            "seeds": [312, 1312, 2312], "n_units": 2, "n_participants": 2,
            "metrics": {
                "bleu1.torchmetrics_word@1": {"primary": true, "headline": true, "cell": "ar_eeg", "variant": 0.0812,
                    "against": 0.0740, "diff": 0.0072, "diff_seed_sd": {"variant": 0.011, "against": 0.0109},
                    "p_raw": 0.21, "p_holm": 0.21},
                "wer.jiwer@1": {"primary": false, "cell": "ar_eeg", "variant": 1.01, "against": 1.025, "diff": -0.015,
                    "diff_seed_sd": {"variant": 0.02, "against": 0.028}, "p_raw": 0.4}},
            "did": {"zero": {"variant_real_minus_ctrl": 0.012, "against_real_minus_ctrl": 0.0058, "diff": 0.0062, "p": 0.18}},
            "per_participant": {"k": 0, "n": 2, "k_better": 0, "k_worse": 0},
            "cells": {"ar_eeg": {"in_verdict": true, "metrics": {}},
                      "ar_zero": {"in_verdict": false, "in_did": true, "metrics": {"bleu1.torchmetrics_word@1":
                          {"variant": 0.0692, "variant_sd": 0.004, "against": 0.0682, "against_sd": 0.005, "diff": 0.001}}}},
            "teacher_forced": {}, "nulls": {"variant": null, "against": null},
        },
        "preregistration": {"state": "before_first_test_use", "sha256": doc["sha256"], "hypothesis": "a CTC loss helps",
                            "direction": "better", "headline": "bleu1.torchmetrics_word@1"},
    });
    let inputs = DevInputs {
        eval_dir: v,
        record: rec("variant", "r1"),
        anchor_dir: a,
        resolved: root.join("project/records/cfg/r1/resolved.json"),
        compare,
        state,
        project: "p".into(),
        project_remote: Some("https://example.org/me/project.git".into()),
        project_commit: Some("abcdef0123456".into()),
        fork_remote: Some("https://example.org/me/fork.git".into()),
        patch: None,
    };
    let base = Manifest {
        schema: SCHEMA.into(),
        kind: String::new(),
        family: "reading_eeg".into(),
        slug: "ctc-loss".into(),
        title: "CTC auxiliary loss".into(),
        licence: "CC-BY-4.0".into(),
        created_utc: "2026-12-11T02:00:00Z".into(),
        tier: "submitted".into(),
        synaptext_version: "0.0.0".into(),
        submitter: Some("someone".into()),
        bench_commit: Some("5415f72aaaa".into()),
        notes: None,
        protocol: None,
        code: None,
        audit: None,
    };
    Fx { _tmp: tmp, root, inputs, base }
}

fn packaged() -> (Fx, PathBuf) {
    let fx = fixture();
    let out = fx.root.join("results/submissions/reading_eeg/ctc-loss");
    package_dev(&repo(), &fx.inputs, &fx.base, &out).unwrap();
    (fx, out)
}

/// Rewrites `rel` with `f`, then SHA256SUMS, so only the change itself is judged.
fn tamper(dir: &Path, rel: &str, f: impl FnOnce(Vec<u8>) -> Vec<u8>) {
    let p = dir.join(rel);
    let b = f(std::fs::read(&p).unwrap_or_default());
    write(&p, &b);
    resum(dir);
}

fn resum(dir: &Path) {
    let mut s = String::new();
    for f in listed(dir).unwrap().into_iter().filter(|f| f != SUMS) {
        s.push_str(&format!("{}  {f}\n", sha256_hex(&std::fs::read(dir.join(&f)).unwrap())));
    }
    std::fs::write(dir.join(SUMS), s).unwrap();
}

fn json_edit(dir: &Path, rel: &str, f: impl FnOnce(&mut Value)) {
    tamper(dir, rel, |b| {
        let mut v: Value = serde_json::from_slice(&b).unwrap();
        f(&mut v);
        serde_json::to_vec_pretty(&v).unwrap()
    });
}

fn has(problems: &[String], needle: &str) -> bool {
    problems.iter().any(|p| p.contains(needle))
}

#[test]
fn a_dev_run_is_packaged_with_every_file_and_passes_the_check() {
    let (fx, out) = packaged();
    let files = listed(&out).unwrap();
    for f in DEV_FILES.iter().chain([&PREREG, &SUMS]) {
        assert!(files.iter().any(|x| x == f), "{f} in {files:?}");
    }
    assert!(!files.iter().any(|x| x == FORK_PATCH));
    assert_eq!(validate(&repo(), &out, Some(("reading_eeg", "ctc-loss"))), Vec::<String>::new());
    assert_eq!(check_all(&fx.root), Vec::<String>::new());
    let m: Manifest = toml::from_str(&std::fs::read_to_string(out.join(MANIFEST)).unwrap()).unwrap();
    let c = m.code.unwrap();
    assert_eq!((c.run_id.as_str(), c.anchor_run_id.as_str(), c.fork_head.as_deref()), ("r1", "a1", Some("c0ffee0123")));
    assert!(c.preregistered && !c.fork_patch);
    assert_eq!(m.protocol.unwrap().id, PID);
    // the record and the sidecars are copied byte for byte
    assert_eq!(
        std::fs::read(out.join("units.jsonl.gz")).unwrap(),
        std::fs::read(fx.inputs.eval_dir.join("units.jsonl.gz")).unwrap()
    );
    assert!(std::fs::read_to_string(out.join(CHECKLIST)).unwrap().contains("## Self-reported"));
}

#[test]
fn a_dev_run_without_controls_ledger_anchor_or_frozen_block_is_refused_and_nothing_is_written() {
    type Break = Box<dyn Fn(&mut Fx)>;
    let cases: Vec<(&str, Break)> = vec![
        (
            "required control zero",
            Box::new(|fx| {
                fx.inputs.record["summary"].as_object_mut().unwrap().remove("ar_zero");
            }),
        ),
        ("seed(s)", Box::new(|fx| fx.inputs.record["seeds"] = json!([312]))),
        ("guards failed", Box::new(|fx| fx.inputs.record["guards"] = json!({"ok": false, "failed": ["text_overlap"]}))),
        ("smoke run", Box::new(|fx| fx.inputs.record["smoke"] = json!(true))),
        ("evaluation; submit the test evaluation", Box::new(|fx| fx.inputs.record["split"] = json!("val"))),
        ("has changed since the run", Box::new(|fx| fx.inputs.record["protocol"]["sha256"] = json!("old"))),
        ("attestation", Box::new(|fx| fx.inputs.record["attestation"]["level"] = json!("counts"))),
        (
            "without a declaration",
            Box::new(|fx| fx.inputs.record["lineage"]["code"]["protected_paths_touched"] = json!(["eval_decoding.py"])),
        ),
        ("ledger has no test use", Box::new(|fx| std::fs::write(fx.inputs.state.join(ledger::LEDGER), "").unwrap())),
        (
            "frozen at the first test use",
            Box::new(|fx| std::fs::remove_dir_all(fx.inputs.state.join(ledger::FROZEN_DIR)).unwrap()),
        ),
        (
            "not an anchor",
            Box::new(|fx| {
                let p = fx.inputs.anchor_dir.join("record.json");
                let mut v: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
                v["lineage"]["kind"] = json!("variant");
                std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
            }),
        ),
        (
            "anchor's per-unit sidecar",
            Box::new(|fx| std::fs::remove_file(fx.inputs.anchor_dir.join("units.jsonl.gz")).unwrap()),
        ),
        ("per-unit sidecar", Box::new(|fx| std::fs::remove_file(fx.inputs.eval_dir.join("units.jsonl.gz")).unwrap())),
        ("evidence is invalid", Box::new(|fx| fx.inputs.compare["result"]["exit_code"] = json!(5))),
    ];
    for (want, break_it) in cases {
        let mut fx = fixture();
        break_it(&mut fx);
        let out = fx.root.join("results/submissions/reading_eeg/ctc-loss");
        let e = package_dev(&repo(), &fx.inputs, &fx.base, &out).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
        assert!(!out.exists(), "{want}: nothing is written");
    }
}

#[test]
fn the_check_catches_tampering_extra_files_and_data_text() {
    type Break = Box<dyn Fn(&Path)>;
    let cases: Vec<(&str, Break)> = vec![
        ("sha256 is not the one in SHA256SUMS", Box::new(|d| std::fs::write(d.join("ledger.jsonl"), "x\n").unwrap())),
        ("not listed in SHA256SUMS", Box::new(|d| std::fs::write(d.join("notes.txt"), "x").unwrap())),
        ("not a file a dev submission holds", Box::new(|d| tamper(d, "predictions.jsonl", |_| b"{}\n".to_vec()))),
        (
            "compare.json: missing",
            Box::new(|d| {
                std::fs::remove_file(d.join("compare.json")).unwrap();
                resum(d);
            }),
        ),
        (
            "a data-text key holds text",
            Box::new(|d| json_edit(d, "compare.json", |v| v["predictions"] = json!(["a sentence"]))),
        ),
        (
            "a string of 600 characters",
            Box::new(|d| json_edit(d, "resolved.json", |v| v["description"] = json!("w ".repeat(300)))),
        ),
        (
            "keys",
            Box::new(|d| {
                let mut r = rows();
                r[0]["text"] = json!("a sentence");
                let b = gz(&r);
                json_edit(d, "record.json", |v| v["units"]["sha256"] = json!(sha256_hex(&b)));
                tamper(d, "units.jsonl.gz", |_| b);
            }),
        ),
        (
            "CHECKLIST.md is not the one",
            Box::new(|d| {
                tamper(d, CHECKLIST, |mut b| {
                    b.extend_from_slice(b"- [x] trust me\n");
                    b
                })
            }),
        ),
        (
            "tier",
            Box::new(|d| {
                tamper(d, MANIFEST, |b| {
                    String::from_utf8(b).unwrap().replace("\"submitted\"", "\"verified\"").into_bytes()
                })
            }),
        ),
        (
            "no licence declared",
            Box::new(|d| {
                tamper(d, MANIFEST, |b| String::from_utf8(b).unwrap().replace("\"CC-BY-4.0\"", "\" \"").into_bytes())
            }),
        ),
        ("test_use", Box::new(|d| json_edit(d, "compare.json", |v| v["result"]["test_use"]["config"] = json!(0)))),
        (
            "its arms",
            Box::new(|d| json_edit(d, "compare.json", |v| v["result"]["arms"]["against"]["run_id"] = json!("other"))),
        ),
        (
            "differs from record.json's",
            Box::new(|d| json_edit(d, "anchor/record.json", |v| v["seeds"] = json!([1, 2, 3]))),
        ),
        ("not the [compare] block", Box::new(|d| json_edit(d, FROZEN, |v| v["sha256"] = json!("other")))),
        (
            "its sha256 is not the sha256 of its statement",
            Box::new(|d| json_edit(d, PREREG, |v| v["hypothesis"] = json!("changed later"))),
        ),
        (
            "resolved_sha256",
            Box::new(|d| {
                tamper(d, "resolved.json", |mut b| {
                    b.push(b'\n');
                    b
                })
            }),
        ),
        (
            "is not its directory",
            Box::new(|d| {
                tamper(d, MANIFEST, |b| {
                    String::from_utf8(b).unwrap().replace("slug = \"ctc-loss\"", "slug = \"other\"").into_bytes()
                })
            }),
        ),
    ];
    for (want, break_it) in cases {
        let (_fx, out) = packaged();
        break_it(&out);
        let p = validate(&repo(), &out, Some(("reading_eeg", "ctc-loss")));
        assert!(has(&p, want), "{want}: {p:?}");
    }
}

#[test]
fn a_preregistration_written_after_the_first_test_use_is_shown_as_such() {
    let (_fx, out) = packaged();
    // the ledger line of the first test use carries no preregistration: it came after
    tamper(&out, "ledger.jsonl", |b| {
        let mut e: ledger::Entry = serde_json::from_slice(b.split(|c| *c == b'\n').next().unwrap()).unwrap();
        e.prereg_sha256 = None;
        (serde_json::to_string(&e).unwrap() + "\n").into_bytes()
    });
    let p = validate(&repo(), &out, Some(("reading_eeg", "ctc-loss")));
    assert!(has(&p, "preregistration state is not \"after_first_test_use\""), "{p:?}");
    json_edit(&out, "compare.json", |v| v["preregistration"]["state"] = json!("after_first_test_use"));
    assert_eq!(validate(&repo(), &out, Some(("reading_eeg", "ctc-loss"))), Vec::<String>::new());
}

/// A knobs-only run (a tuned config, say) names its code directory, the bench's patched worktree, but has no fork:
/// packaging inspects no fork for it (X6b's job stopped at `fork::inspect` of that worktree).
#[test]
fn a_run_without_a_fork_is_not_inspected_as_one() {
    let knobs_only = json!({"lineage": {"code": {"fork": null, "src": "/bench/upstream/_patched/x", "commit": "abc"}}});
    assert_eq!(fork_src(&knobs_only), None);
    assert_eq!(fork_src(&json!({"lineage": {"code": {"src": "/bench/upstream/_patched/x"}}})), None);
    let forked = json!({"lineage": {"code": {"fork": "fork", "src": "/x/fork"}}});
    assert_eq!(fork_src(&forked), Some(PathBuf::from("/x/fork")));
}

#[test]
fn a_fork_patch_must_be_the_recorded_diff() {
    let mut fx = fixture();
    fx.inputs.patch = Some(b"not the diff".to_vec());
    let out = fx.root.join("s/reading_eeg/ctc-loss");
    let e = package_dev(&repo(), &fx.inputs, &fx.base, &out).unwrap_err().to_string();
    assert!(e.contains("fork.patch: sha256 is not the record's diff_sha256"), "{e}");
    assert!(!out.exists());
    fx.inputs.patch = Some(b"diff".to_vec());
    package_dev(&repo(), &fx.inputs, &fx.base, &out).unwrap();
    assert!(out.join(FORK_PATCH).is_file());
}

/// A clone made with a token keeps it in its `origin` URL; submit copied that URL into submission.toml and the pages.
#[test]
fn a_remote_is_packaged_without_its_credentials() {
    for (url, public) in [
        ("https://me:tok3n@example.org/me/fork.git", "https://example.org/me/fork.git"),
        ("https://tok3n@example.org/me/fork.git", "https://example.org/me/fork.git"),
        ("HTTP://me:tok3n@example.org:8080/me/fork", "HTTP://example.org:8080/me/fork"),
        ("https://me:p@ss@example.org", "https://example.org"),
        ("https://example.org/@me/fork.git", "https://example.org/@me/fork.git"),
        ("git@example.org:me/fork.git", "git@example.org:me/fork.git"),
        ("ssh://git@example.org/me/fork.git", "ssh://git@example.org/me/fork.git"),
        ("/srv/git/fork.git", "/srv/git/fork.git"),
    ] {
        assert_eq!(public_remote(url), public);
    }
    let mut fx = fixture();
    fx.inputs.fork_remote = Some("https://me:tok3n@example.org/me/fork.git".into());
    fx.inputs.project_remote = Some("https://tok3n@example.org/me/project.git".into());
    let out = fx.root.join("results/submissions/reading_eeg/ctc-loss");
    let c = package_dev(&repo(), &fx.inputs, &fx.base, &out).unwrap().code.unwrap();
    assert_eq!(c.fork_remote.as_deref(), Some("https://example.org/me/fork.git"));
    assert_eq!(c.project_remote.as_deref(), Some("https://example.org/me/project.git"));
    for f in [MANIFEST, CHECKLIST] {
        assert!(!std::fs::read_to_string(out.join(f)).unwrap().contains("tok3n"), "{f}");
    }

    // one written by hand, or by an older version, is refused without printing the password
    let toml = std::fs::read_to_string(out.join(MANIFEST)).unwrap();
    for (k, url) in
        [("fork_remote", "https://example.org/me/fork.git"), ("project_remote", "https://example.org/me/project.git")]
    {
        tamper(&out, MANIFEST, |_| toml.replace(url, &url.replace("//", "//me:tok3n@")).into_bytes());
        let p = validate(&repo(), &out, Some(("reading_eeg", "ctc-loss")));
        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].starts_with(&format!("code.{k}: the URL holds a password")) && !p[0].contains("tok3n"), "{p:?}");
    }
    // an ssh remote with a password cannot be fetched without it, so it is refused, not cut
    let mut fx = fixture();
    fx.inputs.fork_remote = Some("ssh://me:tok3n@example.org/me/fork.git".into());
    let out = fx.root.join("s/reading_eeg/ctc-loss");
    let e = format!("{:#}", package_dev(&repo(), &fx.inputs, &fx.base, &out).unwrap_err());
    assert!(e.contains("code.fork_remote: the URL holds a password") && !e.contains("tok3n"), "{e}");
    assert!(!out.exists());
}

#[test]
fn the_submissions_tree_holds_family_dirs_and_a_readme_only() {
    let (fx, _out) = packaged();
    std::fs::write(fx.root.join("results/submissions/README.md"), "how").unwrap();
    assert!(check_all(&fx.root).is_empty());
    std::fs::write(fx.root.join("results/submissions/stray.json"), "{}").unwrap();
    std::fs::write(fx.root.join("results/submissions/reading_eeg/loose.json"), "{}").unwrap();
    let p = check_all(&fx.root);
    assert!(has(&p, "results/submissions/stray.json: only family directories"), "{p:?}");
    assert!(has(&p, "results/submissions/reading_eeg/loose.json: only submission directories"), "{p:?}");
}

fn audit_record() -> Value {
    json!({
        "kind": "audit", "family": "audit", "method": "my-decoder", "run_id": "20261211T000000Z-audit",
        "mode": "files", "task": "generation", "metric": "bleu1", "held_out_unit": "participant", "dataset": "my data",
        "n": {"test_items": 120, "seeds": 2}, "chance": {"null_mean": 0.051},
        "inputs": {"predictions": {"path": "/home/me/secret/preds.csv", "sha256": "ab"}},
        "summary": {"real": {"value": 0.112},
                    "null": {"kind": "pairing", "within": "participant", "mean": 0.05, "q05": 0.045, "q95": 0.056, "p": 0.001},
                    "controls": {"noise": {"value": 0.071, "swap_p": 0.004, "file": "/home/me/secret/noise.csv"}}},
        "split_leakage": {"n_folds": 1, "n_test_rows": 120, "held_out_unit": "participant",
                          "per_unit": {"participant": {"test_rows_affected": 0, "examples": []},
                                       "text": {"test_rows_affected": 3, "examples": ["a sentence from the data"]}}},
        "checks": [
            {"id": "split_leakage", "status": "pass", "required": true, "reason": "no participant in both"},
            {"id": "sentence_overlap", "status": "warn", "required": false, "reason": "3 rows",
             "detail": {"examples": ["a sentence from the data"]}},
            {"id": "permutation_null", "status": "pass", "required": true, "reason": "p 0.001"},
            {"id": "control_noise", "status": "pass", "required": true, "reason": "real beats it"},
        ],
        "verdict": "pass",
    })
}

fn audit_base(fx_root: &Path) -> (Manifest, PathBuf) {
    let mut m = fixture().base;
    m.family = "audit".into();
    m.slug = "my-decoder".into();
    m.title = "My decoder, audited".into();
    (m, fx_root.join("results/submissions/audit/my-decoder"))
}

#[test]
fn an_audit_record_is_packaged_with_its_text_examples_and_paths_removed() {
    let tmp = tempfile::tempdir().unwrap();
    let rec = audit_record();
    let src = serde_json::to_vec(&rec).unwrap();
    let (base, out) = audit_base(tmp.path());
    let m = package_audit(&repo(), &rec, &src, &base, &out).unwrap();
    let a = m.audit.unwrap();
    assert_eq!(a.source_sha256, sha256_hex(&src));
    assert_eq!(
        a.redacted,
        vec![
            "/split_leakage/per_unit/text/examples",
            "/checks/1/detail/examples",
            "/inputs/predictions/path",
            "/summary/controls/noise/file"
        ]
    );
    let text = std::fs::read_to_string(out.join("record.json")).unwrap();
    assert!(!text.contains("a sentence from the data") && !text.contains("/home/me"), "{text}");
    assert!(text.contains("\"preds.csv\""));
    assert_eq!(listed(&out).unwrap(), vec![CHECKLIST, SUMS, "record.json", MANIFEST]);
    assert!(check_all(tmp.path()).is_empty(), "{:?}", check_all(tmp.path()));
    // text put back is caught
    json_edit(&out, "record.json", |v| v["split_leakage"]["per_unit"]["text"]["examples"] = json!(["a sentence"]));
    assert!(has(&validate(&repo(), &out, None), "text examples or local paths are left"));
}

#[test]
fn an_audit_record_without_leakage_null_or_control_is_refused() {
    for (id, want) in [
        ("split_leakage", "split_leakage check did not run"),
        ("permutation_null", "permutation_null check did not run"),
        ("control_noise", "no input control was run"),
    ] {
        let tmp = tempfile::tempdir().unwrap();
        let mut rec = audit_record();
        for c in rec["checks"].as_array_mut().unwrap() {
            if c["id"] == json!(id) {
                c["status"] = json!("skipped");
            }
        }
        let (base, out) = audit_base(tmp.path());
        let e = package_audit(&repo(), &rec, b"{}", &base, &out).unwrap_err().to_string();
        assert!(e.contains(want), "{want}: {e}");
        assert!(!out.exists());
    }
    let tmp = tempfile::tempdir().unwrap();
    let (base, out) = audit_base(tmp.path());
    let e = package_audit(&repo(), &json!({"kind": "dev"}), b"{}", &base, &out).unwrap_err().to_string();
    assert!(e.contains("not an audit record"), "{e}");
}

/// The record `synaptext audit --example generation-teacher-forcing` wrote. Like every generation audit with a noise or
/// zero control it has no `input_controls` check: the audit lists that one only when both controls are missing.
const GENERATION_AUDIT: &str = include_str!("../../tests/fixtures/audit_export/generation_teacher_forcing.json");

#[test]
fn a_real_generation_audit_is_packaged_and_needs_a_noise_or_zero_control() {
    let rec: Value = serde_json::from_str(GENERATION_AUDIT).unwrap();
    assert!(rec["checks"].as_array().unwrap().iter().all(|c| c["id"] != json!("input_controls")));
    let tmp = tempfile::tempdir().unwrap();
    let (base, out) = audit_base(tmp.path());
    package_audit(&repo(), &rec, GENERATION_AUDIT.as_bytes(), &base, &out).unwrap();
    assert_eq!(check_all(tmp.path()), Vec::<String>::new());

    // with the shuffled-input control alone the audit itself skips `input_controls`, and the record is refused
    let mut shuffled = rec.clone();
    let checks = shuffled["checks"].as_array_mut().unwrap();
    checks.retain(|c| c["id"] != json!("control_noise") && c["id"] != json!("control_zero"));
    checks.push(json!({"id": "input_controls", "status": "skipped", "required": true, "reason": "needs a control"}));
    for c in GENERATION_CONTROLS {
        shuffled["summary"]["controls"].as_object_mut().unwrap().remove(c);
    }
    assert_eq!(audit_refusals(&shuffled), ["generation: no noise or zero control was run"]);
    // the other tasks take any of the controls
    shuffled["task"] = json!("classification");
    assert_eq!(audit_refusals(&shuffled), Vec::<String>::new());
}

#[test]
fn the_m1a_test_records_hold_no_data_text_and_lack_only_their_sidecar() {
    for text in [M1A_VARIANT, M1A_ANCHOR] {
        let v: Value = serde_json::from_str(text).unwrap();
        let mut p = Vec::new();
        text_problems(&v, "", &mut |x| p.push(x));
        assert!(p.is_empty(), "{p:?}");
    }
    let tmp = tempfile::tempdir().unwrap();
    let v: Value = serde_json::from_str(M1A_VARIANT).unwrap();
    let why = dev_refusals(&repo(), &v, tmp.path());
    assert_eq!(why.len(), 1, "{why:?}");
    assert!(why[0].contains("per-unit sidecar") && why[0].contains("is missing"), "{why:?}");
    let a: Value = serde_json::from_str(M1A_ANCHOR).unwrap();
    assert!(has(&dev_refusals(&repo(), &a, tmp.path()), "not a variant run"));
}

/// Seen in run 3 of the first M4 slice (docs/design/dev-layer.md, section 6):
/// submit looked up a classify protocol's controls as `ar_noise` and `ar_shuffled` and refused a
/// LibriBrain run whose record names them `cls_noise` and `cls_shuffled`. The cells come from the protocol's prefix.
#[test]
fn the_libribrain_test_records_name_their_controls_by_the_protocols_prefix() {
    for text in [LIBRIBRAIN_VARIANT, LIBRIBRAIN_ANCHOR] {
        let v: Value = serde_json::from_str(text).unwrap();
        let mut p = Vec::new();
        text_problems(&v, "", &mut |x| p.push(x));
        assert!(p.is_empty(), "{p:?}");
    }
    let tmp = tempfile::tempdir().unwrap();
    let v: Value = serde_json::from_str(LIBRIBRAIN_VARIANT).unwrap();
    let why = dev_refusals(&repo(), &v, tmp.path());
    assert_eq!(why.len(), 1, "{why:?}");
    assert!(why[0].contains("per-unit sidecar") && why[0].contains("is missing"), "{why:?}");
    let mut gone = v.clone();
    gone["summary"].as_object_mut().unwrap().remove("cls_noise");
    let why = dev_refusals(&repo(), &gone, tmp.path());
    assert!(has(&why, "the required control noise has no cell cls_noise"), "{why:?}");
    let a: Value = serde_json::from_str(LIBRIBRAIN_ANCHOR).unwrap();
    assert!(has(&dev_refusals(&repo(), &a, tmp.path()), "not a variant run"));
}

#[test]
fn sidecar_rows_hold_ids_and_numeric_scores_only() {
    assert_eq!(sidecar_rows(&gz(&rows())), Ok(rows().len()));
    let mut r = rows();
    r[2]["scores"]["b"] = json!(["three"]);
    assert!(sidecar_rows(&gz(&r)).unwrap_err().contains("scores.b"));
    let mut r = rows();
    r[1]["id"] = json!("w ".repeat(150));
    assert!(sidecar_rows(&gz(&r)).unwrap_err().contains("id is not a short string"));
}

#[test]
fn slugs_are_made_from_the_run_or_checked() {
    assert_eq!(
        slug_or_default(None, "wang_bart_zuco1-srnrtsr-disjoint-1-20261211T073150Z-dev").unwrap(),
        "wang-bart-zuco1-srnrtsr-disjoint-1-20261211t073150z-dev"
    );
    assert!(slug_or_default(Some("Bad Slug"), "x").is_err());
    assert!(slug_ok("ctc-loss") && !slug_ok("-x") && !slug_ok("x_y") && !slug_ok(""));
}

/// The name of the --out directory did not reach submission.toml: without --slug the slug came from the run, and
/// `synaptext check` then refused the directory that submit had just written.
#[test]
fn an_out_directory_in_the_submissions_tree_is_the_family_and_slug() {
    let t = tempfile::tempdir().unwrap();
    let root = std::fs::canonicalize(t.path()).unwrap().join("bench");
    write(&root.join("pipeline/experiments.toml"), b"");
    let tree = root.join(DIR);
    assert_eq!(place_problem(&tree.join("reading_eeg/ctc-loss"), "reading_eeg", "ctc-loss"), None);
    assert_eq!(place_problem(&tree.join("reading_eeg/ctc-loss/"), "reading_eeg", "ctc-loss"), None);
    for (dir, family, slug) in [
        ("reading_eeg/ctc-loss", "reading_eeg", "cfg-20261211t000000z-dev"), // no --slug
        ("reading_eeg/my-audit", "audit", "my-audit"),                       // an audit without --family
        ("ctc-loss", "reading_eeg", "ctc-loss"),
        ("reading_eeg/ctc-loss/v2", "reading_eeg", "ctc-loss"),
        ("", "reading_eeg", "ctc-loss"),
    ] {
        let e = place_problem(&tree.join(dir), family, slug).unwrap_or_else(|| panic!("{dir}: accepted"));
        assert!(e.contains(&format!("{DIR}/{family}/{slug}")) && e.contains("--slug") && e.contains("--family"), "{e}");
    }
    // a relative --out is the one the user typed in their fork
    let rel = crate::paths::relative(&tree.join("reading_eeg/ctc-loss"));
    assert_eq!(place_problem(&rel, "reading_eeg", "ctc-loss"), None);
    assert!(place_problem(&rel, "reading_eeg", "other").is_some());
    // outside the tree the directory's name is free
    for free in [root.join("submission/x"), root.join("results/x"), t.path().join("anywhere")] {
        assert_eq!(place_problem(&free, "reading_eeg", "ctc-loss"), None, "{}", free.display());
    }
}

// --------------------------------------------------------------------------------------------------------- pages

#[test]
fn the_pages_show_measured_values_with_controls_and_the_fork_and_no_outcome_label() {
    let (fx, _out) = packaged();
    let rec = audit_record();
    let (base, _) = audit_base(&fx.root);
    package_audit(&repo(), &rec, b"{}", &base, &fx.root.join("results/submissions/audit/my-decoder")).unwrap();
    let entries = load_all(&fx.root);
    assert_eq!(
        entries.iter().map(|e| e.rel.as_str()).collect::<Vec<_>>(),
        ["results/submissions/reading_eeg/ctc-loss", "results/submissions/audit/my-decoder"]
    );
    let md = pages::markdown(&entries);
    assert!(md.starts_with("\n## Community results\n"), "{md}");
    for want in [
        "### CTC auxiliary loss",
        "[files](results/submissions/reading_eeg/ctc-loss/)",
        "fork https://example.org/me/fork.git at c0ffee0 (diff sha256 ",
        "Protocol zuco1-srnrtsr-disjoint@1 · held-out unit: sentence · 2 units, 2 participants · seeds 312, 1312, 2312",
        "Preregistered before the first test use: \"a CTC loss helps\" (expected direction: better",
        "Test uses: this config 1, configs of the project 1, against this anchor 1",
        "| bleu1.torchmetrics_word@1, ar_eeg (headline) | 8.12 ± 1.10 | 7.40 ± 1.09 | +0.72 | 0.210 (Holm) |",
        "| control ar_zero, bleu1.torchmetrics_word@1 | 6.92 ± 0.40 | 6.82 ± 0.50 | +0.10 |  |",
        "| real minus zero, bleu1.torchmetrics_word@1 (difference in differences) | +1.20 | +0.58 | +0.62 | 0.180 (one-sided) |",
        "Submitted by someone on 2026-12-11 · licence CC-BY-4.0 (declared) · tier submitted",
        "### My decoder, audited",
        "| bleu1, real input (mean over seeds) | 0.1120 |  |",
        "| pairing null within participant: mean (5th to 95th percentile) | 0.0500 (0.0450 to 0.0560) | 0.001 |",
        "| control noise | 0.0710 | 0.004 (real against control, swap test) |",
        "| test rows whose participant is in that fold's training set | 0 of 120 |  |",
    ] {
        assert!(md.contains(want), "{want}\n{md}");
    }
    for never in ["no_detectable_difference", "verdict", "published", "tolerance", "outside"] {
        assert!(!md.to_lowercase().contains(never), "{never}\n{md}");
    }
    let html = pages::board_html(&entries, "https://example.org/repo/tree/abc", "abcdef0123");
    assert!(html.contains("<h1>Community results</h1>"));
    assert!(html.contains("id=\"community-reading_eeg-ctc-loss\""));
    assert!(
        html.contains("href=\"https://example.org/repo/tree/abc/results/submissions/reading_eeg/ctc-loss\">files</a>")
    );
    assert!(html.contains(
        "Cite as: Synaptext community submission results/submissions/reading_eeg/ctc-loss, at commit abcdef0."
    ));
    assert!(!html.contains("no_detectable_difference"));
    assert!(pages::link_html(&entries).contains("<a href=\"community.html\">The community board: 2 submissions</a>"));
    assert!(pages::markdown(&[]).contains("No community results yet."));
    assert!(!md.contains("more than 5 test evaluations"));
    let mut many = entries[0].clone();
    many.compare.as_mut().unwrap()["result"]["test_use"]["config"] = json!(6);
    assert!(pages::markdown(&[many]).contains("against this anchor 1 (more than 5 test evaluations of this config)"));
}

/// The board's overview: one row per submission, in load_all's order (never by value), with the measured value and
/// the controls the bench shows for its own runs, the tier, the preregistration, the test uses and the credit.
#[test]
fn the_board_has_one_unranked_row_per_submission_with_its_controls_and_credit() {
    let (fx, _out) = packaged();
    let rec = audit_record();
    let (base, _) = audit_base(&fx.root);
    package_audit(&repo(), &rec, b"{}", &base, &fx.root.join("results/submissions/audit/my-decoder")).unwrap();
    let mut entries = load_all(&fx.root);
    // a stored audit as `synaptext audit` writes it: per-seed values and real minus each control
    let sm = &mut entries[1].record["summary"];
    sm["real"]["per_seed"] = json!({"0": 0.11, "1": 0.114});
    sm["controls"]["noise"]["real_minus_control"] = json!(0.041);
    sm["controls"]["noise"]["gap_seed_sd"] = json!(0.003);
    let rows: Vec<Vec<String>> = entries.iter().map(|e| pages::view(e).board).collect();
    assert!(rows.iter().all(|r| r.len() == pages::BOARD_HEAD.len()));
    assert_eq!(
        rows[0],
        [
            "zuco1-srnrtsr-disjoint@1 · dev run",
            "sentence · 2 units, 2 participants · seeds 312, 1312, 2312",
            "bleu1.torchmetrics_word@1: 8.12 ± 1.10",
            "none in the record; see the controls",
            "zero +1.20",
            "submitted",
            "before the first test use",
            "1 (this config)",
            "someone · CC-BY-4.0",
        ]
    );
    assert_eq!(rows[1][0], "my data · audit");
    assert_eq!(rows[1][1], "participant · 120 test items · seeds 0, 1");
    assert_eq!(rows[1][2], "bleu1: 0.1120 ± 0.0028");
    assert_eq!(rows[1][3], "null mean 0.0500 (0.0450 to 0.0560)");
    assert_eq!(rows[1][4], "noise 0.0410 ± 0.0030");
    assert_eq!(rows[1][6..], ["n/a (audit)", "n/a (audit)", "someone · CC-BY-4.0"]);
    // the detail block has the same difference, and the page keeps load_all's order
    assert!(pages::markdown(&entries).contains("| real minus control noise | 0.0410 ± 0.0030 |  |"));
    let html = pages::board_html(&entries, "https://example.org/repo/tree/abc", "abc");
    let (a, b) = (
        html.find("href=\"#community-reading_eeg-ctc-loss\"").unwrap(),
        html.find("href=\"#community-audit-my-decoder\"").unwrap(),
    );
    assert!(a < b, "{html}");
    for never in ["best", "leader", "published", "tolerance", "outside", "verdict"] {
        assert!(!html.to_lowercase().contains(never), "{never}\n{html}");
    }
}

// ------------------------------------------------------------------------------------------------- recompute

/// A stand-in for `python -m synaptext.compare`: checks the request points at the staged arms, then returns
/// compare.json's result changed by `f`.
fn runner(dir: &Path, f: impl Fn(&mut Value)) -> impl Fn(&Value) -> Result<Value> {
    let dir = dir.to_path_buf();
    let stored = compare::read_json(&dir.join("compare.json")).unwrap()["result"].clone();
    move |req: &Value| {
        for (k, sub) in [("variant", ""), ("against", "anchor/")] {
            let d = PathBuf::from(req[k].as_str().unwrap());
            assert!(d.join("record.json").is_file() && d.join("units.jsonl.gz").is_file(), "{k}: {}", d.display());
            assert_ne!(d, dir.join(sub), "the arms are staged, not read in place");
        }
        assert_eq!(req["protocol"]["id"], json!(PID), "the protocol compare.json names");
        assert_eq!(req["protocol"]["compare"]["brain_specific"], json!(["zero", "shuffled"]), "with its rule");
        let mut r = stored.clone();
        f(&mut r);
        Ok(r)
    }
}

#[test]
fn recompute_marks_a_matching_submission_and_the_check_accepts_the_tier() {
    let (fx, out) = packaged();
    let row = recompute::one(&fx.root, &out, false, &runner(&out, |r| r["reasons"] = json!(["reworded"]))).unwrap();
    assert_eq!((row["status"].as_str(), row["marked"].as_bool()), (Some("match"), Some(false)), "{row}");
    let unchanged = std::fs::read(out.join(MANIFEST)).unwrap();
    let row = recompute::one(&fx.root, &out, true, &runner(&out, |_| {})).unwrap();
    assert_eq!((row["tier"].as_str(), row["marked"].as_bool()), (Some("recomputed"), Some(true)), "{row}");
    assert_ne!(std::fs::read(out.join(MANIFEST)).unwrap(), unchanged);
    let m: Manifest = toml::from_str(&std::fs::read_to_string(out.join(MANIFEST)).unwrap()).unwrap();
    assert_eq!(m.tier, "recomputed");
    assert!(std::fs::read_to_string(out.join(CHECKLIST)).unwrap().contains("Tier: `recomputed`"));
    assert_eq!(validate(&fx.root, &out, Some(("reading_eeg", "ctc-loss"))), Vec::<String>::new());
    assert_eq!(check_all(&fx.root), Vec::<String>::new());
    // marked once: a second --mark changes nothing
    let row = recompute::one(&fx.root, &out, true, &runner(&out, |_| {})).unwrap();
    assert_eq!((row["status"].as_str(), row["marked"].as_bool()), (Some("match"), Some(false)), "{row}");
}

#[test]
fn recompute_lists_what_differs_and_never_marks_it() {
    let (fx, out) = packaged();
    let before = std::fs::read(out.join(SUMS)).unwrap();
    let run = runner(&out, |r| {
        r["metrics"]["bleu1.torchmetrics_word@1"]["diff"] = json!(0.0172);
        r["verdict"] = json!("invalid");
        r["reasons"] = json!(["variant: the sidecar does not match its record"]);
    });
    let row = recompute::one(&fx.root, &out, true, &run).unwrap();
    assert_eq!(row["status"], json!("differs"), "{row}");
    let at: Vec<&str> = row["differences"].as_array().unwrap().iter().map(|d| d["at"].as_str().unwrap()).collect();
    assert_eq!(at, ["/verdict", "/metrics/bleu1.torchmetrics_word@1/diff"]);
    assert_eq!(row["reasons"], json!(["variant: the sidecar does not match its record"]));
    assert_eq!((row["tier"].as_str(), row["marked"].as_bool()), (Some("submitted"), Some(false)));
    assert_eq!(std::fs::read(out.join(SUMS)).unwrap(), before, "nothing written");
}

#[test]
fn a_submitted_comparison_holds_no_path_of_this_machine() {
    let repo = Path::new("/home/me/Synaptext");
    let doc = |manifest: &str| {
        json!({
            "variant": "/home/me/p/run/test", "against": "/home/me/p/anchor/test", "preregistration": {"state": "none"},
            "tuning": null, "drift": {"record": "/home/me/x"},
            "request": {"variant": "/home/me/p/run/test", "against": "/home/me/p/anchor/test",
                        "protocol": {"id": PID, "manifest": {"path": manifest, "sha256": "ab"}}},
            "result": {"arms": {"variant": {"dir": "/home/me/p/run/test"}, "against": {"dir": "/home/me/p/anchor/test"}}},
        })
    };
    let cmp = shared_comparison(repo, &doc("/home/me/Synaptext/pipeline/protocols/splits/a@1.json"));
    assert_eq!(cmp["request"]["protocol"]["manifest"]["path"], json!("pipeline/protocols/splits/a@1.json"));
    assert_eq!((&cmp["request"]["variant"], &cmp["result"]["arms"]["against"]["dir"]), (&json!("."), &json!("anchor")));
    assert!(!cmp.to_string().contains("/home/me"), "{cmp}");
    let elsewhere = shared_comparison(repo, &doc("/home/me/other/a@1.json"));
    assert_eq!(elsewhere["request"]["protocol"]["manifest"]["path"], json!("a@1.json"));
}

#[test]
fn recompute_takes_the_rule_from_the_checkout_s_protocol() {
    let (fx, out) = packaged();
    // a rule with one brain-specific control, under the unchanged protocol id and sha256
    json_edit(&out, "compare.json", |c| {
        c["request"]["protocol"]["compare"] = json!({"brain_specific": ["zero"], "n": 10});
        c["result"]["rule"]["brain_specific"] = json!(["zero"]);
    });
    let stored = compare::read_json(&out.join("compare.json")).unwrap()["result"].clone();
    // the comparison echoes the rule it was asked to apply
    let run = |req: &Value| {
        assert_eq!(req["protocol"]["compare"]["n"], json!(10000));
        assert_eq!(req["protocol"]["headline"], json!("bleu1.torchmetrics_word@1"));
        let mut r = stored.clone();
        r["rule"]["brain_specific"] = req["protocol"]["compare"]["brain_specific"].clone();
        Ok(r)
    };
    let row = recompute::one(&fx.root, &out, true, &run).unwrap();
    assert_eq!((row["status"].as_str(), row["marked"].as_bool()), (Some("differs"), Some(false)), "{row}");
    assert_eq!(
        row["differences"],
        json!([{"at": "/rule/brain_specific", "stored": ["zero"], "recomputed": ["zero", "shuffled"]}])
    );
    // the headline is the one the run's resolved config chose
    json_edit(&out, "resolved.json", |r| r["compare"] = json!({"headline": "wer.jiwer@1"}));
    let run = |req: &Value| {
        assert_eq!(req["protocol"]["headline"], json!("wer.jiwer@1"));
        Ok(stored.clone())
    };
    assert_eq!(recompute::one(&fx.root, &out, false, &run).unwrap()["status"], json!("match"));
}

#[test]
fn recompute_refuses_a_protocol_whose_sha256_is_not_the_submission_s() {
    let (fx, out) = packaged();
    let never = |_: &Value| -> Result<Value> { panic!("nothing is compared") };
    let file = fx.root.join(crate::protocol::DIR).join(format!("{PID}.toml"));
    let text = std::fs::read_to_string(&file).unwrap();
    std::fs::write(&file, format!("{text}# changed\n")).unwrap();
    let e = format!("{:#}", recompute::one(&fx.root, &out, true, &never).unwrap_err());
    assert!(e.contains(&format!("{PID}.toml has sha256")) && e.contains("that compare.json names"), "{e}");
    std::fs::remove_file(&file).unwrap();
    let e = format!("{:#}", recompute::one(&fx.root, &out, true, &never).unwrap_err());
    assert!(e.contains(&format!("{PID}.toml")), "{e}");
}

#[test]
fn recompute_finds_a_statistic_removed_from_compare_json() {
    let (fx, out) = packaged();
    let run = runner(&out, |_| {});
    let whole = std::fs::read(out.join("compare.json")).unwrap();
    for k in recompute::HELD {
        json_edit(&out, "compare.json", |c| {
            c["result"].as_object_mut().unwrap().remove(k).unwrap();
        });
        let row = recompute::one(&fx.root, &out, true, &run).unwrap();
        assert_eq!((row["status"].as_str(), row["marked"].as_bool()), (Some("differs"), Some(false)), "{k}: {row}");
        assert_eq!((&row["n_differences"], &row["differences"][0]["at"]), (&json!(1), &json!(format!("/{k}"))));
        write(&out.join("compare.json"), &whole);
    }
    json_edit(&out, "compare.json", |c| c["result"]["metrics"] = json!({}));
    let row = recompute::one(&fx.root, &out, true, &run).unwrap();
    assert_eq!((row["status"].as_str(), row["n_differences"].as_u64()), (Some("differs"), Some(2)), "{row}");
}

#[test]
fn recompute_reads_a_sidecar_under_the_name_its_record_states() {
    let (fx, out) = packaged();
    json_edit(&out, "record.json", |r| r["units"]["path"] = json!("scores.jsonl.gz"));
    let stored = compare::read_json(&out.join("compare.json")).unwrap()["result"].clone();
    let run = |req: &Value| {
        assert!(PathBuf::from(req["variant"].as_str().unwrap()).join("scores.jsonl.gz").is_file());
        Ok(stored.clone())
    };
    assert_eq!(recompute::one(&fx.root, &out, false, &run).unwrap()["status"], json!("match"));
    json_edit(&out, "record.json", |r| r["units"]["path"] = json!("../units.jsonl.gz"));
    let e = recompute::one(&fx.root, &out, false, &run).unwrap_err();
    assert!(format!("{e:#}").contains("is not a file name"), "{e:#}");
}

#[test]
fn a_submission_declares_cc_by_4_or_cc0_and_nothing_else() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, out) = audit_base(tmp.path());
    let rec = audit_record();
    let m = package_audit(&repo(), &rec, &serde_json::to_vec(&rec).unwrap(), &base, &out).unwrap();
    let licence_problems = |l: &str| -> Vec<String> {
        let mut m = m.clone();
        m.licence = l.into();
        manifest_problems(&m, None).into_iter().filter(|p| p.contains("licence")).collect()
    };
    for ok in LICENCES {
        assert!(licence_problems(ok).is_empty(), "{ok}: {:?}", licence_problems(ok));
    }
    assert_eq!(licence_problems(""), vec!["no licence declared".to_string()]);
    for bad in ["CC-BY-NC-4.0", "CC-BY-SA-4.0", "MIT", "Apache-2.0", "cc-by-4.0", "CC BY 4.0", "none"] {
        let p = licence_problems(bad);
        assert!(p.len() == 1 && p[0].contains("CC-BY-4.0 (the default) or CC0-1.0"), "{bad}: {p:?}");
    }
    // the command's default is the first
    assert_eq!(LICENCES[0], "CC-BY-4.0");
    tamper(&out, MANIFEST, |b| String::from_utf8(b).unwrap().replace("\"CC-BY-4.0\"", "\"MIT\"").into_bytes());
    assert!(has(&validate(&repo(), &out, None), "licence \"MIT\""), "the check refuses it in a stored submission");
}

#[test]
fn an_audit_submission_is_not_recomputed_and_cannot_claim_the_tier() {
    let tmp = tempfile::tempdir().unwrap();
    let (base, out) = audit_base(tmp.path());
    let rec = audit_record();
    let m = package_audit(&repo(), &rec, &serde_json::to_vec(&rec).unwrap(), &base, &out).unwrap();
    let never = |_: &Value| -> Result<Value> { panic!("an audit is never compared") };
    let row = recompute::one(tmp.path(), &out, true, &never).unwrap();
    assert_eq!((row["status"].as_str(), row["tier"].as_str()), (Some("not_applicable"), Some("submitted")), "{row}");
    for (tier, kind, err) in [
        ("recomputed", "audit", Some("no per-unit scores")),
        ("verified", "audit", Some("not yet available")),
        ("recomputed", "dev", None),
        ("verified", "dev", Some("not yet available")),
    ] {
        let mut m = m.clone();
        m.tier = tier.into();
        m.kind = kind.into();
        let tier_problems: Vec<String> =
            manifest_problems(&m, None).into_iter().filter(|p| p.starts_with("tier")).collect();
        match err {
            Some(e) => assert!(has(&tier_problems, e), "{tier} {kind}: {tier_problems:?}"),
            None => assert!(tier_problems.is_empty(), "{tier} {kind}: {tier_problems:?}"),
        }
    }
}

#[test]
fn recompute_without_a_comparison_request_says_so() {
    let (fx, out) = packaged();
    json_edit(&out, "compare.json", |c| c["request"] = json!({"variant": ".", "against": "anchor"}));
    let e = recompute::one(&fx.root, &out, false, &runner(&out, |_| {})).unwrap_err();
    assert!(format!("{e:#}").contains("no comparison request"), "{e:#}");
    assert_eq!(recompute::all(&fx.root), vec![out]);
}
