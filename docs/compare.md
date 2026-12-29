# `synaptext compare`: the comparison library

<!-- description: What synaptext compare computes when it tests a changed method against its baseline on the same machine: paired tests, control differences, outcomes. -->
<!-- nav: How compare decides -->

`synaptext/compare.py` compares a variant (a changed copy of a measured method) with its anchor (the unchanged method, run on the same machine) under a locked protocol, and returns the outcome. It is the library behind `synaptext compare`: the Rust command resolves the protocol, the runs and the ledger, then calls Python, as `synaptext audit` does. The design is [`design/dev-layer.md`](design/dev-layer.md) sections 3.4 and 3.9, and section 3.11 there holds the input contract (evaluation dirs, sidecar rows, the request). This page describes what is computed, the result document and the exit codes. Dev layer M1a.

## Call

```bash
python -m synaptext.compare < request.json          # or --request request.json
```

- The request is one JSON object (`design/dev-layer.md` 3.11).
- The last line on stdout is the result document. Progress messages go to stderr.
- From Python: `synaptext.compare.compare(request)` returns the document, or raises `CompareError` (a subclass, `NotComparable`, for refusals).

## Exit codes

| Exit | Meaning |
|---|---|
| 0 | A verdict: `better`, `better_not_brain_specific`, `worse` or `no_detectable_difference` |
| 5 | `invalid`: the evidence cannot be trusted. Every case is listed under [Invalid evidence](#invalid-evidence). No statistics are shown. |
| 6 | `inconclusive`: fewer seeds than `seeds_min` (and, with one seed, no seed SD), a required control cell missing in either run, attestation below the protocol's level, a smoke run, or too few units (texts, under `compare.unit = "text"`) for any p value below α: five texts can be swapped in 32 ways, and twice 1/32 is above 0.05. The numbers are still computed and shown. |
| 1 | `{"ok": false, "error": …}`: a refusal (`not comparable: …`: the runs differ in protocol, manifest, label store, scorers, controls, env lock, base tree, split, seed lists or the (unit, seed) pairs of a cell; or the runs do not score a requested metric), a bad request (among others `seeds_min` below 2, or no `brain_specific` control), or an error. |

## Invalid evidence

Each case below gives `invalid` (exit 5), with the arm and field named in `reasons` where one arm is at fault. The rules are those of `docs/design/dev-layer.md` 3.11.

- **A guard failed:** `guards.failed` is not empty, or `guards.ok` is false, in either record. The writer reports undeclared protected-path edits and attestation mismatches there.
- **The record is malformed:**
  - `record.json` cannot be read: not JSON or not UTF-8, nested more than 64 levels deep, or holding a string or key with a lone surrogate, which is not valid Unicode. Or it is not an object.
  - `units`, `units.metrics`, a metric declaration or `guards` is not an object.
  - A declaration has an unknown `agg`, a BLEU `order` that is not an integer of at least 1, or no boolean `higher_is_better`.
  - `guards.failed` is not a list of guard names, or `guards.ok` is not a boolean.
  - `units.path` or `units.sha256` is not a string, or `units.n` is not an integer.
  - `seeds` is not a non-empty list of integers.
  - `summary` is not an object.
  - A number is not finite (NaN, Infinity, or an integer too large for a float) anywhere in `summary`, its `null` entries included, or in a field the result echoes: `run_id`, `config`, `split`, `lineage.kind`, `method_env.gpu`, `attestation.level`.
- **The sidecar is not the recorded one:** it is missing at `units.path`, its sha256 is not `units.sha256`, or its row count is not `units.n`.
- **The sidecar cannot be read:** not gzip, a corrupt stream, a line that is not JSON or not UTF-8, nested more than 64 levels deep, or holding a lone surrogate.
- **A sidecar row is malformed:**
  - it is not an object with `id`, `participant`, `seed`, `cell` and `scores`;
  - its `id`, `participant` or `cell` is not a string, or its `seed` is not an integer;
  - two rows share a (cell, seed, unit), or one unit appears under two participants;
  - `scores` is not an object or lacks a declared metric's list, or a metric's statistics break `check_unit`: the wrong length; a value that is not a number, is not finite or exceeds 2^53 in magnitude; for `corpus_bleu`, `ratio`, `f1_binary` and `balanced_accuracy`, a value that is not a non-negative whole number; for `corpus_bleu`, more matches than candidate n-grams or more candidates than hypothesis words; for `f1_binary`, more true positives than predicted or reference positives; for `balanced_accuracy`, more hits in a class than its references or predictions, or totals of references and predictions that differ.
- **The sidecar does not match its record:**
  - its seeds are not the record's `seeds`;
  - it has no rows for a (cell, seed) the record lists or summarises;
  - a (cell, metric, seed) value is undefined, missing from `summary`, not finite, or more than 1e-9 from the summary.
- **The arms disagree on the labels:** their reference-side statistics (BLEU's `ref_len`, a ratio's denominator, F1's reference positives, balanced accuracy's per-class reference counts) differ for some (cell, seed, unit).
- **A metric is undefined on a subset of the units,** e.g. a ratio whose denominators sum to 0 over one participant. As a backstop, so is a statistic that cannot be computed or comes out non-finite.

## What is computed

Everything is computed from the sufficient statistics in the sidecars (`synaptext/unit_stats.py`), so no prediction text and no scorer is needed. The metric over any set of units is recomputed from summed statistics, exactly as the scorer computed the record.

Pairing:
- Rows of the two runs are paired by (cell, seed, unit).
- A run's score is the metric per seed, averaged over seeds.
- The real cell is `<prefix>_<input>`: `ar` under autoregressive decoding, `cls` for a classifier (`decoding = "classify"`); the input is the protocol's `input`, `eeg` when it names none. So `ar_eeg` for the reading-EEG protocols, `cls_meg` for LibriBrain speech detection.

Statistics:
- **Raw difference.** Per metric (primary and report), Δ = variant − anchor on the real cell.
  - The test is `synaptext.audit.swap_test`, `compare.n` draws. One coin decides whether a group of rows changes arms, and `compare.unit` says what a group is:
    - `"sample"`: a unit, with its rows of every seed. In the reading protocols a unit is one sentence read by one person.
    - `"text"`: a reference text, with the rows of every unit that has it, whoever read it. The split manifest's `text_key_sha256` says which units share a text. What one sentence does to a decoder is one piece of evidence, however many people read it.
  - `zuco1-srnrtsr-disjoint@2`, `sentences-generation@2` and `words-retrieval@2` use `"text"`. Their first versions use `"sample"` and stay valid. When people read the same sentences, the first versions' p values are too small; under autoregressive decoding the result says so in `note`.
  - The p value is two-sided, twice the smaller of the two one-sided p values from the same draws.
  - Each seed's own p is reported too.
- **Holm** across the primary metrics (`p_holm`). Report metrics get `p_raw` only.
- **The outcome rests on the headline only.** A difference counts when the headline's `p_holm` < α **and** |Δ| exceeds both arms' seed SDs (sample SD over seeds). This rule is the same for gains and losses. It needs at least two seeds, so `seeds_min` must be at least 2; with fewer seeds the result is `inconclusive`, never "within the seed spread".
- **Direction.** Every metric declaration must say `higher_is_better` (a boolean); a missing one is `invalid`, because guessing would flip `better` and `worse` for WER.
- **Difference-in-differences** per control in `brain_specific`, on the headline: (V_real − V_ctrl) − (A_real − A_ctrl).
  - The rows of one coin, in both cells and every seed, swap arms together.
  - The p value is one-sided: the variant's gain over the control must be larger than the anchor's.
  - A DiD passes when it is positive, its p < α, **and** it is larger than both arms' seed SDs of (real − control). The swap test holds each seed's model fixed, so its p value does not count the spread between trainings.
  - `better` needs every DiD to pass. All of them are required, so there is no further correction.
  - The protocol must name at least one control in `brain_specific`; an empty list is refused, so `better` never comes without a DiD ([design/dev-layer.md](design/dev-layer.md) section 7, item 7).
- **Per participant.** The headline's two-sided p within each participant, then Benjamini-Hochberg q values across participants, reported as k of n (and how many of them go each way).
- **Cells.** Every cell both runs have, with each arm's mean and seed SD per metric: autoregressive cells under `cells`, teacher-forced ones under `teacher_forced`.
  - The real cell decides the verdict (`in_verdict`).
  - The `brain_specific` control cells enter the verdict only through the DiD (`in_did`): they decide between `better` and `better_not_brain_specific`.
  - Other control cells (noise) and every teacher-forced cell are shown only.
- **Nulls.** Each arm's own null, if the scorer recorded one under `summary[real][headline]["null"]`, is echoed.

| Verdict | When |
|---|---|
| `better` | The headline counts (above) and is a gain, and every DiD passes. |
| `better_not_brain_specific` | The headline counts and is a gain, and some DiD does not pass. |
| `worse` | The headline counts and is a loss. |
| `no_detectable_difference` | Otherwise, including a significant difference inside the seed spread. |

## Result document

The field names follow the result document agreed for the dev layer (`diff`, `diff_seed_sd`, `per_seed`, `p_per_seed`, `did.<control>.diff`, `per_participant.rows[].diff`, `teacher_forced`); the other fields are additions to it.

```json
{"ok": true, "schema": 1, "verdict": "better", "exit_code": 0, "reasons": ["…"], "exploratory": false,
 "split": "test", "test_use": {"config": 1, "project": 3, "against_this_anchor": 3},
 "protocol": {"id": "zuco1-srnrtsr-disjoint@2", "sha256": "…"}, "rule": {"headline": "…", "n": 10000, "alpha": 0.05, "…": "…"},
 "arms": {"variant": {"dir": "…", "run_id": "…", "config": "…", "lineage": "variant", "gpu": "…", "attestation": "ids", "smoke": false},
          "against": {"…": "…"}},
 "scale": "fraction", "seeds": [312, 1312, 2312], "n_units": 1068, "n_participants": 12, "n_texts": 99,
 "metrics": {"bleu1.torchmetrics_word@1": {"primary": true, "headline": true, "higher_is_better": true, "cell": "ar_eeg",
     "variant": 0.104, "against": 0.089, "diff": 0.015, "diff_better": 0.015,
     "diff_seed_sd": {"variant": 0.008, "against": 0.009}, "exceeds_seed_sd": true,
     "p_raw": 0.003, "p_holm": 0.003, "p_one_sided": {"better": 0.0015, "worse": 0.9986},
     "per_seed": [{"seed": 312, "variant": 0.11, "against": 0.09, "diff": 0.02}], "p_per_seed": {"312": 0.01}}},
 "did": {"zero": {"cell": "ar_zero", "variant_real_minus_ctrl": 0.012, "against_real_minus_ctrl": -0.003,
                  "diff": 0.015, "diff_better": 0.015, "p": 0.004,
                  "diff_seed_sd": {"variant": 0.006, "against": 0.007}, "exceeds_seed_sd": true, "passes": true}},
 "per_participant": {"k": 2, "n": 12, "k_better": 2, "k_worse": 0,
                     "rows": [{"participant": "ZAB", "n_units": 99, "variant": 0.1, "against": 0.09, "diff": 0.01,
                               "diff_better": 0.01, "p": 0.2, "q_bh": 0.6, "significant": false}]},
 "cells": {"ar_eeg": {"in_verdict": true, "in_did": false, "metrics": {"…": "…"}},
           "ar_zero": {"in_verdict": false, "in_did": true,
                       "metrics": {"bleu1.torchmetrics_word@1": {"variant": 0.09, "variant_sd": 0.004, "against": 0.092, "against_sd": 0.004, "diff": -0.002}}}},
 "teacher_forced": {"tf_eeg": {"in_verdict": false, "in_did": false, "metrics": {"…": "…"}}},
 "nulls": {"variant": null, "against": null}}
```

- Values are fractions, as the scorer returns them; Rust renders points.
- The document is strict JSON: it never holds `NaN` or `Infinity`. A result that would is an error (exit 1).
- `diff` is variant − anchor in the metric's own direction. `diff_better` is signed so that > 0 means the variant is better, which matters for WER.
- `diff_seed_sd` holds each arm's seed SD, under `did` that of (real − control); with one seed both are `null` and `exceeds_seed_sd` is `null`.
- `cells_in_one_arm_only` appears when the runs' cell sets differ.
- `n_texts` is the number of reference texts among the units. `note` appears when the protocol counts units that share a text as independent.

## Not implemented yet

All of these are refused with exit 1:
- sign-flip and circular block sign-flip tests (`compare.test`);
- unpaired comparisons (`--against zoo:…`);
- Holm across the configs tested against one anchor (`family`);
- retrieval chance and candidate-set reporting.

## Tests

- `tests/test_compare.py` uses synthetic sidecars with known effects. It covers:
  - every verdict, including a significant difference inside the seed spread in both directions, one seed, a WER headline, and identical runs;
  - every case under [Invalid evidence](#invalid-evidence), each through the entry point with its exact reason where the exit code matters (the backstops by making the computation fail), and refusals (among them an empty `brain_specific`, `seeds_min` below 2 and an `rng_seed` that is not a non-negative integer);
  - a result that cannot be printed as strict UTF-8 JSON (a non-finite number, a lone surrogate) is an error line, never a partial one;
  - which cells enter the verdict, through the DiD or not at all;
  - Holm, BH and per participant;
  - `compare.unit = "text"`: twelve readers of six sentences are six coins, and a missing or changed split manifest is refused;
  - the entry point's exit codes;
  - sidecars built from text shaped like the sentence-disjoint EEG-To-Text run's (E2.5), including control cells that match no 4-gram (BLEU-4 = 0);
  - `synaptext.audit.swap_test` being unchanged without `pair`.
- `tests/test_compare_parity.py` checks `synaptext/unit_stats.py` against the scorers behind the reading-EEG records' word-level cells (E2.2–E2.5). It uses Python 3.8, torchmetrics 1.2.1 and jiwer 3.0.4, the Wang env's versions, on E2.5-shaped invented text (ZuCo text is not committed):
  - every unit's BLEU statistics equal torchmetrics' counts;
  - corpus BLEU-1..4 and WER from summed statistics equal `BLEUScore` and `WordErrorRate`;
  - the per-unit ROUGE-1 F mean equals Wang's averaged value.
- Both run in the maintainers' test batch.
