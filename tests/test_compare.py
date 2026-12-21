"""synaptext compare: outcomes on synthetic sidecars with known effects, the statistics, refusals, the entry point,
the sufficient statistics, and audit.swap_test unchanged without `pair`.

The sidecars follow the contract in docs/design/dev-layer.md ("Comparison sidecars"): one row per (unit, seed, cell) with the
sufficient statistics of each metric, and a record whose summary those statistics match.
"""
import ast
import copy
import gzip
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from synaptext import compare as C
from synaptext import unit_stats as U
from synaptext.audit import Metric, _value, swap_test

sys.path.insert(0, str(Path(__file__).parent))
import compare_text  # noqa: E402

BLEU, WER, ROUGE = "bleu1.torchmetrics_word@1", "wer.jiwer@1", "rouge1_f.rouge@1"
METRICS = {BLEU: {"agg": "corpus_bleu", "order": 1, "higher_is_better": True},
           WER: {"agg": "ratio", "higher_is_better": False},
           ROUGE: {"agg": "mean", "higher_is_better": True}}
SEEDS = [312, 1312, 2312]
CELLS = ["ar_eeg", "ar_noise", "ar_zero", "ar_shuffled", "tf_eeg", "tf_zero"]
PARTS = [f"P{k}" for k in range(1, 7)]
PER = 20
N_DRAWS = 499


# ----------------------------------------------------------------------------- synthetic sidecars
def units(seed=0):
    rng = np.random.default_rng(seed)
    return [{"id": f"zuco1/task1-SR/{j:04d}/{p}", "participant": p, "h": int(rng.integers(8, 20)),
             "r": int(rng.integers(8, 20)), "base": float(rng.normal(0, 0.03))} for p in PARTS for j in range(PER)]


def arm_rows(us, rng, seeds=SEEDS, cells=CELLS, gain=None, seed_shift=None, cell_seed_shift=None):
    """Rows of one arm. A unit's word-match rate is level(cell) + its own difficulty + gain[cell] + seed_shift[seed]
    + cell_seed_shift[(cell, seed)], so both arms share each unit's difficulty (pairing matters) and differ by the
    gains; cell_seed_shift moves one cell of one seed, as a second training of that seed would."""
    gain, seed_shift, cell_seed_shift = gain or {}, seed_shift or {}, cell_seed_shift or {}
    rows = []
    for c in cells:
        level = 0.30 if c.startswith("tf_") else 0.10
        for s in seeds:
            for u in us:
                q = level + u["base"] + gain.get(c, 0.0) + seed_shift.get(s, 0.0) + cell_seed_shift.get((c, s), 0.0)
                q = min(max(q, 0.01), 0.95)
                m = int(min(rng.binomial(u["h"], q), u["r"]))
                edits = int(rng.binomial(u["r"], 1 - q)) + max(0, u["h"] - u["r"])
                rouge = float(min(max(q + rng.normal(0, 0.05), 0.0), 1.0))
                rows.append({"id": u["id"], "participant": u["participant"], "seed": s, "cell": c,
                             "scores": {BLEU: [m, u["h"], u["h"], u["r"]], WER: [edits, u["r"]], ROUGE: [rouge]}})
    return rows


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def summary_of(rows, metrics=METRICS):
    groups = {}
    for r in rows:
        groups.setdefault((r["cell"], r["seed"]), []).append(r["scores"])
    out = {}
    for (c, s), sc in groups.items():
        for name, decl in metrics.items():
            out.setdefault(c, {}).setdefault(name, {"seeds": {}})["seeds"][str(s)] = U.value(decl, [x[name] for x in sc])
    return out


def write_eval(d, rows, kind, seeds=SEEDS, metrics=METRICS, **over):
    d.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(d / "units.jsonl.gz", "wb", mtime=0) as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows).encode())
    sha = hashlib.sha256((d / "units.jsonl.gz").read_bytes()).hexdigest()
    rec = {"kind": "dev", "run_id": f"20261210T0000Z-{kind}", "config": "wang-bart_test", "split": "test",
           "lineage": {"kind": kind, "base": {"method": "wang_bart", "upstream_tree": "tree0"}}, "seeds": list(seeds),
           "protocol": {"id": "zuco1-srnrtsr-disjoint@1", "sha256": "proto0", "manifest_sha256": "man0",
                        "labels_sha256": "lab0", "scorers": {k: "v1" for k in metrics},
                        "controls": {"zero": "zero@1", "shuffled": "derange_within_participant@1"}},
           "method_env": {"name": "reading_eeg_wang", "lock_sha256": "lock0", "gpu": "NVIDIA A100 80GB"},
           "attestation": {"level": "ids"}, "guards": {"failed": []}, "smoke": False,
           "units": {"path": "units.jsonl.gz", "sha256": sha, "n": len(rows), "metrics": copy.deepcopy(metrics)},
           "summary": summary_of(rows, metrics)}
    (d / "record.json").write_text(json.dumps(merge(rec, copy.deepcopy(over))))  # never alias module constants
    return d


def request(v, a, primary=(BLEU,), report=(WER, ROUGE), headline=BLEU, **cmp_over):
    return {"variant": str(v), "against": str(a), "paired": True,
            "protocol": {"id": "zuco1-srnrtsr-disjoint@1", "sha256": "proto0",
                         "metrics": {"primary": list(primary), "report": list(report)}, "headline": headline,
                         "decoding": "autoregressive", "controls": {"required": ["zero", "shuffled"]},
                         "compare": {"unit": "sample", "test": "swap", "n": N_DRAWS, "alpha": 0.05,
                                     "correction": "holm", "seeds_min": 3, "brain_specific": ["zero", "shuffled"],
                                     "per_participant": "bh", **cmp_over}},
            "test_use": {"config": 1, "project": 2, "against_this_anchor": 2}, "rng_seed": 0}


def scenario(tmp, gain=None, v_shift=None, seeds=SEEDS, v_cells=CELLS, rec_v=None, rec_a=None, v_cell_shift=None,
             **req):
    us = units(0)
    a = arm_rows(us, np.random.default_rng(1), seeds=seeds)
    v = arm_rows(us, np.random.default_rng(2), seeds=seeds, cells=v_cells, gain=gain, seed_shift=v_shift,
                 cell_seed_shift=v_cell_shift)
    va = write_eval(tmp / "v" / "test", v, "variant", seeds=seeds, **(rec_v or {}))
    an = write_eval(tmp / "a" / "test", a, "anchor", seeds=seeds, **(rec_a or {}))
    return request(va, an, **req)


AR = ("ar_eeg", "ar_noise", "ar_zero", "ar_shuffled")


# ----------------------------------------------------------------------------- verdicts
def test_a_real_gain_on_the_brain_input_is_better(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}))
    h = d["metrics"][BLEU]
    assert d["verdict"] == "better" and d["exit_code"] == 0, d["reasons"]
    assert h["diff"] > 0.03 and h["p_holm"] < 0.05 and h["exceeds_seed_sd"] is True
    assert all(d["did"][c]["passes"] and d["did"][c]["diff"] > 0.03 for c in ("zero", "shuffled"))
    assert all(d["did"][c]["exceeds_seed_sd"] is True for c in ("zero", "shuffled"))
    assert d["split"] == "test" and d["test_use"] == {"config": 1, "project": 2, "against_this_anchor": 2}
    assert d["seeds"] == SEEDS and d["n_units"] == len(PARTS) * PER and d["n_participants"] == len(PARTS)
    assert [s["seed"] for s in h["per_seed"]] == SEEDS and all(s["diff"] > 0 for s in h["per_seed"])
    assert sorted(h["p_per_seed"]) == sorted(str(s) for s in SEEDS) and all(p < 0.05 for p in h["p_per_seed"].values())
    assert d["metrics"][WER]["diff"] < 0 and not d["metrics"][WER]["primary"] and "p_holm" not in d["metrics"][WER]


def test_a_gain_that_also_shows_under_the_controls_is_not_brain_specific(tmp_path):
    d = C.compare(scenario(tmp_path, gain={c: 0.06 for c in AR}))
    assert d["verdict"] == "better_not_brain_specific", d["reasons"]
    assert d["metrics"][BLEU]["p_holm"] < 0.05
    assert not all(d["did"][c]["passes"] for c in ("zero", "shuffled"))
    assert all(abs(d["did"][c]["diff"]) < 0.03 for c in ("zero", "shuffled"))
    assert "is not specific to the brain input" in d["reasons"][1]


def test_a_did_inside_the_seed_spread_does_not_pass(tmp_path):
    """Seen in run 2 of the first M4 slice (docs/design/dev-layer.md, section 6):
    an empty delta whose control cell moved from seed to seed, as two trainings of one seed do. The
    swap test holds each seed's model fixed, so its p is small; the DiD is inside the seed spread and does not pass."""
    shift = {("ar_zero", 312): -0.09, ("ar_zero", 1312): -0.03, ("ar_zero", 2312): 0.03}
    d = C.compare(scenario(tmp_path, v_cell_shift=shift))
    z = d["did"]["zero"]
    assert z["p"] < 0.05 and z["diff_better"] > 0, z
    assert abs(z["diff"]) < max(z["diff_seed_sd"].values()) and z["exceeds_seed_sd"] is False, z
    assert z["passes"] is False
    assert d["verdict"] == "no_detectable_difference", d["reasons"]
    assert "|DiD| above both arms' seed SDs" in d["rule"]["description"]


def test_no_effect_is_no_detectable_difference(tmp_path):
    d = C.compare(scenario(tmp_path))
    assert d["verdict"] == "no_detectable_difference", d["reasons"]
    assert abs(d["metrics"][BLEU]["diff"]) < 0.02


def test_a_loss_is_worse(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": -0.05}))
    assert d["verdict"] == "worse", d["reasons"]
    assert d["metrics"][BLEU]["diff"] < -0.03 and d["metrics"][BLEU]["exceeds_seed_sd"] is True


@pytest.mark.parametrize("sign", [1, -1])
def test_a_significant_difference_inside_the_seed_spread_decides_nothing(tmp_path, sign):
    """Lead, 2026-12-10: |diff| must exceed both arms' seed SDs for better and for worse alike."""
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.03 * sign}, v_shift={312: 0.06, 1312: -0.06, 2312: 0.0}))
    h = d["metrics"][BLEU]
    assert h["p_holm"] < 0.05 and h["exceeds_seed_sd"] is False
    assert h["diff_seed_sd"]["variant"] > abs(h["diff"])
    assert d["verdict"] == "no_detectable_difference" and "within the seed spread" in d["reasons"][0]


def test_too_few_seeds_is_inconclusive(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}, seeds=[312, 1312]))
    assert d["verdict"] == "inconclusive" and d["exit_code"] == 6
    assert d["reasons"] == ["2 seeds, the protocol needs 3"]
    assert d["metrics"][BLEU]["diff"] > 0.03  # the numbers are still shown


def test_one_seed_is_inconclusive_not_inside_the_seed_spread(tmp_path):
    """From a review: with one seed there is no seed SD; that must never read as 'within the seed spread'."""
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}, seeds=[312]))
    h = d["metrics"][BLEU]
    assert d["verdict"] == "inconclusive" and d["exit_code"] == 6
    assert d["reasons"] == ["1 seed, the protocol needs 3", "seed SD undefined with fewer than 2 seeds"]
    assert h["diff_seed_sd"] == {"variant": None, "against": None} and h["exceeds_seed_sd"] is None


def test_a_missing_control_is_inconclusive(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}, v_cells=[c for c in CELLS if c != "ar_shuffled"]))
    assert d["verdict"] == "inconclusive"
    assert d["reasons"] == ["required control shuffled: no ar_shuffled cell in the variant run"]
    assert d["did"]["shuffled"]["missing"] and d["did"]["zero"]["passes"]
    assert d["cells_in_one_arm_only"] == {"variant": [], "against": ["ar_shuffled"]}


def test_attestation_below_the_protocol_level_and_smoke_runs_are_inconclusive(tmp_path):
    r = scenario(tmp_path, gain={"ar_eeg": 0.06}, rec_v={"attestation": {"level": "counts"}}, rec_a={"smoke": True})
    r["protocol"]["attestation"] = "ids"
    d = C.compare(r)
    assert d["verdict"] == "inconclusive"
    assert d["reasons"] == ["variant: attestation level 'counts' is below the protocol's 'ids'", "against: a smoke run"]


def test_teacher_forced_cells_are_shown_and_never_decide(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"tf_eeg": 0.2}))
    assert d["verdict"] == "no_detectable_difference"
    assert sorted(d["teacher_forced"]) == ["tf_eeg", "tf_zero"] and sorted(d["cells"]) == sorted(AR)
    tf = d["teacher_forced"]["tf_eeg"]
    assert not tf["in_verdict"] and not tf["in_did"] and tf["metrics"][BLEU]["diff"] > 0.1
    assert d["cells"]["ar_eeg"]["in_verdict"] and d["rule"]["decoding"] == "autoregressive"


def test_control_cells_enter_the_verdict_only_through_the_did(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}))
    flags = {c: (d["cells"][c]["in_verdict"], d["cells"][c]["in_did"]) for c in AR}
    assert flags == {"ar_eeg": (True, False), "ar_noise": (False, False), "ar_zero": (False, True),
                     "ar_shuffled": (False, True)}


def test_a_lower_is_better_headline_reads_the_right_direction(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}, primary=(WER,), report=(BLEU,), headline=WER))
    assert d["verdict"] == "better", d["reasons"]
    assert d["metrics"][WER]["diff"] < 0 < d["metrics"][WER]["diff_better"]
    assert all(d["did"][c]["diff"] < 0 < d["did"][c]["diff_better"] for c in ("zero", "shuffled"))
    d = C.compare(scenario(tmp_path / "b", gain={c: 0.06 for c in AR}, primary=(WER,), report=(BLEU,), headline=WER))
    assert d["verdict"] == "better_not_brain_specific"


def test_holm_reads_across_the_primary_metrics(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}, primary=(BLEU, ROUGE), report=(WER,)))
    raw = [d["metrics"][m]["p_raw"] for m in (BLEU, ROUGE)]
    assert [d["metrics"][m]["p_holm"] for m in (BLEU, ROUGE)] == C.holm(raw).tolist()
    assert d["metrics"][BLEU]["headline"] and not d["metrics"][ROUGE]["headline"]


def test_holm_and_bh_adjustments():
    assert np.allclose(C.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    assert np.allclose(C.holm([0.5, 0.6]), [1.0, 1.0])
    assert np.allclose(C.bh([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])
    assert np.allclose(C.bh([0.001, 0.2, 0.9, 0.04]), [0.004, 0.26666667, 0.9, 0.08])


def test_per_participant_significance_with_bh(tmp_path):
    """Only P1 and P2 differ (the others are identical in both arms): exactly those two are significant."""
    us = units(0)
    a = arm_rows(us, np.random.default_rng(1))
    v = copy.deepcopy(a)
    for r in v:
        if r["participant"] in ("P1", "P2") and r["cell"] == "ar_eeg":
            m, c, h, ref = r["scores"][BLEU]
            r["scores"][BLEU] = [min(m + 4, h, ref), c, h, ref]
    d = C.compare(request(write_eval(tmp_path / "v", v, "variant"), write_eval(tmp_path / "a", a, "anchor")))
    pp = d["per_participant"]
    assert (pp["k"], pp["n"], pp["k_better"], pp["k_worse"]) == (2, 6, 2, 0)
    assert {r["participant"] for r in pp["rows"] if r["significant"]} == {"P1", "P2"}
    assert all(r["p"] == 1.0 and r["diff"] == 0 for r in pp["rows"] if r["participant"] not in ("P1", "P2"))
    assert [r["q_bh"] for r in pp["rows"]] == C.bh([r["p"] for r in pp["rows"]]).tolist()


def test_identical_arms_give_diff_zero_and_p_one(tmp_path):
    a = arm_rows(units(0), np.random.default_rng(1))
    d = C.compare(request(write_eval(tmp_path / "v", a, "variant"), write_eval(tmp_path / "a", a, "anchor")))
    assert d["verdict"] == "no_detectable_difference"
    assert d["metrics"][BLEU]["diff"] == 0 and d["metrics"][BLEU]["p_raw"] == 1.0
    assert all(x["diff"] == 0 and x["p"] == 1.0 for x in d["did"].values())


# ----------------------------------------------------------------------------- invalid evidence
def test_a_failed_guard_is_invalid(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"ar_eeg": 0.06}, rec_v={"guards": {"failed": ["instantiated"]}}))
    assert d["verdict"] == "invalid" and d["exit_code"] == 5
    assert d["reasons"] == ["variant: guard(s) failed: instantiated"] and "metrics" not in d


def test_a_sidecar_that_does_not_match_its_record_is_invalid(tmp_path):
    r = scenario(tmp_path)
    rec_path = Path(r["against"]) / "record.json"
    rec = json.loads(rec_path.read_text())
    rec["summary"]["ar_zero"][BLEU]["seeds"]["1312"] += 1e-6
    rec_path.write_text(json.dumps(rec))
    d = C.compare(r)
    assert d["verdict"] == "invalid"
    assert d["reasons"][0].startswith("against: the sidecar does not match its record: ar_zero / " + BLEU + " / seed 1312")


@pytest.mark.parametrize("field,value,msg", [
    ("sha256", "0" * 64, "variant: the sidecar's sha256 is not the one its record states"),
    ("n", 5, "variant: the sidecar has 2160 rows, its record states 5"),
])
def test_a_sidecar_that_is_not_the_recorded_one_is_invalid(tmp_path, field, value, msg):
    d = C.compare(scenario(tmp_path, rec_v={"units": {field: value}}))
    assert d["verdict"] == "invalid" and d["reasons"] == [msg]


@pytest.mark.parametrize("drop,msg", [
    (lambda r: r["cell"] == "ar_noise" and r["seed"] == 1312, "variant: the sidecar has no ar_noise rows for seed 1312"),
    (lambda r: r["cell"] == "ar_noise", "variant: the sidecar has no ar_noise rows for seed 312"),
])
def test_a_sidecar_missing_rows_its_record_summarises_is_invalid(tmp_path, monkeypatch, capsys, drop, msg):
    """From a review: a (cell, seed) block the record summarises but the sidecar lacks is invalid (exit 5), not an
    error (exit 1)."""
    us = units(0)
    a = arm_rows(us, np.random.default_rng(1))
    full = arm_rows(us, np.random.default_rng(2))
    v = write_eval(tmp_path / "v", [r for r in full if not drop(r)], "variant", summary=summary_of(full))
    got, doc, _ = run_main(monkeypatch, capsys, request(v, write_eval(tmp_path / "a", a, "anchor")))
    assert (got, doc["verdict"]) == (5, "invalid") and doc["reasons"][0].startswith(msg), doc


def test_a_metric_without_a_direction_is_invalid(tmp_path):
    """From a review: a declaration without higher_is_better must not default to higher-is-better (WER would flip)."""
    metrics = {**METRICS, WER: {"agg": "ratio"}}
    us = units(0)
    a = write_eval(tmp_path / "a", arm_rows(us, np.random.default_rng(1)), "anchor", metrics=metrics)
    v = write_eval(tmp_path / "v", arm_rows(us, np.random.default_rng(2), gain={"ar_eeg": 0.06}), "variant",
                   metrics=metrics)
    d = C.compare(request(v, a, primary=(WER,), report=(BLEU,), headline=WER))
    assert d["verdict"] == "invalid" and d["exit_code"] == 5
    assert d["reasons"] == ["variant: units.metrics['wer.jiwer@1'] has no boolean higher_is_better (got None); "
                            "compare will not guess a metric's direction"]


def rewrite_sidecar(vd, rows):
    """Replace an evaluation dir's sidecar with `rows` (which may hold NaN: json.dumps writes the token) and update
    the sha256 its record states, so only the rows' content is wrong."""
    with gzip.GzipFile(vd / "units.jsonl.gz", "wb", mtime=0) as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows).encode())
    rec = json.loads((vd / "record.json").read_text())
    rec["units"]["sha256"] = hashlib.sha256((vd / "units.jsonl.gz").read_bytes()).hexdigest()
    (vd / "record.json").write_text(json.dumps(rec))


@pytest.mark.parametrize("metric,index,bad,rule", [
    (BLEU, 0, "3", "must be finite numbers"),                 # not a number
    (BLEU, 0, float("nan"), "must be finite numbers"),        # json.loads accepts NaN and Infinity
    (BLEU, 0, float("inf"), "must be finite numbers"),
    (BLEU, 0, -1, "cannot be negative"),                      # a negative count
    (BLEU, 0, 50, "matches <= candidate n-grams"),            # more matches than candidates (and hypothesis words)
    (ROUGE, 0, 10 ** 400, "no larger than 2^53"),             # too large for a float (an OverflowError before)
    (ROUGE, 0, 2 ** 60, "no larger than 2^53"),               # a mean no count rule applies to: only the bound
    (WER, 0, 0.5, "must be whole numbers"),                   # a fractional count
    (BLEU, 0, 5e-324, "must be whole numbers"),               # a subnormal match count (c >= 2): log(m / c) = log(0)
])
def test_malformed_stats_are_invalid(tmp_path, monkeypatch, capsys, metric, index, bad, rule):
    a = arm_rows(units(0), np.random.default_rng(1))
    vd = write_eval(tmp_path / "v", a, "variant")
    v = copy.deepcopy(a)
    v[7]["scores"][metric][index] = bad
    rewrite_sidecar(vd, v)
    got, doc, out = run_main(monkeypatch, capsys, request(vd, write_eval(tmp_path / "a", a, "anchor")))
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert f"has no valid {metric} stats" in doc["reasons"][0] and rule in doc["reasons"][0], doc["reasons"]
    strict_json(out.out)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_non_finite_summary_value_is_invalid(tmp_path, value):
    """abs(nan - x) > tol is False, so a NaN in the summary used to pass the consistency check."""
    r = scenario(tmp_path)
    rec_path = Path(r["variant"]) / "record.json"
    rec = json.loads(rec_path.read_text())
    rec["summary"]["ar_eeg"][BLEU]["seeds"]["312"] = value
    rec_path.write_text(json.dumps(rec))
    d = C.compare(r)
    assert d["verdict"] == "invalid" and "is not a finite number" in d["reasons"][0], d["reasons"]


def edit_record(d, fn):
    rec = json.loads((Path(d) / "record.json").read_text())
    fn(rec)
    (Path(d) / "record.json").write_text(json.dumps(rec))


@pytest.mark.parametrize("value,where", [
    ({"mean": float("nan"), "draws": [0.1, 0.2]}, "summary.ar_eeg." + BLEU + ".null.mean"),
    ({"mean": 0.1, "draws": [0.1, float("inf")]}, "summary.ar_eeg." + BLEU + ".null.draws.1"),
])
def test_a_non_finite_number_in_an_echoed_null_is_invalid(tmp_path, monkeypatch, capsys, value, where):
    """compare echoes summary[real][headline]["null"] into its result; a NaN there used to pass check_summary
    and then fail the strict-JSON output with exit 1 and no field named. Through main, no monkeypatching."""
    r = scenario(tmp_path, gain={"ar_eeg": 0.06})
    edit_record(r["variant"], lambda rec: rec["summary"]["ar_eeg"][BLEU].update(null=value))
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"] == [f"variant: {where} is not a finite number (NaN, Infinity or too large)"]
    strict_json(out.out)


@pytest.mark.parametrize("edit,field,echo", [
    (lambda rec: rec.update(run_id=float("nan")), "record.run_id", ("arms", "variant", "run_id")),
    (lambda rec: rec.update(config={"lr": float("nan")}), "record.config.lr", ("arms", "variant", "config")),
    (lambda rec: rec.update(split=float("inf")), "record.split", ("split",)),
    (lambda rec: rec["lineage"].update(kind=float("-inf")), "record.lineage.kind", ("arms", "variant", "lineage")),
    (lambda rec: rec["method_env"].update(gpu=float("inf")), "record.method_env.gpu", ("arms", "variant", "gpu")),
    (lambda rec: rec["attestation"].update(level=10 ** 400), "record.attestation.level",
     ("arms", "variant", "attestation")),
])
def test_a_non_finite_number_in_an_echoed_record_field_is_invalid(tmp_path, monkeypatch, capsys, edit, field, echo):
    """The result echoes run_id, config, split, lineage.kind, the GPU and the attestation level (C.ECHOED); a NaN
    there failed the strict-JSON output with exit 1. It is invalid, the field is named, and the echo is null."""
    assert len(C.ECHOED) == 6  # one case per echoed field
    r = scenario(tmp_path)
    edit_record(r["variant"], edit)
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"] == [f"variant: {field} is not a finite number (NaN, Infinity or too large)"]
    assert C._get(doc, echo) is None
    strict_json(out.out)


def test_a_summary_value_too_large_for_a_float_is_invalid(tmp_path, monkeypatch, capsys):
    r = scenario(tmp_path)
    edit_record(r["against"], lambda rec: rec["summary"]["ar_zero"][WER]["seeds"].update({"1312": 10 ** 400}))
    got, doc, _ = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"] == [f"against: summary.ar_zero.{WER}.seeds.1312 is not a finite number (NaN, Infinity or too large)"]


@pytest.mark.parametrize("seed", [float("inf"), 312.0, True, "312"])
def test_a_sidecar_seed_that_is_not_an_integer_is_invalid(tmp_path, monkeypatch, capsys, seed):
    """int() turned True and 312.0 into seeds, and int(inf) raised OverflowError (exit 1)."""
    a = arm_rows(units(0), np.random.default_rng(1))
    vd = write_eval(tmp_path / "v", a, "variant")
    v = copy.deepcopy(a)
    v[0]["seed"] = seed
    rewrite_sidecar(vd, v)
    got, doc, out = run_main(monkeypatch, capsys, request(vd, write_eval(tmp_path / "a", a, "anchor")))
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"][0] == f"variant: unit {a[0]['id']} (cell {a[0]['cell']}) has seed {seed!r}, not an integer"
    strict_json(out.out)


@pytest.mark.parametrize("over,reason", [
    ({"units": "units.jsonl.gz"}, "variant: record.units is not an object (got str)"),
    ({"units": {"metrics": "corpus_bleu"}}, "variant: record.units.metrics is not an object (got str)"),
    ({"units": {"metrics": {BLEU: "corpus_bleu"}}}, f"variant: units.metrics[{BLEU!r}] is not an object (got 'corpus_bleu')"),
    ({"units": {"n": "2160"}}, "variant: record.units.n is not an integer"),
    ({"units": {"path": 5}}, "variant: record.units.path is not a string"),
    ({"units": {"sha256": ["0" * 64]}}, "variant: record.units.sha256 is not a string"),
    ({"guards": ["instantiated"]}, "variant: record.guards is not an object (got list)"),
    ({"guards": {"failed": "instantiated"}}, "variant: record.guards.failed is not a list of guard names (got 'instantiated')"),
    ({"guards": {"ok": "yes"}}, "variant: record.guards.ok is not a boolean (got 'yes')"),
    ({"seeds": [312, 1312, 2312.0]}, "variant: record.seeds is not a non-empty list of integers (got [312, 1312, 2312.0])"),
    ({"seeds": []}, "variant: record.seeds is not a non-empty list of integers (got [])"),
])
def test_a_record_field_of_the_wrong_shape_is_invalid(tmp_path, monkeypatch, capsys, over, reason):
    """These raised AttributeError (exit 1); they are invalid evidence (exit 5), checked before the
    comparability refusals, so a malformed units.metrics is not mistaken for 'the runs do not score'."""
    r = scenario(tmp_path)
    edit_record(r["variant"], lambda rec: merge(rec, copy.deepcopy(over)))
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"], doc["reasons"]) == (5, "invalid", [reason]), doc
    strict_json(out.out)


@pytest.mark.parametrize("text,reason", [
    ("{", "variant: record.json cannot be read (Expecting property name"),
    ("[]", "variant: record.json is not an object (got list)"),
    # a RecursionError in the parser, and nesting the parser accepts but later walks would not (found in review)
    ("[" * 100000 + "]" * 100000, "variant: record.json cannot be read (nested more than 64 levels deep)"),
    ('{"summary": ' + "[" * 100 + "]" * 100 + "}", "variant: record.json cannot be read (nested more than 64 levels deep)"),
])
def test_a_record_that_is_not_a_json_object_is_invalid(tmp_path, text, reason):
    r = scenario(tmp_path)
    (Path(r["variant"]) / "record.json").write_text(text)
    d = C.compare(r)
    assert d["verdict"] == "invalid" and d["reasons"][0].startswith(reason), d["reasons"]
    assert d["arms"]["variant"]["run_id"] is None


@pytest.mark.parametrize("raw", [
    b"not gzip at all",
    gzip.compress(b'{"id": "x", "seed": 312\n', mtime=0),
    gzip.compress(b"[" * 100000 + b"]" * 100000 + b"\n", mtime=0),  # a RecursionError in the parser before
    gzip.compress(b"[" * 100 + b"]" * 100 + b"\n", mtime=0),
])
def test_a_sidecar_that_cannot_be_read_is_invalid(tmp_path, raw):
    r = scenario(tmp_path)
    vd = Path(r["variant"])
    (vd / "units.jsonl.gz").write_bytes(raw)
    edit_record(vd, lambda rec: rec["units"].update(sha256=hashlib.sha256(raw).hexdigest()))
    d = C.compare(r)
    assert d["verdict"] == "invalid" and d["reasons"][0].startswith("variant: the sidecar cannot be read"), d["reasons"]


@pytest.mark.parametrize("metric,index,cell", [(BLEU, 3, "ar_eeg"), (WER, 1, "ar_eeg"), (WER, 1, "ar_zero")])
def test_reference_side_statistics_that_differ_between_the_arms_are_invalid(tmp_path, metric, index, cell):
    """Both arms score the same labels, so BLEU's ref_len and a ratio's denominator agree unit by unit, in the
    real cell and in every control cell."""
    us = units(0)
    a = arm_rows(us, np.random.default_rng(1))
    v = copy.deepcopy(a)
    j = next(k for k, r in enumerate(v) if r["cell"] == cell) + 5
    v[j]["scores"][metric][index] += 1
    d = C.compare(request(write_eval(tmp_path / "v", v, "variant"), write_eval(tmp_path / "a", a, "anchor")))
    assert d["verdict"] == "invalid", d["reasons"]
    assert d["reasons"][0].startswith(f"the arms' reference-side {metric} statistics differ for unit {v[j]['id']} "
                                      f"(cell {cell}, seed {v[j]['seed']})"), d["reasons"]


def test_a_metric_undefined_on_a_subset_is_invalid_not_a_crash(tmp_path, monkeypatch, capsys):
    """P1's references are all empty (WER denominators 0) in both arms. Every (cell, seed) is defined, so the
    summary checks pass, but WER over P1 alone is not: the per-participant test used to raise an uncaught
    StatsError (exit 1)."""
    us = units(0)
    a = arm_rows(us, np.random.default_rng(1))
    v = arm_rows(us, np.random.default_rng(2), gain={"ar_eeg": 0.06})
    for rows in (a, v):
        for r in rows:
            if r["participant"] == "P1":
                r["scores"][WER][1] = 0
    req = request(write_eval(tmp_path / "v", v, "variant"), write_eval(tmp_path / "a", a, "anchor"),
                  primary=(WER,), report=(BLEU,), headline=WER)
    got, doc, _ = run_main(monkeypatch, capsys, req)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"][0].startswith("a metric is undefined on a subset of the units: ratio: the denominator")
    assert not any(k in doc for k in STATISTICS)


STATISTICS = ("metrics", "did", "per_participant", "cells", "teacher_forced", "nulls")
U0 = "zuco1/task1-SR/0000/P1"  # the unit of the first row: cell ar_eeg, seed 312, participant P1


def _sidecar(fn):
    """An edit of the variant's rows: fn changes them, and the sidecar, its sha256 and n are rewritten to match, so
    only the rows themselves are wrong."""
    def edit(vd, rows):
        fn(rows)
        rewrite_sidecar(vd, rows)
        edit_record(vd, lambda rec: rec["units"].update(n=len(rows)))
    return edit


def _record(fn):
    return lambda vd, rows: edit_record(vd, fn)


def _not_utf8(vd, rows):
    blob = gzip.compress(b"\xff" + "".join(json.dumps(r) + "\n" for r in rows).encode(), mtime=0)
    (vd / "units.jsonl.gz").write_bytes(blob)
    edit_record(vd, lambda rec: rec["units"].update(sha256=hashlib.sha256(blob).hexdigest()))


def _empty_references(rows):
    for r in rows:
        if (r["cell"], r["seed"]) == ("ar_eeg", 312):
            r["scores"][WER][1] = 0


BAD_UTF8 = "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"


@pytest.mark.parametrize("edit,reason", [
    (lambda vd, rows: (vd / "units.jsonl.gz").unlink(), "variant: the sidecar units.jsonl.gz is missing"),
    (_not_utf8, f"variant: the sidecar cannot be read (line 0): {BAD_UTF8}"),
    (lambda vd, rows: (vd / "record.json").write_bytes(b"\xff" + (vd / "record.json").read_bytes()),
     f"variant: record.json cannot be read ({BAD_UTF8})"),
    (_sidecar(lambda rows: rows.__setitem__(0, [1, 2])),
     "variant: a sidecar row is not an object with id, participant, seed, cell and scores: [1, 2]"),
    (_sidecar(lambda rows: rows[0].pop("scores")),
     "variant: a sidecar row is not an object with id, participant, seed, cell and scores: "
     f"{{'id': '{U0}', 'participant': 'P1', 'seed': 312, 'cell': 'ar_eeg'}}"),
    (_sidecar(lambda rows: rows[0].update(id=7)),
     lambda rows: f"variant: a sidecar row's id, participant and cell must be strings: {str(rows[0])[:200]}"),
    (_sidecar(lambda rows: rows.append(copy.deepcopy(rows[0]))),
     f"variant: two sidecar rows for cell ar_eeg, seed 312, unit {U0}"),
    (_sidecar(lambda rows: rows[0].update(participant="P2")), f"variant: unit {U0} has two participants (P2, P1)"),
    (_sidecar(lambda rows: rows[0].update(scores=[])),
     f"variant: unit {U0} (cell ar_eeg, seed 312) has no valid {BLEU} stats: corpus_bleu stats must be a list of 4 "
     "numbers, got None"),
    (_sidecar(lambda rows: rows[0]["scores"].pop(WER)),
     f"variant: unit {U0} (cell ar_eeg, seed 312) has no valid {WER} stats: ratio stats must be a list of 2 numbers, "
     "got None"),
    (_sidecar(lambda rows: rows.__setitem__(slice(None), [r for r in rows if r["seed"] != 2312])),
     "variant: the sidecar's seeds [312, 1312] are not the record's [312, 1312, 2312]"),
    (_sidecar(_empty_references),
     f"variant: ar_eeg / {WER} / seed 312: ratio: the denominator sums to 0 (every reference is empty)"),
    (_record(lambda rec: rec["summary"]["ar_eeg"][BLEU]["seeds"].pop("312")),
     f"variant: the record's summary has no ar_eeg / {BLEU} / seed 312"),
    (_record(lambda rec: rec.update(guards={"ok": False, "failed": []})), "variant: guard(s) failed: guards.ok is false"),
    (_record(lambda rec: rec["units"]["metrics"][ROUGE].update(agg="median")),
     f"variant: units.metrics[{ROUGE!r}]: unknown agg 'median' (one of {', '.join(U.AGGS)})"),
    (_record(lambda rec: rec["units"]["metrics"][BLEU].update(order=0)),
     f"variant: units.metrics[{BLEU!r}]: corpus_bleu needs an integer order >= 1, got 0"),
    (_record(lambda rec: rec["units"]["metrics"][BLEU].update(order=True)),
     f"variant: units.metrics[{BLEU!r}]: corpus_bleu needs an integer order >= 1, got True"),
])
def test_each_invalid_case_exits_5_with_its_reason(tmp_path, monkeypatch, capsys, edit, reason):
    """From a review: one case per check in Arm.check_record, Arm.load and Arm.check_summary that no other test
    reached, each through the entry point: exit 5 and the exact reason. A missing sidecar is not FileNotFoundError."""
    a = arm_rows(units(0), np.random.default_rng(1))
    vd, ad = write_eval(tmp_path / "v", a, "variant"), write_eval(tmp_path / "a", a, "anchor")
    rows = copy.deepcopy(a)
    edit(vd, rows)
    got, doc, out = run_main(monkeypatch, capsys, request(vd, ad))
    assert (got, doc["verdict"], doc["reasons"]) == (5, "invalid", [reason(rows) if callable(reason) else reason]), doc
    strict_json(out.out)


def test_a_recomputed_summary_value_that_is_not_finite_is_invalid(tmp_path, monkeypatch, capsys):
    """The check_summary backstop: the row checks leave no way to a non-finite value, so unit_stats.value is made to
    return one."""
    r = scenario(tmp_path)  # before the patch: the fixture's summaries use unit_stats.value too
    monkeypatch.setattr(C.unit_stats, "value", lambda decl, rows: float("inf"))
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"][0].startswith(f"variant: ar_eeg / {BLEU} / seed 312 is not a finite number (inf from the "
                                        "stats, "), doc["reasons"]
    strict_json(out.out)


@pytest.mark.parametrize("value,reason", [
    (lambda self, idx: float("nan"), "a computed statistic is not finite: metrics."),
    (lambda self, idx: 1 / 0, "a statistic cannot be computed (ZeroDivisionError: division by zero)"),
    (lambda self, idx: math.exp(1000), "a statistic cannot be computed (OverflowError: math range error)"),
    (lambda self, idx: math.log(0), "a statistic cannot be computed (ValueError: math domain error)"),
])
def test_a_statistic_that_cannot_be_computed_is_invalid_not_a_crash(tmp_path, monkeypatch, capsys, value, reason):
    """From a review, the backstop: the checks on the statistics leave no way to these, so _Sums.value is made to fail.
    A non-finite value or an arithmetic error is invalid, with no partial statistics, never exit 1."""
    r = scenario(tmp_path, gain={"ar_eeg": 0.06})
    monkeypatch.setattr(C._Sums, "value", value)
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"][0].startswith(reason), doc["reasons"]
    assert not any(k in doc for k in STATISTICS)
    strict_json(out.out)


def test_a_sidecar_with_a_corrupt_deflate_stream_is_invalid(tmp_path):
    """From a review: a flipped byte inside the deflate stream raises zlib.error, which is not an OSError, EOFError or
    ValueError and escaped as exit 1. Every byte of the stream is flipped in turn, with the record's sha256 recomputed
    each time, so only the stream is wrong."""
    r = scenario(tmp_path)
    vd = Path(r["variant"])
    raw = gzip.decompress((vd / "units.jsonl.gz").read_bytes()).splitlines(keepends=True)
    blob = gzip.compress(b"".join(raw[:20]), mtime=0)  # a 10-byte header (no file name), the stream, an 8-byte trailer
    reasons = []
    for i in range(10, len(blob) - 8):
        bad = blob[:i] + bytes([blob[i] ^ 0xFF]) + blob[i + 1:]
        try:
            gzip.decompress(bad)
            continue  # this flip still decompresses: nothing to check
        except Exception:
            pass
        (vd / "units.jsonl.gz").write_bytes(bad)
        edit_record(vd, lambda rec: rec["units"].update(sha256=hashlib.sha256(bad).hexdigest()))
        d = C.compare(r)
        assert d["verdict"] == "invalid", (i, d.get("reasons"), d.get("error"))
        assert d["reasons"][0].startswith("variant: the sidecar cannot be read"), (i, d["reasons"])
        reasons.append(d["reasons"][0])
    assert len(reasons) > 50 and any("while decompressing data" in x for x in reasons), reasons[:5]


@pytest.mark.parametrize("summary", [[], "ar_eeg", None])
def test_a_summary_that_is_not_an_object_is_invalid(tmp_path, summary):
    r = scenario(tmp_path)
    rec_path = Path(r["against"]) / "record.json"
    rec = json.loads(rec_path.read_text())
    rec["summary"] = summary
    rec_path.write_text(json.dumps(rec))
    d = C.compare(r)
    assert d["verdict"] == "invalid"
    assert d["reasons"] == [f"against: the record's summary is not an object (got {type(summary).__name__})"]


# ----------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("over,msg", [
    ({"protocol": {"sha256": "proto1"}}, "not comparable: protocol.sha256 differs"),
    ({"protocol": {"labels_sha256": "lab1"}}, "not comparable: protocol.labels_sha256 differs"),
    ({"method_env": {"lock_sha256": "lock1"}}, "not comparable: method_env.lock_sha256 differs"),
    ({"lineage": {"base": {"upstream_tree": "tree1"}}}, "not comparable: lineage.base.upstream_tree differs"),
    ({"split": "val"}, "not comparable: split differs"),
])
def test_arms_that_differ_are_refused(tmp_path, over, msg):
    with pytest.raises(C.NotComparable, match=msg):
        C.compare(scenario(tmp_path, rec_v=over))


def test_different_seeds_or_units_are_refused(tmp_path):
    us = units(0)
    a = arm_rows(us, np.random.default_rng(1))
    v = arm_rows(us, np.random.default_rng(2), seeds=[312, 1312, 9999])
    with pytest.raises(C.NotComparable, match=r"seed lists differ"):
        C.compare(request(write_eval(tmp_path / "v", v, "variant", seeds=[312, 1312, 9999]),
                          write_eval(tmp_path / "a", a, "anchor")))
    v = [r for r in arm_rows(us, np.random.default_rng(2)) if not (r["cell"] == "ar_zero" and r["id"].endswith("0003/P2"))]
    with pytest.raises(C.NotComparable, match=r"cell ar_zero: the runs do not cover the same \(unit, seed\) pairs"):
        C.compare(request(write_eval(tmp_path / "v2", v, "variant"), write_eval(tmp_path / "a2", a, "anchor")))


@pytest.mark.parametrize("edit,msg", [
    (lambda r: r["protocol"].update(headline=WER), "protocol.headline 'wer.jiwer@1' must be one of the primary"),
    (lambda r: r["protocol"]["compare"].update(test="sign_flip"), "compare.test = 'sign_flip' is not implemented"),
    (lambda r: r.update(paired=False), "unpaired comparisons"),
    (lambda r: r["protocol"].update(decoding="teacher_forced"), "the comparison outcome needs autoregressive decoding"),
    (lambda r: r["protocol"]["compare"].update(brain_specific=[]), "compare.brain_specific must name at least one"),
    (lambda r: r["protocol"]["compare"].pop("brain_specific"), "compare.brain_specific must name at least one"),
    (lambda r: r["protocol"]["compare"].update(seeds_min=1), r"compare.seeds_min must be an integer >= 2"),
    (lambda r: r["protocol"].update(sha256="proto9"), "not comparable: the runs' protocol.sha256"),
    (lambda r: r["protocol"]["metrics"].update(report=["bleu4.torchmetrics_word@1"]), "not comparable: the runs do not score"),
])
def test_bad_requests_are_refused(tmp_path, edit, msg):
    r = scenario(tmp_path)
    edit(r)
    with pytest.raises(C.CompareError, match=msg):
        C.compare(r)


@pytest.mark.parametrize("seed", [-1, "abc", float("nan"), float("inf"), 1.5, True, None])
def test_a_bad_rng_seed_is_a_bad_request(tmp_path, monkeypatch, capsys, seed):
    """An unchecked rng_seed failed inside the statistics, which the statistics backstop reported as invalid (exit 5).
    It is a bad request (exit 1). A missing rng_seed is 0."""
    r = scenario(tmp_path)
    r["rng_seed"] = seed
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc) == (1, {"ok": False, "error": f"rng_seed must be a non-negative integer, got {seed!r}"})
    strict_json(out.out)


def test_the_rng_seed_reaches_every_draw(tmp_path, monkeypatch):
    """From a review: every _rng call takes the request's seed, with the salts of all four kinds of draw (1 metrics,
    2 per seed, 3 DiD, 4 per participant); a literal 0 at any call site fails this."""
    r = scenario(tmp_path, gain={"ar_eeg": 0.06})
    r.pop("rng_seed")
    d = C.compare(r)
    r["rng_seed"] = 0
    assert C.compare(r)["metrics"] == d["metrics"]  # missing means 0
    calls, real = [], C._rng
    monkeypatch.setattr(C, "_rng", lambda seed, *salt: calls.append((seed, salt[0])) or real(seed, *salt))
    r["rng_seed"] = 2 ** 70  # any non-negative integer seeds numpy's SeedSequence
    assert C.compare(r)["verdict"] == "better"
    assert {s for s, _ in calls} == {2 ** 70} and {k for _, k in calls} == {1, 2, 3, 4}, sorted(set(calls))


# ----------------------------------------------------------------------------- entry point
def strict_json(text):
    """The last line parses as strict JSON: a bare NaN, Infinity or -Infinity token (which Rust's serde rejects)
    fails the test. Words like "NaN" inside a string are fine."""
    def bad(token):
        raise AssertionError(f"non-finite JSON token {token} in the output")
    return json.loads(text.strip().splitlines()[-1], parse_constant=bad)


def run_main(monkeypatch, capsys, req):
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(req)))
    code = C.main([])
    out = capsys.readouterr()
    return code, json.loads(out.out.strip().splitlines()[-1]), out


@pytest.mark.parametrize("kw,verdict,code", [
    ({"gain": {"ar_eeg": 0.06}}, "better", 0),
    ({"gain": {"ar_eeg": 0.06}, "seeds": [312, 1312]}, "inconclusive", 6),
    ({"rec_v": {"guards": {"failed": ["key_audit"]}}}, "invalid", 5),
])
def test_main_prints_one_document_and_exits_with_the_verdicts_code(tmp_path, monkeypatch, capsys, kw, verdict, code):
    got, doc, out = run_main(monkeypatch, capsys, scenario(tmp_path, **kw))
    assert (got, doc["ok"], doc["verdict"], doc["exit_code"]) == (code, True, verdict, code)
    assert len(out.out.strip().splitlines()) == 1


def test_main_never_prints_a_non_finite_number(monkeypatch, capsys):
    """Rust's serde rejects NaN and Infinity: a result holding one is an error (exit 1), printed as strict JSON."""
    monkeypatch.setattr(C, "compare", lambda req: {"ok": True, "verdict": "better", "exit_code": 0, "x": float("nan")})
    got, doc, out = run_main(monkeypatch, capsys, {})
    assert got == 1 and doc["ok"] is False and "non-finite" in doc["error"]
    strict_json(out.out)


def test_main_never_prints_a_string_that_is_not_valid_unicode(monkeypatch, capsys):
    """A lone surrogate (from a path, say) has no UTF-8 encoding. out.write raised UnicodeEncodeError after the
    verdict, so the run exited 1 with no result line; now the line is an error document."""
    monkeypatch.setattr(C, "compare", lambda req: {"ok": True, "verdict": "better", "exit_code": 0, "dir": "/r/\udcff"})
    got, doc, out = run_main(monkeypatch, capsys, {})
    assert (got, doc) == (1, {"ok": False, "error": "the result holds a string that is not valid Unicode (a lone "
                                                    "surrogate)"})


def test_main_writes_utf8_whatever_the_locale(monkeypatch):
    """Under the C locale stdout may encode ASCII only; the result is UTF-8 bytes regardless, as Rust reads it."""
    raw = io.BytesIO()
    ascii_out = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", ascii_out)
    monkeypatch.setattr(sys, "stdin", io.StringIO("{}"))
    doc = {"ok": True, "verdict": "better", "exit_code": 0, "reasons": ["m_k ≤ c_k ≤ hyp_len"]}
    monkeypatch.setattr(C, "compare", lambda req: dict(doc))
    assert C.main([]) == 0
    assert json.loads(raw.getvalue().decode("utf-8")) == doc


@pytest.mark.parametrize("edit", [
    lambda rec: rec.update(config="wang-bart_\ud800"),
    lambda rec: rec["summary"].update({"ar_\udcff": {}}),  # a key
])
def test_a_record_string_that_is_not_valid_unicode_is_invalid(tmp_path, monkeypatch, capsys, edit):
    """JSON's "\\ud800" decodes to a lone surrogate, which passed _loads and then broke the output."""
    r = scenario(tmp_path)
    edit_record(r["variant"], edit)
    got, doc, out = run_main(monkeypatch, capsys, r)
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"] == ["variant: record.json cannot be read (a string holds a lone surrogate, which is not "
                              "valid Unicode)"]
    strict_json(out.out)


def test_a_sidecar_string_that_is_not_valid_unicode_is_invalid(tmp_path, monkeypatch, capsys):
    a = arm_rows(units(0), np.random.default_rng(1))
    vd = write_eval(tmp_path / "v", a, "variant")
    v = copy.deepcopy(a)
    v[0]["id"] = "zuco1/task1-SR/0000/\ud800"
    rewrite_sidecar(vd, v)
    got, doc, out = run_main(monkeypatch, capsys, request(vd, write_eval(tmp_path / "a", a, "anchor")))
    assert (got, doc["verdict"]) == (5, "invalid"), doc
    assert doc["reasons"] == ["variant: the sidecar cannot be read (line 1): a string holds a lone surrogate, which is "
                              "not valid Unicode"]
    strict_json(out.out)


def test_main_refusal_exits_1(tmp_path, monkeypatch, capsys):
    got, doc, _ = run_main(monkeypatch, capsys, scenario(tmp_path, rec_v={"protocol": {"manifest_sha256": "x"}}))
    assert got == 1 and doc == {"ok": False, "error": "not comparable: protocol.manifest_sha256 differs ('x' vs 'man0')"}


# ----------------------------------------------------------------------------- text-derived sidecars
def text_rows(rows):
    return [{"id": r["id"], "participant": r["participant"], "seed": r["seed"], "cell": r["cell"],
             "scores": {BLEU: U.bleu_unit(r["hyp"], r["ref"], 1), WER: U.wer_unit(r["hyp"], r["ref"]),
                        ROUGE: [0.0]}} for r in rows]


def test_sidecars_built_from_e25_shaped_text_compare_end_to_end(tmp_path):
    base = compare_text.pairs(cells=compare_text.CELLS[:4] + ("tf_eeg",))
    better = compare_text.pairs(cells=compare_text.CELLS[:4] + ("tf_eeg",), keep={"ar_eeg": 0.6}, seed=1)
    a = write_eval(tmp_path / "a", text_rows(base), "anchor")
    v = write_eval(tmp_path / "v", text_rows(better), "variant")
    d = C.compare(request(v, a))
    assert d["verdict"] == "better", d["reasons"]
    assert d["cells"]["ar_eeg"]["metrics"][BLEU]["variant"] > d["cells"]["ar_eeg"]["metrics"][BLEU]["against"] + 0.2
    d = C.compare(request(write_eval(tmp_path / "v2", text_rows(base), "variant"), a))
    assert d["verdict"] == "no_detectable_difference" and d["metrics"][BLEU]["p_raw"] == 1.0


def test_control_cells_with_no_matched_4gram_score_bleu_0_end_to_end(tmp_path):
    """On ZuCo the zero-input and shuffled controls can match no 4-gram over the whole test set.
    BLEU-4 is then 0 (torchmetrics, no smoothing), never log(0), and compare still reaches a verdict with both DiDs.
    ar_zero decodes nothing; ar_shuffled interleaves the reference's words with a filler, so it matches words and has
    candidate 4-grams, but matches no bigram or longer."""
    bleu4 = "bleu4.torchmetrics_word@1"
    metrics = {bleu4: {"agg": "corpus_bleu", "order": 4, "higher_is_better": True}, WER: METRICS[WER]}
    control = {"ar_zero": lambda ref: "", "ar_shuffled": lambda ref: " ".join(w + " zz" for w in ref.split())}

    def rows(pairs):
        out = []
        for r in pairs:
            hyp = control[r["cell"]](r["ref"]) if r["cell"] in control else r["hyp"]
            out.append({"id": r["id"], "participant": r["participant"], "seed": r["seed"], "cell": r["cell"],
                        "scores": {bleu4: U.bleu_unit(hyp, r["ref"], 4), WER: U.wer_unit(hyp, r["ref"])}})
        return out

    cells = compare_text.CELLS[:4] + ("tf_eeg",)
    a = rows(compare_text.pairs(cells=cells))
    v = rows(compare_text.pairs(cells=cells, keep={"ar_eeg": 0.6}, seed=1))
    for arm in (a, v):
        for c in control:
            sums = np.sum([r["scores"][bleu4] for r in arm if r["cell"] == c], axis=0)
            assert sums[3] == 0, (c, sums)  # M_4 = 0 over the whole cell
            if c == "ar_shuffled":
                assert sums[0] > 0 and sums[7] > 0 and sums[1] == 0, sums  # words match, 4-grams exist, no bigram
    d = C.compare(request(write_eval(tmp_path / "v", v, "variant", metrics=metrics),
                          write_eval(tmp_path / "a", a, "anchor", metrics=metrics),
                          primary=(bleu4,), report=(WER,), headline=bleu4))
    assert d["verdict"] == "better", d["reasons"]
    for c in control:
        m = d["cells"][c]["metrics"][bleu4]
        assert (m["variant"], m["against"], m["variant_sd"], m["against_sd"]) == (0.0, 0.0, 0.0, 0.0), m
    assert all(d["did"][k]["passes"] for k in ("zero", "shuffled")), d["did"]


# ----------------------------------------------------------------------------- unit statistics
def test_bleu_unit_statistics_and_the_corpus_formula():
    s = U.bleu_unit("the cat sat on the mat", "the cat is on the mat", 2)
    assert s == [5, 3, 6, 5, 6, 6]
    assert U.bleu_from_sums(s, 2) == pytest.approx((5 / 6 * 3 / 5) ** 0.5, abs=1e-15)  # H = R: BP = 1
    short = U.bleu_unit("the cat", "the cat is on the mat", 1)
    assert short == [2, 2, 2, 6] and U.bleu_from_sums(short, 1) == pytest.approx(np.exp(1 - 6 / 2), abs=1e-15)
    assert U.bleu_unit("", "a b", 2) == [0, 0, 0, 0, 0, 2] and U.bleu_from_sums([0, 0, 0, 0, 0, 2], 2) == 0.0
    assert U.bleu_from_sums([3, 0, 5, 4, 6, 6], 2) == 0.0  # any M_k = 0
    assert U.value(METRICS[BLEU], [[1, 2, 2, 2], [1, 1, 1, 3]]) == pytest.approx(2 / 3 * np.exp(1 - 5 / 3))


@pytest.mark.parametrize("decl,stats,msg", [
    (METRICS[BLEU], [1, 2, 2], "must be a list of 4 numbers"),
    (METRICS[BLEU], [1, 2, 2, True], "must be finite numbers"),
    (METRICS[BLEU], [float("nan"), 2, 2, 2], "must be finite numbers"),
    (METRICS[BLEU], [-1, 2, 2, 2], "cannot be negative"),
    (METRICS[BLEU], [3, 2, 2, 2], "matches <= candidate n-grams <= hypothesis length"),
    (METRICS[BLEU], [1, 2, 0, 2], "matches <= candidate n-grams <= hypothesis length"),
    (METRICS[WER], [1, -2], "cannot be negative"),
    (METRICS[ROUGE], [float("inf")], "must be finite numbers"),
    (METRICS[ROUGE], [2 ** 60], r"no larger than 2\^53"),
    (METRICS[WER], [0.5, 2], "must be whole numbers"),
    (METRICS[BLEU], [5e-324, 2, 2, 2], "must be whole numbers"),  # m / c underflows to 0: a math domain error before
])
def test_check_unit_refuses_malformed_statistics(decl, stats, msg):
    with pytest.raises(U.StatsError, match=msg):
        U.check_unit(decl, stats)


def test_check_unit_accepts_what_the_scorer_writes():
    for hyp, ref in [("the cat sat on the mat", "the cat is on the mat"), ("", "a b"), ("a a a a", "a")]:
        U.check_unit({"agg": "corpus_bleu", "order": 4}, U.bleu_unit(hyp, ref, 4))
        U.check_unit(METRICS[WER], U.wer_unit(hyp, ref))
    U.check_unit(METRICS[ROUGE], [0.0])


@pytest.mark.parametrize("sums", [[3, 0, 2, 2], [1, 1, 0, 2], [-1, 2, 2, 2]])
def test_bleu_from_malformed_sums_is_a_stats_error_not_a_crash(sums):
    """These used to raise ZeroDivisionError or ValueError (math domain error)."""
    with pytest.raises(U.StatsError, match="not counts"):
        U.bleu_from_sums(sums, 1)


def test_wer_unit_statistics():
    assert U.wer_unit("a b c", "a x c d") == [2, 4]
    assert U.wer_unit("", "a b") == [2, 2] and U.wer_unit("a b", "a b") == [0, 2]
    assert U.value(METRICS[WER], [[2, 4], [1, 6]]) == 0.3
    with pytest.raises(U.StatsError, match="denominator sums to 0"):
        U.value(METRICS[WER], [[1, 0]])
    with pytest.raises(U.StatsError, match="expected 4"):
        U.value(METRICS[BLEU], [[1, 2, 3]])
    with pytest.raises(U.StatsError, match="unknown agg"):
        U.stats_len({"agg": "median"})


def test_unit_stats_is_python_38_and_stdlib_only():
    src = Path(U.__file__).read_text()
    tree = ast.parse(src, feature_version=(3, 8))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= {"math", "collections"}


# ----------------------------------------------------------------------------- audit.swap_test unchanged
def swap_test_before(metric, t, p_real, p_ctrl, seed, n_perm, rng, cells=None):
    """synaptext/audit.py swap_test as it was on main at d87c0ad, verbatim (docstring dropped)."""
    obs = metric.better(_value(metric, t, p_real, seed, cells)[0], _value(metric, t, p_ctrl, seed, cells)[0])
    hits = 0
    for _ in range(n_perm):
        m = rng.random(len(p_real)) < 0.5
        a, b = np.where(m, p_ctrl, p_real), np.where(m, p_real, p_ctrl)
        hits += metric.better(_value(metric, t, a, seed, cells)[0], _value(metric, t, b, seed, cells)[0]) >= obs - 1e-12
    return obs, float((1 + hits) / (1 + n_perm))


@pytest.mark.parametrize("name", ["accuracy", "balanced_accuracy", "wer"])
def test_swap_test_without_pair_is_unchanged(name):
    rng = np.random.default_rng(5)
    n = 90
    if name == "wer":
        words = np.array(["a", "b", "c", "d"])
        t = np.array([" ".join(rng.choice(words, 4)) for _ in range(n)], dtype=object)
        p1 = np.array([" ".join(rng.choice(words, 4)) for _ in range(n)], dtype=object)
        p2 = np.array([" ".join(rng.choice(words, 3)) for _ in range(n)], dtype=object)
    else:
        t, p1, p2 = rng.integers(0, 3, n), rng.integers(0, 3, n), rng.integers(0, 3, n)
    seed = np.repeat([1, 2, 3], n // 3)
    m = Metric(name)
    new = swap_test(m, t, p1, p2, seed, 200, np.random.default_rng(9))
    old = swap_test_before(m, t, p1, p2, seed, 200, np.random.default_rng(9))
    assert json.dumps(new) == json.dumps(old)


def test_swap_test_pair_swaps_a_units_rows_together():
    """With one label for every row each draw swaps everything or nothing, so the null is {+obs, -obs}."""
    t = np.array([0, 1, 1, 0, 1, 1])
    real, ctrl = np.array([0, 1, 1, 0, 1, 1]), np.array([1, 1, 0, 0, 0, 1])
    seed = np.array([1, 1, 1, 2, 2, 2])
    obs, p = swap_test(Metric("accuracy"), t, real, ctrl, seed, 400, np.random.default_rng(0), pair=["u"] * 6)
    assert obs == pytest.approx(0.5)
    assert 0.4 < p < 0.6  # about half the draws swap all rows and give -obs


# ----------------------------------------------------------------------------- compare.unit = "text"
READERS = [f"P{k:02d}" for k in range(12)]
GAIN = [3, 2, 1, 1, -1, -2]  # matched words of ten the variant adds on each of six sentences, whoever read it


def manifest(tmp, text_of):
    p = tmp / "split.json"
    p.write_text(json.dumps({"units": [{"id": i, "participant": i.split("/")[-1], "role": "test",
                                        "text_key_sha256": t} for i, t in text_of.items()]}))
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def twelve_readers(tmp, unit, texts=None, **cmp_over):
    """Twelve people read the same six sentences, and the sentence alone decides how the arms differ."""
    def rows(gain):
        return [{"id": f"zuco1/task1-SR/{j:04d}/{p}", "participant": p, "seed": s, "cell": c,
                 "scores": {BLEU: [4 + (gain[j] if c == "ar_eeg" else 0), 10, 10, 10], WER: [6, 10], ROUGE: [0.4]}}
                for c in ("ar_eeg", "ar_zero", "ar_shuffled") for s in SEEDS for j in range(6) for p in READERS]
    va = write_eval(tmp / "v" / "test", rows(GAIN), "variant")
    an = write_eval(tmp / "a" / "test", rows([0] * 6), "anchor")
    r = request(va, an, unit=unit, **cmp_over)
    ids = [f"zuco1/task1-SR/{j:04d}/{p}" for j in range(6) for p in READERS]
    r["protocol"]["manifest"] = manifest(tmp, {i: i.split("/")[2] if texts is None else texts(i) for i in ids})
    return r


def test_the_readers_of_a_sentence_swap_together_under_text(tmp_path):
    by_unit = C.compare(twelve_readers(tmp_path / "s", "sample"))
    by_text = C.compare(twelve_readers(tmp_path / "t", "text"))
    assert by_unit["verdict"] == "better" and by_unit["metrics"][BLEU]["p_raw"] < 0.02, "72 coins for six sentences"
    assert by_text["verdict"] == "no_detectable_difference", by_text["reasons"]
    # 17 of the 64 ways to swap six sentences give at least the observed difference
    assert by_text["metrics"][BLEU]["p_one_sided"]["better"] == pytest.approx(17 / 64, abs=0.08)
    assert by_text["did"]["zero"]["p"] == pytest.approx(17 / 64, abs=0.08) and not by_text["did"]["zero"]["passes"]
    for d in (by_unit, by_text):
        assert (d["n_units"], d["n_texts"], d["n_participants"]) == (72, 6, 12)
        assert d["metrics"][BLEU]["diff"] == pytest.approx(sum(GAIN) / 60)
    assert (by_unit["rule"]["unit"], by_text["rule"]["unit"]) == ("sample", "text")
    assert "one coin per unit," in by_unit["rule"]["description"]
    assert "one coin per reference text," in by_text["rule"]["description"]
    assert "72 units hold 6 reference texts" in by_unit["note"] and "note" not in by_text


def test_too_few_texts_for_any_p_below_alpha_is_inconclusive(tmp_path):
    five = C.compare(twelve_readers(tmp_path, "text", texts=lambda i: str(int(i.split("/")[2]) % 5)))
    assert (five["verdict"], five["exit_code"], five["n_texts"]) == ("inconclusive", 6, 5), five["reasons"]
    assert five["reasons"] == ["5 reference texts: their arms can be swapped in only 32 ways, so no p value of the "
                               "headline below 0.05 is possible"]
    assert five["metrics"][BLEU]["p_raw"] >= 0.0625 - 0.02, "computed and shown all the same"


def test_texts_that_occur_once_give_the_same_result_under_both_units(tmp_path):
    by_unit = C.compare(twelve_readers(tmp_path, "sample", texts=lambda i: i))
    by_text = C.compare(twelve_readers(tmp_path, "text", texts=lambda i: i))
    assert "note" not in by_unit and by_unit["n_texts"] == 72
    assert all(by_unit[k] == by_text[k] for k in ("verdict", "metrics", "did", "per_participant", "cells"))


def test_the_text_unit_needs_the_split_manifest_the_protocol_names(tmp_path):
    r = twelve_readers(tmp_path, "text")
    named = r["protocol"].pop("manifest")
    with pytest.raises(C.CompareError, match="needs protocol.manifest"):
        C.compare(r)
    r["protocol"]["manifest"] = {**named, "sha256": "0" * 64}
    with pytest.raises(C.CompareError, match="the protocol states 0000"):
        C.compare(r)
    r["protocol"]["manifest"] = {**named, "path": str(tmp_path / "none.json")}
    with pytest.raises(C.CompareError, match="none.json cannot be read"):
        C.compare(r)
    r["protocol"]["manifest"] = manifest(tmp_path, {"zuco1/task1-SR/0000/P00": "0000"})
    with pytest.raises(C.CompareError, match="does not list 71 of the runs' units"):
        C.compare(r)
    r["protocol"]["compare"]["unit"] = "sample"  # one coin per unit: the texts are only counted, when they are known
    d = C.compare(r)
    assert d["verdict"] == "better" and "n_texts" not in d and "note" not in d
    r["protocol"]["manifest"] = "split.json"
    with pytest.raises(C.CompareError, match="an object with the strings path and sha256"):
        C.compare(r)
    with pytest.raises(C.CompareError, match="'reader' is not one of"):
        C.compare(twelve_readers(tmp_path, "reader"))


# ----------------------------------------------------------------------------- plugin metrics (docs/plugins.md §3)
LAB = "lab:wer.lab@1"


def plugin_scenario(tmp, v_sha="a" * 64, a_sha="a" * 64, listed=True):
    """WER renamed as a plugin's metric; each arm's record lists it with the sha256 of the code that scored it."""
    metrics = {BLEU: METRICS[BLEU], LAB: METRICS[WER]}
    us = units(0)
    rows = {}
    for arm, seed in (("v", 2), ("a", 1)):
        rows[arm] = arm_rows(us, np.random.default_rng(seed))
        for r in rows[arm]:
            r["scores"] = {BLEU: r["scores"][BLEU], LAB: r["scores"][WER]}

    def plugins(sha):
        return [{"name": LAB, "kind": "metric", "source": "entry_point", "dist": "lab", "version": "1",
                 "sha256": sha}] if listed else []
    va = write_eval(tmp / "v" / "test", rows["v"], "variant", metrics=metrics, plugins=plugins(v_sha))
    an = write_eval(tmp / "a" / "test", rows["a"], "anchor", metrics=metrics, plugins=plugins(a_sha))
    return request(va, an, primary=(BLEU,), report=(LAB,))


def test_a_plugin_metric_scored_by_the_same_code_is_compared(tmp_path):
    d = C.compare(plugin_scenario(tmp_path))
    assert d["verdict"] != "invalid" and LAB in d["metrics"], d.get("reasons")


def test_a_plugin_metric_scored_by_different_code_is_refused(tmp_path):
    with pytest.raises(C.NotComparable, match="plugin metric lab:wer.lab@1 was scored by different code"):
        C.compare(plugin_scenario(tmp_path, a_sha="b" * 64))


def test_a_plugin_metric_without_its_provenance_is_invalid(tmp_path):
    d = C.compare(plugin_scenario(tmp_path, listed=False))
    assert d["verdict"] == "invalid" and "is a plugin's, but the record's `plugins` does not list it" in d["reasons"][0]
