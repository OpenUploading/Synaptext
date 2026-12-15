"""E4.5, MEG-XL side (families/listening_meg/run_e45_megxl.py): re-scoring of E4.3's saved predictions."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from families.listening_meg import run_e45_brainmagick as rbe
from families.listening_meg import run_e45_megxl as rxe
from families.listening_meg import run_megxl as rx

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]


def fake(n=3000, vocab=300, dim=16, signal=0.0, seed=0):
    """Predictions, frequency-ordered labels (smaller label = more frequent) and vocabulary embeddings."""
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(vocab, dim))
    labels = np.minimum(rng.geometric(0.02, size=n) - 1, vocab - 1)
    pred = signal * emb[labels] + rng.normal(size=(n, dim))
    return pred, labels, emb


@pytest.mark.parametrize("size", [20, 50, 100, 250])
def test_top_sets_score_as_upstreams_function(size):
    pred, labels, emb = fake(signal=0.7)
    keep = labels < size
    top = rxe.top_sets(pred[keep], emb, size)
    assert rxe.balanced(top, labels[keep]) == rx.balanced_topk(pred, labels, emb, size, rx.K)


def test_size_scores_keep_the_n_most_frequent_words_and_their_null_sits_at_chance():
    pred, labels, emb = fake(signal=0.0)
    for n in (20, 50, 250):
        s = rxe.size_scores(pred, labels, emb, n, 200, np.random.default_rng(1))
        assert s["n_samples"] == int((labels < n).sum()) and s["chance"] == min(1.0, 10 / n)
        assert abs(s["label_permutation_null"]["mean"] - 10 / n) < 0.03
        assert abs(s["balanced_top10"] - 10 / n) < 0.06
    strong = rxe.size_scores(*fake(signal=3.0), 50, 100, np.random.default_rng(2))
    assert strong["balanced_top10"] > 0.9 and strong["label_permutation_null"]["p"] == 1 / 101


def test_noise_scores_use_the_same_sets():
    pred, labels, emb = fake()
    z = rxe.noise_scores(pred, labels, emb, 100)
    assert z["balanced_top10"] == rx.balanced_topk(pred, labels, emb, 100, 10) and z["chance"] == 0.1


def write_seed(d: Path, seed: int, signal: float):
    d.mkdir(parents=True)
    pred, labels, emb = fake(signal=signal, seed=seed)
    np.savez(d / "best_test_predictions.npz", predicted_embeddings=pred, word_label=labels)
    np.savez(d / "target_embeddings.npz", target_embeddings=emb, words=np.array([f"w{i}" for i in range(len(emb))]))
    zp, zl, _ = fake(signal=0.0, seed=seed + 100)
    np.savez(d / "best_test_random_noise_predictions.npz", predicted_embeddings=zp, word_label=zl)
    return rx.balanced_topk(pred, labels, emb)


def test_main_scores_every_seed_checks_e43s_values_and_applies_the_criterion(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "20261208T233757Z-megxl"
    rec = {"run_id": run.name, "seeds": [42, 43, 44], "train_pct": [1.0], "bench_commit": "x", "dataset": "libribrain",
           "upstream": {}, "models": {}, "checkpoint": "c", "split_units": {}, "n_participants": 1,
           "subjects": ["sub-0"], "per_run": {}}
    for s in rec["seeds"]:
        rec["per_run"][rx.seed_key(1.0, s)] = {rx.METRIC: write_seed(run / rx.seed_key(1.0, s), s, 1.0)}
    (tmp_path / rxe.E43_RECORD).parent.mkdir(parents=True)
    (tmp_path / rxe.E43_RECORD).write_text(json.dumps(rec))
    monkeypatch.setattr(rxe, "REPO", tmp_path)
    monkeypatch.setattr(rxe, "N_PERM", 50)
    seen = {}
    monkeypatch.setattr(rxe, "write_record", lambda fam, meth, rid, payload: seen.update(payload) or tmp_path / "r")
    assert rxe.main(["--e43-run", str(run), "--run-id", "t"]) == 0
    assert seen["experiment"] == "E4.5" and seen["passed"] is True and sorted(seen["per_seed"]) == sorted(rec["per_run"])
    assert [e["N"] for e in seen["sizes"]] == rxe.SIZES and seen["setup_differences"] == rxe.SETUP_DIFFERENCES
    # a recorded value that differs from the re-scoring is refused
    rec["per_run"]["pct1_seed43"][rx.METRIC] += 1e-9
    (tmp_path / rxe.E43_RECORD).write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="pct1_seed43"):
        rxe.main(["--e43-run", str(run)])
    with pytest.raises(SystemExit, match="not E4.3's recorded run"):
        rxe.main(["--e43-run", str(tmp_path)])


def test_the_criterion_is_the_n50_null_mean_within_two_points():
    def seed(null50):
        sizes = [{"N": n, "balanced_top10": 0.6, "n_samples": 10, "n_words_present": 5,
                  "label_permutation_null": {"mean": null50 if n == 50 else 10 / n, "p": 0.001}} for n in rxe.SIZES]
        return {"sizes": sizes, "noise_input": [{"N": n, "balanced_top10": 10 / n} for n in rxe.SIZES]}
    assert rxe.summarise({"a": seed(0.199), "b": seed(0.181), "c": seed(0.219)})["passed"] is True
    assert rxe.summarise({"a": seed(0.199), "b": seed(0.225), "c": seed(0.2)})["passed"] is False
    assert rxe.BAND == (0.18, 0.22) and rxe.CRITERION_N == 50


def test_e43_record_is_the_100pct_run_with_three_seeds():
    rec = json.loads((REPO / rxe.E43_RECORD).read_text())
    assert rec["train_pct"] == [1.0] and rec["seeds"] == [42, 43, 44]
    assert sorted(rec["per_run"]) == sorted(rx.seed_key(1.0, s) for s in rec["seeds"])


def test_the_e45_entry_lists_both_sides_setup_differences():
    exp = next(e for e in tomllib.loads((REPO / "pipeline/experiments.toml").read_text())["experiment"]
               if e["id"] == "E4.5")
    assert exp["setup_differences"] == ([f"brainmagick: {d}" for d in rbe.SETUP_DIFFERENCES]
                                        + [f"MEG-XL: {d}" for d in rxe.SETUP_DIFFERENCES])
    assert exp["methods"] == ["brainmagick_gwilliams_controls", rxe.METHOD]


def test_step_script_reads_e43s_state_read_only_and_keeps_none():
    text = (REPO / "families/listening_meg/azure_e45_megxl.sh").read_text()
    assert "# az-input megxl\n" in text and "# az-no-sync\n" in text
    assert re.search(r"-m families\.listening_meg\.run_e45_megxl --e43-run \"\$RUN\"", text)
    assert "AZ_TIMEOUT=" in text and "synaptext run" not in text
