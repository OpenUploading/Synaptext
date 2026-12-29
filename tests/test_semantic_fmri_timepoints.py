"""families/semantic_fmri/timepoints.py (E5.4): upstream's 20 s window grid and word segmentation, the grid checks
against the saved decode and null sequences, the per-window significance on known answers (and its agreement with
record_tang2023.py's frac_windows_q05), and a record written end to end. Synthetic inputs only: no GPU, no dataset."""
import hashlib
import json

import numpy as np
import pytest

from families.semantic_fmri import record_tang2023 as rec
from families.semantic_fmri import timepoints as tp

TASK = "wheretheressmoke"


# ---- windowing: upstream utils_eval.windows / segment_data -----------------------------------------------------------

def test_windows_of_wheretheressmoke_match_upstream_grid():
    w = tp.windows(10, 592, 20)
    assert len(w) == 563  # centres 20..582: the 563 windows of the E5.2 S1 record
    assert w[0] == (10, 30) and w[-1] == (572, 592)
    assert all(e - s == 20 for s, e in w)
    assert all(b[0] - a[0] == 1 for a, b in zip(w, w[1:]))  # one window per second


def test_windows_truncate_bounds_like_upstream():
    # upstream casts start/end with int() (truncation, not rounding) and half = int(duration / 2)
    assert tp.windows(10.9, 592.9, 20) == tp.windows(10, 592, 20)
    assert tp.windows(0, 25, 20) == [(0, 20), (1, 21), (2, 22), (3, 23), (4, 24), (5, 25)]
    assert tp.windows(0, 19, 20) == []  # span shorter than a window
    assert tp.windows(0, 10, 5) == [(c - 2, c + 2) for c in range(2, 9)]  # odd duration: half = 2
    assert tp.windows(0, 30, 20, step=5) == [(0, 20), (5, 25), (10, 30)]


def test_segment_data_is_half_open():
    times = [9.999, 10.0, 15.0, 29.999, 30.0]
    words = ["a", "b", "c", "d", "e"]
    assert tp.segment_data(words, times, [(10, 30), (15, 35)]) == [["b", "c", "d"], ["c", "d", "e"]]
    assert list(tp.window_counts(times, [(10, 30), (15, 35)])) == [3, 3]


def _decode(n_words=60, span=(10, 50), seed=0):
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(span[0] - 5, span[1] + 5, n_words))
    words = [f"w{i}" for i in range(n_words)]
    return words, times


def test_check_grid_accepts_nulls_on_the_decode_times():
    words, times = _decode()
    cut = tp.windows(10, 50, 20)
    nulls = [[f"n{j}_{i}" for i in range(len(times))] for j in range(5)]
    counts = tp.check_grid(cut, words, times, nulls, len(cut))
    assert list(counts) == [len(s) for s in tp.segment_data(words, times, cut)]


def test_check_grid_refusals():
    words, times = _decode()
    cut = tp.windows(10, 50, 20)
    ok_null = [["x"] * len(times)]
    with pytest.raises(ValueError, match="windows"):
        tp.check_grid(cut, words, times, ok_null, len(cut) + 1)  # scores on another grid
    with pytest.raises(ValueError, match="times"):
        tp.check_grid(cut, words[:-1], times, ok_null, len(cut))
    with pytest.raises(ValueError, match="null sequence 0"):
        tp.check_grid(cut, words, times, [["x"] * (len(times) - 1)], len(cut))


# ---- significance --------------------------------------------------------------------------------------------------

def test_window_significance_known_answers():
    rng = np.random.default_rng(1)
    null = rng.uniform(0, 1, (40, 4))
    obs = np.array([2.0, 2.0, -1.0, 0.5])
    s = tp.window_significance(obs, null)
    # p = 1/41, 1/41, 1, ~0.5; BH over 4 windows: q = 2/41 < 0.05 for the first two only
    assert s["n_windows"] == 4 and s["n_null"] == 40
    assert s["frac_q05"] == 0.5 and s["n_q05"] == 2 and s["frac_p05"] == 0.5
    assert s["min_p"] == pytest.approx(1 / 41, abs=1e-6)
    rank = (1 + 1 + 0 + np.mean(null[:, 3] < 0.5)) / 4
    assert s["mean_percentile_rank"] == pytest.approx(rank, abs=1e-4)
    # sorted p: 1/41, 1/41, ~0.5, 1 -> BH q of the first two = (1/41) * 4 / 2 = 2/41
    assert s["min_q"] == pytest.approx(2 / 41, abs=1e-6)
    assert s["n_p_floor"] == 2 and s["frac_tied_with_a_null"] == 0.0


def test_window_significance_ties_count_against_the_window():
    null = np.ones((9, 2))
    s = tp.window_significance([1.0, 1.0], null)  # ties: p = (1 + 9) / 10 = 1
    assert s["frac_p05"] == 0.0 and s["mean_percentile_rank"] == 0.0
    assert s["frac_tied_with_a_null"] == 1.0 and s["n_p_floor"] == 0 and s["min_q"] == 1.0


def test_window_significance_bh_needs_enough_windows_at_the_floor():
    # 563 windows, 200 nulls (the E5.2-E5.4 shapes): every window at the p floor 1/201 with BH needs
    # 1/201 * 563 / k < 0.05, i.e. k >= 57 such windows (56 gives q = 0.0500). 55 windows above all their nulls pass
    # nothing, 57 pass all 57.
    null = np.zeros((200, 563))
    for n_top, n_pass in ((55, 0), (57, 57)):
        obs = np.full(563, -1.0)
        obs[:n_top] = 1.0
        s = tp.window_significance(obs, null)
        assert s["n_p_floor"] == n_top and s["n_q05"] == n_pass and s["frac_p05"] == round(n_top / 563, 4)
    # Windows at the floor are not needed: with one null above every score (p = 2/201, none at the floor), 113 windows
    # pass and 112 do not (2/201 * 563 / 112 = 0.0500).
    null[0] = 2.0
    for n_top, n_pass in ((112, 0), (113, 113)):
        obs = np.full(563, -1.0)
        obs[:n_top] = 1.0
        s = tp.window_significance(obs, null)
        assert s["n_p_floor"] == 0 and s["n_q05"] == n_pass


def test_window_significance_shape_mismatch():
    with pytest.raises(ValueError, match="windows"):
        tp.window_significance([1.0, 2.0, 3.0], np.zeros((10, 2)))


def _saved_outputs(tmp_path, subject="S1", segment=(10, 50), n_null=200, seed=2):
    """Decode and score files shaped like run_decoder.py / patched evaluate_predictions.py output."""
    rng = np.random.default_rng(seed)
    words, times = _decode(span=segment, seed=seed)
    n_win = len(tp.windows(*segment, 20))
    ws, ss, wn, sn = {}, {}, {}, {}
    for m in rec.METRICS:
        k = (TASK, m)
        wn[k] = rng.uniform(0, 1, (n_null, n_win))
        ws[k] = np.where(np.arange(n_win) % 3 == 0, 5.0, -1.0)  # every third window above every null, the rest below
        sn[k] = wn[k].mean(1)
        ss[k] = ws[k].mean()
    null_words = np.empty(n_null, dtype=object)
    for i in range(n_null):
        null_words[i] = np.array([f"n{i}_{j}" for j in range(len(times))])
    score = tmp_path / "scores" / subject / "perceived_speech" / f"{TASK}.npz"
    decode = tmp_path / "results" / subject / "perceived_speech" / f"{TASK}.npz"
    score.parent.mkdir(parents=True)
    decode.parent.mkdir(parents=True)
    np.savez(score, window_scores=np.array(ws, dtype=object), story_scores=np.array(ss, dtype=object),
             window_null_scores=np.array(wn, dtype=object), story_null_scores=np.array(sn, dtype=object),
             null_words=null_words, n_null=n_null)
    np.savez(decode, words=np.array(words), times=np.array(times))
    work = tmp_path / "work"
    (work / "data_test").mkdir(parents=True)
    (work / "data_test" / "eval_segments.json").write_text(json.dumps({TASK: list(segment)}))
    return score, decode, work, n_win


def test_summarise_agrees_with_the_run_record(tmp_path):
    score, decode, _, n_win = _saved_outputs(tmp_path)
    per_metric, grid, n_null = tp.summarise(score, decode, (10, 50), TASK)
    assert n_null == 200 and grid["n_windows"] == n_win == 21 and grid["first"] == [10, 30]
    by_record, _ = rec.summarise(score, TASK)
    for key in rec.METRICS.values():
        assert per_metric[key]["frac_q05"] == by_record[key]["frac_windows_q05"]
        assert per_metric[key]["frac_p05"] == by_record[key]["frac_windows_p05"]
    # windows 0, 3, ..., 18 at the p floor 1/201, the other 14 at p = 1: BH q = (1/201) * 21 / 7 < 0.05 for the 7
    assert per_metric["bertscore"]["n_q05"] == 7 and per_metric["bertscore"]["frac_q05"] == round(7 / 21, 4)
    assert per_metric["bertscore"]["mean_percentile_rank"] == round(7 / 21, 4)


def test_summarise_refuses_scores_on_another_grid(tmp_path):
    score, decode, _, _ = _saved_outputs(tmp_path)
    with pytest.raises(ValueError, match="windows"):
        tp.summarise(score, decode, (10, 51), TASK)  # one window more than was scored


def test_main_writes_the_record(tmp_path, monkeypatch):
    score, decode, work, _ = _saved_outputs(tmp_path)
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    rc = tp.main(["--subjects", "S1", "--source-experiment", "E5.6", "--score-dir", str(tmp_path / "scores"),
                  "--result-dir", str(tmp_path / "results"), "--work", str(work), "--run-id", "t1", "--results-root",
                  str(tmp_path / "res"), "--note", "n1"])
    assert rc == 0
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_timepoints" / "t1.json").read_text())
    assert r["method"] == "tang2023_timepoints" and r["subjects"] == ["S1"] and r["notes"] == ["n1"]
    frac = r["S1"]["bertscore"]["frac_q05"]
    assert r["frac_windows_bertscore_q05"] == frac and r["within_criterion"] == (0.62 <= frac <= 0.92)
    assert r["recomputed_from"]["scores_sha256"] == hashlib.sha256(score.read_bytes()).hexdigest()
    assert r["recomputed_from"]["decode_sha256"] == hashlib.sha256(decode.read_bytes()).hexdigest()
    assert r["comparison"] == []
    assert r["source_experiment"] == "E5.6"  # the caller's, not a per-subject default
    # ED Fig. 5a was read on 2026-12-10 (SPEC.md section 4a): the old text still said it was not checked
    assert r["criterion"] == "BERTScore share within 62%-92% (EXPERIMENTS.md E5.4; 72-82% published, ED Fig. 5a)"


def test_main_refuses_missing_outputs_and_two_subjects_with_one_run_id(tmp_path):
    _, _, work, _ = _saved_outputs(tmp_path)
    with pytest.raises(SystemExit, match="missing saved outputs"):
        tp.main(["--subjects", "S2", "--source-experiment", "E5.3", "--score-dir", str(tmp_path / "scores"),
                 "--result-dir", str(tmp_path / "results"), "--work", str(work)])
    with pytest.raises(SystemExit, match="one subject"):
        tp.main(["--subjects", "S1", "S2", "--source-experiment", "E5.3", "--run-id", "x", "--work", str(work)])


def test_main_needs_the_source_experiment(tmp_path, capsys):
    _, _, work, _ = _saved_outputs(tmp_path)
    for extra in ([], ["--source-experiment", "E5.9"]):
        with pytest.raises(SystemExit) as e:
            tp.main(["--subjects", "S1", "--work", str(work)] + extra)
        assert e.value.code == 2
    assert "--source-experiment" in capsys.readouterr().err
