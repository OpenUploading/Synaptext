"""families/semantic_fmri/export_windows.py (docs/design/dev-layer.md section 7, decision 4): the per-window export of a Tang 2023 decode.

On a synthetic score file of the patched evaluator's layout: the file reads back to exactly the arrays of the score
file, carries the window grid, no word sequences, and refuses a score file, grid or record that do not match. On the
committed exports (results/semantic_fmri/tang2023_decoder_*/units/): each matches its E5.3 record."""
import json

import numpy as np
import pytest

from synaptext.paths import REPO
from families.semantic_fmri import export_windows as ew
from families.semantic_fmri import record_tang2023 as rec

TASK = "wheretheressmoke"
SEG = [10.0, 35.0]  # centres 20..25: 6 windows, (10, 30) .. (15, 35)


def _score_file(state, subject, n_null=50, n_win=6, seed=0):
    rng = np.random.default_rng(seed)
    ws, ss, wn, sn = {}, {}, {}, {}
    for name in rec.METRICS:
        k = (TASK, name)
        wn[k] = rng.uniform(0, 1, (n_null, n_win))
        sn[k] = wn[k].mean(1)
        ws[k] = rng.uniform(0.3, 1, n_win)
        ss[k] = float(ws[k].mean())
    npz = state / "runs" / "semantic_fmri" / "scores" / subject / "perceived_speech" / f"{TASK}.npz"
    npz.parent.mkdir(parents=True)
    np.savez(npz, window_scores=np.array(ws, dtype=object), story_scores=np.array(ss, dtype=object),
             window_null_scores=np.array(wn, dtype=object), story_null_scores=np.array(sn, dtype=object),
             null_words=np.array([["some", "words"]] * n_null, dtype=object), n_null=n_null)
    return npz, ws, ss, wn, sn


def _records(tmp_path, npz, subject):
    per_metric, n_null = rec.summarise(npz, TASK)
    sha = rec.sha256_of(npz)
    e53 = {"run_id": "R53", "subjects": [subject], "n_null": n_null, subject: per_metric, "scores_sha256": sha,
           "scores_file": str(npz), "bench_commit": "abc1234"}
    e54 = {"run_id": "R54", "subjects": [subject], "recomputed_from": {"scores_sha256": sha},
           "windowing": {"window_s": 20, "segment_s": SEG, "n_windows": 6, "first": [10, 30], "last": [15, 35]}}
    return e53, e54


def _run(tmp_path, state, e53, e54, subject="S2"):
    p53, p54 = tmp_path / "e53.json", tmp_path / "e54.json"
    p53.write_text(json.dumps(e53))
    p54.write_text(json.dumps(e54))
    return ew.main(["--subject", subject, "--state", str(state), "--record", str(p53), "--timepoints-record",
                    str(p54), "--results-root", str(tmp_path / "res")])


def _keys(o):
    if isinstance(o, dict):
        return set(o) | set().union(*(_keys(v) for v in o.values()))
    return set()


def test_export_reads_back_exactly_and_holds_no_words(tmp_path):
    state = tmp_path / "state"
    npz, ws, ss, wn, sn = _score_file(state, "S2")
    e53, e54 = _records(tmp_path, npz, "S2")
    assert _run(tmp_path, state, e53, e54) == 0
    out = ew.out_path(tmp_path / "res", "S2", "R53")
    assert out == tmp_path / "res" / "semantic_fmri" / "tang2023_decoder_s2" / "units" / "R53.windows.json"
    d = json.loads(out.read_text())
    assert d["source"]["record_run_id"] == "R53" and d["source"]["scores_sha256"] == e53["scores_sha256"]
    assert (d["n_units"], d["n_null"], d["segment_s"]) == (6, 50, SEG)
    units, metrics = ew.read_windows(out)
    assert units["id"].tolist() == list(range(6))
    assert units["start_s"].tolist() == [10, 11, 12, 13, 14, 15] and units["end_s"].tolist() == [30, 31, 32, 33, 34, 35]
    for name, key in rec.METRICS.items():
        k = (TASK, name)
        m = metrics[key]
        assert m["story"] == ss[k] and np.array_equal(m["story_null"], sn[k])  # exact: no rounding anywhere
        assert np.array_equal(m["window"], ws[k]) and np.array_equal(m["window_null"], wn[k])
    assert not any("word" in k for k in _keys(d)) and "some" not in out.read_text()
    assert ew.check_against_record(out.read_text(), "S2", e53)  # the record's own numbers from the file
    with pytest.raises(SystemExit, match="never overwritten"):
        _run(tmp_path, state, e53, e54)


def test_export_refusals(tmp_path):
    state = tmp_path / "state"
    npz, *_ = _score_file(state, "S3")
    e53, e54 = _records(tmp_path, npz, "S3")
    cases = [
        ({**e53, "scores_sha256": "0" * 64}, e54, "sha256"),  # not the file the record summarised
        (e53, {**e54, "recomputed_from": {"scores_sha256": "1" * 64}}, "E5.4 record"),
        (e53, {**e54, "windowing": {**e54["windowing"], "segment_s": [10.0, 36.0]}}, "the grid of"),
        (e53, {**e54, "windowing": {**e54["windowing"], "n_windows": 7}}, "the grid of"),
        ({**e53, "subjects": ["S2"]}, e54, "not S3's"),
        ({**e53, "S3": {**e53["S3"], "bertscore": {**e53["S3"]["bertscore"], "z": 99.0}}}, e54, "exported arrays"),
    ]
    for a, b, msg in cases:
        with pytest.raises(SystemExit, match=msg):
            _run(tmp_path, state, a, b, "S3")
    assert not (tmp_path / "res").exists()  # nothing is written when a check fails
    with pytest.raises(SystemExit, match="empty"):
        ew.main(["--subject", "S3", "--state", "", "--record", "x", "--timepoints-record", "y"])


def test_window_null_sha256_is_checked():
    enc = ew.encode_f8(np.arange(6.0).reshape(2, 3))
    assert np.array_equal(ew.decode_f8(enc), np.arange(6.0).reshape(2, 3))
    with pytest.raises(ValueError, match="sha256"):
        ew.decode_f8({**enc, "sha256": "0" * 64})


UNITS = sorted((REPO / "results" / "semantic_fmri").glob("tang2023_decoder_*/units/*.windows.json"))


@pytest.mark.parametrize("path", UNITS, ids=lambda p: p.name)
def test_committed_exports_reproduce_their_records(path):
    d = json.loads(path.read_text())
    e53 = json.loads((path.parents[1] / f"{d['source']['record_run_id']}.json").read_text())
    assert d["source"]["scores_sha256"] == e53["scores_sha256"] and d["subject"] in e53["subjects"]
    assert d["n_units"] == len(d["units"]["id"]) == e53[d["subject"]]["bertscore"]["n_windows"]
    ew.check_against_record(path.read_text(), d["subject"], e53)
