"""The opt-in per-trial predictions of protocols.evaluate() and run_h11 --save-predictions change no output.

evaluate() with return_predictions off must give what it gave before the option existed (a verbatim copy of that
function is kept below); with it on, the same output plus predictions that reproduce the fold scores. run_h11 must
write the same h11_results.json, h11_raw.json and record with and without --save-predictions.
"""
import csv
import json
import sys

import numpy as np
import pytest

pytest.importorskip("pyriemann")

from sklearn.metrics import balanced_accuracy_score  # noqa: E402

from synaptext import protocols  # noqa: E402
from synaptext.protocols import (PCARiemann, RiemannFeatures, bacc, evaluate, folds_session_holdout,  # noqa: E402
                             folds_trial_cv, make_clf, split_features)


def evaluate_before(X, y, folds, groups=None, n_perm=0, seed=0, C=1.0, feats=RiemannFeatures):
    """synaptext/protocols.py evaluate() as it was on main at 56c01f8, verbatim (docstring dropped)."""
    rng = np.random.default_rng(seed)
    F = [split_features(X, tr, te, feats) for tr, te in folds]

    def score(yy):
        return np.array([bacc(make_clf(C), Ftr, yy[tr], Fte, yy[te]) for (tr, te), (Ftr, Fte) in zip(folds, F)])

    obs = score(y)
    out = {"fold_scores": obs.tolist(), "mean": float(obs.mean())}
    if n_perm:
        def perm(yy):
            if groups is None:
                return rng.permutation(yy)
            yp = yy.copy()
            for g in np.unique(groups):
                m = groups == g
                yp[m] = rng.permutation(yy[m])
            return yp

        null = np.array([score(perm(y)).mean() for _ in range(n_perm)])
        out["null"] = null.tolist()
        out["p"] = float((1 + (null >= obs.mean() - 1e-12).sum()) / (1 + n_perm))
    return out


def subject(s, cond="inner", n=36, ch=8, t=64):
    """A stand-in for data.load_subject: 4 balanced classes, 3 sessions, a weak class signal on channel 0."""
    rng = np.random.default_rng(100 + s)
    y = np.repeat(np.arange(4), n // 4)
    rng.shuffle(y)
    X = rng.standard_normal((n, ch, t)).astype(np.float32)
    X[:, 0] *= (1 + 0.4 * y)[:, None].astype(np.float32)
    return X, y, np.repeat([1, 2, 3], n // 3)


SETTINGS = {
    "trial_cv": (lambda y, ses: folds_trial_cv(y, seed=2), {}),
    "session": (lambda y, ses: folds_session_holdout(ses), {"C": 0.01}),
    "pca": (lambda y, ses: folds_trial_cv(y, seed=2), {"feats": lambda: PCARiemann(4)}),
}


@pytest.mark.parametrize("setting", sorted(SETTINGS))
@pytest.mark.parametrize("n_perm,groups", [(0, False), (15, True), (15, False)])
def test_evaluate_without_predictions_is_unchanged(setting, n_perm, groups):
    X, y, ses = subject(1)
    make, kw = SETTINGS[setting]
    folds = make(y, ses)
    g = ses if groups else None
    new = evaluate(X, y, folds, groups=g, n_perm=n_perm, seed=7, **kw)
    old = evaluate_before(X, y, folds, groups=g, n_perm=n_perm, seed=7, **kw)
    assert json.dumps(new) == json.dumps(old)


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_predictions_are_the_scored_ones(setting):
    X, y, ses = subject(2)
    make, kw = SETTINGS[setting]
    folds = make(y, ses)
    e = evaluate(X, y, folds, groups=ses, n_perm=10, seed=3, return_predictions=True, **kw)
    base = evaluate(X, y, folds, groups=ses, n_perm=10, seed=3, **kw)
    assert list(e) == list(base) + ["predictions", "fold_of"]
    assert json.dumps({k: e[k] for k in base}) == json.dumps(base)  # the option changes nothing else, null included
    pred, fold_of = np.array(e["predictions"]), np.array(e["fold_of"])
    assert all(isinstance(p, int) for p in e["predictions"])
    for k, (tr, te) in enumerate(folds):
        assert (fold_of[te] == k).all()
        assert balanced_accuracy_score(y[te], pred[te]) == e["fold_scores"][k]
    assert (fold_of >= 0).all()


def test_a_trial_in_no_test_fold_has_no_prediction():
    X, y, ses = subject(3)
    folds = folds_session_holdout(ses)[:2]  # session 3 is never tested
    e = evaluate(X, y, folds, return_predictions=True)
    assert all(e["predictions"][i] is None and e["fold_of"][i] == -1 for i in np.where(ses == 3)[0])


def run_main(monkeypatch, tmp, extra):
    from families.inner_speech_eeg import run_h11

    class Clock:  # wall times are part of the outputs: freeze them
        @staticmethod
        def time():
            return 0.0

    monkeypatch.setattr(run_h11, "load_subject", subject)
    monkeypatch.setattr(run_h11, "time", Clock)
    monkeypatch.setattr(run_h11, "PCARiemann", lambda n: protocols.PCARiemann(4))  # 8 channels, not 128
    monkeypatch.setattr(run_h11, "runs_root", lambda: tmp / "runs")
    monkeypatch.setattr(run_h11, "new_run_id", lambda tag: "20261210T000000Z-" + tag)
    from synaptext.records import write_record as real_write  # not run_h11's: a second call would wrap the first wrapper
    monkeypatch.setattr(run_h11, "write_record", lambda *a, **k: real_write(*a, root=tmp / "results", **k))
    monkeypatch.setattr(sys, "argv", ["run_h11", "--perm", "6", "--jobs", "1", "--subjects", "1,2",
                                      "--conditions", "inner,pronounced", *extra])
    run_h11.main()
    raw = tmp / "runs" / run_h11.FAMILY / run_h11.METHOD / "20261210T000000Z-h11"
    rec = json.loads((tmp / "results" / run_h11.FAMILY / run_h11.METHOD / "20261210T000000Z-h11.json").read_text())
    return raw, rec


def test_run_h11_outputs_are_byte_identical_with_and_without_the_flag(tmp_path, monkeypatch):
    raw_off, rec_off = run_main(monkeypatch, tmp_path / "off", [])
    raw_on, rec_on = run_main(monkeypatch, tmp_path / "on", ["--save-predictions"])
    for f in ("h11_results.json", "h11_raw.json"):
        assert (raw_off / f).read_bytes() == (raw_on / f).read_bytes(), f
    assert not (raw_off / "predictions").exists()
    for r in (rec_off, rec_on):  # the only differences: where the run dir is and when the record was written
        r.pop("written_utc")
        r.pop("raw_dir")
    assert json.dumps(rec_off) == json.dumps(rec_on)

    # the predictions: one file per condition and setting, one row per trial, reproducing the recorded fold scores
    raw_json = json.loads((raw_on / "h11_raw.json").read_text())
    files = sorted(p.name for p in (raw_on / "predictions").iterdir())
    assert files == sorted(f"{c}_{k}.csv" for c in ("inner", "pronounced") for k in rec_on["per_subject"]["inner"]["1"])
    with open(raw_on / "predictions" / "inner_trial_cv_C1.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["id", "participant", "session", "fold", "y_true", "y_pred"]
    assert len(rows) == 72 and len({r["id"] for r in rows}) == 72
    assert rows[0]["session"] == "sub-01_ses-01" and rows[-1]["participant"] == "sub-02"
    for s in ("1", "2"):
        mine = [r for r in rows if r["participant"] == f"sub-{int(s):02d}"]
        scores = []
        for k in sorted({r["fold"] for r in mine}, key=int):
            t = [r["y_true"] for r in mine if r["fold"] == k]
            p = [r["y_pred"] for r in mine if r["fold"] == k]
            scores.append(balanced_accuracy_score(t, p))
        assert scores == raw_json["evaluate"]["inner"][s]["trial_cv_C1"]["fold_scores"]
