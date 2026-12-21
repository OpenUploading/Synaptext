"""synaptext/audit_models.py (model mode) and the end-to-end examples in examples/audit (each with a known outcome)."""
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from synaptext import audit as A
from synaptext import audit_models as M

REPO = Path(__file__).resolve().parent.parent


def test_grouped_folds_never_share_a_group():
    rng = np.random.default_rng(0)
    held = np.repeat([f"t{i}" for i in range(30)], 4).astype(object)
    y = np.repeat(np.arange(30) % 3, 4)
    for task in ("classification", "generation"):
        folds, kind = M.grouped_folds(y, held, task, 5, 0)
        assert len(folds) == 5, kind
        seen = np.concatenate([te for _, te in folds])
        assert sorted(seen) == list(range(len(y)))
        for tr, te in folds:
            assert not set(held[tr]) & set(held[te])
    folds, kind = M.grouped_folds(y[:8], held[:8], "classification", 5, 0)  # 2 groups, 5 folds asked
    assert kind.startswith("leave one group out") and len(folds) == 2
    folds, kind = M.grouped_folds(rng.integers(0, 2, 50), None, "classification", 5, 0)
    assert "over items" in kind and len(folds) == 5


def test_entries_load_from_a_file_or_a_module(tmp_path):
    (tmp_path / "dec.py").write_text("def f(a, b, c):\n    return [0] * len(c)\n")
    assert M.load_entry(f"{tmp_path / 'dec.py'}:f")(None, None, [1, 2]) == [0, 0]
    assert M.load_entry("synaptext.audit_models:logreg") is M.logreg
    for bad in ("nocolon", f"{tmp_path / 'dec.py'}:g", f"{tmp_path / 'none.py'}:f"):
        with pytest.raises(A.AuditError):
            M.load_entry(bad)
    seen = {}
    M._caller(lambda a, b, c, *, seed: seen.setdefault("seed", seed))(0, 0, 0, 7)
    M._caller(lambda a, b, c: seen.setdefault("noseed", True))(0, 0, 0, 7)
    assert seen == {"seed": 7, "noseed": True}


def test_controls_change_only_the_input_they_should():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 6, 10)) + 3.0
    y = np.arange(40) % 2
    folds = M.user_folds(np.arange(40) % 4)
    got = []

    def spy(Xtr, ytr, Xte, seed):
        got.append((Xtr.copy(), Xte.copy()))
        return ytr[: len(Xte)]
    M.run_cv(spy, X, y, folds, 0, control="zero")
    assert all(np.all(te == 0) and tr.shape[1] == 6 for tr, te in got)
    got.clear()
    M.run_cv(spy, X, y, folds, 0, control="noise")
    tr, te = got[0]
    assert te.shape == (10, 6, 10) and abs(te.mean() - 3.0) < 0.5 and not np.allclose(te, X[folds[0][1]])
    got.clear()
    M.run_cv(spy, X, y, folds, 0, control="peripheral_only", peripheral=[4, 5])
    assert all(tr.shape[1] == 2 and np.array_equal(tr, X[f[0]][:, [4, 5]]) for (tr, _), f in zip(got, folds))
    with pytest.raises(A.AuditError, match="one label per row"):
        M.run_cv(lambda a, b, c, seed: [0], X, y, folds, 0)


def test_shuffled_input_gives_each_test_item_another_test_items_input_from_its_fold():
    X = np.arange(40, dtype=float).reshape(40, 1, 1) * np.ones((1, 2, 3))  # item i's input is all i
    y = np.arange(40) % 2
    folds = M.user_folds(np.arange(40) % 4)
    got = []

    def spy(Xtr, ytr, Xte, seed):
        got.append((Xtr.copy(), Xte.copy()))
        return ytr[: len(Xte)]
    M.run_cv(spy, X, y, folds, 0, control="shuffled_input")
    for (tr, te_x), (tr_idx, te_idx) in zip(got, folds):
        assert np.array_equal(tr, X[tr_idx])  # trained on the real data
        given = te_x[:, 0, 0].astype(int)
        assert sorted(given) == sorted(te_idx) and not np.any(given == te_idx)  # a derangement of the fold's test items
    again = []
    M.run_cv(lambda a, b, c, seed: again.append(c.copy()) or b[: len(c)], X, y, folds, 0, control="shuffled_input")
    assert all(np.array_equal(a, b) for a, (_, b) in zip(again, got))  # the seed fixes it
    with pytest.raises(A.AuditError, match="1 test item"):
        M.derangement(1, np.random.default_rng(0))


def test_model_mode_runs_shuffled_input_when_asked(tmp_path):
    rng = np.random.default_rng(4)
    n = 60
    y = np.arange(n) % 2
    X = rng.standard_normal((n, 4, 8))
    X[:, 0] += 2 * y[:, None]  # the class is in the input: the real input beats another item's
    s = A.with_defaults({"label": "s", "task": "classification", "metric": "accuracy", "held_out_unit": "trial",
                         "n_perm": 99, "groups": {"trial": "trial"},
                         "model": {"controls": ["shuffled_input"], "n_refit": 20, "n_folds": 4}})
    rec = M.audit_model(M.logreg, X, y, {"trial": np.arange(n)}, s, tmp_path / "raw")
    c = next(c for c in rec["checks"] if c["id"] == "control_shuffled_input")
    assert c["status"] == "pass" and "another item's input" in c["reason"], c
    assert (tmp_path / "raw" / "controls" / "shuffled_input.csv").exists()
    assert not any(x["id"] == "control_noise" for x in rec["checks"])  # only the controls asked for


def test_a_decoder_that_reads_the_peripheral_channel_is_flagged(tmp_path):
    rng = np.random.default_rng(2)
    n = 80
    y = np.arange(n) % 2
    X = rng.standard_normal((n, 4, 8))
    X[:, 3] += 3 * y[:, None]  # the class is in channel 3 only

    def dec(Xtr, ytr, Xte):  # thresholds the last channel (channel 3; the only one in the peripheral-only run)
        return (Xte[:, -1].mean(1) > 1.5).astype(int)
    s = A.with_defaults({"label": "p", "task": "classification", "metric": "accuracy", "held_out_unit": "trial",
                         "n_perm": 99, "groups": {"trial": "trial"},
                         "model": {"peripheral": [3], "n_refit": 20, "n_folds": 4}})
    rec = M.audit_model(dec, X, y, {"trial": np.arange(n)}, s, tmp_path / "raw")
    st = {c["id"]: c["status"] for c in rec["checks"]}
    assert st["split_leakage"] == "pass" and st["permutation_null"] == "pass" and st["refit_null"] == "pass"
    assert st["control_noise"] == "pass" and st["control_zero"] == "pass"
    assert st["control_peripheral_only"] == "fail" and rec["verdict"] == "flagged"
    assert rec["mode"] == "model" and rec["model"]["fits"] == 4 * (1 + 3 + 20)
    assert (tmp_path / "raw" / "predictions.csv").exists() and (tmp_path / "raw" / "controls" / "noise.csv").exists()


# ----------------------------------------------------------------------------- the examples, end to end
EXPECTED = {
    "leaky_windows": ("flagged", {"split_leakage": "fail", "split_comparison": "warn"}),
    "peripheral_shortcut": ("flagged", {"control_peripheral_only": "fail", "control_noise": "pass", "split_leakage": "pass"}),
    "honest": ("pass", {"split_leakage": "pass", "permutation_null": "pass", "refit_null": "pass", "control_noise": "pass",
                        "control_peripheral_only": "pass", "control_zero": "pass"}),
    "planted_leak": ("flagged", {"split_leakage": "fail", "control_noise": "fail", "permutation_null": "pass"}),
    "generation_collapsed": ("flagged", {"permutation_null": "fail", "control_noise": "fail", "control_zero": "fail",
                                         "distinct_outputs": "warn", "split_leakage": "pass", "same_output": "fail"}),
    "generation_honest": ("pass", {"permutation_null": "pass", "control_noise": "pass", "control_zero": "pass",
                                   "split_leakage": "pass", "distinct_outputs": "pass", "decoding": "pass",
                                   "same_output": "pass"}),
    "generation_teacher_forcing": ("flagged", {"decoding": "fail", "same_output": "fail", "control_noise": "fail",
                                               "control_zero": "fail", "control_shuffled_input": "fail",
                                               "permutation_null": "pass", "split_leakage": "pass",
                                               "distinct_outputs": "pass"}),
}


@pytest.fixture(scope="module")
def examples(tmp_path_factory):
    out = tmp_path_factory.mktemp("examples")
    argv = sys.argv
    sys.argv = ["make_synthetic.py", "--out", str(out)]
    try:
        runpy.run_path(str(REPO / "examples" / "audit" / "make_synthetic.py"), run_name="__main__")
    finally:
        sys.argv = argv
    return out


@pytest.mark.parametrize("name", list(EXPECTED))
def test_examples_reach_their_expected_verdicts(examples, name, tmp_path):
    if name == "honest":
        pytest.importorskip("pyriemann")
    verdict, checks = EXPECTED[name]
    path, rec = A.run_spec(A.load_spec(examples / f"{name}.toml"), tmp_path)
    st = {c["id"]: c["status"] for c in rec["checks"]}
    print(name, rec["verdict"], rec["summary"]["real"]["value"], st)
    assert rec["verdict"] == verdict, st
    for k, v in checks.items():
        assert st.get(k) == v, (k, st)
    assert path.parent == tmp_path / "audit" / rec["method"]
    assert rec["thresholds"]["alpha"] == 0.05 and rec["thresholds"]["n_perm"] == rec["n_perm"]
    if name == "planted_leak":  # the noise control scores like the real input, beyond the permutation null
        noise = rec["summary"]["controls"]["noise"]
        assert noise["beyond_null"] and abs(noise["real_minus_control"]) < 0.05
        assert "beyond its own pairing null" in next(c["reason"] for c in rec["checks"] if c["id"] == "control_noise")
    if rec["mode"] == "model":
        refit = rec["model"]["refit_null"]
        assert rec["thresholds"]["n_refit"] == refit["n_perm"] and refit["p"] >= (refit["p_each_unit_once"] or 0)


# ----------------------------------------------------------------------------- within-group fits, feature cache
def test_fit_within_trains_each_participant_on_its_own_data(tmp_path):
    """Two participants whose feature means the opposite: one model over both cannot decode, one per participant can."""
    rng = np.random.default_rng(8)
    n = 60
    y = np.tile(np.arange(n) % 2, 2)
    part = np.repeat(["p1", "p2"], n).astype(object)
    sign = np.where(part == "p1", 1.0, -1.0)
    X = rng.standard_normal((2 * n, 3)) * 0.3
    X[:, 0] += sign * (2 * y - 1)
    ses = np.array([f"{p}-s{(i // 10) % 2}" for p, i in zip(part, range(2 * n))], dtype=object)  # both classes in each
    base = {"label": "w", "task": "classification", "metric": "accuracy", "held_out_unit": "item", "n_perm": 99,
            "groups": {"participant": "participant", "session": "session"}, "perm_within": "session",
            "aggregate": {"per_fold": True, "by": "participant"}}
    g = {"participant": part, "session": ses}
    within = M.audit_model(M.logreg, X, y, g, A.with_defaults(
        {**base, "model": {"n_refit": 20, "fit_within": "participant", "controls": ["noise"]}}), tmp_path / "within")
    across = M.audit_model(M.logreg, X, y, g, A.with_defaults(
        {**base, "model": {"n_refit": 0, "controls": []}}), tmp_path / "across")
    assert within["summary"]["real"]["value"] > 0.95 and across["summary"]["real"]["value"] < 0.75
    assert within["model"]["fit_within"] == "participant" and within["model"]["n_folds"] == 10
    folds = {r["fold"] for r in A.read_table(tmp_path / "within" / "predictions.csv")}
    assert folds == {f"p{i}/{k}" for i in (1, 2) for k in range(5)}
    split = A.read_table(tmp_path / "within" / "split.csv")
    for f in folds:  # every training set is the test participant's own
        assert {r["participant"] for r in split if r["fold"] == f} == {f.split("/")[0]}
    refit = within["model"]["refit_null"]
    assert abs(refit["mean"] - 0.5) < 0.1 and set(refit["per_group"]) == {"p1", "p2"}
    assert within["chance"]["refit_null_mean"] == refit["mean"]
    reason = next(c["reason"] for c in within["checks"] if c["id"] == "refit_null")
    assert reason.startswith(f"accuracy {within['summary']['real']['value']:.4f} vs refit null")  # one aggregation
    assert refit["per_group"]["p1"]["value"] == within["per_group"]["p1"]["value"]


def test_riemann_lr_feature_cache_is_exact(monkeypatch):
    pytest.importorskip("pyriemann")
    from synaptext import protocols
    rng = np.random.default_rng(3)
    y = np.arange(60) % 4
    X = rng.standard_normal((60, 6, 64)).astype(np.float32)
    X[:, 0] *= (1 + 0.5 * y)[:, None].astype(np.float32)
    folds = protocols.folds_trial_cv(y, seed=4)
    fits, real_fit = [], protocols.RiemannFeatures.fit
    monkeypatch.setattr(protocols.RiemannFeatures, "fit", lambda self, Z: (fits.append(1), real_fit(self, Z))[1])
    M._FEATURES.clear()
    for i in range(3):  # the observed labels, then two permutations: cached and uncached predictions are identical
        yp = y if i == 0 else rng.permutation(y)
        for tr, te in folds:
            assert np.array_equal(M.riemann_lr(X[tr], yp[tr], X[te]), M.riemann_lr(X[tr], yp[tr], X[te], cache=False))
    assert len(fits) == len(folds) + 3 * len(folds)  # cached: one feature fit per fold; uncached: one per call
    # the same predictions as protocols.evaluate, which the inner-speech records use
    e = protocols.evaluate(X, y, folds, return_predictions=True)
    pred = np.empty(len(y), dtype=int)
    for tr, te in folds:
        pred[te] = M.riemann_lr(X[tr], y[tr], X[te])
    assert pred.tolist() == e["predictions"]
    other = X.copy()
    other[0, 0, 0] += 1.0  # one value changed (in the training or the test set of fold 0): a different key, a miss
    n = len(fits)
    M.riemann_lr(other[folds[0][0]], y[folds[0][0]], other[folds[0][1]])
    assert len(fits) == n + 1
    monkeypatch.setattr(M, "FEATURE_CACHE_BYTES", 1)  # over the limit: only the newest entry stays
    M.riemann_lr(X[folds[1][0]] * 2, y[folds[1][0]], X[folds[1][1]])
    assert len(M._FEATURES) == 1
    M._FEATURES.clear()


def test_floor_spd_changes_only_matrices_that_are_not_positive_definite():
    rng = np.random.default_rng(5)
    A = rng.standard_normal((4, 6, 50))
    pd = np.einsum("nct,ndt->ncd", A, A) / 50
    C = np.concatenate([pd, np.zeros((1, 6, 6)), np.full((1, 6, 6), np.nan), np.diag([1.0, 1, 1, 1, 1, 0])[None]])
    out = M.floor_spd(C, 1e-3)
    assert np.array_equal(out[:4], pd), "positive-definite matrices are returned bit for bit"
    assert np.array_equal(out[4], 1e-3 * np.eye(6)) and np.array_equal(out[5], 1e-3 * np.eye(6))
    assert np.allclose(np.linalg.eigvalsh(out[6]), [1e-3, 1, 1, 1, 1, 1])


def test_riemann_lr_predicts_on_all_zero_and_flat_input():
    # The zero control of model mode: trained on real data, tested on zeros. Before the floor, pyriemann's tangent
    # space took the log of a zero matrix and logistic regression raised "Input X contains NaN".
    pytest.importorskip("pyriemann")
    rng = np.random.default_rng(6)
    y = np.arange(40) % 2
    X = rng.standard_normal((40, 6, 64))
    X[:, 0] *= (1 + y)[:, None]
    M._FEATURES.clear()
    zero = M.riemann_lr(X[:30], y[:30], np.zeros_like(X[30:]))
    assert zero.shape == (10,) and set(zero) <= {0, 1}
    assert len(set(zero)) == 1, "every all-zero row has the same features, so the same prediction"
    flat = X[30:].copy()
    flat[:, 3] = 0.0  # one dead channel: a singular covariance
    assert M.riemann_lr(X[:30], y[:30], flat).shape == (10,)
    M._FEATURES.clear()

