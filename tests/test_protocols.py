import numpy as np

from synaptext.protocols import (evaluate, folds_session_holdout, folds_trial_cv, folds_window_grouped,
                             folds_window_leaky)


def _windows(n_trials=40, n_win=4, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(4), n_trials // 4)
    tid = np.repeat(np.arange(n_trials), n_win)
    return np.repeat(y, n_win), tid, rng


def test_session_holdout_is_disjoint_and_complete():
    ses = np.repeat([1, 2, 3], 20)
    folds = folds_session_holdout(ses)
    assert len(folds) == 3
    for tr, te in folds:
        assert set(ses[tr]).isdisjoint(ses[te])
        assert len(np.intersect1d(tr, te)) == 0
    assert sorted(np.concatenate([te for _, te in folds])) == list(range(60))


def test_grouped_windows_never_share_a_trial():
    yw, tid, _ = _windows()
    for tr, te in folds_window_grouped(yw, tid):
        assert set(tid[tr]).isdisjoint(tid[te])


def test_leaky_windows_do_share_trials():
    # negative control for the test above: the leaky generator must actually leak
    yw, tid, _ = _windows()
    assert any(set(tid[tr]) & set(tid[te]) for tr, te in folds_window_leaky(yw))


def test_trial_cv_stratified():
    y = np.repeat(np.arange(4), 25)
    for _, te in folds_trial_cv(y):
        assert set(np.bincount(y[te])) == {5}


def test_permutation_on_noise_is_not_significant():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((60, 4, 64)).astype(np.float32)
    y = np.tile(np.arange(4), 15)
    ses = np.repeat([1, 2, 3], 20)
    r = evaluate(X, y, folds_session_holdout(ses), groups=ses, n_perm=30, seed=0)
    assert 0 < r["p"] <= 1
    assert abs(np.mean(r["null"]) - 0.25) < 0.05
    assert r["p"] > 0.05


def test_permutation_detects_real_signal():
    rng = np.random.default_rng(2)
    y = np.tile(np.arange(4), 15)
    X = rng.standard_normal((60, 4, 64)).astype(np.float32)
    for c in range(4):
        X[y == c, c, :] *= 4.0  # class-specific channel variance: visible to covariance features
    ses = np.repeat([1, 2, 3], 20)
    r = evaluate(X, y, folds_session_holdout(ses), groups=ses, n_perm=30, seed=0)
    assert r["mean"] > 0.8 and r["p"] < 0.05
