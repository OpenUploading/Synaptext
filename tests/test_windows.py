"""H2 sub-window splits, through the family's own windows() slicer and the real trial structure."""
import numpy as np
import pytest
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

from synaptext.protocols import StratifiedGroupKFoldFixed, folds_window_grouped, folds_window_leaky
from families.inner_speech_eeg.data import windows

T = 321  # samples of the 1.0-3.5 s window after resampling to 128 Hz


def _trials(n=200, n_ch=3, seed=0, unbalanced=False):
    rng = np.random.default_rng(seed)
    if unbalanced:  # sessions of uneven length, as for some participants
        y = rng.integers(0, 4, n)
    else:
        y = np.tile(np.arange(4), n // 4)
    ses = np.repeat([1, 2, 3], [n // 3, n // 3, n - 2 * (n // 3)])
    X = rng.standard_normal((n, n_ch, T)).astype(np.float32)
    return X, y, ses


@pytest.mark.parametrize("step,per_trial", [(0.25, 7), (0.5, 4), (1.0, 2)])
def test_windows_count_content_and_labels(step, per_trial):
    X, y, ses = _trials()
    Xw, yw, tid, gw = windows(X, y, ses, win=1.0, step=step, sfreq=128)
    assert len(yw) == len(X) * per_trial and Xw.shape[1:] == (X.shape[1], 128)
    assert np.array_equal(yw, y[tid]) and np.array_equal(gw, ses[tid])
    s = int(step * 128)
    for k in [0, 1, per_trial - 1, len(yw) - 1]:  # window k is a slice of its own trial
        i, j = tid[k], k % per_trial
        assert np.array_equal(Xw[k], X[i, :, j * s:j * s + 128])


@pytest.mark.parametrize("step", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("unbalanced", [False, True])
def test_grouped_windows_never_share_a_trial(step, unbalanced):
    X, y, ses = _trials(n=216, unbalanced=unbalanced)
    _, yw, tid, _ = windows(X, y, ses, win=1.0, step=step, sfreq=128)
    for seed in range(1, 11):  # the audit seeds folds with the subject number
        folds = folds_window_grouped(yw, tid, seed=seed)
        assert len(folds) == 5
        for tr, te in folds:
            assert set(tid[tr]).isdisjoint(tid[te])
        assert np.array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(yw)))


def test_leaky_windows_share_trials():
    # negative control: on the same windows the leaky generator does put one trial in train and test
    X, y, ses = _trials()
    _, yw, tid, _ = windows(X, y, ses, win=1.0, step=0.5, sfreq=128)
    for seed in range(1, 11):
        folds = folds_window_leaky(yw, seed=seed)
        assert all(set(tid[tr]) & set(tid[te]) for tr, te in folds)
        assert np.array_equal(np.sort(np.concatenate([te for _, te in folds])), np.arange(len(yw)))


@pytest.mark.parametrize("step", [0.25, 1.0])
def test_grouped_folds_are_class_balanced(step):
    # 200 trials, 50 per class, every window of a trial has its trial's class: the corrected splitter puts
    # exactly 10 trials of each class in every test fold (scikit-learn < 1.8 with shuffle=True does not)
    X, y, ses = _trials(n=200)
    _, yw, tid, _ = windows(X, y, ses, win=1.0, step=step, sfreq=128)
    for seed in range(1, 11):
        for _, te in folds_window_grouped(yw, tid, seed=seed):
            trials = np.unique(tid[te])
            assert np.array_equal(np.bincount(y[trials], minlength=4), [10, 10, 10, 10])


def test_fixed_splitter_draws_the_same_permutation_as_the_row_shuffle():
    # < 1.8 shuffles the (n_groups, n_classes) count rows, >= 1.8 shuffles arange(n_groups): same random draws
    for seed in range(1, 11):
        a = np.arange(216); np.random.RandomState(seed).shuffle(a)
        M = np.repeat(np.arange(216)[:, None], 4, axis=1).astype(float); np.random.RandomState(seed).shuffle(M)
        assert np.array_equal(M[:, 0].astype(int), a)


def test_fixed_splitter_equals_sklearn_without_shuffle():
    X, y, ses = _trials(n=216, unbalanced=True)
    _, yw, tid, _ = windows(X, y, ses, win=1.0, step=0.5, sfreq=128)
    a = list(StratifiedGroupKFoldFixed(5).split(yw, yw, tid)); b = list(StratifiedGroupKFold(5).split(yw, yw, tid))
    assert all(np.array_equal(p, q) for fa, fb in zip(a, b) for p, q in zip(fa, fb))


@pytest.mark.skipif(tuple(int(v) for v in sklearn.__version__.split(".")[:2]) < (1, 8),
                    reason="installed scikit-learn predates the group-shuffle fix (1.8.0, scikit-learn/scikit-learn#32540)")
def test_fixed_splitter_equals_corrected_sklearn_with_shuffle():
    X, y, ses = _trials(n=216, unbalanced=True)
    _, yw, tid, _ = windows(X, y, ses, win=1.0, step=0.5, sfreq=128)
    for seed in range(1, 11):
        a = list(StratifiedGroupKFoldFixed(5, shuffle=True, random_state=seed).split(yw, yw, tid))
        b = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(yw, yw, tid))
        assert all(np.array_equal(p, q) for fa, fb in zip(a, b) for p, q in zip(fa, fb))
