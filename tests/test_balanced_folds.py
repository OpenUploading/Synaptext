"""Fold logic for H1.2 (folds_balanced, folds_imbalanced) and the PCA feature stage of H1.1."""
import numpy as np
import pytest

from synaptext.protocols import PCARiemann, evaluate, folds_balanced, folds_imbalanced


def _labels(counts, seed=0):
    """Shuffled labels with the given per-class counts (trial order mixes classes, as in the data)."""
    y = np.concatenate([np.full(n, c) for c, n in enumerate(counts)])
    return np.random.default_rng(seed).permutation(y)


@pytest.mark.parametrize("seed", [0, 1, 6])
def test_balanced_folds_equal_class_counts_and_cover_every_trial_once(seed):
    y = _labels([50, 50, 50, 50], seed=seed)
    folds = folds_balanced(y, k=5, seed=seed)
    assert len(folds) == 5
    for tr, te in folds:
        assert np.bincount(y[te], minlength=4).tolist() == [10, 10, 10, 10]
        assert np.bincount(y[tr], minlength=4).tolist() == [40, 40, 40, 40]
        assert len(np.intersect1d(tr, te)) == 0
        assert sorted(np.concatenate([tr, te]).tolist()) == list(range(len(y)))
    test_idx = np.concatenate([te for _, te in folds])
    assert sorted(test_idx.tolist()) == list(range(len(y)))  # every trial in exactly one test fold


def test_balanced_folds_trim_uneven_classes():
    counts = [53, 50, 47, 61]
    y = _labels(counts, seed=3)
    folds = folds_balanced(y, k=5, seed=3)
    per_fold = [np.bincount(y[te], minlength=4).tolist() for _, te in folds]
    assert all(p == [10, 10, 9, 12] for p in per_fold)  # each class: same count in every fold
    test_idx = np.concatenate([te for _, te in folds])
    assert len(np.unique(test_idx)) == len(test_idx)  # no kept trial in two test folds
    dropped = np.setdiff1d(np.arange(len(y)), test_idx)
    assert np.bincount(y[dropped], minlength=4).tolist() == [c % 5 for c in counts]  # fewer than k per class
    for tr, te in folds:
        assert len(np.intersect1d(tr, dropped)) == 0  # trimmed trials are in no training set either
        assert sorted(np.concatenate([tr, te]).tolist()) == sorted(test_idx.tolist())
        # train and test have identical class proportions
        np.testing.assert_allclose(np.bincount(y[tr], minlength=4) / len(tr), np.bincount(y[te], minlength=4) / len(te))


def test_balanced_folds_are_seeded():
    y = _labels([40, 40, 40, 40])
    a, b, c = folds_balanced(y, seed=4), folds_balanced(y, seed=4), folds_balanced(y, seed=5)
    assert all(np.array_equal(x[1], z[1]) for x, z in zip(a, b))
    assert not all(np.array_equal(x[1], z[1]) for x, z in zip(a, c))


def test_imbalanced_folds_move_extra_trials_of_one_class():
    y = _labels([50, 50, 50, 50], seed=2)
    base = folds_balanced(y, k=5, seed=2)
    folds = folds_imbalanced(y, k=5, seed=2, extra=4)
    for i, ((tr, te), (btr, bte)) in enumerate(zip(folds, base)):
        c = i % 4
        moved = np.setdiff1d(te, bte)
        assert len(moved) == 4 and set(y[moved]) == {c} and set(moved) <= set(btr)
        assert np.array_equal(np.sort(tr), np.setdiff1d(btr, moved))
        assert len(np.intersect1d(tr, te)) == 0
        expect = [10, 10, 10, 10]; expect[c] += 4
        assert np.bincount(y[te], minlength=4).tolist() == expect


def test_pca_riemann_is_label_free_and_reduces_dimension():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 8, 64)).astype(np.float32)
    f = PCARiemann(4).fit(X[:20])
    F = f.transform(X[20:])
    assert F.shape == (10, 4 * 5 // 2)  # tangent space of 4x4 SPD matrices
    y = np.tile(np.arange(4), 15)[:30]
    r = evaluate(X[:28], y[:28], folds_balanced(y[:28], k=2, seed=0), feats=lambda: PCARiemann(4))
    assert 0 <= r["mean"] <= 1
