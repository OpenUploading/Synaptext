"""H3 pooled pronounced+inner training: split structure and equivalence with the audit's explicit loop."""
import numpy as np

from synaptext.protocols import RiemannFeatures, bacc, evaluate, make_clf
from families.inner_speech_eeg.run_h3 import folds_pooled


def _data(seed=0):
    rng = np.random.default_rng(seed)
    si = np.repeat([1, 2, 3], [20, 24, 16])
    yi = rng.integers(0, 4, len(si)); yp = rng.integers(0, 4, 36)
    Xi = rng.standard_normal((len(si), 4, 64)).astype(np.float32)
    Xp = rng.standard_normal((len(yp), 4, 64)).astype(np.float32)
    for X, y in ((Xi, yi), (Xp, yp)):
        for c in range(4):
            X[y == c, c] *= 2.0
    return Xi, yi, si, Xp, yp


def test_pooled_folds_hold_out_one_inner_session():
    Xi, yi, si, Xp, yp = _data()
    n = len(si)
    folds = folds_pooled(si, len(yp))
    assert len(folds) == 3
    for (tr, te), k in zip(folds, np.unique(si)):
        assert te.max() < n and set(si[te]) == {k}                     # test = inner trials of session k only
        inner_tr = tr[tr < n]
        assert k not in set(si[inner_tr]) and len(inner_tr) == (si != k).sum()
        assert np.array_equal(tr[tr >= n], n + np.arange(len(yp)))     # every pronounced trial, at the end
        assert len(np.intersect1d(tr, te)) == 0
        Xall = np.concatenate([Xi, Xp])                                 # row order is the audit's
        assert np.array_equal(Xall[tr], np.concatenate([Xi[si != k], Xp]))


def test_pooled_matches_audit_loop_exactly():
    Xi, yi, si, Xp, yp = _data(1)
    audit = []
    for sess in np.unique(si):
        Xtr = np.concatenate([Xi[si != sess], Xp]); ytr = np.concatenate([yi[si != sess], yp])
        f = RiemannFeatures().fit(Xtr)
        audit.append(bacc(make_clf(), f.transform(Xtr), ytr, f.transform(Xi[si == sess]), yi[si == sess]))
    r = evaluate(np.concatenate([Xi, Xp]), np.concatenate([yi, yp]), folds_pooled(si, len(yp)))
    assert r["fold_scores"] == [float(a) for a in audit]
    assert r["mean"] == float(np.mean(audit))
