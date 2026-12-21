"""Split protocols, Riemannian pipeline and permutation tests.

Ported unchanged in behaviour from the survey's leakage-audit code (not public), src/protocols.py.
The feature stage (OAS covariance -> tangent space) is label-free, so for permutation tests it is fitted
once per train/test split and only the classifier is refitted on permuted labels: exact for this
pipeline and ~100x faster than refitting everything.

PCARiemann, folds_balanced and folds_imbalanced are ported, also unchanged in behaviour, from the H1.1 and
H1.2 experiment scripts (leakage_audit/experiments/h1.1-null-below-chance, h1.2-balanced-folds).

One deliberate deviation from "use the installed library": trial-grouped window folds use
StratifiedGroupKFoldFixed below, because scikit-learn < 1.8 (1.7.2 in the core env the audit ran in) shuffles groups
incorrectly.
"""
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils import check_random_state, column_or_1d
from sklearn.utils.multiclass import type_of_target


class RiemannFeatures:
    """Label-free feature extractor: OAS covariance -> Riemannian tangent space at the train mean."""

    def __init__(self, estimator="oas"):
        from pyriemann.estimation import Covariances
        from pyriemann.tangentspace import TangentSpace
        self.cov = Covariances(estimator=estimator)
        self.ts = TangentSpace(metric="riemann")

    def fit(self, X):
        self.ts.fit(self.cov.transform(X))
        return self

    def transform(self, X):
        return self.ts.transform(self.cov.transform(X))


class PCARiemann(RiemannFeatures):
    """Label-free spatial PCA (fitted on training trials) before covariance + tangent space.

    Port of PCARiemann in leakage_audit experiments/h1.1-null-below-chance/run.py. Every time sample of
    every training trial is one observation of the n_ch-dimensional spatial vector.
    """

    def __init__(self, n=32):
        from sklearn.decomposition import PCA
        super().__init__()
        self.n = n
        self.pca = PCA(n)

    def _proj(self, X):
        n, c, t = X.shape
        Z = self.pca.transform(X.transpose(0, 2, 1).reshape(-1, c)).reshape(n, t, self.n).transpose(0, 2, 1)
        return np.ascontiguousarray(Z)

    def fit(self, X):
        n, c, t = X.shape
        self.pca.fit(X.transpose(0, 2, 1).reshape(-1, c))
        self.ts.fit(self.cov.transform(self._proj(X)))
        return self

    def transform(self, X):
        return self.ts.transform(self.cov.transform(self._proj(X)))


def make_clf(C=1.0):
    return LogisticRegression(C=C, max_iter=3000)


def bacc(clf, Ftr, ytr, Fte, yte):
    clf.fit(Ftr, ytr)
    return balanced_accuracy_score(yte, clf.predict(Fte))


def split_features(X, tr, te, feats=RiemannFeatures):
    f = feats().fit(X[tr])
    return f.transform(X[tr]), f.transform(X[te])


# ----------------------------------------------------------------------------- fold generators
class StratifiedGroupKFoldFixed(StratifiedGroupKFold):
    """StratifiedGroupKFold with the group shuffle as fixed in scikit-learn 1.8.0 (scikit-learn/scikit-learn#32540).

    Up to scikit-learn 1.7.x (1.7.2 checked), shuffle=True permutes the per-group class-count rows in place
    (rng.shuffle(y_counts_per_group)) but keeps reading row positions as group ids, so the groups
    assigned to a fold are not the ones whose class counts were balanced: groups stay intact, but
    the folds are no longer stratified. From 1.8.0 (1.9.1 checked) it shuffles a permutation of group
    indices and maps group ids through it. Both draw the same random numbers (a Fisher-Yates shuffle
    of n_groups items), so this class gives the corrected folds on any version; the rest of the
    class is unchanged.
    The leakage audit's H2 results were produced with the corrected behaviour (perfectly
    class-balanced grouped folds).
    """

    def _iter_test_indices(self, X, y, groups):
        rng = check_random_state(self.random_state)
        y = np.asarray(y)
        if type_of_target(y) not in ("binary", "multiclass"):
            raise ValueError(f"Supported target types are binary and multiclass, got {type_of_target(y)!r}")
        y = column_or_1d(y)
        _, y_inv, y_cnt = np.unique(y, return_inverse=True, return_counts=True)
        if np.all(self.n_splits > y_cnt):
            raise ValueError(f"n_splits={self.n_splits} cannot be greater than the number of members in each class.")
        n_classes = len(y_cnt)
        _, groups_inv, groups_cnt = np.unique(groups, return_inverse=True, return_counts=True)
        if self.n_splits > len(groups_cnt):
            raise ValueError(f"Cannot have n_splits={self.n_splits} greater than the number of groups: {len(groups_cnt)}.")
        y_counts_per_group = np.zeros((len(groups_cnt), n_classes))
        for class_idx, group_idx in zip(y_inv, groups_inv):
            y_counts_per_group[group_idx, class_idx] += 1
        y_counts_per_fold = np.zeros((self.n_splits, n_classes))
        groups_per_fold = defaultdict(set)
        if self.shuffle:
            perm = np.arange(len(groups_cnt))
            rng.shuffle(perm)
            y_counts_per_group = y_counts_per_group[perm]
            inv_perm = np.empty_like(perm)
            inv_perm[perm] = np.arange(perm.size)
            groups_inv = inv_perm[groups_inv]
        # stable sort keeps the shuffled order among groups with the same class-distribution spread
        sorted_groups_idx = np.argsort(-np.std(y_counts_per_group, axis=1), kind="stable")
        for group_idx in sorted_groups_idx:
            group_y_counts = y_counts_per_group[group_idx]
            best_fold = self._find_best_fold(y_counts_per_fold=y_counts_per_fold, y_cnt=y_cnt, group_y_counts=group_y_counts)
            y_counts_per_fold[best_fold] += group_y_counts
            groups_per_fold[best_fold].add(group_idx)
        for i in range(self.n_splits):
            yield [idx for idx, group_idx in enumerate(groups_inv) if group_idx in groups_per_fold[i]]


def folds_trial_cv(y, n_splits=5, seed=0):
    """Random stratified trial-level folds with sessions pooled (session structure ignored)."""
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def folds_session_holdout(ses):
    """Leave-one-session-out within a subject."""
    return [(np.where(ses != s)[0], np.where(ses == s)[0]) for s in np.unique(ses)]


def folds_balanced(y, k=5, seed=0):
    """Trial folds with exactly the same count of each class in every test fold.

    Port of balanced_folds in leakage_audit experiments/h1.2-balanced-folds/run.py. Sessions are pooled.
    Each class is shuffled and trimmed to the largest multiple of k (the trimmed trials, fewer than k per
    class, are in no fold), then dealt into k equal chunks. Train = all kept trials outside the test fold,
    so train and test have identical class proportions.
    """
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(k)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        n = (len(idx) // k) * k
        idx = idx[:n]
        for i, chunk in enumerate(np.array_split(idx, k)):
            folds[i].extend(chunk.tolist())
    keep = np.concatenate([np.array(f) for f in folds])
    return [(np.setdiff1d(keep, np.array(f)), np.array(f)) for f in folds]


def folds_imbalanced(y, k=5, seed=0, extra=4):
    """folds_balanced, then move `extra` training trials of one class (rotating over classes) into each test fold.

    Port of imbalanced_folds in leakage_audit experiments/h1.2-balanced-folds/run.py. The moved trials stay
    in their own balanced test fold as well, so test folds overlap: this is a control, not a partition.
    """
    rng = np.random.default_rng(seed)
    base = folds_balanced(y, k, seed)
    classes = np.unique(y)
    out = []
    for i, (tr, te) in enumerate(base):
        c = classes[i % len(classes)]
        cand = tr[y[tr] == c]
        mv = rng.choice(cand, extra, replace=False)
        out.append((np.setdiff1d(tr, mv), np.concatenate([te, mv])))
    return out


def folds_window_leaky(yw, n_splits=5, seed=0):
    """Sub-windows of the same trial may fall in train and test (the leak under audit)."""
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(yw)), yw))


def folds_window_grouped(yw, tid, n_splits=5, seed=0):
    """Same sub-windows, folds grouped by trial (corrected scikit-learn >= 1.8 group shuffle on any version)."""
    return list(StratifiedGroupKFoldFixed(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(yw)), yw, tid))


# ----------------------------------------------------------------------------- evaluation with permutations
def evaluate(X, y, folds, groups=None, n_perm=0, seed=0, C=1.0, feats=RiemannFeatures, return_predictions=False):
    """Fit features once per fold, score observed labels, then score n_perm label permutations.

    groups: if given, labels are permuted within group (e.g. within session) so that the null
    preserves any class-count imbalance across groups.
    return_predictions: also return the observed labels' per-trial predictions (opt-in): "predictions" (one
    per trial, in the order of y; None for a trial in no test fold) and "fold_of" (the index of the fold that tested
    it, or -1). They come from the very fits that give fold_scores; nothing else in the output changes.
    Returns dict(fold_scores, mean[, null, p][, predictions, fold_of]).
    """
    rng = np.random.default_rng(seed)
    F = [split_features(X, tr, te, feats) for tr, te in folds]

    def score(yy):
        return np.array([bacc(make_clf(C), Ftr, yy[tr], Fte, yy[te]) for (tr, te), (Ftr, Fte) in zip(folds, F)])

    if return_predictions:
        pred, fold_of, scores = [None] * len(y), [-1] * len(y), []
        for k, ((tr, te), (Ftr, Fte)) in enumerate(zip(folds, F)):
            clf = make_clf(C)
            scores.append(bacc(clf, Ftr, y[tr], Fte, y[te]))  # bacc fits clf: its predictions are the scored ones
            for i, p in zip(te, clf.predict(Fte).tolist()):
                pred[i], fold_of[i] = p, k
        obs = np.array(scores)
    else:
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
    if return_predictions:
        out["predictions"], out["fold_of"] = pred, fold_of
    return out


def loso(Xs, ys, C=1.0, feats=RiemannFeatures):
    """Leave-one-subject-out. Xs, ys: dicts subject -> arrays. Returns dict subject -> balanced accuracy."""
    subs = sorted(Xs)
    out = {}
    for s in subs:
        Xtr = np.concatenate([Xs[t] for t in subs if t != s])
        ytr = np.concatenate([ys[t] for t in subs if t != s])
        f = feats().fit(Xtr)
        out[s] = float(bacc(make_clf(C), f.transform(Xtr), ytr, f.transform(Xs[s]), ys[s]))
    return out
