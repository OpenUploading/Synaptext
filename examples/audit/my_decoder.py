"""An example user decoder for `synaptext audit` model mode: nearest class centroid on per-channel means of each half.

Any function with this signature works: fit_predict(X_train, y_train, X_test, *, seed) -> one prediction per test row.
It is given no test labels. numpy only.
"""
import numpy as np


def features(X):
    half = X.shape[-1] // 2
    return np.concatenate([X[..., :half].mean(-1), X[..., half:].mean(-1)], axis=1)


def fit_predict(X_train, y_train, X_test, *, seed=0):
    F, G = features(X_train), features(X_test)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    F, G = (F - mu) / sd, (G - mu) / sd
    classes = np.unique(y_train)
    centroids = np.stack([F[y_train == c].mean(0) for c in classes])
    return classes[np.argmin(((G[:, None, :] - centroids[None]) ** 2).sum(-1), axis=1)]
