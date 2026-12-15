import numpy as np

from synaptext.peripheral import regress_out


def _mix(n=5, n_eeg=6, n_exg=3, T=200, noise=0.0, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((n, n_exg, T)) + rng.standard_normal((n, n_exg, 1))      # EXG with per-trial offsets
    W = rng.standard_normal((n, n_eeg, n_exg))                                       # per-trial leakage weights
    offset = rng.standard_normal((n, n_eeg, 1)) * 5
    N = noise * rng.standard_normal((n, n_eeg, T))
    X = np.einsum("nce,net->nct", W, E) + offset + N
    return X.astype(dtype), E.astype(dtype), N


def test_pure_leakage_is_removed_and_means_kept():
    X, E, _ = _mix()
    Xc = regress_out(X, E)
    assert Xc.shape == X.shape
    # EEG that is entirely a per-trial mix of EXG is flattened to its channel means
    np.testing.assert_allclose(Xc, np.broadcast_to(X.mean(-1, keepdims=True), X.shape), atol=1e-8)


def test_residual_is_orthogonal_to_exg_within_each_trial():
    X, E, N = _mix(noise=1.0)
    Xc = regress_out(X, E)
    for i in range(len(X)):
        A = E[i] - E[i].mean(-1, keepdims=True)
        R = Xc[i] - Xc[i].mean(-1, keepdims=True)
        np.testing.assert_allclose(A @ R.T, 0, atol=1e-8)
    np.testing.assert_allclose(Xc.mean(-1), X.mean(-1), atol=1e-10)  # channel means are restored
    # what is left is the part of the noise that the EXG channels do not span: close to the noise itself
    assert np.corrcoef((Xc - Xc.mean(-1, keepdims=True)).ravel(), (N - N.mean(-1, keepdims=True)).ravel())[0, 1] > 0.95


def test_trials_are_independent_and_dtype_kept():
    X, E, _ = _mix(noise=1.0, dtype=np.float32)
    Xc = regress_out(X, E)
    assert Xc.dtype == np.float32
    np.testing.assert_array_equal(regress_out(X[2:3], E[2:3])[0], Xc[2])  # fitted per trial, no cross-trial coupling
