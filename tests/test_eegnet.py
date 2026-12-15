import numpy as np
import pytest

torch = pytest.importorskip("torch")

from families.inner_speech_eeg.eegnet import EEGNet, fit_predict, setup_torch  # noqa: E402

N_CH, N_TIMES = 6, 64


def _data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, N_CH, N_TIMES)).astype(np.float32)
    y = np.tile(np.arange(4), n // 4 + 1)[:n]
    X[:, 0, :] += y[:, None] * 0.5  # a little signal so training is not purely noise
    return X, y


@pytest.fixture(autouse=True, scope="module")
def _cpu():
    setup_torch("cpu")


def test_forward_shape():
    # Nieto windows as loaded by data.load_subject: 128 EEG channels x 320 samples (1.0-3.5 s at 128 Hz)
    net = EEGNet(128, 320).eval()
    with torch.no_grad():
        out = net(torch.zeros(3, 128, 320))
    assert out.shape == (3, 4)
    assert EEGNet(N_CH, N_TIMES).eval()(torch.zeros(2, N_CH, N_TIMES)).shape == (2, 4)


def test_same_seed_same_predictions_on_cpu():
    Xtr, ytr = _data(48, 0)
    Xte, _ = _data(20, 1)
    p1, i1 = fit_predict(Xtr, ytr, Xte, epochs=4, seed=7, patience=25, device="cpu")
    p2, i2 = fit_predict(Xtr, ytr, Xte, epochs=4, seed=7, patience=25, device="cpu")
    assert np.array_equal(p1, p2)
    assert i1 == i2


def test_test_trial_prediction_does_not_depend_on_other_test_trials():
    """No test-set statistics: X_te predicted alone equals X_te predicted inside a larger, shuffled batch."""
    Xtr, ytr = _data(48, 0)
    Xte, _ = _data(10, 1)
    Xother, _ = _data(30, 2)
    Xother = Xother * 5.0 + 3.0  # very different statistics, so batch-level normalisation would show
    big = np.concatenate([Xother, Xte])
    order = np.random.default_rng(3).permutation(len(big))
    alone, _ = fit_predict(Xtr, ytr, Xte, epochs=4, seed=11, device="cpu")
    mixed, _ = fit_predict(Xtr, ytr, big[order], epochs=4, seed=11, device="cpu")
    pos = np.argsort(order)[len(Xother):]  # where each X_te trial landed in the shuffled batch
    assert np.array_equal(alone, mixed[pos])
    single = np.array([fit_predict(Xtr, ytr, Xte[i:i + 1], epochs=4, seed=11, device="cpu")[0][0] for i in range(3)])
    assert np.array_equal(alone[:3], single)
