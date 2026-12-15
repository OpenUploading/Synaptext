"""Peripheral-channel (EOG/EMG) controls for EEG (evaluation rule 4, docs/protocol.md §3).

regress_out is ported unchanged in behaviour from Neural-to-Text-Research
silent_speech/leakage_audit/experiments/h6-peripheral-leakage/run.py (H6b/H6c).
"""
import numpy as np


def regress_out(X, E):
    """Per trial OLS: remove from each EEG channel the component predicted by the EXG channels.

    X: (n_trials, n_eeg, T) EEG; E: (n_trials, n_exg, T) peripheral channels of the same trials.
    For each trial, every EEG channel (demeaned) is regressed on the demeaned EXG channels over that
    trial's samples; the fitted part is subtracted and the channel mean restored. Label-free and
    computed within a trial, so it adds no train/test coupling. Output has X's dtype.
    """
    Xc = np.empty_like(X)
    for i in range(len(X)):
        A = E[i].T; A = A - A.mean(0)                         # (T, n_exg)
        B = X[i].T; mu = B.mean(0); B = B - mu                # (T, n_eeg)
        coef, *_ = np.linalg.lstsq(A, B, rcond=None)
        Xc[i] = (B - A @ coef + mu).T
    return Xc
