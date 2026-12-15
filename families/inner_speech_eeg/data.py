"""Loader for Nieto et al. 2022 inner-speech EEG (OpenNeuro ds003626, derivatives).

Ported from Neural-to-Text-Research silent_speech/leakage_audit/src/data.py; only the data root changed
(now $SYNAPTEXT_DATA/ds003626/derivatives, override with DS003626).

Each session ships MNE epochs (-0.5 .. 4.0 s, 256 Hz, 128 EEG channels, 0.5-100 Hz band-pass) and a
pickled events array with columns [sample, class, condition, session]:
  class     0 = Arriba (up), 1 = Abajo (down), 2 = Derecha (right), 3 = Izquierda (left)
  condition 0 = pronounced, 1 = inner speech, 2 = visualized
"""
import os
import pickle
import warnings

import numpy as np

from synaptext.paths import data_root

warnings.filterwarnings("ignore")
SUBJECTS = list(range(1, 11))
SESSIONS = [1, 2, 3]
COND = {"pronounced": 0, "inner": 1, "visualized": 2}
CLASS_NAMES = ["up", "down", "right", "left"]


def root():
    return os.environ.get("DS003626") or str(data_root() / "ds003626" / "derivatives")


def session_path(sub, ses, kind="eeg"):
    return os.path.join(root(), f"sub-{sub:02d}", f"ses-{ses:02d}", f"sub-{sub:02d}_ses-{ses:02d}_{kind}")


def load_session(sub, ses, tmin=1.0, tmax=3.5, l_freq=1.0, h_freq=40.0, resample=128, kind="eeg"):
    """Return X (n_trials, n_ch, n_times), y (class), cond (condition) for one session.

    The action interval of a trial is 1.5-3.5 s after cue onset in the original protocol; the default
    window 1.0-3.5 s includes 0.5 s of pre-action period. Filtering is applied to the epochs before
    cropping so that edge artefacts fall outside the window.
    """
    import mne
    mne.set_log_level("ERROR")
    ep = mne.read_epochs(session_path(sub, ses, kind) + "-epo.fif", preload=True, verbose=False)
    with open(session_path(sub, ses, "events") + ".dat", "rb") as f:
        ev = pickle.load(f)  # published dataset file; same loader as the original release
    assert len(ev) == len(ep), f"events/epochs mismatch sub{sub} ses{ses}: {len(ev)} vs {len(ep)}"
    if l_freq or h_freq:
        ep.filter(l_freq, h_freq, verbose=False)
    ep.crop(tmin, tmax)
    if resample and resample != ep.info["sfreq"]:
        ep.resample(resample, verbose=False)
    X = ep.get_data().astype(np.float32)
    return X, ev[:, 1].astype(int), ev[:, 2].astype(int)


def load_subject(sub, condition="inner", sessions=SESSIONS, **kw):
    """Concatenate sessions for one subject and one condition. Returns X, y, session_id."""
    Xs, ys, ss = [], [], []
    for ses in sessions:
        X, y, c = load_session(sub, ses, **kw)
        m = c == COND[condition]
        Xs.append(X[m]); ys.append(y[m]); ss.append(np.full(m.sum(), ses))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)


def windows(X, y, groups, win=1.0, step=0.5, sfreq=128):
    """Slice trials into overlapping sub-windows. Returns Xw, yw, trial_id (for grouped CV), group."""
    n, c, t = X.shape
    w, s = int(win * sfreq), int(step * sfreq)
    starts = list(range(0, t - w + 1, s))
    Xw = np.stack([X[:, :, a:a + w] for a in starts], axis=1).reshape(n * len(starts), c, w)
    yw = np.repeat(y, len(starts)); tid = np.repeat(np.arange(n), len(starts))
    gw = np.repeat(groups, len(starts))
    return Xw, yw, tid, gw
