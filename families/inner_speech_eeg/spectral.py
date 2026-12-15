"""Frequency bands and electrode subsets for H7 (spectral and spatial origin of the decodable information).

Ported from leakage_audit experiments/h7-spectral-origin/run.py.

Bands: (l_freq, h_freq, resample) passed to data.load_session. The 40-100 Hz band keeps the native 256 Hz
sampling (resample=None); the other bands are resampled to 128 Hz as in H1. The epochs ship band-passed
0.5-100 Hz, so 100 Hz is the upper limit of the data.

Electrode subsets: the 32 BioSemi-128 electrodes nearest to and farthest from the point (0, 0, max z) of
MNE's `biosemi128` montage (that point is electrode A1, the vertex). Indices refer to the montage order
A1..A32, B1..B32, C1..C32, D1..D32, which is the channel order of the ds003626 EEG epochs
(check_channel_order verifies this).

Caveat found while porting (not changed, so that the numbers stay the audit's): the central-32 boundary
falls inside a ring of 16 electrodes at the same nominal distance from the vertex (ranks 24-39). Which 8 of
them are central is decided by a 1-ulp rounding difference in the montage coordinates (about 1e-17 m), not
by geometry. The rim-32 boundary has a clear gap (0.0145 m).
"""
import numpy as np

BANDS = {"1-12": (1, 12, 128), "12-20": (12, 20, 128), "20-40": (20, 40, 128), "40-100": (40, 100, None)}
SUBSET_BANDS = ("1-12", "20-40")  # bands where the central-32 / rim-32 subsets are also evaluated


def band_kwargs(band: str) -> dict:
    l_freq, h_freq, resample = BANDS[band]
    return {"l_freq": l_freq, "h_freq": h_freq, "resample": resample}


def montage_names() -> list[str]:
    import mne
    return list(mne.channels.make_standard_montage("biosemi128").ch_names)


def vertex_distances() -> np.ndarray:
    """Distance of every montage electrode from (0, 0, max z), in montage order (metres)."""
    import mne
    mont = mne.channels.make_standard_montage("biosemi128")
    pos = mont.get_positions()["ch_pos"]
    vertex = np.array([0, 0, max(p[2] for p in pos.values())])
    return np.array([np.linalg.norm(pos[n] - vertex) for n in mont.ch_names])


def central_rim(n: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the n electrodes nearest to (central) and farthest from (rim) the vertex."""
    order = np.argsort(vertex_distances())
    return order[:n], order[-n:]


def check_channel_order(sub: int, ses: int = 1) -> None:
    """Raise if the EEG epochs of (sub, ses) are not in montage order, which the subset indices assume."""
    import mne
    from families.inner_speech_eeg.data import session_path
    ep = mne.read_epochs(session_path(sub, ses) + "-epo.fif", preload=False, verbose=False)
    if ep.ch_names != montage_names():
        raise RuntimeError(f"sub-{sub:02d} ses-{ses:02d}: EEG channel order differs from the biosemi128 montage")
