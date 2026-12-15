import numpy as np
import pytest

from families.inner_speech_eeg.spectral import BANDS, band_kwargs, central_rim, montage_names, vertex_distances

pytest.importorskip("mne")


def test_bands_match_audit():
    assert band_kwargs("40-100") == {"l_freq": 40, "h_freq": 100, "resample": None}  # native 256 Hz, above 64 Hz Nyquist of 128
    assert all(BANDS[b][2] == 128 for b in ("1-12", "12-20", "20-40"))


def test_central_and_rim_are_disjoint_and_ordered_by_distance():
    central, rim = central_rim(32)
    d = vertex_distances()
    names = montage_names()
    assert len(names) == 128 and names[0] == "A1" and names[-1] == "D32"
    assert len(central) == len(rim) == 32 and not set(central) & set(rim)
    assert names[int(np.argmin(d))] == "A1" and 0 in central  # A1 is the vertex
    assert d[central].max() <= np.sort(d)[31] and d[rim].min() >= np.sort(d)[96]
    assert np.sort(d)[96] - np.sort(d)[95] > 0.01  # the rim boundary is a real gap between rings


# The subsets the audit used: the H7 port reproduces every per-subject central32 / rim32 value of the audit's
# h7_results.json exactly with these indices (run of 2026-12-04; the one differing rim32 value, sub-05 inner 20-40 Hz, is a
# LogisticRegression stopping-tolerance flip of one trial, not a subset difference).
AUDIT_CENTRAL32 = [0, 1, 2, 3, 5, 18, 32, 33, 34, 50, 51, 52, 53, 63, 64, 65, 66, 74, 84, 85, 86, 87, 96, 97, 98, 108,
                   109, 110, 111, 112, 113, 114]
AUDIT_RIM32 = [9, 10, 11, 12, 13, 14, 22, 23, 24, 25, 26, 27, 38, 39, 40, 41, 42, 45, 57, 58, 70, 71, 79, 80, 92, 93, 102,
               103, 118, 119, 126, 127]


def test_subsets_are_the_audit_subsets():
    # Guard: the central-32 boundary splits a ring of 16 equidistant electrodes by 1-ulp rounding of the montage
    # coordinates, so a different libm / numpy / MNE build could silently pick another 8 of them.
    central, rim = central_rim(32)
    assert sorted(central.tolist()) == AUDIT_CENTRAL32
    assert sorted(rim.tolist()) == AUDIT_RIM32


def test_central_boundary_lies_inside_an_equidistant_ring():
    d = vertex_distances()
    s = np.sort(d)
    ring = np.flatnonzero(np.isclose(d, s[31], rtol=0, atol=1e-12))
    assert len(ring) == 16 and len(set(ring) & set(AUDIT_CENTRAL32)) == 8
