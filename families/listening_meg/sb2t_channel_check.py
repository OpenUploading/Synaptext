"""E4.12 pre-run check: SimpleB2T's sensor layout is in LibriBrain's H5 channel order.

SimpleB2T (neural-processing-lab/SimpleB2T, pinned in upstream.lock) ships `simpleb2t/assets/positions.npy`, one 2-D
position per input channel. Its own test (tests/test_pnpl_data.py) shows how the file was made and which order it
assumes: MNE's "Vectorview-all" layout, x and y scaled to [0, 1] per axis, row i the position of the H5 file's channel i.
sb2t_train.py feeds the model windows in the order of the LibriBrain serialised H5's `channel_names` attribute, so the
two orders must agree, or every channel is given another sensor's position.

The check rebuilds the expected array from the H5 names exactly as that test does and compares it with positions.npy,
element for element. It also compares the names of every H5 file given, which must agree with each other. It writes
one JSON summary to stdout and exits 1 on any mismatch, so the job stops before the experiment is submitted.

    python sb2t_channel_check.py --positions <clone>/simpleb2t/assets/positions.npy --h5 a.h5 [b.h5 ...]

Needs numpy, h5py and mne (any version: the Vectorview-all layout file ships with MNE unchanged).
"""

import argparse
import json
import sys

import numpy as np


def h5_names(path):
    import h5py

    with h5py.File(path, "r") as h:
        raw = h.attrs["channel_names"]
    if isinstance(raw, bytes):
        raw = raw.decode()
    if isinstance(raw, str):  # one string "MEG0111, MEG0112, ..."
        return [n.strip() for n in raw.split(",")]
    return [n.decode() if isinstance(n, bytes) else str(n) for n in raw]


def expected_positions(names):
    import mne

    layout = mne.channels.read_layout("Vectorview-all")
    xy = layout.pos[:, :2]
    pos = ((xy - xy.min(0)) / np.ptp(xy, axis=0)).astype("float32")
    index = {n.replace(" ", ""): i for i, n in enumerate(layout.names)}
    missing = [n for n in names if n not in index]
    if missing:
        return None, missing
    return pos[[index[n] for n in names]], []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--positions", required=True)
    ap.add_argument("--h5", nargs="+", required=True)
    a = ap.parse_args(argv)

    out = {"positions": a.positions, "h5": a.h5, "problems": []}
    positions = np.load(a.positions, allow_pickle=False)
    out["positions_shape"] = list(positions.shape)
    names = [h5_names(p) for p in a.h5]
    out["n_channels"] = [len(n) for n in names]
    for p, n in zip(a.h5[1:], names[1:]):
        if n != names[0]:
            out["problems"].append(f"{p}: channel_names differ from {a.h5[0]}")
    expected, missing = expected_positions(names[0])
    if missing:
        out["problems"].append(f"names not in Vectorview-all: {missing[:10]}")
    elif expected.shape != positions.shape:
        out["problems"].append(f"shape {list(positions.shape)} vs expected {list(expected.shape)}")
    else:
        rows = ~np.all(expected == positions, axis=1)
        out["rows_that_differ"] = int(rows.sum())
        out["max_abs_difference"] = float(np.abs(expected - positions).max())
        if rows.any():
            first = [names[0][i] for i in np.flatnonzero(rows)[:10]]
            out["problems"].append(f"{int(rows.sum())} of {len(rows)} rows differ; first channels: {first}")
    out["first_names"] = names[0][:6]
    out["ok"] = not out["problems"]
    print(json.dumps(out, indent=2))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
