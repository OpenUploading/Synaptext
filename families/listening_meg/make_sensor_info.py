"""Write $SYNAPTEXT_DATA/libribrain/meg_sensors_information.json, the sensor file MEG-XL's LibriBrain loader requires.

MEG-XL (`brainstorm/data/libribrain_word_aligned_dataset.py`, `preprocessing.load_libribrain_sensors`) reads
`<data.root>/meg_sensors_information.json`: a list of {ch_name, coil_type, coord_frame, loc}, i.e. MNE's
`info["chs"]` fields, and takes the position (loc[0:3]) and one orientation vector from `loc` for each channel.
Neither the MEG-XL repo nor the HF dataset pnpl/LibriBrain ships that file (checked 2026-12-04: not at the
dataset root, not in metadata/, not in the task folders). So we rebuild it from the measurement info of the
preprocessed recordings the serialised H5 files were made from (pnpl/LibriBrain@5a7c332,
derivatives/preproc/.../*_proc-bads+headpos+sss+notch+bp+ds_meg.fif), the two smallest:
  Sherlock2 ses-3 (249,626,019 B) and Sherlock1 ses-10 (273,863,839 B),
downloaded with hf_fetch.py (sha256 = the HF LFS id). Only the headers are read (`mne.io.read_info`). The raw
recordings are not the right source: their magnetometers are coil type 3022 (T1) with nominal orientations, and
SSS with fine calibration turns them into 3024 (T3) and rotates the coil normals (MEG0111: z component -0.99990
raw, -0.99979 after SSS). MEG-XL counts only coil type 3024 as a magnetometer.
The MEG channels are written in H5 channel order. Checks before writing:
  - both recordings give identical entries (device-frame geometry does not depend on the session);
  - the 306 MEG channel names equal the `channel_names` attribute of every serialised H5 in the tree;
  - their positions equal the dataset's own metadata/sensor_xyz.json (306 positions, H5 channel order);
  - 102 magnetometers (coil type 3024) and 204 planar gradiometers (3012), all in device coordinates.

    python -m families.listening_meg.make_sensor_info     (an env with mne and h5py: listening_meg_xl or _pnpl)
"""
import argparse
import glob
import hashlib
import json
import os

from families.listening_meg import hf_fetch

REPO = "pnpl/LibriBrain"
REVISION = "5a7c332b34fc7be329c4df3e527a41f67bfd878f"
_PROC = "derivatives/preproc/sub-0/{ses}/meg/sub-0_{ses}_task-{task}_run-1_proc-bads+headpos+sss+notch+bp+ds_meg.fif"
FIFS = {  # path -> sha256 (HF LFS id at REVISION)
    "Sherlock2/" + _PROC.format(ses="ses-3", task="Sherlock2"):
        "5c433a7e377f8faef62c469f9a185920d6f37955dcd6cd94f1ba533744954110",
    "Sherlock1/" + _PROC.format(ses="ses-10", task="Sherlock1"):
        "9f4de8cac295e36f897a78e3415780c3b3a738c8b1f16340a8ec48aea789b3ad",
}
OUT_NAME = "meg_sensors_information.json"
MAG, GRAD, DEVICE = 3024, 3012, 1  # FIFFV_COIL_VV_MAG_T3, FIFFV_COIL_VV_PLANAR_T1, FIFFV_COORD_DEVICE


def sensor_entries(info, order):
    """MNE info -> MEG-XL's list of {ch_name, coil_type, coord_frame, loc}, in the given channel order."""
    chs = {c["ch_name"]: c for c in info["chs"]}
    missing = [n for n in order if n not in chs]
    if missing:
        raise SystemExit(f"{len(missing)} H5 channels are not in the FIF info: {missing[:5]}")
    return [{"ch_name": n, "coil_type": int(chs[n]["coil_type"]), "coord_frame": int(chs[n]["coord_frame"]),
             "loc": [float(v) for v in chs[n]["loc"]]} for n in order]


def check_entries(entries, positions):
    """positions: metadata/sensor_xyz.json (one [x, y, z] per channel, same order). Raises on any disagreement."""
    if len(entries) != 306 or len(positions) != 306:
        raise SystemExit(f"expected 306 MEG channels, got {len(entries)} entries and {len(positions)} positions")
    kinds = [e["coil_type"] for e in entries]
    if kinds.count(MAG) != 102 or kinds.count(GRAD) != 204:
        raise SystemExit(f"coil types: {kinds.count(MAG)} magnetometers, {kinds.count(GRAD)} gradiometers "
                         f"(expected 102 / 204)")
    if any(e["coord_frame"] != DEVICE for e in entries):
        raise SystemExit("some MEG channels are not in device coordinates")
    bad = [e["ch_name"] for e, p in zip(entries, positions) if [float(v) for v in p] != e["loc"][:3]]
    if bad:
        raise SystemExit(f"{len(bad)} positions differ from metadata/sensor_xyz.json: {bad[:5]}")


def h5_channel_order(tree):
    import h5py
    order, files = None, sorted(glob.glob(os.path.join(tree, "Sherlock*", "derivatives", "serialised", "*.h5")))
    if not files:
        raise SystemExit(f"no serialised H5 under {tree}")
    for f in files:
        with h5py.File(f, "r") as h:  # one string "MEG0111, MEG0112, ..."; MEG-XL splits it on ", "
            raw = h.attrs["channel_names"]
            names = (raw.decode() if isinstance(raw, bytes) else str(raw)).split(", ")
        if order is None:
            order = names
        elif names != order:
            raise SystemExit(f"{f}: channel order differs from {files[0]}")
    return order, len(files)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.join(os.environ.get("SYNAPTEXT_DATA", ""), "libribrain"))
    a = ap.parse_args(argv)
    import mne

    order, n_h5 = h5_channel_order(a.tree)
    per_file = []
    for name, sha in FIFS.items():
        fif = hf_fetch.fetch(REPO, REVISION, name, hf_fetch.cache_root(REPO, "dataset"), "dataset")
        if hf_fetch.digest(fif, sha) != sha:
            raise SystemExit(f"{fif}: sha256 differs from the pinned {sha}")
        per_file.append(sensor_entries(mne.io.read_info(fif, verbose="error"), order))
    entries = per_file[0]
    if any(e != entries for e in per_file[1:]):
        raise SystemExit("the recordings disagree on the MEG channel info")
    with open(os.path.join(a.tree, "metadata", "sensor_xyz.json")) as fh:
        check_entries(entries, json.load(fh))
    text = json.dumps(entries)
    out = os.path.join(a.tree, OUT_NAME)
    if os.path.exists(out) and open(out).read() != text:
        raise SystemExit(f"{out} exists with other content; move it away to rebuild")
    if os.path.islink(out) or os.path.realpath(os.path.dirname(out)) != os.path.realpath(a.tree):
        raise SystemExit(f"{out} must be a plain file inside the tree")
    with open(out, "w") as fh:
        fh.write(text)
    print(f"wrote {out}: 306 MEG channels (102 mag, 204 grad), order of {n_h5} H5 files, positions = "
          f"metadata/sensor_xyz.json, identical in {len(FIFS)} recordings; sha256 "
          f"{hashlib.sha256(text.encode()).hexdigest()}; source {REPO}@{REVISION[:7]} {', '.join(FIFS)}")


if __name__ == "__main__":
    main()
