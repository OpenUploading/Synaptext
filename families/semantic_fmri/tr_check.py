"""Check Tang 2023 training responses against data_train/respdict.json (called by download.sh, stage trcheck).

For each subject (repo ID : OpenNeuro ID, e.g. S2:UTS02) and each training story of the given sessions: the first
dimension of data_train/train_response/<ID>/<story>.hf5 ("data") must equal respdict.json's TR count minus 20.
Upstream (6b25dd5) simulates respdict - 5 TRs (utils_ridge/stimulus_utils.load_simulated_trfiles, pad=5) and
get_stim/train_WR then trim [5+TRIM:-TRIM] with config.TRIM = 5, so the stimulus has respdict - 20 rows and the
responses must match it. The voxel count (second dimension) must be the same in every file of a subject, equal the
number of non-zero voxels of that subject's mask_thick.nii.gz (when the mask is present; this is what pins the
repo ID to the OpenNeuro ID), and lie above every index in data_train/ROIs/<ID>.json. Test responses (ds004510)
must have the same voxel count.
Writes <tang2023>/TR_CHECK.tsv; exit 1 on any mismatch. Needs h5py and numpy.
Usage: python -I tr_check.py $SYNAPTEXT_DATA/tang2023 "2 3 4 5 6 7 8 9 10 11 12 14 15 18 20" S1:UTS01 S2:UTS02 S3:UTS03
       (no subject arguments = S1:UTS01)
"""
import glob
import gzip
import json
import os
import struct
import sys

import h5py
import numpy as np

OFFSET = 5 + (5 + 5) + 5  # pad + (5 + TRIM) + TRIM, see the docstring
NIFTI_DTYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16, 768: np.uint32}


def roi_max(obj):
    if isinstance(obj, dict):
        return max((roi_max(v) for v in obj.values()), default=-1)
    if isinstance(obj, list):
        return max((roi_max(v) for v in obj), default=-1)
    return int(obj) if isinstance(obj, (int, float)) else -1


def mask_voxels(dest, uts):
    """Non-zero voxels of the subject's pycortex cortical mask, or None if the mask is not there."""
    path = os.path.join(dest, "openneuro", "ds003020", "derivatives", "pycortex-db", uts, "transforms",
                        f"{uts}_auto", "mask_thick.nii.gz")
    if not os.path.exists(path):
        return None
    raw = gzip.open(path).read()
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(endian + "8h", raw[40:56])
    dtype = np.dtype(NIFTI_DTYPES[struct.unpack(endian + "h", raw[70:72])[0]]).newbyteorder(endian)
    offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    return int(np.count_nonzero(np.frombuffer(raw[offset:], dtype=dtype, count=dim[1] * dim[2] * dim[3])))


def check_subject(dest, sid, uts, stories, respdict):
    train = os.path.join(dest, "data_train")
    rows, bad, nvox_seen = [], 0, set()
    for st in stories:
        path = os.path.join(train, "train_response", sid, st + ".hf5")
        if not os.path.exists(path):
            rows.append((f"{sid}/train/{st}", respdict.get(st, "-"), "-", "-", "-", "missing")); bad += 1
            continue
        with h5py.File(path, "r") as hf:
            shape = hf["data"].shape
        nvox_seen.add(shape[1])
        expected = respdict[st] - OFFSET if st in respdict else None
        ok = expected == shape[0]
        bad += not ok
        rows.append((f"{sid}/train/{st}", respdict.get(st, "-"), expected, shape[0], shape[1],
                     "ok" if ok else "TR_MISMATCH"))
    nvox = nvox_seen.pop() if len(nvox_seen) == 1 else None
    if nvox is None:
        bad += 1
    mask_n = mask_voxels(dest, uts)
    mask_ok = mask_n is None or mask_n == nvox
    bad += not mask_ok
    rows.append((f"{sid}/mask {uts} voxels", "-", mask_n if mask_n is not None else "-", "-",
                 nvox if nvox else sorted(nvox_seen),
                 ("ok" if mask_n is not None else "no mask") if mask_ok else "MASK_MISMATCH"))
    rmax = roi_max(json.load(open(os.path.join(train, "ROIs", f"{sid}.json"))))
    roi_ok = bool(nvox) and rmax < nvox
    bad += not roi_ok
    rows.append((f"{sid}/roi/{sid}.json max index", "-", "-", rmax, nvox if nvox else sorted(nvox_seen),
                 "ok" if roi_ok else f"ROI_BAD (max {rmax})"))
    test_root = os.path.join(dest, "data_test", "test_response", sid)
    n_test = 0
    for path in sorted(glob.glob(os.path.join(test_root, "*", "*.hf5"))):
        with h5py.File(path, "r") as hf:
            shape = hf["data"].shape
        same = nvox is not None and shape[1] == nvox
        bad += not same
        n_test += 1
        rows.append((f"{sid}/test/{os.path.relpath(path, test_root)}", "-", "-", shape[0], shape[1],
                     "ok" if same else "NVOX_MISMATCH"))
    print(f"trcheck {sid}={uts}: {sum('/train/' in r[0] for r in rows)} training stories, nvox {nvox}, "
          f"mask {mask_n}, ROI max {rmax}, {n_test} test files, {bad} problems")
    return rows, bad


def main(dest, sessions, pairs):
    train = os.path.join(dest, "data_train")
    s2s = json.load(open(os.path.join(train, "sess_to_story.json")))
    respdict = json.load(open(os.path.join(train, "respdict.json")))
    stories = [st for s in sessions.split() for st in s2s[s]]
    rows, bad = [], 0
    for pair in pairs or ["S1:UTS01"]:
        sid, uts = pair.split(":")
        r, b = check_subject(dest, sid, uts, stories, respdict)
        rows += r
        bad += b
    with open(os.path.join(dest, "TR_CHECK.tsv"), "w") as fh:
        fh.write("item\trespdict_trs\texpected\thf5_trs\tnvox\tstatus\n")
        for r in rows:
            fh.write("\t".join(map(str, r)) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:]))
