"""Which OpenNeuro subject (UTS0x) is repo subject S2/S3 (SPEC.md section 1a)?

The repo's ROI voxel indices (data_train/ROIs/<ID>.json, indices into the cortical-voxel vector) must form compact
clusters in 3D when mapped through the right subject's pycortex mask (mask_thick.nii.gz; voxel order = flatnonzero
of the volume as pycortex loads it, i.e. nibabel data .T = the raw NIfTI bytes reshaped to (nz, ny, nx)). The known
pair S1 = UTS01 checks the method. For every ROI x mask it reports the 26-connected components, the mean number of
ROI neighbours per ROI voxel, and the share of ROI voxels with at least one ROI neighbour (and that share for random
cortical voxels of the same count).

Usage (needs only numpy; reads the Box data_train/ROIs and the three masks under openneuro/):
    python -I map_subjects.py $SYNAPTEXT_DATA/tang2023 --out $SYNAPTEXT_RUNS/semantic_fmri/_mapping/mapping.json
"""
import argparse, gzip, json, struct
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("data", type=Path, help="$SYNAPTEXT_DATA/tang2023")
ap.add_argument("--out", type=Path)
args = ap.parse_args()
data = args.data
DT = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64, 512: np.uint16, 768: np.uint32}

def mask_coords(uts):
    raw = gzip.open(data / f"openneuro/ds003020/derivatives/pycortex-db/{uts}/transforms/{uts}_auto/mask_thick.nii.gz").read()
    endian = "<" if struct.unpack("<i", raw[:4])[0] == 348 else ">"
    dim = struct.unpack(endian + "8h", raw[40:56])
    datatype = struct.unpack(endian + "h", raw[70:72])[0]
    vox_offset = int(struct.unpack(endian + "f", raw[108:112])[0])
    nx, ny, nz = dim[1:4]
    vol = np.frombuffer(raw[vox_offset:], dtype=np.dtype(DT[datatype]).newbyteorder(endian), count=nx * ny * nz)
    vol = vol.reshape(nz, ny, nx)  # == nibabel get_fdata().T (pycortex order)
    idx = np.flatnonzero(vol)
    return np.stack(np.unravel_index(idx, vol.shape), 1), vol.shape

OFFS = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]

def neighbour_share(coords):
    s = set(map(tuple, coords))
    return float(np.mean([any((x + a, y + b, z + c) in s for a, b, c in OFFS) for x, y, z in s]))

def cluster_stats(coords):
    """26-connected components and mean number of ROI neighbours per ROI voxel."""
    s = set(map(tuple, coords)); seen = set(); comps = []
    for v in s:
        if v in seen: continue
        stack = [v]; seen.add(v); n = 0
        while stack:
            x, y, z = stack.pop(); n += 1
            for a, b, c in OFFS:
                w = (x + a, y + b, z + c)
                if w in s and w not in seen: seen.add(w); stack.append(w)
        comps.append(n)
    nb = np.mean([sum((x + a, y + b, z + c) in s for a, b, c in OFFS) for x, y, z in s])
    comps.sort(reverse=True)
    return {"components": len(comps), "largest2": comps[:2], "mean_neighbours": round(float(nb), 2)}

masks = {u: mask_coords(u) for u in ("UTS01", "UTS02", "UTS03")}
out = {"n_voxels": {u: len(c) for u, (c, _) in masks.items()}, "shape": {u: list(s) for u, (_, s) in masks.items()}}
rng = np.random.default_rng(0)
for sid in ("S1", "S2", "S3"):
    rois = json.loads((data / f"data_train/ROIs/{sid}.json").read_text())
    for roi in ("auditory", "speech"):
        ix = np.asarray(rois[roi])
        for u, (c, _) in masks.items():
            key = f"{sid}/{roi}/{u}"
            if ix.max() >= len(c):
                out[key] = "index out of range"; continue
            rand = np.mean([neighbour_share(c[rng.choice(len(c), len(ix), replace=False)]) for _ in range(3)])
            out[key] = {"n": len(ix), "neighbour_share": round(neighbour_share(c[ix]), 3), "random_same_n": round(float(rand), 3),
                        **cluster_stats(c[ix])}
print(json.dumps(out["n_voxels"]))
for k, v in out.items():
    if "/" in k: print(k, json.dumps(v))
if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
