"""E10.1's GPU fit against upstream's CPU fit, on a slice of the data (families/intracranial/SPEC.md §2).

Runs the authors' reconstruction_minimal.py twice on the same slice, the first `--frames` frames of each
participant's features (written by the authors' extract_features.py):

- pristine: the clone at upstream.lock, sklearn's PCA and LinearRegression on the CPU (the check is the one CPU fit
  the bench allows: a small slice, to compare with);
- patched: the copy with patches/series applied, the same steps in float64 torch on one GPU (verwoert_torch.py).

and compares what both write: linearResults.npy (Pearson r per participant, fold and mel bin), explainedVariance.npy
and every <participant>_predicted_spec.npy. The random-shift control (randomResults.npy) draws unseeded random
numbers and the waveforms come from it and Griffin-Lim, so neither is compared. Prints one JSON line and exits 0 when
every difference is within its tolerance, 1 otherwise.

    python -I verwoert_equivalence.py --features DIR --pristine DIR --patched DIR --out DIR [--frames N] [--gpu N]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

SCRIPT = "reconstruction_minimal.py"
TOL_R = 1e-6        # Pearson r, absolute
TOL_EV = 1e-9       # explained-variance ratio, absolute
TOL_SPEC = 1e-6     # predicted log-mel spectrogram, absolute, relative to the original spectrogram's std


def slice_features(src: Path, dst: Path, frames: int) -> list[str]:
    """dst/features: the first `frames` frames of each participant's per-frame arrays; feat_names as they are."""
    out = dst / "features"
    out.mkdir(parents=True)
    pts = sorted(p.name[: -len("_feat.npy")] for p in src.glob("sub-*_feat.npy"))
    for pt in pts:
        for kind in ("feat", "spec", "procWords"):
            a = np.load(src / f"{pt}_{kind}.npy", allow_pickle=True)
            np.save(out / f"{pt}_{kind}.npy", a[:frames])
        shutil.copy(src / f"{pt}_feat_names.npy", out / f"{pt}_feat_names.npy")
    return pts


def run(python: str, code: Path, cwd: Path, env: dict) -> None:
    """The authors' script, from its own folder (its imports), in cwd (its ./features and ./results)."""
    r = subprocess.run([python, str(code / SCRIPT)], cwd=cwd, env=env, capture_output=True, text=True)
    sys.stderr.write(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"{code / SCRIPT} exited {r.returncode} in {cwd}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--features", type=Path, required=True, help="the features folder extract_features.py wrote")
    ap.add_argument("--pristine", type=Path, required=True, help="the pristine clone")
    ap.add_argument("--patched", type=Path, required=True, help="the patched copy")
    ap.add_argument("--out", type=Path, required=True, help="an empty or missing folder for both runs")
    ap.add_argument("--frames", type=int, default=4000, help="frames per participant (default 4000, 40 s)")
    ap.add_argument("--gpu", default="0", help="the CUDA card of the patched run")
    ap.add_argument("--python", default=sys.executable, help="the env's interpreter for both runs")
    a = ap.parse_args()

    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty")
    cpu, gpu = a.out / "cpu", a.out / "gpu"
    pts = slice_features(a.features, cpu, a.frames)
    if not pts:
        raise SystemExit(f"no sub-*_feat.npy in {a.features}")
    gpu.mkdir(parents=True)
    (gpu / "features").symlink_to(cpu / "features", target_is_directory=True)

    base = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CUDA_VISIBLE"))}
    run(a.python, a.pristine, cpu, {**base, "CUDA_VISIBLE_DEVICES": ""})
    run(a.python, a.patched, gpu, {**base, "CUDA_VISIBLE_DEVICES": a.gpu, "INTRACRANIAL_DEVICE": "cuda"})

    rc, rg = cpu / "results", gpu / "results"
    d_r = float(np.max(np.abs(np.load(rc / "linearResults.npy") - np.load(rg / "linearResults.npy"))))
    d_ev = float(np.max(np.abs(np.load(rc / "explainedVariance.npy") - np.load(rg / "explainedVariance.npy"))))
    d_spec = 0.0
    for pt in pts:
        scale = float(np.std(np.load(cpu / "features" / f"{pt}_spec.npy")))
        d = np.max(np.abs(np.load(rc / f"{pt}_predicted_spec.npy") - np.load(rg / f"{pt}_predicted_spec.npy")))
        d_spec = max(d_spec, float(d) / scale)
    ok = d_r <= TOL_R and d_ev <= TOL_EV and d_spec <= TOL_SPEC
    print(json.dumps({"check": "E10.1 GPU fit vs upstream CPU fit", "participants": len(pts), "frames": a.frames,
                      "max_abs_diff_r": d_r, "tol_r": TOL_R, "max_abs_diff_explained_variance": d_ev,
                      "tol_explained_variance": TOL_EV, "max_rel_diff_predicted_spec": d_spec,
                      "tol_predicted_spec": TOL_SPEC, "ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
