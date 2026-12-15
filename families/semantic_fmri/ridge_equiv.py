"""Equivalence check of patch 0006 (GPU ridge): upstream numpy ridge.py against ridge_torch.py on a small seeded
problem, with Python's `random` seeded identically before both runs. Run in the tang2023 env (numpy + torch).

  --device cpu   ridge_torch's functions with device="cpu" (torch on CPU, LAPACK gesdd like numpy). Tiny: a check,
                 not training. tests/test_semantic_fmri_ridge_gpu.py runs this.
  --device cuda  the patched ridge.py's public functions with SEMDEC_DEVICE=cuda, i.e. through the dispatch, on the
                 card run_gpu.sh / gpu_launch.py gated (never pick a card here).

The problem: T x (N+2) stimulus with two duplicated columns (rank N: ridge_corr's singcutoff truncation drops two
singular values), M responses with signal-to-noise ratios spread over 2.5 decades (seven different best alphas out of
ten), one constant response (zero variance: the fit metric is NaN -> 0) and one NaN cell (ridge_corr keeps it,
ridge and the final weights take nan_to_num). Every bootstrap configuration runs twice on the torch side, in one
block and in blocks of a few responses (SEMDEC_RIDGE_MEM_MIB), so blocking is checked as well.

Checks: identical chosen alpha per response (with normalpha: the same index, values equal to 1e-12, since each side
scales by its own largest singular value), identical Python random state afterwards (same number and order of shuffle
calls), weights within --rtol of the largest weight, fit metrics within --atol. Each check also gives `torch_sha256`, a
digest of the torch side's outputs (float64 bytes), so runs of two versions of ridge_torch.py on the same seeds and
device can be compared exactly. Prints one line `RIDGE_EQUIV {json}`; exit 0 when every check passes, 1 otherwise.

  --svd-bench R C  instead: time one torch SVD of a random float64 R x C matrix on the device per cuSOLVER driver
                   (gesvd, gesvdj), with peak memory and accuracy (the word-rate model's stimulus is up to 27449 x
                   14804). Prints `SVD_BENCH {json}` lines.

Usage: python -I ridge_equiv.py --upstream DIR --patched DIR [--device cpu|cuda]   (DIRs hold decoding/utils_ridge)
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ALPHAS = np.logspace(1, 3, 10)  # config.ALPHAS


def load(upstream, patched):
    sys.path.insert(0, str(patched / "decoding"))
    import utils_ridge.ridge as patched_ridge
    from utils_ridge import ridge_torch
    spec = importlib.util.spec_from_file_location("upstream_ridge", upstream / "decoding" / "utils_ridge" / "ridge.py")
    upstream_ridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream_ridge)  # its `from utils_ridge.utils import ...` is the unpatched utils.py
    return upstream_ridge, patched_ridge, ridge_torch


def problem(seed=0, T=600, N=150, M=40):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((T, N))
    stim = np.hstack([x, x[:, :2]])
    w = rng.standard_normal((N + 2, M))
    snr = np.logspace(-2, 0.5, M)
    resp = stim @ w * snr / np.sqrt(N) + rng.standard_normal((T, M))
    resp[:, 0] = 1.0
    clean = resp.copy()
    resp[5, 1] = np.nan
    return stim, resp, clean


def diff(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, (a.shape, b.shape)
    d = np.abs(a - b)
    scale = max(np.max(np.abs(b)), 1e-300)
    return {"max_abs": float(d.max()), "max_rel_to_max": float(d.max() / scale)}


def digest(*arrays):
    """The first 16 hex digits of the sha256 of the arrays' float64 bytes, in order."""
    h = hashlib.sha256()
    for x in arrays:
        h.update(np.ascontiguousarray(np.asarray(x, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def alpha_margin(allRcorrs):
    """Smallest gap between the best and second-best bootstrap-mean metric over responses with a nonzero best."""
    m = np.sort(allRcorrs.mean(2), axis=0)
    gap = m[-1] - m[-2]
    keep = m[-1] > 0
    return float(gap[keep].min()) if keep.any() else float("nan")


def run_equiv(a):
    up, pt, rt = load(a.upstream, a.patched)
    import torch
    on_cuda = a.device == "cuda"
    if on_cuda:
        assert os.environ.get("SEMDEC_DEVICE", "").startswith("cuda") and pt.on_gpu(), "SEMDEC_DEVICE=cuda not set"
        assert torch.cuda.is_available(), "no CUDA device visible"
    else:
        os.environ.pop("SEMDEC_DEVICE", None)
        assert not pt.on_gpu()
    stim, resp, clean = problem()
    T = stim.shape[0]
    chunklen, nboots = 10, 6
    nchunks = int(np.ceil(T / 5 / chunklen))
    out = {"device": a.device, "torch": torch.__version__, "numpy": np.__version__,
           "gpu": torch.cuda.get_device_name(0) if on_cuda else None,
           "svd_driver": os.environ.get("SEMDEC_SVD_DRIVER", "gesvd") if on_cuda else "lapack gesdd",
           "problem": {"T": T, "N": stim.shape[1], "rank": int(np.linalg.matrix_rank(stim)), "M": resp.shape[1],
                       "nboots": nboots, "chunklen": chunklen, "nchunks": nchunks, "alphas": "logspace(1,3,10)"},
           "rtol": a.rtol, "atol": a.atol, "checks": {}}
    ok = True

    def torch_call(name, *args, **kw):
        if on_cuda:  # through the dispatch of the patched ridge.py
            return getattr(pt, name)(*args, **kw)
        return getattr(rt, name)(*args, device="cpu", **kw)

    def record(name, entry, passed):
        nonlocal ok
        entry["pass"] = bool(passed)
        out["checks"][name] = entry
        ok = ok and bool(passed)

    budgets = {"one_block": "100000", "small_blocks": "0.04"}  # MiB; 0.04 MiB -> 2 responses per block here
    for tag, kw in {"r2": dict(use_corr=False), "corr_normalpha": dict(use_corr=True, normalpha=True)}.items():
        random.seed(1234)
        w0, a0, c0 = up.bootstrap_ridge(stim, resp, ALPHAS, nboots, chunklen, nchunks, **kw)
        s0 = random.getstate()
        for btag, mib in budgets.items():
            os.environ["SEMDEC_RIDGE_MEM_MIB"] = mib
            random.seed(1234)
            w1, a1, c1 = torch_call("bootstrap_ridge", stim, resp, ALPHAS, nboots, chunklen, nchunks, **kw)
            s1 = random.getstate()
            # The chosen alpha index per response must be identical. Without normalpha the chosen values are
            # elements of the same ALPHAS array, so they must be identical too; with normalpha they are ALPHAS times
            # each side's own largest singular value, so they agree to rounding only.
            same_index = np.array_equal(np.argmax(c0.mean(2), 0), np.argmax(c1.mean(2), 0))
            e = {"alpha_index_equal": bool(same_index), "alphas_equal": bool(np.array_equal(a0, a1)),
                 "alphas_max_rel_diff": float(np.max(np.abs(a1 - a0) / np.abs(a0))),
                 "random_state_equal": s0 == s1, "alpha_margin_min": alpha_margin(c0), "weights": diff(w1, w0),
                 "bootstrap_metric": diff(c1, c0), "torch_sha256": digest(w1, a1, c1),
                 "chosen_alpha_counts": {f"{x:.1f}": int((a0 == x).sum()) for x in np.unique(a0)}}
            alphas_ok = e["alphas_max_rel_diff"] <= 1e-12 if kw.get("normalpha") else e["alphas_equal"]
            record(f"bootstrap_ridge_{tag}_{btag}", e, same_index and alphas_ok and e["random_state_equal"]
                   and e["weights"]["max_rel_to_max"] <= a.rtol and e["bootstrap_metric"]["max_abs"] <= a.atol)
    os.environ["SEMDEC_RIDGE_MEM_MIB"] = "0.04"

    w0 = up.ridge(stim, resp, 50.0)
    w1 = torch_call("ridge", stim, resp, 50.0)
    e = {"weights": diff(w1, w0), "torch_sha256": digest(w1)}
    record("ridge_scalar_alpha", e, e["weights"]["max_rel_to_max"] <= a.rtol)
    va = ALPHAS[np.arange(resp.shape[1]) % len(ALPHAS)]
    w0 = up.ridge(stim, resp, va, normalpha=True)
    w1 = torch_call("ridge", stim, resp, va, normalpha=True)
    e = {"weights": diff(w1, w0), "torch_sha256": digest(w1)}
    record("ridge_per_response_alpha_normalpha", e, e["weights"]["max_rel_to_max"] <= a.rtol)

    tr, te = slice(0, 480), slice(480, T)
    for tag, kw in {"r2": dict(use_corr=False), "corr": dict(use_corr=True)}.items():
        c0 = np.array(up.ridge_corr(stim[tr], stim[te], resp[tr], resp[te], ALPHAS, **kw))
        c1 = np.array(torch_call("ridge_corr", stim[tr], stim[te], resp[tr], resp[te], ALPHAS, **kw))
        e = {"metric": diff(c1, c0), "torch_sha256": digest(c1)}
        record(f"ridge_corr_{tag}", e, e["metric"]["max_abs"] <= a.atol)

    wt = up.ridge(stim[tr], clean[tr], 50.0)
    r0 = (clean[te] - stim[te].dot(wt)).T.dot(clean[te] - stim[te].dot(wt))
    r1 = torch_call("resid_cov", clean[te], stim[te], wt)
    e = {"cov": diff(r1, r0), "torch_sha256": digest(r1)}
    record("resid_cov", e, e["cov"]["max_rel_to_max"] <= a.rtol)

    if not on_cuda:  # the numpy path of the patched ridge.py is upstream's, bit for bit
        random.seed(99)
        w0, a0, c0 = up.bootstrap_ridge(stim, resp, ALPHAS, 3, chunklen, nchunks, use_corr=False)
        random.seed(99)
        w1, a1, c1 = pt.bootstrap_ridge(stim, resp, ALPHAS, 3, chunklen, nchunks, use_corr=False)
        record("patched_numpy_path_identical", {}, np.array_equal(w0, w1) and np.array_equal(a0, a1)
               and np.array_equal(c0, c1))
    out["ok"] = ok
    print("RIDGE_EQUIV " + json.dumps(out, sort_keys=True), flush=True)
    return 0 if ok else 1


def run_svd_bench(a):
    import torch
    dev = torch.device(a.device)
    rows, cols = a.svd_bench
    g = torch.Generator(device=dev).manual_seed(0)
    for driver in ("gesvd", "gesvdj"):
        x = torch.randn(rows, cols, dtype=torch.float64, device=dev, generator=g)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            base = torch.cuda.memory_allocated(dev)
        t0 = time.time()
        U, S, Vh = torch.linalg.svd(x, full_matrices=False, driver=driver if dev.type == "cuda" else None)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        secs = time.time() - t0
        peak = (torch.cuda.max_memory_allocated(dev) / 2**20) if dev.type == "cuda" else float("nan")
        rec = float(torch.linalg.norm((U * S) @ Vh - x) / torch.linalg.norm(x))
        orth = float(torch.linalg.norm(U.T @ U - torch.eye(U.shape[1], dtype=U.dtype, device=dev)))
        print("SVD_BENCH " + json.dumps({"shape": [rows, cols], "driver": driver, "seconds": round(secs, 2),
                                         "peak_allocated_mib": round(peak), "input_mib": round(rows * cols * 8 / 2**20),
                                         "allocated_before_mib": round(base / 2**20) if dev.type == "cuda" else None,
                                         "rel_reconstruction_error": rec, "orthogonality_error_U": orth}), flush=True)
        del x, U, S, Vh
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--upstream", type=Path, help="tree with the pristine decoding/utils_ridge")
    ap.add_argument("--patched", type=Path, help="tree with decoding/utils_ridge after patch 0006")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--rtol", type=float, default=1e-9, help="weights: max |diff| / max |upstream|")
    ap.add_argument("--atol", type=float, default=1e-10, help="fit metrics: max |diff|")
    ap.add_argument("--svd-bench", type=int, nargs=2, metavar=("ROWS", "COLS"))
    a = ap.parse_args(argv)
    if a.svd_bench:
        return run_svd_bench(a)
    if not (a.upstream and a.patched):
        ap.error("--upstream and --patched are required")
    return run_equiv(a)


if __name__ == "__main__":
    sys.exit(main())
