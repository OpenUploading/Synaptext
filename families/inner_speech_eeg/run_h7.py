"""H7 on Nieto 2022: spectral and spatial origin of the decodable EEG information (pronounced vs inner).

Port of leakage_audit experiments/h7-spectral-origin/run.py (same bands, filters, electrode subsets and
summary keys). Per participant and condition: session held-out balanced accuracy of the H1 Riemannian
pipeline (C = 1, no permutations) on EEG band-passed to 1-12, 12-20, 20-40 Hz (resampled to 128 Hz) and
40-100 Hz (native 256 Hz), all 128 channels; for 1-12 and 20-40 Hz also the 32 electrodes nearest to
(central32) and farthest from (rim32) the vertex. Bands and subsets: families/inner_speech_eeg/spectral.py.

Usage: python -m families.inner_speech_eeg.run_h7 [--jobs 4]
"""
import argparse
import json
import os
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import runs_root
from synaptext.protocols import evaluate, folds_session_holdout
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.inner_speech_eeg.data import SESSIONS, SUBJECTS, load_subject
from families.inner_speech_eeg.spectral import BANDS, SUBSET_BANDS, band_kwargs, central_rim, check_channel_order

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h7"
CONDITIONS = ["pronounced", "inner"]


def one_subject(s):
    central, rim = central_rim(32)
    t = time.time()
    r, folds, meta = {}, {}, {}
    for cond in CONDITIONS:
        r[cond], folds[cond] = {}, {}
        for band in BANDS:
            X, y, ses = load_subject(s, cond, **band_kwargs(band))
            f = folds_session_holdout(ses)
            e = {"all": evaluate(X, y, f)}
            if band in SUBSET_BANDS:
                e["central32"] = evaluate(X[:, central], y, f)
                e["rim32"] = evaluate(X[:, rim], y, f)
            r[cond][band] = {k: v["mean"] for k, v in e.items()}
            folds[cond][band] = {k: v["fold_scores"] for k, v in e.items()}
            meta.setdefault(cond, {"n_trials": int(len(y)), "trials_per_session": np.bincount(ses)[1:].tolist()})
            meta[cond].setdefault("shape", {})[band] = list(X.shape)
    meta["secs"] = round(time.time() - t, 1)
    return s, r, folds, meta


def summary_of(res):
    """Audit h7_summary.json: per condition, band and channel set, mean over participants."""
    first = next(iter(res.values()))
    return {c: {b: {k: float(np.mean([r[c][b][k] for r in res.values()])) for k in first[c][b]} for b in BANDS}
            for c in CONDITIONS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4, help="joblib workers; x2 BLAS threads each under env.sh")
    ap.add_argument("--tag", default="h7")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    for s in subjects:
        for ses in SESSIONS:
            check_channel_order(s, ses)
    central, rim = central_rim(32)
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s) for s in subjects)
    res = {s: r for s, r, _, _ in outs}
    folds = {s: f for s, _, f, _ in outs}
    meta = {s: m for s, _, _, m in outs}
    for s, r, _, m in outs:
        print(f"  sub-{s:02d} [{m['secs']:.0f}s]: " + " | ".join(
            f"{c}: " + " ".join(f"{b}={v['all']:.3f}" + (f"(c{v['central32']:.2f}/r{v['rim32']:.2f})" if "rim32" in v else "")
                                for b, v in r[c].items()) for c in r), flush=True)
    (raw / "h7_results.json").write_text(json.dumps(res, indent=1))
    (raw / "h7_raw.json").write_text(json.dumps({"fold_scores": folds, "meta": meta}))

    summary = summary_of(res)
    rows = compare(FAMILY, METHOD, summary) if subjects == SUBJECTS else []
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "port_of": "Neural-to-Text-Research silent_speech/leakage_audit/experiments/h7-spectral-origin/run.py",
        "pipeline": "band-pass (FIR, MNE defaults) on full epochs, crop 1.0-3.5 s, resample to 128 Hz except 40-100 Hz "
                    "(256 Hz); OAS covariance -> tangent space -> LogisticRegression(C=1)",
        "bands": {b: band_kwargs(b) for b in BANDS},
        "channel_subsets": {"central32": central.tolist(), "rim32": rim.tolist(),
                            "definition": "32 biosemi128 electrodes nearest to / farthest from (0, 0, max z) of MNE's "
                                          "montage; indices in montage order = epochs channel order"},
        "metric": "balanced accuracy, 4 classes, chance 0.25",
        "split_units": {"all": "session (leave-one-out)"},
        "n_participants": len(subjects), "subjects": subjects, "n_perm": 0,
        "n_jobs": args.jobs, "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "summary": summary, "per_subject": res, "subject_meta": meta, "comparison": rows,
    })
    print(json.dumps(summary, indent=1)); print(json.dumps(rows, indent=1))
    print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
