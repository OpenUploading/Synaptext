"""H6 peripheral (EOG/EMG) channels on Nieto 2022: EXG-only, EEG, EEG with EXG regressed out, fusion.

Port of leakage_audit experiments/h6-peripheral-leakage/run.py. Per participant and condition, session
held-out: EXG-only (8 channels) with a within-session label permutation test (seed = subject number), EEG
(128 channels), EEG after per-trial OLS removal of the EXG channels (synaptext.peripheral.regress_out), and
EEG + EXG concatenated before covariance estimation (136 channels).

Raw output (with fold scores and null distributions) goes to $SYNAPTEXT_RUNS/inner_speech_eeg/riemann_lr_h6/<run_id>/;
the summary record goes to results/inner_speech_eeg/riemann_lr_h6/<run_id>.json.

Usage: python -m families.inner_speech_eeg.run_h6 [--perm 1000] [--jobs 4] [--subjects 1,2]
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import runs_root
from synaptext.peripheral import regress_out
from synaptext.protocols import evaluate, folds_session_holdout
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.inner_speech_eeg.data import SUBJECTS, load_subject

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h6"
CONDS = ["pronounced", "inner", "visualized"]


def one_subject(s, n_perm):
    t = time.time()
    r = {}
    for c in CONDS:
        X, y, ses = load_subject(s, c); E, yE, sE = load_subject(s, c, kind="exg")
        assert np.array_equal(y, yE) and np.array_equal(ses, sE)
        folds = folds_session_holdout(ses)
        rc = {"exg_only": evaluate(E, y, folds, groups=ses, n_perm=n_perm, seed=s)}
        rc["eeg"] = evaluate(X, y, folds)
        rc["eeg_regressed"] = evaluate(regress_out(X, E), y, folds)
        rc["fusion"] = evaluate(np.concatenate([X, E], axis=1), y, folds)
        rc["n_trials"] = int(len(y))
        r[c] = rc
    return s, r, time.time() - t


def summarise(res):
    """Same keys as the audit's h6_summary.json, plus the mean of the EXG-only null."""
    out = {}
    for c in CONDS:
        rs = {s: r[c] for s, r in res.items()}
        out[c] = {"exg_only": float(np.mean([r["exg_only"]["mean"] for r in rs.values()])),
                  "exg_frac_sig": float(np.mean([r["exg_only"]["p"] < 0.05 for r in rs.values()])),
                  "exg_sig_subjects": [s for s, r in rs.items() if r["exg_only"]["p"] < 0.05],
                  "eeg": float(np.mean([r["eeg"]["mean"] for r in rs.values()])),
                  "eeg_regressed": float(np.mean([r["eeg_regressed"]["mean"] for r in rs.values()])),
                  "fusion": float(np.mean([r["fusion"]["mean"] for r in rs.values()])),
                  "exg_null_mean": float(np.mean([np.mean(r["exg_only"]["null"]) for r in rs.values()]))}
    return out


def per_subject(res):
    """Per-subject values in the layout of the audit's h6_results.json, without the null distributions."""
    return {s: {c: {"exg_only": {k: v for k, v in rc["exg_only"].items() if k != "null"},
                    "eeg": rc["eeg"]["mean"], "eeg_regressed": rc["eeg_regressed"]["mean"], "fusion": rc["fusion"]["mean"],
                    "n_trials": rc["n_trials"]} for c, rc in r.items()} for s, r in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tag", default="h6")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s, args.perm) for s in subjects)
    res = {s: r for s, r, _ in outs}
    for s, r, secs in outs:
        print(f"  sub-{s:02d}: " + " | ".join(
            f"{c}: exg={r[c]['exg_only']['mean']:.3f} (p={r[c]['exg_only']['p']:.3f}) eeg={r[c]['eeg']['mean']:.3f} "
            f"regr={r[c]['eeg_regressed']['mean']:.3f} fus={r[c]['fusion']['mean']:.3f}" for c in CONDS) + f" [{secs:.0f}s]", flush=True)
    (raw / "h6_results.json").write_text(json.dumps(res, indent=1))

    summary = summarise(res)
    rows = compare(FAMILY, METHOD, summary) if subjects == SUBJECTS else []  # targets are 10-participant means
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "port_of": "Neural-to-Text-Research silent_speech/leakage_audit/experiments/h6-peripheral-leakage/run.py",
        "pipeline": "1-40 Hz, 1.0-3.5 s, 128 Hz; OAS covariance -> tangent space -> LogisticRegression(C=1)",
        "inputs": {"exg_only": "8 EXG (EOG/EMG) channels", "eeg": "128 EEG channels",
                   "eeg_regressed": "128 EEG channels after per-trial OLS removal of the 8 EXG channels",
                   "fusion": "128 EEG + 8 EXG channels concatenated before covariance estimation"},
        "metric": "balanced accuracy, 4 classes, chance 0.25; mean over participants",
        "split_units": {"all": "session (leave-one-out, within participant and condition)"},
        "n_participants": len(subjects), "subjects": subjects, "n_perm": args.perm,
        "permutation": "EXG-only only: labels permuted within session, seed = subject number; significant = p < 0.05",
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0), "n_jobs": args.jobs,
        "summary": summary, "per_subject": per_subject(res), "comparison": rows,
    })
    print(json.dumps(rows, indent=1)); print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
