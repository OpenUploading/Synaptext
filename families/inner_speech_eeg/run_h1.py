"""H1 split unit on Nieto 2022: trial-CV vs session held-out (with permutation test) vs LOSO.

Port of leakage_audit experiments/h1-split-unit/run.py. Raw per-subject output goes to
$SYNAPTEXT_RUNS/inner_speech_eeg/riemann_lr_h1/<run_id>/; the summary record (with the comparison to
pipeline/published/targets.csv) goes to results/inner_speech_eeg/riemann_lr_h1/<run_id>.json.

Usage: python -m families.inner_speech_eeg.run_h1 [--perm 1000] [--conditions inner,pronounced] [--jobs 10]
"""
import argparse
import csv
import json
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import REPO, runs_root
from synaptext.protocols import evaluate, folds_session_holdout, folds_trial_cv, loso
from synaptext.records import new_run_id, write_record
from families.inner_speech_eeg.data import SUBJECTS, load_subject

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h1"


def one_subject(s, cond, n_perm):
    X, y, ses = load_subject(s, cond)
    t = time.time()
    r = {"n_trials": int(len(y)), "trials_per_session": np.bincount(ses)[1:].tolist()}
    r["trial_cv"] = evaluate(X, y, folds_trial_cv(y), n_perm=0)
    r["session_holdout"] = evaluate(X, y, folds_session_holdout(ses), groups=ses, n_perm=n_perm, seed=s)
    r["secs"] = time.time() - t
    return s, r, X, y


def summarise(res):
    out = {}
    for c, r in res.items():
        ps = r["per_subject"]
        out[c] = {
            "trial_cv": float(np.mean([v["trial_cv"]["mean"] for v in ps.values()])),
            "session_holdout": float(np.mean([v["session_holdout"]["mean"] for v in ps.values()])),
            "loso": float(np.mean(list(r["loso"].values()))),
            "frac_sig_session_holdout": float(np.mean([v["session_holdout"]["p"] < 0.05 for v in ps.values()])),
            "per_subject_session_holdout": {s: round(v["session_holdout"]["mean"], 3) for s, v in ps.items()},
            "per_subject_p": {s: round(v["session_holdout"]["p"], 3) for s, v in ps.items()},
            "session_null_mean": float(np.mean([np.mean(v["session_holdout"]["null"]) for v in ps.values()])),
        }
    return out


def compare(summary):
    """Rows of pipeline/published/targets.csv for this method, with the measured value and the gap in points."""
    rows = []
    with open(REPO / "pipeline" / "published" / "targets.csv") as f:
        for t in csv.DictReader(f):
            if t["family"] != FAMILY or t["method"] != METHOD:
                continue
            cond, key = t["condition"], t["metric_key"]
            if cond in summary:
                m = summary[cond][key]
                rows.append({"target_id": t["target_id"], "condition": cond, "metric": key, "split_unit": t["split_unit"],
                             "published": float(t["value"]), "measured": round(m, 4),
                             "gap_points": round(100 * (m - float(t["value"])), 2), "source": t["source"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--conditions", default="inner,pronounced")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--tag", default="h1")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); res = {}
    for cond in args.conditions.split(","):
        print(f"== condition {cond}", flush=True)
        outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s, cond, args.perm) for s in subjects)
        r = {"per_subject": {}}; Xs, ys = {}, {}
        for s, rs, X, y in outs:
            r["per_subject"][s] = rs; Xs[s], ys[s] = X, y
            print(f"  sub-{s:02d} {cond}: n={rs['n_trials']} trial_cv={rs['trial_cv']['mean']:.3f} "
                  f"session_holdout={rs['session_holdout']['mean']:.3f} p={rs['session_holdout'].get('p', float('nan')):.3f} "
                  f"[{rs['secs']:.0f}s]", flush=True)
        r["loso"] = loso(Xs, ys)
        res[cond] = r
        (raw / "h1_results.json").write_text(json.dumps(res, indent=1))

    summary = summarise(res)
    rows = compare(summary) if subjects == SUBJECTS else []  # targets are 10-participant means
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "pipeline": "1-40 Hz, 1.0-3.5 s, 128 Hz; OAS covariance -> tangent space -> LogisticRegression(C=1)",
        "metric": "balanced accuracy, 4 classes, chance 0.25",
        "split_units": {"trial_cv": "trial (5-fold, sessions pooled)", "session_holdout": "session (leave-one-out)",
                        "loso": "participant (leave-one-out)"},
        "n_participants": len(subjects), "subjects": subjects, "n_perm": args.perm, "permutation": "labels permuted within session",
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "summary": summary, "comparison": rows,
    })
    print(json.dumps(rows, indent=1)); print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
