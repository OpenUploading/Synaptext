"""H1.2 on Nieto 2022: do exactly class-balanced trial folds remove the below-chance permutation null?

Port of leakage_audit experiments/h1.2-balanced-folds/run.py (same seeds, folds, permutation count and
summary keys). Inner condition only. Per participant, three settings, each with its observed balanced
accuracy and a null from `--perm` within-session label permutations:
  balanced_C1, balanced_C001  folds_balanced (each class trimmed to a multiple of 5, then dealt equally into
                              5 folds; sessions pooled; seed = participant number), C = 1 / 0.01
  imbalanced_C001             folds_imbalanced: the balanced folds with 4 training trials of one class (rotating)
                              moved into each test fold, C = 0.01
The folds are balanced for the observed labels and stay fixed while the labels are permuted within session. In a null
draw they are not balanced for the permuted labels, so the null does not show whether class balance removes the
below-chance null.

The audit's h12_summary.json has no condition level; the summary here nests it under "inner" so that
targets.csv rows carry a condition like the other runs.

Usage: python -m families.inner_speech_eeg.run_h12 [--perm 200] [--jobs 4]
"""
import argparse
import json
import os
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import runs_root
from synaptext.protocols import evaluate, folds_balanced, folds_imbalanced
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.inner_speech_eeg.data import SUBJECTS, load_subject

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h12"
AUDIT_PERM = 200
COND = "inner"


def summarise(e):
    """Per-participant summary of one evaluate() result, as in the audit (no null_sd in H1.2)."""
    null = np.array(e["null"])
    return {"obs": e["mean"], "null_mean": float(null.mean()), "p": e["p"], "obs_minus_null": float(e["mean"] - null.mean())}


def one_subject(s, n_perm):
    X, y, ses = load_subject(s, COND)
    t = time.time()
    e = {}
    e["balanced_C1"] = evaluate(X, y, folds_balanced(y, seed=s), groups=ses, n_perm=n_perm, seed=s, C=1.0)
    e["balanced_C001"] = evaluate(X, y, folds_balanced(y, seed=s), groups=ses, n_perm=n_perm, seed=s, C=0.01)
    e["imbalanced_C001"] = evaluate(X, y, folds_imbalanced(y, seed=s), groups=ses, n_perm=n_perm, seed=s, C=0.01)
    kept = sum(len(te) for _, te in folds_balanced(y, seed=s))
    meta = {"n_trials": int(len(y)), "n_kept_balanced": int(kept), "trials_per_session": np.bincount(ses)[1:].tolist(),
            "class_counts": np.bincount(y).tolist(), "secs": round(time.time() - t, 1)}
    return s, {k: summarise(v) for k, v in e.items()}, e, meta


def summary_of(res):
    """Audit h12_summary.json (nested under the condition): means over participants and n_sig (p < 0.05)."""
    return {k: {q: float(np.mean([r[k][q] for r in res.values()])) for q in ["obs", "null_mean", "obs_minus_null"]}
            | {"n_sig": int(sum(r[k]["p"] < 0.05 for r in res.values()))} for k in next(iter(res.values()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=AUDIT_PERM)
    ap.add_argument("--jobs", type=int, default=4, help="joblib workers; x2 BLAS threads each under env.sh")
    ap.add_argument("--tag", default="h12")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s, args.perm) for s in subjects)
    res = {s: r for s, r, _, _ in outs}
    full = {s: e for s, _, e, _ in outs}
    meta = {s: m for s, _, _, m in outs}
    for s, r, _, m in outs:
        print(f"  sub-{s:02d} [{m['secs']:.0f}s, kept {m['n_kept_balanced']}/{m['n_trials']}]: "
              + " | ".join(f"{k}: obs={v['obs']:.3f} null={v['null_mean']:.3f} p={v['p']:.2f}" for k, v in r.items()), flush=True)
    (raw / "h12_results.json").write_text(json.dumps(res, indent=1))
    (raw / "h12_raw.json").write_text(json.dumps({"evaluate": full, "meta": meta}))

    summary = {COND: summary_of(res)}
    rows = compare(FAMILY, METHOD, summary) if subjects == SUBJECTS and args.perm == AUDIT_PERM else []
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "port_of": "the survey's leakage-audit code (not public), experiments/h1.2-balanced-folds/run.py",
        "pipeline": "1-40 Hz, 1.0-3.5 s, 128 Hz; OAS covariance -> tangent space -> LogisticRegression(C)",
        "metric": "balanced accuracy, 4 classes, chance 0.25",
        "split_units": {"balanced_*": "trial (5 folds with equal per-class counts, classes trimmed to a multiple of 5, "
                                      "sessions pooled, seed = participant number)",
                        "imbalanced_C001": "trial (balanced folds + 4 training trials of one class moved into each test fold)"},
        "condition": COND, "n_participants": len(subjects), "subjects": subjects, "n_perm": args.perm,
        "permutation": "labels permuted within session; seed = participant number; p = (1 + #null >= obs) / (1 + n_perm)",
        "n_sig": "participants with p < 0.05 against their own null",
        "n_jobs": args.jobs, "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "summary": summary, "per_subject": {COND: res}, "subject_meta": meta, "comparison": rows,
    })
    print(json.dumps(summary, indent=1)); print(json.dumps(rows, indent=1))
    print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
