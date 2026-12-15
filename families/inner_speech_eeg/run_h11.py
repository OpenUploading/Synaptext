"""H1.1 on Nieto 2022: is the random trial-CV permutation null centred below nominal chance?

Port of leakage_audit experiments/h1.1-null-below-chance/run.py (same seeds, folds, permutation count and
summary keys). Per participant and condition, five settings, each with its observed balanced accuracy and a
null from `--perm` within-session label permutations (feature stage fitted once per fold):
  trial_cv_C1, trial_cv_C001  5-fold stratified trial CV, sessions pooled, folds seeded by participant, C = 1 / 0.01
  session_C1, session_C001    leave-one-session-out, C = 1 / 0.01
  trial_cv_pca32              trial CV with label-free spatial PCA to 32 components before covariance, C = 1

Raw output (audit-format h11_results.json, plus fold scores and null draws) goes to
$SYNAPTEXT_RUNS/inner_speech_eeg/riemann_lr_h11/<run_id>/; the summary record (with the comparison to
pipeline/published/targets.csv) goes to results/inner_speech_eeg/riemann_lr_h11/<run_id>.json.

--save-predictions (off by default) also writes each setting's per-trial predictions of the observed labels to
<raw dir>/predictions/<condition>_<setting>.csv (id, participant, session, fold, y_true, y_pred; fold = the index of
the fold, within the participant, that tested the trial), for `synaptext audit` (docs/audit.md). Every other output, the
record included, is the same with or without it.

Usage: python -m families.inner_speech_eeg.run_h11 [--perm 200] [--conditions inner] [--jobs 4] [--save-predictions]
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import runs_root
from synaptext.protocols import PCARiemann, evaluate, folds_session_holdout, folds_trial_cv
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.inner_speech_eeg.data import SUBJECTS, load_subject

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h11"
AUDIT_PERM = 200  # the audit's permutation count; targets assume it


def summarise(e):
    """Per-participant summary of one evaluate() result, as in the audit."""
    null = np.array(e["null"])
    return {"obs": e["mean"], "null_mean": float(null.mean()), "null_sd": float(null.std()), "p": e["p"],
            "obs_minus_null": float(e["mean"] - null.mean())}


def one_subject(s, cond, n_perm, save=False):
    X, y, ses = load_subject(s, cond)
    t = time.time()
    e = {}
    kw = {"return_predictions": True} if save else {}
    e["trial_cv_C1"] = evaluate(X, y, folds_trial_cv(y, seed=s), groups=ses, n_perm=n_perm, seed=s, C=1.0, **kw)
    e["session_C1"] = evaluate(X, y, folds_session_holdout(ses), groups=ses, n_perm=n_perm, seed=s, C=1.0, **kw)
    e["trial_cv_C001"] = evaluate(X, y, folds_trial_cv(y, seed=s), groups=ses, n_perm=n_perm, seed=s, C=0.01, **kw)
    e["session_C001"] = evaluate(X, y, folds_session_holdout(ses), groups=ses, n_perm=n_perm, seed=s, C=0.01, **kw)
    e["trial_cv_pca32"] = evaluate(X, y, folds_trial_cv(y, seed=s), groups=ses, n_perm=n_perm, seed=s, C=1.0,
                                   feats=lambda: PCARiemann(32), **kw)
    meta = {"n_trials": int(len(y)), "trials_per_session": np.bincount(ses)[1:].tolist(),
            "class_counts": np.bincount(y).tolist(), "secs": round(time.time() - t, 1)}
    preds = {k: prediction_rows(s, y, ses, v.pop("predictions"), v.pop("fold_of")) for k, v in e.items()} if save else None
    return s, {k: summarise(v) for k, v in e.items()}, e, meta, preds


def prediction_rows(s, y, ses, pred, fold_of):
    """One row per trial (in load_subject's order). Session ids carry the participant, so that a permutation
    within session never mixes participants."""
    return [{"id": f"sub-{s:02d}_{i:03d}", "participant": f"sub-{s:02d}", "session": f"sub-{s:02d}_ses-{int(ses[i]):02d}",
             "fold": fold_of[i], "y_true": int(y[i]), "y_pred": pred[i]} for i in range(len(y))]


def write_predictions(raw, cond, outs):
    """<raw>/predictions/<cond>_<setting>.csv for every setting, participants in run order."""
    d = raw / "predictions"
    d.mkdir(exist_ok=True)
    paths = []
    for k in outs[0][4]:
        path = d / f"{cond}_{k}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "participant", "session", "fold", "y_true", "y_pred"])
            w.writeheader()
            for o in outs:
                w.writerows(o[4][k])
        paths.append(path)
    return paths


def summary_of(res):
    """Audit h11_summary.json: per condition and setting, mean over participants of obs / null_mean /
    obs_minus_null, and n_sig = number of participants with p < 0.05 against their own null."""
    return {c: {k: {q: float(np.mean([r[k][q] for r in res[c].values()])) for q in ["obs", "null_mean", "obs_minus_null"]}
                | {"n_sig": int(sum(r[k]["p"] < 0.05 for r in res[c].values()))}
                for k in next(iter(res[c].values()))} for c in res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=AUDIT_PERM)
    ap.add_argument("--conditions", default="inner")
    ap.add_argument("--jobs", type=int, default=4, help="joblib workers; x2 BLAS threads each under env.sh")
    ap.add_argument("--tag", default="h11")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    ap.add_argument("--save-predictions", action="store_true",
                    help="also write per-trial predictions to <raw dir>/predictions/ (for synaptext audit)")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); res, full, meta = {}, {}, {}
    for cond in args.conditions.split(","):
        print(f"== condition {cond}", flush=True)
        outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s, cond, args.perm, args.save_predictions)
                                          for s in subjects)
        res[cond] = {s: r for s, r, _, _, _ in outs}
        full[cond] = {s: e for s, _, e, _, _ in outs}
        meta[cond] = {s: m for s, _, _, m, _ in outs}
        for s, r, _, m, _ in outs:
            print(f"  sub-{s:02d} {cond} [{m['secs']:.0f}s]: "
                  + " | ".join(f"{k}: obs={v['obs']:.3f} null={v['null_mean']:.3f} p={v['p']:.2f}" for k, v in r.items()),
                  flush=True)
        (raw / "h11_results.json").write_text(json.dumps(res, indent=1))
        (raw / "h11_raw.json").write_text(json.dumps({"evaluate": full, "meta": meta}))
        if args.save_predictions:
            for path in write_predictions(raw, cond, outs):
                print(f"  predictions: {path}", flush=True)

    summary = summary_of(res)
    rows = compare(FAMILY, METHOD, summary) if subjects == SUBJECTS and args.perm == AUDIT_PERM else []
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "port_of": "Neural-to-Text-Research silent_speech/leakage_audit/experiments/h1.1-null-below-chance/run.py",
        "pipeline": "1-40 Hz, 1.0-3.5 s, 128 Hz; OAS covariance -> tangent space -> LogisticRegression(C); "
                    "trial_cv_pca32: spatial PCA(32) fitted on the training fold before covariance",
        "metric": "balanced accuracy, 4 classes, chance 0.25",
        "split_units": {"trial_cv_*": "trial (5-fold stratified, sessions pooled, folds seeded by participant number)",
                        "session_*": "session (leave-one-out)"},
        "n_participants": len(subjects), "subjects": subjects, "n_perm": args.perm,
        "permutation": "labels permuted within session; seed = participant number; p = (1 + #null >= obs) / (1 + n_perm)",
        "n_sig": "participants with p < 0.05 against their own null",
        "n_jobs": args.jobs, "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "summary": summary, "per_subject": res, "subject_meta": meta, "comparison": rows,
    })
    print(json.dumps(summary, indent=1)); print(json.dumps(rows, indent=1))
    print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
