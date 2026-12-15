"""H2 window leakage on Nieto 2022: leaky vs trial-grouped sub-window cross-validation.

Port of leakage_audit experiments/h2-window-leakage/run.py. Each trial (1.0-3.5 s, 128 Hz) is cut into
1.0 s sub-windows with step 0.25, 0.5 or 1.0 s (7, 4 and 2 windows per trial); the same windows are
cross-validated twice, 5-fold: leaky (StratifiedKFold over windows, so windows of one trial can sit in
train and test) and grouped by trial (StratifiedGroupKFold). Fold seed = subject number, as in the audit.

Raw output (with fold scores) goes to $SYNAPTEXT_RUNS/inner_speech_eeg/riemann_lr_h2/<run_id>/; the summary
record goes to results/inner_speech_eeg/riemann_lr_h2/<run_id>.json.

Usage: python -m families.inner_speech_eeg.run_h2 [--conditions inner,pronounced] [--steps 0.25,0.5,1.0] [--jobs 4]
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import runs_root
from synaptext.protocols import evaluate, folds_window_grouped, folds_window_leaky
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.inner_speech_eeg.data import SUBJECTS, load_subject, windows

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h2"
WIN = 1.0


def one_subject(s, cond, steps):
    X, y, ses = load_subject(s, cond)
    t = time.time()
    r = {}
    for step in steps:
        Xw, yw, tid, gw = windows(X, y, ses, win=WIN, step=step, sfreq=128)
        r[str(step)] = {"n_windows": int(len(yw)), "n_trials": int(len(y)),
                        "leaky": evaluate(Xw, yw, folds_window_leaky(yw, seed=s)),
                        "grouped": evaluate(Xw, yw, folds_window_grouped(yw, tid, seed=s))}
    return s, r, time.time() - t


def summarise(res, steps):
    out = {}
    for c, rc in res.items():
        d = {}
        for st in map(str, steps):
            d[f"leaky_step{st}"] = float(np.mean([r[st]["leaky"]["mean"] for r in rc.values()]))
            d[f"grouped_step{st}"] = float(np.mean([r[st]["grouped"]["mean"] for r in rc.values()]))
            d[f"inflation_step{st}"] = d[f"leaky_step{st}"] - d[f"grouped_step{st}"]
            d[f"windows_per_trial_step{st}"] = sorted({r[st]["n_windows"] // r[st]["n_trials"] for r in rc.values()})
        out[c] = d
    return out


def per_subject(res):
    """Per-subject means in the layout of the audit's h2_results.json."""
    return {c: {s: {st: {"n_windows": v["n_windows"], "leaky": v["leaky"]["mean"], "grouped": v["grouped"]["mean"]}
                    for st, v in r.items()} for s, r in rc.items()} for c, rc in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="inner,pronounced")
    ap.add_argument("--steps", default="0.25,0.5,1.0")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tag", default="h2")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    steps = [float(x) for x in args.steps.split(",")]
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time(); res = {}
    for cond in args.conditions.split(","):
        print(f"== condition {cond}", flush=True)
        outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s, cond, steps) for s in subjects)
        res[cond] = {s: r for s, r, _ in outs}
        for s, r, secs in outs:
            print(f"  sub-{s:02d} {cond}: " + "  ".join(f"step{k}: leaky={v['leaky']['mean']:.3f} grouped={v['grouped']['mean']:.3f}"
                                                   for k, v in r.items()) + f" [{secs:.0f}s]", flush=True)
        (raw / "h2_results.json").write_text(json.dumps(res, indent=1))

    summary = summarise(res, steps)
    rows = compare(FAMILY, METHOD, summary) if subjects == SUBJECTS else []  # targets are 10-participant means
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "port_of": "Neural-to-Text-Research silent_speech/leakage_audit/experiments/h2-window-leakage/run.py",
        "pipeline": "1-40 Hz, 1.0-3.5 s, 128 Hz; 1.0 s sub-windows; OAS covariance -> tangent space -> LogisticRegression(C=1)",
        "metric": "window-level balanced accuracy, 4 classes, chance 0.25; mean of 5 folds, then mean over participants",
        "window_secs": WIN, "steps_secs": steps,
        "split_units": {"leaky": "window (5-fold StratifiedKFold over windows; windows of one trial in train and test)",
                        "grouped": "trial (5-fold StratifiedGroupKFold, groups = trial)"},
        "fold_seed": "subject number", "sessions": "all three pooled within participant",
        "n_participants": len(subjects), "subjects": subjects,
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0), "n_jobs": args.jobs,
        "summary": summary, "per_subject": per_subject(res), "comparison": rows,
    })
    print(json.dumps(rows, indent=1)); print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
