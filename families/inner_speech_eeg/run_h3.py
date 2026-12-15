"""H3 condition transfer on Nieto 2022: condition ordering, cross-condition transfer, EXG-only check.

Port of leakage_audit experiments/h3-condition-transfer/run.py. Per participant:
  - session held-out accuracy for pronounced, inner and visualized EEG;
  - transfer: train on all pronounced trials, test on all inner trials (and the reverse);
  - pooled: train on all pronounced trials + inner trials of two sessions, test on the third inner session;
  - EXG-only (8 EOG/EMG channels) session held-out for pronounced and inner.

Raw output (with fold scores) goes to $SYNAPTEXT_RUNS/inner_speech_eeg/riemann_lr_h3/<run_id>/; the summary
record goes to results/inner_speech_eeg/riemann_lr_h3/<run_id>.json.

Usage: python -m families.inner_speech_eeg.run_h3 [--jobs 4] [--subjects 1,2]
"""
import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import runs_root
from synaptext.protocols import RiemannFeatures, bacc, evaluate, folds_session_holdout, make_clf
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.inner_speech_eeg.data import SUBJECTS, load_subject

FAMILY, METHOD = "inner_speech_eeg", "riemann_lr_h3"
CONDS = ["pronounced", "inner", "visualized"]
EXG_CONDS = ["pronounced", "inner"]


def transfer(Xa, ya, Xb, yb):
    """Train on all trials of condition A, test on all trials of condition B (same participant)."""
    f = RiemannFeatures().fit(Xa)
    return float(bacc(make_clf(), f.transform(Xa), ya, f.transform(Xb), yb))


def folds_pooled(si, n_extra):
    """Session held-out folds on [inner trials; n_extra pronounced trials] concatenated in that order.

    Fold k tests on the inner trials of session k and trains on the inner trials of the other sessions
    followed by every pronounced trial, in the row order the audit used (np.concatenate([Xi[si != k], Xp])).
    """
    n = len(si)
    extra = n + np.arange(n_extra)
    return [(np.concatenate([np.where(si != k)[0], extra]), np.where(si == k)[0]) for k in np.unique(si)]


def one_subject(s):
    D = {c: load_subject(s, c) for c in CONDS}
    t = time.time()
    r = {"session_holdout": {c: evaluate(D[c][0], D[c][1], folds_session_holdout(D[c][2])) for c in CONDS}}
    r["pron_to_inner"] = transfer(D["pronounced"][0], D["pronounced"][1], D["inner"][0], D["inner"][1])
    r["inner_to_pron"] = transfer(D["inner"][0], D["inner"][1], D["pronounced"][0], D["pronounced"][1])
    Xi, yi, si = D["inner"]; Xp, yp, _ = D["pronounced"]
    r["pooled_pron_inner_to_inner"] = evaluate(np.concatenate([Xi, Xp]), np.concatenate([yi, yp]), folds_pooled(si, len(yp)))
    r["exg_only"] = {}
    for c in EXG_CONDS:
        Xe, ye, se = load_subject(s, c, kind="exg")
        r["exg_only"][c] = evaluate(Xe, ye, folds_session_holdout(se))
    r["n_trials"] = {c: int(len(D[c][1])) for c in CONDS}
    return s, r, time.time() - t


def per_subject(res):
    """Per-subject values in the layout of the audit's h3_results.json."""
    return {s: {"session_holdout": {c: r["session_holdout"][c]["mean"] for c in CONDS},
                "pron_to_inner": r["pron_to_inner"], "inner_to_pron": r["inner_to_pron"],
                "pooled_pron_inner_to_inner": r["pooled_pron_inner_to_inner"]["mean"],
                "exg_only": {c: r["exg_only"][c]["mean"] for c in EXG_CONDS}, "n_trials": r["n_trials"]}
            for s, r in res.items()}


def summarise(res):
    """summary[test condition][metric]; the audit's h3_summary.json keys map one to one."""
    ps = per_subject(res).values()
    m = lambda f: float(np.mean([f(r) for r in ps]))
    out = {c: {"session_holdout": m(lambda r: r["session_holdout"][c])} for c in CONDS}
    out["inner"]["pron_to_inner"] = m(lambda r: r["pron_to_inner"])
    out["pronounced"]["inner_to_pron"] = m(lambda r: r["inner_to_pron"])
    out["inner"]["pooled_pron_inner_to_inner"] = m(lambda r: r["pooled_pron_inner_to_inner"])
    for c in EXG_CONDS:
        out[c]["exg_only_session_holdout"] = m(lambda r: r["exg_only"][c])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tag", default="h3")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    args = ap.parse_args()

    subjects = [int(x) for x in args.subjects.split(",")]
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    outs = Parallel(n_jobs=args.jobs)(delayed(one_subject)(s) for s in subjects)
    res = {s: r for s, r, _ in outs}
    for s, r, secs in outs:
        print(f"  sub-{s:02d}: " + " ".join(f"{c}={r['session_holdout'][c]['mean']:.3f}" for c in CONDS) +
              f" | pron->inner={r['pron_to_inner']:.3f} inner->pron={r['inner_to_pron']:.3f}"
              f" pooled->inner={r['pooled_pron_inner_to_inner']['mean']:.3f}"
              f" | exg pron={r['exg_only']['pronounced']['mean']:.3f} inner={r['exg_only']['inner']['mean']:.3f} [{secs:.0f}s]",
              flush=True)
    (raw / "h3_results.json").write_text(json.dumps(res, indent=1))

    summary = summarise(res)
    rows = compare(FAMILY, METHOD, summary) if subjects == SUBJECTS else []  # targets are 10-participant means
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "port_of": "Neural-to-Text-Research silent_speech/leakage_audit/experiments/h3-condition-transfer/run.py",
        "pipeline": "1-40 Hz, 1.0-3.5 s, 128 Hz; OAS covariance -> tangent space -> LogisticRegression(C=1); "
                    "EEG = 128 channels, EXG = 8 EOG/EMG channels (*_exg-epo.fif)",
        "metric": "balanced accuracy, 4 classes, chance 0.25; mean over participants",
        "split_units": {"session_holdout": "session (leave-one-out, within participant and condition)",
                        "pron_to_inner": "condition (train all pronounced sessions, test all inner sessions)",
                        "inner_to_pron": "condition (train all inner sessions, test all pronounced sessions)",
                        "pooled_pron_inner_to_inner": "session (test one inner session; train the other inner sessions "
                                                      "+ all pronounced trials, including the test session's)",
                        "exg_only_session_holdout": "session (leave-one-out), EXG channels only"},
        "n_participants": len(subjects), "subjects": subjects, "n_perm": 0,
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0), "n_jobs": args.jobs,
        "summary": summary, "per_subject": per_subject(res), "comparison": rows,
    })
    print(json.dumps(rows, indent=1)); print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
