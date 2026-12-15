"""H4 model vs split unit on Nieto 2022: EEGNet under trial-CV and session held-out, against the H1 Riemannian numbers.

Port of leakage_audit experiments/h4-model-vs-split/run.py. Seed k = 0 uses the audit's seed (= participant id)
and is the number compared with pipeline/published/targets.csv; --extra-seeds K adds seeds s + 1000*k (k = 1..K) to
measure how far the 10-participant mean moves with the training seed alone.

Raw output goes to $SYNAPTEXT_RUNS/inner_speech_eeg/eegnet_h4/<run_id>/; the summary record goes to
results/inner_speech_eeg/eegnet_h4/<run_id>.json.

Usage:
  CPU: nice -n 10 python -m families.inner_speech_eeg.run_h4 --jobs 5 --extra-seeds 4
       (each job runs torch with OMP_NUM_THREADS = 2 threads from env.sh, so 5 jobs use about 10 cores)
  GPU: SYNAPTEXT_GPU_APPROVED=<owner-approved cards> python -m families.inner_speech_eeg.run_h4 --device cuda --gpu N --jobs 5
       (refused unless card N is approved and idle; see synaptext/gpu.py; never waits for a card. A refused card falls
       back to CPU. Sharing a busy card needs SYNAPTEXT_GPU_SHARED=N (card sharing); then at most
       5 jobs, each capped at SYNAPTEXT_GPU_MEM_GIB of GPU memory.)
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from synaptext.paths import REPO, results_root, runs_root
from synaptext.protocols import folds_session_holdout, folds_trial_cv
from synaptext.records import new_run_id, write_record
from families.inner_speech_eeg.data import SUBJECTS, load_subject

FAMILY, METHOD = "inner_speech_eeg", "eegnet_h4"
H1_METHOD = "riemann_lr_h1"
PROTOCOLS = ("trial_cv", "session_holdout")


def one_task(s, cond, k, device, epochs):
    from families.inner_speech_eeg.eegnet import eegnet_bacc, gpu_peak_mib, setup_torch
    setup_torch(device)
    X, y, ses = load_subject(s, cond)
    seed = s + 1000 * k
    t = time.time()
    r = {"n_trials": int(len(y)), "seed": seed}
    for name, folds in (("trial_cv", folds_trial_cv(y)), ("session_holdout", folds_session_holdout(ses))):
        out = [eegnet_bacc(X[tr], y[tr], X[te], y[te], seed=seed, epochs=epochs, device=device) for tr, te in folds]
        r[name] = {"fold_scores": [o[0] for o in out], "mean": float(np.mean([o[0] for o in out])),
                   "fold_info": [o[1] for o in out]}
    r["secs"] = time.time() - t
    if device == "cuda":
        r["gpu_peak_reserved_mib"] = gpu_peak_mib()
    return cond, s, k, r


def latest_h1_record():
    d = results_root() / FAMILY / H1_METHOD
    files = sorted(p for p in d.glob("*.json") if not p.name.endswith("-smoke.json"))
    return files[-1] if files else None


def summarise(res, h1):
    out = {}
    for cond, by_s in res.items():
        ks = sorted({k for runs in by_s.values() for k in runs})
        subs = sorted(by_s)
        c = {}
        for p in PROTOCOLS:
            c[p] = float(np.mean([by_s[s][0][p]["mean"] for s in subs]))
            seed_means = [float(np.mean([by_s[s][k][p]["mean"] for s in subs])) for k in ks]
            c[f"{p}_seed_means"] = seed_means
            c[f"{p}_seed_sd"] = float(np.std(seed_means, ddof=1)) if len(ks) > 1 else None
            c[f"{p}_all_seeds_mean"] = float(np.mean(seed_means))
        c["per_subject"] = {s: {p: round(by_s[s][0][p]["mean"], 4) for p in PROTOCOLS} for s in subs}
        c["per_subject_range"] = {p: [min(by_s[s][0][p]["mean"] for s in subs), max(by_s[s][0][p]["mean"] for s in subs)]
                                  for p in PROTOCOLS}
        c["epochs_run_median"] = float(np.median([i["epochs_run"] for s in subs for k in ks for p in PROTOCOLS
                                                  for i in by_s[s][k][p]["fold_info"]]))
        if h1 and cond in h1:
            ref = h1[cond]
            c["riemann_reference"] = {p: ref[p] for p in PROTOCOLS}
            for p in PROTOCOLS:
                c[f"gap_{p}"] = c[p] - ref[p]
                c[f"gap_{p}_all_seeds"] = c[f"{p}_all_seeds_mean"] - ref[p]
            # paired per participant, session held-out (the H1 record keeps per-subject values for this split)
            ps = ref.get("per_subject_session_holdout", {})
            diffs = [by_s[s][0]["session_holdout"]["mean"] - ps[str(s)] for s in subs if str(s) in ps]
            if diffs:
                c["session_holdout_paired"] = {"n": len(diffs), "mean_diff": float(np.mean(diffs)),
                                               "eegnet_better": int(sum(d > 0 for d in diffs))}
        out[cond] = c
    return out


def compare(summary):
    """Rows of pipeline/published/targets.csv for this method, with the measured value, the gap in points, and the seed SD."""
    rows = []
    with open(REPO / "pipeline" / "published" / "targets.csv") as f:
        for t in csv.DictReader(f):
            if t["family"] != FAMILY or t["method"] != METHOD:
                continue
            cond, key = t["condition"], t["metric_key"]
            if cond in summary and key in summary[cond]:
                m = summary[cond][key]
                base = key[4:] if key.startswith("gap_") else key
                sd = summary[cond].get(f"{base}_seed_sd")
                rows.append({"target_id": t["target_id"], "condition": cond, "metric": key, "split_unit": t["split_unit"],
                             "published": float(t["value"]), "measured": round(m, 4),
                             "gap_points": round(100 * (m - float(t["value"])), 2),
                             "seed_sd_points": None if sd is None else round(100 * sd, 2), "source": t["source"]})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="inner,pronounced")
    ap.add_argument("--subjects", default=",".join(map(str, SUBJECTS)), help="comma-separated; smoke tests only")
    ap.add_argument("--extra-seeds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150, help="lower only for smoke tests")
    ap.add_argument("--jobs", type=int, default=5, help="processes; each uses OMP_NUM_THREADS (2) torch threads")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu", type=int, default=None, help="card index; required with --device cuda")
    ap.add_argument("--h1-record", default=None, help="Riemannian reference; default: latest H1 record in results/")
    ap.add_argument("--tag", default="h4")
    ap.add_argument("--log", default=None, help="launch log path, quoted in the GPU reservation note")
    args = ap.parse_args()
    from synaptext import gpu as guard
    try:
        grant = guard.bench_grant()
        if grant is not None:  # launched by `synaptext run`: bench has gated, noted and registered the card (or no card)
            args.device = guard.bench_device(args.device, args.gpu, grant)
    except guard.GpuRefused as e:  # a wrong --device/--gpu under bench is a usage error, not a reason to fall back
        raise SystemExit(f"refused: {e}")

    subjects = [int(x) for x in args.subjects.split(",")]
    conds = args.conditions.split(",")
    h1_path = Path(args.h1_record).resolve() if args.h1_record else latest_h1_record()
    h1 = json.loads(h1_path.read_text())["summary"] if h1_path else None
    run_id = new_run_id(args.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)

    gpu = None
    if grant:
        gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"]}
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # workers inherit this: a CPU run never initialises CUDA on shared cards
    took_gpu = False
    if args.device == "cuda" and grant is None:
        from families.inner_speech_eeg.eegnet import GPU_MEM_GIB
        if args.gpu is None:
            raise SystemExit("--device cuda needs --gpu <index>")
        try:
            got = guard.acquire(args.gpu)  # refuses unless approved and idle (or shared under the override)
        except guard.GpuRefused as e:  # no waiting: fall back to CPU at once
            print(f"GPU refused, running on CPU instead: {e}", flush=True)
            gpu = {"index": args.gpu, "refused": str(e)}
            args.device = "cpu"
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        else:
            mem_gib = float(os.environ.get("SYNAPTEXT_GPU_MEM_GIB", GPU_MEM_GIB))
            if got["shared"] and (args.jobs > 5 or mem_gib > 3.5):
                raise SystemExit(f"shared GPU: at most 5 jobs x 3.5 GiB allocator cap (got {args.jobs} x {mem_gib})")
            (raw / "pid").write_text(str(os.getpid()))
            how = ("shared with foreign processes " + ", ".join(f"pid {p['pid']} {p['used_mib']} MiB" for p in got["foreign_procs"])
                   + " under the card-sharing rule" if got["shared"] else "idle")
            guard.note(f"took GPU {args.gpu} ({how}) for H4 EEGNet (inner_speech_eeg, run {run_id}); <= {args.jobs} procs x "
                       f"<= {mem_gib + 0.5:g} GiB; pid file {raw / 'pid'}; log {args.log or raw}; one-shot, no restart")
            took_gpu = True
            gpu = {**got, "approved": sorted(guard.approved()), "shared_allowed": sorted(guard.shared_allowed()),
                   "per_process_allocator_cap_gib": mem_gib}

    t0 = time.time()
    tasks = [(s, c, k) for c in conds for s in subjects for k in range(args.extra_seeds + 1)]
    res = {c: {s: {} for s in subjects} for c in conds}
    try:
        for cond, s, k, r in Parallel(n_jobs=args.jobs, return_as="generator_unordered")(
                delayed(one_task)(s, c, k, args.device, args.epochs) for s, c, k in tasks):
            res[cond][s][k] = r
            print(f"  sub-{s:02d} {cond} seed {r['seed']}: n={r['n_trials']} trial_cv={r['trial_cv']['mean']:.3f} "
                  f"session_holdout={r['session_holdout']['mean']:.3f} [{r['secs']:.0f}s, {time.time() - t0:.0f}s total]",
                  flush=True)
            (raw / "h4_results.json").write_text(json.dumps(res, indent=1))
    finally:
        if took_gpu:
            from synaptext import gpu as guard
            guard.note(f"released GPU {args.gpu} (H4 EEGNet run {run_id} ended)")

    summary = summarise(res, h1)
    rows = compare(summary) if subjects == SUBJECTS and args.epochs == 150 else []  # targets are full 10-participant runs
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "OpenNeuro ds003626 derivatives (Nieto et al. 2022)",
        "pipeline": ("1-40 Hz, 1.0-3.5 s, 128 Hz; per-channel standardisation on the training fold; EEGNet F1=8 D=2 F2=16 "
                     "k=32 dropout 0.5; Adam 1e-3, wd 1e-4, batch 32, <=150 epochs, early stopping patience 25 on a 20% "
                     "validation split of the training fold"),
        "metric": "balanced accuracy, 4 classes, chance 0.25",
        "split_units": {"trial_cv": "trial (5-fold, sessions pooled)", "session_holdout": "session (leave-one-out)"},
        "n_participants": len(subjects), "subjects": subjects, "conditions": conds,
        "seeds": "seed = participant id + 1000*k; k = 0 is the audit's seed",
        "n_seeds": args.extra_seeds + 1, "epochs": args.epochs, "device": args.device, "gpu": gpu, "jobs": args.jobs,
        "threads_per_job": int(os.environ.get("OMP_NUM_THREADS", "2")),
        "riemann_reference_record": str(h1_path.relative_to(REPO)) if h1_path else None,
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "summary": summary, "comparison": rows,
    })
    print(json.dumps(rows, indent=1)); print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
