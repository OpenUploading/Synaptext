"""E4.1 / E4.2: LibriBrain speech detection and phoneme classification with the authors' own code.

Upstream: neural-processing-lab/libribrain-experiments@08e4d8f (hpo.py, configs/<task>/full-training) on
neural-processing-lab/frozen-pnpl@dc85ce0, both patched (families/listening_meg/patches/):
  - frozen_pnpl_readonly_stats.diff: per-run channel means/stds are cached under the data tree instead of being
    written into the H5 files, which are links into another project's read-only copy (same float32 values);
  - libribrain_experiments_validation.diff: hpo.py called run_validation(avg_evals=[]), a parameter that does not
    exist at this commit (TypeError after training); plus a CPU fallback for smoke tests, which hpo_launch.py now
    never reaches: no model training on CPU (cpu_rule.py).
For each seed this script writes the upstream base config with our paths, runs the patched hpo.py with
`--run-index k` (the search space is general.seed in [0..9], so index k = seed k), and reads the test-set
results.json that hpo.py writes for the checkpoint with the best validation balanced accuracy.

Split (upstream config, = the paper's): single listener sub-0; train = every Sherlock1-7 run except Sherlock1
ses-11 and ses-12 (run 2); validation = Sherlock1 ses-11; test = Sherlock1 ses-12. Held-out unit: session.
Metrics (arXiv 2506.02098v1): speech detection F1 = F1 of the speech class (Table 3: 0.8989, random 0.7848);
phoneme classification micro-F1 (Table 4: 0.1168, random 0.0442) and macro-F1 (0.0253 vs random 0.0258; reported,
not judged). The "random" baselines are upstream's naive baseline: predictions drawn from the training-label
frequencies (run_validation's val_naive_*), recomputed here on the same test windows.
Constant baseline: the best constant prediction for the judged metric on the same test windows: always speech for
speech-class F1 (on a test session that is 76.8% speech this scores 0.869, above the frequency-random guess), and
always the most frequent test phoneme for micro-F1 (it scores that phoneme's share, the most any constant prediction
can reach). It is the trivial bar the model must clear, so it is reported next to the naive baseline.
Control: a circular-shift null on the saved test predictions (predictions rotated against the labels by 1000
random offsets of at least 10% of the test length, which keeps the labels' autocorrelation); p = (1 + #null >=
observed) / 1001.

Parallel seeds (--jobs N, E4.2): up to N seeds train at once, each its own hpo.py process with its own seed, output
directory and log, and an equal share of the job's CUDA memory cap (SYNAPTEXT_GPU_MEM_MIB // N). Upstream's training
step logs per-class metrics on every batch and is CPU-bound in the main process (SPEC B1 note 8), so running the
seeds side by side, rather than changing upstream, is what shortens the run. Results are read and the nulls drawn in
seed order after all seeds finish, as in a sequential run; the first seed that fails stops the others.

One seed per card (--resume, --no-record, then the aggregate pass; scripts/azure): several invocations share
one run id. Each trains its --seeds into <raw>/seed<k>/ and writes seed<k>/train.json last (time, card, cap), and no
record. A seed whose results.json and train.json exist is not trained again; one cut off mid-way starts again from
epoch 0, after its old checkpoints and results are removed (upstream has no epoch resume). The aggregate pass,
`--device cpu --resume <run_id>`, trains nothing and starts no upstream code: it reads every seed's saved results,
draws the circular nulls from one generator in seed order, exactly as a single invocation does, and writes the one
record. Same seeds, same test session, same metrics and nulls as the sequential run.

Usage (shared server, under bench):  $SYNAPTEXT_ROOT/bin/synaptext run E4.1 --gpu <card> -- --device cuda
                           (an idle card, or a shared one that is not full)
One seed per card:         synaptext run E4.2 --gpu <k> --procs 1 -- --device cuda --resume <run_id> --seeds <k> --no-record
                           (once per seed), then the CPU aggregate pass, which trains nothing:
                           python -m families.listening_meg.run_libribrain --task phoneme --device cpu --resume <run_id>
Smoke (GPU, tiny):         python -m families.listening_meg.run_libribrain --task speech --smoke --gpu <card>
                           (every run trains, so none runs on CPU: cpu_rule.py)
Also guards the read-only copy: hpo.py runs under hpo_launch.py (h5py.File refuses any mode but "r"; CUDA memory
capped at SYNAPTEXT_GPU_MEM_MIB on a shared card), and the size and mtime of every H5/events link target are compared
before and after the run.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from synaptext.paths import REPO, data_root, runs_root
from synaptext.records import new_run_id, write_record
from families.listening_meg.cpu_rule import cpu_stage_env

FAMILY = "listening_meg"
METHODS = {"speech": "libribrain_speech", "phoneme": "libribrain_phoneme"}
UPSTREAM = {"libribrain-experiments": "neural-processing-lab/libribrain-experiments@08e4d8feedf458c8b68e14472d4885a9e951c4dc",
            "frozen-pnpl": "neural-processing-lab/frozen-pnpl@dc85ce06c60e8a5044c09f432261b1b2bff99b9a"}
PATCHES = ["families/listening_meg/patches/frozen_pnpl_readonly_stats.diff",
           "families/listening_meg/patches/libribrain_experiments_validation.diff"]
SMOKE_TRAIN = [["0", "1", "Sherlock1", "1"]]
TOL_POINTS = 2.0  # docs/experiments.md E4.1 / E4.2: within 0.02


def upstream_dirs():
    up = Path(os.environ["SYNAPTEXT_ROOT"]) / "upstream" / "_patched"
    return up / "neural-processing-lab__libribrain-experiments", up / "neural-processing-lab__frozen-pnpl"


def snapshot(tree: Path) -> dict:
    """size and mtime of every file the tree links to (the other project's copy must not change)."""
    out = {}
    for p in sorted(tree.glob("Sherlock*/derivatives/*/*")):
        if p.is_symlink():
            st = os.stat(p)
            out[str(p.relative_to(tree))] = (st.st_size, st.st_mtime_ns)
    return out


def write_config(task: str, exp: Path, tree: Path, out: Path, workers: int, smoke: bool) -> Path:
    import yaml  # in the listening_meg_pnpl env; not needed by the pure functions the tests import

    cfg = yaml.safe_load((exp / "configs" / task / "full-training" / "base-config.yaml").read_text())
    for part in ("train", "val", "test"):
        for ds in cfg["data"]["datasets"][part]:
            (conf,) = ds.values()
            assert conf["data_path"] == "<DATA_PATH>", conf["data_path"]
            conf["data_path"] = str(tree)
            if smoke and part == "train":
                conf.pop("exclude_run_keys", None)
                conf["include_run_keys"] = SMOKE_TRAIN
    cfg["data"]["dataloader"]["num_workers"] = workers
    cfg["general"]["wandb"] = False  # logging only: no W&B run is created (upstream default needs an account)
    cfg["general"]["output_path"] = str(out / "results")
    cfg["general"]["checkpoint_path"] = str(out / "checkpoints")
    if smoke:
        cfg["trainer"] = {"max_epochs": 1, "limit_train_batches": 20, "limit_val_batches": 5}
    path = out / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def circular_null(y: np.ndarray, pred: np.ndarray, metric, n: int, rng) -> tuple[float, np.ndarray]:
    m = len(y)
    lo = max(1, m // 10)
    shifts = rng.integers(lo, m - lo, size=n)
    null = np.array([metric(y, np.roll(pred, s)) for s in shifts])
    return metric(y, pred), null


def f1_class(c):
    def f(y, p):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0
    return f


def f1_micro(y, p):
    return float(np.mean(y == p))


def f1_macro_fn(n_classes):
    def f(y, p):
        return float(np.mean([f1_class(c)(y, p) for c in range(n_classes)]))
    return f


def constant_baseline(task: str, y: np.ndarray) -> dict:
    """Best constant prediction for the judged metric: always speech (class 1) for speech-class F1; always the most
    frequent test class for micro-F1 (which then equals that class's share of the test windows)."""
    c = 1 if task == "speech" else int(np.bincount(y).argmax())
    p = np.full_like(y, c)
    value = f1_class(1)(y, p) if task == "speech" else f1_micro(y, p)
    return {"class": c, "share": float(np.mean(y == c)), "value": value}


def summarise_seed(task: str, res: dict, rng, n_perm: int) -> dict:
    y, p = np.asarray(res["targets"]), np.asarray(res["preds"])
    if task == "speech":
        main_key, chance_key, metric = "val_class_1_f1", "val_class_1_naive_f1", f1_class(1)
        name = "f1_speech"
    else:
        main_key, chance_key, metric = "val_f1_micro", "val_naive_f1_micro", f1_micro
        name = "f1_micro"
    obs, null = circular_null(y, p, metric, n_perm, rng)
    if abs(obs - float(res[main_key])) > 1e-4:
        raise SystemExit(f"recomputed {name} {obs:.6f} != upstream {main_key} {res[main_key]}")
    s = {name: float(res[main_key]), f"{name}_naive_chance": float(res[chance_key]),
         "f1_macro": float(res["val_f1_macro"]), "f1_macro_naive_chance": float(res["val_naive_f1_macro"]),
         "f1_micro": float(res["val_f1_micro"]), "bal_acc": float(res["val_bal_acc"]),
         "bal_acc_naive_chance": float(res["val_naive_bal_acc"]), "acc_uniform_random": float(res["val_random_acc"]),
         "n_test_windows": int(len(y)),
         "label_counts_test": np.bincount(y).tolist(),
         f"{name}_constant": constant_baseline(task, y),
         "circular_null": {"metric": name, "n": n_perm, "mean": float(null.mean()), "sd": float(null.std()),
                           "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))}}
    if task == "phoneme":
        obs_m, null_m = circular_null(y, p, f1_macro_fn(int(max(y.max(), p.max())) + 1), n_perm, rng)
        s["circular_null_macro"] = {"n": n_perm, "mean": float(null_m.mean()), "sd": float(null_m.std()),
                                    "p": float((1 + np.sum(null_m >= obs_m - 1e-12)) / (1 + n_perm))}
    return s


def split_cap(env: dict, n: int) -> dict:
    """Environment for one of n seed processes sharing the job's cap: SYNAPTEXT_GPU_MEM_MIB divided evenly (floor)."""
    raw = env.get("SYNAPTEXT_GPU_MEM_MIB", "").strip()
    if not raw or n <= 1:
        return dict(env)
    return {**env, "SYNAPTEXT_GPU_MEM_MIB": str(int(raw) // n)}


def run_seeds(jobs: list, env: dict, at_once: int = 1, poll_secs: float = 10.0, spans: dict | None = None) -> dict:
    """Run the seed processes in `jobs` [(seed, out_dir, cmd)], at most `at_once` at a time, each logging to
    out_dir/log with an equal share of the CUDA memory cap. Returns {seed: wall seconds}; `spans`, when given, gets
    {seed: (start, end)} in epoch seconds. The first non-zero exit stops the seeds still running (the record needs
    every seed) and raises SystemExit."""
    child_env = split_cap(env, at_once)
    pending, running, secs = list(jobs), {}, {}
    try:
        while pending or running:
            while pending and len(running) < at_once:
                k, out, cmd = pending.pop(0)
                print(f"seed {k}: {' '.join(cmd)}", flush=True)
                log = open(out / "log", "w")
                p = subprocess.Popen(cmd, cwd=out, env=child_env, stdout=log, stderr=subprocess.STDOUT)
                running[k] = (p, log, time.time(), out)
            for k, (p, log, ts, out) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                log.close()
                del running[k]
                if rc != 0:
                    rest = f"; stopping seeds {sorted(running)}" if running else ""
                    raise SystemExit(f"seed {k}: hpo.py exited {rc}; see {out / 'log'}{rest}")
                secs[k] = round(time.time() - ts)
                if spans is not None:
                    spans[k] = (ts, time.time())
            if running:
                time.sleep(poll_secs)
    finally:
        for p, _, _, _ in running.values():
            p.terminate()
        for p, log, _, _ in running.values():
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            log.close()
    return secs




NULL_SEED = 20261204  # one generator for every circular null, drawn seed by seed in seed order


def utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def result_files(out: Path, name: str, k: int) -> tuple[Path, Path]:
    """The test and validation results.json that hpo.py writes for seed k (checkpoint of best validation balanced
    accuracy), under the seed's output directory `out`."""
    return (out / "results" / f"test-best-{name}-hpo-{k}" / "results.json",
            out / "results" / f"val-best-{name}-hpo-{k}" / "results.json")


def seed_done(raw: Path, name: str, k: int) -> bool:
    """Seed k of the run in `raw` has finished: both results files and its train.json, which is written only after
    hpo.py exited 0 and the results files were found."""
    out = raw / f"seed{k}"
    return (out / "train.json").exists() and all(p.exists() for p in result_files(out, name, k))


def clear_partial(out: Path) -> None:
    """Before a seed trains again in `out` (an earlier attempt was cut off): remove that attempt's checkpoints and
    results, so hpo.py can only read back what this attempt writes; its log is kept as log.<n>."""
    for d in ("checkpoints", "results"):
        shutil.rmtree(out / d, ignore_errors=True)
    if (out / "log").exists():
        n = 1
        while (out / f"log.{n}").exists():
            n += 1
        (out / "log").rename(out / f"log.{n}")


def summarise_run(task: str, raw: Path, name: str, seeds: list, n_perm: int) -> dict:
    """Per-seed summaries from the saved outputs only (hpo.py's results.json and our train.json), in seed order with
    one generator, so the null draws are the same whether the seeds trained in one invocation or in several."""
    rng = np.random.default_rng(NULL_SEED)
    per_seed = {}
    for k in seeds:
        out = raw / f"seed{k}"
        test, val_file = result_files(out, name, k)
        res, val = json.loads(test.read_text()), json.loads(val_file.read_text())
        s = summarise_seed(task, res, rng, n_perm)
        s["val"] = {"f1_macro": float(val["val_f1_macro"]), "f1_micro": float(val["val_f1_micro"]),
                    "bal_acc": float(val["val_bal_acc"]), "n_windows": len(val["targets"])}
        s["secs"] = json.loads((out / "train.json").read_text())["secs"]
        per_seed[k] = s
        print(f"seed {k}: {json.dumps({kk: v for kk, v in s.items() if not isinstance(v, (dict, list))})}", flush=True)
    return per_seed


def summarise_all(task: str, method: str, seeds: list, per_seed: dict, smoke: bool) -> tuple[dict, list]:
    """The run summary over seeds and the comparison rows against pipeline/published/targets.csv."""
    metric = "f1_speech" if task == "speech" else "f1_micro"
    vals = np.array([per_seed[k][metric] for k in seeds])
    summary = {"all": {metric: float(vals.mean()), f"{metric}_seed_sd": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                       f"{metric}_min": float(vals.min()), f"{metric}_max": float(vals.max()),
                       f"{metric}_naive_chance": float(np.mean([per_seed[k][f"{metric}_naive_chance"] for k in seeds])),
                       # same test windows in every seed, so the constant baseline is one number
                       f"{metric}_constant": per_seed[seeds[0]][f"{metric}_constant"]["value"],
                       "f1_macro": float(np.mean([per_seed[k]["f1_macro"] for k in seeds])),
                       "f1_macro_naive_chance": float(np.mean([per_seed[k]["f1_macro_naive_chance"] for k in seeds])),
                       "bal_acc": float(np.mean([per_seed[k]["bal_acc"] for k in seeds])),
                       "circular_null_p_max": max(per_seed[k]["circular_null"]["p"] for k in seeds)},
               "per_seed": per_seed}
    rows = []
    if not smoke:
        import csv
        for t in csv.DictReader(open(REPO / "pipeline" / "published" / "targets.csv")):
            if t["family"] != FAMILY or t["method"] != method:
                continue
            m = summary["all"][t["metric_key"]]
            pub = float(t["value"])
            rows.append({"target_id": t["target_id"], "condition": t["condition"], "metric": t["metric_key"],
                         "split_unit": t["split_unit"], "published": pub, "measured": round(m, 4),
                         "gap_points": round(100 * (m - pub), 2),
                         "seed_sd_points": round(100 * vals.std(ddof=1), 2) if len(vals) > 1 else None,
                         "meets_criterion": abs(100 * (m - pub)) <= TOL_POINTS, "source": t["source"]})
    return summary, rows


def record_fields(task: str, smoke: bool) -> dict:
    """The parts of the record that do not depend on how the seeds were launched."""
    return {
        "dataset": "LibriBrain 2025, HF pnpl/LibriBrain@5a7c332 (serialised H5 + events), $SYNAPTEXT_DATA/libribrain",
        "upstream": UPSTREAM, "patches": PATCHES,
        "config": f"configs/{task}/full-training/base-config.yaml (paths substituted, general.wandb false"
                  + (", SMOKE: 1 training run, 1 epoch x 20 batches" if smoke else "") + ")",
        "metric": ("F1 of the speech class (binary, per 0.5 s window, label = middle sample)" if task == "speech"
                   else "micro-F1 over 39 phoneme classes (= accuracy); macro-F1 reported, not judged"),
        "split_units": {"test": "session: Sherlock1 ses-12 run-2 held out", "val": "Sherlock1 ses-11 run-2"},
        "n_participants": 1, "subjects": ["sub-0"],
    }


def aggregate(task: str, method: str, run_id: str, raw: Path, seeds: list, n_perm: int) -> Path:
    """The CPU aggregate pass (--device cpu --resume <run_id>): trains nothing and starts no upstream code. It reads
    every seed's saved outputs, draws the nulls exactly as a single invocation would, and writes the run's record."""
    name = f"{run_id}-{task}"
    if not raw.is_dir():
        raise SystemExit(f"no run {run_id}: {raw} does not exist")
    missing = [k for k in seeds if not seed_done(raw, name, k)]
    if missing:
        raise SystemExit(f"run {run_id}: seeds {missing} have not finished (no results.json or train.json under "
                         f"{raw}/seed<k>); train them on a GPU first (-- --device cuda --resume {run_id} --seeds <k> "
                         "--no-record)")
    t0 = time.time()
    trains = {k: json.loads((raw / f"seed{k}" / "train.json").read_text()) for k in seeds}
    smoke = any(t["smoke"] for t in trains.values())
    per_seed = summarise_run(task, raw, name, seeds, n_perm)
    summary, rows = summarise_all(task, method, seeds, per_seed, smoke)
    guards = [json.loads(p.read_text()) for p in [raw / "readonly_guard.json"]
              + [raw / f"seed{k}" / "readonly_guard.json" for k in seeds] if p.exists()]
    changed = sorted({c for g in guards for c in g["changed"]})
    devices = sorted({t["device"] for t in trains.values()})
    workers = sorted({t["workers"] for t in trains.values()})
    path = write_record(FAMILY, method, run_id, {
        **record_fields(task, smoke),
        "seeds": seeds, "n_seeds": len(seeds),
        "device": devices[0] if len(devices) == 1 else devices,
        "gpu": {str(k): trains[k]["gpu"] for k in seeds},
        "workers": workers[0] if len(workers) == 1 else workers, "smoke": smoke,
        "seeds_at_once": max(t["seeds_at_once"] for t in trains.values()),  # per invocation, i.e. per card
        "seed_invocations": {str(k): {f: trains[k][f] for f in ("start_utc", "end_utc", "secs", "seeds_at_once")}
                             for k in seeds},
        "aggregate": {"device": "cpu", "utc": utc(time.time()), "secs": round(time.time() - t0),
                      "what": "re-read the saved per-seed results.json, drew the nulls in seed order, wrote this record"},
        "raw_dir": str(raw),
        # from the first seed's start to the last seed's end (the seeds trained in separate invocations)
        "wall_secs": round(max(t["end"] for t in trains.values()) - min(t["start"] for t in trains.values())),
        "readonly_guard": {"n_files": max((g["n_files"] for g in guards), default=None), "changed": changed},
        "summary": summary, "comparison": rows,
    })
    print(json.dumps(summary["all"], indent=1))
    print(json.dumps(rows, indent=1))
    print(f"record: {path}  (aggregate, {time.time() - t0:.0f}s)")
    if changed:
        print(f"READ-ONLY GUARD: {len(changed)} files of the shared copy changed: {changed[:5]}", flush=True)
        raise SystemExit(2)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(METHODS), required=True)
    ap.add_argument("--seeds", default="0,1,2", help="upstream run indices = seeds (search space general.seed 0..9)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda",
                    help="cpu only with --resume: the aggregate pass, which trains nothing")
    ap.add_argument("--gpu", type=int, default=None, help="card index when launched without bench")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers (upstream config: 4)")
    ap.add_argument("--jobs", type=int, default=1, help="seeds trained at once, one process each (bench: = procs)")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--smoke", action="store_true", help="1 training run, 1 epoch of 20 batches; tagged smoke")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--resume", default=None, metavar="RUN_ID",
                    help="continue run RUN_ID: its finished seeds are not trained again; with --device cpu, the "
                         "aggregate pass (reads every seed's saved outputs and writes the record)")
    ap.add_argument("--no-record", action="store_true",
                    help="with --resume: train the listed seeds and stop; the record comes from the aggregate pass "
                         "(one invocation per seed and card, all sharing one run id)")
    args = ap.parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be at least 1")
    if args.no_record and not args.resume:
        raise SystemExit("--no-record needs --resume <run_id>: the seeds of one run share its folder and record")
    from synaptext import gpu as guard

    grant = guard.bench_grant()
    took_gpu = False
    gpu = None
    if grant is not None:  # launched by `synaptext run`: bench gated, noted and registered the card
        args.device = guard.bench_device(args.device, args.gpu, grant)
        gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"],
               "mem_cap_mib": os.environ.get("SYNAPTEXT_GPU_MEM_MIB"),
               "mem_cap_mib_per_seed": split_cap(os.environ, args.jobs).get("SYNAPTEXT_GPU_MEM_MIB")}
    elif args.device == "cuda":
        if args.gpu is None:
            raise SystemExit("--device cuda needs --gpu <index> (or launch with `synaptext run`)")
        gpu = guard.acquire(args.gpu)  # refuses unless the card passes (idle, or shared and not full); no CPU fallback
        took_gpu = True
    # --device cpu: only the aggregate pass of an existing run (--resume); it trains nothing
    os.environ.update(cpu_stage_env(args.device, "aggregate" if args.resume and not args.no_record else None))

    method = METHODS[args.task]
    seeds = [int(s) for s in args.seeds.split(",")]
    if args.resume:
        run_id = args.resume
    else:
        run_id = new_run_id(args.tag or (f"{args.task}-smoke" if args.smoke else args.task))
        if args.smoke and not run_id.endswith("-smoke"):
            run_id += "-smoke"
    raw = runs_root() / FAMILY / method / run_id
    if args.device == "cpu":
        aggregate(args.task, method, run_id, raw, seeds, args.perm)
        return
    name = f"{run_id}-{args.task}"
    todo = [k for k in seeds if not (args.resume and seed_done(raw, name, k))]
    if len(todo) < len(seeds):
        print(f"run {run_id}: seeds {[k for k in seeds if k not in todo]} finished earlier, not trained again",
              flush=True)
    raw.mkdir(parents=True, exist_ok=True)
    for k in todo:
        (raw / f"seed{k}").mkdir(exist_ok=True)
    # one invocation per seed may share the run folder (--no-record): each writes its pid next to its seeds
    for p in ([raw / f"seed{k}" / "pid" for k in todo] if args.no_record else [raw / "pid"]):
        p.write_text(str(os.getpid()))
    tree = data_root() / "libribrain"
    exp, pnpl = upstream_dirs()
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{pnpl}:{exp}", "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1",
           "WANDB_DIR": str(raw), "MPLCONFIGDIR": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "mpl")}
    if took_gpu:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        how = "shared, under the share gate" if gpu.get("shared") else "idle"
        peak = os.environ.get("SYNAPTEXT_GPU_MEM_MIB") or "not set"
        guard.note(f"took GPU {args.gpu} ({how}) for LibriBrain {args.task} (listening_meg, run {run_id}); expected "
                   f"peak {peak} MiB; {args.jobs} seed procs + {args.jobs * args.workers} loader workers; pid file {raw / 'pid'}; one-shot, no restart")
    before = snapshot(tree)
    t0 = time.time()
    changed = []
    try:
        jobs = []
        for k in todo:
            out = raw / f"seed{k}"
            if args.resume:
                clear_partial(out)
            cfg = write_config(args.task, exp, tree, out, args.workers, args.smoke)
            # hpo_launch: h5py.File read-only and the CUDA memory cap, then hpo.py as __main__
            jobs.append((k, out, [sys.executable, "-m", "families.listening_meg.hpo_launch",
                                  str(exp / "libribrain_experiments" / "hpo.py"), "--config", str(cfg),
                                  "--search-space", str(exp / "configs" / args.task / "full-training" / "search-space.yaml"),
                                  "--run-name", name, "--run-index", str(k)]))
        spans = {}
        secs = run_seeds(jobs, env, at_once=args.jobs, spans=spans) if jobs else {}
        for k, out, _ in jobs:
            gone = [str(p) for p in result_files(out, name, k) if not p.exists()]
            if gone:
                raise SystemExit(f"seed {k}: hpo.py exited 0 but {gone[0]} is missing; see {out / 'log'}")
            # what the aggregate pass needs to know about this training, written last: it marks the seed finished
            (out / "train.json").write_text(json.dumps({
                "seed": k, "secs": secs[k], "start": spans[k][0], "end": spans[k][1], "start_utc": utc(spans[k][0]),
                "end_utc": utc(spans[k][1]), "device": args.device, "gpu": gpu, "seeds_at_once": args.jobs,
                "workers": args.workers, "smoke": args.smoke}, indent=1))
    finally:
        if took_gpu:
            guard.note(f"released GPU {args.gpu} (LibriBrain {args.task} run {run_id} ended)")
        after = snapshot(tree)
        changed = sorted(k for k in before if after.get(k) != before[k])
        g = json.dumps({"n_files": len(before), "changed": changed}, indent=1)
        for p in ([raw / f"seed{k}" / "readonly_guard.json" for k in todo] if args.no_record
                  else [raw / "readonly_guard.json"]):
            p.write_text(g)
        if changed:
            print(f"READ-ONLY GUARD: {len(changed)} files of the shared copy changed: {changed[:5]}", flush=True)
    if args.no_record:
        print(f"run {run_id}: seeds {todo} trained ({time.time() - t0:.0f}s); the record comes from the aggregate "
              f"pass: python -m families.listening_meg.run_libribrain --task {args.task} --seeds {args.seeds} "
              f"--device cpu --resume {run_id}", flush=True)
        if changed:
            raise SystemExit(2)
        return

    per_seed = summarise_run(args.task, raw, name, seeds, args.perm)
    summary, rows = summarise_all(args.task, method, seeds, per_seed, args.smoke)
    path = write_record(FAMILY, method, run_id, {
        **record_fields(args.task, args.smoke),
        "seeds": seeds, "n_seeds": len(seeds),
        "device": args.device, "gpu": gpu, "workers": args.workers, "smoke": args.smoke,
        "seeds_at_once": args.jobs,  # >1: the seeds trained in parallel, one process each, cap split evenly
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "readonly_guard": {"n_files": len(before), "changed": changed},  # size + mtime of every link target
        "summary": summary, "comparison": rows,
    })
    print(json.dumps(summary["all"], indent=1))
    print(json.dumps(rows, indent=1))
    print(f"record: {path}  ({time.time() - t0:.0f}s)")
    if changed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
