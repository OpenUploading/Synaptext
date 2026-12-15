"""Input controls at test time for E4.1, E4.2, E4.4 and E4.6: each saved model on its own test split
with its input replaced (input_controls.py: noise, zero, time_shuffle), after a re-evaluation of the real input that
must give back the measured record. Nothing is trained here.

    restore    --experiment E --ref R --state DIR   copy run R's saved models (and what their evaluation reads) from
                                                     a finished job's state into this node's $SYNAPTEXT_RUNS, at the same
                                                     paths; CPU
    eval       --experiment E --ref R --run C --seed s --gpu k
                                                     one seed: real first, then noise, zero, time_shuffle; stops before
                                                     the controls when the real input does not give back record R's
                                                     value for that seed (GATE); GPU
    aggregate  --experiment E --ref R --run C        the record results/listening_meg/<method>_input_controls/<C>.json;
                                                     CPU, reads the saved outputs only
    repeat     --experiment E --ref R --run C --seed s --gpu k [--times n]
                                                     diagnostic, no control and no record: the real input evaluated n
                                                     times on one card, each against record R and against each other
                                                     (repeat.json; E4.6's remaining gap); GPU

R is the measured run (its record results/listening_meg/<method>/<R>.json names the seeds and their values); C is this
controls run's id. Outputs: $SYNAPTEXT_RUNS/listening_meg/<method>_input_controls/<C>/seed<s>/<control>/.

brainmagick (E4.4, E4.6): `bm_launch.py eval-control <sig> <control> <seed>` in brainmagick's env, with _BM_TEST_PATH
at the control's folder, whose xps/ links to the measured seed's dora/xps: upstream's run_eval_probs.py evaluates the
saved XP and writes acc.csv there. Metric: segment top-1 and top-10 over the same test segments and candidates.
LibriBrain (E4.1, E4.2): libribrain_control_eval.py under hpo_launch.py in the listening_meg_pnpl env, on the
checkpoint hpo.py tested (best validation balanced accuracy). Metric: speech-class F1 (E4.1), micro-F1 (E4.2).

Shuffled pairing: swapping whole test windows within a participant is not run; for these per-window models it equals
the null record R already holds (input_controls.py), which the record cites per seed.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from synaptext.paths import REPO, data_root, results_root, runs_root
from synaptext.records import write_record
from families.listening_meg.input_controls import CONTROLS, DEFINITIONS, SEED_OFFSET

FAMILY = "listening_meg"
HERE = Path(__file__).resolve().parent
GATE = 0.002   # |re-evaluated - recorded| allowed on the experiment's metrics, per seed (0.2 points), fixed before any run
EXPERIMENTS = {
    "E4.1": {"kind": "libribrain", "task": "speech", "method": "libribrain_speech", "metrics": ["f1_speech"]},
    "E4.2": {"kind": "libribrain", "task": "phoneme", "method": "libribrain_phoneme", "metrics": ["f1_micro"]},
    "E4.4": {"kind": "bm", "study": "gwilliams2022", "method": "brainmagick_gwilliams", "metrics": ["top1", "top10"]},
    "E4.6": {"kind": "bm", "study": "brennan2019", "method": "brainmagick_brennan", "metrics": ["top1", "top10"],
             "recover_order": True},
}
# E4.6: Brennan 2019's recordings are numbered in the node's directory order (bm/studies/brennan2019.py lists proc/
# with an unsorted iterdir), and the checkpoint's per-recording scalers are keyed by that number, so on another node
# each recording would be scaled with another one's statistics. Each seed's training order is recovered from
# its checkpoint first (bm_launch.py recording-order) and every evaluation maps the recording index to it before
# ScaleReject. Gwilliams (E4.4) lists its recordings from participants.tsv, the same order on every node.


def controls_method(experiment: str) -> str:
    return EXPERIMENTS[experiment]["method"] + "_input_controls"


def reference(experiment: str, ref: str) -> dict:
    path = results_root() / FAMILY / EXPERIMENTS[experiment]["method"] / f"{ref}.json"
    if not path.exists():
        raise SystemExit(f"{experiment}: no record {path}")
    rec = json.loads(path.read_text())
    if rec.get("smoke"):
        raise SystemExit(f"{path} is a smoke record")
    return rec


def ref_dir(experiment: str, ref: str) -> Path:
    return runs_root() / FAMILY / EXPERIMENTS[experiment]["method"] / ref


def out_dir(experiment: str, run: str, seed: int, control: str) -> Path:
    return runs_root() / FAMILY / controls_method(experiment) / run / f"seed{seed}" / control


def per_seed(rec: dict, seed: int) -> dict:
    return rec["summary"]["per_seed"][str(seed)]


# ----------------------------------------------------------------------------------------------------- restore
def restore_files(experiment: str, seed_src: Path) -> list[str]:
    """The paths under a seed's folder that its evaluation reads, relative to that folder."""
    kind = EXPERIMENTS[experiment]["kind"]
    if kind == "bm":
        sig = json.loads((seed_src / "train.json").read_text())["sig"]
        return ["train.json", "result.json", f"dora/xps/{sig}"]
    return ["config.yaml", "train.json", "log", "results", f"checkpoints/{tested_checkpoint(seed_src / 'log')}"]


# What a LibriBrain seed's evaluation does not need: train.json (time and card of the training) and results/ (hpo.py's
# own test output, which only `same_predictions_as_measured` compares with). E4.2's state lacks train.json (job
# dreamy_needle_y8zsmy3vbw): it is written after hpo.py exits, and that job's sync then hid its errors. The gate
# compares with the record, not with these files.
OPTIONAL = {"libribrain": {"train.json", "results"}, "bm": set()}


# Upstream's run_training (libribrain_experiments/utils.py) prints this line, then loads that checkpoint for hpo.py's
# validation and test passes.
LOADED = re.compile(r"Debug message: loading:\s+(\S+\.ckpt)")


def tested_checkpoint(log: Path) -> str:
    """The file name of the checkpoint hpo.py tested, from the seed's log (hpo.py's output; an attempt cut off earlier
    keeps its own log as log.<n>). A seed's checkpoints/ can hold more than that one: Lightning keeps one best
    checkpoint and deletes the one it replaces, but a job's state sync only copies, so the state still holds every
    best checkpoint a seed wrote (19 for E4.2's three seeds, job willing_lettuce_8bhhptql5k)."""
    names = {Path(m).name for m in LOADED.findall(log.read_text(errors="replace"))} if log.is_file() else set()
    if len(names) != 1:
        raise SystemExit(f"{log}: expected one 'Debug message: loading: <checkpoint>' line naming the checkpoint "
                         f"hpo.py tested, found {sorted(names)}")
    return names.pop()


def best_checkpoint(seed_dir: Path) -> Path:
    """The checkpoint hpo.py tested (best validation balanced accuracy), as the seed's log names it."""
    path = seed_dir / "checkpoints" / tested_checkpoint(seed_dir / "log")
    if not path.is_file():
        raise SystemExit(f"{seed_dir}: the checkpoint hpo.py tested, {path.name}, is not in checkpoints/")
    return path


def check_restored(experiment: str, seed_dir: Path) -> None:
    if EXPERIMENTS[experiment]["kind"] == "bm":
        sig = json.loads((seed_dir / "train.json").read_text())["sig"]
        if not (seed_dir / "dora" / "xps" / sig / "checkpoint.th").is_file():
            raise SystemExit(f"{seed_dir}: no dora/xps/{sig}/checkpoint.th")
    else:
        best_checkpoint(seed_dir)
        if not (seed_dir / "config.yaml").is_file():
            raise SystemExit(f"{seed_dir}: no config.yaml")


def restore(experiment: str, ref: str, state: Path) -> None:
    rec = reference(experiment, ref)
    src = state / "runs" / FAMILY / EXPERIMENTS[experiment]["method"] / ref
    dst = ref_dir(experiment, ref)
    for s in rec["seeds"]:
        ss, ds = src / f"seed{s}", dst / f"seed{s}"
        if not ss.is_dir():
            raise SystemExit(f"{experiment}: the state has no {ss}")
        for rel in restore_files(experiment, ss):
            a, b = ss / rel, ds / rel
            if a.is_dir():
                shutil.copytree(a, b, dirs_exist_ok=True)
            elif a.is_file():
                b.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(a, b)
            elif rel in OPTIONAL[EXPERIMENTS[experiment]["kind"]]:
                print(f"{experiment} seed {s}: the state has no {rel}; not needed for the evaluation", flush=True)
            else:
                raise SystemExit(f"{experiment}: the state has no {a}")
        check_restored(experiment, ds)
        print(f"{experiment} seed {s}: restored {ss} -> {ds}", flush=True)


# ----------------------------------------------------------------------------------------------------- eval
def gate(experiment: str, got: dict, want: dict) -> dict:
    """The real input's re-evaluation against the record, per metric; SystemExit when outside GATE or when the test
    set differs."""
    diffs = {m: got[m] - want[m] for m in EXPERIMENTS[experiment]["metrics"]}
    n_key = "n_test_samples" if EXPERIMENTS[experiment]["kind"] == "bm" else "n_test_windows"
    same_n = got[n_key] == want[n_key] and got.get("n_candidates") == want.get("n_candidates")
    bad = [m for m, d in diffs.items() if not abs(d) <= GATE]
    if bad or not same_n:
        raise SystemExit(f"{experiment}: the real input gives {got}, the record {want}: "
                         f"{'outside the gate ' + str(GATE) + ' on ' + ', '.join(bad) if bad else 'another test set'}; "
                         f"no control is run")
    return {"metric_diffs": diffs, "gate": GATE, n_key: got[n_key]}


def same_test_set(experiment: str, got: dict, real: dict) -> None:
    keys = ["n_test_samples", "n_candidates"] if EXPERIMENTS[experiment]["kind"] == "bm" else ["n_test_windows"]
    if any(got[k] != real[k] for k in keys):
        raise SystemExit(f"{experiment}: a control scored another test set than the real input: {got} vs {real}")


def env_dirs():
    root = Path(os.environ["SYNAPTEXT_ROOT"])
    return root / "upstream" / "_patched", root / "envs"


def bm_setup(experiment: str, ref: str, seed: int, out: Path, gpu: int) -> tuple:
    """brainmagick's checkout, env python, the seed's XP signature and the environment for bm_launch.py, with
    _BM_TEST_PATH at `out`, whose xps/ links to the measured seed's dora/xps."""
    up, envs = env_dirs()
    bm, py = up / "facebookresearch__brainmagick", envs / "listening_meg_bm" / "bin" / "python"
    src = ref_dir(experiment, ref) / f"seed{seed}"
    sig = json.loads((src / "train.json").read_text())["sig"]
    out.mkdir(parents=True, exist_ok=True)
    link = out / "xps"
    if not link.exists():
        link.symlink_to(src / "dora" / "xps", target_is_directory=True)
    env = {**os.environ, "PYTHONPATH": str(bm), "PYTHONHASHSEED": "0", "_BM_TEST_PATH": str(out),
           "CUDA_VISIBLE_DEVICES": str(gpu), "HF_HOME": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "hf"),
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1",
           "MPLCONFIGDIR": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "mpl")}
    return bm, py, sig, env


def order_file(experiment: str, run_id: str, seed: int) -> Path:
    """The seed's recovered recording order (bm_launch.py recording-order), next to its controls."""
    return out_dir(experiment, run_id, seed, "recording_order") / "recording_order.json"


def recover_order(experiment: str, ref: str, run_id: str, seed: int, gpu: int) -> dict:
    """The training node's recording order of the seed's checkpoint (E4.6), recovered once per seed; SystemExit,
    with what the match found, when it is not one to one and clear: then no evaluation runs."""
    from families.listening_meg.run_brainmagick import LAUNCH
    f = order_file(experiment, run_id, seed)
    if not f.exists():
        bm, py, sig, env = bm_setup(experiment, ref, seed, f.parent, gpu)
        with open(f.parent / "log", "a") as log:
            rc = subprocess.run([str(c) for c in (py, LAUNCH, "recording-order", sig, f)], cwd=bm, env=env,
                                stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0 and not f.exists():
            raise SystemExit(f"{experiment} seed {seed}: bm_launch.py recording-order exited {rc}; "
                             f"see {f.parent / 'log'}")
    rec = json.loads(f.read_text())
    if not rec["unique"]:
        raise SystemExit(f"{experiment} seed {seed}: the training node's recording order is not recovered one to one "
                         f"and clearly (ratio {rec['ratio']}): {json.dumps(rec)}; no evaluation is run")
    print(f"{experiment} seed {seed}: training recording order recovered from {rec['checkpoint']} (sha256 "
          f"{rec['checkpoint_sha256']}): permuted {rec['permuted']}, second/nearest distance >= "
          f"{rec['min_second_over_nearest']}; node -> training {rec['node_to_training']}; "
          f"training order {rec['training_order']}", flush=True)
    return rec


def eval_bm(experiment: str, ref: str, seed: int, control: str, out: Path, gpu: int, run_id: str = "") -> dict:
    from families.listening_meg.run_brainmagick import LAUNCH, read_acc
    bm, py, sig, env = bm_setup(experiment, ref, seed, out, gpu)
    if EXPERIMENTS[experiment].get("recover_order"):
        rec = json.loads(order_file(experiment, run_id, seed).read_text())
        env["SYNAPTEXT_BM_RECORDING_MAP"] = str(order_file(experiment, run_id, seed))
    run([py, LAUNCH, "eval-control", sig, control, str(seed)], bm, env, out / "log")
    order = json.loads((out / "recording_order.eval-control.json").read_text())["recordings"]
    if EXPERIMENTS[experiment].get("recover_order") and [o["recording_uid"] for o in order] != rec["node_order"]:
        raise SystemExit(f"{experiment} seed {seed} {control}: the evaluation numbered the recordings otherwise than "
                         f"the recovery on this node: {[o['recording_uid'] for o in order]} vs {rec['node_order']}")
    r = read_acc(out / "eval" / "signatures" / sig)
    return {"top1": r["top1"], "top5": r["top5"], "top10": r["top10"], "n_test_samples": r["n_test_samples"],
            "n_candidates": r["n_candidates"], "sig": sig}


def libribrain_metrics(task: str, y: np.ndarray, p: np.ndarray) -> dict:
    from families.listening_meg.run_libribrain import f1_class, f1_macro_fn, f1_micro
    n_classes = int(max(y.max(), p.max())) + 1
    out = {"f1_micro": f1_micro(y, p), "f1_macro": f1_macro_fn(n_classes)(y, p), "n_test_windows": int(len(y))}
    if task == "speech":
        out["f1_speech"] = f1_class(1)(y, p)
    return out


def eval_libribrain(experiment: str, ref: str, seed: int, control: str, out: Path, gpu: int, run_id: str = "") -> dict:
    up, envs = env_dirs()
    exp, pnpl = up / "neural-processing-lab__libribrain-experiments", up / "neural-processing-lab__frozen-pnpl"
    py = envs / "listening_meg_pnpl" / "bin" / "python"
    src = ref_dir(experiment, ref) / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{pnpl}:{exp}", "WANDB_MODE": "offline", "WANDB_DIR": str(out),
           "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": str(gpu),
           "MPLCONFIGDIR": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "mpl")}
    run([py, "-m", "families.listening_meg.hpo_launch", HERE / "libribrain_control_eval.py",
         "--config", src / "config.yaml", "--checkpoint", best_checkpoint(src), "--data", data_root() / "libribrain",
         "--control", control, "--seed", str(seed), "--out", out], REPO, env, out / "log")
    res = json.loads((out / f"test-{control}" / "results.json").read_text())
    y, p = np.asarray(res["targets"]), np.asarray(res["preds"])
    m = libribrain_metrics(EXPERIMENTS[experiment]["task"], y, p)
    if control == "real":   # how many predictions match the ones hpo.py saved for this seed
        saved = sorted((src / "results").glob("test-best-*/results.json"))
        if len(saved) == 1:
            sp = np.asarray(json.loads(saved[0].read_text())["preds"])
            m["same_predictions_as_measured"] = float(np.mean(sp == p)) if len(sp) == len(p) else None
    return m


def run(cmd: list, cwd: Path, env: dict, log: Path) -> None:
    print(" ".join(str(c) for c in cmd), flush=True)
    with open(log, "a") as f:
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"exit {rc}; see {log}")


def eval_seed(experiment: str, ref: str, run_id: str, seed: int, gpu: int) -> None:
    rec = reference(experiment, ref)
    if seed not in rec["seeds"]:
        raise SystemExit(f"{experiment}: seed {seed} is not a seed of {ref} ({rec['seeds']})")
    check_restored(experiment, ref_dir(experiment, ref) / f"seed{seed}")
    from synaptext import gpu as guard
    card = guard.acquire(gpu)   # the share gate, as run_brainmagick and run_libribrain without `synaptext run`
    fn = eval_bm if EXPERIMENTS[experiment]["kind"] == "bm" else eval_libribrain
    if EXPERIMENTS[experiment].get("recover_order"):
        recover_order(experiment, ref, run_id, seed, gpu)
    results = {}
    for control in CONTROLS:   # real first: the gate
        out = out_dir(experiment, run_id, seed, control)
        done = out / "result.json"
        if done.exists():
            results[control] = json.loads(done.read_text())["result"]
            print(f"{experiment} seed {seed} {control}: evaluated earlier", flush=True)
        else:
            t0 = time.time()
            r = fn(experiment, ref, seed, control, out, gpu, run_id)
            if control == "real":
                r["gate"] = gate(experiment, r, per_seed(rec, seed))
            else:
                same_test_set(experiment, r, results["real"])
            te = time.time()
            done.write_text(json.dumps({"result": r, "secs": round(te - t0), "end_utc": utc(te), "gpu": card},
                                       indent=1))
            results[control] = r
        print(f"{experiment} seed {seed} {control}: " + ", ".join(
            f"{m} {results[control][m]:.4f}" for m in EXPERIMENTS[experiment]["metrics"]), flush=True)


def numeric(r: dict) -> list:
    """The metrics of one evaluation (every float it returns; counts and the signature are not metrics)."""
    return sorted(k for k, v in r.items() if isinstance(v, float))


def compare_repeats(runs: list, want: dict) -> dict:
    """Each repeat against the record and the repeats against each other, per metric: the largest |difference| and
    whether it reaches GATE. Repeats on another test set are an error."""
    keys = [k for k in ("n_test_samples", "n_candidates", "n_test_windows") if k in runs[0]]
    if any(r[k] != runs[0][k] for r in runs for k in keys):
        raise SystemExit(f"repeats scored different test sets: {[{k: r[k] for k in keys} for r in runs]}")
    metrics = [m for m in numeric(runs[0]) if m in want]
    vs_record = {m: [r[m] - want[m] for r in runs] for m in metrics}
    run_to_run = {m: max(r[m] for r in runs) - min(r[m] for r in runs) for m in metrics}
    return {"metrics": metrics, "values": {m: [r[m] for r in runs] for m in metrics},
            "record": {m: want[m] for m in metrics}, "vs_record": vs_record, "run_to_run_max_abs": run_to_run,
            "run_to_run_reaches_gate": [m for m, d in run_to_run.items() if d >= GATE], "gate": GATE,
            **{k: runs[0][k] for k in keys}}


def repeat(experiment: str, ref: str, run_id: str, seed: int, gpu: int, times: int) -> Path:
    """The real input evaluated `times` times on one card, in order, with nothing else run: whether the
    evaluation alone varies by GATE or more. Never stops at the gate; writes no record."""
    if times < 2:
        raise SystemExit("repeat needs --times 2 or more")
    rec = reference(experiment, ref)
    if seed not in rec["seeds"]:
        raise SystemExit(f"{experiment}: seed {seed} is not a seed of {ref} ({rec['seeds']})")
    check_restored(experiment, ref_dir(experiment, ref) / f"seed{seed}")
    from synaptext import gpu as guard
    card = guard.acquire(gpu)
    fn = eval_bm if EXPERIMENTS[experiment]["kind"] == "bm" else eval_libribrain
    if EXPERIMENTS[experiment].get("recover_order"):
        recover_order(experiment, ref, run_id, seed, gpu)
    runs = []
    for k in range(1, times + 1):
        out = out_dir(experiment, run_id, seed, f"real-repeat{k}")
        out.mkdir(parents=True, exist_ok=True)
        done = out / "result.json"
        if not done.exists():
            t0 = time.time()
            r = fn(experiment, ref, seed, "real", out, gpu, run_id)
            te = time.time()
            done.write_text(json.dumps({"result": r, "secs": round(te - t0), "end_utc": utc(te), "gpu": card},
                                       indent=1))
        r = json.loads(done.read_text())["result"]
        runs.append(r)
        print(f"{experiment} seed {seed} real, repeat {k}: " + ", ".join(f"{m} {r[m]:.5f}" for m in numeric(r)),
              flush=True)
    c = compare_repeats(runs, per_seed(rec, seed))
    path = out_dir(experiment, run_id, seed, "repeat") / "repeat.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"experiment": experiment, "ref": ref, "seed": seed, "times": times, "gpu": card,
                                **c}, indent=1))
    print(f"{experiment} seed {seed} repeat: run-to-run max |diff| " + ", ".join(
        f"{m} {d:.5f}" for m, d in c["run_to_run_max_abs"].items()) + "; vs record " + ", ".join(
        f"{m} {' / '.join(f'{d:+.5f}' for d in ds)}" for m, ds in c["vs_record"].items())
        + f"; run to run reaches the gate {GATE} on: {', '.join(c['run_to_run_reaches_gate']) or 'none'}", flush=True)
    return path


def utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


# ----------------------------------------------------------------------------------------------------- aggregate
def shuffled_pairing(experiment: str, seed_rec: dict) -> dict:
    """The null record R holds for a seed, which equals swapping whole test windows (see the module doc)."""
    if EXPERIMENTS[experiment]["kind"] == "bm":
        n = seed_rec["null"]
        return {"what": "pairing null: true segments permuted across the test samples (bm_launch.py null)",
                "n_perm": n["n_perm"], "top1": n["top1"]["null_mean"], "top10": n["top10"]["null_mean"]}
    c = seed_rec["circular_null"]
    return {"what": "circular-shift null: predictions rotated against the labels (run_libribrain.py)",
            "n_perm": c["n"], c["metric"]: c["mean"]}


def summarise(experiment: str, seeds: list, results: dict) -> dict:
    out = {}
    for control in CONTROLS:
        out[control] = {}
        for m in EXPERIMENTS[experiment]["metrics"]:
            v = np.array([results[s][control][m] for s in seeds])
            out[control][m] = float(v.mean())
            out[control][f"{m}_seed_sd"] = float(v.std(ddof=1)) if len(v) > 1 else None
    return out


RECOVERY_KEYS = ("sig", "checkpoint_sha256", "node_order", "training_order", "node_to_training", "nearest", "second",
                 "min_second_over_nearest", "ratio", "permuted")


def recording_orders(experiment: str, run_id: str, seeds: list) -> dict:
    """Per seed: the order this node's evaluation numbered the recordings in (bm_launch.py's log of the real input)
    and, for E4.6, the training node's order recovered from the checkpoint with what the match found."""
    out = {}
    for s in seeds:
        f = out_dir(experiment, run_id, s, "real") / "recording_order.eval-control.json"
        entry = {"eval": [o["recording_uid"] for o in json.loads(f.read_text())["recordings"]] if f.exists() else None}
        if EXPERIMENTS[experiment].get("recover_order"):
            rec = json.loads(order_file(experiment, run_id, s).read_text())
            entry["recovered"] = {k: rec[k] for k in RECOVERY_KEYS}
        out[str(s)] = entry
    return out


def aggregate(experiment: str, ref: str, run_id: str) -> Path:
    rec = reference(experiment, ref)
    seeds = rec["seeds"]
    results, secs, gpus = {}, {}, {}
    for s in seeds:
        results[s], secs[s], gpus[s] = {}, {}, {}
        for control in CONTROLS:
            p = out_dir(experiment, run_id, s, control) / "result.json"
            if not p.exists():
                raise SystemExit(f"{experiment} seed {s}: {control} is not evaluated ({p})")
            d = json.loads(p.read_text())
            results[s][control], secs[s][control], gpus[s][control] = d["result"], d["secs"], d["gpu"]
    cfg = EXPERIMENTS[experiment]
    summary = summarise(experiment, seeds, results)
    summary["shuffled_pairing"] = {str(s): shuffled_pairing(experiment, per_seed(rec, s)) for s in seeds}
    summary["measured"] = {m: rec["summary"]["all"][m] for m in cfg["metrics"]}
    summary["per_seed"] = {str(s): results[s] for s in seeds}
    payload = {
        "experiment": experiment,
        "reference_record": f"results/{FAMILY}/{cfg['method']}/{ref}.json",
        "reference_run_id": ref,
        "seeds": seeds,
        "metric": cfg["metrics"],
        "split_units": rec.get("split_units"),
        "controls": {c: DEFINITIONS[c] for c in CONTROLS},
        "control_seed": {c: f"model seed + {SEED_OFFSET[c]}" for c in CONTROLS},
        "gate": {"what": "the real input re-evaluated must give back the reference record's value per seed, on the "
                         "same test set", "max_abs_diff": GATE},
        "shuffled_pairing_note": ("Whole test windows swapped within a participant were not run: each model scores "
                                  "every window on its own, so that equals permuting predictions against labels, the "
                                  "null the reference record holds; summary.shuffled_pairing cites it per seed. "
                                  "time_shuffle is the shuffled input run here."),
        "upstream": rec.get("upstream"),
        "device": "cuda for the evaluations, cpu for this aggregate",
        "secs": {str(s): secs[s] for s in seeds},
        "gpu": {str(s): gpus[s] for s in seeds},
        "summary": summary,
        **({"recording_order": recording_orders(experiment, run_id, seeds)} if cfg["kind"] == "bm" else {}),
        "raw_dir": str(runs_root() / FAMILY / controls_method(experiment) / run_id),
    }
    out = write_record(FAMILY, controls_method(experiment), run_id, payload)
    print(f"wrote {out}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["restore", "eval", "aggregate", "repeat"])
    ap.add_argument("--experiment", choices=sorted(EXPERIMENTS), required=True)
    ap.add_argument("--ref", required=True, help="the measured run id (its record names the seeds)")
    ap.add_argument("--run", help="this controls run's id (eval, aggregate)")
    ap.add_argument("--state", type=Path, help="restore: a finished job's state folder (its runs/ is read)")
    ap.add_argument("--seed", type=int, help="eval: one seed of the reference run")
    ap.add_argument("--gpu", type=int, help="eval, repeat: the card")
    ap.add_argument("--times", type=int, default=2, help="repeat: evaluations of the real input (default 2)")
    a = ap.parse_args(argv)
    if a.stage == "restore":
        if a.state is None:
            raise SystemExit("restore needs --state")
        restore(a.experiment, a.ref, a.state)
    elif a.stage == "eval":
        if a.run is None or a.seed is None or a.gpu is None:
            raise SystemExit("eval needs --run, --seed and --gpu")
        eval_seed(a.experiment, a.ref, a.run, a.seed, a.gpu)
    elif a.stage == "repeat":
        if a.run is None or a.seed is None or a.gpu is None:
            raise SystemExit("repeat needs --run, --seed and --gpu")
        repeat(a.experiment, a.ref, a.run, a.seed, a.gpu, a.times)
    else:
        if a.run is None:
            raise SystemExit("aggregate needs --run")
        aggregate(a.experiment, a.ref, a.run)


if __name__ == "__main__":
    sys.exit(main())
