"""E9.1, E9.3 (and E9.2 once released): Meta's Universal Brain Model on a NeuralBench task, run with the authors' code.

Upstream: facebookresearch/universal-brain@8c70c63 (v0.1.1) and facebookresearch/neuroai@d275466 (NeuralBench 0.5.0),
installed from PyPI at those versions into envs/foundation_ubm (families/foundation/setup.sh). Checkpoint: HF
facebook/universal-brain-<size> at a pinned revision, CC BY-NC 4.0, used at run time and never redistributed. Data:
eeg/typing (E9.1, E9.2): DECOMEG EEG (HF bcbl190626/SpanishBCBL@88f9096, CC BY-NC 4.0), read by NeuralFetch's
Levy2026NoninvasiveEeg. eeg/speech (E9.3): Brennan & Hale 2019 from NEMAR nm000180 (CC BY 4.0), read by NeuralFetch's
Brennan2019Hierarchical through the bench's layout (nb_driver.py `Brennan2019Nemar`, brennan_layout.py); its targets
are w2v-BERT 2.0 features (facebook/w2v-bert-2.0 at a pinned revision, MIT).
The task, its split, preprocessing, read-outs, training and metric are NeuralBench's own (`build_experiment_configs`);
families/foundation/nb_driver.py runs one experiment of it in the env and adds only the bench's controls.

Units. One (adaptation, condition, seed) is one NeuralBench experiment, run by nb_driver.py in its own process and
directory <raw>/units/<adaptation>/<condition>/seed<s>/. A unit is finished when its result.json and the three
prediction files exist (written last). Conditions:
  main                 the task as NeuralBench defines it (eeg/typing: SimilaritySplit on sentences, threshold 0.7,
                       20/20 validation/test, random state 33; the same participants in every partition);
  participant_heldout  NeuralBench's SklearnSplit by subject instead (no test participant in training), first seed,
                       first adaptation (evaluation rule 1: a stricter held-out unit);
  shuffled_labels      targets permuted within every training batch, first seed, first adaptation (rule 5).
Every unit also tests its trained model on Gaussian noise (each window's per-channel mean and SD) and on zeros.

Metric, eeg/typing: balanced accuracy over the 29 keys (nominal chance 1/29 = 3.448%), recomputed here from each unit's
saved logits and compared with the value NeuralBench returned (`test/bal_acc`, kept in the record as it is). The
pairing null re-pairs the test labels with the predictions 1000 times within each participant. The leakage check
counts test sentences that also occur in training or validation, from the events table with its split column (only
counts and hashed sentence ids are kept: no stimulus text in the record).
Metric, eeg/speech: NeuralBench's headline retrieval score, the inverse normalized rank (mean over test windows of
1 - rank / (candidates - 1), a per-query AUC; nominal chance 0.5): each window's prediction ranked by cosine against
the mean target of every test stimulus (neuraltrain RetrievalSetMetric, InverseNormalizedRank, ties averaged),
recomputed here from the saved float16 predictions and compared with `test/full_retrieval/inv_norm_rank_mean`. The
pairing nulls re-pair windows with stimuli within participant, within participant and sentence, and over all windows.
The leakage check counts test word tokens (story positions) and sentences also in training or validation.

Stages:
  --stage prepare --device cpu   NeuralBench's study and extractors for the main and participant_heldout splits fill
                                 the shared cache ($SYNAPTEXT_RUNS/foundation/_nb_cache); no model is trained;
  (default: train)               every requested unit on the granted GPU, one after another (under `synaptext run`, or
                                 --gpu <card> outside it); with --resume <run_id> finished units are skipped;
  --aggregate --resume <run_id>  CPU: reads finished units, writes the record and the audit files
                                 (<raw>/audit/<adaptation>/spec.toml, for `synaptext audit`); trains nothing.
A train invocation that covers every unit of the run writes the record itself.

Usage:  synaptext run E9.1 --gpu <card>                                 # all units of E9.1 on one card, then the record
        python -m families.foundation.run_ubm --stage prepare --device cpu --device-type eeg --task typing
        synaptext run E9.1 --gpu <k> -- --units lpft_no-agg_attentive:main:33 --resume <run_id>
        python -m families.foundation.run_ubm --aggregate --resume <run_id> [E9.1's args]
Smoke:  --smoke (NeuralBench's debug mode: a small subset, one unit, tagged smoke; on a GPU); with --no-record it
        prints the unit's summary and writes no record (pipeline/pipelines/ubm_smoke.toml).
"""
from __future__ import annotations

import argparse
import hashlib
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

FAMILY = "foundation"
UPSTREAM = {"universal-brain": "facebookresearch/universal-brain@8c70c6383f466d627f1efa59ae22bc38068f78ad",
            "neuroai": "facebookresearch/neuroai@d275466cd2b5eba2bd4b874e0bcd2b9707d53538"}
PACKAGES = "universal-brain 0.1.1, neuralbench 0.5.0, neuralfetch 0.5.0, neuralset 0.5.0, neuraltrain 0.5.0 (PyPI)"
CHECKPOINTS = {  # HF repo, revision, model.safetensors bytes (families/foundation/SPEC.md §2)
    "base": ("facebook/universal-brain-base", "dacd78fe5461a94a094c3fbba84858eff74de3a7", 521_567_528),
    "small": ("facebook/universal-brain-small", "06466d9424becca14997151837f888865ccfa0f7", 264_623_160),
    "tiny": ("facebook/universal-brain-tiny", "ff11aae548ba58e318f041e2aed581ee69f85383", 199_851_968),
    "xtiny": ("facebook/universal-brain-xtiny", "7efc94d6b562e96b2ac4f0c1746153bc999e8488", 184_541_024),
}
LICENCES = {"weights": "CC BY-NC 4.0 (facebook/universal-brain-*): used at run time, never redistributed",
            "code": "MIT (universal-brain, neuroai)"}   # + each task's "licence" as "data"
TASKS = {  # (device type, task): dataset, kind, what the record says about the split, unit and metric
    ("eeg", "typing"): {"dataset": "decomeg_eeg", "kind": "classification", "classes": 29,
                        "data": "DECOMEG EEG (Levy et al. 2026), HF bcbl190626/SpanishBCBL@88f9096, EEG/ only",
                        "licence": "CC BY-NC 4.0 (bcbl190626/SpanishBCBL): used at run time, never redistributed",
                        "split": "NeuralBench SimilaritySplit on sentences (threshold 0.7, validation 0.2, test 0.2, "
                                 "random state 33); every participant in every partition",
                        "held_out_unit": "sentence", "split_units": {"test": "sentence", "val": "sentence"},
                        "metric": "balanced accuracy (29 keys), test split", "score": "balanced_accuracy",
                        "neuralbench_key": "test/bal_acc"},
    ("eeg", "speech"): {"dataset": "brennan2019", "kind": "retrieval",
                        "data": "Brennan & Hale 2019 EEG (Alice in Wonderland, chapter 1), NEMAR nm000180@e37db55 "
                                "(CC BY 4.0) laid out for NeuralFetch's Brennan2019Hierarchical: 31 of its 33 "
                                "recordings (NEMAR has no S04 or S16), EEG converted by NEMAR from Deep Blue v1's "
                                "FieldTrip files; electrode file from NEMAR's sourcedata (families/foundation/SPEC.md "
                                "§6, E9.3 in detail)",
                        "licence": "CC BY 4.0 (NEMAR nm000180): used at run time, never redistributed",
                        "split": "NeuralBench PredefinedSplit on the story: audio files 10-12 of 12 test (from "
                                 "sentence 67, word 7), files 8-9 validation; every participant in every partition",
                        "held_out_unit": "word token (story position)",
                        "split_units": {"test": "story position", "val": "story position"},
                        "metric": "retrieval: inverse normalized rank (per-query AUC), mean over test windows, "
                                  "against the mean w2v-BERT 2.0 target of each test stimulus",
                        "score": "inv_norm_rank_mean",
                        "neuralbench_key": "test/full_retrieval/inv_norm_rank_mean"},
}


def licences(task: dict) -> dict:
    """The record's licences: the weights' and the code's, and the task's data licence."""
    return {**LICENCES, "data": task["licence"]}


SEEDS = (33, 34, 35)        # NeuralBench defaults/grid.yaml
CONDITIONS = ("main", "participant_heldout", "shuffled_labels")
PERM_SEED = 20261210
N_PERM = 1000
CHANCE_RETRIEVAL = 0.5   # inverse normalized rank of a random ranking
TOP_K = 5                # the audit's top-k (NeuralBench reports top-1 and top-5)
METRIC_TOL = 1e-4        # the recomputed metric and NeuralBench's must agree to 4 decimals (SPEC.md section 6)
FILES = ("result.json", "pred_main.npz", "pred_main.csv", "pred_noise.npz", "pred_noise.csv", "pred_zero.npz",
         "pred_zero.csv", "events_split.csv")


def method_name(size: str, device_type: str, task: str) -> str:
    return f"ubm_{size}_{device_type}_{task}"


def checkpoint_spec(size: str) -> str:
    repo, rev, _ = CHECKPOINTS[size]
    return f"hf://{repo}@{rev}"


# ---- units ----

def parse_unit(text: str) -> tuple[str, str, int]:
    """"<adaptation>:<condition>:<seed>" -> (adaptation, condition, seed)."""
    parts = text.split(":")
    if len(parts) != 3 or parts[1] not in CONDITIONS or not parts[2].lstrip("-").isdigit():
        raise SystemExit(f"--units: {text!r} is not <adaptation>:<condition>:<seed> (conditions: {CONDITIONS})")
    return parts[0], parts[1], int(parts[2])


def plan_units(adaptations: list[str], seeds: list[int], controls: list[str]) -> list[tuple[str, str, int]]:
    """Every adaptation on every seed (main), then each control on the first adaptation and first seed."""
    units = [(a, "main", s) for a in adaptations for s in seeds]
    units += [(adaptations[0], c, seeds[0]) for c in controls]
    return units


def unit_dir(raw: Path, unit: tuple[str, str, int]) -> Path:
    a, c, s = unit
    return raw / "units" / a / c / f"seed{s}"


def unit_done(d: Path) -> bool:
    if not all((d / f).is_file() for f in FILES):
        return False
    try:
        json.loads((d / "result.json").read_text())
    except ValueError:
        return False
    return True


def neuralbench_config(path: Path, save_dir: Path, cache_dir: Path, n_cpus: int) -> Path:
    """NEURALBENCH_CONFIG for one unit: no Slurm, no W&B, data under $SYNAPTEXT_DATA/_neuralbench."""
    cfg = {"USER": "synaptext", "ENTITY_NAME": "synaptext", "PROJECT_NAME": "synaptext",
           "DATA_DIR": str(data_root() / "_neuralbench"), "CACHE_DIR": str(cache_dir), "SAVE_DIR": str(save_dir),
           "WANDB_HOST": "", "CLUSTER": None, "N_CPUS": n_cpus}
    path.write_text(json.dumps(cfg, indent=1) + "\n")
    return path


def env_python() -> Path:
    return Path(os.environ["SYNAPTEXT_ROOT"]) / "envs" / "foundation_ubm" / "bin" / "python"


def unit_env(cfg_path: Path, cuda: str | None) -> dict:
    root = Path(os.environ["SYNAPTEXT_ROOT"])
    env = {**os.environ, "NEURALBENCH_CONFIG": str(cfg_path), "PYTHONUNBUFFERED": "1",
           "HF_HOME": str(root / "cache" / "hf"), "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled",
           "MPLCONFIGDIR": str(root / "cache" / "mpl")}
    if cuda is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda
    return env


def run_unit(raw: Path, unit, args, cache_dir: Path, cuda: str | None) -> dict:
    """One NeuralBench experiment in the env, in a fresh save folder (NeuralBench caches finished runs by config: a
    folder from an earlier, cut-off attempt is removed so the test pass runs and is collected)."""
    a, c, s = unit
    d = unit_dir(raw, unit)
    if unit_done(d):
        print(f"[run_ubm] {a}:{c}:{s}: finished, skipped", flush=True)
        return json.loads((d / "result.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        (d / f).unlink(missing_ok=True)
    shutil.rmtree(d / "nb_save", ignore_errors=True)
    cfg = neuralbench_config(d / "neuralbench.json", d / "nb_save", cache_dir, args.cpus)
    cmd = [str(env_python()), "-I", str(REPO / "families" / "foundation" / "nb_driver.py"), "--out", str(d),
           "--device-type", args.device_type, "--task", args.task, "--checkpoint", checkpoint_spec(args.size),
           "--adaptation", a, "--seed", str(s), "--condition", c] + (["--debug"] if args.smoke else [])
    print(f"[run_ubm] {a}:{c}:{s}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(d / "log", "a") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n")
        log.flush()
        rc = subprocess.run(cmd, cwd=d, env=unit_env(cfg, cuda), stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not unit_done(d):
        tail = (d / "log").read_text(errors="replace").splitlines()[-25:]
        raise SystemExit(f"[run_ubm] {a}:{c}:{s}: nb_driver exited {rc}; last lines of {d / 'log'}:\n"
                         + "\n".join(tail))
    shutil.rmtree(d / "nb_save", ignore_errors=True)   # NeuralBench's own copies; the bench keeps its files
    print(f"[run_ubm] {a}:{c}:{s}: done in {time.time() - t0:.0f} s", flush=True)
    return json.loads((d / "result.json").read_text())


# ---- metrics from saved predictions (pure; tests/test_foundation_ubm.py) ----

def labels(y) -> np.ndarray:
    """Class indices from logits or one-hot rows (2-D), or from indices (1-D)."""
    y = np.asarray(y)
    return y.argmax(axis=1) if y.ndim == 2 else y.astype(int)


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean recall over the classes present in y_true."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(y_true)
    return float(np.mean([np.mean(y_pred[y_true == k] == k) for k in classes]))


def pairing_null(y_true, y_pred, groups, n_perm: int, rng) -> np.ndarray:
    """Balanced accuracy with y_true permuted within each group, predictions fixed."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = np.empty(n_perm)
    for i in range(n_perm):
        t = y_true.copy()
        for b in blocks:
            t[b] = t[b][rng.permutation(len(b))]
        out[i] = balanced_accuracy(t, y_pred)
    return out


def p_value(null: np.ndarray, obs: float) -> float:
    return float((1 + np.sum(null >= obs - 1e-12)) / (1 + len(null)))


def null_summary(null: np.ndarray, obs: float, within: str) -> dict:
    return {"mean": float(null.mean()), "sd": float(null.std()), "p95": float(np.quantile(null, .95)),
            "p": p_value(null, obs), "n_perm": int(len(null)), "within": within}


def nominal_chance(task: dict) -> float:
    return 1 / task["classes"] if task["kind"] == "classification" else CHANCE_RETRIEVAL


# ---- retrieval (eeg/speech), as neuraltrain scores it (pure; tests/test_foundation_ubm.py) ----

def retrieval_scores(y_pred, set_targets) -> np.ndarray:
    """Cosine with the candidates normalized (neuraltrain Rank._compute_sim, norm_kind "y"), in float32."""
    x = np.asarray(y_pred, np.float32)
    y = np.asarray(set_targets, np.float32)
    y = y / (1e-15 + np.linalg.norm(y, axis=1, keepdims=True))
    return x @ y.T


def candidate_ranks(scores) -> np.ndarray:
    """Zero-based rank of every candidate in every row, best first, ties averaged (neuraltrain
    _compute_ranks_from_scores: (#greater + #greater-or-equal - 1) / 2). A row with a NaN score ranks every candidate
    at chance, (candidates - 1) / 2."""
    scores = np.asarray(scores)
    n, m = scores.shape
    out = np.empty((n, m), np.float32)
    for i in range(n):
        row = scores[i]
        if np.isnan(row).any():
            out[i] = (m - 1) / 2
            continue
        srt = np.sort(row)
        gt = m - np.searchsorted(srt, row, "right")
        ge = m - np.searchsorted(srt, row, "left")
        out[i] = (gt + ge - 1) / 2
    return out


def inv_norm_rank(ranks, n_candidates: int) -> float:
    """InverseNormalizedRank, reduction mean: the mean over queries of 1 - rank / (candidates - 1)."""
    return float(np.mean(1.0 - np.asarray(ranks, float) / (n_candidates - 1)))


def retrieval_null(R, true_idx, groups, n_perm: int, rng) -> np.ndarray:
    """The inverse normalized rank with each window's true stimulus permuted within each group, the ranks fixed."""
    R, true_idx, groups = np.asarray(R), np.asarray(true_idx), np.asarray(groups)
    rows = np.arange(len(true_idx))
    blocks = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    out = np.empty(n_perm)
    for i in range(n_perm):
        idx = true_idx.copy()
        for b in blocks:
            idx[b] = idx[b][rng.permutation(len(b))]
        out[i] = inv_norm_rank(R[rows, idx], R.shape[1])
    return out


def token_key(row: dict) -> str | None:
    """A word token by its place in the story (sentence number, word number), or None without them."""
    s, w = row.get("sequence_id"), row.get("word_id")
    return None if s in (None, "") or w in (None, "") else f"{int(float(s))}:{int(float(w))}"


def leakage_tokens(split_rows: list[dict]) -> dict:
    """Test word tokens (story positions) and test sentences also in training or validation, and participants."""
    out = leakage(split_rows)
    tok = {"train": set(), "val": set(), "test": set()}
    for r in split_rows:
        k = token_key(r)
        if r.get("split") in tok and k is not None:
            tok[r["split"]].add(k)
    out["n_tokens"] = {k: len(v) for k, v in tok.items()}
    out["test_tokens_in_train_or_val"] = len(tok["test"] & (tok["train"] | tok["val"]))
    return out


def load_retrieval(d: Path, name: str):
    z = np.load(d / f"pred_{name}.npz")
    return (z["y_pred"], z["stimulus_id"], z["subject_id"], z["set_targets"], z["set_stimulus_id"])


def retrieval_ranks(y_pred, stim, set_targets, set_stim):
    """(ranks of every candidate per window, index of each window's own stimulus in the set). Stimulus ids are
    compared as NeuralBench gives them (integers or floats), never rounded."""
    pos = {s: k for k, s in enumerate(np.asarray(set_stim).tolist())}
    ids = np.asarray(stim).tolist()
    missing = sorted(set(ids) - set(pos))
    if missing:
        raise SystemExit(f"stimulus ids {missing[:5]} are not in the retrieval set")
    true_idx = np.array([pos[s] for s in ids], dtype=int)
    return candidate_ranks(retrieval_scores(y_pred, set_targets)), true_idx


def summarise_retrieval_unit(d: Path, rng) -> dict:
    import csv

    y_pred, stim, subj, set_t, set_s = load_retrieval(d, "main")
    rows = list(csv.DictReader(open(d / "pred_main.csv", newline="")))
    if len(rows) != len(stim):
        raise SystemExit(f"{d}: pred_main.csv has {len(rows)} rows, pred_main.npz {len(stim)}")
    R, true_idx = retrieval_ranks(y_pred, stim, set_t, set_s)
    m = R.shape[1]
    ranks = R[np.arange(len(true_idx)), true_idx]
    obs = inv_norm_rank(ranks, m)
    groups = np.array([r.get("subject") or s for r, s in zip(rows, subj)])
    by_sentence = np.array([f"{g}|{sentence_key(r.get('sentence'))}" for g, r in zip(groups, rows)])
    # As for typing: the participant null first, then within participant and sentence, then over all windows.
    null = retrieval_null(R, true_idx, groups, N_PERM, rng)
    null_sentence = retrieval_null(R, true_idx, by_sentence, N_PERM, rng)
    null_all = retrieval_null(R, true_idx, np.zeros(len(true_idx), int), N_PERM, rng)
    per_part = {g: inv_norm_rank(ranks[groups == g], m) for g in np.unique(groups)}
    controls = {}
    for kind in ("noise", "zero"):
        yc, sc, _, tc, ssc = load_retrieval(d, kind)
        if not (np.array_equal(sc, stim) and np.array_equal(ssc, set_s) and np.allclose(tc, set_t)):
            raise SystemExit(f"{d}: the {kind} pass saw other test windows or targets than the main pass")
        Rc, ic = retrieval_ranks(yc, sc, tc, ssc)
        controls[kind] = inv_norm_rank(Rc[np.arange(len(ic)), ic], m)
    result = json.loads((d / "result.json").read_text())
    nb = result.get("metrics", {}).get(TASKS[("eeg", "speech")]["neuralbench_key"])
    split_rows = list(csv.DictReader(open(d / "events_split.csv", newline="")))
    return {"inv_norm_rank_mean": obs, "neuralbench_test_inv_norm_rank_mean": nb,
            "recompute_minus_neuralbench": None if nb is None else obs - float(nb),
            "top1_acc": float(np.mean(ranks < 1)), "top5_acc": float(np.mean(ranks < TOP_K)),
            "n_test_windows": int(len(ranks)), "n_candidates": int(m), "n_participants": int(len(per_part)),
            "pairing_null": null_summary(null, obs, "participant"),
            "pairing_null_sentence": null_summary(null_sentence, obs, "participant and sentence"),
            "pairing_null_all": null_summary(null_all, obs, "all test windows"),
            "n_heard_sentences": int(len(np.unique(by_sentence))),
            "per_participant": {"mean": float(np.mean(list(per_part.values()))),
                                "min": float(min(per_part.values())), "max": float(max(per_part.values()))},
            "controls": controls, "leakage": leakage_tokens(split_rows), "wall_s": result.get("wall_s"),
            "neuralbench_metrics": result.get("metrics", {})}


def summarise(d: Path, task: dict, rng) -> dict:
    if task["kind"] == "retrieval":
        return summarise_retrieval_unit(d, rng)
    return summarise_unit(d, task["classes"], rng)


def unit_jobs(run_id: str, dirs: list[Path]) -> dict:
    """Card, launch commit and job id of each unit of a run, from `synaptext run`'s job registry (<dir>/<job>/job.json):
    the jobs whose arguments name the run (--resume) and the units they trained (--units). A unit trained twice keeps
    the later job (job ids sort by start time)."""
    out = {}
    for d in dirs:
        for f in sorted(Path(d).glob("*/job.json")):
            try:
                j = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            argv = [str(a) for a in j.get("argv") or []]
            opt = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i] in ("--resume", "--units")}
            if opt.get("--resume") != run_id or "--units" not in opt:
                continue
            for u in opt["--units"].split(","):
                out[u] = {"job": j.get("id"), "gpus": j.get("gpus"), "commit": j.get("commit")}
    return out


def sentence_key(text) -> str:
    """A sentence as a short hash: groups and counts without the stimulus text."""
    return hashlib.sha1(str(text).encode("utf8")).hexdigest()[:12]


def leakage(split_rows: list[dict]) -> dict:
    """Test sentences (and participants) that also occur in training or validation."""
    by = {"train": set(), "val": set(), "test": set()}
    subj = {"train": set(), "val": set(), "test": set()}
    for r in split_rows:
        part = r.get("split")
        if part in by:
            by[part].add(sentence_key(r.get("sentence")))
            subj[part].add(str(r.get("subject")))
    seen = by["train"] | by["val"]
    return {"n_sentences": {k: len(v) for k, v in by.items()},
            "test_sentences_in_train_or_val": len(by["test"] & seen),
            "n_participants": {k: len(v) for k, v in subj.items()},
            "test_participants_in_train": len(subj["test"] & subj["train"])}


def summarise_unit(d: Path, n_classes: int, rng) -> dict:
    import csv

    def load(name):
        z = np.load(d / f"pred_{name}.npz")
        return labels(z["y_true"]), labels(z["y_pred"]), z["subject_id"]

    t, p, subj = load("main")
    rows = list(csv.DictReader(open(d / "pred_main.csv", newline="")))
    if len(rows) != len(t):
        raise SystemExit(f"{d}: pred_main.csv has {len(rows)} rows, pred_main.npz {len(t)}")
    groups = np.array([r.get("subject") or s for r, s in zip(rows, subj)])
    typed = np.array([f"{g}|{sentence_key(r.get('sentence'))}" for g, r in zip(groups, rows)])
    obs = balanced_accuracy(t, p)
    # Three pairing nulls, from the loosest to the strictest. All test windows: the labels' overall frequencies only
    # (it sits at chance, 1/classes, by construction). Within participant: also each participant's own key
    # frequencies. Within participant and sentence: also the keys of each typed sentence, so a model that knew only
    # which keys a sentence holds, not their order, would sit on it. The participant null is drawn first, so its
    # values do not depend on the other two.
    null = pairing_null(t, p, groups, N_PERM, rng)
    null_typed = pairing_null(t, p, typed, N_PERM, rng)
    null_all = pairing_null(t, p, np.zeros(len(t), int), N_PERM, rng)
    per_part = {g: balanced_accuracy(t[groups == g], p[groups == g]) for g in np.unique(groups)}
    controls = {}
    for kind in ("noise", "zero"):
        tc, pc, _ = load(kind)
        if not np.array_equal(tc, t):
            raise SystemExit(f"{d}: the {kind} pass saw other test windows than the main pass")
        controls[kind] = balanced_accuracy(tc, pc)
    result = json.loads((d / "result.json").read_text())
    nb = result.get("metrics", {}).get("test/bal_acc")
    split_rows = list(csv.DictReader(open(d / "events_split.csv", newline="")))
    counts = np.bincount(t, minlength=n_classes)
    return {"balanced_accuracy": obs, "neuralbench_test_bal_acc": nb,
            "recompute_minus_neuralbench": None if nb is None else obs - float(nb),
            "n_test_windows": int(len(t)), "n_participants": int(len(per_part)),
            "majority_class_rate": float(counts.max() / counts.sum()),
            "pairing_null": null_summary(null, obs, "participant"),
            "pairing_null_sentence": null_summary(null_typed, obs, "participant and sentence"),
            "pairing_null_all": null_summary(null_all, obs, "all test windows"),
            "n_typed_sentences": int(len(np.unique(typed))),
            "per_participant": {"mean": float(np.mean(list(per_part.values()))),
                                "min": float(min(per_part.values())), "max": float(max(per_part.values()))},
            "controls": controls, "leakage": leakage(split_rows), "wall_s": result.get("wall_s"),
            "neuralbench_metrics": result.get("metrics", {})}


def metric_mismatches(per_unit: dict, score: str) -> list[str]:
    """One line per unit whose metric recomputed from the saved predictions differs from the one NeuralBench printed by
    more than METRIC_TOL. SPEC.md section 6 expects the two to agree to 4 decimals."""
    out = []
    for name, s in per_unit.items():
        diff = s["recompute_minus_neuralbench"]
        if diff is not None and not abs(diff) <= METRIC_TOL:  # a NaN is named too
            out.append(f"{name}: {score} recomputed from the saved predictions is {s[score]:.6f}, NeuralBench printed "
                       f"{s[score] - diff:.6f} (difference {diff:+.6f}, more than {METRIC_TOL:g})")
    return out


def spread(values: list[float]) -> dict:
    v = np.asarray(values, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": int(len(v)),
            "values": [float(x) for x in v]}


# ---- audit files (`synaptext audit`, file mode) ----

def write_audit(raw: Path, adaptation: str, seeds: list[int], dataset: str) -> Path:
    """Predictions of every seed, the split, and the noise, zero and shuffled-label controls of one adaptation, with a
    spec for `synaptext audit`. Sentence ids are hashes; labels are class indices."""
    import csv

    out = raw / "audit" / adaptation
    out.mkdir(parents=True, exist_ok=True)

    def rows_of(d: Path, name: str):
        z = np.load(d / f"pred_{name}.npz")
        meta = list(csv.DictReader(open(d / f"pred_{name}.csv", newline="")))
        return [{"id": m["id"], "y_true": int(t), "y_pred": int(p), "participant": m.get("subject"),
                 "sentence": sentence_key(m.get("sentence")), "fold": 0}
                for m, t, p in zip(meta, labels(z["y_true"]), labels(z["y_pred"]))]

    def write(name, rows, cols):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    cols = ["id", "seed", "fold", "y_true", "y_pred", "participant", "sentence"]
    preds, controls = [], {"noise": [], "zero": []}
    for s in seeds:
        d = unit_dir(raw, (adaptation, "main", s))
        preds += [{**r, "seed": s} for r in rows_of(d, "main")]
        for kind in controls:
            controls[kind] += [{**r, "seed": s} for r in rows_of(d, kind)]
    write("predictions.csv", preds, cols)
    for kind, rows in controls.items():
        write(f"{kind}.csv", rows, cols)
    first = unit_dir(raw, (adaptation, "main", seeds[0]))
    split = [{"id": r["id"], "fold": 0, "role": "test" if r["split"] == "test" else "train",
              "participant": r.get("subject"), "sentence": sentence_key(r.get("sentence"))}
             for r in csv.DictReader(open(first / "events_split.csv", newline="")) if r.get("split") in
             ("train", "val", "test")]
    write("split.csv", split, ["id", "fold", "role", "participant", "sentence"])
    shuffled = unit_dir(raw, (adaptation, "shuffled_labels", seeds[0]))
    lines = [f'label = "{dataset}-{adaptation}"', 'task = "classification"', 'metric = "balanced_accuracy"',
             'held_out_unit = "sentence"', f'dataset = "{dataset}: UBM ({adaptation}) test predictions, E9.1 run"',
             'perm_within = "participant"', 'per_group = "participant"', "", "[groups]",
             'sentence = "sentence"', 'participant = "participant"', "", "[files]",
             'predictions = "predictions.csv"', 'split = "split.csv"', "", "[controls]", 'noise = "noise.csv"',
             'zero = "zero.csv"']
    if unit_done(shuffled):
        write("shuffled_train.csv", [{k: v for k, v in r.items() if k != "seed"} for r in rows_of(shuffled, "main")],
              ["id", "fold", "y_true", "y_pred", "participant", "sentence"])
        lines.append('shuffled_train = "shuffled_train.csv"')
    (out / "spec.toml").write_text("\n".join(lines) + "\n")
    return out / "spec.toml"


def write_audit_retrieval(raw: Path, adaptation: str, seeds: list[int], dataset: str) -> Path:
    """As write_audit, for retrieval: each window's rank of its own stimulus (1 = best) among the test stimuli, with
    the word token (story position) as the held-out unit. Sentence ids are hashes; stimuli are NeuralBench's ids."""
    import csv

    out = raw / "audit" / adaptation
    out.mkdir(parents=True, exist_ok=True)
    n_cand = []

    def rows_of(d: Path, name: str):
        y_pred, stim, _, set_t, set_s = load_retrieval(d, name)
        R, idx = retrieval_ranks(y_pred, stim, set_t, set_s)
        n_cand.append(R.shape[1])
        ranks = R[np.arange(len(idx)), idx]
        meta = list(csv.DictReader(open(d / f"pred_{name}.csv", newline="")))
        return [{"id": m["id"], "y_true": s, "rank": int(np.floor(r)) + 1, "participant": m.get("subject"),
                 "sentence": sentence_key(m.get("sentence")), "token": token_key(m), "fold": 0}
                for m, s, r in zip(meta, np.asarray(stim).tolist(), ranks)]

    def write(name, rows, cols):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    cols = ["id", "seed", "fold", "y_true", "rank", "participant", "sentence", "token"]
    preds, controls = [], {"noise": [], "zero": []}
    for s in seeds:
        d = unit_dir(raw, (adaptation, "main", s))
        preds += [{**r, "seed": s} for r in rows_of(d, "main")]
        for kind in controls:
            controls[kind] += [{**r, "seed": s} for r in rows_of(d, kind)]
    write("predictions.csv", preds, cols)
    for kind, rows in controls.items():
        write(f"{kind}.csv", rows, cols)
    first = unit_dir(raw, (adaptation, "main", seeds[0]))
    split = [{"id": r["id"], "fold": 0, "role": "test" if r["split"] == "test" else "train",
              "participant": r.get("subject"), "sentence": sentence_key(r.get("sentence")), "token": token_key(r)}
             for r in csv.DictReader(open(first / "events_split.csv", newline="")) if r.get("split") in
             ("train", "val", "test")]
    write("split.csv", split, ["id", "fold", "role", "participant", "sentence", "token"])
    shuffled = unit_dir(raw, (adaptation, "shuffled_labels", seeds[0]))
    has_shuffled = unit_done(shuffled)
    if has_shuffled:
        write("shuffled_train.csv", [{k: v for k, v in r.items() if k != "seed"} for r in rows_of(shuffled, "main")],
              ["id", "fold", "y_true", "rank", "participant", "sentence", "token"])
    if len(set(n_cand)) != 1:
        raise SystemExit(f"{adaptation}: the units rank against retrieval sets of different sizes {sorted(set(n_cand))}")
    lines = [f'label = "{dataset}-{adaptation}"', 'task = "retrieval"', 'metric = "top_k"',
             'held_out_unit = "token"', f'dataset = "{dataset}: UBM ({adaptation}) test ranks, E9.3 run"',
             'per_group = "participant"', "", "[retrieval]", f"candidates = {n_cand[0]}", f"top_k = {TOP_K}", "",
             "[groups]", 'token = "token"', 'sentence = "sentence"', 'participant = "participant"', "", "[files]",
             'predictions = "predictions.csv"', 'split = "split.csv"', "", "[controls]", 'noise = "noise.csv"',
             'zero = "zero.csv"']
    if has_shuffled:
        lines.append('shuffled_train = "shuffled_train.csv"')
    (out / "spec.toml").write_text("\n".join(lines) + "\n")
    return out / "spec.toml"


# ---- record ----

def aggregate(raw: Path, run_id: str, args, units, gpu) -> Path:
    missing = [u for u in units if not unit_done(unit_dir(raw, u))]
    if missing:
        raise SystemExit(f"not finished: {', '.join(f'{a}:{c}:{s}' for a, c, s in missing)}; run them first "
                         f"(--resume {run_id})")
    task = TASKS[(args.device_type, args.task)]
    score = task["score"]
    per_unit = {}
    for u in units:
        rng = np.random.default_rng([PERM_SEED, *u[2:], sum(map(ord, u[0] + u[1]))])
        per_unit[":".join(map(str, u))] = summarise(unit_dir(raw, u), task, rng)
    for line in metric_mismatches(per_unit, score):  # the record holds the recomputed value and the difference
        print(f"[run_ubm] WARNING {line}", flush=True)
    summary, audit = {}, {}
    adaptations = list(dict.fromkeys(a for a, c, _ in units if c == "main"))
    for a in adaptations:
        main = {s: per_unit[f"{a}:main:{s}"] for aa, c, s in units if aa == a and c == "main"}
        seeds = sorted(main)
        summary[a] = {score: spread([m[score] for m in main.values()]),
                      "pairing_null_mean": spread([m["pairing_null"]["mean"] for m in main.values()]),
                      "pairing_null_p": [m["pairing_null"]["p"] for m in main.values()],
                      "pairing_null_sentence_mean": spread([m["pairing_null_sentence"]["mean"] for m in main.values()]),
                      "pairing_null_sentence_p": [m["pairing_null_sentence"]["p"] for m in main.values()],
                      "pairing_null_all_mean": spread([m["pairing_null_all"]["mean"] for m in main.values()]),
                      "noise": spread([m["controls"]["noise"] for m in main.values()]),
                      "zero": spread([m["controls"]["zero"] for m in main.values()]),
                      "seeds": seeds}
        for c in ("participant_heldout", "shuffled_labels"):
            key = f"{a}:{c}:{seeds[0]}"
            if key in per_unit:
                summary[a][c] = per_unit[key][score]
                summary[a][f"{c}_pairing_null_mean"] = per_unit[key]["pairing_null"]["mean"]
        writer = write_audit_retrieval if task["kind"] == "retrieval" else write_audit
        audit[a] = str(writer(raw, a, seeds, task["dataset"]))
    repo, rev, nbytes = CHECKPOINTS[args.size]
    # The units' cards and launch commits, when `synaptext run` trained them (an aggregate written again later, from the
    # saved units, finds the earlier job's registry copied to raw/jobs).
    jobs = unit_jobs(run_id, [runs_root() / "_jobs", raw / "jobs"])
    names = {":".join(map(str, u)) for u in units}
    jobs = {u: j for u, j in jobs.items() if u in names}
    if jobs:
        gpu = {"units": dict(sorted(jobs.items())), "aggregate": gpu}
    return write_record(FAMILY, method_name(args.size, args.device_type, args.task), run_id, {
        "dataset": task["data"], "dataset_id": task["dataset"], "upstream": UPSTREAM, "packages": PACKAGES,
        "checkpoint": {"repo": repo, "revision": rev, "file": "model.safetensors", "bytes": nbytes,
                       "note": "released v0.1 checkpoint, trained with the 90,000-step recipe (paper Table S6); not "
                               "the model of the paper's figures (UBM-Large, unreleased)"},
        "licences": licences(task),
        "task": f"NeuralBench {args.device_type}/{args.task}", "metric": task["metric"],
        "chance": {"nominal": nominal_chance(task)}, "split_units": task["split_units"],
        "split": task["split"], "held_out_unit": task["held_out_unit"],
        "adaptations": adaptations, "seeds": sorted({s for _, _, s in units}), "units": [":".join(map(str, u))
                                                                                         for u in units],
        "smoke": args.smoke, "gpu": gpu, "raw_dir": str(raw), "audit_specs": audit,
        "units_commit": sorted({j["commit"] for j in jobs.values() if j.get("commit")}) or None,
        "summary": summary, "per_unit": per_unit,
    })


# ---- main ----

def prepare(args, cache_dir: Path, cuda: str | None = "") -> None:
    """NeuralBench's study and extractors for the main and participant_heldout splits; no model is trained. On CPU
    (cuda "": no card visible), except where an extractor runs a network (eeg/speech: w2v-BERT 2.0 over the story's
    audio), which runs on the granted card (cuda None: the card `synaptext run` made visible)."""
    d = runs_root() / FAMILY / "_prepare" / f"{args.device_type}_{args.task}"
    d.mkdir(parents=True, exist_ok=True)
    for cond in ("main", "participant_heldout"):
        cfg = neuralbench_config(d / f"neuralbench_{cond}.json", d / "nb_save", cache_dir, args.cpus)
        cmd = [str(env_python()), "-I", str(REPO / "families" / "foundation" / "nb_driver.py"), "--out", str(d),
               "--device-type", args.device_type, "--task", args.task, "--checkpoint", checkpoint_spec(args.size),
               "--adaptation", args.adaptations.split(",")[0], "--seed", str(SEEDS[0]), "--condition", cond,
               "--prepare-only"]
        print(f"[run_ubm] prepare {cond}: {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, env=unit_env(cfg, cuda), cwd=d).returncode
        if rc != 0:
            raise SystemExit(f"[run_ubm] prepare {cond}: nb_driver exited {rc}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device-type", default="eeg")
    ap.add_argument("--task", default="typing")
    ap.add_argument("--size", default="base", choices=[*CHECKPOINTS, "large"])
    ap.add_argument("--adaptations", default="lpft_no-agg_attentive,frozen_mean_linear")
    ap.add_argument("--seeds", default="all", help="'all' (33,34,35) or a comma list")
    ap.add_argument("--controls", default="participant_heldout,shuffled_labels",
                    help="comma list of control conditions on the first adaptation and seed ('' for none)")
    ap.add_argument("--units", default=None, help="comma list of <adaptation>:<condition>:<seed> to train now")
    ap.add_argument("--stage", choices=["prepare", "train"], default="train")
    ap.add_argument("--aggregate", action="store_true", help="write the record from finished units (CPU)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--gpu", type=int, default=None, help="card index when launched without bench")
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("BENCH_CORES_PER_PROC") or 10))
    ap.add_argument("--resume", default=None, help="run id to continue (finished units are skipped)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-record", action="store_true",
                    help="write no record: print each unit's summary instead (smoke tests; the numbers are not results)")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)

    if args.size == "large":
        print("UBM-Large is not released (HF facebook/universal-brain-large answers 401): E9.2 waits for it",
              file=sys.stderr)
        return 3
    if (args.device_type, args.task) not in TASKS:
        raise SystemExit(f"no task entry for {args.device_type}/{args.task}: known {sorted(TASKS)}")
    cache_dir = runs_root() / FAMILY / "_nb_cache"
    if not args.aggregate:
        if not env_python().exists():
            raise SystemExit(f"missing {env_python()}: run `bash families/foundation/setup.sh env <experiment>` first")
        cache_dir.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        if TASKS[(args.device_type, args.task)]["kind"] == "retrieval" and args.device != "cuda":
            raise SystemExit("prepare of a retrieval task runs its targets' network (w2v-BERT 2.0): --device cuda on "
                             "a granted card, never on CPU")
        cuda = ""
        if args.device == "cuda":   # an extractor that runs a network: on a granted card, never on CPU
            from synaptext import gpu as guard

            grant = guard.bench_grant()
            if grant is not None:
                cuda = None
            elif args.gpu is not None:
                guard.acquire(args.gpu)
                cuda = str(args.gpu)
            else:
                raise SystemExit("prepare --device cuda needs a card: `synaptext run <id> --gpu <card>` or --gpu <card>")
        prepare(args, cache_dir, cuda)
        return 0

    adaptations = [a for a in args.adaptations.split(",") if a]
    seeds = list(SEEDS) if args.seeds == "all" else [int(s) for s in args.seeds.split(",")]
    controls = [c for c in args.controls.split(",") if c]
    if args.smoke:
        adaptations, seeds, controls = adaptations[:1], seeds[:1], []
    units = plan_units(adaptations, seeds, controls)
    todo = [parse_unit(u) for u in args.units.split(",")] if args.units else units
    run_id = args.resume or new_run_id(args.tag or ("ubm-smoke" if args.smoke else "ubm"))
    raw = runs_root() / FAMILY / method_name(args.size, args.device_type, args.task) / run_id
    raw.mkdir(parents=True, exist_ok=True)

    from synaptext import gpu as guard

    gpu, cuda = None, None
    if args.aggregate:
        print(f"[run_ubm] aggregate {run_id}", flush=True)
        print(f"[run_ubm] record {aggregate(raw, run_id, args, units, gpu)}", flush=True)
        return 0
    grant = guard.bench_grant()
    if grant is not None:
        if guard.bench_device(args.device, args.gpu, grant) != "cuda":
            raise SystemExit("training needs a GPU (no CPU training): `synaptext run <id> --gpu <card>`")
        gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"],
               "mem_cap_mib": os.environ.get("SYNAPTEXT_GPU_MEM_MIB")}
    else:
        if args.device != "cuda" or args.gpu is None:
            raise SystemExit("training needs a GPU (no CPU training): `synaptext run <id> --gpu <card>`, "
                             "or --gpu <card> outside bench")
        gpu = guard.acquire(args.gpu)
        cuda = str(args.gpu)
    (raw / "pid").write_text(str(os.getpid()))
    t0 = time.time()
    for u in todo:
        run_unit(raw, u, args, cache_dir, cuda)
    print(f"[run_ubm] {len(todo)} unit(s) in {time.time() - t0:.0f} s", flush=True)
    if args.no_record:
        task = TASKS[(args.device_type, args.task)]
        for u in todo:
            s = summarise(unit_dir(raw, u), task, np.random.default_rng(PERM_SEED))
            s.pop("neuralbench_metrics")
            print(f"[run_ubm] {':'.join(map(str, u))} (no record; not a result): {json.dumps(s)}", flush=True)
    elif all(unit_done(unit_dir(raw, u)) for u in units):
        print(f"[run_ubm] record {aggregate(raw, run_id, args, units, gpu)}", flush=True)
    else:
        print(f"[run_ubm] run {run_id}: other units remain; the aggregate pass writes the record", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
