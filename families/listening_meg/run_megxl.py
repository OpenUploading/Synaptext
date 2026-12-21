"""E4.3: MEG-XL word retrieval on LibriBrain, fine-tuned from the official checkpoint, with the authors' own code.

Upstream: neural-processing-lab/MEG-XL@97da041 + patches/megxl_resume_rope.diff (resuming from a checkpoint only: the
RoPE cache is not loaded from it; a run that is never interrupted executes the same code as upstream):
brainstorm/evaluate_criss_cross_word_classification.py with
configs/eval_criss_cross_word_classification_libribrain.yaml. Checkpoint: HF pnpl/MEG-XL@7983898, meg-xl-med.ckpt by
default (which of meg-xl-med / meg-xl-med-v2 Table 1 used is not stated: SPEC B2). Target word embeddings: T5-large
(google-t5/t5-large@150ebc2) layer 12, computed by upstream.

Split (upstream config, = the paper's): one listener (sub-0), the YAML's sessions ses-1..10 of every Sherlock task;
150 s segments of 50 words assigned to train/val/test 80/10/10 by a hash of each segment's text (its words joined by
spaces, salted with the seed; upstream calls it a "sentence", the paper "sequences"), so identical texts share a
partition; the training split is then subsampled to data.train_pct (YAML default 0.25; the 100% column is 1.0).
Held-out unit: segment (all segment texts are distinct on LibriBrain, so each segment is assigned on its own).
Metric (Jayalath & Parker Jones 2026, Table 1): balanced top-10 accuracy among the 50 most frequent words (per-word
top-10 hit rate averaged over the words; chance 10/50 = 20%), on the test split at the best validation epoch =
upstream's `balanced_top10_accuracy_retrieval50` in final_results.txt. It is recomputed here from
best_test_predictions.npz and target_embeddings.npz, and the recomputed value is the one compared with the paper.
The two values are not equal, and are not expected to be: upstream evaluates the test split twice in the best epoch,
once for the metrics it logs and keeps for final_results.txt (evaluate_epoch) and once more for the npz
(save_prediction_embeddings_npz), and every forward pass is a fresh random draw, because MEG-XL's SelfAttention
passes dropout_p=self.dropout (0.1) to F.scaled_dot_product_attention whatever the module's train/eval mode
(brainstorm/models/attentional/attn.py at 97da041), and that function applies dropout whenever dropout_p > 0. So
there is no numeric tolerance between them. What is checked instead is that they come from the same epoch and the
same test samples (check_provenance()): the npz is the one upstream saved last in the seed's log, in an epoch whose
logged test accuracies (top-10 and balanced, retrieval 50 and 250) are exactly the ones final_results.txt prints, and
the npz holds as many retrieval-50 and retrieval-250 test words as final_results.txt counts. Both values, their
difference and the epoch of each are kept in the record. This replaced a fixed tolerance of 0.002 on 2026-12-10,
after that tolerance had refused seed 42 of the first full run (0.617939 recomputed against 0.6158 printed); the
change was made after that value was seen, and the cause was found afterwards.
Controls, per seed: (1) label permutation: the test words are shuffled across test samples 1000 times with the
predictions fixed (each seed's permutations come from its own generator, seed_rng(), so a seed's null does not
depend on which seeds ran before it in the same process); (2) upstream's random-noise test
(`evaluation.random_noise_test.enabled`): the best checkpoint is evaluated with the MEG replaced by noise matched
per sample and channel. Both should sit near 20%.

Guards: upstream runs under hpo_launch.py (h5py.File refuses any mode but "r" outside this run's cache and output
directories, judged on the real path, so the H5 links into another project's read-only copy cannot be opened for
writing; CUDA memory capped at SYNAPTEXT_GPU_MEM_MIB on a shared card; peak CUDA memory printed at
exit, kept in the record). The size and mtime of every link target are compared before and after each seed's
upstream run (<seed dir>/readonly_guard.json); a seed that changed any is never marked finished. MNE's filter and
resample are called with n_jobs=-1 upstream, which would use every core of the machine: MNE_FORCE_SERIAL=true makes them
serial. Writes go to $SYNAPTEXT_RUNS only (preprocessing cache, T5 embedding cache, per-run outputs).

Stages: `prepare` (CPU, no GPU needed) runs upstream with training.num_epochs=0: it builds the datasets, which fills
the preprocessing cache (filter 0.1-40 Hz, resample to 50 Hz, every H5 file of the session filter) and the T5
embedding cache, then writes the split statistics upstream logs to prepare.json (no record). `train` (default)
fine-tunes and evaluates on a GPU. `--device cpu --resume <run_id>` is the aggregate pass: it trains nothing and
starts no upstream process; it reads the finished seeds of the run and writes the record.

Resume and one seed per invocation (preemptible nodes). Each (train_pct, seed) has its own directory
<raw>/pct<p>_seed<s>/ and two completion markers, both written to a temporary name and renamed into place:
  upstream.done       upstream exited 0 and final_results.txt holds the metric;
  seed_summary.json   the seed's recomputed metric and controls ("complete": true). A seed is finished only when
                      this file exists and parses; a half-written or missing one means "not finished".
`--resume <run_id>` reuses the run directory and skips every finished seed. A seed with upstream.done but no summary
is only summarised (CPU recompute from the saved predictions). A seed without upstream.done is trained, and if it
was cut off it continues from upstream's own epoch checkpoint: upstream saves checkpoint_latest.pt after every
epoch (model, AdamW, ReduceLROnPlateau, best-validation metrics, early-stopping counter) and reads it back with
`training.resume_checkpoint` (evaluate_criss_cross_word_classification.py L1820-1847 and L2105-2121 at 97da041), so
resuming costs nothing upstream and needs no patch. resume_plan() resumes only from a consistent state: the
checkpoint must load (probe_checkpoint(), in the MEG-XL env on CPU; a file cut off mid-save fails to load), the
best-epoch outputs must exist and be no newer than it (else the cut came while a new best epoch was being saved), and
its seed, train_pct and pretrained checkpoint must match. Otherwise the seed restarts from epoch 0 and the stale
upstream outputs are removed (fresh_start()). If the checkpoint shows that training had already ended (early
stopping reached, or the last epoch done), the resume runs zero epochs, so upstream only writes final_results.txt
from the restored best-epoch test metrics. Deviation, recorded per seed ("resumed", "attempts") and in the record's
implementation_deviations: upstream saves no RNG state, so after a resume the shuffle order and dropout draws
restart from the seed's initial stream instead of continuing it. --no-epoch-resume restarts a cut-off seed from
epoch 0 instead. The split, the subsample, the metric and the evaluation do not depend on the resume.
--resume-only is the opposite guard for a resubmission that must continue its checkpoints: a seed with an earlier
attempt (attempts.jsonl) whose checkpoint cannot be resumed makes the invocation exit, removing nothing, instead of
restarting from epoch 0. --plan --resume <run_id> prints, for each seed, what a train invocation would do ("resuming
from checkpoint_latest.pt (epoch N of 50 done, patience p/10)", or why it would restart) and changes nothing.
Three invocations with the same --resume <run_id> and one --seeds each can run side by side on three cards; each
writes only inside its own seed directory (and run.json once, which pins the pretrained checkpoint and smoke flag of
the run). Such a partial invocation writes no record and refuses to start until the prepare stage has filled the
shared caches, so the three runs never write the same cache files. A GPU invocation that covers every seed of
SEEDS writes the record itself, as before; otherwise the aggregate pass writes it, and it refuses while any
requested seed is not finished.

Usage:  python -m families.listening_meg.run_megxl --stage prepare --device cpu
              $SYNAPTEXT_ROOT/bin/synaptext run E4.3 --gpu <card> [-- --grad-ckpt]          # 3 seeds one after another
One seed per card (run id chosen once, e.g. RUN=$(date -u +%Y%m%dT%H%M%SZ)-megxl, the same for all three):
              $SYNAPTEXT_ROOT/bin/synaptext run E4.3 --gpu <card> -- --seeds 43 --resume $RUN
  or, outside bench: python -m families.listening_meg.run_megxl --device cuda --gpu <card> --seeds 43 --resume $RUN
Aggregate (CPU, no training):  python -m families.listening_meg.run_megxl --device cpu --resume $RUN
Smoke:       ... --smoke  (train_pct 0.01, 1 epoch, first seed; tagged smoke), on a GPU: a smoke test trains, and
             --device cpu is only for --stage prepare and the aggregate pass (no model training on CPU;
             cpu_rule.py)
"""
import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np

from synaptext.paths import REPO, data_root, runs_root
from synaptext.records import new_run_id, write_record
from families.listening_meg.cpu_rule import cpu_stage_env

FAMILY = "listening_meg"
METHOD = "megxl_word_retrieval"
UPSTREAM = {"MEG-XL": "neural-processing-lab/MEG-XL@97da04171d22e8fe4822cfeb3047a57ecf86b318"}
MODELS = {"MEG-XL": "pnpl/MEG-XL@79838987b0fea6bd55bb9b4cccbe1e6f59e97362",
          "T5": "google-t5/t5-large@150ebc2c4b72291e770f58e6057481c8d2ed331a"}
CONFIG = "eval_criss_cross_word_classification_libribrain"
METRIC = "balanced_top10_accuracy_retrieval50"
RETRIEVAL, K = 50, 10
TOL_POINTS = 3.0  # docs/experiments.md E4.3: mean over 3 seeds within 3 points
SENSORS = "meg_sensors_information.json"  # written by make_sensor_info.py
SEEDS = (42, 43, 44)  # upstream config seed is 42; the criterion is the mean over these three
PERM_SEED = 20261204

# Resume bookkeeping (module docstring)
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[A-Za-z0-9._-]+$")  # synaptext.records.new_run_id
MANIFEST = "run.json"
SEED_DONE = "seed_summary.json"
UPSTREAM_DONE = "upstream.done"
ATTEMPTS = "attempts.jsonl"
LATEST = "checkpoint_latest.pt"  # upstream, saved after every epoch
BEST_FILES = ("checkpoint_best.pt", "best_val_predictions.npz", "best_test_predictions.npz",
              "best_subject_embeddings.npz", "best_test_random_noise_predictions.npz")  # upstream, best epoch, in order
BEST_REQUIRED = ("checkpoint_best.pt", "best_test_predictions.npz", "best_test_random_noise_predictions.npz")
STALE = (LATEST, *BEST_FILES, "final_results.txt", "target_embeddings.npz", "val_test_word_counts.npz",
         UPSTREAM_DONE)
EVAL_NOTE = ("upstream's evaluation is random: SelfAttention passes dropout_p=0.1 to F.scaled_dot_product_attention in "
             "eval mode too (brainstorm/models/attentional/attn.py at 97da041), so final_results.txt and "
             "best_test_predictions.npz are two separate forward passes over the same best-epoch weights and differ "
             "by chance (recompute_minus_upstream per seed). Each seed's provenance shows both come from the same "
             "epoch and test samples. The comparison uses the value recomputed from the npz. The code is run as the "
             "authors wrote it; no patch changes this.")
RESUME_NOTE = ("Seeds listed in resumed_seeds were cut off (node preempted) and continued from upstream's own "
               "checkpoint_latest.pt via training.resume_checkpoint: model, AdamW, ReduceLROnPlateau, best-validation "
               "metrics and the early-stopping counter are restored, but upstream saves no RNG state, so after the "
               "resume the shuffle order and dropout draws restart from the seed's initial stream instead of "
               "continuing it. Split, training subsample, metric and evaluation are unchanged.")


def xl_python() -> Path:
    """MEG-XL runs in envs/listening_meg_xl (Python 3.12); this script runs in envs/core (the bench helpers)."""
    return Path(os.environ["SYNAPTEXT_ROOT"]) / "envs" / "listening_meg_xl" / "bin" / "python"


def condition(pct: float) -> str:
    """Summary key and targets.csv condition for a training fraction: 1.0 -> "train100", 0.13 -> "train13"."""
    return f"train{100 * pct:g}"


def seed_key(pct: float, seed: int) -> str:
    """Directory name of one (train_pct, seed) run inside the run directory."""
    return f"pct{pct:g}_seed{seed}"


def seed_rng(pct: float, seed: int) -> np.random.Generator:
    """The label-permutation generator of one (train_pct, seed): the same whichever invocation summarises it."""
    return np.random.default_rng([PERM_SEED, seed, int(round(pct * 10000))])


def upstream_dir() -> Path:
    return Path(os.environ["SYNAPTEXT_ROOT"]) / "upstream" / "_patched" / "neural-processing-lab__MEG-XL"


def checkpoint_path(name: str) -> Path:
    repo, rev = MODELS["MEG-XL"].split("@")
    hub = Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "hf" / "hub" / ("models--" + repo.replace("/", "--"))
    return hub / "snapshots" / rev / f"{name}.ckpt"


def overrides(tree: Path, out: Path, cache: Path, ckpt: Path, tokenizer: Path, seed: int, train_pct: float,
              device: str, workers: int, grad_ckpt: bool, epochs: int | None = None,
              resume_checkpoint: Path | None = None) -> list[str]:
    """Hydra arguments for upstream's evaluate script. epochs None keeps the YAML's 50 (early stopping, patience 10).
    resume_checkpoint: upstream's training.resume_checkpoint (not in the YAML, hence ++)."""
    o = [f"--config-name={CONFIG}",
         f"data.root={tree}", f"data.cache_dir={cache / 'preproc'}", f"t5.cache_dir={cache / 't5'}",
         f"model.criss_cross_checkpoint={ckpt}", f"model.tokenizer_checkpoint={tokenizer}",
         f"model.use_gradient_checkpointing={str(grad_ckpt).lower()}",
         f"data.train_pct={train_pct}", f"seed={seed}", f"device={device}",
         f"training.num_workers={workers}", f"logging.save_dir={out}",
         "+evaluation.random_noise_test.enabled=true",
         f"hydra.run.dir={out / 'hydra'}"]
    if epochs is not None:
        o += [f"training.num_epochs={epochs}"]
    if resume_checkpoint is not None:
        o += [f"++training.resume_checkpoint={resume_checkpoint}"]
    return o


SPLIT_PATTERNS = {
    "segments_total": r"Total segments across all sessions: (\d+)",
    "train_segments": r"  Train: (\d+) segments",
    "val_segments": r"  Val: (\d+) segments",
    "test_segments": r"  Test: (\d+) segments",
    "train_incomplete_skipped": r"Skipped incomplete train segments: (\d+)",
    "train_subsampled": r"  Subsampled: (\d+) segments",
    "vocabulary_size": r"Total unique words \(vocabulary size\): (\d+)",
}


def split_stats(log_text: str) -> dict:
    """The split statistics upstream logs while building the hashed split (last occurrence of each)."""
    out = {}
    for k, pat in SPLIT_PATTERNS.items():
        m = re.findall(pat, log_text)
        if m:
            out[k] = int(m[-1])
    if "segments_total" in out and "train_subsampled" in out:
        out["train_fraction_of_all_segments"] = round(out["train_subsampled"] / out["segments_total"], 4)
    return out


def read_final_results(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_./-]+): (-?[0-9.]+(?:e-?[0-9]+)?)$", line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def balanced_topk(pred: np.ndarray, labels: np.ndarray, vocab_emb: np.ndarray, size: int = RETRIEVAL,
                  k: int = K) -> float:
    """upstream compute_balanced_top_k_accuracy_with_retrieval_set: samples whose word is among the `size` most
    frequent (labels < size; the vocabulary is sorted by frequency), cosine similarity to those words only, top-k hit
    rate per word, averaged over the words present."""
    keep = labels < size
    p, y = pred[keep], labels[keep]
    if len(y) == 0:
        return 0.0
    pn = p / np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    vn = vocab_emb[:size] / np.maximum(np.linalg.norm(vocab_emb[:size], axis=1, keepdims=True), 1e-12)
    top = np.argsort(-(pn @ vn.T), axis=1, kind="stable")[:, :min(k, size)]
    hit = (top == y[:, None]).any(1)
    return float(np.mean([hit[y == c].mean() for c in np.unique(y)]))


PRINTED = ("top10_accuracy_retrieval50", METRIC, "top10_accuracy_retrieval250",
           "balanced_top10_accuracy_retrieval250")  # what upstream both logs per epoch and writes to final_results.txt
EPOCH_LINE = re.compile(r"^Epoch (\d+)/\d+\s*$")
TEST_LINE = re.compile(r"\[Retrieval (\d+)\] Test top-10: ([0-9.]+), balanced: ([0-9.]+)")
NPZ_SAVED = re.compile(r"Saved prediction embeddings artifact: .*/best_test_predictions\.npz\s*$")


def log_epochs(text: str) -> list[dict]:
    """The epoch blocks of upstream's log, in log order (a resumed epoch appears once per attempt): the epoch number,
    the test accuracies it logged, as printed (4 decimals), and whether best_test_predictions.npz was saved in it."""
    blocks = []
    for line in text.splitlines():
        e = EPOCH_LINE.match(line.strip())
        if e:
            blocks.append({"epoch": int(e.group(1)), "test": {}, "npz_saved": False})
        elif blocks:
            t = TEST_LINE.search(line)
            if t:
                size, top, bal = t.groups()
                blocks[-1]["test"][f"top10_accuracy_retrieval{size}"] = top
                blocks[-1]["test"][f"balanced_top10_accuracy_retrieval{size}"] = bal
            elif NPZ_SAVED.search(line):
                blocks[-1]["npz_saved"] = True
    return blocks


def provenance(out: Path, labels: np.ndarray) -> dict:
    """Which epoch best_test_predictions.npz and final_results.txt each come from, and whether the npz covers the
    test samples final_results.txt counts (module docstring). Reads the seed's log, final_results.txt and the labels."""
    log = out / "log"
    blocks = log_epochs(log.read_text(errors="replace")) if log.is_file() else []
    saved = [b for b in blocks if b["npz_saved"]]
    up = read_final_results(out / "final_results.txt")
    printed = {k: f"{up[k]:.4f}" for k in PRINTED if k in up}
    matching = [b["epoch"] for b in blocks if len(printed) == len(PRINTED) and b["test"] == printed]
    npz = saved[-1] if saved else None
    counts = {"npz_retrieval50": int(np.sum(labels < RETRIEVAL)), "npz_retrieval250": int(np.sum(labels < 250)),
              "npz_rows": int(len(labels))}
    for k in ("n_samples_retrieval50", "n_samples_retrieval250", "n_skipped_retrieval50"):
        counts[k] = None if k not in up else int(round(up[k]))
    same_samples = (counts["n_samples_retrieval50"] == counts["npz_retrieval50"]
                    and counts["n_samples_retrieval250"] == counts["npz_retrieval250"]
                    and None not in (counts["n_samples_retrieval50"], counts["n_skipped_retrieval50"])
                    and counts["n_samples_retrieval50"] + counts["n_skipped_retrieval50"] == counts["npz_rows"])
    return {"npz_epoch": None if npz is None else npz["epoch"],
            "npz_saves_in_log": [b["epoch"] for b in saved],
            "final_results_epochs_in_log": matching,
            "same_epoch": npz is not None and npz["test"] == printed and len(printed) == len(PRINTED),
            "test_counts": counts, "same_test_samples": same_samples}


def check_provenance(out: Path, labels: np.ndarray) -> dict:
    """Refuses the seed unless best_test_predictions.npz and final_results.txt come from the same epoch and the same
    test samples. No numeric tolerance: the two are separate random draws of upstream's evaluation."""
    p = provenance(out, labels)
    if p["npz_epoch"] is None:
        raise SystemExit(f"{out}: the log records no save of best_test_predictions.npz, so the npz cannot be tied to "
                         f"an epoch")
    if not p["same_epoch"]:
        raise SystemExit(f"{out}: best_test_predictions.npz was saved last in epoch {p['npz_epoch']}, but "
                         f"final_results.txt prints the test accuracies of epoch(s) {p['final_results_epochs_in_log']}"
                         f" of the log, not that epoch's")
    if not p["same_test_samples"]:
        raise SystemExit(f"{out}: best_test_predictions.npz does not hold the test samples final_results.txt counts: "
                         f"{p['test_counts']}")
    return p


def permutation_null(pred, labels, vocab_emb, n, rng) -> dict:
    """test words shuffled across the test samples (among those in the retrieval set), predictions fixed."""
    keep = labels < RETRIEVAL
    p, y = pred[keep], labels[keep]
    obs = balanced_topk(p, y, vocab_emb)
    null = np.array([balanced_topk(p, rng.permutation(y), vocab_emb) for _ in range(n)])
    return {"observed": obs, "n": n, "mean": float(null.mean()), "sd": float(null.std()),
            "max": float(null.max()), "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n))}


def summarise_run(out: Path, rng, n_perm: int) -> dict:
    up = read_final_results(out / "final_results.txt")
    pred = np.load(out / "best_test_predictions.npz")
    tgt = np.load(out / "target_embeddings.npz")
    labels, emb, vocab = pred["word_label"], tgt["target_embeddings"], tgt["words"]
    mine = balanced_topk(pred["predicted_embeddings"], labels, emb)
    if METRIC not in up:
        raise SystemExit(f"{out}: {METRIC} missing from final_results.txt")
    prov = check_provenance(out, labels)
    s = {METRIC: mine, "recompute_minus_upstream": round(mine - up[METRIC], 6), "provenance": prov,
         "upstream_final_results": up,
         "n_test_words": int(len(labels)),
         "n_test_words_in_retrieval_set": int(np.sum(labels < RETRIEVAL)),
         "n_retrieval_words_present": int(len(np.unique(labels[labels < RETRIEVAL]))),
         "retrieval_words": [str(w) for w in vocab[:RETRIEVAL]], "chance": K / RETRIEVAL,
         "label_permutation_null": permutation_null(pred["predicted_embeddings"], labels, emb, n_perm, rng)}
    noise = out / "best_test_random_noise_predictions.npz"
    if noise.exists():
        nz = np.load(noise)
        s["random_noise_input"] = {METRIC: balanced_topk(nz["predicted_embeddings"], nz["word_label"], emb)}
    return s


def peak_cuda(log: Path) -> dict | None:
    """Peak CUDA memory hpo_launch printed at exit; the maximum over the attempts of a resumed seed."""
    m = re.findall(r"hpo_launch: peak CUDA memory allocated (\d+) MiB, reserved (\d+) MiB", log.read_text())
    return {"allocated_mib": max(int(a) for a, _ in m), "reserved_mib": max(int(r) for _, r in m)} if m else None


def snapshot(tree: Path) -> dict:
    out = {}
    for p in sorted(tree.glob("Sherlock*/derivatives/*/*")):
        if p.is_symlink():
            st = os.stat(p)
            out[str(p.relative_to(tree))] = (st.st_size, st.st_mtime_ns)
    return out


# ---- resume: markers, the per-seed decision, the run manifest ----

def write_atomic(path: Path, text: str) -> None:
    """Write text to path so that a reader sees either the old file (or none) or the whole new one: a temporary file
    in the same directory, fsync, rename. A process killed mid-write leaves only the temporary file."""
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    try:  # make the rename itself durable; not every filesystem lets a directory be opened
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def load_seed_summary(out: Path) -> dict | None:
    """The seed's summary if it is finished: seed_summary.json parses, says complete and holds the metric."""
    d = _read_json(out / SEED_DONE)
    return d if isinstance(d, dict) and d.get("complete") is True and METRIC in d else None


def seed_status(out: Path) -> str:
    """"done" (seed_summary.json complete), "trained" (upstream finished, summary still to compute) or "train"."""
    if load_seed_summary(out) is not None:
        return "done"
    if isinstance(_read_json(out / UPSTREAM_DONE), dict) and (out / "final_results.txt").is_file():
        return "trained"
    return "train"


PROBE = r"""
import json, sys, torch
c = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
cfg = c.get("config") or {}
t, d, m = cfg.get("training") or {}, cfg.get("data") or {}, cfg.get("model") or {}
print(json.dumps({"epoch": int(c["epoch"]), "patience_counter": int(c.get("patience_counter", 0)),
                  "best_val_epoch": int(c.get("best_val_epoch", 0)), "patience": int(t["patience"]),
                  "num_epochs": int(t["num_epochs"]), "seed": cfg.get("seed"), "train_pct": d.get("train_pct"),
                  "criss_cross_checkpoint": m.get("criss_cross_checkpoint")}))
"""


def probe_checkpoint(path: Path) -> dict | None:
    """Load upstream's checkpoint_latest.pt in the MEG-XL env, on CPU with no card visible, and return its training
    state; None if it does not load (a file cut off mid-save is not a valid zip and torch.load fails)."""
    r = subprocess.run([str(xl_python()), "-I", "-c", PROBE, str(path)], capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0:
        print(f"probe of {path} failed: {r.stderr.strip()[-500:]}", flush=True)
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def resume_plan(out: Path, seed: int, pct: float, ckpt_name: str, probe=None) -> dict:
    """How to (re)start a seed that has no upstream.done: {"mode": "fresh" | "resume", "reason", ...}.

    Resume only from a consistent state (module docstring). Upstream, in an epoch that improves validation, saves
    checkpoint_best.pt and the best-epoch npz files first and checkpoint_latest.pt last; so a best-epoch file newer
    than checkpoint_latest.pt means the cut came in between, and the two would disagree. "epochs" is set when
    training had already ended (early stopping reached or last epoch done): training.num_epochs = the next epoch, so
    upstream trains nothing more and only writes final_results.txt."""
    latest = out / LATEST
    if not latest.is_file():
        return {"mode": "fresh", "reason": f"no {LATEST}"}
    missing = [f for f in BEST_REQUIRED if not (out / f).is_file()]
    if missing:
        return {"mode": "fresh", "reason": f"best-epoch outputs missing: {', '.join(missing)}"}
    t = latest.stat().st_mtime_ns
    newer = [f for f in BEST_FILES if (out / f).is_file() and (out / f).stat().st_mtime_ns > t]
    if newer:
        return {"mode": "fresh", "reason": f"cut off while saving a new best epoch ({', '.join(newer)} newer than "
                                           f"{LATEST})"}
    info = (probe or probe_checkpoint)(latest)
    if not info:
        return {"mode": "fresh", "reason": f"{LATEST} does not load (cut off while being written?)"}
    got_ckpt = Path(str(info.get("criss_cross_checkpoint"))).name
    if info.get("seed") != seed or info.get("train_pct") is None or abs(float(info["train_pct"]) - pct) > 1e-9 \
            or got_ckpt != ckpt_name:
        raise SystemExit(f"{latest} belongs to seed {info.get('seed')}, train_pct {info.get('train_pct')}, "
                         f"{got_ckpt}, not seed {seed}, train_pct {pct}, {ckpt_name}: refusing to resume from it")
    nxt = int(info["epoch"]) + 1
    finished = int(info["patience_counter"]) >= int(info["patience"]) or nxt >= int(info["num_epochs"])
    return {"mode": "resume", "checkpoint": str(latest), "next_epoch": nxt, "finished": finished,
            "epochs": nxt if finished else None, "best_val_epoch": info.get("best_val_epoch"),
            "reason": (f"epoch {nxt} of {info['num_epochs']} done, patience {info['patience_counter']}/"
                       f"{info['patience']}" + ("; training had ended, writing final_results only" if finished
                                                 else ""))}


def fresh_start(out: Path) -> list[str]:
    """Remove the stale upstream outputs of an attempt that cannot be resumed, so that nothing of it is ever taken
    for this attempt's output (or resumed from later); the old log is kept as log.attempt<k>."""
    removed = [n for n in STALE if (out / n).exists()]
    for n in removed:
        (out / n).unlink()
    log = out / "log"
    if log.exists():
        k = 1
        while (out / f"log.attempt{k}").exists():
            k += 1
        log.rename(out / f"log.attempt{k}")
    return removed


def log_attempt(out: Path, entry: dict) -> None:
    with open(out / ATTEMPTS, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_attempts(out: Path) -> list[dict]:
    """Every attempt at this seed, oldest first (a line cut off by a preemption is skipped)."""
    p = out / ATTEMPTS
    if not p.exists():
        return []
    rows = []
    for line in p.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def ensure_manifest(raw: Path, want: dict, create: bool = True) -> dict | None:
    """run.json pins what every invocation of the run must share (pretrained checkpoint, smoke). The first invocation
    creates it atomically (hard link of a complete temporary file, so parallel invocations cannot both create it);
    later ones, and the aggregate pass, refuse on a mismatch."""
    path = raw / MANIFEST
    if create and not path.exists():
        tmp = raw / f".{MANIFEST}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(want, indent=1))
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        except OSError:  # a filesystem without hard links
            if not path.exists():
                os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    have = _read_json(path)
    if have is None:
        return None
    diff = {k: {"run": have.get(k), "now": v} for k, v in want.items() if have.get(k) != v}
    if diff:
        raise SystemExit(f"run {raw.name} was started with other settings: {diff} ({path}); pass the run's own "
                         f"--checkpoint / --smoke")
    return have


def lock_seed(out: Path):
    """An exclusive, non-blocking flock on <seed dir>/lock for as long as the returned file is open, so two GPU
    invocations given the same seed cannot train into one directory. The kernel drops the lock when the process
    dies, so a preempted run never leaves a stale lock behind."""
    import fcntl
    f = open(out / "lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        raise SystemExit(f"{out.name} is being trained by another process (lock {out / 'lock'} held)")
    return f


def caches_ready(cache: Path) -> list[str]:
    """Problems that keep a partial (one-seed) invocation from starting: upstream fills the preprocessing and T5
    caches on a miss, and three runs filling them at once would write the same files. Run --stage prepare first."""
    problems = []
    if not (cache / "preproc").is_dir() or not any((cache / "preproc").rglob("*.h5")):
        problems.append(f"no preprocessed H5 under {cache / 'preproc'}")
    if not (cache / "t5").is_dir() or not any((cache / "t5").rglob("*.pt")):
        problems.append(f"no T5 embedding cache under {cache / 't5'}")
    return problems


def finish_seed(out: Path, pct: float, seed: int, n_perm: int) -> dict:
    """Summarise a seed upstream finished (CPU: reads the saved outputs) and mark it done (seed_summary.json)."""
    done = _read_json(out / UPSTREAM_DONE) or {}
    r = summarise_run(out, seed_rng(pct, seed), n_perm)
    attempts = [{k: v for k, v in a.items() if k != "host"} for a in read_attempts(out)]  # no machine names
    log = out / "log"
    r["split"] = split_stats(log.read_text()) if log.exists() else {}
    r.update({"train_pct": pct, "seed": seed, "secs": done.get("secs"),
              "secs_note": "wall time of the attempt that finished training (a resumed seed's earlier attempts "
                           "are in attempts)",
              "peak_cuda": peak_cuda(log) if log.exists() else None,
              "config": {k: done.get(k) for k in ("checkpoint", "grad_ckpt", "workers", "smoke")},
              "attempts": attempts, "resumed": any(a.get("mode") == "resume" for a in attempts),
              "readonly_guard": _read_json(out / "readonly_guard.json"),
              "summarised_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "complete": True})
    write_atomic(out / SEED_DONE, json.dumps(r, indent=1, default=str))
    return r


def collect_seeds(raw: Path, pcts: list[float], seeds: list[int], n_perm: int, checkpoint: str | None = None
                  ) -> tuple[dict, list[str]]:
    """Per-seed summaries of the run, and the (pct, seed) keys that are not finished. Seeds upstream finished but not
    yet summarised are summarised here (CPU recompute from saved outputs; nothing is trained)."""
    runs, missing = {}, []
    for pct in pcts:
        for s in seeds:
            key = seed_key(pct, s)
            out = raw / key
            st = seed_status(out)
            if st == "train":
                missing.append(key)
                continue
            r = load_seed_summary(out) if st == "done" else finish_seed(out, pct, s, n_perm)
            if "provenance" not in r:  # summarised under the old fixed tolerance: the same check, from its outputs
                if METRIC not in r or METRIC not in (r.get("upstream_final_results") or {}):
                    raise SystemExit(f"{out / SEED_DONE} has no recomputed or upstream {METRIC}")
                r["provenance"] = check_provenance(out, np.load(out / "best_test_predictions.npz")["word_label"])
            if r.get("seed") != s or abs(float(r.get("train_pct", -1)) - pct) > 1e-9:
                raise SystemExit(f"{out / SEED_DONE} is for seed {r.get('seed')}, train_pct {r.get('train_pct')}")
            ck = (r.get("config") or {}).get("checkpoint")
            if checkpoint is not None and ck is not None and ck != checkpoint:
                raise SystemExit(f"{key} was trained from {ck}.ckpt, not {checkpoint}.ckpt")
            runs[key] = r
    return runs, missing


def condition_summary(runs: dict, pcts: list[float], seeds: list[int]) -> dict:
    summary = {}
    for pct in pcts:
        per = [runs[seed_key(pct, s)] for s in seeds]
        v = np.array([r[METRIC] for r in per])
        summary[condition(pct)] = {
            "train_pct": pct, METRIC: float(v.mean()),
            f"{METRIC}_seed_sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            f"{METRIC}_seed_sem": float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
            "chance": K / RETRIEVAL,
            "label_permutation_null_mean": float(np.mean([r["label_permutation_null"]["mean"] for r in per])),
            "label_permutation_null_p_max": max(r["label_permutation_null"]["p"] for r in per),
            "random_noise_input_mean": float(np.mean([r.get("random_noise_input", {}).get(METRIC, np.nan)
                                                      for r in per]))}
    return summary


def comparison_rows(summary: dict, path: Path | None = None) -> list[dict]:
    import csv
    rows = []
    with open(path or REPO / "pipeline" / "published" / "targets.csv") as f:
        for t in csv.DictReader(f):
            if t["family"] != FAMILY or t["method"] != METHOD or t["condition"] not in summary:
                continue
            m, pub = summary[t["condition"]][t["metric_key"]], float(t["value"])
            rows.append({"target_id": t["target_id"], "condition": t["condition"], "metric": t["metric_key"],
                         "split_unit": t["split_unit"], "published": pub, "measured": round(m, 4),
                         "gap_points": round(100 * (m - pub), 2),
                         "meets_criterion": abs(100 * (m - pub)) <= TOL_POINTS, "source": t["source"]})
    return rows


def write_run_record(run_id: str, raw: Path, runs: dict, pcts: list[float], seeds: list[int], smoke: bool,
                     checkpoint: str, device: str, gpu: dict | None, wall_secs: int) -> tuple[Path, dict, list]:
    """The run's one record (synaptext/records.py), from the finished seeds. Comparison rows only for the full seed
    set: the criterion is the mean over SEEDS."""
    summary = condition_summary(runs, pcts, seeds)
    full = not smoke and sorted(seeds) == sorted(SEEDS)
    rows = comparison_rows(summary) if full else []
    cfgs = [r.get("config") or {} for r in runs.values()]
    workers = ", ".join(sorted({str(c.get("workers")) for c in cfgs}))
    gc = ", ".join(sorted({"on" if c.get("grad_ckpt") else "off" for c in cfgs}))
    guards = [r.get("readonly_guard") or {} for r in runs.values()]
    resumed = sorted(k for k, r in runs.items() if r.get("resumed"))
    path = write_record(FAMILY, METHOD, run_id, {
        "dataset": "LibriBrain 2025, HF pnpl/LibriBrain@5a7c332 (serialised H5 + events), $SYNAPTEXT_DATA/libribrain",
        "upstream": UPSTREAM, "models": MODELS, "checkpoint": f"{checkpoint}.ckpt", "patches": ["megxl_resume_rope.diff"],
        "config": f"configs/{CONFIG}.yaml (paths substituted; random_noise_test on; workers {workers}; "
                  f"gradient checkpointing {gc}" + ("; SMOKE: train_pct 0.01, 1 epoch" if smoke else "") + ")",
        "metric": "balanced top-10 accuracy among the 50 most frequent words (test split, best validation epoch)",
        "split_units": {"test": "segment: 150 s / 50-word segments, 80/10/10 by a seed-salted hash of the segment text",
                        "val": "same"},
        "n_participants": 1, "subjects": ["sub-0"], "seeds": seeds, "n_seeds": len(seeds), "train_pct": pcts,
        "device": "cuda", "record_written_on": device, "gpu": gpu, "smoke": smoke,
        "raw_dir": str(raw), "wall_secs": wall_secs,
        "seed_secs": {k: r.get("secs") for k, r in runs.items()},
        "resumed_seeds": resumed, "implementation_deviations": [RESUME_NOTE] if resumed else [],
        "upstream_evaluation_note": EVAL_NOTE,
        "readonly_guard": {"n_files": max((g.get("n_files", 0) for g in guards), default=0),
                           "changed": sorted({c for g in guards for c in g.get("changed", [])})},
        "summary": summary, "per_run": runs, "comparison": rows,
    })
    return path, summary, rows


# ---- one seed on the GPU ----

def train_seed(out: Path, cmd_for, tree: Path, env: dict, s: int, pct: float, args, gpu: dict | None) -> None:
    """Train one seed (fresh, or resumed from upstream's checkpoint) and write upstream.done. GPU only."""
    if args.device != "cuda":
        raise SystemExit(f"{out.name}: not finished, and training needs a GPU")
    plan = ({"mode": "fresh", "reason": "--no-epoch-resume"} if args.no_epoch_resume
            else resume_plan(out, s, pct, f"{args.checkpoint}.ckpt"))
    if plan["mode"] == "fresh" and args.resume_only and (out / ATTEMPTS).exists():
        raise SystemExit(f"{out.name}: --resume-only: refusing to restart from epoch 0 ({plan['reason']}); "
                         f"{out / ATTEMPTS} records an earlier attempt. Nothing was removed")
    if plan["mode"] == "fresh":
        removed = fresh_start(out)
        if removed:
            print(f"{out.name}: restarting from epoch 0 ({plan['reason']}); removed {removed}", flush=True)
    else:
        print(f"{out.name}: resuming from {LATEST} ({plan['reason']})", flush=True)
    normal = 0 if args.stage == "prepare" else 1 if args.smoke else None
    epochs = plan.get("epochs") if plan["mode"] == "resume" and plan.get("epochs") is not None else normal
    cmd = cmd_for(epochs, Path(plan["checkpoint"]) if plan["mode"] == "resume" else None)
    log_attempt(out, {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": plan["mode"],
                      "reason": plan["reason"], "next_epoch": plan.get("next_epoch", 0),
                      "pid": os.getpid(), "gpu": gpu,
                      "bench_job": os.environ.get("SYNAPTEXT_JOB_ID"), "grad_ckpt": args.grad_ckpt,
                      "workers": args.workers})
    print(f"{out.name}: {' '.join(cmd)}", flush=True)
    before, ts, rc = snapshot(tree), time.time(), None
    try:
        with open(out / "log", "a") as log:  # a resumed attempt appends to the log of the attempts it continues
            log.write(f"\n=== run_megxl attempt: {plan['mode']} ({plan['reason']}) "
                      f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} ===\n")
            log.flush()
            rc = subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        after = snapshot(tree)
        changed = sorted(k for k in before if after.get(k) != before[k])
        write_atomic(out / "readonly_guard.json", json.dumps({"n_files": len(before), "changed": changed}, indent=1))
    if changed:
        print(f"READ-ONLY GUARD: {len(changed)} files of the shared copy changed: {changed[:5]}", flush=True)
        raise SystemExit(2)
    if rc != 0:
        raise SystemExit(f"{out.name}: upstream exited {rc}; see {out / 'log'}")
    if METRIC not in read_final_results(out / "final_results.txt"):
        raise SystemExit(f"{out.name}: upstream exited 0 without {METRIC} in final_results.txt")
    write_atomic(out / UPSTREAM_DONE, json.dumps({
        "secs": round(time.time() - ts), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": plan["mode"], "checkpoint": args.checkpoint, "grad_ckpt": args.grad_ckpt, "workers": args.workers,
        "smoke": args.smoke}, indent=1))


def aggregate(args, seeds: list[int], pcts: list[float]) -> None:
    """--device cpu --resume <run_id>: read the finished seeds, write the record. Starts no upstream process."""
    t0 = time.time()
    raw = runs_root() / FAMILY / METHOD / args.resume
    if not raw.is_dir():
        raise SystemExit(f"no run directory {raw}: --resume takes the run_id of an existing run")
    ensure_manifest(raw, {"checkpoint": args.checkpoint, "smoke": args.smoke}, create=False)
    runs, missing = collect_seeds(raw, pcts, seeds, args.perm, args.checkpoint)
    if missing:
        raise SystemExit(f"refusing to aggregate run {args.resume}: {len(missing)} of {len(pcts) * len(seeds)} "
                         f"seed run(s) not finished: {', '.join(missing)}. Train each on a GPU with "
                         f"--device cuda --seeds <seed> --resume {args.resume}")
    path, summary, rows = write_run_record(args.resume, raw, runs, pcts, seeds, args.smoke, args.checkpoint, "cpu",
                                           None, round(time.time() - t0))
    print(json.dumps(summary, indent=1))
    print(json.dumps(rows, indent=1))
    print(f"record: {path}  (aggregate of {len(runs)} seed run(s), {time.time() - t0:.0f}s)")


def plan_only(args, seeds: list[int], pcts: list[float]) -> int:
    """--plan: print what a train invocation would do with each seed of run --resume, and do none of it: no GPU, no
    upstream process, no file written or removed (the probe loads checkpoint_latest.pt on CPU in the MEG-XL env).
    Returns 0 when every seed is finished or would continue from its checkpoint, 3 when one would start from epoch 0.
    A step script runs it before the seeds start, so the job log shows where each seed continues."""
    raw = runs_root() / FAMILY / METHOD / args.resume
    if not raw.is_dir():
        raise SystemExit(f"no run directory {raw}: --plan takes the run_id of an existing run")
    rc = 0
    for pct in pcts:
        for s in seeds:
            out = raw / seed_key(pct, s)
            status = seed_status(out)
            if status != "train":
                print(f"{out.name}: {status} (upstream finished: nothing to train)", flush=True)
                continue
            plan = resume_plan(out, s, pct, f"{args.checkpoint}.ckpt")
            if plan["mode"] == "resume":
                print(f"{out.name}: resuming from {LATEST} ({plan['reason']}); {plan['checkpoint']}", flush=True)
            else:
                print(f"{out.name}: would restart from epoch 0 ({plan['reason']})", flush=True)
                rc = 3
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prepare", "train"], default="train")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)),
                    help="comma list (upstream config seed is 42); one seed per invocation with a shared --resume "
                         "<run_id> runs the seeds side by side on several cards")
    ap.add_argument("--train-pct", default="1.0", help="comma list of data.train_pct values (100%% column: 1.0)")
    ap.add_argument("--checkpoint", choices=["meg-xl-med", "meg-xl-med-v2"], default="meg-xl-med")
    ap.add_argument("--grad-ckpt", action="store_true", help="model.use_gradient_checkpointing=true (less memory)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--gpu", type=int, default=None, help="card index when launched without bench")
    ap.add_argument("--workers", type=int, default=3, help="DataLoader workers (upstream YAML: 6)")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--resume", default=None,
                    help="run_id to continue or share: finished seeds are skipped, a cut-off seed continues from "
                         "upstream's epoch checkpoint; with --device cpu, the aggregate pass (no training)")
    ap.add_argument("--no-epoch-resume", action="store_true",
                    help="restart a cut-off seed from epoch 0 instead of upstream's checkpoint_latest.pt")
    ap.add_argument("--resume-only", action="store_true",
                    help="never restart a seed from epoch 0 once it has an earlier attempt: exit instead, removing "
                         "nothing (a resubmission that must continue its checkpoints)")
    ap.add_argument("--plan", action="store_true",
                    help="with --resume: print each seed's resume plan and exit (0: all finished or resuming, 3: one "
                         "would start from epoch 0); trains nothing, changes no file")
    ap.add_argument("--smoke", action="store_true", help="train_pct 0.01, 1 epoch, first seed only; tagged smoke")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    if args.resume_only and args.no_epoch_resume:
        raise SystemExit("--resume-only and --no-epoch-resume contradict each other")
    if args.plan and args.resume is None:
        raise SystemExit("--plan needs --resume <run_id>")
    if args.resume is not None and not RUN_ID_RE.match(args.resume):
        raise SystemExit(f"--resume {args.resume!r} is not a run_id (<UTC %Y%m%dT%H%M%SZ>-<tag>)")
    if args.resume is not None and args.stage == "prepare":
        raise SystemExit("--resume is for the train stage and the aggregate pass, not --stage prepare")
    if args.plan:
        raise SystemExit(plan_only(args, [int(s) for s in args.seeds.split(",")],
                                   [float(p) for p in args.train_pct.split(",")]))
    from synaptext import gpu as guard

    grant = guard.bench_grant()
    took_gpu, gpu = False, None
    if grant is not None:
        args.device = guard.bench_device(args.device, args.gpu, grant)
        gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"],
               "mem_cap_mib": os.environ.get("SYNAPTEXT_GPU_MEM_MIB")}
    elif args.device == "cuda":
        if args.gpu is None:
            raise SystemExit("--device cuda needs --gpu <index> (or launch with `synaptext run`)")
        gpu = guard.acquire(args.gpu)
        took_gpu = True

    seeds = [int(s) for s in args.seeds.split(",")]
    pcts = [float(p) for p in args.train_pct.split(",")]
    if args.smoke:
        seeds, pcts = seeds[:1], [0.01]
    if args.stage == "prepare":
        seeds, pcts = seeds[:1], pcts[:1]
    if args.device == "cpu" and args.stage == "train" and args.resume is not None:
        return aggregate(args, seeds, pcts)  # reads saved outputs only; no upstream process, no model
    os.environ.update(cpu_stage_env(args.device, args.stage))  # --device cpu: --stage prepare only

    run_id = args.resume or new_run_id(args.tag or ("megxl-prepare" if args.stage == "prepare" else
                                                    "megxl-smoke" if args.smoke else "megxl"))
    if args.smoke and args.resume is None and not run_id.endswith("-smoke"):
        run_id += "-smoke"
    whole = args.smoke or sorted(seeds) == sorted(SEEDS)  # this invocation covers the run's seeds: it writes the record
    raw = runs_root() / FAMILY / METHOD / run_id
    cache = runs_root() / FAMILY / "megxl_cache"  # shared by runs: preprocessed H5 (50 Hz) and T5 embeddings
    tree, up = data_root() / "libribrain", upstream_dir()
    ckpt = checkpoint_path(args.checkpoint)
    tokenizer = up / "brainstorm" / "neuro_tokenizers" / "biocodec_ckpt.pt"
    for p in (xl_python(), ckpt, tokenizer, tree / "serialized", tree / SENSORS):
        if not p.exists():
            raise SystemExit(f"missing {p}: run E4.0, then `bash families/listening_meg/setup.sh env E4.3` and "
                             f"`setup.sh prepare E4.3` (serialized links, meg_sensors_information.json) first")
    if args.stage == "train" and not whole and caches_ready(cache):
        raise SystemExit(f"one-seed invocations share the caches: {'; '.join(caches_ready(cache))}. Run "
                         f"`python -m families.listening_meg.run_megxl --stage prepare --device cpu` first")
    raw.mkdir(parents=True, exist_ok=True)
    if args.stage == "train":
        ensure_manifest(raw, {"checkpoint": args.checkpoint, "smoke": args.smoke})
    pid_file = raw / ("pid" if args.stage == "prepare" or whole else "pid." + "_".join(f"s{s}" for s in seeds))
    pid_file.write_text(str(os.getpid()))
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{up}", "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1",
           "HF_HOME": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "hf"), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "MNE_FORCE_SERIAL": "true",
           "SYNAPTEXT_H5_WRITABLE": os.pathsep.join([str(cache), str(raw)]),  # upstream's caches; the copy stays read-only
           "MPLCONFIGDIR": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "mpl")}
    if took_gpu:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        how = "shared, under the share gate" if gpu.get("shared") else "idle"
        guard.note(f"took GPU {args.gpu} ({how}) for MEG-XL word retrieval (listening_meg, run {run_id}, seeds "
                   f"{seeds}); expected peak {os.environ.get('SYNAPTEXT_GPU_MEM_MIB') or 'not set'} MiB; pid file "
                   f"{pid_file}; one-shot, no restart")
    t0 = time.time()
    runs, changed = {}, []
    try:
        for pct in pcts:
            for s in seeds:
                key = seed_key(pct, s)
                out = raw / key
                out.mkdir(exist_ok=True)

                def cmd_for(epochs, resume_ckpt, s=s, pct=pct, out=out):
                    return [str(xl_python()), "-m", "families.listening_meg.hpo_launch",
                            str(up / "brainstorm" / "evaluate_criss_cross_word_classification.py"),
                            *overrides(tree, out, cache, ckpt, tokenizer, s, pct, args.device, args.workers,
                                       args.grad_ckpt, epochs, resume_ckpt)]

                if args.stage == "prepare":
                    cmd = cmd_for(0, None)
                    ts = time.time()
                    print(f"{key}: {' '.join(cmd)}", flush=True)
                    before = snapshot(tree)
                    try:
                        with open(out / "log", "w") as log:
                            rc = subprocess.run(cmd, cwd=out, env=env, stdout=log,
                                                stderr=subprocess.STDOUT).returncode
                    finally:
                        after = snapshot(tree)
                        changed = sorted(k for k in before if after.get(k) != before[k])
                        (raw / "readonly_guard.json").write_text(json.dumps({"n_files": len(before),
                                                                             "changed": changed}, indent=1))
                    if changed:
                        print(f"READ-ONLY GUARD: {len(changed)} files of the shared copy changed: {changed[:5]}",
                              flush=True)
                        raise SystemExit(2)
                    if rc != 0:
                        raise SystemExit(f"{key}: upstream exited {rc}; see {out / 'log'}")
                    prep = {"stage": "prepare", "seed": s, "train_pct": pct, "secs": round(time.time() - ts),
                            "split": split_stats((out / "log").read_text()), "cache": str(cache)}
                    (raw / "prepare.json").write_text(json.dumps(prep, indent=1))
                    print(f"prepare: {json.dumps(prep)}", flush=True)
                    continue

                with lock_seed(out):
                    status = seed_status(out)
                    if status == "done":
                        runs[key] = load_seed_summary(out)
                        print(f"{key}: finished earlier, skipped ({out / SEED_DONE})", flush=True)
                        continue
                    if status == "train":
                        train_seed(out, cmd_for, tree, env, s, pct, args, gpu)
                    r = runs[key] = finish_seed(out, pct, s, args.perm)
                print(f"{key}: {METRIC} {r[METRIC]:.4f}; label-permutation null "
                      f"{r['label_permutation_null']['mean']:.4f} (p {r['label_permutation_null']['p']:.4f}); noise input "
                      f"{r.get('random_noise_input', {}).get(METRIC, float('nan')):.4f}; peak {r['peak_cuda']}"
                      f"{'; resumed' if r['resumed'] else ''}", flush=True)
    finally:
        if took_gpu:
            guard.note(f"released GPU {args.gpu} (MEG-XL run {run_id}, seeds {seeds}, ended)")
    if args.stage == "prepare":
        print(f"prepare done ({time.time() - t0:.0f}s); raw dir {raw}")
        return
    if not whole:
        print(f"seed(s) {seeds} of run {run_id} finished ({time.time() - t0:.0f}s). When every seed of {list(SEEDS)} "
              f"is finished, write the record with: python -m families.listening_meg.run_megxl --device cpu "
              f"--resume {run_id} --train-pct {args.train_pct} --checkpoint {args.checkpoint}")
        return
    path, summary, rows = write_run_record(run_id, raw, runs, pcts, seeds, args.smoke, args.checkpoint, args.device,
                                           gpu, round(time.time() - t0))
    print(json.dumps(summary, indent=1))
    print(json.dumps(rows, indent=1))
    print(f"record: {path}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
