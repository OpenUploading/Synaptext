"""E4.13-E4.15: open-vocabulary MEG decoding on the MEG-MASC story split (families/listening_meg/SPEC.md,
"Open-vocabulary decoding on the MAD story split"; OpenUploading/Synaptext#27 part 4). E4.13 and E4.14 have run
(SPEC section 11); E4.15 waits for a Hugging Face token (SPEC section 10).

Each method is the authors' code at the commit upstream.lock pins, with its patches (patches/series), run in its
own env; this module (core env) sets up the inputs, launches upstream, and scores what upstream wrote:

  neuspeech  E4.13  NeuSpeech/NeuSpeech1 (Yang et al. 2024, arXiv 2403.01748), env listening_meg_whisper.
             Unit: one MEG-MASC sequence (a sentence or an inserted word list), cut at its gold word onsets.
  mad        E4.14  NeuSpeech/MAD-MEG2text (Yang et al., arXiv 2406.01512v2), env listening_meg_whisper.
             Unit: a fixed window of MEG (the code: 3 s, 1 s +- 0.5 s stride), labelled by whisperX on the audio.
  beamfill   E4.15  neural-processing-lab/unlocking-b2t (arXiv 2505.13446), env listening_meg_ub2t.
             Unit: 64 consecutive words at their gold onsets; out-of-vocabulary positions given (protocol
             "oov-given") or predicted by upstream's XGBoost (protocol "oov-predicted"), kept apart.

Stages (pipeline/pipelines/megmasc_openvocab.toml runs them; GPU stages go through `synaptext run`):
  asr        mad only, GPU: upstream's whisperX labels of the story audio.
  prepare    CPU (cpu_rule.py): upstream's preprocessing, then the story split of its sample list
             (megmasc_story_split.split_jsonl), or for beamfill its dataset config. Trains nothing.
  train      GPU, one seed per invocation: upstream's training command as its README / script gives it, with --seed.
             beamfill trains and tests in one upstream call, as its train.py does.
  eval       GPU, one seed: upstream's evaluation on the test story, real input and noise input (beamfill: noise
             input, and the oov-predicted protocol, both from the trained checkpoint).
  aggregate  CPU: reads every seed's saved test texts, scores them with openvocab_scores (one tokenizer, one unit
             definition per method, the two text controls), and writes the record.
  all        every stage above in order, in this process (`synaptext run E4.1x` on one card).

    python -m families.listening_meg.run_megmasc_openvocab --method mad --stage prepare --device cpu
    python -m families.listening_meg.run_megmasc_openvocab --method mad --stage train --seeds 42 --resume <run_id>
    python -m families.listening_meg.run_megmasc_openvocab --method mad --dry-run      # print every command, run none
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from families.listening_meg import megmasc_story_split as split
from families.listening_meg import openvocab_scores as sc
from families.listening_meg.cpu_rule import cpu_stage_env

REPO = Path(__file__).resolve().parents[2]
FAMILY = "listening_meg"
SEEDS = (42, 43, 44)   # 42: the Hugging Face Trainer's and unlocking-b2t's default seed
RUN_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[\w.-]+$")
STAGES = ("asr", "prepare", "train", "eval", "aggregate", "all")

METHODS = {
    "neuspeech": {
        "experiment": "E4.13", "method": "neuspeech_megmasc_story", "env": "listening_meg_whisper",
        "clone": "NeuSpeech__NeuSpeech1", "upstream": "NeuSpeech/NeuSpeech1@81580dc44d4dc0c3d3204296565948417eb1a3c3",
        "patches": ["neuspeech1_01_paths_seed.diff", "neuspeech1_02_missing_imports.diff", "neuspeech1_03_eval_language.diff"],
        "unit": "one MEG-MASC sequence (sentence or inserted word list), MEG cut from its first to its last gold word "
                "onset (upstream process_dataset/gwilliams2023_process.py); 200 Hz, 1-58 Hz",
        "test_time_information": ["gold sequence boundaries (start and end from the word onsets)"],
    },
    "mad": {
        "experiment": "E4.14", "method": "mad_megmasc_story", "env": "listening_meg_whisper",
        "clone": "NeuSpeech__MAD-MEG2text", "upstream": "NeuSpeech/MAD-MEG2text@aec547d3eeb0994ac482061524ef448d64b2ace3",
        "patches": ["mad_01_paths_seed.diff", "mad_02_output_root.diff", "mad_03_encoder_mel_length.diff"],
        "unit": "a fixed window of MEG (upstream code: 3 s, stride 1 s +- 0.5 s; 120 Hz, 1-58 Hz), labelled with the "
                "words whisperX large-v2 places in the window's audio",
        "test_time_information": ["fixed windows only: no word boundaries, word count or out-of-vocabulary positions"],
    },
    "beamfill": {
        "experiment": "E4.15", "method": "beamfill_megmasc_story", "env": "listening_meg_ub2t",
        "clone": "neural-processing-lab__unlocking-b2t",
        "upstream": "neural-processing-lab/unlocking-b2t@175d8a732d76a7f4324dd2c9657862371803406a",
        "patches": ["unlocking_b2t_01_configs_outputs.diff", "unlocking_b2t_02_pinned_vocabulary.diff"],
        "unit": "64 consecutive word events (non-overlapping at test), one MEG window per word at its gold onset "
                "(-0.5 to 2.5 s; 50 Hz, 0.1-40 Hz)",
        "test_time_information": ["gold word onsets", "the word count of each unit (64)",
                                  "oov-given: which positions are out of the 250-word vocabulary; oov-predicted: "
                                  "upstream's XGBoost predicts them"],
    },
}

# The commands, as upstream gives them (NeuSpeech README "train the gwilliams dataset"; MAD
# commands/MAIN_exp/exp_main.sh; unlocking-b2t README), with the bench's paths, --seed and nothing else changed,
# except NeuSpeech's early stopping (patch neuspeech1_01; its paper's section 4, absent from its code) and 8 DataLoader
# workers per seed instead of upstream's 16, so that nine seeds share the node's 96 cores (a stated setup difference;
# workers change no data order).
NEUSPEECH_TRAIN = ["--per_device_train_batch_size=64", "--per_device_eval_batch_size=64", "--eval_steps=1000",
                   "--save_steps=1000", "--learning_rate=1e-3", "--fp16=True", "--num_train_epochs=500",
                   "--warmup_steps=500", "--max_audio_len=30", "--use_8bit=False", "--num_workers=8", "--modal=eeg",
                   "--eeg_ch=208", "--sampling_rate=200", "--orig_sample_rate=200", "--base_model=openai/whisper-base",
                   "--augment_config_path=configs/augmentation1.json", "--local_files_only=False",
                   "--language=English", "--device=cuda", "--early_stopping_patience=5", "--save_total_limit=7"]
NEUSPEECH_EVAL = ["--model_path=openai/whisper-base", "--modal=eeg", "--sampling_rate=200", "--eeg_ch=208",
                  "--batch_size=4", "--num_workers=4", "--language=English", "--timestamps=False",
                  "--local_files_only=False"]
MAD_TRAIN = ["--per_device_train_batch_size=32", "--per_device_eval_batch_size=32", "--mmd_bm=0.1", "--mmd=0.1",
             "--eval_steps=1000", "--save_steps=1000", "--trainable_brainmodule=True", "--use_adalora=False",
             "--learning_rate=3e-4", "--fp16=True", "--timestamps=False", "--num_train_epochs=5", "--warmup_steps=5",
             "--max_audio_len=30", "--use_8bit=False", "--num_workers=8", "--modal=eeg", "--eeg_ch=208",
             "--sampling_rate=100", "--orig_sample_rate=100", "--base_model=openai/whisper-base",
             "--augment_config_path=None", "--local_files_only=True", "--language=English", "--device=cuda"]
MAD_EVAL = ["--modal=eeg", "--sampling_rate=100", "--eeg_ch=208", "--batch_size=4", "--num_workers=4",
            "--language=English", "--timestamps=False", "--local_files_only=True", "--teacher_forcing=False",
            "--post_processing=True"]
BEAMFILL = ["--vocab_size", "250", "--dset", "gwilliams2022_yang", "--post_proc", "--no_llm_api", "--num_workers", "8"]
UB2T_DSET = "gwilliams2022_yang"

# Which hypothesis of each method's output is scored as the method (the rest are kept in the record).
HYP = {"neuspeech": ("label", "pred"), "mad": ("label", "pred"), "beamfill": ("true", "beam_filled")}


# ---- paths --------------------------------------------------------------------------------------------------------

def runs_dir() -> Path:
    from synaptext.paths import runs_root
    return runs_root() / FAMILY / "megmasc_openvocab"


def bids_root() -> Path:
    from synaptext.paths import data_root
    return data_root() / "gwilliams2022" / "download"


def workspace() -> Path:
    from synaptext.paths import workspace_root
    return workspace_root()


def clone_dir(method: str) -> Path:
    return workspace() / "upstream" / "_patched" / METHODS[method]["clone"]


def env_python(method: str) -> Path:
    return workspace() / "envs" / METHODS[method]["env"] / "bin" / "python"


def method_dir(method: str) -> Path:
    return runs_dir() / method


def seed_dir(method: str, run_id: str, seed: int) -> Path:
    return method_dir(method) / run_id / f"seed{seed}"


def split_dir(method: str) -> Path:
    return method_dir(method) / "split"


# ---- commands -----------------------------------------------------------------------------------------------------

def base_env(method: str) -> dict:
    ws = workspace()
    return {**os.environ, "PYTHONPATH": str(clone_dir(method)), "PYTHONUNBUFFERED": "1",
            "HF_HOME": str(ws / "cache" / "hf"), "WANDB_MODE": "offline", "WANDB_DIR": str(method_dir(method)),
            "NLTK_DATA": str(ws / "cache" / "nltk"), "MPLCONFIGDIR": str(ws / "cache" / "mpl"),
            # whisperX reads its VAD model from $TORCH_HOME (setup_openvocab.sh puts the checked file there)
            "TORCH_HOME": str(ws / "cache" / "torch"),
            "MEGMASC_BIDS": str(bids_root())}


def asr_cmd(method: str) -> list[dict]:
    if method != "mad":
        return []
    pre = method_dir("mad") / "preprocess"
    return [{"cwd": clone_dir("mad"), "env": {},
             "argv": [str(env_python("mad")), "process_dataset/asr_pipeline.py",
                      f"--input_dir={bids_root() / 'stimuli' / 'audio'}", f"--output_dir={pre / 'audio'}"]}]


def prepare_cmds(method: str) -> list[dict]:
    pre = method_dir(method) / "preprocess"
    if method == "neuspeech":
        return [{"cwd": clone_dir(method), "env": {"NEUSPEECH_PREPROCESS_ROOT": str(pre)},
                 "argv": [str(env_python(method)), "process_dataset/gwilliams2023_process.py"]}]
    if method == "mad":
        return [{"cwd": clone_dir(method), "env": {"MAD_PREPROCESS_ROOT": str(pre)},
                 "argv": [str(env_python(method)), "process_dataset/gwilliams2023_process.py"]}]
    return []   # beamfill: upstream preprocesses into its cache on the first training call (write_ub2t_config)


def latest_trainer_checkpoint(method: str, out: Path) -> Path | None:
    """After a preemption: the newest Hugging Face Trainer checkpoint of a NeuSpeech or MAD seed, which upstream's own
    --resume_from_checkpoint continues (optimizer, scheduler and step included). None for a fresh seed and for
    beamfill, whose train.py has no resume: a preempted beamfill seed trains again from the start."""
    pattern = {"neuspeech": "output/*/checkpoint-[0-9]*/trainer_state.json",
               "mad": "output_model/*/*/checkpoint-[0-9]*/trainer_state.json"}.get(method)
    cks = sorted((p.parent for p in out.glob(pattern)), key=_ckpt_step) if pattern else []
    return cks[-1] if cks else None


def train_cmd(method: str, run_id: str, seed: int) -> dict:
    out, sp = seed_dir(method, run_id, seed), split_dir(method)
    py = str(env_python(method))
    resume = latest_trainer_checkpoint(method, out)
    more = [f"--resume_from_checkpoint={resume}"] if resume else []
    if method == "neuspeech":
        return {"cwd": clone_dir(method), "env": {},
                "argv": [py, "finetune.py", *NEUSPEECH_TRAIN, f"--output_dir={out / 'output'}",
                         f"--train_data={sp / 'train.jsonl'}", f"--test_data={sp / 'val.jsonl'}", f"--seed={seed}",
                         *more]}
    if method == "mad":   # from the repository root, as exp_main.sh; outputs in out/output_model/<run name>/ (mad_02)
        return {"cwd": clone_dir(method), "env": {"MAD_OUTPUT_ROOT": str(out)},
                "argv": [py, "finetune.py", *MAD_TRAIN, f"--train_data={sp / 'train.jsonl'}",
                         f"--test_data={sp / 'val.jsonl'}", f"--additional_runname=seed{seed}", f"--seed={seed}",
                         *more]}
    return {"cwd": out / "oov-given", "env": {"UB2T_DATASET_CONFIGS": str(method_dir(method) / "dataset_configs.yaml")},
            "argv": [py, str(clone_dir(method) / "train.py"), *BEAMFILL, "--seed", str(seed)]}


def eval_cmds(method: str, run_id: str, seed: int, dry: bool = False) -> list[dict]:
    """Upstream's test passes of one trained seed: real input and noise input (and beamfill's oov-predicted)."""
    out, sp = seed_dir(method, run_id, seed), split_dir(method)
    py = str(env_python(method))
    if method == "neuspeech":
        ck = best_checkpoint_neuspeech(out, dry)
        base = [py, "evaluation.py", *NEUSPEECH_EVAL, f"--lora_model={ck}", f"--test_data={sp / 'test.jsonl'}"]
        return [{"cwd": clone_dir(method), "env": {}, "argv": base},
                {"cwd": clone_dir(method), "env": {}, "argv": base + ["--noise=True"]}]
    if method == "mad":
        ck = best_checkpoint_mad(out, dry)
        base = [py, "evaluation.py", *MAD_EVAL, f"--checkpoint_path={ck}/", f"--test_data={sp / 'test.jsonl'}"]
        return [{"cwd": clone_dir(method), "env": {}, "argv": base},
                {"cwd": clone_dir(method), "env": {}, "argv": base + ["--noise=True"]}]
    ck = best_checkpoint_beamfill(out, dry)
    env = {"UB2T_DATASET_CONFIGS": str(method_dir(method) / "dataset_configs.yaml")}
    train_py = str(clone_dir(method) / "train.py")
    return [{"cwd": out / "oov-given-noise", "env": env,
             "argv": [py, train_py, *BEAMFILL, "--seed", str(seed), "--test_ckpt", str(ck), "--random_noise_inputs"]},
            {"cwd": out / "oov-predicted", "env": env,
             "argv": [py, train_py, *BEAMFILL, "--seed", str(seed), "--test_ckpt", str(ck), "--predict_oov"]}]


# ---- checkpoints and outputs --------------------------------------------------------------------------------------

def _ckpt_step(p: Path) -> int:
    return int(p.name.rsplit("-", 1)[-1])


def best_checkpoint_neuspeech(out: Path, dry: bool = False) -> Path:
    """The saved checkpoint with the lowest validation loss (the lw1 story), from the Trainer's log history. NeuSpeech's
    README evaluates a checkpoint it names by hand; its paper keeps the best model on the evaluation loss."""
    cks = sorted(out.glob("output/*/checkpoint-[0-9]*"), key=_ckpt_step)
    if not cks:
        if dry:
            return out / "output" / "whisper-base" / "checkpoint-<best>"
        raise SystemExit(f"{out}: no checkpoint; train the seed first")
    hist = json.loads((cks[-1] / "trainer_state.json").read_text())["log_history"]
    losses = {h["step"]: h["eval_loss"] for h in hist if "eval_loss" in h}
    have = {_ckpt_step(c): c for c in cks}
    best = min((s for s in losses if s in have), key=lambda s: (losses[s], s), default=None)
    if best is None:
        raise SystemExit(f"{out}: no saved checkpoint has an evaluation loss")
    return have[best]


def best_checkpoint_mad(out: Path, dry: bool = False) -> Path:
    """MAD saves full_model.pth only when the validation loss is the lowest so far (utils/callback.py), so the newest
    checkpoint holding one is the best."""
    cks = sorted((p.parent for p in out.glob("output_model/*/*/checkpoint-[0-9]*/full_model.pth")), key=_ckpt_step)
    if not cks:
        if dry:
            return out / "output_model" / "<run name>" / "whisper-base" / "checkpoint-<best>"
        raise SystemExit(f"{out}: no checkpoint with full_model.pth; train the seed first")
    return cks[-1]


def best_checkpoint_beamfill(out: Path, dry: bool = False) -> Path:
    """Lightning's ModelCheckpoint keeps the best epoch on val_top10acc (save_top_k 1)."""
    cks = sorted((out / "oov-given" / "checkpoints").glob("*.ckpt"))
    if len(cks) != 1:
        if dry:
            return out / "oov-given" / "checkpoints" / "<best>.ckpt"
        raise SystemExit(f"{out}: expected one checkpoint in oov-given/checkpoints, found {len(cks)}")
    return cks[0]


def outputs(method: str, out: Path) -> dict:
    """{condition: path of upstream's saved test texts} for one seed."""
    found = {}
    if method == "neuspeech":
        ck = best_checkpoint_neuspeech(out)
        found = {"real": ck / "formal_test_resultsno_post_processing.jsonl",
                 "noise": ck / "formal_test_resultsno_post_processing_noise.jsonl"}
    elif method == "mad":
        ck = best_checkpoint_mad(out)
        real = glob.glob(str(ck / "results" / "*" / "orig_formal_test_resultspost_processing.jsonl"))
        noise = glob.glob(str(ck / "results" / "noise" / "*" / "orig_formal_test_resultspost_processing_noise.jsonl"))
        found = {"real": Path(real[0]) if len(real) == 1 else ck / "results/<run name>/(missing)",
                 "noise": Path(noise[0]) if len(noise) == 1 else ck / "results/noise/<run name>/(missing)"}
    else:
        found = {"real": out / "oov-given" / "test_predictions.jsonl",
                 "noise": out / "oov-given-noise" / "test_predictions.jsonl",
                 "oov_predicted": out / "oov-predicted" / "test_predictions.jsonl"}
    return found


# ---- prepare helpers ------------------------------------------------------------------------------------------------

def write_ub2t_config() -> Path:
    """unlocking-b2t's dataset config with the bench's BIDS root and a cache under $SYNAPTEXT_RUNS; every other key as
    upstream's data/dataset_configs.yaml. Its find_top_words recognises MEG-MASC by "gwilliams2022" in the root path."""
    import yaml
    cfg = yaml.safe_load((clone_dir("beamfill") / "data" / "dataset_configs.yaml").read_text())
    tasks = {r: tuple(cfg[UB2T_DSET][r]["tasks"]) for r in ("train", "val", "test")}
    split.check_task_split(tasks)
    root = str(bids_root())
    if "gwilliams2022" not in root:
        raise SystemExit(f"{root}: unlocking-b2t needs 'gwilliams2022' in the dataset root path")
    cfg[UB2T_DSET]["root"] = root
    cfg[UB2T_DSET]["cache"] = str(method_dir("beamfill") / "cache")
    out = method_dir("beamfill") / "dataset_configs.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


# The one events file Beam + fill's vocabulary is read from (patch unlocking_b2t_02): easy_money (task 2), a training
# story of the MAD split, in place of upstream's first glob() match, which directory order can make the test story.
VOCABULARY_FILE = "sub-01/ses-0/meg/sub-01_ses-0_task-2_events.tsv"


def upstream_vocabulary(bids: Path, size: int = 250) -> dict:
    """unlocking-b2t's vocabulary rule (data/dataset.find_top_words, data/utils.get_all_gwilliams_words,
    train_utils.construct_datasets) with its events file pinned by patch unlocking_b2t_02 to VOCABULARY_FILE, a
    training story: its word events, upper-cased; the `size` most frequent (ties in first-seen order); other words
    longer than two characters. Every method's random-words control uses it."""
    files = [str(bids / VOCABULARY_FILE)]
    if not Path(files[0]).is_file():
        raise SystemExit(f"no events file {bids / VOCABULARY_FILE}")
    words = []
    lines = Path(files[0]).read_text(encoding="utf-8-sig").splitlines()   # the OSF files begin with a BOM
    it = lines[0].split("\t").index("trial_type")
    for ln in lines[1:]:
        tt = ln.split("\t")[it] if len(ln.split("\t")) > it else ""
        if "'kind': 'word'" in tt:
            words.append(tt.split("'word': '")[-1].split("'")[0])
    words = [str(w).strip().upper() for w in words]
    freq: dict = defaultdict(int)
    for w in words:
        freq[w] += 1
    top = [w for w, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:size]]
    other = [w for w in set(words).difference(top) if len(w) > 2]
    return {"source_file": Path(files[0]).name, "top_words": top, "other_words": sorted(other)}


# ---- running upstream ---------------------------------------------------------------------------------------------

TAIL_LINES = 40
SECRET = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}")  # not inside a word: "task-Sherlock1_run-..." stays


def run_cmd(c: dict, log: Path, dry: bool) -> None:
    line = " ".join(c["argv"])
    env_note = " ".join(f"{k}={v}" for k, v in c["env"].items())
    print(f"[{'dry-run' if dry else 'run'}] (cd {c['cwd']} && {env_note + ' ' if env_note else ''}{line})", flush=True)
    if dry:
        return
    Path(c["cwd"]).mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line}\n")
        f.flush()
        rc = subprocess.run(c["argv"], cwd=c["cwd"], env={**c["_env"], **c["env"]}, stdout=f,
                            stderr=subprocess.STDOUT).returncode
    if rc != 0:
        # The upstream log never reaches the job's output; its end does, so a failed step says why it failed.
        # API-key-shaped tokens are masked: MAD's repository ships one for an augmentation client it never calls.
        tail = [SECRET.sub("sk-<redacted>", ln) for ln in log.read_text(errors="replace").splitlines()[-TAIL_LINES:]]
        print(f"----- last {len(tail)} lines of {log}", *tail, "-----", sep="\n", file=sys.stderr, flush=True)
        raise SystemExit(f"upstream exited {rc}: {line} (log {log})")


def need(paths: list[Path], hint: str) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}: {hint}")


# ---- aggregate ----------------------------------------------------------------------------------------------------

TOL_POINTS = 2.0   # pipeline/experiments.toml E4.13, E4.14 (BLEU-1 points on the 0-100 scale), fixed before the run


def upstream_metrics(method: str, jsonl: Path) -> dict | None:
    """The metrics upstream's own evaluation.py computed and saved beside its texts (NeuSpeech and MAD write
    <basename>.json; MAD's BLEU is torchmetrics BLEUScore, key 'bleu-1'). None when there is no such file."""
    if method == "neuspeech":
        f = jsonl.with_suffix(".json")
    elif method == "mad":
        f = jsonl.with_name(jsonl.name.removeprefix("orig_")).with_suffix(".json")
    else:
        return None
    return json.loads(f.read_text()) if f.is_file() else None


def comparison_rows(method: str, upstream_bleu1: list[float | None]) -> list[dict]:
    """The registered published values for this method (pipeline/published/targets.csv), against the mean over seeds
    of upstream's own BLEU-1 on our run: the published values were computed with upstream's code, so the comparison
    uses upstream's code too; the bench's own scorer is in the summary, never in this row. `seed_sd_points` is one
    sample SD over seeds, in BLEU-1 points, which the results pages show beside the value (as run_libribrain.py)."""
    import csv
    vals = [v for v in upstream_bleu1 if v is not None]
    rows = []
    with open(REPO / "pipeline" / "published" / "targets.csv") as f:
        for t in csv.DictReader(f):
            if t["family"] != FAMILY or t["method"] != METHODS[method]["method"]:
                continue
            pub = float(t["value"])
            if len(vals) != len(upstream_bleu1) or not vals:
                rows.append({"target_id": t["target_id"], "condition": t["condition"], "metric": t["metric_key"],
                             "split_unit": t["split_unit"], "published": pub, "measured": None,
                             "meets_criterion": False, "note": "upstream's own BLEU-1 missing for a seed", "source": t["source"]})
                continue
            m = float(np.mean(vals))
            rows.append({"target_id": t["target_id"], "condition": t["condition"], "metric": t["metric_key"],
                         "split_unit": t["split_unit"], "published": pub, "measured": round(m, 4),
                         "gap_points": round(100 * (m - pub), 2),
                         "seed_sd_points": round(100 * float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else None,
                         "meets_criterion": abs(100 * (m - pub)) <= TOL_POINTS, "source": t["source"]})
    return rows


def load_pairs(method: str, path: Path) -> tuple[list[str], list[str], dict]:
    ref_key, hyp_key = HYP[method]
    refs, hyps = sc.read_pairs(path, ref_key, hyp_key)
    extra = {}
    if method == "beamfill":
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
        extra["upstream_random"] = [r.get("random", "") for r in rows]
        extra["beam"] = [r.get("beam", "") for r in rows]
        extra["oov_masks"] = [r.get("oov_mask") for r in rows]
    return refs, hyps, extra


def seed_scores(method: str, out: Path, vocab: dict, train_types: set) -> dict:
    files = outputs(method, out)
    need(list(files.values()), "run the eval stage of this seed first")
    res = {"files": {k: str(v) for k, v in files.items()}}
    for cond, path in files.items():
        refs, hyps, extra = load_pairs(method, path)
        res[cond] = sc.score(refs, hyps)
        own = upstream_metrics(method, path)
        if own is not None:
            res[cond]["upstream_own_metrics"] = own
        if cond == "real":
            res["unit_stats"] = sc.unit_stats(refs, vocab["top_words"], train_types)
            if method == "beamfill":
                res["upstream_random_selection"] = sc.score(refs, extra["upstream_random"])
                res["beam_without_fill"] = sc.score(refs, extra["beam"])
                masks = [m for m in extra["oov_masks"] if m is not None]
                res["oov_positions_given"] = int(sum(sum(m) for m in masks))
            res["_refs"] = refs
    return res


def aggregate(method: str, run_id: str, seeds: list[int], dry: bool) -> None:
    from synaptext.records import write_record
    if dry:
        print(f"[dry-run] aggregate {method} {run_id}: score seeds {seeds} (openvocab_scores), controls, record")
        return
    man_path = runs_dir() / "split.json"
    need([man_path], "run `setup_openvocab.sh prepare` (the split manifest) first")
    manifest = json.loads(man_path.read_text())
    vocab = upstream_vocabulary(bids_root())
    train_types = set(manifest["train_word_types"])
    # NeuSpeech and MAD: the training samples' own reference texts, for the test-vs-train overlap in their own unit
    train_refs = [json.loads(ln).get("sentence", "") for ln in (split_dir(method) / "train.jsonl").read_text().splitlines()
                  if ln.strip()] if method != "beamfill" else []
    per = {}
    for s in seeds:
        per[s] = seed_scores(method, seed_dir(method, run_id, s), vocab, train_types)
    refs = per[seeds[0]].pop("_refs")
    for s in seeds[1:]:
        if per[s].pop("_refs") != refs:
            raise SystemExit(f"seed {s}: its test references differ from seed {seeds[0]}'s")
    tok_refs = [split.tokens(t) for t in refs]
    real = [per[s]["real"]["bleu1"] for s in seeds]
    controls = {k: sc.null(k, tok_refs, float(np.mean(real)), vocab["top_words"], vocab["other_words"])
                for k in ("random_sentence", "random_words")}
    noise = float(np.mean([per[s]["noise"]["bleu1"] for s in seeds]))
    summary = {"bleu1_corpus": {"seeds": {str(s): per[s]["real"]["bleu1"] for s in seeds},
                                "mean": float(np.mean(real)),
                                "seed_sd": float(np.std(real, ddof=1)) if len(real) > 1 else None},
               "noise_input_bleu1_mean": noise,
               # the criteria fixed before the run (SPEC): separated from each control's mean and from noise input
               "separated_from": {**{k: sc.separated(real, v["bleu1_mean"]) for k, v in controls.items()},
                                  "noise_input": sc.separated(real, noise)},
               "reference_overlap_with_train": sc.reference_overlap(train_refs, refs) if train_refs else None}
    if method == "beamfill":
        od = [per[s]["oov_predicted"]["bleu1"] for s in seeds]
        summary["oov_predicted_bleu1_corpus"] = {"seeds": {str(s): v for s, v in zip(seeds, od)},
                                                 "mean": float(np.mean(od)),
                                                 "seed_sd": float(np.std(od, ddof=1)) if len(od) > 1 else None}
    m = METHODS[method]
    path = write_record(FAMILY, m["method"], run_id, {
        "experiment": m["experiment"], "upstream": m["upstream"], "patches": m["patches"],
        "dataset": "MEG-MASC (Gwilliams et al. 2023), OSF ag3kj / h2tzn / u5327, $SYNAPTEXT_DATA/gwilliams2022",
        "split": {**manifest["split"], "held_out_unit": manifest["held_out_unit"], "manifest_sha256": manifest["sha256"]},
        "split_units": {"test": m["unit"]}, "test_time_information": m["test_time_information"],
        "metric": "corpus BLEU-1 on the bench's tokenizer (openvocab_scores), no gold prefix (free decoding)",
        "seeds": seeds, "n_seeds": len(seeds), "n_test_units": len(refs),
        "vocabulary": {"rule": upstream_vocabulary.__doc__.split("\n")[0], "source_file": vocab["source_file"],
                       "n_top": len(vocab["top_words"]), "n_other": len(vocab["other_words"])},
        "controls": controls, "summary": summary, "per_seed": {str(s): v for s, v in per.items()},
        "criterion": "measured_only" if method == "beamfill" else f"abs_gap, {TOL_POINTS} BLEU-1 points",
        # comparison rows only for the full seed set: the criterion is the mean over SEEDS
        "comparison": [] if method == "beamfill" or sorted(seeds) != sorted(SEEDS) else comparison_rows(
            method, [per[s]["real"].get("upstream_own_metrics", {}).get("bleu-1") for s in seeds]),
    })
    print(f"[aggregate] wrote {path}", flush=True)


# ---- main ---------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--method", choices=sorted(METHODS), required=True)
    ap.add_argument("--stage", choices=STAGES, default="all")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--resume", default=None, help="run id of a run whose seeds train in separate invocations")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--gpu", type=int, default=None, help="card index when launched without bench")
    ap.add_argument("--dry-run", action="store_true", help="print every upstream command; run none, write nothing")
    a = ap.parse_args(argv)
    method, seeds, dry = a.method, [int(s) for s in a.seeds.split(",")], a.dry_run
    if a.resume is not None and not RUN_ID_RE.match(a.resume):
        raise SystemExit(f"--resume {a.resume!r} is not a run id (<UTC %Y%m%dT%H%M%SZ>-<tag>)")
    if a.stage in ("train", "eval", "aggregate") and a.resume is None and not dry:
        raise SystemExit(f"--stage {a.stage} needs --resume <run_id> (the pipeline's run id)")
    if a.stage == "asr" and method != "mad":
        raise SystemExit("--stage asr is MAD's (its whisperX labels)")
    gpu_stages = ("asr", "train", "eval", "all")
    if not dry:
        from synaptext import gpu as guard
        grant = guard.bench_grant()
        if grant is not None:
            a.device = guard.bench_device(a.device, a.gpu, grant)
        elif a.device == "cuda":
            if a.gpu is None:
                raise SystemExit("--device cuda needs --gpu <index> (or launch with `synaptext run`)")
            guard.acquire(a.gpu)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        if a.stage in gpu_stages and a.device != "cuda":
            raise SystemExit(f"--stage {a.stage} runs upstream's training or GPU inference: no model training on CPU "
                             "(cpu_rule.py); launch it with `synaptext run <id> --gpu <card>`")
        if a.device == "cpu":
            os.environ.update(cpu_stage_env("cpu", a.stage))   # prepare and aggregate only
    run_id = a.resume or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{method}"
    env = base_env(method)
    log_dir = method_dir(method) / "logs"

    def go(cmds, log):
        for c in cmds:
            c["_env"] = env
            run_cmd(c, log_dir / log, dry)

    if not dry:
        need([env_python(method), clone_dir(method), bids_root(), runs_dir() / "split.json"],
             f"run `bash families/listening_meg/setup_openvocab.sh env {METHODS[method]['experiment']}` and "
             f"`setup_openvocab.sh prepare {METHODS[method]['experiment']}` first")
    if a.stage in ("asr", "all") and method == "mad":
        if not (method_dir("mad") / "preprocess" / "audio" / "transcription").exists() or dry:
            go(asr_cmd(method), "asr.log")
    if a.stage in ("prepare", "all"):
        if method == "beamfill":
            if not dry:
                print(f"[prepare] wrote {write_ub2t_config()}", flush=True)
        else:
            go(prepare_cmds(method), "prepare.log")
            if not dry:
                counts = split.split_jsonl(method_dir(method) / "preprocess" / "info.jsonl", split_dir(method))
                (split_dir(method) / "counts.json").write_text(json.dumps(counts, indent=1))
                print(f"[prepare] split {counts}", flush=True)
    if a.stage in ("train", "all"):
        for s in seeds:
            c = train_cmd(method, run_id, s)
            if not dry:
                seed_dir(method, run_id, s).mkdir(parents=True, exist_ok=True)
                if method == "beamfill" and (Path(c["cwd"]) / "checkpoints").exists():
                    # a preempted attempt: train.py cannot resume, and its best-checkpoint pick needs one file
                    old = Path(c["cwd"]) / "checkpoints"
                    old.rename(old.with_name(f"checkpoints.preempted-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"))
                    print(f"[train] seed {s}: an earlier attempt was cut off; training again from the start", flush=True)
                elif "--resume_from_checkpoint" in " ".join(c["argv"]):
                    print(f"[train] seed {s}: resuming from {c['argv'][-1].split('=', 1)[1]}", flush=True)
            go([c], f"{run_id}-seed{s}-train.log")
    if a.stage in ("eval", "all"):
        for s in seeds:
            go(eval_cmds(method, run_id, s, dry), f"{run_id}-seed{s}-eval.log")
    if a.stage in ("aggregate", "all"):
        aggregate(method, run_id, seeds, dry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
