"""E4.13-E4.15: open-vocabulary MEG decoding on the MEG-MASC story split (families/listening_meg/SPEC.md,
"Open-vocabulary decoding on the MAD story split"; OpenUploading/Synaptext#27 part 4). E4.13 and E4.14 have run
(SPEC section 11); E4.15 is blocked until a Hugging Face token for the gated Llama-3.2-1B is decided (SPEC section 10).

Each method is the authors' code at the commit upstream.lock pins, with its patches (patches/series), run in its
own env; this module (core env) sets up the inputs, launches upstream, and scores what upstream wrote:

  neuspeech  E4.13  NeuSpeech/NeuSpeech1 (Yang et al. 2024, arXiv 2403.01748), env listening_meg_whisper.
             Unit: one MEG-MASC sequence (a sentence or an inserted word list), cut from its first word's gold onset
             to its last word's gold offset.
  mad        E4.14  NeuSpeech/MAD-MEG2text (Yang et al., arXiv 2406.01512v2), env listening_meg_whisper.
             Unit: a fixed window of MEG (the code: 3 s, 1 s +- 0.5 s stride), labelled by whisperX on the audio.
  beamfill   E4.15  neural-processing-lab/unlocking-b2t (arXiv 2505.13446), env listening_meg_ub2t.
             Unit: 64 consecutive words at their gold onsets; out-of-vocabulary positions given (protocol
             "oov-given") or predicted by upstream's XGBoost (protocol "oov-predicted"), kept apart.

Stages (pipeline/pipelines/megmasc_openvocab.toml runs them; GPU stages go through `synaptext run`):
  asr        mad only, GPU: upstream's whisperX labels of the story audio, run again over every input unless one
             complete label pair per input is on disk, and checked after upstream exits (asr_missing).
  prepare    CPU (cpu_rule.py): upstream's preprocessing, then the story split of its sample list
             (megmasc_story_split.split_jsonl), or for beamfill its dataset config. Trains nothing. MAD's refuses
             incomplete whisperX labels.
  train      GPU, one seed per invocation: upstream's training command as its README / script gives it, with --seed.
             beamfill trains and tests in one upstream call, as its train.py does. Each start is logged in the seed's
             stage_train.attempts.jsonl; stage_train.json (device, card, times, upstream's library versions) is
             written when upstream exits 0.
  eval       GPU, one seed: upstream's evaluation on the test story, real input and noise input (beamfill: noise
             input, and the oov-predicted protocol, both from the trained checkpoint). NeuSpeech and MAD evaluate the
             saved checkpoint with the lowest validation loss (checkpoint_choice). Writes stage_eval.json.
  aggregate  CPU: reads every seed's saved test texts and stage files, scores the texts with openvocab_scores (one
             tokenizer, one unit definition per method, the two text controls), MAD's also with torchmetrics in its
             env (mad_bleu.py: the corpus BLEU-1 its comparison uses), counts the participants of the scored units
             (count_test_units), and writes the record.
  all        every stage above in order, in this process (`synaptext run E4.1x` on one card).

Every stage runs upstream with Hugging Face offline (base_env), so each model loads at the revision setup_openvocab.sh
pinned, and without a Hugging Face token. Upstream's output is masked for key- and token-shaped strings as it is
written to the logs (run_cmd).

    python -m families.listening_meg.run_megmasc_openvocab --method mad --stage prepare --device cpu
    python -m families.listening_meg.run_megmasc_openvocab --method mad --stage train --seeds 42 --resume <run_id>
    python -m families.listening_meg.run_megmasc_openvocab --method mad --dry-run      # print every command, run none
"""
import argparse
import glob
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from families.listening_meg import mad_bleu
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
        "patches": ["neuspeech1_01_paths_seed.diff", "neuspeech1_02_missing_imports.diff", "neuspeech1_03_eval_language.diff",
                    "neuspeech1_04_resume_early_stop.diff"],
        "unit": "one MEG-MASC sequence (sentence or inserted word list), MEG cut from its first word's gold onset to "
                "its last word's gold offset (upstream process_dataset/gwilliams2023_process.py); 200 Hz, 1-58 Hz",
        "test_time_information": ["gold sequence boundaries (start: the first word's onset; end: the last word's "
                                  "onset plus its duration)"],
    },
    "mad": {
        "experiment": "E4.14", "method": "mad_megmasc_story", "env": "listening_meg_whisper",
        "clone": "NeuSpeech__MAD-MEG2text", "upstream": "NeuSpeech/MAD-MEG2text@aec547d3eeb0994ac482061524ef448d64b2ace3",
        "patches": ["mad_01_paths_seed.diff", "mad_02_output_root.diff", "mad_03_encoder_mel_length.diff",
                    "mad_04_resume_weights.diff"],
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
# except NeuSpeech's early stopping (patch neuspeech1_01; its paper's section 4, absent from its code; patch
# neuspeech1_04 rebuilds its count on a resume), NeuSpeech's save_total_limit 7 instead of the 5 its finetune.py fixes
# (patch neuspeech1_01 adds the flag, default 5), and 8 DataLoader workers per seed instead of upstream's 16, so that
# nine seeds share the node's 96 cores (a stated setup difference; workers change no data order). A resumed MAD seed
# also loads its checkpoint's weights (patch mad_04), which upstream's resume skips.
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

# Every Hugging Face file the stages load is in $SYNAPTEXT_ROOT/cache/hf at the revision setup_openvocab.sh pins
# (hf_fetch.py writes refs/main = the pin). Offline, from_pretrained("openai/whisper-base") and faster-whisper's
# download_model resolve `main` through refs/main, never the hub's current main, also where upstream's argv says
# --local_files_only=False (that stays as upstream gives it), as run_brainmagick, run_megxl and run_input_controls run
# theirs. Each library reads its own variable: huggingface_hub 0.22.2 HF_HUB_OFFLINE, transformers 4.39.3 only
# TRANSFORMERS_OFFLINE, datasets 2.19.0 and evaluate 0.4.1 only theirs. Not covered: whisperX's English alignment model
# (torchaudio WAV2VEC2_ASR_BASE_960H through torch.hub), which MAD's asr stage still downloads into $TORCH_HOME.
HF_OFFLINE = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
              "HF_EVALUATE_OFFLINE": "1"}
# Offline, no stage needs a token, so none is handed to upstream (huggingface_hub would attach it to every request).
HF_TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")


def base_env(method: str) -> dict:
    ws = workspace()
    env = {k: v for k, v in os.environ.items() if k not in HF_TOKEN_VARS}
    return {**env, "PYTHONPATH": str(clone_dir(method)), "PYTHONUNBUFFERED": "1",
            "HF_HOME": str(ws / "cache" / "hf"), **HF_OFFLINE,
            "WANDB_MODE": "offline", "WANDB_DIR": str(method_dir(method)),
            "NLTK_DATA": str(ws / "cache" / "nltk"), "MPLCONFIGDIR": str(ws / "cache" / "mpl"),
            # whisperX reads its VAD model from $TORCH_HOME (setup_openvocab.sh puts the checked file there)
            "TORCH_HOME": str(ws / "cache" / "torch"),
            "MEGMASC_BIDS": str(bids_root())}


def asr_paths() -> tuple[Path, Path]:
    """MAD's asr stage: the story audio upstream reads, and the directory it writes wav16/ and transcription/ into."""
    return bids_root() / "stimuli" / "audio", method_dir("mad") / "preprocess" / "audio"


def asr_expected(audio_in: Path) -> list[str]:
    """The output stem of each input of upstream's process_dataset/asr_pipeline.py: it lists audio_in (not recursive),
    keeps the names whose text after the last '.' is exactly 'wav', and names both outputs after the text before the
    first '.' plus '_16kHz' (force_rewrite, True by default, resamples every input into wav16/)."""
    if not audio_in.is_dir():
        raise SystemExit(f"{audio_in}: no MEG-MASC stimuli/audio; run `setup.sh data gwilliams2022` first")
    names = [n for n in os.listdir(audio_in) if n.split(".")[-1] == "wav"]
    stems = sorted({n.split(".")[0] + "_16kHz" for n in names})
    if not names or len(stems) != len(names):
        raise SystemExit(f"{audio_in}: {len(names)} .wav inputs give {len(stems)} distinct output names")
    return stems


def _wav_complete(p: Path) -> bool:
    """libsndfile writes the RIFF size into the header when it closes the file: a file cut off while it was written
    holds a smaller one."""
    try:
        with open(p, "rb") as f:
            h = f.read(12)
        return h[:4] == b"RIFF" and h[8:12] == b"WAVE" and int.from_bytes(h[4:8], "little") + 8 == p.stat().st_size
    except OSError:
        return False


def _transcription_complete(p: Path) -> bool:
    """A whisperX transcription that parses and holds what MAD's gwilliams2023_process.py reads: 'language', and
    'segments' each with its 'words'."""
    try:
        t = json.loads(p.read_text())
        return isinstance(t["language"], str) and all(isinstance(s["words"], list) for s in t["segments"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def asr_missing(audio_in: Path, audio_out: Path) -> list[str]:
    """The absent or unreadable outputs of MAD's asr stage, one wav16/<stem>.wav and one transcription/<stem>.json per
    input. asr_pipeline.py creates transcription/ with its first file and json.dump()s into the target file, so a run
    cut off leaves files missing or truncated behind a directory that exists."""
    bad = []
    for stem in asr_expected(audio_in):
        wav, js = audio_out / "wav16" / f"{stem}.wav", audio_out / "transcription" / f"{stem}.json"
        if not _wav_complete(wav):
            bad.append(str(wav))
        if not _transcription_complete(js):
            bad.append(str(js))
    return bad


def asr_stage(run, dry: bool) -> None:
    """MAD's whisperX labels. Upstream has no skip, so when any output is missing it labels every input again (run:
    runs the commands it is given), then the outputs are checked again: an upstream exit 0 with outputs missing is
    refused, and so a pipeline marks the stage done only on complete labels."""
    if dry:
        run(asr_cmd("mad"))
        return
    audio_in, audio_out = asr_paths()
    n = len(asr_expected(audio_in))
    missing = asr_missing(audio_in, audio_out)
    if not missing:
        print(f"[asr] whisperX labels complete ({n} inputs); not run again", flush=True)
        return
    if audio_out.exists():
        print(f"[asr] {len(missing)} of {2 * n} outputs missing or unreadable (first: {missing[0]}); upstream labels "
              "every input again (it has no skip)", flush=True)
    run(asr_cmd("mad"))
    missing = asr_missing(audio_in, audio_out)
    if missing:
        raise SystemExit(f"[asr] upstream exited 0, but {len(missing)} of {2 * n} outputs are missing or unreadable: "
                         f"{', '.join(missing[:3])}")


def asr_require_complete() -> None:
    """MAD's prepare reads every label pair; refused when any is missing, also after a pipeline marked asr done."""
    missing = asr_missing(*asr_paths())
    if missing:
        raise SystemExit(f"MAD's whisperX labels are incomplete ({len(missing)} outputs, first: {missing[0]}): run "
                         "--stage asr again (remove $SYNAPTEXT_RUNS/_azure/mad-asr.done if a pipeline marked it)")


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
    """After a preemption: the newest complete Hugging Face Trainer checkpoint of a NeuSpeech or MAD seed
    (checkpoint_dirs), which upstream's own --resume_from_checkpoint continues (optimizer, scheduler and step
    included; MAD's weights through patch mad_04, which loads the checkpoint's full_model.pth). None for a fresh seed
    and for beamfill, whose train.py has no resume: a preempted beamfill seed trains again from the start."""
    if method not in CKPT_GLOB:
        return None
    complete, _ = checkpoint_dirs(method, out)
    return complete[max(complete)] if complete else None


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

# Where the Hugging Face Trainer of a NeuSpeech or MAD seed writes its checkpoints (MAD: a run directory per launch,
# output_model/<run name>/whisper-base/, patch mad_02).
CKPT_GLOB = {"neuspeech": "output/*/checkpoint-[0-9]*", "mad": "output_model/*/*/checkpoint-[0-9]*"}
CKPT_NAME = re.compile(r"^checkpoint-(\d+)$")


def _ckpt_step(p: Path) -> int:
    return int(p.name.rsplit("-", 1)[-1])


def _trainer_state(d: Path) -> dict | None:
    """A checkpoint's trainer_state.json, or None when it is absent or does not parse (written last, in place)."""
    try:
        st = json.loads((d / "trainer_state.json").read_text())
    except (OSError, ValueError):
        return None
    return st if isinstance(st, dict) else None


def checkpoint_dirs(method: str, out: Path) -> tuple[dict, list[Path]]:
    """({step: directory} of a NeuSpeech or MAD seed's complete checkpoints, [its incomplete checkpoint directories]).
    Complete: the Trainer wrote trainer_state.json, its last file (transformers 4.39.3 _save_checkpoint), and it parses;
    for MAD also full_model.pth, the model MAD's evaluation.py and patch mad_04's resume load (utils/callback.py writes
    it in the step that makes the Trainer save). Two complete directories at one step (MAD writes a run directory per
    launch) are refused: which of them holds that step's model is not known."""
    dirs = sorted((p for p in out.glob(CKPT_GLOB[method]) if p.is_dir() and CKPT_NAME.match(p.name)),
                  key=lambda p: (_ckpt_step(p), str(p)))
    complete, incomplete = {}, []
    for d in dirs:
        if _trainer_state(d) is None or (method == "mad" and not (d / "full_model.pth").is_file()):
            incomplete.append(d)
            continue
        s = _ckpt_step(d)
        if s in complete:
            raise SystemExit(f"{out}: two complete checkpoints at step {s}, {complete[s]} and {d}: which one holds the "
                             "model of that step is not known; move the one that does not out of the seed's directory")
        complete[s] = d
    return complete, incomplete


def checkpoint_choice(method: str, out: Path) -> dict:
    """The checkpoint a NeuSpeech or MAD seed is evaluated with: SPEC section 4's lowest validation loss (the lw1
    story), applied to the checkpoints upstream saved. Both upstreams save through utils/callback.py, which saves step s
    only when the evaluation before it (at s minus one interval) was the lowest so far, with
    load_best_model_at_end=False, so no trainer_state.json names a best checkpoint and the step with the lowest loss may
    never have been saved. The choice: the complete checkpoint (checkpoint_dirs) whose own step has the lowest eval_loss
    in the log history of the newest complete checkpoint (ties: the earlier step). Whether the overall lowest step was
    saved is recorded, not refused. Refused: no complete checkpoint, two complete ones at one step, no eval_loss logged,
    a non-finite one. NeuSpeech's README and MAD's exp_main.sh evaluate a checkpoint named by hand; E4.14's first run
    (20261216T153156Z-mad) evaluated the newest full_model.pth, the save one evaluation after its lowest logged loss."""
    complete, incomplete = checkpoint_dirs(method, out)
    if not complete:
        what = "trainer_state.json and full_model.pth" if method == "mad" else "trainer_state.json"
        raise SystemExit(f"{out}: no complete checkpoint (checkpoint-<step>/ with {what}); train the seed first")
    state_file = complete[max(complete)] / "trainer_state.json"
    hist = _trainer_state(complete[max(complete)]).get("log_history") or []
    losses = {int(h["step"]): float(h["eval_loss"]) for h in hist if isinstance(h, dict) and "eval_loss" in h}
    if not losses:
        raise SystemExit(f"{state_file} logs no eval_loss: no checkpoint can be chosen")
    bad = sorted(s for s, v in losses.items() if not math.isfinite(v))
    if bad:
        raise SystemExit(f"{state_file}: eval_loss is not finite at steps {bad}: no checkpoint can be chosen")
    saved = [s for s in complete if s in losses]
    if not saved:
        raise SystemExit(f"{state_file} logs no eval_loss at a complete checkpoint's step {sorted(complete)}")
    step = min(saved, key=lambda s: (losses[s], s))
    low = min(losses, key=lambda s: (losses[s], s))
    return {"path": complete[step], "step": step, "eval_loss_at_step": losses[step], "lowest_eval_step": low,
            "lowest_eval_loss": losses[low], "lowest_is_saved": low in complete, "saved_steps": sorted(complete),
            "incomplete_dirs": [str(d) for d in incomplete]}


def choice_line(c: dict) -> str:
    """One line naming a checkpoint_choice, and saying so when the step with the lowest loss was never saved."""
    line = (f"{c['path']} (step {c['step']}, eval_loss {c['eval_loss_at_step']:.4f}), the lowest of the saved "
            f"checkpoints {c['saved_steps']}")
    if not c["lowest_is_saved"]:
        line += (f"; the lowest logged eval_loss ({c['lowest_eval_loss']:.4f}, step {c['lowest_eval_step']}) is at a "
                 "step upstream never saved (its callback saves a step only after the evaluation before it was the "
                 "lowest so far)")
    if c["incomplete_dirs"]:
        line += f"; {len(c['incomplete_dirs'])} incomplete checkpoint directories not considered"
    return line


def _best_checkpoint(method: str, out: Path, dry: bool, placeholder: Path) -> Path:
    if dry:   # a dry run of a seed that has not trained prints the command with a placeholder
        try:
            return checkpoint_choice(method, out)["path"]
        except SystemExit:
            return placeholder
    return checkpoint_choice(method, out)["path"]


def best_checkpoint_neuspeech(out: Path, dry: bool = False) -> Path:
    """checkpoint_choice for NeuSpeech: its paper keeps the best model on the evaluation loss."""
    return _best_checkpoint("neuspeech", out, dry, out / "output" / "whisper-base" / "checkpoint-<best>")


def best_checkpoint_mad(out: Path, dry: bool = False) -> Path:
    """checkpoint_choice for MAD, over the checkpoints holding a full_model.pth (the model its evaluation.py loads)."""
    return _best_checkpoint("mad", out, dry, out / "output_model" / "<run name>" / "whisper-base" / "checkpoint-<best>")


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
        # evaluation.py names its results folder after the run name stored in full_model.pth: one folder per condition
        ck = best_checkpoint_mad(out)
        real = glob.glob(str(ck / "results" / "*" / "orig_formal_test_resultspost_processing.jsonl"))
        noise = glob.glob(str(ck / "results" / "noise" / "*" / "orig_formal_test_resultspost_processing_noise.jsonl"))
        if len(real) != 1 or len(noise) != 1:
            hint = ("which one is this checkpoint's is not known" if len(real) > 1 or len(noise) > 1
                    else "run the eval stage of this seed")
            raise SystemExit(f"{ck}/results: {len(real)} real-input and {len(noise)} noise-input result files, not one "
                             f"each; {hint}")
        found = {"real": Path(real[0]), "noise": Path(noise[0])}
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
# API-key-shaped strings (MAD's repository ships one for an augmentation client it never calls) and Hugging Face
# tokens (hf_ and 34 letters and digits), never inside a word: "task-Sherlock1_run-..." and identifiers such as
# hf_raise_for_status stay.
SECRET = re.compile(r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{30,})")
OUTPUT_GRACE_S = 60   # how long upstream's output is still copied after it exited (a process it started may hold it)


def redact(text: str) -> str:
    return SECRET.sub(lambda m: m.group(0)[:3] + "<redacted>", text)


def _copy_masked(src, dst, write_errors: list) -> None:
    """Copy upstream's output into its log, masked as it is written. newline="" splits at \\r as well and keeps the
    line ends as written, so progress bars stream into the log as before. A write that fails (a full disk) is kept in
    write_errors, and upstream's output is still read and dropped from then on, so upstream never blocks on a full
    pipe; run_cmd fails the stage once upstream has exited."""
    try:
        for chunk in io.TextIOWrapper(src, encoding="utf-8", errors="replace", newline=""):
            if write_errors:
                continue
            try:
                dst.write(redact(chunk))
                dst.flush()
            except (OSError, ValueError) as e:   # ValueError: the log was closed after OUTPUT_GRACE_S
                write_errors.append(e)
    except (OSError, ValueError):   # the pipe was closed after OUTPUT_GRACE_S
        pass


def run_cmd(c: dict, log: Path, dry: bool) -> None:
    # the command itself is masked too: it is printed and written into the log's header line
    line = redact(" ".join(c["argv"]))
    env_note = redact(" ".join(f"{k}={v}" for k, v in c["env"].items()))
    print(f"[{'dry-run' if dry else 'run'}] (cd {c['cwd']} && {env_note + ' ' if env_note else ''}{line})", flush=True)
    if dry:
        return
    Path(c["cwd"]).mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    # Masked on write, not when printed: the pipeline's failure report and the Azure job's progress lines read these
    # log files themselves, so the log must never hold a secret.
    with open(log, "a", encoding="utf-8", newline="") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {line}\n")
        f.flush()
        p = subprocess.Popen(c["argv"], cwd=c["cwd"], env={**c["_env"], **c["env"]}, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT)
        write_errors: list = []
        copier = threading.Thread(target=_copy_masked, args=(p.stdout, f, write_errors), daemon=True)
        copier.start()
        rc = p.wait()
        copier.join(OUTPUT_GRACE_S)
        failed = list(write_errors)   # what failed while upstream ran; later writes go nowhere anyway
        if copier.is_alive():
            if not failed:
                f.write(f"\n=== upstream exited {rc}; a process it started still holds its output, not copied "
                        "further\n")
            p.stdout.close()   # a process upstream started that still writes gets EPIPE instead of blocking
    if failed:
        raise SystemExit(f"upstream exited {rc}, but its log {log} could not be written ({failed[0]!r}): its output "
                         f"is incomplete; {line}")
    if rc != 0:
        # The upstream log never reaches the job's output; its end does, so a failed step says why it failed.
        tail = [redact(ln) for ln in log.read_text(encoding="utf-8", errors="replace").splitlines()[-TAIL_LINES:]]
        print(f"----- last {len(tail)} lines of {log}", *tail, "-----", sep="\n", file=sys.stderr, flush=True)
        raise SystemExit(f"upstream exited {rc}: {line} (log {log})")


def need(paths: list[Path], hint: str) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise SystemExit(f"missing {', '.join(missing)}: {hint}")


# ---- stage files: device, card and wall time of each seed's GPU stages ----------------------------------------------
# The pipeline runs each seed's train and eval as separate `synaptext run` invocations, and the record is written by a
# later CPU aggregate, so each GPU stage writes what it ran on and when beside the seed's outputs (as run_brainmagick's
# train.json / result.json), and the aggregate reads them.

def utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def write_json_atomic(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def stage_file(method: str, run_id: str, seed: int, stage: str) -> Path:
    return seed_dir(method, run_id, seed) / f"stage_{stage}.json"


def attempts_file(method: str, run_id: str, seed: int) -> Path:
    return seed_dir(method, run_id, seed) / "stage_train.attempts.jsonl"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def upstream_env(method: str) -> dict:
    """The library versions of the env upstream runs in (the core env, which writes the record, has no torch); the
    torch version names its CUDA build (lock/listening_meg_whisper.txt: torch==2.3.0+cu121)."""
    code = ("import importlib.metadata as m, json\nout = {}\nfor k in ('torch', 'transformers', 'peft'):\n"
            "    try:\n        out[k] = m.version(k)\n    except m.PackageNotFoundError:\n        pass\n"
            "print(json.dumps(out))")
    info = {"env": METHODS[method]["env"]}
    try:
        r = subprocess.run([str(env_python(method)), "-I", "-c", code], capture_output=True, text=True, timeout=120,
                           env={k: v for k, v in os.environ.items() if k not in HF_TOKEN_VARS})
        if r.returncode == 0:
            info.update(json.loads(r.stdout.strip().splitlines()[-1]))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return info


def gpu_names() -> dict:
    """The model of the visible card(s), as records.environment() names it on a GPU run."""
    from synaptext.records import visible_gpu_names
    names = visible_gpu_names()
    return {"gpu_name": names[0]} if len(names) == 1 else {"gpu_names": names} if names else {}


def _resume_arg(argv: list[str]) -> str | None:
    return next((x.split("=", 1)[1] for x in argv if x.startswith("--resume_from_checkpoint=")), None)


def train_seed(method: str, run_id: str, seed: int, go, device: str, gpu: dict | None, dry: bool) -> None:
    """One seed's train stage: logs the start in stage_train.attempts.jsonl (a preempted seed starts again), runs
    upstream (go), and writes stage_train.json once upstream exits 0."""
    c = train_cmd(method, run_id, seed)
    if dry:
        go([c], f"{run_id}-seed{seed}-train.log")
        return
    seed_dir(method, run_id, seed).mkdir(parents=True, exist_ok=True)
    if method == "beamfill" and (Path(c["cwd"]) / "checkpoints").exists():
        # a preempted attempt: train.py cannot resume, and its best-checkpoint pick needs one file
        old = Path(c["cwd"]) / "checkpoints"
        old.rename(old.with_name(f"checkpoints.preempted-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"))
        print(f"[train] seed {seed}: an earlier attempt was cut off; training again from the start", flush=True)
    resume = _resume_arg(c["argv"])
    if resume:
        print(f"[train] seed {seed}: resuming from {resume}", flush=True)
    ts = time.time()
    with open(attempts_file(method, run_id, seed), "a") as f:
        f.write(json.dumps({"start": ts, "start_utc": utc(ts), "resume_from": resume, "device": device, "gpu": gpu})
                + "\n")
    go([c], f"{run_id}-seed{seed}-train.log")
    te = time.time()
    tried = [json.loads(ln) for ln in attempts_file(method, run_id, seed).read_text().splitlines() if ln.strip()]
    write_json_atomic(stage_file(method, run_id, seed, "train"), {
        "stage": "train", "seed": seed, "start": ts, "end": te, "start_utc": utc(ts), "end_utc": utc(te),
        "secs": round(te - ts), "first_start": tried[0]["start"], "first_start_utc": tried[0]["start_utc"],
        "attempts": len(tried), "resume_from": [t.get("resume_from") for t in tried],
        "device": device, "gpu": gpu, "upstream_env": upstream_env(method)})


def eval_seed(method: str, run_id: str, seed: int, go, device: str, gpu: dict | None, dry: bool) -> None:
    """One seed's eval stage: names the checkpoint it evaluates (NeuSpeech, MAD), runs upstream's test passes (go),
    and writes stage_eval.json, with the sha256 of the test.jsonl upstream read, once upstream exits 0."""
    out = seed_dir(method, run_id, seed)
    choice = None
    if method in CKPT_GLOB and not dry:
        choice = checkpoint_choice(method, out)
        print(f"[eval] seed {seed}: evaluating {choice_line(choice)}", flush=True)
    test = split_dir(method) / "test.jsonl"
    sha = None
    if method in CKPT_GLOB and not dry:
        need([test], "run the prepare stage first")
        sha = sha256_file(test)
    ts = time.time()
    go(eval_cmds(method, run_id, seed, dry), f"{run_id}-seed{seed}-eval.log")
    if dry:
        return
    te = time.time()
    write_json_atomic(stage_file(method, run_id, seed, "eval"), {
        "stage": "eval", "seed": seed, "start": ts, "end": te, "start_utc": utc(ts), "end_utc": utc(te),
        "secs": round(te - ts), "device": device, "gpu": gpu, "upstream_env": upstream_env(method),
        "checkpoint": str(choice["path"]) if choice else None, "test_jsonl_sha256": sha})


def read_stage_files(method: str, run_id: str, seeds: list[int]) -> dict:
    """{seed: {"train": stage_train.json, "eval": stage_eval.json}}; a seed without both is refused."""
    out = {}
    for s in seeds:
        out[s] = {}
        for st in ("train", "eval"):
            p = stage_file(method, run_id, s, st)
            if not p.is_file():
                raise SystemExit(f"seed {s}: no {p}; run its {st} stage (it writes the file when upstream exits 0)")
            out[s][st] = json.loads(p.read_text())
    return out


def launch_fields(stages: dict, seeds: list[int]) -> dict:
    """The record's device, card, versions and wall time, from the seeds' stage files. Never a key `invocations`: the
    results pages sum that key's times, and seeds ran at the same time on separate cards."""
    devices = sorted({stages[s][st]["device"] for s in seeds for st in ("train", "eval")})
    envs = [stages[s][st].get("upstream_env") for s in seeds for st in ("train", "eval")]
    return {
        "device": devices[0] if len(devices) == 1 else devices,
        "gpu": {str(s): {"train": stages[s]["train"]["gpu"], "eval": stages[s]["eval"]["gpu"]} for s in seeds},
        "upstream_env": envs[0] if all(e == envs[0] for e in envs) else
        {str(s): {st: stages[s][st].get("upstream_env") for st in ("train", "eval")} for s in seeds},
        # from the first seed's first training start to the last seed's eval end (the seeds ran in parallel)
        "wall_secs": round(max(stages[s]["eval"]["end"] for s in seeds)
                           - min(stages[s]["train"]["first_start"] for s in seeds)),
        "seed_invocations": {str(s): {
            "train_first_start_utc": stages[s]["train"]["first_start_utc"],
            "train_start_utc": stages[s]["train"]["start_utc"], "train_end_utc": stages[s]["train"]["end_utc"],
            "train_secs": stages[s]["train"]["secs"], "train_attempts": stages[s]["train"]["attempts"],
            "train_resumed_from": [r for r in stages[s]["train"]["resume_from"] if r],
            "eval_start_utc": stages[s]["eval"]["start_utc"], "eval_end_utc": stages[s]["eval"]["end_utc"],
            "eval_secs": stages[s]["eval"]["secs"]} for s in seeds},
    }


# ---- aggregate ----------------------------------------------------------------------------------------------------

TOL_POINTS = 2.0   # pipeline/experiments.toml E4.13, E4.14 (BLEU-1 points on the 0-100 scale), fixed before the run

# The metric each method's comparison row holds, which is its target's metric_key in pipeline/published/targets.csv.
# NeuSpeech: the 'bleu-1' its evaluation.py saved, a corpus BLEU-1 (its metrics/bleu.py). MAD: its README gives
# upstream's repeat_result.ipynb as the source of its torchmetrics result, which is the value in Table 2 of the paper's
# v2; we take that value to be a corpus BLEU-1, and mad_bleu.py computes ours as the notebook does. The 'bleu-1' MAD's
# evaluation.py saved is the mean over test windows of each window's own BLEU-1, so it is not compared.
COMPARED = {"neuspeech": "bleu1_upstream", "mad": mad_bleu.CORPUS}


def upstream_metrics(method: str, jsonl: Path) -> dict | None:
    """The metrics upstream's own evaluation.py computed and saved beside its texts (NeuSpeech and MAD write
    <basename>.json). The key 'bleu-1' is a corpus BLEU-1 in NeuSpeech's file and the mean over test windows of each
    window's own BLEU-1 in MAD's (their metrics/bleu.py; both torchmetrics BLEUScore). None when there is no such
    file."""
    if method == "neuspeech":
        f = jsonl.with_suffix(".json")
    elif method == "mad":
        f = jsonl.with_name(jsonl.name.removeprefix("orig_")).with_suffix(".json")
    else:
        return None
    return json.loads(f.read_text()) if f.is_file() else None


def compared_bleu1(method: str, real: dict) -> float | None:
    """COMPARED[method] of one seed's real-input scores (seed_scores); None when the seed has none."""
    return real.get(mad_bleu.CORPUS) if method == "mad" else real.get("upstream_own_metrics", {}).get("bleu-1")


def comparison_rows(method: str, bleu1: list[float | None]) -> list[dict]:
    """The registered published values for this method (pipeline/published/targets.csv), against the mean over seeds
    of COMPARED[method], one value per seed (compared_bleu1); the bench's own scorer
    is in the summary, never in this row. A target that registers another metric is refused. `seed_sd_points` is one
    sample SD over seeds, in BLEU-1 points, which the results pages show beside the value (as run_libribrain.py)."""
    import csv
    vals = [v for v in bleu1 if v is not None]
    rows = []
    with open(REPO / "pipeline" / "published" / "targets.csv") as f:
        for t in csv.DictReader(f):
            if t["family"] != FAMILY or t["method"] != METHODS[method]["method"]:
                continue
            if t["metric_key"] != COMPARED[method]:
                raise SystemExit(f"target {t['target_id']} registers {t['metric_key']}, not {COMPARED[method]}, which "
                                 f"is what {method}'s comparison row holds")
            pub = float(t["value"])
            if len(vals) != len(bleu1) or not vals:
                rows.append({"target_id": t["target_id"], "condition": t["condition"], "metric": t["metric_key"],
                             "split_unit": t["split_unit"], "published": pub, "measured": None,
                             "meets_criterion": False, "note": f"{t['metric_key']} missing for a seed",
                             "source": t["source"]})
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
    if method in CKPT_GLOB:   # which checkpoint the texts came from (checkpoint_choice), paths as the files' above
        c = checkpoint_choice(method, out)
        res["checkpoint"] = {**c, "path": str(c["path"])}
    tm = {}
    if method == "mad":   # torchmetrics is in MAD's env, not in this one
        got = mad_bleu.score_files(env_python(method), list(files.values()),
                                   env={k: v for k, v in os.environ.items() if k not in HF_TOKEN_VARS})
        tm = dict(zip(files, map(mad_bleu.fields, got["scores"])))
    real_refs = None
    for cond, path in files.items():
        refs, hyps, extra = load_pairs(method, path)
        if cond == "real":
            real_refs = refs
        elif cond == "noise" and refs != real_refs:   # one test set: the noise pass labels the same units
            raise SystemExit(f"{out}: the noise-input references ({path}) are not the real-input ones")
        res[cond] = {**sc.score(refs, hyps), **tm.get(cond, {})}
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


# A MEG segment upstream's gwilliams2023_process.py wrote (NeuSpeech and MAD alike): the events file's name with
# events.tsv replaced by senid_<i>_meg.npy.
SEGMENT_RE = re.compile(r"sub-(\w+?)_ses-(\w+?)_task-(\d+)_senid_\d+_meg\.npy$")


def _letters(text: str) -> str:
    """Letters and digits only: Whisper's tokenizer may re-space a label around punctuation and apostrophes."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(text)).lower())


def count_test_units(method: str, refs: list[str], manifest: dict) -> dict:
    """The participants of the scored units (NeuSpeech, MAD). Upstream's outputs carry no participant, but each is in
    the order of split/test.jsonl, one line per row (both evaluation.py read every row, without shuffling), and each
    row names its participant (`subj`) and its MEG segment. Refused: another row count, a label that is not its row's
    sentence, a row whose segment is not a test-story recording of its participant. Upstream's preprocessing can drop
    units (NeuSpeech stops a recording at its first outlier segment), so the count is of what was scored."""
    path = split_dir(method) / "test.jsonl"
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    if len(rows) != len(refs):
        raise SystemExit(f"{len(refs)} scored units, {len(rows)} rows in {path}: the outputs are not of this test set")
    off = [i for i, (r, x) in enumerate(zip(rows, refs)) if _letters(r.get("sentence", "")) != _letters(x)]
    if off:
        raise SystemExit(f"{len(off)} of {len(rows)} scored labels are not their {path} row's sentence (first: row "
                         f"{off[0]}): the outputs are not in the order of this test set")
    story = manifest["stories"][split.SPLIT["test"][0]]
    units = []
    for i, r in enumerate(rows):
        m = SEGMENT_RE.search(Path(str((r.get("eeg") or {}).get("path", ""))).name)
        subj = r.get("subj")
        if not m or int(m.group(3)) != story["task"] or subj is None or int(m.group(1)) != int(subj):
            raise SystemExit(f"{path} row {i}: its MEG segment is not a task-{story['task']} (test story) recording of "
                             f"its participant (subj {subj!r})")
        units.append((m.group(1), m.group(2)))
    by_part = Counter(f"sub-{s}" for s, _ in units)
    by_rec = Counter(f"sub-{s}_ses-{e}" for s, e in units)
    listed = {f"sub-{x['subject']}_ses-{x['session']}" for x in story["recordings"]}
    if set(by_rec) - listed:
        raise SystemExit(f"{path}: units of recordings the split manifest does not list: "
                         f"{sorted(set(by_rec) - listed)}")
    out = {"n_participants": len(by_part), "subjects": sorted(by_part),
           "test_units": {"from": "split/test.jsonl, one row per scored unit in upstream's output order (its subj and "
                                  "MEG segment path)",
                          "by_participant": dict(sorted(by_part.items())), "by_recording": dict(sorted(by_rec.items())),
                          "recordings_with_units": len(by_rec), "recordings_of_test_story": len(listed),
                          "recordings_without_units": sorted(listed - set(by_rec)),
                          "participants_of_test_story": len(story["subjects"])}}
    if method == "neuspeech":   # its unit is one MEG-MASC sequence: what each recording of the story holds
        out["test_units"]["sequences_per_recording_in_manifest"] = sum(story["sequences_by_condition"].values())
    missing = sorted(f"sub-{s}" for s in story["subjects"] if f"sub-{s}" not in by_part)
    if missing:   # one entry per participant: the results pages count the entries as participants
        out["excluded_recordings"] = [{"recording": s, "reason": "upstream's process_dataset/gwilliams2023_process.py "
                                       "wrote no test unit of this participant"} for s in missing]
    return out


def aggregate(method: str, run_id: str, seeds: list[int], dry: bool) -> None:
    from synaptext.records import write_record
    if dry:
        print(f"[dry-run] aggregate {method} {run_id}: score seeds {seeds} (openvocab_scores), controls, record")
        return
    t0 = time.time()
    man_path = runs_dir() / "split.json"
    need([man_path], "run `setup_openvocab.sh prepare` (the split manifest) first")
    manifest = json.loads(man_path.read_text())
    stages = read_stage_files(method, run_id, seeds)
    if method in CKPT_GLOB:   # every seed was evaluated on the test.jsonl this aggregate counts the units of
        cur = sha256_file(split_dir(method) / "test.jsonl")
        other = {s: stages[s]["eval"].get("test_jsonl_sha256") for s in seeds
                 if stages[s]["eval"].get("test_jsonl_sha256") != cur}
        if other:
            raise SystemExit(f"seeds {sorted(other)} were evaluated on another split/test.jsonl than the current one "
                             f"(sha256 {cur[:12]}): run their eval stage again")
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
    # beamfill's outputs and test set name no participant (it would need a patch); NeuSpeech's and MAD's rows do
    units = count_test_units(method, refs, manifest) if method in CKPT_GLOB else {}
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
    if method == "mad":   # the BLEU-1 of the comparison row, and the sentence mean MAD's evaluation.py calls 'bleu-1'
        summary.update(mad_bleu.summary(per, seeds))
    m = METHODS[method]
    path = write_record(FAMILY, m["method"], run_id, {
        "experiment": m["experiment"], "upstream": m["upstream"], "patches": m["patches"],
        "dataset": "MEG-MASC (Gwilliams et al. 2023), OSF ag3kj / h2tzn / u5327, $SYNAPTEXT_DATA/gwilliams2022",
        "split": {**manifest["split"], "held_out_unit": manifest["held_out_unit"], "manifest_sha256": manifest["sha256"]},
        "split_units": {"test": m["unit"]}, "test_time_information": m["test_time_information"],
        "metric": "corpus BLEU-1 on the bench's tokenizer (openvocab_scores), no gold prefix (free decoding)",
        **({"metrics": mad_bleu.WHAT} if method == "mad" else {}),
        "seeds": seeds, "n_seeds": len(seeds), "n_test_units": len(refs), **units,
        "vocabulary": {"rule": upstream_vocabulary.__doc__.split("\n")[0], "source_file": vocab["source_file"],
                       "n_top": len(vocab["top_words"]), "n_other": len(vocab["other_words"])},
        "controls": controls, "summary": summary, "per_seed": {str(s): v for s, v in per.items()},
        "criterion": "measured_only" if method == "beamfill" else f"abs_gap, {TOL_POINTS} BLEU-1 points",
        # comparison rows only for the full seed set: the criterion is the mean over SEEDS
        "comparison": [] if method == "beamfill" or sorted(seeds) != sorted(SEEDS) else comparison_rows(
            method, [compared_bleu1(method, per[s]["real"]) for s in seeds]),
        **launch_fields(stages, seeds),
        "aggregate": {"device": "cpu", "utc": utc(time.time()), "secs": round(time.time() - t0),
                      "what": "read each seed's saved test texts and stage files, scored the texts, counted the "
                              "participants of the scored units, wrote this record"},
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
    gpu = None   # what the train and eval stages write into their stage files (as run_brainmagick's)
    if not dry:
        from synaptext import gpu as guard
        grant = guard.bench_grant()
        if grant is not None:
            a.device = guard.bench_device(a.device, a.gpu, grant)
            gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"],
                   "mem_cap_mib": os.environ.get("SYNAPTEXT_GPU_MEM_MIB")}
        elif a.device == "cuda":
            if a.gpu is None:
                raise SystemExit("--device cuda needs --gpu <index> (or launch with `synaptext run`)")
            gpu = guard.acquire(a.gpu)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
        if a.stage in gpu_stages and a.device != "cuda":
            raise SystemExit(f"--stage {a.stage} runs upstream's training or GPU inference: no model training on CPU "
                             "(cpu_rule.py); launch it with `synaptext run <id> --gpu <card>`")
        if a.device == "cpu":
            os.environ.update(cpu_stage_env("cpu", a.stage))   # prepare and aggregate only
        elif gpu is not None:   # the card's model, while it is visible (the CPU aggregate cannot see it)
            gpu.update(gpu_names())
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
        asr_stage(lambda cmds: go(cmds, "asr.log"), dry)
    if a.stage in ("prepare", "all"):
        if method == "beamfill":
            if not dry:
                print(f"[prepare] wrote {write_ub2t_config()}", flush=True)
        else:
            if method == "mad" and not dry:
                asr_require_complete()
            go(prepare_cmds(method), "prepare.log")
            if not dry:
                counts = split.split_jsonl(method_dir(method) / "preprocess" / "info.jsonl", split_dir(method))
                (split_dir(method) / "counts.json").write_text(json.dumps(counts, indent=1))
                print(f"[prepare] split {counts}", flush=True)
    if a.stage in ("train", "all"):
        for s in seeds:
            train_seed(method, run_id, s, go, a.device, gpu, dry)
    if a.stage in ("eval", "all"):
        for s in seeds:
            eval_seed(method, run_id, s, go, a.device, gpu, dry)
    if a.stage in ("aggregate", "all"):
        aggregate(method, run_id, seeds, dry)
    return 0


if __name__ == "__main__":
    sys.exit(main())
