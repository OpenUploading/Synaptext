"""Entry point of E5.2, E5.3 and E5.6 (their `module` in pipeline/experiments.toml): Tang et al. 2023 decoding.

A thin driver over the family's existing stages, so `synaptext run` and a hand launch run the same code. Per subject:
  models    run_models.sh <ID> <card> models    train_WR.py, then train_EM.py --gpt perceived (82 stories), each on
            one GPU through run_gpu.sh / gpu_launch.py; patch 0006 fits the ridge regressions in float64 torch on the
            card. No model training runs on CPU. Not part of `all`: run it first, once.
  decode    run_decode.sh <ID> <card> decode    run_decoder.py on one GPU through run_gpu.sh / gpu_launch.py
  evaluate  run_decode.sh <ID> <card> evaluate  evaluate_predictions.py --null 200
  models-imagined  run_models.sh <ID> <card> em-imagined   train_EM.py --gpt imagined, E5.6's imagined_speech only
            (run_decoder.py decodes it with the `imagined` GPT and that checkpoint's encoding model). Not part of `all`.
  record    perceived_speech/wheretheressmoke: run_decode.sh <ID> <card> record, record_tang2023.py (CPU; Table 1).
            E5.6's experiments: one secondary.py record per subject (CPU), after every task's evaluate.
  all       decode, evaluate, record (the default). Stops at the first failing stage.

The GPU: under `synaptext run` the card is the one bench granted (SYNAPTEXT_GPU_GRANTED) and the declared peak is the
experiment's gpu_mem_mib (SYNAPTEXT_GPU_MEM_MIB). bench has already gated the card and written the reservation notes, so
gpu_launch.py only caps the CUDA allocator there; there is no second gate. By hand, --card N names the card and
gpu_launch.py gates and notes it (synaptext.gpu.acquire), with --peak-mib as the declared peak.

Tasks: perceived_speech is wheretheressmoke; for other experiments (E5.6) the tasks are the .hf5 files under the work
clone's data_test/test_response/<ID>/<experiment>/ that have a reference transcript under data_test/test_stimulus/
(sintel has none: the paper scores three of the four movies), or --tasks.

E5.6's evaluate (SPEC.md section 9): BERTScore only, against REFERENCES[experiment]: the five imagined-story
transcripts for every imagined scan (its own for the share, all five for identification and the mismatched-reference
control), both multi-speaker stories for each attention scan (attended and unattended), the movie's own description.
--references / --metrics override them. imagined_speech needs encoding_model_imagined.npz (--stage models-imagined).

Usage:
  synaptext run E5.3 --gpu 0 -- --subjects S2 --stage models  (fit S2's models on the granted card)
  synaptext run E5.3 --gpu 0                                  (args from pipeline/experiments.toml; stage all)
  synaptext run E5.6 --gpu 0 -- --subjects S2 --stage models-imagined, then synaptext run E5.6 --gpu 0 -- --subjects S2
  python -m families.semantic_fmri.run_tang2023 --subjects S2 --card 0 [--stage decode] [--dry-run]
"""
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from synaptext import gpu  # noqa: E402

SUBJECTS = ("S1", "S2", "S3")
EXPERIMENTS = ("perceived_speech", "imagined_speech", "perceived_movie", "perceived_multispeaker")
TABLE1 = ("perceived_speech", "wheretheressmoke")  # the pair with Table 1 targets (record_tang2023.py)
SECONDARY = EXPERIMENTS[1:]  # E5.6: scored by secondary.py
GPU_STAGES = ("models", "models-imagined", "decode", "evaluate")
STAGES = ("models", "models-imagined", "decode", "evaluate", "record")
MODEL_STAGES = {"models": "models", "models-imagined": "em-imagined"}  # run_tang2023 stage -> run_models.sh stage
ALL = ("decode", "evaluate", "record")  # --stage all; the model fits run once, by name
# E5.6 evaluate: the references each scan is scored against (None: its own transcript), and the metric (SPEC.md 9c).
IMAGINED_STORIES = ("alpha", "bravo", "charlie", "delta", "echo")
REFERENCES = {"imagined_speech": IMAGINED_STORIES, "perceived_movie": None,
              "perceived_multispeaker": ("attend-F", "attend-M")}
SECONDARY_METRICS = ("BERT",)


def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--subjects", nargs="+", choices=SUBJECTS, required=True)
    ap.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=["perceived_speech"])
    ap.add_argument("--tasks", nargs="+", help="tasks for every experiment (default: see the module docstring)")
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--null", type=int, default=200, help="null sequences for evaluate (Tang 2023: 200)")
    ap.add_argument("--references", nargs="+", help="evaluate: references for every task (default: E5.6's per "
                    "experiment, see the module docstring; perceived_speech: its own transcript)")
    ap.add_argument("--metrics", nargs="+", choices=("WER", "BLEU", "METEOR", "BERT"),
                    help="evaluate: metrics (default: all four for perceived_speech, BERT for E5.6's experiments)")
    ap.add_argument("--card", type=int, help="by hand only: the GPU for models/decode/evaluate (synaptext run picks it)")
    ap.add_argument("--peak-mib", type=int, help="by hand only: declared GPU peak (default: E5.3's gpu_mem_mib; "
                    "synaptext run: the experiment's gpu_mem_mib)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "2")), help="CPU threads of --stage models")
    ap.add_argument("--run-id", help="record run id (one subject only; default <UTC>-tang2023-<id>)")
    ap.add_argument("--note", help="kept verbatim in the record's notes")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
    return ap


def gpu_mem_mib(exp_id):
    """The gpu_mem_mib of one experiment in pipeline/experiments.toml (a by-hand default of --peak-mib)."""
    block = (REPO / "pipeline" / "experiments.toml").read_text().split(f'id = "{exp_id}"', 1)[1].split("[[experiment]]", 1)[0]
    m = re.search(r"^gpu_mem_mib\s*=\s*(\d+)", block, re.M)
    if not m:
        raise SystemExit(f"{exp_id} has no gpu_mem_mib in pipeline/experiments.toml: pass --peak-mib")
    return int(m.group(1))


def e53_gpu_mem_mib():
    """E5.3's gpu_mem_mib in pipeline/experiments.toml: the by-hand default of --peak-mib."""
    return gpu_mem_mib("E5.3")


def gpu_card(a, env, stages, default_peak=e53_gpu_mem_mib):
    """(card, peak MiB as a string) for the GPU stages among `stages`, or (None, None) when there are none.
    Under synaptext run: the one granted card and SYNAPTEXT_GPU_MEM_MIB; by hand: --card and --peak-mib (default
    default_peak()). Raises SystemExit on a bad combination. Shared with run_controls.py (E5.5)."""
    if not any(s in GPU_STAGES for s in stages):
        return None, None
    grant = gpu.bench_grant(env)  # None outside synaptext run, else the granted physical cards ([] for a CPU job)
    if grant is not None:
        if len(grant) != 1:
            raise SystemExit(f"models/decode/evaluate need exactly one granted GPU, bench granted {grant}")
        if a.card is not None and a.card != grant[0]:
            raise SystemExit(f"--card {a.card} differs from the card bench granted ({grant[0]})")
        peak = env.get("SYNAPTEXT_GPU_MEM_MIB", "")
        if not peak:
            raise SystemExit("synaptext run set no SYNAPTEXT_GPU_MEM_MIB: give the experiment a gpu_mem_mib")
        return grant[0], peak
    if a.card is None:
        raise SystemExit("models/decode/evaluate by hand need --card N (synaptext run passes the granted card)")
    return a.card, str(a.peak_mib or default_peak())


def tasks_for(a, subject, experiment, work):
    if a.tasks:
        return list(a.tasks)
    if experiment == TABLE1[0]:
        return [TABLE1[1]]
    found = sorted(p.stem for p in (work / "data_test" / "test_response" / subject / experiment).glob("*.hf5"))
    if not found:
        raise SystemExit(f"no test responses for {subject} {experiment} under {work}/data_test; pass --tasks")
    grids = work / "data_test" / "test_stimulus" / experiment
    scored = [t for t in found if (grids / f"{t.split('_')[0]}.TextGrid").is_file()]  # upstream load_transcript
    for t in sorted(set(found) - set(scored)):
        print(f"[run_tang2023] {subject} {experiment}/{t}: no reference transcript, not decoded or scored", flush=True)
    if not scored:
        raise SystemExit(f"no {experiment} task of {subject} has a reference transcript under {grids}")
    return scored


def evaluate_env(a, experiment, task):
    """REFS / METRICS for run_decode.sh evaluate: --references / --metrics, else E5.6's defaults (none for
    perceived_speech: its own transcript, all four metrics, as E5.2/E5.3)."""
    e = {}
    refs = a.references or (REFERENCES.get(experiment) if experiment in SECONDARY else None)
    if refs:
        if experiment == "imagined_speech" and task.split("_")[0] not in refs:
            raise SystemExit(f"--references must include {task}'s own story {task.split('_')[0]}")
        e["REFS"] = " ".join(refs)
    metrics = a.metrics or (SECONDARY_METRICS if experiment in SECONDARY else None)
    if metrics:
        e["METRICS"] = " ".join(metrics)
    return e


def check_segments(work, experiment, tasks):
    """Refuse a task that evaluate_predictions.py could not window (no eval_segments.json entry), before a decode
    is spent on it. Skipped when the working copy is not there (a dry run elsewhere)."""
    path = work / "data_test" / "eval_segments.json"
    if not path.is_file():
        return
    segments = json.loads(path.read_text())
    missing = [t for t in tasks if t not in segments]
    if missing:
        raise SystemExit(f"{experiment}: no eval_segments.json entry for {missing}")


def plan(a, env, work):
    """[(env overrides, argv)] for the requested stages, in order. Raises SystemExit on a bad combination."""
    stages = ALL if a.stage == "all" else (a.stage,)
    if a.run_id and len(a.subjects) > 1:
        raise SystemExit("--run-id names one record: give one subject")
    card, peak = gpu_card(a, env, stages)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = []
    for s in a.subjects:
        for stage in (x for x in stages if x in MODEL_STAGES):
            out.append(({"PEAK_MIB": peak, "THREADS": str(a.threads)},
                        ["bash", str(HERE / "run_models.sh"), s, str(card), MODEL_STAGES[stage]]))
        rest = [x for x in stages if x not in MODEL_STAGES]
        secondary = False
        for exp in (a.experiments if rest else []):
            tasks = tasks_for(a, s, exp, work)
            if exp in SECONDARY:
                check_segments(work, exp, tasks)
            for task in tasks:
                for stage in rest:
                    if stage == "record" and exp in SECONDARY:
                        secondary = True  # one secondary.py record per subject, after every task (below)
                        continue
                    if stage == "record" and (exp, task) != TABLE1:
                        print(f"[run_tang2023] no record for {s} {exp}/{task}: no published targets", flush=True)
                        continue
                    e = {"EXP": exp, "TASK": task, "NULL": str(a.null),
                         "RUN_ID": a.run_id or f"{stamp}-tang2023-{s.lower()}"}
                    if stage == "evaluate":
                        e.update(evaluate_env(a, exp, task))
                    if peak:
                        e["PEAK_MIB"] = peak
                    if a.note:
                        e["RECORD_NOTE"] = a.note
                    out.append((e, ["bash", str(HERE / "run_decode.sh"), s, "-" if card is None else str(card), stage]))
        if secondary:
            cmd = [sys.executable, "-m", "families.semantic_fmri.secondary", "--subjects", s,
                   "--experiments", *[x for x in a.experiments if x in SECONDARY],
                   "--run-id", a.run_id or f"{stamp}-secondary-{s.lower()}"]
            if a.note:
                cmd += ["--note", a.note]
            out.append(({}, cmd))
    return out


def main(argv=None):
    a = parser().parse_args(argv)
    work = Path(os.environ.get("SEMDEC_WORK", Path(os.environ.get("SYNAPTEXT_ROOT", "/nonexistent")) / "work/semantic-decoding"))
    steps = plan(a, os.environ, work)
    for e, cmd in steps:
        line = " ".join(f"{k}={shlex.quote(v)}" for k, v in e.items()) + " " + shlex.join(cmd)
        print(f"[run_tang2023] {line}", flush=True)
        if a.dry_run:
            continue
        rc = subprocess.run(cmd, env={**os.environ, **e}).returncode
        if rc != 0:
            print(f"[run_tang2023] stopped: exit {rc}", flush=True)
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
