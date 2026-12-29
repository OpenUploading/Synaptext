"""Entry point of E5.5 (its `module` in pipeline/experiments.toml): Tang et al. 2023 shortcut controls.

Two controls on the test responses of perceived_speech/wheretheressmoke (evaluation rule 5, docs/protocol.md §3), each run
through the same decode + evaluate path as E5.2 and expected to fall to the null (z < 2):
  shuffle     the TR order of the test responses permuted (numpy default_rng(--seed).permutation over the TRs;
              every voxel keeps its values, the time course is destroyed)
  substitute  the responses of another story put in their place: a training story of the same subject (its
              data_train/train_response/<ID>/<story>.hf5), cropped to the test story's TR count. Picked with
              default_rng(--seed) among the stories of data_train/respdict.json that have at least that many TRs and
              a response file, never the test story itself; --substitute-story names one instead
The decoded text is scored against the real wheretheressmoke transcript, with fresh null sequences for the control's
own predicted word times (evaluate_predictions.py --null 200), exactly as E5.2 scores its decode.

The decoder's models are those saved in $R/models/<ID>/. Those files do not say which experiment fitted them (E5.2, E5.3
or E5.6), so the caller names it: --source-experiment, required for the stages record and all, and recorded as
`source_experiment` and in `pipeline`.

Stages per subject and control, as run_tang2023.py's (same flags --subjects, --card, --stage, --null, --peak-mib,
--run-id, --note, --dry-run; the card logic is run_tang2023.gpu_card):
  decode    run_gpu.sh -> gpu_launch.py -> this file's `_decode` step on the GPU: builds the control response from the
            original .hf5 (CPU, I/O only), writes it and control.json under the control dir, then runs the working
            copy's unmodified run_decoder.py with config.DATA_TEST_DIR pointed at the control's data_test/ (the only
            thing run_decoder.py reads from it is test_response/) and SEMDEC_RESULT_DIR at the control's results/
  evaluate  run_gpu.sh -> gpu_launch.py -> evaluate_predictions.py --null N with SEMDEC_RESULT_DIR / SEMDEC_SCORE_DIR
            at the control's results/ and scores/ (the reference transcript and eval segments are the real ones)
  record    this file's `_record` step (CPU): record_tang2023.summarise() of each control's score file, and the
            uncontrolled decode's score file's when it exists, for contrast; one record per subject and seed in
            results/semantic_fmri/tang2023_controls/<run_id>.json (run id <UTC>-controls-<id>, and -seed<k> for a
            seed other than 0)
  all       decode, evaluate, record (the default). Stops at the first failing stage.
Nothing is written to the uncontrolled decode's dirs: everything of a control lives in $R/controls/<ID>/<control>/ for seed 0, the
pre-registered run, and in $R/controls/<ID>/seed<k>/<control>/ for another --seed k, so seeds never overwrite each
other (R = $SYNAPTEXT_RUNS/semantic_fmri): data_test/ (the control response, about 0.2 GB as float64), control.json,
decode/ and evaluate/ (run dirs: pid, log, run_info, gpu.tsv), results/, scores/. No patch is added; no model is
fitted.

Pass criterion (SPEC.md section 8): every one of the four story-level z-scores (on the repo's similarity scale,
1 - WER for WER) below 2. There are no published values, so no targets.csv rows. The criterion applies to seed 0, the
pre-registered run, alone: a record of another seed (the exploratory extra seeds, docs/experiments.md's E5.5 sub-line) has
"exploratory": true, "passed": null and no criterion, and keeps the per-control z_below_2 / falls_to_null as
descriptions. --stage evaluate refuses a control dir whose control.json names another seed than --seed.

Usage:
  synaptext run E5.5 --gpu 0 -- --subjects S1 --source-experiment E5.2      (both controls, stage all)
  python -m families.semantic_fmri.run_controls --subjects S1 --card 0 --stage decode [--controls shuffle] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import runpy
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from synaptext import records  # noqa: E402
from families.semantic_fmri import record_tang2023 as rec  # noqa: E402
from families.semantic_fmri import run_tang2023 as rt  # noqa: E402
from families.semantic_fmri.timepoints import SOURCES  # noqa: E402

FAMILY = "semantic_fmri"
METHOD = "tang2023_controls"
EXP, TASK = rt.TABLE1  # perceived_speech / wheretheressmoke: the controls are defined on E5.2's story
CONTROLS = ("shuffle", "substitute")
STAGES = ("decode", "evaluate", "record")
Z_MAX = 2.0  # SPEC.md section 8: z < 2
# Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
CRITERION = "each control falls to the null: all four story-level z < 2 (EXPERIMENTS.md E5.5)"
CRITERION_EXPLORATORY = ("none: exploratory extra seed of E5.5 (EXPERIMENTS.md E5.5 sub-line); the pre-registered "
                         "criterion applies to seed 0 only")


# ---- the two controls (pure functions, tested on synthetic arrays) -------------------------------------------------

def shuffle_trs(resp, seed):
    """(resp with its rows, the TRs, permuted, the permutation). Seeded: the same seed gives the same order."""
    resp = np.asarray(resp)
    perm = np.random.default_rng(seed).permutation(resp.shape[0])
    return resp[perm], perm


def substitute_candidates(tr_counts, task, n_trs, available=None):
    """Stories that may stand in for `task`: at least n_trs TRs, not the task itself, and (if given) in `available`
    (stories with a response file). Sorted, so the seeded pick does not depend on dict order."""
    return sorted(s for s, n in tr_counts.items()
                  if s != task and int(n) >= n_trs and (available is None or s in available))


def pick_substitute(tr_counts, task, n_trs, seed, available=None):
    """The story whose responses replace the task's: a seeded uniform pick among substitute_candidates()."""
    pool = substitute_candidates(tr_counts, task, n_trs, available)
    if not pool:
        raise ValueError(f"no story other than {task} has >= {n_trs} TRs")
    return pool[int(np.random.default_rng(seed).integers(len(pool)))]


def substitute_response(src, n_trs):
    """The first n_trs TRs of another story's responses (same voxels), so the decode spans the same time."""
    src = np.asarray(src)
    if src.shape[0] < n_trs:
        raise ValueError(f"substitute has {src.shape[0]} TRs, the test story {n_trs}")
    return src[:n_trs]


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---- the plan (like run_tang2023.plan) ------------------------------------------------------------------------------

def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--subjects", nargs="+", choices=rt.SUBJECTS, required=True)
    ap.add_argument("--controls", nargs="+", choices=CONTROLS, default=list(CONTROLS))
    ap.add_argument("--stage", choices=STAGES + ("all",), default="all")
    ap.add_argument("--seed", type=int, default=0, help="seed of the TR permutation and of the substitute pick")
    ap.add_argument("--substitute-story", help="training story to substitute (default: seeded pick)")
    ap.add_argument("--null", type=int, default=200, help="null sequences for evaluate (Tang 2023: 200)")
    ap.add_argument("--card", type=int, help="by hand only: the GPU for decode/evaluate (synaptext run picks it)")
    ap.add_argument("--peak-mib", type=int, help="by hand only: declared GPU peak (default: E5.5's gpu_mem_mib)")
    ap.add_argument("--source-experiment", choices=SOURCES,
                    help="the experiment whose models decode the control responses, one for every --subjects given "
                         "(recorded as is; required for the stages record and all)")
    ap.add_argument("--run-id", help="record run id (one subject only; default <UTC>-controls-<id>)")
    ap.add_argument("--note", help="kept verbatim in the record's notes")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
    return ap


def runs_dir(env):
    return Path(env.get("SYNAPTEXT_RUNS", "/nonexistent")) / FAMILY


def control_dir(runs, subject, control, seed=0):
    """Seed 0 (the pre-registered run) keeps the layout it ran with; another seed gets a dir of its own."""
    d = runs / "controls" / subject
    return d / control if seed == 0 else d / f"seed{seed}" / control


def default_run_id(stamp, subject, seed):
    return f"{stamp}-controls-{subject.lower()}" + (f"-seed{seed}" if seed else "")


def plan(a, env, runs):
    """[(env overrides, argv)] for the requested stages, in order. Raises SystemExit on a bad combination."""
    stages = STAGES if a.stage == "all" else (a.stage,)
    if a.run_id and len(a.subjects) > 1:
        raise SystemExit("--run-id names one record: give one subject")
    if a.substitute_story == TASK:
        raise SystemExit(f"--substitute-story must be another story than {TASK}")
    if a.seed < 0:
        raise SystemExit("--seed must be >= 0")
    if "record" in stages and not a.source_experiment:  # before the hours of decoding, not after
        raise SystemExit("--source-experiment is required for the stages record and all: the experiment whose models "
                         f"decode the control responses ({', '.join(SOURCES)})")
    card, peak = rt.gpu_card(a, env, stages, default_peak=lambda: rt.gpu_mem_mib("E5.5"))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = []
    for s in a.subjects:
        for c in a.controls:
            d = control_dir(runs, s, c, a.seed)
            redirect = {"SEMDEC_RESULT_DIR": str(d / "results"), "SEMDEC_SCORE_DIR": str(d / "scores")}
            if "decode" in stages:
                inner = [str(HERE / "run_controls.py"), "_decode", "--control", c, "--subject", s,
                         "--seed", str(a.seed), "--out", str(d)]
                if c == "substitute" and a.substitute_story:
                    inner += ["--substitute-story", a.substitute_story]
                out.append((redirect, ["bash", str(HERE / "run_gpu.sh"), str(card), peak, str(d / "decode"),
                                       f"E5.5 control {c} run_decoder {s} {EXP}/{TASK} (beam 200)", *inner]))
            if "evaluate" in stages:
                out.append((redirect, ["bash", str(HERE / "run_gpu.sh"), str(card), peak, str(d / "evaluate"),
                                       f"E5.5 control {c} evaluate_predictions {s} {EXP}/{TASK} --null {a.null}",
                                       "evaluate_predictions.py", "--subject", s, "--experiment", EXP, "--task", TASK,
                                       "--null", str(a.null)]))
        if "record" in stages:
            argv = [sys.executable, str(HERE / "run_controls.py"), "_record", "--subject", s,
                    "--controls", *a.controls, "--runs", str(runs), "--seed", str(a.seed),
                    "--run-id", a.run_id or default_run_id(stamp, s, a.seed),
                    "--source-experiment", a.source_experiment]
            if a.note:
                argv += ["--note", a.note]
            out.append(({}, argv))
    return out


# ---- _decode: inside gpu_launch.py on the granted card ---------------------------------------------------------------

def _read_hf5(path):
    import h5py
    with h5py.File(path, "r") as hf:
        return hf["data"][:]


def _write_hf5(path, data):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        hf.create_dataset("data", data=data)


def inner_decode(argv):
    ap = argparse.ArgumentParser(prog="run_controls.py _decode", allow_abbrev=False)
    ap.add_argument("--control", choices=CONTROLS, required=True)
    ap.add_argument("--subject", choices=rt.SUBJECTS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--substitute-story")
    a = ap.parse_args(argv)
    work = Path(os.environ["SEMDEC_WORK"])  # run_gpu.sh exports it
    decoding = work / "decoding"
    sys.path.insert(0, str(decoding))
    import config  # the patched working copy's decoding/config.py

    out = a.out.resolve()
    if Path(config.RESULT_DIR).resolve() != out / "results":  # never overwrite E5.2/E5.3's decode
        raise SystemExit(f"SEMDEC_RESULT_DIR is {config.RESULT_DIR}, expected {out / 'results'}")
    orig_path = Path(config.DATA_TEST_DIR) / "test_response" / a.subject / EXP / f"{TASK}.hf5"
    orig = _read_hf5(orig_path)
    n_trs = orig.shape[0]
    info = {"control": a.control, "subject": a.subject, "experiment": EXP, "task": TASK, "seed": a.seed,
            "original_response": str(orig_path), "original_shape": list(orig.shape),
            "original_sha256": sha256_array(orig)}
    if a.control == "shuffle":
        resp, perm = shuffle_trs(orig, a.seed)
        info.update(permutation="numpy.random.default_rng(seed).permutation(n_trs)",
                    permutation_sha256=sha256_array(perm.astype(np.int64)), permutation_head=perm[:10].tolist(),
                    fixed_points=int(np.sum(perm == np.arange(n_trs))))
    else:
        train = Path(config.DATA_TRAIN_DIR)
        tr_counts = json.loads((train / "respdict.json").read_text())
        available = {p.stem for p in (train / "train_response" / a.subject).glob("*.hf5")}
        story = a.substitute_story or pick_substitute(tr_counts, TASK, n_trs, a.seed, available)
        if story == TASK:
            raise SystemExit(f"the substitute must be another story than {TASK}")
        src_path = train / "train_response" / a.subject / f"{story}.hf5"
        src = _read_hf5(src_path)
        if src.shape[1] != orig.shape[1]:
            raise SystemExit(f"{story} has {src.shape[1]} voxels, {TASK} {orig.shape[1]}")
        resp = substitute_response(src, n_trs)
        info.update(substitute_story=story, picked="--substitute-story" if a.substitute_story else
                    "numpy.random.default_rng(seed) uniform among substitute_candidates()",
                    candidates=substitute_candidates(tr_counts, TASK, n_trs, available),
                    substitute_response=str(src_path), substitute_trs=int(src.shape[0]))
    resp = resp.astype(orig.dtype, copy=False)
    data_test = out / "data_test"
    _write_hf5(data_test / "test_response" / a.subject / EXP / f"{TASK}.hf5", resp)
    info.update(control_response_sha256=sha256_array(resp), control_shape=list(resp.shape),
                written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "control.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[run_controls] {json.dumps({k: v for k, v in info.items() if k != 'candidates'})}", flush=True)

    # run_decoder.py reads config.DATA_TEST_DIR at run time, only for test_response/; everything else is unchanged
    config.DATA_TEST_DIR = str(data_test)
    script = decoding / "run_decoder.py"
    sys.argv = [str(script), "--subject", a.subject, "--experiment", EXP, "--task", TASK]
    runpy.run_path(str(script), run_name="__main__")
    return 0


# ---- _record: CPU ---------------------------------------------------------------------------------------------------

def control_verdict(per_metric):
    """{metric: z < 2} and whether all four are below (a missing z, null sd 0, counts as not below)."""
    below = {k: (m["z"] is not None and m["z"] < Z_MAX) for k, m in per_metric.items()}
    return below, bool(below) and all(below.values())


def inner_record(argv):
    ap = argparse.ArgumentParser(prog="run_controls.py _record", allow_abbrev=False)
    ap.add_argument("--subject", choices=rt.SUBJECTS, required=True)
    ap.add_argument("--controls", nargs="+", choices=CONTROLS, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--source-experiment", choices=SOURCES, required=True)
    ap.add_argument("--note")
    ap.add_argument("--results-root", type=Path)
    a = ap.parse_args(argv)

    def run_info(d):
        f = d / "run_info"
        return f.read_text().splitlines() if f.exists() else None

    controls = {}
    for c in a.controls:
        d = control_dir(a.runs, a.subject, c, a.seed)
        info = json.loads((d / "control.json").read_text())
        if info.get("seed") != a.seed:  # the decode that wrote this dir ran with another seed
            raise SystemExit(f"{d / 'control.json'} has seed {info.get('seed')}, expected {a.seed}")
        npz = d / "scores" / a.subject / EXP / f"{TASK}.npz"
        per_metric, n_null = rec.summarise(npz, TASK)
        below, at_null = control_verdict(per_metric)
        controls[c] = {"control": info, "n_null": n_null,
                       "metrics": per_metric, "z_below_2": below, "falls_to_null": at_null,
                       "decode_run": {"dir": str(d / "decode"), "run_info": run_info(d / "decode")},
                       "evaluate_run": {"dir": str(d / "evaluate"), "run_info": run_info(d / "evaluate")},
                       "scores_file": str(npz), "scores_sha256": rec.sha256_of(npz)}
    base_npz = a.runs / "scores" / a.subject / EXP / f"{TASK}.npz"  # the uncontrolled decode's scores
    base = None
    if base_npz.is_file():
        bm, bn = rec.summarise(base_npz, TASK)
        base = {"scores_file": str(base_npz), "scores_sha256": rec.sha256_of(base_npz), "n_null": bn,
                "z": {k: m["z"] for k, m in bm.items()}, "story": {k: m["story"] for k, m in bm.items()}}
    exploratory = a.seed != 0  # only seed 0, the pre-registered run, is judged by E5.5's criterion
    passed = None if exploratory else all(v["falls_to_null"] for v in controls.values())
    payload = {
        "dataset": "Tang et al. 2023: OpenNeuro ds003020 (training responses) and ds004510 (test responses, "
                   "TextGrids), plus the authors' Box zips (pipeline/datasets/tang2023.toml)",
        "upstream": [l for l in (REPO / "families" / FAMILY / "upstream.lock").read_text().split() if "@" in l][0],
        "patches": rec.change_names(),
        "source_experiment": a.source_experiment,
        "pipeline": f"control response -> run_decoder.py (beam 200, the subject's {a.source_experiment} models) -> "
                    "evaluate_predictions.py (20 s windows, fresh nulls for the control's predicted word times)",
        "split_units": {"story": f"{EXP}/{TASK} held out; the substitute is a training story of the same subject"},
        "n_participants": 1,
        "subjects": [a.subject],
        "seed": a.seed,
        **({"exploratory": True} if exploratory else {}),
        "metric": "story-level z = (score - null mean) / null sd on the repo's similarity scale (1 - WER for WER), "
                  "per control, for WER, BLEU-1, METEOR, BERTScore",
        a.subject: controls,
        "uncontrolled": base,
        "criterion": CRITERION_EXPLORATORY if exploratory else CRITERION,
        "passed": passed,
        "comparison": [],
        "comparison_note": "no published values for these controls (bench-added, SPEC.md section 5)",
        "record_commit": records.bench_commit(),
    }
    if a.note:
        payload["notes"] = [a.note]
    out = records.write_record(FAMILY, METHOD, a.run_id, payload, root=a.results_root)
    print(out)
    print(json.dumps({"subject": a.subject, "passed": passed,
                      "z": {c: {k: m["z"] for k, m in v["metrics"].items()} for c, v in controls.items()},
                      "uncontrolled_z": base and base["z"]}, indent=1), flush=True)
    return 0


def check_seed_of_dirs(a, runs):
    """--stage evaluate scores the decode in each control dir: refuse a dir whose control.json names another seed
    (as _record does), so that an evaluate never writes scores into a dir decoded with another seed."""
    for s in a.subjects:
        for c in a.controls:
            f = control_dir(runs, s, c, a.seed) / "control.json"
            seed = json.loads(f.read_text()).get("seed") if f.is_file() else None
            if seed != a.seed:
                raise SystemExit(f"{f}: seed {seed}, expected {a.seed} (no decode of this seed in that dir)")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_decode"]:
        return inner_decode(argv[1:])
    if argv[:1] == ["_record"]:
        return inner_record(argv[1:])
    a = parser().parse_args(argv)
    runs = runs_dir(os.environ)
    steps = plan(a, os.environ, runs)
    if a.stage == "evaluate" and not a.dry_run:
        check_seed_of_dirs(a, runs)
    for e, cmd in steps:
        line = " ".join(f"{k}={shlex.quote(v)}" for k, v in e.items()) + " " + shlex.join(cmd)
        print(f"[run_controls] {line}", flush=True)
        if a.dry_run:
            continue
        rc = subprocess.run(cmd, env={**os.environ, **e}).returncode
        if rc != 0:
            print(f"[run_controls] stopped: exit {rc}", flush=True)
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
