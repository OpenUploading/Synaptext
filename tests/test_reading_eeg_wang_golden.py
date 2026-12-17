"""Golden snapshots of the reading-EEG Wang runners: E2.2, E2.3 and E2.5 (docs/design/dev-layer.md section 4, decision 2).

Each runner's main() runs here as `synaptext run <id> --gpu <card> -- <args>` would start it, with every `bash -c` it
starts stubbed: no GPU, no data, no wang env. The stubs write the files the runner reads back (checkpoint and config
names, result files, scores), so it walks its whole plan: three seeds, every training, every evaluation cell, every
CPU scorer. Each subprocess call is recorded:

- `script`: the whole `bash -c` line: env file, cwd, HOME, and the upstream_shim.py / scorer argv;
- `cwd`, and `log` (the file its output goes to);
- `env`: what the subprocess gets, against the environment the runner started with (taken before main() runs, so a
  change the runner makes to os.environ in-process shows too). `set` holds the workspace variables and every
  variable whose value differs from that start; `unset` the ones it drops. A call that passes no env records
  `inherit` when os.environ is still the start, and otherwise `inherit: true` with the same `set` / `unset`.

With the stand-in HOME links, that is compared byte for byte with tests/golden/reading_eeg/<experiment>.json. The
dev layer may change these runners only in the ways decision 2 permits (an explicit `src=` parameter, spec dicts,
sidecars, lineage), and each such change must leave these snapshots unchanged.

The goldens were generated from main fcebe32's unchanged runner code. A PR that changes a golden shows the
diff of the golden in its description and names which permitted change (docs/design/dev-layer.md section 4, decision 2)
it is; a golden is never regenerated to make a failing test pass without that.

Not covered here: the per-seed stages of pipeline/pipelines/zuco.toml (`--resume --seeds N [--methods wang]`) and
its aggregate stage (`--device cpu --resume`), which call the same functions with other arguments (a later release adds them).

Machine paths are normalised (`<ROOT>` for the workspace, `<REPO>` for the checkout). Each runner runs twice, in two
workspaces of different depth, and both must give the same snapshot.

A missing or different golden fails, printing a diff and the new snapshot as gzip + base64 (tests run on a site,
not on the Mac). To write it, either run with SYNAPTEXT_UPDATE_GOLDENS=1 in a checkout (it is read before the test clears
the SYNAPTEXT_* and BENCH_* variables), or decode the printed blob:
    echo '<blob>' | base64 -d | gunzip > tests/golden/reading_eeg/<experiment>.json
"""
import base64
import difflib
import gzip
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from synaptext.paths import REPO
from families.reading_eeg import eeg2text as E
from families.reading_eeg import run_e22, run_e23, run_e25

GOLDEN = REPO / "tests" / "golden" / "reading_eeg"
RUN_ID = "20260101T000000Z"
REAL_RUN = subprocess.run

# (experiment, the module `synaptext run` starts, the module whose globals main() uses, main, the arguments `synaptext run`
# passes: the experiment's args in pipeline/experiments.toml plus the GPU arguments of a whole run, as the runners'
# usage docstrings give them (run_e22.py, run_e25.py) and `synaptext reproduce` passes them (recipes::run_args):
# `--device cuda`, and `--grad-ckpt t5` for the T5 arm of E2.5. pipeline/pipelines/zuco.toml has no whole-run stage:
# its seed stages pass `--resume <run_id> --seeds N`, and its record stages `--device cpu --resume <run_id>` with no
# `--seeds`; neither is covered here, see the docstring)
CASES = [
    ("E2.2", "families.reading_eeg.run_e22", run_e22, lambda: run_e22.main(), ["--device", "cuda"]),
    ("E2.3", "families.reading_eeg.run_e23", run_e22, lambda: run_e22.main(run_e23.SPEC), ["--device", "cuda"]),
    ("E2.5", "families.reading_eeg.run_e25", run_e25, lambda: run_e25.main(), ["--device", "cuda", "--grad-ckpt", "t5"]),
]
PICKLE_TASKS = ("task1-SR", "task2-NR", "task3-TSR", "task2-NR-2.0")

TRAIN_LOG = ("[INFO]using subjects:  ['ZAB', 'ZDM']\n[INFO]initializing a train set...\n"
             "++ adding task to dataset, now we have: 8\n[INFO]initializing a dev set...\n"
             "++ adding task to dataset, now we have: 1\nBest val loss: 0.5\n"
             "[shim] CUDA peak reserved 100 MiB, peak allocated 90 MiB\n")
WANG_SCORES = {"bleu-1": 0.1, "bleu-2": 0.05, "bleu-3": 0.02, "bleu-4": 0.01, "rouge1_fmeasure": 10.0,
               "rouge1_precision": 10.0, "rouge1_recall": 10.0, "wer": 0.9}
NEUSPEECH_SCORES = "".join(
    f"corpus_bleu_score{s} = [0.1, 0.05, 0.02, 0.01]\nrouge_scores{s} = {{'rouge-1': {{'f': 0.1, 'p': 0.1, 'r': 0.1}}}}\n"
    f"sacre_blue_score{s} = {{'score': 1.0}}\nwer_scores{s} = 0.9\ncer_scores{s} = 0.8\n" for s in ("", "_with_tf"))


def opt(args, name):
    return args[args.index(name) + 1] if name in args else None


def fake_shim(args, cwd, env, out):
    """upstream_shim.py train|eval: the checkpoint, config and result files upstream would write."""
    rest = args[args.index("--") + 1:]
    if args[0] == "train":
        model, task, train_input = opt(rest, "--model_name"), opt(rest, "--task_name"), opt(rest, "--train_input")
        name = E.save_name("neuspeech" if train_input else "wang", model, task, float(opt(rest, "-lr1")),
                           float(opt(rest, "-lr2")), int(opt(rest, "--num_epoch_step1")),
                           int(opt(rest, "--num_epoch_step2")), int(opt(rest, "-b")), train_input)
        ckpt = cwd / "checkpoints" / "decoding" / "best" / f"{name}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt.write_bytes(b"")
        cfg = cwd / "config" / "decoding" / f"{name}.json"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(json.dumps({"model_name": model, "task_name": task, "train_input": train_input}))
        out.write(TRAIN_LOG + ("[shim] gradient checkpointing on for T5Translator\n"
                               if opt(args, "--grad-ckpt") else ""))
        return
    cfg = json.loads(Path(opt(rest, "--config_path")).read_text())
    if opt(args, "--pairs-out"):
        Path(opt(args, "--pairs-out")).write_text("{}")
    if "NeuSpeech" in opt(args, "--src"):
        p = E.neuspeech_score_path(cwd, cfg["task_name"], cfg["model_name"], cfg["train_input"],
                                   opt(rest, "--test_input"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(NEUSPEECH_SCORES)
        return
    p = E.wang_result_path(cwd, cfg["task_name"], cfg["model_name"], opt(rest, "-tf") == "True",
                           opt(rest, "-n") == "True")
    p.write_text(json.dumps(WANG_SCORES))
    p.with_suffix(".txt").write_text("Predicted: a b\nTrue: a c\n")
    if env.get("SYNAPTEXT_DECODE_IDS_OUT"):
        Path(env["SYNAPTEXT_DECODE_IDS_OUT"]).write_text("")


def fake_bleu_matched(args, cwd, env, out):
    Path(opt(args, "--out")).write_text(json.dumps({"bleu1": 0.1, "bleu2": 0.05, "bleu3": 0.02, "bleu4": 0.01,
                                                    "targets_from": "ids", "predictions_from": "ids",
                                                    "impl": "golden stub"}))


def fake_overlap(args, cwd, env, out):
    Path(opt(args, "--out")).write_text(json.dumps({"total": {"in_any_train": 0, "test_sentences": 1,
                                                              "in_any_train_fuzzy_0.9": 0}}))


def fake_split(args, cwd, env, out):
    root = Path(opt(args, "--out-root"))
    tasks = {}
    for d in ("task1-SR", "task2-NR", "task3-TSR"):
        p = root / d / "pickle" / f"{d}-dataset.pickle"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
        tasks[d] = {"n_slots_in": 1, "n_slots_kept": 1, "n_dropped": 0, "dividers": {}, "output_sha256": "0",
                    "splits": {"test": {"n_sentence_slots": 1, "sha256_sentences_in_order": "0"}}}
    (root / "split_manifest.json").write_text(json.dumps({"dropped_by_reason": {}, "tasks": tasks, "inputs": {}}))


FAKES = {"upstream_shim.py": fake_shim, "bleu_matched.py": fake_bleu_matched, "cross_task_overlap.py": fake_overlap,
         "make_disjoint_split.py": fake_split}


class Recorder:
    """Stands in for subprocess.run: records every `bash -c` and runs its stub; anything else runs for real."""

    def __init__(self, base: dict):
        self.base = base
        self.start = dict(os.environ)  # the runner's environment before main(): later in-process changes are diffs
        self.calls = []

    def _diff(self, env) -> dict:
        return {"set": {k: v for k, v in sorted(env.items()) if k in self.base or self.start.get(k) != v},
                "unset": sorted(k for k in self.start if k not in env)}

    def __call__(self, cmd, *a, **kw):
        if not (isinstance(cmd, list) and cmd[:2] == ["bash", "-c"]):
            return REAL_RUN(cmd, *a, **kw)
        script, cwd, env, out = cmd[2], kw.get("cwd"), kw.get("env"), kw.get("stdout")
        toks = shlex.split(script)
        prog, args = Path(toks[toks.index("-u") + 1]).name, toks[toks.index("-u") + 2:]
        assert prog in FAKES, f"an unexpected subprocess: {script}"
        if env is None:
            env_rec = "inherit" if dict(os.environ) == self.start else {"inherit": True, **self._diff(os.environ)}
        else:
            env_rec = self._diff(env)
        self.calls.append({"script": script, "cwd": None if cwd is None else str(cwd), "env": env_rec,
                           "log": getattr(out, "name", None)})
        FAKES[prog](args, Path(cwd) if cwd is not None else None, env if env is not None else os.environ, out)
        return subprocess.CompletedProcess(cmd, 0)


def snapshot(monkeypatch, root: Path, experiment: str, name: str, module, main, argv: list) -> str:
    """Runs one runner in workspace `root` with every subprocess stubbed; returns the normalised snapshot."""
    for k in list(os.environ):
        if k.startswith(("SYNAPTEXT_", "BENCH_", "RE_")) or k == "CUDA_VISIBLE_DEVICES":
            monkeypatch.delenv(k)
    # what `synaptext run <id> --gpu 0` exports to a job (crates/bench-cli/src/jobs/supervise.rs), workspace included
    base = {"SYNAPTEXT_ROOT": root, "SYNAPTEXT_DATA": root / "datasets", "SYNAPTEXT_RUNS": root / "runs",
            "SYNAPTEXT_PROFILE": "site", "HOME": root / "home", "SYNAPTEXT_JOB_ID": "golden", "SYNAPTEXT_GPU_GRANTED": "0",
            "SYNAPTEXT_GPU_MEM_MIB": "15360", "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    for k, v in base.items():
        monkeypatch.setenv(k, str(v))
    for d in PICKLE_TASKS:
        p = root / "datasets" / "zuco" / "derived" / "wang" / d / "pickle" / f"{d}-dataset.pickle"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    rec = Recorder(base)
    monkeypatch.setattr(subprocess, "run", rec)
    monkeypatch.setattr(module, "new_run_id", lambda tag: f"{RUN_ID}-{tag}")
    written = []
    monkeypatch.setattr(module, "write_record", lambda *a, **k: written.append(a) or root / "record.json")
    monkeypatch.setattr(sys, "argv", [name] + argv)
    main()
    assert len(written) == 1, "the runner wrote no record: it did not finish its plan"
    method, run_id = written[0][1], written[0][2]
    raw = root / "runs" / E.FAMILY / method / run_id
    links = {str(p.relative_to(raw)): os.readlink(p) for p in sorted((raw / "home").rglob("*")) if p.is_symlink()}
    doc = {"experiment": experiment, "module": name, "argv": argv, "run_id": run_id, "home_links": links,
           "calls": rec.calls}
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    return text.replace(str(root), "<ROOT>").replace(str(REPO), "<REPO>")


@pytest.mark.parametrize("experiment,name,module,main,argv", CASES, ids=[c[0] for c in CASES])
def test_wang_runner_invocations_match_the_golden(monkeypatch, tmp_path, experiment, name, module, main, argv):
    update = os.environ.get("SYNAPTEXT_UPDATE_GOLDENS") == "1"
    first = snapshot(monkeypatch, tmp_path / "a" / "w", experiment, name, module, main, argv)
    with monkeypatch.context() as m:
        second = snapshot(m, tmp_path / "bb" / "deeper" / "w2", experiment, name, module, main, argv)
    assert first == second, "the snapshot depends on the workspace path"
    assert "<ROOT>" in first and str(tmp_path) not in first
    golden = GOLDEN / f"{experiment}.json"
    if update:
        golden.parent.mkdir(parents=True, exist_ok=True)
        golden.write_text(first)
    blob = base64.b64encode(gzip.compress(first.encode(), mtime=0)).decode()
    if not golden.exists():
        pytest.fail(f"no golden {golden.relative_to(REPO)}; this run's snapshot, gzip + base64:\n{blob}")
    want = golden.read_text()
    if first != want:
        diff = "".join(list(difflib.unified_diff(want.splitlines(True), first.splitlines(True), "golden", "now"))[:200])
        pytest.fail(f"{experiment}: the runner's subprocess calls changed\n{diff}\nnew snapshot, gzip + base64:\n{blob}")


def test_an_in_process_env_change_of_the_runner_shows_in_the_snapshot(monkeypatch, tmp_path):
    """A runner that sets or drops a variable in os.environ changes what every subprocess gets: the snapshot shows it,
    for calls that pass an env built from os.environ and for calls that pass none."""
    golden = GOLDEN / "E2.5.json"  # E2.5: its split builder is called without env=, the trainings with one
    if not golden.exists():
        pytest.skip("the golden is written by test_wang_runner_invocations_match_the_golden first")
    assert "inherit" in [c["env"] for c in json.loads(golden.read_text())["calls"]]

    def mutating_main():
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        monkeypatch.delenv("CUDA_DEVICE_ORDER")
        run_e25.main()

    got = snapshot(monkeypatch, tmp_path / "w", "E2.5", "families.reading_eeg.run_e25", run_e25, mutating_main,
                   ["--device", "cuda", "--grad-ckpt", "t5"])
    assert got != golden.read_text()
    envs = [c["env"] for c in json.loads(got)["calls"]]
    assert "inherit" not in envs, "a call without env= must show the change as well"
    assert any(e.get("inherit") for e in envs)
    assert all(e["set"].get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" for e in envs), envs[:2]
    assert all("CUDA_DEVICE_ORDER" in e["unset"] for e in envs), envs[:2]

    # the Recorder alone: a call without env= before and after an in-process change
    monkeypatch.setitem(FAKES, "noop.py", lambda *a: None)
    rec = Recorder({})
    rec(["bash", "-c", "exec python -u /x/noop.py"])
    monkeypatch.setenv("SYNAPTEXT_GOLDEN_PROBE", "1")
    rec(["bash", "-c", "exec python -u /x/noop.py"])
    assert [c["env"] for c in rec.calls] == ["inherit", {"inherit": True, "set": {"SYNAPTEXT_GOLDEN_PROBE": "1"},
                                                          "unset": []}]


def test_every_upstream_step_is_in_the_e22_golden():
    """The E2.2 golden covers its whole plan: 3 trainings, 8 eval cells per seed, a scorer per cell, one overlap."""
    golden = GOLDEN / "E2.2.json"
    if not golden.exists():
        pytest.skip("the golden is written by test_wang_runner_invocations_match_the_golden first")
    progs = []
    for c in json.loads(golden.read_text())["calls"]:
        toks = shlex.split(c["script"])
        prog, first_arg = Path(toks[toks.index("-u") + 1]).name, toks[toks.index("-u") + 2]
        progs.append((prog, first_arg if prog == "upstream_shim.py" else None))
    assert progs.count(("upstream_shim.py", "train")) == 3
    assert progs.count(("upstream_shim.py", "eval")) == 24
    assert progs.count(("bleu_matched.py", None)) == 24
    assert progs.count(("cross_task_overlap.py", None)) == 1
