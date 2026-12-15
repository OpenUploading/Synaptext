"""families/semantic_fmri/run_tang2023.py, the `module` of E5.2/E5.3/E5.6: the toml args parse, no option trips
synaptext run's extra-argument filters, the stage plan under a bench GPU grant and by hand (model fitting on the GPU
only), and a --dry-run smoke run. Also gpu_launch.py's bench mode (no second gate). The CPU guards of patch 0006 and gpu_launch.py are in test_semantic_fmri_ridge_gpu.py."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from synaptext.paths import REPO
from families.semantic_fmri import gpu_launch
from families.semantic_fmri import run_tang2023 as rt

FAM = REPO / "families" / "semantic_fmri"
SYNAPTEXT_ENV = {"SYNAPTEXT_JOB_ID": "J1", "SYNAPTEXT_GPU_GRANTED": "4", "SYNAPTEXT_GPU_MEM_MIB": "12288"}
NOWHERE = Path("/nonexistent")


def toml_args(exp_id):
    """The `args` array of one experiment in pipeline/experiments.toml (TOML string arrays are JSON)."""
    text = (REPO / "pipeline" / "experiments.toml").read_text()
    block = text.split(f'id = "{exp_id}"', 1)[1].split("[[experiment]]", 1)[0]
    assert re.search(r'^module = "families\.semantic_fmri\.run_tang2023"$', block, re.M)
    return json.loads(re.search(r"^args = (\[.*\])$", block, re.M).group(1))


def run_plan(argv, env):
    return rt.plan(rt.parser().parse_args(argv), env, NOWHERE)


@pytest.mark.parametrize("exp_id", ["E5.2", "E5.3", "E5.6"])
def test_experiment_args_parse(exp_id):
    a = rt.parser().parse_args(toml_args(exp_id))
    assert a.subjects and a.stage == "all"


def _abbreviates(name, target, min_len):  # crates/bench-cli/src/config.rs
    return len(name) >= min_len and target.startswith(name)


def test_no_option_trips_bench_run_filters():
    longs = [s[2:] for act in rt.parser()._actions for s in act.option_strings if s.startswith("--")]
    for name in longs:
        assert not _abbreviates(name, "gpu", 1) and not _abbreviates(name, "device", 1), name
        assert not (_abbreviates(name, "jobs", 1) or _abbreviates(name, "n-jobs", 3) or _abbreviates(name, "n_jobs", 3))


def test_plan_under_bench_uses_the_grant_and_gpu_mem_mib():
    steps = run_plan(toml_args("E5.3"), SYNAPTEXT_ENV)
    assert [(c[2], c[3], c[4]) for _, c in steps] == [
        (s, "4", st) for s in ("S2", "S3") for st in ("decode", "evaluate", "record")]
    assert all(c[1] == str(FAM / "run_decode.sh") for _, c in steps)
    assert {e["PEAK_MIB"] for e, _ in steps} == {"12288"} and {e["NULL"] for e, _ in steps} == {"200"}
    assert {e["EXP"] + "/" + e["TASK"] for e, _ in steps} == {"perceived_speech/wheretheressmoke"}
    ids = {c[2]: e["RUN_ID"] for e, c in steps}
    assert ids["S2"].endswith("-tang2023-s2") and ids["S3"].endswith("-tang2023-s3")


def test_extra_subjects_after_the_toml_args_narrow_the_run():
    # synaptext run E5.3 --gpu N -- --subjects S2: extra args come after the toml's, and the last --subjects wins
    steps = run_plan(toml_args("E5.3") + ["--subjects", "S2"], SYNAPTEXT_ENV)
    assert [(c[2], c[4]) for _, c in steps] == [("S2", "decode"), ("S2", "evaluate"), ("S2", "record")]


def test_models_under_bench_run_on_the_granted_card():
    steps = run_plan(toml_args("E5.3") + ["--subjects", "S2", "--stage", "models"], SYNAPTEXT_ENV)
    assert steps == [({"PEAK_MIB": "12288", "THREADS": "2"}, ["bash", str(FAM / "run_models.sh"), "S2", "4", "models"])]


def test_plan_refusals():
    with pytest.raises(SystemExit, match="--card"):
        run_plan(["--subjects", "S3", "--stage", "models"], {})  # model fitting is GPU only, also by hand
    with pytest.raises(SystemExit, match="exactly one"):
        run_plan(["--subjects", "S3", "--stage", "models"], {**SYNAPTEXT_ENV, "SYNAPTEXT_GPU_GRANTED": ""})
    with pytest.raises(SystemExit, match="differs"):
        run_plan(["--subjects", "S2", "--card", "0"], SYNAPTEXT_ENV)
    with pytest.raises(SystemExit, match="exactly one"):
        run_plan(["--subjects", "S2"], {**SYNAPTEXT_ENV, "SYNAPTEXT_GPU_GRANTED": "4,5"})
    with pytest.raises(SystemExit, match="gpu_mem_mib"):
        run_plan(["--subjects", "S2"], {**SYNAPTEXT_ENV, "SYNAPTEXT_GPU_MEM_MIB": ""})
    with pytest.raises(SystemExit, match="--card"):
        run_plan(["--subjects", "S2"], {})
    with pytest.raises(SystemExit, match="one subject"):
        run_plan(["--subjects", "S2", "S3", "--run-id", "x", "--card", "1"], {})


def test_plan_by_hand():
    steps = run_plan(["--subjects", "S3", "--stage", "models", "--card", "5", "--threads", "4"], {})
    assert steps == [({"PEAK_MIB": str(rt.e53_gpu_mem_mib()), "THREADS": "4"},
                      ["bash", str(FAM / "run_models.sh"), "S3", "5", "models"])]
    steps = run_plan(["--subjects", "S1", "--card", "2", "--peak-mib", "8000", "--note", "n", "--run-id", "r"], {})
    assert [c[3:] for _, c in steps] == [["2", "decode"], ["2", "evaluate"], ["2", "record"]]
    assert steps[-1][0] == {"EXP": "perceived_speech", "TASK": "wheretheressmoke", "NULL": "200", "RUN_ID": "r",
                            "PEAK_MIB": "8000", "RECORD_NOTE": "n"}
    steps = run_plan(["--subjects", "S1", "--stage", "record"], {})  # CPU only: no card needed
    assert [c[3:] for _, c in steps] == [["-", "record"]] and "PEAK_MIB" not in steps[0][0]


def test_secondary_experiments_end_with_one_secondary_record():
    # E5.6: no record_tang2023.py per task; one secondary.py record per subject after every task (more in
    # test_semantic_fmri_secondary.py)
    steps = run_plan(["--subjects", "S1", "--experiments", "perceived_movie", "--tasks", "laluna", "presto"],
                     SYNAPTEXT_ENV)
    assert [(e["TASK"], c[4]) for e, c in steps[:-1]] == [
        ("laluna", "decode"), ("laluna", "evaluate"), ("presto", "decode"), ("presto", "evaluate")]
    assert steps[-1][1][1:5] == ["-m", "families.semantic_fmri.secondary", "--subjects", "S1"]


def test_dry_run_smoke():
    env = {k: v for k, v in os.environ.items() if not k.startswith("SYNAPTEXT_GPU") and k != "SYNAPTEXT_JOB_ID"}
    r = subprocess.run([sys.executable, "-m", "families.semantic_fmri.run_tang2023", *toml_args("E5.2"), "--card", "0",
                        "--dry-run"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("[run_tang2023] ")]
    assert len(lines) == 3 and all("run_decode.sh S1 0" in line for line in lines)
    assert lines[0].endswith(" decode") and lines[2].endswith(" record")
    assert f"PEAK_MIB={rt.e53_gpu_mem_mib()}" in lines[0]


def test_gpu_launch_bench_mode():
    assert gpu_launch.bench_mode(4, SYNAPTEXT_ENV) is True
    assert gpu_launch.bench_mode(4, {}) is False  # by hand: gate and notes in gpu_launch
    with pytest.raises(SystemExit) as e:
        gpu_launch.bench_mode(0, SYNAPTEXT_ENV)
    assert e.value.code == 4


def test_no_cpu_path_to_fit_or_decode_is_left():
    # run_s1_cpu.sh / run_cpu.sh ran train_WR.py, train_EM.py and the CPU smoke decode; all three are gone
    for name in ("run_s1_cpu.sh", "run_cpu.sh", "smoke_decode.py"):
        assert not (FAM / name).exists(), name
    for name in ("run_models.sh", "run_decode.sh"):
        body = (FAM / name).read_text().split("set -euo pipefail", 1)[1]
        assert "run_gpu.sh" in body and "run_cpu" not in body, name
