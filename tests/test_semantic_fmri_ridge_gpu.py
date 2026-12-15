"""Patch 0006 (semantic_fmri, Tang 2023): model fitting on the GPU in float64 torch, and no fit, decode or evaluation
on CPU.

Equivalence: the pristine upstream decoding/ is copied into a tmp dir, the family's whole patch series is applied to
the copy and families/semantic_fmri/ridge_torch.py is copied in, as setup.sh builds the working copy;
families/semantic_fmri/ridge_equiv.py then runs upstream's numpy ridge.py and that ridge_torch.py
on a small seeded problem in the tang2023 env (numpy + torch; the core env has no torch) and checks identical chosen
alphas and random state, and weights and fit metrics within tight tolerances.
  - torch on CPU: only where the family is set up (needs the tang2023 env and the pristine upstream clone). Tiny: a check, not training.
  - CUDA: needs SEMDEC_TEST_GPU=<card>, which the E5.3 pipeline's stage e53-ridge-gpu-test sets to its card
    (pipeline/pipelines/e53.toml); with it set, a missing env or clone fails the test instead of skipping it. The run
    goes through run_gpu.sh, so synaptext.gpu gates the card and writes the reservation notes; a refused card skips
    the test. It never picks or waits for a card itself.

CPU guards: gpu_launch.require_cuda() (every GPU stage starts there) and the patched train_EM.py, train_WR.py,
run_decoder.py and evaluate_predictions.py exit non-zero unless SEMDEC_DEVICE=cuda and CUDA is available, so a job
that lost its card fails instead of falling back to patch 0001's CPU default. No test here touches a card: they hide
every card (CUDA_VISIBLE_DEVICES="").
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the core and tang2023 envs install tomli
    import tomli as tomllib

from synaptext.paths import REPO
from families.semantic_fmri import gpu_launch

FAM = REPO / "families" / "semantic_fmri"
EDITS = FAM / "edits"
SYNAPTEXT_ROOT = Path(os.environ.get("SYNAPTEXT_ROOT", "/nonexistent"))
TANG_PY = SYNAPTEXT_ROOT / "envs" / "tang2023" / "bin" / "python"
PRISTINE = SYNAPTEXT_ROOT / "upstream" / "semantic-decoding"
SET_UP = TANG_PY.exists() and (PRISTINE / "decoding" / "utils_ridge").is_dir()
needs_tang_env = pytest.mark.skipif(not SET_UP, reason="needs the tang2023 env and the pristine upstream clone")
REFUSAL = "refusing to run on CPU"
_CARD_ENV = ("SYNAPTEXT_JOB_ID", "SYNAPTEXT_GPU_GRANTED", "SYNAPTEXT_GPU_MEM_MIB", "CUDA_VISIBLE_DEVICES", "SEMDEC_DEVICE")


def series():
    """The edit files of edits/series, in order: the changes setup.sh applies to the upstream (docs/span-edits.md)."""
    return [ln.split()[0] for ln in (EDITS / "series").read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]


def bench_cli():
    """The synaptext CLI that applies the edit files, found as families/lib/workspace.sh's bench_bin finds it."""
    for c in (os.environ.get("SYNAPTEXT_BIN"), SYNAPTEXT_ROOT / "bin" / "synaptext", shutil.which("synaptext")):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def env_without_a_card(**extra):
    """This environment minus bench's grant and any card or device choice, every card hidden, plus extra."""
    env = {k: v for k, v in os.environ.items() if k not in _CARD_ENV and not k.startswith("SEMDEC_")}
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    return {**env, **extra}


def test_patch_0006_is_last_in_the_series_and_touches_only_device_and_fitting_code():
    names = series()
    assert names[-1].startswith("0006-") and (EDITS / names[-1]).is_file()
    text = (EDITS / names[-1]).read_text()
    doc = tomllib.loads(text)
    files = {e["file"] for e in doc["edit"]}
    assert sorted(files) == ["decoding/config.py", "decoding/evaluate_predictions.py", "decoding/run_decoder.py",
                             "decoding/train_EM.py", "decoding/train_WR.py", "decoding/utils_ridge/ridge.py"]
    assert [(a["file"], (EDITS / a["from"]).resolve()) for a in doc["add"]] == \
        [("decoding/utils_ridge/ridge_torch.py", (FAM / "ridge_torch.py").resolve())]
    assert "float32" not in text and ".half()" not in text
    # The GPU ridge itself is our own file (setup.sh copies it in), in float64 throughout.
    ours = (FAM / "ridge_torch.py").read_text()
    assert "torch.float64" in ours and "float32" not in ours and ".half()" not in ours


@pytest.fixture(scope="module")
def trees(tmp_path_factory):
    """(pristine copy, copy with the whole edit series applied as setup.sh applies it), each holding decoding/. The
    tests that need the family's setup skip before they get here without it; the CUDA test, asked for with a card,
    fails here instead."""
    assert SET_UP, f"the tang2023 env ({TANG_PY}) or the pristine clone ({PRISTINE}/decoding/utils_ridge) is missing"
    bench = bench_cli()
    assert bench, "no synaptext CLI to apply the edit files: set SYNAPTEXT_BIN or build it"
    base = tmp_path_factory.mktemp("semdec")
    up, pt = base / "upstream", base / "patched"
    shutil.copytree(PRISTINE / "decoding", up / "decoding")
    shutil.copytree(PRISTINE / "decoding", pt / "decoding")
    r = subprocess.run([bench, "_span_edits", "apply", "--to", str(pt), str(EDITS / "series")], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-3000:]
    assert (pt / "decoding" / "utils_ridge" / "ridge_torch.py").read_bytes() == (FAM / "ridge_torch.py").read_bytes()
    return up, pt


def parse(text, tag="RIDGE_EQUIV "):
    lines = [ln for ln in text.splitlines() if ln.startswith(tag)]
    assert len(lines) == 1, text[-3000:]
    return json.loads(lines[0][len(tag):])


def assert_equivalent(res):
    failed = {k: v for k, v in res["checks"].items() if not v["pass"]}
    assert res["ok"] and not failed, json.dumps(failed, indent=1)
    assert len([k for k in res["checks"] if k.startswith("bootstrap_ridge_")]) == 4
    assert res["problem"]["rank"] == res["problem"]["N"] - 2  # singcutoff truncation exercised


def test_the_ridge_test_pipeline_runs_e53s_stage_unchanged():
    # pipeline/pipelines/e53_ridge_test.toml runs E5.3's stage e53-ridge-gpu-test alone (families/semantic_fmri/
    # azure_ridge_test.sh); it must stay the same stage.
    stages = {}
    for name in ("e53", "e53_ridge_test"):
        with open(REPO / "pipeline" / "pipelines" / f"{name}.toml", "rb") as fh:
            stages[name] = [s for s in tomllib.load(fh)["stage"] if s["name"] == "e53-ridge-gpu-test"]
    assert len(stages["e53"]) == 1 and stages["e53_ridge_test"] == stages["e53"]


# ---- torch vs upstream numpy ----

@needs_tang_env
def test_torch_cpu_matches_upstream_numpy(trees):
    up, pt = trees
    r = subprocess.run(["nice", "-n", "10", str(TANG_PY), "-I", str(FAM / "ridge_equiv.py"), "--upstream", str(up),
                        "--patched", str(pt), "--device", "cpu"], env=env_without_a_card(), capture_output=True,
                       text=True, timeout=600)
    res = parse(r.stdout)
    print("RIDGE_EQUIV " + json.dumps(res, sort_keys=True))
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert res["device"] == "cpu" and res["checks"]["patched_numpy_path_identical"]["pass"]
    assert_equivalent(res)


@pytest.mark.skipif(not os.environ.get("SEMDEC_TEST_GPU"),
                    reason="needs SEMDEC_TEST_GPU=<card>: runs in the E5.3 pipeline's stage e53-ridge-gpu-test")
def test_cuda_matches_upstream_numpy(trees, tmp_path):
    up, pt = trees
    card = os.environ["SEMDEC_TEST_GPU"]
    run = tmp_path / "run"
    env = {k: v for k, v in os.environ.items() if k not in ("SYNAPTEXT_JOB_ID", "SYNAPTEXT_GPU_GRANTED")}
    r = subprocess.run(["bash", str(FAM / "run_gpu.sh"), card, "2048", str(run), "patch 0006 equivalence test (tiny)",
                        str(FAM / "ridge_equiv.py"), "--upstream", str(up), "--patched", str(pt), "--device", "cuda"],
                       env=env, capture_output=True, text=True, timeout=900)
    log = (run / "log").read_text() if (run / "log").exists() else ""
    if r.returncode == 4:
        pytest.skip(f"GPU {card} refused by the gate: {log.strip()[-500:]}")
    res = parse(log)
    print("RIDGE_EQUIV " + json.dumps(res, sort_keys=True))
    assert r.returncode == 0, log[-3000:] + r.stderr[-3000:]
    assert res["device"] == "cuda" and res["gpu"]
    assert_equivalent(res)


# ---- no fit, decode or evaluation on CPU ----

def test_gpu_launch_refuses_to_start_a_script_without_cuda():
    for env, available in (({}, True), ({"SEMDEC_DEVICE": "cpu"}, True), ({"SEMDEC_DEVICE": ""}, True),
                           ({"SEMDEC_DEVICE": "cuda"}, False), ({}, False)):
        with pytest.raises(SystemExit, match=REFUSAL):
            gpu_launch.require_cuda(env, cuda_available=available)
    assert gpu_launch.require_cuda({"SEMDEC_DEVICE": "cuda"}, cuda_available=True) == "cuda"


@needs_tang_env
def test_gpu_launch_never_runs_the_script_when_the_granted_card_is_gone(tmp_path):
    # A bench run job (gate and notes by bench, so nothing is written to the reservation file) whose card is not
    # visible: CUDA is unavailable, and the script must not start.
    script = tmp_path / "fit.py"
    script.write_text("import pathlib, sys\npathlib.Path(sys.argv[1]).write_text('fitted')\n")
    env = env_without_a_card(SYNAPTEXT_JOB_ID="T1", SYNAPTEXT_GPU_GRANTED="0", SYNAPTEXT_GPU_MEM_MIB="1024", SEMDEC_DEVICE="cuda")
    r = subprocess.run([str(TANG_PY), "-I", str(FAM / "gpu_launch.py"), "--card", "0", "--label", "test",
                        "--run-dir", str(tmp_path), str(script), str(tmp_path / "ran")], env=env, capture_output=True,
                       text=True, timeout=300)
    assert r.returncode != 0 and REFUSAL in r.stderr, r.stdout[-1500:] + r.stderr[-1500:]
    assert not (tmp_path / "ran").exists()
    assert "[gpu_launch] device cuda" not in r.stdout


SCRIPT_ARGS = {
    "train_EM.py": ["--subject", "S2", "--gpt", "perceived"],
    "train_WR.py": ["--subject", "S2"],
    "run_decoder.py": ["--subject", "S2", "--experiment", "perceived_speech", "--task", "wheretheressmoke"],
    "evaluate_predictions.py": ["--subject", "S2", "--experiment", "perceived_speech", "--task", "wheretheressmoke",
                                "--null", "200"],
}


@needs_tang_env
@pytest.mark.parametrize("device", ["unset", "cuda"], ids=["SEMDEC_DEVICE-unset", "SEMDEC_DEVICE-cuda-no-card"])
@pytest.mark.parametrize("script", list(SCRIPT_ARGS))
def test_patched_scripts_refuse_to_run_on_cpu(trees, tmp_path, script, device):
    # Unset: patch 0001's CPU default. cuda with every card hidden: a job that lost its card. Both must exit non-zero
    # at the guard, before reading any data or writing any output.
    _, pt = trees
    out = {k: str(tmp_path / k) for k in ("SEMDEC_MODEL_DIR", "SEMDEC_RESULT_DIR", "SEMDEC_SCORE_DIR")}
    env = env_without_a_card(**out, NLTK_DATA=str(SYNAPTEXT_ROOT / "cache" / "nltk"), HF_HUB_OFFLINE="1",
                             TRANSFORMERS_OFFLINE="1", **({"SEMDEC_DEVICE": "cuda"} if device == "cuda" else {}))
    env.pop("PYTHONPATH", None)  # not -I: upstream scripts import their siblings from the script's directory
    r = subprocess.run([str(TANG_PY), str(pt / "decoding" / script), *SCRIPT_ARGS[script]],
                       cwd=pt / "decoding", env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and f"{script}: {REFUSAL}" in r.stderr, r.stderr[-1500:]
    assert not any(Path(p).exists() for p in out.values())
