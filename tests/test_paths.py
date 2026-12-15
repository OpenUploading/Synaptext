import io
import os
import subprocess
import sys

import pytest

import synaptext
from synaptext import paths

VARS = ("SYNAPTEXT_ROOT", "SYNAPTEXT_DATA", "SYNAPTEXT_RUNS")


@pytest.fixture
def home(tmp_path, monkeypatch):
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_default_workspace_under_home(home):
    assert paths.workspace_root() == home / ".synaptext"
    assert paths.data_root() == home / ".synaptext" / "datasets"
    assert paths.runs_root() == home / ".synaptext" / "runs"


def test_site_variables_are_used_as_they_are(home, monkeypatch):
    monkeypatch.setenv("SYNAPTEXT_ROOT", "/data/B")
    monkeypatch.setenv("SYNAPTEXT_DATA", "/data/B/datasets")
    monkeypatch.setenv("SYNAPTEXT_RUNS", "/data/B/runs")
    assert (paths.workspace_root(), paths.data_root(), paths.runs_root()) == (
        paths.Path("/data/B"), paths.Path("/data/B/datasets"), paths.Path("/data/B/runs"))


def test_bench_root_alone_puts_data_and_runs_under_it(home, monkeypatch):
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(home / "w"))
    assert paths.data_root() == home / "w" / "datasets"
    assert paths.runs_root() == home / "w" / "runs"


NOTE = "; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be removed in a later minor release\n"


def test_the_older_variable_names_are_adopted_with_one_note():
    # BENCH_<NAME> is read as SYNAPTEXT_<NAME> until a later release (synaptext/__init__.py); the new name wins, and an empty
    # value counts as unset.
    env = {"BENCH_ROOT": "/b", "BENCH_GPU_GRANTED": "3", "SYNAPTEXT_RUNS": "/r", "BENCH_RUNS": "/older",
           "BENCH_DATA": "/d", "SYNAPTEXT_PYTHON": "", "BENCH_PYTHON": "/py", "BENCH_JOBS": "", "BENCH_": "x",
           "HOME": "/h"}
    err = io.StringIO()
    assert synaptext.adopt_old_names(env, err) == ["BENCH_DATA", "BENCH_GPU_GRANTED", "BENCH_PYTHON", "BENCH_ROOT"]
    assert (env["SYNAPTEXT_ROOT"], env["SYNAPTEXT_GPU_GRANTED"], env["SYNAPTEXT_RUNS"]) == ("/b", "3", "/r")
    assert (env["SYNAPTEXT_DATA"], env["SYNAPTEXT_PYTHON"]) == ("/d", "/py")
    assert "SYNAPTEXT_JOBS" not in env and "SYNAPTEXT_" not in env
    assert err.getvalue() == ("note: read BENCH_DATA as SYNAPTEXT_DATA, BENCH_GPU_GRANTED as SYNAPTEXT_GPU_GRANTED, "
                              "BENCH_PYTHON as SYNAPTEXT_PYTHON, BENCH_ROOT as SYNAPTEXT_ROOT" + NOTE)
    assert synaptext.adopt_old_names(env, err) == [], "a second call has nothing left to adopt"


def test_a_script_run_by_hand_with_the_older_name_finds_its_workspace(tmp_path):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), "BENCH_ROOT": str(tmp_path / "w")}
    code = "from synaptext import paths; print(paths.workspace_root(), paths.runs_root())"
    r = subprocess.run([sys.executable, "-c", code], cwd=paths.REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == f"{tmp_path / 'w'} {tmp_path / 'w' / 'runs'}\n"
    assert r.stderr == "note: read BENCH_ROOT as SYNAPTEXT_ROOT" + NOTE
