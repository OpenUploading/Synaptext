import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from synaptext import records
from synaptext.records import new_run_id, write_record


def test_record_roundtrip(tmp_path):
    rid = new_run_id("t")
    p = write_record("fam", "meth", rid, {"summary": {"a": 1}}, root=tmp_path)
    rec = json.loads(p.read_text())
    assert p == tmp_path / "fam" / "meth" / f"{rid}.json"
    assert rec["summary"] == {"a": 1} and rec["bench_commit"]
    assert rec["environment"]["python"] and rec["environment"]["machine"]
    assert "numpy" in rec["environment"]


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SYNAPTEXT_JOB_ID", "GIT_", "PYTHONPATH"))}
    return {**env, **extra}


def test_record_keeps_the_commit_of_the_start_after_a_mid_run_resync(tmp_path):
    # A checkout without .git whose COMMIT is rewritten by a new copy of the tree after the run started.
    repo = tmp_path / "repo"
    shutil.copytree(Path(records.__file__).parent, repo / "synaptext", ignore=shutil.ignore_patterns("__pycache__"))
    (repo / "COMMIT").write_text("start01\n")
    script = ("import json, sys\n"
              "from pathlib import Path\n"
              "from synaptext import records\n"
              "Path('COMMIT').write_text('resync2\\n')  # a copy from a newer commit, mid-run\n"
              "p = records.write_record('fam', 'm', 'r1', {}, root=Path(sys.argv[1]))\n"
              "print(json.loads(p.read_text())['bench_commit'])\n")
    # GIT_CEILING_DIRECTORIES: git must not find a repository above tmp_path, so COMMIT is what the copy reads
    out = subprocess.run([sys.executable, "-c", script, str(tmp_path / "res")], cwd=repo,
                         env=_clean_env(GIT_CEILING_DIRECTORIES=str(tmp_path)),
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "start01"
    assert (repo / "COMMIT").read_text().strip() == "resync2"


def test_under_bench_run_the_jobs_launch_commit_wins(tmp_path, monkeypatch):
    job = tmp_path / "runs" / "_jobs" / "20261204T000000Z-E9.1"
    job.mkdir(parents=True)
    (job / "job.json").write_text(json.dumps({"id": job.name, "commit": "32816de", "started": "2026-12-04T13:19:05Z"}))
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", job.name)
    assert records.bench_commit() == "32816de"
    rec = json.loads(write_record("fam", "m", "r1", {}, root=tmp_path / "res").read_text())
    assert rec["bench_commit"] == "32816de"

    # A job.json that cannot be read, or another job's id: back to the commit read at import.
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", "20261204T000000Z-missing")
    assert records.bench_commit() == records._START_COMMIT
    (job / "job.json").write_text("{not json")
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", job.name)
    assert records.bench_commit() == records._START_COMMIT


def test_environment_names_the_model_of_the_visible_cards(monkeypatch):
    """`gpu_name` is what `synaptext measure` matches its run-time estimate on: the model of the cards in
    CUDA_VISIBLE_DEVICES, from nvidia-smi; nothing for a CPU run or when nvidia-smi is missing."""
    import platform
    platform.platform()  # its first call on Linux runs `uname -p` through subprocess.run, patched below; cache it now
    smi = "0, NVIDIA A100-SXM4-80GB\n1, NVIDIA A100-SXM4-80GB\n2, NVIDIA H100 80GB HBM3\n"
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=smi, stderr="")

    monkeypatch.setattr(records.subprocess, "run", fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    env = records.environment()
    assert env["gpu_name"] == "NVIDIA A100-SXM4-80GB" and "gpu_names" not in env
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    assert records.environment()["gpu_name"] == "NVIDIA A100-SXM4-80GB"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    env = records.environment()
    assert env["gpu_names"] == ["NVIDIA A100-SXM4-80GB", "NVIDIA H100 80GB HBM3"] and "gpu_name" not in env

    # A CPU run asks nvidia-smi nothing; a missing nvidia-smi gives no model.
    calls.clear()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert "gpu_name" not in records.environment() and calls == []

    def missing(cmd, **kw):
        raise FileNotFoundError(cmd[0])

    monkeypatch.setattr(records.subprocess, "run", missing)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    env = records.environment()
    assert "gpu_name" not in env and "gpu_names" not in env
