"""scripts/azure/sync.sh, the state sync of scripts/azure/entry.sh: which files go to which state, and
what a failed copy does. A failed background sync is logged with what failed, counted, and the next one copies again;
a final sync that still fails after its retries makes the job exit non-zero with "final sync failed: <what>"; stage
markers are held back while their data is not copied. rsync is real; a shim in front of it fails the first N calls."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from synaptext.paths import REPO

LIB = REPO / "scripts" / "azure" / "sync.sh"
RSYNC = shutil.which("rsync")
pytestmark = pytest.mark.skipif(RSYNC is None or shutil.which("bash") is None, reason="needs bash and rsync")

SEED = "listening_meg/megxl_word_retrieval/R/pct1_seed42"


@pytest.fixture
def node(tmp_path):
    """A node's run state: E4.3 files (declared for the state of megxl), files of the job's own, a record."""
    runs = tmp_path / "runs"
    for rel, text in {f"{SEED}/checkpoint_latest.pt": "ckpt", f"{SEED}/log": "epoch 6",
                      "_azure/e43-prepare.done": "", "_azure/own-stage.done": "", "_misc/own.txt": "own"}.items():
        (runs / rel).parent.mkdir(parents=True, exist_ok=True)
        (runs / rel).write_text(text)
    (tmp_path / "repo" / "results" / "fam").mkdir(parents=True)
    (tmp_path / "repo" / "results" / "fam" / "r.json").write_text("{}")
    for d in ("state/runs", "state/results", "xstate/runs", "records"):
        (tmp_path / d).mkdir(parents=True)
    return tmp_path


def run(tmp, body, fail=0, nosync=""):
    """Run `body` in bash (errexit, pipefail) with sync.sh sourced as entry.sh sources it. The first `fail` rsync
    calls fail with exit 11 (-1: every call)."""
    shim = tmp / "shim"
    shim.mkdir(exist_ok=True)
    (shim / "rsync").write_text(f"""#!/usr/bin/env bash
n=$(cat "{tmp}/rsync.calls" 2>/dev/null || echo 0); echo $((n + 1)) > "{tmp}/rsync.calls"
if (( {fail} < 0 || n < {fail} )); then echo "rsync: [receiver] write failed: No space left on device (28)" >&2; exit 11; fi
exec "{RSYNC}" "$@"
""")
    (shim / "rsync").chmod(0o755)
    script = f"""set -euo pipefail
log() {{ printf '[azure] %s\\n' "$*"; }}
SYNAPTEXT_RUNS="{tmp}/runs" REPO="{tmp}/repo" STATE="{tmp}/state" NOSYNC="{nosync}" AZ_RECORDS="{tmp}/records"
XNAMES=(megxl) XMOUNTS=("{tmp}/xstate") XPATHS=("listening_meg/megxl_word_retrieval _azure/e43* _downloads/x.log")
SYNC_TICKS="{tmp}/ticks"; : > "$SYNC_TICKS"; AZ_FINAL_SYNC_PAUSE_S=0
source "{LIB}"
{body}
"""
    env = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}")
    p = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def test_xmatch_lists_what_exists_and_a_missing_last_path_is_no_failure(node):
    out = run(node, 'xmatch "$SYNAPTEXT_RUNS" "${XPATHS[0]}"; echo "rc=$?"')
    *paths, rc = out.split()
    assert sorted(paths) == ["_azure/e43-prepare.done", "listening_meg/megxl_word_retrieval"] and rc == "rc=0"


def test_each_file_goes_to_one_state(node):
    out = run(node, 'rc=0; sync_state || rc=$?; echo "rc=$rc"')
    assert out.strip() == "rc=0"
    x, own = node / "xstate" / "runs", node / "state" / "runs"
    assert (x / SEED / "checkpoint_latest.pt").read_text() == "ckpt" and (x / "_azure/e43-prepare.done").exists()
    assert (own / "_misc/own.txt").exists() and (own / "_azure/own-stage.done").exists()
    assert not (own / SEED).exists() and not (own / "_azure/e43-prepare.done").exists()
    assert not (x / "_misc").exists() and not (x / "_azure/own-stage.done").exists()
    assert (node / "state/results/fam/r.json").exists() and (node / "records/fam/r.json").exists()


def test_one_failed_tick_is_logged_and_counted_then_the_job_ends_0(node):
    out = run(node, """sync_tick
[[ ! -e "$STATE/runs/_azure/own-stage.done" ]] && echo "marker held back"
sync_tick
rc=0; sync_at_exit 0 || rc=$?; echo "exit=$rc\"""", fail=1)
    # the first copy (the own state's data) failed: logged with what failed, its marker held back, the rest copied
    assert "state sync failed (1 of 1 so far): own state, data: rsync exit 11 (rsync: [receiver] write failed" in out
    assert "own state, stage markers: held back until the data is copied" in out
    assert "marker held back" in out
    assert (node / "ticks").read_text().splitlines()[1] == "ok"
    assert "background state syncs: 2, of which 1 failed; the last failure: own state, data: rsync exit 11" in out
    assert "final sync failed" not in out and out.strip().endswith("exit=0")
    assert (node / "state/runs/_misc/own.txt").exists() and (node / "state/runs/_azure/own-stage.done").exists()


def test_a_final_sync_that_keeps_failing_ends_non_zero_and_says_what_failed(node):
    out = run(node, 'sync_tick; rc=0; sync_at_exit 0 || rc=$?; echo "exit=$rc"', fail=-1)
    for k in (1, 2, 3):
        assert f"final sync, try {k} of 3 failed: own state, data: rsync exit 11" in out
    assert "background state syncs: 1, of which 1 failed" in out
    assert "final sync failed: own state, data: rsync exit 11" in out
    assert out.strip().endswith("exit=1")
    assert not (node / "state/runs/_azure/own-stage.done").exists()


def test_a_final_sync_that_fails_once_is_retried_and_the_job_ends_0(node):
    out = run(node, 'rc=0; sync_at_exit 0 || rc=$?; echo "exit=$rc"', fail=1)
    assert "final sync, try 1 of 3 failed" in out and "try 2 of 3" not in out
    assert "background state syncs: 0, of which 0 failed" in out
    assert out.strip().endswith("exit=0")


def test_a_failed_step_keeps_its_exit_status(node):
    out = run(node, 'rc=0; sync_at_exit 3 || rc=$?; echo "exit=$rc"')
    assert out.strip().endswith("exit=3") and (node / "state/runs/_misc/own.txt").exists()


def test_no_sync_copies_nothing(node):
    out = run(node, 'sync_tick; rc=0; sync_at_exit 0 || rc=$?; echo "exit=$rc"', nosync="1")
    assert out.strip() == "exit=0" and not (node / "rsync.calls").exists()
    assert not any((node / "state" / "runs").iterdir())


def test_a_hugging_face_checkpoint_directory_reaches_the_state_whole(node):
    """NeuSpeech and MAD save Hugging Face Trainer checkpoints as directories (checkpoint-1000/trainer_state.json, the
    weights, the optimizer). Their files are data, not checkpoint* files: a sync copies all of them, so a later job's
    restore finds the newest one to resume from (run_megmasc_openvocab.latest_trainer_checkpoint)."""
    ck = "listening_meg/megmasc_openvocab/neuspeech/R-neuspeech/seed42/output/whisper-base/checkpoint-1000"
    files = {"trainer_state.json": '{"global_step": 1000}', "model.safetensors": "w", "optimizer.pt": "o"}
    for f, text in files.items():
        (node / "runs" / ck).mkdir(parents=True, exist_ok=True)
        (node / "runs" / ck / f).write_text(text)
    out = run(node, 'rc=0; sync_state || rc=$?; echo "rc=$rc"')
    assert out.strip() == "rc=0"
    got = node / "state" / "runs" / ck
    assert sorted(p.name for p in got.iterdir()) == ["model.safetensors", "optimizer.pt", "trainer_state.json"]
    assert (got / "trainer_state.json").read_text() == '{"global_step": 1000}'


def test_grep_runs_files_lists_the_paths_a_state_holds(tmp_path):
    """scripts/azure/grep_runs.sh --files: the regex is matched against paths under the mounted state's runs/, and
    each match is printed with its size, then the count."""
    root, st = tmp_path / "root", tmp_path / "mnt"
    root.mkdir()
    (root / "env.sh").write_text("")
    for rel in ("m/seed42/output/whisper-base/checkpoint-1000/trainer_state.json",
                "m/seed42/output/whisper-base/checkpoint-1000/model.safetensors", "m/logs/train.log"):
        (st / "runs" / rel).parent.mkdir(parents=True, exist_ok=True)
        (st / "runs" / rel).write_text("12345")
    env = dict(os.environ, SYNAPTEXT_ROOT=str(root), AZ_IN_target=str(st))
    pat = r"/checkpoint-[0-9]+/trainer_state\.json$"
    p = subprocess.run(["bash", str(REPO / "scripts/azure/grep_runs.sh"), "--files", pat],
                       capture_output=True, text=True, env=env, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "5 m/seed42/output/whisper-base/checkpoint-1000/trainer_state.json" in p.stdout
    assert "model.safetensors" not in p.stdout and "train.log" not in p.stdout
    assert p.stdout.strip().endswith("grep_runs --files: 1 matching file(s)")
    # the regex sees the path alone, so ^ anchors it at runs/
    p = subprocess.run(["bash", str(REPO / "scripts/azure/grep_runs.sh"), "--files", r"^m/logs/"],
                       capture_output=True, text=True, env=env, timeout=60)
    assert "5 m/logs/train.log" in p.stdout and p.stdout.strip().endswith("1 matching file(s)"), p.stdout + p.stderr
def test_a_restored_file_keeps_the_mounts_time_and_the_next_sync_leaves_it(node):
    """entry.sh restores the state with cp -r --preserve=timestamps: a sync after the restore then rewrites nothing
    the mount already holds. A plain cp -r stamped every restored file with the restore time, and each job's first
    sync sent the whole state back (hours for E4.13: run_megmasc_openvocab's later paths waited behind earlier ones)."""
    entry = (REPO / "scripts/azure/entry.sh").read_text()
    assert 'cp -r --preserve=timestamps "$STATE/runs/." "$SYNAPTEXT_RUNS/"' in entry
    assert "cp -r --preserve=timestamps --parents" in entry
    old = node / "state/runs/_misc/restored.txt"
    old.parent.mkdir(parents=True)
    old.write_text("on the mount")
    os.utime(old, (1_600_000_000, 1_600_000_000))
    shutil.rmtree(node / "runs")
    (node / "runs").mkdir()
    subprocess.run(["cp", "-r", "--preserve=timestamps", f"{node}/state/runs/.", f"{node}/runs/"], check=True)
    assert run(node, 'rc=0; sync_state || rc=$?; echo "rc=$rc"').strip() == "rc=0"
    assert old.stat().st_mtime == 1_600_000_000 and old.read_text() == "on the mount"
