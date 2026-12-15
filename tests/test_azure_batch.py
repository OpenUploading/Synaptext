"""scripts/azure/submit_batch.sh and scripts/azure/pytest_batch.sh: several heads tested in one Azure ML
job. The staging runs in dry-run mode (AZ_DRY_RUN=1, no az) in a throwaway clone with a local bare repository as
origin and a stand-in `gh`; the summary parsing runs on hand-written logs in the shape scripts/azure/pytest.sh
writes."""
import os
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest

from synaptext.paths import REPO

AZ = REPO / "scripts" / "azure"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None,
                                reason="needs bash and git")


@pytest.fixture(autouse=True)
def no_outer_az_knobs(monkeypatch):
    """The batch job runs these tests with its own AZ_* knobs set (AZ_BATCH_EXTRA, AZ_TIMEOUT, AZ_CLUSTER, ...); every
    subprocess here would inherit them, so each test starts with none and sets what it tests."""
    for k in [k for k in os.environ if k.startswith("AZ_")]:
        monkeypatch.delenv(k)


def git(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A clone whose origin is a local bare repository: main, a pushed branch `feat` that adds two lines to a
    Markdown file and a file of its own, and an unpushed commit on top of it. Returns (clone, env, shas)."""
    for k, v in {"HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                 "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}.items():
        monkeypatch.setenv(k, v)
    origin, c = tmp_path / "origin.git", tmp_path / "clone"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    git(tmp_path, "clone", "-q", str(origin), str(c))
    git(c, "checkout", "-qb", "main")
    for rel in ("scripts/azure/submit_batch.sh", "scripts/azure/lib.sh", "scripts/azure/site.sh",
                "scripts/azure/pytest_batch.sh", ".vale/added-lines.sh"):
        (c / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, c / rel)
    (c / "doc.md").write_text("one\ntwo\n")
    # The repository's own pattern: a tracked folder that only a root-anchored negation keeps out of `datasets/`.
    (c / ".gitignore").write_text("datasets/\n!pipeline/datasets/\n")
    (c / "pipeline" / "datasets").mkdir(parents=True)
    (c / "pipeline" / "datasets" / "d.toml").write_text("x = 1\n")
    git(c, "add", "-A"); git(c, "commit", "-qm", "base"); git(c, "push", "-q", "origin", "HEAD:main")
    git(c, "checkout", "-qb", "feat")
    (c / "doc.md").write_text("one\ntwo\nthree\nfour\n")
    (c / "new.txt").write_text("x\n")
    git(c, "add", "-A"); git(c, "commit", "-qm", "feat"); git(c, "push", "-q", "origin", "feat")
    feat = git(c, "rev-parse", "HEAD")
    (c / "local.txt").write_text("y\n")
    git(c, "add", "-A"); git(c, "commit", "-qm", "unpushed")
    local = git(c, "rev-parse", "HEAD")
    git(c, "checkout", "-q", "main")
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "gh").write_text(f'#!/bin/sh\n[ "$1 $2 $3" = "pr view 7" ] && echo {feat} && exit 0\nexit 1\n')
    (bin_ / "gh").chmod(0o755)
    (tmp_path / "t").mkdir()
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "AZ_SITE_ENV": str(tmp_path / "none"),
           "AZ_RESOURCE_GROUP": "g", "AZ_WORKSPACE": "w", "AZ_CLUSTER": "a100x8", "AZ_DRY_RUN": "1",
           "TMPDIR": str(tmp_path / "t")}
    return c, env, {"main": git(c, "rev-parse", "main"), "feat": feat, "local": local}


def submit(c, env, *heads, **extra):
    return subprocess.run(["bash", "scripts/azure/submit_batch.sh", *heads], cwd=c, env={**env, **extra},
                          capture_output=True, text=True)


def test_dry_run_stages_every_head_with_its_commit_and_added_lines_and_prints_the_job(clone):
    c, env, sha = clone
    r = submit(c, env, "7", sha["main"], "#7", "--", "-k", "not slow", AZ_NAME="pytest-batch-t")
    assert r.returncode == 0, r.stderr
    stage = Path(re.search(r"staged in (\S+);", r.stderr).group(1))
    code = stage / "code"
    assert (code / "COMMIT").read_text().strip() == git(c, "rev-parse", "--short", "HEAD")
    # PR 7 resolves through gh to feat's head; given twice, it is staged once, in the order given.
    assert (code / "heads" / "HEADS").read_text() == f"{sha['feat']} #7\n{sha['main']} {sha['main']}\n"
    assert "given twice" in r.stderr
    # Each head is one archive plus small files, never a tree: the upload skips paths the top-level .gitignore
    # matches, and `datasets/` would match heads/<sha>/pipeline/datasets/.
    assert all(p.is_file() for p in (code / "heads").iterdir())
    assert (code / "heads" / f"{sha['feat']}.commit").read_text().strip() == git(c, "rev-parse", "--short", sha["feat"])
    with tarfile.open(code / "heads" / f"{sha['feat']}.tar.gz") as t:
        f = {m.name: m for m in t.getmembers() if m.isfile()}
        assert t.extractfile(f["doc.md"]).read() == b"one\ntwo\nthree\nfour\n"
    with tarfile.open(code / "heads" / f"{sha['main']}.tar.gz") as t:
        m = {m.name for m in t.getmembers() if m.isfile()}
    assert {"new.txt", "pipeline/datasets/d.toml", "scripts/azure/pytest_batch.sh"} <= set(f) and "local.txt" not in f
    assert "pipeline/datasets/d.toml" in m and "new.txt" not in m
    # The lines each head adds since its merge base with origin/main, as .vale/added-lines.sh prints them.
    added = (code / "heads" / f"{sha['feat']}.vale-added").read_text().split()
    assert sorted(added) == ["doc.md:3-4", "new.txt:1-1"]
    assert (code / "heads" / f"{sha['main']}.vale-added").read_text().strip() == ""
    job = r.stdout
    assert "compute: azureml:a100x8\n" in job and f"code: {code}\n" in job
    assert "display_name: synaptext-pytest-batch-t-" in job and "/state/pytest-batch-t/" in job
    assert re.search(r"^command: AZ_RECORDS=\$\{\{outputs.records\}\} bash scripts/azure/entry.sh "
                     r"\$\{\{outputs.state\}\} scripts/azure/pytest_batch.sh -k not\\ slow$", job, re.M), job
    assert "timeout: 2700\n" in job                 # 900 + one round of up to 3 heads x 1800
    assert f"{sha['feat'][:7]} {sha['main'][:7]}" in job


def test_heads_not_on_origin_a_dirty_tree_and_unknown_prs_are_refused(clone):
    c, env, sha = clone
    r = submit(c, env, sha["local"])
    assert r.returncode == 2 and "is on no branch of origin: push it first" in r.stderr
    r = submit(c, env, "8")
    assert r.returncode == 2 and "PR 8" in r.stderr
    r = submit(c, env, "nosuchref")
    assert r.returncode == 2 and "not a commit" in r.stderr
    (c / "doc.md").write_text("dirty\n")
    r = submit(c, env, sha["feat"])
    assert r.returncode == 2 and "working tree is dirty" in r.stderr
    assert not list(Path(env["TMPDIR"]).iterdir())  # nothing staged by a refused submission


def test_the_cluster_and_time_limit_come_from_the_environment(clone):
    c, env, sha = clone
    r = submit(c, env, sha["feat"], sha["main"], AZ_CLUSTER="a100x8-lp", AZ_BATCH_JOBS="1", AZ_BATCH_HEAD_S="600")
    assert r.returncode == 0, r.stderr
    assert "compute: azureml:a100x8-lp\n" in r.stdout and "timeout: 2100\n" in r.stdout   # 900 + 2 rounds x 600
    assert '  AZ_BATCH_JOBS: "1"\n' in r.stdout and '  AZ_BATCH_HEAD_S: "600"\n' in r.stdout


LOG_OK = """[azure 2026-12-11T01:00:00Z] pytest at abc1234
........s....
1203 passed, 40 skipped in 95.31s
[azure 2026-12-11T01:02:00Z] pytest exit 0
[azure 2026-12-11T01:03:00Z] bench check exit 0
test result: ok. 500 passed; 0 failed; 2 ignored; 0 measured; 0 filtered out; finished in 3.1s
test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.2s
[azure 2026-12-11T01:05:00Z] cargo test exit 0
"""
LOG_FAIL = """[azure 2026-12-11T01:00:00Z] pytest at def5678
================ 2 failed, 1201 passed, 40 skipped, 1 warning in 99.00s =================
[azure 2026-12-11T01:02:00Z] pytest exit 1
[azure 2026-12-11T01:03:00Z] bench check exit 0
test result: FAILED. 499 passed; 1 failed; 2 ignored; 0 measured; 0 filtered out; finished in 3.1s
[azure 2026-12-11T01:05:00Z] cargo test exit 101
"""


def batch(tmp_path, body):
    r = subprocess.run(["bash", "-c", f'set -uo pipefail; source "{AZ / "pytest_batch.sh"}"; {body}'], cwd=tmp_path,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_summary_lines_and_table_per_head(tmp_path):
    a, b, c, d = "abc1234" + "0" * 33, "def5678" + "0" * 33, "0123456" + "0" * 33, "7654321" + "0" * 33
    for sha, log, rc in ((a, LOG_OK, "0"), (b, LOG_FAIL, "1"), (c, LOG_OK.split("[azure 2026-12-11T01:03")[0], "124")):
        (tmp_path / sha[:7]).mkdir()
        (tmp_path / sha[:7] / "pytest.log").write_text(log)
        (tmp_path / sha[:7] / "exit").write_text(rc + "\n")
    out = batch(tmp_path, "batch_summary abc1234 abc1234/pytest.log 0; batch_summary 0123456 0123456/pytest.log 124")
    assert out.splitlines() == [
        "[abc1234] pytest exit 0", "[abc1234] bench check exit 0", "[abc1234] cargo test exit 0",
        "[abc1234] pytest.sh exit 0",
        "[0123456] pytest exit 0", "[0123456] bench check exit -", "[0123456] cargo test exit -",
        "[0123456] pytest.sh exit 124"]
    rows = batch(tmp_path, f'batch_table "{tmp_path}" {a} "#290" {b} "#281" {c} HEAD {d} gone').splitlines()
    assert rows[0].split()[:3] == ["head", "label", "pytest"]
    assert rows[1].split()[:7] == ["abc1234", "#290", "0", "0", "0", "0", "ok"]
    assert rows[1].endswith("1203 passed, 40 skipped; 512 passed, 0 failed")
    assert rows[2].split()[:7] == ["def5678", "#281", "1", "0", "101", "1", "FAILED"]
    assert rows[2].endswith("2 failed, 1201 passed, 40 skipped, 1 warning; 499 passed, 1 failed")
    assert rows[3].split()[:7] == ["0123456", "HEAD", "0", "-", "-", "124", "FAILED"]
    assert rows[4].split()[:7] == ["7654321", "gone", "-", "-", "-", "-", "FAILED"]
    assert rows[4].endswith("-; -") and len(rows) == 5
    # batch_ok is the result column: exit 0 alone is not enough when a step is missing from the log.
    assert batch(tmp_path, "batch_ok 0123456/pytest.log 0 && echo yes || echo no").strip() == "no"


def test_extra_steps_are_summarised_and_a_failed_one_fails_the_head(tmp_path):
    """AZ_BATCH_EXTRA: each extra step logs "extra <name> exit N"; the head passes only when every
    extra step exited 0, and a step missing from the log fails it. Without AZ_BATCH_EXTRA nothing changes."""
    a, b, c = "abc1234" + "0" * 33, "def5678" + "0" * 33, "0123456" + "0" * 33
    extra = "[azure 2026-12-11T01:20:00Z] extra wheel_install_azure exit {}\n"
    for sha, log in ((a, LOG_OK + extra.format(0)), (b, LOG_OK + extra.format(1)), (c, LOG_OK)):
        (tmp_path / sha[:7]).mkdir()
        (tmp_path / sha[:7] / "pytest.log").write_text(log)
        (tmp_path / sha[:7] / "exit").write_text("0\n")
    env = "AZ_BATCH_EXTRA='tests/wheel_install_azure.sh'"
    out = batch(tmp_path, f"{env}; batch_summary def5678 def5678/pytest.log 0")
    assert out.splitlines()[3:] == ["[def5678] extra wheel_install_azure exit 1", "[def5678] pytest.sh exit 0"]
    rows = batch(tmp_path, f'{env}; batch_table "{tmp_path}" {a} "#1" {b} "#2" {c} "#3"').splitlines()
    assert rows[1].split()[6] == "ok" and rows[1].endswith("512 passed, 0 failed; extra wheel_install_azure 0")
    assert rows[2].split()[6] == "FAILED" and rows[2].endswith("; extra wheel_install_azure 1")
    assert rows[3].split()[6] == "FAILED" and rows[3].endswith("; extra wheel_install_azure -")
    plain = batch(tmp_path, f'batch_table "{tmp_path}" {b} "#2" {c} "#3"').splitlines()
    assert [r.split()[6] for r in plain[1:]] == ["ok", "ok"] and "extra" not in "".join(plain)


def test_extra_steps_are_handed_to_the_job_and_lengthen_its_time_limit(clone):
    c, env, sha = clone
    r = submit(c, env, sha["feat"], sha["main"], AZ_BATCH_JOBS="1", AZ_BATCH_HEAD_S="600",
               AZ_BATCH_EXTRA="tests/wheel_install_azure.sh", AZ_BATCH_EXTRA_S="1200")
    assert r.returncode == 0, r.stderr
    assert "timeout: 4500\n" in r.stdout   # 900 + 2 rounds x (600 + 1 extra x 1200)
    assert '  AZ_BATCH_EXTRA: "tests/wheel_install_azure.sh"\n' in r.stdout and '  AZ_BATCH_EXTRA_S: "1200"\n' in r.stdout


@pytest.mark.parametrize("script", ["submit_batch.sh", "pytest_batch.sh", "submit.sh", "lib.sh"])
def test_scripts_parse_and_pass_shellcheck_when_it_is_installed(script):
    assert subprocess.run(["bash", "-n", str(AZ / script)]).returncode == 0
    if shutil.which("shellcheck"):
        r = subprocess.run(["shellcheck", "-x", "-S", "warning", str(AZ / script)], cwd=REPO, capture_output=True,
                           text=True)
        assert r.returncode == 0, r.stdout



def test_entry_logs_the_gpu_driver_once_and_never_fails_on_it():
    # Job loving_ocean_7r4r7qj3c8 and the E4.6 training job logged the card's name only, so their driver versions are
    # unknown. The line must not end the job when nvidia-smi or its grep finds nothing (set -euo pipefail).
    text = (REPO / "scripts" / "azure" / "entry.sh").read_text()
    lines = [line for line in text.splitlines() if line.startswith('log "gpu driver:')]
    assert len(lines) == 1
    line = lines[0]
    assert "--query-gpu=driver_version,name --format=csv,noheader" in line and "CUDA Version" in line
    assert line.count("|| true") == 2
    out = subprocess.run(["bash", "-c", "set -euo pipefail; log() { echo \"$*\"; }; nvidia-smi() { return 9; }; "
                          + line + "; echo after"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.splitlines()[-1] == "after", out.stderr


def test_an_extra_step_runs_in_its_own_heads_workspace_and_reports_its_commit(tmp_path):
    """On a node with two heads, each AZ_BATCH_EXTRA step gets its head's root as SYNAPTEXT_ROOT and finds that root's
    env.sh from its own path (the source line of tests/wheel_install_azure.sh), so it reads its own head's COMMIT,
    never the driver's (a pytest.sh bug, since fixed)."""
    step = REPO / "tests" / "wheel_install_azure.sh"
    src = [l for l in step.read_text().splitlines() if l.startswith("source ") and l.rstrip().endswith('/env.sh"')]
    assert src == ['source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"'], src
    node = tmp_path / "node"
    (node / "repo").mkdir(parents=True)
    (node / "repo" / "COMMIT").write_text("driver0\n")
    (node / "env.sh").write_text(f'export SYNAPTEXT_ROOT="{node}"\n')
    heads = {"aaa1111": node / "heads" / "aaa1111", "bbb2222": node / "heads" / "bbb2222"}
    for commit, h in heads.items():
        (h / "repo" / "tests").mkdir(parents=True)
        (h / "home").mkdir()
        (h / "repo" / "COMMIT").write_text(commit + "\n")
        (h / "repo" / "tests" / "wheel_install_azure.sh").write_text(
            'echo "root at start $SYNAPTEXT_ROOT"\n' + src[0] + '\necho "commit $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"\n')
    roots = " ".join(f'"{h}"' for h in heads.values())
    batch(tmp_path, f'export SYNAPTEXT_ROOT="{node}"; AZ_BATCH_EXTRA=tests/wheel_install_azure.sh; '
                    f'for h in {roots}; do batch_head_env "$h" "$SYNAPTEXT_ROOT"; batch_run_extras "$h" 1; done')
    for commit, h in heads.items():
        log = (h / "extra-wheel_install_azure.log").read_text().splitlines()
        assert log == [f"root at start {h}", f"commit {commit}"], log
        assert (h / "pytest.log").read_text().rstrip().endswith("extra wheel_install_azure exit 0")
