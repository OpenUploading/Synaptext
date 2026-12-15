"""families/listening_meg/patch_series.sh: each upstream clone's patches are applied in the order patches/series
gives, and the check accepts exactly the pinned commit with that series applied in that order.

Every case builds a small git repository as the "upstream clone" under a temporary folder; nothing is downloaded.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
FAM = REPO / "families" / "listening_meg"
HELPER = FAM / "patch_series.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None,
                                reason="needs bash and git")

ENV = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
       "GIT_CONFIG_NOSYSTEM": "1"}


def sh(script, cwd, **env):
    base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(cwd), "LANG": "C.UTF-8", "TMPDIR": str(cwd),
            **ENV}
    return subprocess.run(["bash", "-c", script], cwd=cwd, env={**base, **env}, capture_output=True, text=True,
                          timeout=60)


def git(cwd, *args):
    r = subprocess.run(["git", *args], cwd=cwd, env={**os.environ, **ENV, "HOME": str(cwd)}, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.fixture
def site(tmp_path):
    """$UP/acme__tool at one commit; patches p1 (2 -> two) and p2 (two -> TWO), so p2 applies only after p1."""
    up, pd = tmp_path / "up", tmp_path / "patches"
    src = up / "acme__tool"
    src.mkdir(parents=True)
    pd.mkdir()
    git(src, "init", "-q")
    (src / "a.txt").write_text("1\n2\n3\n")
    git(src, "add", "a.txt")
    git(src, "commit", "-q", "-m", "base")
    (src / "a.txt").write_text("1\ntwo\n3\n")
    (pd / "p1.diff").write_text(git(src, "diff") + "\n")          # base -> two
    git(src, "add", "a.txt")                                       # stage p1's result, so p2 is diffed on top of it
    (src / "a.txt").write_text("1\nTWO\n3\n")
    (pd / "p2.diff").write_text(git(src, "diff") + "\n")          # two -> TWO
    git(src, "reset", "-q", "--hard")
    assert (src / "a.txt").read_text() == "1\n2\n3\n" and git(src, "status", "--short") == ""
    (pd / "series").write_text("# clone   patches, in order\nacme__tool   p1 p2\nother__lib\n")
    return tmp_path


def run(site, body):
    return sh(f'set -u; UP="{site}/up"; PATCH_DIR="{site}/patches"; source "{HELPER}"; {body}', site)


def test_build_applies_the_series_in_order_and_the_check_accepts_it(site):
    r = run(site, "series_build acme__tool && series_check acme__tool && echo checked")
    assert r.returncode == 0, r.stderr
    sha = git(site / "up" / "acme__tool", "rev-parse", "HEAD")
    assert f"patched acme__tool @ {sha} + p1.diff + p2.diff" in r.stdout and "checked" in r.stdout
    dst = site / "up" / "_patched" / "acme__tool"
    assert (dst / "a.txt").read_text() == "1\nTWO\n3\n"
    assert git(dst, "rev-parse", "HEAD") == sha
    # the pinned clone stays pristine, and the check wrote no objects into it
    src = site / "up" / "acme__tool"
    assert git(src, "status", "--short") == "" and (src / "a.txt").read_text() == "1\n2\n3\n"
    def objects():
        return sorted(str(p) for p in (src / ".git" / "objects").rglob("*") if p.is_file())
    before = objects()
    assert run(site, "series_check acme__tool").returncode == 0
    assert objects() == before


def test_the_check_writes_nothing_into_the_worktree_index_or_the_clone(site):
    """series_check works on a copy of the worktree's index (found in review): `write-tree` on the real index stored a
    cache-tree pointing at trees that live only in the deleted scratch objects, after which fsck and repack failed on
    the clone; and a held index.lock made a built worktree look unbuilt."""
    assert run(site, "series_build acme__tool").returncode == 0
    src, dst = site / "up" / "acme__tool", site / "up" / "_patched" / "acme__tool"
    p2 = str(site / "patches" / "p2.diff")
    git(dst, "apply", "--index", "-R", p2)   # the same content again, with the index's cache-tree invalidated
    git(dst, "apply", "--index", p2)
    idx = Path(git(dst, "rev-parse", "--git-path", "index"))
    idx = idx if idx.is_absolute() else dst / idx
    before = idx.read_bytes()
    assert run(site, "series_check acme__tool").returncode == 0
    assert idx.read_bytes() == before, "the check rewrote the worktree's index"
    for where in (dst, src):   # fsck from the worktree checks its index's cache-tree; repack reads it too
        r = subprocess.run(["git", "fsck", "--no-progress"], cwd=where, env={**os.environ, **ENV, "HOME": str(site)},
                           capture_output=True, text=True)
        assert r.returncode == 0 and "invalid" not in r.stderr and "error" not in r.stderr, r.stderr
    git(src, "repack", "-a", "-d", "-q")
    lock = Path(str(idx) + ".lock")   # another git process holds the worktree's index
    lock.write_text("")
    try:
        assert run(site, "series_check acme__tool").returncode == 0
        assert idx.read_bytes() == before and lock.read_text() == ""
    finally:
        lock.unlink()


def test_the_check_sees_a_same_size_edit_made_in_the_second_of_the_index(site):
    """The index copy keeps the index's mtime (cp -p; found in review). git compares a file with its index entry by
    stat, and reads the content only when the file is not older than the index ("racily clean"); a copy with a fresh
    mtime made git trust the stat, so a same-size edit made in the second the index was last written passed the check.
    core.checkStat=minimal (whole-second mtime and size) and fixed mtimes make the case deterministic."""
    assert run(site, "series_build acme__tool").returncode == 0
    src, dst = site / "up" / "acme__tool", site / "up" / "_patched" / "acme__tool"
    git(src, "config", "core.checkStat", "minimal")
    a, t = dst / "a.txt", 1_000_000_000
    os.utime(a, (t, t))
    git(dst, "update-index", "--refresh")          # the entry now holds mtime t and a.txt's size
    idx = Path(git(dst, "rev-parse", "--git-path", "index"))
    idx = idx if idx.is_absolute() else dst / idx
    assert run(site, "series_check acme__tool").returncode == 0
    assert a.read_text() == "1\nTWO\n3\n"
    a.write_text("1\nTW0\n3\n")                      # the same size, other content
    os.utime(a, (t, t))
    os.utime(idx, (t, t))                            # and the index written in that second
    assert run(site, "series_check acme__tool").returncode == 1


def test_names_follow_the_series_file(site):
    r = run(site, "series_names acme__tool; echo --; series_names other__lib; echo --; series_names none")
    assert r.stdout.split("--") == ["p1\np2\n", "\n", "\n"]


def test_the_check_refuses_a_partial_series_an_edit_and_a_missing_worktree(site):
    assert run(site, "series_check acme__tool").returncode == 1          # not built
    assert run(site, "series_build acme__tool").returncode == 0
    dst = site / "up" / "_patched" / "acme__tool"
    git(dst, "apply", "--index", "-R", str(site / "patches" / "p2.diff"))  # only p1 left
    assert run(site, "series_check acme__tool").returncode == 1
    git(dst, "apply", "--index", str(site / "patches" / "p2.diff"))
    assert run(site, "series_check acme__tool").returncode == 0
    (dst / "a.txt").write_text("1\nTWO\n3\nedited\n")                     # an edit, not staged
    assert run(site, "series_check acme__tool").returncode == 1
    git(dst, "add", "a.txt")                                               # an edit, staged
    assert run(site, "series_check acme__tool").returncode == 1


def test_a_series_out_of_order_does_not_build_and_removes_nothing(site):
    assert run(site, "series_build acme__tool").returncode == 0
    (site / "patches" / "series").write_text("acme__tool p2 p1\n")
    r = run(site, "series_build acme__tool")
    assert r.returncode == 1 and "p2.diff does not apply to acme__tool" in r.stderr
    assert (site / "up" / "_patched" / "acme__tool" / "a.txt").read_text() == "1\nTWO\n3\n"
    assert run(site, "series_check acme__tool").returncode == 1


def test_a_listed_patch_that_is_missing_stops_the_build_and_fails_the_check(site):
    (site / "patches" / "series").write_text("acme__tool p1 p3 p2\n")
    r = run(site, "series_build acme__tool")
    assert r.returncode == 1 and "p3.diff is listed in patches/series but missing" in r.stderr
    assert run(site, "series_check acme__tool").returncode == 1


def test_a_worktree_patched_the_old_way_is_rebuilt(site):
    """Before the series, setup applied one patch with `git apply` (unstaged): such a worktree fails the check and is
    rebuilt from the pinned commit."""
    src, dst = site / "up" / "acme__tool", site / "up" / "_patched" / "acme__tool"
    dst.parent.mkdir(parents=True)
    git(src, "worktree", "add", "-q", "--detach", str(dst), "HEAD")
    git(dst, "apply", str(site / "patches" / "p1.diff"))
    assert run(site, "series_check acme__tool").returncode == 1
    r = run(site, "series_build acme__tool && series_check acme__tool")
    assert r.returncode == 0, r.stderr
    assert (dst / "a.txt").read_text() == "1\nTWO\n3\n"


def test_a_new_series_after_a_build_rebuilds_the_worktree(site):
    (site / "patches" / "series").write_text("acme__tool p1\n")
    assert run(site, "series_build acme__tool").returncode == 0
    dst = site / "up" / "_patched" / "acme__tool"
    assert (dst / "a.txt").read_text() == "1\ntwo\n3\n"
    (site / "patches" / "series").write_text("acme__tool p1 p2\n")
    assert run(site, "series_check acme__tool").returncode == 1            # the old worktree no longer passes
    assert run(site, "series_build acme__tool && series_check acme__tool").returncode == 0
    assert (dst / "a.txt").read_text() == "1\nTWO\n3\n"


def test_the_family_series_lists_every_patch_once_for_pinned_clones():
    rows = [l.split() for l in (FAM / "patches" / "series").read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")]
    listed = [n for r in rows for n in r[1:]]
    on_disk = sorted(p.stem for p in (FAM / "patches").glob("*.diff"))
    assert sorted(listed) == on_disk and len(listed) == len(set(listed))
    pinned = {l.split()[1] for l in (FAM / "upstream.lock").read_text().splitlines()
              if l.strip() and not l.lstrip().startswith("#")}
    assert {r[0] for r in rows} <= pinned
    series = {r[0]: r[1:] for r in rows}
    assert series["facebookresearch__brainmagick"] == ["brainmagick_emulate_gpus", "brainmagick_02_brennan_nemar",
                                                       "brainmagick_03_e45_controls"]


def test_setup_scripts_patch_only_through_the_series():
    """No ad-hoc patching: setup.sh builds every patched worktree through patch_series.sh, and no other family script
    runs git apply itself; run_brainmagick records the patches its worktree holds, so an E4.4 env it
    builds is recorded as it is."""
    text = (FAM / "setup.sh").read_text()
    assert 'source "$HERE/patch_series.sh"' in text and "series_build" in text
    setup = (FAM / "setup.sh").read_text()
    assert "series_check" in setup.split("env_done() {")[1].split("\n}")[0]   # --check verifies the series
    for p in FAM.glob("*.sh"):
        if p.name != "patch_series.sh":
            assert "git apply" not in p.read_text() and " apply --" not in p.read_text(), p.name
