"""The span edits of every family that has them (families/<family>/edits/series, docs/span-edits.md), checked against
the upstream commit they name:

- they apply to that commit, every anchor and whole-file check holding;
- `clean`: no span holds a whole line (stripped) of the upstream file it edits. That is a floor, not proof: it does
  not look for part of a line, or for lines of other upstream files;
- where the tree also holds the family's patches (the development repository does, the public tree does not), the
  edits and the patches give the same bytes for every file the patches touch, and every file only the edits make is
  added from the family's own directory.

The tests need the built CLI (`SYNAPTEXT_BIN`; scripts/azure/pytest.sh sets it after building `synaptext`) and the
upstream commit, fetched from GitHub into a temporary directory. Without the CLI they skip. When the fetch fails they
skip, unless SYNAPTEXT_SPAN_EDITS_UPSTREAM=required (scripts/azure/pytest.sh sets it), when they fail.
"""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10: the core env installs tomli (pyproject.toml)
    import tomli as tomllib

import pytest

from synaptext.paths import REPO

SERIES = sorted(REPO.glob("families/*/edits/series"))
BIN = os.environ.get("SYNAPTEXT_BIN")
REQUIRED = os.environ.get("SYNAPTEXT_SPAN_EDITS_UPSTREAM") == "required"
# The development repository is the tree that holds the export's list (the export leaves the list out).
DEVELOPMENT = (REPO / "scripts" / "release" / "public_snapshot.list").is_file()

pytestmark = pytest.mark.skipif(not BIN, reason="needs the built CLI: SYNAPTEXT_BIN (scripts/azure/pytest.sh sets it)")


def names(series: Path) -> list[str]:
    return [ln.split()[0] for ln in series.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def upstream_of(series: Path) -> str:
    """owner/repo@sha, as every edit file of the series names it (they must agree)."""
    pins = {tomllib.loads((series.parent / n).read_text()).get("upstream") for n in names(series)}
    assert len(pins) == 1 and None not in pins, f"{series}: the edit files name {pins}"
    return pins.pop()


def test_every_edit_series_is_found_and_pinned():
    assert REPO / "families" / "semantic_fmri" / "edits" / "series" in SERIES
    for s in SERIES:
        assert names(s), f"{s} lists no edit file"
        pin = upstream_of(s)
        lock = s.parent.parent / "upstream.lock"
        assert pin in lock.read_text().split(), f"{s} names {pin}, which {lock.relative_to(REPO)} does not pin"


_fetched: dict[str, Path] = {}


def pristine(pin: str, tmp_path_factory) -> Path:
    """A checkout of the pinned upstream commit (fetched once per session); a copy is made for each use."""
    if pin not in _fetched:
        slug, sha = pin.split("@")
        d = tmp_path_factory.mktemp("upstream") / slug.replace("/", "__")
        d.mkdir()
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_CEILING_DIRECTORIES": str(d.parent)}
        steps = [["git", "init", "-q"], ["git", "fetch", "-q", "--depth", "1", f"https://github.com/{slug}", sha],
                 ["git", "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"]]
        for cmd in steps:
            r = subprocess.run(cmd, cwd=d, env=env, capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                msg = f"fetching {pin}: {' '.join(cmd[:2])} exit {r.returncode}: {r.stderr.strip()[-300:]}"
                pytest.fail(msg) if REQUIRED else pytest.skip(msg)
        _fetched[pin] = d
    return _fetched[pin]


def copy_of(src: Path, dest: Path) -> Path:
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns(".git"))
    return dest


def cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([BIN, "--json", "_span_edits", *args], capture_output=True, text=True, timeout=300)


def tree_sums(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and ".git" not in p.relative_to(root).parts}


@pytest.mark.parametrize("series", SERIES, ids=lambda s: s.parent.parent.name)
def test_the_edits_hold_no_upstream_line(series, tmp_path_factory):
    up = pristine(upstream_of(series), tmp_path_factory)
    r = cli("clean", "--upstream", str(up), str(series))
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["ok"] is True


@pytest.mark.parametrize("series", SERIES, ids=lambda s: s.parent.parent.name)
def test_the_edits_apply_to_the_pinned_commit(series, tmp_path_factory, tmp_path):
    tree = copy_of(pristine(upstream_of(series), tmp_path_factory), tmp_path / "tree")
    before = tree_sums(tree)
    r = cli("apply", "--to", str(tree), str(series))
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(r.stdout)
    after = tree_sums(tree)
    assert out["sha256"] and all(after[f] == h for f, h in out["sha256"].items())
    assert {f for f in after if after[f] != before.get(f)} == set(out["sha256"]), "apply changed only what it reports"
    # A second application finds every anchor changed and writes nothing.
    again = cli("apply", "--to", str(tree), str(series))
    assert again.returncode != 0 and tree_sums(tree) == after


@pytest.mark.parametrize("series", SERIES, ids=lambda s: s.parent.parent.name)
def test_the_edits_and_the_patches_give_the_same_files(series, tmp_path_factory, tmp_path):
    """The development repository's check that the edit files and the patches they stand for agree. The public tree
    has no patches, and only there does this skip."""
    fam = series.parent.parent
    pseries = fam / "patches" / "series"
    patches = [fam / "patches" / n for n in names(pseries)] if pseries.is_file() else []
    if not patches or not all(p.is_file() for p in patches):
        assert not DEVELOPMENT, f"the development repository holds every patch of {pseries.relative_to(REPO)}"
        pytest.skip(f"{fam.name}: this tree does not hold the patches the edits were converted from")
    up = pristine(upstream_of(series), tmp_path_factory)
    by_patches = copy_of(up, tmp_path / "patches")
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp_path)}
    for p in patches:
        r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(p)], cwd=by_patches, env=env,
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, f"{p.name}: {r.stderr}"
    by_edits = copy_of(up, tmp_path / "edits")
    r = cli("apply", "--to", str(by_edits), str(series))
    assert r.returncode == 0, r.stdout + r.stderr
    base, p_sums, e_sums = tree_sums(up), tree_sums(by_patches), tree_sums(by_edits)
    by_p = {f for f in p_sums.keys() | base.keys() if p_sums.get(f) != base.get(f)}
    by_e = {f for f in e_sums.keys() | base.keys() if e_sums.get(f) != base.get(f)}
    assert by_p, "the patches change nothing"
    differ = sorted(f for f in by_p if p_sums.get(f) != e_sums.get(f))
    assert not differ, f"the edits and the patches give different bytes for {differ}"
    # Files only the edits make: each is an [[add]] whose content is the family's own file.
    adds = {}
    for n in names(series):
        ef = series.parent / n
        for a in tomllib.loads(ef.read_text()).get("add", []):
            adds[a["file"]] = (ef.parent / a["from"]).resolve()
    for f in sorted(by_e - by_p):
        assert f in adds and adds[f].is_relative_to(fam.resolve()), f"{f}: only the edits change it, and not as an add"
