"""The prose style in .vale/ (Vale, rules in .vale/styles/Synaptext): fixtures, exemptions, and the lines a branch adds.

Needs the vale binary. With $VALE set, that file must exist (scripts/azure/pytest.sh installs it and sets VALE);
otherwise `vale` on PATH is used, and without it the module is skipped.

test_lines_the_branch_adds is the check that CI runs on pull requests (.github/workflows/vale.yml), for sites where
Actions cannot run. It reads the added lines from $VALE_ADDED (the output of .vale/added-lines.sh) when set, else it
runs that script against $VALE_BASE (default origin/main), which needs git history.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "vale"
VALE = os.environ.get("VALE") or shutil.which("vale")
EXPECT = re.compile(r"\[expect: ([A-Za-z]+(?:, [A-Za-z]+)*)\]")

pytestmark = pytest.mark.skipif(not VALE, reason="vale is not installed (set VALE, or put vale on PATH)")


def vale(*paths, cwd=ROOT):
    """Alerts by path relative to cwd: {path: [(line, rule, match, message)]}."""
    assert Path(VALE).is_file(), f"VALE={VALE} does not exist"
    r = subprocess.run([VALE, f"--config={ROOT / '.vale.ini'}", "--output=JSON", "--no-exit", *map(str, paths)],
                       cwd=cwd, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"vale exited {r.returncode}: {r.stderr or r.stdout}"
    out = {}
    for path, alerts in json.loads(r.stdout or "{}").items():
        key = Path(os.path.relpath(Path(cwd, path), cwd)).as_posix()
        out[key] = [(a["Line"], a["Check"], a["Match"], a["Message"]) for a in alerts]
    return out


def rule(check):
    style, _, name = check.partition(".")
    assert style == "Synaptext", f"an alert from a style other than Synaptext: {check}"
    return name


def test_grammars_are_installed():
    # Without them Vale reads comments by their delimiters only: string literals and code spans become prose.
    missing = [g for g in ("rust", "python", "javascript")
               if not (ROOT / ".vale/styles/config/grammars" / f"{g}.wasm").is_file()]
    assert not missing, f"grammars not installed: {missing}; run `vale sync` in the repository root"


def test_vale_version_matches_the_workflow():
    r = subprocess.run([VALE, "--version"], capture_output=True, text=True)
    pinned = re.search(r"^\s*version: ([0-9.]+)\s*$", (ROOT / ".github/workflows/vale.yml").read_text(), re.M)
    assert pinned and pinned.group(1) in r.stdout, (r.stdout, pinned)


@pytest.mark.parametrize("name", sorted(p.name for p in FIXTURES.iterdir()))
def test_fixture(tmp_path, name):
    # The repository's .vale.ini exempts the fixture folder, so lint a copy that no exemption matches.
    copy = tmp_path / name
    shutil.copy(FIXTURES / name, copy)
    lines = copy.read_text(encoding="utf-8").splitlines()
    expected = {(i, r) for i, text in enumerate(lines, 1)
                for m in EXPECT.finditer(text) for r in m.group(1).split(", ")}
    got = {(line, rule(check)) for line, check, _, _ in vale(copy.name, cwd=tmp_path).get(copy.name, [])}

    def show(pairs):
        return "\n".join(f"  {i}: {r}: {lines[i - 1].strip()}" for i, r in sorted(pairs))

    assert got == expected, f"missing:\n{show(expected - got)}\nunexpected:\n{show(got - expected)}"


def test_bad_fixtures_cover_every_rule():
    rules = {p.stem for p in (ROOT / ".vale/styles/Synaptext").glob("*.yml")}
    marked = {r for p in FIXTURES.iterdir() for m in EXPECT.finditer(p.read_text(encoding="utf-8"))
              for r in m.group(1).split(", ")}
    assert marked == rules


def test_exemptions():
    # The fixture folder and results/README.md get no alerts; README.md gets none inside its results block; the working
    # files (in the development repository; the public release leaves them out) get no Process or ClaudeRefs alerts,
    # and CLAUDE.md none on its two wording rules.
    working = [p for p in ("CLAUDE.md", "internal/HANDOVER.md", "internal/PLAN.md") if (ROOT / p).is_file()]
    alerts = vale("tests/fixtures/vale", "results/README.md", "README.md", *working)
    assert not [k for k in alerts if k.startswith("tests/fixtures/vale/") and alerts[k]], alerts
    assert not alerts.get("results/README.md"), alerts.get("results/README.md")
    process = [(k, a) for k in working for a in alerts.get(k, []) if rule(a[1]) in ("Process", "ClaudeRefs")]
    assert not process, process
    if "CLAUDE.md" in working:
        claude = (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()
        rules = [i for i, t in enumerate(claude, 1) if t.startswith(('- **Wording of results', '- **No "reproduce"'))]
        assert len(rules) == 2, "CLAUDE.md's two wording rules not found: update .vale.ini's [*CLAUDE.md] section"
        assert not [a for a in alerts.get("CLAUDE.md", []) if a[0] in rules], alerts.get("CLAUDE.md")
    readme = (ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    start, end = (readme.index(m) + 1 for m in ("<!-- results:start -->", "<!-- results:end -->"))
    inside = [a for a in alerts.get("README.md", []) if start <= a[0] <= end]
    assert not inside, inside


def parse_added(spec):
    added = {}
    for entry in spec.split():
        path, _, ranges = entry.rpartition(":")
        for r in ranges.split(","):
            first, _, last = r.partition("-")
            added.setdefault(path, set()).update(range(int(first), int(last or first) + 1))
    return added


def test_parse_added():
    assert parse_added("a.md:1-3,7-7 b.py:2-2\n") == {"a.md": {1, 2, 3, 7}, "b.py": {2}}
    assert parse_added("") == {}


def test_added_lines_script(tmp_path):
    # Headers only: an added line that starts with "++ " is content. A base git cannot resolve is an error.
    if not shutil.which("git"):
        pytest.skip("git is not installed")

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    (tmp_path / "a.md").write_text("one\ntwo\n")
    (tmp_path / "gone.md").write_text("x\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    git("checkout", "-q", "-b", "topic")
    (tmp_path / "a.md").write_text("one\n++ b/added.md\ntwo\nthree\n")
    (tmp_path / "new.md").write_text("n\n")
    (tmp_path / "gone.md").unlink()
    git("add", "-A")
    git("commit", "-q", "-m", "topic")
    script = str(ROOT / ".vale/added-lines.sh")
    r = subprocess.run(["sh", script, "main"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert parse_added(r.stdout) == {"a.md": {2, 4}, "new.md": {1}}
    r = subprocess.run(["sh", script, "no-such-base"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode != 0 and not r.stdout.strip(), (r.returncode, r.stdout)


def test_lines_the_branch_adds():
    spec = os.environ.get("VALE_ADDED")
    if spec is None:
        if not (ROOT / ".git").exists():
            pytest.skip("no git history in this checkout: set VALE_ADDED to the output of .vale/added-lines.sh")
        base = os.environ.get("VALE_BASE", "origin/main")
        r = subprocess.run(["sh", ".vale/added-lines.sh", base], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            pytest.skip(f"cannot compare with {base}: {r.stderr.strip()}")
        spec = r.stdout
    added = parse_added(spec)
    files = sorted(p for p in added if (ROOT / p).is_file())
    if not files:
        return
    found = [f"{path}:{line}: {check} '{match}': {message}"
             for path, alerts in vale(*files).items() for line, check, match, message in alerts
             if line in added.get(path, ())]
    assert not found, "Vale on the lines this branch adds:\n" + "\n".join(found)
