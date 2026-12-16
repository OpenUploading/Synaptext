"""tests/families_public.sh runs every family's documented setup from the public snapshot; these static checks hold
it to what it relies on.

The run itself needs the public snapshot, Rust, maturin, uv and a large disk, and is an Azure ML step
(tests/families_public_azure.sh). Here: the wheel block it extracts installs the wheel and the core env, every family
it will meet has a SPEC.md and either a setup.sh with the contract's steps or no experiment, the script is exported
with the snapshot, and both scripts parse.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
FAMILIES = REPO / "families"


def wheel_block():
    """The README wheel block as the script extracts it: comments dropped, the audit line left out."""
    blocks = re.findall(r"^```bash\n(.*?)\n```$", (REPO / "README.md").read_text(encoding="utf-8"), re.S | re.M)
    wheel = [b for b in blocks if "pip install dist/synaptext-" in b]
    assert len(wheel) == 1, wheel
    lines = [re.sub(r"\s+#.*", "", x) for x in wheel[0].splitlines()]
    return [x for x in lines if x and not x.startswith("synaptext audit")]


def test_the_wheel_block_installs_the_wheel_and_the_core_env():
    lines = wheel_block()
    assert lines[0].startswith("pip install dist/synaptext-"), lines
    assert "synaptext setup core" in lines, lines


def test_every_family_has_a_spec_and_a_setup_with_the_contracts_steps():
    families = [d for d in sorted(FAMILIES.iterdir()) if (d / "SPEC.md").is_file()]
    assert len(families) >= 5, families
    for d in families:
        setup = d / "setup.sh"
        if not setup.is_file():
            continue   # listed as having no entry; the experiments check below holds it to having none
        text = setup.read_text(encoding="utf-8")
        for verb in ("env", "data", "prepare", "need"):
            assert re.search(rf"^\s*(\w+\|)*{verb}(\|\w+)*\)", text, re.M), f"{setup} has no {verb} step"


def test_a_family_without_setup_has_no_experiment():
    tomllib = pytest.importorskip("tomllib")
    exps = tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text(encoding="utf-8"))
    rows = exps.get("experiment", [])
    with_setup = {d.name for d in FAMILIES.iterdir() if (d / "setup.sh").is_file()}
    for row in rows:
        fam = row.get("family")
        if fam and (FAMILIES / fam / "SPEC.md").is_file():
            assert fam in with_setup, f"{row.get('id')}: family {fam} has no setup.sh"


def test_the_script_is_exported_with_the_snapshot():
    keep = ("tests/families_public.sh", "README.md", "scripts/wheel/build.sh", "families/SETUP.md")
    path = REPO / "scripts" / "release" / "public_snapshot.list"
    if not path.is_file():   # the public tree: the export left its own list out, and kept these files
        assert all((REPO / f).is_file() for f in keep), [f for f in keep if not (REPO / f).is_file()]
        return
    lst = path.read_text(encoding="utf-8")
    exclude = lst.split("[exclude]", 1)[1].split("\n[", 1)[0]
    entries = [x.strip() for x in exclude.splitlines() if x.strip() and not x.startswith("#")]
    for f in keep:
        assert not any(f == e or f.startswith(e.rstrip("/") + "/") for e in entries), f


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("name", ["families_public.sh", "families_public_azure.sh"])
def test_the_scripts_parse(name):
    r = subprocess.run(["bash", "-n", str(REPO / "tests" / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_listening_megs_setup_covers_e45_with_e44s_env_data_and_prepare(tmp_path):
    """E4.5 is set up as E4.4 is: the bm env, MEG-MASC, the completion files. In an empty workspace its env and
    prepare checks answer "not done" (exit 1), never "not covered" (exit 2), and `need` names E4.4's env and data.
    `synaptext measure` still reports it as not finishable (recipes.rs, NOT_FINISHABLE)."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "SYNAPTEXT_ROOT": str(tmp_path / "ws"),
           "SYNAPTEXT_REASON_FILE": str(tmp_path / "reason")}

    def setup(*step):
        return subprocess.run(["bash", str(FAMILIES / "listening_meg" / "setup.sh"), *step], env=env,
                              capture_output=True, text=True)

    for step in (["env", "E4.5", "--check"], ["prepare", "E4.5", "--check"]):
        r = setup(*step)
        assert r.returncode == 1, (step, r.returncode, r.stderr)
    need = {e: setup("need", e) for e in ("E4.4", "E4.5")}
    for e, r in need.items():
        assert r.returncode in (0, 3), (e, r.returncode, r.stderr)   # 3: this machine lacks a tool
    e44, e45 = (json.loads(need[e].stdout) for e in ("E4.4", "E4.5"))
    assert e45["experiment"] == "E4.5"
    assert (e45["envs"], e45["datasets"], e45["disk_gb"], e45["cuda_min"]) == (
        e44["envs"], e44["datasets"], e44["disk_gb"], e44["cuda_min"]), (e44, e45)
    assert e45["envs"] == ["listening_meg_bm"] and e45["datasets"] == ["gwilliams2022"], e45


# The package each tool comes in, as families/lib/workspace.sh's _bench_tool_hint names it; uv is not an apt package.
TOOL_PACKAGE = {"md5sum": "coreutils", "sha256sum": "coreutils", "timeout": "coreutils", "stat": "coreutils",
                "df": "coreutils", "sort": "coreutils", "nice": "coreutils", "flock": "util-linux",
                "xargs": "findutils", "find": "findutils", "awk": "gawk", "cc": "gcc"}


def packages_setup_checks(setup):
    """The apt packages a family's setup.sh checks for: its tool lists, and the libraries it names in an apt hint."""
    text = setup.read_text(encoding="utf-8")
    tools = set()
    for m in re.finditer(r"^\s*[A-Z_]*TOOLS=\(([^)]*)\)", text, re.M):
        tools.update(m.group(1).split())
    for m in re.finditer(r"^\s*bench_need_tools ([a-z][\w+ -]*)$", text, re.M):
        tools.update(m.group(1).split())
    pkgs = {TOOL_PACKAGE.get(t, t) for t in tools if t != "uv"}
    pkgs.update(re.findall(r"apt-get install (lib[\w.+-]+)", text))
    return pkgs


@pytest.mark.parametrize("family", sorted(d.name for d in FAMILIES.iterdir() if (d / "setup.sh").is_file()))
def test_the_docs_list_every_system_package_the_setup_checks_for(family):
    want = packages_setup_checks(FAMILIES / family / "setup.sh")
    table = re.search(rf"^\| `{family}` \| `sudo apt-get install ([^`]+)` \|$",
                      (FAMILIES / "SETUP.md").read_text(encoding="utf-8"), re.M)
    assert table, f"families/SETUP.md has no apt-get line for {family}"
    assert set(table.group(1).split()) == want, (family, sorted(want))
    spec = re.search(r"^## Requirements\n.*?^```bash\nsudo apt-get install ([^\n]+)\n```$",
                     (FAMILIES / family / "SPEC.md").read_text(encoding="utf-8"), re.M | re.S)
    assert spec, f"families/{family}/SPEC.md has no Requirements apt-get line"
    assert spec.group(1) == table.group(1), family
