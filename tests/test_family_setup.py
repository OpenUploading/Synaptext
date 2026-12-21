"""families/lib/workspace.sh and the setup.sh contract of the families (docs/experiments.md T7.2: no site knowledge).

Every case runs bash under `env -i` with a temporary HOME, so nothing of the machine's own workspace or site env
file is seen, and nothing here downloads or builds.
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = pytest.importorskip("tomli")

REPO = Path(__file__).resolve().parent.parent
LIB = REPO / "families" / "lib" / "workspace.sh"
READING = REPO / "families" / "reading_eeg" / "setup.sh"
MEG = REPO / "families" / "listening_meg" / "setup.sh"
TANG = REPO / "families" / "semantic_fmri" / "setup.sh"
INNER = REPO / "families" / "inner_speech_eeg" / "setup.sh"
FOUNDATION = REPO / "families" / "foundation" / "setup.sh"
INTRACRANIAL = REPO / "families" / "intracranial" / "setup.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def bash(script, home, **env):
    base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "LANG": "C.UTF-8"}
    return subprocess.run(["bash", "-c", script], env={**base, **env}, capture_output=True, text=True, timeout=60)


def ws(home, *names, **env):
    """Source the library and print the named variables, one per line."""
    show = "; ".join(f'echo "{n}=${{{n}:-}}"' for n in names)
    r = bash(f'source "{LIB}" && {show}', home, **env)
    assert r.returncode == 0, r.stderr
    return dict(line.split("=", 1) for line in r.stdout.splitlines())


def test_default_workspace_is_under_home_with_official_sources(tmp_path):
    v = ws(tmp_path, "SYNAPTEXT_ROOT", "SYNAPTEXT_DATA", "SYNAPTEXT_RUNS", "HF_HOME", "UV_CACHE_DIR", "PYPI_INDEX",
           "TORCH_CU111_LINKS", "ZUCO_HF_MIRROR", "HF_ENDPOINT", "SYNAPTEXT_MIN_FREE_GB", "SYNAPTEXT_SITE")
    root = f"{tmp_path}/.synaptext"
    assert v["SYNAPTEXT_ROOT"] == root
    assert (v["SYNAPTEXT_DATA"], v["SYNAPTEXT_RUNS"]) == (f"{root}/datasets", f"{root}/runs")
    assert (v["HF_HOME"], v["UV_CACHE_DIR"]) == (f"{root}/cache/hf", f"{root}/cache/uv")
    assert v["PYPI_INDEX"] == "https://pypi.org/simple"
    assert v["TORCH_CU111_LINKS"].startswith("https://download.pytorch.org/")
    assert v["ZUCO_HF_MIRROR"] == "https://huggingface.co"
    assert v["HF_ENDPOINT"] == ""          # huggingface_hub's own default
    assert (v["SYNAPTEXT_MIN_FREE_GB"], v["SYNAPTEXT_SITE"]) == ("20", "")
    assert not (tmp_path / ".synaptext").exists(), "sourcing the library creates nothing"


def test_set_variables_are_kept(tmp_path):
    v = ws(tmp_path, "SYNAPTEXT_ROOT", "SYNAPTEXT_DATA", "SYNAPTEXT_RUNS", "HF_HOME",
           SYNAPTEXT_ROOT="/w", SYNAPTEXT_DATA="/d", HF_HOME="/h")
    assert (v["SYNAPTEXT_ROOT"], v["SYNAPTEXT_DATA"], v["SYNAPTEXT_RUNS"], v["HF_HOME"]) == ("/w", "/d", "/w/runs", "/h")


def test_the_older_variable_names_are_read_with_one_note(tmp_path):
    # BENCH_<NAME> is read as SYNAPTEXT_<NAME> until a later release; an empty value counts as unset.
    note = "; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be removed in a later minor release"
    r = bash(f'source "{LIB}" && echo "$SYNAPTEXT_ROOT $SYNAPTEXT_DATA $SYNAPTEXT_RUNS"', tmp_path,
             BENCH_ROOT="/w", BENCH_DATA="/d", SYNAPTEXT_RUNS="/r", BENCH_RUNS="/old", BENCH_YES="")
    assert (r.returncode, r.stdout) == (0, "/w /d /r\n"), r.stderr
    notes = [line for line in r.stderr.splitlines() if line.startswith("note: read ")]
    assert notes == ["note: read BENCH_DATA as SYNAPTEXT_DATA, BENCH_ROOT as SYNAPTEXT_ROOT" + note], r.stderr
    # The new name wins and needs no note.
    r = bash(f'source "{LIB}" && echo "$SYNAPTEXT_ROOT"', tmp_path, BENCH_ROOT="/old", SYNAPTEXT_ROOT="/new")
    assert (r.returncode, r.stdout) == (0, "/new\n") and "note:" not in r.stderr, r.stderr


def test_a_set_root_is_used_as_it_is(tmp_path):
    v = ws(tmp_path, "SYNAPTEXT_ROOT", "SYNAPTEXT_RUNS", SYNAPTEXT_ROOT="/site/root")
    assert (v["SYNAPTEXT_ROOT"], v["SYNAPTEXT_RUNS"]) == ("/site/root", "/site/root/runs")


def test_sources_by_site_name_only_and_single_overrides_win(tmp_path):
    by_root = ws(tmp_path, "SYNAPTEXT_SITE", "SYNAPTEXT_MIN_FREE_GB", SYNAPTEXT_ROOT="/data/w")
    assert (by_root["SYNAPTEXT_SITE"], by_root["SYNAPTEXT_MIN_FREE_GB"]) == ("", "20"), "a workspace path picks no site"
    override = ws(tmp_path, "PYPI_INDEX", "SYNAPTEXT_MIN_FREE_GB", SYNAPTEXT_SITE="cn-mirrors",
                  PYPI_INDEX="https://pypi.org/simple", SYNAPTEXT_MIN_FREE_GB="7")
    assert (override["PYPI_INDEX"], override["SYNAPTEXT_MIN_FREE_GB"]) == ("https://pypi.org/simple", "7")
    azure = ws(tmp_path, "PYPI_INDEX", SYNAPTEXT_SITE="azure")   # no file for it: official sources
    assert azure["PYPI_INDEX"] == "https://pypi.org/simple"


def test_cn_mirrors_sets_the_mirrors_and_keeps_the_default_disk_floor(tmp_path):
    v = ws(tmp_path, "PYPI_INDEX", "TORCH_CU126_LINKS", "HF_ENDPOINT", "SYNAPTEXT_MIN_FREE_GB", SYNAPTEXT_SITE="cn-mirrors")
    assert "aliyun" in v["PYPI_INDEX"] and "aliyun" in v["TORCH_CU126_LINKS"]
    assert (v["HF_ENDPOINT"], v["SYNAPTEXT_MIN_FREE_GB"]) == ("https://hf-mirror.com", "20")


def test_markers_follow_their_inputs(tmp_path):
    lock = tmp_path / "lock.txt"
    lock.write_text("torch==1\n")
    s = (f'source "{LIB}" && bench_is_ok fam/x "{lock}" && echo early; bench_mark_ok fam/x "{lock}" && '
         f'bench_is_ok fam/x "{lock}" && echo marked; echo "torch==2" > "{lock}"; bench_is_ok fam/x "{lock}" || echo stale')
    r = bash(s, tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["marked", "stale"]
    assert (tmp_path / ".synaptext" / "state" / "setup" / "fam" / "x.ok").is_file()


def test_disk_floor_and_missing_tools_exit_3_with_a_one_line_reason(tmp_path):
    reason = tmp_path / "reason"
    r = bash(f'source "{LIB}" && bench_need_free "{tmp_path}" 0', tmp_path, SYNAPTEXT_MIN_FREE_GB="999999999",
             SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 3 and "must stay free" in r.stderr
    assert reason.read_text().count("\n") == 1 and "must stay free" in reason.read_text()
    r = bash(f'source "{LIB}" && bench_need_tools bash no-such-tool-xyz other-missing-xyz', tmp_path,
             SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 3 and "no-such-tool-xyz other-missing-xyz" in r.stderr
    assert "no-such-tool-xyz other-missing-xyz" in reason.read_text()


def test_no_reason_file_for_failures_or_when_not_asked(tmp_path):
    reason = tmp_path / "reason"
    r = bash(f'source "{LIB}" && bench_die 1 "step failed"', tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 1 and not reason.exists()
    r = bash(f'source "{LIB}" && bench_die 3 "cannot"', tmp_path)
    assert r.returncode == 3 and "cannot" in r.stderr


@pytest.mark.parametrize("args", [[], ["build", "E2.3"], ["env"], ["env", "E9.9"], ["data", "zuco3"],
                                  ["data", "E2.3"], ["prepare", "zuco1"], ["env", "E2.3", "--force"]])
def test_reading_eeg_usage_errors_exit_2(tmp_path, args):
    reason = tmp_path / "reason"
    r = bash(f'bash "{READING}" ' + " ".join(args), tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "usage" in r.stderr and reason.read_text().startswith("usage: ")


@pytest.mark.parametrize("args", [["env", "E2.3"], ["prepare", "E2.5"], ["data", "zuco1"], ["env", "E2.1"],
                                  ["env", "E2.6"], ["prepare", "E2.1"], ["prepare", "E2.6"]])
def test_reading_eeg_check_on_an_empty_workspace_is_not_done(tmp_path, args):
    r = bash(f'bash "{READING}" ' + " ".join(args) + " --check", tmp_path)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert r.stdout == ""


def test_reading_eeg_download_needs_consent_then_a_complete_manifest_is_done(tmp_path):
    reason = tmp_path / "reason"
    r = bash(f'bash "{READING}" data zuco2', tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr and "SYNAPTEXT_YES=1" in reason.read_text()
    man = tmp_path / ".synaptext" / "datasets" / "_manifests"
    man.mkdir(parents=True)
    header = "path\tbytes\tmtime\talgo\thash\tstatus\turl\n"
    (man / "zuco2.tsv").write_text(header + "a.mat\t1\t0\tmd5\tx\tok\tu\nb.mat\t1\t0\tmd5\ty\tmissing\tu\n")
    assert bash(f'bash "{READING}" data zuco2 --check', tmp_path).returncode == 1
    (man / "zuco2.tsv").write_text(header + "a.mat\t1\t0\tmd5\tx\tok\tu\nb.mat\t1\t0\tmd5\ty\tok\tu\n")
    assert bash(f'bash "{READING}" data zuco2 --check', tmp_path).returncode == 0
    r = bash(f'bash "{READING}" data zuco2', tmp_path)   # done: no consent needed, nothing fetched
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("args", [[], ["env", "E2.3"], ["env", "E4.9"], ["data", "zuco1"], ["data", "E4.3"],
                                  ["prepare", "libribrain"], ["env", "E4.3", "--force"], ["lock", "libribrain"],
                                  ["lock", "E4.3", "--check"]])
def test_listening_meg_usage_errors_exit_2(tmp_path, args):
    reason = tmp_path / "reason"
    r = bash(f'bash "{MEG}" ' + " ".join(args), tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "usage" in r.stderr and reason.read_text().startswith("usage: ")


@pytest.mark.parametrize("args", [["env", "E4.1"], ["env", "E4.3"], ["env", "E4.4"], ["prepare", "E4.3"],
                                  ["prepare", "E4.4"], ["data", "libribrain"], ["data", "gwilliams2022"]])
def test_listening_meg_check_on_an_empty_workspace_is_not_done(tmp_path, args):
    r = bash(f'bash "{MEG}" ' + " ".join(args) + " --check", tmp_path)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert r.stdout == ""


def test_listening_meg_prepare_of_the_pnpl_experiments_has_nothing_to_do(tmp_path):
    for e in ("E4.1", "E4.2"):
        assert bash(f'bash "{MEG}" prepare {e} --check', tmp_path).returncode == 0


def test_listening_meg_download_needs_consent(tmp_path):
    reason = tmp_path / "reason"
    for ds in ("libribrain", "gwilliams2022"):
        r = bash(f'bash "{MEG}" data {ds}', tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
        assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr, r.stderr
        assert reason.read_text().startswith(f"{ds} needs a download")


def test_listening_meg_prepare_e44_writes_the_project_markers_once_the_data_is_complete(tmp_path):
    root = tmp_path / ".synaptext" / "datasets"
    (root / "gwilliams2022" / "download").mkdir(parents=True)
    r = bash(f'bash "{MEG}" prepare E4.4', tmp_path)
    assert r.returncode == 1 and "not downloaded" in r.stderr
    (root / "_manifests").mkdir()
    (root / "_manifests" / "gwilliams2022.tsv").write_text(
        "path\tbytes\tmtime\talgo\thash\tstatus\turl\ndownload/a.fif\t1\t0\tsha256\tx\tok\tu\n")
    r = bash(f'bash "{MEG}" prepare E4.4', tmp_path)
    assert r.returncode == 0, r.stderr
    for n in ("ag3kj", "h2tzn", "u5327"):
        assert (root / "gwilliams2022" / "download" / n).read_text() == "success"
    assert bash(f'bash "{MEG}" prepare E4.4 --check', tmp_path).returncode == 0


@pytest.mark.parametrize("args", [[], ["env", "E4.3"], ["data", "zuco1"], ["data", "E5.2"], ["prepare", "tang2023"],
                                  ["env", "E5.2", "--force"], ["lock", "tang2023"], ["lock", "E5.2", "--check"]])
def test_semantic_fmri_usage_errors_exit_2(tmp_path, args):
    reason = tmp_path / "reason"
    r = bash(f'bash "{TANG}" ' + " ".join(args), tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "usage" in r.stderr and reason.read_text().startswith("usage: ")


@pytest.mark.parametrize("args", [["env", "E5.2"], ["prepare", "E5.3"], ["data", "tang2023"]])
def test_semantic_fmri_check_on_an_empty_workspace_is_not_done(tmp_path, args):
    r = bash(f'bash "{TANG}" ' + " ".join(args) + " --check", tmp_path)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert r.stdout == ""


def test_semantic_fmri_tang_subjects_must_be_s1_to_s3(tmp_path):
    reason = tmp_path / "reason"
    r = bash(f'bash "{TANG}" prepare E5.4 --check', tmp_path, TANG_SUBJECTS="S2 UTS03", SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 2 and "TANG_SUBJECTS" in r.stderr, (r.returncode, r.stderr)
    assert reason.read_text().startswith("TANG_SUBJECTS: ")


def test_semantic_fmri_prepare_of_one_subject_on_an_empty_workspace_is_not_done(tmp_path):
    r = bash(f'bash "{TANG}" prepare E5.4 --check', tmp_path, TANG_SUBJECTS="S2")
    assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stderr)


def test_semantic_fmri_lock_holds_every_direct_pin_and_the_bootstrap_packages():
    """lock/tang2023.in keeps the 19 direct pins, in their order; setup.sh holds none inline. The lock that
    `env` installs has each of them at the same version, and pins pip, setuptools and wheel, so the env does
    not depend on how its venv was made."""
    def norm(req):
        name, _, version = req.partition("==")
        return re.sub(r"[-_.]+", "-", name).lower(), version
    code = "\n".join(line.split("#", 1)[0] for line in TANG.read_text().splitlines())
    assert not re.search(r"\b(numpy|torch|datasets|transformers)==", code), "no pins inline in setup.sh"
    pins = [p for p in (TANG.parent / "lock" / "tang2023.in").read_text().splitlines() if p and not p.startswith("#")]
    assert len(pins) == 19 and pins[:3] == ["numpy==1.24.0", "h5py==3.11.0", "torch==2.0.0"]
    assert "datasets==2.7.0" in pins and pins[-1] == "pytest==7.4.4"
    lock = dict(norm(p) for p in (TANG.parent / "lock" / "tang2023.txt").read_text().splitlines()
                if p and not p.startswith("#"))
    assert all(lock.get(name) == version for name, version in map(norm, pins)), "every direct pin, at its version"
    assert lock["pip"] == "24.2" and lock["setuptools"] == "59.6.0" and lock["wheel"] == "0.48.0"
    assert len(lock) == 86


def tang_series(fam, kind="patches"):
    """The file names of fam/<kind>/series, in order (kind: patches or edits)."""
    series = fam / kind / "series"
    if not series.is_file():  # the public release holds no patches/series for semantic_fmri
        return []
    return [ln.split()[0] for ln in series.read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]


def tang_copy(tmp_path, edits=True, patches=None):
    """A copy of families/{lib,sites,semantic_fmri}; returns its setup.sh. The edit files (edits/series) are in every
    tree; the patches and their series only in the development repository. edits=False removes the edit files;
    patches=False removes patches/ as the public release does, patches=True puts a stand-in for each patch this tree
    lacks (and the series, named after the edit files, where it lacks that too), None leaves them as they are."""
    repo = tmp_path / "repo"
    for d in ("lib", "sites", "semantic_fmri"):
        shutil.copytree(REPO / "families" / d, repo / "families" / d)
    fam = repo / "families" / "semantic_fmri"
    if not edits:
        for name in tang_series(fam, "edits"):
            (fam / "edits" / name).unlink()
    if patches is False:
        shutil.rmtree(fam / "patches", ignore_errors=True)
    elif patches is True and not (fam / "patches" / "series").is_file():
        (fam / "patches").mkdir(exist_ok=True)
        (fam / "patches" / "series").write_text(
            "".join(n.removesuffix(".toml") + ".patch\n" for n in tang_series(fam, "edits")))
    for name in tang_series(fam):
        f = fam / "patches" / name
        if patches is True and not f.exists():
            f.write_text("# stand-in for a patch this tree does not hold\n")
    return fam / "setup.sh"


@pytest.mark.parametrize("edits,patches", [(True, False), (False, True)], ids=["edits-only", "patches-only"])
def test_semantic_fmri_download_needs_consent(tmp_path, edits, patches):
    """With either whole set of changes to the upstream, the edit files (as the public release holds them) or the
    patches, the steps run: here `data` gets as far as asking for consent."""
    reason = tmp_path / "reason"
    r = bash(f'bash "{tang_copy(tmp_path, edits=edits, patches=patches)}" data tang2023', tmp_path,
             SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr, r.stderr
    assert reason.read_text().startswith("tang2023 needs a download")


@pytest.mark.parametrize("step", ["env E5.2", "data tang2023", "prepare E5.3"])
@pytest.mark.parametrize("keep", [0, 5])
def test_semantic_fmri_without_its_changes_stops_and_says_why(tmp_path, step, keep):
    """With neither a whole set of edit files nor a whole set of patches, env, data and prepare stop with exit 3
    before they install, download or build anything, and name docs/third-party.md; so does a tree that holds only
    some edit files. --check still answers 1 (not done)."""
    setup = tang_copy(tmp_path, edits=False, patches=False)
    src = REPO / "families" / "semantic_fmri" / "edits"
    for name in tang_series(src.parent, "edits")[:keep]:
        shutil.copyfile(src / name, setup.parent / "edits" / name)
    reason = tmp_path / "reason"
    r = bash(f'bash "{setup}" {step}', tmp_path, SYNAPTEXT_REASON_FILE=str(reason), SYNAPTEXT_YES="1")
    assert r.returncode == 3, (r.returncode, r.stderr)
    assert f"missing here: {keep} of 6 edit files in edits/series; see docs/third-party.md" in r.stderr
    assert "docs/third-party.md" in r.stderr
    assert reason.read_text().startswith("the changes to HuthLab/semantic-decoding are missing here")
    root = tmp_path / ".synaptext"
    for made in ("envs/tang2023", "state/setup/semantic_fmri", "datasets/tang2023", "upstream/semantic-decoding",
                 "work/semantic-decoding"):
        assert not (root / made).exists(), made
    c = bash(f'bash "{setup}" {step} --check', tmp_path)
    assert c.returncode == 1 and c.stdout == "", (c.returncode, c.stderr)


def test_no_family_script_sources_an_env_file_from_the_home_directory():
    """Every family script finds its workspace through families/lib/workspace.sh, or (the Azure step scripts) sources
    $SYNAPTEXT_ROOT/env.sh; none sources a fixed env file under the home directory."""
    bad = []
    for f in sorted((REPO / "families").rglob("*.sh")):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if re.search(r'(source|\.)\s+"?(~|\$HOME|\$\{HOME\})/[^"]*env\.sh', code):
                bad.append(f"{f.relative_to(REPO)}:{i}")
    assert not bad, bad


# ---- setup.sh need <experiment> ------------------------------------------------------------------------------------
EXPERIMENTS = {e["id"]: e for e in tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())["experiment"]}
NEED_CASES = ([(READING, e) for e in ("E2.1", "E2.2", "E2.3", "E2.4", "E2.5", "E2.6")]
              + [(MEG, e) for e in ("E4.1", "E4.2", "E4.3", "E4.10", "E4.12", "E4.4", "E4.6")]
              + [(TANG, e) for e in ("E5.2", "E5.3", "E5.4", "E5.5", "E5.6")]
              + [(INNER, "E1.6")]
              + [(FOUNDATION, e) for e in ("E9.1", "E9.2", "E9.3")])


def tool_path(tmp_path, tools):
    """A PATH holding only bash, dirname and stand-ins for `tools`: what `need` finds, and nothing else."""
    d = tmp_path / f"bin{len(list(tmp_path.glob('bin*')))}"
    d.mkdir()
    for t in ("bash", "dirname"):
        (d / t).symlink_to(shutil.which(t))
    for t in tools:
        if not (d / t).exists():
            (d / t).write_text("#!/bin/sh\nexit 0\n")
            (d / t).chmod(0o755)
    return str(d)


@pytest.mark.parametrize("script,exp", NEED_CASES, ids=[e for _, e in NEED_CASES])
def test_need_prints_one_json_line_of_what_setup_needs_and_writes_nothing(tmp_path, script, exp):
    r = bash(f'bash "{script}" need {exp}', tmp_path)
    assert r.returncode in (0, 3), (r.returncode, r.stderr)
    assert len(r.stdout.splitlines()) == 1, r.stdout
    n = json.loads(r.stdout)
    assert (n["family"], n["experiment"]) == (script.parent.name, exp)
    assert n["datasets"] == EXPERIMENTS[exp]["datasets"]
    assert n["envs"] and n["tools"] and len(set(n["tools"])) == len(n["tools"])
    assert isinstance(n["disk_gb"], int) and n["disk_gb"] > 0
    assert re.fullmatch(r"\d+\.\d+", n["cuda_min"])
    assert set(n["missing_tools"]) <= set(n["tools"])
    assert n["ok"] is (not n["missing_tools"]) and n["ok"] is (r.returncode == 0)
    assert not (tmp_path / ".synaptext").exists(), "need writes nothing"
    # With every tool it lists, and nothing else, on PATH: nothing is missing.
    r = bash(f'bash "{script}" need {exp}', tmp_path, PATH=tool_path(tmp_path, n["tools"]))
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == {**n, "missing_tools": [], "ok": True}


def test_need_exits_3_naming_each_missing_tool_and_how_to_install_it(tmp_path):
    tools = json.loads(bash(f'bash "{READING}" need E2.3', tmp_path).stdout)["tools"]
    assert {"uv", "flock"} <= set(tools)
    reason = tmp_path / "reason"
    r = bash(f'bash "{READING}" need E2.3', tmp_path, PATH=tool_path(tmp_path, set(tools) - {"uv", "flock"}),
             SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 3, r.stderr
    n = json.loads(r.stdout)   # the line comes first, so `synaptext doctor` reads it either way
    assert n["missing_tools"] == [t for t in tools if t in ("uv", "flock")] and n["ok"] is False
    line = reason.read_text()
    assert line.count("\n") == 1 and line.strip() in r.stderr
    assert line.startswith(f"missing on this machine: {' '.join(n['missing_tools'])}. Install them, then run again: ")
    assert "uv: curl -LsSf https://astral.sh/uv/install.sh | sh, or pip install uv" in line
    assert "flock: apt-get install util-linux (Debian, Ubuntu) or dnf install util-linux (Fedora, RHEL)" in line


def test_a_step_that_lacks_a_tool_says_which_package_has_it(tmp_path):
    reason = tmp_path / "reason"
    r = bash(f'source "{LIB}" && bench_need_tools bash md5sum unzip', tmp_path, PATH=tool_path(tmp_path, []),
             SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 3
    assert reason.read_text() == ("missing on this machine: md5sum unzip. Install them, then run again: "
                                  "md5sum: apt-get install coreutils (Debian, Ubuntu) or dnf install coreutils "
                                  "(Fedora, RHEL); unzip: apt-get install unzip (Debian, Ubuntu) or dnf install "
                                  "unzip (Fedora, RHEL)\n")


@pytest.mark.parametrize("script,args", [(READING, "need"), (READING, "need E2.7"), (READING, "need zuco1"),
                                         (READING, "need E2.2 --check"), (READING, "lock"), (READING, "lock zuco1"),
                                         (READING, "lock E2.2 --check"), (MEG, "need E4.9"), (MEG, "need libribrain"),
                                         (TANG, "need tang2023"), (TANG, "need E5.2 extra")])
def test_need_usage_errors_exit_2(tmp_path, script, args):
    r = bash(f'bash "{script}" {args}', tmp_path)
    assert r.returncode == 2 and "usage" in r.stderr and r.stdout == "", (r.returncode, r.stderr)


def test_reading_eeg_glim_experiments_need_the_glim_env_both_corpora_and_cuda_12(tmp_path):
    for exp in ("E2.1", "E2.6"):
        n = json.loads(bash(f'bash "{READING}" need {exp}', tmp_path).stdout)
        assert (n["envs"], n["datasets"], n["cuda_min"]) == (["reading_eeg_glim"], ["zuco1", "zuco2"], "12.1")
    n = json.loads(bash(f'bash "{READING}" need E2.2', tmp_path).stdout)
    assert (n["envs"], n["cuda_min"]) == (["reading_eeg_wang"], "11.1")


@pytest.mark.parametrize("args", [[], ["env", "E10.3"], ["data", "E10.1"], ["data", "zuco1"], ["prepare", "verwoert2022"],
                                  ["env", "E10.1", "--force"], ["lock", "E10.1", "--check"], ["need", "E10.1", "--check"]])
def test_intracranial_usage_errors_exit_2(tmp_path, args):
    reason = tmp_path / "reason"
    r = bash(f'bash "{INTRACRANIAL}" ' + " ".join(args), tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 2, (r.returncode, r.stderr)
    assert "usage" in r.stderr and reason.read_text().startswith("usage: ")


@pytest.mark.parametrize("args", [["env", "E10.1"], ["prepare", "E10.1"], ["env", "E10.2"], ["prepare", "E10.2"],
                                  ["data", "verwoert2022"],
                                  ["data", "angrick2024"], ["data", "chen2024_hb02"], ["data", "braintreebank"]])
def test_intracranial_check_on_an_empty_workspace_is_not_done(tmp_path, args):
    r = bash(f'bash "{INTRACRANIAL}" ' + " ".join(args) + " --check", tmp_path)
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert r.stdout == ""


def test_intracranial_download_needs_consent(tmp_path):
    reason = tmp_path / "reason"
    for ds in ("verwoert2022", "angrick2024", "chen2024_hb02", "braintreebank"):
        r = bash(f'bash "{INTRACRANIAL}" data {ds}', tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
        assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr, r.stderr
        assert reason.read_text().startswith(f"{ds} needs a download")


def test_intracranial_prepare_says_which_step_comes_first(tmp_path):
    for exp in ("E10.1", "E10.2"):
        r = bash(f'bash "{INTRACRANIAL}" prepare {exp}', tmp_path)
        assert r.returncode == 1 and f"run setup.sh env {exp} first" in r.stderr, r.stderr
        assert r.stdout == ""


def test_intracranial_patch_series_names_files_that_exist():
    series = REPO / "families" / "intracranial" / "patches" / "series"
    rows = [l.split() for l in series.read_text().splitlines() if l.strip() and not l.startswith("#")]
    clones = {l.split()[1] for l in (REPO / "families" / "intracranial" / "upstream.lock").read_text().splitlines()
              if l.strip() and not l.startswith("#")}
    assert rows and all(len(r) >= 2 and r[0] in clones for r in rows), rows
    names = [n + ".patch" for r in rows for n in r[1:]]
    assert all((series.parent / n).is_file() for n in names), names


def test_reading_eeg_glim_prepare_says_which_step_comes_first(tmp_path):
    r = bash(f'bash "{READING}" prepare E2.6', tmp_path)
    assert r.returncode == 1 and "run setup.sh env E2.6 first" in r.stderr, r.stderr
    assert r.stdout == ""


def test_reading_eeg_glim_pins_match_the_run_modules():
    """The checkpoint sha256 setup.sh checks is the one run_e21.py checks; the MiniLM revision is glim_scores.py's."""
    text = READING.read_text()
    e21 = (REPO / "families" / "reading_eeg" / "run_e21.py").read_text()
    scores = (REPO / "families" / "reading_eeg" / "glim_scores.py").read_text()
    sha = re.search(r'^CKPT_SHA256="?([0-9a-f]{64})', text, re.M).group(1)
    assert f'CKPT_SHA256 = "{sha}"' in e21
    rev = re.search(r"MINILM_REV=([0-9a-f]{40})", text).group(1)
    assert rev in scores
    assert 'CKPT_NAME = "glim-zuco-epoch=199-step=49600.ckpt"' in e21
    assert "glim-zuco-epoch=199-step=49600.ckpt" in (REPO / "families" / "reading_eeg" / "re_env.sh").read_text()


AZURE_SETUP = {"reading_eeg/azure_zuco.sh": ["env E2.3"], "reading_eeg/azure_glim.sh": ["env E2.1"],
               "reading_eeg/azure_glim_rescore.sh": ["env E2.1"],
               "listening_meg/azure_libribrain.sh": ["env E4.2"],
               "listening_meg/azure_megxl.sh": ["env E4.3", "prepare E4.3"],
               "listening_meg/azure_e412.sh": ["env E4.12", "prepare E4.12"],
               "listening_meg/azure_brainmagick.sh": ["env E4.4"],
               "listening_meg/azure_e45.sh": ["env E4.4"],
               "listening_meg/azure_brennan.sh": ["env E4.6", "prepare E4.6"],
               "listening_meg/azure_input_controls_bm.sh": ["env E4.4", "env E4.6", "prepare E4.6"],
               "listening_meg/azure_input_controls_e46.sh": ["env E4.6", "prepare E4.6"],
               "listening_meg/azure_input_controls_libribrain.sh": ["env E4.2"],
               "semantic_fmri/azure_e53.sh": ["env E5.3", "prepare E5.3"],
               "semantic_fmri/azure_e54_e55.sh": ["env E5.4", "prepare E5.4"],
               "semantic_fmri/azure_e56.sh": ["env E5.6", "prepare E5.6"],
               "foundation/azure_ubm.sh": ['env "$EXP"', 'prepare "$EXP"'],
               "intracranial/azure_data.sh": ['data "$ds"'],
               "intracranial/azure_e101_check.sh": ["data verwoert2022", "env E10.1", "prepare E10.1"],
               "intracranial/azure_e101.sh": ["data verwoert2022", "env E10.1", "prepare E10.1"],
               "intracranial/azure_e102_check.sh": ["data angrick2024", "env E10.2", "prepare E10.2"],
               "intracranial/azure_e102.sh": ["data angrick2024", "env E10.2", "prepare E10.2"]}


@pytest.mark.parametrize("script", sorted(AZURE_SETUP))
def test_azure_step_scripts_set_up_through_setup_sh(script):
    code = "\n".join(line.split("#", 1)[0] for line in (REPO / "families" / script).read_text().splitlines())
    for step in AZURE_SETUP[script]:
        assert f'bash "$HERE/setup.sh" {step}' in code, step


FAKE_UV = '''#!/bin/sh
echo "$*" >> "$UV_LOG"
for a in "$@"; do last="$a"; done
case "$1 $2" in
  "pip freeze"*) printf 'numpy==1.24.4\\ntorch==1.9.0+cu111\\n' ;;
  venv*) mkdir -p "$last/bin"; printf '#!/bin/sh\\necho 3.8.20\\n' > "$last/bin/python"; chmod +x "$last/bin/python" ;;
esac
'''


def test_reading_eeg_lock_resolves_the_in_file_afresh_and_rewrites_only_the_lock(tmp_path):
    """`setup.sh lock`, on a copy of the family with a stand-in for uv: it installs
    lock/<env>.in into a scratch env with the env's own sources, freezes it into lock/<env>.txt with a header that names
    the new commands, removes the scratch env, and leaves the family env alone."""
    repo = tmp_path / "repo"
    for d in ("lib", "sites", "reading_eeg"):
        shutil.copytree(REPO / "families" / d, repo / "families" / d)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "uv").write_text(FAKE_UV)
    (fake / "uv").chmod(0o755)
    log = tmp_path / "uv.log"
    r = bash(f'bash "{repo / "families" / "reading_eeg" / "setup.sh"}" lock E2.4', tmp_path,
             PATH=f"{fake}:{os.environ.get('PATH', '/usr/bin:/bin')}", UV_LOG=str(log),
             PYPI_INDEX="https://pypi.example/simple", TORCH_CU111_LINKS="https://wheels.example/cu111")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    lock = (repo / "families" / "reading_eeg" / "lock" / "reading_eeg_wang.txt").read_text().splitlines()
    assert lock[0].startswith("# uv pip freeze of envs/reading_eeg_wang (python 3.8.20), ")
    assert "setup.sh lock <experiment>" in lock[1]
    assert lock[2:] == ["numpy==1.24.4", "torch==1.9.0+cu111"]
    install = [c for c in log.read_text().splitlines() if c.startswith("pip install")]
    assert len(install) == 1
    assert "--index-url https://pypi.example/simple --find-links https://wheels.example/cu111 -r " in install[0]
    assert install[0].endswith("families/reading_eeg/lock/reading_eeg_wang.in")
    root = tmp_path / ".synaptext"
    assert not (root / "tmp" / "lock-reading_eeg_wang").exists(), "the scratch env is removed"
    assert not (root / "envs" / "reading_eeg_wang").exists(), "the family env is not touched"
    assert (REPO / "families" / "reading_eeg" / "lock" / "reading_eeg_wang.txt").read_text().splitlines()[2:] != lock[2:]


@pytest.mark.parametrize("exp,env,python,links", [("E4.1", "pnpl", "3.10.22", "TORCH_CU126_LINKS"),
                                                   ("E4.6", "bm", "3.8.20", "TORCH_CU113_LINKS"),
                                                   ("E4.10", "xl", "3.12.12", "TORCH_CU126_LINKS"),
                                                   ("E4.12", "sb2t", "3.11.11", "TORCH_CU124_LINKS")])
def test_listening_meg_lock_resolves_the_in_file_afresh_and_rewrites_only_the_lock(tmp_path, exp, env, python, links):
    """`setup.sh lock` for each listening env, on a copy of the family with a stand-in for uv: the env's own Python
    and torch wheel index, then the lock under a header that names
    the new commands; the scratch env is removed and the family env untouched."""
    repo = tmp_path / "repo"
    for d in ("lib", "sites", "listening_meg"):
        shutil.copytree(REPO / "families" / d, repo / "families" / d)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    (fake / "uv").write_text(FAKE_UV)
    (fake / "uv").chmod(0o755)
    log = tmp_path / "uv.log"
    r = bash(f'bash "{repo / "families" / "listening_meg" / "setup.sh"}" lock {exp}', tmp_path,
             PATH=f"{fake}:{os.environ.get('PATH', '/usr/bin:/bin')}", UV_LOG=str(log),
             PYPI_INDEX="https://pypi.example/simple", **{links: "https://wheels.example/torch"},
             TORCHVISION_CU124_LINKS="https://wheels.example/vision")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    name = f"listening_meg_{env}"
    # sb2t pins torchvision too, whose +cu124 wheels are on a page of their own
    vision = "--find-links https://wheels.example/vision " if env == "sb2t" else ""
    calls = log.read_text().splitlines()
    assert any(c.startswith("python install") and c.endswith(python) for c in calls), calls
    install = [c for c in calls if c.startswith("pip install")]
    assert len(install) == 1
    assert ("--index-url https://pypi.example/simple --find-links https://wheels.example/torch "
            f"{vision}--index-strategy unsafe-best-match -r ") in install[0]
    assert install[0].endswith(f"families/listening_meg/lock/{name}.in")
    lock = (repo / "families" / "listening_meg" / "lock" / f"{name}.txt").read_text().splitlines()
    assert lock[0].startswith(f"# uv pip freeze of envs/{name} (python 3.8.20), ")   # the stand-in's Python
    assert "setup.sh lock <experiment>" in lock[1]
    assert lock[2:] == ["numpy==1.24.4", "torch==1.9.0+cu111"]
    root = tmp_path / ".synaptext"
    assert not (root / "tmp" / f"lock-{name}").exists(), "the scratch env is removed"
    assert not (root / "envs" / name).exists(), "the family env is not touched"
    others = {"pnpl", "bm", "xl"} - {env}
    for o in others:   # only the experiment's own lock changes
        assert ((repo / "families" / "listening_meg" / "lock" / f"listening_meg_{o}.txt").read_text()
                == (REPO / "families" / "listening_meg" / "lock" / f"listening_meg_{o}.txt").read_text())


def test_listening_meg_wav2vec_is_fetched_at_a_pinned_revision_and_loaded_offline():
    """E4.4/E4.6 load wav2vec 2.0 by name with HF_HUB_OFFLINE=1 and HF_HOME=$SYNAPTEXT_ROOT/cache/hf (run_brainmagick.py),
    so the revision is whatever refs/main says there. setup.sh fetches it into that cache at a pinned commit with
    hf_fetch.py (which writes refs/main and checks every hash) and checks that it loads offline from the same cache;
    it never lets from_pretrained pick the hub's current main."""
    code = MEG.read_text()
    m = re.search(r"^W2V_HF=facebook/wav2vec2-large-xlsr-53@([0-9a-f]{40})$", code, re.M)
    assert m, "wav2vec 2.0 pinned to a full commit"
    assert re.search(r"^W2V_FILES=\(config.json preprocessor_config.json pytorch_model.bin\)$", code, re.M)
    assert re.search(r'^HFC="\$SYNAPTEXT_ROOT/cache/hf"', code, re.M)
    fetch = [ln.strip() for ln in code.splitlines() if '"$HERE/hf_fetch.py" "${W2V_HF%@*}" "${W2V_HF#*@}"' in ln]
    assert fetch == ['HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${W2V_HF%@*}" "${W2V_HF#*@}" '
                     '"${W2V_FILES[@]}" >&2']
    load = [ln.strip() for ln in code.splitlines() if ln.strip().startswith("HF_HOME=") and "HF_HUB_OFFLINE" in ln]
    assert len(load) == 2, "one offline load check each for wav2vec (bm) and t5-large (xl)"
    assert all(ln.startswith('HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ') for ln in load), load
    run = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert '"HF_HOME": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "hf"), "HF_HUB_OFFLINE": "1"' in run


def _hf_cache_check(tmp_path, env, mutate=None):
    """Run setup.sh's models_cached (with hf_cached and the pins it reads) on a cache laid out the way hf_fetch.py
    writes it: refs/main, snapshots/<rev>/<file> -> ../../blobs/<etag>."""
    code = MEG.read_text().splitlines()
    pins = [ln for ln in code if re.match(r"^(W2V|MEGXL|T5)_(HF|FILES)=", ln)]
    fns, keep = [], False
    for ln in code:
        keep = keep or ln.startswith(("hf_cached() {", "models_cached() {"))
        if keep:
            fns.append(ln)
            keep = ln != "}"
    hfc = tmp_path / "hf"
    for ln in pins:
        if not re.match(r"^\w+_HF=", ln):
            continue
        var, spec = ln.split("=", 1)
        spec = spec.split()[0]
        repo, rev = spec.split("@")
        files = re.search(rf"^{var[:-3]}_FILES=\((.*)\)$", "\n".join(code), re.M).group(1).split()
        name = "t5-large" if var == "T5_HF" else repo
        root = hfc / "hub" / ("models--" + name.replace("/", "--"))
        (root / "refs").mkdir(parents=True)
        (root / "refs" / "main").write_text(rev)
        (root / "blobs").mkdir()
        (root / "snapshots" / rev).mkdir(parents=True)
        for i, f in enumerate(files):
            (root / "blobs" / f"etag{i}").write_text(f)
            (root / "snapshots" / rev / f).symlink_to(f"../../blobs/etag{i}")
    if mutate:
        mutate(hfc / "hub")
    script = "\n".join([f'HFC="{hfc}"', *pins, *fns, f"models_cached {env}"])
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True).returncode


@pytest.mark.parametrize("env", ["bm", "xl", "pnpl"])
def test_listening_meg_env_done_needs_its_models_at_the_pinned_revision(tmp_path, env):
    """`env E4.x --check` (and `env`, which stops at env_done) is done only when the models the runs load offline are
    in $SYNAPTEXT_ROOT/cache/hf: refs/main is the pinned revision and every file resolves. Local reads only."""
    assert _hf_cache_check(tmp_path / "ok", env) == 0
    if env == "pnpl":
        return
    w2v = "models--facebook--wav2vec2-large-xlsr-53"
    model = w2v if env == "bm" else "models--t5-large"
    assert _hf_cache_check(tmp_path / "rev", env, lambda h: (h / model / "refs" / "main").write_text("0" * 40)) == 1
    assert _hf_cache_check(tmp_path / "gone", env, lambda h: shutil.rmtree(h / model / "refs")) == 1

    def dangling(h):
        blob = sorted((h / model / "blobs").iterdir())[-1]
        blob.unlink()
    assert _hf_cache_check(tmp_path / "blob", env, dangling) == 1
    if env == "xl":
        assert _hf_cache_check(tmp_path / "megxl", env, lambda h: shutil.rmtree(h / "models--pnpl--MEG-XL")) == 1
    code = MEG.read_text()
    done = code[code.index("env_done() {"):]
    assert 'models_cached "$ENV" || return 1' in done[:done.index("\n}\n")]
    assert '[[ "$1" == pnpl || "$1" == sb2t ]] || echo "$HERE/hf_fetch.py"' in code, \
        "hf_fetch.py is an env input of bm and xl (pnpl and E4.12's sb2t fetch no model with it)"


# Stand-ins for `setup.sh lock` of semantic_fmri: uv makes a venv holding FAKE_VENV_PY; the system Python 3.10 either
# makes one itself, has no ensurepip, or is absent. Every call is logged with the index it was given.
FAKE_VENV_PY = '''#!/bin/sh
echo "python $* index=${PIP_INDEX_URL:-}" >> "$FAKE_LOG"
[ "$1" = - ] && cat > /dev/null
case "$*" in
  *"pip freeze"*) printf 'numpy==1.24.0\\n-e git+https://example.invalid/x#egg=x\\npip==24.2\\ntorch==2.0.0\\n' ;;
  "-c "*) echo 3.10.12 ;;
esac
'''
FAKE_TANG_UV = '''#!/bin/sh
echo "uv $*" >> "$FAKE_LOG"
for a in "$@"; do last="$a"; done
[ "$1" = venv ] && { mkdir -p "$last/bin"; cp "$FAKE_VENV_PY" "$last/bin/python"; }
[ "$1 $2" = "pip sync" ] && [ -n "${FAKE_UV_FAIL:-}" ] && exit 1
exit 0
'''
FAKE_SYSTEM_PY = {"venv": '''#!/bin/sh
echo "system $*" >> "$FAKE_LOG"
for a in "$@"; do last="$a"; done
mkdir -p "$last/bin"; cp "$FAKE_VENV_PY" "$last/bin/python"
''', "no-ensurepip": '''#!/bin/sh
echo "system $*" >> "$FAKE_LOG"
exit 1
'''}


FAKE_GIT = '''#!/bin/sh
echo "git $*" >> "$FAKE_LOG"
case "$*" in
  "clone "*) for a in "$@"; do last="$a"; done; mkdir -p "$last/.git" ;;
  *rev-parse*) echo "$FAKE_SHA" ;;
esac
exit 0
'''


def tang_fakes(tmp_path, system):
    """A copy of the family and the fakes above on PATH; returns (setup.sh of the copy, env for bash(), call log)."""
    repo = tang_copy(tmp_path).parents[2]
    fake = tmp_path / "fakebin"
    fake.mkdir()
    for name, text in (("uv", FAKE_TANG_UV), ("git", FAKE_GIT), ("venv-python", FAKE_VENV_PY),
                       ("python3.10", FAKE_SYSTEM_PY.get(system))):
        if text is not None:
            (fake / name).write_text(text)
            (fake / name).chmod(0o755)
    up = next(line for line in (repo / "families" / "semantic_fmri" / "upstream.lock").read_text().splitlines()
              if line and not line.startswith("#"))
    log = tmp_path / "calls.log"
    env = dict(PATH=f"{fake}:{os.environ.get('PATH', '/usr/bin:/bin')}", FAKE_LOG=str(log),
               FAKE_VENV_PY=str(fake / "venv-python"), FAKE_SHA=up.split("@", 1)[1], SYNAPTEXT_MIN_FREE_GB="0",
               TANG_SYSTEM_PYTHON=str(fake / "python3.10" if system != "absent" else tmp_path / "no-python3.10"),
               PYPI_INDEX="https://pypi.example/simple")
    return repo / "families" / "semantic_fmri" / "setup.sh", env, log


@pytest.mark.parametrize("system", ["venv", "no-ensurepip", "absent"])
def test_semantic_fmri_env_syncs_exactly_its_lock(tmp_path, system):
    """`setup.sh env`: the venv on the Python of the header (system venv; system Python through `uv venv
    --seed`; uv's 3.10.22), then lock/tang2023.txt with `uv pip sync` from PYPI_INDEX, never a pip install of the .in
    pins; the done marker follows the lock file, not the .in, and `--check` builds and fetches nothing."""
    setup, env, log = tang_fakes(tmp_path, system)
    r = bash(f'bash "{setup}" env E5.4', tmp_path, **env)
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    envdir = tmp_path / ".synaptext" / "envs" / "tang2023"
    py = envdir / "bin" / "python"
    lock = setup.parent / "lock" / "tang2023.txt"
    calls = log.read_text().splitlines()
    uv_venv = [c for c in calls if c.startswith("uv venv")]
    if system == "venv":
        assert f"system -I -S -m venv {envdir}" in calls and uv_venv == []
    elif system == "no-ensurepip":
        assert f"system -I -S -m venv {envdir}" in calls
        assert uv_venv == [f"uv venv -q --seed --python {env['TANG_SYSTEM_PYTHON']} {envdir}"]
    else:
        assert any(c.startswith("uv python install") and c.endswith("3.10.22") for c in calls)
        assert uv_venv == [f"uv venv -q --seed --python 3.10.22 {envdir}"]
    assert [c for c in calls if c.startswith("uv pip")] == [
        f"uv pip sync -q --python {py} --index-url https://pypi.example/simple {lock}"]
    assert not [c for c in calls if "pip install" in c], "the lock is the env: nothing resolved here"
    assert any(c.startswith("python -m pip check") for c in calls)
    assert "lock/tang2023.txt (86 packages)" in r.stderr
    check = f'bash "{setup}" env E5.4 --check'
    assert bash(check, tmp_path, **env).returncode == 0
    new = log.read_text().splitlines()[len(calls):]
    assert all(c.startswith("git ") and " rev-parse " in c for c in new), ("--check only reads the clone's HEAD", new)
    pins = setup.parent / "lock" / "tang2023.in"
    pins.write_text(pins.read_text() + "# changed\n")
    assert bash(check, tmp_path, **env).returncode == 0, "the .in is the input of `lock`, not of `env`"
    lock.write_text(lock.read_text() + "# changed\n")
    assert bash(check, tmp_path, **env).returncode == 1, "a changed lock: the env must be synced again"


def test_semantic_fmri_env_marked_before_225_is_synced_in_place(tmp_path):
    """An env set up before `env` installed the lock carries a marker over setup.sh, upstream.lock and lock/tang2023.in. It is not done
    now (`--check` exits 1), and `env` syncs it to the lock in place: no new venv, one `uv pip sync`."""
    setup, env, log = tang_fakes(tmp_path, "no-ensurepip")
    root = tmp_path / ".synaptext"
    envdir = root / "envs" / "tang2023"
    (envdir / "bin").mkdir(parents=True)
    shutil.copy(env["FAKE_VENV_PY"], envdir / "bin" / "python")
    (root / "upstream" / "semantic-decoding" / ".git").mkdir(parents=True)
    here = setup.parent
    old = bash(f'source "{here.parent / "lib" / "workspace.sh"}" && _bench_inputs_sum "{setup}" '
               f'"{here / "upstream.lock"}" "{here / "lock" / "tang2023.in"}"', tmp_path, **env)
    assert old.returncode == 0 and len(old.stdout.strip()) == 64, old.stderr
    marker = root / "state" / "setup" / "semantic_fmri" / "env.ok"
    marker.parent.mkdir(parents=True)
    marker.write_text(old.stdout)
    check = f'bash "{setup}" env E5.4 --check'
    assert bash(check, tmp_path, **env).returncode == 1, "a marker over the .in is not one over the lock"
    r = bash(f'bash "{setup}" env E5.4', tmp_path, **env)
    assert r.returncode == 0, r.stderr
    calls = log.read_text().splitlines()
    assert not [c for c in calls if "venv" in c], ("the existing venv is kept", calls)
    assert [c for c in calls if c.startswith("uv pip")] == [
        f"uv pip sync -q --python {envdir / 'bin' / 'python'} --index-url https://pypi.example/simple "
        f"{here / 'lock' / 'tang2023.txt'}"]
    assert bash(check, tmp_path, **env).returncode == 0


def test_semantic_fmri_env_whose_sync_fails_is_not_marked_done(tmp_path):
    setup, env, log = tang_fakes(tmp_path, "no-ensurepip")
    r = bash(f'bash "{setup}" env E5.4', tmp_path, FAKE_UV_FAIL="1", **env)
    assert r.returncode != 0 and r.stdout == "", (r.returncode, r.stderr)
    assert any(c.startswith("uv pip sync") for c in log.read_text().splitlines())
    assert not (tmp_path / ".synaptext" / "state" / "setup" / "semantic_fmri" / "env.ok").exists()
    assert bash(f'bash "{setup}" env E5.4 --check', tmp_path, **env).returncode == 1


@pytest.mark.parametrize("system", ["venv", "no-ensurepip", "absent"])
def test_semantic_fmri_lock_builds_a_scratch_env_like_env_and_rewrites_only_the_lock(tmp_path, system):
    """`setup.sh lock`, on a copy of the family: it makes a scratch venv with the Python the
    env would get (system venv; system Python through `uv venv --seed`; uv's 3.10.22), installs pip 24.2 and
    lock/tang2023.in from PYPI_INDEX, writes `pip freeze --all` minus editable lines under a two-line header, removes the
    scratch env and leaves the family env alone."""
    repo = tmp_path / "repo"
    for d in ("lib", "sites", "semantic_fmri"):
        shutil.copytree(REPO / "families" / d, repo / "families" / d)
    fake = tmp_path / "fakebin"
    fake.mkdir()
    for name, text in (("uv", FAKE_TANG_UV), ("venv-python", FAKE_VENV_PY), ("python3.10", FAKE_SYSTEM_PY.get(system))):
        if text is not None:
            (fake / name).write_text(text)
            (fake / name).chmod(0o755)
    system_py = fake / "python3.10" if system != "absent" else tmp_path / "no-python3.10"
    log = tmp_path / "calls.log"
    setup = repo / "families" / "semantic_fmri" / "setup.sh"
    r = bash(f'bash "{setup}" lock E5.4', tmp_path, PATH=f"{fake}:{os.environ.get('PATH', '/usr/bin:/bin')}",
             FAKE_LOG=str(log), FAKE_VENV_PY=str(fake / "venv-python"), TANG_SYSTEM_PYTHON=str(system_py),
             PYPI_INDEX="https://pypi.example/simple")
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    root = tmp_path / ".synaptext"
    scratch = root / "tmp" / "lock-tang2023"
    calls = log.read_text().splitlines()
    uv_venv = [c for c in calls if c.startswith("uv venv")]
    if system == "venv":
        assert f"system -I -S -m venv {scratch}" in calls and uv_venv == []
    elif system == "no-ensurepip":
        assert uv_venv == [f"uv venv -q --seed --python {system_py} {scratch}"]
    else:
        assert any(c.startswith("uv python install") and c.endswith("3.10.22") for c in calls)
        assert uv_venv == [f"uv venv -q --seed --python 3.10.22 {scratch}"]
    pip = [c for c in calls if c.startswith("python -m pip install")]
    assert pip == ["python -m pip install -q --upgrade pip==24.2 index=https://pypi.example/simple",
                   f"python -m pip install -q -r {repo}/families/semantic_fmri/lock/tang2023.in "
                   "index=https://pypi.example/simple"]
    lock = (repo / "families" / "semantic_fmri" / "lock" / "tang2023.txt").read_text().splitlines()
    assert lock[0].startswith("# pip freeze --all of a fresh envs/tang2023 (python 3.10.12), ")
    assert "lock/tang2023.in" in lock[1] and "setup.sh lock <experiment>" in lock[1]
    assert "setup.sh env installs exactly this (uv pip sync)" in lock[1]
    assert lock[2:] == ["numpy==1.24.0", "pip==24.2", "torch==2.0.0"]
    assert not scratch.exists(), "the scratch env is removed"
    assert not (root / "envs" / "tang2023").exists(), "the family env is not touched"
    assert (REPO / "families" / "semantic_fmri" / "lock" / "tang2023.txt").read_text().splitlines()[:1] != lock[:1]


# ---- inner_speech_eeg ------------------------------------------------------------------------------------------------
INNER_CORE = ("E1.1", "E1.2", "E1.3", "E1.4", "E1.5", "E1.7", "E1.8")
E16_RECORD = REPO / "results" / "inner_speech_eeg" / "eegnet_h4" / "20261204T023726Z-h4.json"


def _inner_fake_uv(tmp_path, fail=None):
    """FAKE_UV, which also logs the uv variables of each call to UV_LOG.env, empties the target of `venv --clear` as
    uv does, and exits 2 (uv's own error code) for the subcommand `fail`, such as "pip sync"."""
    fake = tmp_path / "fakebin"
    fake.mkdir()
    extra = ('echo "$UV_PYTHON_INSTALL_DIR|$UV_PYTHON_DOWNLOADS|$UV_HTTP_TIMEOUT" >> "$UV_LOG.env"\n'
             'case " $* " in *" --clear "*) for a in "$@"; do d="$a"; done; rm -rf "$d" ;; esac\n')
    if fail:
        extra += f'case "$1 $2" in "{fail}"*) exit 2 ;; esac\n'
    code = FAKE_UV.replace('echo "$*" >> "$UV_LOG"\n', 'echo "$*" >> "$UV_LOG"\n' + extra)
    assert code != FAKE_UV
    (fake / "uv").write_text(code)
    (fake / "uv").chmod(0o755)
    return fake


def _inner_env(tmp_path, fake, **more):
    return dict(PATH=f"{fake}:{os.environ.get('PATH', '/usr/bin:/bin')}", UV_LOG=str(tmp_path / "uv.log"),
                SYNAPTEXT_MIN_FREE_GB="0", PYPI_INDEX="https://pypi.example/simple",
                TORCH_CU126_LINKS="https://wheels.example/cu126", **more)


def _inner_copy(tmp_path):
    """A copy of the family (and the library it sources), for tests that change its files."""
    repo = tmp_path / "repo"
    for d in ("lib", "sites", "inner_speech_eeg"):
        shutil.copytree(REPO / "families" / d, repo / "families" / d)
    return repo / "families" / "inner_speech_eeg" / "setup.sh"


@pytest.mark.parametrize("args", [[], ["env"], ["env", "E1.9"], ["env", "E4.1"], ["data", "zuco1"], ["data", "E1.1"],
                                  ["prepare", "ds003626"], ["env", "E1.6", "--force"], ["lock", "E1.1"],
                                  ["lock", "ds003626"], ["lock", "E1.6", "--check"], ["need", "E1.6", "--check"],
                                  ["need", "ds003626"], ["build", "E1.6"]])
def test_inner_speech_usage_errors_exit_2(tmp_path, args):
    reason = tmp_path / "reason"
    r = bash(f'bash "{INNER}" ' + " ".join(args), tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 2 and r.stdout == "", (r.returncode, r.stderr)
    assert "usage" in r.stderr and reason.read_text().startswith("usage: ")


def test_inner_speech_covers_every_e1_experiment_and_only_e16_has_an_env(tmp_path):
    """Every E1.x of pipeline/experiments.toml is covered. In an empty workspace only E1.6's env is not done (the others
    run on the core env, which `synaptext reproduce` builds first); no E1.x has anything to prepare."""
    ids = sorted(i for i, e in EXPERIMENTS.items() if e["family"] == "inner_speech_eeg")
    assert ids == sorted((*INNER_CORE, "E1.6"))
    want = {**{i: "core" for i in INNER_CORE}, "E1.6": "inner_speech_eeg_cu128"}
    assert {i: EXPERIMENTS[i]["env"] for i in ids} == want
    for i in ids:
        env = bash(f'bash "{INNER}" env {i} --check', tmp_path)
        assert env.returncode == (1 if i == "E1.6" else 0) and env.stdout == "", (i, env.returncode, env.stderr)
        prep = bash(f'bash "{INNER}" prepare {i} --check', tmp_path)
        assert prep.returncode == 0 and prep.stdout == "", (i, prep.returncode, prep.stderr)
    assert bash(f'bash "{INNER}" data ds003626 --check', tmp_path).returncode == 1


def test_inner_speech_download_needs_consent(tmp_path):
    reason = tmp_path / "reason"
    r = bash(f'bash "{INNER}" data ds003626', tmp_path, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr and r.stdout == "", r.stderr
    assert reason.read_text().startswith("ds003626 needs a download")
    assert "6.8 GB, CC0" in reason.read_text()


@pytest.mark.parametrize("exp", INNER_CORE)
def test_inner_speech_core_experiments_need_only_the_dataset(tmp_path, exp):
    """`need` for an experiment on the core env: no family env, no torch (cuda_min null), the dataset, and no tool:
    `data` downloads with `synaptext fetch`, so a machine without curl or uv can still set it up."""
    r = bash(f'bash "{INNER}" need {exp}', tmp_path, PATH=tool_path(tmp_path, []))
    assert r.returncode == 0, r.stderr
    n = json.loads(r.stdout)
    assert n == {"family": "inner_speech_eeg", "experiment": exp, "envs": [], "datasets": ["ds003626"],
                 "tools": [], "missing_tools": [], "disk_gb": 7, "cuda_min": None, "ok": True}
    assert n["datasets"] == EXPERIMENTS[exp]["datasets"]
    assert not (tmp_path / ".synaptext").exists(), "need writes nothing"


def test_inner_speech_e16_lock_pins_the_seven_versions_of_its_record():
    """lock/inner_speech_eeg_cu128.in pins exactly the versions E1.6's record names, and the resolved .txt holds them,
    with the record's Python and the note that it does not hold the full freeze of the env the record ran in."""
    env = json.loads(E16_RECORD.read_text())["environment"]
    want = {k: v for k, v in env.items() if k not in ("python", "platform", "machine")}
    lock_dir = INNER.parent / "lock"
    pins = dict(ln.split("==") for ln in (lock_dir / "inner_speech_eeg_cu128.in").read_text().splitlines()
                if ln and not ln.startswith("#"))
    assert pins == want and len(want) + 1 == 7, (pins, want)
    assert want["torch"] == "2.7.1+cu126", "the build the record names, whatever the env's name says"
    lock = (lock_dir / "inner_speech_eeg_cu128.txt").read_text().splitlines()
    assert lock[0].startswith(f"# uv pip freeze of envs/inner_speech_eeg_cu128 (python {env['python']}), ")
    assert "setup.sh lock <experiment>" in lock[1]
    assert lock[2] == ("# The lock holds the seven direct versions the E1.6 record names "
                       "(lock/inner_speech_eeg_cu128.in), not the transitive freeze of the env it ran in, "
                       "which was never committed.")
    frozen = dict(ln.split("==", 1) for ln in lock[3:] if ln and not ln.startswith("#"))
    assert {k: frozen.get(k) for k in pins} == pins


def test_inner_speech_lock_resolves_the_in_file_afresh_and_keeps_the_note(tmp_path):
    """`setup.sh lock E1.6`, on a copy of the family with a stand-in for uv: Python 3.10.12, the +cu126 wheel page,
    one install of the .in into a scratch env, the freeze under the two-line header plus the note on what the lock
    holds; the scratch env is removed and the family env untouched."""
    script = _inner_copy(tmp_path)
    repo = script.parents[2]
    log = tmp_path / "uv.log"
    r = bash(f'bash "{script}" lock E1.6', tmp_path, **_inner_env(tmp_path, _inner_fake_uv(tmp_path)))
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    calls = log.read_text().splitlines()
    toolchains = tmp_path / ".synaptext" / "toolchains" / "python"
    assert set((tmp_path / "uv.log.env").read_text().splitlines()) == {f"{toolchains}|manual|600"}, \
        "uv's CPython goes into the workspace, never under $HOME"
    assert any(c.startswith("python install") and c.endswith("3.10.12") for c in calls), calls
    install = [c for c in calls if c.startswith("pip install")]
    assert len(install) == 1
    assert ("--index-url https://pypi.example/simple --find-links https://wheels.example/cu126 "
            "--index-strategy unsafe-best-match -r ") in install[0]
    assert install[0].endswith("families/inner_speech_eeg/lock/inner_speech_eeg_cu128.in")
    lock = (repo / "families" / "inner_speech_eeg" / "lock" / "inner_speech_eeg_cu128.txt").read_text().splitlines()
    assert lock[0].startswith("# uv pip freeze of envs/inner_speech_eeg_cu128 (python 3.8.20), ")   # the stand-in's
    assert "setup.sh lock <experiment>" in lock[1]
    assert lock[2].startswith("# The lock holds the seven direct versions the E1.6 record names")
    assert lock[3:] == ["numpy==1.24.4", "torch==1.9.0+cu111"]
    root = tmp_path / ".synaptext"
    assert not (root / "tmp" / "lock-inner_speech_eeg_cu128").exists(), "the scratch env is removed"
    assert not (root / "envs" / "inner_speech_eeg_cu128").exists(), "the family env is not touched"


def test_inner_speech_e16_env_syncs_exactly_its_lock(tmp_path):
    """`setup.sh env E1.6` with a stand-in for uv: uv's Python 3.10.12, a venv, then the lock file with `uv pip sync`
    from PYPI_INDEX and the +cu126 wheel page, never an install of the .in; the marker follows the lock and setup.sh,
    and `--check` builds nothing."""
    log = tmp_path / "uv.log"
    env = _inner_env(tmp_path, _inner_fake_uv(tmp_path))
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **env)
    assert r.returncode == 0, r.stderr
    assert r.stdout == ""
    envdir = tmp_path / ".synaptext" / "envs" / "inner_speech_eeg_cu128"
    lock = INNER.parent / "lock" / "inner_speech_eeg_cu128.txt"
    calls = log.read_text().splitlines()
    assert any(c.startswith("python install") and c.endswith("3.10.12") for c in calls), calls
    assert f"venv -q --clear --python 3.10.12 {envdir}" in calls
    toolchains = tmp_path / ".synaptext" / "toolchains" / "python"
    assert set((tmp_path / "uv.log.env").read_text().splitlines()) == {f"{toolchains}|manual|600"}, \
        "uv's CPython goes into the workspace, so the env's python does not link into $HOME"
    assert [c for c in calls if c.startswith("pip ")] == [
        f"pip sync -q --python {envdir / 'bin' / 'python'} --index-url https://pypi.example/simple "
        f"--find-links https://wheels.example/cu126 --index-strategy unsafe-best-match {lock}"]
    packages = sum(1 for ln in lock.read_text().splitlines() if not ln.startswith("#"))
    assert f"lock/inner_speech_eeg_cu128.txt ({packages} packages)" in r.stderr
    n = len(calls)
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **env).returncode == 0
    again = bash(f'bash "{INNER}" env E1.6', tmp_path, **env)
    assert again.returncode == 0 and "env for E1.6: done" in again.stderr
    assert len(log.read_text().splitlines()) == n, "--check and a rerun call no uv"
    marker = tmp_path / ".synaptext" / "state" / "setup" / "inner_speech_eeg" / "env-cu128.ok"
    marker.write_text("0" * 64 + "\n")
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **env).returncode == 1, "a marker over other inputs"


def test_inner_speech_e16_env_never_syncs_over_an_env_it_did_not_build(tmp_path):
    """envs/inner_speech_eeg_cu128 was first a hand-built env, the one E1.6 ran in, whose full freeze was never
    committed.
    An env with neither this script's marker nor its ownership note is left whole: `env E1.6` stops with exit 3 before
    any uv call, writes nothing, and says to move it aside (saving its freeze is optional, never instead), and
    `--check` says not done. An env with a marker, even a stale one, is the script's own: it is synced in place."""
    log = tmp_path / "uv.log"
    reason = tmp_path / "reason"
    env = _inner_env(tmp_path, _inner_fake_uv(tmp_path), SYNAPTEXT_REASON_FILE=str(reason))
    root = tmp_path / ".synaptext"
    envdir = root / "envs" / "inner_speech_eeg_cu128"
    (envdir / "bin").mkdir(parents=True)
    (envdir / "bin" / "python").write_text("#!/bin/sh\necho hand-built\n")
    (envdir / "bin" / "python").chmod(0o755)
    (envdir / "freeze.txt").write_text("torch==2.7.1+cu126\n")
    files = lambda: {p.relative_to(envdir): p.read_bytes() for p in envdir.rglob("*") if p.is_file()}   # noqa: E731
    before = files()
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **env).returncode == 1
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **env)
    assert r.returncode == 3 and r.stdout == "", (r.returncode, r.stderr)
    line = reason.read_text()
    assert line.startswith(f"{envdir} exists, but this script did not build it (no marker "), line
    assert "Move it aside and run again" in line and "(or save" not in line and line.strip() in r.stderr
    assert not log.exists(), "no uv call"
    assert files() == before, "the env is left whole"
    marker = root / "state" / "setup" / "inner_speech_eeg" / "env-cu128.ok"
    assert not marker.exists() and not marker.with_suffix(".owned").exists()
    marker.parent.mkdir(parents=True)
    marker.write_text("0" * 64 + "\n")   # a stale marker: the script built this env, from an older lock
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **env)
    assert r.returncode == 0, r.stderr
    calls = log.read_text().splitlines()
    assert not any(c.startswith("venv") for c in calls), "its python works: no new venv"
    assert sum(c.startswith("pip sync") for c in calls) == 1
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **env).returncode == 0


def test_inner_speech_e16_env_carries_on_after_its_own_first_build_failed(tmp_path):
    """A first `env E1.6` that fails after `uv venv` (here pip sync, as a stalled download or a mirror 5xx would)
    leaves the env it created with no done marker, but with the ownership note it wrote before `uv venv`. The next
    `env E1.6` carries on with that env instead of refusing it as someone else's: exit 0, one sync, the marker."""
    log = tmp_path / "uv.log"
    root = tmp_path / ".synaptext"
    envdir = root / "envs" / "inner_speech_eeg_cu128"
    setup = root / "state" / "setup" / "inner_speech_eeg"
    (tmp_path / "bad").mkdir()
    (tmp_path / "good").mkdir()
    bad = _inner_env(tmp_path, _inner_fake_uv(tmp_path / "bad", "pip sync"))
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **bad)
    assert r.returncode == 1 and "uv pip sync of lock/inner_speech_eeg_cu128.txt failed" in r.stderr, r.stderr
    assert (envdir / "bin" / "python").is_file(), "uv venv made the env before the sync failed"
    assert not (setup / "env-cu128.ok").exists()
    assert (setup / "env-cu128.owned").read_text().startswith(f"{envdir}: created by setup.sh env E1.6 at ")
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **bad).returncode == 1
    n = len(log.read_text().splitlines())
    good = _inner_env(tmp_path, _inner_fake_uv(tmp_path / "good"))
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **good)
    assert r.returncode == 0, (r.returncode, r.stderr)
    new = log.read_text().splitlines()[n:]
    assert not any(c.startswith("venv") for c in new), "its python works: the same env, no new venv"
    assert sum(c.startswith("pip sync") for c in new) == 1
    assert (setup / "env-cu128.ok").is_file()
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **good).returncode == 0


def test_inner_speech_e16_ownership_note_does_not_cover_an_env_moved_back_by_hand(tmp_path):
    """The ownership note names a path, not an env. After a failed first build, a hand-built env (a venv whose
    pyvenv.cfg `home` is outside the workspace's uv toolchains) moved back to that path is refused with exit 3 before
    any uv call, as without the note, and left whole. A venv on the workspace's own uv Python keeps the
    note's meaning, and the next run carries on with it."""
    log = tmp_path / "uv.log"
    root = tmp_path / ".synaptext"
    envdir = root / "envs" / "inner_speech_eeg_cu128"
    (tmp_path / "bad").mkdir()
    (tmp_path / "good").mkdir()
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **_inner_env(tmp_path, _inner_fake_uv(tmp_path / "bad", "pip sync")))
    assert r.returncode == 1 and (root / "state" / "setup" / "inner_speech_eeg" / "env-cu128.owned").is_file()
    shutil.rmtree(envdir)
    (envdir / "bin").mkdir(parents=True)
    (envdir / "bin" / "python").write_text("#!/bin/sh\necho hand-built\n")
    (envdir / "bin" / "python").chmod(0o755)
    (envdir / "pyvenv.cfg").write_text("home = /root/.local/share/uv/python/cpython-3.10.12-linux-x86_64-gnu/bin\n"
                                       "version_info = 3.10.12\n")
    files = lambda: {q.relative_to(envdir): q.read_bytes() for q in envdir.rglob("*") if q.is_file()}   # noqa: E731
    before = files()
    good = _inner_env(tmp_path, _inner_fake_uv(tmp_path / "good"))
    n = len(log.read_text().splitlines())
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **good)
    assert r.returncode == 3 and "did not build it" in r.stderr, (r.returncode, r.stderr)
    assert len(log.read_text().splitlines()) == n, "no uv call"
    assert files() == before, "the env is left whole"
    (envdir / "pyvenv.cfg").write_text(f"home = {root}/toolchains/python/cpython-3.10.12-linux-x86_64-gnu/bin\n")
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **good)
    assert r.returncode == 0, (r.returncode, r.stderr)
    assert sum(c.startswith("pip sync") for c in log.read_text().splitlines()[n:]) == 1


def test_inner_speech_e16_env_makes_its_own_env_afresh_when_its_python_link_breaks(tmp_path):
    """The env's python links to uv's CPython. If that link breaks (the toolchain is gone, or the env was made under
    another home before the toolchain moved into the workspace), `--check` says not done, and `env E1.6` makes the
    venv afresh with `uv venv --clear`: uv 0.8 and later refuse an existing directory without it."""
    log = tmp_path / "uv.log"
    env = _inner_env(tmp_path, _inner_fake_uv(tmp_path))
    assert bash(f'bash "{INNER}" env E1.6', tmp_path, **env).returncode == 0
    envdir = tmp_path / ".synaptext" / "envs" / "inner_speech_eeg_cu128"
    py = envdir / "bin" / "python"
    py.unlink()
    py.symlink_to(tmp_path / "gone" / "python3.10")
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **env).returncode == 1
    n = len(log.read_text().splitlines())
    r = bash(f'bash "{INNER}" env E1.6', tmp_path, **env)
    assert r.returncode == 0, r.stderr
    new = log.read_text().splitlines()[n:]
    assert f"venv -q --clear --python 3.10.12 {envdir}" in new and sum(c.startswith("pip sync") for c in new) == 1
    assert py.is_file() and not py.is_symlink()
    assert bash(f'bash "{INNER}" env E1.6 --check', tmp_path, **env).returncode == 0


@pytest.mark.parametrize("step,fail,why", [
    ("env", "python install", "uv python install 3.10.12 failed"),
    ("env", "venv -q", "uv venv "),
    ("env", "pip sync", "uv pip sync of lock/inner_speech_eeg_cu128.txt failed"),
    ("lock", "python install", "uv python install 3.10.12 failed"),
    ("lock", "pip install", "uv pip install -r lock/inner_speech_eeg_cu128.in failed"),
])
def test_inner_speech_a_failing_uv_call_exits_1_not_with_uvs_own_code(tmp_path, step, fail, why):
    """uv exits 2 on its own errors, and `synaptext` reads 2 from a setup step as a usage error (families/SETUP.md). Every
    uv call of `env` and of `lock` (bench_resolve_lock) turns a failure into 1, the contract's failed, and leaves no
    marker and no rewritten lock."""
    script = _inner_copy(tmp_path)
    txt = script.parent / "lock" / "inner_speech_eeg_cu128.txt"
    before = txt.read_text()
    r = bash(f'bash "{script}" {step} E1.6', tmp_path, **_inner_env(tmp_path, _inner_fake_uv(tmp_path, fail)))
    assert r.returncode == 1, (r.returncode, r.stderr)
    assert why in r.stderr and "failed" in r.stderr, r.stderr
    assert not (tmp_path / ".synaptext" / "state" / "setup" / "inner_speech_eeg" / "env-cu128.ok").exists()
    assert txt.read_text() == before


def test_inner_speech_e16_marker_follows_the_lock_and_setup_sh_not_the_in_file(tmp_path):
    """The env's marker covers lock/inner_speech_eeg_cu128.txt and setup.sh, not the .in: a change to the direct pins
    alone builds nothing until `lock` rewrites the .txt, which `env` then syncs. On a copy of the family."""
    script = _inner_copy(tmp_path)
    env = _inner_env(tmp_path, _inner_fake_uv(tmp_path))
    check = lambda: bash(f'bash "{script}" env E1.6 --check', tmp_path, **env).returncode   # noqa: E731
    assert bash(f'bash "{script}" env E1.6', tmp_path, **env).returncode == 0
    assert check() == 0
    lock = script.parent / "lock"
    pins = lock / "inner_speech_eeg_cu128.in"
    pins.write_text(pins.read_text() + "requests==2.32.3\n")
    assert check() == 0, "the .in is not an input of the env"
    txt = lock / "inner_speech_eeg_cu128.txt"
    frozen = txt.read_text()
    txt.write_text(frozen + "requests==2.32.3\n")
    assert check() == 1, "the .txt is"
    txt.write_text(frozen)
    assert check() == 0
    script.write_text(script.read_text() + "# a change to setup.sh\n")
    assert check() == 1, "and so is setup.sh"


# ---- foundation (Universal Brain Model) ------------------------------------------------------------------------------
@pytest.mark.parametrize("args", ["", "env", "env E9.4", "data E9.1", "data decomeg", "prepare E9.1 --force",
                                  "need E9.1 --check", "lock decomeg_eeg"])
def test_foundation_usage_errors_exit_2(tmp_path, args):
    r = bash(f'bash "{FOUNDATION}" {args}', tmp_path)
    assert r.returncode == 2 and "usage" in r.stderr, (r.returncode, r.stderr)


@pytest.mark.parametrize("args", ["env E9.1", "env E9.2", "env E9.3", "data decomeg_eeg", "data brennan2019",
                                  "data brennan2019_elec", "prepare E9.1", "prepare E9.2", "prepare E9.3"])
def test_foundation_check_on_an_empty_workspace_is_not_done(tmp_path, args):
    r = bash(f'bash "{FOUNDATION}" {args} --check', tmp_path)
    assert r.returncode == 1, (r.returncode, r.stderr)


def test_foundation_large_is_not_released_so_its_setup_exits_3(tmp_path):
    for step in ("env", "prepare"):
        r = bash(f'bash "{FOUNDATION}" {step} E9.2', tmp_path, SYNAPTEXT_YES="1")
        assert r.returncode == 3 and "not released" in r.stderr, (step, r.returncode, r.stderr)


@pytest.mark.parametrize("ds,licence", [("decomeg_eeg", "CC BY-NC 4.0"), ("brennan2019", "CC BY 4.0"),
                                        ("brennan2019_elec", "CC BY 4.0")])
def test_foundation_download_needs_consent(tmp_path, ds, licence):
    r = bash(f'bash "{FOUNDATION}" data {ds}', tmp_path)
    assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr and licence in r.stderr, r.stderr


def test_foundation_lock_pins_the_released_packages_and_the_upstream_lock_names_their_tags():
    lock_in = (REPO / "families" / "foundation" / "lock" / "foundation_ubm.in").read_text()
    for pin in ("universal-brain==0.1.1", "neuralbench==0.5.0", "neuralfetch==0.5.0", "neuralset==0.5.0",
                "neuraltrain[pretrain]==0.5.0", "torch==2.10.0", "torchaudio==2.10.0", "torchvision==0.25.0"):
        assert pin in lock_in.splitlines(), pin
    up = (REPO / "families" / "foundation" / "upstream.lock").read_text()
    assert "facebookresearch/universal-brain@8c70c6383f466d627f1efa59ae22bc38068f78ad" in up
    assert "facebookresearch/neuroai@d275466cd2b5eba2bd4b874e0bcd2b9707d53538" in up
    from families.foundation import run_ubm
    assert set(run_ubm.UPSTREAM.values()) <= {line.split()[0] for line in up.splitlines() if line and line[0] != "#"}


def test_azure_step_scripts_create_the_downloads_folder_before_they_write_there():
    # Job goofy_steelpan_ppgd01h012 stopped at `> "$dl_log"` under $SYNAPTEXT_RUNS/_downloads/: a fresh node has no
    # such folder, and that script never made it. Each step script makes it itself, before its first write there.
    made = 'mkdir -p'
    for path in sorted((REPO / "families").glob("*/azure_*.sh")):
        seen = False
        for n, line in enumerate(path.read_text().splitlines(), 1):
            code = line.split(" # ", 1)[0]
            if made in code and '"$SYNAPTEXT_RUNS/_downloads"' in code:
                seen = True
            writes = re.search(r'(>|\btee)\s+"\$(dl_log|SYNAPTEXT_RUNS/_downloads/)', code)
            assert not writes or seen, f"{path.relative_to(REPO)}:{n} writes to _downloads/ before making it"
