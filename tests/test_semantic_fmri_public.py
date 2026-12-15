"""tests/semantic_fmri_public_azure.sh, the Azure ML step that sets up semantic_fmri from the public snapshot as a
newcomer would (docs/ci.md, "semantic_fmri from the public snapshot"). The run itself needs a node, the data and a card;
here: it parses, and what it relies on in the tree is still there and still says what it looks for."""
import shutil
import subprocess

import pytest

from synaptext.paths import REPO

SCRIPT = REPO / "tests" / "semantic_fmri_public_azure.sh"
SETUP = REPO / "families" / "semantic_fmri" / "setup.sh"


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_script_parses():
    r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_the_stop_it_looks_for_is_the_one_setup_gives():
    stop = "E5.2-E5.6 cannot be set up from this tree"
    assert stop in SCRIPT.read_text(encoding="utf-8")
    text = SETUP.read_text(encoding="utf-8")
    assert stop in text and "bench_die 3" in text and "docs/third-party.md" in text


def test_the_readme_lines_it_runs_are_there():
    readme = (REPO / "README.md").read_text(encoding="utf-8").splitlines()
    assert any(ln.startswith("git clone https://github.com/OpenUploading/Synaptext") for ln in readme)
    assert any(ln.startswith("cargo install ") for ln in readme)


def test_what_it_runs_is_in_the_tree():
    text = SCRIPT.read_text(encoding="utf-8")
    for rel in ("pipeline/pipelines/e53_ridge_test.toml", "families/semantic_fmri/setup.sh",
                "families/semantic_fmri/download.sh", "families/semantic_fmri/ridge_equiv.py",
                "families/semantic_fmri/run_gpu.sh", "families/semantic_fmri/ridge_torch.py",
                "tests/public_snapshot_azure.sh"):
        assert (REPO / rel).is_file(), rel
    for step in ("env E5.3", "data tang2023", "prepare E5.3"):
        assert step in text, step
    assert "RIDGE_EQUIV" in (REPO / "families" / "semantic_fmri" / "ridge_equiv.py").read_text(encoding="utf-8")
