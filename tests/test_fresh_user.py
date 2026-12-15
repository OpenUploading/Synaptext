"""tests/fresh_user.sh follows the published docs as written; these static checks hold it to them.

The run itself needs the public snapshot, Rust, maturin and uv, and is an Azure ML step (tests/fresh_user_azure.sh,
an AZ_BATCH_EXTRA of the test batch). Here: the blocks it runs are where it looks for them and have the shape it
relies on, it is exported with the snapshot, and both scripts parse.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
URL = "https://github.com/OpenUploading/Synaptext"


def marked(path, marker):
    text = (REPO / path).read_text(encoding="utf-8")
    m = re.search(rf"^<!-- {marker}:start[^\n]*\n```bash\n(.*?)\n```\n<!-- {marker}:end -->$", text, re.S | re.M)
    assert m, f"{path} has no {marker} block"
    return m.group(1).splitlines()


def test_the_quick_start_clones_then_installs_from_source_then_has_more_steps():
    lines = marked("README.md", "quick-start")
    assert lines[0].startswith(f"git clone {URL} && cd Synaptext"), lines[0]
    rest = [x for x in lines if not x.startswith((f"git clone {URL}", "cargo install "))]
    assert len(rest) == len(lines) - 2 and rest, "the script drops exactly the clone and the cargo install lines"
    assert all(x.startswith("synaptext ") for x in rest), rest


def test_the_readme_has_one_wheel_block_that_installs_from_dist():
    blocks = re.findall(r"^```bash\n(.*?)\n```$", (REPO / "README.md").read_text(encoding="utf-8"), re.S | re.M)
    wheel = [b for b in blocks if "pip install dist/synaptext-" in b]
    assert len(wheel) == 1, wheel
    assert "synaptext setup core" in wheel[0]


def test_the_own_data_block_leaves_a_submission_where_the_script_finds_it():
    cmds = " ".join(marked("docs/bring-your-data.md", "bring-your-data"))
    m = re.search(r"synaptext submit .*--out ~/own-data/submission/([^/\s]+)/([^/\s]+)", cmds)
    assert m, "the block's `synaptext submit --out` is not ~/own-data/submission/<family>/<slug>"
    # The script copies the directory under its own name, as docs/submit.md says, so that name must be the slug
    # submit writes into submission.toml; without --slug, submit takes the method and the run id instead.
    slug = re.search(r"synaptext submit .*--slug ([^\s]+)", cmds)
    assert slug and slug.group(1) == m.group(2), "the block's `--slug` is not its `--out` directory's name"


def test_the_submission_steps_are_the_ones_the_script_runs():
    text = (REPO / "docs" / "submit.md").read_text(encoding="utf-8")
    steps = text.split("\n## The pull request\n", 1)[1].split("\n## ", 1)[0]
    for want in ["--out results/submissions/<family>/<slug>", "Or copy the directory there", "`synaptext check`",
                 "`synaptext dashboard`"]:
        assert want in steps, want
    script = (REPO / "tests" / "fresh_user.sh").read_text(encoding="utf-8")
    for want in ["synaptext check\n", "synaptext dashboard\n", "synaptext dashboard --check"]:
        assert want in script, want


def test_the_script_is_exported_with_the_snapshot():
    keep = ("tests/fresh_user.sh", "README.md", "docs/research.md", "docs/bring-your-data.md", "docs/submit.md",
            "scripts/wheel/build.sh", "examples/bring_your_data/to_audit.py")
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
@pytest.mark.parametrize("name", ["fresh_user.sh", "fresh_user_azure.sh"])
def test_the_scripts_parse(name):
    r = subprocess.run(["bash", "-n", str(REPO / "tests" / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
