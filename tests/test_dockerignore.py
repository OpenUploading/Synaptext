"""The Docker build context (`COPY . ...` in packaging/docker/Dockerfile.*) leaves out the local and large directories
a checkout may hold: docs/docker.md's work/ volume, the workspace and data directories .gitignore names, and build
output. It keeps .git (the image's records name their commit) and everything git tracks."""
import fnmatch
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def patterns():
    lines = (REPO / ".dockerignore").read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip() and not x.startswith("#")]


def ignored(path):
    """Docker's rule, simplified: a pattern matches the path or one of its parent directories; `**/` any depth."""
    parts = path.split("/")
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for p in patterns():
        for pre in prefixes:
            if fnmatch.fnmatchcase(pre, p) or (p.startswith("**/") and fnmatch.fnmatchcase(pre.split("/")[-1], p[3:])):
                return True
    return False


@pytest.mark.parametrize("path", ["work/.synaptext/datasets/x.fif", "data/a", "datasets/b", "runs/c", "upstream/d",
                                  "crates/bench-cli/target/release/synaptext", "dist/synaptext-0.1.0.whl",
                                  "packaging/synaptext/stage/x", "families/x/weights.pt", "a/b/c.npy"])
def test_local_and_large_paths_stay_out_of_the_build_context(path):
    assert ignored(path), path


def test_git_and_every_tracked_file_stay_in():
    assert not ignored(".git/HEAD")
    r = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    kept_out = [f for f in r.stdout.splitlines() if ignored(f)]
    assert not kept_out, kept_out[:10]
