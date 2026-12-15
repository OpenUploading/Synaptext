"""The results site's scripts (docs/site/) parse as ES modules. `node --check` runs with `$NODE` (set by
scripts/azure/pytest.sh, which installs a pinned release; the test then fails if that binary is missing) or the node
on PATH, and skips when there is neither; the build itself, the data join and the links are tested in Rust
(crates/bench-cli/src/report/site.rs)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = sorted((REPO / "docs" / "site").rglob("*.js"))
NODE = os.environ.get("NODE") or shutil.which("node")


def test_the_site_has_its_modules():
    names = {p.relative_to(REPO / "docs" / "site").as_posix() for p in SCRIPTS}
    assert {"assets/main.js", "assets/charts.js", "vendor/d3/d3.js", "vendor/d3/d3.min.js"} <= names


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.relative_to(REPO).as_posix())
def test_node_check(path, tmp_path):
    # As .mjs, so node parses the file as an ES module whatever its version's default for .js.
    copy = tmp_path / (path.stem + ".mjs")
    copy.write_bytes(path.read_bytes())
    assert Path(NODE).is_file() or shutil.which(NODE), f"NODE={NODE} does not exist"
    r = subprocess.run([NODE, "--check", str(copy)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
