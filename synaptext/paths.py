"""Workspace paths (docs/protocol.md §2), resolved by the same rules as the `synaptext` CLI (crates/bench-cli/src/paths.rs).

A site's env file exports SYNAPTEXT_ROOT, SYNAPTEXT_DATA and SYNAPTEXT_RUNS (`source` it first), and those values are
used as they are. When SYNAPTEXT_ROOT is unset, the workspace defaults to ~/.synaptext, with <workspace>/datasets and
<workspace>/runs; SYNAPTEXT_DATA or SYNAPTEXT_RUNS alone still override their part.
"""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = ".synaptext"

_announced = False


def _var(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v) if v else None


def default_workspace(home: Path) -> Path:
    """~/.synaptext (paths.rs default_workspace)."""
    return home / DEFAULT_WORKSPACE


def _announce(root: Path) -> None:
    """Say once per process, on stderr, which workspace is in use when it is the default."""
    global _announced
    if not _announced:
        _announced = True
        print(f"workspace: {root} (default; SYNAPTEXT_ROOT is not set), datasets {data_root()}, runs {runs_root()}",
              file=sys.stderr)


def workspace_root() -> Path:
    """SYNAPTEXT_ROOT, else ~/.synaptext."""
    root = _var("SYNAPTEXT_ROOT")
    if root:
        return root
    home = _var("HOME")
    if home:
        root = default_workspace(home)
        _announce(root)
        return root
    raise RuntimeError("SYNAPTEXT_ROOT is not set and there is no home directory for the default workspace; set SYNAPTEXT_ROOT")


def data_root() -> Path:
    return _var("SYNAPTEXT_DATA") or workspace_root() / "datasets"


def runs_root() -> Path:
    return _var("SYNAPTEXT_RUNS") or workspace_root() / "runs"


def results_root() -> Path:
    return REPO / "results"
