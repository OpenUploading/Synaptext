"""No data, weights or large files in the repository (docs/protocol.md §6; docs/stability.md).

Datasets, model weights, raw neural data and checkpoints never enter git: they are fetched from their public source.
This test fails when a file of the tree has a data or weight extension, or is larger than MAX_BYTES. In a git
checkout it reads the tracked files (`git ls-files`); in an archive of a commit (the Azure test batch runs
`git archive HEAD`, without .git) it walks the tree and skips build and cache directories.
"""
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The largest committed files are per-unit exports of a run (results/<family>/<method>/units/, about 4.7 MiB).
MAX_BYTES = 10 * 1024 * 1024

# Neural recordings, arrays, model weights, audio and archives.
DATA_SUFFIXES = {
    ".h5", ".hdf5", ".fif", ".edf", ".bdf", ".set", ".fdt", ".vhdr", ".vmrk", ".eeg", ".con", ".sqd", ".ds",
    ".mat", ".npy", ".npz", ".nii", ".gii", ".mgz", ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx",
    ".pkl", ".pickle", ".joblib", ".parquet", ".feather", ".arrow", ".zarr", ".wav", ".flac", ".mp3", ".ogg",
    ".tar", ".zip", ".gz", ".bz2", ".xz", ".7z",
}

# Directories a build, an env or a cache writes into a working tree; never part of a commit.
SKIP_DIRS = {".git", "target", "node_modules", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache",
             ".ruff_cache", ".tox", "build", "dist", ".eggs"}


def tree_files():
    """The repository's files, relative to REPO."""
    if (REPO / ".git").exists():
        p = subprocess.run(["git", "-C", str(REPO), "ls-files", "-z"], capture_output=True, timeout=120)
        if p.returncode == 0:
            return [f for f in p.stdout.decode().split("\0") if f]
    out = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
        out.extend(os.path.relpath(os.path.join(root, f), REPO) for f in files)
    return out


def data_suffix(name):
    """The data suffix of `name`, if it has one (`.nii.gz` counts as `.nii` and as `.gz`)."""
    parts = Path(name).name.lower().split(".")[1:]
    return next((f".{s}" for s in reversed(parts) if f".{s}" in DATA_SUFFIXES), None)


def test_data_suffixes_are_found_and_others_are_not():
    for name in ["sub-01_meg.fif", "x.NPY", "w.safetensors", "brain.nii.gz", "a/b/c.h5"]:
        assert data_suffix(name), name
    for name in ["records.json", "index.csv", "d3.min.js", "method.toml", "README.md", "split@1.json"]:
        assert data_suffix(name) is None, name


def test_the_tree_holds_no_data_files_and_no_large_files():
    files = tree_files()
    assert len(files) > 100, f"only {len(files)} files found under {REPO}"
    data = sorted(f for f in files if data_suffix(f))
    large = sorted(f"{f} ({(REPO / f).stat().st_size} bytes)" for f in files
                   if (REPO / f).is_file() and (REPO / f).stat().st_size > MAX_BYTES)
    assert not data, "data or weight files in the repository (fetch them from their source instead):\n" + "\n".join(data)
    assert not large, f"files over {MAX_BYTES} bytes:\n" + "\n".join(large)
