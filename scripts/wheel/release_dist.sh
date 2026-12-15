#!/usr/bin/env bash
# Builds and checks what a release publishes for pip: the `synaptext` wheel (x86-64 Linux, manylinux2014) and the sdist,
# into OUT_DIR, from this tree. The release workflow's `wheel` job runs it (.github/workflows/release.yml), and so do
# tests/wheel_install_azure.sh in the test batch and the launch dry run, so the files a release uploads are built and
# checked by the same commands the batch runs.
#   scripts/wheel/release_dist.sh OUT_DIR
#   scripts/wheel/release_dist.sh --rust-toolchain   prints the Rust toolchain a release is built with, and exits
# Steps:
#   1. the Rust toolchain below, installed with rustup and used for every cargo call (RUSTUP_TOOLCHAIN). This line is
#      the one place the release's Rust version is written: release.yml's `build` job reads it with
#      --rust-toolchain, and the test batch and the launch dry run run this script
#   2. the build tools from scripts/wheel/build-tools.txt with --require-hashes (maturin, ziglang, twine and every
#      dependency, each pinned by sha256), into a venv of their own: uv when it is on PATH, else python3 -m venv
#   3. scripts/wheel/build.sh OUT_DIR --zig --compatibility manylinux2014 --locked: the wheel, from Cargo.lock as is
#   4. maturin sdist in packaging/synaptext/, after build.sh, so the sdist carries the staged snapshot
#   5. twine check --strict on both; tests/wheel_metadata.py on the wheel; the snapshot's COMMIT is this tree's commit
#      (HEAD in a git checkout, else the tree's COMMIT file)
# Each check prints `release_dist: ok <what>` or `release_dist: FAIL <what>`. Needs rustup, python3 and, in a git
# checkout, a clean tree (build.sh). Exit status: 0 both files were built and every check passed, 1 otherwise.
set -euo pipefail
RUST_TOOLCHAIN=1.98.1

[[ ${1:-} == --rust-toolchain ]] && { echo "$RUST_TOOLCHAIN"; exit 0; }
[[ $# -eq 1 ]] || { echo "usage: scripts/wheel/release_dist.sh OUT_DIR | --rust-toolchain" >&2; exit 1; }
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
fails=0
check() { if "${@:2}"; then echo "release_dist: ok $1"; else echo "release_dist: FAIL $1"; fails=$((fails + 1)); fi; }

command -v rustup >/dev/null || { echo "release_dist: rustup is needed, to build with Rust $RUST_TOOLCHAIN" >&2; exit 1; }
rustup toolchain install "$RUST_TOOLCHAIN" --profile minimal
export RUSTUP_TOOLCHAIN=$RUST_TOOLCHAIN

tools=$(mktemp -d "${TMPDIR:-/tmp}/release-dist.XXXXXX")
trap 'rm -rf "$tools"' EXIT
lock="$root/scripts/wheel/build-tools.txt"
if command -v uv >/dev/null; then
  uv venv -q "$tools/venv" && uv pip install -q --python "$tools/venv/bin/python" --require-hashes -r "$lock"
else
  python3 -m venv "$tools/venv" && "$tools/venv/bin/pip" install -q --require-hashes -r "$lock"
fi
# maturin --zig finds zig through the ziglang package of the Python it runs under.
export PATH="$tools/venv/bin:$PATH"
maturin --version && twine --version | sed -n 1p && cargo --version && rustc --version

MATURIN="$tools/venv/bin/maturin" bash "$root/scripts/wheel/build.sh" "$out" --zig --compatibility manylinux2014 --locked
(cd "$root/packaging/synaptext" && maturin sdist --out "$out")

whl=$(ls "$out"/synaptext-*.whl)
sd=$(ls "$out"/synaptext-*.tar.gz)
echo "release_dist: built $(basename "$whl") ($(wc -c < "$whl" | tr -d ' ') bytes) and $(basename "$sd") ($(wc -c < "$sd" | tr -d ' ') bytes)"
check "twine check --strict" twine check --strict "$whl" "$sd"
check "wheel_metadata.py" "$tools/venv/bin/python" -I "$root/tests/wheel_metadata.py" "$whl" \
  --cargo-toml "$root/crates/bench-cli/Cargo.toml" --platform manylinux_2_17_x86_64
snapshot_commit=$("$tools/venv/bin/python" -I -c 'import fnmatch, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
print(next((z.read(n).decode().strip() for n in z.namelist() if fnmatch.fnmatch(n, "*/snapshot/COMMIT")), ""))' "$whl")
if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  commit=$(git -C "$root" rev-parse HEAD)
else
  commit=$(tr -d '[:space:]' < "$root/COMMIT")
fi
check "snapshot COMMIT ${snapshot_commit:-none} is the tree's ${commit:0:12}" test -n "$snapshot_commit" -a "${commit#"$snapshot_commit"}" != "$commit"
(( fails == 0 ))
