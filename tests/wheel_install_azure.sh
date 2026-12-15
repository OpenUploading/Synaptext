#!/usr/bin/env bash
# Azure ML step for the wheel check (tests/wheel_install.sh). Submit from a clean checkout of
# the branch under test, alone:
#   AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh wheel-<sha> tests/wheel_install_azure.sh
# or as an extra step of every head in a test batch (scripts/azure/pytest_batch.sh):
#   AZ_BATCH_EXTRA=tests/wheel_install_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# Builds the `synaptext` wheel and the sdist from the node's code snapshot with scripts/wheel/release_dist.sh, the
# script the release workflow's `wheel` job runs (.github/workflows/release.yml). rustup comes from the official
# servers (the batch's shared toolchain when there is one); the script installs the Rust version it names and builds
# with it, and takes maturin, zig (the `ziglang` wheel) and twine from the hashed scripts/wheel/build-tools.txt. It
# builds with `--zig --compatibility manylinux2014`, so the wheel is tagged manylinux_2_17 and
# installs on any x86-64 Linux with glibc 2.17 or newer. The script checks both files without uploading them:
# `twine check --strict`, tests/wheel_metadata.py (name, version, licence, entry point, platform tag, snapshot, size)
# and the snapshot's commit. Then this step installs and runs the wheel with no checkout around
# (tests/wheel_install.sh). The wheel is printed into the log by name, size and sha256 only; it stays on the node.
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
w="$SYNAPTEXT_ROOT/wheel-check"
rm -rf "$w" && mkdir -p "$w"
az_log "wheel check at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"

command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
export CARGO_TARGET_DIR="$w/target"
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"   # the batch's toolchain, installed once for every head
else
  export RUSTUP_HOME="$w/rustup" CARGO_HOME="$w/cargo"
  curl -sSf --retry 3 -o "$w/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x "$w/rustup-init"
  "$w/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
fi
export PATH="$CARGO_HOME/bin:$PATH"
# The build writes its stage/ into a copy, so the node's code snapshot stays as submitted.
cp -a "$SYNAPTEXT_ROOT/repo" "$w/src"
bash "$w/src/scripts/wheel/release_dist.sh" "$w/dist"
az_log "release_dist: ok"
whl=$(ls "$w"/dist/synaptext-*.whl)
az_log "wheel $(basename "$whl"), $(stat -c %s "$whl") bytes, sha256 $(sha256sum "$whl" | cut -d' ' -f1)"
py="$SYNAPTEXT_ROOT/envs/core/bin/python"; [[ -x $py ]] || py=python3
"$py" -I -c "import sys, zipfile; n = zipfile.ZipFile(sys.argv[1]).namelist(); \
print(len(n), 'files'); [print(' ', x) for x in n if '/snapshot/' not in x]" "$whl"

bash "$w/src/tests/wheel_install.sh" "$whl" "$w/run"
