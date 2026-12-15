#!/usr/bin/env bash
# Build the Rust `synaptext` CLI into the workspace. The toolchain, cargo registry, build artefacts and the binary all
# live under $SYNAPTEXT_ROOT (default ~/.synaptext, as families/lib/workspace.sh), never under the home directory's
# ~/.cargo or ~/.rustup, so a node whose system disk is small builds on its data volume. Idempotent.
# Usage (from a checkout, on an Azure ML node through scripts/azure/lib.sh az_build_bench, or on any Linux x86_64
# machine):  scripts/build_bench.sh [--toolchain-only]
# Rust comes from the official servers unless RUSTUP_DIST_SERVER / RUSTUP_UPDATE_ROOT name a mirror.
# --toolchain-only installs the toolchain and stops (scripts/azure/pytest_batch.sh, before parallel builds).
# Result: $SYNAPTEXT_ROOT/bin/synaptext, and $SYNAPTEXT_ROOT/bin/bench, its older name, as a link to it until a later release
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
B=${SYNAPTEXT_ROOT:-$HOME/.synaptext}
export RUSTUP_HOME=$B/toolchains/rustup CARGO_HOME=$B/toolchains/cargo
export RUSTUP_DIST_SERVER=${RUSTUP_DIST_SERVER:-https://static.rust-lang.org}
export RUSTUP_UPDATE_ROOT=${RUSTUP_UPDATE_ROOT:-https://static.rust-lang.org/rustup}
export TMPDIR=${TMPDIR:-$B/tmp}
mkdir -p "$RUSTUP_HOME" "$CARGO_HOME" "$TMPDIR" "$B/bin"
if [[ ! -x $CARGO_HOME/bin/cargo ]]; then
  curl -sSf --retry 3 -o "$TMPDIR/rustup-init" "$RUSTUP_UPDATE_ROOT/dist/x86_64-unknown-linux-gnu/rustup-init"
  chmod +x "$TMPDIR/rustup-init"
  "$TMPDIR/rustup-init" -y --no-modify-path --profile minimal --default-toolchain stable
fi
[[ ${1:-} != --toolchain-only ]] || exit 0
cd "$(dirname "$0")/.."
# 2 compile jobs at the lowest priority, so parallel builds (pytest_batch.sh) and running stages keep their cores.
CARGO_TARGET_DIR=$B/build/bench-cli nice -n 19 "$CARGO_HOME/bin/cargo" build --release --locked -j 2 \
  --manifest-path crates/bench-cli/Cargo.toml
install -m 0755 "$B/build/bench-cli/release/synaptext" "$B/bin/synaptext"
ln -sfn synaptext "$B/bin/bench"   # its older name, for scripts and env files that still call it, until a later release
"$B/bin/synaptext" --version
