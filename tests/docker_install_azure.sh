#!/usr/bin/env bash
# Azure ML step for the container images (packaging/docker/, docs/docker.md). The node has no Docker daemon and the account
# may not build images, so this runs the steps the Dockerfiles run, not `docker build`: what it checks is
# packaging/docker/install.sh and packaging/docker/entrypoint.sh, on the node's Ubuntu, not the base images or the Dockerfiles themselves.
# Submit from a clean checkout of the branch under test, alone:
#   AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh docker-<sha> tests/docker_install_azure.sh
# or as an extra step of every head in a test batch (scripts/azure/pytest_batch.sh):
#   AZ_BATCH_EXTRA=tests/docker_install_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# Steps, each in a directory of its own under $SYNAPTEXT_ROOT/docker-check:
#   1. `install.sh build` with PREFIX there (the image's build stage): `cargo install --locked` of the CLI;
#   2. `install.sh runtime` with that PREFIX and SYNAPTEXT_ROOT=image-root (the image's last stage): the core env;
#   3. the entrypoint as `docker run` starts it, on an empty workspace (a fresh /work volume): `--version`, then
#      `audit --example honest`, which must pass as built, then a second run that must reuse the link it made.
# Rust is the batch's shared toolchain when there is one, else rustup's stable from the official servers; uv is the
# node's.
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
w="$SYNAPTEXT_ROOT/docker-check"
rm -rf "$w" && mkdir -p "$w/home"
az_log "docker install steps at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT") (packaging/docker/install.sh; no docker build)"

# The image copies the checkout; so does this, so the node's code snapshot stays as submitted.
cp -a "$SYNAPTEXT_ROOT/repo" "$w/src"
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"   # the batch's toolchain, installed once for every head
else
  export RUSTUP_HOME="$w/rustup" CARGO_HOME="$w/cargo"   # install.sh installs it with rustup
fi
export CARGO_TARGET_DIR="$w/target"

PREFIX="$w/prefix" bash "$w/src/packaging/docker/install.sh" build
az_log "install.sh build: ok ($("$w/prefix/bin/synaptext" --version))"
PREFIX="$w/prefix" SYNAPTEXT_ROOT="$w/image-root" HOME="$w/home" bash "$w/src/packaging/docker/install.sh" runtime
[[ -x "$w/image-root/envs/core/bin/python" ]] || { az_log "install.sh runtime built no core env"; exit 1; }
az_log "install.sh runtime: ok ($("$w/image-root/envs/core/bin/python" -V))"

# The entrypoint with the image's environment, on a workspace that starts empty.
run() {
  (cd "$w/work" && env -u SYNAPTEXT_PROFILE HOME="$w/home" PATH="$w/prefix/bin:/usr/local/bin:/usr/bin:/bin" \
    SYNAPTEXT_REPO="$w/src" SYNAPTEXT_ROOT="$w/work/.synaptext" SYNAPTEXT_IMAGE_ROOT="$w/image-root" \
    bash "$w/src/packaging/docker/entrypoint.sh" "$@")
}
mkdir -p "$w/work"
run --version
run audit --example honest
[[ -L "$w/work/.synaptext/envs" ]] || { az_log "the entrypoint linked no envs/ into the workspace"; exit 1; }
run audit --example honest > /dev/null
az_log "entrypoint: ok (audit --example honest passed twice on a fresh workspace)"
az_log "docker install steps: ok"
