#!/usr/bin/env bash
# Installs synaptext from this checkout, the steps the container images run (packaging/docker/Dockerfile.cpu and
# packaging/docker/Dockerfile.gpu, docs/docker.md). Usable on a plain Linux machine too.
#
#   bash packaging/docker/install.sh build      the CLI: build tools and Rust when missing, then `cargo install --locked` of
#                                     crates/bench-cli into $PREFIX/bin (the image's build stage)
#   bash packaging/docker/install.sh runtime    what running needs: git and certificates when missing, uv, and the core Python
#                                     env (`synaptext setup core`) in $SYNAPTEXT_ROOT (the image's last stage)
#   bash packaging/docker/install.sh all        both, in that order
#
# Environment: PREFIX (default /usr/local; the binary and uv go to $PREFIX/bin, and uv to ~/.local/bin when `runtime`
# cannot write there), SYNAPTEXT_ROOT (the workspace, default ~/.synaptext), UV_VERSION (default below), RUST_TOOLCHAIN
# (default stable). System packages come from apt-get, run only when a tool is missing (so as root in an image; never on
# a machine that has them). Idempotent.
# The Azure ML test batch runs these steps on a node (tests/docker_install_azure.sh); it does not run `docker build`.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep

mode=${1:-}
[[ "$mode" =~ ^(build|runtime|all)$ ]] || { echo "usage: bash packaging/docker/install.sh build|runtime|all" >&2; exit 2; }
here=$(cd "$(dirname "$0")/../.." && pwd)
PREFIX=${PREFIX:-/usr/local}
UV_VERSION=${UV_VERSION:-0.9.5}
RUST_TOOLCHAIN=${RUST_TOOLCHAIN:-stable}
export PATH="$PREFIX/bin:${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
mkdir -p "$PREFIX/bin"

log() { echo "[install] $*"; }

# apt_need <package>...: installs the packages with apt-get (only called when a tool is missing).
apt_need() {
  command -v apt-get >/dev/null || { echo "missing tools and no apt-get: install $* yourself" >&2; exit 1; }
  log "apt-get install $*"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$@"
  rm -rf /var/lib/apt/lists/*
}

build() {
  local pkgs=()
  command -v curl >/dev/null || pkgs+=(curl)
  command -v cc >/dev/null || pkgs+=(build-essential)
  [[ -e /etc/ssl/certs/ca-certificates.crt ]] || pkgs+=(ca-certificates)
  (( ${#pkgs[@]} == 0 )) || apt_need "${pkgs[@]}"
  if ! command -v cargo >/dev/null; then
    log "rustup: the $RUST_TOOLCHAIN toolchain (minimal profile)"
    curl --proto '=https' --tlsv1.2 -sSf --retry 3 https://sh.rustup.rs |
      sh -s -- -y --no-modify-path --profile minimal --default-toolchain "$RUST_TOOLCHAIN"
  fi
  log "cargo install --locked crates/bench-cli -> $PREFIX/bin/synaptext ($(cargo --version))"
  cargo install --locked --path "$here/crates/bench-cli" --root "$PREFIX" --force
  synaptext --version
}

runtime() {
  local pkgs=()
  command -v git >/dev/null || pkgs+=(git)   # records name the checkout's commit
  command -v curl >/dev/null || pkgs+=(curl)
  [[ -e /etc/ssl/certs/ca-certificates.crt ]] || pkgs+=(ca-certificates)
  (( ${#pkgs[@]} == 0 )) || apt_need "${pkgs[@]}"
  command -v synaptext >/dev/null || { echo "no synaptext in PATH: run \`bash packaging/docker/install.sh build\` first" >&2; exit 1; }
  # Without root the default prefix (/usr/local) is not writable: uv then goes to the user's own bin directory.
  local uv_dir="$PREFIX/bin"
  if [[ ! -w "$uv_dir" ]]; then
    uv_dir="$HOME/.local/bin"
    export PATH="$PATH:$uv_dir"
  fi
  if ! command -v uv >/dev/null; then
    log "uv $UV_VERSION -> $uv_dir"
    curl -LsSf --retry 3 "https://astral.sh/uv/$UV_VERSION/install.sh" |
      env UV_INSTALL_DIR="$uv_dir" UV_NO_MODIFY_PATH=1 sh
  fi
  log "synaptext setup core ($(uv --version)) in ${SYNAPTEXT_ROOT:-$HOME/.synaptext}"
  (cd "$here" && synaptext setup core)
}

case "$mode" in
  build) build ;;
  runtime) runtime ;;
  all) build; runtime ;;
esac
log "done ($mode)"
