#!/usr/bin/env bash
# Azure ML step for the README quick-start check (tests/quick_start.sh), like tests/audit_azure.sh
# for the audit tests. Submit from a clean checkout of the branch under test:
#   AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh quick-start-<sha> tests/quick_start_azure.sh
# The node stands in for a fresh Linux box with the README's prerequisites: Rust from the official rustup servers
# (stable, into this step's own directory), uv (scripts/azure/entry.sh installs it) and a C compiler. The code
# snapshot becomes a one-commit git repository, which the block's `git clone` clones (tests/quick_start.sh). Nothing
# of the node's workspace or variables reaches the block: it runs under `env -i` in a new HOME.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
q="$SYNAPTEXT_ROOT/quick-start"
rm -rf "$q" && mkdir -p "$q"
az_log "quick start at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"

command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
export RUSTUP_HOME="$q/rustup" CARGO_HOME="$q/cargo"
curl -sSf --retry 3 -o "$q/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
chmod +x "$q/rustup-init"
"$q/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
export PATH="$CARGO_HOME/bin:$PATH"
cargo --version && uv --version && git --version

cp -a "$SYNAPTEXT_ROOT/repo" "$q/src"
git -C "$q/src" init -q
git -C "$q/src" add -A
git -C "$q/src" -c user.name=quick-start -c user.email=quick-start@localhost commit -q -m "snapshot of $(cat "$q/src/COMMIT")"

bash "$q/src/tests/quick_start.sh" "$q/src" "$q/run"
