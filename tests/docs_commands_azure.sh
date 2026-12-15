#!/usr/bin/env bash
# Azure ML step: the commands of the public docs work as written. As an extra step of every head in a test batch
# (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh):
#   AZ_BATCH_EXTRA=tests/docs_commands_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# or alone, with the commit's archive:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh docs-commands-<sha> tests/docs_commands_azure.sh
# tests/public_snapshot_azure.sh makes the public repository from the head's own `git archive`; a failing export check
# stops here (DOCS_COMMANDS_EXPORT_FINDINGS=warn goes on, only for runs before the export is clean; hand it to the
# job with AZ_PASS). A clone of it in a new HOME gets `synaptext` from `cargo install --locked --path
# crates/bench-cli`, as README's quick start installs it, reusing this head's build directory so that only the CLI's
# own crate is compiled again. The exported copy of tests/docs_commands.py then checks every documented `synaptext`
# command against the CLI's --help and runs every block it can as written, under `env -i` in that HOME.
# Prerequisites from the node: the batch's Rust toolchain (or one from the official rustup servers), uv, git, a
# Python 3 for tests/docs_commands.py and for the docs' `python` lines, and the pinned gitleaks (az_gitleaks).
# Exit status: 2 when the archive is missing, else the export check's, else tests/docs_commands.py's.
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
f="$SYNAPTEXT_ROOT/docs-commands"
rm -rf "$f" && mkdir -p "$f"
az_log "docs commands at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"
t0=$(date +%s)

command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"   # the batch's toolchain, installed once for every head
else
  export RUSTUP_HOME="$f/rustup" CARGO_HOME="$f/cargo"
  curl -sSf --retry 3 -o "$f/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x "$f/rustup-init"
  "$f/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
fi
export PATH="$CARGO_HOME/bin:$PATH"
py=$(command -v python3) || { az_log "docs commands: no python3 on the node"; exit 1; }
cargo --version && uv --version && git --version && "$py" --version
GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || { az_log "docs commands: gitleaks could not be installed; the export check needs it"; exit 1; }
export GITLEAKS

source "$SYNAPTEXT_ROOT/repo/tests/public_snapshot_azure.sh"
rc=0
public_snapshot "$f" docs-commands "${DOCS_COMMANDS_EXPORT_FINDINGS:-}" || rc=$?
(( rc == 0 )) || exit "$rc"
[[ -f "$f/public/tests/docs_commands.py" ]] || { az_log "docs commands: the export leaves out tests/docs_commands.py"; exit 1; }

# The newcomer: a clone of the public repository in a new HOME, with `synaptext` installed from it.
home="$f/home"
clone="$home/Synaptext"
mkdir -p "$home" "$f/tools"
git clone -q "$f/public" "$clone"
target="$SYNAPTEXT_ROOT/build/bench-cli"   # this head's release build: dependencies are reused
[[ -d "$target" ]] || target="$f/target"
s=$(date +%s)
CARGO_TARGET_DIR="$target" cargo install -q --locked --path "$clone/crates/bench-cli" --root "$home/.cargo"
az_log "docs commands: synaptext installed from the clone in $(( $(date +%s) - s )) s: $("$home/.cargo/bin/synaptext" --version)"
for t in uv git; do ln -sf "$(command -v "$t")" "$f/tools/$t"; done
ln -sf "$py" "$f/tools/python3"
ln -sf "$py" "$f/tools/python"

rc=0
"$py" -I "$f/public/tests/docs_commands.py" --repo "$clone" --home "$home" \
  --path "$home/.cargo/bin:$f/tools" || rc=$?
az_log "docs commands: exit $rc in $(( $(date +%s) - t0 )) s"
exit "$rc"
