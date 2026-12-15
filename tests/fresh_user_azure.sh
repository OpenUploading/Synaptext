#!/usr/bin/env bash
# Azure ML step: what we publish works on its own. As an extra step of every head in a test batch
# (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh):
#   AZ_BATCH_EXTRA=tests/fresh_user_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# or alone, with the commit's archive:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh fresh-user-<sha> tests/fresh_user_azure.sh
# tests/public_snapshot_azure.sh makes the public repository: the head's own `git archive` (never the node's copy of
# the code) exported by scripts/release/export_public.sh --check-only and committed; a failing check stops here. The
# exported copy of tests/fresh_user.sh then follows README.md's quick start with the wheel,
# its first run, docs/bring-your-data.md and docs/submit.md's steps in a clone of it, under `env -i` in a new HOME,
# with no access to the snapshot it came from. Prerequisites from the node: the batch's Rust toolchain (or one from
# the official rustup servers), uv, git, the pinned gitleaks (az_gitleaks) and maturin from PyPI in a build venv.
# FRESH_USER_EXPORT_FINDINGS=warn (handed to the job with AZ_PASS="$AZ_PASS_DEFAULT FRESH_USER_EXPORT_FINDINGS") is
# only for runs before the export is clean: a failed export check (exit 1) is logged with its findings, and the
# newcomer stages run on the exported files. Unset, a failed check stops the step.
# Exit status: 2 when the archive is missing, else the export check's, else tests/fresh_user.sh's.
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
f="$SYNAPTEXT_ROOT/fresh-user"
rm -rf "$f" && mkdir -p "$f"
az_log "fresh user at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"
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
uv venv -q "$f/build-venv"
uv pip install -q --python "$f/build-venv/bin/python" "maturin>=1.7,<2"
export PATH="$CARGO_HOME/bin:$f/build-venv/bin:$PATH"
cargo --version && uv --version && git --version && maturin --version
GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || { az_log "fresh user: gitleaks could not be installed; the export check needs it"; exit 1; }
export GITLEAKS

# The public repository: the head's exported tree, committed (tests/public_snapshot_azure.sh).
source "$SYNAPTEXT_ROOT/repo/tests/public_snapshot_azure.sh"
rc=0
public_snapshot "$f" fresh-user "${FRESH_USER_EXPORT_FINDINGS:-}" || rc=$?
(( rc == 0 )) || exit "$rc"
[[ -f "$f/public/tests/fresh_user.sh" ]] || { az_log "fresh user: the export leaves out tests/fresh_user.sh"; exit 1; }
bash "$f/public/tests/fresh_user.sh" "$f/public" "$f/run"
az_log "fresh user: done in $(( $(date +%s) - t0 )) s"
