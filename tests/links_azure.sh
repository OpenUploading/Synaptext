#!/usr/bin/env bash
# Azure ML step: every link of the public pages works, and the public tree passes `reuse lint`. As an extra step of
# every head in a test batch (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh):
#   AZ_BATCH_EXTRA=tests/links_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# or alone, with the commit's archive:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh links-<sha> tests/links_azure.sh
# tests/public_snapshot_azure.sh makes the public repository from the head's own `git archive`; a failing export check
# stops here (LINKS_EXPORT_FINDINGS=warn goes on, only for runs before the export is clean; hand it to the job with
# AZ_PASS). `reuse lint` (pinned as tests/licensing_azure.sh pins it) runs in that repository: the licensing step lints
# the development tree, and the export leaves files out, so a licence the public tree no longer uses, or a file it
# leaves unlabelled, shows only here. Then, in that repository, as .github/workflows/pages.yml does on GitHub:
# `cargo build --locked --release`, then `synaptext dashboard --check` and `synaptext site --out _site`. The exported
# copy of tests/links.py then checks every link of the site and of README.md, AGENTS.md, CONTRIBUTING.md and docs/
# (LINKS_ARGS adds its flags, such as --offline or --rate 2).
# Prerequisites from the node: the batch's Rust toolchain (or one from the official rustup servers), git, uv, a
# Python 3, the pinned gitleaks (az_gitleaks), and access to the web for the external addresses.
# Exit status: 2 when the archive is missing, else the export check's, else the first failing build step's, else
# reuse lint's when it failed, else tests/links.py's. A failing reuse lint does not stop the link check.
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until PR R; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
f="$SYNAPTEXT_ROOT/links"
rm -rf "$f" && mkdir -p "$f"
az_log "links at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"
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
py=$(command -v python3) || { az_log "links: no python3 on the node"; exit 1; }
cargo --version && git --version && uv --version && "$py" --version
GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || { az_log "links: gitleaks could not be installed; the export check needs it"; exit 1; }
export GITLEAKS

source "$SYNAPTEXT_ROOT/repo/tests/public_snapshot_azure.sh"
rc=0
public_snapshot "$f" links "${LINKS_EXPORT_FINDINGS:-}" || rc=$?
(( rc == 0 )) || exit "$rc"
pub="$f/public"
[[ -f "$pub/tests/links.py" ]] || { az_log "links: the export leaves out tests/links.py"; exit 1; }

# The public tree's licensing: every file labelled, every licence in LICENSES/ used.
L="$SYNAPTEXT_ROOT/envs/licensing"
[[ -x "$L/bin/python" ]] || uv venv -q --python 3.10 "$L"
uv pip install -q --python "$L/bin/python" "reuse==6.3.0"
rc_reuse=0
( cd "$pub" && "$L/bin/reuse" lint ) || rc_reuse=$?
az_log "links: reuse lint on the public tree exit $rc_reuse"

# The site, as pages.yml builds it from the public repository.
target="$SYNAPTEXT_ROOT/build/bench-cli"   # this head's release build: dependencies are reused
[[ -d "$target" ]] || target="$f/target"
s=$(date +%s)
CARGO_TARGET_DIR="$target" cargo build -q --locked --release --bin synaptext --manifest-path "$pub/crates/bench-cli/Cargo.toml"
bin="$target/release/synaptext"
az_log "links: synaptext built from the export in $(( $(date +%s) - s )) s: $("$bin" --version)"
( cd "$pub" && "$bin" dashboard --check && "$bin" site --out "$f/_site" )

rc=0
# shellcheck disable=SC2086  # LINKS_ARGS is a list of flags
"$py" -I "$pub/tests/links.py" --repo "$pub" --site "$f/_site" ${LINKS_ARGS:-} || rc=$?
az_log "links: exit $rc in $(( $(date +%s) - t0 )) s (reuse lint $rc_reuse)"
(( rc_reuse == 0 )) || exit "$rc_reuse"
exit "$rc"
