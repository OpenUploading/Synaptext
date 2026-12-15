#!/usr/bin/env bash
# Run the unit tests of the submitted commit on an Azure ML node: tests do not run on the Mac.
# Started by scripts/azure/entry.sh; submit with
#   AZ_TIMEOUT=3600 scripts/azure/submit.sh pytest scripts/azure/pytest.sh [pytest args...]
# Uses the core env (pyproject.toml's packages); tests that need torch or a family env skip themselves. Then
# `synaptext check`, `synaptext recompute` (every submission's comparison from its per-unit scores, docs/submit.md),
# docs/research.md's first dev run, docs/bring-your-data.md's block and the audit API end to end with the CLI just built
# (tests/test_first_run.py, tests/test_bring_your_data.py and test_audit_api.py's end-to-end test, SYNAPTEXT_BIN and
# SYNAPTEXT_AUDIT_E2E set) and the Rust unit tests
# of the synaptext CLI (`cargo test`, with the toolchain az_build_bench installed, then its test of the CLI's two names
# with the feature legacy-name, which builds the `bench` binary).
# Exit status: the first non-zero of pytest, synaptext check, synaptext recompute, the first run and cargo test.
set -uo pipefail
# The workspace this copy of the repository sits in (<root>/repo/scripts/azure/pytest.sh), not an inherited
# SYNAPTEXT_ROOT: an older batch driver starts each head with the node's SYNAPTEXT_ROOT and only a HOME of the
# head's own, and that root's env.sh would send the tests to the driver's checkout.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
# gitleaks for tests/test_gitleaks.py and, in the development repository only, the exporter's test (az_gitleaks: the
# pinned release). Without it those tests skip.
GITLEAKS="$(az_gitleaks)"
if [[ -n "$GITLEAKS" ]]; then export GITLEAKS; else az_log "no gitleaks: its tests will skip"; fi
az_core_env
uv pip install -q --python "$SYNAPTEXT_ROOT/envs/core/bin/python" h5py nibabel  # the core extras (pyproject.toml)
# Vale for tests/test_vale.py: the release .github/workflows/vale.yml pins, checked against its sha256. With VALE set,
# the test fails instead of skipping when the binary is missing. VALE_ADDED: the lines a branch adds (docs/ci.md).
VALE_VERSION=3.29.0 VALE_SHA256=00356ae1bacd1160aa415664f3ed0d34ce9ef5319c61d31123a97366ea1a2f64
export VALE="$SYNAPTEXT_ROOT/tools/vale-$VALE_VERSION/vale"
if [[ ! -x "$VALE" ]]; then
  d="$(mktemp -d)"
  curl -fsSL -o "$d/vale.tar.gz" \
    "https://github.com/errata-ai/vale/releases/download/v$VALE_VERSION/vale_${VALE_VERSION}_Linux_64-bit.tar.gz" &&
    echo "$VALE_SHA256  $d/vale.tar.gz" | sha256sum -c --quiet - && tar -xzf "$d/vale.tar.gz" -C "$d" &&
    install -D -m 755 "$d/vale" "$VALE" || az_log "vale $VALE_VERSION not installed: tests/test_vale.py will fail"
  rm -rf "$d"
fi
[[ -x "$VALE" ]] && { "$VALE" sync || az_log "vale sync failed: the grammars .vale.ini pins are missing"; }
# Node for tests/test_site.py (`node --check` on the results site's ES modules): a pinned LTS release from nodejs.org,
# checked against the sha256 of its SHASUMS256.txt, unpacked under the workspace. With NODE set, the test fails instead
# of skipping when the binary is missing.
NODE_VERSION=26.15.0 NODE_SHA256=a531f5c08156828506cb0db029ef0ed4c4411482a2961763bcb1408ff2dbc0c0
export NODE="$SYNAPTEXT_ROOT/tools/node-v$NODE_VERSION-linux-x64/bin/node"
if [[ ! -x "$NODE" ]]; then
  d="$(mktemp -d)"
  curl -fsSL -o "$d/node.tar.gz" "https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-x64.tar.gz" &&
    echo "$NODE_SHA256  $d/node.tar.gz" | sha256sum -c --quiet - && mkdir -p "$SYNAPTEXT_ROOT/tools" &&
    tar -xzf "$d/node.tar.gz" -C "$SYNAPTEXT_ROOT/tools" || az_log "node $NODE_VERSION not installed: tests/test_site.py will fail"
  rm -rf "$d"
fi
[[ -x "$NODE" ]] && az_log "node $("$NODE" --version) at $NODE"
az_log "pytest at $(cat COMMIT)"
"$SYNAPTEXT_ROOT/envs/core/bin/python" -m pytest -q -rs -p no:cacheprovider "$@"; rc=$?
az_log "pytest exit $rc"
az_build_bench && "$SYNAPTEXT_ROOT/bin/synaptext" check; rc2=$?
az_log "bench check exit $rc2"
"$SYNAPTEXT_ROOT/bin/synaptext" recompute; rc4=$?
az_log "bench recompute exit $rc4"
# README's "Your first dev run", docs/bring-your-data.md's block, the audit API end to end and the span edits against
# their upstream commits, as written, with the CLI this commit builds (the main pytest run skipped them: they need
# SYNAPTEXT_BIN; the audit, SYNAPTEXT_AUDIT_E2E too, about 10 s; the span edits fail instead of skipping when the
# upstream cannot be fetched)
if [[ -x "$SYNAPTEXT_ROOT/bin/synaptext" ]] && (( rc2 == 0 )); then
  SYNAPTEXT_BIN="$SYNAPTEXT_ROOT/bin/synaptext" SYNAPTEXT_AUDIT_E2E=1 SYNAPTEXT_SPAN_EDITS_UPSTREAM=required \
    "$SYNAPTEXT_ROOT/envs/core/bin/python" -m pytest \
    -q -rs -s -p no:cacheprovider tests/test_first_run.py tests/test_bring_your_data.py \
    tests/test_audit_api.py::test_audit_api_end_to_end tests/test_span_edits.py; rc5=$?
else
  rc5=1
fi
az_log "first run and bring-your-data exit $rc5"
T="$SYNAPTEXT_ROOT/toolchains"
# SYNAPTEXT_AUDIT_E2E=1: tests/audit_cli.rs fails, instead of passing without running, when it finds no core env.
CT() { SYNAPTEXT_AUDIT_E2E=1 RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo" CARGO_TARGET_DIR="$SYNAPTEXT_ROOT/build/bench-cli" \
  "$T/cargo/bin/cargo" test --locked --manifest-path crates/bench-cli/Cargo.toml "$@"; }
export -f CT; export T
# A hung test keeps cargo from ever printing why the others failed: cap the whole run, then run each test that failed
# or hung on its own, capped, with its output shown.
timeout -k 10 "${AZ_CARGO_TEST_S:-900}" bash -c CT 2>&1 | tee "$SYNAPTEXT_ROOT/tmp/cargo-test.log"; rc3=${PIPESTATUS[0]}
# `bench`, the CLI's older name, is built only with the feature legacy-name (the wheel turns it on): the test of both
# names runs again with it. Its exit counts as cargo test's.
timeout -k 10 600 bash -c 'CT --features legacy-name --test names' 2>&1 | tee -a "$SYNAPTEXT_ROOT/tmp/cargo-test.log"
rc6=${PIPESTATUS[0]}
az_log "cargo test --features legacy-name --test names exit $rc6"
(( rc3 != 0 )) || rc3=$rc6
az_log "cargo test exit $rc3"
if (( rc3 != 0 )); then
  az_log "node: pid 1 is $(cat /proc/1/comm 2>/dev/null), sh is $(readlink -f /bin/sh), user $(id -un), $(ps -eo stat= | grep -c '^Z') zombies"
  grep -oE '^test [A-Za-z0-9_:]+ (\.\.\. FAILED|has been running)' "$SYNAPTEXT_ROOT/tmp/cargo-test.log" | awk '{print $2}' | sort -u |
  while IFS= read -r name; do
    az_log "alone: $name"
    timeout -k 10 150 bash -c 'CT "$1" -- --exact --nocapture --test-threads=1' _ "$name" 2>&1 | tail -n 40
    az_log "alone exit ${PIPESTATUS[0]}: $name"
  done
fi
exit $(( rc != 0 ? rc : rc2 != 0 ? rc2 : rc4 != 0 ? rc4 : rc5 != 0 ? rc5 : rc3 ))
