#!/usr/bin/env bash
# Azure ML step for the ETXTBSY race in the audit unit tests (rust-lang/rust#114554): the usual tests, then a stress run.
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=5400 scripts/azure/submit.sh audit-etxtbsy tests/audit_stress_azure.sh
# 1. tests/audit_azure.sh: nltk added, pytest (full suite), `synaptext check`, `cargo test` with the audit end-to-end test;
# 2. `cargo test audit:: -- --test-threads=16`, STRESS_N times (default 200), with a count of failed runs and a tally
#    of the "test result:" lines; the output of a failed run is shown.
# Exit status: the tests' if they failed, else 1 if any stress run failed.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
bash tests/audit_azure.sh; rc_tests=$?
az_log "unit tests exit $rc_tests"

T="$SYNAPTEXT_ROOT/toolchains"
N="${STRESS_N:-200}"; fails=0; tally="$SYNAPTEXT_ROOT/tmp/stress-results.txt"; : > "$tally"
az_log "stress: $N runs of cargo test audit:: -- --test-threads=16"
for i in $(seq 1 "$N"); do
  out="$(RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo" CARGO_TARGET_DIR="$SYNAPTEXT_ROOT/build/bench-cli" timeout -k 10 300 \
    "$T/cargo/bin/cargo" test -q --locked --manifest-path crates/bench-cli/Cargo.toml audit:: -- --test-threads=16 2>&1)"
  rc=$?
  grep '^test result:' <<<"$out" >> "$tally"
  if (( rc != 0 )); then
    fails=$((fails + 1))
    echo "----- stress run $i failed (exit $rc)"; tail -n 60 <<<"$out"
  fi
done
echo "stress tally (count, line):"; sed -E 's/ finished in [0-9.]+s//' "$tally" | sort | uniq -c
echo "stress: $N runs of 'cargo test audit:: -- --test-threads=16', $fails failed"
exit $(( rc_tests != 0 ? rc_tests : fails != 0 ? 1 : 0 ))
