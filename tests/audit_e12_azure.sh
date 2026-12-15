#!/usr/bin/env bash
# Azure ML step for T7.3: the unit tests, then the validation of `synaptext audit` on E1.2's own saved predictions.
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=10800 scripts/azure/submit.sh audit-e12 tests/audit_e12_azure.sh
# 1. tests/audit_azure.sh: nltk added, pytest (full suite), `synaptext check`, `cargo test` with the audit end-to-end test;
# 2. examples/audit/e12/run.sh: `synaptext fetch ds003626`, `synaptext run E1.2 -- --save-predictions`, `synaptext audit` in file
#    and model mode, compare.py against the E1.2 records (the criteria of T7.3). It runs even if a test failed, so
#    one job gives both results. The E1.2 record lands in results/ and entry.sh prints it into the log; the
#    predictions and the audit records stay in the job's state folder.
# Exit status: the tests' if they failed, else the validation's.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
bash tests/audit_azure.sh; rc_tests=$?
az_log "unit tests exit $rc_tests"
bash examples/audit/e12/run.sh "$SYNAPTEXT_RUNS/audit_e12"; rc_val=$?
az_log "E1.2 audit validation exit $rc_val"
exit $(( rc_tests != 0 ? rc_tests : rc_val ))
