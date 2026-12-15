#!/usr/bin/env bash
# Azure ML step for the Python entry to the audit: docs/audit-python.md's tutorial and the API's end-to-end test,
# with the real `synaptext` built from this snapshot. Submit from a clean checkout of the branch under test:
#   AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh audit-python-<sha> tests/audit_python_azure.sh
# tests/audit_python_doc.py runs the tutorial's cells in order and compares each output block; on a difference it
# prints the tutorial as this run gives it, to paste into the doc. Exit status: the first non-zero of the two.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
az_log "audit python at $(cat COMMIT)"
az_core_env
az_build_bench || { az_log "synaptext did not build"; exit 1; }
export SYNAPTEXT_BIN="$SYNAPTEXT_ROOT/bin/synaptext" SYNAPTEXT_AUDIT_E2E=1
py="$SYNAPTEXT_ROOT/envs/core/bin/python"
"$py" -m pytest -q -rs -p no:cacheprovider tests/test_audit_api.py tests/test_audit_python_doc.py; rc=$?
az_log "pytest exit $rc"
rm -rf "$SYNAPTEXT_ROOT/tmp/audit-python-doc"
"$py" tests/audit_python_doc.py docs/audit-python.md --workdir "$SYNAPTEXT_ROOT/tmp/audit-python-doc"; rc2=$?
az_log "tutorial exit $rc2"
(( rc != 0 )) && exit "$rc"
exit "$rc2"
