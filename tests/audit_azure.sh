#!/usr/bin/env bash
# Azure ML step for the `synaptext audit` tests. Submit from a checkout that also has scripts/azure:
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=3600 scripts/azure/submit.sh audit-tests tests/audit_azure.sh [pytest args...]
# Adds nltk to the core env so the BLEU parity test runs, requires the Rust end-to-end test to find a Python
# (SYNAPTEXT_AUDIT_E2E=1), then runs scripts/azure/pytest.sh: pytest, `synaptext check`, `cargo test`.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
az_core_env
uv pip install -q --python "$SYNAPTEXT_ROOT/envs/core/bin/python" nltk
export SYNAPTEXT_AUDIT_E2E=1
exec bash scripts/azure/pytest.sh "$@"
