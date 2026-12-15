#!/usr/bin/env bash
# Azure ML step for the clean-machine check of a family's setup.sh (families/check_clean_setup.sh), like
# tests/audit_azure.sh for the audit tests. Submit from a checkout of the branch under test, with a job name that
# carries the family:
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=10800 scripts/azure/submit.sh setup-listening-meg tests/azure_setup_check.sh \
#     listening_meg E4.1 E4.3 + --no-data listening_meg E4.4
# scripts/azure/entry.sh lays out its workspace and sources it; this only builds the synaptext CLI there, then
# runs families/check_clean_setup.sh once per `+`-separated group of arguments, all in the same clean HOME. Each run
# starts again from `env -i` with no SYNAPTEXT_* variables, so nothing of the node's site layout reaches setup.sh.
# Exit status 1 when any run failed.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
az_log "clean setup check at $(cat COMMIT): $*"
az_build_bench
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader -i 0 || true   # no pipe under pipefail
runs=(); cur=""
for a in "$@"; do
  if [[ "$a" == + ]]; then runs+=("$cur"); cur=""; else cur="${cur:+$cur }$a"; fi
done
runs+=("$cur")
rc=0
for r in "${runs[@]}"; do
  az_log "check run: $r"
  # shellcheck disable=SC2086   # the arguments have no spaces
  SYNAPTEXT_BIN="$SYNAPTEXT_ROOT/bin/synaptext" SYNAPTEXT_JOBS=16 \
    bash families/check_clean_setup.sh --home "$SYNAPTEXT_ROOT/cleanhome" $r || rc=1
done
exit "$rc"
