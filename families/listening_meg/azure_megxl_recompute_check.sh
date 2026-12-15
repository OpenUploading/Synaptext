#!/usr/bin/env bash
# Read-only check of E4.3's recompute: for each seed of the E4.3 run in the state of megxl, the metric
# upstream printed, the recomputed one, their difference, and the epoch and test counts each comes from
# (megxl_recompute_check.py). No card, no training, no write: the state of megxl is mounted read-only (# az-input) and
# this job keeps no state of its own (# az-no-sync). Submit (one low-priority node) with
#   AZ_TIMEOUT=3600 scripts/azure/submit.sh megxl-recompute-check families/listening_meg/azure_megxl_recompute_check.sh
# az-input megxl
# az-no-sync
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."

SRC="${AZ_IN_megxl:?the state of megxl is not mounted}/runs"
R43="$(sed -n 's/^R43=//p' "$SRC/_azure/e43_run_id" 2>/dev/null || true)"
[[ -n "$R43" ]] || { echo "no E4.3 run id in the state of megxl ($SRC/_azure/e43_run_id)" >&2; exit 1; }
RUN="$SRC/listening_meg/megxl_word_retrieval/$R43"
az_log "E4.3 run $R43: $(find "$RUN" -maxdepth 1 -type d -name 'pct*_seed*' -printf '%f ' 2>/dev/null)"
az_core_env
"$SYNAPTEXT_ROOT/envs/core/bin/python" -m families.listening_meg.megxl_recompute_check "$RUN"
