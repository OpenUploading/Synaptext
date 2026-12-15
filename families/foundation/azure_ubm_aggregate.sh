#!/usr/bin/env bash
# E9.1 or E9.3: the record written again, on an Azure ML node, from the saved units of a run in the state of an earlier
# job. CPU only: it trains nothing and fetches no data or weights; run_ubm.py --aggregate recomputes every
# value from the units' saved predictions. Submit it under a name of its own, with AZ_STATE_AS naming the job whose
# units it reads (mounted read-only):
#   AZ_STATE_AS=source=ubm-e91 AZ_TIMEOUT=3600 \
#     scripts/azure/submit.sh ubm-e91-aggregate families/foundation/azure_ubm_aggregate.sh
#   AZ_STATE_AS=source=ubm-e93 AZ_TIMEOUT=3600 AZ_PASS=UBM_EXPERIMENT UBM_EXPERIMENT=E9.3 \
#     scripts/azure/submit.sh ubm-e93-aggregate families/foundation/azure_ubm_aggregate.sh
#   scripts/azure/pull_results.sh <job>    # after moving the earlier record of the run aside
# The record keeps the run id, so it has the same path as the record the checkout already holds; entry.sh prints only
# records that are new, so this step prints it itself, in the same form.
# az-input source
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
EXP="${UBM_EXPERIMENT:-E9.1}"
case "$EXP" in
  E9.1) METHOD=ubm_base_eeg_typing ;;
  E9.3) METHOD=ubm_base_eeg_speech ;;
  *) echo "azure_ubm_aggregate: UBM_EXPERIMENT must be E9.1 or E9.3, not $EXP" >&2; exit 2 ;;
esac
N="${EXP//[^0-9]/}"   # 91, 93: run id R<N> in e<N>_run_id, pipeline ubm_e<N>_aggregate.toml
cd "$REPO"

SRC="${AZ_IN_source:?no state to read: submit with AZ_STATE_AS=source=<job name>}/runs"
run_id="$(sed -n "s/^R$N=//p" "$SRC/_azure/e${N}_run_id")"
[[ -n "$run_id" && -d "$SRC/foundation/$METHOD/$run_id" ]] ||
  { echo "azure_ubm_aggregate: no $EXP run in the state at $SRC" >&2; exit 1; }
raw="$SYNAPTEXT_RUNS/foundation/$METHOD/$run_id"
mkdir -p "$SYNAPTEXT_RUNS/_azure" "$raw/jobs"
cp "$SRC/_azure/e${N}_run_id" "$SYNAPTEXT_RUNS/_azure/"
cp -r "$SRC/foundation/$METHOD/$run_id/." "$raw/"
# The earlier job's `synaptext run` registry, for each unit's card and launch commit (run_ubm.py unit_jobs).
for j in "$SRC"/_jobs/*/job.json; do
  [[ -f "$j" ]] || continue
  d="$raw/jobs/$(basename "$(dirname "$j")")"; mkdir -p "$d"; cp "$j" "$d/"
done
echo "azure_ubm_aggregate: run $run_id, $(find "$raw/units" -name result.json 2>/dev/null | wc -l) finished unit(s), $(ls "$raw/jobs" | wc -l) job file(s)"

az_core_env
az_build_bench
"$BENCH" pipeline run "pipeline/pipelines/ubm_e${N}_aggregate.toml"

f="results/foundation/$METHOD/$run_id.json"
[[ -f "$f" ]] || { echo "azure_ubm_aggregate: no record at $f" >&2; exit 1; }
echo "[record-begin $f $(sha256sum "$f" | cut -d' ' -f1)]"
gzip -9c "$f" | base64 -w 120 | sed 's/^/[record] /'
echo "[record-end $f]"
