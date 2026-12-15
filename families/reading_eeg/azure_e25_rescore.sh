#!/usr/bin/env bash
# The re-score of E2.5's Wang BART test outputs without the test rows tied to @1's excluded units on one
# Azure ML node. The zuco job's state holds E2.5's view (derived/wang_disjoint) and the E2.5 run's directory with its
# decoded files; it is mounted read-only (submit.sh, entry.sh; its path comes in as AZ_IN_zuco):
# az-input zuco
# az-no-sync
# Nothing is restored from this job's own state or copied to it, so the audit inputs, which hold sentence text, stay
# on the node's disk ($AUDIT_WORK) and go when the node goes. What leaves the node is the job log: counts, the check
# counts and the re-score file (values, no text), printed only once synaptext.text_free passes it.
#
# Node setup: the core env, the `synaptext` CLI and `setup.sh env E2.5` (the Wang env, the pinned Wang clone and the
# facebook/bart-large tokenizer). No data download, no GPU. The stages are in pipeline/pipelines/e25_rescore.toml.
#   AZ_TIMEOUT=10800 scripts/azure/submit.sh e25-rescore-$(git rev-parse --short HEAD) families/reading_eeg/azure_e25_rescore.sh
# The file is read back from the log with its RECORD line (families/reading_eeg/audit_e25.py emit --rescore):
#   scripts/azure/logs.sh <job> 1000000 | grep '^RECORD '
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"

az_core_env
az_build_bench
bash "$HERE/setup.sh" env E2.5

export ZUCO_VIEW="${AZ_IN_zuco:?the zuco job state is not mounted}/derived/wang_disjoint"
export E25_RAW="$AZ_IN_zuco/runs/reading_eeg/disjoint_split_e25/20261208T224706Z-e25"
export AUDIT_WORK="$SYNAPTEXT_ROOT/tmp/e25_rescore"
for d in "$ZUCO_VIEW" "$E25_RAW"; do
  [[ -d "$d" ]] || { echo "not on the zuco state: $d" >&2; ls "$AZ_IN_zuco" >&2 || true; exit 1; }
done
echo "[audit-e25] decoded files: $(find "$E25_RAW" -path '*wang_BrainTranslator_s*/eval_*/results/*-all_decoding_results.txt' | wc -l)"
"$SYNAPTEXT_ROOT/bin/synaptext" pipeline run pipeline/pipelines/e25_rescore.toml
"$SYNAPTEXT_ROOT/envs/core/bin/python" families/reading_eeg/audit_e25.py emit --rescore --work "$AUDIT_WORK"
