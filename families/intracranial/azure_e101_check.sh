#!/usr/bin/env bash
# Two checks on one Azure ML node, before E10.1 and E10.3 get run modules (families/intracranial/SPEC.md). Submit from
# a clean, pushed checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=14400 scripts/azure/submit.sh intracranial-check-<commit> families/intracranial/azure_e101_check.sh
#
#   1. E10.3's published value: the Source Data workbook of Chen et al. 2024's Fig. 2 (21 KB), downloaded from the
#      publisher's supplement; its sha256 and size, its sheet names and only participant HB02's values are printed
#      (chen_source_data.py). The workbook stays on the node.
#   2. E10.1's GPU fit: the committed lock (or, without one, `setup.sh lock E10.1`, printed between
#      [intracranial-lock-begin] and [intracranial-lock-end], to be committed), `data verwoert2022`, `env E10.1`, `prepare E10.1` (the authors'
#      feature extraction), then verwoert_equivalence.py: the authors' reconstruction_minimal.py on the CPU (pristine)
#      and on one GPU (patches/0001) over the first 4000 frames of each participant, compared output by output.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
export SYNAPTEXT_BIN="$BENCH"
cd "$REPO"

az_core_env
az_build_bench
CORE_PY="$SYNAPTEXT_ROOT/envs/core/bin/python"
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
rc=0

# ---- 1. Chen et al. 2024, Source Data Fig. 2 --------------------------------------------------------------------------
uv pip install -q --python "$CORE_PY" openpyxl
SD_DIR="$SYNAPTEXT_DATA/chen2024_sourcedata"; SD="$SD_DIR/42256_2024_824_MOESM8_ESM.xlsx"
mkdir -p "$SD_DIR"
for url in "https://static-content.springer.com/esm/art%3A10.1038%2Fs42256-024-00824-8/MediaObjects/42256_2024_824_MOESM8_ESM.xlsx" \
           "https://pmc.ncbi.nlm.nih.gov/articles/instance/12965882/bin/42256_2024_824_MOESM8_ESM.xlsx"; do
  if curl -fsSL --retry 3 -o "$SD.part" "$url"; then mv -- "$SD.part" "$SD"; az_log "intracranial: source data from $url"; break; fi
  az_log "intracranial: source data download failed from $url"
done
if [[ -f "$SD" ]]; then
  echo "[chen-source-data-begin]"
  echo "sha256 $(sha256sum < "$SD" | cut -c1-64) bytes $(stat -c %s "$SD")"
  "$CORE_PY" -I "$HERE/chen_source_data.py" "$SD" || rc=1
  echo "[chen-source-data-end]"
else
  rc=1
fi

# ---- 2. E10.1: lock, data, env, features, GPU fit vs CPU fit --------------------------------------------------------
export SYNAPTEXT_YES=1
# The committed lock is used as it is; without one (a new .in), it is resolved here and printed, to be committed.
lock_ok=1
if [[ ! -f "$HERE/lock/intracranial_verwoert.txt" ]]; then
  if bash "$HERE/setup.sh" lock E10.1; then
    echo "[intracranial-lock-begin]"; cat "$HERE/lock/intracranial_verwoert.txt"; echo "[intracranial-lock-end]"
  else
    lock_ok=0
  fi
fi
if (( lock_ok )); then
  if bash "$HERE/setup.sh" data verwoert2022 && bash "$HERE/setup.sh" env E10.1 && bash "$HERE/setup.sh" prepare E10.1; then
    out="$SYNAPTEXT_RUNS/intracranial/_checks/verwoert_equivalence"
    rm -rf -- "${out:?}"
    PY="$SYNAPTEXT_ROOT/envs/intracranial_verwoert/bin/python"
    echo "[intracranial-equivalence-begin]"
    "$PY" -I "$HERE/verwoert_equivalence.py" --features "$SYNAPTEXT_DATA/verwoert2022/work/features" \
      --pristine "$SYNAPTEXT_ROOT/upstream/neuralinterfacinglab__SingleWordProductionDutch" \
      --patched "$SYNAPTEXT_ROOT/upstream/_patched/neuralinterfacinglab__SingleWordProductionDutch" \
      --out "$out" --python "$PY" --gpu 0 || rc=1
    echo "[intracranial-equivalence-end]"
  else
    az_log "intracranial: data, env or prepare of E10.1 failed"; rc=1
  fi
else
  az_log "intracranial: lock E10.1 failed"; rc=1
fi
az_log "intracranial: exit $rc"
exit "$rc"
