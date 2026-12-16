#!/usr/bin/env bash
# E10.2 on one Azure ML node (families/intracranial/SPEC.md §2b). Submit from a clean, pushed checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=21600 scripts/azure/submit.sh e102-<commit> families/intracranial/azure_e102.sh
#
# Node setup: the core env and the `synaptext` CLI, then `setup.sh data angrick2024`, `env E10.2` (the authors' code,
# ezmsg 3.1.0, LPCNet) and `prepare E10.2` (the authors' prepare_corpus.py). Then the pipeline
# (pipeline/pipelines/e102.toml): `synaptext run E10.2` on a card, which writes the record.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
export SYNAPTEXT_BIN="$BENCH" SYNAPTEXT_YES=1
cd "$REPO"

az_core_env
az_build_bench
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
bash "$HERE/setup.sh" data angrick2024
bash "$HERE/setup.sh" env E10.2
bash "$HERE/setup.sh" prepare E10.2

"$BENCH" check | tail -1
"$BENCH" pipeline check pipeline/pipelines/e102.toml
"$BENCH" pipeline run pipeline/pipelines/e102.toml
