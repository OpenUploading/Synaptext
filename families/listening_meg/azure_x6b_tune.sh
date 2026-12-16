#!/usr/bin/env bash
# X6b on one Azure ML node (docs/design/dev-layer.md 3.9): a real `synaptext tune` on `libribrain_speech` under
# `libribrain-speech-ses12@1`. It covers the whole path from the search to test: two learning rates at seed 0 on val,
# then the chosen config at the card's seeds, its preregistration, test of both arms, compare and submit. Started by
# scripts/azure/entry.sh from the repo root; submit from a clean checkout of main with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=5400 scripts/azure/submit.sh x6b-tune families/listening_meg/azure_x6b_tune.sh
#
# Node setup as for M4a (azure_m4a.sh): the core env, the Rust `synaptext` CLI, `setup.sh env E4.1` and
# `synaptext fetch libribrain`. Then `synaptext pipeline run pipeline/pipelines/x6b_tune.toml`.
#
# Preemption: setup steps are idempotent, and the pipeline skips stages marked done. `synaptext tune run` skips trials
# that have a val record, and a restarted trial keeps its single ledger line. `synaptext train --run-id` continues a run
# whose seeds partly finished.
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
bash "$HERE/setup.sh" env E4.1
"$BENCH" fetch libribrain | tail -5
"$BENCH" list | sed -n '/^Datasets/,$p'

"$BENCH" pipeline check pipeline/pipelines/x6b_tune.toml
"$BENCH" pipeline run pipeline/pipelines/x6b_tune.toml
