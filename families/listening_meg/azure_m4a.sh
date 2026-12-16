#!/usr/bin/env bash
# Dev layer M4a on one Azure ML node (docs/design/dev-layer.md section 6, M4a): `libribrain_speech` under
# `libribrain-speech-ses12@1`, the whole M4 sequence once. Started by scripts/azure/entry.sh from the repo root;
# submit from a clean checkout of main with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=10800 scripts/azure/submit.sh m4a families/listening_meg/azure_m4a.sh
#
# Node setup, the family's own entry points (families/SETUP.md), as for E4.1:
#   envs     core, the Rust `synaptext` CLI, `setup.sh env E4.1` (the pnpl env; frozen-pnpl and libribrain-experiments: the
#            pristine clones, which `synaptext dev new --fork` archives, and the patched worktrees E4.1 runs and the anchor runs)
#   data     `synaptext fetch libribrain` (HF pnpl/LibriBrain at the pinned commit, sha256-checked)
# then `synaptext pipeline run pipeline/pipelines/dev_m4a.toml`: dev new --fork, train and test of the anchor and the
# empty-delta variant (3 seeds each, one card per seed), compare on val and test, the evidence printed to the log.
#
# Preemption: setup steps are idempotent, the pipeline skips marked stages, and `synaptext train --run-id` continues a run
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

"$BENCH" pipeline check pipeline/pipelines/dev_m4a.toml
"$BENCH" pipeline run pipeline/pipelines/dev_m4a.toml
