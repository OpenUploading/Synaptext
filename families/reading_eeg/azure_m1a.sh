#!/usr/bin/env bash
# Dev layer M1a on one Azure ML node (docs/design/dev-layer.md section 6). Started by scripts/azure/entry.sh from
# the repo root; submit from a clean checkout of main with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=28800 scripts/azure/submit.sh m1a families/reading_eeg/azure_m1a.sh
#
# Node setup, the family's own entry points (families/SETUP.md), as `synaptext measure` uses them:
#   envs     core, the Rust `synaptext` CLI, `setup.sh env E2.5` (the Wang env, the pinned Wang clone, the weights)
#   data     `setup.sh data zuco1` (ZuCo 1.0 from the HF mirror where it equals OSF, md5 checked, the manifest the
#            data gate reads); the protocol's only dataset
#   view     `setup.sh prepare E2.5` (Wang's pickles of task1-SR, task2-NR, task3-TSR), then make_disjoint_split.py:
#            E2.5's sentence-disjoint view, from which the protocol's manifest was built (dev/units.py)
# then `synaptext pipeline run pipeline/pipelines/dev_m1a.toml`: the M1 sequence (dev new --fork, train and test of the
# anchor and the empty-delta variant, compare on val and test, the evidence printed to the log).
#
# Preemption: every setup step is idempotent (setup.sh skips what is done; the view is rebuilt from the pickles), the
# pipeline skips marked stages, and `synaptext train --run-id` continues a run whose seeds partly finished.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
export SYNAPTEXT_BIN="$BENCH"
cd "$REPO"

# --- envs and weights ----------------------------------------------------------------------------------------------
az_core_env
az_build_bench
[[ -x /usr/bin/time ]] || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq time; }   # preprocess.sh
SYNAPTEXT_YES=1 bash "$HERE/setup.sh" env E2.5

# --- data and the protocol's view ------------------------------------------------------------------------------------
SYNAPTEXT_YES=1 bash "$HERE/setup.sh" data zuco1
RE_PREP_JOBS=3 bash "$HERE/setup.sh" prepare E2.5
source "$HERE/re_env.sh"
bash -c "source '$HERE/re_env.sh' wang && python '$HERE/make_disjoint_split.py' --pickle-root '$RE_DERIVED' --out-root '$SYNAPTEXT_DATA/zuco/derived/wang_disjoint'"

# --- the M1 sequence -------------------------------------------------------------------------------------------------
"$BENCH" pipeline check pipeline/pipelines/dev_m1a.toml
"$BENCH" pipeline run pipeline/pipelines/dev_m1a.toml
