#!/usr/bin/env bash
# Patch 0006's tests on an Azure ML node, without E5.3's data or fits: `setup.sh env E5.3` (the pristine clone and
# envs/tang2023), then the one stage of pipeline/pipelines/e53_ridge_test.toml, E5.3's `e53-ridge-gpu-test`. Its
# CUDA test runs ridge_equiv.py through run_gpu.sh on the stage's card. Submit from a clean checkout:
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=7200 scripts/azure/submit.sh ridge-test-<sha7> families/semantic_fmri/azure_ridge_test.sh
# The log carries one `RIDGE_EQUIV {json}` line per device (cpu, cuda), with the checks and the digests of the torch
# outputs, so two commits' runs can be compared exactly.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
bash "$HERE/setup.sh" env E5.3
az_build_bench
cd "$REPO"
"$SYNAPTEXT_ROOT/bin/synaptext" pipeline run pipeline/pipelines/e53_ridge_test.toml
