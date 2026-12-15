#!/usr/bin/env bash
# Tang 2023 E5.3: export the per-window scores of S2 and S3 into results/,
# before any Tang re-run. The E5.3 run state is on the workspace blob store, which the account cannot read. This job
# mounts the states of the two E5.3 jobs read-only (submit.sh, entry.sh: nothing is restored from them or copied to
# them; their paths come in as AZ_IN_e53_s2 and AZ_IN_e53):
# az-input e53-s2
# az-input e53
# e53-s2 holds S2's E5.3 run, e53 holds S3's. The stages are in pipeline/pipelines/e53_export.toml: one CPU stage per
# subject, export_windows.py, which checks the score file against the E5.3 and E5.4 records and writes
# results/semantic_fmri/tang2023_decoder_<id>/units/<E5.3 run id>.windows.json. entry.sh prints new results files into
# the job log at exit, and scripts/azure/pull_results.sh takes them from there. The job needs the core env and the
# `synaptext` CLI only: no family env, no data, no GPU.
#   AZ_TIMEOUT=3600 scripts/azure/submit.sh e53-export families/semantic_fmri/azure_e53_export.sh
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
az_core_env
az_build_bench
cd "$REPO"
"$SYNAPTEXT_ROOT/bin/synaptext" pipeline run pipeline/pipelines/e53_export.toml
