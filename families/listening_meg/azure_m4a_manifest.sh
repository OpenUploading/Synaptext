#!/usr/bin/env bash
# Dev layer M4a, the manifest job, on one Azure ML node (docs/design/dev-layer.md section 6, M4a). Builds the split
# manifest of protocol libribrain-speech-ses12@1 from upstream's own window labels and prints it to the job log, from
# which it is committed with the protocol (the protocol pins its sha256, so the manifest exists before any dev run).
# Submit from a clean checkout of main with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=7200 scripts/azure/submit.sh m4a-manifest families/listening_meg/azure_m4a_manifest.sh
#
# Node setup, the family's own entry points (families/SETUP.md), as for E4.1:
#   envs     core, the Rust `synaptext` CLI, `setup.sh env E4.1` (the pnpl env; frozen-pnpl and libribrain-experiments with
#            their patches, staged in upstream/_patched/)
#   data     `synaptext fetch libribrain` (HF pnpl/LibriBrain at the pinned commit, sha256-checked)
# then `synaptext pipeline run pipeline/pipelines/dev_m4a_manifest.toml`: E4.1's config, the manifest from it, and the label
# store built back from the manifest (the check that every block's labels match). CPU only: no model is trained.
#
# Preemption: setup steps are idempotent and the pipeline skips marked stages.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"

az_core_env
az_build_bench
bash "$HERE/setup.sh" env E4.1
"$BENCH" fetch libribrain | tail -5
"$BENCH" list | sed -n '/^Datasets/,$p'

"$BENCH" pipeline check pipeline/pipelines/dev_m4a_manifest.toml
"$BENCH" pipeline run pipeline/pipelines/dev_m4a_manifest.toml
