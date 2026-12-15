#!/usr/bin/env bash
# E4.2 (LibriBrain phoneme classification) on an Azure ML node. Started by scripts/azure/entry.sh from
# the repo root; submit with
#   scripts/azure/submit.sh libribrain families/listening_meg/azure_libribrain.sh
#
# On the retired shared server the H5 files were links into another project's copy (E4.0). Here
# `synaptext fetch libribrain` downloads the same 186 files from HF pnpl/LibriBrain at the pinned commit
# (sha256-checked for the LFS files) straight into $SYNAPTEXT_DATA/libribrain and writes the manifest `synaptext run`
# gates on.
#
# On the retired shared server the three seeds trained side by side on one shared card (`--jobs 3`), about 9.5 h,
# because upstream's training step is CPU-bound in the main process (SPEC B1 note 8). The node has 8 cards of its own,
# so here each seed gets its own card and its own `synaptext run` (one bench job per card), all three under one run id
# ($SYNAPTEXT_RUNS/_azure/e42_run_id):
#   synaptext run E4.2 --gpu <k> --procs 1 --foreground -- --device cuda --resume <run_id> --seeds <k> --no-record
# (--procs 1 turns the experiment's --jobs 3 into --jobs 1), then the run module's CPU aggregate pass, which trains
# nothing: it reads the three seeds' saved results, draws the circular nulls in seed order as a single invocation
# does, and writes the one record. Same seeds (0, 1, 2), same held-out session (Sherlock1 ses-12), same metrics.
# These stages run as `synaptext pipeline run pipeline/pipelines/libribrain.toml`.
#
# Preemption: each finished seed is marked (e42-seed<k>) and skipped on a restart; a seed cut off mid-way trains again
# from epoch 0 (upstream has no epoch resume). The run id is fixed on the first attempt and kept with the run state.
# The marker `e42` means "E4.2's record is written": once it exists, none of the seeds runs again.
# E4.3 (MEG-XL) has its own step script: azure_megxl.sh.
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
# The pnpl env, the frozen-pnpl and libribrain-experiments clones with their patches (families/SETUP.md, the same on
# any machine). No site profile on Azure (SYNAPTEXT_SITE=azure): pypi.org, download.pytorch.org and uv's own Python builds.
bash "$HERE/setup.sh" env E4.2

"$BENCH" fetch libribrain | tail -5
tree="$SYNAPTEXT_DATA/libribrain"
mkdir -p "$tree/serialized"                       # the spelling the MEG-XL loader reads (build_libribrain_tree.py)
for d in "$tree"/Sherlock[1-7]; do ln -sfn "../$(basename "$d")" "$tree/serialized/$(basename "$d")"; done
"$BENCH" list | sed -n '/^Datasets/,$p'

"$BENCH" pipeline run pipeline/pipelines/libribrain.toml
ls -la "$REPO/results/listening_meg/libribrain_phoneme/"
