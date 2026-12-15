#!/usr/bin/env bash
# E4.5, brainmagick side (the controls of E4.4) on an Azure ML node. Started by
# scripts/azure/entry.sh from the repo root; submit on the low-priority cluster with
#   AZ_SHM=512g AZ_SYNC_S=900 AZ_TIMEOUT=43200 scripts/azure/submit.sh e45-brainmagick-r4 families/listening_meg/azure_e45.sh
# (a fresh state name for each attempt, so no earlier attempt's checkpoints are resumed: r1, job frosty_dress_7st7893w5w,
# stopped when the held-out folds had no MEG scaler for the held recordings; r2, job cool_pen_bgybzk05v8, when they
# ran out of the 18 GiB CUDA memory cap at a test pass, pipeline/experiments.toml E4.5 now caps at 40 GiB; r3, job
# silly_angle_ps1lf9qy5j, stopped at the data gate before any training, E4.5 listed a dataset the node does not hold.)
#
# It reads E4.4's run state (job sleepy_shelf_r16n58r25n, state folder brainmagick/) read-only
# ("# az-input brainmagick" below; entry.sh hands its path over as AZ_IN_brainmagick), for two things only:
#   - E4.4's saved evaluation of each seed (probs_segment.pth, vocab_segment.pth, metadata.csv, acc.csv), which
#     run_e45_brainmagick re-scores without the model (100-permutation null at test, candidate-set sizes, per
#     participant), and
#   - E4.4's preprocessing cache (runs/listening_meg/bm_cache, 23 GB), copied to the node's local disk so the five
#     trainings start from the same preprocessed MEG and wav2vec features as E4.4. It is linked into $SYNAPTEXT_RUNS
#     (the state sync copies files, not links), so it is not copied again into this job's state.
# Nothing is written to E4.4's state.
#
# Node setup as azure_brainmagick.sh: envs core, the synaptext CLI and listening_meg_bm (`setup.sh env E4.4`, which now
# applies patches/brainmagick_03_e45_controls.diff with the rest of the series), MEG-MASC from OSF, verified
# (azure_megmasc.sh). Then `synaptext pipeline run pipeline/pipelines/e45_brainmagick.toml`: the patch check, E4.4's
# seeds re-scored, E4.4's prepare stage on the restored cache, the five controls (run_brainmagick.VARIANTS) on one
# card each, and the CPU aggregate that writes the record.
#
# /dev/shm: five trainings with 5 DataLoader workers each (three E4.4 seeds ran out of 64 GiB): AZ_SHM=512g.
# Time: E4.4's seeds trained in 4h14m-4h37m three at a time, so about 5 h for the trainings and 1 h of setup;
# AZ_TIMEOUT=43200 (12 h). Preemption: as azure_brainmagick.sh (stages are marked and skipped on a restart; a variant
# with train.json or result.json is not trained or evaluated again).
# az-input brainmagick
# az-progress listening_meg/brainmagick_gwilliams_controls/*/*/seed*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
# shellcheck source=azure_megmasc.sh
source "$HERE/azure_megmasc.sh"
cd "$REPO"
E44="${AZ_IN_brainmagick:?the E4.4 run state is not mounted: submit with scripts/azure/submit.sh}"

# --- E4.4's run state: what this job reads from it --------------------------------------------------------------
shm_gib="$(df -Pk /dev/shm | awk 'NR==2 {print int($2 / 1048576)}')"
az_log "/dev/shm: $shm_gib GiB (five brainmagick trainings: submit with AZ_SHM=512g)"
(( shm_gib >= 400 )) || { az_log "E4.5 not started: /dev/shm is $shm_gib GiB"; exit 1; }
src_cache="$E44/runs/listening_meg/bm_cache"
[[ -f "$src_cache/PREPARED.json" ]] || { az_log "the E4.4 state has no $src_cache/PREPARED.json"; exit 1; }
az_log "E4.4 evaluation outputs in its state:"
find "$E44/runs/listening_meg/brainmagick_gwilliams" -path '*/eval/signatures/*' -name 'probs_segment.pth' \
  -exec ls -la {} + 2>/dev/null | sed 's/^/  /'

# --- envs (rebuilt on every node) ---------------------------------------------------------------------------------
az_core_env
az_build_bench
bash "$HERE/setup.sh" env E4.4

# --- E4.4's preprocessing cache, copied to the local disk and linked into $SYNAPTEXT_RUNS -------------------------------
cache="$SYNAPTEXT_RUNS/listening_meg/bm_cache"
local_cache="$SYNAPTEXT_ROOT/cache/e44_bm_cache"
if [[ ! -f "$local_cache/PREPARED.json" ]]; then
  az_log "copying the E4.4 preprocessing cache to $local_cache"
  rm -rf "$local_cache.part" && cp -r "$src_cache" "$local_cache.part" && mv "$local_cache.part" "$local_cache"
fi
mkdir -p "$(dirname "$cache")"
if [[ -e "$cache" && ! -L "$cache" ]]; then az_log "$cache exists and is not the link to the E4.4 cache"; exit 1; fi
ln -sfn "$local_cache" "$cache"
size="$(du -sh "$local_cache" | cut -f1)"
files="$(find "$local_cache" -type f | wc -l)"
az_log "cache: $cache links to $local_cache: $size in $files files"

# --- data: MEG-MASC from OSF, verified, plus brainmagick's markers (azure_megmasc.sh) -----------------------------
megmasc_data

# --- patch check, E4.4 re-scored, prepare, five controls on a card each, aggregate ---------------------------------
"$BENCH" pipeline run pipeline/pipelines/e45_brainmagick.toml
ls -la "$REPO/results/listening_meg/brainmagick_gwilliams_controls/"
