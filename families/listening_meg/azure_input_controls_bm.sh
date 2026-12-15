#!/usr/bin/env bash
# Input controls of E4.4 (MEG-MASC) and E4.6 (Brennan & Hale EEG) on an Azure ML node. Started by
# scripts/azure/entry.sh from the repo root; submit on the low-priority cluster with
#   AZ_SHM=256g AZ_SYNC_S=900 AZ_TIMEOUT=14400 scripts/azure/submit.sh input-controls-bm \
#     families/listening_meg/azure_input_controls_bm.sh
#
# Nothing trains. It reads two finished jobs' run states read-only ("# az-input" below; entry.sh hands their paths
# over as AZ_IN_brainmagick and AZ_IN_brennan_full_bd5ec30):
#   - E4.4, job sleepy_shelf_r16n58r25n, state folder brainmagick/: run 20261209T045755Z-all, and its
#     preprocessing cache runs/listening_meg/bm_cache;
#   - E4.6, job hungry_ear_8h11xsfbwp, state folder brennan-full-bd5ec30/: run 20261210T230736Z-all, and its
#     cache runs/listening_meg/bm_cache_brennan when the state has it (otherwise the prepare stage builds it).
# From each run, each seed's train.json, result.json and XP folder (checkpoint.th) are copied to the same paths here
# (run_input_controls.py restore). Each cache is copied to the local disk and linked into $SYNAPTEXT_RUNS, as azure_e45.sh
# does, so the state sync does not copy it again. Nothing is written to those states.
#
# Node setup as azure_e45.sh and azure_brennan.sh: envs core, the synaptext CLI and listening_meg_bm (`setup.sh env E4.4`
# and `env E4.6`), MEG-MASC from OSF (azure_megmasc.sh) and Brennan 2019 from NEMAR (`synaptext fetch brennan2019`, `setup.sh
# prepare E4.6`), each verified. Then `synaptext pipeline run pipeline/pipelines/input_controls_bm.toml`: the transforms'
# check, the unit tests, the restores, each study's prepare stage, one seed per card (real input first, the gate;
# then noise, zero, time_shuffle), and a CPU aggregate per experiment that writes
# results/listening_meg/brainmagick_{gwilliams,brennan}_input_controls/<run id>.json.
#
# Time (estimates from E4.5, job helpful_fly_tq6sgk7px2, and E4.6, job hungry_ear_8h11xsfbwp): about 1 h of setup
# (MEG-MASC 52 min, Brennan 11 min), then 4 evaluations per seed on 6 cards at once, about 5 min each for MEG-MASC:
# about 2 h in all; AZ_TIMEOUT=14400 (4 h). Preemption: stages are marked and skipped on a restart, and a control
# with result.json is not evaluated again.
# az-input brainmagick
# az-input brennan-full-bd5ec30
# az-progress listening_meg/brainmagick_*_input_controls/*/seed*/*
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
E46="${AZ_IN_brennan_full_bd5ec30:?the E4.6 run state is not mounted: submit with scripts/azure/submit.sh}"

# --- the states hold what this job needs: checked first, before any setup ----------------------------------------
for x in "$E44/runs/listening_meg/brainmagick_gwilliams/20261209T045755Z-all" \
         "$E46/runs/listening_meg/brainmagick_brennan/20261210T230736Z-all"; do
  n="$(find "$x" -path '*/dora/xps/*' -name checkpoint.th 2>/dev/null | wc -l)"
  az_log "$x: $n checkpoint.th"
  (( n == 3 )) || { az_log "input controls not started: expected 3 checkpoint.th under $x"; exit 1; }
done
[[ -f "$E44/runs/listening_meg/bm_cache/PREPARED.json" ]] || { az_log "the E4.4 state has no bm_cache"; exit 1; }
shm_gib="$(df -Pk /dev/shm | awk 'NR==2 {print int($2 / 1048576)}')"
az_log "/dev/shm: $shm_gib GiB (six evaluations with their DataLoader workers: submit with AZ_SHM=256g)"
(( shm_gib >= 200 )) || { az_log "input controls not started: /dev/shm is $shm_gib GiB"; exit 1; }

# --- envs (rebuilt on every node) ---------------------------------------------------------------------------------
az_core_env
az_build_bench
bash "$HERE/setup.sh" env E4.4
bash "$HERE/setup.sh" env E4.6
bash "$HERE/setup.sh" env E4.6 --check

# --- the measured runs' preprocessing caches, copied to the local disk and linked into $SYNAPTEXT_RUNS -------------------
link_cache() {   # <cache in the state> <name under runs/listening_meg>
  local src="$1" cache="$SYNAPTEXT_RUNS/listening_meg/$2" local_cache="$SYNAPTEXT_ROOT/cache/ic_$2"
  if [[ ! -d "$src" ]]; then az_log "no $src in the state: the prepare stage builds $cache"; return 0; fi
  if [[ ! -f "$local_cache/.copied" ]]; then
    az_log "copying $src to $local_cache"
    rm -rf "$local_cache.part" && cp -r "$src" "$local_cache.part" && touch "$local_cache.part/.copied" &&
      mv "$local_cache.part" "$local_cache"
  fi
  mkdir -p "$(dirname "$cache")"
  if [[ -e "$cache" && ! -L "$cache" ]]; then az_log "$cache exists and is not a link to a copied cache"; exit 1; fi
  ln -sfn "$local_cache" "$cache"
  az_log "cache: $cache links to $local_cache: $(du -sh "$local_cache" | cut -f1) in $(find "$local_cache" -type f | wc -l) files"
}
link_cache "$E44/runs/listening_meg/bm_cache" bm_cache
link_cache "$E46/runs/listening_meg/bm_cache_brennan" bm_cache_brennan

# --- data: MEG-MASC from OSF and Brennan 2019 from NEMAR, verified -------------------------------------------------
megmasc_data
mkdir -p "$SYNAPTEXT_RUNS/_downloads"   # made by megmasc_data too; said here, where this script writes to it
dl_log="$SYNAPTEXT_RUNS/_downloads/brennan2019.log"
"$BENCH" fetch brennan2019 > "$dl_log" 2>&1 || { tail -30 "$dl_log"; exit 1; }   # exits non-zero unless all ok
tail -4 "$dl_log"
bash "$HERE/setup.sh" prepare E4.6
bash "$HERE/setup.sh" prepare E4.6 --check

# --- transforms' check, tests, restores, prepare, one seed per card, the records ------------------------------------
"$BENCH" pipeline run pipeline/pipelines/input_controls_bm.toml
ls -la "$REPO/results/listening_meg/brainmagick_gwilliams_input_controls/" \
       "$REPO/results/listening_meg/brainmagick_brennan_input_controls/"
