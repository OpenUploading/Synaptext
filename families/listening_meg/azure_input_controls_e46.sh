#!/usr/bin/env bash
# Input controls of E4.6 (Brennan & Hale EEG) with each seed's recording order recovered, on an Azure ML node.
# Started by scripts/azure/entry.sh from the repo root; submit on the low-priority cluster with
#   AZ_SHM=128g AZ_SYNC_S=900 AZ_TIMEOUT=7200 scripts/azure/submit.sh input-controls-e46 \
#     families/listening_meg/azure_input_controls_e46.sh
#
# Nothing trains. It reads the E4.6 job's run state read-only ("# az-input" below, as AZ_IN_brennan_full_bd5ec30):
# job hungry_ear_8h11xsfbwp, state folder brennan-full-bd5ec30/, run 20261210T230736Z-all and its cache
# runs/listening_meg/bm_cache_brennan. Each seed's train.json, result.json and XP folder (checkpoint.th) are copied to
# the same paths here; the cache is copied to the local disk and linked into $SYNAPTEXT_RUNS. Nothing is written to it.
#
# Why the order: brainmagick numbers Brennan's recordings in the node's directory order, and the checkpoint's
# per-recording scalers are keyed by that number, so job frosty_yam_7fy8hl4d1p's re-evaluation on another node scaled
# each recording with another one's statistics. Each seed first recovers the training node's order from its
# checkpoint (bm_launch.py recording-order: the scalers fitted again here, matched to the checkpoint's), and every
# evaluation maps the recording index to it before ScaleReject. The real-input gate is unchanged.
#
# Node setup as azure_brennan.sh: envs core, the synaptext CLI and listening_meg_bm (`setup.sh env E4.6`), Brennan 2019 from
# NEMAR (`synaptext fetch brennan2019`, `setup.sh prepare E4.6`), verified. Then `synaptext pipeline run
# pipeline/pipelines/input_controls_e46.toml`, which writes results/listening_meg/brainmagick_brennan_input_controls/.
#
# Time (estimates, not measured): setup about 20 min (envs, Brennan 11 min in job hungry_ear_8h11xsfbwp, cache 1.2 GB);
# the scaler fit about 20 min per seed (31 recordings at about 37 s each in that job's training), three seeds at once;
# 4 evaluations per seed of under 1 min each: about 1 h in all; AZ_TIMEOUT=7200 (2 h). Preemption: stages are marked
# and skipped on a restart; a recovered order and a control with result.json are not computed again.
# With the argument `repeat` (a diagnostic for that scaler mismatch, submitted under its own name):
#   AZ_SHM=128g AZ_SYNC_S=900 AZ_TIMEOUT=1800 scripts/azure/submit.sh input-controls-e46-repeat \
#     families/listening_meg/azure_input_controls_e46.sh repeat
# the same setup, then pipeline/pipelines/input_controls_e46_repeat.toml: the real input of two seeds evaluated twice
# each, no control, no record.
# az-input brennan-full-bd5ec30
# az-progress listening_meg/brainmagick_brennan_input_controls/*/seed*/*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"
E46="${AZ_IN_brennan_full_bd5ec30:?the E4.6 run state is not mounted: submit with scripts/azure/submit.sh}"

# --- the states hold what this job needs: checked first, before any setup ----------------------------------------
for x in "$E46/runs/listening_meg/brainmagick_brennan/20261210T230736Z-all"; do
  n="$(find "$x" -path '*/dora/xps/*' -name checkpoint.th 2>/dev/null | wc -l)"
  az_log "$x: $n checkpoint.th"
  (( n == 3 )) || { az_log "input controls not started: expected 3 checkpoint.th under $x"; exit 1; }
done
shm_gib="$(df -Pk /dev/shm | awk 'NR==2 {print int($2 / 1048576)}')"
az_log "/dev/shm: $shm_gib GiB (three seeds with their DataLoader workers: submit with AZ_SHM=128g)"
(( shm_gib >= 100 )) || { az_log "input controls not started: /dev/shm is $shm_gib GiB"; exit 1; }

# --- envs (rebuilt on every node) ---------------------------------------------------------------------------------
az_core_env
az_build_bench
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
link_cache "$E46/runs/listening_meg/bm_cache_brennan" bm_cache_brennan

# --- data: Brennan 2019 from NEMAR, verified ------------------------------------------------------------------------
mkdir -p "$SYNAPTEXT_RUNS/_downloads"   # a fresh node has none (job goofy_steelpan_ppgd01h012)
dl_log="$SYNAPTEXT_RUNS/_downloads/brennan2019.log"
"$BENCH" fetch brennan2019 > "$dl_log" 2>&1 || { tail -30 "$dl_log"; exit 1; }   # exits non-zero unless all ok
tail -4 "$dl_log"
bash "$HERE/setup.sh" prepare E4.6
bash "$HERE/setup.sh" prepare E4.6 --check

# --- transforms' check, tests, restore, prepare, order recovery and controls per seed, the record ------------------
case "${1:-}" in
  "") "$BENCH" pipeline run pipeline/pipelines/input_controls_e46.toml
      ls -la "$REPO/results/listening_meg/brainmagick_brennan_input_controls/" ;;
  repeat) "$BENCH" pipeline run pipeline/pipelines/input_controls_e46_repeat.toml ;;
  *) az_log "unknown argument ${1}: none, or repeat"; exit 1 ;;
esac
