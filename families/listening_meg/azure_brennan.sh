#!/usr/bin/env bash
# E4.6 (brainmagick segment retrieval on Brennan & Hale 2019 EEG from NEMAR nm000180, 3 seeds) on an Azure
# ML node. Started by scripts/azure/entry.sh from the repo root; submit with
#   AZ_SYNC_S=900 scripts/azure/submit.sh brennan families/listening_meg/azure_brennan.sh
#
# What azure_brainmagick.sh does for E4.4, for Brennan 2019:
#   envs     core, the Rust `synaptext` CLI, listening_meg_bm (`setup.sh env E4.6`: brainmagick@1aa77d2 with its patch
#            series, patches/series: emulate_gpus, then 02_brennan_nemar, checked against the pinned commit plus the
#            series; wav2vec 2.0), from the official sources (families/lib/workspace.sh's defaults). The step applies
#            no patch itself.
#   data     `synaptext fetch brennan2019` (152 files, 2.89 GB, each checked against its size and sha256), then
#            `setup.sh prepare E4.6`: check_brennan.py writes $SYNAPTEXT_DATA/brennan2019/check.json, with every recording
#            left out and its reason (among them any whose proc file is not Deep Blue v1's in what brainmagick reads),
#            and stops the job if a recording fails; brainmagick's download/ layout links
#            the recordings the check keeps; `setup.sh prepare E4.6 --check` then confirms the layout.
# and then runs `synaptext pipeline run pipeline/pipelines/brennan.toml`: run_brainmagick --study brennan2019
# --stage prepare on CPU (download_only=true: preprocessing and wav2vec features into
# $SYNAPTEXT_RUNS/listening_meg/bm_cache_brennan; trains nothing), the three seeds of the paper grid (2036, 2037, 2038) at
# once, one card and one `synaptext run E4.6` each under one run id, and last the CPU aggregate pass that writes the one
# record. Preemption: as azure_brainmagick.sh (stages are marked and skipped on a restart; a seed with train.json or
# result.json is not trained or evaluated again; the run id is kept with the run state).
# Cards: the pipeline takes them from SYNAPTEXT_GPU_APPROVED (entry.sh: all eight unless set before).
# az-progress listening_meg/brainmagick_brennan/*/seed*
#
# Smoke (BRENNAN_SMOKE=1): the same envs, data and checks, then
# `synaptext pipeline run pipeline/pipelines/brennan_smoke.toml` instead: the fetched files, the layout and the data block
# the record would carry; every used recording loaded by brainmagick's own study class through patch 02; seed 2036
# trained on 2 recordings for 1 epoch and evaluated with --no-record (no record; its numbers are not results). Submit
# it under its own name and state, with a 3 h limit:
#   AZ_PASS="AZ_SYNC_S BRENNAN_SMOKE" BRENNAN_SMOKE=1 AZ_TIMEOUT=10800 AZ_CLUSTER=a100x8-lp \
#     scripts/azure/submit.sh brennan-smoke-<n> families/listening_meg/azure_brennan.sh
#
# E4.6 trained again with its input controls (argument `controls`): the same envs, data and checks, then
# `synaptext pipeline run pipeline/pipelines/input_controls_e46_retrain.toml`: the three seeds trained and E4.6's record
# written as above, then on the same host each seed's recording order recovered, the real input re-evaluated against
# that record (the gate of run_input_controls.py, unchanged) and noise, zero and time_shuffle evaluated; writes
# results/listening_meg/brainmagick_brennan/ and brainmagick_brennan_input_controls/. Submit under a name of its own:
#   AZ_SHM=128g AZ_SYNC_S=900 AZ_TIMEOUT=21600 AZ_CLUSTER=a100x8-lp \
#     scripts/azure/submit.sh e46-retrain-controls families/listening_meg/azure_brennan.sh controls
# Time (estimates, not measured): setup about 20 min; training about 45 min per seed, three at once (the record
# 20261210T230736Z-all: wall_secs 2705); the order recovery about 20 min per seed and 4 evaluations of under 1 min:
# about 2.5 h in all; AZ_TIMEOUT=21600 (6 h) leaves room for one preemption.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"

# --- envs (rebuilt on every node) ---------------------------------------------------------------------------------
az_core_env
az_build_bench
bash "$HERE/setup.sh" env E4.6
bash "$HERE/setup.sh" env E4.6 --check

# --- data: NEMAR nm000180 (+ Deep Blue's CSV), verified; the check and brainmagick's layout ---------------------------
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
dl_log="$SYNAPTEXT_RUNS/_downloads/brennan2019.log"
"$BENCH" fetch brennan2019 > "$dl_log" 2>&1 || { tail -30 "$dl_log"; exit 1; }   # exits non-zero unless all ok
tail -4 "$dl_log"
bash "$HERE/setup.sh" prepare E4.6
bash "$HERE/setup.sh" prepare E4.6 --check

# --- prepare (CPU, once), one seed per card (2036, 2037, 2038 = bm/grids/nmi/main_table.py), aggregate; or the smoke --
PIPELINE=brennan; [[ "${BRENNAN_SMOKE:-}" == 1 ]] && PIPELINE=brennan_smoke
case "${1:-}" in
  "") ;;
  controls) [[ "${BRENNAN_SMOKE:-}" == 1 ]] && { az_log "controls and BRENNAN_SMOKE=1 do not go together"; exit 1; }
            shm_gib="$(df -Pk /dev/shm | awk 'NR==2 {print int($2 / 1048576)}')"
            az_log "/dev/shm: $shm_gib GiB (three seeds with their DataLoader workers: submit with AZ_SHM=128g)"
            (( shm_gib >= 100 )) || { az_log "controls not started: /dev/shm is $shm_gib GiB"; exit 1; }
            PIPELINE=input_controls_e46_retrain ;;
  *) az_log "unknown argument ${1}: none, or controls"; exit 1 ;;
esac
"$BENCH" pipeline run "pipeline/pipelines/$PIPELINE.toml"
