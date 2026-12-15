#!/usr/bin/env bash
# E4.1 trained again, and the input controls of E4.1 and E4.2 (LibriBrain), on an Azure ML node. Started
# by scripts/azure/entry.sh from the repo root; submit on the low-priority cluster with
#   AZ_SYNC_S=900 AZ_TIMEOUT=10800 scripts/azure/submit.sh input-controls-libribrain \
#     families/listening_meg/azure_input_controls_libribrain.sh
#
# E4.2's saved models come from its run's state, read-only ("# az-input libribrain": job sweet_piano_7wqw9yk5cj,
# state folder libribrain/, run 20261208T205515Z-phoneme): each seed's config.yaml, checkpoints/, results/ and
# train.json are copied to the same paths here (run_input_controls.py restore). E4.1 ran on the shared server, whose
# saved models are not on Azure, so E4.1 is trained again here, three seeds on three cards as E4.2 was
# (azure_libribrain.sh), and its new record is what its controls compare with.
#
# Node setup as azure_libribrain.sh: envs core, the synaptext CLI and listening_meg_pnpl (`setup.sh env E4.2`), LibriBrain
# from HF at the pinned commit (`synaptext fetch libribrain`, 59.7 GB). Then `synaptext pipeline run
# pipeline/pipelines/input_controls_libribrain.toml`: the transforms' check, the unit tests, E4.1's seeds and its
# record, E4.2's restore, one seed per card for each (real input first, the gate; then noise, zero, time_shuffle),
# and a CPU aggregate per experiment that writes results/listening_meg/libribrain_{speech,phoneme}_input_controls/.
#
# Time: the fetch about 20-30 min; E4.1's seeds 13.4 min each on a shared card (measured on the server; here at once
# on three cards); 4 evaluations per seed, estimated at most 15 min each (not measured): about 1.5-2 h;
# AZ_TIMEOUT=10800 (3 h). Preemption: stages are marked and skipped on a restart; a control with result.json is not
# evaluated again; an E4.1 seed cut off mid-way trains again from epoch 0 (run_libribrain.py).
# az-input libribrain
# az-progress listening_meg/libribrain_*_input_controls/*/seed*/*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"
E42="${AZ_IN_libribrain:?the E4.2 run state is not mounted: submit with scripts/azure/submit.sh}"

# --- the state holds E4.2's checkpoints: checked first, before any setup ------------------------------------------
# Each seed's checkpoint is the one hpo.py tested, as its log names it: the state sync only copies, so checkpoints/
# also keeps the best checkpoints Lightning replaced (19 for the three seeds; run_input_controls.tested_checkpoint).
x="$E42/runs/listening_meg/libribrain_phoneme/20261208T205515Z-phoneme"
for k in 0 1 2; do
  s="$x/seed$k"
  n="$(find "$s/checkpoints" -name 'best-*.ckpt' 2>/dev/null | wc -l)"
  ck="$(grep -ao 'Debug message: loading:[[:space:]]*[^[:space:]]*\.ckpt' "$s/log" 2>/dev/null | sed 's/.*loading:[[:space:]]*//' | sort -u || true)"
  az_log "$s: $n best-*.ckpt; hpo.py tested ${ck:-none named in its log}"
  [[ -n "$ck" && "$ck" != *$'\n'* && -f "$s/checkpoints/$(basename "$ck")" ]] || {
    az_log "input controls not started: seed $k's log names no single checkpoint that is in $s/checkpoints"; exit 1; }
done

# --- envs and data (as azure_libribrain.sh) -----------------------------------------------------------------------
az_core_env
az_build_bench
bash "$HERE/setup.sh" env E4.2
"$BENCH" fetch libribrain | tail -5
tree="$SYNAPTEXT_DATA/libribrain"
mkdir -p "$tree/serialized"                       # the spelling the MEG-XL loader reads (build_libribrain_tree.py)
for d in "$tree"/Sherlock[1-7]; do ln -sfn "../$(basename "$d")" "$tree/serialized/$(basename "$d")"; done
"$BENCH" list | sed -n '/^Datasets/,$p'

# --- transforms' check, tests, E4.1 trained, E4.2 restored, one seed per card, the records -------------------------
"$BENCH" pipeline run pipeline/pipelines/input_controls_libribrain.toml
ls -la "$REPO/results/listening_meg/libribrain_speech/" "$REPO/results/listening_meg/libribrain_speech_input_controls/" \
       "$REPO/results/listening_meg/libribrain_phoneme_input_controls/"
