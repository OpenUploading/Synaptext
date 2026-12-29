#!/usr/bin/env bash
# Score the saved GLIM outputs of E2.1 and E2.6 again and write a new record for each, on one Azure ML node: for a change
# of glim_scores.py or of the metric a target row names. Nothing is trained or decoded: run_e21.py and run_e26.py run
# their CPU stage (--resume <run id>), and check_rewrite.py files what it wrote as a new record (`rescored_from`: the run
# id) and puts the run's own record back.
# The `glim` job's state holds both runs and the split table; it is mounted read-only (submit.sh, entry.sh; its path
# comes in as AZ_IN_glim), and the run folders are copied to the node, the checkpoints linked:
# az-input glim
# az-no-sync
# Node setup: the core env and `setup.sh env E2.1` (the GLIM env and clone, the sentence-embedding model).
#   AZ_TIMEOUT=7200 scripts/azure/submit.sh glim-rescore-$(git rev-parse --short HEAD) families/reading_eeg/azure_glim_rescore.sh
# The job log holds both new records between [record-begin] and [record-end] lines (entry.sh, at exit); per record a
# [counts] line from the saved samples.json (how many test pairs carry a sentiment or a relation label, from how many
# participants, datasets and tasks, and the batch sizes; no text); and the list of the values that changed. The job fails
# on a change that check_rewrite.py does not allow: of the scores, only the eight retrieval rows of `comparison` may
# move, to the per-batch value the records already hold (2026-12-28); p-values and nulls may change and are listed.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
cd "$REPO"
S="${AZ_IN_glim:?the glim job state is not mounted}"
R21=20261210T002926Z-e21
R26=20261210T044841Z-e26

az_core_env
mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup" "$SYNAPTEXT_DATA/zuco/derived/glim"
bash "$HERE/setup.sh" env E2.1
cp "$S/derived_glim/split_rows.json" "$S/derived_glim/counts.json" "$SYNAPTEXT_DATA/zuco/derived/glim/"
for r in "glim_e21/$R21" "glim_e26/$R26"; do
  d="$SYNAPTEXT_RUNS/reading_eeg/$r"
  mkdir -p "$d"
  rsync -r --exclude='*.ckpt' --exclude=train_logs-checkpoints --exclude='work_*' --exclude=train_work "$S/runs/reading_eeg/$r/" "$d/"
  if [[ -d "$S/runs/reading_eeg/$r/train_logs-checkpoints" ]]; then
    ln -s "$S/runs/reading_eeg/$r/train_logs-checkpoints" "$d/train_logs-checkpoints"
  fi
  rm -f "$d/scores.json"
done
mkdir -p "$SYNAPTEXT_ROOT/tmp/before"
cp "results/reading_eeg/glim_e21/$R21.json" "results/reading_eeg/glim_e26/$R26.json" "$SYNAPTEXT_ROOT/tmp/before/"
"$C" -m families.reading_eeg.run_e21 --device cpu --resume "$R21"
"$C" -m families.reading_eeg.run_e26 --device cpu --resume "$R26"
for r in "glim_e21/$R21" "glim_e26/$R26"; do
  "$C" -m families.reading_eeg.check_rewrite counts "$SYNAPTEXT_RUNS/reading_eeg/$r/test_eeg/samples.json"
done
"$C" -m families.reading_eeg.check_rewrite glim --before "$SYNAPTEXT_ROOT/tmp/before" --new-record \
  "results/reading_eeg/glim_e21/$R21.json" "results/reading_eeg/glim_e26/$R26.json"
