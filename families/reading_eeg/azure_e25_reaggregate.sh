#!/usr/bin/env bash
# A new record of E2.5 from the saved outputs of its run, on one Azure ML node: for a change of what run_e25.py computes
# from them (2026-12-28: the drop on bleu1_nltk_bpe, the scorer of the comparison with Yin et al.). CPU only:
# no training, no decoding, no scoring, no data download; run_e25.py runs its CPU stage (--device cpu --resume <run id>),
# and check_rewrite.py files what it wrote as a new record (`rescored_from`: the run id) and puts the run's own back.
# The zuco job's state holds the run's directory and the split's pickles. It is mounted read-only (submit.sh, entry.sh;
# its path comes in as AZ_IN_zuco) and nothing is written to it: the run's directory is copied to the node without its
# checkpoints and its links, the pickles are linked.
# az-input zuco
# az-no-sync
# Node setup: the core env only. The per-seed scores, the NLTK ones included, are read from the files the run wrote.
#   AZ_TIMEOUT=3600 scripts/azure/submit.sh e25-reaggregate-$(git rev-parse --short HEAD) families/reading_eeg/azure_e25_reaggregate.sh
# The job log holds the new record between [record-begin] and [record-end] lines (entry.sh, at exit) and the list of the
# values that changed. scripts/azure/pull_results.sh <job> writes the record into the checkout. The job fails, with no new
# record, when a value other than the new fields and the comparison row changed (check_rewrite.py).
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
cd "$REPO"
S="${AZ_IN_zuco:?the zuco job state is not mounted}"
RUN=20261208T224706Z-e25
F="results/reading_eeg/disjoint_split_e25/$RUN.json"
SRC="$S/runs/reading_eeg/disjoint_split_e25/$RUN"
VIEW="$S/derived/wang_disjoint"
RAW="$SYNAPTEXT_RUNS/reading_eeg/disjoint_split_e25/$RUN"
SPLIT="$SYNAPTEXT_DATA/zuco/derived/wang_disjoint"

# Every output the CPU stage reads must be there: it would start upstream, or rebuild the split, for a missing one.
[[ -f "$F" ]] || { echo "no record $F in the checkout" >&2; exit 1; }
for d in "$SRC" "$VIEW"; do
  [[ -d "$d" ]] || { echo "not on the zuco state: $d" >&2; ls "$S" >&2 || true; exit 1; }
done
missing=0
need() { [[ -s "$1" ]] || { echo "missing on the zuco state: ${1#"$S"/}" >&2; missing=1; }; }
need "$VIEW/split_manifest.json"
for t in task1-SR task2-NR task3-TSR; do need "$VIEW/$t/pickle/$t-dataset.pickle"; done
for s in 312 1312 2312; do
  for m in "wang_BrainTranslator_s$s" "t5_T5Translator_EEG_s$s"; do
    need "$SRC/$m/train.done"; need "$SRC/$m/train.log"
  done
  for v in eeg noise zero shuffled; do
    for mode in tf ar; do need "$SRC/wang_BrainTranslator_s$s/eval_$v/bleu_nltk_bpe_$mode.json"; done
  done
done
(( missing == 0 )) || exit 1

az_core_env
mkdir -p "$RAW" "$SPLIT" "$SYNAPTEXT_ROOT/tmp/before"
rsync -r --exclude=/home --exclude='/*/checkpoints' "$SRC/" "$RAW/"
cp "$VIEW/split_manifest.json" "$SPLIT/"
for t in task1-SR task2-NR task3-TSR; do ln -s "$VIEW/$t" "$SPLIT/$t"; done
cp "$F" "$SYNAPTEXT_ROOT/tmp/before/"
"$C" -m families.reading_eeg.run_e25 --device cpu --resume "$RUN"
"$C" -m families.reading_eeg.check_rewrite e25 --before "$SYNAPTEXT_ROOT/tmp/before" --new-record "$F"
