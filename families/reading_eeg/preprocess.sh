#!/usr/bin/env bash
# ZuCo Matlab files -> Wang's pickles, using the unmodified upstream converters (MikeWangWZHL/EEG-To-Text at the sha
# in upstream.lock): util/construct_dataset_mat_to_pickle_v1.py for ZuCo 1.0 task1-SR / task2-NR / task3-TSR, and
# util/construct_dataset_mat_to_pickle_v2.py for task2-NR-2.0 (ZuCo 2.0 task1 NR, 18 subjects; E2.3's NRv2).
# NeuSpeech's converter is the same code apart from paths, so one set of pickles serves both repos.
#
# The converters hard-code ~/datasets/ZuCo/<task>/Matlab_files (input) and ~/datasets/ZuCo/<task>/pickle
# (output), and load *every* file in Matlab_files (v2: every *NR.mat). We do not edit the clone. Instead it runs
# with HOME=$RE_ZUCO_HOME, a stand-in directory where
#   datasets/ZuCo/<task>/Matlab_files/  holds symlinks to only the results<SUBJ>_<TASK>.mat files (12 or 18)
#   datasets/ZuCo/<task>/pickle         is a symlink to $RE_DERIVED/<task>/pickle
# so outputs land in $SYNAPTEXT_DATA/zuco/derived/wang/<task>/pickle/<task>-dataset.pickle, never in the clone
# or the raw-data folders. Train/eval code later reads the same paths with the same HOME.
#
# Usage (any machine; families/reading_eeg/setup.sh prepare <experiment> runs it for the tasks an experiment needs;
# one task per process, 1 core each, nice 19; run at most two at once):
#   bash families/reading_eeg/preprocess.sh task1-SR [task2-NR task3-TSR task2-NR-2.0]
#   (no argument: the three ZuCo 1.0 tasks; task2-NR-2.0 needs $SYNAPTEXT_DATA/zuco/MANIFEST_zuco2.tsv)
#   nohup bash families/reading_eeg/preprocess.sh task2-NR > $SYNAPTEXT_RUNS/reading_eeg/_setup/preprocess_task2-NR.log 2>&1 &
# Then: python families/reading_eeg/split_audit.py ... (see its docstring).
#
# Test on an unfinished download: PARTIAL_OK=1 RE_DERIVED=<scratch dir> bash preprocess.sh task1-SR
# skips the MANIFEST/count checks and links only files whose size already equals the OSF listing.
# It refuses to write partial pickles to the default $RE_DERIVED.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/re_env.sh" wang
TASKS=("$@"); [ ${#TASKS[@]} -gt 0 ] || TASKS=(task1-SR task2-NR task3-TSR)
# task -> raw folder under $SYNAPTEXT_DATA/zuco, converter (+ args), subject count, manifest, OSF listing, file glob
task_conf () {
  case $1 in
    task1-SR|task2-NR|task3-TSR)   # ZuCo 1.0: 12 subjects per task (OSF listing)
      RAW_REL=ZuCo1/$1/Matlab_files; CONVERTER=$RE_WANG_SRC/util/construct_dataset_mat_to_pickle_v1.py
      CONV_ARGS=(-t "$1"); N_SUBJ=${N_SUBJECTS:-12}; GLOB='results*_*.mat'
      MANIFEST=$SYNAPTEXT_DATA/zuco/MANIFEST.tsv; LISTING=$SYNAPTEXT_DATA/zuco/.osf_listing.tsv ;;
    task2-NR-2.0)                  # ZuCo 2.0 task1 NR: 18 subjects (YMH has no file); v2 takes no -t
      RAW_REL=ZuCo2/task1-NR/Matlab_files; CONVERTER=$RE_WANG_SRC/util/construct_dataset_mat_to_pickle_v2.py
      CONV_ARGS=(); N_SUBJ=${N_SUBJECTS_V2:-18}; GLOB='results*_NR.mat'
      MANIFEST=$SYNAPTEXT_DATA/zuco/MANIFEST_zuco2.tsv; LISTING=$SYNAPTEXT_DATA/zuco/.osf_listing_zuco2.tsv ;;
    *) echo "ERROR: unknown task $1 (task1-SR task2-NR task3-TSR task2-NR-2.0)" >&2; exit 2 ;;
  esac
}
for t in "${TASKS[@]}"; do task_conf "$t"; done   # reject unknown tasks before any work

# the converter must come from the pinned, unedited clone
WANT=$(grep -v '^\s*#' "$HERE/upstream.lock" | awk '$2=="MikeWangWZHL__EEG-To-Text"{split($1,a,"@"); print a[2]}')
[ "$(git -C "$RE_WANG_SRC" rev-parse HEAD)" = "$WANT" ] || { echo "ERROR: $RE_WANG_SRC is not at $WANT" >&2; exit 1; }
git -C "$RE_WANG_SRC" diff --quiet HEAD || { echo "ERROR: $RE_WANG_SRC has local edits" >&2; exit 1; }

# inputs complete? The downloader writes MANIFEST.tsv when it is done; also check counts and sizes.
# LISTING (per corpus): path<TAB>size<TAB>md5<TAB>url, written by the downloader
complete_files () {   # (after task_conf) the results*.mat files whose size equals the OSF listing
  grep -P "^$RAW_REL/results" "$LISTING" | while IFS=$'\t' read -r rel size _; do
    f=$SYNAPTEXT_DATA/zuco/$rel
    if [ -f "$f" ] && [ "$(stat -c %s "$f")" = "$size" ]; then echo "$f"; fi
  done
}
if [ -n "${PARTIAL_OK:-}" ]; then
  [ "$RE_DERIVED" != "$RE_DERIVED_DEFAULT" ] || { echo "ERROR: PARTIAL_OK needs RE_DERIVED set to a scratch dir" >&2; exit 2; }
  echo "PARTIAL_OK: using only fully downloaded files; outputs go to $RE_DERIVED"
else
for t in "${TASKS[@]}"; do
  task_conf "$t"
  [ -f "$MANIFEST" ] || { echo "ERROR: $MANIFEST missing: download of $RAW_REL not finished" >&2; exit 2; }
  src=$SYNAPTEXT_DATA/zuco/$RAW_REL
  n=$(find "$src" -maxdepth 1 -name "$GLOB" | wc -l)
  [ "$n" -eq "$N_SUBJ" ] || { echo "ERROR: $src has $n $GLOB files, expected $N_SUBJ" >&2; exit 2; }
  if find "$src" -maxdepth 1 \( -name '*.part' -o -name '.*' -type f \) | grep -q .; then
    echo "ERROR: partial files in $src" >&2; exit 2
  fi
  if [ -f "$LISTING" ]; then
    grep -P "^$RAW_REL/results" "$LISTING" | while IFS=$'\t' read -r rel size _; do
      have=$(stat -c %s "$SYNAPTEXT_DATA/zuco/$rel")
      [ "$have" = "$size" ] || { echo "ERROR: $rel is $have bytes, OSF says $size" >&2; exit 2; }
    done
  fi
done
fi

mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup"
for t in "${TASKS[@]}"; do
  task_conf "$t"
  src=$SYNAPTEXT_DATA/zuco/$RAW_REL
  stand=$RE_ZUCO_HOME/datasets/ZuCo/$t
  out=$RE_DERIVED/$t/pickle
  mkdir -p "$stand/Matlab_files" "$out"
  find "$stand/Matlab_files" -maxdepth 1 -type l -delete     # only our own links; never the raw files
  if [ -n "${PARTIAL_OK:-}" ]; then
    complete_files "$t" | while read -r f; do ln -s "$f" "$stand/Matlab_files/"; done
  else
    for f in "$src"/$GLOB; do ln -s "$f" "$stand/Matlab_files/"; done
  fi
  ln -sfn "$out" "$stand/pickle"
  echo "== $(date -u +%FT%TZ) $t: $(ls "$stand/Matlab_files" | wc -l) files -> $out"
  p=$out/$t-dataset.pickle
  rm -f "$p" "$p.sha256"
  TIMEV=(); [ -x /usr/bin/time ] && TIMEV=(/usr/bin/time -v)   # GNU time's peak-memory line, where installed
  if ! ( cd "$RE_DERIVED/$t" && HOME=$RE_ZUCO_HOME OMP_NUM_THREADS=1 ${TIMEV[@]+"${TIMEV[@]}"} nice -n 19 \
           python "$CONVERTER" "${CONV_ARGS[@]+"${CONV_ARGS[@]}"}" ) 2>&1; then
    # the closing sanity print reads subject ZAB (v1) or YAC (v2); with PARTIAL_OK it may be absent
    if [ -n "${PARTIAL_OK:-}" ] && [ -s "$p" ]; then echo "WARN: converter exited non-zero after writing $p"
    else echo "ERROR: converter failed for $t" >&2; exit 1; fi
  fi
  ( cd "$out" && sha256sum "$(basename "$p")" > "$(basename "$p").sha256" )
  echo "== $(date -u +%FT%TZ) $t done: $(du -h "$p" | cut -f1) $(cut -d' ' -f1 "$p.sha256")"
done
