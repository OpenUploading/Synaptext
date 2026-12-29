#!/usr/bin/env bash
# E5.4 and E5.5 on an Azure ML node: Tang 2023 time-point significance and the two shortcut controls,
# for the subjects whose E5.3 run state is on the state mount. Started by scripts/azure/entry.sh from the repo root.
# Submit under the name of the E5.3 job that holds the subject (entry.sh restores that job's $SYNAPTEXT_RUNS, with the
# fitted models, the decode and the scores), one subject per job:
#   E53_SUBJECTS=S2 scripts/azure/submit.sh e53-s2 families/semantic_fmri/azure_e54_e55.sh
#   E53_SUBJECTS=S3 scripts/azure/submit.sh e53    families/semantic_fmri/azure_e54_e55.sh
# (E53_SUBJECTS is one of the variables submit.sh hands to the job.) S1's E5.2 state is on the retired shared
# server, not here.
#
# The node starts empty, so the setup block is azure_e53.sh's (`setup.sh env`, the subject's data from Box and
# OpenNeuro with download.sh, `setup.sh prepare`). The stages then run in the Rust `synaptext` CLI, built here: `synaptext pipeline run pipeline/pipelines/e54_e55.toml`, which per subject runs
#   e54-<id>                      timepoints.py: CPU recompute from E5.3's saved decode and scores, no model, no GPU
#   e55-<id>-<control>-decode     run_controls.py --stage decode, shuffle and substitute side by side, one card each
#   e55-<id>-<control>-evaluate   run_controls.py --stage evaluate --null 200, after its decode, on the same card
#   e55-<id>-record               run_controls.py --stage record (CPU), both controls in one record
# Every stage is marked when it exits 0 and skipped after a preemption. E5.5 writes only under
# $SYNAPTEXT_RUNS/semantic_fmri/controls/<id>/, never into E5.3's dirs.
# E5X_ONLY=e54 runs E5.4 alone, again: pipeline/pipelines/e54.toml, after removing the selected subjects' e54-<id>
# markers (E5.4 is a recompute of minutes, rerun when timepoints.py changes). It is not one of the variables
# submit.sh hands over by default:
#   E53_SUBJECTS=S2 E5X_ONLY=e54 AZ_PASS="E53_SUBJECTS E5X_ONLY" scripts/azure/submit.sh e53-s2 <this script>
# E5X_ONLY=e55-seeds runs E5.5's exploratory seeds 1-3 (added after the pre-registered seed-0 result, which they do
# not change): pipeline/pipelines/e55_seeds.toml, both controls per seed, under controls/<id>/seed<k>/. Same
# submission, one subject per job; seed 0 and E5.4 are not run again.
# E5X_ONLY=e55-s1 runs E5.5 (seeds 0-3) and E5.4 for S1: pipeline/pipelines/e55_s1.toml. S1 has no E5.3
# state; submit under the name of the E5.6 S1 job, whose state holds S1's models (fitted on the GPU there). The job
# decodes and evaluates S1's wheretheressmoke on those models first (the controls' contrast and E5.4's input):
#   E53_SUBJECTS=S1 E5X_ONLY=e55-s1 AZ_PASS="E53_SUBJECTS E5X_ONLY" scripts/azure/submit.sh e56-s1 <this script>
# E5X_ONLY=e54-s1 runs E5.4 for S1 again on that job's saved decode and scores: it removes the e54-s1
# marker and runs e55_s1.toml, whose other stages are marked done in the e56-s1 state, so nothing is decoded:
#   E53_SUBJECTS=S1 E5X_ONLY=e54-s1 AZ_PASS="E53_SUBJECTS E5X_ONLY" scripts/azure/submit.sh e56-s1 <this script>
# On Azure ML, S1 runs only in these two modes: S1's E5.2 decode is on the retired shared server, and the
# e54/e54_e55 S1 stages record their decode as E5.2's (timepoints.py and run_controls.py, --source-experiment).
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
SUBJECTS=(${E53_SUBJECTS:?E53_SUBJECTS: the subject(s) whose E5.3 state this job restores, e.g. S2})
declare -A UTS=([S1]=UTS01 [S2]=UTS02 [S3]=UTS03)
export THREADS="${THREADS:-8}"       # host-side threads of each process; the node has 96 cores
log() { printf '[e5x %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

case "${E5X_ONLY:-}" in ""|e54|e55-seeds|e55-s1|e54-s1) ;; *) echo "E5X_ONLY: e54, e55-seeds, e55-s1 or e54-s1, got $E5X_ONLY" >&2; exit 2 ;; esac
s1_mode=false; [[ "${E5X_ONLY:-}" == e55-s1 || "${E5X_ONLY:-}" == e54-s1 ]] && s1_mode=true
if $s1_mode && [[ "${SUBJECTS[*]}" != S1 ]]; then echo "E5X_ONLY=$E5X_ONLY is for E53_SUBJECTS=S1 alone" >&2; exit 2; fi
if ! $s1_mode && [[ " ${SUBJECTS[*]} " == *" S1 "* ]]; then
  echo "S1 runs on Azure ML only with E5X_ONLY=e55-s1 or e54-s1 (its E5.2 decode is on the retired server)" >&2; exit 2; fi
for s in "${SUBJECTS[@]}"; do
  [[ -n "${UTS[$s]:-}" ]] || { echo "unknown subject $s" >&2; exit 2; }
  if $s1_mode; then
    for m in word_rate_model_speech.npz word_rate_model_auditory.npz encoding_model_perceived.npz; do
      [[ -f "$SYNAPTEXT_RUNS/semantic_fmri/models/$s/$m" ]] || {
        echo "no $m for $s in the restored state: submit under the name of the E5.6 S1 job (e56-s1)" >&2; exit 2; }
    done
    if [[ "${E5X_ONLY:-}" == e54-s1 ]]; then
      for d in scores results; do
        [[ -f "$SYNAPTEXT_RUNS/semantic_fmri/$d/$s/perceived_speech/wheretheressmoke.npz" ]] || {
          echo "no saved S1 $d in the restored state: run E5X_ONLY=e55-s1 under e56-s1 first" >&2; exit 2; }
      done
    fi
    continue
  fi
  [[ -f "$SYNAPTEXT_RUNS/semantic_fmri/scores/$s/perceived_speech/wheretheressmoke.npz" ]] || {
    echo "no E5.3 scores for $s in the restored state: submit under the name of the job that ran $s" >&2; exit 2; }
done

# --- setup: env, upstream, assets, data (as azure_e53.sh) -----------------------------------------------------------
bash "$HERE/setup.sh" env E5.4

pairs=""; for s in "${SUBJECTS[@]}"; do pairs+="$s:${UTS[$s]} "; done
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
log "downloading Box zips and OpenNeuro data for $pairs"
SUBJECTS="$pairs" JOBS=8 bash "$HERE/download.sh" 2>&1 | tee "$SYNAPTEXT_RUNS/_downloads/tang2023-e5x.log"
while read -r sum name; do
  grep -q "sha256 = \"$sum\"" "$REPO/pipeline/datasets/tang2023.toml" \
    || { echo "sha256 of $name ($sum) is not the one in pipeline/datasets/tang2023.toml" >&2; exit 1; }
  log "sha256 ok $name"
done < "$SYNAPTEXT_DATA/tang2023/zips/SHA256SUMS"
[[ -f "$SYNAPTEXT_DATA/tang2023/MANIFEST.tsv" ]] || { echo "download incomplete: no MANIFEST.tsv" >&2; exit 1; }

TANG_SUBJECTS="${SUBJECTS[*]}" bash "$HERE/setup.sh" prepare E5.4

# --- run: the stages are in pipeline/pipelines/e54_e55.toml (E5.4 alone: e54.toml; seeds 1-3: e55_seeds.toml)
pipe=e54_e55
case "${E5X_ONLY:-}" in
  e54)
    pipe=e54
    for s in "${SUBJECTS[@]}"; do rm -f "$SYNAPTEXT_RUNS/_azure/e54-$(echo "$s" | tr '[:upper:]' '[:lower:]').done"; done
    log "E5X_ONLY=e54: E5.4 runs again for ${SUBJECTS[*]}; E5.5 is not run" ;;
  e55-seeds)
    pipe=e55_seeds
    log "E5X_ONLY=e55-seeds: E5.5 exploratory seeds 1-3 for ${SUBJECTS[*]}; E5.4 and seed 0 are not run" ;;
  e55-s1)
    pipe=e55_s1
    log "E5X_ONLY=e55-s1: S1's uncontrolled decode, E5.4 and E5.5 seeds 0-3 on the E5.6 S1 models" ;;
  e54-s1)
    pipe=e55_s1
    rm -f "$SYNAPTEXT_RUNS/_azure/e54-s1.done"
    log "E5X_ONLY=e54-s1: E5.4 runs again for S1 on the saved decode on the E5.6 S1 models; nothing else is run" ;;
esac
# e54-s1 must change nothing the e56-s1 state already holds but the e54-s1 marker and a new timepoints record: the
# sha256 of every saved output (.npz, .json under semantic_fmri/) and of every record under results/ is logged
# before and after the run, and any file that changed or went is named.
snapshot() {
  { ( cd "$SYNAPTEXT_RUNS" && find semantic_fmri -type f \( -name '*.npz' -o -name '*.json' \) -print0 )
    ( cd "$REPO" && find results -type f -name '*.json' -print0 ); } | sort -z |
    while IFS= read -r -d '' f; do
      if [[ "$f" == results/* ]]; then (cd "$REPO" && sha256sum "$f"); else (cd "$SYNAPTEXT_RUNS" && sha256sum "$f"); fi
    done
}
if [[ "${E5X_ONLY:-}" == e54-s1 ]]; then
  snapshot > "$TMPDIR/e54-s1.before"
  log "state before e54-s1: $(wc -l < "$TMPDIR/e54-s1.before") files, digest $(sha256sum < "$TMPDIR/e54-s1.before" | cut -c1-64)"
  sed 's/^/[e5x sha256 before] /' "$TMPDIR/e54-s1.before"
fi
az_build_bench
cd "$REPO"
rc=0
E53_SUBJECTS="${SUBJECTS[*]}" "$BENCH" pipeline run "pipeline/pipelines/$pipe.toml" || rc=$?
if [[ "${E5X_ONLY:-}" == e54-s1 ]]; then
  snapshot > "$TMPDIR/e54-s1.after"
  changed=$(join -j 2 <(sort -k2 "$TMPDIR/e54-s1.before") <(sort -k2 "$TMPDIR/e54-s1.after") | awk '$2 != $3 {print $1}')
  gone=$(comm -23 <(awk '{print $2}' "$TMPDIR/e54-s1.before" | sort) <(awk '{print $2}' "$TMPDIR/e54-s1.after" | sort))
  new=$(comm -13 <(awk '{print $2}' "$TMPDIR/e54-s1.before" | sort) <(awk '{print $2}' "$TMPDIR/e54-s1.after" | sort))
  log "state after e54-s1: $(wc -l < "$TMPDIR/e54-s1.after") files; changed: ${changed:-none}; gone: ${gone:-none}; new: ${new:-none}"
  if [[ -n "$changed" || -n "$gone" ]]; then log "e54-s1 changed or removed saved outputs: see above"; rc=1; fi
fi
ls -la "$REPO"/results/semantic_fmri/tang2023_timepoints/ "$REPO"/results/semantic_fmri/tang2023_controls/ 2>/dev/null || true
exit "$rc"
