#!/usr/bin/env bash
# E5.2 / E5.3 / E5.6 decoding stages for one subject on one GPU card, after its encoding and word-rate models exist:
#   decode    run_decoder.py (beam 200) on $EXP/$TASK (default perceived_speech/wheretheressmoke) -> $R/results/<ID>/...
#   evaluate  evaluate_predictions.py --null $NULL (default 200; 20 s windows, nulls kept, patch 0003) -> $R/scores/<ID>/...
#   record    record_tang2023.py (CPU): story scores, nulls, FDR, windows, comparison -> results/semantic_fmri/
# Each GPU stage goes through run_gpu.sh (synaptext.gpu gate, reservation notes, memory cap) and is gated again right
# before it starts; a refused card stops the chain (exit 4), it never waits. Under `synaptext run` (run_tang2023.py)
# bench has gated and noted the card already, and run_gpu.sh only checks that <card> is the one bench granted.
#
#   bash run_decode.sh <ID> <card> [decode|evaluate|record|all]   (default all; run under setsid nohup)
# Run dirs: $R/decode_<ID>_<TASK>, $R/evaluate_<ID>_<TASK> ($R = $SYNAPTEXT_RUNS/semantic_fmri).
# PEAK_MIB is the declared GPU peak (default 4096: E5.2 peaked at 1.7 GiB, see the note in pipeline/experiments.toml);
# RUN_ID (default <UTC>-<id>) names the record; RECORD_NOTE, if set, goes into the record's "notes" verbatim
# (record_tang2023.py --note).
# E5.6 (SPEC.md section 9): REFS, if set, is the space-separated list of references evaluate_predictions.py scores
# against (--references; default: the task's own transcript), METRICS the metrics (--metrics; default all four).
# imagined_speech also needs encoding_model_imagined.npz (run_models.sh em-imagined). The record stage is
# record_tang2023.py, for perceived_speech/wheretheressmoke (Table 1) only; E5.6's record is secondary.py.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/workspace.sh"   # SYNAPTEXT_ROOT/DATA/RUNS and caches, on any machine
ID="${1:?subject ID, e.g. S1}"; CARD="${2:?GPU card}"; STAGE="${3:-all}"
R="$SYNAPTEXT_RUNS/semantic_fmri"
EXP="${EXP:-perceived_speech}"; TASK="${TASK:-wheretheressmoke}"; NULL="${NULL:-200}"
PEAK_MIB="${PEAK_MIB:-4096}"
DEC="$R/decode_${ID}_$TASK"; EVA="$R/evaluate_${ID}_$TASK"
id_lc="$(echo "$ID" | tr '[:upper:]' '[:lower:]')"
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-tang2023-$id_lc}"
need=(encoding_model_perceived word_rate_model_speech word_rate_model_auditory)
[[ "$EXP" == imagined_speech ]] && need+=(encoding_model_imagined)
for m in "${need[@]}"; do
  [[ -f "$R/models/$ID/$m.npz" ]] || { echo "missing $R/models/$ID/$m.npz" >&2; exit 2; }
done

decode() {
  bash "$HERE/run_gpu.sh" "$CARD" "$PEAK_MIB" "$DEC" "E5.2/E5.3 run_decoder $ID $EXP/$TASK (beam 200)" \
    run_decoder.py --subject "$ID" --experiment "$EXP" --task "$TASK"
}
evaluate() {
  local extra=()
  [[ -n "${REFS:-}" ]] && { read -r -a r <<< "$REFS"; extra+=(--references "${r[@]}"); }
  [[ -n "${METRICS:-}" ]] && { read -r -a m <<< "$METRICS"; extra+=(--metrics "${m[@]}"); }
  bash "$HERE/run_gpu.sh" "$CARD" "$PEAK_MIB" "$EVA" "E5.2/E5.3 evaluate_predictions $ID $EXP/$TASK --null $NULL" \
    evaluate_predictions.py --subject "$ID" --experiment "$EXP" --task "$TASK" --null "$NULL" ${extra[@]+"${extra[@]}"}
}
record() {
  OMP_NUM_THREADS=2 nice -n 10 "$SYNAPTEXT_ROOT/envs/tang2023/bin/python" "$HERE/record_tang2023.py" --subject "$ID" \
    --experiment "$EXP" --task "$TASK" --run-id "$RUN_ID" --decode-run-dir "$DEC" --evaluate-run-dir "$EVA" \
    ${RECORD_NOTE:+--note "$RECORD_NOTE"}
}

case "$STAGE" in
  decode) decode ;;
  evaluate) evaluate ;;
  record) record ;;
  all) decode; evaluate; record ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
