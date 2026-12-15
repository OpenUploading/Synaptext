#!/usr/bin/env bash
# E5.2 / E5.3 model fitting for one subject on one GPU card. No model training runs on CPU:
# patch 0006 fits the ridge regressions in float64 torch on the card (SEMDEC_DEVICE=cuda, set by
# run_gpu.sh), and train_WR.py / train_EM.py refuse to start without it. Each stage goes through run_gpu.sh (synaptext.gpu
# gate, reservation notes, memory cap) and is gated again right before it starts; a refused card stops the chain
# (exit 4), it never waits. Under `synaptext run` (run_tang2023.py --stage models) bench has gated and noted the card
# already, and run_gpu.sh only checks that <card> is the one bench granted.
#
#   bash run_models.sh <ID> <card> [wr|em|em-imagined|models]   (default models = wr, then em; run under setsid nohup)
#   wr           train_WR.py --subject <ID> (82 stories; speech, then auditory ROI) -> $R/models/<ID>/word_rate_model_*.npz
#   em           train_EM.py --subject <ID> --gpt perceived (82 stories)   -> $R/models/<ID>/encoding_model_perceived.npz
#   em-imagined  train_EM.py --subject <ID> --gpt imagined (82 stories)    -> $R/models/<ID>/encoding_model_imagined.npz
#                E5.6 only: run_decoder.py decodes imagined_speech with the `imagined` GPT checkpoint and loads the
#                encoding model fitted on that checkpoint's features (SPEC.md section 9). Not part of `models`.
# Run dirs: $R/train_WR_<ID>, $R/train_EM_<ID>, $R/train_EM_imagined_<ID> ($R = $SYNAPTEXT_RUNS/semantic_fmri). ridge_torch prints one line per
# bootstrap (seconds, peak GPU memory so far) into the run dir's log.
# PEAK_MIB is the declared GPU peak (default: E5.3's gpu_mem_mib in pipeline/experiments.toml, where the measured
# peaks are noted). SEMDEC_RIDGE_MEM_MIB (default 6144) bounds the voxel blocks of the ridge regression inside it;
# THREADS (default 2) the CPU threads (data loading, host-side indexing).
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/workspace.sh"   # SYNAPTEXT_ROOT/DATA/RUNS and caches, on any machine
ID="${1:?subject ID: S1, S2 or S3}"; CARD="${2:?GPU card}"; STAGE="${3:-models}"
case "$ID" in S1|S2|S3) ;; *) echo "subject must be S1, S2 or S3" >&2; exit 2 ;; esac
R="$SYNAPTEXT_RUNS/semantic_fmri"
PEAK_MIB="${PEAK_MIB:-$(sed -n '/^id = "E5.3"/,/^\[\[experiment\]\]/s/^gpu_mem_mib *= *\([0-9]*\).*/\1/p' "$HERE/../../pipeline/experiments.toml")}"
[[ "$PEAK_MIB" =~ ^[0-9]+$ ]] || { echo "no PEAK_MIB (and no gpu_mem_mib for E5.3 in pipeline/experiments.toml)" >&2; exit 2; }

wr() {
  bash "$HERE/run_gpu.sh" "$CARD" "$PEAK_MIB" "$R/train_WR_$ID" "E5.2/E5.3 train_WR $ID (word-rate models, GPU ridge)" \
    train_WR.py --subject "$ID"
}
em() {
  bash "$HERE/run_gpu.sh" "$CARD" "$PEAK_MIB" "$R/train_EM_$ID" "E5.2/E5.3 train_EM $ID --gpt perceived (GPU ridge)" \
    train_EM.py --subject "$ID" --gpt perceived
}

em_imagined() {
  bash "$HERE/run_gpu.sh" "$CARD" "$PEAK_MIB" "$R/train_EM_imagined_$ID" "E5.6 train_EM $ID --gpt imagined (GPU ridge)" \
    train_EM.py --subject "$ID" --gpt imagined
}

case "$STAGE" in
  wr) wr ;;
  em) em ;;
  em-imagined) em_imagined ;;
  models) wr; em ;;
  *) echo "unknown stage: $STAGE (wr, em, em-imagined or models)" >&2; exit 2 ;;
esac
