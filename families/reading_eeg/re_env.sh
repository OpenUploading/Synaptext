# Source before running reading-EEG (ZuCo) upstream code (any machine; the workspace comes from
# families/lib/workspace.sh: SYNAPTEXT_ROOT, else ~/.synaptext):
#   source families/reading_eeg/re_env.sh            # paths and caches only
#   source families/reading_eeg/re_env.sh wang       # + activate envs/reading_eeg_wang (Wang, NeuSpeech)
#   source families/reading_eeg/re_env.sh glim       # + activate envs/reading_eeg_glim (GLIM)
#   RE_OFFLINE=1 source ...                          # + no Hugging Face network access (default for wang)
#
# Upstream scripts read and write relative to the working directory (./config, ./checkpoints, ./results,
# ./score_results) and Wang's code reads ~/datasets/ZuCo/<task>/pickle/<task>-dataset.pickle. So run them
# from a run directory under $SYNAPTEXT_RUNS with HOME=$RE_ZUCO_HOME, e.g.
#   cd $SYNAPTEXT_RUNS/reading_eeg/wang/<run_id> && mkdir -p results
#   HOME=$RE_ZUCO_HOME python $RE_WANG_SRC/eval_decoding.py ...
# Never run them from inside the clones: that would write outputs into the pinned upstream tree.

# SYNAPTEXT_ROOT/DATA/RUNS, HF_HOME and the other caches; stops (status 3) when SYNAPTEXT_ROOT is unset on a site machine
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$(dirname "${BASH_SOURCE[0]}")/../lib/workspace.sh" || return

export RE_UPSTREAM=$SYNAPTEXT_ROOT/upstream
export RE_WANG_SRC=$RE_UPSTREAM/MikeWangWZHL__EEG-To-Text                  # pristine clone, no patch needed
export RE_NEUSPEECH_SRC=$RE_UPSTREAM/NeuSpeech__EEG-To-Text                # pristine clone; upstream_shim.py maps its pickle paths
export RE_GLIM_SRC=$RE_UPSTREAM/justin-xzliu__GLIM
export RE_ZUCO_RAW=$SYNAPTEXT_DATA/zuco/ZuCo1
export RE_DERIVED_DEFAULT=$SYNAPTEXT_DATA/zuco/derived/wang
export RE_DERIVED=${RE_DERIVED:-$RE_DERIVED_DEFAULT}   # override only for scratch/partial runs
# Stand-in HOME: datasets/ZuCo/<task>/Matlab_files -> filtered links to the raw .mat files,
#                datasets/ZuCo/<task>/pickle       -> $RE_DERIVED/<task>/pickle
export RE_ZUCO_HOME=$RE_DERIVED/_home
export RE_GLIM_CKPT="$SYNAPTEXT_DATA/zuco/checkpoints/glim/glim-zuco-epoch=199-step=49600.ckpt"

# Keep every runtime download off the full root partition.
export NLTK_DATA=$SYNAPTEXT_ROOT/cache/nltk_data
export MPLCONFIGDIR=$SYNAPTEXT_ROOT/cache/mpl
export WANDB_DIR=$SYNAPTEXT_ROOT/cache/wandb
export WANDB_CACHE_DIR=$SYNAPTEXT_ROOT/cache/wandb
export WANDB_MODE=${WANDB_MODE:-offline}
export TOKENIZERS_PARALLELISM=false
mkdir -p "$NLTK_DATA" "$MPLCONFIGDIR" "$WANDB_DIR"

# RE_OFFLINE=1: use only what setup.sh env prefetched (HF weights, tokenizers, `evaluate` metric scripts).
# huggingface.co reads can time out now and then; a training or eval run should not depend on it.
# The wang env defaults to offline: online, from_pretrained("t5-large") would fetch model.safetensors, which
# torch 1.9 cannot load; offline it uses the cached pytorch_model.bin (see fetch_weights_modelscope.sh).
if [ "${1:-}" = wang ]; then RE_OFFLINE=${RE_OFFLINE:-1}; fi
if [ "${RE_OFFLINE:-0}" = 1 ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1
fi

case "${1:-}" in
  wang) source "$SYNAPTEXT_ROOT/envs/reading_eeg_wang/bin/activate" ;;
  glim) source "$SYNAPTEXT_ROOT/envs/reading_eeg_glim/bin/activate" ;;
  "") ;;
  *) echo "re_env.sh: unknown env '$1' (wang|glim)" >&2; return 1 2>/dev/null || exit 1 ;;
esac
