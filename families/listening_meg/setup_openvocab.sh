#!/usr/bin/env bash
# Set up the open-vocabulary MEG-MASC experiments E4.13-E4.15 (families/listening_meg/SPEC.md "Open-vocabulary
# decoding on the MAD story split"). Kept apart from setup.sh, which sets up E4.1-E4.6 and E4.10, so that the two do
# not change together; same steps, exit codes and markers (families/SETUP.md, families/lib/workspace.sh).
#
#   bash families/listening_meg/setup_openvocab.sh env     <E4.13|E4.14|E4.15> [--check]
#   bash families/listening_meg/setup_openvocab.sh prepare <E4.13|E4.14|E4.15> [--check]
#   bash families/listening_meg/setup_openvocab.sh need    <E4.13|E4.14|E4.15>
#   bash families/listening_meg/setup_openvocab.sh lock    <E4.13|E4.14|E4.15>
#
#   env      E4.13 NeuSpeech, E4.14 MAD: envs/listening_meg_whisper (Python 3.12, torch 2.3.0 +cu121, MAD's own
#            requirements.txt pins), the NeuSpeech/NeuSpeech1 and NeuSpeech/MAD-MEG2text clones with their patches;
#            openai/whisper-base, openai/whisper-base.en and Systran/faster-whisper-large-v2 (MAD's whisperX labels)
#            at pinned revisions in $SYNAPTEXT_ROOT/cache/hf, each then loaded once with Hugging Face offline, as every
#            stage of run_megmasc_openvocab.py loads it (whisperX's alignment model is not fetched here: MAD's asr
#            stage downloads it).
#            E4.15 Beam + fill: envs/listening_meg_ub2t (Python 3.11, torch 2.7.1 +cu126), the
#            neural-processing-lab/unlocking-b2t clone with its patch; t5-large (as MEG-XL's), roberta-large
#            (bert_score) and meta-llama/Llama-3.2-1B at pinned revisions. Llama 3.2 is gated: the account behind
#            HF_TOKEN must have accepted Meta's licence on huggingface.co, else this step stops (exit 1) and says so;
#            HF_TOKEN is unset once Llama is downloaded.
#            Every env is synced exactly to lock/<env>.txt; a missing lock file stops the step (resolve it with `lock`
#            and commit it first).
#   prepare  the gwilliams2022 manifest is complete (setup.sh data gwilliams2022), then the story-split manifest
#            (megmasc_story_split.py, core env, CPU): $SYNAPTEXT_RUNS/listening_meg/megmasc_openvocab/split.json. The
#            methods' own preprocessing runs in the pipeline (pipeline/pipelines/megmasc_openvocab.toml), not here.
#   need     one JSON line (families/SETUP.md)
#   lock     maintainers only: resolve lock/<env>.in afresh and rewrite lock/<env>.txt (bench_resolve_lock)
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"
# Read by bench_resolve_lock (lib/workspace.sh): the lock files it writes name this script.
# shellcheck disable=SC2034
SYNAPTEXT_SETUP_SCRIPT=setup_openvocab.sh

usage() { bench_die 2 "usage: setup_openvocab.sh env|prepare <E4.13|E4.14|E4.15> [--check] | setup_openvocab.sh need|lock <E4.13|E4.14|E4.15>"; }
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in env|prepare|need|lock) ;; *) usage ;; esac
case "$TARGET" in E4.13|E4.14) ENV=whisper ;; E4.15) ENV=ub2t ;; *) usage ;; esac

ENV_TOOLS=(git curl uv sha256sum xargs)
ENV_GIB=40      # an env is 8-10 GB; whisperX large-v2 3 GB; Llama-3.2-1B 2.5 GB, t5-large 3 GB, roberta-large 1.4 GB (estimate)
DATA_GIB=100    # gwilliams2022, about 107 GB (setup.sh)
PREP_GIB=150    # each method's preprocessed copy of the MEG under $SYNAPTEXT_RUNS (estimate: float32 at 100-200 Hz)
cuda_min() { case "$1" in whisper) echo 12.1 ;; *) echo 12.6 ;; esac; }

if [[ "$STEP" == need ]]; then
  bench_need_report listening_meg "$TARGET" "listening_meg_$ENV" gwilliams2022 "$(( ENV_GIB + DATA_GIB + PREP_GIB ))" \
    "$(cuda_min "$ENV")" "${ENV_TOOLS[@]}"
  exit 0
fi

export UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python"
export UV_PYTHON_DOWNLOADS=manual
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export TORCH_CU121_INDEX="${TORCH_CU121_INDEX:-https://download.pytorch.org/whl/cu121}"
UP="$SYNAPTEXT_ROOT/upstream"
HFC="$SYNAPTEXT_ROOT/cache/hf"
PY_WHISPER=3.12.12   # MAD's repository holds cpython-312 bytecode; NeuSpeech gives no version
PY_UB2T=3.11.14      # unlocking-b2t gives no version
WB_HF=openai/whisper-base@e37978b90ca9030d5170a5c07aadb050351a65bb
WBEN_HF=openai/whisper-base.en@911407f4214e0e1d82085af863093ec0b66f9cd6
FW_HF=Systran/faster-whisper-large-v2@f0fe81560cb8b68660e564f55dd99207059c092e   # whisperx.load_model("large-v2")
T5_HF=google-t5/t5-large@150ebc2c4b72291e770f58e6057481c8d2ed331a                 # as setup.sh; cached as t5-large
RB_HF=FacebookAI/roberta-large@722cf37b1afa9454edce342e7895e588b6ff1d59           # bert_score's default English model
LLAMA_HF=meta-llama/Llama-3.2-1B@4e20de362430cd3b72f300e6b0f18e50e7166e08          # gated (Llama 3.2 Community Licence)
# whisperX 3.1.3 (MAD's freeze) downloads its VAD segmentation model from an S3 address that no longer serves it (HTTP
# 301 without a location, then 403), and loads it only if its sha256 is the one in that address. whisperX 3.3.0 and
# later ship the same file in the package (whisperx/assets/pytorch_model.bin, 17,719,103 bytes, the same sha256), so it
# is fetched from that commit, checked, and put where 3.1.3 looks: $TORCH_HOME/whisperx-vad-segmentation.bin, with
# TORCH_HOME set by run_megmasc_openvocab.base_env.
VAD_URL=https://raw.githubusercontent.com/m-bain/whisperX/49161922461871e6732fbe1aeb20fc1d4cccc9df/whisperx/assets/pytorch_model.bin
VAD_SHA256=0b5b3216d60a2d32fc086b47ea8c67589aaeb26b7e07fcbe620d6d0b83e209ea
VAD_FILE="$SYNAPTEXT_ROOT/cache/torch/whisperx-vad-segmentation.bin"
# NeuSpeech's evaluation.py scores METEOR (WordNet, nltk 3.8.1 as locked) and BERTScore (roberta-large, RB_HF):
# the NLTK data goes where the run module's NLTK_DATA points, as families/semantic_fmri/setup.sh fetches it.
NLTK_DIR="$SYNAPTEXT_ROOT/cache/nltk"
NLTK_PKGS=(wordnet omw-1.4 punkt)
WB_FILES=(config.json generation_config.json preprocessor_config.json tokenizer.json tokenizer_config.json vocab.json
          merges.txt normalizer.json added_tokens.json special_tokens_map.json model.safetensors)
FW_FILES=(config.json model.bin tokenizer.json vocabulary.txt)
T5_FILES=(config.json generation_config.json spiece.model tokenizer.json pytorch_model.bin)
RB_FILES=(config.json merges.txt vocab.json tokenizer.json model.safetensors)
LLAMA_FILES=(config.json generation_config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json)

clones_of() {
  case "$1" in
    whisper) echo NeuSpeech__NeuSpeech1 NeuSpeech__MAD-MEG2text ;;
    ub2t) echo neural-processing-lab__unlocking-b2t ;;
  esac
}
# shellcheck source=patch_series.sh
source "$HERE/patch_series.sh"
lock_spec() { grep -v '^\s*#' "$HERE/upstream.lock" | awk -v d="$1" '$2 == d {print $1}'; }
env_inputs() {
  local d n
  echo "$HERE/lock/listening_meg_$1.txt" "$HERE/upstream.lock" "$HERE/setup_openvocab.sh" "$HERE/patch_series.sh" \
    "$HERE/patches/series" "$HERE/hf_fetch.py"
  for d in $(clones_of "$1"); do for n in $(series_names "$d"); do echo "$HERE/patches/$n.diff"; done; done
  return 0
}
envpy() { echo "$SYNAPTEXT_ROOT/envs/listening_meg_$1/bin/python"; }
# apt_install pkg...: Ubuntu packages, three tries 30 s apart. An index that fails during a mirror sync (apt-get update
# exits non-zero, run blue_book_1mt4jpcf5v) does not stop the install: the other indexes are still current.
apt_install() {
  local try
  for try in 1 2 3; do
    apt-get update -qq >&2 || bench_log "apt-get update failed (try $try); installing from the indexes it has"
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$@" >&2 && return 0
    sleep 30
  done
  return 1
}

# av==11.0.0 (MAD's freeze; faster-whisper 1.0.1 requires av==11.*) has no wheel on PyPI, only its source, which
# builds against FFmpeg 5.0-6.0 that pkg-config finds; the node image (Ubuntu 22.04) has neither pkg-config nor FFmpeg
# 5. PyAV 11.0.0 built its own wheels against PyAV-Org/pyav-ffmpeg release 6.0.0-1 (scripts/ffmpeg-6.0.json at its
# v11.0.0 tag), so the whisper env compiles av against that same FFmpeg build: fetched once, checked against
# PYAV_FFMPEG_SHA256, its pkg-config prefix set to where it is unpacked, and linked with an rpath to its libraries.
# Its libraries need each other (libavformat needs the libbluray built beside it) and carry no search path, and an
# rpath on av's extension does not reach its libraries' own dependencies, so each gets the search path $ORIGIN
# (patchelf), as auditwheel gave the libraries inside PyAV's wheels. The build's other run-time needs are system
# libraries (its build installed libuuid, libxcb and zlib with yum): PYAV_FFMPEG_APT installs Ubuntu's, and `ldd`
# then lists anything still missing, all at once, before av is built.
PYAV_FFMPEG_APT=(pkg-config patchelf libuuid1 zlib1g libxcb1 libxcb-shm0 libxcb-shape0 libxcb-xfixes0)
PYAV_FFMPEG_URL=https://github.com/PyAV-Org/pyav-ffmpeg/releases/download/6.0.0-1/ffmpeg-manylinux_x86_64.tar.gz
# The release lists no digest: this one was printed by the lock job amiable_drawer_y23thjdm0w (2026-12-16).
PYAV_FFMPEG_SHA256=9a225c39f4cde492d951079b193c36ccc61be2341d7f1d04a98c3061c0186067
pyav_ffmpeg() {
  local dir="$SYNAPTEXT_ROOT/toolchains/pyav-ffmpeg-6.0.0-1" tgz sum pc old new so missing
  dpkg -s "${PYAV_FFMPEG_APT[@]}" >/dev/null 2>&1 || apt_install "${PYAV_FFMPEG_APT[@]}" ||
    bench_die 1 "could not install ${PYAV_FFMPEG_APT[*]}, which av==11.0.0 needs to build and load"
  if [[ ! -f "$dir/.ok-origin" ]]; then
    [[ -n "$PYAV_FFMPEG_SHA256" || "$STEP" == lock ]] ||
      bench_die 1 "PYAV_FFMPEG_SHA256 is empty in setup_openvocab.sh: commit the sha256 the lock job printed first"
    rm -rf "$dir"; mkdir -p "$dir"; tgz="$dir.tar.gz"   # .ok-origin: unpacked, prefix set, $ORIGIN set
    curl -fsSL --retry 3 -o "$tgz" "$PYAV_FFMPEG_URL" || bench_die 1 "could not fetch $PYAV_FFMPEG_URL"
    sum=$(sha256sum "$tgz" | cut -d' ' -f1)
    bench_log "pyav-ffmpeg 6.0.0-1 (manylinux x86_64): sha256 $sum"
    [[ -z "$PYAV_FFMPEG_SHA256" || "$sum" == "$PYAV_FFMPEG_SHA256" ]] ||
      bench_die 1 "pyav-ffmpeg 6.0.0-1: sha256 $sum, expected $PYAV_FFMPEG_SHA256"
    tar -xzf "$tgz" -C "$dir"; rm -f "$tgz"
    pc=$(find "$dir" -name libavformat.pc -print -quit); [[ -n "$pc" ]] || bench_die 1 "pyav-ffmpeg: no libavformat.pc"
    # the .pc files name the build's own prefix (/tmp/vendor) in full, not only through ${prefix}: replace it everywhere
    old=$(sed -n 's/^prefix=//p' "$pc"); new=$(dirname "$(dirname "$(dirname "$pc")")")
    [[ -n "$old" ]] || bench_die 1 "pyav-ffmpeg: no prefix= line in $pc"
    sed -i "s|$old|$new|g" "$(dirname "$pc")"/*.pc
    for so in "$(dirname "$(dirname "$pc")")"/*.so*; do
      [[ -L "$so" ]] || patchelf --set-rpath '$ORIGIN' "$so" || bench_die 1 "patchelf failed on $so"
    done
    touch "$dir/.ok-origin"
  fi
  pc=$(find "$dir" -name libavformat.pc -print -quit)
  missing=$(for so in "$(dirname "$(dirname "$pc")")"/*.so*; do ldd "$so"; done | awk '/not found/ {print $1}' | sort -u | xargs)
  [[ -z "$missing" ]] || bench_die 1 "pyav-ffmpeg 6.0.0-1 needs system libraries that are missing: $missing"
  export PKG_CONFIG_PATH="$(dirname "$pc")${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
  export LDFLAGS="-Wl,-rpath,$(dirname "$(dirname "$pc")") ${LDFLAGS:-}"
  bench_log "av builds against libavformat $(pkg-config --modversion libavformat), $(pkg-config --cflags libavformat) (pyav-ffmpeg 6.0.0-1)"
}
hf_cached() {   # repo@revision cache-id file...
  local rev="${1#*@}" root="$HFC/hub/models--${2//\//--}" f; shift 2
  [[ "$(cat "$root/refs/main" 2>/dev/null)" == "$rev" ]] || return 1
  for f in "$@"; do [[ -f "$root/snapshots/$rev/$f" ]] || return 1; done
}
models_cached() {
  case "$1" in
    whisper) hf_cached "$WB_HF" "${WB_HF%@*}" "${WB_FILES[@]}" && hf_cached "$WBEN_HF" "${WBEN_HF%@*}" "${WB_FILES[@]}" \
               && hf_cached "$FW_HF" "${FW_HF%@*}" "${FW_FILES[@]}" \
               && [[ "$(sha256sum "$VAD_FILE" 2>/dev/null | cut -d' ' -f1)" == "$VAD_SHA256" ]] \
               && hf_cached "$RB_HF" roberta-large "${RB_FILES[@]}" \
               && [[ -f "$NLTK_DIR/corpora/wordnet.zip" && -f "$NLTK_DIR/corpora/omw-1.4.zip" && -f "$NLTK_DIR/tokenizers/punkt.zip" ]] ;;
    ub2t) hf_cached "$T5_HF" t5-large "${T5_FILES[@]}" && hf_cached "$RB_HF" roberta-large "${RB_FILES[@]}" \
            && hf_cached "$LLAMA_HF" "${LLAMA_HF%@*}" "${LLAMA_FILES[@]}" ;;
  esac
}

env_done() {
  local d spec inputs
  [[ -f "$HERE/lock/listening_meg_$ENV.txt" ]] || return 1
  read -ra inputs <<<"$(env_inputs "$ENV" | xargs)"
  bench_is_ok "listening_meg/env-$ENV" "${inputs[@]}" || return 1
  [[ -x "$(envpy "$ENV")" ]] || return 1
  [[ "$ENV" != whisper ]] || command -v ffmpeg >/dev/null || return 1
  models_cached "$ENV" || return 1
  for d in $(clones_of "$ENV"); do
    spec=$(lock_spec "$d")
    [[ "$(git -C "$UP/$d" rev-parse -q --verify HEAD 2>/dev/null)" == "${spec#*@}" ]] || return 1
    if [[ -n "$(series_names "$d")" ]]; then series_check "$d" || return 1; fi
  done
}

clone() {   # as setup.sh: a pristine clone at the upstream.lock sha
  local d="$UP/$1" spec sha
  spec=$(lock_spec "$1"); [[ -n "$spec" ]] || bench_die 1 "$1 is not in upstream.lock"
  sha=${spec#*@}
  if [[ ! -d "$d/.git" ]]; then git init -q "$d"; git -C "$d" remote add origin "https://github.com/${spec%@*}.git"; fi
  if [[ "$(git -C "$d" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$sha" ]]; then
    git -C "$d" fetch -q --depth 1 origin "$sha"
    git -C "$d" checkout -q --detach "$sha"
  fi
  git -C "$d" diff --quiet HEAD || bench_die 1 "$d has local edits; the pinned clone must stay pristine"
  bench_log "upstream $1 @ $sha"
}

build_env() {   # env python-version uv-pip-args...
  local name="listening_meg_$1" py="$(envpy "$1")" ver="$2"; shift 2
  [[ -f "$HERE/lock/$name.txt" ]] || bench_die 1 "no lock/$name.txt: resolve it with 'setup_openvocab.sh lock $TARGET' and commit it first"
  nice -n 10 uv python install --no-bin "$ver" >&2 || nice -n 10 uv python install "$ver" >&2
  [[ -x "$py" ]] || uv venv -q --python "$ver" "$SYNAPTEXT_ROOT/envs/$name" >&2
  nice -n 10 uv pip sync -q --python "$py" --index-url "$PYPI_INDEX" "$@" --index-strategy unsafe-best-match \
    "$HERE/lock/$name.txt" >&2
  "$py" -c "import torch; print('$name: torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available())" >&2
}

fetch_models() {
  local core; core=$(bench_core_python)
  case "$1" in
    whisper)
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${WB_HF%@*}" "${WB_HF#*@}" "${WB_FILES[@]}" >&2
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${WBEN_HF%@*}" "${WBEN_HF#*@}" "${WB_FILES[@]}" >&2
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${FW_HF%@*}" "${FW_HF#*@}" "${FW_FILES[@]}" >&2
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${RB_HF%@*}" "${RB_HF#*@}" --cache-as roberta-large "${RB_FILES[@]}" >&2
      "$(envpy whisper)" -m nltk.downloader -q -d "$NLTK_DIR" "${NLTK_PKGS[@]}" >&2 ||
        bench_die 1 "could not fetch the NLTK data NeuSpeech's evaluation scores with (${NLTK_PKGS[*]})"
      NLTK_DATA="$NLTK_DIR" "$(envpy whisper)" -I -c "from nltk.corpus import wordnet; assert wordnet.synsets('dog'); print('nltk data ok')" >&2 ||
        bench_die 1 "NLTK's WordNet does not load from $NLTK_DIR"
      mkdir -p "$(dirname "$VAD_FILE")"
      curl -fsSL --retry 3 -o "$VAD_FILE.part" "$VAD_URL" || bench_die 1 "could not fetch whisperX's VAD model ($VAD_URL)"
      [[ "$(sha256sum "$VAD_FILE.part" | cut -d' ' -f1)" == "$VAD_SHA256" ]] ||
        { rm -f "$VAD_FILE.part"; bench_die 1 "whisperX's VAD model: sha256 is not $VAD_SHA256"; }
      mv "$VAD_FILE.part" "$VAD_FILE"; bench_log "whisperX VAD model: $VAD_FILE, sha256 $VAD_SHA256" ;;
    ub2t)
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${T5_HF%@*}" "${T5_HF#*@}" --cache-as t5-large "${T5_FILES[@]}" >&2
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${RB_HF%@*}" "${RB_HF#*@}" --cache-as roberta-large "${RB_FILES[@]}" >&2
      # hf_fetch.py sends no token; the gated repo goes through huggingface_hub in the method env, with HF_TOKEN. The
      # test below never expands the value (an xtrace would print an expanded one), and the token variables are unset
      # right after the download: nothing later in this process needs one (the run module runs upstream offline).
      [[ -n "${HF_TOKEN:+set}" ]] || bench_die 1 "meta-llama/Llama-3.2-1B is gated: set HF_TOKEN for an account that accepted the Llama 3.2 Community Licence on huggingface.co (families/listening_meg/SPEC.md, section 10)"
      HF_HOME="$HFC" nice -n 10 "$(envpy ub2t)" -I -c "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[3:]))" \
        "${LLAMA_HF%@*}" "${LLAMA_HF#*@}" "${LLAMA_FILES[@]}" >&2 \
        || bench_die 1 "meta-llama/Llama-3.2-1B @ ${LLAMA_HF#*@} did not download: has the HF_TOKEN account accepted Meta's licence?"
      unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
      mkdir -p "$HFC/hub/models--meta-llama--Llama-3.2-1B/refs"   # offline loads read refs/main
      printf '%s' "${LLAMA_HF#*@}" > "$HFC/hub/models--meta-llama--Llama-3.2-1B/refs/main" ;;
  esac
}

step_env() {
  local d msg inputs
  bench_need_tools "${ENV_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  mkdir -p "$UP"
  for d in $(clones_of "$ENV"); do
    clone "$d"
    if [[ -n "$(series_names "$d")" ]]; then
      msg=$(series_build "$d") || bench_die 1 "$d: the patch series of patches/series did not build"
      bench_log "$msg"
    fi
  done
  case "$ENV" in
    whisper)
      # whisperx.load_audio (MAD's asr_pipeline.py) runs the ffmpeg program to decode the story audio; the node image
      # has none. Ubuntu's ffmpeg only decodes the WAV files to 16 kHz mono PCM here.
      command -v ffmpeg >/dev/null || apt_install ffmpeg ||
        bench_die 1 "could not install ffmpeg, which whisperX runs to read audio"
      bench_log "$(ffmpeg -version | head -1)"
      pyav_ffmpeg
      build_env whisper "$PY_WHISPER" --extra-index-url "$TORCH_CU121_INDEX"
      fetch_models whisper
      # run_megmasc_openvocab.py runs every stage with Hugging Face offline (base_env), so each model loads at the
      # revision refs/main names here. Each is loaded once that way here, as upstream loads it, so that a file missing
      # from the cache stops this step rather than a stage, and faster-whisper's download_model (whisperX's large-v2)
      # must resolve to the pinned snapshot. whisperX's English alignment model (torchaudio's WAV2VEC2_ASR_BASE_960H,
      # through torch.hub) is not a Hugging Face download and is not fetched here: MAD's asr stage still downloads it
      # into $TORCH_HOME.
      HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" nice -n 10 "$(envpy whisper)" -I -c "
from transformers import AutoConfig, AutoTokenizer, WhisperProcessor, WhisperForConditionalGeneration as W
from faster_whisper.utils import download_model
for r in ('${WB_HF%@*}', '${WBEN_HF%@*}'): WhisperProcessor.from_pretrained(r, language='English', task='transcribe'); W.from_pretrained(r)
AutoTokenizer.from_pretrained('roberta-large', use_fast=False); AutoConfig.from_pretrained('roberta-large')
p = download_model('large-v2'); assert p.endswith('/snapshots/${FW_HF#*@}'), p; print('offline loads ok:', p)" >&2 ||
        bench_die 1 "the whisper env's models do not all load with Hugging Face offline from $HFC at the pinned revisions"
      for d in NeuSpeech__NeuSpeech1 NeuSpeech__MAD-MEG2text; do
        (cd "$UP/_patched/$d" && HF_HOME="$HFC" HF_HUB_OFFLINE=1 WANDB_MODE=offline CUDA_VISIBLE_DEVICES="" \
          "$(envpy whisper)" -c "import utils.reader, utils.utils, transformers, peft, mne, jsonlines, av; print('imports ok: $d', transformers.__version__, 'av', av.__version__)" >&2)
      done ;;
    ub2t)
      build_env ub2t "$PY_UB2T" --find-links "$TORCH_CU126_LINKS"
      fetch_models ub2t
      (cd "$UP/_patched/neural-processing-lab__unlocking-b2t" && HF_HOME="$HFC" WANDB_MODE=offline CUDA_VISIBLE_DEVICES="" \
        "$(envpy ub2t)" -c "import data.dataset, train_utils, kenlm, g2p_en, rouge_score, bert_score, jiwer, lightning; print('imports ok: unlocking-b2t (model.beam_search loads Llama on a GPU, not imported here)')" >&2) ;;
  esac
  read -ra inputs <<<"$(env_inputs "$ENV" | xargs)"
  bench_mark_ok "listening_meg/env-$ENV" "${inputs[@]}"
}

# ---- prepare --------------------------------------------------------------------------------------------------------
OUT="$SYNAPTEXT_RUNS/listening_meg/megmasc_openvocab"
data_done() {
  local m="$SYNAPTEXT_DATA/_manifests/gwilliams2022.tsv"
  [[ -f "$m" ]] && awk -F'\t' 'NR > 1 && NF { n++; if ($6 != "ok") bad++ } END { exit !(n > 0 && bad == 0) }' "$m"
}
prepare_inputs() { echo "$HERE/megmasc_story_split.py" "$SYNAPTEXT_DATA/_manifests/gwilliams2022.tsv" "$OUT/split.json"; }
prepare_done() {
  local inputs
  data_done && [[ -s "$OUT/split.json" ]] || return 1
  read -ra inputs <<<"$(prepare_inputs | xargs)"
  bench_is_ok listening_meg/prepare-openvocab "${inputs[@]}"
}
step_prepare() {
  local inputs
  data_done || bench_die 1 "gwilliams2022 is not downloaded: run setup.sh data gwilliams2022 first"
  if prepare_done; then bench_log "prepare $TARGET: split manifest up to date"; return 0; fi
  mkdir -p "$OUT"
  (cd "$REPO" && nice -n 10 "$(bench_core_python)" -m families.listening_meg.megmasc_story_split manifest \
    --download "$SYNAPTEXT_DATA/gwilliams2022/download" --out "$OUT/split.json" >&2) \
    || bench_die 1 "megmasc_story_split.py failed: a recording's task and story disagree, or a story's recordings differ"
  read -ra inputs <<<"$(prepare_inputs | xargs)"
  bench_mark_ok listening_meg/prepare-openvocab "${inputs[@]}"
}

step_lock() {
  case "$ENV" in
    whisper) pyav_ffmpeg
             bench_resolve_lock listening_meg listening_meg_whisper "$PY_WHISPER" --extra-index-url "$TORCH_CU121_INDEX" \
               --index-strategy unsafe-best-match ;;
    ub2t)    bench_resolve_lock listening_meg listening_meg_ub2t "$PY_UB2T" --find-links "$TORCH_CU126_LINKS" \
               --index-strategy unsafe-best-match ;;
  esac
}

case "$STEP" in
  env)     if [[ -n "$CHECK" ]]; then env_done; exit; fi
           env_done && { bench_log "env for $TARGET: done"; exit 0; }; step_env ;;
  prepare) if [[ -n "$CHECK" ]]; then prepare_done; exit; fi
           step_prepare ;;
  lock)    step_lock ;;
esac
bench_log "$STEP $TARGET: done"
