#!/usr/bin/env bash
# Set up the reading-EEG (ZuCo) experiments E2.1-E2.6 on any Linux machine: the entry `synaptext measure` calls.
#
#   bash families/reading_eeg/setup.sh env     <experiment> [--check]   E2.1 E2.2 E2.3 E2.4 E2.5 E2.6
#   bash families/reading_eeg/setup.sh data    <dataset>    [--check]   zuco1 zuco2
#   bash families/reading_eeg/setup.sh prepare <experiment> [--check]
#   bash families/reading_eeg/setup.sh need    <experiment>
#   bash families/reading_eeg/setup.sh lock    <experiment>
#
#   env      E2.2-E2.5 (Wang, NeuSpeech):
#            upstream clones at upstream.lock      -> $SYNAPTEXT_ROOT/upstream/<dir> (pristine)
#            CPython 3.8 from uv                   -> $SYNAPTEXT_ROOT/toolchains/python
#            envs/reading_eeg_wang                 from lock/reading_eeg_wang.txt (torch 1.9.0+cu111)
#            weights and assets in $HF_HOME / $NLTK_DATA: t5-large@150ebc2 as pytorch_model.bin (sha256 checked),
#            facebook/bart-large, NLTK punkt, the `evaluate` metric scripts (runs read them offline, re_env.sh)
#            E2.1, E2.6 (GLIM):
#            the GLIM clone at upstream.lock       -> $SYNAPTEXT_ROOT/upstream/justin-xzliu__GLIM (pristine)
#            CPython 3.9 from uv; envs/reading_eeg_glim from lock/reading_eeg_glim.txt (torch 2.3.1, CUDA 12.1)
#            google/flan-t5-large and sentence-transformers/all-MiniLM-L6-v2 at pinned revisions in $HF_HOME
#            (hf_fetch.py checks every file against the hub; the weights also against the sha256 below)
#            E2.1 only: the official GLIM checkpoint from figshare -> $RE_GLIM_CKPT (size, md5, sha256 checked)
#   data     one ZuCo corpus into $SYNAPTEXT_DATA/zuco: the Matlab files from the Hugging Face mirror where their
#            sha256 and size equal the OSF API's (hf_fill.py), then download.sh checks every md5 against OSF and
#            fetches the rest from OSF; last, `synaptext fetch <dataset> --verify-only` writes the manifest that the
#            data gate of `synaptext run` reads. zuco1 is about 30 GB, zuco2 about 67 GB. Needs SYNAPTEXT_YES=1.
#   prepare  E2.2-E2.5: Wang's pickles of the tasks the experiment trains on (preprocess.sh, the unmodified upstream
#            converters) -> $SYNAPTEXT_DATA/zuco/derived/wang/<task>/pickle. E2.5 builds its sentence-disjoint split itself.
#            E2.1, E2.6: glim_prep.py (upstream's STEP3 and STEP4 notebooks, counts checked against upstream's
#            printed outputs) -> $SYNAPTEXT_DATA/zuco/derived/glim. Needs zuco1 and zuco2; STEP3 holds about 15 GB in
#            memory and peaks at about 30 GB on disk.
#   need     one JSON line on stdout: the envs, datasets, tools, GiB and CUDA version the experiment's setup needs, and
#            the tools this machine lacks (exit 3 when any is missing); writes nothing (families/SETUP.md)
#   lock     maintainers only: resolve the experiment's lock/<env>.in afresh and rewrite lock/<env>.txt;
#            `env` then syncs the env to it. Never called by `synaptext measure`.
#
# --check: exit 0 when that step is done, 1 when not; no network, no builds, no downloads.
# Workspace, package sources and exit codes: families/lib/workspace.sh (no site paths; ~/.synaptext by default).
# Env: SYNAPTEXT_YES=1 (downloads approved), SYNAPTEXT_JOBS (parallel transfers, default 8), RE_PREP_JOBS (converters at
# once, default 1: each holds a whole task's Matlab files in memory), SYNAPTEXT_BIN (the synaptext CLI).
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"

usage() { bench_die 2 "usage: setup.sh env|prepare <E2.1|E2.2|E2.3|E2.4|E2.5|E2.6> [--check] | setup.sh data <zuco1|zuco2> [--check] | setup.sh need|lock <E2.1|E2.2|E2.3|E2.4|E2.5|E2.6>"; }
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in
  env|prepare|need|lock) case "$TARGET" in E2.1|E2.2|E2.3|E2.4|E2.5|E2.6) ;; *) usage ;; esac ;;
  data) case "$TARGET" in zuco1|zuco2) ;; *) usage ;; esac ;;
  *) usage ;;
esac
case "$TARGET" in E2.1|E2.6) ENV=glim ;; *) ENV=wang ;; esac   # the family env the experiment's setup builds

# What each step needs: the steps check these, and `need` reports them.
DATA_TOOLS=(curl flock md5sum sha256sum xargs)   # download.sh locks with flock and runs xargs -P
PREP_TOOLS=(git sha256sum)
case "$ENV" in
  wang)
    ENV_TOOLS=(git curl uv sha256sum)
    ENV_GIB=12      # the env about 5 GB, t5-large and bart-large about 4 GB (measured 9.1 GiB, cyan_king_t0yrjgfrbg)
    PREP_GIB=5      # Wang's pickles of three tasks (about 3 GiB for E2.2, cyan_king_t0yrjgfrbg)
    CUDA_MIN=11.1 ;; # torch 1.9.0+cu111 (lock/reading_eeg_wang.txt)
  glim)
    ENV_TOOLS=(git curl uv sha256sum md5sum)   # md5sum: the checkpoint against figshare's published md5
    ENV_GIB=12      # the env with torch 2.3.1 and its CUDA 12 wheels, flan-t5-large 3.1 GB, the checkpoint 0.2 GB
    PREP_GIB=32     # glim_prep.py: STEP3's 15 GB table and STEP4's output at once; 17 GB stay
    CUDA_MIN=12.1 ;; # torch 2.3.1 from PyPI is the CUDA 12.1 build (lock/reading_eeg_glim.in)
esac
data_gib() { case "$1" in zuco1) echo 31 ;; zuco2) echo 68 ;; esac; }
datasets_of() { case "$1" in E2.1|E2.3|E2.6) echo zuco1 zuco2 ;; *) echo zuco1 ;; esac; }   # pipeline/experiments.toml

if [[ "$STEP" == need ]]; then
  gib=$(( ENV_GIB + PREP_GIB )); for ds in $(datasets_of "$TARGET"); do gib=$(( gib + $(data_gib "$ds") )); done
  bench_need_report reading_eeg "$TARGET" "reading_eeg_$ENV" "$(datasets_of "$TARGET")" "$gib" "$CUDA_MIN" \
    "${ENV_TOOLS[@]}" "${DATA_TOOLS[@]}" "${PREP_TOOLS[@]}"
  exit 0
fi

export RE_OFFLINE=0        # setup downloads; the runs default to offline (re_env.sh)
# shellcheck source=re_env.sh
source "$HERE/re_env.sh" ""   # RE_* paths, NLTK_DATA, caches. The "" matters: without an argument the sourced
                              # file would see this script's $1 (env, data, prepare) as the env to activate
export UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python"
export UV_PYTHON_DOWNLOADS=manual
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
PY_WANG=3.8.20
W="$SYNAPTEXT_ROOT/envs/reading_eeg_wang/bin/python"
T5_REV=150ebc2c4b72291e770f58e6057481c8d2ed331a
T5_SHA=c4d6bbca0f16985807fbe5089ac5be9643e4493c2b8a1772a6e15de1219989ba   # HF LFS oid of pytorch_model.bin
CLONES=(MikeWangWZHL__EEG-To-Text NeuSpeech__EEG-To-Text)
ENV_INPUTS=("$HERE/lock/reading_eeg_wang.txt" "$HERE/upstream.lock" "$HERE/setup.sh")

# GLIM (E2.1, E2.6). Every download is pinned: Hugging Face files by commit (hf_fetch.py checks each against the hub's
# sha256 or git blob sha1 for that commit) and the weights also by the sha256 recorded here (= the hub's LFS oid);
# the checkpoint by figshare's published size and md5 (API, file 54689960) and by the sha256 that run_e21.py checks.
PY_GLIM=3.9.25
G="$SYNAPTEXT_ROOT/envs/reading_eeg_glim/bin/python"
GLIM_INPUTS=("$HERE/lock/reading_eeg_glim.txt" "$HERE/upstream.lock" "$HERE/setup.sh")
FLAN=google/flan-t5-large; FLAN_REV=0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a   # GLIM's setup() loads it by name
FLAN_SHA=a9dd06ce490f139af36e9eb77dd3758b4fd07a08a73d5a1abe5ff2591e2d388e       # model.safetensors
FLAN_FILES=(model.safetensors config.json generation_config.json special_tokens_map.json spiece.model tokenizer.json
            tokenizer_config.json)
MINILM=sentence-transformers/all-MiniLM-L6-v2; MINILM_REV=1110a243fdf4706b3f48f1d95db1a4f5529b4d41   # glim_scores.py
MINILM_SHA=53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db     # model.safetensors
MINILM_FILES=(model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json vocab.txt
              modules.json sentence_bert_config.json 1_Pooling/config.json)
CKPT_URL=https://ndownloader.figshare.com/files/54689960   # doi 10.6084/m9.figshare.29115161.v1
CKPT_BYTES=226695792
CKPT_MD5=870fad5d482ecbfb355387e04fe2ec55                  # figshare API computed_md5 (= supplied_md5)
CKPT_SHA256=25fcd31d1d6cafc9a0656c50a4916ba6ee106884b269d347284784cc0522c8ba   # observed, recorded in run_e21.py
GLIM_DERIVED="$SYNAPTEXT_DATA/zuco/derived/glim"
hf_snap() { echo "$HF_HOME/hub/models--${1//\//--}/snapshots/$2/$3"; }   # repo rev file -> its path in the cache

tasks_of() {   # experiment -> the pickles its runs read
  case "$1" in
    E2.3) echo task1-SR task2-NR task2-NR-2.0 ;;   # SR + NR v1.0 + NR v2.0 (task1_task2_taskNRv2)
    *) echo task1-SR task2-NR task3-TSR ;;         # SR + NR + TSR v1.0 (task1_task2_task3)
  esac
}

lock_sha() { grep -v '^\s*#' "$HERE/upstream.lock" | awk -v d="$1" '$2 == d {split($1, a, "@"); print a[2]}'; }

# ---- env ------------------------------------------------------------------------------------------------------------
clone_pinned() {   # clone-dir: pristine clone at its upstream.lock sha
  local d="$1" spec sha
  spec=$(grep -v '^\s*#' "$HERE/upstream.lock" | awk -v d="$d" '$2 == d {print $1}'); sha=${spec#*@}
  [[ -n "$spec" ]] || bench_die 1 "$d is not in upstream.lock"
  if [[ ! -d "$RE_UPSTREAM/$d/.git" ]]; then
    git init -q "$RE_UPSTREAM/$d"; git -C "$RE_UPSTREAM/$d" remote add origin "https://github.com/${spec%@*}.git"
  fi
  if [[ "$(git -C "$RE_UPSTREAM/$d" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$sha" ]]; then
    git -C "$RE_UPSTREAM/$d" fetch -q --depth 1 origin "$sha"
    git -C "$RE_UPSTREAM/$d" checkout -q --detach "$sha"
  fi
  git -C "$RE_UPSTREAM/$d" diff --quiet HEAD || bench_die 1 "$RE_UPSTREAM/$d has local edits; the pinned clone must stay pristine"
  bench_log "upstream $d @ $sha"
}

env_done() { "env_done_$ENV"; }
step_env() { "step_env_$ENV"; }

env_done_wang() {
  local d
  bench_is_ok reading_eeg/env-wang "${ENV_INPUTS[@]}" || return 1
  [[ -x "$W" ]] || return 1
  for d in "${CLONES[@]}"; do
    [[ "$(git -C "$RE_UPSTREAM/$d" rev-parse -q --verify HEAD 2>/dev/null)" == "$(lock_sha "$d")" ]] || return 1
  done
  [[ -d "$RE_NEUSPEECH_SRC" && -f "$HF_HOME/hub/models--t5-large/snapshots/$T5_REV/pytorch_model.bin" ]]
}

step_env_wang() {
  bench_need_tools "${ENV_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  local d
  mkdir -p "$RE_UPSTREAM"
  for d in "${CLONES[@]}"; do clone_pinned "$d"; done
  # NeuSpeech runs from its pristine clone, like Wang's code: upstream_shim.py maps the authors' pickle paths at run
  # time. A patched worktree an older setup made (upstream/_patched/NeuSpeech__EEG-To-Text) is no longer used.
  git -C "$RE_UPSTREAM/NeuSpeech__EEG-To-Text" worktree prune

  # Python 3.8 and the env, exactly the frozen lock (torch 1.9.0+cu111 from TORCH_CU111_LINKS).
  nice -n 10 uv python install --no-bin "$PY_WANG" >&2 || nice -n 10 uv python install "$PY_WANG" >&2   # uv < 0.8 has no --no-bin
  local env="$SYNAPTEXT_ROOT/envs/reading_eeg_wang"
  [[ -x "$W" ]] || uv venv -q --python "$PY_WANG" "$env" >&2
  nice -n 10 uv pip sync -q --python "$W" --index-url "$PYPI_INDEX" --find-links "$TORCH_CU111_LINKS" \
    "$HERE/lock/reading_eeg_wang.txt" >&2
  bench_log "env reading_eeg_wang: $("$W" -V 2>&1)"

  # Weights and assets, online once; the runs read them offline (re_env.sh wang sets RE_OFFLINE=1).
  # t5-large as pytorch_model.bin at a pinned commit: torch 1.9 cannot read model.safetensors.
  mkdir -p "$NLTK_DATA"
  "$W" -m nltk.downloader -q -d "$NLTK_DATA" punkt >&2
  "$W" - "$T5_REV" >&2 <<'PY'
import sys
from huggingface_hub import hf_hub_download
for f in ["pytorch_model.bin", "config.json", "generation_config.json", "spiece.model", "tokenizer.json"]:
    hf_hub_download("t5-large", f, revision=sys.argv[1])
PY
  mkdir -p "$HF_HOME/hub/models--t5-large/refs" && printf %s "$T5_REV" > "$HF_HOME/hub/models--t5-large/refs/main"
  echo "$T5_SHA  $HF_HOME/hub/models--t5-large/snapshots/$T5_REV/pytorch_model.bin" | sha256sum -c --quiet - \
    || bench_die 1 "t5-large pytorch_model.bin does not have the sha256 Hugging Face lists for $T5_REV"
  CUDA_VISIBLE_DEVICES="" "$W" - >&2 <<'PY'
from transformers import BartTokenizer, BartForConditionalGeneration, T5Tokenizer, T5ForConditionalGeneration
BartTokenizer.from_pretrained("facebook/bart-large")
BartForConditionalGeneration.from_pretrained("facebook/bart-large", use_safetensors=False)
T5Tokenizer.from_pretrained("t5-large", local_files_only=True)
T5ForConditionalGeneration.from_pretrained("t5-large", local_files_only=True, use_safetensors=False)
import evaluate  # NeuSpeech's eval_decoding.py loads these metric scripts at import time
for m in ("sacrebleu", "cer", "wer"):
    evaluate.load(m)
print("wang env: HF weights, tokenizers and evaluate metrics cached and loadable")
PY
  # The CUDA build against this machine's driver and cards (reports only; no tensor goes to a GPU).
  "$W" -c "import torch; print('reading_eeg_wang: torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available(), '| archs', torch.cuda.get_arch_list())" >&2
  bench_mark_ok reading_eeg/env-wang "${ENV_INPUTS[@]}"
}

env_done_glim() {
  bench_is_ok reading_eeg/env-glim "${GLIM_INPUTS[@]}" || return 1
  [[ -x "$G" && "$(git -C "$RE_GLIM_SRC" rev-parse -q --verify HEAD 2>/dev/null)" == "$(lock_sha justin-xzliu__GLIM)" ]] \
    || return 1
  [[ -s "$(hf_snap "$FLAN" "$FLAN_REV" model.safetensors)" && -s "$(hf_snap "$MINILM" "$MINILM_REV" model.safetensors)" ]] \
    || return 1
  [[ "$TARGET" != E2.1 || "$(stat -c %s "$RE_GLIM_CKPT" 2>/dev/null)" == "$CKPT_BYTES" ]]
}

fetch_glim_checkpoint() {   # E2.1's official checkpoint; E2.6 trains its own
  local ck="$RE_GLIM_CKPT"
  if [[ "$(stat -c %s "$ck" 2>/dev/null)" != "$CKPT_BYTES" ]]; then
    mkdir -p "$(dirname "$ck")"
    if [[ "$(stat -c %s "$ck.part" 2>/dev/null)" != "$CKPT_BYTES" ]]; then
      bench_log "GLIM checkpoint from figshare ($CKPT_BYTES bytes)"
      curl -sSL --fail --retry 5 --connect-timeout 30 -C - -o "$ck.part" "$CKPT_URL" >&2
    fi
    mv "$ck.part" "$ck"
  fi
  if ! echo "$CKPT_MD5  $ck" | md5sum -c --quiet - >&2 || ! echo "$CKPT_SHA256  $ck" | sha256sum -c --quiet - >&2; then
    rm -f "$ck"; bench_die 1 "the GLIM checkpoint does not have figshare's md5 or the recorded sha256; removed it"
  fi
  bench_log "GLIM checkpoint: size, md5 (figshare) and sha256 ok"
}

step_env_glim() {
  bench_need_tools "${ENV_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  local core env="$SYNAPTEXT_ROOT/envs/reading_eeg_glim"
  mkdir -p "$RE_UPSTREAM"
  clone_pinned justin-xzliu__GLIM
  nice -n 10 uv python install --no-bin "$PY_GLIM" >&2 || nice -n 10 uv python install "$PY_GLIM" >&2   # uv < 0.8 has no --no-bin
  [[ -x "$G" ]] || uv venv -q --python "$PY_GLIM" "$env" >&2
  nice -n 10 uv pip sync -q --python "$G" --index-url "$PYPI_INDEX" "$HERE/lock/reading_eeg_glim.txt" >&2
  bench_log "env reading_eeg_glim: $("$G" -V 2>&1)"

  # flan-t5-large (GLIM loads it by name: hf_fetch.py points refs/main at the pinned commit) and MiniLM (by revision).
  core=$(bench_core_python)
  nice -n 10 "$core" -I "$(bench_repo)/families/listening_meg/hf_fetch.py" "$FLAN" "$FLAN_REV" "${FLAN_FILES[@]}" >&2
  nice -n 10 "$core" -I "$(bench_repo)/families/listening_meg/hf_fetch.py" "$MINILM" "$MINILM_REV" "${MINILM_FILES[@]}" >&2
  { echo "$FLAN_SHA  $(hf_snap "$FLAN" "$FLAN_REV" model.safetensors)"
    echo "$MINILM_SHA  $(hf_snap "$MINILM" "$MINILM_REV" model.safetensors)"; } | sha256sum -c --quiet - >&2 \
    || bench_die 1 "a GLIM weight file does not have the sha256 recorded in setup.sh"
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" "$G" - "$MINILM" "$MINILM_REV" >&2 <<'PY'
import sys
from transformers import AutoModel, AutoTokenizer, T5ForConditionalGeneration
AutoTokenizer.from_pretrained("google/flan-t5-large")
T5ForConditionalGeneration.from_pretrained("google/flan-t5-large")
AutoTokenizer.from_pretrained(sys.argv[1], revision=sys.argv[2])
AutoModel.from_pretrained(sys.argv[1], revision=sys.argv[2])
print("glim env: flan-t5-large and all-MiniLM-L6-v2 load offline")
PY
  [[ "$TARGET" != E2.1 ]] || fetch_glim_checkpoint
  "$G" -c "import torch; print('reading_eeg_glim: torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available(), '| archs', torch.cuda.get_arch_list())" >&2
  bench_mark_ok reading_eeg/env-glim "${GLIM_INPUTS[@]}"
}

# ---- data -----------------------------------------------------------------------------------------------------------
data_done() {   # the manifest `synaptext fetch --verify-only` wrote: every row ok (the rule of `synaptext run`'s data gate)
  local m="$SYNAPTEXT_DATA/_manifests/$1.tsv"
  [[ -f "$m" ]] && awk -F'\t' 'NR > 1 && NF { n++; if ($6 != "ok") bad++ } END { exit !(n > 0 && bad == 0) }' "$m"
}

step_data() {
  local ds="$1" gb py bench
  gb=$(data_gib "$ds")
  [[ "${SYNAPTEXT_YES:-}" == 1 ]] || bench_die 4 "$ds needs a download of about $gb GB into $SYNAPTEXT_DATA/zuco (ZuCo: OSF, most bytes from its Hugging Face mirror; sources and licence: pipeline/datasets/$ds.toml); set SYNAPTEXT_YES=1 to approve"
  bench_need_tools "${DATA_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_DATA" $(( gb << 30 ))
  py=$(bench_core_python); bench=$(bench_bin)
  mkdir -p "$SYNAPTEXT_DATA/zuco" "$SYNAPTEXT_RUNS/_downloads"
  bench_log "$ds: Matlab files from $ZUCO_HF_MIRROR where they match the OSF hashes"
  nice -n 10 "$py" -I "$HERE/hf_fill.py" "$ds" --dest "$SYNAPTEXT_DATA/zuco" --jobs "${SYNAPTEXT_JOBS:-8}" >&2
  bench_log "$ds: every md5 against OSF, the rest from OSF (log: $SYNAPTEXT_RUNS/_downloads/$ds.log)"
  if ! MIN_FREE_GB="$SYNAPTEXT_MIN_FREE_GB" JOBS="${SYNAPTEXT_JOBS:-8}" nice -n 10 bash "$HERE/download.sh" "$ds" \
       > "$SYNAPTEXT_RUNS/_downloads/$ds.log" 2>&1; then
    tail -n 20 "$SYNAPTEXT_RUNS/_downloads/$ds.log" >&2; bench_die 1 "download.sh $ds failed"
  fi
  tail -n 1 "$SYNAPTEXT_RUNS/_downloads/$ds.log" >&2
  "$bench" --repo "$(bench_repo)" fetch "$ds" --verify-only >&2
  data_done "$ds" || bench_die 1 "$ds: synaptext fetch --verify-only did not find every file ok"
}

# ---- prepare --------------------------------------------------------------------------------------------------------
pickle_inputs() {   # task -> the files whose change makes its pickle stale
  local m="$SYNAPTEXT_DATA/zuco/MANIFEST.tsv"
  [[ "$1" == task2-NR-2.0 ]] && m="$SYNAPTEXT_DATA/zuco/MANIFEST_zuco2.tsv"
  echo "$m" "$HERE/preprocess.sh" "$HERE/upstream.lock"
}

pickle_done() {
  local p="$RE_DERIVED/$1/pickle/$1-dataset.pickle" inputs
  read -ra inputs <<<"$(pickle_inputs "$1")"
  [[ -s "$p" && -s "$p.sha256" ]] && bench_is_ok "reading_eeg/pickle-$1" "${inputs[@]}" 2>/dev/null
}

step_prepare() { "step_prepare_$ENV"; }
prepare_done() { "prepare_done_$ENV"; }

step_prepare_wang() {
  local t todo=() inputs pids=() rc=0 n=0
  env_done || bench_die 1 "the reading_eeg_wang env is not set up: run setup.sh env $TARGET first"
  for t in $(tasks_of "$TARGET"); do pickle_done "$t" || todo+=("$t"); done
  (( ${#todo[@]} )) || return 0
  bench_need_tools "${PREP_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_DATA" $(( PREP_GIB << 30 ))
  mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup"
  for t in "${todo[@]}"; do
    bench_log "pickles of $t (log: $SYNAPTEXT_RUNS/reading_eeg/_setup/preprocess_$t.log)"
    bash "$HERE/preprocess.sh" "$t" > "$SYNAPTEXT_RUNS/reading_eeg/_setup/preprocess_$t.log" 2>&1 & pids+=($!)
    n=$(( n + 1 ))
    if (( n % ${RE_PREP_JOBS:-1} == 0 )); then for p in "${pids[@]}"; do wait "$p" || rc=1; done; pids=(); fi
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  for t in "${todo[@]}"; do
    tail -n 1 "$SYNAPTEXT_RUNS/reading_eeg/_setup/preprocess_$t.log" >&2
    if [[ -s "$RE_DERIVED/$t/pickle/$t-dataset.pickle.sha256" ]]; then
      read -ra inputs <<<"$(pickle_inputs "$t")"; bench_mark_ok "reading_eeg/pickle-$t" "${inputs[@]}"
    else rc=1; fi
  done
  (( rc == 0 )) || bench_die 1 "preprocessing failed; see the logs above"
}

prepare_done_wang() { local t; for t in $(tasks_of "$TARGET"); do pickle_done "$t" || return 1; done; }

glim_prep_inputs() {   # the files whose change makes GLIM's preprocessing stale: both corpora, the script, the clone
  echo "$SYNAPTEXT_DATA/zuco/MANIFEST.tsv" "$SYNAPTEXT_DATA/zuco/MANIFEST_zuco2.tsv" "$HERE/glim_prep.py" "$HERE/upstream.lock"
}

prepare_done_glim() {   # glim_prep.py writes counts.json last, after checking the counts against upstream's
  local inputs
  read -ra inputs <<<"$(glim_prep_inputs)"
  [[ -s "$GLIM_DERIVED/counts.json" && -s "$GLIM_DERIVED/zuco_eeg_label_8variants.df" \
     && -s "$GLIM_DERIVED/zuco_eeg_label_8variants.test.df" ]] && bench_is_ok reading_eeg/glim-prep "${inputs[@]}" 2>/dev/null
}

step_prepare_glim() {
  local inputs log="$SYNAPTEXT_RUNS/reading_eeg/_setup/glim_prep.log"
  env_done || bench_die 1 "the reading_eeg_glim env is not set up: run setup.sh env $TARGET first"
  data_done zuco1 && data_done zuco2 \
    || bench_die 1 "GLIM reads both ZuCo corpora: run setup.sh data zuco1 and setup.sh data zuco2 first"
  prepare_done_glim && return 0
  bench_need_tools "${PREP_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_DATA" $(( PREP_GIB << 30 ))
  mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup"
  bench_log "GLIM preprocessing: upstream's STEP3 and STEP4 notebooks (log: $log)"
  if ! ( source "$HERE/re_env.sh" glim && exec nice -n 10 python -u "$HERE/glim_prep.py" --zuco-root "$SYNAPTEXT_DATA/zuco" \
           --out "$GLIM_DERIVED" --src "$RE_GLIM_SRC" ) > "$log" 2>&1; then
    tail -n 20 "$log" >&2; bench_die 1 "glim_prep.py failed"
  fi
  tail -n 2 "$log" >&2
  read -ra inputs <<<"$(glim_prep_inputs)"
  bench_mark_ok reading_eeg/glim-prep "${inputs[@]}"
}

# ---- lock (maintainers) ---------------------------------------------------------------------------------------------
step_lock() {
  case "$ENV" in
    wang) bench_resolve_lock reading_eeg reading_eeg_wang "$PY_WANG" --find-links "$TORCH_CU111_LINKS" ;;
    glim) bench_resolve_lock reading_eeg reading_eeg_glim "$PY_GLIM" ;;
  esac
}

# ---- dispatch -------------------------------------------------------------------------------------------------------
case "$STEP" in
  lock)    step_lock ;;
  env)     if [[ -n "$CHECK" ]]; then env_done; exit; fi
           env_done && { bench_log "env for $TARGET: done"; exit 0; }; step_env ;;
  data)    if [[ -n "$CHECK" ]]; then data_done "$TARGET"; exit; fi
           data_done "$TARGET" && { bench_log "$TARGET: manifest complete"; exit 0; }; step_data "$TARGET" ;;
  prepare) if [[ -n "$CHECK" ]]; then prepare_done; exit; fi
           step_prepare ;;
esac
bench_log "$STEP $TARGET: done"
