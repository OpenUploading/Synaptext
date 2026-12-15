#!/usr/bin/env bash
# Set up the foundation-encoder experiments on any Linux machine: the entry `synaptext measure` calls (families/SETUP.md).
#
#   bash families/foundation/setup.sh env     <experiment> [--check]   E9.1 E9.2 E9.3
#   bash families/foundation/setup.sh data    <dataset>    [--check]   decomeg_eeg brennan2019 brennan2019_elec
#   bash families/foundation/setup.sh prepare <experiment> [--check]
#   bash families/foundation/setup.sh need    <experiment>
#   bash families/foundation/setup.sh lock    <experiment>
#
#   env      envs/foundation_ubm (Python 3.12, universal-brain 0.1.1 with neuralbench, neuralfetch, neuralset and
#            neuraltrain 0.5.0, torch +cu126), synced exactly to lock/foundation_ubm.txt; the universal-brain and neuroai
#            clones at the upstream.lock commits (pristine, for reading and for patches); the experiment's checkpoint at
#            its pinned revision in $SYNAPTEXT_ROOT/cache/hf (listening_meg/hf_fetch.py, hashes checked), loaded offline.
#            E9.1, E9.3: facebook/universal-brain-base. E9.2: the Large checkpoint, which is not released: exit 3.
#            E9.3 also: the targets' model, facebook/w2v-bert-2.0 at a pinned revision (MIT), loaded offline by
#            NeuralBench's Wav2VecBert extractor.
#   data     `synaptext fetch <dataset>`, each file checked against its sha256. Needs SYNAPTEXT_YES=1.
#            decomeg_eeg (E9.1, E9.2): the EEG part of DECOMEG (HF bcbl190626/SpanishBCBL at a pinned commit, 413
#            files, 12.79 GB, CC BY-NC 4.0). brennan2019 (E9.3; E4.6's manifest): NEMAR nm000180, 152 files, 2.89 GB,
#            CC BY 4.0. brennan2019_elec (E9.3): NEMAR's electrode file, 1,398 bytes.
#   prepare  E9.1: NeuralFetch's layout for Levy2026NoninvasiveEeg: $SYNAPTEXT_DATA/_neuralbench/Levy2026NoninvasiveEeg/
#            download -> $SYNAPTEXT_DATA/decomeg, and NeuralFetch's download marker for that study, so NeuralFetch reads the
#            fetched files and never downloads the whole repository (280 GB) itself. E9.3: brennan_layout.py links
#            NEMAR's files into NeuralFetch's Brennan2019Hierarchical layout under
#            $SYNAPTEXT_DATA/_neuralbench/Brennan2019Nemar/download (31 of the loader's 33 recordings; SPEC §6, E9.3).
#            NeuralBench's DATA_DIR is $SYNAPTEXT_DATA/_neuralbench (run_ubm.py).
#   need     one JSON line on stdout: the envs, datasets, tools, GiB and CUDA version the experiment's setup needs, and
#            the tools this machine lacks (exit 3 when any is missing); writes nothing (families/SETUP.md)
#   lock     maintainers only: resolves lock/foundation_ubm.in afresh in a scratch env with the env's Python and the
#            +cu126 torch wheel pages, and rewrites lock/foundation_ubm.txt (bench_resolve_lock in lib/workspace.sh).
#            Review the diff and commit it in a PR; `env` then syncs the env to it.
#
# --check: exit 0 when that step is done, 1 when not; no network, no builds, no downloads.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"

usage() {
  bench_die 2 "usage: setup.sh env|prepare <E9.1|E9.2|E9.3> [--check] | setup.sh data <decomeg_eeg|brennan2019|brennan2019_elec> [--check] | setup.sh need|lock <E9.1|E9.2|E9.3>"
}
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in
  env|prepare|need|lock) case "$TARGET" in E9.1|E9.2|E9.3) ;; *) usage ;; esac ;;
  data) case "$TARGET" in decomeg_eeg|brennan2019|brennan2019_elec) ;; *) usage ;; esac ;;
  *) usage ;;
esac

ENV_NAME=foundation_ubm
PY_UBM=3.12.12                       # universal-brain 0.1.1: requires-python >= 3.12
LOCK="$HERE/lock/$ENV_NAME.txt"
PY="$SYNAPTEXT_ROOT/envs/$ENV_NAME/bin/python"
UP="$SYNAPTEXT_ROOT/upstream"
HFC="$SYNAPTEXT_ROOT/cache/hf"           # what run_ubm.py passes as HF_HOME
HF_FETCH="$REPO/families/listening_meg/hf_fetch.py"   # the bench's pinned-revision HF fetch (stdlib only)
# The released checkpoints (families/foundation/SPEC.md §2). E9.2's Large is not public (HF API 401, 2026-12-11).
UBM_BASE_HF=facebook/universal-brain-base@dacd78fe5461a94a094c3fbba84858eff74de3a7   # load_encoder size "base"
UBM_FILES=(config.json model.safetensors)
# E9.3's targets: w2v-BERT 2.0 (eeg/speech config: Wav2VecBert, facebook/w2v-bert-2.0), MIT, not gated
W2V_BERT_HF=facebook/w2v-bert-2.0@da985ba0987f70aaeb84a80f2851cfac8c697a7b
W2V_BERT_FILES=(config.json preprocessor_config.json model.safetensors)
CLONES=(facebookresearch__universal-brain facebookresearch__neuroai)
# torch, torchvision and torchaudio +cu126 builds: one find-links page per package
TORCH_PAGES=(--find-links "$TORCH_CU126_LINKS" --find-links "${TORCH_CU126_LINKS%torch/}torchvision/"
             --find-links "${TORCH_CU126_LINKS%torch/}torchaudio/" --index-strategy unsafe-best-match)

# What each step needs: the steps check these, and `need` reports them. PyICU (a DECOMEG loader requirement) builds
# from source against the system ICU: g++ and pkg-config, and libicu-dev, which step_env checks through pkg-config.
ENV_TOOLS=(git curl uv sha256sum xargs g++ pkg-config)
ENV_GIB=15     # torch +cu126 with its CUDA wheels and the NeuralBench stack, about 10 GB (estimate); weights 0.52 GB
CACHE_GIB=15   # NeuralBench's preprocessed cache at 200 Hz and the runs' outputs (estimate)
datasets_of() { case "$1" in E9.3) echo brennan2019 brennan2019_elec ;; *) echo decomeg_eeg ;; esac; }   # experiments.toml
data_gib() { case "$1" in E9.3) echo 6 ;; *) echo 13 ;; esac; }   # 2.89 GB + w2v-BERT 2.32 GB; 12.79 GB

if [[ "$STEP" == need ]]; then
  bench_need_report foundation "$TARGET" "$ENV_NAME" "$(datasets_of "$TARGET")" \
    $(( ENV_GIB + $(data_gib "$TARGET") + CACHE_GIB )) 12.6 "${ENV_TOOLS[@]}"
  exit 0
fi

export UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python"
export UV_PYTHON_DOWNLOADS=manual
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

checkpoint_of() { case "$1" in E9.1|E9.3) echo "$UBM_BASE_HF" ;; *) echo "" ;; esac; }
large_unreleased() {
  bench_die 3 "E9.2 needs facebook/universal-brain-large, which Meta has not released (families/foundation/SPEC.md §2); nothing to set up yet"
}
lock_spec() { grep -v '^\s*#' "$HERE/upstream.lock" | awk -v d="$1" '$2 == d {print $1}'; }

# ---- env ------------------------------------------------------------------------------------------------------------
env_inputs() { echo "$LOCK" "$HERE/upstream.lock" "$HERE/setup.sh" "$HF_FETCH"; }
hf_cached() {   # repo@revision file...: refs/main is the revision, every file resolves (local reads only)
  local repo="${1%@*}" rev="${1#*@}" root f; shift
  root="$HFC/hub/models--${repo//\//--}"
  [[ "$(cat "$root/refs/main" 2>/dev/null)" == "$rev" ]] || return 1
  for f in "$@"; do [[ -f "$root/snapshots/$rev/$f" ]] || return 1; done
}
env_done() {
  local d spec inputs ckpt
  ckpt=$(checkpoint_of "$TARGET"); [[ -n "$ckpt" ]] || return 1
  read -ra inputs <<<"$(env_inputs | xargs)"
  bench_is_ok "foundation/env-$ENV_NAME" "${inputs[@]}" || return 1
  [[ -x "$PY" ]] || return 1
  hf_cached "$ckpt" "${UBM_FILES[@]}" || return 1
  [[ "$TARGET" != E9.3 ]] || hf_cached "$W2V_BERT_HF" "${W2V_BERT_FILES[@]}" || return 1
  for d in "${CLONES[@]}"; do
    spec=$(lock_spec "$d")
    [[ "$(git -C "$UP/$d" rev-parse -q --verify HEAD 2>/dev/null)" == "${spec#*@}" ]] || return 1
  done
}

clone() {   # clone-dir: pristine clone at the upstream.lock sha
  local d="$UP/$1" spec sha
  spec=$(lock_spec "$1"); [[ -n "$spec" ]] || bench_die 1 "$1 is not in upstream.lock"
  sha=${spec#*@}
  if [[ ! -d "$d/.git" ]]; then git init -q "$d"; git -C "$d" remote add origin "https://github.com/${spec%@*}.git"; fi
  if [[ "$(git -C "$d" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$sha" ]]; then
    git -C "$d" fetch -q --depth 1 origin "$sha" || bench_die 1 "git fetch ${spec%@*}@$sha failed"
    git -C "$d" checkout -q --detach "$sha"
  fi
  git -C "$d" diff --quiet HEAD || bench_die 1 "$d has local edits; the pinned clone must stay pristine"
  bench_log "upstream $1 @ $sha"
}

step_env() {
  local d core inputs ckpt
  [[ "$TARGET" != E9.2 ]] || large_unreleased
  [[ -f "$LOCK" ]] || bench_die 1 "no lock/$ENV_NAME.txt yet: a maintainer runs setup.sh lock $TARGET on a node and commits it"
  bench_need_tools "${ENV_TOOLS[@]}"
  pkg-config --exists icu-uc icu-i18n \
    || bench_die 3 "missing on this machine: the ICU development files that PyICU builds against. Install them, then run again: libicu-dev: apt-get install libicu-dev (Debian, Ubuntu) or dnf install libicu-devel (Fedora, RHEL)"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  mkdir -p "$UP"
  for d in "${CLONES[@]}"; do clone "$d"; done
  # A failing uv call exits 1, as families/SETUP.md says, never with uv's own code (2 means usage to `synaptext`).
  nice -n 10 uv python install --no-bin "$PY_UBM" >&2 || nice -n 10 uv python install "$PY_UBM" >&2 \
    || bench_die 1 "uv python install $PY_UBM failed"   # the second form: uv < 0.8 has no --no-bin
  [[ -x "$PY" ]] || uv venv -q --python "$PY_UBM" "$SYNAPTEXT_ROOT/envs/$ENV_NAME" >&2 || bench_die 1 "uv venv failed"
  nice -n 10 uv pip sync -q --python "$PY" --index-url "$PYPI_INDEX" "${TORCH_PAGES[@]}" "$LOCK" >&2 \
    || bench_die 1 "uv pip sync of lock/$ENV_NAME.txt failed"
  "$PY" -c "import torch; print('$ENV_NAME: torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available())" >&2 \
    || bench_die 1 "envs/$ENV_NAME cannot import torch"
  ckpt=$(checkpoint_of "$TARGET")
  core=$(bench_core_python)
  HF_HOME="$HFC" nice -n 10 "$core" -I "$HF_FETCH" "${ckpt%@*}" "${ckpt#*@}" "${UBM_FILES[@]}" >&2 \
    || bench_die 1 "fetching ${ckpt} failed"
  # The checkpoint loads offline from the cache, as NeuralBench will load it (hf://<repo>@<revision>).
  HF_HOME="$HFC" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" -c "
from universal_brain import load_encoder
size = '${ckpt%@*}'.rsplit('-', 1)[1]   # facebook/universal-brain-<size>
m = load_encoder(size, device='eeg', revision='${ckpt#*@}')
print('universal-brain checkpoint ok:', sum(p.numel() for p in m.parameters()), 'parameters (eeg encoder)')
import neuralbench, neuralfetch.studies.levy2026noninvasive as l
print('imports ok: neuralbench', neuralbench.__file__, '| DECOMEG loader', l.__file__)" >&2 \
    || bench_die 1 "envs/$ENV_NAME cannot load ${ckpt} offline"
  if [[ "$TARGET" == E9.3 ]]; then
    HF_HOME="$HFC" nice -n 10 "$core" -I "$HF_FETCH" "${W2V_BERT_HF%@*}" "${W2V_BERT_HF#*@}" "${W2V_BERT_FILES[@]}" >&2 \
      || bench_die 1 "fetching ${W2V_BERT_HF} failed"
    HF_HOME="$HFC" HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" nice -n 10 "$PY" -c "
from transformers import AutoConfig, AutoFeatureExtractor
c = AutoConfig.from_pretrained('${W2V_BERT_HF%@*}'); AutoFeatureExtractor.from_pretrained('${W2V_BERT_HF%@*}')
print('w2v-BERT 2.0 offline ok:', c.model_type, c.num_hidden_layers, 'layers')
import neuralfetch.studies.brennan2019hierarchical as b
print('Brennan loader', b.__file__)" >&2 || bench_die 1 "envs/$ENV_NAME cannot read ${W2V_BERT_HF} offline"
  fi
  read -ra inputs <<<"$(env_inputs | xargs)"
  bench_mark_ok "foundation/env-$ENV_NAME" "${inputs[@]}"
}

# ---- data -----------------------------------------------------------------------------------------------------------
data_done() {   # the manifest `synaptext fetch` wrote: every row ok (the rule of `synaptext run`'s data gate)
  local m="$SYNAPTEXT_DATA/_manifests/$1.tsv"
  [[ -f "$m" ]] && awk -F'\t' 'NR > 1 && NF { n++; if ($6 != "ok") bad++ } END { exit !(n > 0 && bad == 0) }' "$m"
}

data_what() {
  case "$1" in
    brennan2019) echo "Brennan & Hale 2019 EEG from NEMAR nm000180 plus Deep Blue's CSV and v1's proc.zip, 152 files, 2.89 GB, CC BY 4.0" ;;
    brennan2019_elec) echo "NEMAR nm000180's electrode file, 1,398 bytes, CC BY 4.0" ;;
    *) echo "DECOMEG EEG part, HF bcbl190626/SpanishBCBL, 413 files, 12.79 GB, CC BY-NC 4.0: non-commercial" ;;
  esac
}

step_data() {
  local ds="$1" bench log
  [[ "${SYNAPTEXT_YES:-}" == 1 ]] || bench_die 4 "$ds needs a download into $SYNAPTEXT_DATA ($(data_what "$ds"); see pipeline/datasets/$ds.toml and \`synaptext fetch $ds --dry-run\`); set SYNAPTEXT_YES=1 to approve"
  bench=$(bench_bin)
  mkdir -p "$SYNAPTEXT_RUNS/_downloads"; log="$SYNAPTEXT_RUNS/_downloads/$ds.log"
  bench_log "$ds: downloading (log: $log)"
  "$bench" --repo "$REPO" fetch "$ds" > "$log" 2>&1 || { tail -n 20 "$log" >&2; bench_die 1 "synaptext fetch $ds failed"; }
  tail -n 3 "$log" >&2
  data_done "$ds" || bench_die 1 "$ds: the manifest does not have every file ok"
}

# ---- prepare --------------------------------------------------------------------------------------------------------
DECOMEG="$SYNAPTEXT_DATA/decomeg"
NB_STUDY="$SYNAPTEXT_DATA/_neuralbench/Levy2026NoninvasiveEeg"
# NeuralFetch's marker for a complete Huggingface download of the study (BaseDownload.get_success_file at 0.5.0):
# download/<backend>_<study>_success_download.txt holding the include/exclude selection, here none.
NF_MARKER="huggingface_SpanishBCBL_success_download.txt"
NF_SELECTION='{"exclude": [], "include": []}'
N_VHDR=117     # the loader asserts 117 EEG headers (Levy2026NoninvasiveEeg._get_all_files)

# E9.3: NEMAR nm000180 in NeuralFetch's Brennan2019Hierarchical layout (brennan_layout.py; nb_driver.py Brennan2019Nemar)
BRENNAN="$SYNAPTEXT_DATA/brennan2019"
BRENNAN_STUDY="$SYNAPTEXT_DATA/_neuralbench/Brennan2019Nemar"
brennan_layout() {   # [--check]
  "$(bench_core_python)" -I "$HERE/brennan_layout.py" "$BRENNAN/nm000180" "$BRENNAN/deepblue" \
    "$SYNAPTEXT_DATA/brennan2019_elec" "$BRENNAN_STUDY" "$@"
}

prepare_done() {
  [[ "$TARGET" != E9.2 ]] || return 1
  if [[ "$TARGET" == E9.3 ]]; then
    data_done brennan2019 && data_done brennan2019_elec && brennan_layout --check >/dev/null 2>&1
    return
  fi
  data_done decomeg_eeg || return 1
  [[ -L "$NB_STUDY/download" && "$(readlink "$NB_STUDY/download")" == "$DECOMEG" ]] || return 1
  [[ "$(cat "$DECOMEG/$NF_MARKER" 2>/dev/null)" == "$NF_SELECTION" ]] || return 1
  [[ "$(find "$DECOMEG/EEG/EEG" -maxdepth 1 -name '*_DECOMEG_*.vhdr' 2>/dev/null | wc -l | tr -d ' ')" == "$N_VHDR" ]]
}

step_prepare() {
  [[ "$TARGET" != E9.2 ]] || large_unreleased
  if [[ "$TARGET" == E9.3 ]]; then
    local ds
    for ds in brennan2019 brennan2019_elec; do
      data_done "$ds" || bench_die 1 "$ds is not downloaded: run setup.sh data $ds first"
    done
    brennan_layout >&2 || bench_die 1 "prepare E9.3: brennan_layout.py failed"
    prepare_done || bench_die 1 "prepare E9.3 did not finish: the layout under $BRENNAN_STUDY is incomplete"
    return
  fi
  data_done decomeg_eeg || bench_die 1 "decomeg_eeg is not downloaded: run setup.sh data decomeg_eeg first"
  mkdir -p "$NB_STUDY"
  ln -sfn "$DECOMEG" "$NB_STUDY/download"
  printf '%s' "$NF_SELECTION" > "$DECOMEG/$NF_MARKER"
  prepare_done || bench_die 1 "prepare $TARGET did not finish: expected $N_VHDR EEG headers under $DECOMEG/EEG/EEG"
}

# ---- lock (maintainers) ---------------------------------------------------------------------------------------------
step_lock() {
  bench_need_tools "${ENV_TOOLS[@]}"
  bench_resolve_lock foundation "$ENV_NAME" "$PY_UBM" "${TORCH_PAGES[@]}"
}

# ---- dispatch -------------------------------------------------------------------------------------------------------
case "$STEP" in
  env)     if [[ -n "$CHECK" ]]; then env_done; exit; fi
           env_done && { bench_log "env for $TARGET: done"; exit 0; }; step_env ;;
  data)    if [[ -n "$CHECK" ]]; then data_done "$TARGET"; exit; fi
           data_done "$TARGET" && { bench_log "$TARGET: manifest complete"; exit 0; }; step_data "$TARGET" ;;
  prepare) if [[ -n "$CHECK" ]]; then prepare_done; exit; fi
           step_prepare ;;
  lock)    step_lock ;;
esac
bench_log "$STEP $TARGET: done"
