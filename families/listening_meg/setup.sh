#!/usr/bin/env bash
# Set up the listening MEG experiments on any Linux machine: the entry `synaptext measure` calls (families/SETUP.md).
#
#   bash families/listening_meg/setup.sh env     <experiment> [--check]   E4.1 E4.2 E4.3 E4.10 E4.12 E4.4 E4.5 E4.6
#   bash families/listening_meg/setup.sh data    <dataset>    [--check]   libribrain gwilliams2022 brennan2019
#   bash families/listening_meg/setup.sh prepare <experiment> [--check]
#   bash families/listening_meg/setup.sh need    <experiment>
#   bash families/listening_meg/setup.sh lock    <experiment>
#
#   env      E4.1, E4.2: envs/listening_meg_pnpl (Python 3.10, torch +cu126), frozen-pnpl and libribrain-experiments
#                        clones with their patch series
#            E4.3, E4.10: envs/listening_meg_xl (Python 3.12, torch +cu126), the MEG-XL clone with its patch series,
#                        MEG-XL checkpoints and t5-large at pinned revisions (hf_fetch.py, hashes checked) in
#                        $SYNAPTEXT_ROOT/cache/hf
#            E4.12:      E4.3's env as above, and envs/listening_meg_sb2t (Python 3.11, torch +cu124) with the
#                        SimpleB2T clone (used as is; the xl runs import its synthetic-signal generator, the sb2t env
#                        its isolated decoder); two envs, two markers. Its prepare step is E4.3's
#            E4.4, E4.5, E4.6: envs/listening_meg_bm (Python 3.8, torch +cu113), the brainmagick clone with its patch
#                        series (patch 03 is E4.5's controls, off by default), wav2vec 2.0
#                        (facebook/wav2vec2-large-xlsr-53 at a pinned revision, hf_fetch.py, hashes checked) in
#                        $SYNAPTEXT_ROOT/cache/hf; one env, one marker. E4.5's MEG-XL side (run_e45_megxl.py) runs
#                        in the core env and needs no env of its own
#            Every env is synced exactly to lock/<env>.txt. Clones are pinned by upstream.lock and stay pristine. Each
#            clone's patches (patches/series) are applied in order to a worktree under $SYNAPTEXT_ROOT/upstream/_patched/
#            (patch_series.sh), and --check checks that worktree against the pinned commit plus the series in order.
#   data     `synaptext fetch <dataset>`: libribrain from HF pnpl/LibriBrain at a pinned commit (CC BY-NC 4.0);
#            gwilliams2022 (MEG-MASC, about 107 GB) from OSF, or with MEGMASC_FETCH=ranged through fetch_megmasc.py's
#            ranged streams and then `synaptext fetch --verify-only`; brennan2019 (2.89 GB) from NEMAR nm000180's S3 and
#            Deep Blue's CSV from a GitHub copy, each file checked against its sha256. Needs SYNAPTEXT_YES=1.
#   prepare  E4.3, E4.10, E4.12: libribrain/serialized/SherlockN links and meg_sensors_information.json (make_sensor_info.py,
#                        two FIF headers from HF); E4.4, E4.5: the per-project completion files brainmagick's study
#                        loader checks under gwilliams2022/download/; E4.1, E4.2: nothing.
#            E4.5 also reads what no step here makes: E4.4's saved evaluations and preprocessing cache, and E4.3's
#                        saved test predictions (docs/experiments.md, "E4.5 controls"). `synaptext measure` cannot
#                        finish it yet (crates/bench-cli/src/measure/recipes.rs, NOT_FINISHABLE).
#            E4.6:       check_brennan.py (core env) writes brennan2019/check.json, with every recording left out and
#                        its reason, and used.txt; then brainmagick's study layout under brennan2019/download/: proc/,
#                        audio/ and Deep Blue's CSV as links, nm000180/sub-<nnn> links for exactly the used recordings
#                        (patch 02's `iter` skips the others), and `_prepare`'s two marker files, so brainmagick never
#                        contacts Deep Blue. A recording that fails the check stops the step (exit 1). Done when its
#                        marker matches check.json, used.txt, the manifest and the scripts, and the layout matches
#                        used.txt; run again, it returns at once.
#   need     one JSON line on stdout: the envs, datasets, tools, GiB and CUDA version the experiment's setup needs, and
#            the tools this machine lacks (exit 3 when any is missing); writes nothing (families/SETUP.md)
#   lock     maintainers only: resolves the experiment's lock/listening_meg_<env>.in afresh in a scratch env, with the
#            env's own Python and torch wheel index, and rewrites lock/listening_meg_<env>.txt (bench_resolve_lock in
#            lib/workspace.sh). Review the diff and commit it in a PR; `env` then syncs the env to it. Never called by
#            `synaptext measure`.
#
# --check: exit 0 when that step is done, 1 when not; no network, no builds, no downloads.
# The run modules read the models from $SYNAPTEXT_ROOT/cache/hf, so this script puts them there whatever HF_HOME is.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"

usage() {
  bench_die 2 "usage: setup.sh env|prepare <E4.1|E4.2|E4.3|E4.10|E4.12|E4.4|E4.5|E4.6> [--check] | setup.sh data <libribrain|gwilliams2022|brennan2019> [--check] | setup.sh need|lock <E4.1|E4.2|E4.3|E4.10|E4.12|E4.4|E4.5|E4.6>"
}
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in
  env|prepare|need|lock) case "$TARGET" in E4.1|E4.2|E4.3|E4.10|E4.12|E4.4|E4.5|E4.6) ;; *) usage ;; esac ;;
  data) case "$TARGET" in libribrain|gwilliams2022|brennan2019) ;; *) usage ;; esac ;;
  *) usage ;;
esac
case "$TARGET" in
  E4.1|E4.2) ENV=pnpl ;;
  E4.3|E4.10) ENV=xl ;;
  # E4.12: MEG-XL on synthetic input (the xl env, the patch series, the SimpleB2T clone for its generator) and
  # SimpleB2T's isolated decoder (envs/listening_meg_sb2t)
  E4.12) ENV=xl ;;
  # E4.5's controls are E4.4's brainmagick runs with patch 03's switches; E4.6 runs E4.4's env on Brennan 2019
  E4.4|E4.5|E4.6) ENV=bm ;;
esac
ENVS="${ENV:-}"; [[ "$TARGET" != E4.12 ]] || ENVS="xl sb2t"   # the envs `env`, `need` and `--check` cover (none for `data`)

# What each step needs: the steps check these, and `need` reports them (prepare writes only links and small files).
ENV_TOOLS=(git curl uv sha256sum xargs)
DATA_TOOLS=(curl)
ENV_GIB=25   # an env is 6-10 GB, the MEG-XL checkpoints and T5 about 6 GB (all three envs measured 18 GiB, red_yam)
data_gib() { case "$1" in libribrain) echo 56 ;; gwilliams2022) echo 100 ;; brennan2019) echo 3 ;; esac; }   # 59.7 GB; about 107 GB; 2.89 GB
datasets_of() { case "$1" in E4.4|E4.5) echo gwilliams2022 ;; E4.6) echo brennan2019 ;; *) echo libribrain ;; esac; }   # pipeline/experiments.toml
cuda_min() { case "$1" in bm) echo 11.3 ;; sb2t) echo 12.4 ;; *) echo 12.6 ;; esac; }   # torch +cu113 (bm: E4.4, E4.6), +cu124 (sb2t), +cu126 (pnpl, xl)

if [[ "$STEP" == need ]]; then
  ds=$(datasets_of "$TARGET")
  read -ra env_list <<< "$ENVS"   # a bash builtin: `need` runs with only the tools it reports on PATH
  bench_need_report listening_meg "$TARGET" "$(for e in "${env_list[@]}"; do printf 'listening_meg_%s ' "$e"; done)" "$ds" \
    "$(( ENV_GIB * ${#env_list[@]} + $(data_gib "$ds") ))" "$(cuda_min "$ENV")" "${ENV_TOOLS[@]}" "${DATA_TOOLS[@]}"
  exit 0
fi

export UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python"
export UV_PYTHON_DOWNLOADS=manual
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
UP="$SYNAPTEXT_ROOT/upstream"
HFC="$SYNAPTEXT_ROOT/cache/hf"                    # what run_megxl.py and run_brainmagick.py pass as HF_HOME
PY_PNPL=3.10.22
PY_BM=3.8.20    # brainmagick requirements.txt: "python 3.8 (p3.9 not supported ...)"
PY_XL=3.12.12   # MEG-XL README: conda create -n megxlenv python=3.12.12
PY_SB2T=3.11.11 # SimpleB2T README: Python 3.11 (pyproject: >=3.11,<3.13)
TORCH_CU124_LINKS="${TORCH_CU124_LINKS:-https://download.pytorch.org/whl/cu124/torch/}"   # SimpleB2T pins torch 2.5.1
# and torchvision 0.20.1 (its MLP head); the +cu124 torchvision wheels are on a page of their own
TORCHVISION_CU124_LINKS="${TORCHVISION_CU124_LINKS:-https://download.pytorch.org/whl/cu124/torchvision/}"
MEGXL_HF=pnpl/MEG-XL@79838987b0fea6bd55bb9b4cccbe1e6f59e97362        # meg-xl-med.ckpt, meg-xl-med-v2.ckpt (SPEC B2)
T5_HF=google-t5/t5-large@150ebc2c4b72291e770f58e6057481c8d2ed331a    # MEG-XL loads it as 't5-large' (layer 12)
# the hub's main since 2022-03-18; refs/main in the earlier identity runs
W2V_HF=facebook/wav2vec2-large-xlsr-53@c3f9d884181a224a6ac87bf8885c84d1cff3384f
MEGXL_FILES=(README.md meg-xl-med.ckpt meg-xl-med-v2.ckpt)
T5_FILES=(config.json generation_config.json spiece.model tokenizer.json pytorch_model.bin)
W2V_FILES=(config.json preprocessor_config.json pytorch_model.bin)

clones_of() {   # env -> clone dirs; their patches, in order, are in patches/series
  case "$1" in
    pnpl) echo neural-processing-lab__frozen-pnpl neural-processing-lab__libribrain-experiments ;;
    bm) echo facebookresearch__brainmagick ;;
    xl) echo neural-processing-lab__MEG-XL ;;
    sb2t) echo neural-processing-lab__SimpleB2T ;;   # used as is (no patch); E4.12's xl runs import its generator
  esac
}
# shellcheck source=patch_series.sh
source "$HERE/patch_series.sh"
lock_spec() { grep -v '^\s*#' "$HERE/upstream.lock" | awk -v d="$1" '$2 == d {print $1}'; }
env_inputs() {
  local d n
  echo "$HERE/lock/listening_meg_$1.txt" "$HERE/upstream.lock" "$HERE/setup.sh" "$HERE/patch_series.sh" "$HERE/patches/series"
  [[ "$1" == pnpl || "$1" == sb2t ]] || echo "$HERE/hf_fetch.py"   # bm and xl fetch their models with it
  for d in $(clones_of "$1"); do for n in $(series_names "$d"); do echo "$HERE/patches/$n.diff"; done; done
  return 0
}
envpy() { echo "$SYNAPTEXT_ROOT/envs/listening_meg_$1/bin/python"; }
hf_cached() {   # repo@revision cache-id file...: refs/main is the revision, every file resolves (local reads only)
  local rev="${1#*@}" root="$HFC/hub/models--${2//\//--}" f; shift 2
  [[ "$(cat "$root/refs/main" 2>/dev/null)" == "$rev" ]] || return 1
  for f in "$@"; do [[ -f "$root/snapshots/$rev/$f" ]] || return 1; done
}
models_cached() {   # env: the pretrained models its runs load offline are in $HFC at the pinned revisions
  case "$1" in
    bm) hf_cached "$W2V_HF" "${W2V_HF%@*}" "${W2V_FILES[@]}" ;;
    xl) hf_cached "$MEGXL_HF" "${MEGXL_HF%@*}" "${MEGXL_FILES[@]}" && hf_cached "$T5_HF" t5-large "${T5_FILES[@]}" ;;
  esac
}

# ---- env ------------------------------------------------------------------------------------------------------------
env_done() {
  local d spec inputs
  read -ra inputs <<<"$(env_inputs "$ENV" | xargs)"
  bench_is_ok "listening_meg/env-$ENV" "${inputs[@]}" || return 1
  [[ -x "$(envpy "$ENV")" ]] || return 1
  models_cached "$ENV" || return 1
  for d in $(clones_of "$ENV"); do
    spec=$(lock_spec "$d")
    [[ "$(git -C "$UP/$d" rev-parse -q --verify HEAD 2>/dev/null)" == "${spec#*@}" ]] || return 1
    # the worktree is the pinned commit with exactly the clone's series applied, in order
    if [[ -n "$(series_names "$d")" ]]; then series_check "$d" || return 1; fi
  done
}

clone() {   # clone-dir: pristine clone at the upstream.lock sha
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

build_env() {   # env python-version find-links [more find-links]
  local name="listening_meg_$1" py p more=()
  [[ -z "${4:-}" ]] || more=(--find-links "$4")
  py=$(envpy "$1")
  nice -n 10 uv python install --no-bin "$2" >&2 || nice -n 10 uv python install "$2" >&2   # uv < 0.8: no --no-bin
  [[ -x "$py" ]] || uv venv -q --python "$2" "$SYNAPTEXT_ROOT/envs/$name" >&2
  nice -n 10 uv pip sync -q --python "$py" --index-url "$PYPI_INDEX" --find-links "$3" ${more[@]+"${more[@]}"} \
    --index-strategy unsafe-best-match "$HERE/lock/$name.txt" >&2
  "$py" -c "import torch; print('$name: torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available(), '| archs', torch.cuda.get_arch_list())" >&2
}

step_env() {
  local d msg core inputs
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
    pnpl)
      build_env pnpl "$PY_PNPL" "$TORCH_CU126_LINKS"
      PYTHONPATH="$UP/_patched/neural-processing-lab__frozen-pnpl:$UP/_patched/neural-processing-lab__libribrain-experiments" \
        WANDB_MODE=offline CUDA_VISIBLE_DEVICES="" "$(envpy pnpl)" -c \
        "import pnpl.datasets, libribrain_experiments.utils, lightning, pytorch_lightning; print('imports ok: pnpl', pnpl.datasets.__file__)" >&2 ;;
    bm)
      build_env bm "$PY_BM" "$TORCH_CU113_LINKS"
      # E4.4 needs one pretrained model, wav2vec 2.0 (feature Wav2VecTransformer); spaCy models are not used by it.
      # run_brainmagick.py loads it by name with HF_HUB_OFFLINE=1, so the revision is the one refs/main names here.
      core=$(bench_core_python)
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${W2V_HF%@*}" "${W2V_HF#*@}" "${W2V_FILES[@]}" >&2
      HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" nice -n 10 "$(envpy bm)" -c \
        "from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor as E; E.from_pretrained('${W2V_HF%@*}'); m = Wav2Vec2Model.from_pretrained('${W2V_HF%@*}'); print('wav2vec ok:', sum(p.numel() for p in m.parameters()), 'parameters')" >&2
      (cd "$UP/_patched/facebookresearch__brainmagick" && WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="" "$(envpy bm)" -c \
        "import bm.train, bm.studies.gwilliams2022; print('imports ok: bm', bm.train.__file__)" >&2) ;;
    xl)
      build_env xl "$PY_XL" "$TORCH_CU126_LINKS"
      # The fine-tuning script loads the MEG-XL checkpoint from a path and T5-large with from_pretrained('t5-large').
      # T5 as pytorch_model.bin only, never model.safetensors (an older transformers in a shared cache prefers it).
      core=$(bench_core_python)
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${MEGXL_HF%@*}" "${MEGXL_HF#*@}" "${MEGXL_FILES[@]}" >&2
      HF_HOME="$HFC" nice -n 10 "$core" -I "$HERE/hf_fetch.py" "${T5_HF%@*}" "${T5_HF#*@}" --cache-as t5-large \
        "${T5_FILES[@]}" >&2
      HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" nice -n 10 "$(envpy xl)" -c \
        "from transformers import T5EncoderModel, T5Tokenizer; T5Tokenizer.from_pretrained('t5-large'); m = T5EncoderModel.from_pretrained('t5-large'); print('t5-large ok:', sum(p.numel() for p in m.parameters()), 'encoder parameters')" >&2
      d="$UP/neural-processing-lab__MEG-XL"; [[ -d "$UP/_patched/neural-processing-lab__MEG-XL" ]] && d="$UP/_patched/neural-processing-lab__MEG-XL"
      (cd "$d" && WANDB_MODE=disabled CUDA_VISIBLE_DEVICES="" "$(envpy xl)" -c \
        "import brainstorm.evaluate_criss_cross_word_classification as e; print('imports ok: MEG-XL', e.__file__)" >&2) ;;
    sb2t)
      # E4.12's independent decoder: SimpleB2T's model, layout and loss, imported from the pristine clone (the package
      # is not installed; sb2t_train.py puts the clone on sys.path). Its vendor/ files are CC BY-NC 4.0.
      build_env sb2t "$PY_SB2T" "$TORCH_CU124_LINKS" "$TORCHVISION_CU124_LINKS"
      (cd "$UP/neural-processing-lab__SimpleB2T" && CUDA_VISIBLE_DEVICES="" "$(envpy sb2t)" -c \
        "import simpleb2t.models, simpleb2t.synthetic, simpleb2t.vendor.simpleconv, simpleb2t.vendor.loss; print('imports ok: SimpleB2T', simpleb2t.models.__file__)" >&2)
      (cd "$UP/neural-processing-lab__SimpleB2T" && CUDA_VISIBLE_DEVICES="" "$(envpy xl)" -c \
        "import simpleb2t.synthetic; print('imports ok in the MEG-XL env: SimpleB2T generator', simpleb2t.synthetic.__file__)" >&2) ;;
  esac
  read -ra inputs <<<"$(env_inputs "$ENV" | xargs)"
  bench_mark_ok "listening_meg/env-$ENV" "${inputs[@]}"
}

# ---- data -----------------------------------------------------------------------------------------------------------
data_done() {   # the manifest `synaptext fetch` wrote: every row ok (the rule of `synaptext run`'s data gate)
  local m="$SYNAPTEXT_DATA/_manifests/$1.tsv"
  [[ -f "$m" ]] && awk -F'\t' 'NR > 1 && NF { n++; if ($6 != "ok") bad++ } END { exit !(n > 0 && bad == 0) }' "$m"
}

step_data() {
  local ds="$1" bench log
  [[ "${SYNAPTEXT_YES:-}" == 1 ]] || bench_die 4 "$ds needs a download into $SYNAPTEXT_DATA ($(case "$ds" in libribrain) echo "LibriBrain serialised H5, CC BY-NC 4.0";; brennan2019) echo "Brennan & Hale 2019 EEG from NEMAR nm000180 plus Deep Blue's CSV and v1's proc.zip, 152 files, 2.89 GB, CC BY 4.0";; *) echo "MEG-MASC, about 107 GB, CC0 per OSF";; esac); see pipeline/datasets/$ds.toml and \`synaptext fetch $ds --dry-run\`); set SYNAPTEXT_YES=1 to approve"
  bench_need_tools "${DATA_TOOLS[@]}"
  bench=$(bench_bin)
  mkdir -p "$SYNAPTEXT_RUNS/_downloads"; log="$SYNAPTEXT_RUNS/_downloads/$ds.log"
  bench_log "$ds: downloading (log: $log)"
  if [[ "$ds" == gwilliams2022 && "${MEGMASC_FETCH:-bench}" == ranged ]]; then
    nice -n 10 "$(bench_core_python)" -I "$HERE/fetch_megmasc.py" --streams "${SYNAPTEXT_JOBS:-16}" \
      --min-free-gib "$SYNAPTEXT_MIN_FREE_GB" > "$log" 2>&1 \
      || { tail -n 20 "$log" >&2; bench_die 1 "fetch_megmasc.py failed"; }
    "$bench" --repo "$REPO" fetch "$ds" --verify-only >&2
  else
    "$bench" --repo "$REPO" fetch "$ds" > "$log" 2>&1 || { tail -n 20 "$log" >&2; bench_die 1 "synaptext fetch $ds failed"; }
  fi
  tail -n 3 "$log" >&2
  data_done "$ds" || bench_die 1 "$ds: the manifest does not have every file ok"
}

# ---- prepare --------------------------------------------------------------------------------------------------------
MEGMASC_NODES=(ag3kj h2tzn u5327)   # pipeline/datasets/gwilliams2022.toml

prepare_done() {
  local t="$SYNAPTEXT_DATA/libribrain" n d
  if [[ "$TARGET" == E4.6 ]]; then brennan_done; return; fi
  case "$ENV" in
    pnpl) return 0 ;;
    xl)
      for d in "$t"/Sherlock[1-7]; do [[ -d "$d" && -L "$t/serialized/$(basename "$d")" ]] || return 1; done
      [[ -s "$t/meg_sensors_information.json" ]] ;;
    bm)
      for n in "${MEGMASC_NODES[@]}"; do [[ "$(cat "$SYNAPTEXT_DATA/gwilliams2022/download/$n" 2>/dev/null)" == success ]] || return 1; done ;;
  esac
}

step_prepare() {
  local t="$SYNAPTEXT_DATA/libribrain" d n
  if [[ "$TARGET" == E4.6 ]]; then brennan_prepare; return; fi
  case "$ENV" in
    xl)
      data_done libribrain || bench_die 1 "libribrain is not downloaded: run setup.sh data libribrain first"
      env_done || bench_die 1 "the listening_meg_xl env is not set up: run setup.sh env $TARGET first"
      mkdir -p "$t/serialized"   # the spelling the MEG-XL loader reads (build_libribrain_tree.py)
      for d in "$t"/Sherlock[1-7]; do ln -sfn "../$(basename "$d")" "$t/serialized/$(basename "$d")"; done
      if [[ ! -s "$t/meg_sensors_information.json" ]]; then
        (cd "$REPO" && HF_HOME="$HFC" nice -n 10 "$(envpy xl)" -m families.listening_meg.make_sensor_info --tree "$t" >&2)
      fi ;;
    bm)
      data_done gwilliams2022 || bench_die 1 "gwilliams2022 is not downloaded: run setup.sh data gwilliams2022 first"
      # brainmagick's study loader takes download/<project> = "success" as the sign that a project is complete; the
      # manifest above is the real check.
      for n in "${MEGMASC_NODES[@]}"; do printf success > "$SYNAPTEXT_DATA/gwilliams2022/download/$n"; done ;;
  esac
  prepare_done || bench_die 1 "prepare $TARGET did not finish"
}

# E4.6: Brennan 2019 (families/listening_meg/SPEC.md, "Brennan 2019 from NEMAR nm000180")
BRENNAN="$SYNAPTEXT_DATA/brennan2019"
brennan_inputs() {
  echo "$HERE/setup.sh" "$HERE/check_brennan.py" "$HERE/brennan_nemar_provenance.tsv" \
    "$REPO/pipeline/datasets/brennan2019.toml" "$SYNAPTEXT_DATA/_manifests/brennan2019.tsv" "$BRENNAN/check.json" \
    "$BRENNAN/used.txt"
}
brennan_sub() { printf 'sub-%03d' "$((10#${1#S}))"; }   # S05 -> sub-005 (NEMAR's BIDS name)

brennan_done() {   # no network, nothing on stdout
  local dl="$BRENNAN/download" f l s want="" have="" inputs
  data_done brennan2019 || return 1
  for f in $(brennan_inputs); do [[ -f "$f" ]] || return 1; done
  read -ra inputs <<<"$(brennan_inputs | xargs)"
  bench_is_ok listening_meg/prepare-E4.6 "${inputs[@]}" || return 1
  for f in success_download.txt success_extract.txt; do [[ "$(cat "$dl/$f" 2>/dev/null)" == success ]] || return 1; done
  [[ -d "$dl/proc" && -d "$dl/audio" && -f "$dl/AliceChapterOne-EEG.csv" ]] || return 1
  while read -r s; do [[ -z "$s" ]] || want+="$(brennan_sub "$s")"$'\n'; done < "$BRENNAN/used.txt"
  for l in "$dl/nm000180"/*; do
    [[ -e "$l" || -L "$l" ]] || continue
    [[ -L "$l" && -d "$l/eeg" ]] || return 1
    have+="$(basename "$l")"$'\n'
  done
  [[ -n "$want" && "$(sort <<<"$have")" == "$(sort <<<"$want")" ]]
}

brennan_prepare() {
  local dl="$BRENNAN/download" core l s n inputs
  data_done brennan2019 || bench_die 1 "brennan2019 is not downloaded: run setup.sh data brennan2019 first"
  if brennan_done; then bench_log "prepare E4.6: already done"; return 0; fi
  core=$(bench_core_python)
  rm -f "$BRENNAN/used.txt"
  bench_log "check_brennan.py: NEMAR's recordings against brainmagick's study ($BRENNAN/check.json)"
  nice -n 10 "$core" -I "$HERE/check_brennan.py" --root "$BRENNAN" --out "$BRENNAN/check.json" \
    --used-out "$BRENNAN/used.txt" >&2 \
    || bench_die 1 "check_brennan.py: a recording failed its check; see $BRENNAN/check.json"
  mkdir -p "$dl/nm000180"
  ln -sfn ../nm000180/sourcedata/proc "$dl/proc"
  ln -sfn ../nm000180/stimuli "$dl/audio"
  ln -sfn ../deepblue/AliceChapterOne-EEG.csv "$dl/AliceChapterOne-EEG.csv"
  for l in "$dl/nm000180"/*; do [[ ! -L "$l" ]] || rm -f "$l"; done   # links only: a recording left out loses its link
  while read -r s; do
    [[ -n "$s" ]] || continue
    n=$(brennan_sub "$s"); ln -sfn "../../nm000180/$n" "$dl/nm000180/$n"
  done < "$BRENNAN/used.txt"
  printf success > "$dl/success_download.txt"
  printf success > "$dl/success_extract.txt"
  read -ra inputs <<<"$(brennan_inputs | xargs)"
  bench_mark_ok listening_meg/prepare-E4.6 "${inputs[@]}"
  brennan_done || bench_die 1 "prepare E4.6 did not finish"
  bench_log "prepare E4.6: $(wc -l < "$BRENNAN/used.txt" | tr -d ' ') recordings linked under $dl/nm000180"
}

# ---- lock (maintainers) ---------------------------------------------------------------------------------------------
step_lock() {   # resolve from an empty scratch env (lib/workspace.sh)
  case "$ENV" in
    pnpl) bench_resolve_lock listening_meg listening_meg_pnpl "$PY_PNPL" --find-links "$TORCH_CU126_LINKS" \
            --index-strategy unsafe-best-match ;;
    bm)   bench_resolve_lock listening_meg listening_meg_bm "$PY_BM" --find-links "$TORCH_CU113_LINKS" \
            --index-strategy unsafe-best-match ;;
    xl)   if [[ "$TARGET" == E4.12 ]]; then   # E4.12 adds only the sb2t env; its xl env is E4.3's
            bench_resolve_lock listening_meg listening_meg_sb2t "$PY_SB2T" --find-links "$TORCH_CU124_LINKS" \
              --find-links "$TORCHVISION_CU124_LINKS" --index-strategy unsafe-best-match
          else
            bench_resolve_lock listening_meg listening_meg_xl "$PY_XL" --find-links "$TORCH_CU126_LINKS" \
              --index-strategy unsafe-best-match
          fi ;;
  esac
}

# ---- dispatch -------------------------------------------------------------------------------------------------------
case "$STEP" in
  env)     for ENV in $ENVS; do   # one env, or E4.12's two
             if [[ -n "$CHECK" ]]; then env_done || exit 1; continue; fi
             if env_done; then bench_log "env listening_meg_$ENV for $TARGET: done"; else step_env; fi
           done
           [[ -z "$CHECK" ]] || exit 0 ;;
  data)    if [[ -n "$CHECK" ]]; then data_done "$TARGET"; exit; fi
           data_done "$TARGET" && { bench_log "$TARGET: manifest complete"; exit 0; }; step_data "$TARGET" ;;
  prepare) if [[ -n "$CHECK" ]]; then prepare_done; exit; fi
           step_prepare ;;
  lock)    step_lock ;;
esac
bench_log "$STEP $TARGET: done"
