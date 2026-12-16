#!/usr/bin/env bash
# Set up the intracranial (ECoG/sEEG) experiments on any Linux machine: the entry `synaptext measure` calls
# (families/SETUP.md). Planned experiments and candidates: families/intracranial/SPEC.md.
#
#   bash families/intracranial/setup.sh env     E10.1|E10.2 [--check]
#   bash families/intracranial/setup.sh data    verwoert2022|angrick2024|chen2024_hb02|braintreebank [--check]
#   bash families/intracranial/setup.sh prepare E10.1|E10.2 [--check]
#   bash families/intracranial/setup.sh need    E10.1|E10.2
#   bash families/intracranial/setup.sh lock    E10.1|E10.2
#
#   env      E10.1: the pristine clone of neuralinterfacinglab/SingleWordProductionDutch at upstream.lock ->
#                   $SYNAPTEXT_ROOT/upstream/neuralinterfacinglab__SingleWordProductionDutch; a copy of it with its
#                   patches (patches/series) applied and our verwoert_torch.py beside the scripts ->
#                   $SYNAPTEXT_ROOT/upstream/_patched/neuralinterfacinglab__SingleWordProductionDutch; envs/intracranial_verwoert
#                   (Python 3.10, torch +cu126) synced exactly to lock/intracranial_verwoert.txt; an import check.
#            E10.2: the pristine clones of cronelab/delayed-speech-synthesis and of its LPCNet submodule (xiph/LPCNet)
#                   at upstream.lock; a copy of the first with its patches applied, LPCNet's sources in
#                   extensions/lpcnet/LPCNet and the vocoder weights LPCNet's autogen.sh names
#                   (lpcnet_data-72061bc.tar.gz, checked against LPCNET_MODEL_SHA256 below) beside them, and
#                   angrick_ezmsg_eeg.py as ezmsg/eeg/eegmessage.py -> $SYNAPTEXT_ROOT/upstream/_patched/cronelab__delayed-speech-synthesis;
#                   envs/intracranial_angrick (Python 3.10, torch +cu126, ezmsg 3.1.0) synced to
#                   lock/intracranial_angrick.txt; the authors' two Cython extensions (hga, lpcnet) built into it; an
#                   import check.
#            Until an env's lock is resolved on a node (`lock <experiment>`), env stops with exit 3.
#   data     `synaptext fetch <dataset>` (pipeline/datasets/<dataset>.toml), every file checked against the host's
#            hashes: OSF's (verwoert2022, angrick2024), Mendeley's sha256 (chen2024_hb02). braintreebank's host lists
#            none: its files are checked against the sha256s pinned in its toml. Needs SYNAPTEXT_YES=1.
#   prepare  E10.1: the iBIDS zip unpacked to $SYNAPTEXT_DATA/verwoert2022/work/SingleWordProductionDutch-iBIDS, and the
#                   authors' extract_features.py (pristine clone, on CPU: feature extraction, no model fit) run there,
#                   which writes $SYNAPTEXT_DATA/verwoert2022/work/features, the folder reconstruction_minimal.py reads.
#            E10.2: the authors' prepare_corpus.py (on CPU: high-gamma and LPC feature extraction, no model fit) on the
#                   train, validation and test days of KeywordReading, with the SyllableRepetition recordings as the
#                   day-specific normalization -> $SYNAPTEXT_DATA/angrick2024/work/corpus/<day>/*.hdf (stage 2 of the
#                   authors' replicate.sh, which passes the KeywordReading root; the online sessions are left out here,
#                   since nothing trains on them).
#   need     one JSON line on stdout (families/SETUP.md); writes nothing
#   lock     maintainers only: resolves lock/<env>.in afresh in a scratch env and rewrites lock/<env>.txt
#            (bench_resolve_lock in lib/workspace.sh)
#
# --check: exit 0 when that step is done, 1 when not; no network, no builds, no downloads.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"

DATASETS="verwoert2022|angrick2024|chen2024_hb02|braintreebank"
usage() {
  bench_die 2 "usage: setup.sh env|prepare|need|lock E10.1|E10.2 [--check] | setup.sh data <$DATASETS> [--check]"
}
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in
  env|prepare|need|lock) [[ "$TARGET" == E10.1 || "$TARGET" == E10.2 ]] || usage ;;
  data) case "$TARGET" in verwoert2022|angrick2024|chen2024_hb02|braintreebank) ;; *) usage ;; esac ;;
  *) usage ;;
esac

PY_VER=3.10
UPSTREAM="$SYNAPTEXT_ROOT/upstream"
TORCH_ARGS=(--find-links "$TORCH_CU126_LINKS" --index-strategy unsafe-best-match)

# The vocoder weights LPCNet's autogen.sh downloads (download_model.sh, model commit 72061bc), BSD-3-Clause with
# LPCNet. Pinned by the sha256 of their first download on a node (job named in families/intracranial/SPEC.md).
LPCNET_MODEL=lpcnet_data-72061bc.tar.gz
LPCNET_MODEL_URL="https://media.xiph.org/lpcnet/data/$LPCNET_MODEL"
LPCNET_MODEL_SHA256="fc45a3a57678db4adbfe4f778d6db6e0c9078bfef8be88073d46817e5d7cc8fd"   # 32,972,197 bytes, job sincere_longan_12hwgpkn4p

case "$TARGET" in
  E10.2)
    ENV_NAME=intracranial_angrick
    UP_DIR=cronelab__delayed-speech-synthesis
    LPC_DIR=xiph__LPCNet
    DATASET=angrick2024
    ENV_MARK=intracranial/env-angrick
    PREP_MARK=intracranial/prepare-angrick
    KR="$SYNAPTEXT_DATA/angrick2024/download/KeywordReading"
    NORM_DIR="$SYNAPTEXT_DATA/angrick2024/download/SyllableRepetition"
    WORK="$SYNAPTEXT_DATA/angrick2024/work"
    CORPUS="$WORK/corpus"
    ENV_TOOLS=(git uv sha256sum xargs curl tar cc)
    PREP_TOOLS=()
    ENV_GIB=8     # torch +cu126, mne, tensorboard and the LPCNet build
    DATA_GIB=8    # the 4.1 GB download and the corpus of HDF features
    ;;
  *)
    ENV_NAME=intracranial_verwoert
    UP_DIR=neuralinterfacinglab__SingleWordProductionDutch
    DATASET=verwoert2022
    ENV_MARK=intracranial/env-verwoert
    PREP_MARK=intracranial/prepare-verwoert
    WORK="$SYNAPTEXT_DATA/verwoert2022/work"
    IBIDS="$WORK/SingleWordProductionDutch-iBIDS"
    ZIP="$SYNAPTEXT_DATA/verwoert2022/download/SingleWordProductionDutch-iBIDS.zip"
    N_SUBJECTS=10
    ENV_TOOLS=(git uv sha256sum xargs)
    PREP_TOOLS=(unzip)
    ENV_GIB=6     # torch +cu126 and the scientific stack
    DATA_GIB=12   # the 2.8 GB zip, its unpacked tree and the features
    ;;
esac
LOCK="$HERE/lock/$ENV_NAME.txt"
ENV_DIR="$SYNAPTEXT_ROOT/envs/$ENV_NAME"
PY="$ENV_DIR/bin/python"
PATCHED="$UPSTREAM/_patched/$UP_DIR"
# This clone's patches, in the order patches/series gives them.
mapfile -t PATCHES < <(awk -v d="$UP_DIR" '!/^[[:space:]]*(#|$)/ && $1 == d { for (i = 2; i <= NF; i++) print $i }' \
  "$HERE/patches/series" | sed "s|^\(.*\)$|$HERE/patches/\1.patch|")

if [[ "$STEP" == need ]]; then
  bench_need_report intracranial "$TARGET" "$ENV_NAME" "$DATASET" $(( ENV_GIB + DATA_GIB )) "12.6" \
    "${ENV_TOOLS[@]}" "${PREP_TOOLS[@]}"
  exit 0
fi

export UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python"
export UV_PYTHON_DOWNLOADS=manual
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

# ---- env ------------------------------------------------------------------------------------------------------------
clone_pinned() {   # clone-dir: pristine clone at its upstream.lock sha
  local d="$1" spec sha
  spec=$(grep -v '^\s*#' "$HERE/upstream.lock" | awk -v d="$d" '$2 == d {print $1}'); sha=${spec#*@}
  [[ -n "$spec" ]] || bench_die 1 "$d is not in upstream.lock"
  mkdir -p "$UPSTREAM"
  if [[ ! -d "$UPSTREAM/$d/.git" ]]; then
    git init -q "$UPSTREAM/$d"; git -C "$UPSTREAM/$d" remote add origin "https://github.com/${spec%@*}.git"
  fi
  if [[ "$(git -C "$UPSTREAM/$d" rev-parse -q --verify HEAD 2>/dev/null || true)" != "$sha" ]]; then
    git -C "$UPSTREAM/$d" fetch -q --depth 1 origin "$sha" || bench_die 1 "git fetch ${spec%@*}@$sha failed"
    git -C "$UPSTREAM/$d" checkout -q --detach "$sha"
  fi
  git -C "$UPSTREAM/$d" diff --quiet HEAD || bench_die 1 "$UPSTREAM/$d has local edits; the pinned clone must stay pristine"
  bench_log "upstream $d @ $sha"
}
patched_copy() {   # the pristine clone copied to $PATCHED, its patches applied in order
  local p
  rm -rf -- "${PATCHED:?}"; mkdir -p "$UPSTREAM/_patched"
  cp -a -- "$UPSTREAM/$UP_DIR" "$PATCHED"
  # The copy's index holds the clone's stat data (other inodes): refresh it, or `git apply --index` refuses every file.
  git -C "$PATCHED" update-index -q --refresh || bench_die 1 "$PATCHED differs from its pinned commit after the copy"
  for p in "${PATCHES[@]}"; do
    git -C "$PATCHED" apply --index --whitespace=nowarn "$p" || bench_die 1 "$(basename "$p") does not apply to $UP_DIR"
  done
  bench_log "patched $UP_DIR: ${#PATCHES[@]} patch(es)"
}
lpcnet_model() {   # the vocoder weights, downloaded once and checked; prints their path
  local f="$UPSTREAM/_downloads/$LPCNET_MODEL" sum
  mkdir -p "$UPSTREAM/_downloads"
  if [[ ! -f "$f" ]]; then
    curl -fsSL --retry 3 -o "$f.part" "$LPCNET_MODEL_URL" || bench_die 1 "download of $LPCNET_MODEL_URL failed"
    mv -- "$f.part" "$f"
  fi
  sum=$(sha256sum "$f" | cut -d' ' -f1)
  if [[ -z "$LPCNET_MODEL_SHA256" ]]; then
    # Before the pin exists: a check job may print the sum to pin (INTRACRANIAL_LPCNET_PRINT=1); nothing else uses it.
    [[ "${INTRACRANIAL_LPCNET_PRINT:-}" == 1 ]] \
      || bench_die 3 "LPCNET_MODEL_SHA256 is not pinned in setup.sh yet ($LPCNET_MODEL: sha256 $sum)"
    echo "[lpcnet-model] $LPCNET_MODEL sha256 $sum bytes $(stat -c %s "$f")" >&2
  elif [[ "$sum" != "$LPCNET_MODEL_SHA256" ]]; then
    rm -f -- "$f"; bench_die 1 "$LPCNET_MODEL: sha256 $sum, expected $LPCNET_MODEL_SHA256 (removed; run env again)"
  fi
  echo "$f"
}
env_inputs() {
  echo "$LOCK" "$HERE/upstream.lock" "$HERE/setup.sh" "$HERE/patches/series" "${PATCHES[@]}"
  if [[ "$TARGET" == E10.2 ]]; then echo "$HERE/angrick_ezmsg_eeg.py" "$HERE/angrick_valgrind_memcheck.h"
  else echo "$HERE/verwoert_torch.py"; fi
}
env_done() {
  local inputs
  [[ -f "$LOCK" ]] || return 1
  read -ra inputs <<<"$(env_inputs | xargs)"
  bench_is_ok "$ENV_MARK" "${inputs[@]}" && [[ -x "$PY" ]] || return 1
  if [[ "$TARGET" == E10.2 ]]; then [[ -f "$PATCHED/ezmsg/eeg/eegmessage.py" ]]; else [[ -f "$PATCHED/verwoert_torch.py" ]]; fi
}
make_env() {   # the venv, synced exactly to the lock
  nice -n 10 uv python install --no-bin "$PY_VER" >&2 || nice -n 10 uv python install "$PY_VER" >&2 \
    || bench_die 1 "uv python install $PY_VER failed"   # the second form: uv < 0.8 has no --no-bin
  if [[ ! -x "$PY" ]]; then
    uv venv -q --clear --python "$PY_VER" "$ENV_DIR" >&2 || uv venv -q --python "$PY_VER" "$ENV_DIR" >&2 \
      || bench_die 1 "uv venv $ENV_DIR failed"
  fi
  nice -n 10 uv pip sync -q --python "$PY" --index-url "$PYPI_INDEX" "${TORCH_ARGS[@]}" "$LOCK" >&2 \
    || bench_die 1 "uv pip sync of lock/$ENV_NAME.txt failed"
}
step_env() {
  local inputs model
  bench_need_tools "${ENV_TOOLS[@]}"
  [[ -f "$LOCK" ]] || bench_die 3 "no lock/$ENV_NAME.txt yet: resolve lock/$ENV_NAME.in on a node with \`setup.sh lock $TARGET\` and commit the result"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  clone_pinned "$UP_DIR"
  if [[ "$TARGET" == E10.2 ]]; then
    clone_pinned "$LPC_DIR"
    model=$(lpcnet_model)
    patched_copy
    # The submodule's sources where .gitmodules puts them, without its .git, and the checked weights beside them:
    # download_model.sh (run by setup.py through autogen.sh) only unpacks a tarball that is already there.
    rm -rf -- "${PATCHED:?}/extensions/lpcnet/LPCNet"; mkdir -p "$PATCHED/extensions/lpcnet/LPCNet"
    git -C "$UPSTREAM/$LPC_DIR" archive HEAD | tar -x -C "$PATCHED/extensions/lpcnet/LPCNet"
    cp -- "$model" "$PATCHED/extensions/lpcnet/LPCNet/$LPCNET_MODEL"
    tar -xzf "$model" -C "$PATCHED/extensions/lpcnet/LPCNet" || bench_die 1 "$LPCNET_MODEL does not unpack"
    [[ -f "$PATCHED/extensions/lpcnet/LPCNet/src/nnet_data.c" ]] || bench_die 1 "$LPCNET_MODEL holds no src/nnet_data.c"
    # ceps_vq_train.c, which setup.py compiles too, includes <valgrind/memcheck.h>; the nodes have no valgrind headers.
    mkdir -p "$PATCHED/extensions/lpcnet/valgrind"
    install -m 0644 "$HERE/angrick_valgrind_memcheck.h" "$PATCHED/extensions/lpcnet/valgrind/memcheck.h"
    # ezmsg is a namespace package: ezmsg/eeg beside the scripts joins the installed ezmsg (angrick_ezmsg_eeg.py).
    mkdir -p "$PATCHED/ezmsg/eeg"
    : > "$PATCHED/ezmsg/eeg/__init__.py"
    install -m 0644 "$HERE/angrick_ezmsg_eeg.py" "$PATCHED/ezmsg/eeg/eegmessage.py"
    make_env
    # The authors' Cython extensions (README "Installation"), built against the env's numpy and Cython. LPCNet's
    # setup.py runs autogen.sh and configure and ignores their exit codes; only the listed C files are compiled.
    (cd "$PATCHED/extensions/lpcnet" && nice -n 10 uv pip install -q --python "$PY" --no-build-isolation --no-deps \
      --no-index --reinstall . >&2) || bench_die 1 "building extensions/lpcnet failed"
    (cd "$PATCHED/extensions/hga" && nice -n 10 uv pip install -q --python "$PY" --no-build-isolation --no-deps \
      --no-index --reinstall . >&2) || bench_die 1 "building extensions/hga failed"
    (cd "$PATCHED" && CUDA_VISIBLE_DEVICES="" "$PY" -c \
      "import LPCNet, hga_optimized, ezmsg.core, torch; from ezmsg.eeg.eegmessage import TimeSeriesMessage; import local.units, local.models, local.training, prepare_corpus; print('imports ok: delayed-speech-synthesis, ezmsg', __import__('importlib.metadata').metadata.version('ezmsg'), 'torch', torch.__version__)" >&2) \
      || bench_die 1 "envs/$ENV_NAME cannot import the authors' modules"
  else
    patched_copy
    install -m 0644 "$HERE/verwoert_torch.py" "$PATCHED/verwoert_torch.py"
    make_env
    # The authors' modules and ours import as they are, from the patched copy (no GPU needed to import).
    (cd "$PATCHED" && CUDA_VISIBLE_DEVICES="" "$PY" -c \
      "import MelFilterBank, reconstructWave, verwoert_torch, pynwb, sklearn, torch; print('imports ok: SingleWordProductionDutch, torch', torch.__version__)" >&2) \
      || bench_die 1 "envs/$ENV_NAME cannot import the authors' modules"
  fi
  read -ra inputs <<<"$(env_inputs | xargs)"
  bench_mark_ok "$ENV_MARK" "${inputs[@]}"
  bench_log "env ready: $("$PY" -V), lock/$ENV_NAME.txt ($(grep -vc '^#' "$LOCK") packages)"
}

# ---- data -----------------------------------------------------------------------------------------------------------
data_done() {   # the manifest `synaptext fetch` wrote: every row ok (the rule of `synaptext run`'s data gate)
  local m="$SYNAPTEXT_DATA/_manifests/$1.tsv"
  [[ -f "$m" ]] && awk -F'\t' 'NR > 1 && NF { n++; if ($6 != "ok") bad++ } END { exit !(n > 0 && bad == 0) }' "$m"
}
step_data() {
  local ds="$1" bench log
  [[ "${SYNAPTEXT_YES:-}" == 1 ]] || bench_die 4 "$ds needs a download into $SYNAPTEXT_DATA (pipeline/datasets/$ds.toml; \`synaptext fetch $ds --dry-run\` lists it); set SYNAPTEXT_YES=1 to approve"
  bench=$(bench_bin)
  mkdir -p "$SYNAPTEXT_RUNS/_downloads"; log="$SYNAPTEXT_RUNS/_downloads/$ds.log"
  bench_log "$ds: downloading (log: $log)"
  "$bench" --repo "$REPO" fetch "$ds" > "$log" 2>&1 || { tail -n 20 "$log" >&2; bench_die 1 "synaptext fetch $ds failed"; }
  tail -n 3 "$log" >&2
  data_done "$ds" || bench_die 1 "$ds: the manifest does not have every file ok"
}

# ---- prepare --------------------------------------------------------------------------------------------------------
prep_inputs() {
  if [[ "$TARGET" == E10.2 ]]; then echo "$SYNAPTEXT_DATA/_manifests/angrick2024.tsv" "$HERE/setup.sh" "$LOCK" "$HERE/upstream.lock" "$HERE/angrick_replay.py"
  else echo "$ZIP" "$HERE/setup.sh" "$LOCK" "$HERE/upstream.lock"; fi
}
angrick_runs() {   # the KeywordReading recordings prepare_corpus.py reads: train, validation and test days
  find "$KR/train" "$KR/validation" "$KR/test" -name 'KeywordReading_Overt_R*.mat' 2>/dev/null | wc -l
}
prepare_done() {
  local inputs n want
  [[ -f "$LOCK" ]] || return 1
  [[ "$TARGET" == E10.2 || -f "$ZIP" ]] || return 1
  read -ra inputs <<<"$(prep_inputs | xargs)"
  for f in "${inputs[@]}"; do [[ -f "$f" ]] || return 1; done
  bench_is_ok "$PREP_MARK" "${inputs[@]}" || return 1
  if [[ "$TARGET" == E10.2 ]]; then
    n=$(find "$CORPUS" -name 'KeywordReading_Overt_R*.hdf' 2>/dev/null | wc -l); want=$(angrick_runs)
    (( want > 0 && n == want ))
  else
    n=$(find "$WORK/features" -maxdepth 1 -name 'sub-*_feat.npy' 2>/dev/null | wc -l)
    (( n == N_SUBJECTS ))
  fi
}
step_prepare_angrick() {
  local inputs n want plots
  env_done || bench_die 1 "the env of E10.2 is not ready: run setup.sh env E10.2 first"
  data_done angrick2024 || bench_die 1 "angrick2024 is not downloaded and verified: run \`setup.sh data angrick2024\` first"
  bench_need_free "$SYNAPTEXT_DATA" $(( DATA_GIB << 30 ))
  # prepare_corpus.py saves a plot of each trial's speech labels under /tmp/vad_labels: point that at the data volume.
  plots="$WORK/vad_labels"; mkdir -p "$plots"
  if [[ ! -e /tmp/vad_labels ]]; then ln -s "$plots" /tmp/vad_labels
  elif [[ "$(readlink -f /tmp/vad_labels)" != "$(readlink -f "$plots")" ]]; then
    bench_log "/tmp/vad_labels exists and is not a link to $plots: prepare_corpus.py's plots go to the system disk"
  fi
  rm -rf -- "${CORPUS:?}"; mkdir -p "$CORPUS"
  # The recordings of the offline days (training, validation, test), as links under $WORK/recordings. prepare_corpus.py
  # computes the statistics of every SyllableRepetition day under its norm dir, so it sees those days only (the
  # statistics of each are unchanged). The two OSF recordings of 2022_10_27 store `states` as a bare vector, which
  # trial_indices() cannot index (jobs gray_neck_cd1syb4h34, good_potato_3jcpzkb0d0): angrick_replay.py mirror
  # writes them as copies whose states struct holds that vector as StimulusCode, after checking it is one.
  days=$(for d in "$KR"/train/* "$KR"/validation/* "$KR"/test/*; do basename "$d"; done | paste -sd, -)
  rec="$WORK/recordings"
  (cd "$WORK" && "$PY" -I "$HERE/angrick_replay.py" mirror --src "$SYNAPTEXT_DATA/angrick2024/download" \
    --out "$rec" --days "$days" >&2) || bench_die 1 "the mirror of the offline recordings failed"
  # Stage 2 of replicate.sh: python prepare_corpus.py $corpus_dir $NORM_DIR $DATA_DIR, on the three offline splits.
  (cd "$PATCHED" && MPLBACKEND=Agg nice -n 10 "$PY" prepare_corpus.py "$CORPUS" "$rec/SyllableRepetition" \
    "$rec/KeywordReading/train" "$rec/KeywordReading/validation" "$rec/KeywordReading/test" >&2) \
    || bench_die 1 "prepare_corpus.py failed"
  n=$(find "$CORPUS" -name 'KeywordReading_Overt_R*.hdf' | wc -l); want=$(angrick_runs)
  (( n == want )) || bench_die 1 "prepare_corpus.py wrote $n of $want feature files"
  read -ra inputs <<<"$(prep_inputs | xargs)"
  bench_mark_ok "$PREP_MARK" "${inputs[@]}"
  bench_log "corpus: $CORPUS ($n recordings over $(find "$CORPUS" -mindepth 1 -maxdepth 1 -type d | wc -l) days)"
}
step_prepare_verwoert() {
  local inputs tmp top n
  env_done || bench_die 1 "the env of E10.1 is not ready: run setup.sh env E10.1 first"
  data_done verwoert2022 || bench_die 1 "verwoert2022 is not downloaded and verified: run \`setup.sh data verwoert2022\` first"
  bench_need_tools "${PREP_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_DATA" $(( DATA_GIB << 30 ))
  mkdir -p "$WORK"
  tmp="$WORK/.unpack"
  rm -rf -- "${tmp:?}"; mkdir -p "$tmp"
  unzip -q "$ZIP" -d "$tmp" || bench_die 1 "unzip $ZIP failed"
  # The zip holds the iBIDS tree under one top folder; move that folder to the path the authors' scripts read.
  top=$(find "$tmp" -maxdepth 3 -name participants.tsv -printf '%h\n' | head -n 1)
  [[ -n "$top" ]] || bench_die 1 "$ZIP has no participants.tsv"
  rm -rf -- "${IBIDS:?}"; mv -- "$top" "$IBIDS"; rm -rf -- "${tmp:?}"
  bench_log "iBIDS tree: $IBIDS ($(find "$IBIDS" -name '*_ieeg.nwb' | wc -l) NWB files)"
  # The authors' feature extraction, from the pristine clone, in the folder whose ./SingleWordProductionDutch-iBIDS
  # and ./features it reads and writes.
  rm -rf -- "${WORK:?}/features"
  (cd "$WORK" && nice -n 10 "$PY" "$UPSTREAM/$UP_DIR/extract_features.py" >&2) \
    || bench_die 1 "extract_features.py failed"
  n=$(find "$WORK/features" -maxdepth 1 -name 'sub-*_feat.npy' | wc -l)
  (( n == N_SUBJECTS )) || bench_die 1 "extract_features.py wrote features for $n of $N_SUBJECTS participants"
  read -ra inputs <<<"$(prep_inputs | xargs)"
  bench_mark_ok "$PREP_MARK" "${inputs[@]}"
  bench_log "features: $WORK/features ($n participants)"
}

# ---- dispatch -------------------------------------------------------------------------------------------------------
case "$STEP" in
  env)     if [[ -n "$CHECK" ]]; then env_done; exit; fi
           env_done && { bench_log "env for $TARGET: done"; exit 0; }; step_env ;;
  data)    if [[ -n "$CHECK" ]]; then data_done "$TARGET"; exit; fi
           data_done "$TARGET" && { bench_log "$TARGET: manifest complete"; exit 0; }; step_data "$TARGET" ;;
  prepare) if [[ -n "$CHECK" ]]; then prepare_done; exit; fi
           prepare_done && { bench_log "prepare $TARGET: done"; exit 0; }
           if [[ "$TARGET" == E10.2 ]]; then step_prepare_angrick; else step_prepare_verwoert; fi ;;
  lock)    bench_resolve_lock intracranial "$ENV_NAME" "$PY_VER" "${TORCH_ARGS[@]}" ;;
esac
bench_log "$STEP $TARGET: done"
