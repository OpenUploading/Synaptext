#!/usr/bin/env bash
# Set up Tang et al. 2023 (E5.2-E5.6) on any Linux machine: the entry `synaptext measure` calls (families/SETUP.md).
#
#   bash families/semantic_fmri/setup.sh env     <experiment> [--check]   E5.2 E5.3 E5.4 E5.5 E5.6
#   bash families/semantic_fmri/setup.sh data    tang2023     [--check]
#   bash families/semantic_fmri/setup.sh prepare <experiment> [--check]
#   bash families/semantic_fmri/setup.sh need    <experiment>
#   bash families/semantic_fmri/setup.sh lock    <experiment>
#
#   env      the pristine clone of upstream.lock in $SYNAPTEXT_ROOT/upstream/semantic-decoding (never modified);
#            envs/tang2023: Python 3.10 (below) holding exactly the packages of lock/tang2023.txt (`uv pip sync`, pip
#            and setuptools included); NLTK data (wordnet, punkt, omw-1.4) in $SYNAPTEXT_ROOT/cache/nltk; roberta-large
#            (BERTScore) and the openai-gpt config (the GPT-1 architecture of the data_lm checkpoints) in $HF_HOME; the
#            `datasets` bleu and meteor metric scripts
#   data     download.sh for S1-S3 (the authors' Box zips, about 2.2 GB, and from OpenNeuro the training and test
#            responses, masks and TextGrids, about 63 GB; checked sizes, md5s and TR counts), the zips' sha256 against
#            pipeline/datasets/tang2023.toml, then `synaptext fetch tang2023 --verify-only` for the manifest the data gate
#            of `synaptext run` reads. Needs SYNAPTEXT_YES=1. Box must be reachable (see download.sh).
#   prepare  the working copy $SYNAPTEXT_ROOT/work/semantic-decoding = the locked commit + edits/series (span edits,
#            which add our ridge_torch.py as decoding/utils_ridge/ridge_torch.py), with its models/,
#            results/ and scores/ linked to $SYNAPTEXT_RUNS/semantic_fmri; the subjects' data links into
#            $SYNAPTEXT_DATA/tang2023, each subject checked by check_data.py (voxel and TR counts); the metric tests
#   need     one JSON line on stdout: the envs, datasets, tools, GiB and CUDA version the experiment's setup needs, and
#            the tools this machine lacks (exit 3 when any is missing); writes nothing (families/SETUP.md)
#   lock     maintainers only: installs the direct pins of lock/tang2023.in with pip 24.2 in a scratch venv on the
#            Python below and rewrites lock/tang2023.txt with its `pip freeze --all`, which `env` then installs. Review
#            the diff and commit it in a PR. Never called by `synaptext measure`. Earlier,
#            `env` installed the .in pins itself, so each build resolved their dependencies afresh.
#
# --check: exit 0 when that step is done, 1 when not; no network, no builds, no downloads.
#
# The changes to HuthLab/semantic-decoding, which has no licence file (docs/third-party.md, "HuthLab changes"):
# edits/series, span edits that hold only our text (docs/span-edits.md), applied by `synaptext _span_edits apply`, which
# checks the sha256 of every upstream passage it changes and of every file before and after. The public release
# distributes them. The development repository also holds the patches they were converted from (patches/series), and
# tests/test_span_edits.py checks that both give the same files; setup applies the patches only where the edit files
# are missing. Where neither set is complete, env, data and prepare stop with exit 3 before installing, downloading or
# building anything, and say so; --check answers as usual, and `need` and `lock` work.
#
# The env's Python 3.10, in this order: /usr/bin/python3.10 where it makes a venv with pip; /usr/bin/python3.10
# through `uv venv --seed` where it has no ensurepip (the Azure ML image); else uv's CPython 3.10.22 in
# $SYNAPTEXT_ROOT/toolchains/python. Every E5.x record so far names Python 3.10.12, from one of the first two.
# TANG_SYSTEM_PYTHON replaces /usr/bin/python3.10.
#
# TANG_SUBJECTS (e.g. "S2") prepares only those subjects; the default is the experiment's (E5.2: S1, E5.3: S2 S3, else
# S1-S3). It is for a node that downloaded only them with download.sh, as the Azure E5.x jobs do (one subject each):
# prepare then takes download.sh's complete MANIFEST.tsv as the data, in place of the manifest of `setup.sh data`, which
# covers S1-S3. Either way each subject's data is checked when it is linked.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"

usage() { bench_die 2 "usage: setup.sh env|prepare <E5.2|E5.3|E5.4|E5.5|E5.6> [--check] | setup.sh data tang2023 [--check] | setup.sh need|lock <E5.2|E5.3|E5.4|E5.5|E5.6>"; }
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in
  env|prepare|need|lock) case "$TARGET" in E5.2|E5.3|E5.4|E5.5|E5.6) ;; *) usage ;; esac ;;
  data) [[ "$TARGET" == tang2023 ]] || usage ;;
  *) usage ;;
esac
case "$TARGET" in   # the subjects of each experiment (pipeline/experiments.toml args)
  E5.2) SUBJECTS="S1" ;;
  E5.3) SUBJECTS="S2 S3" ;;
  *) SUBJECTS="S1 S2 S3" ;;
esac
if [[ -n "${TANG_SUBJECTS:-}" ]]; then
  for s in $TANG_SUBJECTS; do
    case "$s" in S1|S2|S3) ;; *) bench_die 2 "TANG_SUBJECTS: S1, S2 or S3, got $s" ;; esac
  done
  SUBJECTS="$TANG_SUBJECTS"
fi

# What each step needs: the steps check these, and `need` reports them.
ENV_TOOLS=(git curl uv)
DATA_TOOLS=(curl unzip md5sum sha256sum xargs)   # download.sh unzips the Box zips and runs xargs -P
PREP_TOOLS=(git)
ENV_GIB=10    # the env about 6 GB, roberta-large 1.4 GB (measured 9.2 GiB, witty_bean_m5wzgvvszg)
DATA_GIB=66   # S1-S3: 65.02 GB (60.6 GiB), plus the unzipped Box archives
PREP_GIB=1    # the patched working copy; its outputs are links into $SYNAPTEXT_RUNS
CUDA_MIN=11.7 # torch 2.0.0 from PyPI is the CUDA 11.7 build

if [[ "$STEP" == need ]]; then
  bench_need_report semantic_fmri "$TARGET" tang2023 tang2023 "$(( ENV_GIB + DATA_GIB + PREP_GIB ))" "$CUDA_MIN" \
    "${ENV_TOOLS[@]}" "${DATA_TOOLS[@]}" "${PREP_TOOLS[@]}"
  exit 0
fi

export CUDA_VISIBLE_DEVICES=""            # setup never uses a GPU (BERTScore would pick one up otherwise)
export NLTK_DATA="$SYNAPTEXT_ROOT/cache/nltk"
LOCK="$(awk '!/^#/ { print; exit }' "$HERE/upstream.lock")"   # owner/repo@sha (not grep | head: SIGPIPE under pipefail)
UP_REPO="${LOCK%@*}"
UP_SHA="${LOCK#*@}"
UP="$SYNAPTEXT_ROOT/upstream/semantic-decoding"
WORK="$SYNAPTEXT_ROOT/work/semantic-decoding"
ENV="$SYNAPTEXT_ROOT/envs/tang2023"
PY="$ENV/bin/python"
PINS="$HERE/lock/tang2023.in"      # direct pins: what `lock` resolves
LOCKED="$HERE/lock/tang2023.txt"   # the resolved env: what `env` installs
SYS_PY310="${TANG_SYSTEM_PYTHON:-/usr/bin/python3.10}"
DATA="$SYNAPTEXT_DATA/tang2023"
OUT="$SYNAPTEXT_RUNS/semantic_fmri"
SUBJECT_MAP=("S1:UTS01" "S2:UTS02" "S3:UTS03")   # repo ID : OpenNeuro ID (SPEC.md section 1a, map_subjects.py)
ENV_INPUTS=("$HERE/setup.sh" "$HERE/upstream.lock" "$LOCKED")
# The files that edits/series and patches/series name, in order, and how many of each this tree holds. Plain `while
# read` loops and counters, no `mapfile` and no empty-array expansion, so that `need`, `--check` and `lock` also run
# under bash 3.2 (macOS's /bin/bash).
SERIES_EDITS=() SERIES_PATCHES=() N_EDITS=0 N_PATCHES=0 HELD_EDITS=0 HELD_PATCHES=0
if [[ -f "$HERE/edits/series" ]]; then
  while read -r _sn _; do
    [[ -z "$_sn" || "$_sn" == \#* ]] && continue
    SERIES_EDITS+=("$HERE/edits/$_sn"); N_EDITS=$((N_EDITS + 1))
    [[ -f "$HERE/edits/$_sn" ]] && HELD_EDITS=$((HELD_EDITS + 1))
  done < "$HERE/edits/series"
fi
if [[ -f "$HERE/patches/series" ]]; then
  while read -r _sn _; do
    [[ -z "$_sn" || "$_sn" == \#* ]] && continue
    SERIES_PATCHES+=("$HERE/patches/$_sn"); N_PATCHES=$((N_PATCHES + 1))
    [[ -f "$HERE/patches/$_sn" ]] && HELD_PATCHES=$((HELD_PATCHES + 1))
  done < "$HERE/patches/series"
fi
unset _sn
# Which set builds the working copy: the edit files when all are here, else the patches when all are here, else none.
CHANGES=""
if (( N_EDITS > 0 && HELD_EDITS == N_EDITS )); then
  CHANGES=edits
  WORK_INPUTS=("$HERE/setup.sh" "$HERE/upstream.lock" "$HERE/edits/series" "${SERIES_EDITS[@]}" "$HERE/ridge_torch.py")
elif (( N_PATCHES > 0 && HELD_PATCHES == N_PATCHES )); then
  CHANGES=patches
  WORK_INPUTS=("$HERE/setup.sh" "$HERE/upstream.lock" "$HERE/patches/series" "${SERIES_PATCHES[@]}" "$HERE/ridge_torch.py")
else
  WORK_INPUTS=("$HERE/setup.sh" "$HERE/upstream.lock")
fi

need_changes() {   # stop, saying why, unless a whole set of changes to the upstream is here
  [[ -n "$CHANGES" ]] && return 0
  local held="$HELD_EDITS of $N_EDITS edit files in edits/series"
  (( N_PATCHES == 0 )) || held+=" and $HELD_PATCHES of $N_PATCHES patches in patches/series"
  bench_die 3 "the changes to HuthLab/semantic-decoding are missing here: $held; see docs/third-party.md, \"HuthLab changes\". E5.2-E5.6 cannot be set up from this tree; their records and scores under results/semantic_fmri/ can be read and checked"
}

# ---- env ------------------------------------------------------------------------------------------------------------
env_done() {
  bench_is_ok semantic_fmri/env "${ENV_INPUTS[@]}" && [[ -x "$PY" ]] \
    && [[ "$(git -C "$UP" rev-parse -q --verify HEAD 2>/dev/null)" == "$UP_SHA" ]]
}

step_upstream() {
  mkdir -p "$(dirname "$UP")"
  if [[ ! -d "$UP/.git" ]]; then
    bench_log "cloning $UP_REPO"
    git clone -q "https://github.com/$UP_REPO.git" "$UP" >&2
  fi
  git -C "$UP" -c advice.detachedHead=false checkout -q "$UP_SHA" >&2
  [[ "$(git -C "$UP" rev-parse HEAD)" == "$UP_SHA" ]] || bench_die 1 "$UP is not at $UP_SHA"
  [[ -z "$(git -C "$UP" status --porcelain)" ]] || bench_die 1 "the pristine clone $UP is dirty"
  bench_log "upstream $UP at $(git -C "$UP" rev-parse --short HEAD), clean"
}

make_venv() {   # dir: a Python 3.10 venv with pip, from the first Python of the header that can make one
  local dir="$1" tc="$SYNAPTEXT_ROOT/toolchains/python"
  # -I -S: skip the system site-packages hooks of other projects (only the venv bootstrap uses the system Python)
  if [[ -x "$SYS_PY310" ]] && "$SYS_PY310" -I -S -m venv "$dir" >/dev/null 2>&1; then return 0; fi
  rm -rf -- "${dir:?}"
  if [[ -x "$SYS_PY310" ]]; then
    bench_log "$SYS_PY310 cannot make a venv with pip (no ensurepip): uv venv --seed on it"
    uv venv -q --seed --python "$SYS_PY310" "$dir" >&2
  else
    UV_PYTHON_INSTALL_DIR="$tc" nice -n 10 uv python install --no-bin 3.10.22 >&2 \
      || UV_PYTHON_INSTALL_DIR="$tc" nice -n 10 uv python install 3.10.22 >&2   # uv < 0.8 has no --no-bin
    UV_PYTHON_INSTALL_DIR="$tc" uv venv -q --seed --python 3.10.22 "$dir" >&2
  fi
}

sync_lock() {   # python: exactly the packages of lock/tang2023.txt, from PYPI_INDEX (lib/workspace.sh); others removed
  # The lock pins pip, setuptools and wheel too, so the env does not depend on how its venv was made (a system venv,
  # or uv's seed on Azure ML), and two builds on different days install the same packages.
  nice -n 10 uv pip sync -q --python "$1" --index-url "$PYPI_INDEX" "$LOCKED" >&2
  "$1" -m pip check >&2
}

resolve_pins() {   # python: pip 24.2, then the direct pins of lock/tang2023.in, from PYPI_INDEX (for `lock` only)
  PIP_INDEX_URL="$PYPI_INDEX" nice -n 10 "$1" -m pip install -q --upgrade "pip==24.2" >&2
  PIP_INDEX_URL="$PYPI_INDEX" nice -n 10 "$1" -m pip install -q -r "$PINS" >&2
  "$1" -m pip check >&2
}

step_assets() {
  mkdir -p "$NLTK_DATA"
  "$PY" -m nltk.downloader -q -d "$NLTK_DATA" wordnet punkt omw-1.4 >&2
  "$PY" - >&2 <<'EOF'
from transformers import AutoConfig, AutoModel, AutoTokenizer
AutoTokenizer.from_pretrained("roberta-large")   # bert_score 0.3.13 default for lang="en"
AutoModel.from_pretrained("roberta-large")
AutoConfig.from_pretrained("openai-gpt")          # GPT-1 architecture of the data_lm checkpoints
# datasets.load_metric fetches the metric scripts from GitHub (tag 2.7.0) on first use; cache them now
from datasets import load_metric
load_metric("bleu", keep_in_memory=True)
load_metric("meteor", keep_in_memory=True)
print("assets cached")
EOF
}

step_env() {
  bench_need_tools "${ENV_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  step_upstream
  if [[ -x "$PY" ]] && ! "$PY" -I -m pip --version >/dev/null 2>&1; then
    bench_log "removing $ENV: an earlier creation stopped before pip was in it"
    rm -rf -- "${ENV:?}"
  fi
  if [[ ! -x "$PY" ]]; then
    bench_log "creating $ENV (Python 3.10)"
    make_venv "$ENV"
  fi
  sync_lock "$PY"
  bench_log "env ready: $("$PY" -V), lock/tang2023.txt ($(grep -vc '^#' "$LOCKED") packages)"
  step_assets
  bench_mark_ok semantic_fmri/env "${ENV_INPUTS[@]}"
}

# ---- data -----------------------------------------------------------------------------------------------------------
data_done() {   # the manifest `synaptext fetch --verify-only` wrote: every row ok (the rule of `synaptext run`'s data gate)
  local m="$SYNAPTEXT_DATA/_manifests/tang2023.tsv"
  [[ -f "$m" ]] && awk -F'\t' 'NR > 1 && NF { n++; if ($6 != "ok") bad++ } END { exit !(n > 0 && bad == 0) }' "$m"
}

step_data() {
  local log sum name bench
  [[ "${SYNAPTEXT_YES:-}" == 1 ]] || bench_die 4 "tang2023 needs a download of about 65 GB into $SYNAPTEXT_DATA/tang2023 (OpenNeuro ds003020 and ds004510, CC0; the authors' Box zips); see pipeline/datasets/tang2023.toml; set SYNAPTEXT_YES=1 to approve"
  env_done || bench_die 1 "download.sh checks the data with the tang2023 env: run setup.sh env E5.2 (or another E5.x) first"
  bench_need_tools "${DATA_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_DATA" $(( DATA_GIB << 30 ))
  bench=$(bench_bin)
  mkdir -p "$SYNAPTEXT_RUNS/_downloads"; log="$SYNAPTEXT_RUNS/_downloads/tang2023.log"
  bench_log "tang2023: Box zips and OpenNeuro data for S1-S3 (log: $log)"
  if ! SUBJECTS="S1:UTS01 S2:UTS02 S3:UTS03" JOBS="${SYNAPTEXT_JOBS:-8}" MIN_FREE_GB="$SYNAPTEXT_MIN_FREE_GB" TANG_PY="$PY" \
       nice -n 10 bash "$HERE/download.sh" > "$log" 2>&1; then
    tail -n 20 "$log" >&2; bench_die 1 "download.sh failed"
  fi
  while read -r sum name; do
    grep -q "sha256 = \"$sum\"" "$REPO/pipeline/datasets/tang2023.toml" \
      || bench_die 1 "sha256 of $name ($sum) is not the one in pipeline/datasets/tang2023.toml"
  done < "$SYNAPTEXT_DATA/tang2023/zips/SHA256SUMS"
  "$bench" --repo "$REPO" fetch tang2023 --verify-only >&2
  data_done || bench_die 1 "tang2023: synaptext fetch --verify-only did not find every file ok"
}

# ---- prepare --------------------------------------------------------------------------------------------------------
prepare_done() {
  local s
  [[ -n "$CHANGES" ]] || return 1
  bench_is_ok semantic_fmri/work "${WORK_INPUTS[@]}" || return 1
  for s in $SUBJECTS; do
    [[ -L "$WORK/data_train/train_response/$s" && -L "$WORK/data_test/test_response/$s" ]] || return 1
    [[ -s "$OUT/data_check_$s.json" ]] || return 1
  done
}

step_work() {   # the working copy: the locked commit + edits/series (or, in the development repository, patches/series)
  [[ -d "$UP/.git" ]] || step_upstream
  if [[ ! -d "$WORK/.git" ]]; then
    mkdir -p "$(dirname "$WORK")"
    git clone -q "$UP" "$WORK" >&2
  fi
  # Reset tracked files to the locked commit, then apply the series. Untracked symlinks survive the reset. Untracked
  # files under decoding/ are files an earlier run put there (utils_ridge/ridge_torch.py): they go too, or applying the
  # series again would fail on them.
  git -C "$WORK" -c advice.detachedHead=false checkout -q --detach "$UP_SHA" >&2
  git -C "$WORK" reset -q --hard "$UP_SHA" >&2
  git -C "$WORK" clean -fq -- decoding >&2
  if [[ "$CHANGES" == edits ]]; then
    # Every anchor's sha256 and every touched file's before and after are checked before anything is written; the
    # last edit file adds our ridge_torch.py.
    local bench log="$WORK.span-edits.log"
    bench=$(bench_bin)
    "$bench" _span_edits --help >/dev/null 2>&1 ||
      bench_die 3 "the synaptext CLI at $bench has no \`_span_edits\` command, which applies edits/series: build the CLI of this checkout (cargo build --release in crates/bench-cli) or set SYNAPTEXT_BIN to it"
    if ! "$bench" _span_edits apply --to "$WORK" "$HERE/edits/series" 2>"$log"; then
      cat "$log" >&2
      # The CLI's check failures, by their wording in crates/bench-cli/src/span_edits.rs (apply); nothing is written.
      if grep -q -E 'before the edits is sha256|the text at the anchor has sha256' "$log"; then
        bench_die 1 "\`synaptext _span_edits apply\` failed (above): a passage or file of $WORK is not what the edit files expect at $UP_SHA; nothing was written"
      elif grep -q 'after the edits is sha256' "$log"; then
        bench_die 1 "\`synaptext _span_edits apply\` failed (above): the edited files differ from the sha256 the edit files record for them, so an edit file is out of step with itself; nothing was written"
      else
        bench_die 1 "\`synaptext _span_edits apply\` failed (above): an edit file that does not parse or a file it could not read or write; see $log"
      fi
    fi
    bench_log "applied edits/series: ${#SERIES_EDITS[@]} edit files"
  else
    for p in "${SERIES_PATCHES[@]}"; do
      git -C "$WORK" apply --whitespace=nowarn "$p" >&2
      bench_log "applied ${p##*/}"
    done
    # The GPU ridge that 0006's ridge.py imports: the bench's own file, beside this script, not a patch.
    install -m 0644 "$HERE/ridge_torch.py" "$WORK/decoding/utils_ridge/ridge_torch.py"
    bench_log "copied ridge_torch.py"
  fi
  # Outputs never go into a clone: models/, results/, scores/ point at $SYNAPTEXT_RUNS.
  mkdir -p "$OUT/models" "$OUT/results" "$OUT/scores"
  for d in models results scores; do ln -sfn "$OUT/$d" "$WORK/$d"; done
  printf '%s\n' data_lm data_train data_test models results scores >> "$WORK/.git/info/exclude"
  sort -u -o "$WORK/.git/info/exclude" "$WORK/.git/info/exclude"
  git -C "$WORK" diff --stat "$UP_SHA" >&2
}

lnk() {   # target link: symlink, never replacing a real file or dir
  [[ -e "$1" ]] || bench_die 1 "missing $1"
  # Already right: leave it. ln -sfn unlinks first, so re-pointing a link that running jobs read through
  # (data_train/, data_test/, data_lm) would open a short window in which it does not exist.
  [[ -L "$2" && "$(readlink "$2")" == "$1" ]] && return 0
  [[ ! -e "$2" || -L "$2" ]] || bench_die 1 "$2 exists and is not a symlink"
  ln -sfn "$1" "$2"
}

voxels_of() {   # cortical voxel count per repo subject ID = non-zero voxels of its mask_thick.nii.gz (SPEC.md 1a)
  case "$1" in S1) echo 81126 ;; S2) echo 94251 ;; S3) echo 95556 ;; *) bench_die 1 "no voxel count for $1" ;; esac
}

step_link() {
  # Wire the upstream data layout into the working copy with symlinks into $SYNAPTEXT_DATA/tang2023 (download.sh fetched
  # it; its MANIFEST.tsv marks it complete). Nothing is copied, moved or written under $SYNAPTEXT_DATA. The working copy
  # gets real data_train/ and data_test/ dirs whose entries point straight at the Box files (data_*/ from the zips)
  # and the OpenNeuro mirror (openneuro/):
  #   data_train/{sess_to_story.json,respdict.json,ROIs}  -> data_train/ (Box)
  #   data_train/train_stimulus                           -> openneuro/ds003020/derivatives/TextGrids
  #   data_train/train_response/<ID>                      -> openneuro/ds003020/derivatives/preprocessed_data/<UTS>
  #   data_test/{eval_segments.json,idf_segments.npy}     -> data_test/ (Box)
  #   data_test/test_stimulus                             -> openneuro/ds004510/derivative/TextGrids
  #   data_test/test_response/<ID>                        -> openneuro/ds004510/derivative/preprocessed_data/<UTS>
  #   data_lm                                             -> data_lm/ (Box)
  local on="$DATA/openneuro" s id uts bad
  [[ -f "$DATA/MANIFEST.tsv" ]] || bench_die 1 "$DATA/MANIFEST.tsv missing: the download is not complete"
  bad=$(awk -F'\t' 'NR > 1 && $5 != 1 {print $1}' "$DATA/MANIFEST.tsv")
  [[ -z "$bad" ]] || bench_die 1 "MANIFEST.tsv rows not ok: $(echo $bad)"
  mkdir -p "$WORK/data_train/train_response" "$WORK/data_test/test_response"
  lnk "$DATA/data_train/sess_to_story.json" "$WORK/data_train/sess_to_story.json"
  lnk "$DATA/data_train/respdict.json" "$WORK/data_train/respdict.json"
  lnk "$DATA/data_train/ROIs" "$WORK/data_train/ROIs"
  lnk "$on/ds003020/derivatives/TextGrids" "$WORK/data_train/train_stimulus"
  lnk "$DATA/data_test/eval_segments.json" "$WORK/data_test/eval_segments.json"
  lnk "$DATA/data_test/idf_segments.npy" "$WORK/data_test/idf_segments.npy"
  lnk "$on/ds004510/derivative/TextGrids" "$WORK/data_test/test_stimulus"
  lnk "$DATA/data_lm" "$WORK/data_lm"
  for s in "${SUBJECT_MAP[@]}"; do
    id="${s%%:*}"; uts="${s#*:}"
    [[ " $SUBJECTS " == *" $id "* ]] || continue
    lnk "$on/ds003020/derivatives/preprocessed_data/$uts" "$WORK/data_train/train_response/$id"
    lnk "$on/ds004510/derivative/preprocessed_data/$uts" "$WORK/data_test/test_response/$id"
    nice -n 10 "$PY" "$HERE/check_data.py" --work "$WORK" --subject "$id" \
      --expect-voxels "$(voxels_of "$id")" --out "$OUT/data_check_$id.json" >&2
  done
}

step_test() {   # the metric tests of the working copy (test_metrics.py)
  SEMDEC_WORK="$WORK" nice -n 10 "$PY" -m pytest -q -p no:cacheprovider "$HERE/test_metrics.py" >&2
}

step_prepare() {
  env_done || bench_die 1 "the tang2023 env is not set up: run setup.sh env $TARGET first"
  if [[ -n "${TANG_SUBJECTS:-}" ]]; then
    data_done || [[ -f "$DATA/MANIFEST.tsv" ]] \
      || bench_die 1 "TANG_SUBJECTS=$TANG_SUBJECTS: no complete $DATA/MANIFEST.tsv: download them with download.sh (SUBJECTS=\"S2:UTS02\"), or run setup.sh data tang2023"
  else
    data_done || bench_die 1 "tang2023 is not downloaded: run setup.sh data tang2023 first"
  fi
  bench_need_tools "${PREP_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_ROOT" $(( PREP_GIB << 30 ))
  step_work
  step_link
  step_test
  bench_mark_ok semantic_fmri/work "${WORK_INPUTS[@]}"
}

# ---- lock (maintainers) ---------------------------------------------------------------------------------------------
step_lock() {
  local scratch="$SYNAPTEXT_ROOT/tmp/lock-tang2023" lock="$LOCKED" ver
  bench_need_tools uv
  rm -rf -- "${scratch:?}"; mkdir -p "$SYNAPTEXT_ROOT/tmp"
  bench_log "resolving lock/tang2023.in in a scratch env ($scratch) on the Python env uses"
  make_venv "$scratch"
  resolve_pins "$scratch/bin/python"
  ver="$("$scratch/bin/python" -c 'import platform; print(platform.python_version())')"
  { echo "# pip freeze --all of a fresh envs/tang2023 (python $ver), $(date -u +%FT%TZ)"
    echo "# setup.sh env installs exactly this (uv pip sync); re-resolve lock/tang2023.in: setup.sh lock <experiment>"
    "$scratch/bin/python" -m pip freeze --all | grep -v '^-e '; } > "$lock.new"
  mv -- "$lock.new" "$lock"
  rm -rf -- "${scratch:?}"
  bench_log "wrote lock/tang2023.txt ($(grep -vc '^#' "$lock") packages); review and commit the diff, then setup.sh env"
}

# ---- dispatch -------------------------------------------------------------------------------------------------------
case "$STEP" in
  env)     if [[ -n "$CHECK" ]]; then env_done; exit; fi
           need_changes
           env_done && { bench_log "env for $TARGET: done"; exit 0; }; step_env ;;
  data)    if [[ -n "$CHECK" ]]; then data_done; exit; fi
           need_changes
           data_done && { bench_log "tang2023: manifest complete"; exit 0; }; step_data ;;
  prepare) if [[ -n "$CHECK" ]]; then prepare_done; exit; fi
           need_changes
           prepare_done && { bench_log "prepare $TARGET: done"; exit 0; }; step_prepare ;;
  lock)    step_lock ;;
esac
bench_log "$STEP $TARGET: done"
