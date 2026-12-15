#!/usr/bin/env bash
# Set up the inner-speech EEG experiments on any Linux machine: the entry `synaptext measure` calls (families/SETUP.md).
#
#   bash families/inner_speech_eeg/setup.sh env     <experiment> [--check]   E1.1-E1.8
#   bash families/inner_speech_eeg/setup.sh data    ds003626     [--check]
#   bash families/inner_speech_eeg/setup.sh prepare <experiment> [--check]
#   bash families/inner_speech_eeg/setup.sh need    <experiment>
#   bash families/inner_speech_eeg/setup.sh lock    E1.6
#
#   env      E1.6: envs/inner_speech_eeg_cu128 (Python 3.10.12, torch 2.7.1+cu126), synced exactly to
#                  lock/inner_speech_eeg_cu128.txt. "cu128" is the env's historical name (pipeline/experiments.toml);
#                  its torch is the +cu126 build the E1.6 record names. Then a CPU import check of the run module.
#                  It never syncs over an env it did not build (no done marker, and no ownership note for a venv on
#                  the workspace's own Python): it stops with exit 3 and asks for that env to be moved aside. Where
#                  that path holds a hand-built env, such as the one E1.6 ran in, whose full freeze was never
#                  committed, syncing it would erase the only copy.
#            E1.1-E1.5, E1.7, E1.8: nothing; they run on the core env (pyproject.toml), which `synaptext measure`
#                  builds first.
#   data     `synaptext fetch ds003626`: the derivatives of OpenNeuro ds003626 (150 files, 6.8 GB, CC0) from
#            OpenNeuro's S3, each file checked by `synaptext fetch` against the S3 listing. Needs SYNAPTEXT_YES=1.
#   prepare  nothing: the run modules read the derivatives as they are (data.py).
#   need     one JSON line on stdout: the envs, datasets, tools, GiB and CUDA version the experiment's setup needs, and
#            the tools this machine lacks (exit 3 when any is missing); writes nothing (families/SETUP.md)
#   lock     maintainers only, E1.6: resolves lock/inner_speech_eeg_cu128.in afresh in a scratch env with the env's
#            Python and torch wheel index, and rewrites lock/inner_speech_eeg_cu128.txt (bench_resolve_lock in
#            lib/workspace.sh). Review the diff and commit it in a PR; `env` then syncs the env to it. The other
#            experiments run on the core env, whose requirements are pyproject.toml's.
#
# --check: exit 0 when that step is done, 1 when not; no network, no builds, no downloads.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../lib/workspace.sh
source "$HERE/../lib/workspace.sh"

EXPERIMENTS="E1.1|E1.2|E1.3|E1.4|E1.5|E1.6|E1.7|E1.8"
usage() {
  bench_die 2 "usage: setup.sh env|prepare|need <$EXPERIMENTS> [--check] | setup.sh data ds003626 [--check] | setup.sh lock E1.6"
}
STEP="${1:-}"; TARGET="${2:-}"; CHECK="${3:-}"
[[ -z "$CHECK" || ( "$CHECK" == --check && "$STEP" != need && "$STEP" != lock ) ]] || usage
case "$STEP" in
  env|prepare|need) case "$TARGET" in E1.[1-8]) ;; *) usage ;; esac ;;
  lock) [[ "$TARGET" == E1.6 ]] || usage ;;
  data) [[ "$TARGET" == ds003626 ]] || usage ;;
  *) usage ;;
esac

ENV_NAME=inner_speech_eeg_cu128   # E1.6 only (pipeline/experiments.toml)
PY_CU128=3.10.12                  # the E1.6 record's Python
LOCK="$HERE/lock/$ENV_NAME.txt"
ENV_DIR="$SYNAPTEXT_ROOT/envs/$ENV_NAME"
PY="$ENV_DIR/bin/python"
ENV_MARK=inner_speech_eeg/env-cu128   # $SYNAPTEXT_ROOT/state/setup/$ENV_MARK.ok (lib/workspace.sh)
ENV_OWNED="$SYNAPTEXT_ROOT/state/setup/$ENV_MARK.owned"   # written before this script creates ENV_DIR (step_env)

# What each step needs: the steps check these, and `need` reports them. `data` needs no tool of its own: `synaptext fetch`
# downloads with the synaptext binary itself.
ENV_TOOLS=(uv sha256sum xargs)
ENV_GIB=8     # torch 2.7.1+cu126 with its CUDA wheels, about 6 GB
DATA_GIB=7    # 6.8 GB (pipeline/datasets/ds003626.toml)

if [[ "$STEP" == need ]]; then
  if [[ "$TARGET" == E1.6 ]]; then
    bench_need_report inner_speech_eeg "$TARGET" "$ENV_NAME" ds003626 $(( ENV_GIB + DATA_GIB )) 12.6 "${ENV_TOOLS[@]}"
  else
    bench_need_report inner_speech_eeg "$TARGET" "" ds003626 "$DATA_GIB" ""
  fi
  exit 0
fi

# uv's CPython builds go into the workspace (families/SETUP.md: toolchains/python/), never under $HOME, so the env's
# interpreter link does not depend on the home directory; as in the other families' setup.sh.
export UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python"
export UV_PYTHON_DOWNLOADS=manual
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"

# ---- env ------------------------------------------------------------------------------------------------------------
env_inputs() { echo "$LOCK" "$HERE/setup.sh"; }
env_done() {
  [[ "$TARGET" == E1.6 ]] || return 0   # the core env's experiments: nothing here
  local inputs
  read -ra inputs <<<"$(env_inputs | xargs)"
  bench_is_ok "$ENV_MARK" "${inputs[@]}" && [[ -x "$PY" ]]
}
owned_by_note() {   # the ownership note counts only for a venv on the workspace's own uv Python, or one not made yet
  local cfg="$ENV_DIR/pyvenv.cfg" home tc
  [[ -f "$ENV_OWNED" ]] || return 1
  [[ -f "$cfg" ]] || return 0   # this script stopped before `uv venv` wrote it
  home=$(sed -n 's/^home *= *//p' "$cfg" | head -n 1)
  tc=$(cd -P "$UV_PYTHON_INSTALL_DIR" 2>/dev/null && pwd)
  [[ -n "$home" && ( "$home" == "$UV_PYTHON_INSTALL_DIR"/* || ( -n "$tc" && "$home" == "$tc"/* ) ) ]]
}
step_env() {
  local inputs
  # An env this script never created (neither its done marker, even a stale one, nor the ownership note it writes
  # before `uv venv`) is someone's: keep it whole. With the note, a first build that failed or was stopped after
  # `uv venv` is still this script's own, and the next run carries on with it. The note names a path, not an env, so
  # it counts only while that path holds a venv on the workspace's own Python (owned_by_note): an env moved back there
  # by hand after a failed build is someone's again.
  if [[ ( -e "$ENV_DIR" || -L "$ENV_DIR" ) && ! -f "$SYNAPTEXT_ROOT/state/setup/$ENV_MARK.ok" ]] && ! owned_by_note; then
    bench_die 3 "$ENV_DIR exists, but this script did not build it (no marker $SYNAPTEXT_ROOT/state/setup/$ENV_MARK.ok, and no $ENV_OWNED for a venv on $UV_PYTHON_INSTALL_DIR); it may be a hand-built env, such as the one E1.6 ran in, whose full freeze was never committed. Move it aside and run again: setup.sh will not sync over it. To keep a record of it, save its \`uv pip freeze\` before moving it"
  fi
  bench_need_tools "${ENV_TOOLS[@]}"
  bench_need_free "$SYNAPTEXT_ROOT" $(( ENV_GIB << 30 ))
  # A failing uv call exits 1, as the contract says, never with uv's own code (2 means usage to `synaptext`).
  nice -n 10 uv python install --no-bin "$PY_CU128" >&2 || nice -n 10 uv python install "$PY_CU128" >&2 \
    || bench_die 1 "uv python install $PY_CU128 failed"   # the second form: uv < 0.8 has no --no-bin
  if [[ ! -x "$PY" ]]; then   # new, or our own env whose interpreter link broke: start it afresh
    if [[ ! -e "$ENV_DIR" && ! -L "$ENV_DIR" ]]; then   # this script creates it: say so before uv does
      mkdir -p "$(dirname "$ENV_OWNED")"
      echo "$ENV_DIR: created by setup.sh env E1.6 at $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$ENV_OWNED"
    fi
    uv venv -q --clear --python "$PY_CU128" "$ENV_DIR" >&2 || uv venv -q --python "$PY_CU128" "$ENV_DIR" >&2 \
      || bench_die 1 "uv venv $ENV_DIR failed"   # the second form: uv < 0.8 has no --clear and replaces anyway
  fi
  nice -n 10 uv pip sync -q --python "$PY" --index-url "$PYPI_INDEX" --find-links "$TORCH_CU126_LINKS" \
    --index-strategy unsafe-best-match "$LOCK" >&2 || bench_die 1 "uv pip sync of lock/$ENV_NAME.txt failed"
  "$PY" -c "import torch; print('$ENV_NAME: torch', torch.__version__, '| cuda', torch.version.cuda, '| cuda available', torch.cuda.is_available())" >&2 \
    || bench_die 1 "envs/$ENV_NAME cannot import torch"
  # The run module and what it imports (bench, EEGNet, the loader), on CPU, from the repository as `synaptext run` runs it.
  (cd "$REPO" && CUDA_VISIBLE_DEVICES="" "$PY" -c \
    "import families.inner_speech_eeg.run_h4, families.inner_speech_eeg.eegnet, mne, pyriemann; print('imports ok: run_h4')" >&2) \
    || bench_die 1 "envs/$ENV_NAME cannot import the run module families.inner_speech_eeg.run_h4"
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
  [[ "${SYNAPTEXT_YES:-}" == 1 ]] || bench_die 4 "$ds needs a download into $SYNAPTEXT_DATA (Nieto et al. 2022 inner-speech EEG, OpenNeuro ds003626 derivatives, 150 files, 6.8 GB, CC0; see pipeline/datasets/$ds.toml and \`synaptext fetch $ds --dry-run\`); set SYNAPTEXT_YES=1 to approve"
  bench=$(bench_bin)
  mkdir -p "$SYNAPTEXT_RUNS/_downloads"; log="$SYNAPTEXT_RUNS/_downloads/$ds.log"
  bench_log "$ds: downloading (log: $log)"
  "$bench" --repo "$REPO" fetch "$ds" > "$log" 2>&1 || { tail -n 20 "$log" >&2; bench_die 1 "synaptext fetch $ds failed"; }
  tail -n 3 "$log" >&2
  data_done "$ds" || bench_die 1 "$ds: the manifest does not have every file ok"
}

# ---- lock (maintainers) ---------------------------------------------------------------------------------------------
LOCK_NOTE="# The lock holds the seven direct versions the E1.6 record names (lock/$ENV_NAME.in), "
LOCK_NOTE+="not the transitive freeze of the env it ran in, which was never committed."
step_lock() {   # from an empty scratch env (lib/workspace.sh); every resolution keeps the note on what it holds
  bench_resolve_lock inner_speech_eeg "$ENV_NAME" "$PY_CU128" --find-links "$TORCH_CU126_LINKS" \
    --index-strategy unsafe-best-match
  { head -n 2 "$LOCK"; echo "$LOCK_NOTE"; tail -n +3 "$LOCK"; } > "$LOCK.new"
  mv -- "$LOCK.new" "$LOCK"
}

# ---- dispatch -------------------------------------------------------------------------------------------------------
case "$STEP" in
  env)     if [[ -n "$CHECK" ]]; then env_done; exit; fi
           env_done && { bench_log "env for $TARGET: done"; exit 0; }; step_env ;;
  data)    if [[ -n "$CHECK" ]]; then data_done "$TARGET"; exit; fi
           data_done "$TARGET" && { bench_log "$TARGET: manifest complete"; exit 0; }; step_data "$TARGET" ;;
  prepare) exit 0 ;;   # nothing to prepare for any E1.x, with or without --check
  lock)    step_lock ;;
esac
bench_log "$STEP $TARGET: done"
