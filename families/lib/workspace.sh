# Workspace and package sources for the family scripts, on any machine. Source it, never execute it:
#   source "$(dirname "${BASH_SOURCE[0]}")/../lib/workspace.sh"
#
# Workspace (the rules of synaptext/paths.py and crates/bench-cli/src/paths.rs):
#   1. SYNAPTEXT_ROOT set: used as it is (a site's env file, `synaptext measure`, the Azure entry script).
#   2. Else SYNAPTEXT_ROOT=~/.synaptext, so the shell scripts and the CLI resolve the same root on every machine.
#   SYNAPTEXT_DATA and SYNAPTEXT_RUNS default to $SYNAPTEXT_ROOT/datasets and $SYNAPTEXT_ROOT/runs.
# Caches that are unset go under $SYNAPTEXT_ROOT/cache, so a setup script and the run that reads its downloads agree on
# where they are (HF_HOME, UV_CACHE_DIR, PIP_CACHE_DIR, TORCH_HOME, XDG_CACHE_HOME).
#
# Package and model sources: official by default (pypi.org, download.pytorch.org, huggingface.co, uv's Python
# builds). A site can choose others in families/sites/<SYNAPTEXT_SITE>.sh, selected only by SYNAPTEXT_SITE (for example
# SYNAPTEXT_SITE=cn-mirrors); a site's env file sets it. Each value can still be set on its own:
#   PYPI_INDEX          package index for uv pip
#   TORCH_CU111_LINKS   find-links page with the torch +cu111 wheels (also TORCH_CU113_LINKS, TORCH_CU126_LINKS)
#   ZUCO_HF_MIRROR      Hugging Face host for the ZuCo mirrors (families/reading_eeg/hf_fill.py)
#   UV_PYTHON_INSTALL_MIRROR, HF_ENDPOINT   read by uv and huggingface_hub themselves; unset means their defaults
#   SYNAPTEXT_MIN_FREE_GB   GiB a download must leave free on its disk (default 20)
#
# Helpers for the setup scripts (all print to stderr):
#   bench_log MSG...                    timestamped line
#   bench_die CODE MSG...               message, then exit CODE (the setup exit codes below); for 2, 3 and 4 the
#                                       message is also the one line written to SYNAPTEXT_REASON_FILE when that is set
#   bench_need_tools TOOL...            exit 3 naming every missing tool and how to install it
#   bench_missing_tools TOOL...         prints the missing ones (space-separated); never exits
#   bench_need_report FAMILY EXPERIMENT ENVS DATASETS DISK_GIB CUDA_MIN TOOL...
#                                       `setup.sh need`: one JSON line on stdout (ENVS and DATASETS space-separated;
#                                       an empty CUDA_MIN, for an experiment without torch, is null), then exit 3 as
#                                       bench_need_tools when a tool is missing
#   bench_need_free PATH BYTES          exit 3 if BYTES more would take PATH's disk below SYNAPTEXT_MIN_FREE_GB
#   bench_core_python                   prints the core env's python; builds the env with uv if it is missing
#   bench_bin                           prints the synaptext CLI to call (SYNAPTEXT_BIN, $SYNAPTEXT_ROOT/bin/synaptext,
#                                       `synaptext`)
#   bench_mark_ok NAME INPUT... / bench_is_ok NAME INPUT...
#                                       done markers under $SYNAPTEXT_ROOT/state/setup/; a marker holds the sha256 of
#                                       its input files, so a changed lock file or patch makes the step run again
#   bench_resolve_lock FAMILY ENV PYTHON [UV-PIP-ARG...]
#                                       `setup.sh lock`: resolve families/FAMILY/lock/ENV.in afresh in a scratch env
#                                       and write the result to lock/ENV.txt (a maintainer step: it rewrites a file in
#                                       this checkout; `synaptext measure` never calls it). A family script other
#                                       than setup.sh sets SYNAPTEXT_SETUP_SCRIPT to its name, which the lock file's
#                                       header and the closing message then give
#
# Exit codes of every families/<family>/setup.sh (the same as the synaptext CLI's): 0 done; 1 failed (with --check: not
# done); 2 usage; 3 this machine cannot do it (missing tool, disk floor, no home directory); 4 a download
# needs SYNAPTEXT_YES=1. Before 2, 3 or 4, the reason is written as one line to $SYNAPTEXT_REASON_FILE when it is set
# (`synaptext measure --json` gives it to agents as the step's reason).

_bench_lib_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The variables are SYNAPTEXT_* (the Synaptext rename). Their older name, BENCH_*, keeps working for now:
# each SYNAPTEXT_<NAME> that is unset or empty is taken from BENCH_<NAME>, with one note on stderr, as the CLI and the
# synaptext package do.
_bench_old=""
for _bench_r in $(for _bench_k in ${!BENCH_@}; do echo "${_bench_k#BENCH_}"; done | sort -u); do
  _bench_n="SYNAPTEXT_$_bench_r"
  _bench_k="BENCH_$_bench_r"
  [[ -n "$_bench_r" && -z "${!_bench_n:-}" && -n "${!_bench_k:-}" ]] || continue
  export "$_bench_n=${!_bench_k}"
  _bench_old+="${_bench_old:+, }$_bench_k as $_bench_n"
done
[[ -z "$_bench_old" ]] || printf 'note: read %s; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be removed in a later minor release\n' \
  "$_bench_old" >&2
unset _bench_k _bench_n _bench_r _bench_old

_bench_reason() {   # one line for SYNAPTEXT_REASON_FILE, when the caller asked for it
  if [[ -n "${SYNAPTEXT_REASON_FILE:-}" ]]; then printf '%s\n' "$*" > "$SYNAPTEXT_REASON_FILE" || true; fi
}

if [[ -z "${SYNAPTEXT_ROOT:-}" ]]; then
  if [[ -z "${HOME:-}" ]]; then
    _bench_why="SYNAPTEXT_ROOT is not set and there is no home directory for the default workspace; set SYNAPTEXT_ROOT"
    printf 'ERROR: %s\n' "$_bench_why" >&2; _bench_reason "$_bench_why"
    return 3 2>/dev/null || exit 3
  fi
  SYNAPTEXT_ROOT="$HOME/.synaptext"
fi
export SYNAPTEXT_ROOT
export SYNAPTEXT_DATA="${SYNAPTEXT_DATA:-$SYNAPTEXT_ROOT/datasets}"
export SYNAPTEXT_RUNS="${SYNAPTEXT_RUNS:-$SYNAPTEXT_ROOT/runs}"
export HF_HOME="${HF_HOME:-$SYNAPTEXT_ROOT/cache/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$SYNAPTEXT_ROOT/cache/uv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$SYNAPTEXT_ROOT/cache/pip}"
export TORCH_HOME="${TORCH_HOME:-$SYNAPTEXT_ROOT/cache/torch}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SYNAPTEXT_ROOT/cache/xdg}"

export SYNAPTEXT_SITE="${SYNAPTEXT_SITE:-}"
if [[ -n "$SYNAPTEXT_SITE" && -f "$_bench_lib_dir/../sites/$SYNAPTEXT_SITE.sh" ]]; then
  # shellcheck disable=SC1090
  source "$_bench_lib_dir/../sites/$SYNAPTEXT_SITE.sh"
fi
export PYPI_INDEX="${PYPI_INDEX:-https://pypi.org/simple}"
export TORCH_CU111_LINKS="${TORCH_CU111_LINKS:-https://download.pytorch.org/whl/torch_stable.html}"
export TORCH_CU113_LINKS="${TORCH_CU113_LINKS:-https://download.pytorch.org/whl/torch_stable.html}"
export TORCH_CU126_LINKS="${TORCH_CU126_LINKS:-https://download.pytorch.org/whl/cu126/torch/}"
export ZUCO_HF_MIRROR="${ZUCO_HF_MIRROR:-https://huggingface.co}"
export SYNAPTEXT_MIN_FREE_GB="${SYNAPTEXT_MIN_FREE_GB:-20}"

bench_log() { printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$*" >&2; }

bench_die() {
  local code="$1"; shift
  printf 'ERROR: %s\n' "$*" >&2
  case "$code" in 2|3|4) _bench_reason "$*" ;; esac
  exit "$code"
}

_bench_tool_hint() {   # tool -> how to get it, for the one-line error
  local pkg
  case "$1" in
    uv) echo "uv: curl -LsSf https://astral.sh/uv/install.sh | sh, or pip install uv"; return ;;
    md5sum|sha256sum|timeout|stat|df|sort|nice) pkg=coreutils ;;
    flock) pkg=util-linux ;;
    xargs|find) pkg=findutils ;;
    awk) pkg=gawk ;;
    *) pkg="$1" ;;
  esac
  echo "$1: apt-get install $pkg (Debian, Ubuntu) or dnf install $pkg (Fedora, RHEL)"
}

bench_missing_tools() {
  local t missing=()
  for t in "$@"; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
  echo "${missing[*]+"${missing[*]}"}"   # bash < 4.4 calls an empty array unbound under set -u
}

bench_need_tools() {
  local t missing hints=""
  missing=$(bench_missing_tools "$@")
  [[ -z "$missing" ]] && return 0
  for t in $missing; do hints+="${hints:+; }$(_bench_tool_hint "$t")"; done
  bench_die 3 "missing on this machine: $missing. Install them, then run again: $hints"
}

_bench_json_list() { local out="" t; for t in "$@"; do out+="${out:+,}\"$t\""; done; printf '[%s]' "$out"; }

bench_need_report() {   # family experiment envs datasets disk_gib cuda_min tool...
  local family="$1" exp="$2" envs="$3" datasets="$4" disk="$5" cuda="$6" t tools=() missing ok=true
  shift 6
  # ${tools[*]+...}: an experiment may need no tool, and bash < 4.4 calls an empty array unbound under set -u
  for t in "$@"; do [[ " ${tools[*]+"${tools[*]}"} " == *" $t "* ]] || tools+=("$t"); done
  missing=$(bench_missing_tools ${tools[@]+"${tools[@]}"})
  [[ -z "$missing" ]] || ok=false
  [[ -n "$cuda" ]] && cuda="\"$cuda\"" || cuda=null   # a JSON string, or null for an experiment without torch
  # shellcheck disable=SC2086   # envs, datasets and missing are space-separated lists of plain names
  printf '{"family":"%s","experiment":"%s","envs":%s,"datasets":%s,"tools":%s,"missing_tools":%s,"disk_gb":%s,"cuda_min":%s,"ok":%s}\n' \
    "$family" "$exp" "$(_bench_json_list $envs)" "$(_bench_json_list $datasets)" "$(_bench_json_list ${tools[@]+"${tools[@]}"})" \
    "$(_bench_json_list $missing)" "$disk" "$cuda" "$ok"
  bench_need_tools ${tools[@]+"${tools[@]}"}
}

bench_free_bytes() {   # path -> bytes free on its disk (the nearest existing parent's)
  local p="$1"
  while [[ ! -e "$p" && "$p" != / ]]; do p="$(dirname "$p")"; done
  df -Pk "$p" | awk 'NR==2 {printf "%.0f\n", $4 * 1024}'   # %.0f: mawk prints 2.9e+12 for a 2.7 TB disk
}

bench_need_free() {   # path bytes
  local free floor
  free=$(bench_free_bytes "$1"); floor=$(( SYNAPTEXT_MIN_FREE_GB * 1073741824 ))
  if (( free - $2 < floor )); then
    bench_die 3 "$1: $(( free >> 30 )) GiB free, $(( $2 >> 30 )) GiB needed, and ${SYNAPTEXT_MIN_FREE_GB} GiB must stay free (SYNAPTEXT_MIN_FREE_GB)"
  fi
}

bench_repo() { cd "$_bench_lib_dir/../.." && pwd; }

bench_core_python() {   # the core env (pyproject.toml), built with uv from PYPI_INDEX when it is missing
  local env="$SYNAPTEXT_ROOT/envs/core" repo
  if [[ ! -x "$env/bin/python" ]] || ! "$env/bin/python" -I -c "import numpy, scipy, pandas" >/dev/null 2>&1; then
    bench_need_tools uv
    repo="$(bench_repo)"
    bench_log "building the core env $env from $repo/pyproject.toml"
    UV_PYTHON_INSTALL_DIR="$SYNAPTEXT_ROOT/toolchains/python" uv venv -q --allow-existing --python 3.11 "$env" >&2
    uv pip install -q --python "$env/bin/python" --index-url "$PYPI_INDEX" -r "$repo/pyproject.toml" >&2
  fi
  echo "$env/bin/python"
}

bench_bin() {
  if [[ -n "${SYNAPTEXT_BIN:-}" ]]; then echo "$SYNAPTEXT_BIN"
  elif [[ -x "$SYNAPTEXT_ROOT/bin/synaptext" ]]; then echo "$SYNAPTEXT_ROOT/bin/synaptext"
  elif command -v synaptext >/dev/null 2>&1; then command -v synaptext
  else bench_die 3 "no synaptext CLI: set SYNAPTEXT_BIN, or build it (cargo build --release in crates/bench-cli)"
  fi
}

_bench_inputs_sum() {   # files... -> one sha256 over their contents and names
  local f
  for f in "$@"; do printf '%s ' "$(basename "$f")"; sha256sum < "$f" | cut -d' ' -f1; done | sha256sum | cut -d' ' -f1
}

bench_mark_ok() {   # name input-files...
  local m="$SYNAPTEXT_ROOT/state/setup/$1.ok"; shift
  mkdir -p "$(dirname "$m")"
  _bench_inputs_sum "$@" > "$m"
}

bench_is_ok() {   # name input-files...
  local m="$SYNAPTEXT_ROOT/state/setup/$1.ok"; shift
  [[ -f "$m" && "$(cat "$m")" == "$(_bench_inputs_sum "$@")" ]]
}

bench_resolve_lock() {   # family env python uv-pip-args...: lock/<env>.in -> lock/<env>.txt
  # Install the direct requirements with uv, then `uv pip freeze`.
  # It starts from an empty env, so nothing left over from the old lock can enter the new one. The
  # family env itself is untouched: the changed lock file invalidates its marker, and `setup.sh env` syncs it.
  local family="$1" env="$2" py="$3"; shift 3
  local dir lock scratch
  dir="$(bench_repo)/families/$family/lock"; lock="$dir/$env.txt"; scratch="$SYNAPTEXT_ROOT/tmp/lock-$env"
  [[ -f "$dir/$env.in" ]] || bench_die 1 "no $dir/$env.in to resolve"
  bench_need_tools uv
  # A failing uv call exits 1, as families/SETUP.md says, never with uv's own code (2 means usage to `synaptext`).
  nice -n 10 uv python install --no-bin "$py" >&2 || nice -n 10 uv python install "$py" >&2 \
    || bench_die 1 "uv python install $py failed"   # the second form: uv < 0.8 has no --no-bin
  rm -rf -- "${scratch:?}"
  mkdir -p "$SYNAPTEXT_ROOT/tmp"
  uv venv -q --python "$py" "$scratch" >&2 || bench_die 1 "uv venv $scratch failed"
  bench_log "resolving lock/$env.in in a scratch env ($scratch)"
  nice -n 10 uv pip install -q --python "$scratch/bin/python" --index-url "$PYPI_INDEX" "$@" -r "$dir/$env.in" >&2 \
    || bench_die 1 "uv pip install -r lock/$env.in failed"
  { echo "# uv pip freeze of envs/$env (python $("$scratch/bin/python" -c 'import platform; print(platform.python_version())')), $(date -u +%FT%TZ)"
    echo "# rebuild: bash families/$family/${SYNAPTEXT_SETUP_SCRIPT:-setup.sh} env <experiment>; re-resolve: ${SYNAPTEXT_SETUP_SCRIPT:-setup.sh} lock <experiment>   (direct pins and why: lock/$env.in)"
    uv pip freeze --python "$scratch/bin/python"; } > "$lock.new" || bench_die 1 "uv pip freeze of $scratch failed"
  mv -- "$lock.new" "$lock"
  rm -rf -- "${scratch:?}"
  bench_log "wrote lock/$env.txt ($(grep -vc '^#' "$lock") packages); review the diff, then run ${SYNAPTEXT_SETUP_SCRIPT:-setup.sh} env"
}
