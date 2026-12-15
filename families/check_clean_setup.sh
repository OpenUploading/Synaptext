#!/usr/bin/env bash
# Clean-machine check of a family's setup.sh: run what `synaptext reproduce` runs, as a new user would, with no site
# knowledge, then the unit tests against the result.
#
#   bash families/check_clean_setup.sh [--home DIR] [--no-data] <family> <experiment>...
#   bash families/check_clean_setup.sh --home /mnt/clean reading_eeg E2.2 E2.3 E2.4 E2.5
#
# 1. Starts again under `env -i`: no SYNAPTEXT_* or cache variables, no site variables, HOME=DIR (default: a new
#    directory under TMPDIR), so the workspace is DIR/.synaptext.
#    If /data is a symbolic link (scripts/azure/entry.sh makes one for older scripts), it is moved aside
#    for the duration of the check and put back afterwards, so that nothing can lean on it.
# 2. For each experiment: setup.sh env, then data for each of its datasets (pipeline/experiments.toml; downloads are
#    approved with SYNAPTEXT_YES=1; --no-data skips data and prepare), then prepare; after each, `--check` must say done.
# 3. Every step again: each must find its work done and return within a minute (resumable, idempotent).
# 4. The CUDA probe of each family env this setup built (torch sees the cards and runs one tensor op on GPU 0) when
#    nvidia-smi is present.
# 5. pytest of the repository with the core env, in the same clean environment (tests that need a family env use the
#    one just built).
# Exit status: 0 when every step passed, else 1 (the failed steps are listed at the end).
# Needs SYNAPTEXT_BIN (the synaptext CLI to use) unless `synaptext` is on PATH. Never touches a site's workspace.
set -uo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${_CLEAN_CHECK_INNER:-}" ]]; then
  CLEAN_HOME=""; ARGS=()
  while (( $# )); do
    case "$1" in
      --home) CLEAN_HOME="$2"; shift 2 ;;
      *) ARGS+=("$1"); shift ;;
    esac
  done
  (( ${#ARGS[@]} >= 1 )) || { echo "usage: check_clean_setup.sh [--home DIR] [--no-data] <family> <experiment>..." >&2; exit 2; }
  [[ -n "$CLEAN_HOME" ]] || CLEAN_HOME="$(mktemp -d "${TMPDIR:-/tmp}/synaptext-clean.XXXXXX")"
  mkdir -p "$CLEAN_HOME"; CLEAN_HOME="$(cd "$CLEAN_HOME" && pwd)"
  BIN="${SYNAPTEXT_BIN:-$(command -v synaptext || true)}"
  [[ -n "$BIN" && -x "$BIN" ]] || { echo "no synaptext CLI: set SYNAPTEXT_BIN" >&2; exit 2; }
  moved=""
  if [[ -L /data ]]; then
    moved="/data.moved-by-clean-check.$$"
    mv /data "$moved" && echo "[clean] /data (a link) moved aside to $moved for the check"
  fi
  # Only what a fresh login would have: PATH (minus nothing), HOME, locale, and the approvals of this check.
  env -i PATH="$PATH" HOME="$CLEAN_HOME" LANG="${LANG:-C.UTF-8}" TERM=dumb USER="${USER:-$(id -un)}" \
    SYNAPTEXT_BIN="$BIN" SYNAPTEXT_YES=1 SYNAPTEXT_JOBS="${SYNAPTEXT_JOBS:-8}" RE_PREP_JOBS="${RE_PREP_JOBS:-1}" \
    _CLEAN_CHECK_INNER=1 bash "${BASH_SOURCE[0]}" "${ARGS[@]}"
  rc=$?
  if [[ -n "$moved" ]]; then mv "$moved" /data && echo "[clean] /data put back"; fi
  exit "$rc"
fi

NO_DATA=""
if [[ "${1:-}" == --no-data ]]; then NO_DATA=1; shift; fi
FAMILY="$1"; shift; EXPS=("$@")
SETUP="$REPO/families/$FAMILY/setup.sh"
[[ -f "$SETUP" ]] || { echo "no $SETUP" >&2; exit 2; }
# shellcheck source=lib/workspace.sh
source "$REPO/families/lib/workspace.sh"
FAILED=()
say() { printf '[clean %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
step() {   # name command...: run, time, record a failure
  local name="$1" t0 rc; shift
  t0=$(date +%s); say "start $name"
  "$@"; rc=$?
  say "end $name: exit $rc after $(( $(date +%s) - t0 )) s"
  (( rc == 0 )) || FAILED+=("$name (exit $rc)")
  return "$rc"
}
quick() {   # name command...: as step, and it must take under 60 s
  local name="$1" t0 rc; shift
  t0=$(date +%s); "$@"; rc=$?
  local dt=$(( $(date +%s) - t0 ))
  say "again $name: exit $rc after $dt s"
  (( rc == 0 && dt < 60 )) || FAILED+=("again $name (exit $rc, $dt s)")
}

say "workspace: root $SYNAPTEXT_ROOT, data $SYNAPTEXT_DATA, runs $SYNAPTEXT_RUNS, HOME $HOME, site '${SYNAPTEXT_SITE}', bench $SYNAPTEXT_BIN"
say "sources: PyPI $PYPI_INDEX, torch cu111 $TORCH_CU111_LINKS, HF ${HF_ENDPOINT:-https://huggingface.co (default)}, floor ${SYNAPTEXT_MIN_FREE_GB} GiB"
[[ "$SYNAPTEXT_ROOT" == "$HOME/.synaptext" ]] || { say "FAIL: the workspace is not the default one"; exit 1; }
CORE="$(bench_core_python)" || { say "FAIL: core env"; exit 1; }

datasets_of() {
  "$CORE" -I - "$REPO/pipeline/experiments.toml" "$1" <<'PY'
import sys
try:
    import tomllib
except ImportError:  # Python < 3.11: pyproject.toml installs tomli
    import tomli as tomllib
for e in tomllib.load(open(sys.argv[1], "rb"))["experiment"]:
    if e["id"] == sys.argv[2]:
        print(" ".join(e.get("datasets", [])))
PY
}

DATASETS=()
for e in "${EXPS[@]}"; do
  step "env $e" bash "$SETUP" env "$e" && step "env $e --check" bash "$SETUP" env "$e" --check
  [[ -n "$NO_DATA" ]] && continue
  for d in $(datasets_of "$e"); do
    [[ " ${DATASETS[*]-} " == *" $d "* ]] && continue
    DATASETS+=("$d")
    step "data $d" bash "$SETUP" data "$d" && step "data $d --check" bash "$SETUP" data "$d" --check
  done
  step "prepare $e" bash "$SETUP" prepare "$e" && step "prepare $e --check" bash "$SETUP" prepare "$e" --check
done

say "second pass: every step must find its work done"
for e in "${EXPS[@]}"; do
  quick "env $e" bash "$SETUP" env "$e"
  [[ -n "$NO_DATA" ]] || quick "prepare $e" bash "$SETUP" prepare "$e"
done
for d in "${DATASETS[@]-}"; do [[ -z "$d" ]] || quick "data $d" bash "$SETUP" data "$d"; done

if command -v nvidia-smi >/dev/null 2>&1; then
  for py in "$SYNAPTEXT_ROOT"/envs/*/bin/python; do
    [[ "$py" == "$CORE" ]] && continue
    "$py" -c "import torch" 2>/dev/null || continue
    step "cuda probe $(basename "$(dirname "$(dirname "$py")")")" "$py" -c "
import torch
assert torch.cuda.is_available(), 'torch sees no GPU'
cc = torch.cuda.get_device_capability(0)
x = torch.ones(4, device='cuda:0') * 2
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| card', torch.cuda.get_device_name(0), 'sm_%d%d' % cc,
      '| archs', torch.cuda.get_arch_list(), '| op ok:', float(x.sum()) == 8.0)"
  done
fi

uv pip install -q --python "$CORE" --index-url "$PYPI_INDEX" pytest h5py >&2
cd "$REPO" && step "pytest" "$CORE" -m pytest -q -rs -p no:cacheprovider

du -sh "$SYNAPTEXT_ROOT"/{envs,toolchains,upstream,cache,datasets} 2>/dev/null | sed 's/^/[clean] /'
if (( ${#FAILED[@]} )); then
  say "FAILED: ${#FAILED[@]} step(s)"; printf '  - %s\n' "${FAILED[@]}"; exit 1
fi
say "all steps passed"
