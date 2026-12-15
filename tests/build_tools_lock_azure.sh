#!/usr/bin/env bash
# Azure ML step: resolve scripts/wheel/build-tools.in into the hashed requirements file scripts/wheel/build-tools.txt,
# and check the committed one. Run as a job of its own, or as an extra step of a test batch:
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=1800 scripts/azure/submit.sh build-tools-lock-<sha7> tests/build_tools_lock_azure.sh
#   AZ_BATCH_EXTRA=tests/build_tools_lock_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# then take the file from the log:
#   scripts/azure/logs.sh <job> 1000000 | sed -n '/\[build-tools-begin\]/,/\[build-tools-end\]/p' | sed '1d;$d'
# Steps:
#   1. `uv pip compile --universal --generate-hashes` of build-tools.in (pinned uv below), so one file serves pip on
#      GitHub's runner and uv on Azure, on any Linux and Python the tools support. Printed between [build-tools-begin]
#      and [build-tools-end]. The Mac never resolves it: it runs no uv.
#   2. When build-tools.txt is committed: every pin of build-tools.in is in it, it installs into a new venv with
#      --require-hashes (uv, and pip in a second venv), and its diff against the fresh compile is printed. A diff
#      alone does not fail the step: dependencies release new versions, and the committed file stays valid as long
#      as it installs with its hashes.
# Exit status: 0 compiled and, when committed, the file passed its checks; 1 otherwise.
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
UV=0.13.15
repo="$SYNAPTEXT_ROOT/repo"
in="$repo/scripts/wheel/build-tools.in"
txt="$repo/scripts/wheel/build-tools.txt"
w="$SYNAPTEXT_ROOT/build-tools-lock"
rm -rf "$w" && mkdir -p "$w"
fails=0
result() { if [[ $2 == 0 ]]; then az_log "build tools: $1 ok"; else az_log "build tools: $1 FAIL"; fails=$((fails + 1)); fi; }

# The resolver at a pinned version, in a venv of its own (the node's uv may be another version).
uv venv -q "$w/uv" && uv pip install -q --python "$w/uv/bin/python" "uv==$UV" || { az_log "uv $UV could not be installed"; exit 1; }
"$w/uv/bin/uv" --version
"$w/uv/bin/uv" pip compile --universal --generate-hashes --python-version 3.10 --no-header \
  --custom-compile-command "tests/build_tools_lock_azure.sh (Azure ML)" "$in" -o "$w/build-tools.txt" > "$w/compile.log" 2>&1
rc=$?
cat "$w/compile.log"
result "uv pip compile of build-tools.in" $rc
(( rc == 0 )) || exit 1
{
  echo "# Generated from build-tools.in by tests/build_tools_lock_azure.sh on Azure ML (uv $UV pip compile --universal"
  echo "# --generate-hashes --python-version 3.10). Do not edit by hand."
  cat "$w/build-tools.txt"
} > "$w/build-tools.final.txt"
echo "[build-tools-begin]"
cat "$w/build-tools.final.txt"
echo "[build-tools-end]"

if [[ -f $txt ]]; then
  missing=0
  while read -r pin; do
    [[ -z $pin || $pin == \#* ]] && continue
    grep -qiE "^${pin//./\\.}( |\\\\|$)" "$txt" || { az_log "build tools: $pin is not pinned in build-tools.txt"; missing=1; }
  done < "$in"
  result "every pin of build-tools.in is in build-tools.txt" $missing
  uv venv -q "$w/check-uv" && uv pip install -q --python "$w/check-uv/bin/python" --require-hashes -r "$txt"
  result "build-tools.txt installs with uv --require-hashes" $?
  python3 -m venv "$w/check-pip" && "$w/check-pip/bin/pip" install -q --require-hashes -r "$txt"
  result "build-tools.txt installs with pip --require-hashes" $?
  "$w/check-uv/bin/maturin" --version && "$w/check-uv/bin/twine" --version | sed -n 1p &&
    "$w/check-uv/bin/cargo-zigbuild" --version && "$w/check-uv/bin/python" -I -m ziglang version
  result "the installed tools run" $?
  if diff -u <(grep -v '^#' "$txt") <(grep -v '^#' "$w/build-tools.final.txt") > "$w/diff.txt"; then
    az_log "build tools: the committed file equals a fresh compile"
  else
    az_log "build tools: the committed file differs from a fresh compile (reported only):"; cat "$w/diff.txt"
  fi
else
  az_log "build tools: no scripts/wheel/build-tools.txt committed yet; commit the block above"
fi

az_log "build tools: $fails failed"
(( fails == 0 ))
