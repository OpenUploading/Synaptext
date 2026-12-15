#!/usr/bin/env bash
# Download the preprocessed derivatives of Nieto et al. 2022 (OpenNeuro ds003626) from the public
# OpenNeuro S3 bucket: 150 files, 7.2 GB (listed 2026-12-03). Resumable and parallel (JOBS, default 8):
# files already present with the listed size are skipped. Usage: source env.sh; bash families/inner_speech_eeg/download.sh
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
: "${SYNAPTEXT_DATA:?source env.sh first}"
DEST="$SYNAPTEXT_DATA/ds003626"
PREFIX="ds003626/derivatives/"
mkdir -p "$DEST"
LIST="$DEST/.s3_listing.tsv"
# Parse with a bench env python, never a system python3: a shared machine's system interpreter may load another
# project's site hook, which -I does not block (docs/protocol.md §2).
PYI="${SYNAPTEXT_ROOT:?source env.sh first}/envs/core/bin/python"
[[ -x "$PYI" ]] || { echo "no core env python at $PYI"; exit 2; }
curl -sf "https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=${PREFIX}&max-keys=1000" \
  | "$PYI" -I -c '
import sys, re
x = sys.stdin.read()
assert "<IsTruncated>false" in x, "listing truncated: add pagination"
for k, s in re.findall(r"<Key>([^<]+)</Key><LastModified>[^<]+</LastModified><ETag>[^<]+</ETag><Size>(\d+)</Size>", x):
    print(f"{k}\t{s}")' > "$LIST"
echo "$(wc -l < "$LIST") files to check"
fetch() {  # key size
  local key="$1" size="$2" out="$DEST/${1#ds003626/}"
  if [[ -f "$out" && "$(stat -c %s "$out")" == "$size" ]]; then return 0; fi
  mkdir -p "$(dirname "$out")"
  curl -sf --retry 5 --retry-delay 5 -C - -o "$out" "https://s3.amazonaws.com/openneuro.org/$key" || true
  [[ "$(stat -c %s "$out" 2>/dev/null)" == "$size" ]] || { echo "FAILED $key"; return 1; }
  echo "ok $key"
}
export -f fetch; export DEST
tr '\t' ' ' < "$LIST" | xargs -P "${JOBS:-8}" -L 1 bash -c 'fetch "$@"' _
echo "done: $(du -sh "$DEST" | cut -f1) in $DEST"
