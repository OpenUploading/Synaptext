#!/usr/bin/env bash
# Copy the records a finished job wrote into this checkout's results/.
#   scripts/azure/pull_results.sh <job name>      the Azure ML job name, e.g. blue_nerve_98n3k9p1xq
# Downloads the job's `records` output (results/**.json only; raw outputs stay on the blob store under
# <state prefix>/<name>/runs/) and adds the files this checkout does not have yet. Nothing is overwritten.
set -euo pipefail
JOB="${1:?Azure ML job name}"
source "$(dirname "${BASH_SOURCE[0]}")/site.sh"    # the workspace: environment or the site file
az_site AZ_SUBSCRIPTION AZ_RESOURCE_GROUP AZ_WORKSPACE AZ_REGION
cd "$(git rev-parse --show-toplevel)"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/synaptext-results.XXXXXX")"; trap 'rm -rf "$tmp"' EXIT
# 1. The records printed into the job log by entry.sh (print_records): works with log access alone.
url="$(az_job_log_url "$JOB")"
curl -sS "$url" | tr -d '\r' > "$tmp/log"
python3 -I - "$tmp/log" "$tmp/named-outputs/records" <<'PY'
import base64, gzip, hashlib, pathlib, re, sys
log, out = sys.argv[1], pathlib.Path(sys.argv[2])
path = sha = None; buf = []
for line in open(log, errors="replace"):
    line = re.sub(r"^(\[[^\]]*\] )*(?=\[record)", "", line.rstrip("\n"))   # stage prefixes such as "[S3] "
    m = re.match(r"\[record-begin (results/\S+\.json) ([0-9a-f]{64})\]$", line)
    if m: path, sha, buf = m.group(1), m.group(2), []; continue
    if path and line.startswith("[record] "): buf.append(line[9:]); continue
    if path and line == f"[record-end {path}]":
        data = gzip.decompress(base64.b64decode("".join(buf)))
        if hashlib.sha256(data).hexdigest() != sha: sys.exit(f"{path}: checksum mismatch in the log")
        if ".." in pathlib.PurePosixPath(path).parts: sys.exit(f"{path}: refused")
        dst = out / path[len("results/"):]; dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(data)
    path = None
PY
# 2. The `records` output, for accounts that can read the blob store (it downloads nothing, silently, for those that cannot).
az ml job download -g "$AZ_RESOURCE_GROUP" -w "$AZ_WORKSPACE" -n "$JOB" --output-name records --download-path "$tmp" >/dev/null 2>&1 || true
n=0
while IFS= read -r -d '' f; do
  rel="${f#*/named-outputs/records/}"
  if [[ ! -f "results/$rel" ]]; then mkdir -p "results/$(dirname "$rel")"; cp "$f" "results/$rel"; echo "new results/$rel"; n=$((n + 1)); fi
done < <(find "$tmp" -path '*/named-outputs/records/*' -name '*.json' -print0)
echo "$n new record(s)"
