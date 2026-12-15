#!/usr/bin/env bash
# Print the log of an Azure ML job, running or finished:  scripts/azure/logs.sh <job name> [lines]
# The workspace comes from scripts/azure/site.sh (environment or the site file outside the repository).
set -euo pipefail
JOB="${1:?job name, e.g. blue_nerve_98n3k9p1xq}"; N="${2:-40}"
source "$(dirname "${BASH_SOURCE[0]}")/site.sh"
url="$(az_job_log_url "$JOB")"
# progress bars rewrite one line with \r: keep the lines that end with a newline
curl -sS "$url" | tr '\r' '\n' | grep -v -e 'it/s\]' -e 'B/s\]' -e '^Downloading' -e '^$' | tail -n "$N"
