#!/usr/bin/env bash
# A step that reads run logs: the lines of an earlier job's run logs that match an extended regex. The account cannot
# read the blob store, and a run module's own logs never reach the job log, so this is how a job's run logs are read
# (for example the GPU peak that gpu_launch.py prints at the end of each E5.3 model fit). Submit it under a name of
# its own, with AZ_STATE_AS naming the earlier job whose state it reads:
#   AZ_STATE_AS=target=<name of the earlier job, e.g. e53-s2> AZ_TIMEOUT=1800 \
#     scripts/azure/submit.sh grep-<that name> scripts/azure/grep_runs.sh '<regex>'
#   scripts/azure/logs.sh <the new job> 400
# The earlier job's state is mounted read-only ("# az-input target" below), so this is safe on the state of a job
# that is still running: nothing here can write to it. Starts nothing, trains nothing, writes nothing; "# az-no-sync":
# entry.sh restores nothing from this job's own state and copies nothing back to it. (Earlier, this step ran under
# the earlier job's own name: entry.sh restored that state with new mtimes and copied it all back at exit, which on
# the state of a running job could put older files over that job's newer ones.)
# az-input target
# az-no-sync
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
PAT="${1:?extended regex, e.g. 'peak allocated'}"
R="${AZ_IN_target:?no state to read: submit with scripts/azure/submit.sh}/runs"
[[ -d "$R" ]] || { echo "grep_runs: no runs/ in the mounted state: submit with AZ_STATE_AS=target=<job name>" >&2; exit 1; }
echo "grep_runs: '$PAT' in the logs under $R ($(find "$R" -type f 2>/dev/null | wc -l) files, read-only mount)"
find "$R" -type f \( -name log -o -name 'log.*' -o -name '*.log' \) -print0 2>/dev/null | sort -z |
  xargs -0 -r grep -H -n -E -- "$PAT" | sed "s|^$R/||" | cut -c1-600 || true
