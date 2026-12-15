#!/usr/bin/env bash
# A step that does nothing: scripts/azure/entry.sh restores the records an earlier job of the same name wrote to the
# state mount and prints every record that is not part of the checkout into the job log when the step ends
# (print_records). Use it to fetch the records of a finished job whose log does not carry them:
#   AZ_TIMEOUT=1800 scripts/azure/submit.sh <name of the earlier job, e.g. e53> scripts/azure/print_records.sh
#   scripts/azure/pull_results.sh <the new job>
# "# az-no-sync" below: entry.sh restores only the records (to local disk) and copies nothing back to the state, so
# this is also safe on the state of a job that is still running.
# az-no-sync
set -euo pipefail
echo "print_records: nothing to run; entry.sh prints the restored records on exit"
