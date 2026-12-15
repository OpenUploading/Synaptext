#!/usr/bin/env bash
# Copy the Azure ML blob state (every job's state/<name>/ and records/<name>/) from one prefix of the workspace blob
# store to another, inside our account's rights: the account cannot read the blob store itself, so one command job
# mounts the old prefix read-only and the new one read-write and copies on the node (scripts/azure/copy_state_node.sh).
# The old prefix is never written or deleted. The job log lists, for every subtree, the file count and bytes of the old
# prefix, then of the new one after the copy, and every difference; the job fails if there is any.
#
# Usage, from the repository root of a clean, pushed checkout (the job runs `git archive HEAD`):
#   AZ_CLUSTER=a100x8-lp scripts/azure/copy_state.sh <old prefix> [<new prefix>]
#   <old prefix>  the folder to copy from, e.g. the prefix before the Synaptext rename
#   <new prefix>  default: SYNAPTEXT_STATE_PREFIX (lib.sh) without /state, i.e. `synaptext`
# Submit it only when no job that reads or writes the state is running or queued: a job's mounts are fixed when it is
# submitted, so a job still running after the copy writes to the old prefix only. Run again, it copies only the files
# that are missing or of another size in the new prefix, and checks again.
#   AZ_TIMEOUT  the job's time limit in seconds (default 21600)
#   AZ_DRY_RUN=1  print the job file, submit nothing
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$(dirname "${BASH_SOURCE[0]}")/site.sh"
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
az_site AZ_RESOURCE_GROUP AZ_WORKSPACE AZ_CLUSTER
OLD="${1:?old prefix, e.g. the one before the rename}"; NEW="${2:-${SYNAPTEXT_STATE_PREFIX%/state}}"
for p in "$OLD" "$NEW"; do
  [[ "$p" =~ ^[a-z0-9][a-z0-9_-]*$ ]] || { echo "prefix '$p': one folder name, lowercase letters, digits, - and _" >&2; exit 2; }
done
[[ "$OLD" != "$NEW" ]] || { echo "the new prefix is the old one ($OLD)" >&2; exit 2; }
cd "$(git rev-parse --show-toplevel)"
az_require_clean
commit="$(git rev-parse --short HEAD)"
stage="$(mktemp -d "${TMPDIR:-/tmp}/synaptext-azure.XXXXXX")"
az_snapshot HEAD "$stage/code"
cat > "$stage/job.yml" <<YAML
\$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
display_name: synaptext-copy-state-$commit
experiment_name: synaptext
description: 'Synaptext: copy the blob state $OLD/ to $NEW/ at $commit (scripts/azure/copy_state.sh)'
compute: azureml:$AZ_CLUSTER
environment: $AZ_ENVIRONMENT
code: $stage/code
inputs:
  old:
    type: uri_folder
    mode: ro_mount
    path: $(az_blob "$OLD")
outputs:
  new:
    type: uri_folder
    mode: rw_mount
    path: $(az_blob "$NEW")
command: bash scripts/azure/copy_state_node.sh \${{inputs.old}} \${{outputs.new}}
limits:
  timeout: ${AZ_TIMEOUT:-21600}
YAML
echo "copy $(az_blob "$OLD") -> $(az_blob "$NEW") at $commit" >&2
az_job_submit "$stage"
