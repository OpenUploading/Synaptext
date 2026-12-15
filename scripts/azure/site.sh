# The Azure ML workspace that the scripts run on the submitting machine (submit.sh, logs.sh, pull_results.sh) talk
# to. The repository names none. Each value comes from the environment, or else from the file AZ_SITE_ENV points to
# (default ~/.config/synaptext/azureml.env), which stays outside the repository and holds plain lines:
#   AZ_SUBSCRIPTION=<subscription id>
#   AZ_RESOURCE_GROUP=<resource group of the workspace>
#   AZ_WORKSPACE=<Azure ML workspace>
#   AZ_REGION=<the workspace's region: its artifact API is https://<region>.api.azureml.ms>
#   AZ_CLUSTER=<compute cluster jobs go to; submit.sh only>
# The file is read, not sourced: only AZ_* names are taken, and a value already in the environment wins.
# Sourced by those scripts; needs bash 3.2 or later (macOS ships 3.2).

# az_site VAR...: read the site file, then stop with a message naming every VAR that is still unset.
az_site() {
  local f="${AZ_SITE_ENV:-$HOME/.config/synaptext/azureml.env}" k v miss=""
  if [[ -f $f ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
      [[ $line =~ ^[[:space:]]*(export[[:space:]]+)?(AZ_[A-Z_]+)=(.*)$ ]] || continue
      k="${BASH_REMATCH[2]}"; v="${BASH_REMATCH[3]}"
      v="${v%\"}"; v="${v#\"}"; v="${v%\'}"; v="${v#\'}"
      [[ -n "${!k:-}" ]] || export "$k=$v"
    done < "$f"
  fi
  for k in "$@"; do [[ -n "${!k:-}" ]] || miss+=" $k"; done
  [[ -z $miss ]] || { echo "Azure ML site not configured: set$miss in the environment or in $f (scripts/azure/site.sh)" >&2; exit 2; }
}

# az_job_log_url JOB: a read-only link to the job's std_log.txt from the workspace artifact API (needs only
# metadata/artifacts/read; `az ml job stream` and `az ml job download` need the storage key or a finished job).
# A job that was preempted and started again keeps each later attempt's log under user_logs/retry_NNN/; the link is
# to the newest attempt's log (the one with the records it printed at exit), else to user_logs/std_log.txt.
az_job_log_url() {
  az_site AZ_SUBSCRIPTION AZ_RESOURCE_GROUP AZ_WORKSPACE AZ_REGION
  local api="https://$AZ_REGION.api.azureml.ms/artifact/v2.0/subscriptions/$AZ_SUBSCRIPTION/resourceGroups/$AZ_RESOURCE_GROUP/providers/Microsoft.MachineLearningServices/workspaces/$AZ_WORKSPACE/artifacts"
  local path
  path="$(az rest --method get --resource https://management.azure.com/ \
      --url "$api/origins/ExperimentRun/containers/dcid.$1" --query "value[].path" -o tsv 2>/dev/null \
    | az_newest_log)" || path=""
  az rest --method get --resource https://management.azure.com/ \
    --url "$api/contentinfo/ExperimentRun/dcid.$1?path=${path:-user_logs/std_log.txt}" --query contentUri -o tsv
}

# az_newest_log: of the artifact paths on stdin, the std_log.txt of the newest retry (retry_NNN, highest NNN);
# nothing when there is no retry, so the caller keeps user_logs/std_log.txt.
az_newest_log() {
  grep -E '^user_logs/retry_[0-9]+/std_log\.txt$' | sort -t_ -k3,3n | tail -n 1 || true
}
