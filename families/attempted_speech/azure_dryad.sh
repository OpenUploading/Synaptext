#!/usr/bin/env bash
# E3.0: the attempted-speech data from Dryad on one Azure ML node, kept on the job's state for the E3.1-E3.5 jobs.
# Started by scripts/azure/entry.sh from the repo root; submit from the Mac with
#   AZ_IDENTITY=user AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=43200 scripts/azure/submit.sh dryad-b2t families/attempted_speech/azure_dryad.sh
# with AZ_KEYVAULT (the workspace's Key Vault) in the site file or the environment.
#
# Node setup only (the Rust `synaptext` CLI and the download credentials); the downloads, the copies to the state and
# their checks are the stages of pipeline/pipelines/dryad_b2t.toml: B2T'25 (11.6 GB), then B2T'24's competitionData
# (3.7 GB), 3-gram LM (14.1 GB) and 5-gram LM (38.2 GB), every file checked against the size and sha256 Dryad's API
# lists (the same values as families/attempted_speech/dryad_files.tsv). The verified copies end up in this job's state,
# $AZ_STATE/datasets/{b2t25,b2t24}/, with their manifests in $AZ_STATE/datasets/_manifests/; a later job reads them
# with "# az-input dryad-b2t". No GPU is used, but the account has no CPU-only cluster, so it runs on a100x8-lp; the
# downloads take the node for a few hours at most.
#
# Credentials. Dryad serves files only to the holder of an API application (SPEC.md section 1): its client id and
# secret, from which `synaptext fetch` mints a fresh bearer token for every request (pipeline/datasets/b2t2*.toml).
# They must never be in the repository, the job definition, a log or an issue: scripts/azure/submit.sh writes every
# AZ_PASS variable into the job file in clear text (and az_job_yaml refuses such names), so they cannot come that way.
# They are two secrets in the workspace's Key Vault, dryad-client-id and dryad-client-secret, stored by the repository
# owner, who also lets the submitting account read them (Key Vault Secrets User on those two secrets). The job runs
# as that account (AZ_IDENTITY=user), and dryad_credentials below, the one place they enter the job, reads them at
# run time and exports DRYAD_ID and DRYAD_SECRET to this step and its stages only. It prints neither, and stops the
# job before any download when they cannot be read.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
: "${SYNAPTEXT_DATA:?env.sh sets it}" "${AZ_STATE:?entry.sh sets it}"   # the pipeline's rsync paths
cd "$REPO"

# dryad_credentials: DRYAD_ID and DRYAD_SECRET in this process's environment, read at run time from the workspace's
# Key Vault (AZ_KEYVAULT, which submit.sh passes with AZ_IDENTITY=user) as the secrets dryad-client-id and
# dryad-client-secret, with the submitting account's identity (scripts/azure/job_identity.py). The values are captured,
# never echoed, and exported only to this step and its stages. Without them the job stops before any download.
dryad_credentials() {
  set +x
  local py
  : "${AZ_KEYVAULT:?azure_dryad: submit with AZ_IDENTITY=user and AZ_KEYVAULT=<the workspace vault> (site file)}"
  py="$(az_identity_python)"
  DRYAD_ID="$("$py" -I "$REPO/scripts/azure/job_identity.py" secret "$AZ_KEYVAULT" dryad-client-id)" ||
    { echo "azure_dryad: no Dryad client id from vault $AZ_KEYVAULT; nothing downloaded" >&2; exit 2; }
  DRYAD_SECRET="$("$py" -I "$REPO/scripts/azure/job_identity.py" secret "$AZ_KEYVAULT" dryad-client-secret)" ||
    { echo "azure_dryad: no Dryad client secret from vault $AZ_KEYVAULT; nothing downloaded" >&2; exit 2; }
  export DRYAD_ID DRYAD_SECRET
  unset DRYAD_TOKEN   # a minted token per request, never a stale one
  az_log "Dryad credentials: client id and secret read from vault $AZ_KEYVAULT (values not shown)"
}

dryad_credentials
az_build_bench
"$BENCH" pipeline run pipeline/pipelines/dryad_b2t.toml
du -sh "$AZ_STATE"/datasets/b2t25 "$AZ_STATE"/datasets/b2t24
SYNAPTEXT_DATA="$AZ_STATE/datasets" "$BENCH" list | sed -n '/^Datasets/,$p'   # the kept copies' manifests
