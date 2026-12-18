#!/usr/bin/env bash
# E4.13-E4.15 (open-vocabulary decoding on the MEG-MASC story split: NeuSpeech, MAD, Beam + fill; 3 seeds each) on an
# Azure ML node. The GPU budget was approved on 2026-12-16 for NeuSpeech and MAD in one job (OpenUploading/Synaptext#27,
# up to 77 node-hours; the estimate is in families/listening_meg/SPEC.md, "Open-vocabulary decoding on the MAD story
# split", section 9). Beam + fill is not in that run: it needs the hf-token secret, which was deferred.
# Started by scripts/azure/entry.sh from the repo root; submit, once approved, with
#   AZ_SYNC_S=900 AZ_TIMEOUT=<see SPEC> AZ_CLUSTER=a100x8-lp AZ_IDENTITY=user \
#     scripts/azure/submit.sh megmasc-openvocab families/listening_meg/azure_megmasc_openvocab.sh
# and check the job file first with AZ_DRY_RUN=1 (prints it, submits nothing).
#
# Node setup (rebuilt on every node): core env, the `synaptext` CLI, `setup_openvocab.sh env` for each selected method
# (envs, pinned clones and patches, model weights), MEG-MASC (azure_megmasc.sh megmasc_data: 1,265 files, 107.24 GB
# from OSF, every file checked), `setup_openvocab.sh prepare` (the story-split manifest and its overlap check,
# printed). Then `synaptext pipeline run pipeline/pipelines/megmasc_openvocab.toml`; its stages are marked when done and
# skipped when the job restarts after a preemption (NeuSpeech and MAD seeds continue from upstream's Trainer checkpoint;
# a Beam + fill seed trains again).
#
# OPENVOCAB_METHODS: the methods to run, words of neuspeech mad beamfill (default: neuspeech mad). Pass it with
# AZ_PASS="AZ_SYNC_S OPENVOCAB_METHODS".
# Beam + fill (E4.15) needs meta-llama/Llama-3.2-1B, which is gated: its Hugging Face token is read at run time from the
# workspace Key Vault (AZ_IDENTITY=user, AZ_KEYVAULT from the site file) as the secret hf-token, never put in the job
# file. Without it, a run that selects beamfill stops before any download.
#
# Argument `lock` (a short CPU job, before the first run): resolves lock/listening_meg_whisper.in and
# lock/listening_meg_ub2t.in on the node (setup_openvocab.sh lock) and prints both lock files into the job log, to be
# committed; no data, no model, no GPU stage. The env steps refuse to run without the committed lock files.
# az-progress listening_meg/megmasc_openvocab/*/logs/*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
source "$HERE/azure_megmasc.sh"
cd "$REPO"

if [[ "${1:-}" == lock ]]; then
  az_core_env
  for e in E4.13 E4.15; do bash "$HERE/setup_openvocab.sh" lock "$e"; done
  for f in "$HERE"/lock/listening_meg_whisper.txt "$HERE"/lock/listening_meg_ub2t.txt; do
    echo "=== $f (commit this file)"; cat "$f"; echo "=== end $f"
  done
  exit 0
fi
[[ -z "${1:-}" ]] || { echo "unknown argument $1: none, or lock" >&2; exit 2; }

METHODS="${OPENVOCAB_METHODS:-neuspeech mad}"   # beamfill only when named: it needs the hf-token secret
for m in $METHODS; do
  case "$m" in neuspeech|mad|beamfill) ;; *) echo "OPENVOCAB_METHODS: unknown method $m (neuspeech mad beamfill)" >&2; exit 2 ;; esac
done
selected() { [[ " $METHODS " == *" $1 "* ]]; }

# hf_token: HF_TOKEN in this process's environment for the gated Llama 3.2 download, read from the workspace Key
# Vault with the submitting account's identity (scripts/azure/job_identity.py), as azure_dryad.sh reads its secrets.
hf_token() {
  set +x
  local py
  [[ -z "${HF_TOKEN:-}" ]] || return 0
  : "${AZ_KEYVAULT:?azure_megmasc_openvocab: beamfill needs AZ_IDENTITY=user and AZ_KEYVAULT (site file) for the hf-token secret}"
  py="$(az_identity_python)"
  HF_TOKEN="$("$py" -I "$REPO/scripts/azure/job_identity.py" secret "$AZ_KEYVAULT" hf-token)" ||
    { echo "azure_megmasc_openvocab: no hf-token secret in vault $AZ_KEYVAULT; nothing run" >&2; exit 2; }
  export HF_TOKEN
  az_log "Hugging Face token read from vault $AZ_KEYVAULT (value not shown)"
}
if selected beamfill; then hf_token; fi

az_core_env
az_build_bench
# the envs before the 107 GB download: an env that does not build or import stops the job in minutes
if selected neuspeech || selected mad; then bash "$HERE/setup_openvocab.sh" env E4.13; fi   # one env for both
if selected beamfill; then bash "$HERE/setup_openvocab.sh" env E4.15; fi
megmasc_data
bash "$HERE/setup_openvocab.sh" prepare E4.13   # the split manifest, shared by the three methods
"$C" -I -c 'import json, sys; m = json.load(open(sys.argv[1])); print(json.dumps({"split": m["split"], "overlap": m["overlap"]["train_and_val_vs_test"], "sha256": m["sha256"]}))' \
  "$SYNAPTEXT_RUNS/listening_meg/megmasc_openvocab/split.json"

OPENVOCAB_METHODS="$METHODS" "$BENCH" pipeline run pipeline/pipelines/megmasc_openvocab.toml
ls -la "$REPO"/results/listening_meg/{neuspeech,mad,beamfill}_megmasc_story/ 2>/dev/null || true
