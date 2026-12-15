#!/usr/bin/env bash
# E5.6 on an Azure ML node: Tang 2023 secondary experiments (imagined speech, perceived movies,
# multi-speaker), one subject per job (SPEC.md section 9). Started by scripts/azure/entry.sh from the repo root.
#   S2, S3: submit under the name of the E5.3 job that holds the subject, so entry.sh restores its $SYNAPTEXT_RUNS with
#           the fitted word-rate and perceived encoding models (as azure_e54_e55.sh does):
#             E53_SUBJECTS=S2 scripts/azure/submit.sh e53-s2 families/semantic_fmri/azure_e56.sh
#             E53_SUBJECTS=S3 scripts/azure/submit.sh e53    families/semantic_fmri/azure_e56.sh
#   S1:     E5.2's S1 models are not on Azure ML, so this job fits S1's word-rate and perceived encoding models on
#           the GPU first (patch 0006, as E5.3 did for S2 and S3), under a name of its own:
#             E53_SUBJECTS=S1 scripts/azure/submit.sh e56-s1 families/semantic_fmri/azure_e56.sh
# (E53_SUBJECTS is one of the variables submit.sh hands to the job.)
#
# The node starts empty, so the setup block is azure_e53.sh's (`setup.sh env`, the subject's data from Box and
# OpenNeuro with download.sh, which fetches all 17 test scans of a subject, `setup.sh prepare`). The stages then run in
# the Rust `synaptext` CLI: `synaptext pipeline run pipeline/pipelines/e56.toml`, which per subject runs
#   e56-<id>-wr, e56-<id>-em      S1 only: run_models.sh wr / em on the GPU
#   e56-<id>-em-imagined          run_models.sh em-imagined: train_EM.py --gpt imagined (imagined_speech only)
#   e56-<id>-<group>-decode       run_tang2023.py --stage decode on one card, for a group of scans
#   e56-<id>-<group>-evaluate     run_tang2023.py --stage evaluate --null 200 (BERTScore; the E5.6 references)
#   e56-<id>-record               secondary.py (CPU): one record for the subject
# Every stage is marked when it exits 0 and skipped after a preemption. E5.6 writes its decodes and scores under the
# scans' own names ($R/results|scores/<ID>/<experiment>/<task>.npz, $R/decode_<ID>_<task>, $R/evaluate_<ID>_<task>);
# the only E5.3 outputs it reads are the models, and it adds encoding_model_imagined.npz next to them.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
SUBJECTS=(${E53_SUBJECTS:?E53_SUBJECTS: the one subject of this job, e.g. S2})
declare -A UTS=([S1]=UTS01 [S2]=UTS02 [S3]=UTS03)
export THREADS="${THREADS:-8}"       # host-side threads of each process; the node has 96 cores
log() { printf '[e56 %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

[[ ${#SUBJECTS[@]} -eq 1 ]] || { echo "one subject per job, got ${SUBJECTS[*]}" >&2; exit 2; }
s="${SUBJECTS[0]}"
[[ -n "${UTS[$s]:-}" ]] || { echo "unknown subject $s" >&2; exit 2; }
if [[ "$s" != S1 ]]; then
  for m in encoding_model_perceived word_rate_model_speech word_rate_model_auditory; do
    [[ -f "$SYNAPTEXT_RUNS/semantic_fmri/models/$s/$m.npz" ]] || {
      echo "no $m for $s in the restored state: submit under the name of the E5.3 job that ran $s" >&2; exit 2; }
  done
fi

# --- setup: env, upstream, assets, data (as azure_e53.sh) -----------------------------------------------------------
bash "$HERE/setup.sh" env E5.6

mkdir -p "$SYNAPTEXT_RUNS/_downloads"
log "downloading Box zips and OpenNeuro data for $s:${UTS[$s]}"
SUBJECTS="$s:${UTS[$s]}" JOBS=8 bash "$HERE/download.sh" 2>&1 | tee "$SYNAPTEXT_RUNS/_downloads/tang2023-e56.log"
while read -r sum name; do
  grep -q "sha256 = \"$sum\"" "$REPO/pipeline/datasets/tang2023.toml" \
    || { echo "sha256 of $name ($sum) is not the one in pipeline/datasets/tang2023.toml" >&2; exit 1; }
  log "sha256 ok $name"
done < "$SYNAPTEXT_DATA/tang2023/zips/SHA256SUMS"
[[ -f "$SYNAPTEXT_DATA/tang2023/MANIFEST.tsv" ]] || { echo "download incomplete: no MANIFEST.tsv" >&2; exit 1; }

TANG_SUBJECTS="$s" bash "$HERE/setup.sh" prepare E5.6

# --- run: the stages are in pipeline/pipelines/e56.toml ---------------------------------------------------------------
az_build_bench
cd "$REPO"
rc=0
E53_SUBJECTS="$s" "$BENCH" pipeline run pipeline/pipelines/e56.toml || rc=$?
ls -la "$REPO"/results/semantic_fmri/tang2023_secondary/ 2>/dev/null || true
exit "$rc"
