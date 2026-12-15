#!/usr/bin/env bash
# E5.3 on an Azure ML node: Tang 2023 S2 and S3, one A100 each, side by side. Started by
# scripts/azure/entry.sh from the repo root; submit with
#   scripts/azure/submit.sh e53 families/semantic_fmri/azure_e53.sh
#
# The node starts empty, so this script first sets it up as on any machine (families/SETUP.md): `setup.sh env`, this
# job's subjects' data from Box and OpenNeuro with download.sh, `setup.sh prepare`. Then it runs the same stages as on
# the shared GPU server through the same scripts, as `synaptext pipeline run pipeline/pipelines/e53.toml`: run_models.sh wr /
# em, then run_tang2023.py --stage decode / evaluate / record, one card per subject. Every stage that fits, decodes or
# evaluates runs on a GPU (run_gpu.sh, patch 0006); nothing fits on CPU.
#
# Each finished stage is marked ($SYNAPTEXT_RUNS/_azure/<stage>.done) and skipped when the job restarts after a preemption.
# A stage has no checkpoint of its own, so a preempted stage starts again from zero (the longest are about 2 h).
# E53_SUBJECTS selects the subjects (default "S2 S3"); E53_PEAK_MIB raises the cap of the model fits (below).
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
SUBJECTS=(${E53_SUBJECTS:-S2 S3})
declare -A UTS=([S1]=UTS01 [S2]=UTS02 [S3]=UTS03)
export THREADS="${THREADS:-8}"       # host-side threads of each subject's process; the node has 96 cores
log() { printf '[e53 %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

# --- setup: env, upstream, assets, data -----------------------------------------------------------------------------
# The pristine clone, envs/tang2023 (the image's /usr/bin/python3.10 has no ensurepip, so setup.sh makes the venv on it
# with `uv venv --seed`), the NLTK and HF assets. No site profile on Azure (SYNAPTEXT_SITE=azure): pypi.org, huggingface.co.
bash "$HERE/setup.sh" env E5.3

pairs=""; for s in "${SUBJECTS[@]}"; do pairs+="$s:${UTS[$s]} "; done
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
log "downloading Box zips and OpenNeuro data for $pairs"
SUBJECTS="$pairs" JOBS=8 bash "$HERE/download.sh" 2>&1 | tee "$SYNAPTEXT_RUNS/_downloads/tang2023.log"
# download.sh records the sha256 it computed; the published values are in pipeline/datasets/tang2023.toml.
while read -r sum name; do
  grep -q "sha256 = \"$sum\"" "$REPO/pipeline/datasets/tang2023.toml" \
    || { echo "sha256 of $name ($sum) is not the one in pipeline/datasets/tang2023.toml" >&2; exit 1; }
  log "sha256 ok $name"
done < "$SYNAPTEXT_DATA/tang2023/zips/SHA256SUMS"
[[ -f "$SYNAPTEXT_DATA/tang2023/MANIFEST.tsv" ]] || { echo "download incomplete: no MANIFEST.tsv" >&2; exit 1; }

# The patched working copy, this job's subjects' data links and checks, the metric tests. TANG_SUBJECTS: the subjects
# download.sh fetched above (the manifest of `setup.sh data` would cover S1-S3).
TANG_SUBJECTS="${SUBJECTS[*]}" bash "$HERE/setup.sh" prepare E5.3

# --- run: one subject per card ------------------------------------------------------------------------------------
# The cap of the model fits. E5.3's gpu_mem_mib (16384, an estimate) is too low for S2: its word-rate fit asked for
# 8.1 GiB more with 8.9 GiB held and stopped at the cap (blue_rail_qvxxkbkd3w). E53_PEAK_MIB raises it for a job (the
# pipeline passes it to run_models.sh as PEAK_MIB; unset, run_models.sh reads gpu_mem_mib itself); the peak each fit
# prints then says what gpu_mem_mib should be. The pipeline runs in the Rust `synaptext` CLI, built here.
az_build_bench
cd "$REPO"
"$BENCH" pipeline run pipeline/pipelines/e53.toml
ls -la "$REPO"/results/semantic_fmri/tang2023_decoder_s[23]/ 2>/dev/null || true
