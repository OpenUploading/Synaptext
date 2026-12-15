#!/usr/bin/env bash
# E1.1 (H1 split unit: Riemannian tangent space + logistic regression on Nieto et al. 2022 inner-speech EEG) on one
# Azure ML node, from a clean commit. Started by scripts/azure/entry.sh from the repo root; submit from
# main with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=10800 scripts/azure/submit.sh <name> families/inner_speech_eeg/azure_e11.sh
# under a job name not used before: a used name restores that job's state, and its stage marker would skip the run.
#
# The node starts empty, so this script first builds what E1.1 needs:
#   envs  core (scikit-learn, pyriemann, mne, joblib) and the Rust `synaptext` CLI
#   data  `synaptext fetch ds003626`: the 150 derivative files from OpenNeuro's public S3 bucket, checked as `synaptext fetch`
#         checks a listing, and the manifest the data gate of `synaptext run` reads
# and then runs pipeline/pipelines/e11.toml: `synaptext run E1.1 --foreground` with the arguments in
# pipeline/experiments.toml (1000 permutations, 10 processes), which writes the record. E1.1 fits logistic regressions
# on CPU, as small linear fits may (decided 2026-12-08). A preempted job runs E1.1 again from the start (about 30 min).
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"

az_core_env
az_build_bench

mkdir -p "$SYNAPTEXT_RUNS/_downloads"
dl_log="$SYNAPTEXT_RUNS/_downloads/ds003626.log"
"$BENCH" fetch ds003626 > "$dl_log" 2>&1 || { tail -30 "$dl_log"; exit 1; }   # exits non-zero unless all ok
tail -4 "$dl_log"

"$BENCH" pipeline run pipeline/pipelines/e11.toml
