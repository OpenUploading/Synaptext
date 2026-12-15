#!/usr/bin/env bash
# E4.4 (brainmagick segment retrieval on Gwilliams MEG-MASC, 3 seeds) on an Azure ML node.
# Started by scripts/azure/entry.sh from the repo root; submit with
#   AZ_SYNC_S=900 scripts/azure/submit.sh brainmagick families/listening_meg/azure_brainmagick.sh
#
# The node starts empty, so this script first sets it up:
#   envs     core, the Rust `synaptext` CLI, listening_meg_bm (`setup.sh env E4.4`, families/SETUP.md: brainmagick@1aa77d2
#            + patch, Python 3.8.20, torch 1.12.1+cu113, wav2vec2-large-xlsr-53) from the official sources, as no
#            site profile applies on Azure (SYNAPTEXT_SITE=azure)
#   data     MEG-MASC from OSF (ag3kj, h2tzn, u5327; 1,265 files, 107.24 GB, public, no login) with
#            `synaptext fetch gwilliams2022`, which checks every file against the OSF API's sha256 and writes the manifest
#            the `synaptext run` data gate reads; then brainmagick's per-project markers (download/<node> = "success",
#            as fetch_megmasc.py writes them), so brainmagick never downloads anything itself.
#            MEGMASC_FETCH=ranged uses fetch_megmasc.py instead (16 MiB HTTP ranges over 32 streams, md5 + sha256),
#            for when OSF serves single streams too slowly, and then `synaptext fetch --verify-only` for the manifest.
# and then runs `synaptext pipeline run pipeline/pipelines/brainmagick.toml`:
#   prepare  run_brainmagick --stage prepare on CPU (download_only=true: preprocessing and wav2vec features into
#            $SYNAPTEXT_RUNS/listening_meg/bm_cache; trains nothing), once, before any GPU time;
# then trains the three seeds of the paper grid (2036, 2037, 2038) at once, one card and one `synaptext run` each,
# all under one run id:
#   synaptext run E4.4 --gpu <k> --foreground -- --device cuda --resume <run_id> --seeds <s> --no-record
# (train, run_eval_probs and the permutation null of that seed, into <raw>/seed<s>/), and last the run module's CPU
# aggregate pass, which reads the three seeds' saved results and writes the one record:
#   python -m families.listening_meg.run_brainmagick --stage aggregate --device cpu --resume <run_id>
# The paper trained each seed on 2 GPUs; here each seed emulates 2 on its one card (optim.emulate_gpus=2).
#
# Preemption: finished stages are marked ($SYNAPTEXT_RUNS/_azure/<stage>.done) and skipped on a restart, and once the
# aggregate `e44` is marked nothing runs again; within a seed, run_brainmagick skips the training once
# seed<s>/train.json exists and the eval once seed<s>/result.json exists. A training cut off mid-way
# starts again in the same dora XP folder (restored with the run state). The cache is under $SYNAPTEXT_RUNS, so it is
# copied to the state mount and restored with it; the raw MEG-MASC files are downloaded again on a new node.
# The job's time limit is AZ_TIMEOUT (default 2 days); seeds are estimated at 0.5-2 days each (not measured), so a
# job that hits the limit is submitted again under the same name and continues.
# Cards: the pipeline takes them from SYNAPTEXT_GPU_APPROVED (entry.sh: all eight unless set before). azure_listening_pair.sh
# gives E4.4 cards 3-5 while E4.3 holds 0-2 on the same node.
# az-progress listening_meg/brainmagick_gwilliams/*/seed*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
# shellcheck source=azure_megmasc.sh
source "$HERE/azure_megmasc.sh"
cd "$REPO"

# --- envs (rebuilt on every node) ---------------------------------------------------------------------------------
az_core_env
az_build_bench
bash "$HERE/setup.sh" env E4.4

# --- data: MEG-MASC from OSF, verified, plus brainmagick's markers (azure_megmasc.sh) -----------------------------
megmasc_data

# --- prepare (CPU, once), one seed per card (2036, 2037, 2038 = bm/grids/nmi/main_table.py), aggregate ----------
"$BENCH" pipeline run pipeline/pipelines/brainmagick.toml
du -sh "$SYNAPTEXT_RUNS/listening_meg/bm_cache" "$SYNAPTEXT_RUNS/listening_meg/bm_features_models" 2>/dev/null || true
ls -la "$REPO/results/listening_meg/brainmagick_gwilliams/"
