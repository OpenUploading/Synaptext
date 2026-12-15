#!/usr/bin/env bash
# E9.1 (Universal Brain Model Base v0.1 on NeuralBench-EEG typing, DECOMEG EEG) on an Azure ML node, or
# with UBM_EXPERIMENT: E9.2 (the same with Large) or E9.3 (Base on NeuralBench-EEG speech, Brennan & Hale
# 2019 from NEMAR nm000180). Started by scripts/azure/entry.sh from the repo root; submit with
#   scripts/azure/submit.sh ubm-e91 families/foundation/azure_ubm.sh
#   AZ_PASS=UBM_EXPERIMENT UBM_EXPERIMENT=E9.2 scripts/azure/submit.sh ubm-e92 families/foundation/azure_ubm.sh
#   AZ_PASS=UBM_EXPERIMENT UBM_EXPERIMENT=E9.3 scripts/azure/submit.sh ubm-e93 families/foundation/azure_ubm.sh
# E9.2 stops at `setup.sh env E9.2` (exit 3) until facebook/universal-brain-large is released.
#
# Node setup (rebuilt on every node: none of it is run state) stays here: core env, the `synaptext` CLI, the system
# packages PyICU builds against (libicu-dev, pkg-config, g++), `synaptext fetch decomeg_eeg` (the EEG part of HF
# bcbl190626/SpanishBCBL at the pinned commit, 413 files, 12.79 GB), `setup.sh env E9.1` (envs/foundation_ubm, the
# upstream clones, the checkpoint at its pinned revision) and `setup.sh prepare E9.1` (NeuralFetch's layout for
# Levy2026NoninvasiveEeg); E9.2 in place of E9.1 with UBM_EXPERIMENT=E9.2. E9.3 fetches `brennan2019` (NEMAR
# nm000180, 2.89 GB) and `brennan2019_elec` instead, its env step adds w2v-BERT 2.0, and its prepare lays NEMAR out for
# NeuralFetch's loader. The stages run as `synaptext pipeline run pipeline/pipelines/ubm_e91.toml` (ubm_e92.toml,
# ubm_e93.toml): a prepare (E9.3: on a card, for the w2v-BERT extraction), one unit per card (8 units on the node's 8
# cards), the CPU aggregate that writes the record.
#
# UBM_SMOKE=1: the smoke pipeline instead (NeuralBench's debug mode, one unit, no record): ubm_e93_smoke.toml for
#   E9.3, ubm_smoke.toml otherwise.
# UBM_LOCK=1: before the env, resolve lock/foundation_ubm.in afresh (`setup.sh lock E9.1`) and print the lock between
#   `=== lock/foundation_ubm.txt ===` lines, for a maintainer to commit; the env is then built from that lock.
# Pass them with AZ_PASS, e.g.
#   AZ_CLUSTER=a100x8 AZ_PASS="UBM_SMOKE UBM_LOCK" UBM_SMOKE=1 UBM_LOCK=1 AZ_TIMEOUT=3600 \
#     scripts/azure/submit.sh ubm-smoke-<sha> families/foundation/azure_ubm.sh
# az-progress foundation/ubm_*/*/units/*/*/*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"
EXP="${UBM_EXPERIMENT:-E9.1}"
case "$EXP" in E9.1|E9.2|E9.3) ;; *) echo "azure_ubm: UBM_EXPERIMENT must be E9.1, E9.2 or E9.3, not $EXP" >&2; exit 2 ;; esac
DATASETS=(decomeg_eeg); [[ "$EXP" == E9.3 ]] && DATASETS=(brennan2019 brennan2019_elec)   # pipeline/experiments.toml

az_core_env
az_build_bench
if ! { command -v g++ && command -v pkg-config && pkg-config --exists icu-uc icu-i18n; } >/dev/null 2>&1; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libicu-dev pkg-config g++
fi

if [[ "${UBM_LOCK:-}" == 1 ]]; then
  bash "$HERE/setup.sh" lock "$EXP"
  echo "=== lock/foundation_ubm.txt ==="
  cat "$HERE/lock/foundation_ubm.txt"
  echo "=== lock/foundation_ubm.txt ==="
fi
bash "$HERE/setup.sh" env "$EXP"
bash "$HERE/setup.sh" env "$EXP" --check

mkdir -p "$SYNAPTEXT_RUNS/_downloads"
for ds in "${DATASETS[@]}"; do
  dl_log="$SYNAPTEXT_RUNS/_downloads/$ds.log"
  "$BENCH" fetch "$ds" > "$dl_log" 2>&1 || { tail -30 "$dl_log"; exit 1; }   # exits non-zero unless all ok
  tail -4 "$dl_log"
done
bash "$HERE/setup.sh" prepare "$EXP"
bash "$HERE/setup.sh" prepare "$EXP" --check

PIPELINE="ubm_e${EXP//[^0-9]/}"
if [[ "${UBM_SMOKE:-}" == 1 ]]; then PIPELINE=ubm_smoke; [[ "$EXP" == E9.3 ]] && PIPELINE=ubm_e93_smoke; fi
"$BENCH" pipeline run "pipeline/pipelines/$PIPELINE.toml"
ls -la "$REPO/results/foundation/" 2>/dev/null || true
