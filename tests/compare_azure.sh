#!/usr/bin/env bash
# Azure ML step for synaptext compare: the scorer parity tests in a venv with the Wang env's scorer versions, then
# the usual tests.
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=3600 scripts/azure/submit.sh compare tests/compare_azure.sh
# 1. $SYNAPTEXT_ROOT/envs/compare_parity: Python 3.8 (as envs/reading_eeg_wang), torch on CPU, torchmetrics 1.2.1 and
#    jiwer 3.0.4 (families/reading_eeg/lock/reading_eeg_wang.txt), then tests/test_compare_parity.py with
#    SYNAPTEXT_COMPARE_PARITY=1, so a missing package fails instead of skipping. Envs live on the node only.
# 2. scripts/azure/pytest.sh: pytest (tests/test_compare.py included), `synaptext check`, `cargo test`.
# Exit status: the parity tests' if they failed, else the usual tests'.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
P="$SYNAPTEXT_ROOT/envs/compare_parity"
PY="$P/bin/python"
az_log "parity env: Python 3.8, torch (CPU), torchmetrics 1.2.1, jiwer 3.0.4"
rc_par=0
uv venv -q --python 3.8 "$P" &&
  { uv pip install -q --python "$PY" --index-url https://download.pytorch.org/whl/cpu "torch==2.4.1" ||
    uv pip install -q --python "$PY" "torch==2.4.1"; } &&
  uv pip install -q --python "$PY" "torchmetrics==1.2.1" "jiwer==3.0.4" "numpy==1.22.4" pytest || rc_par=$?
if (( rc_par == 0 )); then
  SYNAPTEXT_COMPARE_PARITY=1 "$PY" -m pytest -q -rs -s -p no:cacheprovider tests/test_compare_parity.py; rc_par=$?
else
  az_log "parity env could not be built (exit $rc_par)"
fi
az_log "parity tests exit $rc_par"
bash scripts/azure/pytest.sh; rc_tests=$?
exit $(( rc_par != 0 ? rc_par : rc_tests ))
