#!/usr/bin/env bash
# E10.1 on one Azure ML node (families/intracranial/SPEC.md §2). Submit from a clean, pushed checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=21600 scripts/azure/submit.sh e101-<commit> families/intracranial/azure_e101.sh
#
# Node setup: the core env and the `synaptext` CLI, then `setup.sh data verwoert2022`, `env E10.1` and `prepare E10.1`
# (the authors' feature extraction). Before the run, verwoert_equivalence.py checks the GPU fit against the authors'
# CPU fit again, on this commit's verwoert_torch.py; the run does not start when it fails. Then the pipeline
# (pipeline/pipelines/e101.toml): `synaptext run E10.1` on a card, which writes the record.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
export SYNAPTEXT_BIN="$BENCH" SYNAPTEXT_YES=1
cd "$REPO"

az_core_env
az_build_bench
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
bash "$HERE/setup.sh" data verwoert2022
bash "$HERE/setup.sh" env E10.1
bash "$HERE/setup.sh" prepare E10.1

PY="$SYNAPTEXT_ROOT/envs/intracranial_verwoert/bin/python"
out="$SYNAPTEXT_RUNS/intracranial/_checks/verwoert_equivalence-$(cat "$REPO/COMMIT" 2>/dev/null || echo head)"
rm -rf -- "${out:?}"
echo "[intracranial-equivalence-begin]"
"$PY" -I "$HERE/verwoert_equivalence.py" --features "$SYNAPTEXT_DATA/verwoert2022/work/features" \
  --pristine "$SYNAPTEXT_ROOT/upstream/neuralinterfacinglab__SingleWordProductionDutch" \
  --patched "$SYNAPTEXT_ROOT/upstream/_patched/neuralinterfacinglab__SingleWordProductionDutch" \
  --out "$out" --python "$PY" --gpu 0
echo "[intracranial-equivalence-end]"

"$BENCH" check | tail -1
"$BENCH" pipeline check pipeline/pipelines/e101.toml
"$BENCH" pipeline run pipeline/pipelines/e101.toml
