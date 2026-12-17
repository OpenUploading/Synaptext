#!/usr/bin/env bash
# A check of E10.2 (Angrick et al. 2024) end to end on one Azure ML node, before its run module (families/intracranial/SPEC.md).
# Submit from a clean, pushed checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=21600 scripts/azure/submit.sh e102-check-<commit> families/intracranial/azure_e102_check.sh
#
#   1. The lock: the committed lock/intracranial_angrick.txt, or, without one, `setup.sh lock E10.2`, printed between
#      [intracranial-lock-begin] and [intracranial-lock-end], to be committed.
#   2. `data angrick2024`, then `env E10.2` with INTRACRANIAL_LPCNET_PRINT=1: until LPCNet's vocoder weights are pinned
#      in setup.sh, their sha256 and size are printed ([lpcnet-model]), to be pinned. Then `prepare E10.2` (the authors'
#      prepare_corpus.py).
#   3. angrick_replay.py check on card 0: both models trained with seed 0 (replicate.sh stages 3 and 4), the day's
#      normalization (stage 5), one online session (2023_04_18, the day of the paper's Fig. 2) replayed through the
#      authors' decoder, and the bench's score of it. One JSON line, [angrick-check]; nothing is written to results/.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
export SYNAPTEXT_BIN="$BENCH" SYNAPTEXT_YES=1 INTRACRANIAL_LPCNET_PRINT=1
cd "$REPO"

az_core_env
az_build_bench
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
for t in cc gcc make autoreconf libtoolize curl tar; do az_log "intracranial: tool $t: $(command -v "$t" || echo missing)"; done

if [[ ! -f "$HERE/lock/intracranial_angrick.txt" ]]; then
  bash "$HERE/setup.sh" lock E10.2
  echo "[intracranial-lock-begin]"; cat "$HERE/lock/intracranial_angrick.txt"; echo "[intracranial-lock-end]"
fi
bash "$HERE/setup.sh" data angrick2024
bash "$HERE/setup.sh" env E10.2
PY="$SYNAPTEXT_ROOT/envs/intracranial_angrick/bin/python"
"$PY" -I "$HERE/angrick_replay.py" inspect || true
bash "$HERE/setup.sh" prepare E10.2

out="$SYNAPTEXT_RUNS/intracranial/_checks/angrick-$(cat "$REPO/COMMIT" 2>/dev/null || echo head)"
rm -rf -- "${out:?}"
rc=0
CUDA_VISIBLE_DEVICES=0 "$PY" -I "$HERE/angrick_replay.py" check --out "$out" --seed 0 --day 2023_04_18 || rc=1
for f in "$out"/*.log "$out"/seed0/*.log "$out"/norm/*/log.normalization.txt "$out"/decode/*/log.run.txt; do
  [[ -f "$f" ]] && { echo "[tail $f]"; tail -n 15 "$f"; }
done
az_log "intracranial: E10.2 check exit $rc"
exit "$rc"
