#!/usr/bin/env bash
# Audit the Universal Brain Model's saved test predictions on NeuralBench-EEG typing (E9.1) with
# `synaptext audit` in file mode: the predictions of every seed, the split with its sentence groups, and the noise, zero
# and shuffled-label controls, as run_ubm.py's aggregate pass wrote them under <raw>/audit/<adaptation>/.
#
#   bash examples/audit/ubm_typing/run.sh [RECORD] [OUT]
#
# RECORD: an E9.1 record (default: the newest results/foundation/ubm_base_eeg_typing/*.json); its audit_specs name
# one spec.toml per adaptation, in the run's raw directory (which must be on this machine: the audit reads the
# prediction files, which never go into git). OUT: where the audit records go (default $SYNAPTEXT_RUNS/audit_ubm_typing).
# The held-out unit is the sentence (NeuralBench's SimilaritySplit); labels are re-paired within participant; the
# score is pooled over each seed's test windows, as NeuralBench scores it.
# Exit status: 0 when every adaptation's audit ran (whatever it found: 0 pass, 5 flagged, 6 incomplete), else the
# first error.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
: "${SYNAPTEXT_ROOT:?source the workspace env file first}" "${SYNAPTEXT_RUNS:?}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="${BENCH:-$SYNAPTEXT_ROOT/bin/synaptext}"
[[ -x "$BENCH" ]] || BENCH="$(command -v synaptext)"
RECORD="${1:-$(ls -1t "$REPO"/results/foundation/ubm_base_eeg_typing/*.json 2>/dev/null | head -1)}"
OUT="${2:-$SYNAPTEXT_RUNS/audit_ubm_typing}"
[[ -f "$RECORD" ]] || { echo "no E9.1 record (run E9.1 first: synaptext run E9.1 --gpu <card>)" >&2; exit 1; }
mkdir -p "$OUT"
"$PY" -I -c 'import json, sys; [print(p) for p in json.load(open(sys.argv[1]))["audit_specs"].values()]' "$RECORD" |
while read -r spec; do
  [[ -f "$spec" ]] || { echo "missing $spec: the run's raw directory is not on this machine" >&2; exit 1; }
  name="$(basename "$(dirname "$spec")")"
  rc=0
  "$BENCH" audit "$spec" --json --out "$OUT" > "$OUT/$name.json" || rc=$?
  echo "[audit-ubm] $name: exit $rc (0 pass, 5 flagged, 6 incomplete); $OUT/$name.json"
  (( rc == 0 || rc == 5 || rc == 6 )) || { cat "$OUT/$name.json"; exit "$rc"; }
done
