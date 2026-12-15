#!/usr/bin/env bash
# T7.3 validation: run E1.2 with --save-predictions, audit its inner/trial_cv_C1 predictions with `synaptext audit`
# in file mode and in model mode, and compare the audit's score and null with the E1.2 records (compare.py).
#
#   bash examples/audit/e12/run.sh [OUT]          # OUT default: $SYNAPTEXT_RUNS/audit_e12
#
# Needs a bench workspace with its env file sourced (SYNAPTEXT_ROOT, SYNAPTEXT_DATA, SYNAPTEXT_RUNS), the core env
# ($SYNAPTEXT_ROOT/envs/core) and the synaptext binary ($BENCH, default $SYNAPTEXT_ROOT/bin/synaptext, else `synaptext` on PATH).
# E1.2 is a small linear fit, exempt from the GPU rule since 2026-12-08: CPU, about 10 minutes with E12_PROCS
# (default 10) workers.
# A finished run with saved predictions under $SYNAPTEXT_RUNS is reused (a restarted job skips it).
# Exit status: compare.py's (0: criteria (a) and (b) hold), or the first failing step's.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
: "${SYNAPTEXT_ROOT:?source the workspace env file first}" "${SYNAPTEXT_RUNS:?}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="${BENCH:-$SYNAPTEXT_ROOT/bin/synaptext}"
[[ -x "$BENCH" ]] || BENCH="$(command -v synaptext)"
OUT="${1:-$SYNAPTEXT_RUNS/audit_e12}"
SETTING=trial_cv_C1
log() { printf '[audit-e12 %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
cd "$REPO"
mkdir -p "$OUT"

finished_run() {  # newest E1.2 run with saved predictions and its record
  local d
  for d in $(ls -1dt "$SYNAPTEXT_RUNS"/inner_speech_eeg/riemann_lr_h11/*/ 2>/dev/null); do
    d="${d%/}"
    [[ -f "$d/predictions/inner_$SETTING.csv" && -f "results/inner_speech_eeg/riemann_lr_h11/$(basename "$d").json" ]] \
      && { echo "$d"; return 0; }
  done
  return 1
}

if RUN="$(finished_run)"; then
  log "reusing E1.2 run $RUN"
else
  log "fetch ds003626"
  "$BENCH" fetch ds003626
  log "E1.2 with --save-predictions"
  "$BENCH" run E1.2 --foreground --procs "${E12_PROCS:-10}" -- --save-predictions
  RUN="$(finished_run)" || { log "E1.2 finished without saved predictions or a record"; exit 1; }
fi
RECORD="results/inner_speech_eeg/riemann_lr_h11/$(basename "$RUN").json"
log "run $RUN, record $RECORD"

log "audit inputs"
PYTHONPATH="$REPO" "$PY" examples/audit/e12/prepare.py --run-dir "$RUN" --out "$OUT" --setting "$SETTING"
for mode in files model; do
  log "synaptext audit $mode"
  rc=0
  "$BENCH" audit "$OUT/$mode.toml" --json --out "$OUT/records" > "$OUT/$mode.json" || rc=$?
  log "synaptext audit $mode: exit $rc (0 pass, 5 flagged, 6 incomplete; E1.2 does not beat its null, so 5 is expected)"
  (( rc == 0 || rc == 5 || rc == 6 )) || { cat "$OUT/$mode.json"; exit "$rc"; }
done
log "compare with the records"
"$PY" examples/audit/e12/compare.py --files "$OUT/files.json" --model "$OUT/model.json" --record "$RECORD" \
  --setting "$SETTING" | tee "$OUT/compare.txt"
exit "${PIPESTATUS[0]}"
