#!/usr/bin/env bash
# Run one GPU job of the patched semantic-decoding working copy on one card. A thin wrapper: the GPU rule (decided
# 2026-12-04: a busy card may be shared when it is not full), the reservation notes and the memory cap
# all come from synaptext/gpu.py through gpu_launch.py, so there is one rule in one place. It never waits for a card: a
# refused card exits 4. Inside a `synaptext run` job (SYNAPTEXT_JOB_ID set; run_tang2023.py) bench has gated the card,
# written the notes and set CUDA_VISIBLE_DEVICES: <card> must then be the card it granted (SYNAPTEXT_GPU_GRANTED) and
# <peak_mib> its SYNAPTEXT_GPU_MEM_MIB, SYNAPTEXT_JOB_ID stays set so bench can track and stop the process tree, and
# gpu_launch.py only caps the allocator.
#
# Usage (detach with setsid nohup):
#   bash run_gpu.sh <card> <peak_mib> <run_dir> <label> <script> [args...]
#   <peak_mib>  expected peak GPU memory of the job; becomes SYNAPTEXT_GPU_MEM_MIB (gate need and cap)
#   <label>     what runs, for the reservation notes (e.g. "E5.2 run_decoder S1 wheretheressmoke")
#   <script>    a file under decoding/ of the working copy (run_decoder.py, evaluate_predictions.py) or a path
# Approved cards: SYNAPTEXT_GPU_APPROVED if set, else the `approved` list of pipeline/bench.toml.
# Writes into <run_dir>: pid, log, run_info, gpu.tsv (UTC, card memory used MiB, utilization %, every 60 s).
# THREADS (default 2) sets the CPU threads. Outputs follow the working copy's config (SEMDEC_*_DIR).
set -uo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/workspace.sh" || exit   # SYNAPTEXT_ROOT/DATA/RUNS and caches, on any machine
CARD="$1"; PEAK_MIB="$2"; RUN_DIR="$3"; LABEL="$4"; SCRIPT="$5"; shift 5
REPO="$(cd "$HERE/../.." && pwd)"
WORK="${SEMDEC_WORK:-$SYNAPTEXT_ROOT/work/semantic-decoding}"
PY="$SYNAPTEXT_ROOT/envs/tang2023/bin/python"
THREADS="${THREADS:-2}"
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" NUMEXPR_NUM_THREADS="$THREADS"
export NLTK_DATA="$SYNAPTEXT_ROOT/cache/nltk" PYTHONUNBUFFERED=1 SEMDEC_WORK="$WORK" SEMDEC_DEVICE=cuda

[[ "$CARD" =~ ^[0-7]$ ]] || { echo "card must be 0-7" >&2; exit 2; }
[[ "$PEAK_MIB" =~ ^[0-9]+$ ]] || { echo "peak_mib must be an integer" >&2; exit 2; }
if [[ -n "${SYNAPTEXT_JOB_ID:-}" ]]; then   # synaptext run job: bench owns the gate and the notes
  [[ ",${SYNAPTEXT_GPU_GRANTED:-}," == *",$CARD,"* ]] || { echo "bench job $SYNAPTEXT_JOB_ID was granted GPU(s) '${SYNAPTEXT_GPU_GRANTED:-}', not $CARD" >&2; exit 4; }
  [[ "${SYNAPTEXT_GPU_MEM_MIB:-}" == "$PEAK_MIB" ]] || { echo "peak $PEAK_MIB MiB differs from the job's SYNAPTEXT_GPU_MEM_MIB '${SYNAPTEXT_GPU_MEM_MIB:-}'" >&2; exit 2; }
  GATE="granted by bench job $SYNAPTEXT_JOB_ID (gate and notes by bench)"
else                                    # by hand: gpu_launch.py gates and notes the card itself
  export SYNAPTEXT_GPU_MEM_MIB="$PEAK_MIB"
  export SYNAPTEXT_GPU_APPROVED="${SYNAPTEXT_GPU_APPROVED:-$(sed -n 's/^approved *= *\[\([0-9, ]*\)\].*/\1/p' "$REPO/pipeline/bench.toml")}"
  GATE="approved $SYNAPTEXT_GPU_APPROVED"
fi
[[ -f "$SCRIPT" ]] || SCRIPT="$WORK/decoding/$SCRIPT"
[[ -f "$SCRIPT" ]] || { echo "no such script: $SCRIPT" >&2; exit 2; }
SCRIPT="$(realpath "$SCRIPT")"
mkdir -p "$RUN_DIR"
RUN_DIR="$(realpath "$RUN_DIR")"
if [[ -f "$RUN_DIR/pid" ]] && kill -0 "$(cat "$RUN_DIR/pid")" 2>/dev/null; then
  echo "a job is already running in $RUN_DIR (pid $(cat "$RUN_DIR/pid"))" >&2; exit 3
fi
now() { date -u +%FT%TZ; }

cd "$WORK"
{
  echo "start     $(now)"
  echo "cmd       $PY $HERE/gpu_launch.py --card $CARD --label '$LABEL' --run-dir $RUN_DIR $SCRIPT $*"
  echo "work      $WORK @ $(git rev-parse HEAD), patched: $(git diff --shortstat HEAD | xargs)"
  echo "bench     $(cat "$REPO/COMMIT" 2>/dev/null || echo unknown)"
  echo "gpu       card $CARD, expected peak $PEAK_MIB MiB (SYNAPTEXT_GPU_MEM_MIB), $GATE"
  echo "niceness  10, threads $THREADS"
} > "$RUN_DIR/run_info"

nice -n $(( 10 - $(nice) > 0 ? 10 - $(nice) : 0 )) \
  "$PY" "$HERE/gpu_launch.py" --card "$CARD" --label "$LABEL" --run-dir "$RUN_DIR" "$SCRIPT" "$@" > "$RUN_DIR/log" 2>&1 &
pid=$!
echo "$pid" > "$RUN_DIR/pid"
(
  while kill -0 "$pid" 2>/dev/null; do
    printf '%s\t%s\n' "$(now)" "$(nvidia-smi -i "$CARD" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)" >> "$RUN_DIR/gpu.tsv"
    sleep 60
  done
) &
wait "$pid"; rc=$?
echo "exit      $rc $(now)" >> "$RUN_DIR/run_info"
if [[ -f "$RUN_DIR/gpu_taken" ]]; then   # the process died without its own release note (e.g. SIGKILL)
  "$PY" -c "import sys; sys.path.append('$REPO'); from synaptext import gpu; gpu.note('released GPU $CARD ($LABEL ended without its own note, exit $rc)')"
  rm -f "$RUN_DIR/gpu_taken"
fi
grep -q '^\[gpu_launch\] refused' "$RUN_DIR/log" && cat "$RUN_DIR/log" >&2
exit "$rc"
