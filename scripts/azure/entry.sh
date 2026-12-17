#!/usr/bin/env bash
# Entry point of every bench job on Azure ML. Runs on the node, as the job's command:
#   bash scripts/azure/entry.sh <state mount> <step script> [args...]
#
# What it does, in order:
#   1. lays out a bench workspace on the node's local disk ($AZ_BENCH_ROOT, default /tmp/bench) in the shape the
#      family scripts expect: $SYNAPTEXT_ROOT/env.sh (exported to the step), /data, the reservations file;
#   2. copies the code snapshot to $SYNAPTEXT_ROOT/repo (it carries COMMIT, written by scripts/azure/submit.sh);
#   3. restores $SYNAPTEXT_RUNS and results/ from the state mount (a blob folder), if an earlier attempt of this job left
#      any. Low-priority nodes are preempted and the job then starts again from the top on a fresh node;
#      Nothing is written to the system disk: the workspace goes to the largest local volume (through a link when
#      that is not where $AZ_BENCH_ROOT points), caches and tool homes under $HOME are links into it, and the free
#      space of both is printed every 10 minutes;
#   4. runs the step script, copying $SYNAPTEXT_RUNS and results/ back to the state mount every $AZ_SYNC_S seconds, on
#      SIGTERM and at exit.
#
# The node is ours alone, so the rules for a shared machine (reservation notes, share thresholds, 32-core budget) have nothing
# to protect here: the reservations file is an empty file of our own and all 8 cards are approved. The evaluation
# rules and the no-CPU-training rule (docs/protocol.md §2, §3) apply unchanged.
#
# Nothing trains on the state mount: it is a FUSE view of blob storage (no symlinks, slow random writes). Run state
# lives on the local disk and is copied out. A step script sets up the node and then runs its stages with
# `synaptext pipeline run pipeline/pipelines/<name>.toml` (or, for a one-off setup stage, `az_stage <name> <command...>`
# from scripts/azure/lib.sh): a stage is marked done ($SYNAPTEXT_RUNS/_azure/<stage>.done) only after it exited 0 and is
# skipped on a restart, so a file that preemption cut off half-written is never taken for a finished stage.
#
# The node's resource rules are scripts/azure/bench.azure.toml (the node is ours alone: all 96 cores, every card):
# env.sh below selects them with SYNAPTEXT_PROFILE, since `synaptext` otherwise applies the built-in local profile.
#
# Other jobs' run state. A step script may declare "# az-state <name>: <path>..." lines (submit.sh): the
# paths (globs under $SYNAPTEXT_RUNS) that belong to the state of job <name>, mounted at AZ_XSTATES=<name>=<mount>,...
# Those paths are restored from that state and copied back to it only (the first declaration that matches a path owns
# it); everything else stays with this job's own state. "# az-progress <glob>" lines name the seed directories (under
# $SYNAPTEXT_RUNS) whose checkpoint, Hydra log and last epoch line the 10-minute watch prints. "# az-input <name>" lines
# name states the step only reads (mounted read-only, AZ_XINPUTS=<name>=<mount>,...): the step finds each at
# $AZ_IN_<name>, dashes as underscores. Nothing is restored from them or copied to them.
#
# "# az-no-sync": the step works on its state mount itself ($AZ_STATE), so nothing is restored from its runs/ and
# nothing is ever copied back (records in results/ are still restored, for print_records). For steps that only read
# an earlier job's state under that job's name (grep_runs.sh, print_records.sh) or write their own state directly
# (a backup): a restore gives every file a new mtime, and the copy back would put those older files over the newer
# ones of a job that still writes that state.
set -euo pipefail
STATE="${1:?state mount (outputs.state of the job)}"; STEP="${2:?step script, relative to the repo root}"; shift 2
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
B="${AZ_BENCH_ROOT:-/tmp/bench}"
log() { printf '[azure %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }

[[ -f "$SRC/COMMIT" ]] || { echo "no COMMIT in the code snapshot: submit with scripts/azure/submit.sh" >&2; exit 2; }
XNAMES=(); XMOUNTS=(); XPATHS=()
while read -r n paths; do
  m=""; IFS=, read -ra kv <<< "${AZ_XSTATES:-}"
  for a in "${kv[@]}"; do [[ "${a%%=*}" == "$n" ]] && m="${a#*=}"; done
  [[ -n "$m" && -d "$m" ]] || { echo "$STEP declares the state of $n, which is not mounted: submit with scripts/azure/submit.sh" >&2; exit 2; }
  XNAMES+=("$n"); XMOUNTS+=("$m"); XPATHS+=("$paths")
done < <(sed -n 's/^# az-state \([a-z0-9][a-z0-9-]*\): *\(.*\)$/\1 \2/p' "$SRC/$STEP")
while read -r n; do
  m=""; IFS=, read -ra kv <<< "${AZ_XINPUTS:-}"
  for a in "${kv[@]}"; do [[ "${a%%=*}" == "$n" ]] && m="${a#*=}"; done
  [[ -n "$m" && -d "$m" ]] || { echo "$STEP reads the state of $n, which is not mounted: submit with scripts/azure/submit.sh" >&2; exit 2; }
  export "AZ_IN_${n//-/_}=$m"
done < <(sed -n 's/^# az-input \([a-z0-9][a-z0-9-]*\).*/\1/p' "$SRC/$STEP")
mapfile -t PROGRESS_GLOBS < <(sed -n 's/^# az-progress \(.*\)$/\1/p' "$SRC/$STEP")
NOSYNC=""; grep -q '^# az-no-sync' "$SRC/$STEP" && NOSYNC=1
[[ -z "$NOSYNC" || ${#XNAMES[@]} -eq 0 ]] || { echo "$STEP declares both az-no-sync and az-state" >&2; exit 2; }
# The state sync: xmatch (the existing paths a state's globs name), sync_state, sync_tick, sync_at_exit.
# shellcheck source=scripts/azure/sync.sh
source "$SRC/scripts/azure/sync.sh"
# shellcheck source=scripts/azure/git_modes.sh
source "$SRC/scripts/azure/git_modes.sh"
# Keep the node's system disk clear. Everything the bench writes lives under $B. If another local volume has more
# free space than the one $B would sit on (Azure ML nodes often mount their large temporary disk at /mnt), the data
# goes there and $B becomes a link to it, so every path the scripts and the saved run state use stays the same.
free_kb() { df -Pk "$1" 2>/dev/null | awk 'NR==2 {print $4}'; }
dev_of()  { df -Pk "$1" 2>/dev/null | awk 'NR==2 {print $1}'; }
log "disks: $(df -Ph / /tmp /mnt "$HOME" 2>/dev/null | awk 'NR>1 && !seen[$1]++ {printf "%s on %s %s free (%s used); ", $1, $6, $4, $5}')"
if [[ ! -e "$B" ]]; then
  best="$(dirname "$B")"
  for v in /mnt /mnt/resource; do
    [[ -d "$v" && -w "$v" ]] || continue
    [[ "$(dev_of "$v")" != "$(dev_of "$best")" ]] && (( $(free_kb "$v") > $(free_kb "$best") )) && best="$v"
  done
  if [[ "$best" != "$(dirname "$B")" ]]; then
    mkdir -p "$best/synaptext" && ln -s "$best/synaptext" "$B"
    log "bench root $B -> $best/synaptext (the larger volume)"
  fi
fi
mkdir -p "$B"/{envs,cache,tmp,datasets,runs,datafs,home} "$STATE"/{runs,results}
# Tools that ignore the cache variables below write under $HOME (the system disk): point those folders at $B too.
for d in .cache .cargo .rustup .local/share/uv .config/matplotlib nltk_data; do
  [[ -e "$HOME/$d" || -L "$HOME/$d" ]] && continue
  mkdir -p "$B/home/$d" "$(dirname "$HOME/$d")" && ln -s "$B/home/$d" "$HOME/$d"
done
[[ -e /data ]] || ln -s "$B/datafs" /data           # family scripts check free space on /data
touch "$B/GPU_RESERVATIONS.md"                      # bench.azure.toml and synaptext/gpu.py note here
cat > "$B/env.sh" <<EOF
# Written by scripts/azure/entry.sh: the workspace and site of this node.
export SYNAPTEXT_SITE=azure
export SYNAPTEXT_PROFILE=$B/repo/scripts/azure/bench.azure.toml
export SYNAPTEXT_ROOT=$B SYNAPTEXT_DATA=$B/datasets SYNAPTEXT_RUNS=$B/runs
export HF_HOME=$B/cache/hf UV_CACHE_DIR=$B/cache/uv PIP_CACHE_DIR=$B/cache/pip TORCH_HOME=$B/cache/torch
export XDG_CACHE_HOME=$B/cache/xdg TMPDIR=$B/tmp
export UV_PYTHON_INSTALL_DIR=$B/cache/uv-python MPLCONFIGDIR=$B/cache/matplotlib WANDB_DIR=$B/tmp WANDB_CACHE_DIR=$B/cache/wandb
export OMP_NUM_THREADS=\${OMP_NUM_THREADS:-2} OPENBLAS_NUM_THREADS=\${OPENBLAS_NUM_THREADS:-2}
export MKL_NUM_THREADS=\${MKL_NUM_THREADS:-2} NUMEXPR_NUM_THREADS=\${NUMEXPR_NUM_THREADS:-2}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export SYNAPTEXT_GPU_APPROVED=\${SYNAPTEXT_GPU_APPROVED:-0,1,2,3,4,5,6,7}
export AZ_STATE=$STATE
for _sx_v in \${!SYNAPTEXT_@}; do export "BENCH_\${_sx_v#SYNAPTEXT_}=\${!_sx_v}"; done; unset _sx_v  # BENCH_* too, for older scripts, until a later release; synaptext-rename: keep
EOF
source "$B/env.sh"   # exports SYNAPTEXT_ROOT: the step script sources $SYNAPTEXT_ROOT/env.sh
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep

need=()
for t in git curl unzip rsync; do command -v "$t" >/dev/null || need+=("$t"); done
if (( ${#need[@]} )); then
  log "installing ${need[*]}"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need[@]}"
fi
command -v uv >/dev/null || python -m pip install -q uv

REPO="$B/repo"
mkdir -p "$REPO" && cp -a "$SRC/." "$REPO/"
log "bench $(cat "$REPO/COMMIT") on $(hostname): $(getconf _NPROCESSORS_ONLN) cores, $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
# The driver and the CUDA version it supports, once, so evaluations on two nodes can be compared. The torch
# and CUDA build of each env are logged by its setup (`setup.sh env`), since no env exists yet here.
log "gpu driver: $( (nvidia-smi --query-gpu=driver_version,name --format=csv,noheader | sort | uniq -c | xargs) 2>/dev/null || true); $( (nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | head -n 1) 2>/dev/null || true)"

# The records the checkout came with: anything else under results/ at the end is new and is printed (print_records).
( cd "$REPO" && find results -name '*.json' -type f 2>/dev/null | sort ) > "$B/tmp/records.at_start"

# Restore what an earlier attempt saved. pid files are stale by definition on a new node.
if [[ -n "$NOSYNC" ]]; then
  log "az-no-sync: the step works on the state mount ($STATE) itself; nothing restored from it, nothing copied back"
elif [[ -n "$(ls -A "$STATE/runs" 2>/dev/null)" ]]; then
  log "restoring runs from the state mount: $(du -sh "$STATE/runs" | cut -f1)"
  # --preserve=timestamps: a restored file keeps the mount's time, so the syncs below (rsync --update) skip what the
  # mount already holds. A plain cp -r gave every restored file the restore time; each job's first sync then sent the
  # whole state back (hours for E4.13's ~400,000 files, in path order, so later paths waited behind earlier ones).
  cp -r --preserve=timestamps "$STATE/runs/." "$SYNAPTEXT_RUNS/"
  restore_git_modes "$SYNAPTEXT_RUNS"   # a dev fork's executable bits, which the mount does not keep (git_modes.sh)
  log "finished stages: $(find "$SYNAPTEXT_RUNS/_azure" -maxdepth 1 -type f -printf '%f ' 2>/dev/null)"
fi
for v in "${!AZ_IN_@}"; do log "read-only state for ${v#AZ_IN_}: ${!v}"; done
for i in "${!XNAMES[@]}"; do
  S="${XMOUNTS[$i]}/runs"; mkdir -p "$S"
  mapfile -t got < <(xmatch "$S" "${XPATHS[$i]}")
  log "state of ${XNAMES[$i]}: ${#got[@]} path(s) of [${XPATHS[$i]}]"
  (( ${#got[@]} )) && ( cd "$S" && cp -r --preserve=timestamps --parents "${got[@]}" "$SYNAPTEXT_RUNS/" )
  for p in "${got[@]}"; do
    log "  restored from ${XNAMES[$i]}: $p ($(du -sh "$SYNAPTEXT_RUNS/$p" | cut -f1), $(find "$SYNAPTEXT_RUNS/$p" -type f | wc -l) files)"
  done
  # What that state holds besides: left where it is (another job's files, or older ones), never restored here.
  ( cd "$S" && find . -type f | sed 's|^\./||' ) | awk -v g="$(printf '%s\n' "${got[@]}")" '
    BEGIN { n = split(g, P, "\n") } { for (k = 1; k <= n; k++) if (P[k] != "" && ($0 == P[k] || index($0, P[k] "/") == 1)) next; left++; if (left <= 5) ex = ex " " $0 }
    END { if (left) printf "[azure] state of %s: %d other file(s) left in place, e.g.%s\n", name, left, ex }' name="${XNAMES[$i]}"
done
find "$SYNAPTEXT_RUNS" -name pid -type f -delete
find "$SYNAPTEXT_RUNS" -name '.checkpoint*' -type f -delete   # a temporary copy a cut-off sync left (scripts/azure/sync.sh)
cp -r "$STATE/results/." "$REPO/results/" 2>/dev/null || true

# Copy run state to the mount(s) every $AZ_SYNC_S seconds (scripts/azure/sync.sh). A failed sync is logged with what
# failed and counted, and the loop goes on: errexit holds in this subshell, and sync_tick never fails.
SYNC_TICKS="$B/tmp/sync.ticks"; : > "$SYNC_TICKS"
( while sleep "${AZ_SYNC_S:-300}"; do sync_tick; done ) &
SYNC_PID=$!
# `synaptext run --foreground` keeps a job's output in $SYNAPTEXT_RUNS/_jobs/<id>/log: show the last line of each every 10 min.
# Only logs written by this attempt: the restore above gave every file it copied a fresh mtime.
touch "$B/tmp/watch.start"
# One line per seed directory ("# az-progress" globs) written by this attempt: its newest checkpoint (time, size), the
# last line of its newest *.log (Hydra's log) and the last line of its run log that names an epoch.
seed_progress() {
  local g d c h e ts sz nm t; t="$(date -u +%H:%MZ)"
  for g in "${PROGRESS_GLOBS[@]}"; do
    for d in $SYNAPTEXT_RUNS/$g; do
      [[ -d "$d" && -n "$(find "$d" -type f -newer "$B/tmp/watch.start" -print -quit 2>/dev/null)" ]] || continue
      c="$(find "$d" -type f -name 'checkpoint*' -printf '%T@ %s %f\n' 2>/dev/null | sort -n | tail -n 1)"
      if [[ -n "$c" ]]; then
        read -r ts sz nm <<< "$c"
        c="$nm $(date -u -d "@${ts%.*}" +%FT%H:%MZ) $(awk -v s="$sz" 'BEGIN { printf "%.2f GiB", s / 1073741824 }')"
      fi
      h="$(find "$d" -type f -name '*.log' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 | cut -d' ' -f2-)"
      [[ -z "$h" ]] || h="$(tail -c 400 "$h" | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-160)"
      e=""; [[ ! -f "$d/log" ]] || e="$(tail -c 2000000 "$d/log" | tr '\r' '\n' | grep -a -i 'epoch' | tail -n 1 | cut -c1-200)"
      printf '[seed %s %s] checkpoint: %s | hydra: %s | epoch: %s\n' "$t" "${d#"$SYNAPTEXT_RUNS"/}" "${c:-none}" "${h:-none}" "${e:-none}"
    done
  done
}
( while sleep "${AZ_PROGRESS_S:-600}"; do
    # Disk watch: the system disk, the bench volume and shared memory, with a warning when either is nearly full.
    # (`|| true` on each pipeline: errexit holds in this subshell, and one failed df or nvidia-smi would end the watch.)
    df -Ph / "$B/" /dev/shm 2>/dev/null | awk -v t="$(date -u +%H:%MZ)" 'NR>1 && !seen[$1]++ { u=$5; sub("%","",u);
      printf "[disk %s] %s on %s: %s free, %s used%s\n", t, $1, $6, $4, $5, (u+0 >= 90 ? "  WARNING: nearly full" : "") }' || true
    # Cards in use: the one sign of life of a training run that writes nothing to its log (E4.3).
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null |
      awk -F', ' -v t="$(date -u +%H:%MZ)" '$3 > 100 { s = s sprintf(" gpu%s %s%% %s MiB;", $1, $2, $3) } END { if (s) print "[gpu " t "]" s }' || true
    free -g 2>/dev/null | awk -v t="$(date -u +%H:%MZ)" '/^Mem:/ { printf "[mem %s] %s GiB used of %s, %s GiB available%s\n",
      t, $3, $2, $7, ($7 < $2 / 10 ? "  WARNING: low" : "") }' || true
    seed_progress || true
    for l in "$SYNAPTEXT_RUNS"/_jobs/*/log; do
      [[ -f "$l" ]] && [[ -n "$(find "$l" -newer "$B/tmp/watch.start" -mmin -11)" ]] && \
        printf '[progress %s %s] %s\n' "$(date -u +%H:%MZ)" "$(basename "$(dirname "$l")")" "$(tail -c 400 "$l" | tr '\r' '\n' | grep -v '^$' | tail -n 1)"
    done
    # The method's own output: the run modules send upstream's stdout to a `log` or `*.log` file in the run directory
    # (MEG-XL: one per seed), while the bench run log above stops at the command line. Last line of each written in
    # the last 11 minutes, at most AZ_PROGRESS_LOGS of them (E4.3 trained for 12 h with no visible line).
    find "$SYNAPTEXT_RUNS" -path "$SYNAPTEXT_RUNS/_jobs" -prune -o -type f \( -name log -o -name '*.log' \) \
      -newer "$B/tmp/watch.start" -mmin -11 -print 2>/dev/null | head -n "${AZ_PROGRESS_LOGS:-8}" | while IFS= read -r l; do
        printf '[upstream %s %s] %s\n' "$(date -u +%H:%MZ)" "${l#"$SYNAPTEXT_RUNS"/}" \
          "$(tail -c 400 "$l" | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-300)"
      done || true
  done ) &
PROGRESS_PID=$!
# Print every record that is not part of the checkout into the job log, gzip + base64 between markers, so that
# scripts/azure/pull_results.sh can take it from the log. The log is the one channel the account can always read:
# downloading the `records` output needs data access to the blob store, which the account does not have.
print_records() {
  local f
  ( cd "$REPO" && find results -name '*.json' -type f 2>/dev/null | sort ) | comm -13 "$B/tmp/records.at_start" - |
  while IFS= read -r f; do
    echo "[record-begin $f $(sha256sum "$REPO/$f" | cut -d' ' -f1)]"
    gzip -9c "$REPO/$f" | base64 -w 120 | sed 's/^/[record] /'
    echo "[record-end $f]"
  done
}
# At exit: the final sync (retried; a final sync that still fails makes the job exit 1), the count of failed
# background syncs, then the records.
finish() {
  local rc=$?
  kill "$SYNC_PID" "$PROGRESS_PID" 2>/dev/null || true
  sync_at_exit "$rc" || rc=$?
  print_records || true
  exit "$rc"
}
trap finish EXIT
trap 'log "SIGTERM (preempted?)"; exit 143' TERM

cd "$REPO"
log "step: $STEP $*"
bash "$STEP" "$@" &
wait $!
