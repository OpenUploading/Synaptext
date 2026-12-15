# shellcheck shell=bash
# The state sync of scripts/azure/entry.sh: copies run state from the node's local disk to the
# state mount(s). Sourced by entry.sh, which sets, before any function here runs:
#   SYNAPTEXT_RUNS REPO STATE   the local run state, the checkout (results/) and this job's state mount
#   NOSYNC                  non-empty: "# az-no-sync", nothing is ever copied
#   XNAMES XMOUNTS XPATHS   the declared states of other jobs ("# az-state"): name, mount, path globs
#   AZ_RECORDS              optional: the records output
#   SYNC_TICKS              a file: one line per background sync, "ok" or "failed: <what failed>"
#   log                     a function that prints one log line
# Tests: tests/test_azure_sync.py.
#
# Every copy below names itself when it fails (SYNC_ERR), and a failed copy is never silent:
#   sync_tick     one background sync. A failure is logged with what failed and counted in SYNC_TICKS; the loop goes
#                 on and the next tick copies again (each copy only sends what is newer, so nothing is lost).
#   sync_at_exit  the final sync, AZ_FINAL_SYNC_TRIES times (default 3) AZ_FINAL_SYNC_PAUSE_S apart (default 10 s),
#                 then the count of failed background syncs. If the final sync still fails, the state on the
#                 datastore is older than the run: it logs "final sync failed: <what>" and the job exits 1, even if
#                 the step exited 0.

# xmatch <dir> <globs>: the existing paths under <dir> that the globs name, one per line
# (`[[ ! -e ]] ||`, not `[[ -e ]] &&`: a missing last path must not make the loop, and under pipefail the caller, fail)
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
xmatch() ( cd "$1" 2>/dev/null || exit 0; shopt -s nullglob; for p in $2; do [[ ! -e "$p" ]] || echo "$p"; done | sort -u )

SYNC_ERR=""
sync_fail() { SYNC_ERR="${SYNC_ERR:+$SYNC_ERR; }$1"; }

# rsync_to <what> <rsync arguments...>: one copy. Exit 24 (a source file vanished while the list was copied: a run
# removed a temporary file) counts as done; any other non-zero exit is noted with rsync's last error line.
rsync_to() {
  local what="$1" rc=0 e; shift
  e="$(rsync "$@" 2>&1 >/dev/null)" || rc=$?
  (( rc == 0 || rc == 24 )) && return 0
  sync_fail "$what: rsync exit $rc${e:+ ($(tail -n 1 <<< "$e" | cut -c1-200))}"
  return 1
}

# copy_list <file list, paths under $SYNAPTEXT_RUNS> <destination> <name for the log>
# --update: only what is newer than the copy there. Symlinks are skipped (the mount has none; run scripts re-create
# theirs). Checkpoints (checkpoint*) are written to a temporary name and renamed into place (no --inplace): a copy cut
# off by a cancel, the time limit or a preemption then leaves the last complete checkpoint on the mount, never a
# partial one. Stage markers (*.done) go last, and only when the data and checkpoints went through: a marker on the
# mount then never vouches for data that is not there.
copy_list() {
  local l="$1" d="$2" n="$3" ok=0
  grep -v -E '(^|/)pid$|\.done$|(^|/)checkpoint[^/]*$' "$l" > "$l.data" || true
  grep -E '(^|/)checkpoint[^/]*$' "$l" > "$l.ckpt" || true
  grep -E '\.done$' "$l" > "$l.done" || true
  rsync_to "$n, data" -r --update --inplace --files-from="$l.data" "$SYNAPTEXT_RUNS/" "$d/" || ok=1
  rsync_to "$n, checkpoints" -r --update --files-from="$l.ckpt" "$SYNAPTEXT_RUNS/" "$d/" || ok=1
  if (( ok == 0 )); then
    rsync_to "$n, stage markers" -r --update --inplace --files-from="$l.done" "$SYNAPTEXT_RUNS/" "$d/" || ok=1
  elif [[ -s "$l.done" ]]; then
    sync_fail "$n, stage markers: held back until the data is copied"
  fi
  return "$ok"
}

# sync_state: one sync of everything. Returns 1 when any copy failed, with SYNC_ERR saying which; the copies after a
# failed one are still made. Every file list is made before any copy starts.
sync_state() {
  [[ -z "${NOSYNC:-}" ]] || return 0
  local t i ok=0
  SYNC_ERR=""
  t="$(mktemp -d)" || { sync_fail "a temporary directory"; return 1; }
  if ! ( cd "$SYNAPTEXT_RUNS" && find . -type f | sed 's|^\./||' | sort ) > "$t/all"; then
    sync_fail "the file list of \$SYNAPTEXT_RUNS"; rm -rf "$t"; return 1
  fi
  : > "$t/routed"
  for i in "${!XNAMES[@]}"; do   # each declared state gets the files its paths name, unless an earlier one took them
    if ! { xmatch "$SYNAPTEXT_RUNS" "${XPATHS[$i]}" | while IFS= read -r p; do ( cd "$SYNAPTEXT_RUNS" && find "$p" -type f ); done |
           sort -u | comm -23 - "$t/routed" > "$t/x$i" && sort -u "$t/routed" "$t/x$i" -o "$t/routed"; }; then
      sync_fail "the file list of state ${XNAMES[$i]}"; rm -rf "$t"; return 1
    fi
  done
  comm -23 "$t/all" "$t/routed" > "$t/own" || { sync_fail "the file list of this job's own state"; rm -rf "$t"; return 1; }
  copy_list "$t/own" "$STATE/runs" "own state" || ok=1
  for i in "${!XNAMES[@]}"; do copy_list "$t/x$i" "${XMOUNTS[$i]}/runs" "state ${XNAMES[$i]}" || ok=1; done
  rsync_to "results/ to the state" -r --update --inplace "$REPO/results/" "$STATE/results/" || ok=1
  if [[ -n "${AZ_RECORDS:-}" ]]; then
    rsync_to "results/ to the records output" -r --update --inplace "$REPO/results/" "$AZ_RECORDS/" || ok=1
  fi
  rm -rf "$t"
  return "$ok"
}

# sync_tick: one background sync; never fails (the loop must go on), but every failure is logged and counted.
sync_tick() {
  if sync_state; then
    echo ok >> "$SYNC_TICKS"
  else
    echo "failed: $SYNC_ERR" >> "$SYNC_TICKS"
    log "state sync failed ($(( $(grep -c '^failed' "$SYNC_TICKS") )) of $(( $(wc -l < "$SYNC_TICKS") )) so far): $SYNC_ERR"
  fi
  return 0
}

# sync_at_exit <the step's exit status>: the final sync, retried; then the count of failed background syncs. Returns
# the job's exit status: the step's when it failed, else 1 when the final sync failed, else 0.
sync_at_exit() {
  local rc="$1" k n=0 f=0 last="" tries="${AZ_FINAL_SYNC_TRIES:-3}" done=""
  [[ -z "${NOSYNC:-}" ]] || return "$rc"
  log "final sync to the state mount"
  for (( k = 1; k <= tries; k++ )); do
    if sync_state; then done=1; break; fi
    log "final sync, try $k of $tries failed: $SYNC_ERR"
    (( k == tries )) || sleep "${AZ_FINAL_SYNC_PAUSE_S:-10}"
  done
  if [[ -s "$SYNC_TICKS" ]]; then n="$(wc -l < "$SYNC_TICKS")"; f="$(grep -c '^failed' "$SYNC_TICKS" || true)"; fi
  (( f == 0 )) || last="; the last failure: $(grep '^failed' "$SYNC_TICKS" | tail -n 1 | cut -c9-300)"
  log "background state syncs: $((n)), of which $((f)) failed$last"
  if [[ -z "$done" ]]; then
    log "final sync failed: $SYNC_ERR (the state on the datastore is older than this run)"
    (( rc != 0 )) || rc=1
  fi
  return "$rc"
}
