# shellcheck shell=bash
# Sourced by azure_megxl.sh, and by the pair smoke's stub (azure_listening_pair_stub.sh), before E4.3's stages run.
# Needs scripts/azure/lib.sh (az_is_done) and the core env.
#
# megxl_resume_check: when the restored state holds E4.3's run (run id in $SYNAPTEXT_RUNS/_azure/e43_run_id), print where
# each seed continues ("pct1_seed42: resuming from checkpoint_latest.pt (epoch N of 50 done, patience p/10)") with
# run_megxl --plan, which trains nothing and changes no file (it loads each checkpoint on CPU). Before that, with
# E43_BACKUPS set, a seed whose checkpoint does not load, or is older than its newest verified backup, is restored from
# the backup (megxl_backup.py). With E43_REQUIRE_RESUME=1 it returns 1, having started and removed nothing, unless the
# run id, the run directory, the e43-prepare marker and, for every unfinished seed, a checkpoint it can continue from
# are there; it then adds --resume-only to E43_EXTRA, which pipeline/pipelines/megxl.toml hands to every seed.
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
megxl_resume_check() {
  local c="$SYNAPTEXT_ROOT/envs/core/bin/python" ids="$SYNAPTEXT_RUNS/_azure/e43_run_id" r="" seeds=42,43,44 prc=0 run
  az_is_done e43 && return 0
  [[ -f "$ids" ]] && r="$(sed -n 's/^R43=//p' "$ids")"
  run="$SYNAPTEXT_RUNS/listening_meg/megxl_word_retrieval/$r"
  if [[ "${E43_REQUIRE_RESUME:-}" == 1 ]] && ! { [[ -n "$r" && -d "$run" ]] && az_is_done e43-prepare; }; then
    echo "E4.3: E43_REQUIRE_RESUME=1, but the restored state has no run id, no run $r or no e43-prepare marker:" \
         "nothing started" >&2
    return 1
  fi
  [[ -n "$r" && -d "$run" ]] || return 0
  if [[ -n "${E43_BACKUPS:-}" ]]; then
    "$c" -m families.listening_meg.megxl_backup restore --resume "$r" --backups "$E43_BACKUPS" --seeds "$seeds" ||
      return 1
  fi
  # shellcheck disable=SC2086  # E43_EXTRA's words (e.g. --train-pct 0.13) select the seed directories the plan reads
  "$c" -m families.listening_meg.run_megxl --plan --seeds "$seeds" --resume "$r" ${E43_EXTRA:-} || prc=$?
  if [[ "${E43_REQUIRE_RESUME:-}" == 1 ]]; then
    (( prc == 0 )) || { echo "E4.3: a seed would not continue from its checkpoint (above): nothing started," \
                             "nothing removed" >&2; return 1; }
    export E43_EXTRA="--resume-only${E43_EXTRA:+ $E43_EXTRA}"
  fi
}
