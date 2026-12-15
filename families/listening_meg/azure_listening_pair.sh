#!/usr/bin/env bash
# E4.3 (MEG-XL, 3 seeds on cards 0-2) and E4.4 (brainmagick, 3 seeds on cards 3-5) side by side on one Azure ML node:
# the dedicated cluster's quota is one node, and either experiment alone leaves 5 of its 8 cards idle.
# Started by scripts/azure/entry.sh from the repo root; submit (dedicated cluster, only once approved) with
#   AZ_CLUSTER=a100x8 AZ_SHM=256g AZ_SYNC_S=900 scripts/azure/submit.sh listening-pair families/listening_meg/azure_listening_pair.sh
#
# Run state. Each half keeps the state folder of the job name it ran under alone: E4.3's is megxl/
# (run 20261208T233757Z-megxl with the seeds' checkpoint_latest.pt, the prepare marker and the caches), E4.4's is
# brainmagick/ (prepare marker, bm_cache, the seeds' dora folders). The two az-state lines below make
# submit.sh mount both folders next to this job's own (listening-pair/), and make entry.sh restore
# each half's paths from its folder only and copy them back to it only; anything else this job writes stays in its
# own folder. So each half finds its files at the same paths under $SYNAPTEXT_RUNS as when it ran alone, its finished
# stages are skipped, and a later job under either name alone (azure_megxl.sh as megxl, azure_brainmagick.sh as
# brainmagick) continues from what this one did.
# az-state megxl: listening_meg/megxl_word_retrieval listening_meg/megxl_cache _azure/e43* _jobs/*-E4.3
# az-state brainmagick: listening_meg/brainmagick_gwilliams listening_meg/bm_* _azure/e44* _jobs/*-E4.4 _downloads/gwilliams2022.log
# az-input megxl-backup
# az-progress listening_meg/megxl_word_retrieval/*/pct*_seed*
# az-progress listening_meg/brainmagick_gwilliams/*/seed*
#
# E4.3 runs with E43_REQUIRE_RESUME=1 (azure_megxl.sh, azure_megxl_resume.sh): before any seed starts, each seed's plan is printed
# ("resuming from checkpoint_latest.pt (epoch N of 50 done, patience p/10)"), and the half stops, removing nothing,
# unless every unfinished seed can continue from its checkpoint; the seeds run with run_megxl --resume-only.
# Before that plan, a seed whose restored checkpoint does not load, or is older than its newest verified backup,
# continues from the backup instead (E43_BACKUPS: the state of megxl-backup, mounted read-only, which
# azure_megxl_backup.sh fills from the state of megxl before the job that trained the seeds is cancelled). So a
# checkpoint that the cancel cut off costs the epochs since the backup, not the seed.
#
# Cards: each half runs its own `synaptext pipeline run` (megxl.toml, brainmagick.toml), which takes cards from
# SYNAPTEXT_GPU_APPROVED; the halves get 0,1,2 and 3,4,5, so neither pipeline can hand out the other's cards.
#
# Isolation: the halves are two processes. One failing does not stop the other; the job ends when both have ended and
# exits non-zero if either failed. Finished stages are marked (`synaptext pipeline run`) and kept in their state, so a job cut by the
# time limit (AZ_TIMEOUT, 2 days) or a failure is submitted again under the same name and each half continues. A
# half whose experiment is complete (marker e43 or e44) is skipped whole: no setup, no download.
#
# Resources (ND96amsr A100 v4: 96 cores, 8 cards): the halves get disjoint halves of the cores (taskset), so E4.4's
# CPU work (the MEG-MASC download of 107 GB from OSF, the prepare stage's preprocessing and wav2vec features if it
# has to run again) cannot take E4.3's DataLoader cores; every process keeps env.sh's 2 BLAS/OpenMP threads. E4.4
# needs /dev/shm of 200 GiB or more (three seeds ran out of 64 GiB: bus error) and disk for MEG-MASC (107 GB) and its
# cache (20 GiB measured) above the 150 GiB floor; it is not started without them.
#
# PAIR_STUB=1: smoke test of this script on a low-priority node against throwaway states (submit.sh AZ_STATE_AS):
# the halves are azure_listening_pair_stub.sh, no setup, no data, no training.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."

H43=(bash "$HERE/azure_megxl.sh"); H44=(bash "$HERE/azure_brainmagick.sh")
if [[ "${PAIR_STUB:-}" == 1 ]]; then
  H43=(bash "$HERE/azure_listening_pair_stub.sh" e43); H44=(bash "$HERE/azure_listening_pair_stub.sh" e44)
fi

BACKUPS="${AZ_IN_megxl_backup:?the state of megxl-backup is not mounted}/megxl_backup"
az_log "E4.3 backups (verified): $(find "$BACKUPS" -mindepth 2 -maxdepth 2 -name verified.done -printf '%h\n' 2>/dev/null | sed 's|.*/||' | sort | xargs)"

# --- resources --------------------------------------------------------------------------------------------------
command -v taskset >/dev/null || { echo "taskset (util-linux) is missing: the halves cannot be kept apart" >&2; exit 1; }
n="$(getconf _NPROCESSORS_ONLN)"; h=$((n / 2))
CPUS43="0-$((h - 1))"; CPUS44="$h-$((n - 1))"
az_log "cores: $n. E4.3 (cards 0-2) on cpus $CPUS43, E4.4 (cards 3-5) on cpus $CPUS44; 2 BLAS/OpenMP threads per process"
az_log "memory: $(free -g | awk '/^Mem:/ {printf "%s GiB, %s GiB available", $2, $7}')"
shm_gib="$(df -Pk /dev/shm | awk 'NR==2 {print int($2 / 1048576)}')"
disk_gib="$(df -Pk "$SYNAPTEXT_DATA/" | awk 'NR==2 {print int($4 / 1048576)}')"
need_gib=$((100 + 20 + 150))   # MEG-MASC 107.24 GB = 100 GiB, bm_cache 20 GiB, the 150 GiB floor
az_log "/dev/shm: $shm_gib GiB (E4.4 needs 200); $disk_gib GiB free on $SYNAPTEXT_DATA (E4.4 needs $need_gib)"

# --- shared setup, once: the halves' own calls then find it done (together they would race on apt and the core env)
az_core_env
az_build_bench
if [[ "${PAIR_STUB:-}" == 1 ]]; then
  { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq shellcheck; } >/dev/null 2>&1 || true
  if command -v shellcheck >/dev/null; then
    az_log "shellcheck $(shellcheck --version | sed -n 's/^version: //p'):"
    shellcheck -x -s bash -S warning scripts/azure/entry.sh scripts/azure/sync.sh scripts/azure/submit.sh scripts/azure/lib.sh \
      "$HERE/azure_listening_pair.sh" "$HERE/azure_listening_pair_stub.sh" "$HERE/azure_megxl.sh" \
      "$HERE/azure_brainmagick.sh" "$HERE/azure_megxl_backup.sh" "$HERE/azure_megxl_resume.sh" scripts/azure/grep_runs.sh \
      scripts/azure/print_records.sh && az_log "shellcheck: clean"
  fi
else
  command -v aria2c >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2; }
fi

# --- the halves, side by side -----------------------------------------------------------------------------------
p43=""; p44=""; rc43=0; rc44=0
if az_is_done e43; then
  az_log "E4.3 complete in an earlier attempt: half skipped"
else
  ( exec taskset -c "$CPUS43" env SYNAPTEXT_GPU_APPROVED=0,1,2 E43_REQUIRE_RESUME=1 E43_BACKUPS="$BACKUPS" "${H43[@]}" ) \
    > >(sed -u 's/^/[E4.3] /') 2>&1 &
  p43=$!
fi
if az_is_done e44; then
  az_log "E4.4 complete in an earlier attempt: half skipped"
elif (( shm_gib < 200 || disk_gib < need_gib )); then
  az_log "E4.4 not started: /dev/shm $shm_gib GiB (needs 200: AZ_SHM=256g) or $disk_gib GiB free (needs $need_gib)"
  rc44=1
else
  ( exec taskset -c "$CPUS44" env SYNAPTEXT_GPU_APPROVED=3,4,5 "${H44[@]}" ) > >(sed -u 's/^/[E4.4] /') 2>&1 &
  p44=$!
fi
[[ -z "$p43" ]] || wait "$p43" || rc43=$?
[[ -z "$p44" ]] || wait "$p44" || rc44=$?
az_log "E4.3 half: exit $rc43; E4.4 half: exit $rc44 (finished stages are kept in their states either way)"
(( rc43 == 0 && rc44 == 0 ))
