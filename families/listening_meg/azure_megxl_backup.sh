#!/usr/bin/env bash
# Backup of E4.3's epoch checkpoints, taken before the job that trains them is cancelled or cut by its
# time limit. Started by scripts/azure/entry.sh from the repo root; submit (low priority is enough: no card is used)
# with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=10800 scripts/azure/submit.sh megxl-backup families/listening_meg/azure_megxl_backup.sh
#
# The state of megxl (megxl/) is mounted read-only (# az-input): this job cannot write to it, and
# entry.sh neither restores from it nor copies anything to it. megxl_backup.py copies each unfinished seed's resume
# files of E4.3's run (checkpoint_latest.pt, checkpoint_best.pt, the best-epoch npz files) to local disk, checks them
# as run_megxl --plan does (the checkpoint loads on CPU), plus checkpoint_best.pt and the npz files, then writes them
# straight into this job's own state folder, megxl-backup/megxl_backup/<UTC stamp>/, and checks them
# again there; verified.done (each seed's epoch) is written last. A copy taken while the training job was syncing is
# copied again after its next sync. "# az-no-sync": entry.sh restores nothing from this job's own state and copies
# nothing back to it either; the only writes anywhere are the backup's own files.
# azure_listening_pair.sh mounts state/megxl-backup read-only and falls back to it for a seed whose own checkpoint
# does not load or is older.
#
# The checkpoints hold tensors, numbers and plain dicts (upstream saves its config with OmegaConf.to_container), so
# the image's own torch loads them: the probe runs on the image's python instead of the MEG-XL env, whose setup
# downloads the T5-large and MEG-XL weights.
# az-input megxl
# az-no-sync
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."

SRC="${AZ_IN_megxl:?the state of megxl is not mounted}/runs"
R43="$(sed -n 's/^R43=//p' "$SRC/_azure/e43_run_id" 2>/dev/null || true)"
[[ -n "$R43" ]] || { echo "no E4.3 run id in the state of megxl ($SRC/_azure/e43_run_id)" >&2; exit 1; }
RUN="$SRC/listening_meg/megxl_word_retrieval/$R43"
az_log "E4.3 run $R43 in the state of megxl: $(find "$RUN" -maxdepth 1 -type d -name 'pct*_seed*' -printf '%f ' 2>/dev/null)"

az_core_env
mkdir -p "$SYNAPTEXT_ROOT/envs/listening_meg_xl/bin"
ln -sfn "$(command -v python)" "$SYNAPTEXT_ROOT/envs/listening_meg_xl/bin/python"
az_log "checkpoint probe: $(python -c 'import torch; print("torch", torch.__version__)')"
# shellcheck disable=SC2086
"$SYNAPTEXT_ROOT/envs/core/bin/python" -m families.listening_meg.megxl_backup backup --run-dir "$RUN" \
  --dest "${AZ_STATE:?}/megxl_backup" --stage "$SYNAPTEXT_ROOT/tmp/megxl_backup" --seeds 42,43,44 ${E43_BACKUP_ARGS:-}
