#!/usr/bin/env bash
# Stub halves for the smoke test of azure_listening_pair.sh: PAIR_STUB=1 on a low-priority node, against
# throwaway states. No setup, no data, no model, no training. Three jobs:
#   S="megxl=pair-smoke2-megxl brainmagick=pair-smoke2-bm"
#   P="PAIR_STUB PAIR_STUB_FAIL PAIR_STUB_DAMAGE AZ_PROGRESS_S AZ_SYNC_S"
#   1. AZ_STATE_AS="$S megxl-backup=pair-smoke-megxl" PAIR_STUB=1 AZ_PROGRESS_S=60 AZ_SHM=256g AZ_PASS="$P" \
#        AZ_TIMEOUT=3600 scripts/azure/submit.sh pair-smoke2 families/listening_meg/azure_listening_pair.sh
#      (megxl-backup: any existing folder; there is no backup yet)
#   2. AZ_STATE_AS="megxl=pair-smoke2-megxl" AZ_TIMEOUT=3600 \
#        scripts/azure/submit.sh pair-smoke2-megxl-backup families/listening_meg/azure_megxl_backup.sh
#   3. AZ_STATE_AS="$S megxl-backup=pair-smoke2-megxl-backup" PAIR_STUB=1 PAIR_STUB_FAIL=e44 PAIR_STUB_DAMAGE=1 \
#        AZ_PROGRESS_S=60 AZ_SYNC_S=60 AZ_SHM=256g AZ_PASS="$P" AZ_TIMEOUT=3600 \
#        scripts/azure/submit.sh pair-smoke2 families/listening_meg/azure_listening_pair.sh
#   first job   each half writes a fake run in the shape the real one leaves in its state (E4.3: run, prepare marker,
#               three seed directories with real torch checkpoints, checkpoint_latest.pt at epoch 5 and
#               checkpoint_best.pt at epoch 4, and real best-epoch npz files; E4.4: run, prepare marker, cache, three
#               dora folders), plus one file no state declares.
#   second job  (azure_megxl_backup.sh) backs up the fake E4.3 run from its state, read-only.
#   third job   what the real halves do first, on what entry.sh restored. E4.3: PAIR_STUB_DAMAGE=1 cuts seed 43's
#               checkpoint_latest.pt in half and puts an epoch-3 checkpoint in place of seed 44's, as a cut-off state
#               sync could; then the real megxl_resume_check (azure_megxl_resume.sh: `megxl_backup restore`, both
#               seeds back from the backup and seed 42 kept, then `run_megxl --plan`, whose probe loads each
#               checkpoint, and --resume-only into E43_EXTRA). Each half then shows the real `synaptext pipeline check`
#               of its pipeline: the cards it may hand out and each seed stage's command. Then both write epoch lines
#               and checkpoints for three minutes, for the watch's [seed] lines. PAIR_STUB_FAIL=e44 makes the E4.4
#               stub fail after a minute while E4.3's runs on.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HALF="${1:?e43 or e44}"
L="$SYNAPTEXT_RUNS/listening_meg"
case "$HALF" in
  e43) SEEDS=(42 43 44); pipe=megxl; ids="$SYNAPTEXT_RUNS/_azure/e43_run_id" ;;
  e44) SEEDS=(2036 2037 2038); pipe=brainmagick; ids="$SYNAPTEXT_RUNS/_azure/e44_run_id" ;;
  *) echo "e43 or e44" >&2; exit 2 ;;
esac
seed_dir() {
  if [[ "$HALF" == e43 ]]; then echo "$L/megxl_word_retrieval/$R/pct1_seed$1"; else echo "$L/brainmagick_gwilliams/$R/seed$1"; fi
}
# stub_megxl <seed dir> <seed> <epoch> <best epoch>: upstream's files after <epoch> (0-based) whose best epoch (1-based) is
# <best epoch>, in upstream's order: checkpoint_best.pt, the best-epoch npz files, checkpoint_latest.pt (real torch and
# numpy files, the keys run_megxl and megxl_backup read; the image's python has both)
stub_megxl() {
  python - "$@" <<'PY'
import os, sys, time, numpy as np, torch
d, seed, epoch, best = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cfg = {"seed": seed, "training": {"patience": 10, "num_epochs": 50}, "data": {"train_pct": 1.0},
       "model": {"criss_cross_checkpoint": "/hf/meg-xl-med.ckpt"}}
torch.save({"epoch": best - 1, "best_val_epoch": best, "patience_counter": 0, "config": cfg}, f"{d}/checkpoint_best.pt")
for f in ("best_val_predictions", "best_test_predictions", "best_subject_embeddings", "best_test_random_noise_predictions"):
    np.savez(f"{d}/{f}.npz", predicted_embeddings=np.zeros((4, 3), np.float32) + best, word_label=np.arange(4))
time.sleep(1)  # checkpoint_latest.pt is the newest file of a consistent seed
torch.save({"epoch": epoch, "patience_counter": epoch + 1 - best, "best_val_epoch": best, "config": cfg},
           f"{d}/checkpoint_latest.pt")
PY
}
ckpt() { if [[ "$HALF" == e43 ]]; then echo "$(seed_dir "$1")/checkpoint_latest.pt"; else echo "$(seed_dir "$1")/dora/xps/0a1b2c3d/checkpoint.th"; fi; }

if [[ ! -f "$ids" ]]; then   # first job: the fake run
  if [[ "$HALF" == e43 ]]; then R=20000101T000000Z-megxl; else R=20000101T000000Z-all; fi
  mkdir -p "$SYNAPTEXT_RUNS/_azure" "$SYNAPTEXT_RUNS/_jobs/20000101T000000Z-${HALF/e4/E4.}" "$SYNAPTEXT_RUNS/_misc"
  echo "R${HALF#e}=$R" > "$ids"
  az_done "$HALF-prepare"
  echo "stub bench job log" > "$SYNAPTEXT_RUNS/_jobs/20000101T000000Z-${HALF/e4/E4.}/log"
  echo "a file no state declares: stays with the job's own state" > "$SYNAPTEXT_RUNS/_misc/unrouted-$HALF.txt"
  for s in "${SEEDS[@]}"; do
    d="$(seed_dir "$s")"; mkdir -p "$d/hydra" "$(dirname "$(ckpt "$s")")"
    if [[ "$HALF" == e43 ]]; then
      stub_megxl "$d" "$s" 5 4
      echo '{"utc": "2000-01-01T00:00:00Z", "mode": "fresh", "reason": "stub", "next_epoch": 0}' > "$d/attempts.jsonl"
      mkdir -p "$L/megxl_cache/preproc"; echo stub > "$L/megxl_cache/preproc/a.h5"
    else
      echo stub > "$(ckpt "$s")"
      mkdir -p "$L/bm_cache"; echo stub > "$L/bm_cache/features.npy"
    fi
    printf 'Epoch 5: 100%%|##########|\n' > "$d/log"
  done
  az_log "stub $HALF: wrote the fake run $R ($(find "$SYNAPTEXT_RUNS" -type f | wc -l) files under \$SYNAPTEXT_RUNS so far)"
  exit 0
fi

# shellcheck source=/dev/null
source "$ids"; R="${R43:-${R44:-}}"
az_log "stub $HALF: run $R restored; seed directories: $(for s in "${SEEDS[@]}"; do printf '%s ' "$(seed_dir "$s")"; done)"
if [[ "$HALF" == e43 ]]; then   # the check azure_megxl.sh makes before its seeds start, with the real run_megxl
  mkdir -p "$SYNAPTEXT_ROOT/envs/listening_meg_xl/bin"   # the probe's interpreter: the image's python, which has torch
  ln -sfn "$(command -v python)" "$SYNAPTEXT_ROOT/envs/listening_meg_xl/bin/python"
  if [[ "${PAIR_STUB_DAMAGE:-}" == 1 ]]; then
    f="$(ckpt 43)"; truncate -s "$(( $(stat -c %s "$f") / 2 ))" "$f"
    stub_megxl "$(seed_dir 44)" 44 3 4
    az_log "stub e43: cut seed 43's checkpoint_latest.pt in half; seed 44's is now at epoch 3"
  fi
  # shellcheck source=families/listening_meg/azure_megxl_resume.sh
  source "$(dirname "${BASH_SOURCE[0]}")/azure_megxl_resume.sh"
  megxl_resume_check
fi
az_log "stub $HALF: SYNAPTEXT_GPU_APPROVED=$SYNAPTEXT_GPU_APPROVED; E43_EXTRA=${E43_EXTRA:-}; synaptext pipeline check $pipe:"
"$SYNAPTEXT_ROOT/bin/synaptext" --json pipeline check "pipeline/pipelines/$pipe.toml" |
  "$SYNAPTEXT_ROOT/envs/core/bin/python" -c 'import json, sys; d = json.load(sys.stdin)
print("  ok", d["ok"], "| approved cards", d["approved_cards"], "| run ids", d["run_ids"])
for s in d["stages"]:
    print("  %-14s %-10s %s" % (s["name"], s["fate"], " ".join(s.get("command") or [])))'
for k in 1 2 3; do
  sleep 60
  if [[ "$HALF" == e44 && "${PAIR_STUB_FAIL:-}" == e44 ]]; then echo "stub e44: failing on purpose (PAIR_STUB_FAIL)" >&2; exit 1; fi
  for s in "${SEEDS[@]}"; do
    d="$(seed_dir "$s")"; mkdir -p "$d/hydra"   # the blob store keeps no empty directories: the first job's is gone
    printf 'Epoch %s:  50%%|#####     |\r' $((5 + k)) >> "$d/log"
    echo "[hydra] epoch $((5 + k)) done" >> "$d/hydra/stub.log"
    echo "stub epoch $((5 + k))" >> "$(ckpt "$s")"
  done
done
az_done "$HALF-stub"
az_log "stub $HALF: done"
