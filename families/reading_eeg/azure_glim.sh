#!/usr/bin/env bash
# GLIM on one Azure ML node: E2.1 (official checkpoint, test only), then E2.6 (trained from scratch with upstream
# train.py on all eight cards, then tested as E2.1). Started by scripts/azure/entry.sh from the repo root; submit
# from main with
#   AZ_CLUSTER=a100x8-lp-sglo AZ_SYNC_S=900 AZ_TIMEOUT=86400 scripts/azure/submit.sh glim families/reading_eeg/azure_glim.sh
# Low-priority clusters only for E2.6. The job name `glim` carries the state: a later job of that
# name restores the preprocessed data, the run ids and the finished stages from the state mount, so E2.1 (done on
# 2026-12-10) is skipped and E2.6 resumes from its newest checkpoint after a preemption.
#
# The node starts empty, so this script first builds what E2.1 needs:
#   tests    tests/test_reading_eeg_glim.py (E2.1 and E2.6) must pass (the job stops otherwise); the whole suite is printed
#   envs     core, the Rust `synaptext` CLI, and `setup.sh env E2.1` (families/SETUP.md, the same on any machine):
#            reading_eeg_glim from its lock and the GLIM clone at upstream.lock
#   weights  also by `setup.sh env E2.1`: google/flan-t5-large @ 0613663 and sentence-transformers/all-MiniLM-L6-v2
#            @ 1110a24 (glim_scores.py's embedding model), every file checked against the hub at that commit and
#            model.safetensors against the sha256 in setup.sh; the GLIM checkpoint from figshare (size and md5 as
#            figshare publishes them, and the sha256 that run_e21.py checks again). No site profile on Azure
#            (SYNAPTEXT_SITE=azure), so the sources are the official ones: pypi.org, huggingface.co
#   data     ZuCo 1.0 and 2.0 Matlab files, all five task folders (about 97 GB): bytes from the HF mirror where sha256
#            and size equal OSF's (hf_fill.py), then download.sh checks every md5 against the OSF API
#   prep     glim_prep.py: GLIM's STEP3 + STEP4 notebooks executed unmodified, counts checked against upstream's
# and then runs `synaptext run E2.1 --gpu 0 --foreground` (the four test passes, the scoring, the record) and
# `synaptext run E2.6 --gpu 0 ... --gpu 7 --foreground` (train.py, then the same test passes and scoring, the record).
#
# Preemption: finished stages are marked (az_stage) and skipped on a restart; the preprocessed files are kept on the
# state mount (derived_glim/), so a restarted job does not repeat the download and the notebooks once prep is done;
# E2.6's checkpoints (every 10 epochs) go back to the mount with the run state every AZ_SYNC_S seconds.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"

# --- envs and weights (rebuilt on every node) ---------------------------------------------------------------------
az_core_env
uv pip install -q --python "$C" h5py                 # as scripts/azure/pytest.sh: some families' tests read HDF5
# Unit tests of this commit, before any download: the GLIM tests must pass; the whole suite is run and reported.
az_log "pytest at $(cat COMMIT 2>/dev/null || git rev-parse --short HEAD)"
"$C" -m pytest -q -rs -p no:cacheprovider tests/test_reading_eeg_glim.py || { az_log "GLIM unit tests failed"; exit 1; }
"$C" -m pytest -q -p no:cacheprovider tests 2>&1 | tail -15 || true
az_build_bench
mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup" "$SYNAPTEXT_RUNS/_downloads" "$SYNAPTEXT_DATA/zuco"
bash "$HERE/setup.sh" env E2.1   # the GLIM env and clone, flan-t5-large, MiniLM and the official checkpoint
source "$HERE/re_env.sh"

# --- data and preprocessing (kept on the state mount once done) ------------------------------------------------------
GD="$SYNAPTEXT_DATA/zuco/derived/glim"; KEEP="$AZ_STATE/derived_glim"; MAN="$SYNAPTEXT_DATA/_manifests"
if az_is_done glim-prep && [[ -f "$KEEP/counts.json" ]]; then
  # The raw Matlab files are not kept (97 GB); E2.1 and E2.6 read only the preprocessed files. `synaptext run` gates on the
  # dataset manifests, so the manifests written when the raw files were md5-checked are restored with them.
  az_log "restoring the GLIM preprocessing and the ZuCo manifests from the state mount"
  mkdir -p "$GD" "$MAN" && rsync -r --exclude=_manifests "$KEEP/" "$GD/" && cp "$KEEP/_manifests/"zuco{1,2}.tsv "$MAN/"
else
  for c in zuco1 zuco2; do
    ZUCO_HF_MIRROR=https://huggingface.co "$C" "$HERE/hf_fill.py" "$c" --jobs 16 2>&1 | tail -5
    JOBS=8 bash "$HERE/download.sh" "$c" > "$SYNAPTEXT_RUNS/_downloads/$c.log" 2>&1 || { tail -30 "$SYNAPTEXT_RUNS/_downloads/$c.log"; exit 1; }
    tail -2 "$SYNAPTEXT_RUNS/_downloads/$c.log"
    "$BENCH" fetch "$c" --verify-only | tail -3          # the manifest `synaptext run` gates on
  done
  PL="$SYNAPTEXT_RUNS/reading_eeg/_setup/glim_prep.log"
  bash -c "source '$HERE/re_env.sh' glim && python -u '$HERE/glim_prep.py' --zuco-root '$SYNAPTEXT_DATA/zuco' --out '$GD' \
    --src \"\$RE_GLIM_SRC\"" > "$PL" 2>&1 || { tail -40 "$PL"; echo "glim_prep failed" >&2; exit 1; }
  tail -5 "$PL"
  mkdir -p "$KEEP/_manifests" && rsync -r --exclude=work "$GD/" "$KEEP/" && cp "$MAN/"zuco{1,2}.tsv "$KEEP/_manifests/"
  az_done glim-prep
fi
cat "$GD/counts.json" | head -40

# Smoke checkpoints are never read by E2.6 (a smoke run id ends in -smoke, so its folder differs, and resume reads only
# the run's own ledger), and they are not kept: removed on the node and on the state mount, which the job's copy-back
# never deletes from. Logs, ledger, resume history and smoke.json stay.
drop_smoke_checkpoints() {
  local d rel
  for d in "$SYNAPTEXT_RUNS"/reading_eeg/glim_e26/*-e26-smoke "$AZ_STATE"/runs/reading_eeg/glim_e26/*-e26-smoke; do
    [[ -d "$d/train_logs-checkpoints" ]] || continue
    rm -rf "$d/train_logs-checkpoints"; az_log "removed smoke checkpoints: $d/train_logs-checkpoints"
  done
}

# --- E2.6 smoke test (GLIM_SMOKE=1, passed with AZ_PASS="AZ_SYNC_S GLIM_SMOKE") -----------------------------------
# Two epochs on the eight cards, stopped after epoch 0 and resumed into epoch 1, then one EEG test pass: the DDP launch,
# the logger, the full validation, checkpointing, the ledger and resume, before the 7-9 h run. No record; nothing else
# runs. The smoke's checkpoints are removed once it has passed.
if [[ "${GLIM_SMOKE:-}" == 1 ]]; then
  SC="$(cat COMMIT 2>/dev/null || git rev-parse --short HEAD)"
  az_stage "glim-e26-smoke-$SC" "$BENCH" run E2.6 --gpu 0 --gpu 1 --gpu 2 --gpu 3 --gpu 4 --gpu 5 --gpu 6 --gpu 7 \
    --foreground -- --device cuda --smoke
  cat "$(ls -td "$SYNAPTEXT_RUNS"/reading_eeg/glim_e26/*-e26-smoke | head -1)/smoke.json"
  drop_smoke_checkpoints
  sleep 120; drop_smoke_checkpoints    # again, after a state copy that was running at the first removal
  exit 0
fi

# --- E2.1, then E2.6 ----------------------------------------------------------------------------------------------
# One run id per experiment, kept with the run state: a restarted job resumes the same runs.
IDS="$SYNAPTEXT_RUNS/_azure/glim_run_ids"
mkdir -p "$(dirname "$IDS")"; touch "$IDS"
grep -q '^R21=' "$IDS" || echo "R21=$(date -u +%Y%m%dT%H%M%SZ)-e21" >> "$IDS"
grep -q '^R26=' "$IDS" || echo "R26=$(date -u +%Y%m%dT%H%M%SZ)-e26" >> "$IDS"
source "$IDS"; az_log "run ids: $(tr '\n' ' ' < "$IDS")"
az_stage glim-e21 "$BENCH" run E2.1 --gpu 0 --foreground -- --device cuda --resume "$R21"
ls -la "$REPO"/results/reading_eeg/glim_e21/ 2>/dev/null || true
# E2.6 trains on all eight cards (train.py: devices = [0..7]); a restart resumes from the newest checkpoint that this
# run's own ledger lists (run id $R26, never a smoke run's).
case "$R26" in *-smoke) az_log "refusing: E2.6 run id $R26 is a smoke run's"; exit 1;; esac
drop_smoke_checkpoints
az_log "E2.6 run $R26, ledger so far: $(cat "$SYNAPTEXT_RUNS/reading_eeg/glim_e26/$R26/train_logs/checkpoint_ledger.jsonl" 2>/dev/null | wc -l) checkpoints"
az_stage glim-e26 "$BENCH" run E2.6 --gpu 0 --gpu 1 --gpu 2 --gpu 3 --gpu 4 --gpu 5 --gpu 6 --gpu 7 --foreground \
  -- --device cuda --resume "$R26"
ls -la "$REPO"/results/reading_eeg/glim_e26/ 2>/dev/null || true
