#!/usr/bin/env bash
# E2.3, E2.4 and E2.5 on one Azure ML node. Started by scripts/azure/entry.sh from the repo root; submit with
#   AZ_SYNC_S=900 scripts/azure/submit.sh zuco families/reading_eeg/azure_zuco.sh
#
# The node starts empty, so this script first sets it up once:
#   envs       core, the Rust `synaptext` CLI, and `setup.sh env E2.3` (families/SETUP.md, the same on any machine):
#              reading_eeg_wang from its lock, the Wang and NeuSpeech clones (both pristine), and the weights
#              facebook/bart-large and t5-large@150ebc2 as pytorch_model.bin (sha256 checked), NLTK punkt and
#              the `evaluate` metric scripts (the Wang env runs offline afterwards). No site profile on
#              Azure (SYNAPTEXT_SITE=azure), so the sources are the official ones: pypi.org, download.pytorch.org,
#              huggingface.co
#   data       ZuCo 1.0 and 2.0 Matlab files: bytes from the HF mirror where sha256 and size equal OSF's (hf_fill.py),
#              then download.sh checks every md5 against the OSF API and fetches task_materials from OSF
#   pickles    preprocess.sh for the four tasks; make_disjoint_split.py for E2.5
# and then runs `synaptext pipeline run pipeline/pipelines/zuco.toml`, which launches every training through
# `synaptext run <id> --gpu <card> --foreground`, as the runners require.
#
# One bench job per card: the 15 jobs (seed x model of each experiment) are handed out over the approved cards in the
# pipeline's order (T5 first) as cards come free. All jobs of an experiment share one run id (--resume, kept in
# $SYNAPTEXT_RUNS/_azure/zuco_run_ids), so each experiment ends as one record; the record is written by a last CPU pass
# (--device cpu --resume, the runners' aggregate stage) once every GPU job has finished, E2.3, then E2.4, then E2.5.
# ZUCO_EXPERIMENTS selects a subset (default "E2.3 E2.4 E2.5").
#
# Preemption: finished stages are marked ($SYNAPTEXT_RUNS/_azure/<stage>.done) and skipped on a restart; the runners skip
# every training and eval pass whose output exists (--resume). A training cut off mid-way starts again from epoch 0
# (upstream has no epoch resume). The pickles and the E2.5 split are kept on the state mount; the raw Matlab files are downloaded again.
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
az_build_bench
[[ -x /usr/bin/time ]] || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq time; }   # preprocess.sh
mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup" "$SYNAPTEXT_RUNS/_downloads" "$SYNAPTEXT_DATA/zuco"
bash "$HERE/setup.sh" env E2.3   # E2.3-E2.5 share the Wang env
source "$HERE/re_env.sh"

# --- data ---------------------------------------------------------------------------------------------------------
for c in zuco1 zuco2; do
  ZUCO_HF_MIRROR=https://huggingface.co "$C" "$HERE/hf_fill.py" "$c" --jobs 16 2>&1 | tail -5
  JOBS=8 bash "$HERE/download.sh" "$c" > "$SYNAPTEXT_RUNS/_downloads/$c.log" 2>&1 || { tail -30 "$SYNAPTEXT_RUNS/_downloads/$c.log"; exit 1; }
  tail -2 "$SYNAPTEXT_RUNS/_downloads/$c.log"
  "$BENCH" fetch "$c" --verify-only | tail -3          # the manifest `synaptext run` gates on
done

# --- pickles and the E2.5 split (kept on the state mount) ---------------------------------------------------------
DER="$SYNAPTEXT_DATA/zuco/derived"; KEEP="$AZ_STATE/derived"
TASKS=(task1-SR task2-NR task3-TSR task2-NR-2.0)
if az_is_done zuco-pickles && [[ -d "$KEEP" ]]; then
  az_log "restoring the pickles and the E2.5 split from the state mount"
  mkdir -p "$DER" && rsync -r "$KEEP/" "$DER/"
  for t in "${TASKS[@]}"; do ( cd "$DER/wang/$t/pickle" && sha256sum -c --quiet "$t-dataset.pickle.sha256" ); done
else
  pids=()
  for t in "${TASKS[@]}"; do
    bash "$HERE/preprocess.sh" "$t" > "$SYNAPTEXT_RUNS/reading_eeg/_setup/preprocess_$t.log" 2>&1 & pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
  tail -n 2 "$SYNAPTEXT_RUNS"/reading_eeg/_setup/preprocess_*.log
  (( rc == 0 )) || { echo "preprocessing failed" >&2; exit 1; }
  bash -c "source '$HERE/re_env.sh' wang && python '$HERE/make_disjoint_split.py' --pickle-root '$RE_DERIVED' --out-root '$DER/wang_disjoint'"
  mkdir -p "$KEEP" && rsync -r --exclude=_home "$DER/" "$KEEP/"       # _home holds only links to the raw files
  az_done zuco-pickles
fi

# --- GPU jobs, then the records (the runners' CPU aggregate stage: re-reads finished outputs, writes the record) ---
"$BENCH" pipeline run pipeline/pipelines/zuco.toml
ls -la "$REPO"/results/reading_eeg/*/ | tail -20
