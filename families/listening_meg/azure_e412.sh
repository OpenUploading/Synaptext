#!/usr/bin/env bash
# E4.12 (MEG-XL synthetic-input timing control and SimpleB2T's independent decoder, families/listening_meg/SPEC.md
# "E4.12") on an Azure ML node. Started by scripts/azure/entry.sh from the repo root. The run was approved on
# 2026-12-16 by the repository owner (issue OpenUploading/Synaptext#27): one a100x8-lp node, 28-45 node-hours (an
# estimate; SPEC "E4.12", Cost), submitted only after `precheck` below passes.
#
#   no argument  the experiment. Submit (after the lock below is committed) with
#                  AZ_SYNC_S=900 AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=259200 AZ_PASS="AZ_SYNC_S E412_EXTRA" \
#                    scripts/azure/submit.sh e412 families/listening_meg/azure_e412.sh
#   lock         CPU only, minutes: resolves lock/listening_meg_sb2t.in (`setup.sh lock E4.12`) and prints the
#                lock file into the job log, to be reviewed and committed before the experiment runs. Submit under a
#                name of its own (e412-lock); it reads no data.
#   check        no GPU work: builds the CLI, prints `synaptext pipeline check` of the pipeline and `synaptext check`.
#   precheck     CPU work only (on a100x8-lp: the workspace policy admits only the GPU clusters; no GPU is used), the three steps before the experiment, in one job (name e412-precheck):
#                  1. resolves lock/listening_meg_sb2t.in (`setup.sh lock E4.12`) and prints the lock, to commit;
#                  2. builds both envs from scratch (`setup.sh env E4.12`: E4.3's MEG-XL env under the current patch
#                     series, which now holds megxl_02_synthetic_input, default off; the sb2t env from that lock),
#                     with their import checks;
#                  3. sb2t_channel_check.py: SimpleB2T's positions.npy against the channel order of two LibriBrain
#                     serialised H5 files at the pinned revision (the two smallest, from different Sherlock folders).
#                Any failure fails the job; the experiment is not submitted unless all three pass.
#
# Node setup (rebuilt on every node) stays here: core env, the `synaptext` CLI, `synaptext fetch libribrain`,
# `setup.sh env E4.12` (E4.3's MEG-XL env with the patch series, which now holds megxl_02_synthetic_input, the
# SimpleB2T clone and envs/listening_meg_sb2t) and `setup.sh prepare E4.12` (E4.3's: serialized/ links and
# meg_sensors_information.json). E4.3's run state (state folder megxl) is mounted read-only for the real-MEG condition,
# which re-scores E4.3's saved predictions (# az-input). The stages are `synaptext pipeline run
# pipeline/pipelines/e412.toml`, each marked when finished and skipped when the job restarts after a preemption.
# E412_EXTRA: extra run_e412 arguments for the six MEG-XL trainings (e.g. --grad-ckpt).
# az-input megxl
# az-progress listening_meg/megxl_synthetic_control/*/*_seed*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"

case "${1:-}" in
  lock)
    bash "$HERE/setup.sh" lock E4.12
    az_log "lock/listening_meg_sb2t.txt:"
    cat "$HERE/lock/listening_meg_sb2t.txt"
    exit 0 ;;
  precheck)
    az_core_env
    command -v aria2c >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2; }   # hf_fetch.py
    bash "$HERE/setup.sh" lock E4.12
    az_log "lock/listening_meg_sb2t.txt (sha256 $(sha256sum "$HERE/lock/listening_meg_sb2t.txt" | cut -c1-16)):"
    cat "$HERE/lock/listening_meg_sb2t.txt"
    az_log "patch series: $(grep -v '^#' "$HERE/patches/series" | tr '\n' ' ')"
    bash "$HERE/setup.sh" env E4.12
    bash "$HERE/setup.sh" env E4.12 --check
    az_log "envs built: listening_meg_xl (patch series above) and listening_meg_sb2t"
    CHK="$SYNAPTEXT_ROOT/envs/e412_channel_check"
    uv venv -q --python 3.10 "$CHK"
    uv pip install -q --python "$CHK/bin/python" numpy h5py mne "huggingface_hub<1"
    REV="$(sed -n 's/^revision = "\(.*\)"$/\1/p' pipeline/datasets/libribrain.toml | head -1)"
    H5DIR="$SYNAPTEXT_ROOT/e412_channel_check"
    "$CHK/bin/python" -I - "$REV" "$H5DIR" > "$H5DIR.list" <<'PY'
import sys
from huggingface_hub import HfApi, hf_hub_download
rev, out = sys.argv[1], sys.argv[2]
files = [f for f in HfApi().list_repo_tree("pnpl/LibriBrain", repo_type="dataset", revision=rev, recursive=True,
                                           expand=True)
         if getattr(f, "size", None) and "/derivatives/serialised/" in f.path and f.path.endswith(".h5")]
picked, seen = [], set()
for f in sorted(files, key=lambda f: f.size):
    folder = f.path.split("/")[0]
    if folder not in seen:
        seen.add(folder); picked.append(f)
    if len(picked) == 2:
        break
for f in picked:
    print(hf_hub_download("pnpl/LibriBrain", f.path, repo_type="dataset", revision=rev, local_dir=out))
PY
    az_log "H5 files: $(tr '\n' ' ' < "$H5DIR.list")"
    "$CHK/bin/python" -I "$HERE/sb2t_channel_check.py" \
      --positions "$SYNAPTEXT_ROOT/upstream/neural-processing-lab__SimpleB2T/simpleb2t/assets/positions.npy" \
      --h5 $(cat "$H5DIR.list")
    az_log "precheck passed: lock printed above, both envs built, channel order matches"
    exit 0 ;;
  check)
    az_core_env
    az_build_bench
    "$BENCH" pipeline check pipeline/pipelines/e412.toml
    "$BENCH" check
    exit 0 ;;
  "") ;;
  *) echo "unknown argument ${1}: none, lock, precheck or check" >&2; exit 1 ;;
esac

[[ -f "$HERE/lock/listening_meg_sb2t.txt" ]] || {
  echo "lock/listening_meg_sb2t.txt is not committed: submit this script with the argument lock first, review the" \
       "lock it prints and commit it" >&2; exit 1; }
SRC="${AZ_IN_megxl:?the state of megxl (E4.3) is not mounted}/runs"
R43="$(sed -n 's/^R43=//p' "$SRC/_azure/e43_run_id" 2>/dev/null || true)"
[[ "$R43" == 20261208T233757Z-megxl ]] || { echo "E4.3's state names run '$R43', not 20261208T233757Z-megxl" >&2; exit 1; }
export E43_RUN="$SRC/listening_meg/megxl_word_retrieval/$R43"
az_log "E4.3 run $R43: $(find "$E43_RUN" -maxdepth 1 -type d -name 'pct1_seed*' -printf '%f ' 2>/dev/null)"

az_core_env
az_build_bench
command -v aria2c >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2; }   # hf_fetch.py
"$BENCH" fetch libribrain | tail -5
bash "$HERE/setup.sh" env E4.12
bash "$HERE/setup.sh" prepare E4.12
"$BENCH" pipeline run pipeline/pipelines/e412.toml
ls -la "$REPO/results/listening_meg/megxl_synthetic_control/"
