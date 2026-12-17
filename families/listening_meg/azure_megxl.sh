#!/usr/bin/env bash
# E4.3 (MEG-XL word retrieval on LibriBrain, 3 seeds) on an Azure ML node. Started by
# scripts/azure/entry.sh from the repo root; submit with
#   AZ_SYNC_S=900 scripts/azure/submit.sh megxl families/listening_meg/azure_megxl.sh
# Needs run_megxl.py's seed-level resume (--resume, one --seeds per invocation, the CPU aggregate pass).
#
# Node setup (rebuilt on every node: none of it is run state) stays here: core env, the `synaptext` CLI, `synaptext fetch
# libribrain` (186 files from HF pnpl/LibriBrain at the pinned commit), `setup.sh env E4.3`: the MEG-XL env, the MEG-XL
# clone and patch, the MEG-XL and T5-large weights; `setup.sh prepare E4.3`: the serialized/ links and
# meg_sensors_information.json (families/SETUP.md, the same on any machine). The stages run as `synaptext pipeline run
# pipeline/pipelines/megxl.toml`, each marked when finished and skipped when the job restarts after a
# preemption:
#   e43-prepare  run_megxl --stage prepare --device cpu: upstream with zero epochs fills the preprocessing cache
#                (0.1-40 Hz, 50 Hz) and the T5 embedding cache under $SYNAPTEXT_RUNS, which the state mount keeps. No model
#                is trained.
#   e43-seed<s>  one seed per card, all three under one run id ($SYNAPTEXT_RUNS/_azure/e43_run_id), 60 s apart:
#                  synaptext run E4.3 --gpu <k> --foreground -- --seeds <s> --resume <run_id> [$E43_EXTRA]
#                On one shared card the three seeds would run one after another; the node has 8 cards of
#                its own. Same seeds (42, 43, 44), same split, same metric. A seed cut off by a preemption continues
#                from upstream's own checkpoint_latest.pt (written after every epoch); run_megxl.py records that as a
#                deviation (the RNG stream restarts).
#   e43          the CPU aggregate pass: trains nothing, reads the three finished seeds, writes the one record. Once it
#                is marked, none of the stages above runs again.
#
# E43_EXTRA: extra run_megxl arguments for the three seeds and the aggregate, e.g. E43_EXTRA=--grad-ckpt (upstream's
# gradient checkpointing: less memory) if a seed runs out of the card's 80 GiB. Unset: the experiment as registered.
# The 13% column: E43_EXTRA="--train-pct 0.13" under a submit name of its own, so its run id and markers stay apart
# from the 100% run's state:
#   AZ_SYNC_S=900 E43_EXTRA="--train-pct 0.13" scripts/azure/submit.sh megxl-13 families/listening_meg/azure_megxl.sh
# Before the pipeline, megxl_resume_check (azure_megxl_resume.sh) prints where each seed of a restored run
# continues ("pct1_seed42: resuming from checkpoint_latest.pt (epoch N of 50 done, patience p/10)").
# E43_REQUIRE_RESUME=1: a resubmission that must continue the epoch checkpoints of its run: the job stops before any
# seed starts unless the run id, the prepare marker and, for every unfinished seed, a checkpoint it can resume from
# were restored, and the seeds run with --resume-only (added to E43_EXTRA).
# E43_BACKUPS: a folder of verified backups of the seeds' resume files (megxl_backup.py, azure_megxl_backup.sh). Before
# the plan, a seed whose restored checkpoint does not load, or is older than its newest verified backup, gets the
# backup's files ("pct1_seed43: restored from backup <stamp> (epoch k of 50 done, ...)", also in its attempts.jsonl).
#
# E4.10, the memory probe (argument `probe`): the same node setup, then `synaptext pipeline run
# pipeline/pipelines/megxl_probe.toml`: E4.3's prepare stage, then `synaptext run E4.10` on one card (the smoke run with
# gradient checkpointing, the allocator capped at 25,600 MiB), which writes a smoke-tagged record with the training
# peak. Submit under a name of its own:
#   AZ_SYNC_S=900 AZ_TIMEOUT=21600 AZ_CLUSTER=a100x8-lp \
#     scripts/azure/submit.sh e410-memory-probe families/listening_meg/azure_megxl.sh probe
# Time: the probe about 30 min (an estimate, docs/experiments.md E4.10); the setup (LibriBrain's 59.7 GB, the prepare
# stage) as in E4.3's jobs. AZ_TIMEOUT=21600 (6 h) is a ceiling, not an estimate.
# az-progress listening_meg/megxl_word_retrieval/*/pct*_seed*
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
cd "$REPO"

az_core_env
az_build_bench
command -v aria2c >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq aria2; }   # hf_fetch.py
"$BENCH" fetch libribrain | tail -5
# No site profile on Azure (SYNAPTEXT_SITE=azure): pypi.org, download.pytorch.org, huggingface.co, uv's own Python builds.
bash "$HERE/setup.sh" env E4.3
bash "$HERE/setup.sh" prepare E4.3   # serialized/SherlockN links (the MEG-XL loader's spelling), make_sensor_info.py

case "${1:-}" in
  "") # shellcheck source=families/listening_meg/azure_megxl_resume.sh
      source "$HERE/azure_megxl_resume.sh"
      megxl_resume_check
      "$BENCH" pipeline run pipeline/pipelines/megxl.toml ;;
  probe) [[ -z "${E43_EXTRA:-}" ]] || { echo "probe: E43_EXTRA is for E4.3's seeds; unset it" >&2; exit 1; }
         "$BENCH" pipeline run pipeline/pipelines/megxl_probe.toml ;;
  *) echo "unknown argument ${1}: none, or probe" >&2; exit 1 ;;
esac
ls -la "$REPO/results/listening_meg/megxl_word_retrieval/"
