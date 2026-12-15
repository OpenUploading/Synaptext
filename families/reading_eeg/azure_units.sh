#!/usr/bin/env bash
# The split manifest of protocol zuco1-srnrtsr-disjoint@1 (dev layer M1a) on one Azure ML node.
# The view is E2.5's: the zuco job's state holds the pickles and the split, disjoint by canonical sentence, that E2.5
# trained on (azure_zuco.sh keeps $SYNAPTEXT_DATA/zuco/derived on it), mounted read-only (submit.sh, entry.sh: nothing is
# restored from it or copied to it; its path comes in as AZ_IN_zuco):
# az-input zuco
# units.py checks every view pickle's sha256 against the E2.5 record before it reads it, so a state that no longer
# holds E2.5's view fails the job instead of describing another split.
#
# Node setup: the core env, the `synaptext` CLI and `setup.sh env E2.5` (the Wang env from its lock, the pristine
# MikeWangWZHL/EEG-To-Text clone at upstream.lock and the facebook/bart-large tokenizer). No data download, no GPU.
# The stage is in pipeline/pipelines/zuco_units.toml. It writes the manifest to $SYNAPTEXT_RUNS/_dev/protocols/, with a
# .built-by file next to it: the commit of the snapshot and the sha256 of units.py. The file leaves the node only
# through the job log. After the pipeline returns, this script prints it there with `units.py --emit`, on every
# attempt, so a preempted job whose stage is already done (entry.sh restores $SYNAPTEXT_RUNS with its _azure/*.done
# markers, and the stage is skipped) still hands the file over. --expect-commit makes it exit 1 instead when the file
# was built by another commit: a state name used by an earlier job restores that job's file and marker, and the gate
# would not run again. So use one state name per commit:
#   AZ_TIMEOUT=3600 scripts/azure/submit.sh zuco-units-$(git rev-parse --short HEAD) families/reading_eeg/azure_units.sh
# Read the file back from the whole log (logs.sh prints its last 40 lines unless given a count); --from-log checks the
# sha256 and size, and prints the commit that built it:
#   scripts/azure/logs.sh <job> 1000000 > <log>
#   python families/reading_eeg/dev/units.py --from-log <log> --out <file>
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"

az_core_env
az_build_bench
bash "$HERE/setup.sh" env E2.5
# What pipeline/zoo/wang_bart/method.toml states about the env (python, torch, the CUDA architectures its kernels cover)
"$SYNAPTEXT_ROOT/envs/reading_eeg_wang/bin/python" -c 'import platform, torch; print("[wang-env]", platform.python_version(), torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())'

export ZUCO_VIEW="${AZ_IN_zuco:?the zuco job state is not mounted}/derived/wang_disjoint"
[[ -d "$ZUCO_VIEW" ]] || { echo "no E2.5 view at $ZUCO_VIEW" >&2; ls "${AZ_IN_zuco}" "${AZ_IN_zuco}/derived" >&2 || true; exit 1; }
"$SYNAPTEXT_ROOT/bin/synaptext" pipeline run pipeline/pipelines/zuco_units.toml
"$SYNAPTEXT_ROOT/envs/reading_eeg_wang/bin/python" families/reading_eeg/dev/units.py \
  --emit "$SYNAPTEXT_RUNS/_dev/protocols/zuco1-srnrtsr-disjoint@1.json" --expect-commit "$(cat "$REPO/COMMIT")"
