#!/usr/bin/env bash
# Azure ML step, CPU only: NeuSpeech/EEG-To-Text's own pickle-loading code reads the same files through
# upstream_shim's path map as it did through the patch the measured runs used (tests/test_reading_eeg_neuspeech_paths.py).
# As an extra step of a head in a test batch, after its pytest.sh (which builds the core env):
#   AZ_BATCH_EXTRA=tests/neuspeech_paths_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# It clones NeuSpeech/EEG-To-Text at the commit families/reading_eeg/upstream.lock pins and runs that test file with
# SYNAPTEXT_NEUSPEECH_SRC set, so the tests that need the upstream files run instead of skipping. No GPU, no data:
# the pickles are small fixtures. Exit status: pytest's.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
repo="$SYNAPTEXT_ROOT/repo"
py="$SYNAPTEXT_ROOT/envs/core/bin/python"
[[ -x "$py" ]] || { az_log "neuspeech paths: no core env at $py (run it after pytest.sh)"; exit 1; }
pin="$(awk '$1 ~ /^NeuSpeech\/EEG-To-Text@/ { sub(/^[^@]*@/, "", $1); print $1 }' "$repo/families/reading_eeg/upstream.lock")"
[[ ${#pin} == 40 ]] || { az_log "neuspeech paths: no NeuSpeech pin in upstream.lock"; exit 1; }
src="$SYNAPTEXT_ROOT/neuspeech-paths/NeuSpeech__EEG-To-Text"
rm -rf "$src" && mkdir -p "$src"
git -C "$src" init -q
git -C "$src" fetch -q --depth 1 https://github.com/NeuSpeech/EEG-To-Text "$pin"
git -C "$src" checkout -q --detach FETCH_HEAD
[[ "$(git -C "$src" rev-parse HEAD)" == "$pin" ]] || { az_log "neuspeech paths: fetched $(git -C "$src" rev-parse HEAD), not $pin"; exit 1; }
az_log "neuspeech paths: NeuSpeech/EEG-To-Text at $pin"
cd "$repo"
rc=0
SYNAPTEXT_NEUSPEECH_SRC="$src" "$py" -m pytest -q -rs -p no:cacheprovider tests/test_reading_eeg_neuspeech_paths.py || rc=$?
az_log "neuspeech paths: pytest exit $rc"
exit "$rc"
