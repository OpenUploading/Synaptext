#!/usr/bin/env bash
# X4's equivalence check on one Azure ML node (docs/views.md). Re-adds three LibriBrain runs through
# `synaptext data add`, builds `libribrain_speech`'s view of them with `synaptext dev setup`, and compares the view's
# manifest with E4.1's (pipeline/protocols/splits/libribrain-speech-ses12@1.json). Submit from a clean checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=5400 scripts/azure/submit.sh x4-equivalence families/listening_meg/azure_x4_equivalence.sh
#
# Node setup, as for the M4a manifest job: the core env (with h5py, for the H5 reader), the Rust `synaptext` CLI,
# `setup.sh env E4.1` (the pnpl env and the patched upstream trees) and `synaptext fetch libribrain`.
#
# The card's [data] was job-local for the first run (maroon_boniato_qbrkknvqwj, which passed): it was appended to
# zoo/libribrain_speech/method.toml (now pipeline/zoo/) in that node's copy only. The card now has it, so nothing is appended; the
# block is printed to the log either way. CPU only: no model is fitted.
#
# Preemption: setup steps are idempotent and the pipeline skips marked stages.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BENCH="$SYNAPTEXT_ROOT/bin/synaptext"
export SYNAPTEXT_BIN="$BENCH"
cd "$REPO"

az_core_env
uv pip install -q --python "$SYNAPTEXT_ROOT/envs/core/bin/python" h5py
az_build_bench
bash "$HERE/setup.sh" env E4.1
"$BENCH" fetch libribrain | tail -5
"$BENCH" list | sed -n '/^Datasets/,$p'

CARD=pipeline/zoo/libribrain_speech/method.toml
if ! grep -q '^\[data\]' "$CARD"; then
  cat >> "$CARD" <<'TOML'

[data]   # job-local (azure_x4_equivalence.sh): not in the repository's card until this check passes
accepts = [{ modality = "meg", task = "speech" }]
view_builder = "families.listening_meg.dev.views:libribrain_h5"
view_builder_version = 1
manifest_builder = "families.listening_meg.dev.views:manifest"
TOML
fi
echo "job-local card [data]:"; sed -n '/^\[data\]/,$p' "$CARD"
"$BENCH" check | tail -1

"$BENCH" pipeline check pipeline/pipelines/x4_equivalence.toml
"$BENCH" pipeline run pipeline/pipelines/x4_equivalence.toml
