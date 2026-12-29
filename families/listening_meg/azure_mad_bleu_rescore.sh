#!/usr/bin/env bash
# E4.14 (MAD): score the saved test texts of run 20261218T124207Z-mad again, with BLEU-1 as MAD's repeat_result.ipynb
# computes it, and score upstream's own final_result.jsonl the same way (rescore_mad_bleu.py,
# mad_bleu.py). No model runs, no card is used and nothing is trained. The run's state is mounted read-only:
# az-input megmasc-openvocab-mad2
# az-no-sync
# Node setup: the core env; a small env with torch and torchmetrics at the versions of MAD's env
# (lock/listening_meg_whisper.txt); the pinned MAD-MEG2text clone, for final_result.jsonl. The torchmetrics tests, which
# the core env skips, run first in the small env.
#   AZ_TIMEOUT=7200 scripts/azure/submit.sh mad-bleu-rescore-$(git rev-parse --short HEAD) families/listening_meg/azure_mad_bleu_rescore.sh
# The job log shows scores and counts, never a text. entry.sh prints the new record between [record-begin] and
# [record-end] lines at exit; scripts/azure/pull_results.sh <job> writes it into the checkout.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/../.."
STATE="${AZ_IN_megmasc_openvocab_mad2:?the state megmasc-openvocab-mad2 is not mounted}"

az_core_env
ENV="$SYNAPTEXT_ROOT/envs/mad_rescore"
PY="$ENV/bin/python"
[[ -x "$PY" ]] || uv venv -q --python 3.12 "$ENV"
uv pip install -q --python "$PY" --index-url "${PYPI_INDEX:-https://pypi.org/simple}" \
  --extra-index-url "${TORCH_CU121_INDEX:-https://download.pytorch.org/whl/cu121}" --index-strategy unsafe-best-match \
  -c "$HERE/lock/listening_meg_whisper.txt" torch torchmetrics numpy pytest
"$PY" -m pytest -q -rs tests/test_listening_meg_mad_bleu.py

read -r spec dir < <(grep '^NeuSpeech/MAD-MEG2text@' "$HERE/upstream.lock")
MAD="$SYNAPTEXT_ROOT/upstream/$dir"
if [[ ! -d "$MAD/.git" ]]; then git init -q "$MAD"; git -C "$MAD" remote add origin "https://github.com/${spec%@*}.git"; fi
git -C "$MAD" fetch -q --depth 1 origin "${spec#*@}"
git -C "$MAD" checkout -q --detach "${spec#*@}"
az_log "$spec, $(find "$STATE/runs/listening_meg/megmasc_openvocab/mad" -maxdepth 1 -name '*-mad' -printf '%f ')"

"$SYNAPTEXT_ROOT/envs/core/bin/python" -m families.listening_meg.rescore_mad_bleu \
  --state "$STATE" --python "$PY" --final-result "$MAD/final_result.jsonl"
