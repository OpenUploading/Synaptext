#!/usr/bin/env bash
# A new record of E10.2 (Angrick et al. 2024) with its controls pooled over samples, from the values per session that the
# run's record holds (run_e102.py --rescore; families/intracranial/SPEC.md, the note of 2026-12-28). CPU only: no
# training, no replay, no data. Submit from a clean checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=1800 scripts/azure/submit.sh e102-rescore-<commit> families/intracranial/azure_e102_rescore.sh
# az-no-sync
# entry.sh prints the new record at exit; scripts/azure/pull_results.sh <job> writes it into the checkout.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

az_core_env
"$SYNAPTEXT_ROOT/envs/core/bin/python" -m families.intracranial.run_e102 \
  --rescore results/intracranial/angrick_delayed_synthesis/20261214T112304Z-e102.json
