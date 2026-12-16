#!/usr/bin/env bash
# Intracranial (ECoG/sEEG) data on one Azure ML node: downloads and verifies the family's open datasets
# (families/intracranial/SPEC.md). Nothing is trained; E10.1's lock and env are azure_e101_check.sh's. The first run,
# funny_heart_2xr4ypd94s on 4cf34ef, also resolved a lock without torch, since replaced. Submit from a clean, pushed
# checkout with
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=21600 scripts/azure/submit.sh intracranial-data-<commit> families/intracranial/azure_data.sh
# and, for the Brain Treebank (about 145 GB) as well, INTRACRANIAL_BTB=1 passed with AZ_PASS="INTRACRANIAL_BTB".
#
#   data   `setup.sh data` for verwoert2022 (OSF nrgx6, 2.8 GB), angrick2024 (OSF 49rt7, about 4.1 GB) and
#          chen2024_hb02 (Mendeley, 1.2 GB): `synaptext fetch` checks every file against the host's sha256 or md5 and
#          fails otherwise. With INTRACRANIAL_BTB=1 also braintreebank, whose host lists no checksums: the sha256 and
#          size of each of its files are printed between [intracranial-sha256-begin] and [intracranial-sha256-end],
#          to be pinned in pipeline/datasets/braintreebank.toml.
# The datasets stay on the node's disk; each later experiment job downloads and verifies them again.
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
mkdir -p "$SYNAPTEXT_RUNS/_downloads"
export SYNAPTEXT_YES=1

rc=0
fetch_one() {   # dataset: setup.sh data, timed, with its size on disk
  local ds="$1" t0; t0=$(date +%s)
  if bash "$HERE/setup.sh" data "$ds"; then
    az_log "intracranial: $ds verified, $(du -sb "$SYNAPTEXT_DATA/$ds" | cut -f1) bytes, $(( $(date +%s) - t0 )) s"
  else
    az_log "intracranial: $ds FAILED after $(( $(date +%s) - t0 )) s"; rc=1
  fi
}
for ds in verwoert2022 angrick2024 chen2024_hb02; do fetch_one "$ds"; done

if [[ "${INTRACRANIAL_BTB:-}" == 1 ]]; then
  fetch_one braintreebank
  if [[ -d "$SYNAPTEXT_DATA/braintreebank/download" ]]; then
    echo "[intracranial-sha256-begin]"
    (cd "$SYNAPTEXT_DATA/braintreebank/download" && find . -type f -printf '%P\n' | LC_ALL=C sort \
      | while read -r f; do printf '%s %s %s\n' "$(sha256sum < "$f" | cut -c1-64)" "$(stat -c %s "$f")" "$f"; done)
    echo "[intracranial-sha256-end]"
  fi
fi
"$BENCH" list | sed -n '/^Datasets/,$p'
az_log "intracranial: exit $rc"
exit "$rc"
