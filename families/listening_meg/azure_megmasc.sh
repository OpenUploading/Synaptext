# shellcheck shell=bash
# MEG-MASC on an Azure ML node, for the brainmagick step scripts (azure_brainmagick.sh: E4.4; azure_e45.sh: E4.5).
# Sourced after env.sh and scripts/azure/lib.sh, with HERE (this folder), C (the core env's python) and BENCH (the
# synaptext CLI) set. megmasc_data downloads the three OSF projects (ag3kj, h2tzn, u5327; 1,265 files, 107.24 GB, public,
# no login) with `synaptext fetch gwilliams2022`, which checks every file against the OSF API's sha256 and writes the
# manifest the `synaptext run` data gate reads; then writes brainmagick's per-project markers (download/<node> =
# "success", as fetch_megmasc.py writes them), so brainmagick never downloads anything itself.
# MEGMASC_FETCH=ranged uses fetch_megmasc.py instead (16 MiB HTTP ranges over 32 streams, md5 + sha256), for when OSF
# serves single streams too slowly, and then `synaptext fetch --verify-only` for the manifest.
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
megmasc_data() {
  local study="$SYNAPTEXT_DATA/gwilliams2022" dl_log="$SYNAPTEXT_RUNS/_downloads/gwilliams2022.log" n
  mkdir -p "$SYNAPTEXT_RUNS/_downloads" "$study/download"
  if [[ "${MEGMASC_FETCH:-bench}" == ranged ]]; then
    "$C" -I "$HERE/fetch_megmasc.py" --streams 32 > "$dl_log" 2>&1 || { tail -30 "$dl_log"; return 1; }
    tail -3 "$dl_log"
    "$BENCH" fetch gwilliams2022 --verify-only | tail -4
  else
    "$BENCH" fetch gwilliams2022 > "$dl_log" 2>&1 || { tail -30 "$dl_log"; return 1; }   # non-zero unless all ok
    tail -4 "$dl_log"
  fi
  # Every file of the three projects is verified (synaptext fetch fails otherwise): write the markers brainmagick's
  # download_osf reads, as fetch_megmasc.py does once a project is complete.
  for n in ag3kj h2tzn u5327; do printf success > "$study/download/$n"; done   # pipeline/datasets/gwilliams2022.toml
  "$BENCH" list | sed -n '/^Datasets/,$p'
}
