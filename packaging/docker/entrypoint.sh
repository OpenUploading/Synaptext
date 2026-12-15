#!/usr/bin/env bash
# The images' entrypoint (docs/docker.md). The workspace, $SYNAPTEXT_ROOT, is on the /work volume; the envs the image
# built are under $SYNAPTEXT_IMAGE_ROOT/envs (default /opt/synaptext-root/envs). When the workspace has no envs/ of
# its own, this links the image's into it, then runs synaptext with the container's arguments.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
mkdir -p "$SYNAPTEXT_ROOT"
[[ -e "$SYNAPTEXT_ROOT/envs" ]] || ln -s "${SYNAPTEXT_IMAGE_ROOT:-/opt/synaptext-root}/envs" "$SYNAPTEXT_ROOT/envs"
exec synaptext "$@"
