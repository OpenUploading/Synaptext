#!/usr/bin/env bash
# Azure ML step: every family's documented setup works from what we publish. As an extra step of a head in a test
# batch (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh):
#   AZ_BATCH_EXTRA=tests/families_public_azure.sh AZ_BATCH_EXTRA_S=21600 AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>
# or alone, with the commit's archive:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=28800 scripts/azure/submit.sh families-public-<sha7> tests/families_public_azure.sh
# tests/public_snapshot_azure.sh makes the public repository from the head's own `git archive`, as for
# tests/fresh_user_azure.sh. The files of the head's tree that the export leaves out are listed for the check, and the
# exported copy of tests/families_public.sh then runs every family's setup entry in a clone of it, under `env -i` in a
# new HOME; a step that stops on a missing system package has it installed from its own hint and runs again
# (FAMILIES_PUBLIC_APT=1). A /data link on the node (scripts/azure/entry.sh makes one) is moved aside for the run and put back, so no
# step can lean on it. FAMILIES_PUBLIC_EXPORT_FINDINGS=warn (AZ_PASS="$AZ_PASS_DEFAULT FAMILIES_PUBLIC_EXPORT_FINDINGS")
# goes on with the exported files when the export check fails; FAMILIES_PUBLIC_DATA_MAX_GB (handed the same way) is the
# largest dataset downloaded. Exit status: 2 when the archive is missing, else the export check's, else
# tests/families_public.sh's.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
f="$SYNAPTEXT_ROOT/families-public"
rm -rf "$f" && mkdir -p "$f"
az_log "families public at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"
t0=$(date +%s)

# What a newcomer installs when a step names it (families/lib/workspace.sh prints the apt line): the compiler, and
# pkg-config, which foundation's setup needs and the node lacks.
need_pkgs=()
command -v cc >/dev/null || need_pkgs+=(build-essential)
command -v pkg-config >/dev/null || need_pkgs+=(pkg-config)
if (( ${#need_pkgs[@]} )); then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${need_pkgs[@]}"
fi
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"
else
  export RUSTUP_HOME="$f/rustup" CARGO_HOME="$f/cargo"
  curl -sSf --retry 3 -o "$f/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x "$f/rustup-init"
  "$f/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
fi
uv venv -q "$f/build-venv"
uv pip install -q --python "$f/build-venv/bin/python" "maturin>=1.7,<2"
export PATH="$CARGO_HOME/bin:$f/build-venv/bin:$PATH"
cargo --version && uv --version && git --version && maturin --version
GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || { az_log "families public: gitleaks could not be installed; the export check needs it"; exit 1; }
export GITLEAKS

source "$SYNAPTEXT_ROOT/repo/tests/public_snapshot_azure.sh"
rc=0
public_snapshot "$f" families-public "${FAMILIES_PUBLIC_EXPORT_FINDINGS:-}" || rc=$?
(( rc == 0 )) || exit "$rc"
[[ -f "$f/public/tests/families_public.sh" ]] || { az_log "families public: the export leaves out tests/families_public.sh"; exit 1; }
comm -23 <(git -C "$f/dev" ls-files | sort) <(git -C "$f/public" ls-files | sort) > "$f/left-out.txt"
az_log "families public: the export leaves out $(wc -l < "$f/left-out.txt") files of the tree"

moved=""
if [[ -L /data ]]; then
  moved="/data.moved-by-families-public.$$"
  mv /data "$moved" && az_log "families public: /data (a link) moved aside to $moved"
fi
rc=0
FAMILIES_PUBLIC_APT=1 FAMILIES_PUBLIC_DEV_PATHS="$f/dev:$SYNAPTEXT_ROOT/repo:$moved" \
  bash "$f/public/tests/families_public.sh" "$f/public" "$f/run" "$f/left-out.txt" || rc=$?
if [[ -n "$moved" ]]; then mv "$moved" /data && az_log "families public: /data put back"; fi
az_log "families public: exit $rc in $(( $(date +%s) - t0 )) s"
exit "$rc"
