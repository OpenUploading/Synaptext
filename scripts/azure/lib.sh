# shellcheck shell=bash
# Helpers for the step scripts that scripts/azure/entry.sh starts on an Azure ML node. Source it after
# $SYNAPTEXT_ROOT/env.sh (entry.sh writes it). The helpers in the last section are for the submitting machine instead
# (submit.sh, submit_batch.sh; bash 3.2, as macOS ships it).

for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
az_log()     { printf '[azure %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
# az_dev_only PATH...: a step that needs a file of the development repository (the exporter, which the public
# release leaves out, or a family's patches) calls this first, with the paths relative to the repository root. Where
# one is missing, the step stops with exit 77 (the "skipped" status of automake's test harness) and says why.
az_dev_only() {
  local p
  for p in "$@"; do
    [[ -e "$SYNAPTEXT_ROOT/repo/$p" ]] && continue
    az_log "${0##*/}: skipped: development repository only: it needs $p, which the public release does not hold"
    exit 77
  done
}
az_done()    { mkdir -p "$SYNAPTEXT_RUNS/_azure" && date -u +%FT%TZ > "$SYNAPTEXT_RUNS/_azure/$1.done"; }
az_is_done() { [[ -f "$SYNAPTEXT_RUNS/_azure/$1.done" ]]; }

# az_gitleaks: install the pinned gitleaks release once (checked against its sha256) and print its path; print nothing
# when it could not be installed. For tests/test_gitleaks.py and the public-snapshot check.
az_gitleaks() {
  local version=8.30.1 sha256=551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb d
  local exe="$SYNAPTEXT_ROOT/tools/gitleaks-$version/gitleaks"
  if [[ ! -x "$exe" ]]; then
    d="$(mktemp -d)"
    curl -fsSL -o "$d/gitleaks.tar.gz" \
      "https://github.com/gitleaks/gitleaks/releases/download/v$version/gitleaks_${version}_linux_x64.tar.gz" &&
      echo "$sha256  $d/gitleaks.tar.gz" | sha256sum -c --quiet - && tar -xzf "$d/gitleaks.tar.gz" -C "$d" &&
      install -D -m 755 "$d/gitleaks" "$exe" >&2 || az_log "gitleaks $version not installed" >&2
    rm -rf "$d"
  fi
  [[ -x "$exe" ]] && echo "$exe"
  return 0
}

# az_stage <name> <command...>: run the command once. The marker is written only after it exited 0; a restart of the
# job after a preemption skips a marked stage (entry.sh restores the markers with the run state). `synaptext pipeline run`
# (crates/bench-cli/README.md) writes and reads the same markers; multi-stage runs belong in a pipeline file.
az_stage() {
  local m="$1"; shift
  if az_is_done "$m"; then az_log "skip $m (done in an earlier attempt)"; return 0; fi
  az_log "start $m"
  "$@" || {                                 # explicit: errexit is off inside `f || ...`
    local rc=$? l
    az_log "FAILED $m (exit $rc)"
    # Most run scripts keep their output in a log under $SYNAPTEXT_RUNS, which cannot be read from outside while the job
    # runs: show the end of every log written in the last two minutes.
    while IFS= read -r l; do
      echo "----- $m: last lines of $l"; tail -n 40 "$l" | cut -c1-400
    done < <(find "$SYNAPTEXT_RUNS" -type f \( -name log -o -name '*.log' \) -mmin -2 2>/dev/null | head -n 4)
    return "$rc"
  }
  az_done "$m"; az_log "done $m"
}

# The core env ($SYNAPTEXT_ROOT/envs/core): the interpreter of the run modules that start a family env as a child, of the
# download helpers and of `synaptext run`: Python 3.10 with the packages below; it has no lock file.
az_core_env() {
  local py="$SYNAPTEXT_ROOT/envs/core/bin/python"
  [[ -x "$py" ]] || uv venv -q --python 3.10 "$SYNAPTEXT_ROOT/envs/core"
  uv pip install -q --python "$py" numpy scipy scikit-learn mne pyriemann joblib pandas tomli pytest "huggingface_hub<1"
  "$py" -V
}

# The Rust `synaptext` CLI ($SYNAPTEXT_ROOT/bin/synaptext), built by scripts/build_bench.sh from the official Rust servers.
az_build_bench() {
  [[ -x "$SYNAPTEXT_ROOT/bin/synaptext" ]] && return 0
  az_rust_toolchain build
}
# az_rust_toolchain [build]: the C compiler and the Rust toolchain only; with `build`, the CLI too. pytest_batch.sh
# installs them once, before the heads it tests build at the same time.
az_rust_toolchain() {
  command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
  local only=--toolchain-only; [[ "${1:-}" == build ]] && only=""
  RUSTUP_DIST_SERVER=https://static.rust-lang.org RUSTUP_UPDATE_ROOT=https://static.rust-lang.org/rustup \
    bash "$SYNAPTEXT_ROOT/repo/scripts/build_bench.sh" $only
}

# az_identity_python: the interpreter of a small env ($SYNAPTEXT_ROOT/envs/azure_identity) with the Azure SDK parts
# scripts/azure/job_identity.py needs, built once. Prints its path.
az_identity_python() {
  local py="$SYNAPTEXT_ROOT/envs/azure_identity/bin/python"
  if [[ ! -x "$py" ]]; then
    uv venv -q --python 3.10 "$SYNAPTEXT_ROOT/envs/azure_identity" >&2
    uv pip install -q --python "$py" "azure-ai-ml>=1.12,<2" "azure-identity>=1.15,<2" "azure-keyvault-secrets>=4.7,<5" >&2
  fi
  echo "$py"
}

# ---- Submitting a job: on the submitting machine, from the repository root (submit.sh, submit_batch.sh) ----

AZ_ENVIRONMENT="azureml://registries/azureml/environments/acpt-pytorch-2.8-cuda12.6/labels/latest"
AZ_PASS_DEFAULT="AZ_SYNC_S E53_SUBJECTS E53_PEAK_MIB ZUCO_EXPERIMENTS LIBRIBRAIN_EXPERIMENTS MEGMASC_FETCH E43_EXTRA"

az_require_clean() {
  [[ -z "$(git status --porcelain)" ]] || { echo "working tree is dirty: commit first (the job runs HEAD)" >&2; exit 2; }
}

# az_snapshot <rev> <dir>: the tree of <rev> (`git archive`) in <dir>, plus a COMMIT file with its short id, which
# synaptext/records.py reads when there is no .git.
az_snapshot() {
  mkdir -p "$2"
  git archive "$1" | tar -x -C "$2"
  git rev-parse --short "$1" > "$2/COMMIT"
}

# Where a job's state and records live on the workspace blob store: <prefix>/<job name>/ for the state, and the same
# path with records/ in place of state/ for the records. The state written before the Synaptext rename was copied
# here from the older prefix (scripts/azure/copy_state.sh); the older prefix stays, read-only, and a job can still
# be pointed at it with SYNAPTEXT_STATE_PREFIX=<older prefix>/state. The one place the prefix is named.
SYNAPTEXT_STATE_PREFIX="${SYNAPTEXT_STATE_PREFIX:-synaptext/state}"
# az_blob <path>: the datastore URI of <path> on the workspace blob store.
az_blob() { printf 'azureml://datastores/workspaceblobstore/paths/%s/' "$1"; }
# az_state_path <job name> / az_records_path <job name>: a job's folders, relative to the blob store.
az_state_path()   { printf '%s/%s' "$SYNAPTEXT_STATE_PREFIX" "$1"; }
az_records_path() { printf '%s/records/%s' "${SYNAPTEXT_STATE_PREFIX%/state}" "$1"; }

# az_job_yaml <stage> <name> <commit> <description> <step and args> [inputs] [extra outputs] [command variables]:
# write <stage>/job.yml, a command job that runs `entry.sh <state mount> <step and args>` on the code in <stage>/code,
# with the state and records outputs of <name>, on $AZ_CLUSTER. The variables that AZ_PASS names (default
# AZ_PASS_DEFAULT) and that are set here are handed to the job, in clear text in the job file, which anyone who may
# read the workspace's jobs can see: a name that looks like a credential (a token, secret, password, key, or the
# Dryad client id) is refused, and nothing is written.
az_job_yaml() {
  local stage="$1" name="$2" commit="$3" desc="$4" step="$5" xins="${6:-}" xouts="${7:-}" pre="${8:-}" q="'" v envs=""
  # The description is a single-quoted YAML scalar: printf %q writes backslashes (`a\|b`), which a double-quoted one
  # would read as escapes and refuse. Inside single quotes only a quote needs doubling.
  desc="${desc//$q/$q$q}"
  for v in ${AZ_PASS:-$AZ_PASS_DEFAULT}; do
    case "$(printf '%s' "$v" | tr '[:lower:]' '[:upper:]')" in   # no ${v^^}: the Mac's bash is 3.2
      *TOKEN*|*SECRET*|*PASSWORD*|*PASSWD*|*_KEY|*APIKEY*|*CREDENTIAL*|DRYAD_ID)
        echo "AZ_PASS: $v looks like a credential; the job file would carry it in clear text. Not submitted" >&2
        return 2 ;;
    esac
  done
  for v in ${AZ_PASS:-$AZ_PASS_DEFAULT}; do
    [[ -n "${!v:-}" ]] && envs+="  $v: \"${!v}\""$'\n'
  done
  # AZ_IDENTITY=user: the job runs as the account that submits it (user_identity), so code in it can ask Azure for
  # that account's tokens (scripts/azure/job_identity.py) and read what the account may read, such as a Key Vault
  # secret, at run time: nothing secret is in the job file. The vault's name (AZ_KEYVAULT, from the site file) goes
  # with it; it is not a secret. Unset (the default): no identity block, as before.
  local ident=""
  case "${AZ_IDENTITY:-}" in
    "") ;;
    user)
      ident="identity:"$'\n'"  type: user_identity"$'\n'
      [[ -n "${AZ_KEYVAULT:-}" && "$envs" != *"  AZ_KEYVAULT: "* ]] && envs+="  AZ_KEYVAULT: \"$AZ_KEYVAULT\""$'\n' ;;
    *) echo "AZ_IDENTITY: 'user' or unset, not '$AZ_IDENTITY'" >&2; return 2 ;;
  esac
  [[ -z "$envs" ]] || envs="environment_variables:"$'\n'"$envs"
  cat > "$stage/job.yml" <<YAML
\$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
display_name: synaptext-$name-$commit
experiment_name: synaptext
description: '$desc'
compute: azureml:$AZ_CLUSTER
environment: $AZ_ENVIRONMENT
code: $stage/code
${xins:+inputs:
$xins}outputs:
  state:
    type: uri_folder
    mode: rw_mount
    path: $(az_blob "$(az_state_path "$name")")
  records:
    type: uri_folder
    mode: rw_mount
    path: $(az_blob "$(az_records_path "$name")")
${xouts}command: AZ_RECORDS=\${{outputs.records}}$pre bash scripts/azure/entry.sh \${{outputs.state}} $step
${envs}${ident}resources:
  shm_size: ${AZ_SHM:-64g}
limits:
  timeout: ${AZ_TIMEOUT:-172800}
YAML
}

# az_job_submit <stage>: submit <stage>/job.yml, then remove the stage. AZ_DRY=1: print the job file's path and
# submit nothing. AZ_DRY_RUN=1: print the stage's path (stderr) and the job file (stdout), and submit nothing.
az_job_submit() {
  local stage="$1"
  if [[ "${AZ_DRY:-}" == 1 ]]; then echo "$stage/job.yml"; exit 0; fi
  if [[ "${AZ_DRY_RUN:-}" == 1 ]]; then
    echo "staged in $stage; nothing submitted (AZ_DRY_RUN=1)" >&2; cat "$stage/job.yml"; exit 0
  fi
  az ml job create -g "$AZ_RESOURCE_GROUP" -w "$AZ_WORKSPACE" -f "$stage/job.yml" --query "{name:name,status:status,display:display_name}" -o json \
    2> >(grep -v "experimental class" >&2)
  rm -rf "$stage"
}
