#!/usr/bin/env bash
# Submit one bench step to Azure ML as a command job. Run on the Mac, from a clean checkout:
#   scripts/azure/submit.sh <name> <step script> [args...]
#   scripts/azure/submit.sh e53 families/semantic_fmri/azure_e53.sh
#
# <name> names the job and its state folder on the workspace blob store ($SYNAPTEXT_STATE_PREFIX/<name>/, lib.sh): submitting the same
# name again continues from the stages the earlier job finished (scripts/azure/entry.sh). The records the job writes
# (results/**.json) also go to a second, small output, which scripts/azure/pull_results.sh downloads.
#
# The code that runs is HEAD: the snapshot is `git archive HEAD` plus a COMMIT file, so a dirty tree is refused and
# every record names the commit it ran from (synaptext/records.py reads COMMIT when there is no .git).
#
# The workspace (AZ_SUBSCRIPTION, AZ_RESOURCE_GROUP, AZ_WORKSPACE, AZ_REGION) and the cluster come from
# scripts/azure/site.sh: the environment, or the site file outside the repository. The job uses a curated environment
# and the step script builds the bench env it needs, so the account needs no right to register environments.
#   AZ_CLUSTER  the compute cluster (a low-priority one is cheaper and can be preempted: the job then restarts and
#               resumes)
#   AZ_TIMEOUT  job time limit in seconds, default 172800 (2 days)
#   AZ_PASS     names of variables to hand to the job when they are set here
#               (default: AZ_SYNC_S E53_SUBJECTS E53_PEAK_MIB ZUCO_EXPERIMENTS LIBRIBRAIN_EXPERIMENTS MEGMASC_FETCH E43_EXTRA)
#   AZ_SHM      the container's shared memory, default 64g. DataLoader workers pass batches through it: three
#               brainmagick seeds on one node ran out at 64g (bus error, E4.4)
#   AZ_ARCHIVE=1  also ship HEAD as HEAD.tar.gz (`git archive`) and its full id as HEAD.commit in the snapshot. The
#               code upload keeps neither modes (every file arrives executable) nor every byte, so a step that needs
#               the exact tree (scripts/azure/export_check.sh) unpacks this instead of reading its own code
#   AZ_IDENTITY=user  run the job as the submitting account (identity: user_identity), so the step can read what that
#               account may read, such as a Key Vault secret, at run time (scripts/azure/job_identity.py); the
#               vault's name comes from AZ_KEYVAULT (environment or site file). Unset: no identity block
#   AZ_DRY=1    write the job file and the snapshot, print their paths, submit nothing
#   AZ_DRY_RUN=1  the same, but print the job file itself
#
# Other jobs' run state. A step script that continues work begun under other job names declares, in its
# header, one line per such name:
#   # az-state <name>: <path> [<path>...]
# with the paths (globs under $SYNAPTEXT_RUNS) that belong to it. Each state folder <name>/ is then mounted next to the
# job's own state, and entry.sh restores those paths from it and copies them back to it, and only there; everything
# else stays with the job's own state. AZ_STATE_AS="<name>=<folder> ..." mounts another folder under a declared
# name, for a smoke test of such a step script against throwaway states.
# A step script that only reads another job's state (a backup) declares instead
#   # az-input <name>
# and the state folder <name>/ is mounted read-only; entry.sh hands its path to the step as AZ_IN_<name> (dashes as
# underscores). AZ_STATE_AS applies to these names too.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
NAME="${1:?job name, e.g. e53}"; STEP="${2:?step script, relative to the repo root}"; shift 2
[[ "$NAME" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "name: lowercase letters, digits and dashes" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/site.sh"
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
az_site AZ_RESOURCE_GROUP AZ_WORKSPACE AZ_CLUSTER
cd "$(git rev-parse --show-toplevel)"
az_require_clean
[[ -f "$STEP" ]] || { echo "no such step script: $STEP" >&2; exit 2; }
xouts=""; xmap=""; seen=" $NAME "; i=0
while read -r n; do
  f="$n"; for a in ${AZ_STATE_AS:-}; do [[ "${a%%=*}" == "$n" ]] && f="${a#*=}"; done
  [[ "$f" =~ ^[a-z0-9][a-z0-9-]*$ && "$seen" != *" $f "* ]] ||
    { echo "az-state $n: state folder '$f' is not a name, or is mounted twice (job name $NAME)" >&2; exit 2; }
  seen+="$f "
  xouts+="  xstate$i:"$'\n'"    type: uri_folder"$'\n'"    mode: rw_mount"$'\n'
  xouts+="    path: $(az_blob "$(az_state_path "$f")")"$'\n'
  xmap+="${xmap:+,}$n=\${{outputs.xstate$i}}"
  echo "state of $n: $(az_state_path "$f")/" >&2
  i=$((i + 1))
done < <(sed -n 's/^# az-state \([a-z0-9][a-z0-9-]*\):.*/\1/p' "$STEP")
xins=""; imap=""; j=0
while read -r n; do
  f="$n"; for a in ${AZ_STATE_AS:-}; do [[ "${a%%=*}" == "$n" ]] && f="${a#*=}"; done
  [[ "$f" =~ ^[a-z0-9][a-z0-9-]*$ && "$seen" != *" $f "* ]] ||
    { echo "az-input $n: state folder '$f' is not a name, or is mounted twice (job name $NAME)" >&2; exit 2; }
  seen+="$f "
  xins+="  xin$j:"$'\n'"    type: uri_folder"$'\n'"    mode: ro_mount"$'\n'
  xins+="    path: $(az_blob "$(az_state_path "$f")")"$'\n'
  imap+="${imap:+,}$n=\${{inputs.xin$j}}"
  echo "state of $n (read-only): $(az_state_path "$f")/" >&2
  j=$((j + 1))
done < <(sed -n 's/^# az-input \([a-z0-9][a-z0-9-]*\).*/\1/p' "$STEP")
commit="$(git rev-parse --short HEAD)"
stage="$(mktemp -d "${TMPDIR:-/tmp}/synaptext-azure.XXXXXX")"
az_snapshot HEAD "$stage/code"
if [[ ${AZ_ARCHIVE:-} == 1 ]]; then
  git archive --format=tar.gz -o "$stage/code/HEAD.tar.gz" HEAD
  git rev-parse HEAD > "$stage/code/HEAD.commit"
fi
args=""; for a in "$@"; do args+=" $(printf '%q' "$a")"; done
az_job_yaml "$stage" "$NAME" "$commit" "Synaptext: $STEP$args at $commit" "$STEP$args" "$xins" "$xouts" \
  "${xmap:+ AZ_XSTATES=$xmap}${imap:+ AZ_XINPUTS=$imap}"
az_job_submit "$stage"
