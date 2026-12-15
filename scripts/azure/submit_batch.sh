#!/usr/bin/env bash
# Test several commits in one Azure ML job: each head runs what scripts/azure/pytest.sh runs, on one
# node, so a queue of PRs takes one node for one job instead of one job each. Run on the Mac, from a clean checkout:
#   scripts/azure/submit_batch.sh <sha-or-PR#>... [-- pytest args...]
#   AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh 290 281 "$(git rev-parse HEAD)"
#
# A head is a commit (anything `git rev-parse` takes, such as a sha or origin/<branch>) or a PR number (digits, or
# #digits, at most 6), resolved with `gh pr view N --json headRefOid`. Every head must be on origin (contained in a
# branch of origin after `git fetch origin`), so each record and log names a commit that exists on GitHub.
#
# The code upload holds HEAD of this checkout (the driver: entry.sh and scripts/azure/pytest_batch.sh), plus, for each
# head, under heads/:
#   heads/<sha>.tar.gz        `git archive <sha>`
#   heads/<sha>.commit        its short id, which pytest_batch.sh writes to COMMIT, as submit.sh does for one run
#   heads/<sha>.vale-added    the head's VALE_ADDED: `.vale/added-lines.sh origin/main <sha>`, the lines it adds
#                             since its merge base with origin/main (docs/ci.md)
#   heads/HEADS               one line per head, in the order given: "<sha> <label>" (the PR number or the argument)
# A head travels as one archive, not as a tree: the code upload skips what the top-level .gitignore matches, and
# its `datasets/` rule would drop heads/<sha>/pipeline/datasets/ (its `!pipeline/datasets/` holds at the top only).
# scripts/azure/pytest_batch.sh then runs every head on the node, up to AZ_BATCH_JOBS (default 3) at a time.
#
# Settings, besides those of submit.sh (AZ_CLUSTER, AZ_SHM, AZ_PASS, AZ_DRY, AZ_DRY_RUN; scripts/azure/site.sh):
#   AZ_NAME        the job name and state folder, default pytest-batch-<UTC time>
#   AZ_TIMEOUT     job time limit in seconds, default 900 + AZ_BATCH_HEAD_S (1800) for each round of AZ_BATCH_JOBS heads,
#                  plus AZ_BATCH_EXTRA_S (3600) a round for each extra step
#   AZ_BATCH_JOBS  heads tested at the same time on the node, default 3
#   AZ_BATCH_HEAD_S, AZ_CARGO_TEST_S  per-head caps (pytest_batch.sh, pytest.sh); handed to the job when set
#   AZ_BATCH_EXTRA, AZ_BATCH_EXTRA_S  step scripts run after each head's pytest.sh, such as
#                  tests/wheel_install_azure.sh, and the cap of each (pytest_batch.sh); handed to the job when set
#   AZ_DRY_RUN=1   stage everything, print the stage's path (stderr) and the job file (stdout), call no az
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/site.sh"
source "$HERE/lib.sh"
heads=(); pargs=()
while (( $# )); do
  if [[ "$1" == -- ]]; then shift; pargs=("$@"); break; fi
  heads+=("$1"); shift
done
(( ${#heads[@]} )) || { echo "usage: scripts/azure/submit_batch.sh <sha-or-PR#>... [-- pytest args...]" >&2; exit 2; }
NAME="${AZ_NAME:-pytest-batch-$(date -u +%Y%m%d-%H%M%S)}"
[[ "$NAME" =~ ^[a-z0-9][a-z0-9-]*$ ]] || { echo "name: lowercase letters, digits and dashes" >&2; exit 2; }
az_site AZ_RESOURCE_GROUP AZ_WORKSPACE AZ_CLUSTER
cd "$(git rev-parse --show-toplevel)"
az_require_clean
git fetch -q origin

shas=(); labels=()
for h in "${heads[@]}"; do
  label="$h"
  if [[ "$h" =~ ^#?[0-9]{1,6}$ ]]; then
    n="${h#\#}"; label="#$n"
    sha="$(gh pr view "$n" --json headRefOid -q .headRefOid)" || { echo "PR $n: gh pr view failed" >&2; exit 2; }
  else
    sha="$(git rev-parse --verify --quiet "$h^{commit}")" || { echo "$h: not a commit here (after git fetch origin)" >&2; exit 2; }
  fi
  git cat-file -e "$sha^{commit}" 2>/dev/null || { echo "$label: $sha is not in this clone after git fetch origin" >&2; exit 2; }
  [[ -n "$(git for-each-ref --count=1 --contains "$sha" refs/remotes/origin)" ]] ||
    { echo "$label: $sha is on no branch of origin: push it first" >&2; exit 2; }
  dup=""; for s in ${shas[@]+"${shas[@]}"}; do [[ "$s" == "$sha" ]] && dup=1; done
  [[ -z "$dup" ]] || { echo "$label: $sha given twice, tested once" >&2; continue; }
  shas+=("$sha"); labels+=("$label")
done

commit="$(git rev-parse --short HEAD)"
stage="$(mktemp -d "${TMPDIR:-/tmp}/synaptext-azure.XXXXXX")"
az_snapshot HEAD "$stage/code"
mkdir -p "$stage/code/heads"
: > "$stage/code/heads/HEADS"
short=""
for i in "${!shas[@]}"; do
  sha="${shas[$i]}"
  git archive --format=tar.gz -o "$stage/code/heads/$sha.tar.gz" "$sha"
  git rev-parse --short "$sha" > "$stage/code/heads/$sha.commit"
  sh .vale/added-lines.sh origin/main "$sha" > "$stage/code/heads/$sha.vale-added"
  echo "$sha ${labels[$i]}" >> "$stage/code/heads/HEADS"
  short+=" ${sha:0:7}"
  echo "head ${labels[$i]}: $sha" >&2
done
args=""; for a in ${pargs[@]+"${pargs[@]}"}; do args+=" $(printf '%q' "$a")"; done
j="${AZ_BATCH_JOBS:-3}"; [[ "$j" =~ ^[1-9][0-9]*$ ]] || { echo "AZ_BATCH_JOBS: a positive integer" >&2; exit 2; }
nx=0; for _ in ${AZ_BATCH_EXTRA:-}; do nx=$(( nx + 1 )); done
timeout=$(( 900 + (${#shas[@]} + j - 1) / j * (${AZ_BATCH_HEAD_S:-1800} + nx * ${AZ_BATCH_EXTRA_S:-3600}) ))
AZ_PASS="${AZ_PASS:-$AZ_PASS_DEFAULT} AZ_BATCH_JOBS AZ_BATCH_HEAD_S AZ_CARGO_TEST_S AZ_BATCH_EXTRA AZ_BATCH_EXTRA_S AZ_BATCH_FULL_LOG" \
AZ_TIMEOUT="${AZ_TIMEOUT:-$timeout}" \
  az_job_yaml "$stage" "$NAME" "$commit" "Synaptext: pytest of ${#shas[@]} heads ($short ) by driver $commit" \
  "scripts/azure/pytest_batch.sh$args"
az_job_submit "$stage"
