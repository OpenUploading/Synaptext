# Sourced by the Azure ML steps that test what we publish (tests/fresh_user_azure.sh, tests/docs_commands_azure.sh,
# tests/links_azure.sh), after scripts/azure/lib.sh. Not run on its own.
#
# public_snapshot DIR NAME FINDINGS: the head's public snapshot as a one-commit git repository in DIR/public.
# The head's own tree becomes a one-commit git repository first (DIR/dev): the commit's `git archive`, unpacked with
# its modes, never the node's copy of the code (the code upload marks every file executable and rewrites .gitignore).
# In a batch that is the archive the driver ships for the head (heads/<sha>.tar.gz, beside the heads' workspaces); in
# a job of its own, HEAD.tar.gz of AZ_ARCHIVE=1 (scripts/azure/submit.sh). scripts/release/export_public.sh
# --check-only, run in that repository, exports it as the public snapshot would be: the exclusions applied, and the
# name, issue-reference and gitleaks checks passed. The maintainers' open items ([open-item] in the list) are listed
# and not failed here (--allow-open-items): they block the release's export, not a head's tests. The exported tree,
# committed, is DIR/public.
# FINDINGS=warn is only for runs before the export is clean: a failed export check (exit 1) is logged with its
# findings, and DIR/public is made from the exported files all the same. Otherwise a failed check is returned.
# Needs GITLEAKS (az_gitleaks). NAME prefixes the log lines. A caller tests its status (`|| rc=$?`), which turns
# `set -e` off inside it, so every step here returns on failure itself. Returns 0, 1 when a step failed, 2 when the
# archive is missing, or the export check's status.
# The exporter is in the development repository only; in the public tree, every step that sources this file stops
# here, skipped (scripts/azure/lib.sh, az_dev_only).
az_dev_only scripts/release/export_public.sh

public_snapshot() {
  local dir=$1 name=$2 findings=${3:-} short heads archive="" source="" rc=0 t0
  t0=$(date +%s)
  short="$(tr -d '[:space:]' < "$SYNAPTEXT_ROOT/repo/COMMIT")"
  heads="$SYNAPTEXT_ROOT/../../repo/heads"   # a batch: the driver's heads/, two levels above this head's workspace
  if [[ -f "$SYNAPTEXT_ROOT/repo/HEAD.tar.gz" && -f "$SYNAPTEXT_ROOT/repo/HEAD.commit" ]]; then
    archive="$SYNAPTEXT_ROOT/repo/HEAD.tar.gz"; source="$(tr -d '[:space:]' < "$SYNAPTEXT_ROOT/repo/HEAD.commit")"
  elif [[ -s "$heads/HEADS" ]]; then
    source="$(awk -v s="$short" 'index($1, s) == 1 { print $1; exit }' "$heads/HEADS")"
    [[ -n "$source" && -f "$heads/$source.tar.gz" ]] && archive="$heads/$source.tar.gz"
  fi
  [[ -n "$archive" ]] || {
    az_log "$name: no archive of $short (run it as a batch extra, or alone with AZ_ARCHIVE=1)"; return 2; }
  [[ $source == "$short"* ]] || { az_log "$name: the archive's commit $source is not $short"; return 2; }
  rm -rf "$dir/dev" "$dir/public" && mkdir -p "$dir/dev" || return 1
  tar -xzpf "$archive" -C "$dir/dev" --no-same-owner || { az_log "$name: could not unpack $archive"; return 1; }
  [[ ! -e "$dir/dev/COMMIT" ]] || { az_log "$name: $archive carries a COMMIT file, so it is not a git archive"; return 2; }
  # the archive holds tracked files only, some of them matched by .gitignore: add them all
  { git -C "$dir/dev" init -q && git -C "$dir/dev" add -A --force &&
    git -C "$dir/dev" -c user.name="$name" -c user.email="$name@localhost" -c commit.gpgsign=false \
      commit -q -m "tree of $source"; } || { az_log "$name: could not commit the tree"; return 1; }
  az_log "$name: the tree of $source from $archive, $(git -C "$dir/dev" ls-files | wc -l) files"
  # export_public.sh exports the repository of its working directory (git rev-parse --show-toplevel).
  local flags=(--out "$dir/public" --check-only)
  grep -q -- '--source-commit' "$dir/dev/scripts/release/export_public.sh" && flags+=(--source-commit "$source")
  # The maintainers' open items ([open-item]) are listed, not failed: they block the release's export
  # (scripts/azure/export_check.sh, the launch dry run), not every head's tests.
  grep -q -- '--allow-open-items' "$dir/dev/scripts/release/export_public.sh" && flags+=(--allow-open-items)
  ( cd "$dir/dev" && bash scripts/release/export_public.sh "${flags[@]}" ) || rc=$?
  az_log "$name: export_public --check-only exit $rc ($(( $(date +%s) - t0 )) s)"
  if (( rc == 1 )) && [[ $findings == warn && -d $dir/public && ! -e $dir/public/.git ]]; then
    # The check's findings are in the report above; export_public.sh leaves the exported files for inspection.
    az_log "$name: findings=warn: the export check failed (findings above); going on with the exported files"
  elif (( rc != 0 )); then
    return "$rc"
  fi
  { git -C "$dir/public" init -q && git -C "$dir/public" add -A --force &&
    git -C "$dir/public" -c user.name="$name" -c user.email="$name@localhost" -c commit.gpgsign=false \
      commit -q -m "public snapshot"; } || { az_log "$name: could not commit the exported tree"; return 1; }
}
