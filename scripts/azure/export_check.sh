#!/usr/bin/env bash
# The public-snapshot check on an Azure ML node: scripts/release/export_public.sh --check-only --json on
# the submitted commit's tree, with the pinned gitleaks. Nothing is pushed: the report goes to the job log only.
# Submit from a clean checkout of the commit to check, giving its tree id:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=1800 scripts/azure/submit.sh export-check \
#     scripts/azure/export_check.sh "$(git rev-parse HEAD^{tree})"
# then read the report between [export-check-begin] and [export-check-end] with scripts/azure/logs.sh <job>.
#
# The tree comes from HEAD.tar.gz (AZ_ARCHIVE=1): the code upload marks every file executable and does not keep
# every byte (a run of the earlier copy-based step found 674 modes and one file changed), so the node's own copy of
# the code is not the commit's tree. HEAD.commit gives the full id, which must start with COMMIT; the exporter uses it
# for the dev-commit placeholder and the commit message.
# --commit (a dry run of the release): the exporter also makes the snapshot commit, under SNAPSHOT_AUTHOR_NAME and
# SNAPSHOT_AUTHOR_EMAIL, handed to the job with AZ_PASS="SNAPSHOT_AUTHOR_NAME SNAPSHOT_AUTHOR_EMAIL"; its message
# names the submitted commit. The log then gets the snapshot's commit id, tree id, file count and author
# name (the address is not printed). The snapshot itself is deleted with the node: a later export of the same tree
# from the same source commit gives the same tree id.
#
# Then the snapshot checks itself: its own `synaptext`, built from the exported tree, runs `check`, `dashboard --check`
# and `recompute` on it (the records it holds are the redacted ones), between [export-check-self-begin] and
# [export-check-self-end], each with its exit status; the summary line says whether all three passed.
#
# EXPORT_GREP (handed to the job with AZ_PASS=EXPORT_GREP): an extended regular expression, matched without case.
# Every line of the snapshot that matches it is printed between [export-grep-begin] and [export-grep-end] as
# <file>:<line>:<text> (text cut at 240 characters), with the count of lines after the end marker; it never changes
# the exit status. The job file quotes the value in double quotes, so write `[.]` rather than a backslash.
#
# The node has no .git, and the exporter reads a revision. So the archive is committed again in a scratch repository,
# and its tree id must equal the one given: then the exporter checks exactly the submitted tree (same files, bytes and
# modes).
# Exit status: 0 the report was printed (whether the check passed or not; its "ok" says), 2 setup error.
# az-no-sync
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
az_dev_only scripts/release/export_public.sh   # the public release leaves the exporter out
# No brace in the usage message below: it would end the expansion.
want="${1:?the tree id of the submitted commit, from git rev-parse HEAD:}"
shift
mode=""
while (( $# )); do
  case "$1" in
    --commit) mode=--commit; shift ;;
    *) az_log "export-check: unknown argument $1"; exit 2 ;;
  esac
done
code="$SYNAPTEXT_ROOT/repo"
[[ -f $code/HEAD.tar.gz && -f $code/HEAD.commit ]] ||
  { az_log "export-check: no HEAD.tar.gz in the snapshot: submit with AZ_ARCHIVE=1"; exit 2; }
short="$(tr -d '[:space:]' < "$code/COMMIT")"
source="$(tr -d '[:space:]' < "$code/HEAD.commit")"
[[ $source =~ ^[0-9a-f]{40}$ && $source == "$short"* ]] ||
  { az_log "export-check: HEAD.commit ($source) is not the full id of the submitted commit $short"; exit 2; }
[[ $want =~ ^[0-9a-f]{40}$ ]] || { az_log "export-check: not a tree id: $want"; exit 2; }

GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || { az_log "export-check: no gitleaks"; exit 2; }
export GITLEAKS

work="$(mktemp -d)"
src="$work/src"
mkdir -p "$src"
tar -xzpf "$code/HEAD.tar.gz" -C "$src" --no-same-owner
export GIT_AUTHOR_NAME=export-check GIT_AUTHOR_EMAIL=export-check@example.invalid
export GIT_COMMITTER_NAME=export-check GIT_COMMITTER_EMAIL=export-check@example.invalid
git -C "$src" init -q && git -C "$src" add -A && git -C "$src" -c commit.gpgsign=false commit -q -m tree ||
  { az_log "export-check: could not commit the tree"; exit 2; }
got="$(git -C "$src" rev-parse 'HEAD^{tree}')"
if [[ $got != "$want" ]]; then
  az_log "export-check: the rebuilt tree is $got, not $want (submitted from another commit, or the node changed it)"
  # What the node holds, for a diff against `git ls-tree -r <commit>` on the submitting machine: mode, blob, path.
  echo "[export-check-tree-begin]"
  git -C "$src" ls-tree -r HEAD
  echo "[export-check-tree-end]"
  exit 2
fi
az_log "export-check: tree $got of $(cat "$SYNAPTEXT_ROOT/repo/COMMIT"), gitleaks $("$GITLEAKS" version 2>/dev/null)"

flags=(--source-commit "$source" --check-only)
[[ $mode == --commit ]] && flags=(--source-commit "$source")
( cd "$src" && bash scripts/release/export_public.sh --out "$work/out" --json "${flags[@]}" ) \
  > "$work/report.json" 2> "$work/report.err"
rc=$?
az_log "export-check: export_public.sh exit $rc"
(( rc <= 1 )) || { tail -n 40 "$work/report.err"; exit 2; }
echo "[export-check-begin]"
cat "$work/report.json"
echo
echo "[export-check-end]"
# What the snapshot holds at its top level, so a directory left out (or not) can be read from the log.
[[ -d $work/out ]] && az_log "export-check: top level of the snapshot: $(ls -A "$work/out" | grep -v '^\.git$' | tr '\n' ' ')"
if [[ -n ${EXPORT_GREP:-} && -d $work/out ]]; then
  echo "[export-grep-begin]"
  ( cd "$work/out" && grep -rnIi -E -- "$EXPORT_GREP" . | sed 's|^\./||' | cut -c1-240 ) > "$work/grep.txt"
  cat "$work/grep.txt"
  echo "[export-grep-end] $(wc -l < "$work/grep.txt") lines match: $EXPORT_GREP"
fi
# The snapshot's own checks, with the CLI built from the snapshot (the toolchain is the node's, under $SYNAPTEXT_ROOT).
self_ok=false
if [[ -f $work/out/crates/bench-cli/Cargo.toml ]]; then
  export RUSTUP_HOME="$SYNAPTEXT_ROOT/toolchains/rustup" CARGO_HOME="$SYNAPTEXT_ROOT/toolchains/cargo"
  [[ -x $CARGO_HOME/bin/cargo ]] || az_rust_toolchain >/dev/null 2>&1 || az_log "export-check: no Rust toolchain"
  if CARGO_TARGET_DIR="$work/target" "$CARGO_HOME/bin/cargo" build -q --release --locked -j 16 \
       --manifest-path "$work/out/crates/bench-cli/Cargo.toml" > "$work/build.log" 2>&1; then
    bin="$work/target/release/synaptext"
    echo "[export-check-self-begin]"
    self_ok=true
    for cmd in "check" "dashboard --check" "recompute"; do
      # shellcheck disable=SC2086  # the words of $cmd are the subcommand and its flag
      ( cd "$work/out" && SYNAPTEXT_REPO="$work/out" "$bin" $cmd ) > "$work/self.log" 2>&1
      xrc=$?
      echo "synaptext $cmd: exit $xrc"
      tail -n 20 "$work/self.log" | sed 's/^/  /'
      (( xrc == 0 )) || self_ok=false
    done
    echo "[export-check-self-end]"
  else
    az_log "export-check: the snapshot's synaptext did not build"; tail -n 30 "$work/build.log"
  fi
else
  az_log "export-check: the export holds no crates/bench-cli (the check failed before the export?)"
fi
az_log "export-check: snapshot self-check $($self_ok && echo passed || echo FAILED)"
if [[ $mode == --commit ]]; then
  if [[ -d $work/out/.git ]]; then
    snap=(git -C "$work/out")
    az_log "export-check: snapshot commit $("${snap[@]}" rev-parse HEAD)," \
      "tree $("${snap[@]}" rev-parse 'HEAD^{tree}')," \
      "$("${snap[@]}" ls-files | wc -l | tr -d ' ') files, author $("${snap[@]}" log -1 --format=%an)," \
      "message: $("${snap[@]}" log -1 --format=%s)"
  else
    az_log "export-check: no snapshot commit (the check failed; see the report)"
  fi
fi
rm -rf "$work"
exit 0
