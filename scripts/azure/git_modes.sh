# restore_git_modes <root>: after entry.sh restores run state from the state mount, put back the executable bit of
# every tracked file of each git work tree under <root>, as that tree's index records it (100755 or 100644). Sourced
# by scripts/azure/entry.sh, which defines log().
#
# Why: sync.sh copies run state to the blob mount with `rsync -r` (no modes, no symlinks), and entry.sh copies it back
# with `cp -r`, so a file comes back with the mount's mode, not its own. A dev project's fork (`synaptext dev new
# --fork`, under $SYNAPTEXT_RUNS/_dev_projects/<project>/fork) is a git work tree, and git reads a changed executable
# bit as an uncommitted change: `synaptext submit` then refuses the fork (run 3 of the first M4 slice).
#
# Only the executable bit is set, and only where it differs from the index; content is never touched, so a content
# change still shows as uncommitted. Every path changed is logged, and so is every tracked file that is missing (a
# symlink, which the sync skips, or a file it lost): the job log then says what the round trip did.
restore_git_modes() {
  local root="$1" g t line meta path mode x n_set n_missing
  [[ -d "$root" ]] || return 0
  while IFS= read -r -d '' g; do
    t="$(dirname "$g")"
    git -C "$t" rev-parse --is-inside-work-tree >/dev/null 2>&1 || { log "git modes: $t: not a work tree, left as it is"; continue; }
    n_set=0 n_missing=0
    while IFS= read -r -d '' line; do
      meta="${line%%$'\t'*}" path="${line#*$'\t'}" mode="${meta%% *}"
      case "$mode" in
        100644|100755) ;;
        *) [[ -e "$t/$path" || -L "$t/$path" ]] || { log "git modes: $t: missing tracked $mode $path"; n_missing=$((n_missing + 1)); }
           continue ;;
      esac
      if [[ ! -f "$t/$path" ]]; then
        log "git modes: $t: missing tracked file $path"; n_missing=$((n_missing + 1)); continue
      fi
      # git reads the file owner's executable bit (st_mode & 0100); `-x` would answer for root whatever that bit is
      x="$(find "$t/$path" -maxdepth 0 -perm -u+x -print -quit)"
      if [[ "$mode" == 100755 && -z "$x" ]]; then
        chmod a+x "$t/$path"; log "git modes: $t: $path set executable (index 100755)"; n_set=$((n_set + 1))
      elif [[ "$mode" == 100644 && -n "$x" ]]; then
        chmod a-x "$t/$path"; log "git modes: $t: $path set not executable (index 100644)"; n_set=$((n_set + 1))
      fi
    done < <(git -C "$t" ls-files -s -z)
    log "git modes: $t: $n_set file mode(s) restored from the index, $n_missing tracked file(s) missing"
  done < <(find "$root" -name .git -type d -prune -print0 2>/dev/null)
}
