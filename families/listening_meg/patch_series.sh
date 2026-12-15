# Ordered patch series for the listening family's upstream clones (patches/series), sourced by setup.sh. The caller
# sets UP (the folder of the pinned clones, $SYNAPTEXT_ROOT/upstream). PATCH_DIR defaults to the
# patches/ folder next to this file. Needs bash >= 4 and git.
#
#   series_names <clone>   the clone's patch names, in order (nothing for a clone used as is)
#   series_build <clone>   (re)build $UP/_patched/<clone>: a worktree of the pinned clone's HEAD with each patch staged
#                          (git apply --index) in order; prints "patched <clone> @ <sha> + <patches>"
#   series_check <clone>   0 when $UP/_patched/<clone> is exactly the pinned HEAD with the series applied in order
#
# The check is exact and offline. The expected tree is HEAD with the patches applied in order to a throwaway index.
# The check compares it with the tree of the worktree's index, and the worktree must not differ from its index. Both
# sides work on index files in a scratch folder (the worktree's side on a copy of its index), and the git objects they
# write go to that folder, which is deleted afterwards. Nothing is written into the clone or the worktree: not its
# index, whose cache-tree `write-tree` would otherwise point at trees that exist only in the scratch folder (git fsck
# and gc then fail on the clone E4.4 and E4.6 share), and no lock, so a git process holding index.lock there does not
# make a built worktree look unbuilt.
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
PATCH_DIR="${PATCH_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/patches}"

series_names() {
  awk -v d="$1" '!/^[[:space:]]*(#|$)/ && $1 == d { for (i = 2; i <= NF; i++) print $i }' "$PATCH_DIR/series"
}

_series_files() {   # clone -> its patch files, one per line, in order; fails when a listed patch is missing
  local n
  for n in $(series_names "$1"); do
    [[ -f "$PATCH_DIR/$n.diff" ]] || { echo "patch_series: $1: $n.diff is listed in patches/series but missing" >&2; return 1; }
    echo "$PATCH_DIR/$n.diff"
  done
}

_series_objects() {   # repo or worktree -> its object folder
  echo "$(cd "$1" && cd "$(git rev-parse --git-common-dir)" && pwd)/objects"
}

_series_tree() {   # clone sha -> tree id of sha with the clone's series applied in order
  local src="$UP/$1" sha="$2" out objs t rc=0
  local -a ps=()
  out=$(_series_files "$1") || return 1
  [[ -z "$out" ]] || mapfile -t ps <<<"$out"
  objs=$(_series_objects "$src") || return 1
  t=$(mktemp -d "${TMPDIR:-/tmp}/patch_series.XXXXXX") || return 1
  mkdir "$t/objects"
  (
    export GIT_INDEX_FILE="$t/index" GIT_OBJECT_DIRECTORY="$t/objects" GIT_ALTERNATE_OBJECT_DIRECTORIES="$objs"
    git -C "$src" read-tree "$sha" || exit 1
    for p in "${ps[@]}"; do
      git -C "$src" apply --cached --whitespace=nowarn "$p" \
        || { echo "patch_series: $(basename "$p") does not apply to $1 @ $sha after the patches before it" >&2; exit 1; }
    done
    git -C "$src" write-tree
  ) || rc=1
  rm -rf "$t"
  return $rc
}

_series_worktree_tree() {   # worktree -> tree id of its index; fails when a tracked file differs from the index
  local dst="$1" idx objs t rc=0
  idx=$(git -C "$dst" rev-parse --git-path index) || return 1
  [[ "$idx" == /* ]] || idx="$dst/$idx"
  objs=$(_series_objects "$dst") || return 1
  t=$(mktemp -d "${TMPDIR:-/tmp}/patch_series.XXXXXX") || return 1
  mkdir "$t/objects"
  (   # `git diff` refreshes stat data and `write-tree` stores a cache-tree: both go to the copy. The copy keeps the
      # index's mtime (-p): git trusts a file's cached stat only when the file is older than the index, so a fresh
      # mtime would hide a same-size edit made in the second the index was last written
    cp -p "$idx" "$t/index" || exit 1
    export GIT_INDEX_FILE="$t/index" GIT_OBJECT_DIRECTORY="$t/objects" GIT_ALTERNATE_OBJECT_DIRECTORIES="$objs"
    git -C "$dst" diff --quiet 2>/dev/null || exit 1
    git -C "$dst" write-tree
  ) || rc=1
  rm -rf "$t"
  return $rc
}

series_check() {
  local src="$UP/$1" dst="$UP/_patched/$1" sha want have
  [[ -d "$dst" ]] || return 1
  sha=$(git -C "$src" rev-parse HEAD 2>/dev/null) || return 1
  [[ "$(git -C "$dst" rev-parse HEAD 2>/dev/null)" == "$sha" ]] || return 1
  want=$(_series_tree "$1" "$sha") || return 1
  have=$(_series_worktree_tree "$dst") || return 1
  [[ -n "$want" && "$have" == "$want" ]]
}

series_build() {
  local src="$UP/$1" dst="$UP/_patched/$1" sha out p
  local -a ps=()
  out=$(_series_files "$1") || return 1
  [[ -n "$out" ]] || { echo "patch_series: $1 has no patches in patches/series" >&2; return 1; }
  mapfile -t ps <<<"$out"
  sha=$(git -C "$src" rev-parse HEAD) || return 1
  _series_tree "$1" "$sha" >/dev/null || return 1   # the series applies in order, before anything is removed
  if [[ -d "$dst" ]] && ! series_check "$1"; then   # another commit, another series, or edited: rebuild
    git -C "$src" worktree remove --force "$dst" || return 1
  fi
  if [[ ! -d "$dst" ]]; then
    mkdir -p "$(dirname "$dst")" || return 1
    git -C "$src" worktree prune || return 1
    git -C "$src" worktree add -q --detach "$dst" "$sha" || return 1
    for p in "${ps[@]}"; do git -C "$dst" apply --index --whitespace=nowarn "$p" || return 1; done
  fi
  series_check "$1" || { echo "patch_series: $dst is not $1 @ $sha with its series applied in order" >&2; return 1; }
  echo "patched $1 @ $sha + $(series_names "$1" | sed 's/$/.diff/' | paste -sd ' ' - | sed 's/ / + /g')"
}
