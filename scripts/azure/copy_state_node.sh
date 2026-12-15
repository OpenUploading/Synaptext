#!/usr/bin/env bash
# The node side of scripts/azure/copy_state.sh: copy every file under OLD to NEW, then compare them.
#   bash scripts/azure/copy_state_node.sh <old mount> <new mount>
# A subtree is state/<job>/ or records/<job>/ (a file higher up is its own subtree). Steps, all printed to the job log:
#   1. the old prefix's file count and bytes per subtree, and anything in it that is not a regular file or a directory;
#   2. the copy, 8 subtrees at a time: `rsync -r --size-only --inplace`, so a restarted job copies only the files that
#      are missing or of another size; nothing under OLD is written (it is mounted read-only as well);
#   3. the new prefix's count and bytes per subtree, and every subtree whose count or bytes differ from the old one's.
# Exit 0 only when every subtree of the old prefix has the same file count and bytes in the new one.
set -uo pipefail
OLD="${1:?old prefix mount}"; NEW="${2:?new prefix mount}"
JOBS="${COPY_JOBS:-8}"
log() { printf '[copy %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
tmp="$(mktemp -d)"

# tally <dir> <out>: "<subtree>\t<files>\t<bytes>" per subtree, sorted; regular files only.
tally() {
  (cd "$1" && find . -type f -printf '%P\t%s\n') | awk -F'\t' '
    { n = split($1, p, "/"); k = (n >= 3) ? p[1] "/" p[2] : $1; f[k]++; b[k] += $2 }
    END { for (k in f) printf "%s\t%d\t%.0f\n", k, f[k], b[k] }' | LC_ALL=C sort > "$2"
}
total() { awk -F'\t' '{ f += $2; b += $3 } END { printf "%d subtrees, %d files, %.0f bytes (%.1f GiB)", NR, f, b, b / 1073741824 }' "$1"; }

command -v rsync >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync; } >/dev/null 2>&1
command -v rsync >/dev/null || { log "rsync is missing and could not be installed"; exit 1; }
log "old: $OLD"; log "new: $NEW"

log "1. listing the old prefix"
tally "$OLD" "$tmp/old.tsv"
log "old: $(total "$tmp/old.tsv")"
other="$(cd "$OLD" && find . ! -type f ! -type d | head -20)"
[[ -z "$other" ]] || log "not regular files (not copied): $(tr '\n' ' ' <<< "$other")"
awk -F'\t' '{ printf "[old] %s\t%d files\t%.0f bytes\n", $1, $2, $3 }' "$tmp/old.tsv"

log "2. copying, $JOBS subtrees at a time"
cut -f1 "$tmp/old.tsv" > "$tmp/subtrees"
export OLD NEW
# shellcheck disable=SC2016
xargs -a "$tmp/subtrees" -d '\n' -P "$JOBS" -I{} bash -c '
  s="$1"; mkdir -p "$NEW/$(dirname "$s")"
  if [[ -d "$OLD/$s" ]]; then src="$OLD/$s/"; dst="$NEW/$s/"; mkdir -p "$dst"; else src="$OLD/$s"; dst="$NEW/$s"; fi
  rsync -r --size-only --inplace "$src" "$dst"; rc=$?
  [[ $rc == 0 || $rc == 24 ]] || echo "[copy] $s: rsync exit $rc"' _ {}
log "copy done"

log "3. listing the new prefix and comparing"
tally "$NEW" "$tmp/new.tsv"
log "new: $(total "$tmp/new.tsv")"
awk -F'\t' '{ printf "[new] %s\t%d files\t%.0f bytes\n", $1, $2, $3 }' "$tmp/new.tsv"
LC_ALL=C join -t $'\t' -a 1 -e - -o 0,1.2,1.3,2.2,2.3 "$tmp/old.tsv" "$tmp/new.tsv" \
  | awk -F'\t' '$2 != $4 || $3 != $5 { printf "[diff] %s\told %s files %s bytes\tnew %s files %s bytes\n", $1, $2, $3, $4, $5 }' \
  > "$tmp/diff"
extra="$(LC_ALL=C join -t $'\t' -v 2 "$tmp/old.tsv" "$tmp/new.tsv" | cut -f1 | tr '\n' ' ')"
[[ -z "$extra" ]] || log "subtrees only in the new prefix (written there before this copy): $extra"
if [[ -s "$tmp/diff" ]]; then
  cat "$tmp/diff"; log "FAILED: $(wc -l < "$tmp/diff") subtrees differ; run the job again to copy what is missing"; exit 1
fi
log "OK: every subtree of the old prefix has the same file count and bytes in the new one ($(total "$tmp/old.tsv"))"
