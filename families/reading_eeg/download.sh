#!/usr/bin/env bash
# Download ZuCo from OSF (public, no login): the `Matlab files` folders and `task_materials`. Raw data and
# Preprocessed are never fetched.
#   download.sh [zuco1]  ZuCo 1.0, OSF q3zws: task1 SR, task2 NR, task3 TSR (36 .mat, about 29.7 GB) + task_materials (4 CSVs)
#   download.sh zuco2    ZuCo 2.0, OSF 2urht: task1 NR, task2 TSR (36 .mat, about 67.3 GB) + task_materials (21 CSVs)
#
# Layout:  $SYNAPTEXT_DATA/zuco/ZuCo1/{task1-SR,task2-NR,task3-TSR}/Matlab_files/*.mat   $SYNAPTEXT_DATA/zuco/ZuCo1/task_materials/*.csv
#          $SYNAPTEXT_DATA/zuco/ZuCo2/{task1-NR,task2-TSR}/Matlab_files/*.mat            $SYNAPTEXT_DATA/zuco/ZuCo2/task_materials/*.csv
# Manifest (path, bytes, md5, ok, expected_bytes, expected_md5, source), written only when every file of the corpus
# is ok; otherwise the same table goes to the *.incomplete.tsv name:
#          zuco1: $SYNAPTEXT_DATA/zuco/MANIFEST.tsv         (name kept: preprocess.sh and the waiters look for it)
#          zuco2: $SYNAPTEXT_DATA/zuco/MANIFEST_zuco2.tsv
# Every file is checked against the size and md5 in the OSF API response (attributes.extra.hashes.md5).
# Faster path for the .mat files: families/reading_eeg/hf_fill.py <corpus> first. It fetches them from the HF
# mirrors usst-ziyi/ZuCo1.0 / ZuCo2.0 (hf-mirror.com, about 180 KiB/s per connection against OSF's 12-35), only
# where the mirror file has the OSF sha256 and size. Then run this script: it re-checks every md5 against OSF,
# fetches what is left and writes the manifest.
# Resumable and idempotent: verified files are skipped (md5 results are cached per corpus in
# $SYNAPTEXT_DATA/zuco/.md5_cache[_zuco2].tsv). Writes nothing outside $SYNAPTEXT_DATA/zuco. One run per corpus at a time
# (flock on $SYNAPTEXT_DATA/zuco/.download_<corpus>.lock).
#
# Usage (SYNAPTEXT_ROOT / SYNAPTEXT_DATA / SYNAPTEXT_RUNS set, or the default workspace):
#               nohup nice -n 10 bash families/reading_eeg/download.sh zuco2 > $SYNAPTEXT_RUNS/_downloads/zuco2.log 2>&1 &
# Env: JOBS        parallel transfers (default 4);
#      SEG_MB      segment size in MiB (default 0 for zuco1, 128 for zuco2). 0: one transfer per file, resumed with
#                  curl -C -. >0: every file is cut into SEG_MB byte ranges and JOBS ranges are fetched at once, so
#                  throughput scales with JOBS even for a few large files. Segments live in <file>.segs/ until the
#                  file is complete; then they are joined, the md5 is checked and the directory is removed. A short
#                  file left at the final name by a SEG_MB=0 run is cut into segments first (refused if it changed
#                  in the last 10 min: another downloader may still be writing it);
#      MIN_FREE_GB GiB, as df -h shows; stop if free space would drop below it (default 150);
#      TRIES       attempts per file or segment and run (default 20);
#      ONLY, SEG_KB  testing: ONLY (regex on the local path) fetches only matching files and writes the manifest as
#                  MANIFEST[_zuco2].subset.tsv; SEG_KB sets the segment size in KiB instead of SEG_MB.
# OSF notes (from the retired shared server, 2026-12-04): files.osf.io answers 403 to aria2's User-Agent; each
# connection is limited to about 15-35 KiB/s while S3 gives ~700 KiB/s on the same link, so throughput scales with the
# number of connections. The redirect target is an Oracle Cloud URL signed for 60 s, so every attempt re-resolves it
# from the OSF link; it honours Range requests (206). A 429 or 503 backs that transfer off for 1-15 min.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
: "${SYNAPTEXT_DATA:?source env.sh first}"
CORPUS=${1:-zuco1}
DEST="$SYNAPTEXT_DATA/zuco"
JOBS=${JOBS:-4}
TRIES=${TRIES:-20}
MIN_FREE_GB=${MIN_FREE_GB:-150}

# OSF folder id -> local dir, expected OSF materialized path and file count (ids from the OSF API, 2026-12-03/04).
case "$CORPUS" in
  zuco1)
    NODE=q3zws; SEG_MB=${SEG_MB:-0}; TAG=""
    MANIFEST="$DEST/MANIFEST.tsv"; INCOMPLETE="$DEST/MANIFEST.incomplete.tsv"
    FOLDERS="5b4eee366d4eb300106ec69c ZuCo1/task1-SR/Matlab_files /task1- SR/Matlab files/ 12
5b4eee6d33f0b9000cba7151 ZuCo1/task2-NR/Matlab_files /task2 - NR/Matlab files/ 12
5b4eee966d4eb300106ec71c ZuCo1/task3-TSR/Matlab_files /task3 - TSR/Matlab files/ 12
5af93ed67bf0b90012e5d340 ZuCo1/task_materials /task_materials/ 4" ;;
  zuco2)
    # task_materials first (small), then NR (Wang/NeuSpeech NRv2 and GLIM), then TSR (GLIM only).
    NODE=2urht; SEG_MB=${SEG_MB:-128}; TAG="_zuco2"
    MANIFEST="$DEST/MANIFEST_zuco2.tsv"; INCOMPLETE="$DEST/MANIFEST_zuco2.incomplete.tsv"
    FOLDERS="5de509d784c479000b746d99 ZuCo2/task_materials /task_materials/ 21
5ddea2baab905e0009e77b0d ZuCo2/task1-NR/Matlab_files /task1 - NR/Matlab files/ 18
5ddea32684c479000b6fd31a ZuCo2/task2-TSR/Matlab_files /task2 - TSR/Matlab files/ 18" ;;
  *) echo "usage: download.sh [zuco1|zuco2]" >&2; exit 2 ;;
esac
CDIR=${FOLDERS%%/*}; CDIR=${CDIR##* }   # ZuCo1 or ZuCo2
[[ "$SEG_MB" =~ ^[0-9]+$ ]] || { echo "SEG_MB must be a whole number of MiB" >&2; exit 2; }
if [[ -n "${SEG_KB:-}" ]]; then [[ "$SEG_KB" =~ ^[1-9][0-9]*$ ]] || { echo "SEG_KB must be a positive whole number" >&2; exit 2; }; SEGB=$(( SEG_KB * 1024 ))
else SEGB=$(( SEG_MB * 1048576 )); fi
if [[ -n "${ONLY:-}" ]]; then MANIFEST="$DEST/MANIFEST$TAG.subset.tsv"; INCOMPLETE="$DEST/MANIFEST$TAG.subset.incomplete.tsv"; fi
mkdir -p "$DEST" "$DEST/.locks"
exec 9> "$DEST/.download_$CORPUS.lock"
flock -n 9 || { echo "ABORT: another $CORPUS download holds $DEST/.download_$CORPUS.lock"; exit 3; }
LIST="$DEST/.osf_listing$TAG.tsv"
CACHE="$DEST/.md5_cache$TAG.tsv"
touch "$CACHE"

# 1. List the folders through the OSF API -> rel_path, size, md5, download url.
# The core env, not system python3: a shared machine's system interpreter may load another project's .pth at
# startup, which -I does not prevent.
"${SYNAPTEXT_ROOT:?source env.sh first}/envs/core/bin/python" -I - "$NODE" "$LIST.tmp" "$FOLDERS" <<'PY'
import json, sys, time, urllib.request
node, out, folders = sys.argv[1], sys.argv[2], sys.argv[3]
def get(url):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception as e:  # flaky TLS: retry with backoff
            print(f"listing retry {attempt + 1}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"OSF listing failed: {url}")
rows = []
for line in folders.strip().splitlines():
    fid, local, rest = line.split(" ", 2)
    mpath, n_expected = rest.rsplit(" ", 1)
    url, files = f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/{fid}/?page%5Bsize%5D=100", []
    while url:
        d = get(url)
        for f in d["data"]:
            a = f["attributes"]
            if a["kind"] != "file":
                raise SystemExit(f"unexpected subfolder {a['materialized_path']}")
            if not a["materialized_path"].startswith(mpath):
                raise SystemExit(f"folder id {fid} no longer points at {mpath!r}: {a['materialized_path']}")
            if "\t" in a["name"] or "/" in a["name"]:
                raise SystemExit(f"bad file name {a['name']!r}")
            files.append((f"{local}/{a['name']}", a["size"], a["extra"]["hashes"]["md5"], f["links"]["download"]))
        url = d["links"].get("next")
    if len(files) != int(n_expected):
        raise SystemExit(f"{mpath}: {len(files)} files, expected {n_expected}")
    rows += files
with open(out, "w") as fh:
    for r in rows:
        fh.write("\t".join(map(str, r)) + "\n")
print(f"{len(rows)} files, {sum(r[1] for r in rows) / 1e9:.2f} GB listed", file=sys.stderr)
PY
if [[ -n "${ONLY:-}" ]]; then grep -P "^[^\t]*(${ONLY})" "$LIST.tmp" > "$LIST.only" || true; mv "$LIST.only" "$LIST.tmp"; echo "ONLY: $(wc -l < "$LIST.tmp") files"; fi
mv "$LIST.tmp" "$LIST"

fsize() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || echo 0; }
free_bytes() { df -Pk "$DEST" | awk 'NR==2 {printf "%.0f\n", $4 * 1024}'; }   # %.0f: mawk prints 2.9e+12 for a 2.7 TB disk
held() {  # rel -> bytes of the file already on disk (final name, else the sum of its segments)
  local out="$DEST/$1" s=0 f
  if [[ -f "$out" ]]; then fsize "$out"; return; fi
  if [[ -d "$out.segs" ]]; then for f in "$out.segs"/[0-9]*; do [[ -f "$f" ]] && s=$(( s + $(fsize "$f") )); done; fi
  echo "$s"
}

# Disk guard: free space minus what is still to download must stay above MIN_FREE_GB.
need=0
while IFS=$'\t' read -r rel size md5 url; do
  have=$(held "$rel")
  if (( have < size )); then need=$(( need + size - have )); fi
done < "$LIST"
if (( $(free_bytes) - need < MIN_FREE_GB * 1073741824 )); then
  echo "ABORT: $(( $(free_bytes) >> 30 )) GiB free, $(( need >> 30 )) GiB still to fetch, floor ${MIN_FREE_GB} GiB"; exit 2
fi
echo "$(date -u +%FT%TZ) $CORPUS: $(( need / 1000000 )) MB to fetch with $JOBS streams (segments of $SEGB bytes; 0 = whole files); $(( $(free_bytes) >> 30 )) GiB free"

md5_cached() {  # rel -> md5 of the file, reusing the cache when path, size and mtime are unchanged
  local rel="$1" f="$DEST/$1" size mtime hit sum
  size=$(fsize "$f"); mtime=$(stat -c %Y "$f" 2>/dev/null || stat -f %m "$f")
  hit=$(awk -F'\t' -v p="$rel" -v s="$size" -v m="$mtime" '$1==p && $2==s && $3==m {h=$4} END {print h}' "$CACHE")
  if [[ -n "$hit" ]]; then echo "$hit"; return; fi
  sum=$(md5sum "$f" | cut -d' ' -f1)
  printf '%s\t%s\t%s\t%s\n' "$rel" "$size" "$mtime" "$sum" >> "$CACHE"
  echo "$sum"
}

fetch() {  # rel size md5 url: one transfer for the whole file (SEG_MB=0)
  local rel="$1" size="$2" md5="$3" url="$4" out="$DEST/$1" cur try restart
  mkdir -p "$(dirname "$out")"
  for restart in 1 2; do
    for try in $(seq 1 "$TRIES"); do
      cur=$(fsize "$out")
      if (( cur > size )); then rm -f "$out"; cur=0; fi
      if (( cur == size )); then break; fi
      if (( $(free_bytes) - (size - cur) < MIN_FREE_GB * 1073741824 )); then echo "STOP low disk: $rel does not fit above the ${MIN_FREE_GB} GiB floor"; return 1; fi
      # OSF redirects to a short-lived signed URL; every attempt re-resolves it and resumes with a Range request.
      curl -sSL --fail --connect-timeout 30 --speed-limit 10000 --speed-time 300 -C - -o "$out" "$url" \
        || { echo "retry $try $rel (curl exit $?, at $(fsize "$out") of $size bytes)"; sleep $(( try * 10 )); }
    done
    cur=$(fsize "$out")
    if (( cur != size )); then echo "FAILED $rel: $cur of $size bytes"; return 1; fi
    if [[ "$(md5_cached "$rel")" == "$md5" ]]; then echo "ok $rel"; return 0; fi
    echo "md5 mismatch $rel, deleting and refetching (restart $restart)"; rm -f "$out"
  done
  echo "FAILED $rel: md5 mismatch twice"; return 1
}

nseg() { echo $(( ($1 + SEGB - 1) / SEGB )); }   # size -> number of segments
segname() { printf '%s.segs/%05d' "$DEST/$1" "$2"; }

assemble() {  # rel size md5: join the segments once all are complete, check size and md5 (under a per-file lock)
  local rel="$1" size="$2" md5="$3" out="$DEST/$1" n i len seg
  [[ -d "$out.segs" ]] || return 0
  (
    flock 8
    [[ -d "$out.segs" && ! -f "$out" ]] || exit 0
    n=$(nseg "$size")
    for (( i = 0; i < n; i++ )); do
      seg=$(segname "$rel" "$i"); len=$(( i < n - 1 ? SEGB : size - i * SEGB ))
      [[ "$(fsize "$seg")" == "$len" ]] || exit 0   # not complete yet
    done
    rm -f "$out.joining"
    for (( i = 0; i < n; i++ )); do cat "$(segname "$rel" "$i")" >> "$out.joining"; done
    [[ "$(fsize "$out.joining")" == "$size" ]] || { echo "join size mismatch $rel"; rm -f "$out.joining"; exit 1; }
    mv "$out.joining" "$out"
    if [[ "$(md5_cached "$rel")" == "$md5" ]]; then
      rm -rf "$out.segs"; echo "$(date -u +%FT%TZ) ok $rel"
    else
      echo "$(date -u +%FT%TZ) md5 mismatch $rel: deleting the file and its segments"; rm -rf "$out" "$out.segs"; exit 1
    fi
  ) 8> "$DEST/.locks/${rel//\//_}.lock"   # lock files are kept: removing one could let two joins run at once
}

keep_tmp() {  # seg start len: append the bytes of the last transfer (seg.tmp) to seg if they are the right range
  # Valid only for a 206 answer whose Content-Range starts at start + bytes held; a cut or killed transfer is still
  # a valid prefix, so a stopped run keeps what it received. The headers come from seg.hdr, written before the body.
  local seg="$1" start="$2" len="$3" have st cr
  if [[ -s "$seg.tmp" && -f "$seg.hdr" ]]; then
    have=$(fsize "$seg")
    st=$(tr -d '\r' < "$seg.hdr" | awk '/^HTTP\// {c=$2} END {print c}')
    cr=$(tr -d '\r' < "$seg.hdr" | awk 'tolower($1)=="content-range:" {v=$3} END {print v}')
    if [[ "$st" == 206 && "$cr" == "$(( start + have ))-"* ]] && (( have < len )); then
      head -c "$(( len - have ))" "$seg.tmp" >> "$seg"
    fi
  fi
  rm -f "$seg.tmp" "$seg.hdr"
}

fetch_seg() {  # rel size md5 url idx: one byte range of a file (SEG_MB>0)
  local rel="$1" size="$2" md5="$3" url="$4" i="$5" seg start end len have try code rc wait
  seg=$(segname "$rel" "$i"); start=$(( i * SEGB )); end=$(( start + SEGB - 1 ))
  (( end < size )) || end=$(( size - 1 ))
  len=$(( end - start + 1 ))
  mkdir -p "$(dirname "$seg")"
  keep_tmp "$seg" "$start" "$len"   # bytes from a transfer that an earlier, stopped run did not get to append
  for try in $(seq 1 "$TRIES"); do
    have=$(fsize "$seg")
    if (( have > len )); then rm -f "$seg"; have=0; fi
    if (( have == len )); then break; fi
    if (( $(free_bytes) - (len - have) < MIN_FREE_GB * 1073741824 )); then echo "STOP low disk: $rel segment $i does not fit above the ${MIN_FREE_GB} GiB floor"; return 1; fi
    # Fresh redirect every attempt; --max-filesize stops a server that ignores the Range and sends the whole file.
    rc=0
    code=$(curl -sSL --fail --connect-timeout 30 --speed-limit 10000 --speed-time 300 --max-filesize "$(( len - have ))" \
                -r "$(( start + have ))-$end" -D "$seg.hdr" -o "$seg.tmp" -w '%{http_code}' "$url") || rc=$?
    keep_tmp "$seg" "$start" "$len"
    (( $(fsize "$seg") == len )) && break
    if [[ "$code" == 429 || "$code" == 503 ]]; then wait=$(( 60 * try + RANDOM % 60 )); (( wait < 900 )) || wait=900
    else wait=$(( try * 10 )); fi
    echo "retry $try $rel segment $i (curl exit $rc, http $code, at $(fsize "$seg") of $len bytes; sleep ${wait}s)"
    sleep "$wait"
  done
  if (( $(fsize "$seg") != len )); then echo "FAILED $rel segment $i: $(fsize "$seg") of $len bytes"; return 1; fi
  assemble "$rel" "$size" "$md5"
}

split_partial() {  # rel size: move a short file left at the final name into segment files (its bytes are a valid prefix)
  local rel="$1" size="$2" out="$DEST/$1" have n i
  have=$(fsize "$out")
  if [[ -n "$(find "$out" -mmin -10)" ]]; then echo "ABORT: $rel changed in the last 10 min; another downloader may be writing it"; return 1; fi
  if [[ -d "$out.segs" ]]; then echo "ABORT: $rel has both a short file and $out.segs"; return 1; fi
  mkdir -p "$out.segs"; n=$(( (have + SEGB - 1) / SEGB ))
  for (( i = 0; i < n; i++ )); do   # SEGB is a multiple of 1 KiB
    dd if="$out" of="$(segname "$rel" "$i")" bs=1K skip=$(( i * SEGB / 1024 )) count=$(( SEGB / 1024 )) status=none
  done
  rm -f "$out"; echo "split $rel: $have of $size bytes into $n segments"
}
export -f fetch fetch_seg keep_tmp assemble fsize free_bytes md5_cached nseg segname
export DEST CACHE MIN_FREE_GB TRIES SEGB

status=0
if (( SEGB == 0 )); then
  xargs -d '\n' -P "$JOBS" -n 1 bash -c 'IFS=$'"'\t'"' read -r rel size md5 url <<<"$1"; fetch "$rel" "$size" "$md5" "$url"' _ \
    < "$LIST" || status=$?
else
  UNITS="$DEST/.units_$CORPUS.tsv"
  for round in 1 2 3; do   # a file whose md5 fails is deleted and fetched again, at most twice
    : > "$UNITS"
    while IFS=$'\t' read -r rel size md5 url; do
      out="$DEST/$rel"
      if [[ -f "$out" ]]; then
        cur=$(fsize "$out")
        if (( cur == size )); then
          [[ "$(md5_cached "$rel")" == "$md5" ]] && continue
          echo "md5 mismatch $rel: deleting it"; rm -f "$out"
        elif (( cur > size )); then rm -f "$out"
        else split_partial "$rel" "$size" || { status=1; continue; }
        fi
      fi
      n=$(nseg "$size")
      for (( i = 0; i < n; i++ )); do printf '%s\t%s\t%s\t%s\t%s\n' "$rel" "$size" "$md5" "$url" "$i" >> "$UNITS"; done
    done < "$LIST"
    [[ -s "$UNITS" ]] || break
    echo "$(date -u +%FT%TZ) round $round: $(wc -l < "$UNITS") segments of up to $SEGB bytes, $JOBS at a time"
    # Failed segments and md5 failures are retried in the next round; the manifest decides the exit status.
    xargs -d '\n' -P "$JOBS" -n 1 bash -c 'IFS=$'"'\t'"' read -r rel size md5 url i <<<"$1"; fetch_seg "$rel" "$size" "$md5" "$url" "$i"' _ \
      < "$UNITS" || echo "$(date -u +%FT%TZ) round $round: some segments or files failed (xargs exit $?)"
    while IFS=$'\t' read -r rel size md5 url; do assemble "$rel" "$size" "$md5" || true; done < "$LIST"
  done
  rm -f "$UNITS"
fi

# 2. Manifest: one row per listed file, from the files on disk (md5 from the cache, computed if missing).
{
  printf 'path\tbytes\tmd5\tok\texpected_bytes\texpected_md5\tsource\n'
  while IFS=$'\t' read -r rel size md5 url; do
    if [[ -f "$DEST/$rel" ]]; then b=$(fsize "$DEST/$rel"); m=$( (( b == size )) && md5_cached "$rel" || echo -); else b=$(held "$rel"); m=-; fi
    ok=0; [[ "$b" == "$size" && "$m" == "$md5" ]] && ok=1
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$rel" "$b" "$m" "$ok" "$size" "$md5" "$url"
  done < "$LIST"
} > "$MANIFEST.tmp"
# The manifest exists only when every file is ok (later jobs wait for it); otherwise the *.incomplete.tsv name.
n_ok=$(awk -F'\t' 'NR>1 && $4==1' "$MANIFEST.tmp" | wc -l); n_all=$(( $(wc -l < "$MANIFEST.tmp") - 1 ))
if (( n_ok == n_all )); then
  mv "$MANIFEST.tmp" "$MANIFEST"; rm -f "$INCOMPLETE"; out="$MANIFEST"
else
  rm -f "$MANIFEST"; mv "$MANIFEST.tmp" "$INCOMPLETE"; out="$INCOMPLETE"; status=1
fi
echo "$(date -u +%FT%TZ) manifest: $n_ok/$n_all ok -> $out; $(du -sh "$DEST/$CDIR" | cut -f1) in $DEST/$CDIR"
exit "$status"
