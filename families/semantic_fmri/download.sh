#!/usr/bin/env bash
# Data for Tang et al. 2023 (HuthLab/semantic-decoding@6b25dd5), subjects S1-S3 = OpenNeuro UTS01-UTS03.
#
# SUBJECTS lists repo ID : OpenNeuro ID pairs (default "S1:UTS01 S2:UTS02 S3:UTS03"). S1 = UTS01 by voxel count;
# S2 = UTS02 and S3 = UTS03 by ROI geometry (SPEC.md section 1a, map_subjects.py, 2026-12-04): the repo's ROI
# indices form two compact bilateral clusters only under the matching subject's cortical mask.
#
#   box      data_train.zip, data_test.zip, data_lm.zip from utexas.box.com (about 2.2 GB) -> zips/, sha256 in zips/SHA256SUMS.
#            HEAD on these URLs returns 404, so plain GET with Range resume (curl -C -) is used.
#            Box (app.box.com) is blocked from some networks (TLS reset seen on 2026-12-04). Then run this stage on
#            a machine that reaches Box and copy the zips over (SHA256SUMS travels with them and is re-checked here):
#              SYNAPTEXT_DATA=<dir> STAGES=box bash families/semantic_fmri/download.sh
#              rsync -a <dir>/tang2023/zips/ <host>:$SYNAPTEXT_DATA/tang2023/zips/
#   extract  unzip -x '__MACOSX/*' into $SYNAPTEXT_DATA/tang2023/ (data_train/, data_test/, data_lm/), after checking the
#            zip has no absolute, '..' or symlink entries.
#   s3       anonymous OpenNeuro S3 over HTTPS (ListObjectsV2, then GET; S3_BASE, default the global
#            s3.amazonaws.com endpoint, see the note at S3=), mirrored by key under openneuro/:
#              ds003020/derivatives/TextGrids/                (84, shared)
#              ds004510/derivative/TextGrids/                 (11, shared)
#              per subject <UTS> of SUBJECTS:
#              ds003020/derivatives/preprocessed_data/<UTS>/<story>.hf5  for the 82 training stories of
#                sess_to_story.json sessions 2-12,14,15,18,20 (train_EM.py default; UTS01 17.8 GB, UTS02 20.7 GB,
#                UTS03 21.0 GB)
#              ds004510/derivative/preprocessed_data/<UTS>/   (17; about 1 GB each)
#              ds003020/derivatives/pycortex-db/<UTS>/transforms/<UTS>_auto/mask_thick.nii.gz
#            Size is checked against the listing; md5 too when the S3 ETag is a plain md5 (single-part upload).
#   link     relative symlinks into the upstream layout: data_train/train_response/<ID>/<story>.hf5,
#            data_train/train_stimulus/<story>.TextGrid, data_test/test_response/<ID>/<exp>/<task>.hf5,
#            data_test/test_stimulus/<exp>/<name>.TextGrid. Point the clone's data_* at $SYNAPTEXT_DATA/tang2023/data_*.
#   trcheck  first dimension of each training .hf5 must be the respdict.json TR count minus 20 (upstream pads 5 and
#            trims 5+TRIM / TRIM with TRIM = 5, see tr_check.py); per subject, the voxel count is the same in every
#            file, equals the subject's mask_thick.nii.gz count, and lies above the ROIs/<ID>.json indices.
#            Needs h5py: $SYNAPTEXT_ROOT/envs/tang2023 (families/semantic_fmri/setup.sh env) if present, else
#            $SYNAPTEXT_ROOT/envs/semantic_fmri; TANG_PY overrides.
#   manifest $SYNAPTEXT_DATA/tang2023/MANIFEST.tsv, written only when every file is ok (else MANIFEST.incomplete.tsv;
#            a previous MANIFEST.tsv is then kept only if every one of its rows is still ok)
#
# Resumable and idempotent; writes nothing outside $SYNAPTEXT_DATA/tang2023. Data licence: CC0 (OpenNeuro);
# Box zips from the authors' README. Usage (SYNAPTEXT_ROOT / SYNAPTEXT_DATA / SYNAPTEXT_RUNS set, or the default workspace):
#   nohup nice -n 10 bash families/semantic_fmri/download.sh > $SYNAPTEXT_RUNS/_downloads/tang2023.log 2>&1 &
# Env: STAGES (default all), SUBJECTS, JOBS (S3 streams, default 4), MIN_FREE_GB (GiB floor, default 150), TANG_PY, S3_BASE,
#      SPEED_LIMIT / SPEED_TIME (an S3 transfer slower than SPEED_LIMIT bytes/s for SPEED_TIME s is dropped and
#      resumed on a new connection; default 10000 / 300). From the retired shared server single S3 connections
#      sometimes stalled at 20-30 KB/s while a fresh one got 0.3-0.9 MB/s (2026-12-04), so SPEED_LIMIT=100000
#      SPEED_TIME=60 helps.
set -euo pipefail
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
: "${SYNAPTEXT_DATA:?source env.sh first}"
DEST="$SYNAPTEXT_DATA/tang2023"
ZIPS="$DEST/zips"
OND="$DEST/openneuro"
STAGES=${STAGES:-box extract s3 link trcheck manifest}
JOBS=${JOBS:-4}
SPEED_LIMIT=${SPEED_LIMIT:-10000}
SPEED_TIME=${SPEED_TIME:-300}
MIN_FREE_GB=${MIN_FREE_GB:-150}
SUBJECTS=${SUBJECTS:-S1:UTS01 S2:UTS02 S3:UTS03}
SESSIONS=${SESSIONS:-2 3 4 5 6 7 8 9 10 11 12 14 15 18 20}
# Public OpenNeuro bucket, path-style. Neither endpoint was reliably faster from the retired shared server on
# 2026-12-04 (UTC):
#   global   s3.amazonaws.com            to ~10:10  about 0.4 MB/s per stream, then about 27 KB/s per stream
#   regional s3.us-east-1.amazonaws.com  10:50-10:55  6.1 MiB/s with 8 streams; 10:58-11:03  4.6 MiB/s with 4
#   regional                             ~15:14  about 0.4 MiB/s with 4 streams (stalls, retries up to 9)
#   one-stream 15 s GETs 15:15-15:20   regional 0.58 and 1.0 MB/s; global 2.9 and 3.6 MB/s
#   global                               15:33-15:35  7.3 MiB/s with 4 streams
# The default is the global endpoint, the latest and fastest reading. If transfers stall (many "retry" lines, a
# low rate), stop the run and restart it with S3_BASE=https://s3.us-east-1.amazonaws.com/openneuro.org (or back).
# Both serve the same objects, ETags and sizes, so partial files resume across the switch.
S3=${S3_BASE:-https://s3.amazonaws.com/openneuro.org}
mkdir -p "$ZIPS"
SELF_DIR=$(cd "$(dirname "$0")" && pwd)
# Never run our helpers under a system python3: a shared machine's may load another project's site hooks at
# startup, which -I does not stop. With env.sh sourced (SYNAPTEXT_ROOT set) a bench env interpreter is required;
# elsewhere (e.g. the Box stage on a Mac) python3 is used.
if [[ -n "${SYNAPTEXT_ROOT:-}" ]]; then
  PYI=""
  for e in core tang2023; do [[ -x "$SYNAPTEXT_ROOT/envs/$e/bin/python" ]] && { PYI="$SYNAPTEXT_ROOT/envs/$e/bin/python"; break; }; done
  [[ -n "$PYI" ]] || { echo "no bench env python under $SYNAPTEXT_ROOT/envs (core or tang2023)"; exit 2; }
else
  PYI=python3
fi

# name  expected_bytes  url   (sizes from ranged GETs on 2026-12-03)
BOX="data_train 29389 https://utexas.box.com/shared/static/3go1g4gcdar2cntjit2knz5jwr3mvxwe.zip
data_test 3289188 https://utexas.box.com/shared/static/ae5u0t3sh4f46nvmrd3skniq0kk2t5uh.zip
data_lm 2180654319 https://utexas.box.com/shared/static/7ab8qm5e3i0vfsku0ee4dc6hzgeg7nyh.zip"

fsize() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || echo 0; }
fmtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1"; }
free_bytes() { df -Pk "$DEST" | awk 'NR==2 {printf "%.0f\n", $4 * 1024}'; }   # %.0f: mawk prints 2.9e+12 for a 2.7 TB disk
sha256_of() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
has() { [[ " $STAGES " == *" $1 "* ]]; }
CACHE="$DEST/.hash_cache.tsv"; touch "$CACHE"
hash_cached() {  # algo rel -> hash of $DEST/rel, cached by path, size and mtime
  local algo="$1" rel="$2" f="$DEST/$2" size mtime hit sum
  size=$(fsize "$f"); mtime=$(fmtime "$f")
  hit=$(awk -F'\t' -v a="$algo" -v p="$rel" -v s="$size" -v m="$mtime" '$1==a && $2==p && $3==s && $4==m {h=$5} END {print h}' "$CACHE")
  if [[ -n "$hit" ]]; then echo "$hit"; return; fi
  if [[ "$algo" == sha256 ]]; then sum=$(sha256_of "$f"); else sum=$(md5sum "$f" | cut -d' ' -f1); fi
  printf '%s\t%s\t%s\t%s\t%s\n' "$algo" "$rel" "$size" "$mtime" "$sum" >> "$CACHE"
  echo "$sum"
}
check_floor() {  # extra_bytes_needed
  if (( $(free_bytes) - $1 < MIN_FREE_GB * 1073741824 )); then
    echo "ABORT: $(( $(free_bytes) >> 30 )) GiB free, $(( $1 >> 30 )) GiB still to fetch, floor ${MIN_FREE_GB} GiB"; exit 2
  fi
}

# ---------------------------------------------------------------------------------------------- box
if has box; then
  box_failed=0
  while read -r name size url; do
    out="$ZIPS/$name.zip"
    for try in 1 2 3 4 5; do
      cur=$(fsize "$out")
      if (( cur > size )); then rm -f "$out"; cur=0; fi
      if (( cur == size )); then break; fi
      check_floor $(( size - cur ))
      curl -sSL --fail --connect-timeout 30 --max-time 7200 --speed-limit 10000 --speed-time 300 -C - -o "$out" "$url" \
        || { echo "box retry $try $name (curl exit $?)"; sleep $(( try * 5 )); }
    done
    if [[ "$(fsize "$out")" != "$size" ]]; then
      echo "BOX FAILED $name: $(fsize "$out") of $size bytes"; box_failed=1; continue
    fi
    sum=$(hash_cached sha256 "zips/$name.zip")
    rec=$(awk -v f="$name.zip" '$2==f {print $1}' "$ZIPS/SHA256SUMS" 2>/dev/null || true)
    if [[ -z "$rec" ]]; then printf '%s  %s\n' "$sum" "$name.zip" >> "$ZIPS/SHA256SUMS"; echo "box ok $name.zip sha256 $sum (recorded)"
    elif [[ "$rec" == "$sum" ]]; then echo "box ok $name.zip sha256 $sum (matches SHA256SUMS)"
    else echo "BOX SHA256 MISMATCH $name.zip: $sum vs recorded $rec"; box_failed=1; fi
  done <<<"$BOX"
  if (( box_failed )); then
    echo "Box step incomplete. If Box is unreachable here, run on another machine:"
    echo "  SYNAPTEXT_DATA=<dir> STAGES=box bash families/semantic_fmri/download.sh"
    echo "  rsync -a <dir>/tang2023/zips/ <this host>:$ZIPS/"
    exit 3
  fi
fi

# ------------------------------------------------------------------------------------------ extract
if has extract; then
  while read -r name size url; do
    zip="$ZIPS/$name.zip"; marker="$ZIPS/.extracted_$name"
    if [[ "$(fsize "$zip")" != "$size" ]]; then echo "extract skip $name (zip missing or incomplete)"; continue; fi
    sum=$(hash_cached sha256 "zips/$name.zip")
    rec=$(awk -v f="$name.zip" '$2==f {print $1}' "$ZIPS/SHA256SUMS" 2>/dev/null || true)
    if [[ -n "$rec" && "$rec" != "$sum" ]]; then echo "EXTRACT REFUSED $name: sha256 $sum vs recorded $rec"; exit 4; fi
    if [[ -f "$marker" && "$(cat "$marker")" == "$sum" ]]; then echo "extract skip $name (done)"; continue; fi
    unpacked=$("$PYI" -I - "$zip" "$name" <<'PY'
import stat, sys, zipfile
z, top = zipfile.ZipFile(sys.argv[1]), sys.argv[2]
total = 0
for i in z.infolist():
    n = i.filename
    if n.startswith("__MACOSX/"):
        continue
    if n.startswith("/") or ".." in n.split("/") or stat.S_ISLNK(i.external_attr >> 16):
        raise SystemExit(f"refusing {sys.argv[1]}: unsafe entry {n!r}")
    if n.split("/")[0] != top:
        raise SystemExit(f"refusing {sys.argv[1]}: entry {n!r} outside {top}/")
    total += i.file_size
print(total)
PY
)
    check_floor "$unpacked"
    unzip -q -o "$zip" -x '__MACOSX/*' -d "$DEST"
    echo "$sum" > "$marker"
    echo "extract ok $name -> $DEST/$name ($(du -sh "$DEST/$name" | cut -f1))"
  done <<<"$BOX"
fi

# ----------------------------------------------------------------------------------------------- s3
if has s3; then
  LIST="$DEST/.s3_listing.tsv"
  "$PYI" -I - "$S3" "$DEST/data_train/sess_to_story.json" "$SESSIONS" "$LIST.tmp" "$SUBJECTS" <<'PY'
import json, re, sys, time, urllib.parse, urllib.request
base, s2s_path, sessions, out = sys.argv[1], sys.argv[2], sys.argv[3].split(), sys.argv[4]
subjects = [p.split(":")[-1] for p in sys.argv[5].split()]
assert subjects and all(re.fullmatch(r"UTS0[1-3]", u) for u in subjects), f"bad SUBJECTS: {sys.argv[5]}"
def get(url):
    for attempt in range(8):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read().decode()
        except Exception as e:  # S3 TLS handshakes time out now and then
            print(f"listing retry {attempt + 1}: {e}", file=sys.stderr); time.sleep(5 * (attempt + 1))
    raise SystemExit(f"S3 listing failed: {url}")
def ls(prefix):
    rows, token = [], None
    while True:
        u = f"{base}?list-type=2&max-keys=1000&prefix={urllib.parse.quote(prefix)}"
        if token:
            u += "&continuation-token=" + urllib.parse.quote(token)
        x = get(u)
        for blk in re.findall(r"<Contents>(.*?)</Contents>", x, re.S):
            k = re.search(r"<Key>([^<]+)</Key>", blk).group(1)
            s = int(re.search(r"<Size>(\d+)</Size>", blk).group(1))
            e = re.search(r"<ETag>([^<]+)</ETag>", blk).group(1).replace("&quot;", "").strip('"')
            if not k.endswith("/"):
                rows.append((k, s, e))
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return rows
        token = m.group(1)
s2s = json.load(open(s2s_path))
stories = [st for s in sessions for st in s2s[s]]
assert len(stories) == 82 and len(set(stories)) == 82, f"expected 82 unique training stories, got {len(stories)}"
def ls_n(prefix, n):
    r = ls(prefix)
    assert len(r) == n, f"{prefix}: {len(r)} objects, expected {n}"
    return r
rows = ls_n("ds003020/derivatives/TextGrids/", 84) + ls_n("ds004510/derivative/TextGrids/", 11)
for uts in subjects:
    train = {f"ds003020/derivatives/preprocessed_data/{uts}/{st}.hf5" for st in stories}
    sub = [r for r in ls(f"ds003020/derivatives/preprocessed_data/{uts}/") if r[0] in train]
    missing = train - {r[0] for r in sub}
    assert not missing, f"training stories not on S3: {sorted(missing)}"
    sub += ls_n(f"ds004510/derivative/preprocessed_data/{uts}/", 17)
    sub += ls_n(f"ds003020/derivatives/pycortex-db/{uts}/transforms/{uts}_auto/mask_thick.nii.gz", 1)
    print(f"S3: {uts} {len(sub)} objects, {sum(r[1] for r in sub) / 1e9:.2f} GB", file=sys.stderr)
    rows += sub
with open(out, "w") as fh:
    for r in rows:
        fh.write("\t".join(map(str, r)) + "\n")
print(f"S3: {len(rows)} objects, {sum(r[1] for r in rows) / 1e9:.2f} GB listed", file=sys.stderr)
PY
  mv "$LIST.tmp" "$LIST"
  need=0
  while IFS=$'\t' read -r key size etag; do
    have=$(fsize "$OND/$key"); if (( have < size )); then need=$(( need + size - have )); fi
  done < "$LIST"
  check_floor "$need"
  echo "S3: $(( need / 1000000 )) MB to fetch with $JOBS streams; $(( $(free_bytes) >> 30 )) GiB free"
  fetch() {  # key size etag
    local key="$1" size="$2" etag="$3" out="$OND/$1" rel="openneuro/$1" cur try restart
    mkdir -p "$(dirname "$out")"
    for restart in 1 2; do
      for try in $(seq 1 20); do
        cur=$(fsize "$out")
        if (( cur > size )); then rm -f "$out"; cur=0; fi
        if (( cur == size )); then break; fi
        if (( $(free_bytes) - (size - cur) < MIN_FREE_GB * 1073741824 )); then echo "STOP low disk: $key does not fit above the ${MIN_FREE_GB} GiB floor"; return 1; fi
        curl -sS --fail --connect-timeout 30 --speed-limit "$SPEED_LIMIT" --speed-time "$SPEED_TIME" -C - -o "$out" "$S3/$key" \
          || { echo "retry $try $key (curl exit $?, at $(fsize "$out") of $size bytes)"; sleep $(( try * 5 )); }
      done
      cur=$(fsize "$out")
      if (( cur != size )); then echo "FAILED $key: $cur of $size bytes"; return 1; fi
      if [[ ! "$etag" =~ ^[0-9a-f]{32}$ ]]; then echo "ok $key (size; multipart ETag)"; return 0; fi
      if [[ "$(hash_cached md5 "$rel")" == "$etag" ]]; then echo "ok $key (size+md5)"; return 0; fi
      echo "md5 mismatch $key, refetching (restart $restart)"; rm -f "$out"
    done
    echo "FAILED $key: md5 mismatch twice"; return 1
  }
  export -f fetch fsize fmtime free_bytes hash_cached sha256_of; export DEST OND S3 CACHE MIN_FREE_GB SPEED_LIMIT SPEED_TIME
  s3_status=0
  tr '\t' ' ' < "$LIST" | xargs -P "$JOBS" -L 1 bash -c 'fetch "$@"' _ || s3_status=$?
  echo "S3 fetch exit $s3_status; $(du -sh "$OND" | cut -f1) in $OND"
fi

# --------------------------------------------------------------------------------------------- link
if has link; then
  lnk() {  # target_abs link_abs ; relative symlink, never replaces a regular file
    local t="$1" l="$2"
    [[ -f "$t" ]] || return 0
    mkdir -p "$(dirname "$l")"
    if [[ -e "$l" && ! -L "$l" ]]; then echo "link skip $l (regular file exists)"; return 0; fi
    ln -sfn "$("$PYI" -I -c 'import os,sys; print(os.path.relpath(sys.argv[1], os.path.dirname(sys.argv[2])))' "$t" "$l")" "$l"
  }
  n=0
  for pair in $SUBJECTS; do
    id=${pair%%:*}; uts=${pair#*:}
    for f in "$OND"/ds003020/derivatives/preprocessed_data/"$uts"/*.hf5; do
      [[ -e "$f" ]] || continue; lnk "$f" "$DEST/data_train/train_response/$id/$(basename "$f")"; n=$((n + 1)); done
    for f in "$OND"/ds004510/derivative/preprocessed_data/"$uts"/*/*.hf5; do
      [[ -e "$f" ]] || continue
      lnk "$f" "$DEST/data_test/test_response/$id/${f#"$OND"/ds004510/derivative/preprocessed_data/"$uts"/}"; n=$((n + 1)); done
  done
  for f in "$OND"/ds003020/derivatives/TextGrids/*.TextGrid; do
    [[ -e "$f" ]] || continue; lnk "$f" "$DEST/data_train/train_stimulus/$(basename "$f")"; n=$((n + 1)); done
  for f in "$OND"/ds004510/derivative/TextGrids/*/*.TextGrid; do
    [[ -e "$f" ]] || continue; lnk "$f" "$DEST/data_test/test_stimulus/${f#"$OND"/ds004510/derivative/TextGrids/}"; n=$((n + 1)); done
  echo "link: $n symlinks in data_train/ and data_test/"
fi

# ------------------------------------------------------------------------------------------ trcheck
if has trcheck; then
  PY=${TANG_PY:-${SYNAPTEXT_ROOT:-/nonexistent}/envs/tang2023/bin/python}
  [[ -n "${TANG_PY:-}" || -x "$PY" ]] || PY=${SYNAPTEXT_ROOT:-/nonexistent}/envs/semantic_fmri/bin/python
  if [[ -x "$PY" ]] && "$PY" -I -c 'import h5py' 2>/dev/null; then
    # shellcheck disable=SC2086  # SUBJECTS is a word list
    OMP_NUM_THREADS=1 "$PY" -I "$SELF_DIR/tr_check.py" "$DEST" "$SESSIONS" $SUBJECTS && echo "trcheck: all ok" \
      || echo "TRCHECK FAILED (see $DEST/TR_CHECK.tsv)"
  else
    echo "trcheck skipped: no python with h5py at $PY (see header)"
  fi
fi

# ----------------------------------------------------------------------------------------- manifest
if has manifest; then
  {
    printf 'path\tbytes\thash\thash_type\tok\texpected_bytes\texpected_hash\tsource\n'
    while read -r name size url; do
      rel="zips/$name.zip"; b=$(fsize "$DEST/$rel")
      rec=$(awk -v f="$name.zip" '$2==f {print $1}' "$ZIPS/SHA256SUMS" 2>/dev/null || true)
      h=-; [[ "$b" == "$size" ]] && h=$(hash_cached sha256 "$rel")
      ok=0; [[ "$b" == "$size" && -n "$rec" && "$h" == "$rec" ]] && ok=1
      printf '%s\t%s\t%s\tsha256\t%s\t%s\t%s\t%s\n' "$rel" "$b" "$h" "$ok" "$size" "${rec:--}" "$url"
    done <<<"$BOX"
    if [[ -f "$DEST/.s3_listing.tsv" ]]; then
      while IFS=$'\t' read -r key size etag; do
        rel="openneuro/$key"; b=$(fsize "$DEST/$rel")
        if [[ "$etag" =~ ^[0-9a-f]{32}$ ]]; then
          ht=md5; h=-; [[ "$b" == "$size" ]] && h=$(hash_cached md5 "$rel")
          ok=0; [[ "$b" == "$size" && "$h" == "$etag" ]] && ok=1
        else
          ht=size; h=-; ok=0; [[ "$b" == "$size" ]] && ok=1
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$rel" "$b" "$h" "$ht" "$ok" "$size" "$etag" "$S3/$key"
      done < "$DEST/.s3_listing.tsv"
    fi
  } > "$DEST/MANIFEST.tsv.tmp"
  # MANIFEST.tsv exists only when every file is ok (later jobs wait for it); otherwise MANIFEST.incomplete.tsv.
  n_ok=$(awk -F'\t' 'NR>1 && $5==1' "$DEST/MANIFEST.tsv.tmp" | wc -l | tr -d ' '); n_all=$(( $(wc -l < "$DEST/MANIFEST.tsv.tmp") - 1 ))
  if (( n_ok == n_all )); then
    mv "$DEST/MANIFEST.tsv.tmp" "$DEST/MANIFEST.tsv"; rm -f "$DEST/MANIFEST.incomplete.tsv"
    echo "manifest: $n_ok/$n_all ok -> $DEST/MANIFEST.tsv"
  else
    # Keep a previous complete MANIFEST.tsv (e.g. S1 only) while a larger set is still incomplete, but only if
    # every row it lists is still ok now.
    if [[ -f "$DEST/MANIFEST.tsv" ]] && awk -F'\t' 'NR == FNR { if (FNR > 1 && $5 == 1) ok[$1] = 1; next }
         FNR > 1 && !($1 in ok) { bad = 1 } END { exit bad }' "$DEST/MANIFEST.tsv.tmp" "$DEST/MANIFEST.tsv"; then
      echo "manifest: previous MANIFEST.tsv kept ($(( $(wc -l < "$DEST/MANIFEST.tsv") - 1 )) rows, all still ok)"
    else
      rm -f "$DEST/MANIFEST.tsv"
    fi
    mv "$DEST/MANIFEST.tsv.tmp" "$DEST/MANIFEST.incomplete.tsv"
    echo "manifest: $n_ok/$n_all ok -> $DEST/MANIFEST.incomplete.tsv"; exit 1
  fi
fi
