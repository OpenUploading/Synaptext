#!/usr/bin/env bash
# Every family's documented setup, as a newcomer runs it from the public snapshot:
#   bash tests/families_public.sh PUBLIC WORKDIR [LEFT_OUT]
# PUBLIC is a git repository holding the public snapshot (a clone of the public repository, or the development
# repository's export, committed);
# tests/families_public_azure.sh makes it on an Azure ML node. LEFT_OUT, optional, lists the files of the development
# tree that the export leaves out, one path per line. Everything runs under `env -i` in a new HOME (WORKDIR/home), so
# the workspace is WORKDIR/home/.synaptext and nothing of this machine's checkout, workspace or SYNAPTEXT_* variables
# reaches it. Taken from this machine: git, cargo (with RUSTUP_HOME when it is a rustup proxy), maturin, uv, the
# system's tools on /usr/bin and /bin, and the caches that change no result (UV_CACHE_DIR, CARGO_BUILD_JOBS).
#
# 1. The clone of PUBLIC, the wheel from scripts/wheel/build.sh in it, and README's wheel block (`pip install`,
#    `synaptext setup core`) in a new venv: the `synaptext` every family step then uses.
# 2. The files the families share (families/SETUP.md, lib/, sites/) must not name a file the export left out, prose
#    included. Then for every directory under families/ that holds a SPEC.md (the families), in the clone:
#    - static: the family's files must not name a file the export left out (LEFT_OUT). A name in code (`.sh`, `.py`,
#      `.toml`, `.lock`, `.txt`, `.tsv`) fails; a name in prose (`.md`) is listed as a mention.
#    - a family with no setup.sh has no setup entry: it is listed with the experiments pipeline/experiments.toml gives
#      it (none means plan only), and nothing runs.
#    - else families/SETUP.md's contract, for its experiments (`synaptext list --json`): `need` and `env` for each;
#      for each dataset, `data` with SYNAPTEXT_YES=1 when `synaptext fetch <dataset> --dry-run` lists at most
#      FAMILIES_PUBLIC_DATA_MAX_GB (default 15) GB (for a dataset of URLs, which the dry run does not list, the sum of
#      the `size` fields of pipeline/datasets/<dataset>.toml), else `data` without approval (it must stop with exit 4 and say what
#      it would fetch) and `data --check`; then `prepare` for each experiment whose datasets are all there, else
#      `prepare --check`.
# Every step runs with SYNAPTEXT_REASON_FILE set. Its result is `ok` (exit 0), `not done` (a `--check` step's exit 1),
# `stopped` (exit 3 or 4 with the reason line the contract requires), `not covered` (exit 2 with a reason for an
# experiment the family's setup.sh does not cover, which `synaptext measure` reports as not supported) or `FAILED`: any
# other exit, a stop with no reason, a Python traceback in its output, a left-out file named in its output, or a development path in its output:
# one of FAMILIES_PUBLIC_DEV_PATHS (colon-separated, from the caller) or an absolute /data/ or /mnt/ path, which a
# newcomer's machine does not have.
# FAMILIES_PUBLIC_APT=1 (as root, with apt-get) installs the packages a step's exit-3 stop names in its `apt-get
# install` hint and runs that step once more, as a newcomer following the hint would; the stop stays in the table.
# Each step prints one `[family]` line: family, step, exit, seconds, the change in used disk (GiB), result, reason.
# The table of them all closes the log. Exit status: 0 when no step failed, else 1.
set -uo pipefail

[[ $# -ge 2 && $# -le 3 ]] || { echo "usage: bash tests/families_public.sh PUBLIC WORKDIR [LEFT_OUT]" >&2; exit 2; }
src=$(cd "$1" && pwd)
[[ -d "$src/.git" ]] || { echo "$src is not a git repository (commit the exported snapshot first)" >&2; exit 2; }
mkdir -p "$2"
work=$(cd "$2" && pwd)
left_out=${3:-}
max_gb=${FAMILIES_PUBLIC_DATA_MAX_GB:-15}
home="$work/home"
tools="$work/tools"
logs="$work/logs"
rm -rf "$home" "$tools" "$logs"
mkdir -p "$home" "$tools" "$logs"
for t in git cargo maturin uv; do
  p=$(command -v "$t") || { echo "families public: $t is not installed (a prerequisite)" >&2; exit 1; }
  ln -s "$p" "$tools/$t"
done
for t in rustc rustup; do
  if p=$(command -v "$t"); then ln -s "$p" "$tools/$t"; fi
done
rustup_home=""
if command -v rustup >/dev/null; then rustup_home=${RUSTUP_HOME:-$HOME/.rustup}; fi

run_clean() {   # CMDS [VAR=VALUE...]: CMDS under env -i in the new HOME, with the given variables as well
  local cmds=$1; shift
  env -i HOME="$home" USER="${USER:-user}" LANG=C.UTF-8 TERM=dumb \
    PATH="$home/venv/bin:$home/.local/bin:$home/.cargo/bin:$tools:/usr/local/bin:/usr/bin:/bin" \
    ${rustup_home:+RUSTUP_HOME="$rustup_home"} ${UV_CACHE_DIR:+UV_CACHE_DIR="$UV_CACHE_DIR"} \
    ${CARGO_BUILD_JOBS:+CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS"} ${SYNAPTEXT_JOBS:+SYNAPTEXT_JOBS="$SYNAPTEXT_JOBS"} \
    "$@" bash -c "set -euo pipefail; $cmds" < /dev/null
}
say() { printf '[families %s] %s\n' "$(date -u +%FT%TZ)" "$*"; }
fail() { say "$*"; exit 1; }
used_kib() { df -Pk "$home" | awk 'NR == 2 { print $3 }'; }
t0=$(date +%s)

# 1. the clone and the wheel
clone="$home/Synaptext"
say "clone of $src"
run_clean "git clone -q \"$src\" \"$clone\"" || fail "git clone failed"
wheel_block=$(awk '/^```bash$/ { f = 1; b = ""; next } /^```$/ { if (f && b ~ /pip install dist\/synaptext-/) print b; f = 0; next }
  f { sub(/[[:space:]]+#.*/, ""); b = b $0 "\n" }' "$clone/README.md" | grep -v '^synaptext audit' || true)
[[ -n "$wheel_block" ]] || fail "README.md has no wheel block (\`pip install dist/synaptext-*.whl\`)"
say "wheel: scripts/wheel/build.sh, a new venv, then: $(tr '\n' ';' <<<"$wheel_block")"
run_clean "cd \"$clone\" && scripts/wheel/build.sh && uv venv -q --seed \"\$HOME/venv\" && $wheel_block" \
  > "$logs/wheel.log" 2>&1 || { tail -n 40 "$logs/wheel.log"; fail "the wheel stage failed"; }
say "wheel: ok, $(( $(date +%s) - t0 )) s"
py="$home/venv/bin/python"
bin="$home/venv/bin/synaptext"
[[ -x "$bin" ]] || fail "the wheel installed no synaptext"

# What no newcomer's output may name: the left-out files (full paths, and the names of left-out patches and of other
# long, distinctive file names), the caller's development paths, and absolute /data/ or /mnt/ paths.
pats="$work/left-out.patterns"
: > "$pats"
if [[ -n "$left_out" && -s "$left_out" ]]; then
  while IFS= read -r p; do
    [[ -n "$p" ]] || continue
    printf '%s\n' "$p" >> "$pats"
    b=${p##*/}
    if [[ $b == *.patch || ${#b} -ge 24 ]]; then printf '%s\n' "$b" >> "$pats"; fi
  done < "$left_out"
  sort -u -o "$pats" "$pats"
fi
say "left out by the export: $( [[ -n "$left_out" ]] && wc -l < "$left_out" || echo 0) files, $(wc -l < "$pats") patterns"
devpats="$work/dev.patterns"
tr ':' '\n' <<<"${FAMILIES_PUBLIC_DEV_PATHS:-}" | grep -v '^$' > "$devpats" || true

table="$work/table.tsv"
printf 'family\tstep\texit\tseconds\tdisk_gib\tresult\treason\n' > "$table"
failed=0
row() {   # family step exit seconds disk result reason
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$@" >> "$table"
  say "[family] $1 | $2 | exit $3 | $4 s | $5 GiB | $6${7:+ | $7}"
  [[ $6 != FAILED ]] || failed=1
}
# scan LOG: the first offending line of LOG, with what it is, or nothing
scan() {
  local log=$1 hit
  hit=$(grep -m1 -n 'Traceback (most recent call last)' "$log") && { echo "traceback at line ${hit%%:*}"; return; }
  if [[ -s "$pats" ]]; then
    hit=$(grep -m1 -F -f "$pats" "$log") && { echo "names a left-out file: ${hit:0:200}"; return; }
  fi
  if [[ -s "$devpats" ]]; then
    hit=$(grep -m1 -F -f "$devpats" "$log") && { echo "names a development path: ${hit:0:200}"; return; }
  fi
  hit=$(grep -m1 -E '(^|[[:space:]"'"'"'=:(])/(data|mnt)/' "$log") && { echo "names a path a newcomer lacks: ${hit:0:200}"; return; }
  return 0
}
n=0
# step FAMILY NAME YES ARGS...: `bash families/FAMILY/setup.sh ARGS...` in the clone (YES=1 approves downloads)
step() {
  local fam=$1 name=$2 yes=$3 s u0 rc=0 dt disk reason="" hit result log rf
  shift 3
  n=$(( n + 1 )); log="$logs/$n.$fam.log"; rf="$logs/$n.$fam.reason"
  rm -f "$rf"
  s=$(date +%s); u0=$(used_kib)
  say "start $fam: setup.sh $*"
  run_clean "cd \"$clone\" && bash families/$fam/setup.sh $*" SYNAPTEXT_BIN="$bin" SYNAPTEXT_REASON_FILE="$rf" \
    ${yes:+SYNAPTEXT_YES=1} > "$log" 2>&1 || rc=$?
  dt=$(( $(date +%s) - s ))
  disk=$(awk -v a="$u0" -v b="$(used_kib)" 'BEGIN { printf "%.2f", (b - a) / 1048576 }')
  [[ -s "$rf" ]] && reason=$(head -n 1 "$rf")
  if (( rc == 0 )); then result=ok
  elif (( rc == 1 )) && [[ " $* " == *" --check "* ]]; then result="not done"
  elif (( rc == 2 )) && [[ -n "$reason" && $2 == E* ]]; then result="not covered"
  elif (( rc == 3 || rc == 4 )) && [[ -n "$reason" ]]; then result=stopped
  else
    result=FAILED
    [[ -n "$reason" ]] || reason=$(grep -v '^[[:space:]]*$' "$log" | tail -n 1 | cut -c1-200)
  fi
  if hit=$(scan "$log") && [[ -n "$hit" ]]; then result=FAILED; reason="$hit${reason:+; $reason}"; fi
  if [[ $result == FAILED ]]; then
    say "$fam $name: the last lines of its output:"
    tail -n 25 "$log" | sed 's/^/  | /'
  fi
  row "$fam" "$name" "$rc" "$dt" "$disk" "$result" "$reason"
  # A newcomer installs what a stop names and runs the step again: with FAMILIES_PUBLIC_APT=1 (root, apt-get), the
  # packages of the stop's `apt-get install` hints are installed and the step runs once more, as its own row.
  if [[ $result == stopped && $rc == 3 && ${FAMILIES_PUBLIC_APT:-} == 1 && -z ${_retried:-} ]] &&
     pkgs=$(grep -oE 'apt-get install [^()]+' <<<"$reason" | sed 's/^apt-get install //' | tr ' ' '\n' | grep -v '^$' | sort -u | paste -sd ' ' -) &&
     [[ -n "$pkgs" ]]; then
    say "$fam $name: installing what it names: $pkgs"
    if { [[ -n ${apt_updated:-} ]] || { apt-get update -qq && apt_updated=1; }; } > "$logs/$n.$fam.apt.log" 2>&1 &&
       DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $pkgs >> "$logs/$n.$fam.apt.log" 2>&1; then
      _retried=1 step "$fam" "$name (after apt-get install $pkgs)" "$yes" "$@"; rc=$?
    else
      say "$fam $name: apt-get install $pkgs failed: $(tail -n 2 "$logs/$n.$fam.apt.log" | tr '\n' ' ')"
    fi
  fi
  return "$rc"
}

# 2. the families
run_clean "cd \"$clone\" && synaptext list --json" > "$work/list.json" 2> "$logs/list.err" ||
  fail "synaptext list --json failed in the clone: $(tail -n 3 "$logs/list.err")"
# The files every family shares (families/SETUP.md, lib/, sites/): the same static check, as the row `families`.
shared=$(cd "$clone" && [[ -s "$pats" ]] && git grep -n -F -f "$pats" -- ':(glob)families/*' families/lib families/sites || true)
if [[ -n "$shared" ]]; then row families static - 0 0.00 FAILED "names a left-out file: $(head -n 1 <<<"$shared" | cut -c1-200)"
else row families static - 0 0.00 ok ""
fi
for dir in "$clone"/families/*/; do
  fam=$(basename "$dir")
  [[ -f "$dir/SPEC.md" ]] || continue
  ft=$(date +%s); fu=$(used_kib)
  say "== $fam"
  hits=$(cd "$clone" && [[ -s "$pats" ]] && git grep -n -F -f "$pats" -- "families/$fam" || true)
  code=$(grep -v -E '^[^:]*\.md:' <<<"$hits" | grep -v '^$' || true)
  prose=$(grep -E '^[^:]*\.md:' <<<"$hits" || true)
  if [[ -n "$code" ]]; then
    row "$fam" static - 0 0.00 FAILED "its code names a left-out file: $(head -n 1 <<<"$code" | cut -c1-200)"
  else
    row "$fam" static - 0 0.00 ok "$( [[ -n "$prose" ]] && echo "$(wc -l <<<"$prose" | tr -d ' ') mentions in prose: $(cut -d: -f1 <<<"$prose" | sort -u | tr '\n' ' ')")"
  fi
  exps=$("$py" -I -c 'import json, sys
d = json.load(open(sys.argv[1]))
for e in (d.get("experiments", d) if isinstance(d, dict) else d):
    if e.get("family") == sys.argv[2]:
        print(e["id"], " ".join(x["name"] for x in e.get("datasets", [])))' "$work/list.json" "$fam")
  if [[ ! -f "$dir/setup.sh" ]]; then
    row "$fam" setup.sh - 0 0.00 "no entry" "no families/$fam/setup.sh; experiments: $( [[ -n "$exps" ]] && cut -d' ' -f1 <<<"$exps" | tr '\n' ' ' || echo none, plan only)"
    continue
  fi
  [[ -n "$exps" ]] || { row "$fam" list - 0 0.00 FAILED "setup.sh but no experiment in pipeline/experiments.toml"; continue; }
  while read -r e _; do step "$fam" "need $e" "" need "$e"; done <<<"$exps"
  while read -r e _; do step "$fam" "env $e" "" env "$e"; done <<<"$exps"
  datasets=$(cut -d' ' -f2- <<<"$exps" | tr ' ' '\n' | grep -v '^$' | sort -u)
  for ds in $datasets; do
    size=$(run_clean "cd \"$clone\" && timeout 900 synaptext fetch $ds --dry-run" 2>&1 |
      grep -oE 'listed [0-9]+ files, [0-9.]+ (MB|GB|GiB|TB)' | tail -n 1)
    gb=$(awk '{ v = $4; u = $5; if (u == "MB") v /= 1000; else if (u == "TB") v *= 1000; else if (u == "GiB") v *= 1.0737; print v }' <<<"$size")
    if [[ -z "$gb" && -f "$clone/pipeline/datasets/$ds.toml" ]]; then   # URLs with their sizes in bytes
      gb=$(awk -F' *= *' '$1 == "size" { b += $2; n++ } END { if (n) printf "%.6f", b / 1e9 }' "$clone/pipeline/datasets/$ds.toml")
      [[ -z "$gb" ]] || size="listed $(grep -c '^size *=' "$clone/pipeline/datasets/$ds.toml") files, $gb GB"
    fi
    if [[ -n "$gb" ]] && awk -v g="$gb" -v m="$max_gb" 'BEGIN { exit !(g <= m) }'; then
      say "$ds: ${size#listed }, at most $max_gb GB: downloaded"
      step "$fam" "data $ds" 1 data "$ds"
    else
      say "$ds: ${size:-size not listed}${size:+ (${size#listed })}, over $max_gb GB or unknown: the check-only steps"
      step "$fam" "data $ds (no approval)" "" data "$ds"
      step "$fam" "data $ds --check" "" data "$ds" --check
    fi
  done
  while read -r e dss; do
    have=1
    for ds in $dss; do
      run_clean "cd \"$clone\" && bash families/$fam/setup.sh data $ds --check" SYNAPTEXT_BIN="$bin" >/dev/null 2>&1 || have=""
    done
    if [[ -n "$have" ]]; then step "$fam" "prepare $e" "" prepare "$e"
    else step "$fam" "prepare $e --check" "" prepare "$e" --check
    fi
  done <<<"$exps"
  say "== $fam: $(( $(date +%s) - ft )) s, $(awk -v a="$fu" -v b="$(used_kib)" 'BEGIN { printf "%.2f", (b - a) / 1048576 }') GiB"
done

say "workspace: $(du -sh "$home/.synaptext" 2>/dev/null | cut -f1) in $home/.synaptext"
echo "== families public: every step"
column -t -s $'\t' "$table" 2>/dev/null || cat "$table"
if (( failed )); then
  say "families public: FAILED steps above, $(( $(date +%s) - t0 )) s"
  exit 1
fi
say "families public: every family completed or stopped with its reason, $(( $(date +%s) - t0 )) s"
