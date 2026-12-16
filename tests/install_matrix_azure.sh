#!/usr/bin/env bash
# Azure ML step: the install matrix of the `synaptext` wheel and sdist, built from the public export of the commit
# under test and installed in fresh Ubuntu 22.04 and 24.04 root filesystems with every Python the wheel allows.
# Submit from a clean checkout of the branch under test, alone (AZ_ARCHIVE=1 exports the commit's exact tree):
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh matrix-<sha7> tests/install_matrix_azure.sh
# or as an extra step of every head in a test batch (scripts/azure/pytest_batch.sh), which exports the node's copy:
#   AZ_BATCH_EXTRA=tests/install_matrix_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# then read the summary with
#   scripts/azure/logs.sh <job> | grep -E '^\[matrix\]|install matrix'
#
# On the node:
#   1. The public tree: scripts/release/export_public.sh --check-only (without gitleaks; the export check is a step of
#      its own) on the commit's tree, from HEAD.tar.gz when the job has it, else from the node's copy of the code.
#   2. From that tree, scripts/wheel/release_dist.sh builds and checks the wheel and the sdist, as the release
#      workflow's `wheel` job and tests/wheel_install_azure.sh do (hashed tools; `--zig --compatibility manylinux2014`,
#      so the wheel is tagged manylinux_2_17). The sdist must carry the packaged snapshot. Each is printed by name,
#      size and sha256; they stay on the node.
#   3. The official Ubuntu Base root filesystems of 22.04 and 24.04 (cdimage.ubuntu.com, checked against the release's
#      SHA256SUMS), unpacked side by side. The node has no Docker daemon and the account may not build images, so each
#      is entered with chroot (with its own /proc and device nodes) when the node may mount and make devices, else with
#      proot from the node's apt. The log names which. The node's network is shared; nothing else of the node is visible inside.
# In each root filesystem, as root (as `docker run ubuntu` would be), both at once:
#   4. apt installs what a user is assumed to have: ca-certificates, curl, git, build-essential, python3 and
#      python3-venv. Rust stable comes from rustup's official servers, and uv is the node's own binary, copied in.
#      uv installs the managed Pythons 3.8 to 3.14, the range of the wheel's `requires-python`.
#   5. One cell per Python and artifact, each in a new HOME, run under `env -i`:
#        wheel/pip   every Python (the distro's python3 and 3.8 to 3.14): `python -m venv`, then `pip install` the
#                    wheel. Rust is not on PATH.
#        sdist/pip   the distro's python3: `pip install` the sdist, built by pip with maturin and Rust.
#        sdist/uv    3.8 to 3.14: `uv pip install` the sdist into a `python -m venv` venv. uv builds it once and reuses
#                    the built wheel, which is the same py3-none wheel for every Python.
#      In each cell: `synaptext --version` (Cargo.toml's version), `import synaptext` with the venv's Python (that
#      version as `synaptext.__version__`, from the venv's site-packages), `synaptext doctor --json` (the home is the packaged
#      snapshot), `synaptext setup core --json` (ok) and `synaptext audit --example honest --json` (its known result,
#      exit 0). The cells of one root filesystem share the uv cache and the managed Pythons, which only saves downloads.
#   6. The README quick start, as tests/quick_start.sh runs it, on a git checkout of the exported tree.
# The summary is one `[matrix]` line per Ubuntu release and kind, with each cell's result. The last line is
# `install matrix: ok` or `install matrix: FAILED`. Exit status 0 when every cell and both quick starts pass.

# ---- Inside a root filesystem: bash /matrix/matrix.sh --in-container <release> ----
if [[ ${1:-} == --in-container ]]; then
  set -uo pipefail
  M=/matrix
  version=$(cat "$M/VERSION")
  export DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo \
    UV_CACHE_DIR=/var/cache/matrix-uv UV_PYTHON_INSTALL_DIR=/opt/uv-python
  say() { printf '[%s] %s\n' "$(date -u +%TZ)" "$*"; }
  row() { printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "$M/results.tsv"; }  # python, kind, status, detail
  : > "$M/results.tsv"
  pythons=(3.8 3.9 3.10 3.11 3.12 3.13 3.14)

  say "setup: $(. /etc/os-release && echo "$PRETTY_NAME"), glibc $(ldd --version | head -n 1 | awk '{print $NF}')"
  if ! { apt-get -o APT::Sandbox::User=root update -qq &&
         apt-get -o APT::Sandbox::User=root install -y -qq --no-install-recommends \
           ca-certificates curl git build-essential python3 python3-venv >/dev/null; }; then
    say "apt-get failed"; row - setup fail:apt ""; exit 1
  fi
  if ! { curl -sSf --retry 3 -o /tmp/rustup-init \
           https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init &&
         chmod +x /tmp/rustup-init &&
         /tmp/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain stable; }; then
    say "rustup failed"; row - setup fail:rustup ""; exit 1
  fi
  say "python3 $(/usr/bin/python3 -V 2>&1), $(/opt/cargo/bin/cargo --version), $(uv --version)"
  uv python install "${pythons[@]}" 2>&1 | tail -n 3 || say "uv python install exit $?"

  # cell LABEL PYTHON KIND ARTIFACT: one install and its checks in a new HOME; one row in results.tsv.
  cell() {
    local label=$1 py=$2 kind=$3 art=$4 h path rc pyv
    h="/cells/$label-${kind//\//-}"
    rm -rf "$h" && mkdir -p "$h"
    path="$h/venv/bin:/usr/local/bin:/usr/bin:/bin"
    [[ $kind == wheel/* ]] || path="$h/venv/bin:/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin"
    pyv=$("$py" -c 'import platform; print(platform.python_version())' 2>/dev/null) || pyv="?"
    say "cell $label $kind (Python $pyv)"
    # step NAME COMMAND: runs COMMAND in the cell; its output goes to $h/NAME.out. On failure the row names the step.
    step() {
      env -i HOME="$h" LANG=C.UTF-8 TERM=dumb PATH="$path" RUSTUP_HOME=/opt/rustup UV_CACHE_DIR="$UV_CACHE_DIR" \
        UV_PYTHON_INSTALL_DIR="$UV_PYTHON_INSTALL_DIR" bash -c "cd \"\$HOME\" && $2" > "$h/$1.out" 2>&1
      rc=$?
      (( rc == 0 )) && return 0
      say "  $1: exit $rc"; tail -n 30 "$h/$1.out" | sed 's/^/    /'
      row "$label" "$kind" "fail:$1" "$pyv"; return 1
    }
    # js FILE EXPR: a Python expression over the JSON document `d`, with the cell's Python.
    js() { "$py" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print($2)" "$1" 2>/dev/null; }
    local install="\"$py\" -m venv \"\$HOME/venv\" && \"\$HOME/venv/bin/pip\" install -q --disable-pip-version-check \"$art\""
    [[ $kind == sdist/uv ]] &&
      install="\"$py\" -m venv \"\$HOME/venv\" && uv pip install -q --python \"\$HOME/venv/bin/python\" \"$art\""
    step install "$install" || return 0
    step version "[ \"\$(command -v synaptext)\" = \"\$HOME/venv/bin/synaptext\" ] && synaptext --version" || return 0
    grep -qF "$version" "$h/version.out" || { say "  version: $(cat "$h/version.out")"; row "$label" "$kind" fail:version "$pyv"; return 0; }
    step import "python -c 'import synaptext; print(synaptext.__version__); print(synaptext.__file__)'" || return 0
    [[ $(sed -n 1p "$h/import.out") == "$version" && $(sed -n 2p "$h/import.out") == "$h/venv/lib/"*"/site-packages/synaptext/__init__.py" ]] ||
      { say "  import: $(tr '\n' ' ' < "$h/import.out")"; row "$label" "$kind" fail:import "$pyv"; return 0; }
    # doctor's exit status reports what the machine lacks (no GPU here); the check is where the home is.
    step doctor "synaptext doctor --json > doctor.json || true" || return 0
    [[ $(js "$h/doctor.json" 'd["machine"]["workspace"]["repo_origin"]') == snapshot ]] ||
      { say "  doctor: the home is not the packaged snapshot"; row "$label" "$kind" fail:snapshot "$pyv"; return 0; }
    step setup-core "synaptext setup core --json > setup.json" || return 0
    [[ $(js "$h/setup.json" 'd["ok"]') == True ]] || { row "$label" "$kind" fail:setup-core "$pyv"; return 0; }
    step audit "synaptext audit --example honest --json > audit.json" || return 0
    [[ $(js "$h/audit.json" 'd["example"]["matches"]') == True ]] ||
      { say "  audit: not its known result"; row "$label" "$kind" fail:audit "$pyv"; return 0; }
    say "  ok: $(head -n 1 "$h/version.out"), audit honest $(js "$h/audit.json" 'd["verdict"]')"
    row "$label" "$kind" ok "$pyv"
  }

  whl=$(ls "$M"/synaptext-*.whl) sdist=$(ls "$M"/synaptext-*.tar.gz)
  cell system /usr/bin/python3 wheel/pip "$whl"
  cell system /usr/bin/python3 sdist/pip "$sdist"
  for v in "${pythons[@]}"; do
    py=$(UV_PYTHON_PREFERENCE=only-managed uv python find "$v" 2>/dev/null) ||
      { say "no managed Python $v"; row "$v" wheel/pip fail:python ""; row "$v" sdist/uv fail:python ""; continue; }
    cell "$v" "$py" wheel/pip "$whl"
    cell "$v" "$py" sdist/uv "$sdist"
  done

  # The README quick start on a git checkout of the exported tree (tests/quick_start.sh points its clone there).
  say "quick start"
  q=/quick-start
  rm -rf "$q" && mkdir -p "$q/src"
  tar -xf "$M/export.tar" -C "$q/src"
  if git -C "$q/src" init -q && git -C "$q/src" add -A -f &&
     git -C "$q/src" -c user.name=matrix -c user.email=matrix@example.invalid -c commit.gpgsign=false \
       commit -q -m "exported tree" &&
     env -i HOME=/root LANG=C.UTF-8 TERM=dumb PATH="/opt/cargo/bin:/usr/local/bin:/usr/bin:/bin" \
       RUSTUP_HOME=/opt/rustup bash "$q/src/tests/quick_start.sh" "$q/src" "$q/work" > "$q/out" 2>&1; then
    row - quick-start ok "$(grep -o 'the block took [0-9]* s' "$q/out" | head -n 1)"
    say "quick start: ok"
  else
    tail -n 40 "$q/out"
    row - quick-start fail ""
    say "quick start: FAILED"
  fi
  exit 0
fi

# ---- On the node ----
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
az_dev_only scripts/release/export_public.sh   # the public release leaves the exporter out
code="$SYNAPTEXT_ROOT/repo"
w="$SYNAPTEXT_ROOT/install-matrix"
rels=(22.04 24.04)
short="$(tr -d '[:space:]' < "$code/COMMIT")"
az_log "install matrix at $short"

# Mounts left in a root filesystem by an earlier attempt (a preempted job) come off before anything is deleted.
mounts_under() { awk -v p="$w/" 'index($2, p) == 1 { print $2 }' /proc/mounts | sort -r; }
mounts_under | while read -r m; do umount -l "$m" || true; done
[[ -z "$(mounts_under)" ]] || { az_log "mounts remain under $w: $(mounts_under | tr '\n' ' ')"; exit 2; }
rm -rf "$w" && mkdir -p "$w/dl"
mounted=()
cleanup() { local m; for m in "${mounted[@]}"; do umount -l "$m" 2>/dev/null || true; done; }
trap cleanup EXIT

# 1. The exported tree.
mkdir -p "$w/src"
from=()
if [[ -f $code/HEAD.tar.gz && -f $code/HEAD.commit ]]; then
  tar -xzpf "$code/HEAD.tar.gz" -C "$w/src" --no-same-owner
  from=(--source-commit "$(tr -d '[:space:]' < "$code/HEAD.commit")")
  az_log "tree: HEAD.tar.gz of $(cat "$code/HEAD.commit")"
else
  cp -a "$code/." "$w/src/"
  rm -f "$w/src/COMMIT" "$w/src/HEAD.tar.gz" "$w/src/HEAD.commit"
  az_log "tree: the node's copy of $short (no HEAD.tar.gz: file modes may differ from the commit's)"
fi
export GIT_AUTHOR_NAME=matrix GIT_AUTHOR_EMAIL=matrix@example.invalid
export GIT_COMMITTER_NAME=matrix GIT_COMMITTER_EMAIL=matrix@example.invalid
git -C "$w/src" init -q && git -C "$w/src" add -A -f && git -C "$w/src" -c commit.gpgsign=false commit -q -m tree
rc=0
( cd "$w/src" && bash scripts/release/export_public.sh --out "$w/export" --check-only --skip-gitleaks --json "${from[@]}" ) \
  > "$w/export.json" 2> "$w/export.err" || rc=$?
(( rc <= 1 )) && [[ -f $w/export/README.md ]] || { az_log "export_public.sh exit $rc"; tail -n 40 "$w/export.err"; exit 1; }
az_log "export: exit $rc, $(grep -o '"ok":[a-z]*' "$w/export.json" | head -n 1), $(find "$w/export" -type f | wc -l) files"
tar -C "$w/export" -cf "$w/export.tar" .
version=$(awk -F'"' '/^version *=/ { print $2; exit }' "$w/export/crates/bench-cli/Cargo.toml")
[[ -n $version ]] || { az_log "no version in the exported Cargo.toml"; exit 1; }

# 2. The wheel and the sdist, from a copy of the exported tree (the build writes its stage/ into it).
command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
export CARGO_TARGET_DIR="$w/target"
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"   # the batch's toolchain, installed once for every head
else
  export RUSTUP_HOME="$w/rustup" CARGO_HOME="$w/cargo"
  curl -sSf --retry 3 -o "$w/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x "$w/rustup-init"
  "$w/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
fi
export PATH="$CARGO_HOME/bin:$PATH"
cp -a "$w/export" "$w/build-src"
echo "$short" > "$w/build-src/COMMIT"   # build.sh's snapshot names the commit under test (the tree has no .git)
# The release's own build (the `wheel` job of release.yml): the same hashed tools and checks.
bash "$w/build-src/scripts/wheel/release_dist.sh" "$w/dist" > "$w/release_dist.log" 2>&1 ||
  { tail -n 40 "$w/release_dist.log"; az_log "release_dist.sh failed"; exit 1; }
grep -E '^release_dist: ' "$w/release_dist.log" | while read -r l; do az_log "$l"; done
whl=$(ls "$w"/dist/synaptext-*.whl) sdist=$(ls "$w"/dist/synaptext-*.tar.gz)
for f in "$whl" "$sdist"; do
  az_log "built $(basename "$f"), $(stat -c %s "$f") bytes, sha256 $(sha256sum "$f" | cut -d' ' -f1)"
done
n=$(tar -tzf "$sdist" | grep -c '/share/synaptext/snapshot/' || true)
(( n > 0 )) || { az_log "the sdist carries no packaged snapshot (share/synaptext/snapshot/)"; exit 1; }
az_log "sdist: $(tar -tzf "$sdist" | wc -l) entries, $n of them the packaged snapshot"

# 3. The root filesystems, and how to enter them.
# chroot when this node may mount a /proc and make device nodes, else proot.
mode=proot
mkdir -p "$w/probe/proc"
if mount -t proc proc "$w/probe/proc" 2>/dev/null; then
  umount "$w/probe/proc"
  mknod "$w/probe/null" c 1 3 2>/dev/null && mode=chroot
fi
command -v uv >/dev/null || { az_log "the node has no uv"; exit 1; }
for rel in "${rels[@]}"; do
  base="https://cdimage.ubuntu.com/ubuntu-base/releases/$rel/release"
  curl -fsSL --retry 3 -o "$w/dl/SHA256SUMS-$rel" "$base/SHA256SUMS"
  sum="" name=""
  read -r sum name < <(grep -E " \*?ubuntu-base-$rel(\.[0-9]+)?-base-amd64\.tar\.gz\$" "$w/dl/SHA256SUMS-$rel" |
    sort -V -k2 | tail -n 1) || true
  name=${name#\*}
  [[ -n $name ]] || { az_log "no amd64 Ubuntu Base tarball in $base/SHA256SUMS"; exit 1; }
  curl -fsSL --retry 3 -o "$w/dl/$name" "$base/$name"
  ( cd "$w/dl" && echo "$sum  $name" | sha256sum -c --quiet - ) || { az_log "$name: sha256 differs from SHA256SUMS"; exit 1; }
  r="$w/root-$rel"
  mkdir -p "$r"
  tar -xzf "$w/dl/$name" -C "$r" --numeric-owner
  rm -f "$r/etc/resolv.conf" && cp -L /etc/resolv.conf "$r/etc/resolv.conf"
  cp -L /etc/hosts "$r/etc/hosts"
  if [[ $mode == chroot ]]; then
    mkdir -p "$r/proc" "$r/dev/shm" && chmod 1777 "$r/dev/shm"
    for d in "null 1 3" "zero 1 5" "full 1 7" "random 1 8" "urandom 1 9" "tty 5 0"; do
      read -r dn dmaj dmin <<<"$d"
      [[ -e $r/dev/$dn ]] || mknod -m 666 "$r/dev/$dn" c "$dmaj" "$dmin"
    done
    ln -sfn /proc/self/fd "$r/dev/fd"
    ln -sfn /proc/self/fd/0 "$r/dev/stdin"; ln -sfn /proc/self/fd/1 "$r/dev/stdout"; ln -sfn /proc/self/fd/2 "$r/dev/stderr"
  fi
  mkdir -p "$r/matrix"
  cp "$whl" "$sdist" "$w/export.tar" "$r/matrix/"
  cp "${BASH_SOURCE[0]}" "$r/matrix/matrix.sh"
  echo "$version" > "$r/matrix/VERSION"
  for t in uv uvx; do if p=$(command -v "$t"); then cp -L "$p" "$r/usr/local/bin/$t"; fi; done
  az_log "Ubuntu $rel: $name (sha256 ok)"
done
if [[ $mode == chroot ]]; then
  for rel in "${rels[@]}"; do
    r="$w/root-$rel"
    mount -t proc proc "$r/proc"
    mounted+=("$r/proc")
  done
else
  command -v proot >/dev/null ||
    { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq proot; }
fi
cpath=/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
enter() {
  local r=$1; shift
  if [[ $mode == chroot ]]; then
    chroot "$r" /usr/bin/env -i HOME=/root LANG=C.UTF-8 TERM=dumb PATH="$cpath" "$@"
  else
    proot -0 -r "$r" -b /dev -b /proc -b /sys -w /root /usr/bin/env -i HOME=/root LANG=C.UTF-8 TERM=dumb PATH="$cpath" "$@"
  fi
}
for rel in "${rels[@]}"; do
  enter "$w/root-$rel" /bin/true || { az_log "cannot enter the Ubuntu $rel root filesystem with $mode"; exit 1; }
done
az_log "root filesystems entered with $mode; node uv $(uv --version)"

# 4-6. Both releases at once; each line of their output carries the release.
pids=()
for rel in "${rels[@]}"; do
  ( enter "$w/root-$rel" bash /matrix/matrix.sh --in-container "$rel" 2>&1 | sed -u "s/^/[$rel] /" ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || true; done

# The summary: one line per release and kind; every cell must pass and none may be missing.
fail=0
want=$(( 2 + 2 * 7 + 1 ))
for rel in "${rels[@]}"; do
  f="$w/root-$rel/matrix/results.tsv"
  [[ -s $f ]] || { echo "[matrix] Ubuntu $rel: no results"; fail=1; continue; }
  for kind in wheel/pip sdist/pip sdist/uv quick-start; do
    line=$(awk -F'\t' -v k="$kind" '$2 == k { printf "%s%s %s%s", (n++ ? ", " : ""), $1, $3, ($4 != "" ? " (" $4 ")" : "") }' "$f")
    [[ -z $line ]] || echo "[matrix] Ubuntu $rel $kind: $line"
  done
  got=$(wc -l < "$f")
  (( got == want )) || { echo "[matrix] Ubuntu $rel: $got of $want cells"; fail=1; }
  if awk -F'\t' '$3 != "ok"' "$f" | grep -q .; then fail=1; fi
done
if (( fail == 0 )); then az_log "install matrix: ok ($short, $mode)"; else az_log "install matrix: FAILED ($short, $mode)"; fi
exit "$fail"
