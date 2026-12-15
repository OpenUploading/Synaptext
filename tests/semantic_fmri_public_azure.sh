#!/usr/bin/env bash
# Azure ML step: semantic_fmri (Tang 2023, E5.2-E5.6) set up from the public snapshot, as a newcomer would. As an extra
# step of a head in a test batch (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh):
#   AZ_BATCH_EXTRA=tests/semantic_fmri_public_azure.sh AZ_BATCH_EXTRA_S=10800 AZ_CLUSTER=a100x8 \
#     scripts/azure/submit_batch.sh <head>...
# or alone, with the commit's archive:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=14400 scripts/azure/submit.sh semfmri-public-<sha7> \
#     tests/semantic_fmri_public_azure.sh
#
# The public snapshot comes from tests/public_snapshot_azure.sh: the head's own `git archive`, exported by
# scripts/release/export_public.sh --check-only and committed. Everything the newcomer does runs under `env -i` in a new
# HOME, so the workspace is the default one (~/.synaptext) and nothing of the node's checkout, workspace or SYNAPTEXT_*
# variables reaches it. Taken from the node: git, cargo (with RUSTUP_HOME), uv, the system tools setup.sh needs
# (curl, unzip, md5sum, sha256sum, /usr/bin/python3.10) and the uv package cache, which changes no result.
#   1. public:    the snapshot holds edits/series and every edit file it names, and none of the patches.
#   2. negative:  in a clone with families/semantic_fmri/edits/ removed, `setup.sh env E5.3`, `data tang2023` and
#                 `prepare E5.3` each exit 3 with the reason ("E5.2-E5.6 cannot be set up from this tree", naming
#                 docs/third-party.md) and create nothing in the workspace; each step's --check exits 1.
#   3. install:   README's `git clone` and `cargo install` lines, as written (git's insteadOf points the clone at the
#                 snapshot; the pinned upstream still comes from GitHub).
#   4. env:       `setup.sh env E5.3`: the pinned HuthLab/semantic-decoding, envs/tang2023, the NLTK and HF assets.
#   5. data:      `setup.sh data tang2023` with SYNAPTEXT_YES=1: S1-S3, about 65 GB from the authors' Box zips and
#                 OpenNeuro. With SEMFMRI_PUBLIC_SUBJECTS (e.g. "S2"; hand it to the job with AZ_PASS) only those
#                 subjects are downloaded, with download.sh, and prepare gets TANG_SUBJECTS, as setup.sh's header says.
#   6. prepare:   `setup.sh prepare E5.3`: the working copy (the locked commit with the span edits applied by
#                 `synaptext _span_edits apply`, which adds ridge_torch.py), the data links and checks, the metric tests.
#   7. gpu:       `synaptext pipeline run pipeline/pipelines/e53_ridge_test.toml` in the clone: E5.3's stage
#                 e53-ridge-gpu-test, the GPU ridge against upstream's numpy ridge on CPU and on a card. Its log carries
#                 one `RIDGE_EQUIV {json}` line per device.
#   8. dev:       against the development tree of the same head ($SYNAPTEXT_ROOT/repo): the working copy's files are
#                 byte for byte the ones the development repository's patches/series and ridge_torch.py give the
#                 locked commit; ridge_equiv.py run on that development build, on CPU and on a card, gives the same
#                 torch_sha256 for every check as stage 7. A tree without the patches (a public one) cannot make this
#                 comparison, and the step says so and fails.
# Each stage prints its time. Exit status 0 when every stage passes, 2 when the archive is missing, else 1 (or the export
# check's status).
set -euo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
DEV="$SYNAPTEXT_ROOT/repo"
f="$SYNAPTEXT_ROOT/semantic-fmri-public"
rm -rf "$f" && mkdir -p "$f"
t0=$(date +%s)
say() { az_log "semantic_fmri public: $*"; }
fail() { say "FAILED: $*"; exit 1; }
say "at $(cat "$DEV/COMMIT")"

# ---- prerequisites from the node (as tests/fresh_user_azure.sh) ----------------------------------------------------
command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
for t in unzip curl md5sum sha256sum; do
  command -v "$t" >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq unzip curl; break; }
done
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"   # the batch's toolchain, installed once for every head
else
  export RUSTUP_HOME="$f/rustup" CARGO_HOME="$f/cargo"
  curl -sSf --retry 3 -o "$f/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x "$f/rustup-init"
  "$f/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
fi
export PATH="$CARGO_HOME/bin:$PATH"
cargo --version && uv --version && git --version
GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || fail "gitleaks could not be installed; the export check needs it"
export GITLEAKS

# ---- the public repository ------------------------------------------------------------------------------------------
source "$DEV/tests/public_snapshot_azure.sh"
rc=0
public_snapshot "$f" semantic-fmri-public "" || rc=$?
(( rc == 0 )) || exit "$rc"
P="$f/public"

tools="$f/tools"
mkdir -p "$tools"
for t in git cargo uv; do
  p=$(command -v "$t") || fail "$t is not installed (a prerequisite)"
  ln -s "$p" "$tools/$t"
done
for t in rustc rustup; do if p=$(command -v "$t"); then ln -s "$p" "$tools/$t"; fi; done
rustup_home=""
if command -v rustup >/dev/null; then rustup_home=${RUSTUP_HOME:-$HOME/.rustup}; fi

# newcomer HOME DIR CMDS: CMDS in DIR under env -i, with HOME as the only home and the default workspace under it.
newcomer() {
  local h=$1 d=$2
  env -i HOME="$h" USER="${USER:-user}" LANG=C.UTF-8 TERM=dumb \
    PATH="$h/.cargo/bin:$tools:/usr/local/bin:/usr/bin:/bin" \
    ${rustup_home:+RUSTUP_HOME="$rustup_home"} ${UV_CACHE_DIR:+UV_CACHE_DIR="$UV_CACHE_DIR"} \
    ${CARGO_BUILD_JOBS:+CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS"} \
    bash -c "set -euo pipefail; cd \"$d\"; $3"
}
# stage NAME HOME DIR CMDS: CMDS as the newcomer, output in $f/NAME.log; on failure its last lines, and the step stops.
stage() {
  local name=$1 s rc=0
  s=$(date +%s)
  say "$name: $4"
  newcomer "$2" "$3" "$4" > "$f/$name.log" 2>&1 || rc=$?
  if (( rc != 0 )); then
    tail -n 60 "$f/$name.log" | sed "s/^/[$name] /"
    fail "$name exit $rc after $(( $(date +%s) - s )) s"
  fi
  say "$name: ok, $(( $(date +%s) - s )) s (total $(( $(date +%s) - t0 )) s)"
}
series() { while read -r n _; do [[ -z "$n" || "$n" == \#* ]] || echo "$n"; done < "$1"; }   # the names a series lists

# ---- 1. what the snapshot holds --------------------------------------------------------------------------------------
FAMP="$P/families/semantic_fmri"
[[ -f "$FAMP/edits/series" ]] || fail "the snapshot has no families/semantic_fmri/edits/series"
n_edits=0
while read -r e; do
  [[ -f "$FAMP/edits/$e" ]] || fail "the snapshot lacks edits/$e, which edits/series names"
  n_edits=$((n_edits + 1))
done < <(series "$FAMP/edits/series")
(( n_edits > 0 )) || fail "edits/series names no edit file"
held=0   # a tree without patches/ at all (the export leaves the directory out) holds none
[[ ! -d "$FAMP/patches" ]] || held=$(find "$FAMP/patches" -maxdepth 1 -name '*.patch' | wc -l)
(( held == 0 )) || fail "the snapshot holds $held of the HuthLab patches, which it does not distribute"
say "public: $n_edits edit files in edits/series, no patches"

# ---- 2. negative: without edits/, setup stops and says why ----------------------------------------------------------
neg="$f/negative"
mkdir -p "$neg/home"
git clone -q "$P" "$neg/Synaptext"
rm -rf "$neg/Synaptext/families/semantic_fmri/edits"
for step in "env E5.3" "data tang2023" "prepare E5.3"; do
  rc=0
  newcomer "$neg/home" "$neg/Synaptext" \
    "SYNAPTEXT_YES=1 SYNAPTEXT_REASON_FILE=$neg/reason bash families/semantic_fmri/setup.sh $step" > "$neg/out" 2>&1 || rc=$?
  sed "s/^/[negative $step] /" "$neg/out" | tail -n 5
  (( rc == 3 )) || fail "negative: setup.sh $step exited $rc without edits/, not 3"
  grep -q 'E5.2-E5.6 cannot be set up from this tree' "$neg/out" || fail "negative: setup.sh $step gave no reason"
  grep -q 'docs/third-party.md' "$neg/reason" || fail "negative: setup.sh $step wrote no reason naming docs/third-party.md"
  rc=0
  newcomer "$neg/home" "$neg/Synaptext" "bash families/semantic_fmri/setup.sh $step --check" > "$neg/out" 2>&1 || rc=$?
  (( rc == 1 )) || fail "negative: setup.sh $step --check exited $rc without edits/, not 1"
  rm -f "$neg/reason"
done
for d in upstream envs/tang2023 datasets/tang2023 work state/setup/semantic_fmri; do
  [[ ! -e "$neg/home/.synaptext/$d" ]] || fail "negative: setup.sh created ~/.synaptext/$d without edits/"
done
say "negative: env, data and prepare stop with exit 3 and the reason, --check exits 1, nothing created"

# ---- 3. install, as README says --------------------------------------------------------------------------------------
H="$f/home"
mkdir -p "$H"
url=https://github.com/OpenUploading/Synaptext
clone_line=$(grep -m1 -E '^git clone https://github.com/OpenUploading/Synaptext' "$P/README.md") ||
  fail "README.md has no git clone line"
install_line=$(grep -m1 -E '^cargo install ' "$P/README.md") || fail "README.md has no cargo install line"
stage install "$H" "$H" "git config --global url.'file://$P'.insteadOf '$url'
$clone_line
$install_line
command -v synaptext && synaptext --version"
C="$H/Synaptext"
W="$H/.synaptext"
setup="bash families/semantic_fmri/setup.sh"

# ---- 4-6. env, data, prepare ------------------------------------------------------------------------------------------
stage env "$H" "$C" "$setup env E5.3"
lock=$(awk '!/^#/ { print; exit }' "$C/families/semantic_fmri/upstream.lock")
[[ "$(git -C "$W/upstream/semantic-decoding" rev-parse HEAD)" == "${lock#*@}" ]] ||
  fail "env: the upstream clone is not at ${lock#*@}"
if [[ -n "${SEMFMRI_PUBLIC_SUBJECTS:-}" ]]; then
  declare -A UTS=([S1]=UTS01 [S2]=UTS02 [S3]=UTS03)
  pairs=""
  for s in $SEMFMRI_PUBLIC_SUBJECTS; do [[ -n "${UTS[$s]:-}" ]] || fail "SEMFMRI_PUBLIC_SUBJECTS: S1, S2 or S3"; pairs+="$s:${UTS[$s]} "; done
  stage data "$H" "$C" "SUBJECTS='$pairs' bash families/semantic_fmri/download.sh"
  stage prepare "$H" "$C" "TANG_SUBJECTS='$SEMFMRI_PUBLIC_SUBJECTS' $setup prepare E5.3"
else
  stage data "$H" "$C" "SYNAPTEXT_YES=1 $setup data tang2023"
  stage prepare "$H" "$C" "$setup prepare E5.3"
fi
newcomer "$H" "$C" "$setup env E5.3 --check" || fail "env E5.3 --check is not 0 after the step"
newcomer "$H" "$C" "${SEMFMRI_PUBLIC_SUBJECTS:+TANG_SUBJECTS='$SEMFMRI_PUBLIC_SUBJECTS' }$setup prepare E5.3 --check" ||
  fail "prepare E5.3 --check is not 0 after the step"
grep -E 'applied edits/series|passed' "$f/prepare.log" | sed 's/^/[prepare] /' || true
WORK="$W/work/semantic-decoding"
cmp -s "$WORK/decoding/utils_ridge/ridge_torch.py" "$C/families/semantic_fmri/ridge_torch.py" ||
  fail "prepare: the working copy's ridge_torch.py is not the clone's"

# ---- 7. the GPU stage ---------------------------------------------------------------------------------------------------
stage gpu "$H" "$C" "synaptext pipeline run pipeline/pipelines/e53_ridge_test.toml"
grep -E 'passed|skipped|SKIPPED' "$f/gpu.log" | tail -n 5 | sed 's/^/[gpu] /' || true
grep -o 'RIDGE_EQUIV {.*}' "$f/gpu.log" | sed 's/^RIDGE_EQUIV //' > "$f/public.ridge.jsonl" || true

# ---- 8. against the development tree ----------------------------------------------------------------------------------
FAMD="$DEV/families/semantic_fmri"
[[ -f "$FAMD/patches/series" ]] || fail "dev: $DEV has no patches/series, so it is not the development tree"
n_patches=0
while read -r p; do
  [[ -f "$FAMD/patches/$p" ]] ||
    fail "dev: $DEV lacks patches/$p: the development comparison needs the development repository's patches"
  n_patches=$((n_patches + 1))
done < <(series "$FAMD/patches/series")
# The development build: a copy of the pristine clone's checkout (not `git archive`, which honours export-ignore), in a
# repository of its own so that `git apply` applies relative to it, with the patches applied and ridge_torch.py copied
# in, as setup.sh built the working copy before the span edits.
ref="$f/dev-build"; pristine="$f/pristine"
mkdir -p "$ref" "$pristine"
for d in "$ref" "$pristine"; do
  cp -a "$W/upstream/semantic-decoding/." "$d/" && rm -rf "$d/.git" && git init -q "$d"
done
while read -r p; do
  ( cd "$ref" && git apply --whitespace=nowarn "$FAMD/patches/$p" ) || fail "dev: patches/$p does not apply"
done < <(series "$FAMD/patches/series")
install -m 0644 "$FAMD/ridge_torch.py" "$ref/decoding/utils_ridge/ridge_torch.py"
# sums DIR: sha256 of every regular file under DIR except git's, bytecode and the outputs' links, by relative path.
sums() { ( cd "$1" && find . -type f -not -path './.git/*' -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum ); }
sums "$ref" > "$f/dev.sums"
sums "$WORK" > "$f/public.sums"
if ! diff -u "$f/dev.sums" "$f/public.sums" > "$f/sums.diff"; then
  sed 's/^/[dev] /' "$f/sums.diff" | head -n 40
  fail "dev: the public working copy differs from the development build (patches/series + ridge_torch.py)"
fi
say "dev: the working copy matches the development build file for file ($(wc -l < "$f/dev.sums") files, $n_patches patches)"

PY="$W/envs/tang2023/bin/python"
# On CPU with the threads the test gives it (env_without_a_card in tests/test_semantic_fmri_ridge_gpu.py): LAPACK's last
# bits depend on the thread count, so a run with every core would give other digests from the same files.
newcomer "$H" "$f" "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 '$PY' -I '$FAMD/ridge_equiv.py' --upstream '$pristine' --patched '$ref' --device cpu" \
  > "$f/dev-cpu.log" 2>&1 || { tail -n 30 "$f/dev-cpu.log"; fail "dev: ridge_equiv.py on CPU"; }
grep -o 'RIDGE_EQUIV {.*}' "$f/dev-cpu.log" | sed 's/^RIDGE_EQUIV //' > "$f/dev.ridge.jsonl"
rc=4
for card in 0 1 2 3 4 5 6 7; do
  rm -rf "$f/dev-cuda"
  rc=0
  newcomer "$H" "$f" "bash '$FAMD/run_gpu.sh' $card 2048 '$f/dev-cuda' 'semantic_fmri public check: development build (tiny)' '$FAMD/ridge_equiv.py' --upstream '$pristine' --patched '$ref' --device cuda" \
    > "$f/dev-cuda.out" 2>&1 || rc=$?
  (( rc == 4 )) || break
done
(( rc == 0 )) || { tail -n 30 "$f/dev-cuda.out"; tail -n 30 "$f/dev-cuda/log" 2>/dev/null || true; fail "dev: ridge_equiv.py on a card, exit $rc"; }
grep -o 'RIDGE_EQUIV {.*}' "$f/dev-cuda/log" | sed 's/^RIDGE_EQUIV //' >> "$f/dev.ridge.jsonl"
"$PY" -I - "$f/public.ridge.jsonl" "$f/dev.ridge.jsonl" <<'EOF' || fail "dev: the digests differ (above)"
import json, sys

def runs(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["device"]] = r
    return out

pub, dev = runs(sys.argv[1]), runs(sys.argv[2])
bad = 0
for device in ("cpu", "cuda"):
    if device not in pub or device not in dev:
        print(f"[dev] {device}: a run is missing (public: {sorted(pub)}, development: {sorted(dev)})")
        bad += 1
        continue
    p, d = pub[device], dev[device]
    for name, r in (("public", p), ("development", d)):
        if not r["ok"]:
            print(f"[dev] {device}: the {name} run's checks did not all pass")
            bad += 1
    keys = sorted(k for k, v in d["checks"].items() if "torch_sha256" in v)
    for k in keys:
        a, b = p["checks"].get(k, {}).get("torch_sha256"), d["checks"][k]["torch_sha256"]
        print(f"[dev] {device} {k}: public {a} development {b} {'same' if a == b else 'DIFFERENT'}")
        bad += a != b
    if not keys:
        print(f"[dev] {device}: no digests")
        bad += 1
sys.exit(1 if bad else 0)
EOF
say "dev: ridge_equiv.py gives the same torch_sha256 for every check, on CPU and on a card"

df -h "$H" | tail -n 1 | sed 's/^/[disk] /'
say "every stage passed in $(( $(date +%s) - t0 )) s"
