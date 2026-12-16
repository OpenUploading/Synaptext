#!/usr/bin/env bash
# Run the unit tests of several commits on one Azure ML node. Started by scripts/azure/entry.sh; submit
# with scripts/azure/submit_batch.sh, which stages the heads under heads/ of the code snapshot. Arguments go to every
# head's pytest.
#
# Each head runs its own scripts/azure/pytest.sh (core env, gitleaks and Vale with the head's VALE_ADDED, pytest,
# `synaptext check`, `cargo test` with its hang handling), unchanged, in a workspace root of its own,
# $SYNAPTEXT_ROOT/heads/<sha7>/: its own repo, envs, tools, bin, cargo target dir, TMPDIR (pytest's temporary root, which
# pytest prunes) and reservations file. pytest.sh finds that root's env.sh through SYNAPTEXT_ROOT=<root>, the way it
# finds the node's. Shared, and installed once before any head starts: the uv cache and uv's Python (uv locks them), the
# Rust toolchain and cargo registry (cargo locks the registry), and the C compiler (apt-get would fight over dpkg).
#
# Concurrency: AZ_BATCH_JOBS heads at a time (default 3). It is safe for these tests: the core env has no torch, so no
# test opens a CUDA device; the GPU code they reach only reads `nvidia-smi` or is stubbed; tests write under tmp_path
# or their own root; the Rust tests that bind a port bind port 0. Each head's cargo gets nproc/AZ_BATCH_JOBS build
# jobs (CARGO_BUILD_JOBS). AZ_BATCH_HEAD_S (default 1800) caps one head's pytest.sh (exit 124 when it hits the cap).
#
# Extra steps: AZ_BATCH_EXTRA, a space-separated list of step scripts of the head's own tree (such as
# tests/wheel_install_azure.sh), runs each after the head's pytest.sh, in the same workspace root (SYNAPTEXT_ROOT=<root>;
# the step finds <root>/env.sh from its own path, as pytest.sh does), each capped by AZ_BATCH_EXTRA_S (default 3600). A
# head passes only when every extra step exits 0 too. Unset, nothing changes.
#
# Output: "[<sha7>] start" when a head starts; when it ends, its log, every line prefixed with "[<sha7>] " (only the
# summary lines and test counts when it passed, unless AZ_BATCH_FULL_LOG=1), then the summary lines of pytest.sh:
#   [<sha7>] pytest exit 0
#   [<sha7>] bench check exit 0
#   [<sha7>] cargo test exit 0
#   [<sha7>] extra wheel_install_azure exit 0     (one line per AZ_BATCH_EXTRA step, with its last 40 lines before)
#   [<sha7>] pytest.sh exit 0
# At the end a table, one row per head. Every head runs; the exit status is 1 when any head failed, 0 otherwise.
set -uo pipefail

# batch_step_rc <log> <step>: the exit status that pytest.sh logged for <step> ("pytest", "bench check",
# "cargo test"), or "-" when the log has no such line (the head stopped before the step).
batch_step_rc() {
  local rc
  rc="$(sed -n "s/^\[azure [^]]*\] $2 exit \([0-9][0-9]*\)\$/\1/p" "$1" 2>/dev/null | tail -n 1)"
  echo "${rc:--}"
}

# batch_pytest_counts <log>: pytest's closing count line ("1203 passed, 40 skipped in 95.31s" -> "1203 passed, 40
# skipped"), or "-".
batch_pytest_counts() {
  local c
  c="$(grep -E '^(=+ )?[0-9]+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)(,.*)? in [0-9.]+s' "$1" \
    2>/dev/null | tail -n 1 | sed -E 's/^=+ //; s/ in [0-9.]+s.*$//')"
  echo "${c:--}"
}

# batch_cargo_counts <log>: the passed and failed tests over every `test result:` line of cargo test, or "-".
batch_cargo_counts() {
  [[ -f "$1" ]] || { echo -; return 0; }
  awk '/^test result: / { for (i = 1; i <= NF; i++) { if ($(i+1) ~ /^passed/) p += $i; if ($(i+1) ~ /^failed/) f += $i }; n++ }
       END { if (n) printf "%d passed, %d failed\n", p, f; else print "-" }' "$1"
}

# batch_extras: the step name of each AZ_BATCH_EXTRA script, "extra <file name without .sh>", one per line.
batch_extras() {
  local x n
  for x in ${AZ_BATCH_EXTRA:-}; do n="${x##*/}"; echo "extra ${n%.sh}"; done
}

# batch_ok <log> <exit>: whether a head passed: pytest.sh exited 0 and logged exit 0 for all three steps, and every
# AZ_BATCH_EXTRA step logged exit 0.
batch_ok() {
  local e
  [[ "$2" == 0 && "$(batch_step_rc "$1" pytest)" == 0 && "$(batch_step_rc "$1" "bench check")" == 0 &&
     "$(batch_step_rc "$1" "cargo test")" == 0 ]] || return 1
  while IFS= read -r e; do
    [[ -z "$e" || "$(batch_step_rc "$1" "$e")" == 0 ]] || return 1
  done < <(batch_extras)
}

# batch_summary <sha7> <log> <exit>: the summary lines of one head.
batch_summary() {
  local s
  for s in pytest "bench check" "cargo test"; do echo "[$1] $s exit $(batch_step_rc "$2" "$s")"; done
  while IFS= read -r s; do [[ -z "$s" ]] || echo "[$1] $s exit $(batch_step_rc "$2" "$s")"; done < <(batch_extras)
  echo "[$1] pytest.sh exit $3"
}

# batch_extra_cells <log>: "; <step> <exit>" for each AZ_BATCH_EXTRA step, or nothing without extras.
batch_extra_cells() {
  local e
  while IFS= read -r e; do [[ -z "$e" ]] || printf '; %s %s' "$e" "$(batch_step_rc "$1" "$e")"; done < <(batch_extras)
}

# batch_table <root> <sha> <label> [<sha> <label>...]: the closing table; <root>/<sha7>/pytest.log and exit hold
# each head's log and exit status.
batch_table() {
  local root="$1" s l rc log fmt='%-8s %-24s %-7s %-12s %-11s %-10s %-7s %s\n'; shift
  # shellcheck disable=SC2059
  printf "$fmt" head label pytest "bench check" "cargo test" pytest.sh result "tests (pytest; cargo)"
  while (( $# >= 2 )); do
    s="${1:0:7}"; l="$2"; shift 2
    log="$root/$s/pytest.log"; rc="$(cat "$root/$s/exit" 2>/dev/null || echo -)"
    # shellcheck disable=SC2059
    printf "$fmt" "$s" "$l" "$(batch_step_rc "$log" pytest)" "$(batch_step_rc "$log" "bench check")" \
      "$(batch_step_rc "$log" "cargo test")" "$rc" "$(batch_ok "$log" "$rc" && echo ok || echo FAILED)" \
      "$(batch_pytest_counts "$log"); $(batch_cargo_counts "$log")$(batch_extra_cells "$log")"
  done
}

# batch_head_env <head root> <node root>: writes <head root>/env.sh, the node's env.sh with a workspace root of the
# head's own. pytest.sh and the extra steps find it from their own path (<head root>/repo/...).
batch_head_env() {
  cat > "$1/env.sh" <<EOF
# Written by scripts/azure/pytest_batch.sh: the node's env.sh, with a workspace root of this head's own.
source "$2/env.sh"
export SYNAPTEXT_ROOT=$1 SYNAPTEXT_DATA=$1/datasets SYNAPTEXT_RUNS=$1/runs TMPDIR=$1/tmp WANDB_DIR=$1/tmp
export SYNAPTEXT_PROFILE=$1/repo/scripts/azure/bench.azure.toml XDG_CACHE_HOME=$1/cache/xdg MPLCONFIGDIR=$1/cache/matplotlib
for _sx_v in \${!SYNAPTEXT_@}; do export "BENCH_\${_sx_v#SYNAPTEXT_}=\${!_sx_v}"; done; unset _sx_v  # BENCH_* too, for older scripts, until a later release; synaptext-rename: keep
EOF
}

# batch_run_extras <head root> <cargo build jobs>: each AZ_BATCH_EXTRA script of the head's tree, in the head's
# workspace root (SYNAPTEXT_ROOT and HOME), capped by AZ_BATCH_EXTRA_S (default 3600); its output goes to
# extra-<name>.log and its exit to pytest.log as "extra <name> exit N".
batch_run_extras() {
  local H="$1" x n xrc
  for x in ${AZ_BATCH_EXTRA:-}; do
    n="${x##*/}"; n="${n%.sh}"
    SYNAPTEXT_ROOT="$H" HOME="$H/home" CARGO_BUILD_JOBS="$2" timeout -k 30 "${AZ_BATCH_EXTRA_S:-3600}" \
      bash "$H/repo/$x" > "$H/extra-$n.log" 2>&1
    xrc=$?
    printf '[azure %s] extra %s exit %s\n' "$(date -u +%FT%TZ)" "$n" "$xrc" >> "$H/pytest.log"
  done
}

# Sourced (tests/test_azure_batch.py): the functions only.
[[ "${BASH_SOURCE[0]}" == "$0" ]] || return 0

source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HD="$SYNAPTEXT_ROOT/repo/heads"
[[ -s "$HD/HEADS" ]] || { az_log "no heads/HEADS in the code snapshot: submit with scripts/azure/submit_batch.sh"; exit 2; }
J="${AZ_BATCH_JOBS:-3}"; [[ "$J" =~ ^[1-9][0-9]*$ ]] || { az_log "AZ_BATCH_JOBS: a positive integer"; exit 2; }
CJ=$(( $(nproc) / J )); (( CJ >= 1 )) || CJ=1
SHAS=(); LABELS=()
while read -r sha label; do SHAS+=("$sha"); LABELS+=("$label"); done < "$HD/HEADS"
az_log "batch of ${#SHAS[@]} heads, $J at a time, driver $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"

# Once, before any head: the uv cache and Python, the C compiler and the Rust toolchain.
az_core_env
uv pip install -q --python "$SYNAPTEXT_ROOT/envs/core/bin/python" h5py nibabel  # the core extras (pyproject.toml)
az_rust_toolchain || az_log "Rust toolchain not installed: every head will try on its own"

ROOTS="$SYNAPTEXT_ROOT/heads"
for i in "${!SHAS[@]}"; do
  sha="${SHAS[$i]}"; H="$ROOTS/${sha:0:7}"
  rm -rf "$H"; mkdir -p "$H"/{envs,tools,bin,build,tmp,runs,datasets,cache,home}
  mkdir "$H/repo" && tar -xzf "$HD/$sha.tar.gz" -C "$H/repo" && cp "$HD/$sha.commit" "$H/repo/COMMIT" ||
    az_log "[${sha:0:7}] could not unpack heads/$sha.tar.gz"
  ln -sfn "$SYNAPTEXT_ROOT/toolchains" "$H/toolchains"
  # A head cut before the Synaptext rename finds its env.sh at the older path under HOME instead.
  ln -sfn "$H" "$H/home/Neural-to-Text-Research-Bench"
  touch "$H/GPU_RESERVATIONS.md"
  batch_head_env "$H" "$SYNAPTEXT_ROOT"
  # A head that pins its own Rust toolchain installs it here, one at a time, not in parallel builds.
  ( cd "$H/repo" && RUSTUP_HOME="$SYNAPTEXT_ROOT/toolchains/rustup" CARGO_HOME="$SYNAPTEXT_ROOT/toolchains/cargo" \
      "$SYNAPTEXT_ROOT/toolchains/cargo/bin/cargo" --version >/dev/null 2>&1 ) || true
  # So is the Rust version releases are built with (scripts/wheel/release_dist.sh --rust-toolchain), which the wheel
  # check installs: heads that reach it at the same time would otherwise each run `rustup toolchain install` into the
  # one shared toolchains/rustup, and all but one fail renaming their downloads.
  rel=$(bash "$H/repo/scripts/wheel/release_dist.sh" --rust-toolchain 2>/dev/null) && [[ -n $rel ]] &&
    { RUSTUP_HOME="$SYNAPTEXT_ROOT/toolchains/rustup" CARGO_HOME="$SYNAPTEXT_ROOT/toolchains/cargo" \
        "$SYNAPTEXT_ROOT/toolchains/cargo/bin/rustup" toolchain install "$rel" --profile minimal >/dev/null 2>&1 ||
        az_log "[${sha:0:7}] Rust $rel not installed before the heads: the wheel check installs it"; } || true
done

LOCK="$SYNAPTEXT_ROOT/tmp/pytest_batch.lock"
run_head() {
  local sha="$1" label="$2" s="${1:0:7}" H="$ROOTS/${1:0:7}" rc x n; shift 2
  az_log "[$s] start $label ($sha)"
  SYNAPTEXT_ROOT="$H" HOME="$H/home" VALE_ADDED="$(cat "$HD/$sha.vale-added")" CARGO_BUILD_JOBS="$CJ" \
    timeout -k 30 "${AZ_BATCH_HEAD_S:-1800}" bash "$H/repo/scripts/azure/pytest.sh" "$@" > "$H/pytest.log" 2>&1
  rc=$?
  batch_run_extras "$H" "$CJ"
  echo "$rc" > "$H/exit"
  {
    flock 9
    echo "[$s] ----- $label: $( ((rc == 0)) && echo passed || echo "FAILED (exit $rc)"), log follows"
    if [[ "${AZ_BATCH_FULL_LOG:-}" == 1 ]] || ! batch_ok "$H/pytest.log" "$rc"; then
      sed "s/^/[$s] /" "$H/pytest.log"
    else
      grep -E '^\[azure |^(=+ )?[0-9]+ (passed|failed|errors?|skipped)(,.*)? in [0-9.]+s|^test result: ' "$H/pytest.log" | sed "s/^/[$s] /"
    fi
    for x in ${AZ_BATCH_EXTRA:-}; do
      n="${x##*/}"; n="${n%.sh}"
      echo "[$s] ----- extra $n: last lines (all of them with AZ_BATCH_FULL_LOG=1)"
      if [[ "${AZ_BATCH_FULL_LOG:-}" == 1 ]]; then cat "$H/extra-$n.log"; else tail -n 40 "$H/extra-$n.log"; fi |
        sed "s/^/[$s] /"
    done
    batch_summary "$s" "$H/pytest.log" "$rc"
  } 9> "$LOCK"
}

for i in "${!SHAS[@]}"; do
  while (( $(jobs -rp | wc -l) >= J )); do wait -n; done
  run_head "${SHAS[$i]}" "${LABELS[$i]}" "$@" &
done
wait

pairs=(); fail=0
for i in "${!SHAS[@]}"; do
  pairs+=("${SHAS[$i]}" "${LABELS[$i]}")
  H="$ROOTS/${SHAS[$i]:0:7}"
  batch_ok "$H/pytest.log" "$(cat "$H/exit" 2>/dev/null || echo -)" || fail=1
done
echo "----- batch summary (driver $(cat "$SYNAPTEXT_ROOT/repo/COMMIT"))"
batch_table "$ROOTS" "${pairs[@]}" | sed 's/^/[batch] /'
az_log "batch exit $fail"
exit "$fail"
