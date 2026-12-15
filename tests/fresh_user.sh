#!/usr/bin/env bash
# A newcomer's first hour with what we publish, run as written:
#   bash tests/fresh_user.sh PUBLIC [WORKDIR]
# PUBLIC is a git repository holding the public snapshot (a clone of the public repository, or the development
# repository's export, committed);
# tests/fresh_user_azure.sh makes it on an Azure ML node. Everything below runs under `env -i` in a new HOME
# (WORKDIR/home, default a new temporary directory), so nothing of this machine's checkout, workspace, SYNAPTEXT_* or
# BENCH_* variables reaches it: the newcomer has only the public repository and the README's prerequisites. Taken from
# this machine: git, cargo (with RUSTUP_HOME when it is a rustup proxy), maturin and uv, and two caches that change
# no result: UV_CACHE_DIR (downloaded packages) and CARGO_BUILD_JOBS.
#   1. clone:      the README quick start's `git clone` line, as written, pointed at PUBLIC (git's insteadOf).
#   2. wheel:      `scripts/wheel/build.sh` in the clone, a new venv outside it, then README's wheel block as
#                  written (pip install the wheel, `synaptext setup core`, `synaptext audit --example honest`). The
#                  `synaptext` on PATH is the venv's, and `synaptext doctor` finds the clone as its repository.
#   3. quick start: the rest of README's quick-start block, without its from-source install lines (`git clone`,
#                  `cargo install`), which the wheel stands in for.
#   4. first run:  docs/research.md's first-run block, as written, in the clone.
#   5. own data:   docs/bring-your-data.md's block, as written, in the clone: recordings to an audit and a submission.
#   6. submit:     docs/submit.md's "The pull request" steps 1 to 3 in the clone: the submission copied under
#                  results/submissions/audit/, `synaptext check`, `synaptext dashboard`; the regenerated pages then name the
#                  submission, and `synaptext dashboard --check` finds them current.
# Each stage prints its time. Exit status 0 when every stage passes; the first failure stops the run (exit 1). A failed
# stage prints its error lines again at the end, and a failed submit stage `synaptext check`'s whole output, so a log
# that keeps only its last lines still shows why.
set -euo pipefail

[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: bash tests/fresh_user.sh PUBLIC [WORKDIR]" >&2; exit 2; }
src=$(cd "$1" && pwd)
[[ -d "$src/.git" ]] || { echo "$src is not a git repository (commit the exported snapshot first)" >&2; exit 2; }
work=${2:-$(mktemp -d)}
mkdir -p "$work"
work=$(cd "$work" && pwd)
url=https://github.com/OpenUploading/Synaptext
home="$work/home"
tools="$work/tools"
rm -rf "$home" "$tools"
mkdir -p "$home" "$tools"
for t in git cargo maturin uv; do
  p=$(command -v "$t") || { echo "fresh user: $t is not installed (a prerequisite)" >&2; exit 1; }
  ln -s "$p" "$tools/$t"
done
for t in rustc rustup; do
  if p=$(command -v "$t"); then ln -s "$p" "$tools/$t"; fi
done
rustup_home=""
if command -v rustup >/dev/null; then rustup_home=${RUSTUP_HOME:-$HOME/.rustup}; fi

fail() { echo "fresh user: $*" >&2; exit 1; }
# block FILE MARKER: the fenced block between `<!-- MARKER:start` and `<!-- MARKER:end`, without the fences.
block() {
  local b
  b=$(awk -v m="$2" '$0 ~ "^<!-- " m ":start" { f = 1; next } $0 ~ "^<!-- " m ":end" { f = 0 } f && !/^```/' "$1")
  [[ -n "$b" ]] || fail "$1 has no $2 block"
  printf '%s\n' "$b"
}
run_clean() {
  env -i HOME="$home" USER="${USER:-user}" LANG=C.UTF-8 TERM=dumb \
    PATH="$home/venv/bin:$home/.local/bin:$home/.cargo/bin:$tools:/usr/local/bin:/usr/bin:/bin" \
    ${rustup_home:+RUSTUP_HOME="$rustup_home"} ${UV_CACHE_DIR:+UV_CACHE_DIR="$UV_CACHE_DIR"} \
    ${CARGO_BUILD_JOBS:+CARGO_BUILD_JOBS="$CARGO_BUILD_JOBS"} \
    bash -c "set -euo pipefail; $1"
}
t0=$(date +%s)
# stage NAME DIR CMDS [AFTER]: CMDS in DIR, each echoed. On failure, the output's error lines, then AFTER's output
# (a command run in DIR that shows the state), and the run stops.
stage() {
  local name=$1 dir=$2 s rc=0
  s=$(date +%s)
  echo "== $name"
  printf '%s\n' "$3" | sed 's/^/  | /'
  run_clean "cd \"$dir\"; set -x; $3" 2>&1 | tee "$work/stage.log" || rc=$?
  if (( rc != 0 )); then
    echo "== $name: failed (exit $rc) after $(( $(date +%s) - s )) s; its error lines:"
    grep -iE '^(error|fatal|traceback)|^[a-z_.]*(error|exception):|[^a-z]error:' "$work/stage.log" | tail -n 40 || true
    if [[ -n "${4:-}" ]]; then
      echo "== $name: $4"
      run_clean "cd \"$dir\"; $4" 2>&1 || true
    fi
    fail "stage $name failed"
  fi
  echo "== $name: ok, $(( $(date +%s) - s )) s (total $(( $(date +%s) - t0 )) s)"
}
clone="$home/Synaptext"
readme="$src/README.md"

# 1. clone
quick=$(block "$readme" quick-start)
clone_line=$(grep "^git clone $url" <<<"$quick") || fail "the quick-start block has no \`git clone $url\` line"
run_clean "git config --global url.'$src'.insteadOf '$url' && git config --global advice.detachedHead false"
stage clone "\$HOME" "${clone_line%%&&*}"
[[ -f "$clone/pipeline/experiments.toml" ]] || fail "the clone has no pipeline/experiments.toml"

# 2. wheel: README's wheel block is the ```bash block with `pip install dist/synaptext-*.whl`
wheel_block=$(awk '/^```bash$/ { f = 1; b = ""; next } /^```$/ { if (f && b ~ /pip install dist\/synaptext-/) print b; f = 0; next }
  f { b = b $0 "\n" }' "$readme")
[[ -n "$wheel_block" ]] || fail "README.md has no wheel block (\`pip install dist/synaptext-*.whl\`)"
stage "wheel build" "$clone" "scripts/wheel/build.sh"
stage "wheel venv" "\$HOME" "uv venv -q --seed \"\$HOME/venv\""
stage "wheel block" "$clone" "$wheel_block"
[[ "$(run_clean 'command -v synaptext')" == "$home/venv/bin/synaptext" ]] || fail "synaptext on PATH is not the venv's"
repo=$(run_clean "cd \"$clone\" && synaptext doctor --json" 2>/dev/null |
  "$home/venv/bin/python" -I -c 'import json, sys; print(json.load(sys.stdin)["machine"]["workspace"]["repo"])') ||
  fail "synaptext doctor --json in the clone failed"
[[ "$repo" == "$clone" ]] || fail "synaptext in the clone uses $repo as its repository, not the clone"

# 3. quick start, without the from-source install
rest=$(grep -v -e "^git clone $url" -e "^cargo install " <<<"$quick" || true)
[[ -n "$rest" ]] || fail "the quick-start block has nothing after its install lines"
stage "quick start" "$clone" "$rest"

# 4. first run
stage "first run" "$clone" "$(block "$clone/docs/research.md" first-run)"

# 5. own data
stage "own data" "$clone" "$(block "$clone/docs/bring-your-data.md" bring-your-data)"

# 6. submit: docs/submit.md, "The pull request", steps 1 to 3
sub=$(ls -d "$home"/own-data/submission/*/*/ 2>/dev/null | head -n 1)
[[ -n "$sub" && -f "$sub/submission.toml" ]] || fail "the own-data block left no submission under ~/own-data/submission/"
family=$(basename "$(dirname "$sub")"); slug=$(basename "$sub")
title=$(sed -n 's/^title = "\(.*\)"$/\1/p' "$sub/submission.toml")
[[ -n "$title" ]] || fail "$sub/submission.toml has no title"
before=$(run_clean "cd \"$clone\" && git status --porcelain")
stage submit "$clone" "mkdir -p results/submissions/$family && cp -a \"$sub\" results/submissions/$family/$slug
synaptext check
synaptext dashboard
synaptext dashboard --check" "synaptext check"
changed=$(comm -13 <(printf '%s\n' "$before" | sort) <(run_clean "cd \"$clone\" && git status --porcelain" | sort) |
  sed 's/^...//')
echo "changed by the submission steps: $(tr '\n' ' ' <<<"$changed")"
files=$(grep -v '/$' <<<"$changed" || true)
[[ -n "$files" ]] || fail "\`synaptext dashboard\` changed no file of the clone"
named=$(cd "$clone" && grep -lF -- "$title" $files </dev/null 2>/dev/null || true)
[[ -n "$named" ]] || fail "no page that \`synaptext dashboard\` regenerated names the submission \"$title\""
echo "the submission \"$title\" is named in: $(tr '\n' ' ' <<<"$named")"
echo "fresh user: every stage passed in $(( $(date +%s) - t0 )) s"
