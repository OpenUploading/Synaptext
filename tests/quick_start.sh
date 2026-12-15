#!/usr/bin/env bash
# Runs the README's quick-start block as written, the way a newcomer would on a fresh machine.
#   bash tests/quick_start.sh SOURCE [WORKDIR]
# SOURCE is a git checkout of the commit under test; the block is read from its README.md, between the
# `<!-- quick-start:start` and `<!-- quick-start:end -->` lines. It runs under `env -i` in a new HOME (WORKDIR/home,
# default a new temporary directory), in that HOME, so nothing of this machine's workspace, SYNAPTEXT_*/BENCH_* variables,
# caches or ~/.cargo reaches it. Taken from this machine: git, cargo and uv (the README's prerequisites) and the
# system's C compiler; RUSTUP_HOME is passed on when cargo is a rustup proxy, so the toolchain is not downloaded again.
# The block's `git clone` of the repository URL is pointed at SOURCE with git's url.<base>.insteadOf (in the new
# HOME's ~/.gitconfig), so it clones the commit under test rather than the public main.
# After the block, `synaptext setup core --json` runs once more and must find both steps already done (idempotent), and the
# demo block of docs/audit.md must equal the output of the commands it shows (see below).
# Callers: tests/quick_start_azure.sh (Azure ML, Linux) and the quick-start job of .github/workflows/ci.yml (Linux,
# macOS). Bash 3.2 (macOS) compatible. Exit status 0 when the block, the second `setup core` and the demo check pass.
set -euo pipefail

[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: bash tests/quick_start.sh SOURCE [WORKDIR]" >&2; exit 2; }
src=$(cd "$1" && pwd)
work=${2:-$(mktemp -d)}
mkdir -p "$work"
work=$(cd "$work" && pwd)
url=https://github.com/OpenUploading/Synaptext
readme="$src/README.md"
[[ -d "$src/.git" || -f "$src/.git" ]] || { echo "$src is not a git checkout" >&2; exit 2; }

block=$(awk '/^<!-- quick-start:start/ { f = 1; next } /^<!-- quick-start:end/ { f = 0 } f && !/^```/' "$readme")
grep -q "^git clone $url" <<<"$block" || { echo "no quick-start block with \`git clone $url\` in $readme" >&2; exit 1; }

home="$work/home"
tools="$work/tools"
rm -rf "$home" "$tools"
mkdir -p "$home" "$tools"
for t in git cargo uv; do
  p=$(command -v "$t") || { echo "$t is not installed (a prerequisite of the quick start)" >&2; exit 1; }
  ln -s "$p" "$tools/$t"
done
for t in rustc rustup; do
  if p=$(command -v "$t"); then ln -s "$p" "$tools/$t"; fi
done
rustup_home=""
if command -v rustup >/dev/null; then rustup_home=${RUSTUP_HOME:-$HOME/.rustup}; fi

run_clean() {
  env -i HOME="$home" USER="${USER:-user}" LANG=C.UTF-8 TERM=dumb \
    PATH="$home/.cargo/bin:$tools:/usr/local/bin:/usr/bin:/bin" \
    ${rustup_home:+RUSTUP_HOME="$rustup_home"} \
    bash -c "$1"
}

run_clean "git config --global url.'$src'.insteadOf '$url' && git config --global advice.detachedHead false"

echo "quick start from $src ($(git -C "$src" rev-parse --short HEAD)) in a new HOME $home:"
printf '%s\n' "$block" | sed 's/^/  | /'
start=$(date +%s)
run_clean "set -euo pipefail; cd \"\$HOME\"; set -x; $block"
echo "the block took $(( $(date +%s) - start )) s"

echo "synaptext setup core a second time (must build nothing):"
out=$(run_clean "cd \"\$HOME/Synaptext\" && synaptext setup core --json")
printf '%s\n' "$out"
n=$(grep -c '"status": "already_done"' <<<"$out" || true)
[[ "$n" == 2 ]] || { echo "the second \`synaptext setup core\` was not a no-op (already_done steps: $n of 2)" >&2; exit 1; }

# The demo block of docs/audit.md, "What the output looks like" (between `<!-- demo:start` and `<!-- demo:end -->`),
# is the stdout of these commands from this run, with the workspace path written as ~/.synaptext and record run ids as
# <run_id>. A difference fails the check and prints the block as this run gives it, to paste into docs/audit.md.
demo_cmds=("synaptext audit --example planted_leak" "synaptext audit --example honest")
got=""
nl=$'\n'
for c in "${demo_cmds[@]}"; do
  o=$(run_clean "cd \"\$HOME/Synaptext\" && $c") || { echo "\`$c\` failed" >&2; exit 1; }
  got="$got${got:+$nl$nl}\$ $c$nl$o"
done
got=$(printf '%s\n' "$got" | sed -e "s|$home/.synaptext|~/.synaptext|g" -e 's|/[0-9]\{8\}T[0-9]\{6\}Z-audit\.json|/<run_id>.json|g')
demo_doc="$src/docs/audit.md"
want=$(awk '/^<!-- demo:start/ { f = 1; next } /^<!-- demo:end/ { f = 0 } f && !/^```/' "$demo_doc")
[[ -n "$want" ]] || { echo "no demo block in $demo_doc" >&2; exit 1; }
if [[ "$got" != "$want" ]]; then
  echo "docs/audit.md's demo block differs from this run's output; this run gives:" >&2
  printf '%s\n' "----- 8< -----" "$got" "----- 8< -----" >&2
  diff <(printf '%s\n' "$want") <(printf '%s\n' "$got") >&2 || true
  exit 1
fi
echo "docs/audit.md demo block: matches this run"
echo "quick start: ok"
