#!/usr/bin/env bash
# Builds the `synaptext` wheel (packaging/synaptext/) into OUT_DIR (default dist/):
#   scripts/wheel/build.sh [OUT_DIR] [maturin build args...]
# Stages the snapshot the wheel carries as data under packaging/synaptext/stage/data/share/synaptext/snapshot/:
# the paths below at HEAD (`git archive`, so only tracked files; the tree must be clean) or, in a tree without .git
# such as an Azure ML node's code snapshot, a copy of them with that tree's COMMIT file. Then runs maturin
# ($MATURIN, default `maturin` on PATH) in packaging/synaptext/, which builds crates/bench-cli in release mode.
# Needs cargo and maturin; nothing is installed. Exit status: maturin's, or 1 when staging failed.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-$root/dist}
[[ $# -eq 0 ]] || shift
mkdir -p "$out"
out=$(cd "$out" && pwd)
# What `synaptext` reads from its home (docs/dev-layer.md §6, "Packaging"): pyproject.toml lists the core env.
# pipeline/ holds protocols/, zoo/ and published/.
paths=(pipeline families synaptext packaging/sdk examples/audit examples/datacard examples/plugin pyproject.toml)
stage="$root/packaging/synaptext/stage"
snap="$stage/data/share/synaptext/snapshot"
rm -rf "$stage"
mkdir -p "$snap"
if git -C "$root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  [[ -z "$(git -C "$root" status --porcelain --untracked-files=no)" ]] ||
    { echo "the working tree has changes: commit first (the snapshot is HEAD's)" >&2; exit 1; }
  git -C "$root" archive HEAD -- "${paths[@]}" | tar -x -C "$snap"
  git -C "$root" rev-parse --short HEAD >"$snap/COMMIT"
else
  [[ -s "$root/COMMIT" ]] || { echo "$root has neither .git nor a COMMIT file" >&2; exit 1; }
  for p in "${paths[@]}"; do
    mkdir -p "$snap/$(dirname "$p")"
    cp -a "$root/$p" "$snap/$p"
  done
  cp "$root/COMMIT" "$snap/COMMIT"
fi
find "$snap" \( -name __pycache__ -o -name '*.pyc' -o -name .DS_Store \) -prune -exec rm -rf {} +
echo "snapshot at $(cat "$snap/COMMIT"): $(find "$snap" -type f | wc -l | tr -d ' ') files, $(du -sh "$snap" | cut -f1)"
cd "$root/packaging/synaptext"
"${MATURIN:-maturin}" build --release --out "$out" "$@"
ls -l "$out"/synaptext-*.whl
