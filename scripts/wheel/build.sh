#!/usr/bin/env bash
# Builds the `synaptext` wheel (packaging/synaptext/) into OUT_DIR (default dist/):
#   scripts/wheel/build.sh [OUT_DIR] [maturin build args...]
# Stages the snapshot the wheel carries as data under packaging/synaptext/stage/data/share/synaptext/snapshot/:
# the paths below at HEAD (`git archive`, so only tracked files; the tree must be clean) or, in a tree without .git
# such as an Azure ML node's code snapshot, a copy of them with that tree's COMMIT file. Writes
# synaptext/_version.py into the snapshot's package (`__version__`, crates/bench-cli/Cargo.toml's version, which is the
# wheel's) and synaptext/_vocabulary.txt (what synaptext.text_free reads outside the package), and stages a copy of that
# package under stage/purelib/, which pip and uv install into the env's site-packages, so `import synaptext` works in the
# env the wheel is installed in. Then runs maturin
# ($MATURIN, default `maturin` on PATH) in packaging/synaptext/, which builds crates/bench-cli in release mode.
# Needs cargo and maturin; nothing is installed. Exit status: maturin's, or 1 when staging failed.
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:-$root/dist}
[[ $# -eq 0 ]] || shift
mkdir -p "$out"
out=$(cd "$out" && pwd)
# What `synaptext` reads from its home (docs/design/dev-layer.md §6, "Packaging"): pyproject.toml lists the core env.
# pipeline/ holds protocols/, zoo/ and published/; `synaptext audit --export` makes its BibTeX entry from CITATION.cff.
paths=(pipeline families synaptext packaging/sdk examples/audit examples/datacard examples/plugin pyproject.toml
  CITATION.cff)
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
# The Python package: the wheel's .data/purelib/synaptext/, installed into site-packages. Its version is the wheel's:
# maturin takes it from Cargo.toml's [package] section.
version=$(awk -F'"' '/^\[/ { s = $0 } s == "[package]" && /^version *=/ { print $2; exit }' "$root/crates/bench-cli/Cargo.toml")
[[ -n "$version" ]] || { echo "no [package] version in crates/bench-cli/Cargo.toml" >&2; exit 1; }
printf '"""Written by scripts/wheel/build.sh: the version of the wheel this copy of the package came in."""\n__version__ = "%s"\n' \
  "$version" >"$snap/synaptext/_version.py"
# The files of synaptext/text_free.py's VOCAB_SOURCES that are not in the package, and the citation.
(cd "$root" && cat crates/bench-cli/src/audit/{mod,spec,export}.rs CITATION.cff) >"$snap/synaptext/_vocabulary.txt"
mkdir -p "$stage/purelib"
cp -a "$snap/synaptext" "$stage/purelib/synaptext"
echo "python package: synaptext $version, $(find "$stage/purelib" -type f | wc -l | tr -d ' ') files"
cd "$root/packaging/synaptext"
"${MATURIN:-maturin}" build --release --out "$out" "$@"
ls -l "$out"/synaptext-*.whl
