#!/usr/bin/env bash
# Installs the `synaptext` wheel the way an outsider would, with no checkout, and runs what its README promises:
#   bash tests/wheel_install.sh WHEEL [WORKDIR]
# Everything runs under `env -i` in a new HOME (WORKDIR/home, default a new temporary directory), whose current
# directory is that HOME, so no checkout is around and no SYNAPTEXT_* or BENCH_* variable, cache or workspace of this machine
# reaches it. Taken from this machine: uv (the README's prerequisite for the core env), which also provides Python.
#   1. `pip install WHEEL` into a new venv (uv venv --seed, so the venv has pip), and `uv tool install WHEEL`;
#      `synaptext --help` shows its usage line. The venv's Python imports the `synaptext` package from its own
#      site-packages, with the wheel's version as `synaptext.__version__`.
#   2. `synaptext doctor --json`: the home is the packaged snapshot, copied to ~/.synaptext/home/<version>-<commit>/.
#   3. `synaptext setup core --json`: the core env in ~/.synaptext/envs/core; the venv's packages are unchanged.
#   4. `synaptext audit --example honest` and `--example planted_leak` (--json): each gives its known result (exit 0).
#      Then the honest example with --no-text: its record exports as Markdown with a BibTeX entry, and the venv's
#      `python -m synaptext.text_free` passes the record and the export.
#   5. The `uv tool install` binary (a link in ~/.local/bin) finds the same home and copies nothing again.
#   6. `synaptext check --json` on the snapshot: no errors (it has no docs/experiments.md or results/, which only warns).
# Exit status 0 when every check passes.
set -euo pipefail

[[ $# -ge 1 && $# -le 2 ]] || { echo "usage: bash tests/wheel_install.sh WHEEL [WORKDIR]" >&2; exit 2; }
wheel=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
[[ -f "$wheel" ]] || { echo "no wheel at $wheel" >&2; exit 2; }
work=${2:-$(mktemp -d)}
mkdir -p "$work"
work=$(cd "$work" && pwd)
home="$work/home"
tools="$work/tools"
rm -rf "$home" "$tools"
mkdir -p "$home" "$tools"
p=$(command -v uv) || { echo "uv is not installed (the README's prerequisite for the core env)" >&2; exit 1; }
ln -s "$p" "$tools/uv"

run_clean() {
  env -i HOME="$home" USER="${USER:-user}" LANG=C.UTF-8 TERM=dumb \
    PATH="$home/venv/bin:$home/.local/bin:$tools:/usr/local/bin:/usr/bin:/bin" \
    bash -c "cd \"\$HOME\" && $1"
}
fail() { echo "wheel install: $*" >&2; exit 1; }
# json FILE EXPR: a Python expression over the document `d` (the venv's Python, which has only the stdlib).
json() { "$home/venv/bin/python" -I -c "import json,sys; d=json.load(open(sys.argv[1])); print($2)" "$1"; }

echo "wheel: $(basename "$wheel")"
run_clean "uv venv -q --seed \"\$HOME/venv\" && \"\$HOME/venv/bin/pip\" install -q \"$wheel\""
run_clean "pip --version && command -v synaptext && synaptext --version"
[[ "$(run_clean 'command -v synaptext')" == "$home/venv/bin/synaptext" ]] || fail "synaptext on PATH is not the venv's"
run_clean "synaptext --help" >"$work/help.txt" || fail "synaptext --help exit $?"
grep -q "^Usage: synaptext \[OPTIONS\] <COMMAND>" "$work/help.txt" || fail "synaptext --help has no usage line: $(head -n 5 "$work/help.txt")"
echo "help: $(grep -c '^  [a-z]' "$work/help.txt") commands listed"
# The Python package, from the venv's site-packages (the current directory is HOME, with no checkout).
run_clean "python -c 'import synaptext; print(synaptext.__version__); print(synaptext.__file__)'" >"$work/import.txt" ||
  fail "import synaptext exit $?"
pkg_version=$(sed -n 1p "$work/import.txt")
pkg_file=$(sed -n 2p "$work/import.txt")
wheel_version=$(basename "$wheel" | cut -d- -f2)
echo "import synaptext: $pkg_version from $pkg_file"
[[ "$pkg_version" == "$wheel_version" ]] || fail "synaptext.__version__ is $pkg_version, not the wheel's $wheel_version"
[[ "$pkg_file" == "$home/venv/lib/"*"/site-packages/synaptext/__init__.py" ]] ||
  fail "import synaptext did not come from the venv's site-packages: $pkg_file"
before=$(run_clean "pip freeze --all")

run_clean "synaptext doctor --json" >"$work/doctor.json" 2>"$work/doctor.stderr" || fail "synaptext doctor --json exit $?"
cat "$work/doctor.stderr"
origin=$(json "$work/doctor.json" 'd["machine"]["workspace"]["repo_origin"]')
repo=$(json "$work/doctor.json" 'd["machine"]["workspace"]["repo"]')
echo "doctor: repo $repo ($origin)"
[[ "$origin" == snapshot ]] || fail "the home is $origin, not the packaged snapshot"
[[ "$repo" == "$home/.synaptext/home/"* ]] || fail "the snapshot was not copied under the workspace: $repo"
grep -q "copied the packaged snapshot" "$work/doctor.stderr" || fail "the first command did not say it copied the snapshot"
[[ -f "$repo/pipeline/experiments.toml" && -f "$repo/pyproject.toml" && -f "$repo/COMMIT" ]] ||
  fail "the copy lacks pipeline/experiments.toml, pyproject.toml or COMMIT"

run_clean "synaptext setup core --json" >"$work/setup.json" || fail "synaptext setup core --json exit $?"
[[ "$(json "$work/setup.json" 'd["ok"]')" == True ]] || fail "setup core: $(cat "$work/setup.json")"
[[ "$(json "$work/setup.json" 'd["python"]')" == "$home/.synaptext/envs/core/bin/python" ]] ||
  fail "the core env is not in the workspace: $(json "$work/setup.json" 'd["python"]')"
[[ "$(run_clean "pip freeze --all")" == "$before" ]] || fail "synaptext setup core changed the env the wheel is in"
echo "setup core: ok, $(json "$work/setup.json" 'd["python"]'); the venv is unchanged"

for ex in honest planted_leak; do
  rc=0
  run_clean "synaptext audit --example $ex --json" >"$work/audit-$ex.json" 2>"$work/audit-$ex.stderr" || rc=$?
  [[ $rc -eq 0 ]] || { cat "$work/audit-$ex.stderr" >&2; fail "synaptext audit --example $ex exit $rc"; }
  echo "audit --example $ex: verdict $(json "$work/audit-$ex.json" 'd["verdict"]'), as built: $(json "$work/audit-$ex.json" 'd["example"]["matches"]')"
  [[ "$(json "$work/audit-$ex.json" 'd["example"]["matches"]')" == True ]] || fail "$ex did not give its known result"
done
run_clean "synaptext audit --example honest --no-text --json" >"$work/audit-no-text.json" 2>"$work/audit-no-text.stderr" ||
  { cat "$work/audit-no-text.stderr" >&2; fail "synaptext audit --example honest --no-text exit $?"; }
record=$(json "$work/audit-no-text.json" 'd["record_path"]')
run_clean "synaptext audit --record \"$record\" --export markdown --json" >"$work/export.json" ||
  fail "synaptext audit --export exit $?"
[[ "$(json "$work/export.json" 'd["export"]["citation_source"]')" == CITATION.cff ]] ||
  fail "the export has no BibTeX entry from CITATION.cff: $(json "$work/export.json" 'd["export"]["bibtex"]')"
json "$work/export.json" 'd["export"]["text"]' >"$home/export.md"
grep -q '^@software{' "$home/export.md" || fail "the export's text has no BibTeX entry"
run_clean "python -m synaptext.text_free \"$record\" export.md" || fail "synaptext.text_free did not pass the record or its export"
echo "audit --no-text: the record and its export pass synaptext.text_free"

run_clean "uv tool install -q \"$wheel\""
tool="$home/.local/bin/synaptext"
[[ -L "$tool" || -x "$tool" ]] || fail "uv tool install left no synaptext in ~/.local/bin"
run_clean "\"$tool\" doctor --json" >"$work/doctor-tool.json" 2>"$work/doctor-tool.stderr" ||
  fail "the uv tool's synaptext doctor --json exit $?"
[[ "$(json "$work/doctor-tool.json" 'd["machine"]["workspace"]["repo"]')" == "$repo" ]] ||
  fail "the uv tool's synaptext found another home: $(json "$work/doctor-tool.json" 'd["machine"]["workspace"]["repo"]')"
! grep -q "copied the packaged snapshot" "$work/doctor-tool.stderr" || fail "the second install copied the snapshot again"
echo "uv tool install: $(readlink "$tool" || echo "$tool") finds $repo"

run_clean "synaptext check --json" >"$work/check.json" 2>/dev/null || fail "synaptext check --json exit $?"
[[ "$(json "$work/check.json" 'd["ok"]')" == True ]] || fail "synaptext check: $(cat "$work/check.json")"
echo "check: ok, $(json "$work/check.json" 'len(d["errors"])') errors, $(json "$work/check.json" 'len(d["warnings"])') warnings"
echo "wheel install: ok"
