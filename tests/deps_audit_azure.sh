#!/usr/bin/env bash
# Azure ML step: a dependency audit of what a user installs, run on the public snapshot (the exported tree). As an extra
# step of every head in a test batch (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh; with
# AZ_BATCH_FULL_LOG=1 the job log carries its whole output, not only its last 40 lines):
#   AZ_BATCH_EXTRA=tests/deps_audit_azure.sh AZ_BATCH_FULL_LOG=1 AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# or alone, with the commit's archive:
#   AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh deps-audit-<sha> tests/deps_audit_azure.sh
# tests/public_snapshot_azure.sh makes the public snapshot from the head's own `git archive`, as the newcomer step does.
# Whether its export check passes is tests/fresh_user_azure.sh's question: here a failed check is logged and the audit
# goes on with the exported files. On those files:
#   1. Rust (crates/bench-cli, its Cargo.lock): `cargo audit` (RustSec advisories) and `cargo deny check` with
#      crates/bench-cli/deny.toml (advisories, licences, bans, sources), each tool built with `cargo install --locked`
#      at the version pinned below;
#   2. Python: pip-audit on the core env as `synaptext setup core` resolves it from pyproject.toml today, on the CLI's
#      CORE_PYTHON (every extra included; the requires-python floor is audited too, for the record, and does not fail
#      the step), and on the wheel's declared dependencies (packaging/synaptext/pyproject.toml: its run-time
#      dependencies, and the build requirements maturin needs);
#   3. licences: one line per crate and per Python distribution, then the licences counted. A copyleft licence (GPL,
#      LGPL, AGPL, MPL, EPL, CDDL, EUPL, OSL, CC BY-SA), or none stated, is a finding unless docs/third-party.md names
#      the package; so is a vendored directory (a `vendor/` directory) that docs/third-party.md does not name.
#      REUSE.toml covers the repository's own files only (tests/licensing_azure.sh lints it): nothing here is vendored
#      but what docs/third-party.md lists.
# The per-family method envs (families/*/lock/) run the authors' code and are not distributed: their locks are
# audited for the record (the summary lists each lock's advisories), and nothing there fails the step.
# Exit status: 2 when the archive or the exported tree is missing, else 1 when any check has a finding, else 0. The
# last lines are a summary: each check's exit and the advisory ids and packages it named.
set -uo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
CARGO_AUDIT_VERSION=0.23.0
CARGO_DENY_VERSION=0.22.3
PIP_AUDIT_VERSION=2.10.1
w="$SYNAPTEXT_ROOT/deps-audit"
rm -rf "$w" && mkdir -p "$w"
az_log "deps audit at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT")"

# ---- The exported tree ----
# tests/public_snapshot_azure.sh makes it from the head's own `git archive`, with the export check run as published.
# Whether that check passes is tests/fresh_user_azure.sh's question: here a failed check is logged (findings=warn) and
# the audit goes on with the exported files.
GITLEAKS="$(az_gitleaks)"
[[ -n "$GITLEAKS" ]] || { az_log "deps audit: gitleaks could not be installed; the export check needs it"; exit 1; }
export GITLEAKS
source "$SYNAPTEXT_ROOT/repo/tests/public_snapshot_azure.sh"
rc_export=0
public_snapshot "$w" deps-audit warn || rc_export=$?
P="$w/public"
[[ -f "$P/crates/bench-cli/Cargo.lock" && -f "$P/pyproject.toml" ]] || {
  az_log "deps audit: no exported tree (public_snapshot exit $rc_export)"; exit 2; }
az_log "deps audit: exported tree, $(git -C "$P" ls-files | wc -l) files"

# ---- Tools ----
command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
T="$SYNAPTEXT_ROOT/toolchains"
if [[ -x "$T/cargo/bin/cargo" ]]; then
  export RUSTUP_HOME="$T/rustup" CARGO_HOME="$T/cargo"   # the batch's toolchain, installed once for every head
else
  export RUSTUP_HOME="$w/rustup" CARGO_HOME="$w/cargo"
  curl -sSf --retry 3 -o "$w/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
  chmod +x "$w/rustup-init"
  "$w/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
fi
export PATH="$w/tools/bin:$CARGO_HOME/bin:$PATH" CARGO_TARGET_DIR="$w/target"
cargo install -q --locked --root "$w/tools" "cargo-audit@$CARGO_AUDIT_VERSION" "cargo-deny@$CARGO_DENY_VERSION" ||
  { az_log "deps audit: cargo-audit $CARGO_AUDIT_VERSION / cargo-deny $CARGO_DENY_VERSION not installed"; exit 1; }
uv venv -q --python 3.12 "$w/tools-py"
TP="$w/tools-py/bin/python"
uv pip install -q --python "$TP" "pip-audit==$PIP_AUDIT_VERSION"
# pip-audit's cache and platformdirs' runtime directory in the step's own directory: platformdirs refuses a shared
# /tmp (writable by another user), which is where they would fall back to on the node.
mkdir -p -m 700 "$w/xdg-run" "$w/xdg-cache"
export XDG_RUNTIME_DIR="$w/xdg-run" XDG_CACHE_HOME="$w/xdg-cache"
# The tools' own binaries: through cargo, a subcommand may refuse --version (tests/workflow_lint_azure.sh, check 4).
az_log "$(cargo --version); $(cargo-audit --version); $(cargo-deny --version); $("$w/tools-py/bin/pip-audit" --version)"

# advisory_ids <log>: the advisory ids a tool printed, sorted and joined by spaces.
advisory_ids() {
  grep -oE 'RUSTSEC-[0-9]{4}-[0-9]{4}|PYSEC-[0-9]{4}-[0-9]+|GHSA(-[0-9a-z]{4}){3}|CVE-[0-9]{4}-[0-9]+' "$1" |
    sort -u | tr '\n' ' '
}

# ---- 1. Rust ----
C="$P/crates/bench-cli"
# The advisories deny.toml ignores, each with its reason there, are ignored by cargo audit too.
mapfile -t ignored < <("$TP" -I -c 'import sys, tomllib
for e in tomllib.load(open(sys.argv[1], "rb")).get("advisories", {}).get("ignore", []):
    print(e["id"] if isinstance(e, dict) else e)' "$C/deny.toml")
az_log "== cargo audit (ignoring, as deny.toml does: ${ignored[*]:-nothing})"
audit_args=(); for i in "${ignored[@]}"; do audit_args+=(--ignore "$i"); done
( cd "$C" && cargo audit --color never --file Cargo.lock ${audit_args[@]+"${audit_args[@]}"} ) 2>&1 |
  tee "$w/cargo-audit.log"; rc_audit=${PIPESTATUS[0]}
az_log "== cargo deny check (crates/bench-cli/deny.toml)"
# cargo deny finds deny.toml beside the manifest of the directory it runs in.
( cd "$C" && cargo deny --color never check advisories licenses bans sources ) 2>&1 |
  tee "$w/cargo-deny.log"; rc_deny=${PIPESTATUS[0]}
( cd "$C" && cargo metadata --format-version 1 --locked > "$w/cargo-metadata.json" ) ||
  { az_log "deps audit: cargo metadata failed"; exit 1; }

# ---- 2. Python ----
# The core env as `synaptext setup core` builds it: pyproject.toml's packages on the CLI's CORE_PYTHON. pyproject.toml
# allows an older Python (its requires-python floor), where newer releases of a package may not install: that resolve
# is audited too, for the record, and does not fail the step (docs/third-party.md, "Known advisories").
CORE_PY="$(sed -n 's/^pub const CORE_PYTHON: &str = "\([0-9.]*\)";.*/\1/p' "$P/crates/bench-cli/src/measure/recipes.rs")"
FLOOR_PY="$(sed -n 's/^requires-python = ">=\([0-9.]*\)".*/\1/p' "$P/pyproject.toml")"
[[ -n "$CORE_PY" && -n "$FLOOR_PY" ]] || { az_log "deps audit: no CORE_PYTHON in recipes.rs or no requires-python floor"; exit 2; }
uv pip compile -q --python-version "$CORE_PY" --all-extras --no-header --no-annotate "$P/pyproject.toml" -o "$w/core.txt" ||
  { az_log "deps audit: the core env does not resolve on Python $CORE_PY"; exit 1; }
: > "$w/core-floor.txt"
if [[ "$FLOOR_PY" != "$CORE_PY" ]]; then
  uv pip compile -q --python-version "$FLOOR_PY" --all-extras --no-header --no-annotate "$P/pyproject.toml" \
    -o "$w/core-floor.txt" || az_log "deps audit: the core env does not resolve on Python $FLOOR_PY (informational)"
fi
# The wheel: its run-time dependencies (none expected: it holds the binary and a snapshot) and its build requirements.
"$TP" -I - "$P/packaging/synaptext/pyproject.toml" "$w" <<'PY'
import sys, tomllib, pathlib
d = tomllib.loads(pathlib.Path(sys.argv[1]).read_text())
out = pathlib.Path(sys.argv[2])
(out / "wheel-run.in").write_text("".join(r + "\n" for r in d.get("project", {}).get("dependencies", [])))
(out / "wheel-build.in").write_text("".join(r + "\n" for r in d.get("build-system", {}).get("requires", [])))
PY
uv pip compile -q --no-header --no-annotate "$w/wheel-build.in" -o "$w/wheel-build.txt" ||
  { az_log "deps audit: the wheel's build requirements do not resolve"; exit 1; }
if [[ -s "$w/wheel-run.in" ]]; then
  uv pip compile -q --no-header --no-annotate "$w/wheel-run.in" -o "$w/wheel-run.txt" ||
    { az_log "deps audit: the wheel's dependencies do not resolve"; exit 1; }
else
  : > "$w/wheel-run.txt"
fi
az_log "python: core env on $CORE_PY $(grep -c '==' "$w/core.txt") pins (on $FLOOR_PY: $(grep -c '==' "$w/core-floor.txt")); wheel run-time $(grep -c '==' "$w/wheel-run.txt") pins; wheel build $(grep -c '==' "$w/wheel-build.txt") pins"
rc_pip=0
for req in core wheel-run wheel-build; do
  [[ -s "$w/$req.txt" ]] || continue
  az_log "== pip-audit $req"
  "$w/tools-py/bin/pip-audit" -r "$w/$req.txt" --no-deps --disable-pip --progress-spinner off \
    --cache-dir "$w/xdg-cache/pip-audit" 2>&1 |
    tee "$w/pip-audit-$req.log"; r=${PIPESTATUS[0]}
  az_log "pip-audit $req exit $r"
  (( rc_pip != 0 )) || rc_pip=$r
done
if [[ -s "$w/core-floor.txt" ]]; then
  az_log "== pip-audit core-floor (Python $FLOOR_PY; informational, does not fail the step)"
  "$w/tools-py/bin/pip-audit" -r "$w/core-floor.txt" --no-deps --disable-pip --progress-spinner off \
    --cache-dir "$w/xdg-cache/pip-audit" > "$w/pip-audit-floor.log" 2>&1; rc_floor=$?
  cat "$w/pip-audit-floor.log"
else
  rc_floor=0; : > "$w/pip-audit-floor.log"
fi
# The method families' env locks (families/*/lock/*.txt), for the record: they run the authors' code and are not
# distributed, and a lock that a method card pins by sha256 (pipeline/zoo/*/method.toml `lock`) must stay as it is. Each lock's
# `name==version` lines are audited; a version PyPI does not have (a local build such as +cu126) is skipped by
# pip-audit. Nothing here fails the step.
mkdir -p "$w/family-locks"
family_locks=()
for lock in "$P"/families/*/lock/*.txt; do
  [[ -f "$lock" ]] || continue
  rel="${lock#"$P"/}"; tag="$(echo "$rel" | tr '/' '_')"; tag="${tag%.txt}"
  grep -E '^[A-Za-z0-9_.-]+==[^ ;]+' "$lock" | sed 's/[[:space:]].*//' > "$w/family-locks/$tag.txt"
  cards="$(grep -l -F "lock = \"$rel\"" "$P"/pipeline/zoo/*/method.toml 2>/dev/null | sed "s|^$P/||; s|/method.toml||" | tr '\n' ' ')"
  kind="a plain freeze"; [[ -z "${cards// }" ]] || kind="pinned by ${cards% }"
  az_log "== pip-audit $rel ($(wc -l < "$w/family-locks/$tag.txt") pins; $kind; informational)"
  "$w/tools-py/bin/pip-audit" -r "$w/family-locks/$tag.txt" --no-deps --disable-pip --progress-spinner off \
    --cache-dir "$w/xdg-cache/pip-audit" > "$w/family-locks/$tag.log" 2>&1; r=$?
  cat "$w/family-locks/$tag.log"
  family_locks+=("$rel|$kind|$r|$w/family-locks/$tag.log")
done

# ---- 3. Licences ----
uv venv -q --python "$CORE_PY" "$w/licences-py"
cat "$w/core.txt" "$w/wheel-run.txt" "$w/wheel-build.txt" | grep '==' | sort -u > "$w/all.txt"
uv pip install -q --python "$w/licences-py/bin/python" --no-deps -r "$w/all.txt" ||
  { az_log "deps audit: the Python packages could not be installed for their licences"; exit 1; }
"$w/licences-py/bin/python" -I - > "$w/python-licences.tsv" <<'PY'
import importlib.metadata as md
# The licence a distribution states: its License-Expression, else its License classifiers, else the first line of its
# License field.
for d in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
    m = d.metadata
    classifiers = [c.split(" :: ")[-1] for c in m.get_all("Classifier") or [] if c.startswith("License ::")]
    field = (m.get("License") or "").strip().splitlines()
    lic = m.get("License-Expression") or "; ".join(classifiers) or (field[0] if field else "")
    print(f"{m['Name']}\t{m['Version']}\t{lic[:100] or '(none stated)'}")
PY
"$TP" -I - "$w/cargo-metadata.json" > "$w/rust-licences.tsv" <<'PY'
import json, sys
for p in sorted(json.load(open(sys.argv[1]))["packages"], key=lambda p: (p["name"], p["version"])):
    if p["source"] is None:
        continue  # the synaptext crate itself
    lic = p["license"] or (f"(licence file {p['license_file']})" if p["license_file"] else "(none stated)")
    print(f"{p['name']}\t{p['version']}\t{lic}")
PY
az_log "== licences: Rust crates (name, version, licence)"
cat "$w/rust-licences.tsv"
az_log "== licences: Python distributions (name, version, licence)"
grep -v -E '^(pip|setuptools|wheel)\b' "$w/python-licences.tsv"

# Copyleft or unstated licences, and vendored directories, against docs/third-party.md.
DOC="$P/docs/third-party.md"
COPYLEFT='(^|[^A-Za-z])(A?GPL|LGPL|MPL|EPL|CDDL|EUPL|OSL|CC[- ]BY[- ]SA|GNU)|\(none stated\)'
findings=()
while IFS=$'\t' read -r kind name version lic; do
  if [[ "$lic" =~ (Apache|MIT|BSD|ISC|Zlib|0BSD|BSL|Unicode|CDLA|PSF|Python) && "$lic" =~ " OR " ]]; then
    continue   # a choice that includes a permissive licence
  fi
  grep -qiwF -- "$name" "$DOC" || findings+=("$kind $name $version: $lic (not named in docs/third-party.md)")
done < <( { awk -F'\t' -v k=crate '{print k"\t"$0}' "$w/rust-licences.tsv"
            grep -v -E '^(pip|setuptools|wheel)\b' "$w/python-licences.tsv" | awk -F'\t' -v k=pypi '{print k"\t"$0}'; } |
          grep -E "$COPYLEFT")
while IFS= read -r v; do
  rel="${v#"$P"/}"
  for sub in "$v"/*/; do
    [[ -d "$sub" ]] || continue
    s="${sub#"$P"/}"; s="${s%/}"
    grep -qF "$s" "$DOC" || findings+=("vendored $s (not named in docs/third-party.md)")
  done
  [[ -n "$(ls -A "$v")" ]] || findings+=("vendored $rel is empty")
done < <(find "$P" -type d -name vendor -not -path '*/node_modules/*' -not -path '*/.git/*')

# ---- Summary ----
count() { awk -F'\t' '{print $NF}' "$1" | sort | uniq -c | sort -rn | awk '{c=$1; $1=""; printf "  %4d %s\n", c, substr($0, 2)}'; }
az_log "== summary"
echo "licences, Rust crates ($(wc -l < "$w/rust-licences.tsv")):"; count "$w/rust-licences.tsv"
grep -v -E '^(pip|setuptools|wheel)\b' "$w/python-licences.tsv" > "$w/python-licences-shipped.tsv"
echo "licences, Python distributions ($(wc -l < "$w/python-licences-shipped.tsv")):"; count "$w/python-licences-shipped.tsv"
# tail_of <log> <n>: the last n lines of a tool's output, indented, for a check that failed without naming why.
tail_of() { tail -n "$2" "$1" | sed 's/^/deps-audit:     | /'; }
echo "deps-audit: cargo audit exit $rc_audit; advisories: $(advisory_ids "$w/cargo-audit.log")"
# One line per entry cargo audit printed (a vulnerability, or a warning such as unmaintained or yanked).
awk '/^Crate:/ { if (r != "") print r; r = $2 } /^Version:/ { r = r " " $2 } /^(ID|Warning):/ { r = r " " $2 }
     END { if (r != "") print r }' "$w/cargo-audit.log" | sort -u | head -n 12 | sed 's/^/deps-audit:   /'
(( rc_audit == 0 )) || [[ -n "$(advisory_ids "$w/cargo-audit.log")" ]] || tail_of "$w/cargo-audit.log" 8
echo "deps-audit: cargo deny exit $rc_deny; advisories: $(advisory_ids "$w/cargo-deny.log")"
grep -E '^(error|warning)(\[[a-z-]+\])?:' "$w/cargo-deny.log" | sort | uniq -c | sort -rn | head -n 10 |
  sed 's/^/deps-audit:   cargo deny /'
(( rc_deny == 0 )) || grep -qE '^error' "$w/cargo-deny.log" || tail_of "$w/cargo-deny.log" 8
# An allowed licence no crate uses: its line in deny.toml.
grep -A3 'license-not-encountered' "$w/cargo-deny.log" | grep -oE 'deny\.toml:[0-9]+' | cut -d: -f2 | sort -un |
  while read -r n; do echo "deps-audit:     deny.toml line $n not used: $(sed -n "${n}p" "$C/deny.toml" | tr -s ' ')"; done
# pip_rows <log>...: one line per package version pip-audit named, with its count of advisories and the versions that
# fix them (from pip-audit's table, so ids quoted in the descriptions are not counted).
pip_rows() {
  cat "$@" 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+ +[0-9][^ ]* +(PYSEC|GHSA|CVE)-' | awk '{print $1, $2, $3, $4}' | sort -u |
    awk '{ k = $1 " " $2; n[k]++; if ($4 != "" && index(f[k], $4) == 0) f[k] = f[k] (f[k] ? "," : "") $4 }
         END { for (k in n) printf "%s: %d advisories, fixed in %s\n", k, n[k], (f[k] ? f[k] : "no release") }' | sort
}
echo "deps-audit: pip-audit exit $rc_pip (core on Python $CORE_PY, the wheel)"
pip_rows "$w/pip-audit-core.log" "$w/pip-audit-wheel-run.log" "$w/pip-audit-wheel-build.log" | head -n 10 |
  sed 's/^/deps-audit:   /'
echo "deps-audit: pip-audit on the core env's Python $FLOOR_PY floor exit $rc_floor (informational)"
pip_rows "$w/pip-audit-floor.log" | head -n 6 | sed 's/^/deps-audit:   /'
echo "deps-audit: the method families' env locks (informational; each package, its advisories and the fixing release):"
for e in "${family_locks[@]}"; do
  IFS='|' read -r rel kind r log <<< "$e"
  echo "deps-audit:   $rel ($kind) exit $r: $(pip_rows "$log" | wc -l) packages with advisories"
  pip_rows "$log" | sed 's/^/deps-audit:     /'
  ! grep -qE '(PYSEC|GHSA|CVE)-' "$log" && (( r != 0 )) && tail_of "$log" 3
done
for req in core wheel-run wheel-build; do
  f="$w/pip-audit-$req.log"
  [[ -f "$f" ]] && ! grep -qE '(PYSEC|GHSA|CVE)-' "$f" && grep -qiE 'error|usage:' "$f" && {
    echo "deps-audit:   pip-audit $req stopped:"; tail_of "$f" 6; }
done
echo "deps-audit: licence and vendoring findings: ${#findings[@]}"
for f in "${findings[@]}"; do echo "deps-audit:   $f"; done
rc_lic=0; (( ${#findings[@]} == 0 )) || rc_lic=1
for r in "$rc_audit" "$rc_deny" "$rc_pip" "$rc_lic"; do (( r == 0 )) || { az_log "deps audit: findings"; exit 1; }; done
az_log "deps audit: ok"
