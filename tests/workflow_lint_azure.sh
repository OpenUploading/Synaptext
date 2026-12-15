#!/usr/bin/env bash
# Azure ML step: the GitHub Actions workflows, checked where Actions cannot run them. Submit as an extra step of a test
# batch (scripts/azure/pytest_batch.sh):
#   AZ_BATCH_EXTRA=tests/workflow_lint_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
# Four checks; the release workflow (.github/workflows/release.yml), which publishes, must pass the first three, and
# the other workflows are reported without failing the step; the fourth fails the step in any workflow:
#   1. actionlint, at the version and sha256 ci.yml pins, with shellcheck on the `run:` blocks when it is installed
#   2. zizmor (pinned below, from PyPI, --offline): release.yml fails on any finding of medium severity or above
#   3. the publishing rules of release.yml, read from its YAML: no permission at the top; every job states its own;
#      every `uses:` pinned by a full commit sha; `id-token: write` and an environment only in the job `pypi`; `pypi`
#      only for a tag without a pre-release suffix, in the environment `pypi`, after `fresh-machine`, `release` and
#      `index-environment`; no TestPyPI job; the full release only for a tag without a suffix, after
#      `fresh-machine`, failing rather than replacing files; prereleases only for a tag with one; no release edited
#   4. no `cargo <subcommand> --version` (or -V) in any workflow's `run:` blocks: the probe is `cargo-<subcommand>
#      --version`, since the subcommand itself may refuse the flag
# Exit status: 0 every failing check passed, 1 otherwise.
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
ACTIONLINT=1.7.12
ACTIONLINT_SHA256=8aca8db96f1b94770f1b0d72b6dddcb1ebb8123cb3712530b08cc387b349a3d8
ZIZMOR=1.33.1
PYYAML=6.0.4
repo="$SYNAPTEXT_ROOT/repo"
w="$SYNAPTEXT_ROOT/workflow-lint"
rm -rf "$w" && mkdir -p "$w"
release=.github/workflows/release.yml
fails=0
result() { if [[ $2 == 0 ]]; then az_log "workflow lint: $1 ok"; else az_log "workflow lint: $1 FAIL"; fails=$((fails + 1)); fi; }

# ---- 1. actionlint ---------------------------------------------------------------------------------------------------
command -v shellcheck >/dev/null ||
  { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq shellcheck; } >/dev/null 2>&1 ||
  az_log "shellcheck not installed: actionlint checks the run blocks without it"
f="actionlint_${ACTIONLINT}_linux_amd64.tar.gz"
curl -fsSL --retry 3 -o "$w/$f" "https://github.com/rhysd/actionlint/releases/download/v${ACTIONLINT}/$f" &&
  echo "$ACTIONLINT_SHA256  $w/$f" | sha256sum -c --quiet - && tar -xzf "$w/$f" -C "$w" actionlint ||
  { az_log "actionlint $ACTIONLINT could not be installed"; exit 1; }
(cd "$repo" && "$w/actionlint" -no-color "$release"); result "actionlint $release" $?
for wf in "$repo"/.github/workflows/*.yml; do
  [[ $wf == */release.yml ]] && continue
  (cd "$repo" && "$w/actionlint" -no-color ".github/workflows/${wf##*/}") || az_log "workflow lint: actionlint ${wf##*/} has findings (reported only)"
done

# ---- 2. zizmor -------------------------------------------------------------------------------------------------------
uv venv -q "$w/venv" && uv pip install -q --python "$w/venv/bin/python" "zizmor==$ZIZMOR" "pyyaml==$PYYAML" ||
  { az_log "zizmor $ZIZMOR could not be installed"; exit 1; }
(cd "$repo" && "$w/venv/bin/zizmor" --offline --no-progress --min-severity medium "$release"); result "zizmor $release" $?
(cd "$repo" && "$w/venv/bin/zizmor" --offline --no-progress .github/workflows/) ||
  az_log "workflow lint: zizmor on every workflow has findings (reported only; release.yml's are judged above)"

# ---- 3. the publishing rules -----------------------------------------------------------------------------------------
"$w/venv/bin/python" -I - "$repo/$release" <<'PY'
import re, sys, yaml

wf = yaml.safe_load(open(sys.argv[1]))
jobs = wf["jobs"]
bad = []
def need(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        bad.append(what)

need(wf.get("permissions") == {}, "no permission at the top (permissions: {})")
for name, job in jobs.items():
    need("permissions" in job, f"job {name} states its permissions")
    perms = job.get("permissions") or {}
    if name == "pypi":
        need(perms == {"id-token": "write"}, f"job {name}: id-token: write and nothing else")
    else:
        need(perms.get("id-token") is None, f"job {name}: no id-token")
    need(not (job.get("environment") or "") or name == "pypi", f"job {name}: no environment (only pypi has one)")
    for step in job.get("steps", []):
        uses = step.get("uses")
        if uses and not uses.startswith("./"):
            need(re.fullmatch(r"[^@\s]+@[0-9a-f]{40}", uses) is not None, f"job {name}: {uses.split('@')[0]} pinned by a full sha")

def text(v):
    return " ".join(str(v).split())

final = "!contains(needs.meta.outputs.tag, '-')"
pypi = jobs.get("pypi", {})
need((pypi.get("environment") or {}).get("name") == "pypi", "pypi runs in the environment pypi")
need(final in text(pypi.get("if", "")), "pypi only for a tag without a suffix")
need({"fresh-machine", "release", "index-environment"} <= set(pypi.get("needs", [])),
     "pypi after fresh-machine, release and index-environment")
need("needs.index-environment.outputs.ready == 'true'" in text(pypi.get("if", "")), "pypi only when its environment has a reviewer")
need(not any("repository-url" in (s.get("with") or {}) for s in pypi.get("steps", [])), "pypi publishes to PyPI itself")
need("testpypi" not in jobs, "no TestPyPI job")

# A job whose `if` has no status function gets GitHub's implicit success(), which also looks further up the chain:
# below a job that runs past a skipped one (an `if` with always() or cancelled()), it would be skipped. So every job
# under such a job, unless it is itself an always() job (minutes), must say !cancelled() and name each need's result.
def needs_of(name):
    n = jobs.get(name, {}).get("needs", [])
    return [n] if isinstance(n, str) else list(n)
def ancestors(name, seen=None):
    seen = set() if seen is None else seen
    for n in needs_of(name):
        if n not in seen:
            seen.add(n); ancestors(n, seen)
    return seen
status = re.compile(r"\b(always|cancelled|failure)\(")
for name, job in jobs.items():
    cond = text(job.get("if", ""))
    if "always()" in cond or not any(status.search(text(jobs[a].get("if", ""))) for a in ancestors(name) if a in jobs):
        continue
    need("!cancelled()" in cond and all(f"needs.{n}.result == 'success'" in cond for n in needs_of(name)),
         f"job {name} (below a job that runs past skipped ones): !cancelled() and every need's result named")

# The two jobs that publish a final tag, whatever the jobs above them look like: never a bare or implicit if, and
# fresh-machine's result named.
for name in ("release", "pypi"):
    cond = text(jobs.get(name, {}).get("if", ""))
    need("!cancelled()" in cond and all(f"needs.{n}.result == 'success'" in cond for n in needs_of(name))
         and "needs.fresh-machine.result == 'success'" in cond,
         f"{name}: !cancelled(), every need's result named, needs.fresh-machine.result == 'success'")

# The full release: only for a tag without a suffix, only after fresh-machine, never replacing files.
rel = jobs.get("release", {})
rel_run = text([s.get("run", "") for s in rel.get("steps", [])])
need(final in text(rel.get("if", "")) and "needs.fresh-machine.result == 'success'" in text(rel.get("if", "")),
     "release only for a tag without a suffix, and only when fresh-machine succeeded")
need("fresh-machine" in rel.get("needs", []), "release after fresh-machine")
need("--clobber" not in rel_run and "--prerelease" not in rel_run and "exit 1" in rel_run,
     "release fails on an existing release and never replaces its files")
pre = jobs.get("prerelease", {})
need(re.search(r"(?<!!)contains\(needs\.meta\.outputs\.tag, '-'\)", text(pre.get("if", ""))) is not None
     and "--prerelease" in text([s.get("run", "") for s in pre.get("steps", [])]),
     "prerelease only for a tag with a suffix, and only as a prerelease")
creators = [n for n, j in jobs.items() if "gh release create" in text([s.get("run", "") for s in j.get("steps", [])])]
need(sorted(creators) == ["prerelease", "release"], f"only prerelease and release create releases ({creators})")
need(not any("gh release edit" in text([s.get("run", "") for s in j.get("steps", [])]) for j in jobs.values()),
     "no job edits a release")
gate = jobs.get("index-environment", {})
need("exit 1" in text([s.get("run", "") for s in gate.get("steps", [])]), "index-environment fails the run when pypi has no reviewer")
# The release notes are public: they say nothing about the development repository or its private state.
notes = [s.get("run", "") for s in jobs.get("dist", {}).get("steps", []) if "notes.md" in (s.get("run") or "")]
leak = re.compile(r"private|GH_TOKEN|-dev\b|internal/|Azure|owner|helper|session", re.IGNORECASE)
need(len(notes) == 1 and not leak.search(notes[0]),
     f"the release notes say nothing private ({sorted(set(m.group(0) for n in notes for m in leak.finditer(n)))})")
print(f"{len(bad)} failed")
sys.exit(1 if bad else 0)
PY
result "publishing rules of $release" $?

# ---- 4. version probes of cargo subcommands --------------------------------------------------------------------------
# `cargo <sub> --version` hands `<sub> --version` to the tool, and a subcommand such as cargo-zigbuild's `zigbuild`
# takes no --version: it exits non-zero, and under Actions' `bash -e` fails the step. The probe is the binary
# itself, `cargo-<sub> --version`, as tests/build_tools_lock_azure.sh runs it. Checked in the `run:` blocks of every
# workflow, comments left out; a finding fails the step whichever workflow it is in. First the check is run on small
# workflows of its own, so the batch shows it both finding the mistake and passing the right forms.
"$w/venv/bin/python" -I - "$repo"/.github/workflows/*.yml <<'PY'
import re, sys, yaml

probe = re.compile(r"\bcargo\s+(?!-)([A-Za-z0-9_-]+)\s+(--version|-V)\b")

def findings(wf, name):
    out = []
    for jname, job in (wf.get("jobs") or {}).items():
        for step in job.get("steps", []) or []:
            for line in str(step.get("run") or "").splitlines():
                if line.lstrip().startswith("#"):
                    continue
                for m in probe.finditer(line):
                    out.append(f"{name} job {jname}: `{m.group(0)}`, probe `cargo-{m.group(1)} {m.group(2)}`")
    return out

def workflow(run):
    return yaml.safe_load("jobs:\n  build:\n    steps:\n      - run: |\n" + "".join(f"          {l}\n" for l in run.splitlines()))

# Self-test: (run block, findings expected)
cases = [
    ("cargo zigbuild --version\ncargo zigbuild --locked --release", 1),
    ("cargo deny -V", 1),
    ("cargo --version", 0),
    ("cargo -V", 0),
    ("cargo-zigbuild --version", 0),
    ("rustc --version\ncargo build --locked", 0),
    ("# cargo zigbuild --version", 0),
]
bad = []
for run, want in cases:
    got = findings(workflow(run), "self-test")
    ok = len(got) == want
    print(("ok   " if ok else "FAIL ") + f"self-test: {run.splitlines()[0]!r} gives {len(got)} finding(s), {want} expected")
    if not ok:
        bad.append(f"self-test {run!r}")

for path in sys.argv[1:]:
    for f in findings(yaml.safe_load(open(path)), path.rsplit("/", 1)[-1]):
        print("FAIL " + f)
        bad.append(f)
print(f"{len(bad)} failed (self-tests and cargo subcommand version probes)")
sys.exit(1 if bad else 0)
PY
result "no \`cargo <subcommand> --version\` in a workflow's run blocks" $?

az_log "workflow lint: $fails failed"
(( fails == 0 ))
