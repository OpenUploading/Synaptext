#!/usr/bin/env bash
# Licensing step: `reuse lint` and `cffconvert --validate` on the submitted tree. As an extra step of
# every head in a test batch (scripts/azure/pytest_batch.sh runs it after the head's pytest.sh):
#   AZ_BATCH_EXTRA=tests/licensing_azure.sh scripts/azure/submit_batch.sh <head>...
# or alone, with the usual tests after it when LICENSING_WITH_TESTS=1:
#   AZ_TIMEOUT=3600 scripts/azure/submit.sh licensing tests/licensing_azure.sh [pytest args...]
# The tree is `git archive HEAD` plus COMMIT, with no .git, so reuse lints every file under the repo directory; files
# the tests write there (caches, Vale's grammars) fall under REUSE.toml's `**` annotation like every other file.
# Exit status: the first non-zero of reuse, cffconvert and, when run, the tests.
set -uo pipefail
# The workspace this tree is in (as scripts/azure/pytest.sh finds it): a batch runs each head in a root of its own.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$(dirname "${BASH_SOURCE[0]}")/.."
L="$SYNAPTEXT_ROOT/envs/licensing"
[[ -x "$L/bin/python" ]] || uv venv -q --python 3.10 "$L"
# cffconvert 2.0.0 reads its schema through jsonschema 3, which imports pkg_resources (setuptools).
uv pip install -q --python "$L/bin/python" "reuse==6.3.0" "cffconvert==2.0.0" "setuptools<81"
az_log "$("$L/bin/reuse" --version 2>&1 | head -n 1); cffconvert $("$L/bin/cffconvert" --version 2>&1 | head -n 1)"
"$L/bin/reuse" lint; rc_reuse=$?
az_log "reuse lint exit $rc_reuse"
"$L/bin/cffconvert" --validate -i CITATION.cff; rc_cff=$?
az_log "cffconvert --validate exit $rc_cff"
rc_tests=0
if [[ "${LICENSING_WITH_TESTS:-0}" == 1 ]]; then bash scripts/azure/pytest.sh "$@"; rc_tests=$?; fi
exit $(( rc_reuse != 0 ? rc_reuse : rc_cff != 0 ? rc_cff : rc_tests ))
