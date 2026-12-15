#!/usr/bin/env bash
# Azure ML step for the generation audit: the record of the teacher-forcing example for the golden tests of
# crates/bench-cli/src/audit/export.rs, the audit's Python tests end to end, and ROUGE-1 F against torchmetrics.
#   AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh audit-gen-<sha> tests/audit_generation_azure.sh
# 1. Every generation example, its record printed as `RECORD <example> <sha256> <base64 of gzip>` and its Markdown
#    export. Decode as tests/audit_export_azure.sh says.
# 2. tests/test_audit.py, test_audit_models.py, test_audit_api.py (SYNAPTEXT_AUDIT_E2E=1) in the core env.
# 3. tests/test_compare_parity.py in the parity env of tests/compare_azure.sh (Python 3.8, torchmetrics 1.2.1, jiwer
#    3.0.4), with SYNAPTEXT_COMPARE_PARITY=1, so a missing package fails.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
az_log "audit generation at $(cat COMMIT)"
az_core_env
az_build_bench || { az_log "synaptext did not build"; exit 1; }
export SYNAPTEXT_BIN="$SYNAPTEXT_ROOT/bin/synaptext" SYNAPTEXT_AUDIT_E2E=1
py="$SYNAPTEXT_ROOT/envs/core/bin/python"
out="$SYNAPTEXT_ROOT/tmp/audit-generation"
rm -rf "$out" && mkdir -p "$out"
rc=0
for ex in generation_teacher_forcing generation_honest generation_collapsed; do
  "$SYNAPTEXT_BIN" --repo . audit --example "$ex" --out "$out" --json > "$out/$ex.doc.json" || { az_log "$ex: exit $?"; rc=1; }
  rec=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["record_path"])' "$out/$ex.doc.json") || { rc=1; continue; }
  echo "RECORD $ex $(sha256sum "$rec" | cut -d' ' -f1) $(gzip -9nc "$rec" | base64 -w0)"
  "$SYNAPTEXT_BIN" --repo . audit --record "$rec" --export markdown || rc=1
done
"$py" -m pytest -q -rs -p no:cacheprovider tests/test_audit.py tests/test_audit_models.py tests/test_audit_api.py || rc=1
P="$SYNAPTEXT_ROOT/envs/compare_parity"
PP="$P/bin/python"
rc_par=0
uv venv -q --python 3.8 "$P" &&
  { uv pip install -q --python "$PP" --index-url https://download.pytorch.org/whl/cpu "torch==2.4.1" ||
    uv pip install -q --python "$PP" "torch==2.4.1"; } &&
  uv pip install -q --python "$PP" "torchmetrics==1.2.1" "jiwer==3.0.4" "numpy==1.22.4" pytest || rc_par=$?
if (( rc_par == 0 )); then
  SYNAPTEXT_COMPARE_PARITY=1 "$PP" -m pytest -q -rs -p no:cacheprovider tests/test_compare_parity.py; rc_par=$?
fi
az_log "parity tests exit $rc_par"
(( rc_par == 0 )) || rc=1
az_log "audit generation exit $rc"
exit "$rc"
