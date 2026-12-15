#!/usr/bin/env bash
# Azure ML step for `synaptext audit --export`: the records of the two README examples, from a real run, for the golden
# tests of crates/bench-cli/src/audit/export.rs, and the Python export end to end. Submit from a clean checkout:
#   AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh audit-export-<sha> tests/audit_export_azure.sh
# Each record is printed as one line, `RECORD <example> <sha256> <base64 of gzip>`, then its LaTeX export. Decode with
#   grep '^RECORD planted_leak ' log | cut -d' ' -f4 | base64 -d | gunzip > crates/bench-cli/tests/fixtures/audit_export/planted_leak.json
# and write the goldens next to it with `synaptext audit --record <that file> --export latex|markdown`.
set -uo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
cd "$SYNAPTEXT_ROOT/repo"
az_log "audit export at $(cat COMMIT)"
az_core_env
az_build_bench || { az_log "synaptext did not build"; exit 1; }
export SYNAPTEXT_BIN="$SYNAPTEXT_ROOT/bin/synaptext" SYNAPTEXT_AUDIT_E2E=1
py="$SYNAPTEXT_ROOT/envs/core/bin/python"
out="$SYNAPTEXT_ROOT/tmp/audit-export"
rm -rf "$out" && mkdir -p "$out"
rc=0
for ex in planted_leak honest; do
  "$SYNAPTEXT_BIN" --repo . audit --example "$ex" --out "$out" --json > "$out/$ex.doc.json" || { az_log "$ex: exit $?"; rc=1; }
  rec=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["record_path"])' "$out/$ex.doc.json") || { rc=1; continue; }
  echo "RECORD $ex $(sha256sum "$rec" | cut -d' ' -f1) $(gzip -9nc "$rec" | base64 -w0)"
  "$SYNAPTEXT_BIN" --repo . audit --record "$rec" --export latex || rc=1
done
"$py" -m pytest -q -rs -p no:cacheprovider tests/test_audit_api.py || rc=1
az_log "audit export exit $rc"
exit "$rc"
