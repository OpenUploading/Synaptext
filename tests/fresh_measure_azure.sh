#!/usr/bin/env bash
# Azure ML step: `synaptext measure` end to end on a fresh machine, as an outsider who has only the README
# (PLAN 7.1 and "Finished means"). Submit from a clean checkout of the branch under test:
#   AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=21600 scripts/azure/submit.sh fresh-measure-<sha> tests/fresh_measure_azure.sh
#
# The outsider:
#   - runs under `env -i` in a new HOME, with no workspace, no SYNAPTEXT_*/BENCH_* variables and none of the node's caches;
#     the only tools are the README's prerequisites (git, uv, Rust from the official rustup servers) and a C compiler;
#   - runs the README's Quick start block as written (tests/quick_start.sh reads it the same way): `git clone` (pointed
#     at a one-commit snapshot of the code under test), `cargo install --locked --path crates/bench-cli`,
#     `synaptext setup core`, the audit example;
#   - runs `synaptext doctor`, then `synaptext measure <id>` as the README's next paragraph says, without --yes and with no
#     terminal (it must stop with exit 4 and say how to go on), then `synaptext measure <id> --yes --json` for each
#     experiment of FRESH_EXPERIMENTS (default "E1.1 E1.5 E2.2"), with `--gpu 0 ... n-1` where `synaptext list --json`
#     says the experiment uses n cards.
#
# Checks for each experiment (the step exits 1 if any fails, after trying every experiment):
#   - `synaptext measure` exits 0 and its JSON says "ok": true;
#   - every record it names exists, and each value in the record's `comparison` is within the experiment's tolerance
#     (the row's criterion, in points) of the measured value in results/index.json at the commit under test, i.e. the
#     record committed on main;
#   - a second `synaptext measure <id> --yes --json` finds every step already done and runs nothing.
#
# The records are evidence, not results: they stay in the outsider's clone and are printed into the job log as
# `[fresh-record] <path> <sha256> <gzip, base64>` lines; nothing is copied to the repository's results/, so
# scripts/azure/entry.sh prints no new record. Every command's stdout and stderr are kept under $SYNAPTEXT_ROOT/fresh-measure/
# logs and their ends are printed, so the log shows what an outsider would have seen. A preempted job starts again
# from an empty HOME (nothing here is run state).
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
experiments=${FRESH_EXPERIMENTS:-E1.1 E1.5 E2.2}
q="$SYNAPTEXT_ROOT/fresh-measure"
rm -rf "$q" && mkdir -p "$q/logs"
url=https://github.com/OpenUploading/Synaptext
az_log "fresh-machine measure at $(cat "$SYNAPTEXT_ROOT/repo/COMMIT"): $experiments"

# ---- The machine: the README's prerequisites, nothing else ----------------------------------------------------------
command -v cc >/dev/null || { apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential; }
export RUSTUP_HOME="$q/rustup" CARGO_HOME="$q/cargo"
curl -sSf --retry 3 -o "$q/rustup-init" https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init
chmod +x "$q/rustup-init"
"$q/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain stable
export PATH="$CARGO_HOME/bin:$PATH"
cargo --version && uv --version && git --version
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# The code under test as a one-commit repository, which the README's `git clone` clones.
cp -a "$SYNAPTEXT_ROOT/repo" "$q/src"
git -C "$q/src" init -q
git -C "$q/src" add -A
git -C "$q/src" -c user.name=fresh -c user.email=fresh@localhost commit -q -m "snapshot of $(cat "$q/src/COMMIT")"

home="$q/home"
tools="$q/tools"
mkdir -p "$home" "$tools"
for t in git cargo uv rustc rustup; do ln -s "$(command -v "$t")" "$tools/$t"; done
clone="$home/Synaptext"

# run_clean <cmd>: <cmd> in the outsider's shell (new HOME, `env -i`, the README's tools on PATH).
run_clean() {
  env -i HOME="$home" USER=outsider LANG=C.UTF-8 TERM=dumb \
    PATH="$home/.cargo/bin:$tools:/usr/local/bin:/usr/bin:/bin" RUSTUP_HOME="$RUSTUP_HOME" \
    bash -c "$1"
}
run_clean "git config --global url.'$q/src'.insteadOf '$url' && git config --global advice.detachedHead false"

# phase <name> <cmd>: run <cmd> as the outsider, in the clone once it exists, stdin closed; keep stdout and stderr in
# logs/<name>.{out,err}; print the exit status, the wall time and the ends of both streams. Returns the exit status.
times=()
phase() {
  local name=$1 cmd=$2 t0 rc=0 dir='"$HOME"'
  [[ -d "$clone" ]] && dir='"$HOME/Synaptext"'
  az_log "[fresh] $name: $cmd"
  t0=$(date +%s)
  run_clean "cd $dir && $cmd" </dev/null >"$q/logs/$name.out" 2>"$q/logs/$name.err" || rc=$?
  local secs=$(( $(date +%s) - t0 ))
  times+=("$name $secs s (exit $rc)")
  az_log "[fresh] $name: exit $rc after $secs s"
  echo "----- $name: stdout (last 40 lines)"; tail -n 40 "$q/logs/$name.out" || true
  echo "----- $name: stderr (last 40 lines)"; tail -n 40 "$q/logs/$name.err" || true
  return $rc
}

failed=()
# ---- The README's Quick start block, as written -----------------------------------------------------------------------
block=$(awk '/^<!-- quick-start:start/ { f = 1; next } /^<!-- quick-start:end/ { f = 0 } f && !/^```/' "$q/src/README.md")
grep -q "^git clone $url" <<<"$block" || { echo "no quick-start block with \`git clone $url\` in README.md" >&2; exit 1; }
phase quick-start "set -euo pipefail; set -x; $block" || { failed+=(quick-start); }
[[ -x "$home/.cargo/bin/synaptext" ]] || { az_log "[fresh] no synaptext after the quick start: stopping"; printf '%s\n' "${times[@]}"; exit 1; }
py="$home/.synaptext/envs/core/bin/python"
[[ -x "$py" ]] || { az_log "[fresh] no core env after the quick start: stopping"; printf '%s\n' "${times[@]}"; exit 1; }

phase doctor "synaptext doctor" || failed+=(doctor)
phase list "synaptext list --json" || failed+=(list)

# ---- synaptext measure, per experiment --------------------------------------------------------------------------------------
first=1
for id in $experiments; do
  n=$("$py" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(next((e["gpus"] or 0) for e in d["experiments"] if e["id"] == sys.argv[2]))' \
        "$q/logs/list.out" "$id") || { failed+=("$id:unknown"); continue; }
  gpu=""; for ((i = 0; i < n; i++)); do gpu+=" --gpu $i"; done

  if [[ $first == 1 ]]; then
    # The README's next step, as written: no --yes and no terminal. It must stop before downloading (exit 4).
    first=0
    rc=0; phase "$id-no-yes" "synaptext measure $id$gpu" || rc=$?
    [[ $rc == 4 ]] || { az_log "[fresh] $id without --yes: exit $rc, expected 4"; failed+=("$id:no-yes"); }
  fi

  rc=0; phase "$id-measure" "synaptext measure $id --yes --json$gpu" || rc=$?
  ok=0
  "$py" -I - "$q/logs/$id-measure.out" "$clone" "$id" "$rc" <<'EOF' || ok=$?
"""Checks one `synaptext measure --json` document: exit 0 and ok, its records exist, and each measured value is within the
row's tolerance (points) of the measured value in results/index.json, the record committed at the commit under test."""
import base64, gzip, hashlib, json, sys
from pathlib import Path

out, clone, exp, rc = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
bad = []
try:
    doc = json.loads(out.read_text())
except ValueError as e:
    print(f"[fresh-check] {exp}: stdout is not one JSON document ({e})")
    sys.exit(1)
for s in doc.get("steps", []):
    print(f"[fresh-check] {exp}: step {s.get('id')}: {s.get('status')}  {str(s.get('detail') or '')[:200]}")
if rc != 0 or not doc.get("ok"):
    bad.append(f"exit {rc}, ok {doc.get('ok')}, error {doc.get('error')!r}")
rows = {r["target_id"]: r for r in json.loads((clone / "results/index.json").read_text())["rows"]
        if r["experiment"] == exp}
records = doc.get("records") or []
if not records and not bad:
    bad.append("no record named")
for rec in records:
    p = Path(rec) if Path(rec).is_absolute() else clone / rec
    if not p.is_file():
        bad.append(f"record {rec} does not exist")
        continue
    raw = p.read_bytes()
    r = json.loads(raw)
    shown = p.relative_to(clone) if clone in p.parents else p
    print(f"[fresh-record] {shown} {hashlib.sha256(raw).hexdigest()} "
          f"{base64.b64encode(gzip.compress(raw, mtime=0)).decode()}")
    print(f"[fresh-check] {exp}: record {p.name}, wall_secs {r.get('wall_secs')}, bench_commit {r.get('bench_commit')}")
    seen = set()
    for c in r.get("comparison", []):
        tid, m = c.get("target_id"), c.get("measured")
        row = rows.get(tid)
        if row is None:
            print(f"[fresh-check] {exp}: {tid}: measured {m}; no row on main to compare with")
            continue
        seen.add(tid)
        tol, ref = row["criterion"]["tolerance"], row["measured"]
        if row["criterion"]["kind"] != "abs_gap" or m is None or ref is None:
            bad.append(f"{tid}: cannot compare (criterion {row['criterion']['kind']}, measured {m}, main {ref})")
            continue
        d = round((m - ref) * 100, 2)
        state = "ok" if abs(d) <= tol else "OFF"
        print(f"[fresh-check] {exp}: {tid}: measured {m}, main {ref} ({row['run_id']}), "
              f"difference {d:+.2f} pts, tolerance {tol} pts: {state}")
        if state != "ok":
            bad.append(f"{tid}: {d:+.2f} pts from main's record, tolerance {tol}")
    for tid in sorted(set(rows) - seen):
        bad.append(f"{tid}: on main, not in the new record")
for b in bad:
    print(f"[fresh-check] {exp}: FAIL {b}")
print(f"[fresh-check] {exp}: {'FAIL' if bad else 'pass'}")
sys.exit(1 if bad else 0)
EOF
  [[ $ok == 0 ]] || failed+=("$id:measure")

  # Run again: every step must be found done, and nothing run.
  rc=0; phase "$id-again" "synaptext measure $id --yes --json$gpu" || rc=$?
  again=$("$py" -I -c 'import json,sys; d=json.load(open(sys.argv[1])); print(" ".join(sorted({s["status"] for s in d.get("steps", [])})))' \
            "$q/logs/$id-again.out" 2>/dev/null || echo unreadable)
  az_log "[fresh] $id a second time: exit $rc, step statuses: $again"
  [[ $rc == 0 && "$again" == already_done ]] || failed+=("$id:again")
done

echo "----- wall times"
printf '  %s\n' "${times[@]}"
if [[ ${#failed[@]} -gt 0 ]]; then
  az_log "[fresh] failed: ${failed[*]}"
  exit 1
fi
az_log "[fresh] all checks passed: $experiments"
