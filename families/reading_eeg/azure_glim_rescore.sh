#!/usr/bin/env bash
# Score the saved GLIM outputs of E2.1 and E2.6 again and rewrite their two records, on one Azure ML node: for a change
# of glim_scores.py. Nothing is trained or decoded: run_e21.py and run_e26.py run their CPU stage (--resume <run id>).
# The `glim` job's state holds both runs and the split table; it is mounted read-only (submit.sh, entry.sh; its path
# comes in as AZ_IN_glim), and the run folders are copied to the node, the checkpoints linked:
# az-input glim
# az-no-sync
# Node setup: the core env and `setup.sh env E2.1` (the GLIM env and clone, the sentence-embedding model).
#   AZ_TIMEOUT=7200 scripts/azure/submit.sh glim-rescore-$(git rev-parse --short HEAD) families/reading_eeg/azure_glim_rescore.sh
# The job log holds both records between [record-begin] and [record-end] lines, as entry.sh prints new ones, and the
# list of the values that changed; a changed score, other than a p-value or a null, fails the job.
set -euo pipefail
source "$SYNAPTEXT_ROOT/env.sh"
for _sx_v in ${!BENCH_@}; do _sx_n="SYNAPTEXT_${_sx_v#*_}"; [[ -n "${!_sx_n:-}" || -z "${!_sx_v}" ]] || export "$_sx_n=${!_sx_v}"; done; unset _sx_v _sx_n  # BENCH_* until a later release; synaptext-rename: keep
source "$SYNAPTEXT_ROOT/repo/scripts/azure/lib.sh"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
C="$SYNAPTEXT_ROOT/envs/core/bin/python"
cd "$REPO"
S="${AZ_IN_glim:?the glim job state is not mounted}"
R21="$(basename "$(ls results/reading_eeg/glim_e21/*.json | tail -1)" .json)"
R26="$(basename "$(ls results/reading_eeg/glim_e26/*.json | tail -1)" .json)"

az_core_env
mkdir -p "$SYNAPTEXT_RUNS/reading_eeg/_setup" "$SYNAPTEXT_DATA/zuco/derived/glim"
bash "$HERE/setup.sh" env E2.1
cp "$S/derived_glim/split_rows.json" "$S/derived_glim/counts.json" "$SYNAPTEXT_DATA/zuco/derived/glim/"
for r in "glim_e21/$R21" "glim_e26/$R26"; do
  d="$SYNAPTEXT_RUNS/reading_eeg/$r"
  mkdir -p "$d"
  rsync -r --exclude='*.ckpt' --exclude=train_logs-checkpoints --exclude='work_*' --exclude=train_work "$S/runs/reading_eeg/$r/" "$d/"
  if [[ -d "$S/runs/reading_eeg/$r/train_logs-checkpoints" ]]; then
    ln -s "$S/runs/reading_eeg/$r/train_logs-checkpoints" "$d/train_logs-checkpoints"
  fi
  rm -f "$d/scores.json"
done
mkdir -p "$SYNAPTEXT_ROOT/tmp/before" && cp results/reading_eeg/glim_e2[16]/*.json "$SYNAPTEXT_ROOT/tmp/before/"
"$C" -m families.reading_eeg.run_e21 --device cpu --resume "$R21"
"$C" -m families.reading_eeg.run_e26 --device cpu --resume "$R26"
for f in "results/reading_eeg/glim_e21/$R21.json" "results/reading_eeg/glim_e26/$R26.json"; do
  echo "[record-begin $f $(sha256sum "$f" | cut -d' ' -f1)]"
  gzip -9c "$f" | base64 -w 120 | sed 's/^/[record] /'
  echo "[record-end $f]"
done
"$C" - "$SYNAPTEXT_ROOT/tmp/before" results/reading_eeg/glim_e21/"$R21".json results/reading_eeg/glim_e26/"$R26".json <<'PY'
import json, pathlib, sys


def of_a_test(k):   # a p-value, a null or a count of p-values: what a change of the tests may move
    return (k.startswith(("perm_", "within_task_", "n_participants_p05")) or k.endswith("_p")
            or k in ("p_eeg_greater", "n_sentences"))


bad = 0


def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (k,))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, x


for f in sys.argv[2:]:
    old = json.loads((pathlib.Path(sys.argv[1]) / pathlib.Path(f).name).read_text())
    new = json.loads(pathlib.Path(f).read_text())
    for part in ("summary", "per_participant", "paired", "comparison", "leak"):
        a, b = (dict(leaves(d.get(part) if isinstance(d.get(part), dict) else dict(enumerate(d.get(part) or []))))
                for d in (old, new))
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b or abs(a[k] - b[k]) > 1e-6:
                may = of_a_test(str(k[-1]))
                bad += not may
                print("CHANGED" if may else "SCORE CHANGED", new["experiment"], part, "/".join(map(str, k)), a.get(k), "->", b.get(k))
    for k, v in new["criteria"].items():
        if old["criteria"].get(k) != v:
            print("CRITERION", new["experiment"], k, old["criteria"].get(k), "->", v)
sys.exit(1 if bad else 0)
PY
