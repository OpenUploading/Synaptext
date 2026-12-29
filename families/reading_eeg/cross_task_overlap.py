#!/usr/bin/env python
"""Overlap of the upstream `unique_sent` split across tasks (E2.2, E2.3 records: `cross_task_overlap`).

Wang's data.py cuts each task's sentence list 80/10/10 in file order, per task, so a sentence that two tasks share
can be in one task's train split and another task's test split. ZuCo 1.0 NR and TSR share 48 sentences, and
ZuCo 2.0 NR draws on the same Wikipedia pool as ZuCo 1.0 NR / TSR. The recipe stays the paper's. This only counts,
in the paper's own setup and per task, the test sentences whose text is also in a
training split, of this task or of any other task in the run's task set.

Sentence of a slot: make_disjoint_split.canonical, the content most subjects have at that index. Matching uses
make_disjoint_split's normalisation, the split_audit.loose key (accents, case, punctuation and spacing ignored):
  in_any_train            the test sentence's loose key equals the loose key of a training sentence ("exact text");
  in_any_train_fuzzy_0.9  or a training key at split_audit.ratio >= 0.9 (difflib without autojunk, the larger of the
                          two orders; a superset of the exact count).
The committed records of E2.2 (20261204T131905Z-e22) and E2.3 (20261208T224706Z-e23) hold in_any_train_fuzzy_0.9 = 8
and 4. They were counted before 2026-12-28 with difflib's default autojunk and in one order, which can miss a pair
when the training key has 200 or more characters, so 8 and 4 are lower bounds. The exact counts (7 and 4) do not use
difflib. A resumed run reads its saved cross_task_overlap.json back: remove that file to count again.
The unit is the unique test sentence of a task (loose key). test_slots also counts repeats inside the test split.
Slots no subject has (None) are skipped.

Run in the reading_eeg_wang env (the pickles hold numpy 1.x objects); eeg2text.cross_task_overlap does this:
  python families/reading_eeg/cross_task_overlap.py --pickle-root $SYNAPTEXT_DATA/zuco/derived/wang \
      --task-name task1_task2_task3 --out overlap.json
`overlap` and `split_keys` import only the standard library, so the core env's tests can call them.
"""
from __future__ import annotations  # the wang env is Python 3.8

import argparse
import json
import os
import pickle
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_disjoint_split import canonical  # noqa: E402
from split_audit import best_fuzzy, loose, wang_dividers  # noqa: E402

# = eeg2text.TASK_DIRS (a test checks); the upstream task keys of a --task_name and their pickle directories
TASK_DIRS = {"task1": "task1-SR", "task2": "task2-NR", "task3": "task3-TSR", "taskNRv2": "task2-NR-2.0"}
FUZZY = 0.9
NORMALISATION = ("make_disjoint_split.canonical sentence per slot; split_audit.loose keys (exact); difflib ratio "
                 f">= {FUZZY} between loose keys, without autojunk, the larger of the two orders (fuzzy); "
                 "unit: unique test sentence per task")


def tasks_of(task_name: str) -> list[str]:
    return [t for t in TASK_DIRS if re.search(rf"(^|_){t}($|_)", task_name)]


def split_keys(canon: list) -> dict:
    """{split: [loose key of every slot that has a sentence]} under Wang's file-order cut of one task's slots."""
    train_end, dev_end = wang_dividers(len(canon))
    out = {"train": [], "dev": [], "test": []}
    for i, s in enumerate(canon):
        if s is not None:
            out["train" if i < train_end else ("dev" if i < dev_end else "test")].append(loose(s))
    return out


def overlap(canons: dict) -> dict:
    """canons = {task key: canonical sentence per slot, in file order} -> counts per task and in total."""
    keys = {t: split_keys(c) for t, c in canons.items()}
    train = {t: set(k["train"]) for t, k in keys.items()}
    pool = {}
    for t, ks in train.items():
        for k in ks:
            pool.setdefault(k, []).append(t)
    per_task = {}
    for t, k in keys.items():
        test = sorted(set(k["test"]))
        exact = [x for x in test if x in pool]
        fuzzy = [x for x in test if x in pool or best_fuzzy(x, pool, FUZZY)[0]]
        per_task[t] = {
            "test_sentences": len(test),
            "test_slots": len(k["test"]),
            "in_any_train": len(exact),
            "in_own_task_train": sum(x in train[t] for x in test),
            "in_other_task_train": sum(any(x in train[u] for u in train if u != t) for x in test),
            "in_any_train_fuzzy_0.9": len(fuzzy),
            "in_train_of": {u: sum(x in train[u] for x in test) for u in train},
        }
    total = {f: sum(v[f] for v in per_task.values())
             for f in ("test_sentences", "in_any_train", "in_own_task_train", "in_other_task_train",
                       "in_any_train_fuzzy_0.9")}
    return {"per_task": per_task, "total": total, "normalisation": NORMALISATION}


def pickle_path(root: str, task: str) -> str:
    d = TASK_DIRS[task]
    return os.path.join(root, d, "pickle", f"{d}-dataset.pickle")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle-root", required=True)
    ap.add_argument("--task-name", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    t0 = time.time()
    canons, sources = {}, {}
    for t in tasks_of(args.task_name):
        p = pickle_path(args.pickle_root, t)
        with open(p, "rb") as f:
            data = pickle.load(f)
        canons[t] = canonical(data)
        sha_file = p + ".sha256"
        sources[t] = {"pickle": os.path.realpath(p), "subjects": len(data),
                      "sha256": open(sha_file).read().split()[0] if os.path.exists(sha_file) else None}
        del data
        print(f"{t}: {len(canons[t])} slots from {p}", flush=True)
    res = overlap(canons)
    res.update({"task_name": args.task_name, "pickles": sources})
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, args.out)
    print(json.dumps(res["total"]), f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
