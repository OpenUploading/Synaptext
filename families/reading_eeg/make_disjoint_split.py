#!/usr/bin/env python
"""Control C4 (E2.5): ZuCo pickles whose upstream 80/10/10 cut is disjoint by canonical sentence across tasks.

Wang's `unique_sent` setting cuts each task's sentence list in file order (data.py: first int(0.8n) slots
train, next int(0.1n) dev, rest test), so a sentence that occurs in two tasks (the 48 NR/TSR duplicates) or
twice in one task can sit in train in one place and in test in another. This script removes exactly that and
changes nothing else:

  1. every sentence slot of every task gets the canonical sentence of its index (the text most subjects have);
  2. slots are joined into groups of the same sentence: equal loose keys (split_audit.loose: accents, case,
     punctuation and spacing ignored) or a difflib ratio >= 0.9 between loose keys (difflib's default autojunk, in
     one order: it can miss a pair when a loose key has 200 or more characters. The rule stays, because E2.5's split
     and the protocols built on it rest on it; missed_near_matches reports the pairs it left in two splits);
  3. a group that spans two or more tasks is dropped from every task (docs/experiments.md E2.5: "dropping the 48
     NR/TSR duplicate sentences");
  4. a group inside one task keeps its first slot; the later repeats are dropped;
  5. the remaining slots keep their file order, and every subject's list is cut to them, so the upstream
     scripts (unmodified) cut them 80/10/10 as before. No two kept slots share a canonical sentence, so no
     canonical sentence can be in two splits.

The split is disjoint by canonical sentence, not by each subject's own label: a subject whose label at a slot is
another slot's sentence is not seen here. In E2.5's view, 32 of ZKB's task3-TSR labels are other slots' sentences
(families/reading_eeg/SPEC.md, C4; pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml leaves those units out).

The new pickles go to <out-root>/<task>/pickle/<task>-dataset.pickle with the upstream file names, so a
stand-in HOME can point at them. <out-root>/split_manifest.json lists the dropped slots and why, the per-split
counts, and sha256 sums of the input pickles and of each split's sentence list (sentence text stays in
<out-root>/sentences/, never in the repo).

Run in the reading_eeg_wang env (the pickles hold numpy 1.x objects; a numpy 2 env would write pickles the
upstream env cannot read):
  python families/reading_eeg/make_disjoint_split.py --pickle-root $SYNAPTEXT_DATA/zuco/derived/wang \
      --out-root $SYNAPTEXT_DATA/zuco/derived/wang_disjoint
"""
import argparse
import collections
import difflib
import hashlib
import json
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_audit import loose, norm, ratio, sha, wang_dividers  # noqa: E402

TASKS = [("task1", "task1-SR"), ("task2", "task2-NR"), ("task3", "task3-TSR")]
FUZZY = 0.9


def canonical(data):
    """Canonical sentence per slot index: the content most subjects have there (None if no subject has it)."""
    subjects = list(data.keys())
    n = len(data[subjects[0]])
    out = []
    for i in range(n):
        c = collections.Counter(data[s][i]["content"] for s in subjects
                                if i < len(data[s]) and data[s][i] is not None)
        out.append(c.most_common(1)[0][0] if c else None)
    return out


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def sentence_groups(slots, cutoff=FUZZY):
    """slots: list of (task, index, sentence). Returns the group id of every slot (same sentence = same id)."""
    keys = [loose(s) if s is not None else None for _, _, s in slots]
    dsu = DSU(len(slots))
    first = {}
    for k, key in enumerate(keys):
        if key is None:
            continue
        if key in first:
            dsu.union(first[key], k)
        else:
            first[key] = k
    uniq = list(first.items())
    for a in range(len(uniq)):
        ka, ia = uniq[a]
        for b in range(a + 1, len(uniq)):
            kb, ib = uniq[b]
            sm = difflib.SequenceMatcher(None, ka, kb)
            if sm.real_quick_ratio() >= cutoff and sm.quick_ratio() >= cutoff and sm.ratio() >= cutoff:
                dsu.union(ia, ib)
    return [dsu.find(k) if keys[k] is not None else None for k in range(len(slots))]


def plan(canons):
    """canons: {task: [sentence or None per slot]} -> ({task: kept slot indices}, [dropped records])."""
    slots = [(t, i, s) for t, c in canons.items() for i, s in enumerate(c)]
    gid = sentence_groups(slots)
    tasks_of = collections.defaultdict(set)
    for (t, _, _), g in zip(slots, gid):
        if g is not None:
            tasks_of[g].add(t)
    seen = set()
    keep = {t: [] for t in canons}
    dropped = []
    for (t, i, s), g in zip(slots, gid):
        if g is None:
            dropped.append({"task": t, "index": i, "reason": "no subject has this slot"})
        elif len(tasks_of[g]) > 1:
            dropped.append({"task": t, "index": i, "reason": "cross_task_duplicate",
                            "tasks": sorted(tasks_of[g])})
        elif g in seen:
            dropped.append({"task": t, "index": i, "reason": "within_task_repeat"})
        else:
            seen.add(g)
            keep[t].append(i)
    return keep, dropped


def check_disjoint(split_sents, cutoff=FUZZY):
    """No loose key (or difflib >= cutoff match) shared between any two splits; returns the offending pairs."""
    bad = []
    names = list(split_sents)
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            A = {loose(s) for s in split_sents[names[a]]}
            B = {loose(s) for s in split_sents[names[b]]}
            bad += [(names[a], names[b], k) for k in A & B]
            for ka in A:
                for kb in B:
                    sm = difflib.SequenceMatcher(None, ka, kb)
                    if ka != kb and sm.real_quick_ratio() >= cutoff and sm.quick_ratio() >= cutoff \
                            and sm.ratio() >= cutoff:
                        bad.append((names[a], names[b], ka[:40] + " ~ " + kb[:40]))
    return bad


def missed_near_matches(split_sents, cutoff=FUZZY):
    """Pairs of loose keys in two splits that match at split_audit.ratio >= cutoff (no autojunk, the larger of the two
    orders) and that check_disjoint's own ratio leaves out: [(split a, split b, key a, key b, ratio)], each key as the
    first 12 hex digits of its sha256 (no sentence text)."""
    def short(key):
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]

    out = []
    names = list(split_sents)
    keys = {n: sorted({loose(s) for s in split_sents[n]}) for n in names}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            for ka in keys[names[a]]:
                for kb in keys[names[b]]:
                    sm = difflib.SequenceMatcher(None, ka, kb)
                    if ka == kb or sm.real_quick_ratio() < cutoff or sm.quick_ratio() < cutoff \
                            or sm.ratio() >= cutoff:
                        continue
                    r = ratio(ka, kb)
                    if r >= cutoff:
                        out.append((names[a], names[b], short(ka), short(kb), round(r, 3)))
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--tasks", default="task1-SR,task2-NR,task3-TSR")
    args = ap.parse_args()
    t0 = time.time()
    want = args.tasks.split(",")
    sel = [(k, d) for k, d in TASKS if d in want]
    data, canons, src = {}, {}, {}
    for k, d in sel:
        p = os.path.join(args.pickle_root, d, "pickle", f"{d}-dataset.pickle")
        with open(p, "rb") as f:
            data[d] = pickle.load(f)
        canons[d] = canonical(data[d])
        src[d] = {"path": p, "sha256": sha256_file(p)}
    keep, dropped = plan(canons)

    os.makedirs(os.path.join(args.out_root, "sentences"), exist_ok=True)
    per_task, split_sents = {}, {"train": [], "dev": [], "test": []}
    for k, d in sel:
        idx = keep[d]
        new = {s: [sents[i] if i < len(sents) else None for i in idx] for s, sents in data[d].items()}
        out = os.path.join(args.out_root, d, "pickle", f"{d}-dataset.pickle")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".tmp", "wb") as f:
            pickle.dump(new, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(out + ".tmp", out)
        n = len(idx)
        tr, dv = wang_dividers(n)
        cut = {"train": idx[:tr], "dev": idx[tr:dv], "test": idx[dv:]}
        per_task[d] = {"n_slots_in": len(canons[d]), "n_slots_kept": n,
                       "n_dropped": sum(x["task"] == d for x in dropped),
                       "dividers": {"train_end": tr, "dev_end": dv, "n": n},
                       "splits": {}, "output": out, "output_sha256": sha256_file(out)}
        for sp, ii in cut.items():
            sents = [canons[d][i] for i in ii]
            split_sents[sp] += sents
            per_task[d]["splits"][sp] = {"n_sentence_slots": len(ii), "source_indices": ii,
                                         "sha256_sentences_in_order": sha(sents),
                                         "sha256_sentences_sorted_unique_normalised": sha(sorted({norm(x) for x in sents}))}
            with open(os.path.join(args.out_root, "sentences", f"{d}.{sp}.tsv"), "w") as f:
                f.write("source_index\tsentence\n")
                f.writelines(f"{i}\t{canons[d][i]}\n" for i in ii)
    bad = check_disjoint(split_sents)
    if bad:
        raise SystemExit(f"split is not sentence-disjoint: {bad[:10]}")
    missed = missed_near_matches(split_sents)
    if missed:  # a warning only: E2.5's split is fixed by its record's sha256 sums, and a stricter one is a new split
        print(f"WARNING: {len(missed)} near match(es) between two splits at a difflib ratio >= {FUZZY} without "
              "autojunk, which the grouping rule missed. The first 10, as (split, split, sha256 of each loose key, "
              f"ratio): {missed[:10]}", flush=True)
    reasons = collections.Counter(x["reason"] for x in dropped)
    manifest = {"script": "families/reading_eeg/make_disjoint_split.py", "fuzzy_cutoff": FUZZY,
                "inputs": src, "tasks": per_task, "dropped": dropped, "dropped_by_reason": dict(reasons),
                "check": "no loose key or difflib >= 0.9 match (difflib's default autojunk, as the grouping rule) shared "
                         "between train, dev and test (all tasks pooled)",
                "near_matches_missed": len(missed),  # pairs at >= 0.9 without autojunk, which the rule does not see
                "secs": round(time.time() - t0)}
    with open(os.path.join(args.out_root, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print(json.dumps({"dropped_by_reason": dict(reasons),
                      "kept": {d: v["n_slots_kept"] for d, v in per_task.items()},
                      "splits": {d: {sp: v["splits"][sp]["n_sentence_slots"] for sp in v["splits"]}
                                 for d, v in per_task.items()}}, indent=1))


if __name__ == "__main__":
    main()
