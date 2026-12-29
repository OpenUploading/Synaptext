#!/usr/bin/env python
"""Audit Wang's `unique_sent` split on the ZuCo 1.0 v1 pickles (SPEC.md section 2.1, pitfalls 3-4).

Answers, from the converted data:
  * unique sentences per task;
  * per-split counts under the 80/10/10 file-order cut that `data.py` makes per task;
  * whether the 48 NR/TSR duplicate sentences land in different splits under `task1_task2_task3`;
  * a sha256 of the sentence list of every split, so later runs can prove they used the same split.

The sample counts come from the upstream `get_input_sample` filter itself (imported from the clone), so
they are the numbers `train_decoding.py` / `eval_decoding.py` see. Sentence text is written only to
--out-dir (next to the pickles); the --summary JSON holds counts, indices and hashes, no text.

Run in the reading_eeg_wang env (needs facebook/bart-large tokenizer files in the HF cache):
  python families/reading_eeg/split_audit.py \
      --pickle-root $SYNAPTEXT_DATA/zuco/derived/wang \
      --duplicates $SYNAPTEXT_DATA/zuco/ZuCo1/task_materials/duplicate_sentences.csv \
      --upstream $SYNAPTEXT_ROOT/upstream/MikeWangWZHL__EEG-To-Text \
      --out-dir $SYNAPTEXT_DATA/zuco/derived/wang/splits \
      --summary families/reading_eeg/splits/unique_sent_zuco1.json
"""
import argparse
import collections
import csv
import difflib
import hashlib
import io
import json
import os
import pickle
import re
import sys
import unicodedata

TASKS = [("task1", "task1-SR"), ("task2", "task2-NR"), ("task3", "task3-TSR")]
SPLITS = ("train", "dev", "test")


def norm(s):
    """Normalised form used for cross-task matching: NFKC, collapsed whitespace, casefolded."""
    return " ".join(unicodedata.normalize("NFKC", s).split()).casefold()


def loose(s):
    """Looser key for matching across tasks and against task_materials: accents stripped, dashes and quotes
    dropped, only lowercase letters and digits kept ('1879 - April' == '1879 – April', 'Württemberg' ==
    'Wurttemberg')."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.casefold())


def ratio(a, b):
    """difflib's ratio between two loose keys, scored without autojunk, the larger of the two orders.

    With autojunk (difflib's default), a second sequence of 200 or more characters leaves out of its index every
    character that occurs more than len // 100 + 1 times. ratio() can then fall far below the plain ratio: a
    220-character key whose first word differs from the other's scores 0.005 with autojunk and 0.989 without. A loose
    key has no spaces, so about 40 words is enough. Without autojunk the ratio can still depend on the order when
    matching blocks tie, so both orders are scored."""
    return max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio(),
               difflib.SequenceMatcher(None, b, a, autojunk=False).ratio())


def best_fuzzy(key, pool, cutoff=0.9):
    """(index list, ratio) of the closest loose key in pool = {loose_key: [indices]}, if ``ratio`` >= cutoff. The quick
    bounds do not depend on autojunk or on the order, and bound the ratio from above."""
    best, best_r = None, 0.0
    for k in pool:
        sm = difflib.SequenceMatcher(None, key, k, autojunk=False)
        if sm.real_quick_ratio() < cutoff or sm.quick_ratio() < cutoff:
            continue
        r = ratio(key, k)
        if r > best_r:
            best, best_r = k, r
    return (pool[best], best_r) if best is not None and best_r >= cutoff else ([], best_r)


def sha(lines):
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def wang_dividers(n):
    # data.py: train_divider = int(0.8*n); dev_divider = train_divider + int(0.1*n)
    train_div = int(0.8 * n)
    dev_div = train_div + int(0.1 * n)
    return train_div, dev_div


def split_of(i, n):
    train_div, dev_div = wang_dividers(n)
    return "train" if i < train_div else ("dev" if i < dev_div else "test")


def read_duplicates(path):
    raw = open(path, "rb").read().decode("utf-8-sig")
    txt = raw.replace("\r\n", "\n").replace("\r", "\n")  # the file is CR-delimited
    rows = [r for r in csv.reader(io.StringIO(txt)) if r]
    header, rows = rows[0], rows[1:]
    return header, rows


def audit_task(key, task_dir, data, get_input_sample, tokenizer):
    subjects = list(data.keys())  # dict order = sorted .mat file order; data.py uses subjects[0] for n
    n = len(data[subjects[0]])
    lens = {s: len(data[s]) for s in subjects}
    n_none = {s: sum(x is None for x in data[s]) for s in subjects}

    # canonical sentence per index: the content shared by all subjects that have the sentence
    canon, disagree, all_none = [], [], []
    for i in range(n):
        contents = [data[s][i]["content"] for s in subjects if i < len(data[s]) and data[s][i] is not None]
        if not contents:
            canon.append(None)
            all_none.append(i)
            continue
        c = collections.Counter(contents)
        canon.append(c.most_common(1)[0][0])
        if len(c) > 1:
            disagree.append({"index": i, "n_variants": len(c)})

    # samples kept by the upstream filter (same loop order as ZuCo_dataset.__init__)
    kept = {sp: [] for sp in SPLITS}
    for sp in SPLITS:
        train_div, dev_div = wang_dividers(n)
        lo, hi = {"train": (0, train_div), "dev": (train_div, dev_div), "test": (dev_div, n)}[sp]
        for s in subjects:
            for i in range(lo, hi):
                if get_input_sample(data[s][i], tokenizer, "GD",
                                    bands=["_t1", "_t2", "_a1", "_a2", "_b1", "_b2", "_g1", "_g2"],
                                    add_CLS_token=False) is not None:
                    kept[sp].append((s, i))

    known = [x for x in canon if x is not None]
    by_norm = collections.defaultdict(list)
    for i, x in enumerate(canon):
        if x is not None:
            by_norm[norm(x)].append(i)
    within_dups = {k: v for k, v in by_norm.items() if len(v) > 1}
    within_cross_split = [v for v in within_dups.values() if len({split_of(i, n) for i in v}) > 1]

    train_div, dev_div = wang_dividers(n)
    res = {
        "task": key, "dir": task_dir, "subjects": subjects, "n_subjects": len(subjects),
        "n_sentence_slots": n, "slots_per_subject": lens, "none_per_subject": n_none,
        "subject_lengths_equal": len(set(lens.values())) == 1,
        "slots_with_disagreeing_content": disagree, "slots_missing_for_all_subjects": all_none,
        "unique_sentences_exact": len(set(known)),
        "unique_sentences_normalised": len(by_norm),
        "within_task_duplicate_groups": len(within_dups),
        "within_task_duplicate_groups_crossing_splits": len(within_cross_split),
        "dividers": {"train_end": train_div, "dev_end": dev_div, "n": n},
        "splits": {},
    }
    lists = {}
    for sp in SPLITS:
        lo, hi = {"train": (0, train_div), "dev": (train_div, dev_div), "test": (dev_div, n)}[sp]
        idx = list(range(lo, hi))
        sents = [canon[i] if canon[i] is not None else "<MISSING>" for i in idx]
        lists[sp] = list(zip(idx, sents))
        kept_lines = [f"{key}\t{s}\t{i}" for s, i in kept[sp]]
        res["splits"][sp] = {
            "index_range": [lo, hi],
            "n_sentence_slots": len(idx),
            "n_unique_sentences_exact": len({canon[i] for i in idx if canon[i] is not None}),
            "n_unique_sentences_normalised": len({norm(canon[i]) for i in idx if canon[i] is not None}),
            "n_samples_kept": len(kept[sp]),
            "n_samples_possible": sum(1 for s in subjects for i in idx if data[s][i] is not None),
            "n_sentences_with_any_kept_sample": len({i for _, i in kept[sp]}),
            "sha256_sentences_in_order": sha(sents),
            "sha256_sentences_sorted_unique_normalised": sha(sorted({norm(x) for x in sents})),
            "sha256_kept_samples": sha(kept_lines),
        }
    return res, canon, lists, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle-root", required=True)
    ap.add_argument("--duplicates", required=True)
    ap.add_argument("--upstream", required=True, help="clone of MikeWangWZHL/EEG-To-Text")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--tasks", default="task1-SR,task2-NR,task3-TSR",
                    help="subset for partial checks; the NR/TSR duplicate analysis needs task2-NR and task3-TSR")
    args = ap.parse_args()
    want = args.tasks.split(",")
    tasks_sel = [(k, d) for k, d in TASKS if d in want]

    sys.path.insert(0, args.upstream)
    from data import ZuCo_dataset, get_input_sample  # upstream code, unmodified
    from transformers import BartTokenizer
    tokenizer = BartTokenizer.from_pretrained("facebook/bart-large")

    os.makedirs(args.out_dir, exist_ok=True)
    datasets, tasks, canons, kept_all = [], {}, {}, {}
    for key, tdir in tasks_sel:
        p = os.path.join(args.pickle_root, tdir, "pickle", f"{tdir}-dataset.pickle")
        with open(p, "rb") as f:
            data = pickle.load(f)
        datasets.append(data)
        res, canon, lists, kept = audit_task(key, tdir, data, get_input_sample, tokenizer)
        res["pickle"] = p
        tasks[key], canons[key], kept_all[key] = res, canon, kept
        for sp, rows in lists.items():
            with open(os.path.join(args.out_dir, f"{tdir}.{sp}.sentences.tsv"), "w") as f:
                f.write("index\tsentence\n")
                for i, s in rows:
                    f.write(f"{i}\t{s}\n")
        print(f"{tdir}: slots={res['n_sentence_slots']} unique={res['unique_sentences_exact']} "
              + " ".join(f"{sp}={res['splits'][sp]['n_sentence_slots']}/{res['splits'][sp]['n_samples_kept']}"
                         for sp in SPLITS), flush=True)

    # cross-check our per-split sample counts against upstream ZuCo_dataset on the pooled task list
    pooled = {}
    for sp in SPLITS:
        ds = ZuCo_dataset(datasets, sp, tokenizer, subject="ALL", eeg_type="GD", setting="unique_sent")
        ours = sum(len(kept_all[k][sp]) for k, _ in tasks_sel)
        pooled[sp] = {"n_samples_upstream_ZuCo_dataset": len(ds), "n_samples_ours": ours,
                      "match": len(ds) == ours}
        del ds

    # pooled task1_task2_task3: which split each normalised sentence lands in, per task
    where = collections.defaultdict(set)
    for key, _ in tasks_sel:
        n = tasks[key]["n_sentence_slots"]
        for i, x in enumerate(canons[key]):
            if x is not None:
                where[norm(x)].add((key, split_of(i, n)))
    multi_split = {s: v for s, v in where.items() if len({sp for _, sp in v}) > 1}
    cross_task = {s: v for s, v in where.items() if len({t for t, _ in v}) > 1}
    where_loose = collections.defaultdict(set)
    for key, _ in tasks_sel:
        n = tasks[key]["n_sentence_slots"]
        for i, x in enumerate(canons[key]):
            if x is not None:
                where_loose[loose(x)].add((key, split_of(i, n)))
    multi_split_loose = {s: v for s, v in where_loose.items() if len({sp for _, sp in v}) > 1}
    cross_task_loose = {s: v for s, v in where_loose.items() if len({t for t, _ in v}) > 1}
    # near-duplicates between NR and TSR that even the loose key misses (typos such as Maria/Marić)
    fuzzy_pairs = []
    if "task2" in canons and "task3" in canons:
        k2 = {loose(x): i for i, x in enumerate(canons["task2"]) if x is not None}
        k3 = {loose(x): [i] for i, x in enumerate(canons["task3"]) if x is not None}
        for k, i in k2.items():
            if k in k3:
                continue
            idx, r = best_fuzzy(k, k3)
            if idx:
                fuzzy_pairs.append({"nr": [i, split_of(i, tasks["task2"]["n_sentence_slots"])],
                                    "tsr": [idx[0], split_of(idx[0], tasks["task3"]["n_sentence_slots"])],
                                    "ratio": round(r, 3)})
    for sp in SPLITS:
        lines = []
        for key, _ in tasks_sel:
            n = tasks[key]["n_sentence_slots"]
            lines += [canons[key][i] or "<MISSING>" for i in range(n) if split_of(i, n) == sp]
        pooled[sp]["n_sentence_slots"] = len(lines)
        pooled[sp]["n_unique_sentences_normalised"] = len({norm(x) for x in lines})
        pooled[sp]["sha256_sentences_in_order"] = sha(lines)
        pooled[sp]["sha256_kept_samples"] = sha([f"{k}\t{s}\t{i}" for k, _ in tasks_sel for s, i in kept_all[k][sp]])
    pairs = collections.Counter()
    for s, v in multi_split.items():
        sps = sorted({sp for _, sp in v})
        pairs["+".join(sps)] += 1

    # the 48 NR/TSR duplicates from task_materials/duplicate_sentences.csv
    header, rows = read_duplicates(args.duplicates)
    if not ("task2" in canons and "task3" in canons):
        rows = []
    nr_idx = collections.defaultdict(list)
    tsr_idx = collections.defaultdict(list)
    for i, x in enumerate(canons.get("task2", [])):
        if x is not None:
            nr_idx[loose(x)].append(i)
    for i, x in enumerate(canons.get("task3", [])):
        if x is not None:
            tsr_idx[loose(x)].append(i)
    n2 = tasks.get("task2", {}).get("n_sentence_slots", 0)
    n3 = tasks.get("task3", {}).get("n_sentence_slots", 0)

    def locate(key, pool):
        if key in pool:
            return pool[key], "loose-exact", 1.0
        idx, r = best_fuzzy(key, pool)
        return idx, ("fuzzy" if idx else "none"), round(r, 3)

    dup_rows, dup_counter = [], collections.Counter()
    for r in rows:
        key = loose(r[0])
        ia, ma, ra = locate(key, nr_idx)
        ib, mb, rb = locate(key, tsr_idx)
        a = [(i, split_of(i, n2)) for i in ia]
        b = [(i, split_of(i, n3)) for i in ib]
        found = bool(a) and bool(b)
        sa, sb = sorted({x for _, x in a}), sorted({x for _, x in b})
        diff = found and (sa != sb)
        rec = {"csv_ids": [r[1].strip(), r[2].strip()], "nr": a, "tsr": b, "nr_match": [ma, ra],
               "tsr_match": [mb, rb], "found_in_both": found, "different_split": diff}
        dup_rows.append(rec)
        if found:
            dup_counter[f"NR:{'/'.join(sa)}|TSR:{'/'.join(sb)}"] += 1
    n_found = sum(r["found_in_both"] for r in dup_rows)
    n_diff = sum(r["different_split"] for r in dup_rows)
    test_leak = sum(1 for r in dup_rows if r["found_in_both"] and
                    ((any(sp == "test" for _, sp in r["nr"]) and any(sp != "test" for _, sp in r["tsr"])) or
                     (any(sp == "test" for _, sp in r["tsr"]) and any(sp != "test" for _, sp in r["nr"]))))

    summary = {
        "what": "Wang/NeuSpeech unique_sent 80/10/10 file-order split on ZuCo 1.0 v1 pickles",
        "split_rule": "per task: train=[0,int(0.8n)), dev=[int(0.8n), int(0.8n)+int(0.1n)), test=rest; "
                      "all subjects in every split; n=len(pickle[first subject])",
        "hash_definition": {
            "sha256_sentences_in_order": "sha256 of '\\n'.join(canonical sentence per index slot, index order); "
                                         "pooled = tasks in order task1, task2, task3",
            "sha256_sentences_sorted_unique_normalised": "sha256 of '\\n'.join(sorted set of NFKC+whitespace+casefold strings)",
            "matching": "norm = NFKC + collapsed whitespace + casefold; loose = accents stripped, only [a-z0-9] kept; "
                        "fuzzy = difflib ratio >= 0.9 on loose keys, without autojunk, the larger of the two orders",
            "sha256_kept_samples": "sha256 of '\\n'.join('<task>\\t<subject>\\t<index>') for samples kept by "
                                   "upstream get_input_sample, in ZuCo_dataset loop order",
        },
        "tasks_included": [d for _, d in tasks_sel],
        "tasks": tasks,
        "pooled_task1_task2_task3": {
            "splits": pooled,
            "normalised_sentences_total": len(where),
            "sentences_in_more_than_one_split": len(multi_split),
            "split_combinations": dict(pairs),
            "sentences_in_more_than_one_task": len(cross_task),
            "loose_key": {
                "sentences_in_more_than_one_split": len(multi_split_loose),
                "split_combinations": dict(collections.Counter(
                    "+".join(sorted({sp for _, sp in v})) for v in multi_split_loose.values())),
                "sentences_in_more_than_one_task": len(cross_task_loose),
                "task_combinations": dict(collections.Counter(
                    "+".join(sorted({t for t, _ in v})) for v in cross_task_loose.values())),
            },
            "nr_tsr_fuzzy_near_duplicates_beyond_loose_key": fuzzy_pairs,
        },
        "nr_tsr_duplicates": {
            "file": args.duplicates, "header": header, "n_rows": len(rows),
            "n_found_in_both_pickles": n_found,
            "n_landing_in_different_splits": n_diff,
            "n_with_a_test_copy_whose_twin_is_not_test": test_leak,
            "split_patterns": dict(dup_counter),
            "rows": dup_rows,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    with open(args.summary, "w") as f:
        json.dump(summary, f, indent=1, sort_keys=False)
    with open(os.path.join(args.out_dir, "split_audit.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary["pooled_task1_task2_task3"][k] for k in
                      ("sentences_in_more_than_one_split", "split_combinations", "sentences_in_more_than_one_task",
                       "loose_key")}))
    print("NR/TSR fuzzy near-duplicates beyond the loose key:", len(fuzzy_pairs))
    print(json.dumps({k: v for k, v in summary["nr_tsr_duplicates"].items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
