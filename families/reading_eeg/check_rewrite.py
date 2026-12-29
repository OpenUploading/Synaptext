"""Check what a CPU stage computed again from a run's saved outputs against the run's record, and file it as a new record.

azure_glim_rescore.sh (E2.1, E2.6) and azure_e25_reaggregate.sh (E2.5) run this as their last step. The CPU stage of
run_e21.py, run_e25.py and run_e26.py (--resume) writes over the run's record in the job's checkout. This prints every
value that differs and exits 1 when one differs that the rewrite may not change. With --new-record it then puts the run's
record back as it was and writes the new content beside it as a record of its own, under a new run id, with
`rescored_from`, the run's id. A record is never edited (docs/extending.md).

  glim    The eight retrieval rows of Table 1 (four per record) move from the mean over subject-level groups
          (retrieval_acc1, retrieval_acc5) to test_step's per-batch value (*_batch), which the record's summary already
          holds; published value, tolerance and state stay. On records that hold the change already, no row moves. A
          p-value, a null or a count of p-values may change (they are printed); no other score may.
  e25     Each Wang drop gains bleu1_nltk_bpe with its two terms, computed here from the E2.2 record and the E2.5 cells;
          the row compared with Yin et al. moves to it, and the reference says which scorer that is. Every other value
          stays, apart from when, where and by which commit the record was written.
  counts  From saved GLIM samples.json files: how many test pairs carry a sentiment or a relation label, from how many
          participants, datasets and tasks, and the batch sizes. Counts and dataset and task names only, no text.

Usage (core env, from the repository root):
  python -m families.reading_eeg.check_rewrite glim --before <dir of the old records> [--new-record] <new record>...
  python -m families.reading_eeg.check_rewrite e25 --before <dir of the old record> [--new-record] <new record>
  python -m families.reading_eeg.check_rewrite counts <samples.json>...
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ABSENT = "(absent)"
RETRIEVAL = re.compile(r"glim-e2[16]-(noise-)?ret-acc[15]")
BATCH_KEYS = ("retrieval_acc1_batch", "retrieval_acc5_batch")
GLIM_PARTS = ("summary", "per_participant", "paired", "leak")
E25_WRITTEN = ("bench_commit", "written_utc", "environment", "wall_secs", "host")  # when, where, by which commit
HEADER = ("family", "method", "run_id", "bench_commit", "written_utc", "environment")  # write_record's own fields
WHAT = {
    "glim": "Scored again from the run's saved test outputs. The four retrieval rows of `comparison` name test_step's "
            "per-batch value (retrieval_acc1_batch, retrieval_acc5_batch), which the run's record holds in `summary`; "
            "the run's record compares the mean over subject-level groups. No model was run.",
    "e25": "Aggregated again from the run's saved outputs. Each Wang drop has bleu1_nltk_bpe, and the row compared with "
           "Yin et al. uses it; the run's record uses torchmetrics word BLEU-1. No model was run.",
}


def leaves(x, path=()):
    if isinstance(x, dict) and x:
        for k, v in x.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(x, list) and x:
        for i, v in enumerate(x):
            yield from leaves(v, path + (str(i),))
    else:
        yield path, x


def number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def changes(old, new, tol: float) -> list:
    """(path, old value, new value) of every leaf that differs: numbers by more than tol, anything else at all."""
    a, b = dict(leaves(old)), dict(leaves(new))
    out = []
    for k in sorted(set(a) | set(b)):
        u, v = a.get(k, ABSENT), b.get(k, ABSENT)
        if not (abs(u - v) <= tol if number(u) and number(v) else type(u) is type(v) and u == v):
            out.append((k, u, v))
    return out


def of_a_test(k: str) -> bool:
    """A p-value, a null or a count of p-values: what a change of the tests may move."""
    return (k.startswith(("perm_", "within_task_", "n_participants_p05")) or k.endswith("_p")
            or k in ("p_eeg_greater", "n_sentences"))


def per_batch_row(row: dict, summary: dict) -> dict:
    """A comparison row on retrieval_acc1 or retrieval_acc5, moved to the per-batch value of the same summary."""
    key = row["metric"] + "_batch"
    m = summary[row["condition"]][key]
    return {**row, "metric": key, "measured": round(m, 4), "gap_points": round(100 * (m - row["published"]), 2)}


def check_glim(old: dict, new: dict, e21: dict | None = None) -> tuple[list, list, int]:
    """(lines to print, failures, rows moved) for one of the two GLIM records. e21: E2.1's new record, whose summary
    E2.6 copies."""
    lines, bad, moved = [], [], 0
    for part in GLIM_PARTS:
        for k, u, v in changes(old.get(part), new.get(part), 1e-6):
            line = f"{part}/{'/'.join(k)} {u} -> {v}"
            (lines if k and of_a_test(k[-1]) else bad).append(line)
    for k, u, v in changes(old.get("released_checkpoint_e21"), new.get("released_checkpoint_e21"), 1e-6):
        line = f"released_checkpoint_e21/{'/'.join(k)} {u} -> {v}"
        added = len(k) == 2 and k[1] in BATCH_KEYS and u == ABSENT and e21 is not None \
            and v == e21["summary"][k[0]][k[1]]
        (lines if added else bad).append(line)
    a, b = ({r["target_id"]: r for r in rec["comparison"]} for rec in (old, new))
    retrieval = [t for t in a if RETRIEVAL.fullmatch(t)]
    if len(retrieval) != 4:
        bad.append(f"comparison: {len(retrieval)} retrieval rows in the old record, not 4")
    for t in sorted(set(a) | set(b)):
        if t not in a or t not in b:
            bad.append(f"comparison/{t}: only in the {'new' if t in b else 'old'} record")
            continue
        want = a[t]
        if t in retrieval and not want["metric"].endswith("_batch"):
            want = per_batch_row(want, new["summary"])
            moved += 1
            lines.append(f"comparison/{t} {a[t]['metric']} {a[t]['measured']} (gap {a[t]['gap_points']}) -> "
                         f"{want['metric']} {want['measured']} (gap {want['gap_points']})")
        for k, u, v in changes(want, b[t], 1e-6):
            (lines if k == ("source",) else bad).append(f"comparison/{t}/{'/'.join(k)}: expected {u}, got {v}")
    for k, u, v in changes(old["criteria"], new["criteria"], 0):
        lines.append(f"criteria/{'/'.join(k)} {u} -> {v}")
    return lines, bad, moved


def today_e25() -> dict:
    """What a record of E2.5 takes from the checkout and not from the run: the metric text, the implementation notes and
    the `source` of each target, which a comparison row copies."""
    from families.reading_eeg import eeg2text, run_e25
    from synaptext.targets import TARGETS
    with open(TARGETS, encoding="utf-8", newline="") as f:
        sources = {t["target_id"]: t["source"] for t in csv.DictReader(f)}
    return {"metric": run_e25.METRIC, "deviations": [eeg2text.GRAD_CKPT_NOTE], "sources": sources}


def expected_e25(old: dict, new: dict, e22: dict, today: dict) -> dict:
    """The old E2.5 record with the changes the rewrite makes. today: today_e25()."""
    want = copy.deepcopy(old)
    for mode in ("ar", "tf"):
        a, b = e22["summary"][f"{mode}_eeg"]["bleu1_nltk_bpe"], old["summary"][f"wang_eeg_{mode}"]["bleu1_nltk_bpe"]
        want["summary"][f"wang_drop_{mode}"].update(
            bleu1_nltk_bpe=a - b, original_split_nltk_bpe=a, new_split_nltk_bpe=b)
        want["criteria"][f"wang_{mode}_drop_points_nltk_bpe"] = round(100 * (a - b), 2)
    drop = want["summary"]["wang_drop_tf"]["bleu1_nltk_bpe"]
    (row,) = want["comparison"]
    row.update(metric="bleu1_nltk_bpe", measured=round(drop, 4), gap_points=round(100 * (drop - row["published"]), 2),
               source=today["sources"][row["target_id"]])
    yin = want["reference"]["yin_eeg2text_bleu1"]
    want["criteria"]["wang_tf_drop_same_sign_and_at_least_half_of_yin"] = drop >= yin["drop"] / 2
    scorer = new["reference"]["yin_eeg2text_bleu1"].get("scorer")
    yin["scorer"] = scorer if isinstance(scorer, str) and "bleu1_nltk_bpe" in scorer else "a text naming bleu1_nltk_bpe"
    want["metric"] = today["metric"]
    want["implementation_deviations"] = today["deviations"]
    want["invocations"] = old["invocations"] + new["invocations"][-1:]
    return want


def check_e25(old: dict, new: dict, e22: dict, today: dict) -> tuple[list, list]:
    """(lines to print, failures)."""
    def strip(rec):
        return {k: v for k, v in rec.items() if k not in E25_WRITTEN}
    want = expected_e25(old, new, e22, today)
    lines = [f"{'/'.join(k)} {u} -> {v}" for k, u, v in changes(strip(old), strip(want), 0)]
    bad = [f"{'/'.join(k)}: expected {u}, got {v}" for k, u, v in changes(strip(want), strip(new), 1e-12)]
    if new["invocations"][-1].get("device") != "cpu":
        bad.append("invocations: the last entry is not a CPU stage")
    return lines, bad


def as_new_record(what: str, before: Path, rewritten: Path) -> Path:
    """Put the run's record back byte for byte and write the rewritten content as a new record of the same method."""
    from synaptext.records import new_run_id, write_record
    old, new = read(before), read(rewritten)
    if old.get("rescored_from"):
        raise SystemExit(f"{before.name} is itself a re-score of {old['rescored_from']}; score the run's own record")
    rewritten.write_bytes(before.read_bytes())
    tag = old["experiment"].lower().replace(".", "") + "-rescored"
    return write_record(old["family"], old["method"], new_run_id(tag), {
        "rescored_from": old["run_id"], "run_bench_commit": old["bench_commit"], "rescore": WHAT[what],
        **{k: v for k, v in new.items() if k not in HEADER}}, root=rewritten.parents[2])


def label_counts(rows: list) -> dict:
    """Counts over the test pairs of one samples.json (glim_shim.py), no text."""
    out = {"test_pairs": len(rows), "participants": len({r["Subject"] for r in rows})}
    for name in ("Sentiment", "Relation"):
        have = [r for r in rows if r[f"{name} label"] != "nan"]
        out[f"{name.lower()}_labelled"] = {
            "pairs": len(have), "participants": len({r["Subject"] for r in have}),
            "pairs_by_dataset_and_task": dict(sorted(Counter(f"{r['Dataset']}/{r['Raw Task Key']}" for r in have).items()))}
    size, texts = Counter(r["batch"] for r in rows), {}
    for r in rows:
        texts.setdefault(r["batch"], set()).add(r["text_uid"])
    out["batches"] = len(size)
    out["batches_by_size"] = {str(n): c for n, c in sorted(Counter(size.values()).items())}
    out["batches_by_distinct_texts"] = {str(n): c for n, c in sorted(Counter(map(len, texts.values())).items())}
    return out


def read(p) -> dict | list:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["glim", "e25", "counts"])
    ap.add_argument("--before", type=Path, help="directory with the old records, under the same file names")
    ap.add_argument("--new-record", action="store_true", help="after a passed check: restore the old records and file "
                                                              "the new content under new run ids")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    if a.what == "counts":
        for f in a.files:
            print(f"[counts] {'/'.join(Path(f).parts[-3:-1])} {json.dumps(label_counts(read(f)))}")
        return 0
    failed, moved, e21 = 0, 0, None
    for f in a.files:
        old, new = read(a.before / Path(f).name), read(f)
        if a.what == "glim":
            e21 = new if new["experiment"] == "E2.1" else e21
            lines, bad, n = check_glim(old, new, e21)
            moved += n
        else:
            from synaptext.paths import REPO
            name = Path(old["reference"]["original_split_records"]["wang"]).name
            e22 = read(REPO / "results" / "reading_eeg" / "eeg_to_text_wang_e22" / name)
            lines, bad = check_e25(old, new, e22, today_e25())
        for x in lines:
            print("CHANGED", new["experiment"], x)
        for x in bad:
            print("NOT ALLOWED", new["experiment"], x)
        failed += len(bad)
    if a.what == "glim":
        print(f"comparison rows moved to the per-batch value: {moved}")
        if moved not in (0, 8):
            print("NOT ALLOWED: neither all eight rows moved nor none")
            failed += 1
    if a.new_record and not failed:
        for f in a.files:
            made = as_new_record(a.what, a.before / Path(f).name, Path(f).resolve())
            print(f"new record {made.name}, from {Path(f).name}")
    print(f"check_rewrite {a.what}: " + (f"{failed} change(s) not allowed" if failed else "ok"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
