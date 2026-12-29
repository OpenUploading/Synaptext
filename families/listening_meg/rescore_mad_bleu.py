"""Scores the saved test texts of an E4.14 run (MAD) again, with BLEU-1 as upstream's notebook computes it. No model
runs and nothing is trained (families/listening_meg/SPEC.md, open-vocabulary part, the notes of 2026-12-28).

The MAD README gives upstream's repeat_result.ipynb as the source of its torchmetrics result, which is the value in
Table 2 of the paper's v2; we take that value to be a corpus BLEU-1. The first two E4.14 records compared it with the
`bleu-1` of upstream's evaluation.py, a mean of per-window scores (mad_bleu.py). This step reads one of those records,
finds each seed's real-input and noise-input texts in the job state the run left, and scores them with both
aggregations and both text preparations of mad_bleu.py. It scores upstream's own final_result.jsonl, the file the
notebook reads, the same way. The record it read is left as it is.

It prints scores and counts only, never a text, and it stops before it writes a record when a file does not hold the
record's number of pairs, when the bench's corpus BLEU-1 of the texts is not the record's, when the evaluation
preparation with the sentence mean is not the `bleu-1` the run saved, or when final_result.jsonl does not score what the
notebook's own saved output says (NOTEBOOK_SAVED).

It writes results/listening_meg/mad_megmasc_story/<UTC>-mad-bleu-rescore.json: `rescored_from` (the run id),
`rescored_record` (that record's path, sha256 and bench commit), each seed's values, the seed mean and SD, and the
comparison row for the target.
azure_mad_bleu_rescore.sh runs it on a node:

    python -m families.listening_meg.rescore_mad_bleu --state <mounted job state> --python <env with torchmetrics> \\
        --final-result <MAD-MEG2text at the pinned commit>/final_result.jsonl
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from families.listening_meg import mad_bleu as mb
from families.listening_meg import openvocab_scores as sc
from families.listening_meg import run_megmasc_openvocab as rm
from families.listening_meg.megmasc_story_split import tokens
from synaptext.records import new_run_id, write_record

M = rm.METHODS["mad"]
SOURCE = rm.REPO / "results" / rm.FAMILY / M["method"] / "20261218T124207Z-mad.json"
FINAL_RESULT_BLOB = "5bdb7337086746f630f10a274fee351f0c96ec3a"   # git blob id of final_result.jsonl at M["upstream"]
NOTEBOOK_SAVED = 0.0694   # what repeat_result.ipynb shows for final_result.jsonl: its saved output, `tensor(0.0694)`
NOTEBOOK_TOL = 5.1e-5      # that output has four decimals
TOL = 1e-6   # torchmetrics computes in 32-bit floats
CONDITIONS = ("real", "noise")
COPIED = ("upstream", "patches", "dataset", "split", "split_units", "test_time_information", "seeds", "n_seeds",
          "n_test_units", "n_participants", "subjects", "device", "gpu", "upstream_env")   # the run's, not this step's


def in_state(path: str, state: Path) -> Path:
    """Where a file the record names by its path on the run's node lies in the job state: the state keeps
    $SYNAPTEXT_RUNS as <state>/runs (scripts/azure/entry.sh)."""
    _, runs, rest = str(path).partition("/runs/")
    if not runs or ".." in Path(rest).parts:
        raise SystemExit(f"{path}: not a path under a runs folder")
    return Path(state) / "runs" / rest


def git_blob_id(path: Path) -> str:
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def pure_python(path: Path) -> dict:
    """The two notebook-prepared aggregations without torchmetrics (openvocab_scores on white-space tokens)."""
    preds, labels = mb.read_texts(path)
    p, x = ([mb.notebook_text(t).split() for t in side] for side in (preds, labels))
    return {"corpus": sc.bleu1(x, p), "sentence_mean": sum(sc.bleu1_sentence(r, h) for r, h in zip(x, p)) / len(p)}


def bench_corpus(path: Path) -> float:
    """The bench's own corpus BLEU-1, as the run's aggregate stage computed it from this file."""
    preds, labels = mb.read_texts(path)
    return sc.bleu1([tokens(t) for t in labels], [tokens(t) for t in preds])


def rescore(source: dict, state: Path, python: Path, final_result: Path) -> dict:
    """The new record's fields from the texts the source record names. Stops when the texts are not that run's."""
    if source.get("experiment") != M["experiment"] or sorted(source.get("seeds", [])) != sorted(rm.SEEDS):
        raise SystemExit(f"{source.get('run_id')}: not a full {M['experiment']} run (seeds {source.get('seeds')})")
    if git_blob_id(final_result) != FINAL_RESULT_BLOB:
        raise SystemExit(f"{final_result}: not the file of {M['upstream']} (git blob {FINAL_RESULT_BLOB})")
    seeds = source["seeds"]
    cells = [(s, c) for s in seeds for c in CONDITIONS]
    files = {(s, c): in_state(source["per_seed"][str(s)]["files"][c], state) for s, c in cells}
    rm.need(list(files.values()), "mount the job state of the run")
    got = mb.score_files(python, [*files.values(), final_result])
    scores = dict(zip([*cells, "final_result"], got["scores"]))
    for k, v in scores.items():
        print(json.dumps({"file": k if isinstance(k, str) else f"seed {k[0]} {k[1]}", **v}), flush=True)

    diffs = {"bench_corpus_bleu1": [], "upstream_bleu-1": [], "pure_python_notebook": []}
    for (s, c), path in files.items():
        was, now = source["per_seed"][str(s)][c], scores[s, c]
        if now["n_pairs"] != was["n_pairs"]:
            raise SystemExit(f"seed {s} {c}: {now['n_pairs']} pairs in {path}, {was['n_pairs']} in the record")
        diffs["bench_corpus_bleu1"].append(abs(bench_corpus(path) - was["bleu1"]))
        diffs["upstream_bleu-1"].append(abs(now["evaluation"]["sentence_mean"] - was["upstream_own_metrics"]["bleu-1"]))
    for k, path in [*files.items(), ("final_result", final_result)]:
        pure = pure_python(path)
        diffs["pure_python_notebook"] += [abs(pure[a] - scores[k]["notebook"][a]) for a in pure]
    largest = {k: max(v) for k, v in diffs.items()}
    print(json.dumps({"largest_differences": largest}), flush=True)
    bad = [k for k, v in diffs.items() if not all(x <= TOL for x in v)]
    if bad:
        raise SystemExit(f"the texts do not give the values they should ({', '.join(bad)}: more than {TOL} off); "
                         "no record written")

    saved = abs(scores["final_result"]["notebook"]["corpus"] - NOTEBOOK_SAVED)
    if not saved <= NOTEBOOK_TOL:
        raise SystemExit(f"final_result.jsonl scores {scores['final_result']['notebook']['corpus']:.6f} as the notebook "
                         f"computes it, and the notebook's saved output is {NOTEBOOK_SAVED}; no record written")

    per_seed = {str(s): {
        "files": {c: {"path": str(files[s, c].relative_to(state)), "sha256": rm.sha256_file(files[s, c])}
                  for c in CONDITIONS},
        **{c: {"n_pairs": scores[s, c]["n_pairs"], **mb.fields(scores[s, c])} for c in CONDITIONS}} for s in seeds}
    summary = mb.summary(per_seed, [str(s) for s in seeds])
    return {
        "experiment": M["experiment"],
        "what": f"the saved test texts of run {source['run_id']} scored again with torchmetrics; no model was run",
        **{k: source[k] for k in COPIED if k in source},
        "metric": mb.WHAT[mb.CORPUS], "metrics": mb.WHAT, "summary": summary, "per_seed": per_seed,
        "upstream_final_result": {
            "file": f"final_result.jsonl of {M['upstream']}, the texts repeat_result.ipynb scores",
            "git_blob": FINAL_RESULT_BLOB, "n_pairs": scores["final_result"]["n_pairs"],
            **mb.fields(scores["final_result"])},
        "checks": {"what": "largest absolute differences over the files, each at most the tolerance: the bench's "
                           "corpus BLEU-1 against the source record, the evaluation preparation's sentence mean "
                           "against the 'bleu-1' the run saved, and torchmetrics against openvocab_scores on the "
                           "notebook's preparation", "tolerance": TOL, **largest,
                   "final_result_notebook": {"what": "upstream's file scored as the notebook scores it, against the "
                                                     "notebook's saved output", "expected": NOTEBOOK_SAVED,
                                             "difference": saved, "tolerance": NOTEBOOK_TOL}},
        "criterion": f"abs_gap, {rm.TOL_POINTS} BLEU-1 points",
        "comparison": rm.comparison_rows("mad", [per_seed[str(s)]["real"][mb.CORPUS] for s in seeds]),
        "aggregate": {"device": "cpu", "what": "read the run's saved test texts and scored them again with "
                                               "torchmetrics; no model was run"},
        "scorer_env": got["env"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--state", type=Path, required=True, help="the run's job state: the folder that holds runs/")
    ap.add_argument("--python", type=Path, required=True, help="a Python with torchmetrics")
    ap.add_argument("--final-result", type=Path, required=True, help="upstream's final_result.jsonl")
    ap.add_argument("--source", type=Path, default=SOURCE, help="the run's committed record")
    a = ap.parse_args(argv)
    source = json.loads(a.source.read_text())
    payload = {"rescored_from": source["run_id"],
               "rescored_record": {"path": f"results/{rm.FAMILY}/{M['method']}/{a.source.name}",
                                   "sha256": rm.sha256_file(a.source), "bench_commit": source["bench_commit"]},
               **rescore(source, a.state, a.python, a.final_result)}
    path = write_record(rm.FAMILY, M["method"], new_run_id("mad-bleu-rescore"), payload)
    for r in payload["comparison"]:
        print(json.dumps({k: r[k] for k in r if k != "source"}), flush=True)
    print(f"[rescore] wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
