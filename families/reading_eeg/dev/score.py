#!/usr/bin/env python
"""Score one seed of a dev run: per-unit sufficient statistics for every cell, against the label store (docs/design/dev-layer.md
3.8 "Metrics", 3.11). Dev layer M1a.

A separate process in the reading_eeg_wang env (torchmetrics 1.2.1 and the BART tokenizer are there). It reads the
predictions the dev runtime wrote (unit id and the prediction string the authors' eval scored), takes every target
from the label store by unit id, and never imports the run's source tree: its sys.path is this directory and the
repository's `synaptext` package (unit_stats only).

Metrics (the protocol's versioned names; synaptext/unit_stats.py holds the aggregations):
  bleu1.torchmetrics_word@1    corpus_bleu, order 1, on whitespace words (torchmetrics BLEUScore, as Wang's eval)
  bleu4.torchmetrics_word@1    corpus_bleu, order 4, the same tokens
  wer.jiwer@1                  ratio [word edit distance, reference words] (torchmetrics WordErrorRate, jiwer)
  rouge1_f.rouge@1             mean of torchmetrics.functional.text.rouge.rouge_score(prediction, label,
                               rouge_keys="rouge1")["rouge1_fmeasure"] per unit (Wang's metrics.py, per pair)
  bleu1.nltk_corpus_subword@1  corpus_bleu, order 1, on BART subword tokens: tokenizer.tokenize() of the prediction
                               and of the whole label (facebook/bart-large). NLTK corpus_bleu with weights (1,) on
                               these tokens gives the same value: clipped unigram precision times the same brevity
                               penalty. The E2.x records' bleu1_nltk_bpe cells take the target from the loader's
                               56-token ids instead, so long sentences differ.
Every row is checked with unit_stats.check_unit before anything is written; a (cell) whose WER denominators sum to 0
is refused. A failure writes nothing (the run fails; no invalid record is ever written).

  python families/reading_eeg/dev/score.py --job job.json
job.json: {"labels": <store dir>, "seed": 312, "role": "val"|"test", "metrics": [...],
           "cells": {"ar_eeg": <predictions.jsonl>, ...}, "out": <units.jsonl>}
Writes <out> (one JSON row per unit and cell) and prints {"scorers": {...}, "n_rows", "values": {cell: {metric: v}}}.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from synaptext import unit_stats as U  # noqa: E402

if __package__:  # imported as families.reading_eeg.dev.score (the core env's tests)
    from . import labels as L
else:  # run as a script in the Wang env: this directory is sys.path[0]
    import labels as L  # noqa: E402

TOKENIZER = "facebook/bart-large"
DECLS = {
    "bleu1.torchmetrics_word@1": {"agg": "corpus_bleu", "order": 1, "higher_is_better": True},
    "bleu4.torchmetrics_word@1": {"agg": "corpus_bleu", "order": 4, "higher_is_better": True},
    "wer.jiwer@1": {"agg": "ratio", "higher_is_better": False},
    "rouge1_f.rouge@1": {"agg": "mean", "higher_is_better": True},
    "bleu1.nltk_corpus_subword@1": {"agg": "corpus_bleu", "order": 1, "higher_is_better": True},
}
IMPL = {
    "bleu1.torchmetrics_word@1": "synaptext/unit_stats.py bleu_unit order 1 (torchmetrics BLEUScore words)",
    "bleu4.torchmetrics_word@1": "synaptext/unit_stats.py bleu_unit order 4 (torchmetrics BLEUScore words)",
    "wer.jiwer@1": "synaptext/unit_stats.py wer_unit (torchmetrics WordErrorRate, jiwer)",
    "rouge1_f.rouge@1": "torchmetrics rouge_score rouge1_fmeasure per unit",
    "bleu1.nltk_corpus_subword@1": "synaptext/unit_stats.py bleu_unit order 1 on facebook/bart-large tokenize()",
}


class Scorers:
    """The per-unit statistics functions, with their heavy imports made only when a metric needs them."""

    def __init__(self, metrics, rouge=None, tokenize=None):
        unknown = [m for m in metrics if m not in DECLS]
        if unknown:
            raise SystemExit("score.py: unknown metrics {} (known: {})".format(unknown, sorted(DECLS)))
        self.metrics = list(metrics)
        self._rouge, self._tokenize = rouge, tokenize
        self.versions = {}

    def rouge(self, hyp, ref):
        if self._rouge is None:
            import torchmetrics
            from torchmetrics.functional.text.rouge import rouge_score
            self.versions["torchmetrics"] = torchmetrics.__version__
            self._rouge = lambda h, r: float(rouge_score(h, r, rouge_keys="rouge1")["rouge1_fmeasure"])
        return self._rouge(hyp, ref)

    def tokenize(self, text):
        if self._tokenize is None:
            import transformers
            from transformers import BartTokenizer
            self.versions["transformers"] = transformers.__version__
            self._tokenize = BartTokenizer.from_pretrained(TOKENIZER).tokenize
        return self._tokenize(text)

    def unit(self, hyp, ref):
        out = {}
        for m in self.metrics:
            if m == "bleu1.torchmetrics_word@1":
                s = U.bleu_unit(hyp, ref, 1)
            elif m == "bleu4.torchmetrics_word@1":
                s = U.bleu_unit(hyp, ref, 4)
            elif m == "wer.jiwer@1":
                s = U.wer_unit(hyp, ref)
            elif m == "rouge1_f.rouge@1":
                s = [self.rouge(hyp, ref)]
            else:
                s = U.bleu_unit(" ".join(self.tokenize(hyp)), " ".join(self.tokenize(ref)), 1)
            U.check_unit(DECLS[m], s)
            out[m] = s
        return out

    def described(self):
        return {m: IMPL[m] + "".join("; {} {}".format(k, v) for k, v in sorted(self.versions.items())
                                     if (k == "torchmetrics" and m.startswith("rouge"))
                                     or (k == "transformers" and "subword" in m))
                for m in self.metrics}


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if [r["i"] for r in rows] != list(range(len(rows))):
        raise SystemExit("{}: rows are not numbered 0..{}".format(path, len(rows) - 1))
    return rows


def score(job, scorers=None):
    meta, store = L.read_store(job["labels"])
    sc = scorers or Scorers(job["metrics"])
    seed, role = int(job["seed"]), job["role"]
    out_rows, values = [], {}
    for cell in sorted(job["cells"]):
        preds = read_predictions(job["cells"][cell])
        seen = set()
        rows = []
        for p in preds:
            lab = store.get(p["id"])
            if lab is None:
                raise SystemExit("{}: unit {} has no label in the store".format(cell, p["id"]))
            if lab["role"] != role:
                raise SystemExit("{}: unit {} is a {} unit, not {}".format(cell, p["id"], lab["role"], role))
            if p["id"] in seen:
                raise SystemExit("{}: unit {} was predicted twice".format(cell, p["id"]))
            seen.add(p["id"])
            rows.append({"id": p["id"], "participant": lab["participant"], "seed": seed, "cell": cell,
                         "scores": sc.unit(p["prediction"], lab["text"])})
        values[cell] = {}
        for m in sc.metrics:
            try:
                values[cell][m] = U.value(DECLS[m], [r["scores"][m] for r in rows])
            except U.StatsError as e:
                raise SystemExit("{} / {} / seed {}: {}".format(cell, m, seed, e))
        out_rows.extend(rows)
    tmp = job["out"] + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    os.replace(tmp, job["out"])
    return {"scorers": sc.described(), "decls": {m: DECLS[m] for m in sc.metrics}, "n_rows": len(out_rows),
            "labels_sha256": meta["sha256"], "labels_manifest_sha256": meta["manifest_sha256"], "values": values}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job", required=True)
    a = ap.parse_args(argv)
    with open(a.job, encoding="utf-8") as f:
        job = json.load(f)
    res = score(job)
    meta_out = job["out"] + ".meta.json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print(json.dumps({k: res[k] for k in ("n_rows", "labels_sha256")}))


if __name__ == "__main__":
    main()
