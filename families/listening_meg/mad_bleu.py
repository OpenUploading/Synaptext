"""BLEU-1 of MAD's saved test texts with torchmetrics, aggregated the two ways upstream's own code does (E4.14;
families/listening_meg/SPEC.md, open-vocabulary part, the notes of 2026-12-28).

MAD-MEG2text @ aec547d computes BLEU-1 in two places, and they are two different quantities:

  repeat_result.ipynb   one torchmetrics BLEUScore(1) call on the whole list of pairs: a corpus BLEU-1. The README's
                        "Correction" section gives this notebook as the source of its torchmetrics result, which is
                        the value in Table 2 of the paper's v2 that E4.14 is compared with.
  metrics/bleu.py       what evaluation.py loads and saves as `bleu-1`: the mean over test windows of each window's
                        own BLEUScore(1) (`new_compute_metrics`). Its corpus version, `compute_metrics`, is not called.

The two also clean the text differently:

  notebook      lower case, drop every character that is not an ASCII letter, a digit or white space, strip
  evaluation    drop every character that is not an ASCII letter or a space, lower case (utils/process_str.py)

score_file gives each preparation with each aggregation. The value compared with the published one is CORPUS, the
notebook's preparation and aggregation; the evaluation preparation with the sentence mean is upstream's `bleu-1`.

torchmetrics is in MAD's env (lock/listening_meg_whisper.txt), not in the core env, so this file imports nothing of
the bench and runs by path in any env that has torchmetrics; score_files starts it there from the core env. It prints
scores and counts only, never a text:

    python families/listening_meg/mad_bleu.py orig_formal_test_resultspost_processing.jsonl ...
"""
import argparse
import importlib.metadata
import json
import re
import subprocess
import sys
from pathlib import Path

CORPUS = "bleu1_corpus_notebook"   # the metric key of MAD's target in pipeline/published/targets.csv
SENTENCE_MEAN = "bleu1_sentence_mean_upstream"
WHAT = {
    CORPUS: "corpus BLEU-1 as MAD's repeat_result.ipynb computes it, the notebook the MAD README gives as the source "
            "of its torchmetrics result (the value in Table 2 of the paper's v2): lower case, characters other than "
            "ASCII letters, digits and white space removed, one torchmetrics BLEUScore(1) call on the whole test set",
    SENTENCE_MEAN: "MAD's evaluation.py, key 'bleu-1': the mean over test windows of each window's own torchmetrics "
                   "BLEUScore(1); characters other than ASCII letters and spaces removed, lower case. Not a corpus "
                   "BLEU-1, so it is not compared with the published value",
}


def notebook_text(text: str) -> str:
    """repeat_result.ipynb: convert_lower_text, then preprocess_text."""
    return re.sub(r"[^A-Za-z0-9\s]", "", text.lower()).strip()


def evaluation_text(text: str) -> str:
    """evaluation.py: filter_ascii_text, then convert_lower_text (utils/process_str.py)."""
    return re.sub(r"[^a-zA-Z ]", "", text).lower()


PREPARATIONS = {"notebook": notebook_text, "evaluation": evaluation_text}


def corpus(preds: list[str], labels: list[str]) -> float:
    """repeat_result.ipynb: one call on the whole list."""
    from torchmetrics.text import BLEUScore
    return float(BLEUScore(n_gram=1)(preds, [[x] for x in labels]))


def sentence_mean(preds: list[str], labels: list[str]) -> float:
    """metrics/bleu.py new_compute_metrics: one call per pair, then the mean."""
    import torch
    from torchmetrics.text import BLEUScore
    bleu = BLEUScore(n_gram=1)
    return float(torch.mean(torch.tensor([bleu([p], [[x]]) for p, x in zip(preds, labels)])))


AGGREGATIONS = {"corpus": corpus, "sentence_mean": sentence_mean}


def read_texts(path: Path) -> tuple[list[str], list[str]]:
    """The `pred` and `label` columns of one of MAD's result files, one JSON object per line."""
    preds, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                preds.append(row["pred"])
                labels.append(row["label"])
    return preds, labels


def score_file(path: Path) -> dict:
    """{"n_pairs": n, "<preparation>": {"<aggregation>": BLEU-1}} of one result file."""
    preds, labels = read_texts(path)
    if not preds:
        raise SystemExit(f"{path}: no prediction in it")
    out = {"n_pairs": len(preds)}
    for name, clean in PREPARATIONS.items():
        p, x = [clean(t) for t in preds], [clean(t) for t in labels]
        out[name] = {agg: f(p, x) for agg, f in AGGREGATIONS.items()}
    return out


def fields(score: dict) -> dict:
    """What a run record keeps of one score_file result: the two quantities upstream computes, then all four."""
    return {CORPUS: score["notebook"]["corpus"], SENTENCE_MEAN: score["evaluation"]["sentence_mean"],
            "torchmetrics_bleu1": {k: score[k] for k in PREPARATIONS}}


def summary(per_seed: dict, seeds: list) -> dict:
    """The two quantities over the seeds, for the real and the noise input: each seed's value, mean and sample SD.
    per_seed[seed][condition] holds `fields`."""
    out = {}
    for prefix, cond in (("", "real"), ("noise_input_", "noise")):
        for key in (CORPUS, SENTENCE_MEAN):
            v = [per_seed[s][cond][key] for s in seeds]
            m = sum(v) / len(v)
            sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else None
            out[prefix + key] = {"seeds": {str(s): x for s, x in zip(seeds, v)}, "mean": m, "seed_sd": sd}
    return out


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for lib in ("torch", "torchmetrics"):
        try:
            out[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def score_files(python: Path, paths: list[Path], env: dict | None = None) -> dict:
    """{"env": versions, "scores": [score_file of each path, in order]}, from this file run by `python`."""
    cmd = [str(python), "-I", str(Path(__file__).resolve()), *map(str, paths)]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"{Path(__file__).name} exited {r.returncode} under {python}: {r.stderr.strip()[-2000:]}")
    return json.loads(r.stdout.splitlines()[-1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("files", nargs="+", type=Path, help="MAD result files (pred/label, one JSON object per line)")
    a = ap.parse_args(argv)
    print(json.dumps({"env": versions(), "scores": [score_file(p) for p in a.files]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
