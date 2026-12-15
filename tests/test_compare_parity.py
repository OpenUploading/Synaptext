"""synaptext/unit_stats.py matches the scorers behind the E2.x records' word-level cells, on E2.5-shaped text.

Wang's eval (EEG-To-Text metrics.py at the pinned commit; E2.2-E2.5's bleu1..bleu4, wer and rouge1 cells) calls:
  - BLEU: torchmetrics.text.BLEUScore(n_gram=i) on the whole list of predictions, one reference each: corpus level,
    whitespace tokens, uniform weights, no smoothing, float32;
  - WER: torchmetrics.text.WordErrorRate() on the whole list: corpus level, total edits / total reference words;
  - ROUGE-1 F: torchmetrics.functional.text.rouge.rouge_score per pair, summed and divided by the number of pairs.
The protocol's report metric `wer.jiwer@1` is jiwer's S + D + I over H + S + D.

Checked here, per unit and per (cell, seed) corpus:
  - each unit's BLEU statistics equal torchmetrics' own accumulated counts (numerator, denominator, preds_len,
    target_len) exactly, for orders 1-4;
  - the corpus value from summed statistics equals BLEUScore's: within 1e-6 in torchmetrics' default float32 (what
    the records hold), within 1e-12 with torch's default dtype set to float64;
  - WER: each unit's [edits, reference words] equals jiwer's [S + D + I, H + S + D]; per corpus the summed counts
    equal WordErrorRate's (it keeps them in float32 in any case) and the ratio matches within 1e-6;
  - ROUGE-1 F: the mean of per-unit values equals Wang's summed-and-divided value, and unit_stats.rouge1_unit equals
    torchmetrics' per-pair value.

Needs torch, torchmetrics and jiwer, which the core env does not have: tests/compare_azure.sh builds a Python 3.8 venv
with the Wang env's versions (torchmetrics 1.2.1, jiwer 3.0.4) and sets SYNAPTEXT_COMPARE_PARITY=1, which turns the skip
into a failure. Python 3.8 syntax only: the file runs there.
"""
import os
import sys
from pathlib import Path

import pytest

REQUIRED = os.environ.get("SYNAPTEXT_COMPARE_PARITY") == "1"
try:
    import jiwer
    import torch
    import torchmetrics
    from torchmetrics.functional.text.rouge import rouge_score
    from torchmetrics.text import BLEUScore, WordErrorRate
except ImportError as e:
    if REQUIRED:
        raise
    pytest.skip("parity needs torch, torchmetrics and jiwer (the Wang env's scorers): {}".format(e),
                allow_module_level=True)

from synaptext import unit_stats as U  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import compare_text  # noqa: E402

ROWS = compare_text.pairs()
GROUPS = {}
for _r in ROWS:
    GROUPS.setdefault((_r["cell"], _r["seed"]), []).append(_r)


@pytest.fixture
def float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def test_versions_are_the_wang_envs():
    from importlib.metadata import version
    if REQUIRED:
        assert sys.version_info[:2] == (3, 8)
        assert torchmetrics.__version__ == "1.2.1" and version("jiwer") == "3.0.4"
    print("python {}, torch {}, torchmetrics {}, jiwer {}".format(sys.version.split()[0], torch.__version__,
                                                                  torchmetrics.__version__, version("jiwer")))


def test_the_fixture_has_the_edge_cases():
    hyps = [r["hyp"] for r in ROWS]
    refs = {r["ref"] for r in ROWS}
    assert "" in hyps and any(set(h.split()) == {"the"} for h in hyps)
    assert any(len(r["hyp"].split()) > len(r["ref"].split()) for r in ROWS)
    assert any(0 < len(r["hyp"].split()) < len(r["ref"].split()) for r in ROWS)
    assert any(any(c in ref for c in ",.;'-") for ref in refs) and len(ROWS) == 8 * 3 * 4 * 30
    # some (cell, seed) corpora have no 4-gram match (BLEU-4 = 0 by the M_k = 0 rule), others have
    m4 = [sum(U.bleu_unit(r["hyp"], r["ref"], 4)[3] for r in g) for g in GROUPS.values()]
    assert min(m4) == 0 < max(m4)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_each_units_bleu_statistics_are_torchmetrics_counts(order):
    for r in ROWS[::7]:
        m = BLEUScore(n_gram=order)
        m.update([r["hyp"]], [[r["ref"]]])
        got = U.bleu_unit(r["hyp"], r["ref"], order)
        want = ([int(x) for x in m.numerator.tolist()] + [int(x) for x in m.denominator.tolist()]
                + [int(m.preds_len), int(m.target_len)])
        assert got == want, (r["hyp"], r["ref"])


def corpus_bleu_pairs(order):
    for (cell, seed), g in sorted(GROUPS.items()):
        hyps, refs = [r["hyp"] for r in g], [r["ref"] for r in g]
        ours = U.value({"agg": "corpus_bleu", "order": order}, [U.bleu_unit(h, t, order) for h, t in zip(hyps, refs)])
        theirs = float(BLEUScore(n_gram=order)(hyps, [[t] for t in refs]).item())
        yield cell, seed, ours, theirs


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_corpus_bleu_from_summed_statistics_is_bleuscore_float32(order):
    for cell, seed, ours, theirs in corpus_bleu_pairs(order):
        assert abs(ours - theirs) <= 1e-6, (cell, seed, ours, theirs)


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_corpus_bleu_from_summed_statistics_is_bleuscore_float64(order, float64):
    for cell, seed, ours, theirs in corpus_bleu_pairs(order):
        assert abs(ours - theirs) <= 1e-12, (cell, seed, ours, theirs)


def test_each_units_wer_statistics_are_jiwers():
    for r in ROWS[::5]:
        if not r["hyp"]:
            continue  # jiwer 3.0.4 refuses an empty hypothesis; the corpus tests below include them
        o = jiwer.process_words(r["ref"], r["hyp"])
        assert U.wer_unit(r["hyp"], r["ref"]) == [o.substitutions + o.deletions + o.insertions,
                                                  o.hits + o.substitutions + o.deletions], (r["hyp"], r["ref"])


def test_corpus_wer_from_summed_statistics_is_word_error_rate():
    """WordErrorRate keeps its two counts in float32 whatever the default dtype: the counts must match exactly, the
    ratio to float32 precision."""
    for (cell, seed), g in sorted(GROUPS.items()):
        hyps, refs = [r["hyp"] for r in g], [r["ref"] for r in g]
        stats = [U.wer_unit(h, t) for h, t in zip(hyps, refs)]
        m = WordErrorRate()
        m.update(hyps, refs)
        assert [int(m.errors), int(m.total)] == [sum(x[0] for x in stats), sum(x[1] for x in stats)], (cell, seed)
        ours, theirs = U.value({"agg": "ratio"}, stats), float(m.compute().item())
        assert abs(ours - theirs) <= 1e-6, (cell, seed, ours, theirs)


def test_rouge1_f_mean_of_units_is_wangs_average():
    """Wang's call computes every ROUGE key; rougeLsum needs nltk, and rouge1 does not depend on the others, so only
    rouge1 is asked for here."""
    for (cell, seed), g in sorted(GROUPS.items())[:6]:
        per_unit, total = [], None
        for r in g:
            v = rouge_score(r["hyp"], r["ref"], rouge_keys="rouge1")["rouge1_fmeasure"]
            per_unit.append([float(v.item())])
            total = v if total is None else total + v
        wang = float((total / len(g) * 100).item())
        assert abs(U.value({"agg": "mean"}, per_unit) * 100 - wang) <= 1e-4, (cell, seed)


def test_rouge1_unit_is_torchmetrics_rouge1_fmeasure():
    """unit_stats.rouge1_unit (stdlib, what `synaptext audit` scores rouge1_f with) equals torchmetrics' value per pair, to
    float32 precision, on every pair of the fixture and on punctuation, case and empty edge cases."""
    extra = [("The cat, sat!", "the cat sat"), ("", "a b"), ("a b", ""), ("...", "x"), ("x y x", "x x x z"),
             ("Hello-World 42", "hello world 42 42")]
    for hyp, ref in [(r["hyp"], r["ref"]) for r in ROWS] + extra:
        theirs = float(rouge_score(hyp, ref, rouge_keys="rouge1")["rouge1_fmeasure"].item())
        assert abs(U.rouge1_unit(hyp, ref)[0] - theirs) <= 1e-6, (hyp, ref, theirs)
