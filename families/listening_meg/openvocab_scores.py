"""One scorer and two text controls for open-vocabulary MEG decoding on the MEG-MASC story split (E4.13-E4.15,
families/listening_meg/SPEC.md "Open-vocabulary decoding on the MAD story split").

Each method writes its test outputs in its own unit (NeuSpeech: one MEG-MASC sentence or word-list sequence; MAD: a
fixed window of audio time; Beam + fill: 64 consecutive words), as pairs of reference and prediction text. The bench
scores every method's pairs with the same code here, so the scoring unit inside a pair, the tokenizer and the
controls are matched; the methods' own scores are kept beside ours in the records, never in their place.

  tokens            NFKC, lower case, every character that is not a letter, digit or apostrophe becomes a space,
                    whitespace split (megmasc_story_split.tokens). No stemming, no stop words.
  bleu1             corpus BLEU-1: clipped unigram matches summed over all pairs, over the summed prediction length,
                    times the brevity penalty exp(1 - R/C) when C < R (R, C: summed reference and prediction
                    lengths). The primary metric. Same value as sacrebleu / torchmetrics BLEU with max order 1 on these
                    tokens.
  bleu1_sentence    the mean over pairs of the same quantity per pair (nltk sentence_bleu, weights (1,), no smoothing,
                    as Beam + fill's code scores), secondary.
  wer               corpus word error rate: summed word edit distance over summed reference length, secondary.
  rouge1_f          mean over pairs of the unigram F1 (no stemming), secondary.

Controls, applied to every method's own references (they need no model):
  random sentence   MAD Table 2 "RS" (arXiv 2406.01512v2, p.3): every prediction replaced by a test reference drawn
                    uniformly with replacement from all test references (MAD's evaluation.py --random_choice draws
                    np.random.choice(labels, len(labels))). N_DRAWS draws give the null of the metric.
  random words      Beam + fill Appendix I "random selection" (arXiv 2505.13446, p.20): at every reference word
                    position, a word drawn uniformly from the decoder vocabulary when the reference word is in it, else
                    from the dataset's other words. The vocabulary is Beam + fill's (the 250 most frequent words of
                    the word events, upstream data/dataset.find_top_words; other words longer than two characters,
                    upstream train_utils), so the control is the same for every method. It knows each reference's word
                    count and which positions are out of vocabulary.
p-values are (1 + #{null >= observed}) / (1 + N_DRAWS) for higher-is-better metrics.

Pure Python and numpy; CPU. Unit tests: tests/test_listening_meg_openvocab.py.
"""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from families.listening_meg.megmasc_story_split import tokens

N_DRAWS = 1000
SECONDARY_DRAWS = 20      # draws over which the controls' secondary metrics are averaged
MARGIN_MIN = 0.01          # docs/research.md: separated = better than the control by > max(2 x seed SD, 0.01)


# --- metrics ------------------------------------------------------------------------------------------------------

def clipped_matches(ref: list[str], hyp: list[str]) -> int:
    rc, hc = Counter(ref), Counter(hyp)
    return sum(min(c, rc[w]) for w, c in hc.items())


def brevity(r: int, c: int) -> float:
    if c == 0:
        return 0.0
    return 1.0 if c >= r else math.exp(1.0 - r / c)


def bleu1(refs: list[list[str]], hyps: list[list[str]]) -> float:
    """Corpus BLEU-1 on token lists."""
    _check(refs, hyps)
    m = sum(clipped_matches(r, h) for r, h in zip(refs, hyps))
    c = sum(len(h) for h in hyps)
    r = sum(len(x) for x in refs)
    return 0.0 if c == 0 else (m / c) * brevity(r, c)


def bleu1_sentence(ref: list[str], hyp: list[str]) -> float:
    if not hyp:
        return 0.0
    return clipped_matches(ref, hyp) / len(hyp) * brevity(len(ref), len(hyp))


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(refs: list[list[str]], hyps: list[list[str]]) -> float:
    _check(refs, hyps)
    n = sum(len(r) for r in refs)
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / n if n else 0.0


def rouge1_f(ref: list[str], hyp: list[str]) -> float:
    m = clipped_matches(ref, hyp)
    if m == 0:
        return 0.0
    p, r = m / len(hyp), m / len(ref)
    return 2 * p * r / (p + r)


def _check(refs, hyps):
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references, {len(hyps)} predictions")


def score(ref_texts: list[str], hyp_texts: list[str]) -> dict:
    """Every metric of one prediction set against its references (texts, tokenized here)."""
    refs = [tokens(t) for t in ref_texts]
    hyps = [tokens(t) for t in hyp_texts]
    n = len(refs)
    return {"n_pairs": n, "bleu1": bleu1(refs, hyps),
            "bleu1_sentence": float(np.mean([bleu1_sentence(r, h) for r, h in zip(refs, hyps)])) if n else 0.0,
            "wer": wer(refs, hyps),
            "rouge1_f": float(np.mean([rouge1_f(r, h) for r, h in zip(refs, hyps)])) if n else 0.0,
            "n_reference_words": sum(len(r) for r in refs), "n_prediction_words": sum(len(h) for h in hyps),
            "n_empty_predictions": sum(1 for h in hyps if not h)}


# --- fast corpus BLEU-1 for the nulls -------------------------------------------------------------------------------

class Encoded:
    """References as integer ids, so a null draw's corpus BLEU-1 is a few numpy calls."""

    def __init__(self, refs: list[list[str]], extra_words=()):
        vocab = sorted({w for r in refs for w in r} | set(extra_words))
        self.index = {w: i for i, w in enumerate(vocab)}
        self.V = max(len(vocab), 1)
        self.lens = np.array([len(r) for r in refs], dtype=np.int64)
        self.unit = np.repeat(np.arange(len(refs), dtype=np.int64), self.lens)
        self.ids = np.array([self.index[w] for r in refs for w in r], dtype=np.int64)
        self.ref_keys, self.ref_counts = np.unique(self.unit * self.V + self.ids, return_counts=True)
        self.R = int(self.lens.sum())

    def encode(self, words) -> np.ndarray:
        return np.array([self.index[w] for w in words], dtype=np.int64)

    def bleu1(self, hyp_unit: np.ndarray, hyp_ids: np.ndarray) -> float:
        """Corpus BLEU-1 of a prediction set given as (unit index, word id) per predicted token."""
        c = len(hyp_ids)
        if c == 0:
            return 0.0
        keys, counts = np.unique(hyp_unit * self.V + hyp_ids, return_counts=True)
        _, ia, ib = np.intersect1d(keys, self.ref_keys, assume_unique=True, return_indices=True)
        m = int(np.minimum(counts[ia], self.ref_counts[ib]).sum())
        return (m / c) * brevity(self.R, c)


def random_sentence_draw(enc: Encoded, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """MAD's RS: each unit's prediction is the reference of a unit drawn with replacement."""
    n = len(enc.lens)
    pick = rng.integers(0, n, size=n)
    starts = np.concatenate([[0], np.cumsum(enc.lens)[:-1]])
    lens = enc.lens[pick]
    hyp_unit = np.repeat(np.arange(n, dtype=np.int64), lens)
    src = np.concatenate([np.arange(starts[p], starts[p] + enc.lens[p]) for p in pick]) if lens.sum() else \
        np.zeros(0, dtype=np.int64)
    return hyp_unit, enc.ids[src]


def random_words_draw(enc: Encoded, in_vocab: np.ndarray, vocab_ids: np.ndarray, other_ids: np.ndarray,
                      rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Beam + fill's random selection: per reference position, a vocabulary word if the reference word is in the
    vocabulary, else one of the other words."""
    out = np.empty_like(enc.ids)
    k = int(in_vocab.sum())
    out[in_vocab] = vocab_ids[rng.integers(0, len(vocab_ids), size=k)]
    out[~in_vocab] = other_ids[rng.integers(0, len(other_ids), size=len(out) - k)]
    return enc.unit, out


def decode(enc: Encoded, hyp_unit, hyp_ids, n_units) -> list[list[str]]:
    words = sorted(enc.index, key=enc.index.get)
    out = [[] for _ in range(n_units)]
    for u, i in zip(hyp_unit.tolist(), hyp_ids.tolist()):
        out[u].append(words[i])
    return out


def null(kind: str, refs: list[list[str]], observed: float, vocab: list[str], other: list[str],
         n_draws: int = N_DRAWS, seed: int = 0) -> dict:
    """The control's distribution of corpus BLEU-1 over n_draws, its secondary metrics over the first
    SECONDARY_DRAWS draws, and the p-value of the observed value."""
    vocab = sorted({w for v in vocab for w in tokens(v)})
    other = sorted({w for v in other for w in tokens(v)} - set(vocab))
    enc = Encoded(refs, extra_words=vocab + other)
    rng = np.random.default_rng([2713, seed, 0 if kind == "random_sentence" else 1])
    if kind == "random_sentence":
        draw = lambda: random_sentence_draw(enc, rng)                          # noqa: E731
    elif kind == "random_words":
        vs = set(vocab)
        in_vocab = np.array([w in vs for r in refs for w in r], dtype=bool)
        if not vocab or (not other and not in_vocab.all()):
            raise ValueError("random_words needs a vocabulary and, for out-of-vocabulary positions, other words")
        v_ids, o_ids = enc.encode(vocab), enc.encode(other) if other else np.zeros(1, dtype=np.int64)
        draw = lambda: random_words_draw(enc, in_vocab, v_ids, o_ids, rng)     # noqa: E731
    else:
        raise ValueError(kind)
    vals, sec = [], []
    for i in range(n_draws):
        hu, hi = draw()
        vals.append(enc.bleu1(hu, hi))
        if i < SECONDARY_DRAWS:
            hyps = decode(enc, hu, hi, len(refs))
            sec.append({"wer": wer(refs, hyps), "bleu1_sentence": float(np.mean(
                [bleu1_sentence(r, h) for r, h in zip(refs, hyps)])) if refs else 0.0})
    v = np.array(vals)
    return {"kind": kind, "n_draws": n_draws, "seed": seed, "bleu1_mean": float(v.mean()), "bleu1_sd": float(v.std()),
            "bleu1_max": float(v.max()), "p": p_value(observed, v),
            "secondary_mean_over_draws": {k: float(np.mean([s[k] for s in sec])) for k in ("wer", "bleu1_sentence")},
            "secondary_draws": len(sec)}


def p_value(observed: float, draws: np.ndarray) -> float:
    return float((1 + np.sum(np.asarray(draws) >= observed - 1e-12)) / (1 + len(draws)))


# --- what each method was given at test time -------------------------------------------------------------------------

def unit_stats(ref_texts: list[str], vocab: list[str], train_types: set) -> dict:
    """Word counts and out-of-vocabulary positions of a method's test references: under Beam + fill's 250-word
    vocabulary and under the training split's word types."""
    refs = [tokens(t) for t in ref_texts]
    vs = {w for v in vocab for w in tokens(v)}
    lens = [len(r) for r in refs]
    n = sum(lens)
    oov_v = sum(1 for r in refs for w in r if w not in vs)
    oov_t = sum(1 for r in refs for w in r if w not in train_types)
    return {"n_units": len(refs), "n_unique_reference_texts": len({" ".join(r) for r in refs}),
            "n_words": n, "words_per_unit": {"mean": float(np.mean(lens)) if lens else 0.0,
                                             "min": min(lens, default=0), "max": max(lens, default=0)},
            "oov_positions_vocab250": oov_v, "oov_share_vocab250": oov_v / n if n else 0.0,
            "oov_positions_train_types": oov_t, "oov_share_train_types": oov_t / n if n else 0.0}


def reference_overlap(train_texts: list[str], test_texts: list[str]) -> dict:
    """Test references whose normalised text also occurs among the training references (per method's own unit)."""
    tr = {" ".join(tokens(t)) for t in train_texts}
    te = [" ".join(tokens(t)) for t in test_texts]
    hit = sum(1 for t in te if t and t in tr)
    return {"test_units": len(te), "test_units_identical_to_a_train_unit": hit,
            "share": hit / len(te) if te else 0.0}


def separated(seed_values: list[float], control: float) -> dict:
    """docs/research.md: better than the control by more than max(2 x seed SD, 0.01)."""
    m = float(np.mean(seed_values))
    sd = float(np.std(seed_values, ddof=1)) if len(seed_values) > 1 else 0.0
    margin = max(2 * sd, MARGIN_MIN)
    return {"mean": m, "seed_sd": sd, "control": control, "margin": margin, "separated": m - control > margin}


# --- the methods' saved outputs ------------------------------------------------------------------------------------

def read_pairs(path: Path, ref_key: str, hyp_key: str) -> tuple[list[str], list[str]]:
    """A JSON-lines file of {ref_key: ..., hyp_key: ...} objects (NeuSpeech's and MAD's evaluation output use
    label / pred; Beam + fill's, written by patch unlocking_b2t_01, true / beam_filled)."""
    refs, hyps = [], []
    for i, ln in enumerate(Path(path).read_text().splitlines()):
        if not ln.strip():
            continue
        d = json.loads(ln)
        if ref_key not in d or hyp_key not in d:
            raise ValueError(f"{path}:{i + 1}: no {ref_key!r} / {hyp_key!r}")
        refs.append(str(d[ref_key]))
        hyps.append(str(d[hyp_key]))
    if not refs:
        raise ValueError(f"{path}: no pairs")
    return refs, hyps
