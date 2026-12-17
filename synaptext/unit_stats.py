"""Per-unit sufficient statistics of corpus metrics, and the formulas that turn their sums into the metric.

The scorer that writes a run's `units.jsonl.gz` and `synaptext compare` (synaptext/compare.py) must compute every metric the
same way. This module is that one definition. It is stdlib only and Python 3.8 compatible, so a scorer running in a
method env (the Wang env is Python 3.8) can import it as well as the core env.

A metric key in a record's `units.metrics` declares its aggregation (docs/design/dev-layer.md, "Comparison sidecars"):

  corpus_bleu, order N  stats [m_1..m_N, c_1..c_N, hyp_len, ref_len] per unit: clipped n-gram matches and candidate
                        n-gram counts for n = 1..N, hypothesis and reference length in tokens. Tokens are
                        whitespace-separated words (`str.split()`), one reference per unit: torchmetrics BLEUScore
                        with its default tokenizer, as Wang's eval (and E2.2-E2.5's `bleu*` cells) computes it.
                        Over a set of units, M_k, C_k, H, R are the sums. BLEU = 0 if any M_k = 0 (torchmetrics,
                        smooth=False), else BP * exp(sum_k (1/N) log(M_k / C_k)) with BP = 1 if H > R else
                        exp(1 - R / H).
  ratio                 stats [numerator, denominator]; value = sum(numerator) / sum(denominator). WER:
                        [S + D + I, H + S + D] = [word edit distance, reference words], as torchmetrics WordErrorRate
                        and jiwer compute it (wer_unit below). The denominator depends on the reference only (words
                        or characters of the reference), so two runs scored on the same labels share it.
  mean                  stats [value] (a per-sample metric such as ROUGE-1 F); value = the mean over units.
  f1_binary             stats [tp, pred_pos, ref_pos]: true positives, predicted positives and reference positives
                        of a classifier over the unit's samples (a unit may hold several, e.g. a block of consecutive
                        windows). value = 2 tp / (pred_pos + ref_pos), 0 when both sum to 0, as torchmetrics
                        BinaryF1Score (zero_division 0) and LibriBrain's speech-class F1 compute it. ref_pos depends on
                        the reference only.
  balanced_accuracy     `classes` K; stats [hit_0..hit_{K-1}, n_0..n_{K-1}, pred_0..pred_{K-1}]: per class, the
                        samples of that class predicted right, the reference samples of it and the predictions of it.
                        value = the mean of hit_c / n_c (0 when n_c = 0) over the classes with n_c + pred_c > 0, as
                        torchmetrics MulticlassAccuracy(average="macro") computes it (it drops a class with
                        tp + fp + fn = 0). The n_c depend on the reference only.

ROUGE-1 F of one unit (rouge1_unit) is torchmetrics' rouge_score(hyp, ref, rouge_keys="rouge1")["rouge1_fmeasure"]
with its defaults (lower case, non-alphanumerics to spaces, whitespace tokens, no stemming), without torch: Wang's
eval and `synaptext audit` score it this way, and tests/test_compare_parity.py holds the two together.
"""
import math
from collections import Counter

AGGS = ("corpus_bleu", "ratio", "mean", "f1_binary", "balanced_accuracy")
COUNTS = ("corpus_bleu", "ratio", "f1_binary", "balanced_accuracy")  # aggs whose stats are whole-number counts
# A float holds every statistic of magnitude at most 2^53 exactly. A sum over units stays exact only while its total
# does too; counts of words in text are nowhere near that.
MAX_ABS = 2 ** 53


class StatsError(ValueError):
    """A metric declaration or a stats vector that does not fit this module's definitions."""


def tokens(text):
    """torchmetrics' default BLEU / WER tokenization: whitespace-separated words; an empty string has none."""
    return text.split() if text else []


def _ngrams(toks, order):
    """All n-grams of 1..order, counted (torchmetrics' _count_ngram)."""
    c = Counter()
    for n in range(1, order + 1):
        for i in range(len(toks) - n + 1):
            c[tuple(toks[i:i + n])] += 1
    return c


def bleu_unit(hyp, ref, order):
    """[m_1..m_N, c_1..c_N, hyp_len, ref_len] of one hypothesis against its one reference."""
    h, r = tokens(hyp), tokens(ref)
    ph = _ngrams(h, order)
    clip = ph & _ngrams(r, order)
    m, c = [0] * order, [0] * order
    for g, k in clip.items():
        m[len(g) - 1] += k
    for g, k in ph.items():
        c[len(g) - 1] += k
    return m + c + [len(h), len(r)]


def edit_distance(a, b):
    """Levenshtein distance between two token sequences (substitutions, deletions and insertions cost 1)."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer_unit(hyp, ref):
    """[S + D + I, H + S + D] of one hypothesis: its word edit distance to the reference and the reference's words."""
    h, r = tokens(hyp), tokens(ref)
    return [edit_distance(h, r), len(r)]


def rouge_tokens(text):
    """torchmetrics ROUGE's default normalizer and tokenizer: lower case, every run of characters other than a-z and
    0-9 becomes a space (its re.sub(r"[^a-z0-9]+", " ", ...)), then whitespace tokens. Without `re`, so this module
    keeps to math and collections."""
    return "".join(c if "a" <= c <= "z" or "0" <= c <= "9" else " " for c in text.lower()).split()


def rouge1_unit(hyp, ref):
    """[ROUGE-1 F] of one hypothesis against its one reference: unigram overlap (clipped counts), F = 2PR / (P + R);
    0 when either side has no tokens or nothing overlaps."""
    h, r = Counter(rouge_tokens(hyp)), Counter(rouge_tokens(ref))
    nh, nr = sum(h.values()), sum(r.values())
    hits = sum((h & r).values())
    if nh == 0 or nr == 0 or hits == 0:
        return [0.0]
    p, rc = hits / nh, hits / nr
    return [2 * p * rc / (p + rc)]


def f1_binary_unit(refs, preds, positive=1):
    """[tp, pred_pos, ref_pos] of a unit's samples: reference and predicted labels, paired, `positive` the class
    scored."""
    if len(refs) != len(preds):
        raise StatsError("f1_binary: {} references but {} predictions".format(len(refs), len(preds)))
    tp = sum(1 for r, q in zip(refs, preds) if r == positive and q == positive)
    return [tp, sum(1 for q in preds if q == positive), sum(1 for r in refs if r == positive)]


def balanced_accuracy_unit(refs, preds, classes):
    """[hit_0..hit_{K-1}, n_0..n_{K-1}, pred_0..pred_{K-1}] of a unit's samples, labels 0..classes-1."""
    if len(refs) != len(preds):
        raise StatsError("balanced_accuracy: {} references but {} predictions".format(len(refs), len(preds)))
    hit, n, pred = [0] * classes, [0] * classes, [0] * classes
    for r, q in zip(refs, preds):
        if not (0 <= r < classes and 0 <= q < classes):
            raise StatsError("balanced_accuracy: label {!r} or prediction {!r} is not in 0..{}".format(r, q,
                                                                                                    classes - 1))
        n[r] += 1
        pred[q] += 1
        hit[r] += r == q
    return hit + n + pred


def stats_len(decl):
    """Length of one unit's stats vector under a metric declaration."""
    agg = decl.get("agg")
    if agg == "corpus_bleu":
        n = decl.get("order")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise StatsError("corpus_bleu needs an integer order >= 1, got {!r}".format(n))
        return 2 * n + 2
    if agg == "ratio":
        return 2
    if agg == "mean":
        return 1
    if agg == "f1_binary":
        return 3
    if agg == "balanced_accuracy":
        k = decl.get("classes")
        if not isinstance(k, int) or isinstance(k, bool) or k < 2:
            raise StatsError("balanced_accuracy needs an integer classes >= 2, got {!r}".format(k))
        return 3 * k
    raise StatsError("unknown agg {!r} (one of {})".format(agg, ", ".join(AGGS)))


def check_unit(decl, stats):
    """Raise StatsError unless `stats` is a well-formed stats vector under `decl`: the right length, finite numbers of
    magnitude at most 2^53, and for counts (every agg but mean) non-negative whole numbers; for corpus_bleu also
    m_k <= c_k <= hyp_len (a hypothesis of H tokens has H - k + 1 candidate k-grams at most); for f1_binary
    tp <= pred_pos and tp <= ref_pos; for balanced_accuracy hit_c <= n_c, hit_c <= pred_c, and as many reference
    samples as predictions. Sums of well-formed
    vectors are well formed, so aggregate() never takes the log of a non-positive number on them, and divides by
    zero only where a ratio's denominator sums to 0 (a StatsError)."""
    k = stats_len(decl)
    if not isinstance(stats, list) or len(stats) != k:
        raise StatsError("{} stats must be a list of {} numbers, got {!r}".format(decl.get("agg"), k, stats))
    for x in stats:
        try:
            ok = not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) \
                and abs(x) <= MAX_ABS
        except OverflowError:  # an integer too large for a float
            ok = False
        if not ok:
            raise StatsError("{} stats must be finite numbers no larger than 2^53 in magnitude, got {}"
                             .format(decl.get("agg"), _short(stats)))
    if decl.get("agg") in COUNTS:
        if min(stats) < 0:
            raise StatsError("{} stats are counts and cannot be negative, got {!r}".format(decl.get("agg"), stats))
        if not all(float(x).is_integer() for x in stats):  # a fractional or subnormal count
            raise StatsError("{} stats are counts and must be whole numbers, got {}".format(decl.get("agg"),
                                                                                           _short(stats)))
    if decl.get("agg") == "corpus_bleu":
        n = decl["order"]
        if any(m > c or c > stats[2 * n] for m, c in zip(stats[:n], stats[n:2 * n])):
            raise StatsError("corpus_bleu stats need matches <= candidate n-grams <= hypothesis length: {!r}"
                             .format(stats))
    if decl.get("agg") == "f1_binary" and stats[0] > min(stats[1], stats[2]):
        raise StatsError("f1_binary stats need tp <= predicted positives and tp <= reference positives: {!r}"
                         .format(stats))
    if decl.get("agg") == "balanced_accuracy":
        n = decl["classes"]
        hit, ref, pred = stats[:n], stats[n:2 * n], stats[2 * n:]
        if any(h > r or h > q for h, r, q in zip(hit, ref, pred)) or sum(ref) != sum(pred):
            raise StatsError("balanced_accuracy stats need hits <= reference and predicted counts per class, and as "
                             "many references as predictions: {}".format(_short(stats)))


def _short(x, limit=200):
    r = repr(x)
    return r if len(r) <= limit else r[:limit] + "..."


def reference_side(decl):
    """Indices of a stats vector that depend on the reference alone: BLEU's ref_len, a ratio's denominator, F1's
    reference positives, balanced accuracy's per-class reference counts. Two runs scored on the same labels must agree
    on them unit by unit."""
    agg = decl.get("agg")
    if agg == "corpus_bleu":
        return [2 * decl["order"] + 1]
    if agg == "ratio":
        return [1]
    if agg == "f1_binary":
        return [2]
    if agg == "balanced_accuracy":
        k = decl["classes"]
        return list(range(k, 2 * k))
    return []


def bleu_from_sums(sums, order):
    """Corpus BLEU-N from summed [M_1..M_N, C_1..C_N, H, R], uniform weights, no smoothing (torchmetrics)."""
    m, c = sums[:order], sums[order:2 * order]
    hyp_len, ref_len = sums[2 * order], sums[2 * order + 1]
    if min(sums) < 0 or any(mk > ck or ck > hyp_len for mk, ck in zip(m, c)):
        raise StatsError("corpus_bleu sums are not counts (negative, or not matches <= candidates <= hypothesis "
                         "length): {!r}".format(list(sums)))
    if min(m) == 0:
        return 0.0
    log_mean = sum((1.0 / order) * math.log(mk / ck) for mk, ck in zip(m, c))
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
    return bp * math.exp(log_mean)


def aggregate(decl, sums, n_units):
    """The metric over a set of n_units units whose stats vectors sum to `sums`."""
    agg = decl.get("agg")
    if len(sums) != stats_len(decl):
        raise StatsError("{} stats have {} values, expected {}".format(agg, len(sums), stats_len(decl)))
    if agg == "corpus_bleu":
        return bleu_from_sums(sums, decl["order"])
    if agg == "ratio":
        if sums[1] == 0:
            raise StatsError("ratio: the denominator sums to 0 (every reference is empty)")
        return sums[0] / sums[1]
    if agg == "f1_binary":
        tp, pred_pos, ref_pos = sums
        if min(sums) < 0 or tp > min(pred_pos, ref_pos):
            raise StatsError("f1_binary sums are not counts with tp <= predicted and reference positives: {!r}"
                             .format(list(sums)))
        return 2 * tp / (pred_pos + ref_pos) if pred_pos + ref_pos else 0.0
    if agg == "balanced_accuracy":
        k = decl["classes"]
        hit, ref, pred = sums[:k], sums[k:2 * k], sums[2 * k:]
        if min(sums) < 0 or any(h > r or h > q for h, r, q in zip(hit, ref, pred)):
            raise StatsError("balanced_accuracy sums are not counts with hits <= reference and predicted counts: {}"
                             .format(_short(list(sums))))
        seen = [c for c in range(k) if ref[c] + pred[c] > 0]
        if not seen:
            raise StatsError("balanced_accuracy over no samples")
        return sum(hit[c] / ref[c] if ref[c] else 0.0 for c in seen) / len(seen)
    if n_units == 0:
        raise StatsError("mean over no units")
    return sums[0] / n_units


def value(decl, stats_rows):
    """The metric over a list of per-unit stats vectors."""
    k = stats_len(decl)
    sums = [0] * k
    for row in stats_rows:
        if len(row) != k:
            raise StatsError("{} stats have {} values, expected {}".format(decl.get("agg"), len(row), k))
        for i, v in enumerate(row):
            sums[i] += v
    return aggregate(decl, sums, len(stats_rows))
