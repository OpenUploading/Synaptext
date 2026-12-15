"""Classifier metrics in synaptext/unit_stats.py (dev layer M4, LibriBrain): `f1_binary` and `balanced_accuracy`.

A unit may hold several samples (a block of consecutive windows), so the statistics are counts that add up across
units, and the metric over any set of units equals the metric over all their samples. Checked here against direct
computations on the samples, written the way torchmetrics defines them (BinaryF1Score with zero_division 0;
MulticlassAccuracy(average="macro"), which drops a class with tp + fp + fn = 0). A parity test against torchmetrics
itself runs in the LibriBrain env with the dev driver's scorer.
"""
import numpy as np
import pytest

from synaptext import unit_stats as U

F1 = {"agg": "f1_binary", "higher_is_better": True}


def bal(k):
    return {"agg": "balanced_accuracy", "classes": k, "higher_is_better": True}


def f1_direct(y, p, positive=1):
    tp = np.sum((y == positive) & (p == positive))
    fp = np.sum((y != positive) & (p == positive))
    fn = np.sum((y == positive) & (p != positive))
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else 0.0


def bal_direct(y, p, k):
    recalls = []
    for c in range(k):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        if tp + fp + fn:
            recalls.append(tp / (tp + fn) if tp + fn else 0.0)
    return float(np.mean(recalls))


def blocks(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


@pytest.mark.parametrize("seed", range(5))
def test_f1_over_blocks_equals_f1_over_the_samples(seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(2832) < 0.77).astype(int)  # E4.1's test session is 76.8% speech
    p = np.where(rng.random(len(y)) < 0.8, y, 1 - y)
    rows = [U.f1_binary_unit(y[b].tolist(), p[b].tolist()) for b in blocks(len(y), 20)]
    for r in rows:
        U.check_unit(F1, r)
    assert U.value(F1, rows) == pytest.approx(f1_direct(y, p), abs=1e-12)
    always = [U.f1_binary_unit(y[b].tolist(), [1] * len(y[b])) for b in blocks(len(y), 20)]
    assert U.value(F1, always) == pytest.approx(2 * y.mean() / (1 + y.mean()), abs=1e-12)  # the constant baseline


@pytest.mark.parametrize("k,seed", [(2, 0), (2, 1), (39, 2), (39, 3)])
def test_balanced_accuracy_over_blocks_equals_it_over_the_samples(k, seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, 3000)
    p = np.where(rng.random(len(y)) < 0.3, y, rng.integers(0, k, len(y)))
    rows = [U.balanced_accuracy_unit(y[b].tolist(), p[b].tolist(), k) for b in blocks(len(y), 25)]
    for r in rows:
        U.check_unit(bal(k), r)
    assert U.value(bal(k), rows) == pytest.approx(bal_direct(y, p, k), abs=1e-12)


def test_balanced_accuracy_drops_only_classes_never_seen_or_predicted():
    y = np.array([0, 0, 1, 1, 1])
    p = np.array([0, 2, 1, 1, 0])  # class 2 is predicted but absent from the reference: recall 0, counted
    rows = [U.balanced_accuracy_unit(y.tolist(), p.tolist(), 4)]  # class 3: neither, dropped
    assert U.value(bal(4), rows) == pytest.approx((1 / 2 + 2 / 3 + 0) / 3)
    assert U.value(bal(4), rows) == pytest.approx(bal_direct(y, p, 4))


def test_f1_with_no_positives_anywhere_is_zero():
    assert U.value(F1, [U.f1_binary_unit([0, 0], [0, 0])]) == 0.0


def test_reference_side_statistics_are_the_reference_counts():
    assert U.reference_side(F1) == [2]
    assert U.reference_side(bal(3)) == [3, 4, 5]
    y, p, q = [0, 1, 2, 2], [0, 1, 1, 2], [2, 2, 2, 2]  # two prediction sets on the same labels
    for decl, fn in ((F1, U.f1_binary_unit), (bal(3), lambda r, s: U.balanced_accuracy_unit(r, s, 3))):
        a, b = fn(y, p), fn(y, q)
        assert [a[i] for i in U.reference_side(decl)] == [b[i] for i in U.reference_side(decl)]


@pytest.mark.parametrize("decl,stats,rule", [
    (F1, [3, 2, 5], "tp <= predicted positives"),
    (F1, [3, 5, 2], "tp <= predicted positives"),
    (F1, [1, 2], "list of 3"),
    (F1, [1, 2, 2.5], "whole numbers"),
    (F1, [-1, 2, 2], "cannot be negative"),
    (bal(2), [2, 0, 1, 1, 1, 1], "hits <= reference and predicted"),
    (bal(2), [0, 0, 1, 1, 2, 1], "as many references as predictions"),
    (bal(2), [0, 0, 1, 1, 1], "list of 6"),
])
def test_malformed_classifier_stats_are_refused(decl, stats, rule):
    with pytest.raises(U.StatsError, match=rule):
        U.check_unit(decl, stats)


@pytest.mark.parametrize("classes", [None, 1, True, "2"])
def test_balanced_accuracy_needs_a_class_count(classes):
    with pytest.raises(U.StatsError, match="classes >= 2"):
        U.stats_len({"agg": "balanced_accuracy", "classes": classes})


def test_unit_helpers_refuse_unpaired_or_out_of_range_labels():
    with pytest.raises(U.StatsError, match="2 references but 1 predictions"):
        U.f1_binary_unit([0, 1], [1])
    with pytest.raises(U.StatsError, match="not in 0..1"):
        U.balanced_accuracy_unit([0, 2], [0, 1], 2)
