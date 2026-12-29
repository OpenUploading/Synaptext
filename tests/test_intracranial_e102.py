"""families/intracranial/run_e102.py: a seed's controls are means over its samples, not over its three sessions."""
import copy

import pytest

from families.intracranial import run_e102 as e

DAYS = ("d1", "d2", "d3")


def session(r, samples, words=None, **refs):
    """One row of per_seed as records before 2026-12-28 have it: a mean over the session and its number of samples."""
    row = {"samples": samples, "mel80_r": r, **refs}
    if words is not None:
        row["per_sample"] = [{"t": [i, i + 1], "word": w, "r": 0.5} for i, w in enumerate(words)]
    return row


def seed_rows():
    """Sessions of different sizes: 1, 2 and 7 samples with noise input, none of them with the same mean."""
    ref = lambda a, b, c: dict(zip(e.WORD_KEYS, (a, b, c)))  # noqa: E731
    rows = {"d1-main": session(0.6, 3, ["up", "up", None], **ref(0.4, None, 0.7)),
            "d2-main": session(0.5, 4, ["up", "up", "up", "left"], **ref(0.6, 0.2, 0.5)),
            "d3-main": session(0.4, 2, ["up", "left"], **ref(None, 0.5, None))}
    for d, n, r in (("d1", 1, 0.9), ("d2", 2, 0.3), ("d3", 7, 0.0)):
        rows[f"{d}-noise"] = session(r, n)
    for d, n, r in (("d1", 5, -0.1), ("d2", 0, None), ("d3", 5, 0.1)):
        rows[f"{d}-shifted"] = session(r, n)
    return rows


def test_a_mean_over_sessions_of_different_size_is_weighted_by_their_samples():
    assert e.pooled([0.9, 0.3, 0.0], [1, 2, 7]) == 0.15
    assert e.pooled([None, 0.3], [0, 2]) == 0.3
    assert e.pooled([None, None], [0, 0]) is None
    with pytest.raises(ValueError):
        e.pooled([0.1], [1, 2])


def test_the_counts_of_an_old_record_follow_from_the_words():
    rows = seed_rows()
    # d2: three "up" and one "left": 3 x 2 ordered pairs of one word, 2 x 3 of two words, 3 samples with a partner
    assert e.counts(rows["d2-main"]) == {"mel80_r": 4, "same_word_other_sample_r": 6, "different_word_r": 6, "class_mean_r": 3}
    assert e.counts(rows["d1-main"]) == {"mel80_r": 3, "same_word_other_sample_r": 2, "different_word_r": 0, "class_mean_r": 2}
    assert e.counts(rows["d1-noise"]) == {"mel80_r": 1}
    # a record that says how many values were defined is taken at its word
    assert e.counts({**rows["d1-noise"], "n_r": {"mel80_r": 0}}) == {"mel80_r": 0}


def test_the_controls_of_a_seed_are_pooled_over_samples():
    out = e.pool_controls(seed_rows(), DAYS)
    assert out["noise_input"] == {"samples": 10, "mel80_r": 0.15}  # the mean of the three means is 0.4
    assert out["shifted_input"] == {"samples": 10, "mel80_r": 0.0}
    assert out["same_word_other_sample_r"] == pytest.approx((2 * 0.4 + 6 * 0.6) / 8)
    assert out["different_word_r"] == pytest.approx((6 * 0.2 + 2 * 0.5) / 8)
    assert out["class_mean_r"] == pytest.approx((2 * 0.7 + 3 * 0.5) / 5)


def test_a_rescored_record_changes_the_controls_only():
    old = {"family": e.FAMILY, "method": e.METHOD, "run_id": "20261214T112304Z-e102", "bench_commit": "aaa",
           "written_utc": "2026-12-14T12:20:13Z", "environment": {"gpu_name": "card"}, "seeds": [0],
           "comparison": [{"target_id": "angrick-online-mel80-r", "measured": 0.6}],
           "summary": {"online": {"mel80_r": 0.6}, "by_seed": {"0": {"mel80_r": 0.6, "noise_input": {"samples": 10, "mel80_r": 0.4}}}},
           "per_seed": {"0": seed_rows()}}
    before = copy.deepcopy(old)
    new = e.rescored(old)
    assert old == before, "the first record is not touched"
    assert new["rescored_from"] == old["run_id"] and new["run_bench_commit"] == "aaa"
    assert not {"family", "method", "run_id", "bench_commit", "written_utc"} & set(new), "write_record sets these"
    assert new["summary"]["by_seed"]["0"]["noise_input"]["mel80_r"] == 0.15
    assert new["summary"]["by_seed"]["0"]["mel80_r"] == 0.6 and new["summary"]["online"] == old["summary"]["online"]
    for k in ("comparison", "per_seed", "environment", "seeds"):
        assert new[k] == old[k], k
    with pytest.raises(SystemExit):
        e.rescored({**old, "rescored_from": "x"})
    with pytest.raises(SystemExit):
        e.rescored({**old, "run_id": "20261214T112304Z-e102-smoke"})
