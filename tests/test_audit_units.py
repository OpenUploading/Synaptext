"""synaptext/audit.py: what the nulls and the paired tests move as one (windows of a trial, readers of a sentence, seeds of
an item), and the inputs an audit refuses or cannot judge."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from synaptext import audit as A
from synaptext import audit_models as M
from synaptext.paths import REPO


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def spec(preds, task="classification", metric="accuracy", held="trial", groups=("trial",), n_perm=199, **kw):
    return A.with_defaults({"label": "t", "task": task, "metric": metric, "held_out_unit": held, "n_perm": n_perm,
                            "seed": 0, "groups": {g: g for g in groups}, "files": {"predictions": preds}, **kw})


def check(rec, cid):
    return next(c for c in rec["checks"] if c["id"] == cid)


def obj(values):
    return np.array([str(v) for v in values], dtype=object)


def windows(right, n_trials=40, n_win=20):
    """n_trials trials of two classes, `right` of them predicted right in every one of their windows."""
    return [{"id": f"t{t:02d}-w{w}", "y_true": "ab"[t % 2], "y_pred": "ab"[t % 2 if t < right else 1 - t % 2],
             "fold": t % 5, "trial": f"t{t:02d}"} for t in range(n_trials) for w in range(n_win)]


# ----------------------------------------------------------------------------- the unit
def test_the_windows_of_a_trial_are_not_independent(tmp_path):
    """24 of 40 trials right is what a coin gives 13% of the time (binomial), however many windows a trial has."""
    ps = {}
    for n_win in (1, 20):
        rows = windows(24, n_win=n_win)
        s = spec(write_csv(tmp_path / f"p{n_win}.csv", rows), n_perm=999)
        s["files"]["split_from_folds"] = True
        rec = A.audit_spec_files(s)
        null = rec["summary"]["null"]
        assert (null["unit"], null["n_units"], rec["thresholds"]["perm_unit"]) == ("trial", 40, "trial")
        assert check(rec, "permutation_null")["status"] == "fail" and rec["verdict"] == "flagged", rec["checks"]
        assert "999 permutations of 40 trials)" in check(rec, "permutation_null")["reason"]
        ps[n_win] = null["p"]
    assert ps[1] == ps[20] and 0.08 < ps[1] < 0.25


def split_of(rows, *cols):
    """The split file of `windows`: every row in every fold, with these grouping columns."""
    return [{"id": r["id"], "fold": f, "role": "test" if r["fold"] == f else "train", **{c: r[c] for c in cols}}
            for f in range(5) for r in rows]


def without(rows, *cols):
    return [{k: v for k, v in r.items() if k not in cols} for r in rows]


@pytest.mark.parametrize("role", ["trial", "session"])
def test_a_unit_whose_column_only_the_split_has_is_still_moved_whole(role, tmp_path):
    """24 of 40 trials (or sessions) right in all of their 20 windows. By row, that passes at the smallest p."""
    rows = [{**r, role: r["trial"]} for r in windows(24)]
    s = spec(write_csv(tmp_path / "p.csv", rows), held=role, groups=(role,), n_perm=999)
    s["files"]["split"] = write_csv(tmp_path / "s.csv", split_of(rows, role))
    want = A.audit_spec_files(s)["summary"]["null"]
    s["files"]["predictions"] = write_csv(tmp_path / "bare.csv", without(rows, "trial", role))
    rec = A.audit_spec_files(s)
    assert rec["summary"]["null"] == want and (want["unit"], want["n_units"]) == (role, 40) and want["p"] > 0.05
    assert check(rec, "permutation_null")["status"] == "fail" and rec["n"]["groups"] == {role: 40}


def test_a_trial_taken_from_the_split_keeps_its_session(tmp_path):
    """Trials numbered anew in each of eight sessions are 40 trials, also when the split names both."""
    rows = [{**r, "trial": int(r["trial"][1:]) % 5, "session": int(r["trial"][1:]) // 5} for r in windows(24)]
    s = spec(write_csv(tmp_path / "p.csv", without(rows, "trial", "session")), groups=("trial", "session"))
    s["files"]["split"] = write_csv(tmp_path / "s.csv", split_of(rows, "trial", "session"))
    null = A.audit_spec_files(s)["summary"]["null"]
    assert (null["unit"], null["n_units"]) == ("trial", 40)


def test_a_unit_that_the_files_do_not_give_for_every_row_is_an_error(tmp_path):
    rows = windows(24)
    bare, whole = write_csv(tmp_path / "bare.csv", without(rows, "trial")), split_of(rows, "trial")

    def audit(split=None, preds=bare, **kw):
        s = spec(preds, **kw)
        if split:
            s["files"]["split"] = write_csv(tmp_path / "s.csv", split)
        return A.audit_spec_files(s)
    for split, why in [(None, "no column 'trial' for trial, and there is no split file to take it from"),
                       (without(whole, "trial"), "and the split file does not have it in every row either"),
                       ([r for r in whole if r["trial"] != "t00"], "one value of it for 20 of 800 predicted rows"),
                       (whole + [{**whole[0], "role": "train", "trial": "t99"}], "one value of it for 1 of 800")]:
        with pytest.raises(A.AuditError, match=why):
            audit(split)
    lines = [json.dumps(r) for r in rows]
    lines[2] = json.dumps(without(rows[2:3], "trial")[0])
    (tmp_path / "part.jsonl").write_text("\n".join(lines))
    with pytest.raises(A.AuditError, match=r"column 'trial' missing \(first at row 3\)"):
        audit(whole, preds=str(tmp_path / "part.jsonl"))
    # what the null does not move whole may be missing: any trial when perm_unit names the unit, or for generated text,
    # and a held-out unit of several labels that the split has
    assert audit(perm_unit="item")["summary"]["null"]["unit"] == "item"
    assert audit(task="generation", metric="wer")["summary"]["null"]["unit"] == "text"
    rec = audit(split_of([{**r, "half": r["fold"] < 2} for r in rows], "half"), held="half", groups=("half",))
    assert rec["summary"]["null"]["unit"] == "item"


def test_false_positives_stay_near_alpha_when_a_trial_has_many_windows():
    rng = np.random.default_rng(0)
    m, hits, swaps, n = A.Metric("accuracy"), 0, 0, 300
    trial = np.repeat(np.arange(30), 8)
    seed = np.full(len(trial), "0", dtype=object)
    for _ in range(n):
        t = obj(rng.integers(0, 2, 30)[trial])
        p, q = obj(rng.integers(0, 2, 30)[trial]), obj(rng.integers(0, 2, 30)[trial])  # a guess per trial
        u = A.Units("trial", list(trial), t)
        hits += A._pvalue(A.pairing_null(m, t, p, seed, 39, rng, unit=u), m(t, p), m) < 0.05
        swaps += A.swap_test(m, t, p, q, seed, 39, rng, pair=u.code)[1] < 0.05
    assert hits / n < 0.10 and swaps / n < 0.10, (hits, swaps)  # by row: about 0.3 each


def test_seeds_of_the_same_items_add_no_evidence(tmp_path):
    """The same predictions given as 1, 3 and 5 seeds: the same p-values for the null, each group and each control."""
    rng = np.random.default_rng(1)
    base = [{"id": i, "y_true": i % 2, "y_pred": i % 2 if i < 56 else 1 - i % 2, "trial": f"t{i}",
             "participant": f"p{i // 2 % 2}"} for i in range(100)]
    guess = [int(v) for v in rng.integers(0, 2, 100)]
    got = []
    for k in (1, 3, 5):
        rows = [{**r, "seed": s} for s in range(k) for r in base]
        noise = [{"id": r["id"], "y_pred": g, "seed": s} for s in range(k) for r, g in zip(base, guess)]
        rec = A.audit_spec_files(spec(write_csv(tmp_path / f"p{k}.csv", rows), groups=("trial", "participant"),
                                      perm_within="none", controls={"noise": write_csv(tmp_path / f"n{k}.csv", noise)}))
        assert rec["n"]["test_items"] == 100 and rec["n"]["seeds"] == k
        got.append((rec["summary"]["null"]["p"], rec["summary"]["controls"]["noise"]["swap_p"],
                    {g: d["p"] for g, d in rec["per_group"].items()}))
    assert got[0] == got[1] == got[2], got


def test_readers_of_one_sentence_get_one_label_together(tmp_path):
    """A decoder that writes one text per sentence, whoever reads it: twelve readers are no more evidence than one."""
    words = "the a cat dog sat ran on in old new red big".split()
    rng = np.random.default_rng(2)
    refs = [" ".join(rng.choice(words, 6)) for _ in range(30)]
    outs = [" ".join(rng.choice(words, 6)) for _ in range(30)]
    ps = []
    for readers in (1, 12):
        rows = [{"id": f"r{r}-{j}", "y_true": refs[j] + (" ." if r == 1 else ""), "y_pred": outs[j], "sentence": f"s{j}",
                 "participant": f"r{r}"} for r in range(readers) for j in range(30)]
        s = spec(write_csv(tmp_path / f"p{readers}.csv", rows), task="generation", metric="rouge1_f", held="sentence",
                 groups=("sentence", "participant"))
        null = A.audit_spec_files(s)["summary"]["null"]
        assert (null["unit"], null["n_units"], null["joint"]) == ("text", 30, readers > 1)
        ps.append(null["p"])
    assert ps[0] == ps[1]


def test_a_reader_keeps_their_own_spelling_of_a_sentence():
    labels = np.array(["a b", "c d", "A b.", "C d."], dtype=object)
    who = np.array(["p1", "p1", "p2", "p2"], dtype=object)
    u = A.Units("text", ["ab", "cd", "ab", "cd"], labels, who)
    seen = {tuple(labels[u.draw(np.random.default_rng(i))]) for i in range(20)}
    assert u.joint and seen == {("a b", "c d", "A b.", "C d."), ("c d", "a b", "C d.", "A b.")}


def test_groups_that_share_no_unit_are_permuted_apart():
    """Trials numbered from 0 in each participant are different trials; labels stay within the participant."""
    who = obj(["p1"] * 4 + ["p2"] * 4)
    trial, t = obj([0, 0, 1, 1] * 2), obj(["a", "a", "b", "b", "c", "c", "d", "d"])
    s = A.with_defaults({"label": "t", "task": "classification", "metric": "accuracy", "held_out_unit": "trial",
                         "groups": {"trial": "trial", "participant": "participant"}})
    (u,) = A.units_of(s, {"trial": trial, "participant": who}, t, obj(range(8)), who)
    assert (u.role, u.n, u.joint, [len(b) for b in u.blocks]) == ("trial", 4, False, [2, 2])
    assert u.words("participant") == "4 trials within participant" and u.arrangements() == 4
    for i in range(10):
        lab = t[u.draw(np.random.default_rng(i))]
        assert set(lab[:4]) == {"a", "b"} and set(lab[4:]) == {"c", "d"} and all(lab[::2] == lab[1::2])


def test_readers_of_different_sentences_exchange_whole_sentences():
    rng = np.random.default_rng(5)
    who, sent = np.nonzero(rng.random((6, 40)) < 0.6)
    labels = obj([f"s{j}" for j in sent])
    u = A.Units("text", sent.tolist(), labels, obj(who), obj([0] * len(who)))
    assert u.joint and not u.steady and len(u.blocks) == 1
    for i in range(20):
        new = labels[u.draw(np.random.default_rng(i))]
        assert all(len(set(new[sent == j])) == 1 for j in set(sent.tolist())) and len(set(new)) == len(set(labels))
    for o in u.shuffles(rng):
        assert sorted(o) == list(range(len(who))) and np.array_equal(who[o], who), "within each reader"
    everyone = A.Units("text", list(range(5)) * 3, obj(list("abcde") * 3), obj([r for r in range(3) for _ in range(5)]))
    assert everyone.steady and everyone.joint


def one_name(design):
    """Data in which units differ in rows or readers, and a decoder that gives one output whatever the input."""
    rng = np.random.default_rng(8)
    seed = who = None
    if design == "long trials are a":
        unit = np.repeat(np.arange(40), [30] * 20 + [10] * 20)
        t, p, metric = np.where(unit < 20, "a", "b"), "a", "accuracy"
    elif design == "mostly silence":  # each trial holds both labels
        unit = np.repeat(np.arange(10), 100)
        t, p, metric = np.tile(["silence"] * 90 + ["speech"] * 10, 10), "silence", "accuracy"
    elif design == "a common word":
        unit = np.array([0] * 60 + [1 + i // 5 for i in range(140)])
        t, p, metric = np.array([f"word{u}" for u in unit]), "word0", "bleu1"
    else:  # readers lack a tenth of the sentences
        who, unit = np.nonzero(rng.random((12, 40)) < 0.9)
        refs = [" ".join(rng.choice("the a cat dog sat ran on in old".split(), rng.integers(3, 12))) for _ in range(40)]
        t, p, metric = np.array([refs[j] for j in unit]), "the cat sat on", "bleu1"
    t, seed = obj(t), obj([0] * len(t))
    parts = t.tolist() if design == "mostly silence" else None
    u = A.Units("trial", unit.tolist(), t, None if who is None else obj(who), seed, parts=parts)
    return A.Metric(metric), t, obj([p] * len(t)), seed, u


@pytest.mark.parametrize("design", ["long trials are a", "mostly silence", "a common word", "readers"])
def test_one_output_for_every_input_is_at_its_null(design):
    """The labels of a draw are more or less common than those of y_true. That is no evidence for the decoder."""
    m, t, p, seed, u = one_name(design)
    rng = np.random.default_rng(9)
    raw = [m(t[u.draw(rng)], p) for _ in range(99)]
    got = A.null_test(m, t, p, seed, 99, rng, m(t, p), None, [u])
    assert not u.steady and np.ptp(raw) > 0.001 and np.ptp(got["null"]) < 1e-12 and got["p"] == 1.0


@pytest.mark.parametrize("metric,folds", [("accuracy", ["a" * 10, "a" * 6 + "b" * 24, "a" * 6 + "b" * 24]),
                                          ("balanced_accuracy", ["a" * 10] * 4 + ["b" * 10])])
def test_one_output_for_every_input_is_at_its_null_when_folds_are_averaged(metric, folds, tmp_path):
    """The folds hold the classes in different shares, and labels move between folds."""
    rows = [{"id": f"{f}-{i}", "fold": f, "y_true": c, "y_pred": "a"} for f, cs in enumerate(folds) for i, c in enumerate(cs)]
    s = spec(write_csv(tmp_path / "p.csv", rows), metric=metric, held="item", groups=(), aggregate={"per_fold": True})
    null = A.audit_spec_files(s)["summary"]["null"]
    assert null["chance_corrected"] and null["p"] == 1.0 and null["sd"] < 1e-12
    s["aggregate"] = None
    assert not A.audit_spec_files(s)["summary"]["null"]["chance_corrected"], "pooled, the shares cannot change"


def test_each_trial_counted_once(tmp_path):
    """Ten long trials of one class, thirty short ones of the other, and one guess per trial: the ten decide the score."""
    guess = ["a"] * 10 + ["ab"[k % 2] for k in range(30)]
    rows = [{"id": f"{t}-{w}", "trial": f"t{t}", "y_true": "a" if t < 10 else "b", "y_pred": guess[t]}
            for t in range(40) for w in range(30 if t < 10 else 10)]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "p.csv", rows)))
    null = rec["summary"]["null"]
    m, t, p = A.Metric("accuracy"), obj([r["y_true"] for r in rows]), obj([r["y_pred"] for r in rows])
    u, seed = A.Units("trial", [r["trial"] for r in rows], t), obj([0] * len(rows))
    assert A.each_unit_once(m, u, seed)(t, p) == pytest.approx(25 / 40) and m(t, p) == 0.75
    assert A.each_unit_once(A.Metric("balanced_accuracy"), u, seed)(t, p) == pytest.approx(0.75)
    assert null["p"] >= null["p_each_unit_once"] > 0 and "each trial counted once" in check(rec, "permutation_null")["reason"]
    even = A.Units("trial", [i // 4 for i in range(40)], obj([i // 4 % 2 for i in range(40)]))
    assert A.each_unit_once(m, even, seed[:40]) is None and A.each_unit_once(A.Metric("wer"), u, seed) is None


def test_an_honest_decoder_passes_whoever_read_what():
    """Twenty targets that all of twelve people read, forty fillers that six read each: 80% of the items right."""
    rng, m = np.random.default_rng(12), A.Metric("accuracy")
    who, item = np.nonzero(np.concatenate([np.ones((12, 20)), np.arange(12)[:, None] % 2 == np.arange(40) % 2], axis=1))
    y, right = np.arange(60) < 20, rng.permutation(60) < 48
    t, p, seed = obj(y[item]), obj(np.where(right, y, ~y)[item]), obj([0] * len(item))
    u = A.Units("item", item.tolist(), t, obj(who), seed)
    assert not u.steady and A.null_test(m, t, p, seed, 199, rng, m(t, p), None, [u])["p"] == 0.005


def test_seeds_that_test_different_samples_of_the_items_are_not_independent(tmp_path):
    """One output per item, right on 56 of 100. Each of 50 seeds tests 20 of them: still the evidence of 100 items."""
    rng = np.random.default_rng(6)
    y, right = rng.integers(0, 2, 100), rng.permutation(100) < 56
    rows = [{"id": int(i), "seed": s, "y_true": int(y[i]), "y_pred": int(y[i] if right[i] else 1 - y[i])}
            for s in range(50) for i in rng.choice(100, 20, replace=False)]
    null = A.audit_spec_files(spec(write_csv(tmp_path / "p.csv", rows), held="item", groups=(), n_perm=499))["summary"]["null"]
    assert null["chance_corrected"] and null["sd"] > 0.04 and null["p"] > 0.02, null  # by row: sd 0.016


def test_one_shared_unit_does_not_mix_two_participants_labels(tmp_path):
    """The decoder only knows who the participant is. Each has a common class, and they share one stimulus."""
    rows = [{"id": f"p1-{k}", "stimulus": f"s{k}", "participant": "p1", "y_true": "a" if k < 19 else "b", "y_pred": "a"}
            for k in range(20)]
    rows += [{"id": f"p2-{k}", "stimulus": f"s{k}", "participant": "p2", "y_true": "b" if k < 38 else "a", "y_pred": "b"}
             for k in range(19, 39)]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "p.csv", rows), held="stimulus", groups=("stimulus", "participant")))
    assert rec["summary"]["real"]["value"] == 0.95 and rec["summary"]["null"]["p"] == 1.0
    assert check(rec, "permutation_null")["status"] == "fail"


def test_seeds_with_items_of_their_own_are_permuted_apart(tmp_path):
    rows = [{"id": i, "seed": i // 50, "y_true": "ab"[(i % 50 < 5) ^ (i // 50)], "y_pred": "ab"[i // 50]} for i in range(100)]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "p.csv", rows), held="item", groups=()))
    assert rec["summary"]["real"]["value"] == 0.9 and rec["summary"]["null"]["p"] == 1.0


def test_one_odd_window_does_not_make_every_window_a_unit(tmp_path):
    rows = windows(24)
    rows[0]["y_true"] = "b"  # a trial with two labels: they can only change places with each other
    noise = [{"id": r["id"], "y_pred": "ab"[int(r["trial"][1:]) // 2 % 2]} for r in rows]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "p.csv", rows), n_perm=999,
                                  controls={"noise": write_csv(tmp_path / "n.csv", noise)}))
    null = rec["summary"]["null"]
    assert (null["unit"], null["n_units"]) == ("trial", 40) and 0.08 < null["p"] < 0.3
    assert rec["summary"]["controls"]["noise"]["swap_p"] > 0.05


def test_the_labels_of_one_trial_move_together(tmp_path):
    """Half of every trial is a, half b, and 25 of 40 trials are right as a whole: a coin does that 7.7% of the time."""
    rows = [{"id": f"{t}-{w}", "trial": f"t{t}", "y_true": "ab"[w % 2], "y_pred": "ab"[(w + (t >= 25)) % 2]}
            for t in range(40) for w in range(10)]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "p.csv", rows), n_perm=1999))
    null = rec["summary"]["null"]
    assert (null["unit"], null["n_units"]) == ("trial", 40) and null["p"] == pytest.approx(0.077, abs=0.02)
    # ten labels in every trial, and a random step around them: right in one of ten trials, 7 of 40 with p = 0.10
    ten = [{"id": f"{t}-{w}", "trial": f"t{t}", "y_true": f"k{w}", "y_pred": f"k{(w + (0 if t < 7 else 1 + t % 9)) % 10}"}
           for t in range(40) for w in range(10)]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "k.csv", ten), n_perm=1999))
    assert rec["summary"]["null"]["p"] == pytest.approx(0.10, abs=0.025)
    # four trials of two labels can be right or wrong in 16 ways
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "f.csv", [r for r in rows if r["trial"] in ("t0", "t1", "t2", "t3")])))
    assert rec["summary"]["null"]["arrangements"] == 16 and check(rec, "permutation_null")["status"] == "skipped"


def test_words_that_every_trial_holds_cross_the_trials(tmp_path):
    """Eight trials of the same 50 words, held out by word. The words are units, and so are the trials."""
    ret = {"task": "retrieval", "metric": "top_k", "retrieval": {"candidates": 4, "top_k": 1}, "held": "word",
           "groups": ("word", "trial")}
    rows = [{"id": f"{t}-{w}", "rank": 1 if t < 4 else 2, "word": f"w{w}", "trial": t, "y_true": f"w{w}"}
            for t in range(8) for w in range(50)]
    for unit in (None, "trial"):
        rec = A.audit_spec_files(spec(write_csv(tmp_path / "r.csv", rows), perm_unit=unit, **ret))
        assert check(rec, "retrieval_chance")["status"] == "fail", "half of the trials are hits, every word in 4 of 8"
    # a control: real hits 41 of 80 trials, the control 39, and every candidate gains two
    real, ctrl = ([{"id": f"{t}-{w}", "rank": 1 if t < k else 2, "word": f"w{w}", "trial": t, "y_true": f"w{w}"}
                   for t in range(80) for w in range(10)] for k in (41, 39))
    s = spec(write_csv(tmp_path / "a.csv", real), controls={"noise": write_csv(tmp_path / "b.csv", ctrl)}, **ret)
    assert A.audit_spec_files(s)["summary"]["controls"]["noise"]["swap_p"] > 0.1
    # classification of the same design: a guess per trial is right on every word of it, or on none
    rows = [{"id": f"{t}-{w}", "word": f"w{w}", "trial": t, "y_true": "ab"[w % 2], "y_pred": "ab"[(w + (t >= 25)) % 2]}
            for t in range(40) for w in range(10)]
    rec = A.audit_spec_files(spec(write_csv(tmp_path / "c.csv", rows), held="word", groups=("word", "trial"), n_perm=1999))
    assert rec["summary"]["null"]["p"] > 0.05 and rec["summary"]["null"]["unit"] == "trial"  # by word alone: 1 in 252
    assert (rec["thresholds"]["perm_unit"], rec["thresholds"]["n_perm_units"]) == ("word+trial", 10)


@pytest.mark.parametrize("design", ["readers", "seeds", "labels", "lengths", "few long trials"])
def test_a_decoder_at_chance_passes_about_as_often_as_alpha(design):
    """Data in which rows are right or wrong together: readers and seeds that share a part of the items (the readers know
    which class is common among theirs), trials with several labels, and trials that are longer in one class, whose
    decoder names that class more often."""
    rng, m, hits, n = np.random.default_rng(11), A.Metric("accuracy"), 0, 200
    for _ in range(n):
        if design == "labels":
            trial = np.repeat(np.arange(30), 8)
            t = np.tile([0, 0, 0, 0, 1, 1, 1, 1], 30)
            p = np.where(rng.integers(0, 2, 30)[trial] == 1, t, 1 - t)
            u = A.Units("trial", trial.tolist(), obj(t), parts=t.tolist())
            seed = obj([0] * len(t))
        elif design in ("lengths", "few long trials"):
            n_a, long = (20, 14) if design == "lengths" else (10, 30)
            trial = np.repeat(np.arange(40), [long] * n_a + [10] * (40 - n_a))
            t, p = (trial >= n_a).astype(int), (rng.random(40) < 0.2).astype(int)[trial]
            seed = obj([0] * len(t))
            u = A.Units("trial", trial.tolist(), obj(t), None, seed)
        else:
            k, share = (12, 0.3) if design == "readers" else (20, 0.2)
            g, item = np.nonzero(rng.random((k, 60)) < share)
            t, p = rng.integers(0, 2, 60)[item], rng.integers(0, 2, 60)[item]
            readers = design == "readers"
            if readers:
                common = np.array([np.mean(t[g == r]) > 0.5 for r in range(k)]).astype(int)
                p = np.where(rng.integers(0, 2, len(t)) == 1, common[g], p)
            seed = obj([0] * len(t)) if readers else obj(g)
            u = A.Units("item", item.tolist(), obj(t), obj(g) if readers else None, seed)
        t, p = obj(t), obj(p)
        hits += A.null_test(m, t, p, seed, 59, rng, A._value(m, t, p, seed)[0], None, [u])["p"] < 0.05
    assert hits / n < 0.09, hits


def test_trials_numbered_anew_in_each_participant_are_different_trials():
    who, trial = obj([f"p{i // 4}" for i in range(80)]), obj([i % 4 for i in range(80)])
    s = A.with_defaults({"label": "t", "task": "classification", "metric": "accuracy", "held_out_unit": "trial",
                         "perm_within": "none", "groups": {"trial": "trial", "participant": "participant"}})
    for labels in (obj([i % 2 for i in range(80)]), obj([i % 4 // 2 for i in range(80)])):
        (u,) = A.units_of(s, {"trial": trial, "participant": who}, labels, obj(range(80)), None)
        assert (u.role, u.n) == ("trial", 80)


def test_which_unit_is_chosen():
    ids, two = obj(range(8)), obj([0, 0, 0, 0, 1, 1, 1, 1])
    trial, t = obj([0, 0, 1, 1, 2, 2, 3, 3]), obj("aabbaabb")

    def role(held, labels=t, task="classification", metric="accuracy", need=True, **kw):
        s = A.with_defaults({"label": "t", "task": task, "metric": metric, "held_out_unit": held,
                             "groups": {"session": "session", "trial": "trial"}, **kw})
        got = [(u.role, u.n) for u in A.units_of(s, {"session": two, "trial": trial}, labels, ids, None, need_labels=need)]
        return got[0] if len(got) == 1 else got
    assert role("trial") == ("trial", 4)
    assert role("session") == ("trial", 4)  # a session holds both labels, its trials one each
    assert role("item") == ("trial", 4)
    assert role("trial", obj("abababab")) == ("trial", 4) == role("trial", obj("aabbaaab"))  # trials of two labels
    assert role("session", perm_unit="item") == ("item", 8)
    with pytest.raises(A.AuditError, match="some sessions hold several labels"):
        role("session", perm_unit="session")
    with pytest.raises(A.AuditError, match="no such column"):
        role("session", perm_unit="block")
    assert role("session", obj(["x y", "X y.", "z", "z"] * 2), "generation", "wer") == ("text", 2)
    ret = {"task": "retrieval", "metric": "top_k", "need": False, "retrieval": {"candidates": 9, "top_k": 1}}
    assert role("session", None, **ret) == ("trial", 4)
    assert role("session", obj("ppqqrrpp"), **ret) == ("candidate", 3)  # each trial lies in one candidate
    assert role("session", obj("pqrstuvw"), **ret) == ("trial", 4)  # each candidate lies in one trial
    assert role("session", obj("pqpqpqrs"), **ret) == [("trial", 4), ("candidate", 4)]


@pytest.mark.parametrize("one, other", [("\u0915\u093e", "\u0915\u0940"),  # Hindi, two vowel signs
                                        ("\u0e44\u0e21\u0e48", "\u0e44\u0e21\u0e49"),  # Thai, two tone marks
                                        ("\u0995\u09bf", "\u0995\u09c7")])  # Bengali, two vowel signs
def test_reference_texts_that_differ_in_a_mark_are_two_units(one, other):
    s = spec("p.csv", task="generation", metric="wer")

    def texts(*labels):
        return A.units_of(s, {}, obj(labels), obj(range(len(labels))), None)[0].n
    assert texts(one, other, f"{one}.", f"{other} !") == 2
    assert texts("caf\u00e9", "Cafe\u0301", "cafe", "CAFE?") == 2  # an accent, written in two ways
    assert texts("...", "?", "a b", "A-b") == 3  # a text without a letter is itself


def pairing_null_before(metric, t, p, seed, n_perm, rng, within=None, cells=None):
    """The null as it was before units, for data with one row per unit and one seed."""
    keys = seed if within is None else np.array([f"{s}\x00{g}" for s, g in zip(seed, within)], dtype=object)
    order = np.argsort(keys, kind="stable")
    _, starts = np.unique(keys[order], return_index=True)
    blocks = [b for b in np.split(order, starts[1:]) if len(b) > 1]
    null = np.empty(n_perm)
    for i in range(n_perm):
        tp = t.copy()
        for b in blocks:
            tp[b] = t[rng.permutation(b)]
        null[i] = A._value(metric, tp, p, seed, cells)[0]
    return null


@pytest.mark.parametrize("grouped", [False, True])
def test_with_one_row_per_unit_the_null_is_the_one_before(grouped):
    rng = np.random.default_rng(3)
    t, p = obj(rng.integers(0, 4, 90)), obj(rng.integers(0, 4, 90))
    seed = np.full(90, "0", dtype=object)
    who = obj([f"p{i % 3}" for i in range(90)]) if grouped else None
    m = A.Metric("balanced_accuracy")
    old = pairing_null_before(m, t, p, seed, 50, np.random.default_rng(7), who)
    u = A.Units("item", list(range(90)), t, who)
    assert np.array_equal(old, A.pairing_null(m, t, p, seed, 50, np.random.default_rng(7), unit=u))
    assert np.array_equal(old, A.pairing_null(m, t, p, seed, 50, np.random.default_rng(7), who))
    q = obj(rng.integers(0, 4, 90))
    assert (A.swap_test(m, t, p, q, seed, 50, np.random.default_rng(8))
            == A.swap_test(m, t, p, q, seed, 50, np.random.default_rng(8), pair=u.code))


def test_a_draw_that_ties_with_the_score_counts():
    m = A.Metric("accuracy")
    obs = 0.1 + 0.2  # 0.30000000000000004
    assert A._pvalue([0.3, 0.1, 0.1], obs, m) == 0.5
    assert A._pvalue([obs, 0.9, 0.9], 0.3, A.Metric("wer")) == 0.5


def test_a_null_that_cannot_reach_alpha_is_incomplete_not_a_failure(tmp_path):
    rows = [{"id": i, "y_true": "ab"[i % 2], "y_pred": "ab"[i % 2], "fold": i % 2, "trial": f"t{i}",
             "session": "xy"[i % 2]} for i in range(12)]
    noise = write_csv(tmp_path / "n.csv", [{"id": i, "y_pred": "ba"[i % 2]} for i in range(12)])
    s = spec(write_csv(tmp_path / "p.csv", rows), groups=("trial", "session"), perm_within="session",
             controls={"noise": noise})
    s["files"]["split_from_folds"] = True
    rec = A.audit_spec_files(s)  # each session has one label, so nothing can be exchanged within it
    c = check(rec, "permutation_null")
    assert c["status"] == "skipped" and "can be arranged in only 1 way," in c["reason"], c
    assert rec["verdict"] == "incomplete" and rec["summary"]["null"]["arrangements"] == 1
    rec = A.audit_spec_files({**s, "perm_within": None})
    assert check(rec, "permutation_null")["status"] == "pass" and rec["verdict"] == "pass"
    few = [r for r in rows if r["id"] < 4]
    s = spec(write_csv(tmp_path / "few.csv", few), groups=("trial", "session"), controls={"noise": noise})
    c = check(A.audit_spec_files(s), "control_noise")  # 2^4 swaps: 1/16 is not below 0.05
    assert c["status"] == "skipped" and "4 trials can be swapped in only 16 ways" in c["reason"], c


def test_draws_too_few_for_alpha_are_an_error():
    base = {"label": "t", "task": "classification", "metric": "accuracy", "held_out_unit": "item"}
    with pytest.raises(A.AuditError, match=r"n_perm = 19: the smallest p it can give is 1/20"):
        A.with_defaults({**base, "n_perm": 19})
    A.with_defaults({**base, "n_perm": 20})
    with pytest.raises(A.AuditError, match=r"model.n_refit = 5: .* 1/6"):
        A.with_defaults({**base, "model": {"n_refit": 5}})
    A.with_defaults({**base, "model": {"n_refit": 0}})
    A.with_defaults({**base, "n_perm": 999, "alpha": 0.002})  # files mode: the refits' default is not checked


def test_a_control_is_called_out_only_when_it_beats_its_own_null(tmp_path):
    """The real decoder names one class, so its null is one value; a coin that lands a little higher is still a coin."""
    y = ["a", "b"] * 30
    rows = [{"id": i, "y_true": v, "y_pred": "a", "trial": f"t{i}"} for i, v in enumerate(y)]
    coin = [{"id": i, "y_pred": v if i % 9 < 5 else "ab"[v == "a"]} for i, v in enumerate(y)]
    copy = [{"id": i, "y_pred": v} for i, v in enumerate(y)]
    s = spec(write_csv(tmp_path / "p.csv", rows),
             controls={"noise": write_csv(tmp_path / "c.csv", coin), "zero": write_csv(tmp_path / "z.csv", copy),
                       "peripheral_only": write_csv(tmp_path / "e.csv", copy)})
    rec = A.audit_spec_files(s)
    ctl = rec["summary"]["controls"]
    assert ctl["noise"]["value"] > rec["summary"]["null"]["q95"] and not ctl["noise"]["beyond_null"], ctl["noise"]
    assert "beyond" not in check(rec, "control_noise")["reason"]
    assert ctl["zero"]["beyond_null"] and "scores without neural signal" in check(rec, "control_zero")["reason"]
    # eye channels are a signal of their own: beyond the null, but not "without neural signal"
    assert ctl["peripheral_only"]["beyond_null"]
    assert check(rec, "control_peripheral_only")["reason"].endswith("beyond its own pairing null (p = 0.005)")


def test_retrieval_hits_of_one_trial_are_not_independent(tmp_path):
    """Top-1 of 4 in every window of 4 of 8 trials: 50% against 25% is no evidence with 8 trials, whatever the windows."""
    rows = [{"id": f"{t}-{w}", "rank": 1 if t < 4 else 2, "trial": f"t{t}"} for t in range(8) for w in range(50)]
    s = spec(write_csv(tmp_path / "r.csv", rows), task="retrieval", metric="top_k",
             retrieval={"candidates": 4, "top_k": 1})
    rec = A.audit_spec_files(s)
    c = check(rec, "retrieval_chance")
    assert rec["summary"]["binomial_p_per_seed"]["0"] < 1e-20 and 0.1 < rec["summary"]["unit_p_per_seed"]["0"] < 0.2
    assert c["status"] == "fail" and "t-test over 8 trials" in c["reason"], c
    one = [{**r, "trial": r["id"]} for r in rows]
    rec = A.audit_spec_files({**s, "files": {"predictions": write_csv(tmp_path / "one.csv", one)}})
    assert check(rec, "retrieval_chance")["status"] == "pass" and "unit_p_per_seed" not in rec["summary"]
    # the true candidate given too: it says which rows share one, and the trial still counts
    for of, words in ((lambda r: r["id"], "a t-test over 8 trials,"),
                      (lambda r: r["id"][2:], "a t-test over 8 trials and over 50 true candidates,")):
        both = write_csv(tmp_path / "both.csv", [{**r, "y_true": of(r)} for r in rows])
        for unit in (None, "trial"):
            c = check(A.audit_spec_files({**s, "files": {"predictions": both}, "perm_unit": unit}), "retrieval_chance")
            assert c["status"] == "fail" and (words if unit is None else "over 8 trials,") in c["reason"], c
    few = [{**r, "rank": 1} for r in rows if r["trial"] < "t4"]  # every rank a hit, but only four trials
    rec = A.audit_spec_files({**s, "files": {"predictions": write_csv(tmp_path / "few.csv", few)}})
    c = check(rec, "retrieval_chance")
    assert c["status"] == "skipped" and c["reason"].startswith("4 trials cannot give p < 0.05"), c


def test_a_high_chance_level_needs_more_trials(tmp_path):
    """Top-4 of 5 in every window of 6 trials: six trials that are hits as a whole happen in 26% of the cases."""
    rows = [{"id": f"{t}-{w}", "rank": 1, "trial": f"t{t}"} for t in range(6) for w in range(10)]
    s = spec(write_csv(tmp_path / "r.csv", rows), task="retrieval", metric="top_k", retrieval={"candidates": 5, "top_k": 4})
    rec = A.audit_spec_files(s)
    assert rec["summary"]["unit_p_per_seed"]["0"] == pytest.approx(0.8 ** 6)
    assert check(rec, "retrieval_chance")["status"] == "skipped"
    assert A._whole_units_sf(3, [1, 2, 1], 0.5) == 0.375  # the unit of two and at least one of the others: 1/2 x 3/4
    # one large trial and five small ones, every rank a hit: the trials cannot show more, so nothing failed
    rows = [{"id": f"{t}-{w}", "rank": 1, "trial": f"t{t}"} for t in range(6) for w in range(100 if t == 5 else 1)]
    s = {**s, "files": {"predictions": write_csv(tmp_path / "u.csv", rows)}, "retrieval": {"candidates": 4, "top_k": 1}}
    assert check(A.audit_spec_files(s), "retrieval_chance")["status"] == "skipped"
    # 100 trials with 17 of 20 hits each: strong evidence, unless trials are hits as a whole. The file cannot tell which
    rows = [{"id": f"{t}-{w}", "rank": 1 if w < 17 else 5, "trial": f"t{t}"} for t in range(100) for w in range(20)]
    s = {**s, "files": {"predictions": write_csv(tmp_path / "h.csv", rows)}, "retrieval": {"candidates": 5, "top_k": 4}}
    c = check(A.audit_spec_files(s), "retrieval_chance")
    assert c["status"] == "skipped" and "chance is above 1/2" in c["reason"] and "p is 0.129" in c["reason"], c


def test_the_refit_null_moves_whole_trials(tmp_path):
    rng = np.random.default_rng(4)
    trial = np.repeat(np.arange(20), 5)
    y, X, fits = (trial % 2).astype(int), rng.standard_normal((100, 3)), []

    def dec(Xtr, ytr, Xte):
        fits.append((Xtr.copy(), ytr.copy()))
        return np.zeros(len(Xte), dtype=int)
    s = A.with_defaults({"label": "m", "task": "classification", "metric": "accuracy", "held_out_unit": "trial",
                         "n_perm": 99, "groups": {"trial": "trial"}, "model": {"n_refit": 20, "n_folds": 4, "controls": []}})
    rec = M.audit_model(dec, X, y, {"trial": trial}, s, tmp_path / "raw")
    row_of = {x.tobytes(): i for i, x in enumerate(X)}
    moved = 0
    for Xtr, ytr in fits:
        of = trial[[row_of[x.tobytes()] for x in Xtr]]
        assert all(len(set(ytr[of == k])) == 1 for k in set(of)), "a trial's windows keep one label"
        moved += any(ytr[of == k][0] != k % 2 for k in set(of))
    assert moved > 60 and (rec["model"]["refit_null"]["unit"], rec["model"]["refit_null"]["n_units"]) == ("trial", 20)


# ----------------------------------------------------------------------------- the split
def test_predictions_the_split_does_not_cover(tmp_path):
    rows = [{"id": i, "y_true": i % 2, "y_pred": i % 2, "fold": 0, "trial": f"t{i}"} for i in range(40)]
    preds = write_csv(tmp_path / "p.csv", rows)

    def audit(split, **kw):
        s = spec(kw.get("preds", preds))
        s["files"]["split"] = write_csv(tmp_path / "s.csv", split)
        c = check(A.audit_spec_files(s), "split_leakage")
        return c["status"], c["reason"]
    test = [{"id": i, "fold": 0, "role": "test", "trial": f"t{i}"} for i in range(40)]
    train = [{"id": i, "fold": 0, "role": "train", "trial": f"t{i}"} for i in range(40, 100)]
    assert audit(test + train)[0] == "pass"
    # the predicted items are the training items
    st, why = audit([{**r, "role": "train"} for r in test] + [{**r, "role": "test"} for r in train])
    assert st == "fail" and why.startswith("40 predicted items are training items of the split"), why
    # a test item of fold 1, predicted by the model of fold 0, which trained on it
    both = test[1:] + train + [{"id": 0, "fold": 0, "role": "train", "trial": "t0"}]
    both += [{"id": 0, "fold": 1, "role": "test", "trial": "t0"}, {"id": 99, "fold": 1, "role": "train", "trial": "t99"}]
    assert audit(both)[0] == "fail"
    named = write_csv(tmp_path / "named.csv", [{**r, "fold": "p1-0"} for r in rows])  # folds named another way
    assert audit(both, preds=named)[0] == "pass"
    with pytest.raises(A.AuditError, match="60 rows have no trial .first at row 41."):
        audit(test + [{**r, "trial": ""} for r in train])
    st, why = audit(test[:30] + train)
    assert st == "skipped" and why.startswith("10 predicted items are not in the split file"), why
    st, why = audit(test)
    assert st == "skipped" and "1 of 1 folds have no training rows" in why, why


def test_each_seed_has_its_own_folds(tmp_path):
    rows = windows(40, n_trials=10, n_win=5)
    grouped = [{**r, "seed": 0} for r in rows]
    spread = [{**r, "seed": 1, "fold": i % 5} for i, r in enumerate(rows)]  # a trial's windows in every fold
    s = spec(write_csv(tmp_path / "p.csv", grouped + spread))
    s["files"]["split_from_folds"] = True
    c = check(A.audit_spec_files(s), "split_leakage")
    assert c["status"] == "fail" and "(5 of 10 folds)" in c["reason"], c
    s["files"]["predictions"] = write_csv(tmp_path / "q.csv", grouped + [{**r, "seed": 1} for r in rows])
    c = check(A.audit_spec_files(s), "split_leakage")
    assert c["status"] == "pass" and "(5 folds)" in c["reason"], c


def test_generated_text_without_targets_in_the_split_says_so(tmp_path):
    rows = [{"id": i, "y_true": f"w{i} x", "y_pred": f"w{i} x", "trial": f"t{i}"} for i in range(8)]
    s = spec(write_csv(tmp_path / "p.csv", rows), task="generation", metric="wer")
    s["files"]["split"] = write_csv(tmp_path / "s.csv", [{"id": i, "fold": 0, "role": "test" if i < 8 else "train",
                                                          "trial": f"t{i}"} for i in range(16)])
    c = check(A.audit_spec_files(s), "sentence_overlap")
    assert c["status"] == "skipped" and not c["required"] and "no y_true column" in c["reason"]


# ----------------------------------------------------------------------------- inputs
def table(tmp_path, text, name="t.csv", **kw):
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode())
    return A.Table(p, spec(str(p), **kw), "real")


def test_files_that_would_be_read_wrong_are_errors(tmp_path):
    ok = "id,y_true,y_pred,trial\n1,a,a,t1\n2,b,a,t2\n"
    assert table(tmp_path, "\ufeff" + ok).n == 2  # a byte-order mark
    assert table(tmp_path, ok.replace("t1\n", "t1,\n")).n == 2  # an empty cell too many holds nothing
    for text, why in [(ok.replace("1,a,a,t1", "1,a,a"), r":2: 3 cells, but the header has 4"),
                      (ok.replace("2,b,a,t2", "2,b,a,t2,x"), r":3: 5 cells, but the header has 4"),
                      (ok.replace("2,b,a", "2,,a"), r"1 rows have no y_true \(first at row 2\)"),
                      (ok.replace(",t2", ","), r"1 rows have no trial \(first at row 2\)"),
                      (ok.replace("2,b", "1,b"), r"not unique: 1 occur more than once \(first: seed 0, id 1\)"),
                      (ok.encode("utf-8").replace(b"t2", b"\xff"), "not UTF-8 text"),
                      ("id,y_true,y_pred,trial,seed\n1,a,a,t1,0\n1,b,a,t1,1\n", "id 1 has a different y_true in another seed")]:
        with pytest.raises(A.AuditError, match=why):
            table(tmp_path, text)
    with pytest.raises(A.AuditError, match="not a JSON object"):
        table(tmp_path, "[1, 2]\n", name="t.jsonl")


def test_ranks_are_whole_and_within_the_candidates(tmp_path):
    kw = {"task": "retrieval", "metric": "top_k", "held": "item", "groups": (), "retrieval": {"candidates": 5, "top_k": 1}}
    assert table(tmp_path, "id,rank\n1,1\n2,5.0\n", **kw).rank.tolist() == [1, 5]
    for bad, why in [("1.5", r"row 2 has '1.5'"), ("nan", "integer ranks"), ("inf", "integer ranks"), ("0", "start at 1"),
                     ("6", "rank 6 is beyond the 5 candidates")]:
        with pytest.raises(A.AuditError, match=why):
            table(tmp_path, f"id,rank\n1,1\n2,{bad}\n", **kw)


def test_labels_written_in_two_ways_are_an_error_not_a_score_of_zero(tmp_path):
    def audit(pred, ctrl=None, true=lambda i: i % 2):
        rows = [{"id": i, "y_true": true(i), "y_pred": pred(i), "trial": f"t{i}"} for i in range(20)]
        s = spec(write_csv(tmp_path / "p.csv", rows))
        if ctrl:
            s["controls"] = {"zero": write_csv(tmp_path / "z.csv", [{"id": i, "y_pred": ctrl(i)} for i in range(20)])}
        return A.audit_spec_files(s)
    with pytest.raises(A.AuditError, match="the same labels are written in two ways, '0.0', '1.0' as predictions"):
        audit(lambda i: float(i % 2))
    with pytest.raises(A.AuditError, match=r"no predicted label \('left', 'right'\) is among the labels of y_true"):
        audit(lambda i: ["left", "right"][i % 2])
    with pytest.raises(A.AuditError, match="every prediction is empty"):
        audit(lambda i: "")
    with pytest.raises(A.AuditError, match="z.csv: the same labels are written in two ways"):
        audit(lambda i: i % 2, lambda i: 0.0)
    with pytest.raises(A.AuditError, match="z.csv: no predicted label"):
        audit(lambda i: i % 2, lambda i: "ab"[i % 2])
    # a control that always names a class this test set lacks is a control at zero, not a mistake
    assert audit(lambda i: i % 2, lambda i: 7)["summary"]["controls"]["zero"]["value"] == 0.0
    rec = audit(lambda i: i % 2 if i else "")
    c = check(rec, "missing_predictions")
    assert (c["status"], c["required"]) == ("warn", False) and c["reason"].startswith("1 of 20 rows have no prediction")
    assert rec["summary"]["real"]["value"] == 0.95


def test_rouge_reads_latin_letters_only(tmp_path):
    rows = [{"id": i, "y_true": f"你好世界{chr(0x4e00 + i)}", "y_pred": f"你好世界{chr(0x4e00 + i)}", "trial": f"t{i}"}
            for i in range(10)]
    preds = write_csv(tmp_path / "p.csv", rows)
    with pytest.raises(A.AuditError, match="10 of 10 reference texts have none: use cer"):
        A.audit_spec_files(spec(preds, task="generation", metric="rouge1_f"))
    rec = A.audit_spec_files(spec(preds, task="generation", metric="cer"))
    tm = rec["summary"]["text_metrics"]["real"]
    assert tm["rouge1_f"] is None and tm["wer"] == 0.0 and check(rec, "permutation_null")["status"] == "pass"


def model_spec(**model):
    return A.with_defaults({"label": "m", "task": "classification", "metric": "accuracy", "held_out_unit": "trial",
                            "n_perm": 99, "groups": {"trial": "trial"}, "model": {"n_refit": 0, "n_folds": 4, **model}})


def test_what_fit_predict_returns(tmp_path):
    y = np.arange(40) % 2
    X, g = np.stack([y, 1 - y], 1).astype(float), {"trial": np.arange(40)}
    rec = M.audit_model(lambda a, b, c: c[:, 0].astype(float), X, y, g, model_spec(controls=[]), tmp_path / "f")
    assert rec["summary"]["real"]["value"] == 1.0, "1.0 is the label 1 when y holds integers"
    with pytest.raises(A.AuditError, match=r"shape \(10, 2\) for 10 test rows .* not probabilities"):
        M.audit_model(lambda a, b, c: c, X, y, g, model_spec(controls=[]), tmp_path / "p")


def test_a_control_the_decoder_cannot_take_leaves_the_audit_incomplete(tmp_path):
    y = np.arange(40) % 2
    X, g = np.stack([y, 1 - y], 1).astype(float), {"trial": np.arange(40)}

    def dec(a, b, c):
        if not c.any():
            raise ValueError("singular")
        return (c[:, 0] > 0.5).astype(int)
    rec = M.audit_model(dec, X, y, g, model_spec(controls=["noise", "zero"]), tmp_path / "a")
    c = check(rec, "control_zero")
    assert c["status"] == "skipped" and "leave zero out of [model] controls" in c["reason"]
    assert rec["verdict"] == ("incomplete" if check(rec, "control_noise")["status"] == "pass" else "flagged")


# ----------------------------------------------------------------------------- records and the entry point
def test_two_audits_in_one_second_write_two_records(tmp_path, monkeypatch):
    import synaptext.records as R
    monkeypatch.setattr(R, "new_run_id", lambda tag: f"20260101T000000Z-{tag}")
    s = spec(write_csv(tmp_path / "p.csv", windows(8, n_trials=8, n_win=1)))
    got = [A.run_spec(dict(s), tmp_path / "out") for _ in range(3)]
    assert [p.name for p, _ in got] == [f"20260101T000000Z-audit{x}.json" for x in ("", "-2", "-3")]
    assert [r["run_id"] for _, r in got] == [p.stem for p, _ in got]
    with pytest.raises(A.AuditError):  # an audit that stops leaves no empty record
        A.run_spec({**s, "perm_unit": "block"}, tmp_path / "out")
    assert len(list((tmp_path / "out" / "audit" / "t").iterdir())) == 3


def test_an_error_in_model_mode_is_a_message_not_a_traceback(tmp_path):
    s = model_spec(entry="synaptext.audit_models:logreg", data=str(tmp_path / "missing.npz"))
    r = subprocess.run([sys.executable, "-m", "synaptext.audit", "--out-root", str(tmp_path)], input=json.dumps(s),
                       capture_output=True, text=True, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    doc = json.loads(r.stdout)
    assert r.returncode == 1 and doc["error"].startswith("model.data ") and "Traceback" not in r.stderr, r.stderr
