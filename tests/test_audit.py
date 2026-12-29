"""synaptext/audit.py: metrics, the pairing null, the paired swap test, the split-leakage check, outcomes, the CLI protocol."""
import csv
import io
import json

import numpy as np
import pytest

from synaptext import audit as A


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def spec(tmp_path, preds, task="classification", metric="balanced_accuracy", held="trial", **kw):
    s = {"label": "t", "task": task, "metric": metric, "held_out_unit": held, "n_perm": 199, "seed": 0,
         "groups": {"trial": "trial", "participant": "participant"}, "files": {"predictions": preds}}
    s.update(kw)
    return A.with_defaults(s)


def cls_rows(rng, n=120, acc=None, n_cls=4, participants=2):
    rows = []
    for i in range(n):
        y = i % n_cls
        if acc is None:
            p = int(rng.integers(n_cls))
        else:
            p = y if rng.random() < acc else int((y + 1 + rng.integers(n_cls - 1)) % n_cls)
        rows.append({"id": i, "y_true": y, "y_pred": p, "fold": i % 5, "trial": f"t{i}", "participant": f"p{i % participants}"})
    return rows


# ----------------------------------------------------------------------------- metrics
def test_classification_metrics_match_scikit_learn():
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    rng = np.random.default_rng(0)
    t = rng.integers(0, 3, 200).astype(str).astype(object)
    p = rng.integers(0, 4, 200).astype(str).astype(object)
    assert A.Metric("accuracy")(t, p) == pytest.approx(accuracy_score(t, p))
    with pytest.warns(UserWarning):  # scikit-learn warns about the predicted class absent from y_true
        ref = balanced_accuracy_score(t, p)
    assert A.Metric("balanced_accuracy")(t, p) == pytest.approx(ref)


def test_wer_and_cer():
    t = np.array(["the cat sat", "a dog"], dtype=object)
    p = np.array(["the cat sat down", "the dog"], dtype=object)
    assert A.Metric("wer")(t, p) == pytest.approx((1 + 1) / 5)
    assert A.Metric("cer")(np.array(["abc"], dtype=object), np.array(["abd"], dtype=object)) == pytest.approx(1 / 3)
    assert A._levenshtein("kitten", "sitting") == 3
    assert A.Metric("wer").lower_is_better and not A.Metric("accuracy").lower_is_better


def test_text_metrics_are_unit_stats_summed_over_items():
    """Generated text is scored with synaptext/unit_stats.py, the reading-EEG scorers' and `synaptext compare`'s definition."""
    from synaptext import unit_stats as U
    t = np.array(["the cat sat on the mat", "a dog ran in the park today", "x"], dtype=object)
    p = np.array(["the cat sat on a mat", "A dog, ran!", ""], dtype=object)
    for n in (1, 2, 3, 4):
        want = U.value({"agg": "corpus_bleu", "order": n}, [U.bleu_unit(b, a, n) for a, b in zip(t, p)])
        assert A.Metric(f"bleu{n}")(t, p) == want
    assert A.Metric("rouge1_f")(t, p) == pytest.approx(np.mean([U.rouge1_unit(b, a)[0] for a, b in zip(t, p)]))
    assert A.Metric("wer")(t, p) == U.value({"agg": "ratio"}, [U.wer_unit(b, a) for a, b in zip(t, p)])
    assert not A.Metric("rouge1_f").lower_is_better
    with pytest.raises(A.AuditError, match="wer: ratio: the denominator sums to 0"):
        A.Metric("wer")(np.array([""], dtype=object), np.array(["a"], dtype=object))


def test_rouge1_unit_by_hand():
    from synaptext import unit_stats as U
    assert U.rouge1_unit("The cat, sat!", "the cat sat") == [1.0]
    assert U.rouge1_unit("the the cat", "the cat dog") == pytest.approx([2 * (2 / 3) * (2 / 3) / (4 / 3)])
    assert U.rouge1_unit("", "a b") == [0.0] and U.rouge1_unit("x", "y") == [0.0] and U.rouge1_unit("...", "x") == [0.0]


def test_bleu_equals_nltk_corpus_bleu():
    nltk_bleu = pytest.importorskip("nltk.translate.bleu_score")
    t = np.array(["the cat sat on the mat", "a dog ran in the park today"], dtype=object)
    p = np.array(["the cat sat on a mat", "a dog ran in a park"], dtype=object)
    for n in (1, 2, 4):
        ref = nltk_bleu.corpus_bleu([[a.split()] for a in t], [b.split() for b in p], weights=tuple([1 / n] * n))
        assert A.Metric(f"bleu{n}")(t, p) == pytest.approx(ref)


# ----------------------------------------------------------------------------- nulls and tests
def test_pairing_null_is_calibrated_on_random_predictions():
    m = A.Metric("accuracy")
    ps = []
    for r in range(200):
        rng = np.random.default_rng(r)
        t = rng.integers(0, 2, 60).astype(str).astype(object)
        p = rng.integers(0, 2, 60).astype(str).astype(object)
        null = A.pairing_null(m, t, p, np.full(60, "0", dtype=object), 99, rng)
        ps.append(A._pvalue(null, m(t, p), m))
    ps = np.array(ps)
    assert 0.01 <= (ps < 0.05).mean() <= 0.12   # about 5 % false positives
    assert 0.35 <= np.median(ps) <= 0.65


def test_pairing_null_permutes_within_groups_only():
    t = np.array(list("aabbcc"), dtype=object)
    g = np.array(["x", "x", "y", "y", "z", "z"], dtype=object)
    # within each group both labels are equal, so any permutation within group leaves the labels in place
    null = A.pairing_null(A.Metric("accuracy"), t, t.copy(), np.full(6, "0", dtype=object), 50, np.random.default_rng(0), g)
    assert np.all(null == 1.0)


def test_swap_test():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 4, 200).astype(str).astype(object)
    seed = np.full(200, "0", dtype=object)
    m = A.Metric("accuracy")
    diff, p = A.swap_test(m, t, t.copy(), rng.permutation(t), seed, 199, rng)
    assert diff > 0.5 and p == pytest.approx(1 / 200)
    diff, p = A.swap_test(m, t, t.copy(), t.copy(), seed, 199, rng)
    assert diff == 0 and p == 1.0
    wer = A.Metric("wer")  # lower is better: the sign still says "real better"
    tt = np.array(["a b c"] * 50, dtype=object)
    diff, p = A.swap_test(wer, tt, tt.copy(), np.array(["x y z"] * 50, dtype=object), np.full(50, "0", dtype=object), 99, rng)
    assert diff == pytest.approx(1.0) and p < 0.05


# ----------------------------------------------------------------------------- split leakage
def test_split_leakage_finds_a_shared_trial(tmp_path):
    rows = [{"id": i, "fold": f, "role": r, "trial": tr, "participant": "p1"} for i, (f, r, tr) in enumerate(
        [(0, "train", "t1"), (0, "test", "t1"), (0, "test", "t2"), (1, "train", "t2"), (1, "test", "t3")])]
    split = A.read_split(write_csv(tmp_path / "s.csv", rows), A.with_defaults(
        {"task": "classification", "metric": "accuracy", "held_out_unit": "trial",
         "groups": {"trial": "trial", "participant": "participant"}}))
    leak = A.split_leakage(split, "trial", "classification")
    assert leak["per_unit"]["trial"]["test_rows_affected"] == 1
    assert leak["per_unit"]["trial"]["examples"] == ["t1"]
    assert leak["per_unit"]["participant"]["examples"] == ["p1"]  # shared in both folds, listed once
    assert leak["per_unit"]["participant"]["test_rows_affected"] == 3  # reported, not a failure for held-out trial
    assert A.split_leakage(split, "item", "classification")["per_unit"]["item"]["test_rows_affected"] == 0


def test_split_from_folds_and_sentence_overlap(tmp_path):
    rows = [{"id": i, "y_true": s, "y_pred": s, "fold": i % 2, "trial": f"t{i}", "participant": "p"}
            for i, s in enumerate(["a b", "c d", "a b", "e f"])]
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", rows), task="generation", metric="wer", held="trial",
             decoding="autoregressive")
    s["files"]["split_from_folds"] = True
    rec = A.audit_spec_files(s)
    ids = [c["id"] for c in rec["checks"]]
    assert "sentence_overlap" not in ids  # "a b" is in folds 0 and 0: same fold, test both times
    rows[2]["fold"] = 1
    s["files"]["predictions"] = write_csv(tmp_path / "p2.csv", rows)
    rec = A.audit_spec_files(s)
    overlap = next(c for c in rec["checks"] if c["id"] == "sentence_overlap")
    assert overlap["status"] == "warn" and overlap["reason"].endswith("(evaluation rule 5, docs/protocol.md §3)")
    assert overlap["detail"]["examples"] == ["a b"]  # the shared target text itself


def test_no_text_keeps_the_counts_and_leaves_out_every_example_value(tmp_path):
    rows = [{"id": i, "y_true": s, "y_pred": s, "fold": f, "trial": f"t{i}", "participant": "p"}
            for i, (s, f) in enumerate([("a b", 0), ("c d", 1), ("a b", 1), ("e f", 0)])]
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", rows), task="generation", metric="wer", held="trial",
             decoding="autoregressive", n_perm=50)
    s["files"]["split_from_folds"] = True
    _, full = A.run_spec(dict(s), tmp_path / "full")
    _, bare = A.run_spec(dict(s, no_text=True), tmp_path / "bare")
    assert "examples" in json.dumps(full) and "a b" in json.dumps(full)
    assert "examples" not in json.dumps(bare) and "\"a b\"" not in json.dumps(bare)
    assert bare["text_free"] is True and "text_free" not in full
    overlap = next(c for c in full["checks"] if c["id"] == "sentence_overlap")
    assert overlap["detail"]["examples"] == ["a b"]

    def strip(x):  # every examples list, at any depth (a check keeps them under detail)
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "examples"}
        return [strip(v) for v in x] if isinstance(x, list) else x
    assert bare["checks"] == strip(full["checks"])
    assert bare["split_leakage"] == strip(full["split_leakage"])
    # "a b" is a test row in fold 0 (id 0) and in fold 1 (id 2), each time with the other copy in train: 2 rows
    assert bare["split_leakage"]["per_unit"]["text"]["test_rows_affected"] == 2


# ----------------------------------------------------------------------------- whole audits
def test_good_decoder_with_leaky_split_is_flagged_and_clean_split_passes(tmp_path):
    rng = np.random.default_rng(2)
    rows = cls_rows(rng, acc=0.9)
    preds = write_csv(tmp_path / "p.csv", rows)
    split = [{"id": r["id"], "fold": r["fold"], "role": "test", "trial": r["trial"], "participant": r["participant"]} for r in rows]
    split += [{"id": r["id"], "fold": f, "role": "train", "trial": r["trial"], "participant": r["participant"]}
              for r in rows for f in range(5) if f != r["fold"]]
    clean = write_csv(tmp_path / "clean.csv", split)
    noise = write_csv(tmp_path / "noise.csv", [{"id": r["id"], "y_pred": int(rng.integers(4))} for r in rows])
    s = spec(tmp_path, preds, controls={"noise": noise})
    s["files"]["split"] = clean
    rec = A.audit_spec_files(s)
    st = {c["id"]: c["status"] for c in rec["checks"]}
    assert st == {"split_leakage": "pass", "permutation_null": "pass", "per_group": "pass", "control_noise": "pass"}
    assert rec["verdict"] == "pass"
    assert rec["chance"]["nominal"] == 0.25
    assert rec["summary"]["null"]["within"] == "participant"
    assert set(rec["per_group"]) == {"p0", "p1"}

    split[0] = {**split[0], "trial": "t1"}  # item 0 (test, fold 0) now shares trial t1 with a training row of fold 0
    s["files"]["split"] = write_csv(tmp_path / "leaky.csv", split)
    rec = A.audit_spec_files(s)
    leak = next(c for c in rec["checks"] if c["id"] == "split_leakage")
    assert leak["status"] == "fail" and rec["verdict"] == "flagged"


def test_random_decoder_is_flagged_and_missing_split_is_incomplete(tmp_path):
    rng = np.random.default_rng(3)
    const = [{**r, "y_pred": 0} for r in cls_rows(rng)]  # one class for everything: balanced accuracy is 0.25 under
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", const))  # any re-pairing, so p = 1
    rec = A.audit_spec_files(s)
    assert {c["id"]: c["status"] for c in rec["checks"]}["permutation_null"] == "fail"
    assert rec["verdict"] == "flagged"
    s = spec(tmp_path, write_csv(tmp_path / "p2.csv", cls_rows(rng, acc=0.95)))
    rec = A.audit_spec_files(s)
    assert {c["id"]: c["status"] for c in rec["checks"]}["split_leakage"] == "skipped"
    assert rec["verdict"] == "incomplete"


def test_generation_without_input_controls_is_incomplete_and_collapsed_output_is_warned(tmp_path):
    rows = [{"id": i, "y_true": f"w{i} x y", "y_pred": "w0 x y", "fold": i % 3, "trial": f"t{i}", "participant": "p"}
            for i in range(30)]
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", rows), task="generation", metric="wer")
    s["files"]["split_from_folds"] = True
    rec = A.audit_spec_files(s)
    st = {c["id"]: c["status"] for c in rec["checks"]}
    assert st["input_controls"] == "skipped" and st["distinct_outputs"] == "warn" and st["decoding"] == "warn"
    assert "same_output" not in st  # no input control to compare with
    reason = next(c["reason"] for c in rec["checks"] if c["id"] == "input_controls")
    assert reason.endswith("(evaluation rule 5, docs/protocol.md §3)"), reason
    assert st["permutation_null"] == "fail"  # one output for every input: re-pairing cannot change the score
    assert rec["verdict"] == "flagged"


def test_retrieval_against_candidate_set_size(tmp_path):
    rng = np.random.default_rng(4)
    good = [{"id": i, "rank": int(rng.integers(1, 4))} for i in range(100)]
    chance = [{"id": i, "rank": i + 1} for i in range(100)]  # exactly 5 of 100 within the top 5: chance
    s = A.with_defaults({"label": "r", "task": "retrieval", "metric": "top_k", "held_out_unit": "item", "n_perm": 99,
                         "retrieval": {"candidates": 100, "top_k": 5},
                         "files": {"predictions": write_csv(tmp_path / "g.csv", good)},
                         "controls": {"shuffled_train": write_csv(tmp_path / "c.csv", chance)}})
    s["files"]["split_from_folds"] = False
    rec = A.audit_spec_files(s)
    st = {c["id"]: c["status"] for c in rec["checks"]}
    assert st["retrieval_chance"] == "pass" and st["control_shuffled_train"] == "pass"
    assert rec["chance"] == {"nominal": 0.05, "candidate_set_size": 100, "top_k": 5}
    s["files"]["predictions"] = s["controls"]["shuffled_train"]
    s["controls"] = {}
    assert {c["id"]: c["status"] for c in A.audit_spec_files(s)["checks"]}["retrieval_chance"] == "fail"


def test_seeds_and_control_alignment(tmp_path):
    rng = np.random.default_rng(5)
    rows = [{**r, "seed": sd} for sd in (1, 2) for r in cls_rows(rng, n=40, acc=0.9)]
    ctrl = [{"id": r["id"], "y_pred": 0} for r in rows[:40]]  # one control run (no seed column) for both seeds
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", rows), controls={"zero": write_csv(tmp_path / "z.csv", ctrl)})
    rec = A.audit_spec_files(s)
    assert rec["n"]["seeds"] == 2 and rec["n"]["test_items"] == 40
    assert len(rec["summary"]["controls"]["zero"]["gap_per_seed"]) == 2
    s["controls"] = {"zero": write_csv(tmp_path / "z2.csv", ctrl[:30])}
    with pytest.raises(A.AuditError, match="missing"):
        A.audit_spec_files(s)


def test_bad_inputs_are_errors(tmp_path):
    with pytest.raises(A.AuditError, match="not unique"):
        A.Table(write_csv(tmp_path / "d.csv", [{"id": 1, "y_true": 1, "y_pred": 1}] * 2),
                A.with_defaults({"task": "classification", "metric": "accuracy", "held_out_unit": "item"}), "real")
    with pytest.raises(A.AuditError, match="column 'y_pred' missing"):
        A.Table(write_csv(tmp_path / "m.csv", [{"id": 1, "y_true": 1}]),
                A.with_defaults({"task": "classification", "metric": "accuracy", "held_out_unit": "item"}), "real")
    with pytest.raises(A.AuditError, match="does not fit task"):
        A.with_defaults({"task": "classification", "metric": "wer", "held_out_unit": "item"})


def test_jsonl_and_tsv_are_read(tmp_path):
    (tmp_path / "a.jsonl").write_text('{"id": 1, "y": 2}\n\n{"id": 2, "y": 3}\n')
    assert [r["y"] for r in A.read_table(tmp_path / "a.jsonl")] == [2, 3]
    (tmp_path / "a.tsv").write_text("id\ty\n1\tx\n")
    assert A.read_table(tmp_path / "a.tsv") == [{"id": "1", "y": "x"}]


def test_a_json_line_ends_at_a_newline_only(tmp_path):
    """JSON strings may hold U+2028, U+2029 and U+0085 as they are, and json.dumps(ensure_ascii=False) writes them so."""
    rows = [{"id": 1, "y": "a\u2028b\u2029c\u0085d"}, {"id": 2, "y": "e"}]
    text = "\r\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\r\n"
    (tmp_path / "a.jsonl").write_bytes(text.encode("utf-8"))
    assert A.read_table(tmp_path / "a.jsonl") == rows


@pytest.mark.parametrize("lines, where", [
    # the quote that opens in row 1 closes in row 2, in the same column: 2 rows of 2 cells are left of 3
    (['id\ty', '1\t"a b', '2\tc d"', '3\te'], "row 1"),
    (['id\ty', '1\ta', '2\t"b', '3\tc'], "row 2"),  # a quote that never closes
    (['id\ty', '1\t"a', '2\t"b"\tc', '3\td'], "row 1"),
    (['id\t"y', '1\ta', '2\tb"'], "the header"),
])
def test_a_quote_that_swallows_rows_of_a_tsv_file_is_an_error(lines, where, tmp_path):
    (tmp_path / "a.tsv").write_text("\n".join(lines) + "\n")
    with pytest.raises(A.AuditError, match=f"a.tsv: {where} has a cell with a tab and a line break"):
        A.read_table(tmp_path / "a.tsv")


def test_quoted_cells_of_a_tsv_file_are_read(tmp_path):
    """A quoted value may hold quotes, a tab or a line break, as csv.writer and pandas write it."""
    rows = [{"id": "1", "y": 'say "a"'}, {"id": "2", "y": "two\nlines"}, {"id": "3", "y": "a\tb"}, {"id": "4", "y": '"c'}]
    with open(tmp_path / "a.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, ["id", "y"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    assert A.read_table(tmp_path / "a.tsv") == rows


@pytest.mark.parametrize("name, sep", [("a.csv", ","), ("a.tsv", "\t")])
def test_a_cell_beyond_the_reader_s_limit_is_named(name, sep, tmp_path):
    """A quote that is never closed in a long file: csv.Error, which was reported without the file or the row."""
    rows = [f"{i}{sep}x" for i in range(60000)]
    rows[1] = f'1{sep}"x'
    (tmp_path / name).write_text("\n".join([f"id{sep}y", *rows]))
    with pytest.raises(A.AuditError, match=f"{name}: row 2 cannot be read: field larger than field limit"):
        A.read_table(tmp_path / name)


def test_cli_protocol_writes_one_json_line_and_a_record(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(6)
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", cls_rows(rng, acc=0.9)))
    s["files"]["split_from_folds"] = True
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(s)))
    assert A.main(["--out-root", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    doc = json.loads(out[0])
    assert doc["ok"] and doc["record"]["verdict"] == "pass"
    rec = json.loads(open(doc["record_path"]).read())
    assert rec["family"] == "audit" and rec["method"] == "t" and rec["kind"] == "audit"
    for k in ("run_id", "bench_commit", "written_utc", "environment", "checks", "inputs", "split_units"):
        assert k in rec, k
    assert "host" not in rec, "records name no machine"
    assert doc["record_path"].startswith(str(tmp_path / "out" / "audit" / "t"))

    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({**s, "metric": "wer"})))
    assert A.main(["--out-root", str(tmp_path / "out")]) == 1
    doc = json.loads(capsys.readouterr().out.strip())
    assert doc == {"ok": False, "error": doc["error"]} and "does not fit" in doc["error"]


# ----------------------------------------------------------------------------- aggregation
def agg_rows(rng):
    """3 participants of unequal size and accuracy, 5 folds each: pooled and per-participant means differ."""
    rows = []
    for g in range(3):
        for i in range(20 + 20 * g):
            y = i % 4
            p = y if rng.random() < 0.3 + 0.3 * g else (y + 1) % 4
            rows.append({"id": f"{g}-{i}", "y_true": y, "y_pred": p, "fold": i % 5, "trial": f"{g}-{i}",
                         "participant": f"p{g}", "session": f"p{g}-s{(i // 4) % 2}"})  # all 4 classes in each
    return rows


def test_fold_mean_by_participant_is_the_records_average(tmp_path):
    from sklearn.metrics import balanced_accuracy_score as bas
    rows = agg_rows(np.random.default_rng(5))
    preds = write_csv(tmp_path / "p.csv", rows)
    ctrl = write_csv(tmp_path / "same.csv", [{"id": r["id"], "y_pred": r["y_pred"]} for r in rows])
    groups = {"trial": "trial", "participant": "participant", "session": "session"}

    def fold_mean(g):
        mine = [r for r in rows if r["participant"] == g]
        return np.mean([bas([r["y_true"] for r in mine if r["fold"] == f], [r["y_pred"] for r in mine if r["fold"] == f])
                        for f in range(5)])
    expect = np.mean([fold_mean(f"p{g}") for g in range(3)])
    s = spec(tmp_path, preds, groups=groups, perm_within="session", controls={"same": ctrl},
             aggregate={"per_fold": True, "by": "participant"})
    rec = A.audit_spec_files(s)
    assert rec["summary"]["real"]["value"] == pytest.approx(expect, abs=1e-12)
    assert rec["aggregate"] == {"per_fold": True, "by": "participant", "pooled": False,
                                "description": "balanced_accuracy per fold, mean over folds, within each participant; "
                                               "then the mean over participant groups; then the mean over seeds"}
    for g in range(3):  # per participant: that participant's fold mean
        assert rec["per_group"][f"p{g}"]["value"] == pytest.approx(fold_mean(f"p{g}"), abs=1e-12)
    assert rec["summary"]["controls"]["same"]["value"] == rec["summary"]["real"]["value"]  # controls: same aggregation
    assert abs(rec["summary"]["null"]["mean"] - 0.25) < 0.03  # re-paired fixed predictions sit at nominal chance

    pooled = A.audit_spec_files(spec(tmp_path, preds, groups=groups))
    assert pooled["aggregate"]["pooled"] and pooled["aggregate"]["by"] is None
    assert pooled["summary"]["real"]["value"] == pytest.approx(bas([r["y_true"] for r in rows], [r["y_pred"] for r in rows]))
    assert abs(pooled["summary"]["real"]["value"] - expect) > 0.01  # unequal participants: the two definitions differ

    by_only = A.audit_spec_files(spec(tmp_path, preds, groups=groups, aggregate={"by": "participant"}))
    whole = [bas([r["y_true"] for r in rows if r["participant"] == f"p{g}"],
                 [r["y_pred"] for r in rows if r["participant"] == f"p{g}"]) for g in range(3)]
    assert by_only["summary"]["real"]["value"] == pytest.approx(np.mean(whole), abs=1e-12)


def test_aggregation_errors(tmp_path):
    rows = [{k: v for k, v in r.items() if k != "fold"} for r in agg_rows(np.random.default_rng(6))]
    preds = write_csv(tmp_path / "nofold.csv", rows)
    with pytest.raises(A.AuditError, match="per_fold needs a fold column"):
        A.audit_spec_files(spec(tmp_path, preds, aggregate={"per_fold": True}))
    with pytest.raises(A.AuditError, match="no such column"):
        A.audit_spec_files(spec(tmp_path, preds, aggregate={"by": "site"}))
    with pytest.raises(A.AuditError, match="unknown key"):
        A.Aggregation({"aggregate": {"mean": True}})
    ranks = write_csv(tmp_path / "r.csv", [{"id": i, "rank": 1 + i % 7, "fold": i % 2} for i in range(30)])
    with pytest.raises(A.AuditError, match="retrieval is scored pooled"):
        A.audit_spec_files(spec(tmp_path, ranks, task="retrieval", metric="top_k", held="item", groups={},
                           retrieval={"candidates": 10, "top_k": 1}, aggregate={"per_fold": True}))


def gen_rows(n=40):
    words = "the a cat dog sat ran on in old new red big".split()
    rng = np.random.default_rng(5)
    return [{"id": i, "y_true": " ".join(rng.choice(words, 6)) + f" w{i}", "fold": i % 4, "trial": f"t{i}",
             "participant": f"p{i % 2}"} for i in range(n)]


def test_text_that_does_not_depend_on_the_input_fails_same_output_and_teacher_forcing_is_a_fact(tmp_path):
    rows = [{**r, "y_pred": r["y_true"]} for r in gen_rows()]  # the reference comes back whatever the input
    noise = write_csv(tmp_path / "n.csv", [{"id": r["id"], "y_pred": "  " + r["y_true"]} for r in rows])
    other = write_csv(tmp_path / "s.csv", [{"id": r["id"], "y_pred": rows[(i + 1) % len(rows)]["y_true"]}
                                           for i, r in enumerate(rows)])
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", rows), task="generation", metric="bleu1",
             decoding="teacher_forcing", controls={"noise": noise, "shuffled_input": other})
    s["files"]["split_from_folds"] = True
    rec = A.audit_spec_files(s)
    c = {x["id"]: x for x in rec["checks"]}
    assert c["decoding"]["status"] == "fail" and c["decoding"]["required"]
    assert c["decoding"]["reason"] == "scored with teacher forcing; the reference text is an input"
    same = c["same_output"]
    assert same["status"] == "fail" and same["required"]
    assert same["detail"]["per_control"]["noise"] == {"same": 40, "n": 40, "share": 1.0}
    assert same["detail"]["per_control"]["shuffled_input"]["same"] == 0
    assert same["reason"].startswith("40 of 40 items get the same text from noise input as from the real input; "
                                     "0 of 40 items get the same text from another item's input"), same["reason"]
    assert c["control_noise"]["status"] == "fail" and c["control_shuffled_input"]["status"] == "pass"
    assert "another item's input" in c["control_shuffled_input"]["reason"]
    assert rec["verdict"] == "flagged" and rec["thresholds"]["same_output_max"] == 0.5
    tm = rec["summary"]["text_metrics"]
    assert set(tm) == {"real", "noise", "shuffled_input"} and set(tm["real"]) == set(A.TEXT_METRICS)
    assert tm["real"]["bleu1"] == tm["noise"]["bleu1"] == 1.0 and tm["real"]["wer"] == 0.0
    assert tm["shuffled_input"]["rouge1_f"] < 1.0
    # the older spelling is the same fact; an autoregressive decoder with its own text per input passes both checks
    s["decoding"] = "teacher_forced"
    assert next(x for x in A.audit_spec_files(s)["checks"] if x["id"] == "decoding")["status"] == "fail"
    s.update(decoding="autoregressive", controls={"shuffled_input": other})
    c = {x["id"]: x["status"] for x in A.audit_spec_files(s)["checks"]}
    assert c["decoding"] == "pass" and c["same_output"] == "pass"


def test_same_output_max_is_the_threshold(tmp_path):
    rows = [{**r, "y_pred": r["y_true"]} for r in gen_rows()]
    noise = [{"id": r["id"], "y_pred": r["y_true"] if i < 10 else "zz"} for i, r in enumerate(rows)]  # 10 of 40 same
    s = spec(tmp_path, write_csv(tmp_path / "p.csv", rows), task="generation", metric="wer", decoding="autoregressive",
             controls={"noise": write_csv(tmp_path / "n.csv", noise)})
    s["files"]["split_from_folds"] = True
    for limit, status in ((0.5, "pass"), (0.25, "pass"), (0.2, "fail")):
        s["same_output_max"] = limit
        c = next(x for x in A.audit_spec_files(s)["checks"] if x["id"] == "same_output")
        assert c["status"] == status, (limit, c)
        assert c["reason"].endswith(f"(case and spacing ignored; at most {limit:.0%} allowed)"), c["reason"]
