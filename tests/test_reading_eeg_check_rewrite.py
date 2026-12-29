"""families/reading_eeg/check_rewrite.py: what a re-aggregation of E2.1, E2.6 and E2.5 may change in their records."""
import copy
import json

import pytest

from synaptext.paths import REPO
from families.reading_eeg import check_rewrite as C

READING = REPO / "families" / "reading_eeg"


def glim_record(exp: str) -> dict:
    cell = {"bleu1_mtv": 0.26, "retrieval_acc1": 0.0713, "retrieval_acc5": 0.3623, "retrieval_acc1_batch": 0.0797,
            "retrieval_acc5_batch": 0.3528, "perm_p_nway24": 0.001}
    summary = {"eeg": dict(cell), "noise": dict(cell)}
    rows = [{"target_id": f"glim-{exp.lower().replace('.', '')}-{c}ret-acc{k}", "condition": cond, "source": "Table 1",
             "metric": f"retrieval_acc{k}", "published": 0.08, "measured": round(cell[f"retrieval_acc{k}"], 4),
             "gap_points": round(100 * (cell[f"retrieval_acc{k}"] - 0.08), 2), "tolerance_points": 2.0,
             "meets_criterion": k == 1}
            for c, cond in (("", "eeg"), ("noise-", "noise")) for k in (1, 5)]
    rows.append({"target_id": f"glim-{exp.lower().replace('.', '')}-bleu1-mtv", "condition": "eeg", "metric": "bleu1_mtv",
                 "published": 0.2604, "measured": 0.26, "gap_points": -0.04, "tolerance_points": 1.0,
                 "meets_criterion": True, "source": "Table 1"})
    return {"experiment": exp, "summary": summary, "per_participant": {"eeg": {"ZAB": {"n": 1}}}, "paired": {},
            "leak": {"samples_leaky": 0}, "comparison": rows, "criteria": {"all_targets_within_tolerance": False}}


def rewritten(rec: dict) -> dict:
    new = copy.deepcopy(rec)
    new["comparison"] = [C.per_batch_row(r, new["summary"]) if "-ret-" in r["target_id"] else r for r in new["comparison"]]
    return new


def test_glim_only_the_four_retrieval_rows_of_a_record_may_move():
    old = glim_record("E2.1")
    new = rewritten(old)
    assert new["comparison"][0]["measured"] == 0.0797 and new["comparison"][0]["gap_points"] == -0.03
    lines, bad, moved = C.check_glim(old, new)
    assert (bad, moved) == ([], 4) and len(lines) == 4
    assert C.check_glim(new, new) == ([], [], 0)       # a record that holds the change already
    assert C.check_glim(old, old)[1]                   # a rewrite without the change
    for path, value in ((("summary", "eeg", "bleu1_mtv"), 0.27), (("leak", "samples_leaky"), 1),
                        (("per_participant", "eeg", "ZAB", "n"), 2), (("comparison", 4, "measured"), 0.27),
                        (("comparison", 0, "published"), 0.09), (("comparison", 0, "meets_criterion"), False)):
        other = copy.deepcopy(new)
        x = other
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = value
        assert C.check_glim(old, other)[1], path
    other = copy.deepcopy(new)
    other["summary"]["eeg"]["perm_p_nway24"] = 0.002   # a p-value may move, and is listed
    lines, bad, _ = C.check_glim(old, other)
    assert bad == [] and any("perm_p_nway24" in x for x in lines)
    other["comparison"].pop()
    assert C.check_glim(old, other)[1] == ["comparison/glim-e21-bleu1-mtv: only in the old record"]


def test_glim_e26_may_gain_the_per_batch_values_of_e21_and_nothing_else():
    e21, old = rewritten(glim_record("E2.1")), glim_record("E2.6")
    old["released_checkpoint_e21"] = {"run_id": "r", "eeg": {"retrieval_acc1": 0.0713}}
    new = rewritten(old)
    new["released_checkpoint_e21"]["eeg"].update(retrieval_acc1_batch=0.0797, retrieval_acc5_batch=0.3528)
    assert C.check_glim(old, new, e21)[1:] == ([], 4)
    new["released_checkpoint_e21"]["eeg"]["retrieval_acc1_batch"] = 0.08
    assert len(C.check_glim(old, new, e21)[1]) == 1


def test_glim_command_fails_unless_all_eight_rows_move_or_none(tmp_path, capsys):
    (tmp_path / "before").mkdir()
    files = []
    for exp in ("E2.1", "E2.6"):
        old = glim_record(exp)
        (tmp_path / "before" / f"{exp}.json").write_text(json.dumps(old))
        files.append(tmp_path / f"{exp}.json")
        files[-1].write_text(json.dumps(rewritten(old)))
    cmd = ["glim", "--before", str(tmp_path / "before")]
    assert C.main(cmd + [str(f) for f in files]) == 0
    assert "moved to the per-batch value: 8" in capsys.readouterr().out
    assert C.main(cmd + [str(files[0])]) == 1


def e25_record() -> dict:
    return {"experiment": "E2.5", "bench_commit": "a", "host": "h", "wall_secs": 1,
            "train": {"wang_s312": {"train_secs": 1.0}},
            "summary": {"wang_eeg_tf": {"bleu1": 0.2424, "bleu1_nltk_bpe": 0.375},
                        "wang_eeg_ar": {"bleu1": 0.0887, "bleu1_nltk_bpe": 0.125},
                        "wang_drop_tf": {"bleu1": 0.0046}, "wang_drop_ar": {"bleu1": -0.0097}},
            "criteria": {"wang_tf_drop_points": 0.46, "wang_tf_drop_same_sign_and_at_least_half_of_yin": False},
            "reference": {"yin_eeg2text_bleu1": {"drop": 0.3381}}, "invocations": [{"device": "cuda"}],
            "implementation_deviations": ["old wording"], "metric": "wang: torchmetrics",
            "comparison": [{"target_id": "yin-eeg2text-drop-tf", "metric": "bleu1", "published": 0.3381, "measured": 0.0046,
                            "gap_points": -33.35, "source": "the row as it was"}]}


TODAY = {"metric": "both scorers", "deviations": ["today's wording"],
         "sources": {"yin-eeg2text-drop-tf": "the row as it is", "other": "x"}}
E22 = {"summary": {"tf_eeg": {"bleu1_nltk_bpe": 0.3766}, "ar_eeg": {"bleu1_nltk_bpe": 0.0875}}}


def test_e25_gains_the_matched_drops_and_the_row_moves_to_them():
    old = e25_record()
    new = copy.deepcopy(old)
    new["reference"]["yin_eeg2text_bleu1"]["scorer"] = "the comparison uses bleu1_nltk_bpe"
    new["invocations"].append({"device": "cpu"})
    new = C.expected_e25(old, new, E22, TODAY)
    new.update(bench_commit="b", wall_secs=0)
    del new["host"]
    lines, bad = C.check_e25(old, new, E22, TODAY)
    assert bad == []
    assert new["comparison"] == [{"target_id": "yin-eeg2text-drop-tf", "metric": "bleu1_nltk_bpe", "published": 0.3381,
                                  "measured": 0.0016, "gap_points": -33.65, "source": "the row as it is"}]
    assert new["criteria"]["wang_ar_drop_points_nltk_bpe"] == -3.75 and new["criteria"]["wang_tf_drop_points"] == 0.46
    assert any("wang_drop_tf/bleu1_nltk_bpe" in x for x in lines)
    for path, value in ((("summary", "wang_eeg_tf", "bleu1"), 0.2425), (("summary", "wang_drop_tf", "bleu1_nltk_bpe"), 0.1),
                        (("train", "wang_s312", "train_secs"), 2.0), (("comparison", 0, "measured"), 0.0046),
                        (("implementation_deviations", 0), "other"), (("invocations", 0, "device"), "cpu"),
                        (("summary", "new_field"), 1), (("reference", "yin_eeg2text_bleu1", "scorer"), ""),
                        (("comparison", 0, "source"), "the row as it was"), (("metric",), "wang: torchmetrics")):
        other = copy.deepcopy(new)
        x = other
        for k in path[:-1]:
            x = x[k]
        x[path[-1]] = value
        assert C.check_e25(old, other, E22, TODAY)[1], path
    assert C.check_e25(old, old, E22, TODAY)[1]     # a rewrite without the change


def test_e25_a_correct_rewrite_of_the_committed_record_passes():
    """The run's own record, rewritten as run_e25.py does today: its row takes the text targets.csv has now."""
    from families.reading_eeg import eeg2text, run_e25
    results = REPO / "results" / "reading_eeg"
    old = C.read(results / "disjoint_split_e25" / "20261208T224706Z-e25.json")
    e22 = C.read(results / "eeg_to_text_wang_e22" / C.Path(old["reference"]["original_split_records"]["wang"]).name)
    new, today = copy.deepcopy(old), C.today_e25()
    for mode in ("tf", "ar"):
        drop = run_e25.drop_entry(e22["summary"][f"{mode}_eeg"], old["summary"][f"wang_eeg_{mode}"],
                                  old["summary"][f"wang_drop_{mode}"]["original_record"])
        new["summary"][f"wang_drop_{mode}"] = drop
        new["criteria"].update(run_e25.drop_criteria("wang", mode, drop))
    new["comparison"] = eeg2text.compare_rows("reading_eeg", run_e25.METHOD, new["summary"])
    new["reference"]["yin_eeg2text_bleu1"]["scorer"] = "bleu1_nltk_bpe"
    new.update(metric=run_e25.METRIC, implementation_deviations=[eeg2text.GRAD_CKPT_NOTE],
               invocations=old["invocations"] + [{"device": "cpu"}])
    assert C.check_e25(old, new, e22, today)[1] == []


def test_the_new_content_becomes_a_record_and_the_run_keeps_its_own(tmp_path, capsys):
    results, before = tmp_path / "results", tmp_path / "before"
    before.mkdir()
    files, was = [], {}
    for exp in ("E2.1", "E2.6"):
        run = f"20261210T000000Z-{exp.lower().replace('.', '')}"
        old = {"family": "reading_eeg", "method": f"glim_{run[-3:]}", "run_id": run, "bench_commit": "abc",
               "environment": {"python": "old"}, **glim_record(exp)}
        was[run] = json.dumps(old)
        (before / f"{run}.json").write_text(was[run])
        files.append(results / "reading_eeg" / old["method"] / f"{run}.json")
        files[-1].parent.mkdir(parents=True)
        files[-1].write_text(json.dumps({**rewritten(old), "bench_commit": "def"}))
    cmd = ["glim", "--before", str(before), "--new-record"]
    assert C.main(cmd + [str(files[0])]) == 1                          # four rows moved, not eight: nothing is filed
    assert [p.name for p in files[0].parent.iterdir()] == [files[0].name]
    assert C.main(cmd + [str(f) for f in files]) == 0
    assert capsys.readouterr().out.count("new record ") == 2
    for f in files:
        assert f.read_text() == was[f.stem]                            # byte for byte
        new_path, = [p for p in f.parent.iterdir() if p != f]
        new = json.loads(new_path.read_text())
        assert new["run_id"] == new_path.stem and new["run_id"].endswith(f"{f.stem[-3:]}-rescored")
        assert (new["rescored_from"], new["run_bench_commit"]) == (f.stem, "abc")
        assert new["bench_commit"] not in ("abc", "def")
        assert new["comparison"][0]["metric"] == "retrieval_acc1_batch" and "retrieval_acc1_batch" in new["rescore"]
        assert new["environment"] != {"python": "old"} and new["summary"] == json.loads(was[f.stem])["summary"]


def test_label_counts_give_numbers_and_task_names_only():
    rows = [{"Subject": s, "Dataset": d, "Raw Task Key": t, "Sentiment label": a, "Relation label": b, "batch": i // 2,
             "text_uid": i, "Input Text": "secret words"}
            for i, (s, d, t, a, b) in enumerate([("ZAB", "ZuCo1", "task1", "positive", "nan"),
                                                 ("ZDM", "ZuCo1", "task1", "neutral", "nan"),
                                                 ("YAC", "ZuCo2", "task3", "nan", "award"),
                                                 ("YAC", "ZuCo2", "task2", "nan", "nan")])]
    c = C.label_counts(rows)
    assert c["test_pairs"] == 4 and c["participants"] == 3
    assert c["sentiment_labelled"] == {"pairs": 2, "participants": 2, "pairs_by_dataset_and_task": {"ZuCo1/task1": 2}}
    assert c["relation_labelled"] == {"pairs": 1, "participants": 1, "pairs_by_dataset_and_task": {"ZuCo2/task3": 1}}
    assert (c["batches"], c["batches_by_size"], c["batches_by_distinct_texts"]) == (2, {"2": 2}, {"2": 2})
    assert "secret" not in json.dumps(c) and "award" not in json.dumps(c)


@pytest.mark.parametrize("script,state,what", [("azure_glim_rescore.sh", "glim", "glim"),
                                               ("azure_e25_reaggregate.sh", "zuco", "e25")])
def test_the_azure_steps_read_a_mounted_state_and_end_with_the_check(script, state, what):
    sh = (READING / script).read_text()
    lines = sh.splitlines()
    assert f"# az-input {state}" in lines and "# az-no-sync" in lines
    assert "--device cuda" not in sh and "--device cpu --resume" in sh
    assert f"-m families.reading_eeg.check_rewrite {what} --before" in sh and "--new-record" in sh.split("--before")[-1]
    assert "[record-begin $" not in sh                      # entry.sh prints the new records, and the run's is unchanged


def test_e26_quotes_the_newest_e21_run_and_its_newest_scoring(tmp_path, monkeypatch):
    """A re-score takes the place of the run it scores (`rescored_from`), so one of an older run never hides a newer
    run, whatever the file names say."""
    from families.reading_eeg import run_e26
    d = tmp_path / "results" / "reading_eeg" / run_e26.R.METHOD
    d.mkdir(parents=True)

    def record(run_id, v, **more):
        (d / f"{run_id}.json").write_text(json.dumps({"run_id": run_id, "summary": {"eeg": {"nway24": v}}, **more}))

    def quoted():
        r = run_e26.released_e21()
        return r["run_id"], r["eeg"]["nway24"]

    monkeypatch.setattr(run_e26, "REPO", tmp_path)
    record("20261210T000000Z-e21", 0.1)
    record("20261229T000000Z-e21-rescored", 0.2, rescored_from="20261210T000000Z-e21")
    assert quoted() == ("20261229T000000Z-e21-rescored", 0.2)
    record("20261215T000000Z-e21", 0.3)
    assert quoted() == ("20261215T000000Z-e21", 0.3)
