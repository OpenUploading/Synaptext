"""E2.1 (GLIM) helpers that run without torch: scoring math, table-order reconstruction, record assembly."""
import csv
import itertools
import json
import math
from math import comb

import numpy as np
import pytest

from synaptext.paths import REPO
from families.reading_eeg import glim_scores as S
from families.reading_eeg import glim_shim as G
from families.reading_eeg import run_e21 as R


def test_bleu1_matches_the_torchmetrics_formula():
    # 3 of 4 predicted words match; candidate shorter than the reference (4 < 5): BP = exp(1 - 5/4)
    assert S.bleu1("the cat sat down", "the cat is sitting down") == pytest.approx(math.exp(1 - 5 / 4) * 3 / 4)
    # clipping: "the" counted at most as often as in the reference; longer candidate, BP = 1
    assert S.bleu1("the the the cat sat", "the cat") == pytest.approx(2 / 5)
    assert S.bleu1("dog", "the cat") == 0.0
    assert S.bleu1("", "the cat") == 0.0


def test_bleu1_equals_torchmetrics_when_available():
    tm = pytest.importorskip("torchmetrics.functional.text")
    pairs = [("He was born in 1902 .", "He was born in Paris in 1902."), ("a b c d e f", "a b"),
             ("movie good", "The movie is good"), ("x", "y z")]
    for p, r in pairs:
        assert S.bleu1(p, r) == pytest.approx(float(tm.bleu_score([p], [r], n_gram=1)), abs=1e-6)


def brute_force_nway(sim, pos, n):
    """Average over every distractor subset of size n - 1 of the strict win indicator."""
    out = []
    for i in range(sim.shape[0]):
        others = [j for j in range(sim.shape[1]) if j != pos[i]]
        wins = [sim[i, pos[i]] > max(sim[i, list(c)]) for c in itertools.combinations(others, n - 1)]
        out.append(np.mean(wins))
    return np.array(out)


def test_nway_exact_equals_the_brute_force_expectation():
    rng = np.random.default_rng(3)
    sim = rng.normal(size=(9, 8))
    sim[2, 5] = sim[2, 1]                      # a tie with the positive counts as a loss
    pos = rng.integers(0, 8, size=9)
    pos[2] = 1
    for n in (2, 3, 4, 8):
        assert np.allclose(S.nway_exact(sim, pos, n), brute_force_nway(sim, pos, n))


def test_nway_exact_chance_on_constant_ranks_and_bounds():
    # positive always ranked in the middle: r = 3 of K = 7 distractors beat it
    sim = np.tile(np.arange(8, dtype=float), (5, 1))
    pos = np.full(5, 4)
    p = S.nway_exact(sim, pos, 3)
    assert np.allclose(p, comb(4, 2) / comb(7, 2))
    with pytest.raises(ValueError):
        S.nway_exact(sim, pos, 9)


def test_nway_monte_carlo_converges_to_the_exact_value():
    rng = np.random.default_rng(0)
    sim = rng.normal(size=(30, 40))
    pos = rng.integers(0, 40, size=30)
    exact = S.nway_exact(sim, pos, 10).mean()
    mc = np.mean([S.nway_mc(sim, pos, 10, 4000, s) for s in range(3)])
    assert abs(mc - exact) < 0.02


def test_permutation_and_signflip_p_values():
    assert S.perm_p(1.0, np.zeros(99)) == pytest.approx(0.01)
    assert S.perm_p(0.0, np.zeros(99)) == pytest.approx(1.0)
    assert S.signflip_p(np.full(50, 0.3), 2000) < 0.01
    assert S.signflip_p(np.full(50, -0.3), 2000) > 0.99


def test_the_readers_of_a_sentence_flip_together():
    """Twelve readers of six sentences, the difference decided by the sentence alone: evidence of six, not 72."""
    per_sentence = np.array([0.3, 0.2, 0.1, 0.1, -0.1, -0.2])
    sentence = np.tile(np.arange(6), 12)
    d = per_sentence[sentence]
    alone = S.signflip_p(per_sentence, 4000)
    assert 0.1 < alone < 0.4 and S.signflip_p(d, 4000, unit=sentence) == alone
    assert S.signflip_p(d, 4000) < 0.01, "flipped one by one, the readers count twelve times"
    ps = {"keys": [f"ZuCo1|task1|P{r}|{j}" for r in range(12) for j in range(6)], "bleu1_orig": d.tolist(),
          "bleu1_mtv": d.tolist(), "nway24": d.tolist()}
    zero = {**ps, **{m: [0.0] * len(d) for m in ("bleu1_orig", "bleu1_mtv", "nway24")}}
    got = S.paired({"_per_sample": ps}, {"_per_sample": zero})
    assert (got["n_matched"], got["n_sentences"]) == (72, 6) and got["bleu1_orig"]["p_eeg_greater"] > 0.1


def test_sentences_are_exchanged_within_their_group_and_none_is_kept():
    group = ["a"] * 5 + ["b"] * 3 + ["c"]  # c has one sentence: it joins the largest group
    seen = set()
    for seed in range(40):
        new = S.sentence_exchange(group, seed)
        assert sorted(new) == list(range(9)) and not (new == np.arange(9)).any()
        assert set(new[5:8]) == {5, 6, 7} and set(new[[0, 1, 2, 3, 4, 8]]) == {0, 1, 2, 3, 4, 8}
        seen.add(tuple(new))
    assert len(seen) > 20 and (S.sentence_exchange(group, 3) == S.sentence_exchange(group, 3)).all()
    with pytest.raises(ValueError, match="nothing to exchange"):
        S.sentence_exchange(["a"], 0)


def test_a_null_draw_that_ties_counts_whatever_the_rounding():
    from families.foundation.run_ubm import p_value as ubm
    from families.listening_meg.openvocab_scores import p_value as openvocab
    from families.semantic_fmri.record_tang2023 import perm_p as tang
    obs, null = 0.1 + 0.2, np.array([0.3, 0.1, 0.1])  # 0.30000000000000004 against 0.3
    assert ubm(null, obs) == openvocab(obs, null) == float(tang(obs, null)) == S.perm_p(obs, null) == 0.5


def test_glim_logged_reads_group_and_batch_retrieval():
    m = {"test/mean_BLEU1@MTV": 0.26, "test/mean_ROUGE1@RAW": 0.12, "test/mean_corpus_cls_acc": 0.9,
         "test/retrieval_acc_top01-<NR>-ZuCo1-ZAB-task1": 0.1, "test/retrieval_acc_top01-<TSR>-ZuCo2-YAC-task3": 0.2,
         "test/retrieval_acc_top01-batch0": 0.05, "test/retrieval_acc_top01-batch1": 0.07,
         "test/retrieval_acc_top05-<NR>-ZuCo1-ZAB-task1": 0.4}
    g = S.glim_logged(m)
    assert g["bleu1_mtv"] == 0.26 and g["rouge1_raw"] == 0.12 and g["corpus_acc"] == 0.9
    assert g["retrieval_acc1"] == pytest.approx(0.15) and g["retrieval_acc1_n_groups"] == 2
    assert g["retrieval_acc1_batch"] == pytest.approx(0.06) and g["retrieval_acc1_n_batches"] == 2
    assert g["retrieval_acc5"] == pytest.approx(0.4)


def test_leak_table_flags_test_sentences_seen_in_another_groups_training_split():
    rows = [{"dataset": "ZuCo1", "task": "task2", "subject": "ZAB", "text_uid": 1, "input_text": "A sentence.", "phase": "train"},
            {"dataset": "ZuCo1", "task": "task3", "subject": "ZAB", "text_uid": 2, "input_text": "a  Sentence.", "phase": "test"},
            {"dataset": "ZuCo1", "task": "task3", "subject": "ZAB", "text_uid": 3, "input_text": "Other one", "phase": "test"},
            {"dataset": "ZuCo2", "task": "task2", "subject": "YAC", "text_uid": 4, "input_text": "Marić met him", "phase": "train"},
            {"dataset": "ZuCo1", "task": "task3", "subject": "ZAB", "text_uid": 5, "input_text": "Maric met him!", "phase": "test"}]
    lk = S.leak_table(rows)
    assert lk[2]["in_train"] and not lk[3]["in_train"]
    assert not lk[5]["in_train"] and lk[5]["in_train_loose"]


def test_order_notes_follows_cal_and_log_grouping():
    notes = [{"prompt": ["<TSR>", "ZuCo1", "ZAB"], "raw_task": "task3", "text_uid": 1},
             {"prompt": ["<NR>", "ZuCo1", "ZAB"], "raw_task": "task1", "text_uid": 2},
             {"prompt": ["<TSR>", "ZuCo1", "ZAB"], "raw_task": "task3", "text_uid": 3},
             {"prompt": ["<NR>", "ZuCo2", "YAC"], "raw_task": "task2", "text_uid": 4}]
    assert [n["text_uid"] for n in G.order_notes(notes)] == [2, 4, 1, 3]
    assert G.group_key(["<NR>", "ZuCo1", "ZAB"], "task1") == "<NR>-ZuCo1-ZAB-task1"


def test_plain_converts_table_cells():
    class T:  # a 0-dim tensor stand-in
        ndim = 0

        def item(self):
            return 0.5
    assert G.plain({"a": T(), "b": (1, "x"), "c": [T()]}) == {"a": 0.5, "b": [1, "x"], "c": [0.5]}
    assert G.plain(np.float32(2.0)) == 2.0


def test_targets_rows_of_e21_match_the_experiment():
    rows = [r for r in csv.DictReader(open(REPO / "pipeline" / "published" / "targets.csv")) if r["method"] == R.METHOD]
    assert len(rows) == 18
    conds = {r["condition"] for r in rows}
    assert conds == {"eeg", "noise"}
    keys = set(R.GLIM_KEYS) | {"bleu1_orig", "nway24"}
    assert {r["metric_key"] for r in rows} <= keys
    # Table 1's retrieval is test_step's per-batch value, not the mean over subject-level groups
    assert {r["metric_key"] for r in rows if "-ret-" in r["target_id"]} == {"retrieval_acc1_batch", "retrieval_acc5_batch"}
    for r in rows:   # BLEU and ROUGE within 1 point, accuracies with the experiment's 2
        text = r["metric_key"].startswith(("bleu", "rouge"))
        assert (r["tolerance_points"] == "1.0") == text, r["target_id"]


def fake_variant(bleu=0.08, nway=0.1, p=0.001):
    g = {k: 0.3 for k in R.GLIM_KEYS}
    return {"glim": g, "orig_ref": {"bleu1": bleu, "bleu2": 0.01, "bleu1_corpus": bleu},
            "nway": {"24way": {"exact": nway, "mc_mean": nway, "mc_sd": 0.01, "pairs_mc": nway, "chance": 1 / 24}},
            "n_samples": 2227, "n_unique_sentences": 182, "n_participants": 30, "n_distinct_outputs": 900,
            "null": {"bleu1_orig": {"p": p, "null_mean": 0.07}, "nway24_exact": {"p": p, "null_mean": 0.042},
                     "n_participants_p05_bleu1_orig": 3, "n_participants_p05_nway24": 5},
            "leak": {"leak_free": {"bleu1_mtv": 0.25, "bleu1_orig": 0.07, "nway24_exact": 0.09}}}


def test_flat_summary_feeds_the_target_lookup_and_criteria():
    from synaptext.targets import compare
    scores = {"eeg": fake_variant(), "noise": fake_variant(0.05, 0.04, 0.6)}
    summary = {v: R.flat(s) for v, s in scores.items()}
    assert summary["eeg"]["nway24"] == 0.1 and summary["eeg"]["bleu1_orig"] == 0.08
    assert summary["eeg"]["leak_free_nway24"] == 0.09
    rows = compare(R.FAMILY, R.METHOD, summary)
    assert len(rows) == 18 and all("meets_criterion" in r for r in rows)
    sk = [r for r in rows if r["target_id"] == "semkey-glim-e21-bleu1-orig"][0]
    assert sk["gap_points"] == pytest.approx(0.16) and sk["tolerance_points"] == 1.0 and sk["meets_criterion"]
    scores["eeg_minus_noise"] = {m: {"mean_diff": 0.02, "p_eeg_greater": 0.001} for m in ("bleu1_orig", "bleu1_mtv", "nway24")}
    c = R.criteria(rows, scores)
    assert c["eeg_beats_pairing_null_nway24"] and c["eeg_beats_noise_nway24"]
    assert c["all_targets_within_tolerance"] is False   # 0.3 is far from most targets


def test_upstream_commit_is_read_from_the_lock():
    assert R.upstream_commit() == "e1f202cb793cfe7292fbc0072a4c26a7dd0660d9"


def test_prep_expected_counts_are_upstreams_printed_outputs():
    from families.reading_eeg import glim_prep as P
    e = P.EXPECTED
    assert e["rows"] == e["rows_zuco1"] + e["rows_zuco2"] == sum(e["phase"].values()) == 22335
    assert sum(n for _, n in P.FOLDERS.values()) == 72


# --- E2.6: GLIM trained from scratch ----------------------------------------------------------------------------------

def write_run(raw, run_id, ckpts, ledger_run_id=None):
    """A run folder as the shim leaves it: checkpoint files and the ledger lines naming them."""
    logs, ck = raw / "train_logs", raw / "train_logs-checkpoints"
    logs.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    for attempt, name, epoch, step in ckpts:
        (ck / name).write_bytes(b"not a real checkpoint")
        G.append_jsonl(logs / G.LEDGER, G.ledger_line(ledger_run_id or run_id, attempt, name, epoch, step))
    return logs, ck


def test_a_fresh_full_run_never_resumes_from_a_smoke_checkpoint(tmp_path):
    """Smoke checkpoints in the state must never be picked up by the real E2.6 run."""
    from families.reading_eeg import run_e26 as R26
    runs = tmp_path / "glim_e26"
    smoke_id, full_id = "20261210T020000Z-e26-smoke", "20261210T030000Z-e26"
    write_run(runs / smoke_id, smoke_id, [(1, "epoch=0-step=31.ckpt", 0, 31), (2, "epoch=1-step=62.ckpt", 1, 62)])
    full = runs / full_id
    logs, ck = full / "train_logs", full / "train_logs-checkpoints"
    # a fresh full run: its own folder, no ledger -> nothing to resume, training starts from scratch
    assert G.recorded_checkpoints(logs, ck, full_id) == []
    assert G.pick_resume(logs, ck, full_id, model=None) == (None, None, None, [])
    assert R26.final_checkpoint(full, 1) is None
    # even with the smoke's files and ledger copied into the full run's folder, they are not this run's
    write_run(full, full_id, [(1, "epoch=0-step=31.ckpt", 0, 31), (2, "epoch=1-step=62.ckpt", 1, 62)],
              ledger_run_id=smoke_id)
    assert G.recorded_checkpoints(logs, ck, full_id) == []
    assert G.pick_resume(logs, ck, full_id, model=None) == (None, None, None, [])
    assert G.unrecorded_checkpoints(logs, ck, full_id) == ["epoch=0-step=31.ckpt", "epoch=1-step=62.ckpt"]
    assert R26.final_checkpoint(full, 1) is None
    # and the run ids themselves keep smoke and full runs apart
    R26.check_run_id(smoke_id, smoke=True)
    R26.check_run_id(full_id, smoke=False)
    for rid, smoke in ((full_id, True), (smoke_id, False)):
        with pytest.raises(SystemExit):
            R26.check_run_id(rid, smoke=smoke)


def test_ledger_lists_only_this_runs_files_newest_first(tmp_path):
    rid = "20261210T030000Z-e26"
    logs, ck = write_run(tmp_path, rid, [(1, "epoch=9-step=310.ckpt", 9, 310), (1, "epoch=19-step=620.ckpt", 19, 620),
                                         (2, "epoch=19-step=620-v1.ckpt", 19, 620)])
    (ck / "epoch=29-step=930.ckpt").write_bytes(b"x")                       # written, but its ledger line was cut off
    G.append_jsonl(logs / G.LEDGER, G.ledger_line(rid, 2, "epoch=39-step=1240.ckpt", 39, 1240))   # file missing
    G.append_jsonl(logs / G.LEDGER, G.ledger_line(rid, 2, "../epoch=49-step=1550.ckpt", 49, 1550))  # not in ckdir
    with open(logs / G.LEDGER, "a") as f:
        f.write('{"run_id": "' + rid + '", "checkpo')                       # a line cut short by a preemption
    got = G.recorded_checkpoints(logs, ck, rid)
    assert [e["checkpoint"] for e in got] == ["epoch=19-step=620-v1.ckpt", "epoch=19-step=620.ckpt",
                                              "epoch=9-step=310.ckpt"]
    assert G.unrecorded_checkpoints(logs, ck, rid) == ["epoch=29-step=930.ckpt"]
    assert G.recorded_checkpoints(logs, ck, "another-run") == []


def test_resume_key_problem_allows_only_the_dropped_text_model():
    model = ["eeg_encoder.w", "aligner.b", "text_model.shared.weight", "text_model.encoder.block.0.w"]
    assert G.resume_key_problem(model, ["eeg_encoder.w", "aligner.b"]) is None
    assert "missing 1" in G.resume_key_problem(model, ["eeg_encoder.w"])
    assert "unexpected 1" in G.resume_key_problem(model, ["eeg_encoder.w", "aligner.b", "other.w"])
    assert "text_model" in G.resume_key_problem(model, ["eeg_encoder.w", "aligner.b", "text_model.shared.weight"])


def test_run_as_main_keeps_sys_argv(tmp_path, monkeypatch):
    # lightning's subprocess launcher restarts ranks 1-7 from sys.argv: it must still name the shim while train.py runs
    script = tmp_path / "train.py"
    out = tmp_path / "seen.json"
    script.write_text("import json, sys\n"
                      f"json.dump({{'argv': sys.argv, 'name': __name__}}, open({str(out)!r}, 'w'))\n")
    monkeypatch.setattr("sys.argv", ["/x/glim_shim.py", "train", "--src", "/s", "--out", "/o"])
    G.run_as_main(str(script))
    seen = json.loads(out.read_text())
    assert seen == {"argv": ["/x/glim_shim.py", "train", "--src", "/s", "--out", "/o"], "name": "__main__"}


def test_final_checkpoint_is_the_newest_epoch_199_of_the_ledger(tmp_path):
    from families.reading_eeg import run_e26 as R26
    raw = tmp_path / "20261210T030000Z-e26"
    assert R26.final_checkpoint(raw) is None
    write_run(raw, raw.name, [(1, "epoch=189-step=47120.ckpt", 189, 47120), (1, "epoch=199-step=49600.ckpt", 199, 49600),
                              (2, "epoch=199-step=49600-v1.ckpt", 199, 49600)])
    (raw / "train_logs-checkpoints" / "epoch=199-step=49600-v2.ckpt").write_bytes(b"x")   # not in the ledger
    assert R26.final_checkpoint(raw).name == "epoch=199-step=49600-v1.ckpt"
    assert R26.final_checkpoint(raw, 189).name == "epoch=189-step=47120.ckpt"


def test_training_summary_compares_the_step_count_and_lists_every_resume():
    from families.reading_eeg import run_e26 as R26
    hist = [{"run_id": "r", "attempt": 1, "utc": "t1", "resumed_from": None, "skipped": [], "unrecorded_ignored": []},
            {"run_id": "r", "attempt": 2, "utc": "t2", "resumed_from": {"checkpoint": "epoch=89-step=2790.ckpt",
             "epoch": 89, "global_step": 2790}, "skipped": ["epoch=99-step=3100.ckpt: does not load"],
             "unrecorded_ignored": []}]
    s = R26.training_summary({"run_id": "r", "global_step": 49600, "world_size": 8, "num_training_batches": 248,
                              "resume_history": hist}, attempts=2)
    assert s["steps_per_epoch"] == 248 == s["released_steps_per_epoch"] and s["steps_equal_released"]
    assert s["step_count"].endswith("the same.") and s["attempts"] == 2
    d = R26.training_summary({"global_step": 6200, "world_size": 8}, attempts=1)
    assert not d["steps_equal_released"] and "6200" in d["step_count"] and "differ" in d["step_count"]
    assert s["run_id"] == "r" and s["resumes"] == 1
    assert [h["resumed_from"] and h["resumed_from"]["epoch"] for h in s["resume_history"]] == [None, 89]
    assert s["resume_history"][1]["skipped"] == ["epoch=99-step=3100.ckpt: does not load"]


def test_smoke_checks_need_a_fresh_start_and_a_resume_of_the_same_run():
    from families.reading_eeg import run_e26 as R26
    led = [G.ledger_line("s-smoke", 1, "epoch=0-step=31.ckpt", 0, 31), G.ledger_line("s-smoke", 2, "epoch=1-step=62.ckpt", 1, 62)]
    hist = [{"run_id": "s-smoke", "attempt": 1, "resumed_from": None},
            {"run_id": "s-smoke", "attempt": 2, "resumed_from": {"checkpoint": "epoch=0-step=31.ckpt", "epoch": 0}}]
    out = {"resume_history": hist, "ledger": led, "full_val_tables": ["full_val_samples_01.json"],
           "test_eeg": {"test/mean_BLEU1@MTV": 0.1}}
    assert all(R26.smoke_checks(out).values())
    bad = dict(out, resume_history=[dict(hist[0], resumed_from={"checkpoint": "epoch=0-step=31.ckpt"}), hist[1]])
    assert not R26.smoke_checks(bad)["attempt_1_from_scratch"]
    bad = dict(out, resume_history=[hist[0], dict(hist[1], resumed_from=None)])
    assert not R26.smoke_checks(bad)["attempt_2_resumed_epoch_0"]


def test_azure_step_keeps_smoke_and_full_runs_apart():
    sh = (REPO / "families" / "reading_eeg" / "azure_glim.sh").read_text()
    smoke = [l for l in sh.splitlines() if "--smoke" in l and not l.lstrip().startswith("#")]
    assert smoke and all("--resume" not in l for l in smoke)                 # a smoke always gets a new -smoke run id
    assert 'grep -q \'^R26=\' "$IDS" || echo "R26=$(date -u +%Y%m%dT%H%M%SZ)-e26" >> "$IDS"' in sh
    assert '-- --device cuda --resume "$R26"' in sh and "*-smoke) az_log \"refusing" in sh
    assert sh.count("drop_smoke_checkpoints") == 4                           # defined; after the smoke (x2); before E2.6


def test_e26_targets_are_glim_table1_as_e21():
    rows = [r for r in csv.DictReader(open(REPO / "pipeline" / "published" / "targets.csv"))]
    e26 = {r["target_id"]: r for r in rows if r["method"] == "glim_e26"}
    e21 = {r["target_id"]: r for r in rows if r["method"] == R.METHOD and r["target_id"].startswith("glim-e21-")}
    assert len(e26) == 16 and {r["condition"] for r in e26.values()} == {"eeg", "noise"}
    for tid, r in e21.items():
        t = e26[tid.replace("glim-e21-", "glim-e26-")]
        assert (t["value"], t["metric_key"], t["condition"], t["tolerance_points"]) == \
            (r["value"], r["metric_key"], r["condition"], r["tolerance_points"])


def test_e26_uses_train_py_device_count():
    try:
        import tomllib
    except ImportError:  # Python 3.10 (the core env): pyproject.toml installs tomli
        import tomli as tomllib
    from families.reading_eeg import run_e26 as R26
    cfg = tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())
    e26 = [e for e in cfg["experiment"] if e["id"] == "E2.6"][0]
    assert e26["gpus"] == G.TRAIN_DEVICES == R26.DEVICES == 8
    assert e26["module"] == "families.reading_eeg.run_e26" and e26["methods"] == [R26.METHOD]
