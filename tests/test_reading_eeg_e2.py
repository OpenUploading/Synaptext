"""Pure parts of the E2.2/E2.3/E2.4/E2.5 runners: control C3 pairing, upstream output parsers, the C4 split plan."""
import collections
import json

import pytest

from families.reading_eeg import eeg2text as E
from families.reading_eeg import make_disjoint_split as S
from families.reading_eeg import upstream_shim as U


def test_derange_never_keeps_a_sentence_and_prefers_the_same_subject():
    # 3 subjects x 20 sentences, sentence 0 read twice per subject (an NR/TSR duplicate)
    keys, groups = [], []
    for s in ("ZAB", "ZDM", "ZGW"):
        for i in range(20):
            keys.append(U.norm(f"Sentence {i if i else 0}."))
            groups.append(s)
        keys.append(U.norm("sentence  0."))
        groups.append(s)
    donor = U.derange(keys, groups)
    assert all(keys[d] != keys[k] for k, d in enumerate(donor))
    assert all(groups[d] == groups[k] for k, d in enumerate(donor))
    assert sorted(donor) == list(range(len(keys)))  # a permutation when every group can be deranged
    assert U.derange(keys, groups) == donor  # fixed seed


def test_derange_pools_groups_that_cannot_be_deranged():
    keys = ["a", "b", "c", "a"]
    groups = ["s1", "s1", "s2", "s3"]  # s2 and s3 have one sample each
    donor = U.derange(keys, groups)
    assert all(keys[d] != keys[k] for k, d in enumerate(donor))
    assert groups[donor[0]] == "s1" and groups[donor[1]] == "s1"


def test_derange_refuses_a_single_sentence():
    with pytest.raises(ValueError):
        U.derange(["a", "a"], ["s1", "s2"])


def test_norm_matches_spacing_and_case_variants():
    assert U.norm("The  film was GOOD.") == U.norm("the film was good.")


def test_save_name_matches_upstream_format():
    assert (E.save_name("wang", "BrainTranslator", "task1_task2_task3", 5e-05, 5e-07, 20, 30, 32, None)
            == "task1_task2_task3_finetune_BrainTranslator_skipstep1_b32_20_30_5e-05_5e-07_unique_sent")
    assert (E.save_name("neuspeech", "T5Translator", "task1_task2_task3", 2e-05, 2e-05, 20, 30, 32, "EEG")
            == "task1_task2_task3_finetune_T5Translator_skipstep1_b32_20_30_2e-05_2e-05_unique_sent_EEG")


def test_tasks_of():
    assert E.tasks_of("task1_task2_task3") == ["task1", "task2", "task3"]
    assert E.tasks_of("task1_task2_taskNRv2") == ["task1", "task2", "taskNRv2"]
    assert E.tasks_of("task1") == ["task1"]


def test_result_paths_follow_upstream_names(tmp_path):
    assert E.wang_result_path(tmp_path, "task1", "BrainTranslator", True, True).name == \
        "task1-BrainTranslator-teacher_forcing-intput_noise-all_decoding_results.json"
    assert E.wang_result_path(tmp_path, "task1", "BrainTranslator", False, False).name == \
        "task1-BrainTranslator-all_decoding_results.json"
    assert E.neuspeech_score_path(tmp_path, "task1", "T5Translator", "EEG", "EEG").name == "task1-T5Translator.txt"
    assert E.neuspeech_score_path(tmp_path, "task1", "T5Translator", "noise", "EEG").name == \
        "task1-T5Translator-noise_EEG.txt"


def test_parse_wang(tmp_path):
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"wer": 0.9, "rouge1_fmeasure": 12.5, "rouge1_precision": 10.0, "rouge1_recall": 15.0,
                             "bleu-1": 0.119, "bleu-2": 0.0158, "bleu-3": 0.0, "bleu-4": 0.0}))
    r = E.parse_wang(p)
    assert (r["bleu1"], r["bleu2"], r["rouge1_f"], r["wer"]) == (0.119, 0.0158, 0.125, 0.9)


NEUSPEECH_SCORES = """corpus_bleu_score = [0.1664, 0.058, 0.0196, 0.0081]
sacre_blue_score = {'score': 1.23, 'counts': [1, 2], 'precisions': [10.0, 2.0], 'bp': 1.0, 'sys_len': 10, 'ref_len': 9}
rouge_scores = {'rouge-1': {'r': 0.1288, 'p': 0.1228, 'f': 0.1185}, 'rouge-2': {'r': 0.01, 'p': 0.01, 'f': 0.01}, 'rouge-l': {'r': 0.1, 'p': 0.1, 'f': 0.1}}
wer_scores = 1.1113
cer_scores = 0.8
corpus_bleu_score_with_tf = [0.435, 0.255, 0.1518, 0.0869]
sacre_blue_score_with_tf = {'score': 9.9}
rouge_scores_with_tf = Hypothesis is empty
wer_scores_with_tf = 0.8139
cer_scores_with_tf = 0.6
"""


def test_parse_neuspeech(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text(NEUSPEECH_SCORES)
    r = E.parse_neuspeech(p)
    assert r["ar"]["bleu1"] == 0.1664 and r["ar"]["bleu4"] == 0.0081 and r["ar"]["rouge1_f"] == 0.1185
    assert r["ar"]["sacrebleu"] == 1.23 and r["ar"]["wer"] == 1.1113
    assert r["tf"]["bleu1"] == 0.435 and r["tf"]["rouge1_f"] is None and r["tf"]["sacrebleu"] == 9.9


def test_decoded_stats(tmp_path):
    w = tmp_path / "w.txt"
    w.write_text("start###\nPredicted: the the\nTrue: a b\nend###\n\n\nstart###\nPredicted: the the\nTrue: c d\nend###\n")
    assert E.decoded_stats(w, "wang") == {"n_test": 2, "n_distinct_predictions": 1, "n_distinct_targets": 2}
    n = tmp_path / "n.txt"
    n.write_text("target string: a b\npredicted string with tf: a x\npredicted string: q\n####\n"
                 "target string: c d\npredicted string with tf: c x\npredicted string: q\n####\n")
    s = E.decoded_stats(n, "neuspeech")
    assert s["ar"]["n_distinct_predictions"] == 1 and s["tf"]["n_distinct_predictions"] == 2
    assert s["ar"]["n_test"] == 2


def test_summary_and_paired_gaps():
    per_seed = {312: {"ar_eeg": {"bleu1": 0.12, "n_test": 1407}, "ar_noise": {"bleu1": 0.11, "n_test": 1407}},
                1312: {"ar_eeg": {"bleu1": 0.14, "n_test": 1407}, "ar_noise": {"bleu1": 0.15, "n_test": 1407}}}
    s = E.summarise_cells(per_seed)
    assert s["ar_eeg"]["bleu1"] == pytest.approx(0.13)
    assert s["ar_eeg"]["bleu1_seed_sd"] == pytest.approx(0.0141421, rel=1e-4)
    assert s["ar_eeg"]["n_test"] == 1407
    g = E.paired_gaps(per_seed, [("ar_eeg_minus_noise", "ar_eeg", "ar_noise")])["ar_eeg_minus_noise"]
    assert g["bleu1_seeds"] == pytest.approx([0.01, -0.01]) and g["bleu1"] == pytest.approx(0.0)


def test_compare_rows(tmp_path):
    t = tmp_path / "targets.csv"
    t.write_text("target_id,family,method,dataset,condition,metric_key,split_unit,n,value,kind,source,notes\n"
                 "x,reading_eeg,m,zuco1,ar_eeg,bleu1,sentence,12 participants,0.1190,published,src,\n"
                 "y,reading_eeg,m,zuco1,tf_eeg,bleu1,sentence,12 participants,0.4,published,src,\n")
    rows = E.compare_rows("reading_eeg", "m", {"ar_eeg": {"bleu1": 0.1302, "bleu1_seed_sd": 0.01}}, t)
    assert rows == [{"target_id": "x", "condition": "ar_eeg", "metric": "bleu1", "split_unit": "sentence",
                     "published": 0.119, "measured": 0.1302, "gap_points": 1.12, "seed_sd_points": 1.0,
                     "source": "src"}]


def test_disjoint_plan_drops_cross_task_duplicates_and_within_task_repeats():
    canons = {
        "task1-SR": ["Alpha one.", "Beta two.", "Gamma three.", None],
        "task2-NR": ["He was born in 1879 - April.", "Delta four.", "Delta  four.", "Epsilon five."],
        "task3-TSR": ["He was born in 1879 – April.", "Zeta six.", "Eta seven.", "Theta eight."],
    }
    keep, dropped = S.plan(canons)
    assert keep == {"task1-SR": [0, 1, 2], "task2-NR": [1, 3], "task3-TSR": [1, 2, 3]}
    reasons = collections.Counter(d["reason"] for d in dropped)
    assert reasons == {"cross_task_duplicate": 2, "within_task_repeat": 1, "no subject has this slot": 1}
    kept = [canons[t][i] for t, ii in keep.items() for i in ii]
    assert S.check_disjoint({"train": kept[:4], "test": kept[4:]}) == []


def test_disjoint_plan_merges_fuzzy_near_duplicates():
    canons = {"task2-NR": ["Wurttemberg is a region of Germany with a long history.", "Other."],
              "task3-TSR": ["Württemberg is a region in Germany with a long history.", "Another."]}
    keep, dropped = S.plan(canons)
    assert keep == {"task2-NR": [1], "task3-TSR": [1]}
    assert S.check_disjoint({"a": ["Wurttemberg is a region of Germany with a long history."],
                             "b": ["Württemberg is a region in Germany with a long history."]})


# An invented sentence whose loose key has 219 characters, and the same with its first word changed (220). difflib's
# default autojunk scores the two keys 0.005 when the 219-character one comes second (tests/test_reading_eeg_units.py).
LONG_SENTENCE = ("The committee met on Tuesday to review the budget for the coming year and after a long debate it "
                 "agreed to fund the new library the repairs to the old bridge and a study of traffic on the main "
                 "road through the town centre while the remaining money was set aside for parks.")
LONG_EDIT_SENTENCE = "Kept" + LONG_SENTENCE[len("The"):]
SHORT_SENTENCES = ["Red foxes run far.", "Blue whales swim deep.", "Grey owls fly at night.", "Ten ships left port.",
                   "Snow fell in June.", "Her piano was out of tune.", "Goats climb cliffs."]


def test_best_fuzzy_scores_long_keys_without_autojunk_and_in_both_orders():
    from families.reading_eeg import split_audit as A
    long, edit = A.loose(LONG_SENTENCE), A.loose(LONG_EDIT_SENTENCE)
    for key, other in ((edit, long), (long, edit)):  # the old call missed the first: ([], 0.0)
        idx, r = A.best_fuzzy(key, {other: [7], "short": [1]})
        assert idx == [7] and r >= 0.98
    a, b = "aabeeececce", "aabeecece"  # 0.8 in this order and 0.9 in the other: the old call missed it
    assert A.best_fuzzy(a, {b: [1]})[0] == [1] and A.best_fuzzy(b, {a: [1]})[0] == [1]
    assert A.best_fuzzy(long, {long[::-1]: [1]})[0] == []


def test_cross_task_overlap_counts_a_near_copy_of_a_long_training_sentence():
    """The training key has 219 characters: the old call scored the pair 0.005 and counted 0."""
    from families.reading_eeg import cross_task_overlap as X
    # 10 slots a task: Wang's cut gives train 0-7, dev 8, test 9
    canons = {"task1": [LONG_SENTENCE] + SHORT_SENTENCES + [None, None],
              "task2": [None] * 9 + [LONG_EDIT_SENTENCE]}
    t = X.overlap(canons)["total"]
    assert (t["test_sentences"], t["in_any_train"], t["in_any_train_fuzzy_0.9"]) == (1, 0, 1)
    assert "without autojunk" in X.NORMALISATION


def test_disjoint_split_keeps_its_rule_and_warns_about_the_long_pairs_it_misses(tmp_path, monkeypatch, capsys):
    """E2.5's split rests on the grouping rule, so the rule stays; the pairs it misses are reported, without text."""
    import pickle
    slots = [LONG_EDIT_SENTENCE] + SHORT_SENTENCES + ["One quiet dev slot.", LONG_SENTENCE]  # train 0-7, dev 8, test 9
    assert S.sentence_groups([("t", i, s) for i, s in enumerate(slots)]) == list(range(10))
    split = {"train": slots[:8], "dev": slots[8:9], "test": slots[9:]}
    assert S.check_disjoint(split) == []
    [(a, b, ka, kb, r)] = S.missed_near_matches(split)
    assert (a, b) == ("train", "test") and r >= 0.98 and len(ka) == len(kb) == 12
    found = {"a": ["Wurttemberg is a region of Germany with a long history."],
             "b": ["Württemberg is a region in Germany with a long history."]}
    assert S.check_disjoint(found) and S.missed_near_matches(found) == []  # check_disjoint stops on this one itself

    d = tmp_path / "in" / "task1-SR" / "pickle"
    d.mkdir(parents=True)
    with open(d / "task1-SR-dataset.pickle", "wb") as f:
        pickle.dump({"ZAB": [{"content": s} for s in slots]}, f)
    monkeypatch.setattr("sys.argv", ["make_disjoint_split.py", "--pickle-root", str(tmp_path / "in"), "--out-root",
                                     str(tmp_path / "out"), "--tasks", "task1-SR"])
    S.main()  # a warning, not a stop: the split is written
    out = capsys.readouterr().out
    assert "WARNING: 1 near match(es) between two splits" in out and ka in out
    assert "committee" not in out
    man = json.loads((tmp_path / "out" / "split_manifest.json").read_text())
    assert man["tasks"]["task1-SR"]["n_slots_kept"] == 10


def test_train_log_parsers(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("Best val loss: 2.345600\n[shim] CUDA peak reserved 15872 MiB, peak allocated 14001 MiB\n")
    assert E.best_dev_loss(log) == 2.3456
    assert E.cuda_peak(log) == {"reserved": 15872, "allocated": 14001}
    assert E.cuda_peak(tmp_path / "missing.log") is None


def test_hf_fill_uses_only_mirror_files_identical_to_osf(monkeypatch, tmp_path):
    from families.reading_eeg import hf_fill as H
    osf = [{"name": "resultsZAB_SR.mat", "size": 10, "md5": "m1", "sha256": "s1"},
           {"name": "resultsZDM_SR.mat", "size": 20, "md5": "m2", "sha256": "s2"},
           {"name": "resultsZGW_SR.mat", "size": 30, "md5": "m3", "sha256": "s3"}]
    tree = {"task1-SR/Matlab files/resultsZAB_SR.mat": {"size": 10, "lfs": {"oid": "s1"}},
            "task1-SR/Matlab files/resultsZDM_SR.mat": {"size": 20, "lfs": {"oid": "other"}}}
    monkeypatch.setattr(H, "osf_files", lambda node, fid: osf if fid == "5b4eee366d4eb300106ec69c" else [])
    monkeypatch.setattr(H, "mirror_tree", lambda repo: tree)
    todo, skipped = H.plan("zuco1", str(tmp_path))
    assert [f["rel"] for f in todo] == ["ZuCo1/task1-SR/Matlab_files/resultsZAB_SR.mat"]
    assert todo[0]["url"].endswith("/datasets/usst-ziyi/ZuCo1.0/resolve/main/task1-SR/Matlab%20files/resultsZAB_SR.mat")
    assert sorted(s["rel"].rsplit("/", 1)[1] for s in skipped) == ["resultsZDM_SR.mat", "resultsZGW_SR.mat"]


def test_shim_loads_bin_weights_despite_a_cached_safetensors():
    """2026-12-04 13:31Z: another env cached t5-large's model.safetensors, which torch 1.9 cannot read; the shim's
    load_bin_weights() must still load the model (from pytorch_model.bin). Runs in the wang env."""
    import os
    import subprocess
    from pathlib import Path
    root, hf = os.environ.get("SYNAPTEXT_ROOT"), os.environ.get("HF_HOME")
    if not root or not hf or not Path(root, "envs", "reading_eeg_wang", "bin", "activate").exists() \
            or not list(Path(hf, "hub", "models--t5-large", "snapshots").glob("*/pytorch_model.bin")):
        pytest.skip("wang env or cached t5-large not here")
    here = Path(__file__).parents[1] / "families" / "reading_eeg"
    code = ("import sys; sys.path.insert(0, %r); import upstream_shim; upstream_shim.load_bin_weights(); "
            "from transformers import T5ForConditionalGeneration as T5; m = T5.from_pretrained('t5-large'); "
            "print('loaded', sum(p.numel() for p in m.parameters()))" % str(here))
    r = subprocess.run(["bash", "-c", f"source '{here / 're_env.sh'}' wang && exec python -c \"{code}\""],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2"),
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "loaded 737668096" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


def test_grad_ckpt_reaches_t5_only(monkeypatch, tmp_path):
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path))  # train_args names the upstream checkout under it
    args = lambda model, flag: E.train_args("neuspeech", model, "task1_task2_task3", 312, 2e-5, 2e-5, 30, 32, "cuda",
                                            "EEG", grad_ckpt=flag)
    t5 = args("T5Translator", True)
    assert t5[t5.index("--grad-ckpt") + 1] == "t5" and t5.index("--grad-ckpt") < t5.index("--")
    assert "--grad-ckpt" not in args("BrainTranslator", True)        # BART stays upstream as is
    assert "--grad-ckpt" not in args("T5Translator", False)
    w = E.train_args("wang", "BrainTranslator", "task1_task2_task3", 312, 5e-5, 5e-7, 30, 32, "cuda", grad_ckpt=True)
    assert "--grad-ckpt" not in w
    assert args("T5Translator", False) == [a for a in t5 if a not in ("--grad-ckpt", "t5")]


def test_grad_ckpt_is_read_back_from_the_train_log(tmp_path):
    on, off = tmp_path / "on.log", tmp_path / "off.log"
    on.write_text("[shim] gradient checkpointing on for T5ForConditionalGeneration (--grad-ckpt t5)\n"
                  "[shim] CUDA peak reserved 14000 MiB, peak allocated 12000 MiB\n")
    off.write_text("[shim] CUDA peak reserved 15872 MiB, peak allocated 14001 MiB\n")
    assert E.grad_ckpt_used(on) and not E.grad_ckpt_used(off) and not E.grad_ckpt_used(tmp_path / "missing.log")
    trains = {"t5_eeg_s312": {"name": "task1_task2_task3_finetune_T5Translator_skipstep1_b32", "train_secs": 3600.0,
                              "cuda_peak_mib": 14000, "grad_checkpointing": True},
              "bart_eeg_s312": {"name": "task1_task2_task3_finetune_BrainTranslator_skipstep1_b32",
                                "train_secs": 2000.0, "cuda_peak_mib": 15872, "grad_checkpointing": False}}
    assert E.t5_training(trains) == {"t5_eeg_s312": {"grad_checkpointing": True, "cuda_peak_mib": 14000,
                                                     "train_secs": 3600.0}}


def test_t5_grad_ckpt_equivalence_in_the_wang_env(tmp_path):
    """Before any T5 cell trains with --grad-ckpt t5, show on a fixed batch (dropout on, same
    seed) that it is equivalent to upstream: criteria 1-5 of t5_ckpt_equivalence.py, including the float64 reference.
    Runs in the wang env on CPU (real T5Translator, t5-large). Also pins the numbers quoted in E.GRAD_CKPT_NOTE (the
    record note of every checkpointed T5 cell) to this run. Skipped where the wang env or NeuSpeech source is missing."""
    import os
    import subprocess
    from pathlib import Path
    root = os.environ.get("SYNAPTEXT_ROOT")
    if not root or not Path(root, "envs", "reading_eeg_wang", "bin", "activate").exists() \
            or not Path(root, "upstream", "NeuSpeech__EEG-To-Text", "model_decoding.py").exists():
        pytest.skip("wang env or NeuSpeech source not here")
    here = Path(__file__).parents[1] / "families" / "reading_eeg"
    out = tmp_path / "equivalence.json"
    r = subprocess.run(["bash", "-c", f"source '{here / 're_env.sh'}' wang && exec python -u "
                        f"'{here / 't5_ckpt_equivalence.py'}' --out '{out}'"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2"),
                       capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0 and "t5 grad-ckpt equivalence: ok" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]
    summary = json.loads(out.read_text())["summary"]
    e = lambda x: f"{x:.1e}".replace("e-0", "e-")
    quoted = [f"|diff| {summary['loss_abs_diff']}", e(summary["grad_worst_tensor_rel_diff"]),
              e(summary["float64_A_vs_B"]), e(summary["float64_A_vs_float64"]),
              f"p95 {summary['float64_B_over_A_error_p95']:.2f}", e(summary["params_after_step_max_abs_diff"])]
    assert all(q in E.GRAD_CKPT_NOTE for q in quoted), (quoted, E.GRAD_CKPT_NOTE)


def test_hf_fill_assemble_creates_the_task_folder(tmp_path):
    """ZuCo1 2026-12-04: the first TSR file crashed the fill because no OSF run had created its folder."""
    import hashlib
    from families.reading_eeg import hf_fill as H
    data = b"0123456789abcdef" * 3
    stage = tmp_path / ".hf_parts" / "f"
    stage.mkdir(parents=True)
    for i in range(3):
        (stage / f"{i:05d}").write_bytes(data[16 * i:16 * (i + 1)])
    (stage / "00001.tmp").write_bytes(b"leftover of a failed curl")
    out = tmp_path / "ZuCo1" / "task3-TSR" / "Matlab_files" / "resultsZPH_TSR.mat"
    f = {"rel": "ZuCo1/task3-TSR/Matlab_files/resultsZPH_TSR.mat", "out": str(out), "size": len(data),
         "md5": hashlib.md5(data).hexdigest()}
    H.assemble(f, str(stage))
    assert out.read_bytes() == data and not stage.exists()


def test_hf_fill_provenance_record_and_log_backfill(tmp_path):
    from families.reading_eeg import hf_fill as H
    log = ("zuco1: 36 files identical on the mirror, 30 still needed, 25.17 GB; 440 GiB free\n"
           "retry 1 00004 (curl 28, http 302, 0/33554432 bytes) curl: (28) SSL connection timeout\n"
           "  ok ZuCo1/task1-SR/Matlab_files/resultsZGW_SR.mat [340s, 438 GiB free]\n"
           "FAILED ZuCo1/task1-SR/Matlab_files/resultsZKB_SR.mat: joined file does not match\n")
    assert H.ok_lines(log) == {"ZuCo1/task1-SR/Matlab_files/resultsZGW_SR.mat"}
    f = {"rel": "ZuCo1/task1-SR/Matlab_files/resultsZGW_SR.mat", "size": 10, "md5": "m", "sha256": "s",
         "osf_url": "https://osf.io/download/abc/", "url": "https://hf-mirror.com/datasets/r/resolve/main/x"}
    p = H.provenance_path(str(tmp_path), "zuco1")
    assert H.record(p, f, "fetched") and not H.record(p, f, "fetched")  # one row per path
    lines = open(p).read().splitlines()
    assert lines[0].split("\t") == list(H.PROV_COLS) and len(lines) == 2
    row = dict(zip(H.PROV_COLS, lines[1].split("\t")))
    assert row["osf_url"] == "https://osf.io/download/abc/" and row["how"] == "fetched" and row["bytes"] == "10"


def _overlap_canons():
    """Three tasks of 20 slots: Wang's cut gives train 0-15, dev 16-17, test 18-19."""
    t1 = [f"Alpha {i}." for i in range(15)] + ["The quick brown fox jumped."] + ["Alpha d1.", "Alpha d2."] \
        + ["Shared sentence, X!", None]                       # test: one sentence in task2's train; one empty slot
    t2 = ["shared  sentence x", "Beta repeat."] + [f"Beta {i}." for i in range(14)] + ["Beta d1.", "Beta d2."] \
        + ["Beta repeat.", "Only in beta test."]              # test: one repeat of its own train, one new
    t3 = [f"Gamma {i}." for i in range(16)] + ["Gamma d1.", "Gamma d2."] \
        + ["The quick brown fox jumps.", "Gamma 3."]          # test: a near copy of task1's train, one own repeat
    return {"task1": t1, "task2": t2, "task3": t3}


def test_cross_task_overlap_counts_test_sentences_found_in_any_training_split():
    from families.reading_eeg import cross_task_overlap as X
    res = X.overlap(_overlap_canons())
    p = res["per_task"]
    assert p["task1"] == {"test_sentences": 1, "test_slots": 1, "in_any_train": 1, "in_own_task_train": 0,
                          "in_other_task_train": 1, "in_any_train_fuzzy_0.9": 1,
                          "in_train_of": {"task1": 0, "task2": 1, "task3": 0}}
    assert (p["task2"]["in_any_train"], p["task2"]["in_own_task_train"], p["task2"]["in_other_task_train"],
            p["task2"]["in_any_train_fuzzy_0.9"]) == (1, 1, 0, 1)
    # 'jumps' vs 'jumped': not the same text, but within make_disjoint_split's 0.9 fuzzy rule
    assert (p["task3"]["in_any_train"], p["task3"]["in_any_train_fuzzy_0.9"], p["task3"]["in_train_of"]) == \
        (1, 2, {"task1": 0, "task2": 0, "task3": 1})
    assert res["total"] == {"test_sentences": 5, "in_any_train": 3, "in_own_task_train": 2,
                            "in_other_task_train": 1, "in_any_train_fuzzy_0.9": 4}
    assert X.TASK_DIRS == E.TASK_DIRS
    assert X.tasks_of("task1_task2_taskNRv2") == E.tasks_of("task1_task2_taskNRv2")


def test_cross_task_overlap_runs_on_pickles_in_the_wang_env(tmp_path):
    """The runner's path: eeg2text.cross_task_overlap -> cross_task_overlap.py in the wang env on real pickle files
    (canonical = the majority content of each slot), cached for --resume; a failure returns an error, not a crash."""
    import os
    import pickle
    from pathlib import Path
    from families.reading_eeg import cross_task_overlap as X
    root = os.environ.get("SYNAPTEXT_ROOT")
    if not root or not Path(root, "envs", "reading_eeg_wang", "bin", "activate").exists():
        pytest.skip("wang env not here")
    canons = _overlap_canons()
    pk = tmp_path / "pickles"
    for t, slots in canons.items():
        d = pk / X.TASK_DIRS[t] / "pickle"
        d.mkdir(parents=True)
        odd = [{"content": "a minority variant"} if i == 0 else (None if s is None else {"content": s})
               for i, s in enumerate(slots)]
        data = {"S1": [None if s is None else {"content": s} for s in slots],
                "S2": [None if s is None else {"content": s} for s in slots], "S3": odd}
        with open(d / f"{X.TASK_DIRS[t]}-dataset.pickle", "wb") as f:
            pickle.dump(data, f)
    out, log = tmp_path / "overlap.json", tmp_path / "overlap.log"
    res = E.cross_task_overlap(pk, "task1_task2_task3", out, log)
    assert res["per_task"] == X.overlap(canons)["per_task"], log.read_text()[-2000:]
    assert res["task_name"] == "task1_task2_task3" and res["pickles"]["task1"]["subjects"] == 3
    import shutil
    shutil.rmtree(pk)
    assert E.cross_task_overlap(pk, "task1_task2_task3", out, log) == res   # read back, no pickles needed
    bad = E.cross_task_overlap(tmp_path / "missing", "task1", tmp_path / "bad.json", tmp_path / "bad.log")
    assert set(bad) == {"error"} and "cross_task_overlap.py failed" in bad["error"]


def test_e22_spec_keeps_the_e22_run():
    from families.reading_eeg import run_e22 as R
    assert (R.E22["experiment"], R.E22["method"], R.E22["task_name"], R.E22["tag"]) == \
        ("E2.2", "eeg_to_text_wang_e22", "task1_task2_task3", "e22")
    assert R.E22["criteria"] is R.criteria and R.E22["extra"] == {}


def test_e23_criteria_use_the_published_target():
    import csv
    from pathlib import Path
    from families.reading_eeg import run_e23 as R3
    rows = {r["target_id"]: r for r in csv.DictReader(open(Path(__file__).parents[1] / "pipeline" / "published" / "targets.csv"))}
    r = rows["wang-e23-tf-bleu1"]
    assert (r["method"], r["condition"], r["metric_key"], r["dataset"]) == \
        (R3.METHOD, "tf_eeg", R3.TARGET_METRIC, "zuco1+zuco2")
    assert float(r["value"]) == R3.TARGETS["bleu1_nltk_bpe"][0]
    assert r["tolerance_points"] == ""  # the experiment's 2 points (R3.TOLERANCE_POINTS)
    # BLEU-4 has its own registry row, with the runner's stricter tolerance in its tolerance_points
    r4 = rows["wang-e23-tf-bleu4"]
    assert (r4["method"], r4["condition"], r4["metric_key"], r4["dataset"], r4["split_unit"], r4["n"]) == \
        (R3.METHOD, "tf_eeg", "bleu4_nltk_bpe", "zuco1+zuco2", r["split_unit"], r["n"])
    assert (float(r4["value"]), float(r4["tolerance_points"])) == R3.TARGETS["bleu4_nltk_bpe"]
    assert [t for t, x in rows.items() if x["method"] == R3.METHOD] == ["wang-e23-tf-bleu1", "wang-e23-tf-bleu4"]
    assert (R3.SPEC["experiment"], R3.SPEC["method"], R3.SPEC["task_name"]) == \
        ("E2.3", "eeg_to_text_wang_e23", "task1_task2_taskNRv2")
    assert E.tasks_of(R3.TASK_NAME) == ["task1", "task2", "taskNRv2"]
    # teacher-forced matched BLEU only: AR values and torchmetrics' word BLEU never enter the criteria
    summary = {"tf_eeg": {"bleu1_nltk_bpe": 0.385, "bleu4_nltk_bpe": 0.081, "bleu1": 0.401, "bleu4": 0.068,
                          "bleu1_nltk_bpe_seed_sd": 0.005},
               "ar_eeg": {"bleu1_nltk_bpe": 0.401, "bleu4_nltk_bpe": 0.068}}
    gaps = {"tf_eeg_minus_noise": {"bleu1_nltk_bpe": 0.20}, "tf_eeg_minus_shuffled": {"bleu1_nltk_bpe": 0.001}}
    assert R3.criteria(summary, gaps) == {
        "tf_bleu1_nltk_bpe_within_2_points_of_40.1": True,       # 1.6 points
        "tf_bleu4_nltk_bpe_within_1_points_of_6.8": False,       # 1.3 points
        "tf_eeg_beats_noise_by_more_than_seed_sd": True,
        "tf_eeg_beats_shuffled_by_more_than_seed_sd": False,
    }


def test_split_sizes_are_read_from_the_upstream_train_log(tmp_path):
    from families.reading_eeg import run_e22 as R
    log = tmp_path / "train.log"
    log.write_text("\n".join([
        "train divider = 320", "[INFO]initializing a train set...", "discard length zero instance:  x.",
        "++ adding task to dataset, now we have: 3609",
        "[INFO]initializing a train set...", "++ adding task to dataset, now we have: 6254",
        "[INFO]initializing a train set...", "++ adding task to dataset, now we have: 9951",
        "[INFO]initializing a dev set...", "++ adding task to dataset, now we have: 467",
        "[INFO]initializing a dev set...", "++ adding task to dataset, now we have: 810",
        "[INFO]initializing a dev set...", "++ adding task to dataset, now we have: 1268",
        " 52%|#####     | 658/1268 [00:27<00:24, 24.48it/s]"]))
    assert R.split_sizes_from_log(log, "task1_task2_task3") == {
        "train": {"total": 9951, "per_task": {"task1": 3609, "task2": 2645, "task3": 3697}},
        "dev": {"total": 1268, "per_task": {"task1": 467, "task2": 343, "task3": 458}},
    }
    assert R.split_sizes_from_log(tmp_path / "missing.log", "task1") == {}


def test_preprocess_builds_nrv2_with_the_v2_converter():
    from pathlib import Path
    sh = (Path(E.__file__).parent / "preprocess.sh").read_text()
    conf = sh[sh.index("task2-NR-2.0)"):sh.index(";;", sh.index("task2-NR-2.0)"))]
    for want in ("RAW_REL=ZuCo2/task1-NR/Matlab_files", "construct_dataset_mat_to_pickle_v2.py", "CONV_ARGS=()",
                 "N_SUBJECTS_V2:-18", "GLOB='results*_NR.mat'", "MANIFEST_zuco2.tsv", ".osf_listing_zuco2.tsv"):
        assert want in conf, want
    assert E.TASK_DIRS["taskNRv2"] == "task2-NR-2.0"   # the pickle name train_decoding.py reads


def test_e22_criteria_use_the_published_targets():
    import csv
    from pathlib import Path
    from families.reading_eeg import run_e22 as R
    rows = {r["target_id"]: r for r in csv.DictReader(open(Path(__file__).parents[1] / "pipeline" / "published" / "targets.csv"))}
    for mode in ("ar", "tf"):
        r = rows[f"jo-wang-e22-{mode}-bleu1"]
        assert (r["method"], r["condition"], r["metric_key"]) == (R.METHOD, f"{mode}_eeg", R.TARGET_METRIC)
        assert float(r["value"]) == R.TARGET_BLEU1[mode]
    assert R.TARGET_METRIC == "bleu1_nltk_bpe"
    assert not [t for t, r in rows.items() if r["method"] == R.METHOD and t.startswith("semkey")]
    # the criteria read the matched (NeuSpeech) BLEU-1, never the torchmetrics one next to it
    c = R.criteria({"ar_eeg": {"bleu1_nltk_bpe": 0.1550, "bleu1": 0.50},
                    "tf_eeg": {"bleu1_nltk_bpe": 0.3700, "bleu1": 0.3931}}, {})
    assert c == {"ar_bleu1_nltk_bpe_within_2_points_of_13.69": True,
                 "tf_bleu1_nltk_bpe_within_2_points_of_39.31": False}


def test_e25_drops_hold_both_scorers_and_the_yin_test_uses_the_matched_one():
    from families.reading_eeg import run_e25 as R
    old = {"bleu1": 0.50, "bleu1_nltk_bpe": 0.40}
    wang = R.drop_entry(old, {"bleu1": 0.25, "bleu1_nltk_bpe": 0.375}, "e22.json")
    assert wang == {"bleu1": 0.25, "original_split": 0.50, "new_split": 0.25,
                    "bleu1_nltk_bpe": pytest.approx(0.025), "original_split_nltk_bpe": 0.40, "new_split_nltk_bpe": 0.375,
                    "original_record": "e22.json"}
    # half of 33.81 is 16.905 points: the word-BLEU drop of 25 points would pass, the matched drop of 2.5 does not
    assert R.drop_criteria("wang", "tf", wang) == {"wang_tf_drop_points": 25.0, "wang_tf_drop_points_nltk_bpe": 2.5,
                                                   "wang_tf_drop_same_sign_and_at_least_half_of_yin": False}
    assert R.drop_criteria("wang", "ar", wang) == {"wang_ar_drop_points": 25.0, "wang_ar_drop_points_nltk_bpe": 2.5}
    # T5: *_nltk_bpe is null, and its own bleu1 is NLTK on subword tokens
    t5 = R.drop_entry({"bleu1": 0.50, "bleu1_nltk_bpe": None}, {"bleu1": 0.25, "bleu1_nltk_bpe": None}, "e24.json")
    assert t5 == {"bleu1": 0.25, "original_split": 0.50, "new_split": 0.25, "original_record": "e24.json"}
    assert R.drop_criteria("t5", "tf", t5) == {"t5_tf_drop_points": 25.0,
                                               "t5_tf_drop_same_sign_and_at_least_half_of_yin": True}
    assert R.drop_entry({}, {"bleu1": 0.25}, "x") is None and R.drop_entry({"bleu1": 0.5}, {"bleu1": None}, "x") is None


def test_shim_decode_kind_tells_targets_from_predictions():
    t, p = object(), object()
    assert U.decode_kind({"target_ids_batch": t, "predictions": p}, t) == "target"
    assert U.decode_kind({"target_ids_batch": t, "predictions": p}, p) == "prediction"
    assert U.decode_kind({"target_ids_batch": t}, [1, 2]) == "other"


def test_bleu_matched_parsers(tmp_path):
    from families.reading_eeg import bleu_matched as M
    txt = tmp_path / "r.txt"
    txt.write_text("start####\nPredicted: the the\nTrue: a b\nend####\n\n\nstart####\nPredicted: x\nTrue: c d\nend####\n")
    assert M.parse_wang_txt(txt) == [("the the", "a b"), ("x", "c d")]
    ids = tmp_path / "i.jsonl"
    ids.write_text('{"kind": "target", "ids": [0, 5, 2, 1]}\n{"kind": "prediction", "ids": [0, 7, 2, 9]}\n'
                   '{"kind": "other", "ids": [3]}\n')
    assert M.read_ids(ids) == {"target": [[0, 5, 2, 1]], "prediction": [[0, 7, 2, 9]]}
    assert M.cut_at_eos([0, 7, 2, 9], 2) == [0, 7] and M.cut_at_eos([5, 6], 2) == [5, 6]
    assert M.WEIGHTS == [(1.0,), (0.5, 0.5), (1. / 3., 1. / 3., 1. / 3.), (0.25, 0.25, 0.25, 0.25)]


def test_bleu_matched_known_answers_in_the_wang_env():
    """Runs bleu_matched.py self-test in the wang env: hand-computed BLEU-1 values, BART tokens, and score()
    equal to NeuSpeech's eval lines transcribed. Skipped where the wang env is not installed."""
    import os
    import subprocess
    from pathlib import Path
    root = os.environ.get("SYNAPTEXT_ROOT")
    if not root or not Path(root, "envs", "reading_eeg_wang", "bin", "activate").exists():
        pytest.skip("wang env not installed here")
    here = Path(__file__).parents[1] / "families" / "reading_eeg"
    r = subprocess.run(["bash", "-c", f"source '{here / 're_env.sh'}' wang && exec python -u "
                        f"'{here / 'bleu_matched.py'}' self-test"],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "self-test: ok" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]


def test_invocations_keep_the_runs_a_resume_replaces(tmp_path, monkeypatch):
    import inspect
    from families.reading_eeg import run_e22, run_e24, run_e25
    raw, rec = tmp_path / "raw", tmp_path / "results" / "run.json"
    raw.mkdir()
    rec.parent.mkdir()
    # a fresh bench GPU run: one entry, from the grant and SYNAPTEXT_JOB_ID
    monkeypatch.setenv("SYNAPTEXT_JOB_ID", "J1")
    first = E.invocations(rec, raw, "cuda", {"bench_granted": [4], "bench_job": "J1", "gpu_mem_mib_cap": "18432"}, 100)
    assert [(i["bench_job"], i["gpu_granted"], i["gpu_mem_mib_cap"], i["device"], i["wall_secs"]) for i in first] == \
        [("J1", [4], 18432, "cuda", 100)]
    # E2.2's case: the training record (kept by hand as record_before_resume.json) and a GPU resume's record, neither
    # with `invocations`; a CPU resume outside bench then lists all three, oldest first
    train = {"gpu": {"bench_granted": [4], "bench_job": "J1", "gpu_mem_mib_cap": "18432"}, "device": "cuda",
             "wall_secs": 15852, "written_utc": "T1", "bench_commit": "c1"}
    resume = {"gpu": {"bench_granted": [0], "bench_job": "J2", "gpu_mem_mib_cap": "15360"}, "device": "cuda",
              "wall_secs": 19, "written_utc": "T2", "bench_commit": "c2"}
    (raw / "record_before_resume.json").write_text(json.dumps(train))
    rec.write_text(json.dumps(resume))
    monkeypatch.delenv("SYNAPTEXT_JOB_ID")
    inv = E.invocations(rec, raw, "cpu", None, 3)
    assert [(i["bench_job"], i["gpu_granted"], i["gpu_mem_mib_cap"], i["device"], i["wall_secs"]) for i in inv] == \
        [("J1", [4], 18432, "cuda", 15852), ("J2", [0], 15360, "cuda", 19), (None, None, None, "cpu", 3)]
    assert [i["written_utc"] for i in inv[:2]] == ["T1", "T2"] and inv[2]["written_utc"]
    # a record that carries `invocations` is extended as it is
    rec.write_text(json.dumps({**resume, "invocations": inv}))
    again = E.invocations(rec, raw, "cpu", None, 2)
    assert again[:3] == inv and len(again) == 4
    # the backup and the record being the same invocation count once
    rec.write_text(json.dumps(train))
    assert [i["bench_job"] for i in E.invocations(rec, raw, "cpu", None, 1)] == ["J1", None]
    assert E.record_path("m", "r", raw, smoke=True) == raw / "r.json"
    for mod in (run_e22, run_e24, run_e25):
        assert '"invocations": E.invocations(E.record_path(' in inspect.getsource(mod.main)


def test_invocations_take_the_launch_commit_from_job_json(tmp_path, monkeypatch):
    # E2.2's training record says bench_commit 6576a4a (the tree was re-synced mid-run); its job.json says 32816de
    runs, raw, rec = tmp_path / "runs", tmp_path / "raw", tmp_path / "run.json"
    (runs / "_jobs" / "J1").mkdir(parents=True)
    (runs / "_jobs" / "J1" / "job.json").write_text(json.dumps({"id": "J1", "commit": "32816de"}))
    raw.mkdir()
    monkeypatch.setenv("SYNAPTEXT_RUNS", str(runs))
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    train = {"gpu": {"bench_granted": [4], "bench_job": "J1", "gpu_mem_mib_cap": "18432"}, "device": "cuda",
             "wall_secs": 15852, "written_utc": "T1", "bench_commit": "6576a4a"}
    resume = {"gpu": {"bench_granted": [0], "bench_job": "J2", "gpu_mem_mib_cap": "15360"}, "device": "cuda",
              "wall_secs": 19, "written_utc": "T2", "bench_commit": "01304ed"}
    (raw / "record_before_resume.json").write_text(json.dumps(train))
    rec.write_text(json.dumps(resume))
    inv = E.invocations(rec, raw, "cpu", None, 0)
    # J1's job.json wins; J2 has no job.json here, so its record's commit stays; the CPU entry has no job
    assert [(i["bench_job"], i["bench_commit"]) for i in inv[:2]] == [("J1", "32816de"), ("J2", "01304ed")]
    assert inv[2]["bench_job"] is None and inv[2]["bench_commit"]
    # a list carried over from an earlier rewrite is corrected too
    rec.write_text(json.dumps({**resume, "invocations": [{**inv[0], "bench_commit": "6576a4a"}, inv[1], inv[2]]}))
    assert E.invocations(rec, raw, "cpu", None, 0)[0]["bench_commit"] == "32816de"
    assert E.job_commit("J1") == "32816de" and E.job_commit(None) is None and E.job_commit("missing") is None


def test_shim_never_starts_upstream_without_cuda(monkeypatch, tmp_path):
    # No model training on CPU. Both upstream trees pick their device themselves
    # (`if torch.cuda.is_available() ... else cpu`), so if CUDA fails inside a granted job, train and eval would go on
    # on CPU without a word. The shim refuses before torch, the weights or the upstream script are touched.
    calls = []
    monkeypatch.setattr(U, "run_upstream", lambda src, script, argv: calls.append(script))
    for f in ("cap_cuda_memory", "report_cuda_peak", "load_bin_weights"):
        monkeypatch.setattr(U, f, lambda: calls.append("torch touched"))
    monkeypatch.setattr(U, "cuda_available", lambda: False)
    train = ["train", "--src", str(tmp_path), "--seed", "312", "--", "--model_name", "BrainTranslator", "-cuda", "cuda:0"]
    evals = ["eval", "--src", str(tmp_path), "--variant", "eeg", "--", "-cuda", "cuda:0", "-tf", "True"]
    for argv in (train, evals):
        with pytest.raises(SystemExit) as e:
            U.main(argv)
        assert "refusing" in str(e.value) and "CPU" in str(e.value)
    assert calls == []
    # with a card visible the upstream script runs
    monkeypatch.setattr(U, "cuda_available", lambda: True)
    U.main(train)
    U.main(evals)
    assert calls[-1] == "eval_decoding.py" and "train_decoding.py" in calls
    # an explicit CPU device for upstream is refused even with a card visible (upstream would honour it)
    for argv in (train[:-1] + ["cpu"], ["eval", "--src", str(tmp_path), "--variant", "noise", "--", "--cuda", "cpu"]):
        with pytest.raises(SystemExit):
            U.main(argv)
    assert U.requested_device(["-x", "1", "-cuda", "cuda:0"]) == "cuda:0" and U.requested_device(["-x"]) is None


def test_runners_run_upstream_on_cuda_only(monkeypatch, tmp_path):
    import inspect
    import subprocess
    from families.reading_eeg import run_e22, run_e24, run_e25
    monkeypatch.setenv("SYNAPTEXT_ROOT", str(tmp_path))  # train_args names the upstream checkout under it
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a CPU run started upstream"))
    # every train and eval step goes through E.shim(); on CPU it refuses before any subprocess starts
    with pytest.raises(SystemExit) as e:
        E.shim(["train", "--src", "x", "--seed", "312"], tmp_path / "wd", tmp_path, tmp_path / "train.log", "cpu")
    assert "refusing" in str(e.value)
    # a CPU resume whose training finished goes through without starting upstream (the aggregate stage) ...
    wd = tmp_path / "s312"
    tr = dict(repo="wang", model="BrainTranslator", task_name="task1", seed=312, lr1=5e-5, lr2=5e-7, epochs=30,
              batch=32, workdir=wd, home=tmp_path, device="cpu")
    with pytest.raises(SystemExit):
        E.train(**tr)  # ... but one that still has to train exits non-zero
    wd.mkdir(exist_ok=True)
    (wd / "train.done").write_text("100\n")
    (wd / "train.log").write_text("")
    assert E.train(**tr)["train_secs"] == 100.0
    # --device cpu is the aggregate stage only: --resume of a finished run; smoke tests train, so they need a GPU
    assert E.cpu_stage("cuda", None) is None and E.cpu_stage("cuda", "r") is None
    assert E.cpu_stage("cpu", "20261204T131905Z-e22") == "aggregate"
    with pytest.raises(SystemExit) as e:
        E.cpu_stage("cpu", None)
    assert "--resume" in str(e.value)
    for mod in (run_e22, run_e24, run_e25):
        assert "E.cpu_stage(device, args.resume)" in inspect.getsource(mod.main)
