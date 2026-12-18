"""E4.13-E4.15, open-vocabulary decoding on the MEG-MASC story split (families/listening_meg/SPEC.md "Open-vocabulary
decoding on the MAD story split"): the split manifest and its overlap check, the scorer and the two text controls, the
upstream commands, and the registry entries. Tiny inputs only: no data, no upstream clone, no GPU."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from families.listening_meg import megmasc_story_split as ms
from families.listening_meg import openvocab_scores as sc
from families.listening_meg import run_megmasc_openvocab as rm

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]
STORY = {0: "lw1", 1: "cable_spool_fort", 2: "easy_money", 3: "The_Black_Willow"}

# word sequences per story: (condition, sequence id, text)
TEXT = {
    0: [("sentence", 0, "the man walked home"), ("word_list", 1, "home man walked")],
    1: [("sentence", 0, "a spool of cable sat in the fort"), ("sentence", 1, "the man walked home"),
        ("word_list", 2, "fort cable spool")],
    2: [("sentence", 0, "easy money is never easy"), ("sentence", 1, "a spool of cable sat in the yard")],
    3: [("sentence", 0, "the black willow wept"), ("word_list", 1, "willow black")],
}


def events_tsv(task: int, story: str | None = None) -> str:
    # as MEG-MASC's files on OSF: a UTF-8 byte order mark, then onset first (the run strong_cord_yy3b3cv23z stopped
    # on it: the header's first name read as "\ufeffonset")
    rows = ["\ufeffonset\tduration\ttrial_type\tvalue\tsample"]
    t = 0.0
    rows.append(f"{t}\t1.0\t{{'kind': 'sound', 'story': '{story or STORY[task]}', 'sound': 'stimuli/audio/x_0.wav'}}\t0\t0")
    for cond, sid, text in TEXT[task]:
        for w in text.split():
            t += 0.3
            tt = {"story": story or STORY[task], "kind": "word", "condition": cond, "sequence_id": sid, "word": w}
            rows.append(f"{t:.3f}\t0.25\t{tt!r}\t0\t{int(t * 1000)}")
    return "\n".join(rows) + "\n"


@pytest.fixture
def bids(tmp_path):
    """Two participants, one session, the four stories."""
    for sub in ("01", "02"):
        d = tmp_path / f"sub-{sub}" / "ses-0" / "meg"
        d.mkdir(parents=True)
        for task in range(4):
            (d / f"sub-{sub}_ses-0_task-{task}_events.tsv").write_text(events_tsv(task))
    return tmp_path


def files(root):
    return sorted(root.glob("sub-*/ses-*/meg/*_events.tsv"))


# ---- split -----------------------------------------------------------------------------------------------------------

def test_the_split_is_mads_and_maps_tasks_to_stories():
    assert ms.SPLIT == {"train": ("easy_money", "the_black_willow"), "val": ("lw1",), "test": ("cable_spool_fort",)}
    assert {ms.TASK_OF_STORY[s] for s in ms.SPLIT["train"]} == {2, 3}
    ms.check_task_split()                                     # unlocking-b2t's gwilliams2022_yang: tasks 2, 3 / 0 / 1
    with pytest.raises(SystemExit):
        ms.check_task_split({"train": ("2", "3"), "val": ("1",), "test": ("0",)})   # its App. D caption's swap


def test_manifest_counts_recordings_and_finds_the_shared_text(bids):
    man = ms.build_manifest(files(bids))
    assert man["n_events_files"] == 8 and len(man["sha256"]) == 64
    for s, info in man["stories"].items():
        assert info["n_recordings"] == 2 and info["subjects"] == ["01", "02"] and info["role"] == ms.ROLE_OF_STORY[s]
        assert info["recordings_with_another_word_sequence"] == []
    t = man["overlap"]["train_vs_test"]
    assert t["identical_sentences"] == 0                       # "a spool ... yard" is not "a spool ... fort"
    assert t["shared_4grams"] == 4                             # a spool of cable ... cable sat in the
    assert t["shared_8grams"] == 0
    tv = man["overlap"]["train_and_val_vs_test"]
    assert tv["identical_sentences"] == 1 and tv["identical_sentences_examples"] == ["the man walked home"]
    assert man["overlap"]["val_vs_test"]["identical_sentences"] == 1
    assert "willow" in man["train_word_types"] and "fort" not in man["train_word_types"]
    assert man["stories"]["lw1"]["sequences_by_condition"] == {"sentence": 1, "word_list": 1}


def test_manifest_is_deterministic(bids):
    assert ms.build_manifest(files(bids))["sha256"] == ms.build_manifest(list(reversed(files(bids))))["sha256"]


def test_manifest_refuses_a_task_holding_another_story(bids):
    (bids / "sub-02/ses-0/meg/sub-02_ses-0_task-1_events.tsv").write_text(events_tsv(1, story="lw1"))
    with pytest.raises(ValueError, match="README maps task 1"):
        ms.build_manifest(files(bids))


def test_manifest_flags_a_recording_with_other_words(bids):
    p = bids / "sub-02/ses-0/meg/sub-02_ses-0_task-2_events.tsv"
    p.write_text(p.read_text().replace("'never'", "'always'"))
    man = ms.build_manifest(files(bids))
    assert man["stories"]["easy_money"]["recordings_with_another_word_sequence"] == [p.name]


def test_trial_type_is_parsed_as_a_literal_never_evaluated():
    with pytest.raises(ValueError):
        ms.parse_trial_type("__import__('os').getcwd()")
    assert ms.parse_trial_type("{'kind': 'word', 'word': \"don't\"}")["word"] == "don't"


def test_split_rows_follows_the_story_field_and_refuses_unknown_stories(tmp_path):
    rows = [{"story": s, "i": i} for i, s in enumerate(["lw1", "Cable_Spool_Fort", "easy_money", "the_black_willow",
                                                          "The_Black_Willow"])]
    parts = ms.split_rows(rows)
    assert [r["i"] for r in parts["train"]] == [2, 3, 4] and [r["i"] for r in parts["val"]] == [0]
    assert [r["i"] for r in parts["test"]] == [1]
    with pytest.raises(ValueError, match="story"):
        ms.split_rows([{"story": "drink"}])
    p = tmp_path / "info.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts = ms.split_jsonl(p, tmp_path / "split")
    assert counts["train"]["rows"] == 3 and counts["test"]["stories"] == ["cable_spool_fort"]
    assert len((tmp_path / "split" / "val.jsonl").read_text().splitlines()) == 1


def test_tokenizer():
    assert ms.tokens("Don’t STOP,  the-music!") == ["don't", "stop", "the", "music"]
    assert ms.tokens("'quoted' _x_ 3rd") == ["quoted", "x", "3rd"]
    assert sc.tokens is ms.tokens


# ---- scorer ----------------------------------------------------------------------------------------------------------

def test_bleu1_by_hand():
    refs = [["the", "cat", "sat", "on", "the", "mat"]]
    assert sc.bleu1(refs, [["the", "the", "the"]]) == pytest.approx((2 / 3) * math.exp(1 - 6 / 3))
    assert sc.bleu1(refs, [refs[0]]) == 1.0
    assert sc.bleu1(refs, [[]]) == 0.0
    # corpus BLEU sums before dividing; the sentence mean averages per pair
    refs2 = [["a", "b"], ["c", "d", "e", "f"]]
    hyps2 = [["a", "b"], ["x", "y", "z", "w"]]
    assert sc.bleu1(refs2, hyps2) == pytest.approx(2 / 6)
    assert np.mean([sc.bleu1_sentence(r, h) for r, h in zip(refs2, hyps2)]) == pytest.approx(0.5)


def test_bleu1_sentence_matches_nltk():
    nltk = pytest.importorskip("nltk.translate.bleu_score")
    cases = [("the cat sat on the mat", "the the the"), ("a b c d", "a x c"), ("one two", "one two three four"),
             ("x y z", "x y z")]
    for r, h in cases:
        mine = sc.bleu1_sentence(r.split(), h.split())
        theirs = nltk.sentence_bleu([r.split()], h.split(), weights=(1,))
        assert mine == pytest.approx(theirs)


def test_wer_and_rouge():
    assert sc.wer([["a", "b", "c"]], [["a", "x", "c", "d"]]) == pytest.approx(2 / 3)
    assert sc.rouge1_f(["a", "b", "c", "d"], ["a", "b"]) == pytest.approx(2 * 1 * 0.5 / 1.5)
    s = sc.score(["The cat sat."], ["the cat"])
    assert s["n_pairs"] == 1 and s["n_reference_words"] == 3 and s["n_prediction_words"] == 2


def test_encoded_bleu1_agrees_with_the_plain_one():
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(30)]
    refs = [[vocab[j] for j in rng.integers(0, 30, size=rng.integers(1, 12))] for _ in range(40)]
    hyps = [[vocab[j] for j in rng.integers(0, 30, size=rng.integers(0, 12))] for _ in range(40)]
    enc = sc.Encoded(refs, extra_words=vocab)
    hu = np.repeat(np.arange(40), [len(h) for h in hyps])
    hi = enc.encode([w for h in hyps for w in h])
    assert enc.bleu1(hu, hi) == pytest.approx(sc.bleu1(refs, hyps))
    assert sc.decode(enc, hu, hi, 40) == hyps


def test_random_sentence_control_draws_whole_test_references():
    refs = [["a", "b"], ["c", "d", "e"], ["f"]]
    enc = sc.Encoded(refs)
    hu, hi = sc.random_sentence_draw(enc, np.random.default_rng(1))
    hyps = sc.decode(enc, hu, hi, 3)
    assert all(h in refs for h in hyps)
    same = sc.null("random_sentence", [["a", "b"]] * 5, 0.5, ["a"], ["zzz"], n_draws=20)
    assert same["bleu1_mean"] == 1.0 and same["p"] == 1.0              # identical references: the draw is exact


def test_random_words_control_keeps_word_counts_and_oov_positions():
    refs = [["the", "zebra", "the"], ["a", "quokka"]]
    vocab, other = ["the", "a"], ["zebra", "quokka", "yak"]
    enc = sc.Encoded(refs, extra_words=vocab + other)
    in_vocab = np.array([w in vocab for r in refs for w in r])
    hu, hi = sc.random_words_draw(enc, in_vocab, enc.encode(vocab), enc.encode(other), np.random.default_rng(2))
    hyps = sc.decode(enc, hu, hi, 2)
    assert [len(h) for h in hyps] == [3, 2]
    for r, h in zip(refs, hyps):
        for rw, hw in zip(r, h):
            assert (hw in vocab) == (rw in vocab)
    n = sc.null("random_words", refs, 0.0, vocab, other, n_draws=50, seed=3)
    assert 0 < n["bleu1_mean"] < 1 and n["p"] == pytest.approx(1.0)
    assert n == sc.null("random_words", refs, 0.0, vocab, other, n_draws=50, seed=3)   # seeded


def test_p_value_and_separation_rule():
    assert sc.p_value(0.5, np.zeros(999)) == pytest.approx(1 / 1000)
    assert sc.p_value(0.0, np.zeros(9)) == 1.0
    assert sc.separated([0.20, 0.21, 0.22], 0.10)["separated"]
    assert not sc.separated([0.105, 0.105, 0.105], 0.10)["separated"]          # margin at least 0.01
    assert not sc.separated([0.10, 0.30, 0.20], 0.10)["separated"]             # 2 x seed SD = 0.2


def test_unit_stats_and_reference_overlap():
    u = sc.unit_stats(["the cat sat", "a cat"], ["THE", "A"], {"cat", "the"})
    assert u["n_units"] == 2 and u["n_words"] == 5 and u["oov_positions_vocab250"] == 3
    assert u["oov_positions_train_types"] == 2 and u["words_per_unit"]["max"] == 3
    o = sc.reference_overlap(["The cat.", "dog"], ["the cat", "bird", "Dog!"])
    assert o["test_units_identical_to_a_train_unit"] == 2


def test_read_pairs(tmp_path):
    p = tmp_path / "o.jsonl"
    p.write_text('{"label": "a b", "pred": "a"}\n\n{"label": "c", "pred": ""}\n')
    assert sc.read_pairs(p, "label", "pred") == (["a b", "c"], ["a", ""])
    with pytest.raises(ValueError):
        sc.read_pairs(p, "true", "beam_filled")


# ---- run module ------------------------------------------------------------------------------------------------------

def test_upstream_vocabulary_reads_the_pinned_training_story_file_only(bids, monkeypatch):
    # whatever glob() lists first, the vocabulary comes from task 2 (easy_money), a training story of the split
    monkeypatch.setattr(rm.glob, "glob", lambda pat: pytest.fail("the vocabulary file is pinned, not globbed"))
    v = rm.upstream_vocabulary(bids, size=3)
    assert v["source_file"] == "sub-01_ses-0_task-2_events.tsv" == Path(rm.VOCABULARY_FILE).name
    words = [w.upper() for _, _, t in TEXT[2] for w in t.split()]
    assert v["top_words"] == ["EASY", "MONEY", "IS"]                         # EASY twice; then first-seen order
    assert set(v["other_words"]) == {w for w in words if w not in v["top_words"] and len(w) > 2}


def test_commands_are_upstreams_with_our_split_and_seed(monkeypatch, tmp_path):
    monkeypatch.setattr(rm, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(rm, "workspace", lambda: tmp_path / "ws")
    monkeypatch.setattr(rm, "bids_root", lambda: tmp_path / "gwilliams2022" / "download")
    rid = "20261216T000000Z-mad"
    c = rm.train_cmd("mad", rid, 43)
    assert "--seed=43" in c["argv"] and "--num_train_epochs=5" in c["argv"] and "--mmd=0.1" in c["argv"]
    assert any(a.endswith("split/train.jsonl") for a in c["argv"]) and any(a.endswith("split/val.jsonl") for a in c["argv"])
    n = rm.train_cmd("neuspeech", rid, 42)
    assert "--early_stopping_patience=5" in n["argv"] and "--learning_rate=1e-3" in n["argv"]
    b = rm.train_cmd("beamfill", rid, 44)
    assert b["argv"][2:] == [*rm.BEAMFILL, "--seed", "44"] and "UB2T_DATASET_CONFIGS" in b["env"]
    ev = rm.eval_cmds("mad", rid, 43, dry=True)
    assert len(ev) == 2 and "--teacher_forcing=False" in ev[0]["argv"] and ev[1]["argv"][-1] == "--noise=True"
    eb = rm.eval_cmds("beamfill", rid, 44, dry=True)
    assert "--random_noise_inputs" in eb[0]["argv"] and "--predict_oov" in eb[1]["argv"]
    assert rm.asr_cmd("neuspeech") == [] and "asr_pipeline.py" in rm.asr_cmd("mad")[0]["argv"][1]


def test_best_checkpoints(tmp_path):
    out = tmp_path / "seed42"
    for step, loss in ((1000, 2.0), (2000, 1.5), (3000, 1.7)):
        d = out / "output" / "whisper-base" / f"checkpoint-{step}"
        d.mkdir(parents=True)
    hist = [{"step": s, "eval_loss": l} for s, l in ((1000, 2.0), (2000, 1.5), (3000, 1.7))]
    (out / "output/whisper-base/checkpoint-3000/trainer_state.json").write_text(json.dumps({"log_history": hist}))
    assert rm.best_checkpoint_neuspeech(out).name == "checkpoint-2000"
    for step in (1000, 4000):
        d = out / "output_model" / "seed42_x" / "whisper-base" / f"checkpoint-{step}"
        d.mkdir(parents=True)
        (d / "full_model.pth").write_text("")
    assert rm.best_checkpoint_mad(out).name == "checkpoint-4000"


def test_cpu_stages_refuse_training(monkeypatch):
    monkeypatch.delenv("SYNAPTEXT_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="no model training on CPU"):
        rm.main(["--method", "mad", "--stage", "train", "--resume", "20261216T000000Z-mad", "--device", "cpu"])


# ---- registry --------------------------------------------------------------------------------------------------------

def test_registry_entries_are_wired_to_the_pipeline_and_measured_ones_are_done():
    exps = {e["id"]: e for e in tomllib.loads((REPO / "pipeline/experiments.toml").read_text())["experiment"]}
    pipe = tomllib.loads((REPO / "pipeline/pipelines/megmasc_openvocab.toml").read_text())
    stage_exps = {s.get("experiment") for s in pipe["stage"]}
    for m, spec in rm.METHODS.items():
        e = exps[spec["experiment"]]
        assert e["name"]
        if m == "beamfill":   # not run: the gated Llama-3.2-1B was deferred (SPEC section 10)
            assert e["status"] == "planned" and "finding" not in e
        else:                 # E4.13 and E4.14 ran (SPEC section 11)
            assert e["status"] == "done" and e["finding"]
        if m == "beamfill":
            assert e["criterion"] == "measured_only" and "tolerance_points" not in e
        else:   # MAD Table 2 on the same split, through upstream's own BLEU-1 (pipeline/published/targets.csv)
            assert "criterion" not in e and e["tolerance_points"] == rm.TOL_POINTS
        assert e["module"] == "families.listening_meg.run_megmasc_openvocab" and e["args"][:2] == ["--method", m]
        assert e["methods"] == [spec["method"]] and e["datasets"] == ["gwilliams2022"]
        assert spec["experiment"] in stage_exps
    lock = (REPO / "families/listening_meg/upstream.lock").read_text()
    series = (REPO / "families/listening_meg/patches/series").read_text()
    for spec in rm.METHODS.values():
        assert spec["upstream"] in lock
        for p in spec["patches"]:
            assert (REPO / "families/listening_meg/patches" / p).is_file() and p[:-5] in series


def test_comparison_rows_use_upstreams_own_bleu1_against_the_registered_targets():
    rows = rm.comparison_rows("mad", [0.07, 0.068, 0.072])
    assert [r["target_id"] for r in rows] == ["mad-megmasc-story-bleu1"]
    r = rows[0]
    assert r["metric"] == "bleu1_upstream" and r["condition"] == "test_cable_spool_fort" and r["split_unit"] == "story"
    assert r["measured"] == pytest.approx(0.07) and r["gap_points"] == pytest.approx(100 * (0.07 - r["published"]), abs=0.01)
    assert r["meets_criterion"] == (abs(r["gap_points"]) <= rm.TOL_POINTS)
    assert r["seed_sd_points"] == pytest.approx(100 * 0.002, abs=0.01)   # sample SD of 0.07, 0.068, 0.072: 0.002
    assert rm.comparison_rows("mad", [0.07])[0]["seed_sd_points"] is None   # one seed has no spread
    missing = rm.comparison_rows("neuspeech", [0.05, None, 0.05])
    assert len(missing) == 1 and missing[0]["measured"] is None and missing[0]["meets_criterion"] is False
    assert rm.comparison_rows("beamfill", [0.1, 0.1, 0.1]) == []


def test_upstream_metrics_files(tmp_path):
    (tmp_path / "orig_res.jsonl").write_text("")
    assert rm.upstream_metrics("mad", tmp_path / "orig_res.jsonl") is None
    (tmp_path / "res.json").write_text(json.dumps({"bleu-1": 0.07}))
    assert rm.upstream_metrics("mad", tmp_path / "orig_res.jsonl") == {"bleu-1": 0.07}
    (tmp_path / "ns.jsonl").write_text("")
    (tmp_path / "ns.json").write_text(json.dumps({"bleu-1": 0.05}))
    assert rm.upstream_metrics("neuspeech", tmp_path / "ns.jsonl") == {"bleu-1": 0.05}
    assert rm.upstream_metrics("beamfill", tmp_path / "ns.jsonl") is None


def test_path_patches_redirect_every_write_into_the_bids_download():
    """At their pinned commits, MAD's process_dataset/gwilliams2023_process.py derives an output path with
    `.replace('download', replace_folder)` at 3 places and NeuSpeech's at 4; the paths patches redirect each one to the
    output root, and none is left. The first MAD runs stopped on the one mad_01 had missed (the per-recording
    info.jsonl, written into a directory under the dataset that nothing creates)."""
    pdir = REPO / "families/listening_meg/patches"
    for patch, sites in (("mad_01_paths_seed.diff", 3), ("neuspeech1_01_paths_seed.diff", 4)):
        lines = (pdir / patch).read_text().splitlines()
        removed = [ln for ln in lines if ln.startswith("-") and not ln.startswith("---") and "replace('download'" in ln]
        added = [ln for ln in lines if ln.startswith("+") and not ln.startswith("+++")]
        assert len(removed) == sites, patch
        assert not any("replace('download'" in ln for ln in added), patch
        assert sum("out_root" in ln for ln in added) >= sites, patch


def test_a_failed_upstream_step_prints_the_end_of_its_log(tmp_path, capsys):
    """The upstream log stays on the node; a failed step must put its last lines in the job output, or the job says
    only "upstream exited 1" (MAD's first training attempts, run plum_longan_pkmwcdjjjr)."""
    import sys

    log = tmp_path / "logs" / "train.log"
    code = "import sys; print('\\n'.join(f'line {i}' for i in range(100))); print('ValueError: boom'); sys.exit(3)"
    c = {"cwd": str(tmp_path), "env": {}, "_env": dict(__import__("os").environ), "argv": [sys.executable, "-c", code]}
    with pytest.raises(SystemExit, match="upstream exited 3"):
        rm.run_cmd(c, log, dry=False)
    err = capsys.readouterr().err
    assert "ValueError: boom" in err and "line 99" in err
    assert "line 50\n" not in err  # only the end: TAIL_LINES lines


def test_mad_trains_from_its_repository_root_and_writes_the_seed_directory(monkeypatch, tmp_path):
    """MAD's code reads layout.pkl, metrics/bleu.py and a configuration file relative to its
    repository root; trained from each seed's directory it stopped on the first of them (runs plum_longan_pkmwcdjjjr,
    great_arm_2r90hz8t8p). It trains from the root, as exp_main.sh runs it, and patch mad_02 sends finetune.py's
    output_model/ to the seed's directory, where the checkpoint glob looks."""
    monkeypatch.setattr(rm, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(rm, "workspace", lambda: tmp_path / "ws")
    c = rm.train_cmd("mad", "20261216T000000Z-mad", 42)
    assert c["cwd"] == rm.clone_dir("mad") and c["argv"][1] == "finetune.py"
    assert c["env"] == {"MAD_OUTPUT_ROOT": str(rm.seed_dir("mad", "20261216T000000Z-mad", 42))}
    diff = (REPO / "families/listening_meg/patches/mad_02_output_root.diff").read_text()
    assert "-output_dir=f'output_model/{run_name}'" in diff
    assert "+output_dir=os.path.join(os.environ.get('MAD_OUTPUT_ROOT', '.'), f'output_model/{run_name}')" in diff
    assert rm.METHODS["mad"]["patches"] == ["mad_01_paths_seed.diff", "mad_02_output_root.diff",
                                           "mad_03_encoder_mel_length.diff"]


def test_the_failure_tail_masks_api_key_shaped_tokens(tmp_path, capsys):
    """MAD's repository ships an API key for an augmentation client it never calls; no job output repeats one."""
    import os
    import sys

    fake = "sk-" + "A1b2C3d4" * 6
    path = "sub-0_ses-3_task-Sherlock2_run-1_proc-bads+headpos_meg.h5"
    code = f"import sys; print('client key {fake} here'); print('{path}'); sys.exit(1)"
    c = {"cwd": str(tmp_path), "env": {}, "_env": dict(os.environ), "argv": [sys.executable, "-c", code]}
    with pytest.raises(SystemExit):
        rm.run_cmd(c, tmp_path / "x.log", dry=False)
    err = capsys.readouterr().err
    assert fake not in err and "client key sk-<redacted> here" in err and path in err


def test_mad_encodes_its_speech_mels_at_whispers_input_length():
    """MAD's preprocessing writes 3750-frame mels (hop_length=128) and its MMD loss encodes them with Whisper's encoder,
    which takes 3000 frames (run bubbly_forest_p2jkvxmvjb stopped there). Patch mad_03 cuts them in that call only."""
    diff = (REPO / "families/listening_meg/patches/mad_03_encoder_mel_length.diff").read_text()
    removed = [ln for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    added = [ln for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert len(removed) == 1 and "get_encoder_output(input_features=mel_spec," in removed[0]
    assert sum("input_features=mel_spec[..., :2 * self.config.max_source_positions]" in ln for ln in added) == 1
    assert "+++ b/utils/load_model.py" in diff


def test_neuspeech_evaluation_decodes_in_the_trained_language():
    """NeuSpeech's evaluation.py left generate() to detect a language per sample for English; transformers 4.39.3
    refuses a batch whose samples differ (every seed's evaluation in runs plum_longan_pkmwcdjjjr and
    bubbly_forest_p2jkvxmvjb). Patch neuspeech1_03 passes the trained language and task."""
    diff = (REPO / "families/listening_meg/patches/neuspeech1_03_eval_language.diff").read_text()
    assert "+++ b/evaluation.py" in diff
    removed = [ln[1:].strip() for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    assert removed == ["generation_kwargs={}"]
    assert any('generation_kwargs={"language": args.language.lower(), "task": args.task}' in ln
               for ln in diff.splitlines() if ln.startswith("+"))
    assert rm.METHODS["neuspeech"]["patches"][-1] == "neuspeech1_03_eval_language.diff"


def test_the_whisper_env_holds_what_neuspeechs_evaluation_scores_with():
    """NeuSpeech's evaluation.py scores METEOR (NLTK's WordNet) and BERTScore (roberta-large); its first evaluations
    (run crimson_wolf_rqxg1k7b3z) stopped on the missing WordNet. The whisper env step fetches both and checks them."""
    sh = (REPO / "families/listening_meg/setup_openvocab.sh").read_text()
    whisper_fetch = sh[sh.index("fetch_models() {"):].split("    ub2t)")[0]
    assert "NLTK_PKGS[@]" in whisper_fetch and "wordnet.synsets('dog')" in whisper_fetch
    assert '"${RB_HF%@*}"' in whisper_fetch and "--cache-as roberta-large" in whisper_fetch
    assert "NLTK_PKGS=(wordnet omw-1.4 punkt)" in sh
    cached = sh[sh.index("models_cached() {"):].split("    ub2t)")[0]
    assert "corpora/wordnet.zip" in cached and "roberta-large" in cached
    assert 'NLTK_DATA": str(ws / "cache" / "nltk")' in (REPO / "families/listening_meg/run_megmasc_openvocab.py").read_text()
