"""E4.13-E4.15, open-vocabulary decoding on the MEG-MASC story split (families/listening_meg/SPEC.md "Open-vocabulary
decoding on the MAD story split"): the split manifest and its overlap check, the scorer and the two text controls, the
upstream commands, the checkpoint choice, the ASR check, the stage files and the record's fields, and the registry
entries. Tiny inputs only: no data, no upstream clone, no GPU."""
import hashlib
import json
import math
import os
import sys
import types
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
        # the body the records' manifest_sha256 hashes: no story key is dropped, so a rerun gives the same sha256
        assert set(info) == {"task", "role", "n_recordings", "subjects", "recordings", "text_from",
                             "sequences_by_condition", "n_words_sentences", "n_words_word_lists", "n_unique_sentences",
                             "n_word_types", "recordings_with_another_word_sequence"}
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


def test_manifest_stops_on_a_recording_with_other_words(bids):
    """All recordings of a story carry one word sequence (one synthesised audio per story, SPEC section 2): a recording
    with another stops the manifest, naming the story, that recording and the one the text is taken from, and no
    word."""
    p = bids / "sub-02/ses-0/meg/sub-02_ses-0_task-2_events.tsv"
    p.write_text(p.read_text().replace("'never'", "'always'"))
    with pytest.raises(ValueError, match="easy_money") as e:
        ms.build_manifest(files(bids))
    msg = str(e.value)
    assert p.name in msg and "sub-01_ses-0_task-2_events.tsv" in msg
    assert "never" not in msg and "always" not in msg
    assert "task-1" not in msg and "task-3" not in msg            # only the differing story's recordings


def test_manifest_stops_on_a_recording_missing_a_sequence(bids):
    p = bids / "sub-02/ses-0/meg/sub-02_ses-0_task-3_events.tsv"
    p.write_text("".join(ln for ln in p.read_text().splitlines(keepends=True) if "'word_list'" not in ln))
    with pytest.raises(ValueError, match=r"the_black_willow.*sub-02_ses-0_task-3_events\.tsv"):
        ms.build_manifest(files(bids))


def test_manifest_compares_word_sequences_on_the_bench_tokenizer(bids):
    """Case and punctuation are no difference: the signature is built on tokens()."""
    p = bids / "sub-02/ses-0/meg/sub-02_ses-0_task-2_events.tsv"
    p.write_text(p.read_text().replace("'never'", "'Never,'"))
    assert ms.build_manifest(files(bids))["stories"]["easy_money"]["recordings_with_another_word_sequence"] == []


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


def ckpt(root, step, losses=None, full=False, state=True):
    """A Trainer checkpoint directory: trainer_state.json with the evaluations up to its step (as the Trainer writes
    it, after that step's evaluation), and for MAD the full_model.pth utils/callback.py writes."""
    d = root / f"checkpoint-{step}"
    d.mkdir(parents=True)
    if state:
        hist = [e for s, x in sorted((losses or {}).items()) if s <= step
                for e in ({"loss": 0.5, "step": s - 500}, {"eval_loss": x, "epoch": s / 1000, "step": s})]
        (d / "trainer_state.json").write_text(json.dumps({"log_history": hist, "best_model_checkpoint": None}))
    if full:
        (d / "full_model.pth").write_bytes(b"")
    return d


NS = "output/whisper-base"


def test_neuspeech_evaluates_the_saved_checkpoint_with_the_lowest_validation_loss(tmp_path):
    """Upstream's callback saves step s only after the evaluation at s - 1000 was the lowest so far, so checkpoint-1000
    is never written and checkpoint-2000 always is (SPEC section 4, note)."""
    out = tmp_path / "seed42"
    losses = {1000: 2.0, 2000: 1.5, 3000: 1.7}
    d2, d3 = ckpt(out / NS, 2000, losses), ckpt(out / NS, 3000, losses)
    c = rm.checkpoint_choice("neuspeech", out)
    assert c == {"path": d2, "step": 2000, "eval_loss_at_step": 1.5, "lowest_eval_step": 2000, "lowest_eval_loss": 1.5,
                 "lowest_is_saved": True, "saved_steps": [2000, 3000], "incomplete_dirs": []}
    assert rm.best_checkpoint_neuspeech(out) == d2 and rm.latest_trainer_checkpoint("neuspeech", out) == d3
    assert "never saved" not in rm.choice_line(c)


def test_a_lowest_loss_at_a_step_upstream_never_saved_is_recorded_not_refused(tmp_path):
    out = tmp_path / "seed42"
    d2 = ckpt(out / NS, 2000, {1000: 1.4, 2000: 1.5})
    c = rm.checkpoint_choice("neuspeech", out)
    assert c["path"] == d2 and c["step"] == 2000 and c["eval_loss_at_step"] == 1.5
    assert (c["lowest_eval_step"], c["lowest_eval_loss"], c["lowest_is_saved"]) == (1000, 1.4, False)
    assert "step 1000" in rm.choice_line(c) and "never saved" in rm.choice_line(c)


def test_incomplete_checkpoints_are_listed_and_never_chosen_or_resumed(tmp_path):
    out = tmp_path / "seed42"
    losses = {1000: 2.0, 2000: 1.5, 3000: 1.7, 4000: 1.2, 5000: 1.1}
    d2, d3 = ckpt(out / NS, 2000, losses), ckpt(out / NS, 3000, losses)
    cut = ckpt(out / NS, 4000, state=False)                      # preempted before the Trainer wrote its state
    torn = ckpt(out / NS, 5000, losses)
    (torn / "trainer_state.json").write_text('{"log_history": [{"eval_loss"')   # preempted while writing it
    (out / NS / "checkpoint-final").mkdir()                       # upstream's save after training: not a step
    c = rm.checkpoint_choice("neuspeech", out)
    assert c["path"] == d2 and c["saved_steps"] == [2000, 3000] and c["incomplete_dirs"] == [str(cut), str(torn)]
    assert rm.latest_trainer_checkpoint("neuspeech", out) == d3
    assert "2 incomplete" in rm.choice_line(c)


def test_mad_chooses_among_checkpoints_holding_full_model_across_its_run_directories(tmp_path):
    """MAD writes a run directory per launch (a resumed seed has two); its evaluation.py loads full_model.pth."""
    out = tmp_path / "seed42"
    a, b = out / "output_model/seed42_1217_0508/whisper-base", out / "output_model/seed42_1217_1238/whisper-base"
    losses = {1000: 2.0, 2000: 1.5, 3000: 1.7, 4000: 1.45, 5000: 1.6}
    a2, _ = ckpt(a, 2000, losses, full=True), ckpt(a, 3000, losses, full=True)
    a4 = ckpt(a, 4000, losses)                                    # no full_model.pth: incomplete for MAD
    b5 = ckpt(b, 5000, losses, full=True)
    b6 = ckpt(b, 6000, full=True, state=False)
    c = rm.checkpoint_choice("mad", out)
    assert c == {"path": a2, "step": 2000, "eval_loss_at_step": 1.5, "lowest_eval_step": 4000,
                 "lowest_eval_loss": 1.45, "lowest_is_saved": False, "saved_steps": [2000, 3000, 5000],
                 "incomplete_dirs": [str(a4), str(b6)]}
    assert rm.best_checkpoint_mad(out) == a2
    assert rm.latest_trainer_checkpoint("mad", out) == b5         # patch mad_04 loads its full_model.pth
    assert rm.latest_trainer_checkpoint("beamfill", out) is None


def test_the_checkpoint_choice_refuses_what_it_cannot_decide(tmp_path):
    out = tmp_path / "dup"
    losses = {1000: 2.0, 2000: 1.5, 3000: 1.7}
    for run in ("seed42_a", "seed42_b"):
        ckpt(out / "output_model" / run / "whisper-base", 3000, losses, full=True)
    with pytest.raises(SystemExit, match="two complete checkpoints at step 3000"):
        rm.checkpoint_choice("mad", out)
    out = tmp_path / "none"
    ckpt(out / NS, 2000, state=False)
    with pytest.raises(SystemExit, match="no complete checkpoint"):
        rm.checkpoint_choice("neuspeech", out)
    with pytest.raises(SystemExit, match="no complete checkpoint"):
        rm.best_checkpoint_neuspeech(out)
    assert rm.best_checkpoint_neuspeech(out, dry=True).name == "checkpoint-<best>"   # a dry run prints a placeholder
    out = tmp_path / "noeval"
    ckpt(out / NS, 2000)
    with pytest.raises(SystemExit, match="logs no eval_loss"):
        rm.checkpoint_choice("neuspeech", out)
    out = tmp_path / "nan"
    ckpt(out / NS, 2000, {1000: float("nan"), 2000: 1.5})
    with pytest.raises(SystemExit, match="not finite"):
        rm.checkpoint_choice("neuspeech", out)


def test_mad_outputs_need_exactly_one_result_file_per_condition(tmp_path):
    out = tmp_path / "seed42"
    ck = ckpt(out / "output_model/seed42_a/whisper-base", 2000, {1000: 2.0, 2000: 1.5}, full=True)
    for run in ("seed42_a", "seed42_b"):
        p = ck / "results" / run / "orig_formal_test_resultspost_processing.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text("")
    with pytest.raises(SystemExit, match="2 real-input and 0 noise-input result files"):
        rm.outputs("mad", out)
    (ck / "results" / "seed42_b" / "orig_formal_test_resultspost_processing.jsonl").unlink()
    (ck / "results" / "seed42_b").rmdir()
    noise = ck / "results" / "noise" / "seed42_a" / "orig_formal_test_resultspost_processing_noise.jsonl"
    noise.parent.mkdir(parents=True)
    noise.write_text("")
    found = rm.outputs("mad", out)
    assert found == {"real": ck / "results/seed42_a/orig_formal_test_resultspost_processing.jsonl", "noise": noise}


def wav(path, n=64):
    """A complete RIFF/WAVE file as libsndfile closes one: its RIFF size is the file size minus 8."""
    data = b"\0\0" * n
    body = b"WAVE" + b"fmt " + (16).to_bytes(4, "little") + bytes(16) + b"data" + len(data).to_bytes(4, "little") + data
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)


def transcription(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"language": "en", "segments": [{"text": "x", "words": [{"word": "x"}]}]}))


@pytest.fixture
def asr(monkeypatch, tmp_path):
    """The story audio (two inputs upstream's asr_pipeline.py takes, two it skips) and MAD's asr output directory."""
    monkeypatch.setattr(rm, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(rm, "workspace", lambda: tmp_path / "ws")
    monkeypatch.setattr(rm, "bids_root", lambda: tmp_path / "gwilliams2022" / "download")
    audio_in, audio_out = rm.asr_paths()
    audio_in.mkdir(parents=True)
    for name in ("a.wav", "b.v2.wav", "c.WAV", "notes.txt"):
        (audio_in / name).write_bytes(b"")
    return audio_in, audio_out


def complete_labels(audio_out, stems=("a_16kHz", "b_16kHz")):
    for s in stems:
        wav(audio_out / "wav16" / f"{s}.wav")
        transcription(audio_out / "transcription" / f"{s}.json")


def test_asr_outputs_are_named_as_upstream_names_them(asr):
    audio_in, _ = asr
    assert rm.asr_expected(audio_in) == ["a_16kHz", "b_16kHz"]   # stem before the first '.'; 'WAV' is not 'wav'
    (audio_in / "b.wav").write_bytes(b"")
    with pytest.raises(SystemExit, match="3 .wav inputs give 2 distinct output names"):
        rm.asr_expected(audio_in)


def test_asr_counts_missing_and_truncated_outputs(asr):
    audio_in, audio_out = asr
    assert len(rm.asr_missing(audio_in, audio_out)) == 4
    complete_labels(audio_out)
    assert rm.asr_missing(audio_in, audio_out) == []
    w = audio_out / "wav16" / "b_16kHz.wav"
    w.write_bytes(w.read_bytes()[:-10])                                        # cut off while written
    j = audio_out / "transcription" / "b_16kHz.json"
    j.write_text(j.read_text()[:20])                                           # json.dump cut off
    assert rm.asr_missing(audio_in, audio_out) == [str(w), str(j)]
    j.write_text(json.dumps({"language": "en", "segments": [{"text": "x"}]}))   # no words: prepare cannot read it
    assert rm.asr_missing(audio_in, audio_out) == [str(w), str(j)]


def test_asr_stage_runs_upstream_again_only_when_outputs_are_missing(asr):
    """A cut-off asr run leaves transcription/ behind with files missing or truncated; the stage runs upstream again
    over every input (it has no skip) and exits 0 only on complete labels, so a pipeline marks it done only then."""
    audio_in, audio_out = asr
    calls = []
    complete_labels(audio_out)
    rm.asr_stage(calls.append, dry=False)
    assert calls == []                                                         # complete: not run again
    (audio_out / "transcription" / "a_16kHz.json").unlink()
    with pytest.raises(SystemExit, match="labels are incomplete"):
        rm.asr_require_complete()                                              # MAD's prepare refuses
    rm.asr_stage(lambda cmds: (calls.append(cmds), complete_labels(audio_out)), dry=False)
    assert len(calls) == 1 and "process_dataset/asr_pipeline.py" in calls[0][0]["argv"]
    rm.asr_require_complete()
    (audio_out / "wav16" / "b_16kHz.wav").unlink()
    with pytest.raises(SystemExit, match="upstream exited 0, but 1 of 4 outputs"):
        rm.asr_stage(calls.append, dry=False)                                  # upstream wrote nothing
    assert len(calls) == 2


def test_every_stage_runs_upstream_offline_and_without_a_hugging_face_token(monkeypatch, tmp_path):
    """Setup fetched every Hugging Face file at its pinned revision; offline, upstream loads those, never the hub's
    current main (NeuSpeech's argv says --local_files_only=False, as upstream gives it), and needs no token."""
    monkeypatch.setattr(rm, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(rm, "workspace", lambda: tmp_path / "ws")
    monkeypatch.setattr(rm, "bids_root", lambda: tmp_path / "gwilliams2022" / "download")
    monkeypatch.setenv("HF_TOKEN", "a-token")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "another")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    for m in rm.METHODS:
        env = rm.base_env(m)
        assert {k: env[k] for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE",
                                    "HF_EVALUATE_OFFLINE")} == dict.fromkeys(rm.HF_OFFLINE, "1"), m
        assert "HF_TOKEN" not in env and "HUGGING_FACE_HUB_TOKEN" not in env, m
        assert env["HF_HOME"] == str(tmp_path / "ws" / "cache" / "hf")
    assert os.environ["HF_TOKEN"] == "a-token"                                 # this process's own env is unchanged
    assert "--local_files_only=False" in rm.NEUSPEECH_TRAIN and "--local_files_only=False" in rm.NEUSPEECH_EVAL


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
        else:   # MAD Table 2 on the same split (pipeline/published/targets.csv)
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


def test_comparison_rows_hold_each_methods_metric_against_the_registered_targets():
    rows = rm.comparison_rows("mad", [0.07, 0.068, 0.072])
    assert [r["target_id"] for r in rows] == ["mad-megmasc-story-bleu1-corpus"]
    r = rows[0]
    assert r["metric"] == rm.mad_bleu.CORPUS == "bleu1_corpus_notebook"   # not the 'bleu-1' of MAD's evaluation.py
    assert r["condition"] == "test_cable_spool_fort" and r["split_unit"] == "story"
    assert r["measured"] == pytest.approx(0.07) and r["gap_points"] == pytest.approx(100 * (0.07 - r["published"]), abs=0.01)
    assert r["meets_criterion"] == (abs(r["gap_points"]) <= rm.TOL_POINTS)
    assert r["seed_sd_points"] == pytest.approx(100 * 0.002, abs=0.01)   # sample SD of 0.07, 0.068, 0.072: 0.002
    assert rm.comparison_rows("mad", [0.07])[0]["seed_sd_points"] is None   # one seed has no spread
    missing = rm.comparison_rows("neuspeech", [0.05, None, 0.05])
    assert len(missing) == 1 and missing[0]["measured"] is None and missing[0]["meets_criterion"] is False
    assert missing[0]["target_id"] == "neuspeech-megmasc-story-bleu1" and missing[0]["metric"] == "bleu1_upstream"
    assert rm.comparison_rows("beamfill", [0.1, 0.1, 0.1]) == []


def test_each_method_compares_its_own_corpus_bleu1():
    """One seed's scores hold the 'bleu-1' upstream's evaluation.py saved and, for MAD, the notebook's corpus BLEU-1:
    MAD's row takes the corpus value, NeuSpeech's stays on the 'bleu-1' of its evaluation.py (a corpus BLEU-1 too)."""
    real = {"bleu1": 0.053, "upstream_own_metrics": {"bleu-1": 0.04}, rm.mad_bleu.CORPUS: 0.054}
    assert rm.compared_bleu1("mad", real) == 0.054 and rm.compared_bleu1("neuspeech", real) == 0.04
    assert rm.compared_bleu1("mad", {"upstream_own_metrics": {"bleu-1": 0.04}}) is None   # never the sentence mean
    assert rm.compared_bleu1("neuspeech", {"bleu1": 0.053}) is None


def test_a_target_that_registers_another_metric_is_refused(monkeypatch):
    monkeypatch.setitem(rm.COMPARED, "mad", "bleu1_upstream")
    with pytest.raises(SystemExit, match="mad-megmasc-story-bleu1-corpus registers bleu1_corpus_notebook, not bleu1_up"):
        rm.comparison_rows("mad", [0.07, 0.068, 0.072])


def test_upstream_metrics_files(tmp_path):
    (tmp_path / "orig_res.jsonl").write_text("")
    assert rm.upstream_metrics("mad", tmp_path / "orig_res.jsonl") is None
    (tmp_path / "res.json").write_text(json.dumps({"bleu-1": 0.07}))
    assert rm.upstream_metrics("mad", tmp_path / "orig_res.jsonl") == {"bleu-1": 0.07}
    (tmp_path / "ns.jsonl").write_text("")
    (tmp_path / "ns.json").write_text(json.dumps({"bleu-1": 0.05}))
    assert rm.upstream_metrics("neuspeech", tmp_path / "ns.jsonl") == {"bleu-1": 0.05}
    assert rm.upstream_metrics("beamfill", tmp_path / "ns.jsonl") is None


def test_the_train_stage_logs_each_start_and_writes_its_stage_file_after_upstream_exits_0(monkeypatch, tmp_path):
    monkeypatch.setattr(rm, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(rm, "workspace", lambda: tmp_path / "ws")
    rid = "20261218T000000Z-mad"
    att, st = rm.attempts_file("mad", rid, 42), rm.stage_file("mad", rid, 42, "train")

    def fail(cmds, log):
        raise SystemExit("upstream exited 1")

    with pytest.raises(SystemExit):
        rm.train_seed("mad", rid, 42, fail, "cuda", {"index": 3}, dry=False)
    assert len(att.read_text().splitlines()) == 1 and not st.exists()       # a failed attempt: logged, no stage file
    seen = []
    rm.train_seed("mad", rid, 42, lambda cmds, log: seen.append(len(att.read_text().splitlines())), "cuda",
                  {"index": 3}, dry=False)
    assert seen == [2]                                                       # logged before upstream starts
    s = json.loads(st.read_text())
    assert s["attempts"] == 2 and s["resume_from"] == [None, None]
    assert s["device"] == "cuda" and s["gpu"] == {"index": 3} and s["upstream_env"]["env"] == "listening_meg_whisper"
    assert s["first_start"] <= s["start"] <= s["end"] and s["secs"] >= 0
    assert not st.with_name(st.name + ".tmp").exists()
    rm.train_seed("mad", rid, 43, lambda cmds, log: None, "cuda", None, dry=True)
    assert not rm.seed_dir("mad", rid, 43).exists()                          # a dry run writes nothing


GPU = {"bench_granted": [2], "bench_job": "job-1", "mem_cap_mib": None, "gpu_name": "NVIDIA A100-SXM4-80GB"}
NS_RID = "20261218T000000Z-neuspeech"


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def ns_run(tmp_path, bids, monkeypatch, seeds=(42, 43), subjects=("01", "02")):
    """A finished NeuSpeech run in miniature: the split manifest, split/{train,test}.jsonl as upstream's preprocessing
    writes their rows (subj, MEG segment path, sentence), two saved checkpoints per seed with upstream's test texts
    under the lower-loss one, and the stage files the train and eval stages write (upstream itself not run)."""
    monkeypatch.setattr(rm, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(rm, "workspace", lambda: tmp_path / "ws")
    monkeypatch.setattr(rm, "bids_root", lambda: bids)
    full = rm.upstream_vocabulary

    def vocabulary(root, size=4):   # a 4-word vocabulary, so that the tiny story leaves other words to draw from
        return full(root, size)

    vocabulary.__doc__ = full.__doc__
    monkeypatch.setattr(rm, "upstream_vocabulary", vocabulary)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "split.json").write_text(json.dumps(ms.build_manifest(files(bids))))
    texts = [t for _, _, t in TEXT[1]]                                       # the test story's sequences
    rows = [{"sentence": t.capitalize() + ".", "subj": int(sub), "story": "cable_spool_fort",
             "eeg": {"path": f"/pre/sub-{sub}/ses-0/meg/sub-{sub}_ses-0_task-1_senid_{i}_meg.npy", "sr": 200}}
            for sub in subjects for i, t in enumerate(texts)]
    write_jsonl(rm.split_dir("neuspeech") / "test.jsonl", rows)
    write_jsonl(rm.split_dir("neuspeech") / "train.jsonl", [{"sentence": t} for _, _, t in TEXT[2] + TEXT[3]])
    # Whisper's decoding re-spaces the label: compared on letters and digits
    labels = [r["sentence"].lower().replace(".", " .") for r in rows]
    for s in seeds:
        root = rm.seed_dir("neuspeech", NS_RID, s) / NS
        losses = {1000: 2.0, 2000: 1.5, 3000: 1.7}
        ck, _ = ckpt(root, 2000, losses), ckpt(root, 3000, losses)
        write_jsonl(ck / "formal_test_resultsno_post_processing.jsonl",
                    [{"label": x, "pred": "the man walked"} for x in labels])
        write_jsonl(ck / "formal_test_resultsno_post_processing_noise.jsonl",
                    [{"label": x, "pred": "the"} for x in labels])
        (ck / "formal_test_resultsno_post_processing.json").write_text(json.dumps({"bleu-1": 0.2}))
        rm.train_seed("neuspeech", NS_RID, s, lambda cmds, log: None, "cuda", GPU, dry=False)
        rm.eval_seed("neuspeech", NS_RID, s, lambda cmds, log: None, "cuda", GPU, dry=False)
    return rows


@pytest.fixture
def record(monkeypatch):
    """What aggregate() hands to write_record (it imports it when called)."""
    import synaptext.records
    got = {}

    def fake(family, method, run_id, payload, root=None):
        got.clear()
        got.update(payload)
        return Path("/nonexistent") / f"{run_id}.json"

    monkeypatch.setattr(synaptext.records, "write_record", fake)
    return got


def set_times(seed, **stages):
    for stage, values in stages.items():
        p = rm.stage_file("neuspeech", NS_RID, seed, stage)
        p.write_text(json.dumps({**json.loads(p.read_text()), **values}))


def test_the_record_holds_device_card_wall_time_participants_and_the_checkpoint_choice(tmp_path, bids, monkeypatch,
                                                                                      record):
    ns_run(tmp_path, bids, monkeypatch)
    set_times(42, train={"first_start": 1000.0}, eval={"end": 5000.0})
    set_times(43, train={"first_start": 1100.0}, eval={"end": 5600.0})
    rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)
    r = record
    assert r["device"] == "cuda" and r["gpu"] == {"42": {"train": GPU, "eval": GPU}, "43": {"train": GPU, "eval": GPU}}
    assert r["upstream_env"] == {"env": "listening_meg_whisper"}          # no env python here: versions unread
    assert r["wall_secs"] == 4600                                            # first training start to last eval end
    inv = r["seed_invocations"]["42"]
    root = rm.seed_dir("neuspeech", NS_RID, 42) / NS
    assert inv["train_attempts"] == 1 and inv["train_resumed_from"] == [str(root / "checkpoint-3000")]
    assert {"train_start_utc", "train_end_utc", "train_secs", "eval_start_utc", "eval_end_utc", "eval_secs"} <= set(inv)
    assert r["aggregate"]["device"] == "cpu" and "invocations" not in r     # the pages sum `invocations`
    assert r["n_test_units"] == 6 and r["n_participants"] == 2 and r["subjects"] == ["sub-01", "sub-02"]
    assert r["test_units"] == {
        "from": r["test_units"]["from"], "by_participant": {"sub-01": 3, "sub-02": 3},
        "by_recording": {"sub-01_ses-0": 3, "sub-02_ses-0": 3}, "recordings_with_units": 2,
        "recordings_of_test_story": 2, "recordings_without_units": [], "participants_of_test_story": 2,
        "sequences_per_recording_in_manifest": 3}
    assert "excluded_recordings" not in r
    assert r["per_seed"]["43"]["checkpoint"] == {
        "path": str(rm.seed_dir("neuspeech", NS_RID, 43) / NS / "checkpoint-2000"), "step": 2000,
        "eval_loss_at_step": 1.5, "lowest_eval_step": 2000, "lowest_eval_loss": 1.5, "lowest_is_saved": True,
        "saved_steps": [2000, 3000], "incomplete_dirs": []}
    assert r["per_seed"]["42"]["files"]["real"].startswith(str(root / "checkpoint-2000"))
    assert r["patches"] == rm.METHODS["neuspeech"]["patches"] and r["comparison"] == []   # not the full seed set
    ev = json.loads(rm.stage_file("neuspeech", NS_RID, 42, "eval").read_text())
    assert ev["checkpoint"] == str(root / "checkpoint-2000") and len(ev["test_jsonl_sha256"]) == 64


def test_mads_record_compares_the_corpus_bleu1_and_names_the_sentence_mean(tmp_path, bids, monkeypatch, record):
    """A finished MAD run in miniature, three seeds. Its record's comparison row holds the notebook's corpus BLEU-1;
    the 'bleu-1' MAD's evaluation.py saved stays beside it, under a name that says it is a mean over windows."""
    ns_run(tmp_path, bids, monkeypatch, seeds=())                            # the split manifest and the paths
    rid = "20261228T000000Z-mad"
    texts = ["The man walked home.", "A spool of cable sat in the fort."]
    rows = [{"sentence": t, "subj": int(sub), "story": "cable_spool_fort",
             "eeg": {"path": f"/pre/sub-{sub}/ses-0/meg/sub-{sub}_ses-0_task-1_senid_{i}_meg.npy", "sr": 120}}
            for sub in ("01", "02") for i, t in enumerate(texts)]
    write_jsonl(rm.split_dir("mad") / "test.jsonl", rows)
    write_jsonl(rm.split_dir("mad") / "train.jsonl", [{"sentence": t} for _, _, t in TEXT[2] + TEXT[3]])
    corpus, mean = {42: 0.07, 43: 0.068, 44: 0.072}, {42: 0.04, 43: 0.038, 44: 0.042}
    for s in rm.SEEDS:
        run = f"seed{s}_a"
        ck = ckpt(rm.seed_dir("mad", rid, s) / "output_model" / run / "whisper-base", 2000, {1000: 2.0, 2000: 1.5},
                  full=True)
        for d, end in ((ck / "results" / run, ""), (ck / "results" / "noise" / run, "_noise")):
            write_jsonl(d / f"orig_formal_test_resultspost_processing{end}.jsonl",
                        [{"pred": "the man", "label": r["sentence"]} for r in rows])
            (d / f"formal_test_resultspost_processing{end}.json").write_text(
                json.dumps({"bleu-1": mean[s] - (0.01 if end else 0)}))
        rm.train_seed("mad", rid, s, lambda cmds, log: None, "cuda", GPU, dry=False)
        rm.eval_seed("mad", rid, s, lambda cmds, log: None, "cuda", GPU, dry=False)
    ran = []

    def score_files(python, paths, env=None):                                # MAD's env is not here
        ran.append((python, [p.name for p in paths], "HF_TOKEN" in env))
        s = int(paths[0].parent.name[4:6])
        return {"env": {}, "scores": [
            {"n_pairs": 4, "notebook": {"corpus": corpus[s] - d, "sentence_mean": 0.041 - d},
             "evaluation": {"corpus": 0.069 - d, "sentence_mean": mean[s] - d}} for d in (0, 0.01)]}

    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setattr(rm.mad_bleu, "score_files", score_files)
    rm.aggregate("mad", rid, list(rm.SEEDS), dry=False)
    r = record
    assert [x[0] for x in ran] == [rm.env_python("mad")] * 3 and not any(x[2] for x in ran)
    assert ran[0][1] == ["orig_formal_test_resultspost_processing.jsonl",
                         "orig_formal_test_resultspost_processing_noise.jsonl"]
    row, = r["comparison"]
    assert row["target_id"] == "mad-megmasc-story-bleu1-corpus" and row["metric"] == "bleu1_corpus_notebook"
    assert row["measured"] == pytest.approx(0.07) and row["seed_sd_points"] == pytest.approx(0.2)
    s = r["summary"]
    assert s["bleu1_corpus_notebook"]["mean"] == pytest.approx(0.07)
    assert s["bleu1_sentence_mean_upstream"]["seeds"] == {"42": 0.04, "43": 0.038, "44": 0.042}
    assert s["noise_input_bleu1_corpus_notebook"]["mean"] == pytest.approx(0.06)
    assert s["noise_input_bleu1_sentence_mean_upstream"]["mean"] == pytest.approx(0.03)
    assert s["bleu1_corpus"]["mean"] == pytest.approx(r["per_seed"]["42"]["real"]["bleu1"])   # the bench's own scorer
    assert "mean over test windows" in r["metrics"]["bleu1_sentence_mean_upstream"]
    real = r["per_seed"]["42"]["real"]
    assert real["upstream_own_metrics"] == {"bleu-1": 0.04} and real["bleu1_corpus_notebook"] == 0.07
    assert set(real["torchmetrics_bleu1"]) == {"notebook", "evaluation"}


def test_a_participant_without_a_scored_unit_is_named_in_excluded_recordings(tmp_path, bids, monkeypatch, record):
    ns_run(tmp_path, bids, monkeypatch, subjects=("01",))
    rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)
    assert record["n_participants"] == 1 and record["subjects"] == ["sub-01"]
    assert record["test_units"]["recordings_without_units"] == ["sub-02_ses-0"]
    assert [e["recording"] for e in record["excluded_recordings"]] == ["sub-02"]
    assert all(e["reason"] for e in record["excluded_recordings"])


def test_the_aggregate_refuses_a_seed_without_its_stage_files(tmp_path, bids, monkeypatch, record):
    ns_run(tmp_path, bids, monkeypatch)
    rm.stage_file("neuspeech", NS_RID, 43, "eval").unlink()
    with pytest.raises(SystemExit, match="seed 43: no .*stage_eval.json"):
        rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)
    assert record == {}


def test_the_aggregate_refuses_outputs_that_are_not_of_the_current_test_set(tmp_path, bids, monkeypatch, record):
    rows = ns_run(tmp_path, bids, monkeypatch)
    test = rm.split_dir("neuspeech") / "test.jsonl"
    test.write_text(test.read_text() + "\n")                                 # changed after the seeds were evaluated
    with pytest.raises(SystemExit, match="another split/test.jsonl"):
        rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)
    # a row whose MEG segment is another story's recording (and the seeds evaluated on that file)
    write_jsonl(test, [{**rows[0], "eeg": {"path": rows[0]["eeg"]["path"].replace("task-1", "task-2")}}, *rows[1:]])
    for s in (42, 43):
        rm.eval_seed("neuspeech", NS_RID, s, lambda cmds, log: None, "cuda", GPU, dry=False)
    with pytest.raises(SystemExit, match="row 0: its MEG segment is not a task-1"):
        rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)
    assert record == {}


def test_the_aggregate_refuses_labels_that_are_not_their_rows_sentences(tmp_path, bids, monkeypatch, record):
    ns_run(tmp_path, bids, monkeypatch)
    for s in (42, 43):
        ck = rm.seed_dir("neuspeech", NS_RID, s) / NS / "checkpoint-2000"
        for name in ("formal_test_resultsno_post_processing.jsonl",
                     "formal_test_resultsno_post_processing_noise.jsonl"):
            out = [json.loads(ln) for ln in (ck / name).read_text().splitlines()]
            out[0], out[1] = out[1], out[0]                                    # not in the order of test.jsonl
            write_jsonl(ck / name, out)
    with pytest.raises(SystemExit, match="2 of 6 scored labels are not their"):
        rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)


def test_the_aggregate_refuses_noise_references_that_differ_from_the_real_ones(tmp_path, bids, monkeypatch, record):
    ns_run(tmp_path, bids, monkeypatch)
    ck = rm.seed_dir("neuspeech", NS_RID, 42) / NS / "checkpoint-2000"
    noise = ck / "formal_test_resultsno_post_processing_noise.jsonl"
    out = [json.loads(ln) for ln in noise.read_text().splitlines()]
    write_jsonl(noise, out[:-1])
    with pytest.raises(SystemExit, match="noise-input references"):
        rm.aggregate("neuspeech", NS_RID, [42, 43], dry=False)


def test_path_patches_redirect_every_write_out_of_the_bids_download():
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
                                           "mad_03_encoder_mel_length.diff", "mad_04_resume_weights.diff"]


def test_the_failure_tail_masks_api_key_shaped_tokens(tmp_path, capsys):
    """MAD's repository ships an API key for an augmentation client it never calls; no job output repeats one, nor a
    Hugging Face token."""
    fake, tok = "sk-" + "A1b2C3d4" * 6, "hf_" + "Xy7" * 12
    path = "sub-0_ses-3_task-Sherlock2_run-1_proc-bads+headpos_meg.h5"
    code = f"import sys; print('client key {fake} here'); print('token {tok}'); print('{path}'); sys.exit(1)"
    c = {"cwd": str(tmp_path), "env": {}, "_env": dict(os.environ), "argv": [sys.executable, "-c", code]}
    with pytest.raises(SystemExit):
        rm.run_cmd(c, tmp_path / "x.log", dry=False)
    err = capsys.readouterr().err
    assert fake not in err and "client key sk-<redacted> here" in err and path in err
    assert tok not in err and "token hf_<redacted>" in err


def test_upstream_output_is_masked_as_it_is_written_to_its_log(tmp_path):
    """The pipeline's failure report and the Azure job's progress lines print these log files themselves, so the log
    never holds a key or a token. Identifiers that begin with hf_ stay, and progress bars stream as written."""
    fake, tok = "sk-" + "A1b2C3d4" * 6, "hf_" + "Xy7" * 12
    code = (f"import sys; print('key {fake}'); print('token {tok}'); "
            "print('from huggingface_hub.utils import hf_raise_for_status'); sys.stdout.write('10%\\r100%\\n')")
    c = {"cwd": str(tmp_path), "env": {}, "_env": dict(os.environ), "argv": [sys.executable, "-c", code]}
    log = tmp_path / "logs" / "x.log"
    rm.run_cmd(c, log, dry=False)
    text = log.read_bytes().decode()
    assert fake not in text and tok not in text
    assert "key sk-<redacted>\n" in text and "token hf_<redacted>\n" in text
    assert "import hf_raise_for_status\n" in text and "10%\r100%\n" in text
    assert rm.redact("task-Sherlock1_run-2 hf_raise_for_status") == "task-Sherlock1_run-2 hf_raise_for_status"


def test_a_log_that_cannot_be_written_fails_the_stage_without_blocking_upstream(tmp_path, monkeypatch):
    """A full disk while upstream runs: the copier keeps reading upstream's output (dropping it), so upstream never
    blocks on a full pipe, and the stage fails once upstream has exited, even with exit status 0."""
    import io

    class FullDisk(io.StringIO):
        def write(self, s):
            raise OSError(28, "No space left on device")

    class Pipe(io.BytesIO):   # the text wrapper closes its source when it is done: note how far it had read
        def close(self):
            self.read_to = self.tell()
            super().close()

    data = b"x" * 300_000 + b"\n" + b"y\r" * 1000
    src, errors = Pipe(data), []
    rm._copy_masked(src, FullDisk(), errors)
    assert len(errors) == 1 and isinstance(errors[0], OSError)
    if not src.closed:
        src.close()
    assert src.read_to == len(data)                                   # read to the end, not stopped at the error

    def failing_copier(src, dst, write_errors):
        write_errors.append(OSError(28, "No space left on device"))
        src.read()
    monkeypatch.setattr(rm, "_copy_masked", failing_copier)
    code = "import sys; sys.stdout.write('z' * 200000); print()"
    c = {"cwd": str(tmp_path), "env": {}, "_env": dict(os.environ), "argv": [sys.executable, "-c", code]}
    with pytest.raises(SystemExit, match="could not be written"):
        rm.run_cmd(c, tmp_path / "logs" / "x.log", dry=False)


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
    assert "neuspeech1_03_eval_language.diff" in rm.METHODS["neuspeech"]["patches"]


def test_each_methods_patch_list_is_its_clones_series_row():
    """The record names METHODS[...]["patches"]; the worktree holds the series (setup_openvocab.sh env --check): the
    two must be the same patches in the same order."""
    rows = {}
    for ln in (REPO / "families/listening_meg/patches/series").read_text().splitlines():
        if ln.strip() and not ln.lstrip().startswith("#"):
            clone, *patches = ln.split()
            rows[clone] = [p + ".diff" for p in patches]
    for m, spec in rm.METHODS.items():
        assert spec["patches"] == rows[spec["clone"]], m
    assert rm.METHODS["neuspeech"]["patches"][-1] == "neuspeech1_04_resume_early_stop.diff"
    assert rm.METHODS["mad"]["patches"][-1] == "mad_04_resume_weights.diff"


def added_block(diff: str, head: str) -> list[str]:
    """The added lines of a diff from `+<head>` to the end of the indented block it opens."""
    lines = diff.splitlines()
    i = lines.index("+" + head)
    block = [head]
    for ln in lines[i + 1:]:
        if not ln.startswith("+") or (ln[1:].strip() and not ln[1].isspace()):
            break
        block.append(ln[1:])
    return block


def test_neuspeech_early_stopping_counts_on_across_a_resume():
    """neuspeech1_01 keeps its patience count in memory; neuspeech1_04 rebuilds it in on_train_begin from the resumed
    TrainerState's log_history, which transformers 4.39.3 loads from the checkpoint before on_train_begin. The class is
    taken from the two patches and run on stand-in states (no transformers): after every evaluation, a resumed copy
    holds what the uninterrupted one holds, and a fresh start is unchanged. 01 stays the file E4.13's record names."""
    pdir = REPO / "families/listening_meg/patches"
    p01 = (pdir / "neuspeech1_01_paths_seed.diff").read_bytes()
    assert hashlib.sha256(p01).hexdigest() == "c2a98a742d26967016ccd8b1099dbacb1aef57525dbf44ff1175a9c23437b5ab"
    p04 = (pdir / "neuspeech1_04_resume_early_stop.diff").read_text()
    assert "+++ b/finetune.py" in p04
    added = [ln[1:] for ln in p04.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    assert added and not any(ln.strip() and not ln[0].isspace() for ln in added)   # inside the class only
    assert not any(ln.startswith("-") and not ln.startswith("---") for ln in p04.splitlines())
    ns = {"TrainerCallback": object}
    exec("\n".join(added_block(p01.decode(), "class EvalLossEarlyStop(TrainerCallback):") + added) + "\n", ns)
    stop = ns["EvalLossEarlyStop"]

    def ctl():
        return types.SimpleNamespace(should_training_stop=False)

    losses = [2.0, 1.5, 1.6, 1.5, 1.7, 1.4, 1.45, 1.5, 1.6, 1.41, 1.9]   # patience 5 runs out at the last
    live, lc, hist = stop(5), ctl(), []
    for k, x in enumerate(losses):
        live.on_evaluate(None, None, lc, metrics={"eval_loss": x})
        hist += [{"loss": 0.3, "step": 1000 * k + 500}, {"eval_loss": x, "epoch": k + 1.0, "step": 1000 * (k + 1)}]
        resumed, rc = stop(5), ctl()
        resumed.on_train_begin(None, types.SimpleNamespace(log_history=json.loads(json.dumps(hist))), rc)
        assert (resumed.best, resumed.bad, rc.should_training_stop) == (live.best, live.bad, lc.should_training_stop), k
    assert lc.should_training_stop
    fresh, fc = stop(5), ctl()
    fresh.on_train_begin(None, types.SimpleNamespace(log_history=[]), fc)
    assert (fresh.best, fresh.bad, fc.should_training_stop) == (None, 0, False)


def test_a_resumed_mad_seed_loads_its_checkpoints_weights():
    """MAD's finetune.py replaces the Trainer's _load_from_checkpoint with a no-op (utils/model_utils.py), so a resumed
    run went on from newly initialised weights: E4.14's seed 42, resumed from checkpoint-4000, trained so up to its
    evaluated checkpoint-8000. Patch mad_04 loads the checkpoint's full_model.pth, strictly, before trainer.train, and
    removes no line."""
    lines = (REPO / "families/listening_meg/patches/mad_04_resume_weights.diff").read_text().splitlines()
    assert "+++ b/finetune.py" in lines
    added = [ln[1:] for ln in lines if ln.startswith("+") and not ln.startswith("+++")]
    assert not any(ln.startswith("-") and not ln.startswith("---") for ln in lines)
    assert any("full_model.pth" in ln for ln in added)
    assert any("load_state_dict(" in ln and "strict=True" in ln for ln in added)
    start = next(i for i, ln in enumerate(lines) if ln.startswith("+") and "if args.resume_from_checkpoint" in ln)
    train = next(i for i, ln in enumerate(lines) if ln.startswith(" trainer.train(resume_from_checkpoint="))
    assert start < train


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


def test_the_resume_patches_apply_on_their_clones_series_and_act_only_on_a_resume():
    """Each fourth patch was made with `git diff` on the file its clone's earlier patches leave: its index line's
    pre-image is the post-image of the last earlier patch that changes that file, so it applies in series order
    (setup_openvocab.sh env builds the worktree with git apply). MAD's loads full_model.pth only inside its
    --resume_from_checkpoint branch, after the Trainer is built (it holds the same model object), so a fresh start runs
    as before."""
    pdir = REPO / "families/listening_meg/patches"
    rows = {ln.split()[0]: ln.split()[1:] for ln in (pdir / "series").read_text().splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")}

    def blobs(name: str) -> dict:
        """{path: (pre-image, post-image)} from a diff's index lines."""
        out, path = {}, None
        for ln in (pdir / f"{name}.diff").read_text().splitlines():
            if ln.startswith("diff --git a/"):
                path = ln.split(" b/", 1)[1]
            elif ln.startswith("index ") and path:
                out[path] = tuple(ln.split()[1].split(".."))
        return out

    for clone, last in (("NeuSpeech__NeuSpeech1", "neuspeech1_04_resume_early_stop"),
                        ("NeuSpeech__MAD-MEG2text", "mad_04_resume_weights")):
        assert rows[clone][-1] == last
        files = blobs(last)
        assert list(files) == ["finetune.py"], last
        before = [b["finetune.py"][1] for b in map(blobs, rows[clone][:-1]) if "finetune.py" in b]
        assert before and files["finetune.py"][0] == before[-1], (last, files, before)
    lines = (pdir / "mad_04_resume_weights.diff").read_text().splitlines()
    first = next(i for i, ln in enumerate(lines) if ln.startswith("+") and not ln.startswith("+++"))
    assert " trainer._load_from_checkpoint = load_from_checkpoint" in lines[:first]
    added = [ln[1:] for ln in lines[first:] if ln.startswith("+")]
    code = [ln for ln in added if ln.strip() and not ln.lstrip().startswith("#")]
    assert code[0] == "if args.resume_from_checkpoint:"
    assert len(code) > 1 and all(ln.startswith("    ") for ln in code[1:])


def test_the_whisper_env_step_loads_every_model_offline_at_its_pinned_revision():
    """Every stage runs upstream with Hugging Face offline (run_megmasc_openvocab.base_env), so the env step loads each
    model that way once, right after fetching them and as upstream loads them, and faster-whisper's large-v2 must
    resolve to the pinned snapshot: a file missing from the cache stops the setup, not a stage."""
    sh = (REPO / "families/listening_meg/setup_openvocab.sh").read_text()
    whisper = sh[sh.index("step_env() {"):].split("    ub2t)")[0]
    lines = whisper.splitlines()
    check = next(i for i, ln in enumerate(lines) if "HF_HUB_OFFLINE=1" in ln and '"$(envpy whisper)" -I -c' in ln)
    assert lines.index("      fetch_models whisper") < check
    assert lines[check].lstrip().startswith('HF_HOME="$HFC" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ')
    code = "\n".join(lines[check:])
    code = code[:code.index("bench_die 1")]
    for load in ("for r in ('${WB_HF%@*}', '${WBEN_HF%@*}')",
                 "WhisperProcessor.from_pretrained(r, language='English', task='transcribe')", "W.from_pretrained(r)",
                 "AutoTokenizer.from_pretrained('roberta-large', use_fast=False)",
                 "AutoConfig.from_pretrained('roberta-large')", "download_model('large-v2')",
                 "p.endswith('/snapshots/${FW_HF#*@}')"):
        assert load in code, load


def test_the_hugging_face_token_reaches_the_llama_download_only():
    """E4.15's gated Llama download is the one step that needs a Hugging Face token. setup_openvocab.sh tests it
    without expanding it (an xtrace would print an expanded value) and unsets it right after the download. The Azure
    step script exports none: it reads the token only when Beam + fill is selected, keeps it in a variable it does not
    export, and hands it to `setup_openvocab.sh env E4.15` alone, before the data download and the pipeline."""
    sh = (REPO / "families/listening_meg/setup_openvocab.sh").read_text()
    assert sh.count('[[ -n "${HF_TOKEN:+set}" ]] || bench_die 1') == 1
    assert "$HF_TOKEN" not in sh and "${HF_TOKEN}" not in sh and "${HF_TOKEN:-" not in sh
    lines = sh.splitlines()
    dl = next(i for i, ln in enumerate(lines) if "from huggingface_hub import snapshot_download" in ln)
    end = next(i for i in range(dl, len(lines)) if "bench_die 1" in lines[i])
    assert "Llama-3.2-1B" in lines[end] and lines[end + 1].strip() == "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN"
    step = (REPO / "families/listening_meg/azure_megmasc_openvocab.sh").read_text()
    code = [ln.split("  # ")[0].rstrip() for ln in step.splitlines() if not ln.lstrip().startswith("#")]
    assert not any("export" in ln.split() and "HF_TOKEN" in ln for ln in code)
    e415 = 'if selected beamfill; then HF_TOKEN="$HF_TOKEN_E415" bash "$HERE/setup_openvocab.sh" env E4.15; fi'
    assert [ln for ln in code if "HF_TOKEN=" in ln] == [e415]
    at = [code.index(ln) for ln in ("if selected beamfill; then hf_token; fi", "unset HF_TOKEN HUGGING_FACE_HUB_TOKEN",
                                    "az_core_env", e415, "unset HF_TOKEN_E415", "megmasc_data")]
    assert at == sorted(at)
    assert at[-1] < next(i for i, ln in enumerate(code) if "pipeline run" in ln)
