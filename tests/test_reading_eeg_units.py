"""families/reading_eeg/dev/units.py: the split manifest of zuco1-srnrtsr-disjoint@1, from the units Wang's loader keeps.

The upstream loader is replaced by a stand-in module with the same loop as upstream data.py (`unique_sent`: per task,
per subject, the slots of the phase's 80/10/10 file-order cut, each passed through the module's get_input_sample),
so the tests run without torch, the clone or the data. The real loader runs in the manifest job.
"""
import hashlib
import json
import os
import pickle
import types

import pytest

from families.reading_eeg.dev import units as U

LOADER = '''
def get_input_sample(sent_obj, tokenizer, eeg_type="GD", bands=None, add_CLS_token=False):
    if sent_obj is None or sent_obj.get("nan"):
        return None
    return {"target": sent_obj["content"]}


class ZuCo_dataset:
    def __init__(self, input_dataset_dicts, phase, tokenizer, subject="ALL", eeg_type="GD", bands=None,
                 setting="unique_sent", is_add_CLS_token=False):
        assert subject == "ALL" and setting == "unique_sent"
        self.inputs = []
        for d in input_dataset_dicts:
            subjects = list(d.keys())
            n = len(d[subjects[0]])
            tr = int(0.8 * n)
            dv = tr + int(0.1 * n)
            lo, hi = {"train": (0, tr), "dev": (tr, dv), "test": (dv, n)}[phase]
            for s in subjects:
                for i in range(lo, hi):
                    x = get_input_sample(d[s][i], tokenizer, eeg_type, bands=bands, add_CLS_token=is_add_CLS_token)
                    if x is not None:
                        self.inputs.append(x)
        self.extra = DROP_ONE and phase == "test" and self.inputs.pop()

    def __len__(self):
        return len(self.inputs)
'''
TASKS = ("task1-SR", "task2-NR")
UPSTREAM = {"repo": "MikeWangWZHL/EEG-To-Text", "commit": "a07cf91", "tree": "44a922e"}


def loader(drop_one=False):
    m = types.ModuleType("data")
    m.DROP_ONE = drop_one
    exec(LOADER, m.__dict__)
    return m


def tokenizer(text):
    return {"input_ids": [0] + text.split() + [2]}


PHRASES = {
    "task1-SR": ["alpha bravo", "charlie delta", "echo foxtrot", "golf hotel", "india juliet", "kilo lima",
                 "mike november", "oscar papa", "quebec romeo", "sierra tango"],
    "task2-NR": ["red fox", "blue whale", "green frog", "yellow bee", "purple crab", "orange cat", "silver eel",
                 "golden owl", "black ant", "white yak"],
}


def sentences(task):
    """Ten sentences no two of which match at difflib 0.9 (units.py refuses labels in two roles that do)."""
    return ["{}: {}.".format(task, p) for p in PHRASES[task]]


def write_view(tmp_path, edit=None):
    """Two tasks, two subjects (ZAB, ZDM), ten slots each; ZDM has no sample at slot 3 of task1 and a NaN one at slot
    9 (test) of task2. Returns (view root, record)."""
    view = tmp_path / "view"
    record = {"split": {"tasks": {}}}
    for task in TASKS:
        sents = sentences(task)
        d = {s: [{"content": c} for c in sents] for s in ("ZAB", "ZDM")}
        if task == "task1-SR":
            d["ZDM"][3] = None
        else:
            d["ZDM"][9] = {"content": sents[9], "nan": True}
        if edit:
            edit(task, d)
        p = view / task / "pickle" / "{}-dataset.pickle".format(task)
        p.parent.mkdir(parents=True)
        p.write_bytes(pickle.dumps(d))
        record["split"]["tasks"][task] = {"output_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                          "dividers": {"train_end": 8, "dev_end": 9, "n": 10}}
    return view, record


def build(tmp_path, edit=None, data_mod=None, record_edit=None, exclude=()):
    view, record = write_view(tmp_path, edit)
    if record_edit:
        record_edit(record)
    return U.build("zuco1-srnrtsr-disjoint@1", str(view), TASKS, record, data_mod or loader(), tokenizer, UPSTREAM,
                   exclude)


def test_units_are_what_the_loader_keeps_in_its_order(tmp_path):
    m = build(tmp_path)
    ids = [u["id"] for u in m["units"]]
    # train: task1 ZAB 0-7, task1 ZDM 0-7 without 3, then task2 alike; val: slot 8; test: slot 9 without task2 ZDM
    train = ["zuco1/{}/{:04d}/{}".format(t, i, s) for t in TASKS for s in ("ZAB", "ZDM") for i in range(8)
             if (t, s, i) != ("task1-SR", "ZDM", 3)]
    val = ["zuco1/{}/0008/{}".format(t, s) for t in TASKS for s in ("ZAB", "ZDM")]
    test = ["zuco1/task1-SR/0009/ZAB", "zuco1/task1-SR/0009/ZDM", "zuco1/task2-NR/0009/ZAB"]
    assert ids == train + val + test
    assert [u["role"] for u in m["units"]] == ["train"] * 31 + ["val"] * 4 + ["test"] * 3
    assert m["counts"]["by_role"] == {"train": 31, "val": 4, "test": 3}
    assert m["counts"]["by_task"]["task2-NR"] == {"train": 16, "val": 2, "test": 1}
    assert m["counts"]["dropped_by_loader"] == {"train": 0, "val": 0, "test": 1}, "the NaN sample; slot 3 was None"
    assert m["counts"]["participants"] == ["ZAB", "ZDM"]
    u = m["units"][0]
    assert u["participant"] == "ZAB"
    assert u["label_sha256"] == hashlib.sha256(b"task1-SR: alpha bravo.").hexdigest()
    assert u["text_key_sha256"] == hashlib.sha256(b"task1sralphabravo").hexdigest()
    assert m["not_canonical"] == [] and m["excluded"] == []
    assert m["counts"]["excluded"] == {"train": 0, "val": 0, "test": 0}
    assert m["roles"] == {"train": "train", "val": "dev", "test": "test"}
    assert m["source"]["loader"] == UPSTREAM
    assert m["source"]["tasks"]["task1-SR"]["slots"] == {"train": [0, 8], "val": [8, 9], "test": [9, 10]}


def test_the_file_holds_no_text_and_rebuilds_byte_for_byte(tmp_path):
    a = U.render(build(tmp_path / "a"))
    b = U.render(build(tmp_path / "b"))
    assert a == b, "no time, host or commit in the file"
    doc = json.loads(a)
    assert doc["protocol"] == "zuco1-srnrtsr-disjoint@1" and len(doc["units"]) == 38
    for t in TASKS:
        for s in sentences(t):
            assert s not in a and s.replace(".", "") not in a
    assert a.count("\n  {\"id\": ") == 38, "one unit per line"


def test_labels_longer_than_the_loaders_max_len_are_counted(tmp_path):
    def long(task, d):
        if task == "task1-SR":
            for s in d:
                d[s][0] = {"content": " ".join(["w"] * 60)}
    assert build(tmp_path, edit=long)["counts"]["labels_over_max_len"] == 2


def test_a_view_that_is_not_e25s_is_refused(tmp_path):
    def other(record):
        record["split"]["tasks"]["task2-NR"]["output_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="task2-NR: view pickle sha256 .* not E2.5's split"):
        build(tmp_path, record_edit=other)

    def dividers(record):
        record["split"]["tasks"]["task1-SR"]["dividers"] = {"train_end": 7, "dev_end": 9, "n": 10}
    with pytest.raises(SystemExit, match="task1-SR: dividers"):
        build(tmp_path / "b", record_edit=dividers)


def test_a_text_in_two_roles_is_refused(tmp_path):
    def repeat(task, d):
        if task == "task2-NR":
            for s in d:
                d[s][8] = {"content": "Task2-NR  Red, fox"}  # slot 0's text (train) at slot 8 (val)
    with pytest.raises(SystemExit, match="text keys are shared between roles"):
        build(tmp_path, edit=repeat)


def test_a_subjects_variant_that_is_another_roles_sentence_is_named_by_id(tmp_path, capsys):
    """make_disjoint_split.py groups slots by their canonical sentence (the text most subjects have). A subject whose
    label at a val slot is a train slot's sentence still leaks: the job names the units, ids only."""
    def variant(task, d):
        if task == "task2-NR":
            d["ZDM"][8] = {"content": "task2-NR: red fox."}  # ZAB keeps slot 8's own sentence
    with pytest.raises(SystemExit, match="1 text keys are shared between roles"):
        build(tmp_path, edit=variant)
    out = capsys.readouterr()
    line = [l for l in out.out.splitlines() if l.startswith("[units-diag] ")]
    assert len(line) == 1, out.out
    diag = json.loads(line[0][len("[units-diag] "):])
    assert diag["shared_keys"] == 1
    assert diag["labels_not_canonical"] == {"train": 0, "val": 1, "test": 0}
    assert diag["shared"][0]["units"] == ["zuco1/task2-NR/0000/ZAB train canonical",
                                          "zuco1/task2-NR/0000/ZDM train canonical",
                                          "zuco1/task2-NR/0008/ZDM val variant"]
    assert diag["near_pairs"] == 0
    assert "red fox" not in out.out + out.err, "ids and hashes only"


def test_labels_in_two_roles_that_match_at_difflib_09_are_refused_by_id(tmp_path, capsys):
    """make_disjoint_split.py's rule (equal loose keys, or a difflib ratio >= 0.9 between them), applied to each unit's
    own label: a subject's near copy of a train sentence at a val slot is refused, and named by id."""
    def near(task, d):
        if task == "task2-NR":
            d["ZDM"][8] = {"content": "task2-NR: red foxes."}  # slot 0's sentence (train), two letters more
    with pytest.raises(SystemExit, match=r"0 text keys .*; 1 label pairs in two roles match at difflib >= 0\.9"):
        build(tmp_path, edit=near)
    out = capsys.readouterr()
    line = [l for l in out.out.splitlines() if l.startswith("[units-diag] ")]
    diag = json.loads(line[0][len("[units-diag] "):])
    assert (diag["shared_keys"], diag["near_pairs"]) == (0, 1)
    a, b, r = diag["near"][0]
    assert (a, b) == ("zuco1/task2-NR/0000/ZAB", "zuco1/task2-NR/0008/ZDM") and 0.9 <= r < 1, diag["near"]
    assert "red fox" not in out.out + out.err, "ids and numbers only"


def test_excluded_units_are_left_out_in_place(tmp_path):
    """An excluded unit is set to None in the view: the loader skips it, its slot keeps its position, so the 80/10/10
    cut and every other unit stay as they were."""
    ex = ["zuco1/task2-NR/0007/ZDM", "zuco1/task2-NR/0008/ZAB"]
    m = build(tmp_path, exclude=ex)
    ids = [u["id"] for u in m["units"]]
    full = [u["id"] for u in build(tmp_path / "full")["units"]]
    assert ids == [i for i in full if i not in ex], "every other unit as before, in the loader's order"
    assert m["counts"]["by_role"] == {"train": 30, "val": 3, "test": 3}
    assert m["counts"]["excluded"] == {"train": 1, "val": 1, "test": 0}
    assert m["excluded"] == [{"id": ex[0], "role": "train"}, {"id": ex[1], "role": "val"}]
    assert m["source"]["tasks"]["task2-NR"]["slots"] == {"train": [0, 8], "val": [8, 9], "test": [9, 10]}
    assert m["counts"]["dropped_by_loader"] == {"train": 0, "val": 0, "test": 1}, "an exclusion is not a loader drop"
    text = U.render(m)
    assert '\n  {"id": "zuco1/task2-NR/0007/ZDM", "role": "train"},\n' in text
    assert json.loads(text)["excluded"] == m["excluded"]


@pytest.mark.parametrize("ids, msg", [
    (["zuco1/task1-SR/0003/ZDM"], "not a sample of the view"),   # None in the view
    (["zuco1/task1-SR/0010/ZAB"], "not a sample of the view"),
    (["zuco1/task1-SR/0001/ZXX"], "not a sample of the view"),
    (["zuco1/task3-TSR/0001/ZAB"], "task task3-TSR is not one of"),
    (["zuco1/task1-SR/1/ZAB"], "is not a unit id"),
    (["zuco1/task1-SR/0001/ZAB"] * 2, "excluded twice"),
])
def test_an_exclusion_that_is_not_one_sample_of_the_view_is_refused(tmp_path, ids, msg):
    with pytest.raises(SystemExit, match=msg):
        build(tmp_path, exclude=ids)


def test_labels_that_are_not_their_slots_canonical_sentence_are_listed_by_id(tmp_path):
    def typo(task, d):
        if task == "task1-SR":
            d["ZDM"][8] = {"content": "task1-SR: quebec romeos."}  # ZAB's is the canonical one (first of a tie)
    m = build(tmp_path, edit=typo)
    assert m["counts"]["labels_not_canonical"] == {"train": 0, "val": 1, "test": 0}
    [nc] = m["not_canonical"]
    assert (nc["id"], nc["role"]) == ("zuco1/task1-SR/0008/ZDM", "val") and 0.9 < nc["ratio"] < 1, nc
    assert "romeo" not in U.render(m)
    assert build(tmp_path / "x", edit=typo, exclude=["zuco1/task1-SR/0008/ZDM"])["not_canonical"] == []


def test_the_protocol_files_exclude_list_is_read(tmp_path):
    p = tmp_path / "p.toml"
    p.write_text('id = "x@1"\nview = "v"   # [exclude] in a comment\n\n[exclude]\nreason = "r"\n'
                 'units = [  # the units\n  "zuco1/task3-TSR/0257/ZKB",  # train\n  "zuco1/task3-TSR/0268/ZKB",\n]\n'
                 '\n[split]\nunits = ["not these"]\n')
    assert U.exclusions(str(p)) == ["zuco1/task3-TSR/0257/ZKB", "zuco1/task3-TSR/0268/ZKB"]
    q = tmp_path / "q.toml"
    q.write_text('id = "x@1"\n[exclude]\nreason = "r"\nunits = ["a", "b"]\n[split]\nmanifest = "m"\n')
    assert U.exclusions(str(q)) == ["a", "b"]
    r = tmp_path / "r.toml"
    r.write_text('id = "x@1"\n[split]\nunits = ["no"]\n')
    assert U.exclusions(str(r)) == []


def test_the_protocol_excludes_zkbs_32_shifted_tsr_units():
    """E2.5's view: ZKB's task3-TSR labels at train slots 257-267 and val slots 268-271
    and 274-290 are other slots' sentences; the protocol leaves exactly those 32 units out."""
    got = U.exclusions(os.path.join(U.REPO, "pipeline", "protocols", "zuco1-srnrtsr-disjoint@1.toml"))
    slots = list(range(257, 272)) + list(range(274, 291))
    assert got == ["zuco1/task3-TSR/{:04d}/ZKB".format(i) for i in slots] and len(got) == 32


def test_the_upstream_loaders_prints_do_not_reach_the_log(tmp_path, capsys):
    m = loader()
    orig = m.ZuCo_dataset.__init__

    def chatty(self, *a, **k):
        print("discard length zero instance:  a sentence of the corpus")
        orig(self, *a, **k)
    m.ZuCo_dataset.__init__ = chatty
    view, record = write_view(tmp_path)
    got = U.build("zuco1-srnrtsr-disjoint@1", str(view), TASKS, record, m, tokenizer, UPSTREAM)
    out = capsys.readouterr()
    assert "a sentence of the corpus" not in out.out + out.err
    assert "train: 1 lines the upstream loader printed are not shown" in out.err
    assert got["counts"]["labels_not_canonical"] == {"train": 0, "val": 0, "test": 0}


def test_a_loader_count_that_differs_from_the_kept_samples_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="test: the loader holds 2 samples but get_input_sample kept 3"):
        build(tmp_path, data_mod=loader(drop_one=True))


def test_the_loader_is_restored_after_each_phase(tmp_path):
    m = loader()
    orig = m.get_input_sample
    build(tmp_path, data_mod=m)
    assert m.get_input_sample is orig


# A sentence whose loose key (no spaces) has 219 characters, and the same with its first word changed (220).
LONG_SENTENCE = ("The committee met on Tuesday to review the budget for the coming year and after a long debate it "
                 "agreed to fund the new library the repairs to the old bridge and a study of traffic on the main "
                 "road through the town centre while the remaining money was set aside for parks.")
LONG_EDIT_SENTENCE = "Kept" + LONG_SENTENCE[len("The"):]
LONG = LONG_SENTENCE.lower().replace(" ", "").rstrip(".")
LONG_EDIT = "kept" + LONG[len("the"):]


def test_long_keys_are_scored_without_autojunk_in_both_orders():
    """difflib's default autojunk leaves the popular characters of a second sequence of 200 or more characters out of
    its index, and the ratio of these two keys falls to 0.005 in one order. units.ratio scores them as they are."""
    import difflib
    assert len(LONG_EDIT) >= 200
    assert difflib.SequenceMatcher(None, LONG_EDIT, LONG).ratio() < 0.1  # the old call: the gate would not see them
    assert U.ratio(LONG_EDIT, LONG) == U.ratio(LONG, LONG_EDIT) >= 0.98
    assert U.near(LONG_EDIT, LONG) and U.near(LONG, LONG_EDIT)
    assert not U.near(LONG, LONG[::-1])


@pytest.mark.parametrize("train,val", [(LONG_EDIT, LONG), (LONG, LONG_EDIT)])
def test_a_long_label_in_two_roles_is_found_by_the_gate(train, val):
    """The cross-role check over long labels, with the edited key on either side. With LONG_EDIT on the train side
    the old call (autojunk, train key first) scored the pair 0.005 and let it through."""
    units = [{"id": "zuco1/task1-SR/0001/ZAB", "role": "train"}, {"id": "zuco1/task1-SR/0090/ZAB", "role": "val"},
             {"id": "zuco1/task1-SR/0099/ZAB", "role": "test"}]
    keys = {"zuco1/task1-SR/0001/ZAB": train, "zuco1/task1-SR/0090/ZAB": val, "zuco1/task1-SR/0099/ZAB": "short"}
    got = U.near_between_roles(units, keys)
    assert [(a, b) for a, b, _ in got] == [("zuco1/task1-SR/0001/ZAB", "zuco1/task1-SR/0090/ZAB")]
    assert got[0][2] >= 0.98


def test_a_short_pair_is_scored_in_the_order_that_matches_best():
    """Without autojunk the ratio can still depend on the order: this pair scores 0.8 one way and 0.9 the other."""
    import difflib
    a, b = "aabeeececce", "aabeecece"
    one = difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
    other = difflib.SequenceMatcher(None, b, a, autojunk=False).ratio()
    assert one < 0.9 <= other
    assert U.ratio(a, b) == U.ratio(b, a) == max(one, other)
    assert U.near(a, b) and U.near(b, a)


def test_a_long_variant_label_is_scored_without_autojunk(tmp_path):
    """not_canonical's ratio for a 220-character label against a 219-character canonical sentence (ZAB's, the first
    of a tie), which the old call scored 0.005."""
    def long_slot(task, d):
        if task == "task2-NR":
            d["ZAB"][2] = {"content": LONG_SENTENCE}
            d["ZDM"][2] = {"content": LONG_EDIT_SENTENCE}
    m = build(tmp_path, edit=long_slot)
    [nc] = m["not_canonical"]
    assert (nc["id"], nc["role"]) == ("zuco1/task2-NR/0002/ZDM", "train") and nc["ratio"] >= 0.98, nc


def test_the_closest_pair_between_roles_is_the_maximum_over_all_pairs():
    """The bounded search returns what scoring every cross-role pair would: here the val key is a near copy of one of
    the train keys, and two others are spelling variants of each other in the same role (not a cross-role pair)."""
    keys = {"zuco1/t/0000/A": "redfoxesrunfar", "zuco1/t/0001/A": "bluewhalesswimdeep",
            "zuco1/t/0002/A": "bluewhalesswimdeeper", "zuco1/t/0008/A": "bluewhaleswimdeep",
            "zuco1/t/0009/A": "greyowlsflyatnight", "zuco1/t/0009/B": "greyowlsflyatnight"}
    role = {"0000": "train", "0001": "train", "0002": "train", "0008": "val", "0009": "test"}
    units = [{"id": i, "role": role[i.split("/")[2]]} for i in keys]
    brute = max((U.ratio(keys[a["id"]], keys[b["id"]]), a["id"], b["id"]) for a in units for b in units
                if a["role"] < b["role"] and keys[a["id"]] != keys[b["id"]])
    a, b, r = U.closest_between_roles(units, keys)
    assert r == round(brute[0], 3) and {a, b} == {brute[1], brute[2]}
    assert {a, b} == {"zuco1/t/0001/A", "zuco1/t/0008/A"}, (a, b, r)
    assert U.closest_between_roles(units[:1], keys) is None


def test_a_build_that_passes_the_gate_prints_its_margin_by_id(tmp_path, capsys):
    build(tmp_path)
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if l.startswith("[units-gate] ")]
    gate = json.loads(line[0][len("[units-gate] "):])
    a, b, r = gate["closest_between_roles"]
    assert (gate["shared_keys"], gate["near_pairs"], gate["cutoff"]) == (0, 0, 0.9)
    assert a.startswith("zuco1/") and b.startswith("zuco1/") and 0 <= r < 0.9
    assert "fox" not in out, "ids and numbers only"


def test_log_lines_hand_the_file_over_intact(tmp_path):
    text = U.render(build(tmp_path))
    lines = U.log_lines(text)
    assert all(len(l) <= len("[manifest] ") + U.CHUNK for l in lines)
    assert lines[-1] == "[manifest-sha256] {} {}".format(hashlib.sha256(text.encode()).hexdigest(), len(text.encode()))
    assert U.from_log_lines(["noise"] + lines) == text


def test_the_manifest_is_read_back_from_a_log_whose_lines_carry_prefixes(tmp_path):
    """`synaptext pipeline` puts "[<stage>] " before each line of a stage, and the job log may add its own; a second,
    identical copy (a job that printed it on two attempts) is fine."""
    text = U.render(build(tmp_path))
    lines = U.log_lines(text)
    assert lines[0] == "[manifest-begin] {} {}".format(hashlib.sha256(text.encode()).hexdigest(), len(text.encode()))
    staged = ["[zuco-units-manifest] " + l for l in lines]
    stamped = ["2026-12-10T09:00:00Z " + l + "\r" for l in lines]
    assert U.from_log_lines(["[azure] start"] + staged + ["[disk] 1.2T free"] + stamped) == text


def _bad(lines):
    with pytest.raises(SystemExit) as e:
        U.from_log_lines(lines)
    return str(e.value)


def _framed(tmp_path, monkeypatch, suffix=""):
    monkeypatch.setattr(U, "CHUNK", 64)  # several lines from the small fixture manifest
    text = U.render(build(tmp_path)) + suffix
    lines = ["[s] " + l for l in U.log_lines(text)]
    assert len(lines) > 4
    return text, lines[0], lines[1:-1], lines[-1]


def test_a_cut_off_copy_is_skipped_and_an_intact_one_is_read(tmp_path, monkeypatch, capsys):
    """A begin line drops what a copy cut off before it left (a preempted attempt), so the next copy still reads."""
    text, begin, chunks, end = _framed(tmp_path, monkeypatch)
    assert U.from_log_lines([begin] + chunks[:2] + [begin] + chunks + [end]) == text
    assert U.from_log_lines([begin] + chunks + [end] + [begin] + chunks[:1]) == text
    assert "2 cut-off manifest copies" not in capsys.readouterr().err
    assert U.from_log_lines([begin] + chunks[:2] + [begin] + chunks + [end] + [begin]) == text
    assert "2 cut-off manifest copies in the log were skipped" in capsys.readouterr().err


def test_a_log_without_an_intact_manifest_is_refused(tmp_path, monkeypatch):
    text, begin, chunks, end = _framed(tmp_path, monkeypatch)
    zeros = "0" * 64
    good, size = end.rsplit(" ", 2)[-2:]
    assert "no intact manifest" in _bad(["[s] noise"])
    assert "no intact manifest in the log (1 cut off)" in _bad([begin] + chunks[:2])
    assert "no manifest lines before it" in _bad([begin, end])
    assert "do not decode" in _bad([begin] + chunks[1:] + [end])
    assert "began as" in _bad([begin] + chunks + [end.replace(good, zeros)])
    assert "the log says" in _bad([begin.replace(good, zeros)] + chunks + [end.replace(good, zeros)])
    bigger = str(int(size) + 1)
    resized = [begin.replace(" " + size, " " + bigger)] + chunks + [end.replace(" " + size, " " + bigger)]
    assert "the log says" in _bad(resized)
    assert "no begin line before it" in _bad(chunks + [end] + [begin] + chunks + [end])
    other = ["[s] " + l for l in U.log_lines(text + " ")]
    assert "2 different manifests" in _bad([begin] + chunks + [end] + other)


def test_a_log_printed_before_the_begin_line_existed_still_reads(tmp_path, monkeypatch):
    text, begin, chunks, end = _framed(tmp_path, monkeypatch)
    assert U.from_log_lines(["noise"] + chunks + [end]) == text
    assert "no manifest lines before it" in _bad([end])


def _built(f, commit, units_sha=None):
    sha = units_sha or hashlib.sha256(open(U.__file__.replace(".pyc", ".py"), "rb").read()).hexdigest()
    (f.parent / (f.name + ".built-by")).write_text(json.dumps({"commit": commit, "units_py_sha256": sha}))
    return sha


def test_emit_and_from_log_hand_the_file_over_through_a_log(tmp_path):
    import subprocess
    import sys
    text = U.render(build(tmp_path))
    f = tmp_path / "m.json"
    f.write_text(text, encoding="utf-8")
    sha = _built(f, "abc1234")
    script = os.path.join(os.path.dirname(U.__file__), "units.py")
    out = subprocess.run([sys.executable, script, "--emit", str(f), "--expect-commit", "abc1234"], check=True,
                         stdout=subprocess.PIPE, universal_newlines=True).stdout
    assert out.splitlines()[0] == "[manifest-built-by] abc1234 " + sha
    assert out.splitlines()[1].startswith("[manifest-begin] ")
    log = tmp_path / "job.log"
    log.write_text("".join("[job] " + l + "\n" for l in out.splitlines()), encoding="utf-8")
    back = tmp_path / "back.json"
    r = subprocess.run([sys.executable, script, "--from-log", str(log), "--out", str(back)], check=True,
                       stdout=subprocess.PIPE, universal_newlines=True)
    assert back.read_text(encoding="utf-8") == text
    got = json.loads(r.stdout)
    assert got["sha256"] == hashlib.sha256(text.encode()).hexdigest() and got["built_by"] == [["abc1234", sha]]
    r = subprocess.run([sys.executable, script, "--view", "v"], stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 2 and "--upstream" in r.stderr


def test_emit_refuses_a_file_another_commit_or_units_py_built(tmp_path):
    """A state name reused by a later job restores the earlier job's file and its done marker, so the stage is skipped:
    --expect-commit makes the hand-over fail instead of printing the earlier file."""
    import subprocess
    import sys
    script = os.path.join(os.path.dirname(U.__file__), "units.py")
    f = tmp_path / "m.json"
    f.write_text(U.render(build(tmp_path)), encoding="utf-8")

    def run(*a):
        return subprocess.run([sys.executable, script, "--emit", str(f)] + list(a), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True)
    r = run("--expect-commit", "abc1234")
    assert r.returncode == 1 and "no " in r.stderr and ".built-by" in r.stderr and r.stdout == ""
    _built(f, "0ld0000")
    r = run("--expect-commit", "abc1234")
    assert r.returncode == 1 and "built by commit 0ld0000, not this job's abc1234" in r.stderr and r.stdout == ""
    _built(f, "abc1234", units_sha="0" * 64)
    r = run("--expect-commit", "abc1234")
    assert r.returncode == 1 and "units.py with sha256 " + "0" * 64 in r.stderr and r.stdout == ""
    assert run().returncode == 0, "without --expect-commit the file is printed with whatever built it"
