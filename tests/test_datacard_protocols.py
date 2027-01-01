"""synaptext.datacard.protocols: `synaptext protocol new`, local protocols from a dataset (docs/protocols-local.md).

Datasets come from examples/datacard/make_synthetic.py; the BIDS MEG ones need MNE (a core-env dependency).
"""
import gzip
import importlib.util
import json
import re
from pathlib import Path

import pytest

from synaptext.datacard import TASKS
from synaptext.datacard import __main__ as M
from synaptext.datacard import keys as K
from synaptext.datacard import protocols as P
from synaptext.datacard import store as S

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_synthetic_data", REPO / "examples/datacard/make_synthetic.py")
SYN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SYN)
ABOUT = ["--licence", "none", "--access", "private", "--consent-note", "synthetic"]


def run(capsys, *argv):
    code = M.main([str(a) for a in argv])
    doc = json.loads(capsys.readouterr().out)
    assert doc["exit_code"] == code, doc
    return code, doc


@pytest.fixture
def reading(tmp_path, capsys):
    """Three readers of the same twelve sentences (minimal layout, EEG)."""
    src = SYN.minimal(tmp_path / "src", participants=("p01", "p02", "p03"))
    ws = tmp_path / "ws"
    code, doc = run(capsys, "add", src, "--workspace", ws, "--modality", "eeg", "--task", "sentences", "--name", "rd",
                    *ABOUT)
    assert code == 0, doc["lines"]
    return ws


def new(capsys, ws, *argv):
    return run(capsys, "protocol-new", "--workspace", ws, "--repo", REPO, *argv)


def test_every_template_is_complete():
    names = sorted(p.stem for p in P.templates_dir(REPO).glob("*.toml"))
    newest = {n.rsplit("@", 1)[0]: n for n in sorted(names, key=lambda n: int(n.rsplit("@", 1)[1]))}
    assert sorted(newest.values()) == sorted(P.DEFAULT_TEMPLATE.values()), "the default is the newest version"
    assert set(P.DEFAULT_TEMPLATE) == set(TASKS) - {"stories"}  # stories-semantic@1 comes with the fMRI reader
    for n in names:
        t, _ = P.load_template(REPO, n)
        assert set(t["held_out"]) <= set(P.SPLITTERS) and t["disjoint_on"] in ("text", "story", "none"), n
        assert t["metrics"]["headline"] in t["metrics"]["primary"], n
        assert set(t["compare"]["brain_specific"]) <= set(t["controls"]["required"]), n
        assert t["decoding"] in ("autoregressive", "classify"), n
        null = t["controls"].get("null")
        assert null is None or (null["kind"] == "pairing_derangement" and null["n"] >= 100), n


def test_the_readme_has_a_row_for_every_template():
    """The table of templates in their README: one row per TOML file, with the values of the file."""
    want = []
    for p in P.templates_dir(REPO).glob("*.toml"):
        t, _ = P.load_template(REPO, p.stem)
        cells = ([t["id"]], t["tasks"], t["held_out"], [t["disjoint_on"]], [t["decoding"]], [t["metrics"]["headline"]],
                 t["controls"]["required"])
        want.append("| " + " | ".join(", ".join(f"`{v}`" for v in c) for c in cells) + " |")
    readme = (P.templates_dir(REPO) / "README.md").read_text(encoding="utf-8")
    rows = [line for line in readme.splitlines() if re.match(r"\| `[^`]+@\d+` ", line)]
    assert sorted(rows) == sorted(want)


def test_sentences_held_out_by_sentence(reading, capsys):
    code, doc = new(capsys, reading, "--data", "local:rd", "--held-out", "sentence", "--fractions", "50,25,25")
    assert code == 0 and doc["written"], doc["lines"]
    assert (doc["id"], doc["template"], doc["disjoint_on"]) == ("local:rd-sentence@1", "sentences-generation@2",
                                                                "text")
    c = doc["counts"]
    assert c["units"] == 36 and sum(c["by_role"].values()) == 36 and all(c["by_role"].values())
    assert c["participants"] == {"train": 3, "val": 3, "test": 3}
    for pair in doc["leakage"].values():
        assert pair["text"]["shared_values"] == 0 and pair["held_out"]["shared_values"] == 0
    path = Path(doc["path"])
    proto = S.tomllib.loads(path.read_text())
    assert (proto["id"], proto["scope"], proto["held_out_unit"]) == ("local:rd-sentence@1", "local", "sentence")
    assert proto["metrics"]["headline"] == "bleu1.torchmetrics_word@1" and proto["labels"]["source"] == "dataset"
    card = S.read_card(S.datasets_dir(reading) / "rd")
    assert proto["dataset_sha256"] == {"local:rd": card["content_sha256"]}
    m = path.parent / proto["split"]["manifest"]
    assert S.sha256_file(m) == proto["split"]["sha256"]
    man = json.loads(m.read_text())
    assert man["schema"] == "synaptext.split_manifest/2" and len(man["units"]) == 36
    words = {w for i in range(12) for w in SYN.sentence(i).split()}
    assert not words & set(m.read_text().replace('"', " ").split())  # no text in the manifest
    by_key = {}
    for u in man["units"]:
        by_key.setdefault(u["text_key_sha256"], set()).add(u["role"])
    assert all(len(r) == 1 for r in by_key.values())


def test_the_same_split_again_writes_no_new_version(reading, capsys):
    args = ("--data", "rd", "--held-out", "sentence", "--fractions", "50,25,25")
    _, first = new(capsys, reading, *args)
    code, again = new(capsys, reading, *args)
    assert code == 0 and again["existing"] and again["id"] == first["id"] and not again["written"]
    code, other = new(capsys, reading, *args[:-1], "60,20,20", "--seed", "3")
    assert code == 0 and other["id"] == "local:rd-sentence@2"
    code, dry = new(capsys, reading, "--data", "rd", "--held-out", "sentence", "--fractions", "40,30,30",
                    "--dry-run")
    assert code == 0 and not dry["written"] and not Path(dry["path"]).exists()


def test_readers_of_the_same_text_cannot_be_held_out_by_participant(reading, capsys):
    # Every participant read the same sentences, so keeping the text apart empties train and val: refused.
    code, doc = new(capsys, reading, "--data", "rd", "--held-out", "participant", "--test", "p03", "--val", "p02")
    assert code == 1 and not doc["written"]
    assert any("no items left in train, val" in p for p in doc["problems"]), doc["problems"]
    assert not P.protocols_dir(reading).exists()


def test_the_audit_check_refuses_a_split_that_leaks(reading, capsys, monkeypatch):
    # Without the disjoint step, holding out a participant leaves every sentence in all three roles; the leak check,
    # the audit's own split_leakage, refuses it.
    monkeypatch.setattr(P, "make_disjoint", lambda items, roles, key: (roles, []))
    code, doc = new(capsys, reading, "--data", "rd", "--held-out", "participant", "--test", "p03", "--val", "p02")
    assert code == 1 and any("values of text are in both roles" in p for p in doc["problems"]), doc["problems"]


def test_bad_requests_are_refused(reading, capsys):
    code, doc = new(capsys, reading, "--data", "rd", "--held-out", "participant", "--test", "p09")
    assert code == 1 and "not values of the held-out unit" in doc["error"]
    code, doc = new(capsys, reading, "--data", "rd", "--held-out", "sentence", "--template", "words-retrieval@1",
                    "--fractions", "50,25,25")
    assert code == 1 and "for words datasets" in doc["error"]
    code, doc = new(capsys, reading, "--data", "rd", "--held-out", "sentence", "--fractions", "50,50")
    assert code == 1 and "three percentages" in doc["error"]
    code, doc = new(capsys, reading, "--data", "nope", "--held-out", "sentence", "--fractions", "50,25,25")
    assert code == 1 and "synaptext data add" in doc["error"]


def test_words_never_cross_roles(tmp_path, capsys):
    pytest.importorskip("mne")
    src = SYN.bids_meg(tmp_path / "src", sss=True)
    ws = tmp_path / "ws"
    code, doc = run(capsys, "add", src, "--workspace", ws, "--modality", "meg", "--task", "words", "--name", "m",
                    "--item-column", "trial_type", "--item-value", "word", *ABOUT)
    assert code == 0, doc["lines"]
    code, doc = new(capsys, ws, "--data", "m", "--held-out", "trial", "--fractions", "60,20,20", "--seed", "1")
    assert code == 0 and doc["template"] == "words-retrieval@2" and doc["disjoint_on"] == "text", doc["lines"]
    man = json.loads(Path(doc["manifest"]).read_text())
    roles_of = {}
    for u in man["units"]:
        roles_of.setdefault(u["text_key_sha256"], set()).add(u["role"])
    assert all(len(r) == 1 for r in roles_of.values())
    assert sum(doc["counts"]["excluded"].values()) == len(man["excluded"]) > 0
    assert all(x["reason"].startswith("its text is in ") for x in man["excluded"])


# ----------------------------------------------------------------------------- the text key and its versions
HAN = dict(zip((f"w{i:02d}" for i in range(13)),
               "\u6625\u590f\u79cb\u51ac\u4e1c\u897f\u5357\u5317\u98ce\u82b1\u96ea\u6708\u5c71"))


@pytest.fixture
def chinese(tmp_path, capsys):
    """Three readers of twelve sentences of Chinese characters, without a `sentence` column: a sentence is its text."""
    src = SYN.minimal(tmp_path / "src", participants=("p01", "p02", "p03"))
    for ev in sorted((src / "events").glob("*.tsv")):
        rows = [r.split("\t")[:4] for r in ev.read_text(encoding="utf-8").splitlines()]
        for r in rows[1:]:
            r[2] = " ".join(HAN[w] for w in r[2].split())
        ev.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    ws = tmp_path / "ws"
    code, doc = run(capsys, "add", src, "--workspace", ws, "--modality", "eeg", "--task", "sentences", "--name", "rd",
                    *ABOUT)
    assert code == 0, doc["lines"]
    return ws


def under_loose1(ws, relabel=None):
    """Makes `rd` the dataset an older synaptext wrote: loose@1 keys in the index, and loose@1 in the card. `relabel`
    ({item id: label}) also changes labels in its store."""
    d = S.datasets_dir(ws) / "rd"
    card = S.read_card(d)
    _, _, cols, items, labels = S.read_tables(d)
    if relabel:
        labels.update(relabel)
        rows = "".join(json.dumps({"id": i, "label": lab}) + "\n" for i, lab in sorted(labels.items()))
        (d / "labels.jsonl.gz").write_bytes(gzip.compress(rows.encode("utf-8")))
        card["labels"]["sha256"] = S.sha256_file(d / "labels.jsonl.gz")
    for it in items:
        it["text_key_sha256"] = K.text_key(labels[it["id"]], "loose@1")
    (d / "items.tsv").write_bytes(S.tsv_bytes(cols, items))
    card["items"]["sha256"] = S.sha256_file(d / "items.tsv")
    card["text_key"] = "loose@1"
    card["content_sha256"] = S.content_sha256(card)
    (d / "dataset.toml").write_text(S.card_toml(card), encoding="utf-8")
    return items


def text_keys(doc):
    man = json.loads(Path(doc["manifest"]).read_text())
    assert man["text_key"] == "loose@2"
    return {u["text_key_sha256"] for u in man["units"]}


def test_sentences_in_chinese_are_twelve_texts(chinese, capsys):
    assert S.read_card(S.datasets_dir(chinese) / "rd")["text_key"] == "loose@2"
    code, doc = new(capsys, chinese, "--data", "rd", "--held-out", "sentence", "--fractions", "50,25,25")
    assert code == 0 and doc["written"], doc["lines"]
    assert doc["counts"]["units"] == 36 and doc["counts"]["excluded"] == {}
    assert len(text_keys(doc)) == 12


def test_a_dataset_under_loose1_gives_a_protocol_under_loose2(chinese, capsys):
    assert {it["text_key_sha256"] for it in under_loose1(chinese)} == {K.EMPTY}
    code, doc = new(capsys, chinese, "--data", "rd", "--held-out", "sentence", "--fractions", "50,25,25")
    assert code == 0 and doc["counts"]["units"] == 36 and len(text_keys(doc)) == 12, doc["lines"]
    # its own index stays under the key its card names: reading the files again gives the same table
    code, doc = run(capsys, "check", "rd", "--workspace", chinese, "--deep")
    assert code == 0 and "rescan_matches" in {c["id"] for c in doc["checks"]}, doc["lines"]


def test_an_english_dataset_has_one_protocol_under_either_key(reading, capsys):
    args = ("--data", "rd", "--held-out", "sentence", "--fractions", "50,25,25")
    code, first = new(capsys, reading, *args)
    assert code == 0 and first["written"], first["lines"]
    before = (S.datasets_dir(reading) / "rd" / "items.tsv").read_bytes()
    under_loose1(reading)
    assert (S.datasets_dir(reading) / "rd" / "items.tsv").read_bytes() == before
    code, again = new(capsys, reading, *args)
    assert code == 0 and again["existing"] and again["id"] == first["id"], again["lines"]


def test_a_text_without_a_key_makes_no_protocol(reading, capsys):
    under_loose1(reading, {"rd/p02/s1/r1/000003": "?!"})
    code, doc = new(capsys, reading, "--data", "rd", "--held-out", "sentence", "--fractions", "50,25,25")
    assert code == 1 and "rd/p02/s1/r1/000003" in doc["error"] and "letter or digit" in doc["error"], doc
    assert not P.protocols_dir(reading).exists()


def test_a_key_this_version_does_not_know_is_refused(reading, capsys):
    p = S.datasets_dir(reading) / "rd" / "dataset.toml"
    p.write_text(p.read_text().replace('text_key = "loose@2"', 'text_key = "loose@9"'))
    for code, doc in (new(capsys, reading, "--data", "rd", "--held-out", "sentence", "--fractions", "50,25,25"),
                      run(capsys, "check", "rd", "--workspace", reading)):
        assert code == 1 and "loose@9" in doc["error"] and "loose@1, loose@2, label@1" in doc["error"], doc


# ----------------------------------------------------------------------------- plugin templates and splitters
EXAMPLE = REPO / "examples" / "plugin"


@pytest.fixture
def blocks(tmp_path, capsys, monkeypatch):
    """The reading dataset with a `block` grouping column (three sentences a block), and the example plugin installed
    by a dist-info on sys.path (what pip writes; nothing goes into the env)."""
    src = SYN.minimal(tmp_path / "src", participants=("p01", "p02", "p03"))
    for ev in sorted((src / "events").glob("*.tsv")):
        rows = [r.split("\t") for r in ev.read_text().splitlines()]
        sentences = [SYN.sentence(k) for k in range(12)]
        ev.write_text("\n".join("\t".join(r + (["block"] if i == 0 else [f"b{sentences.index(r[2]) // 3}"]))
                                for i, r in enumerate(rows)) + "\n")
    ws = tmp_path / "ws"
    code, doc = run(capsys, "add", src, "--workspace", ws, "--modality", "eeg", "--task", "sentences", "--name", "rd",
                    *ABOUT)
    assert code == 0, doc["lines"]
    d = tmp_path / "site" / "synaptext_example_plugin-0.1.0.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text("Metadata-Version: 2.1\nName: synaptext-example-plugin\nVersion: 0.1.0\n")
    (d / "entry_points.txt").write_text("[synaptext.plugins]\nexample = synaptext_example_plugin.plugin:plugin\n")
    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    return ws


def test_a_plugin_template_and_splitter_make_a_local_protocol_that_names_them(blocks, capsys):
    code, doc = new(capsys, blocks, "--data", "local:rd", "--splitter", "example:block@1",
                    "--template", "example:sentences-cer@1", "--fractions", "50,25,25", "--seed", "3")
    assert code == 0 and doc["written"], doc["lines"]
    assert (doc["held_out_unit"], doc["template"]) == ("block", "example:sentences-cer@1")
    assert doc["counts"]["held_out_values"] == {"train": 2, "val": 1, "test": 1}
    proto = S.tomllib.loads(Path(doc["path"]).read_text())
    assert proto["split"]["splitter"] == "example:block@1" and proto["metrics"]["headline"] == "example:cer.example@1"
    names = {p["name"]: p for p in proto["plugins"]}
    assert set(names) == {"example:sentences-cer@1", "example:block@1", "example:cer.example@1"}
    assert all(p["dist"] == "synaptext-example-plugin" and len(p["sha256"]) == 64 for p in names.values())
    man = json.loads((Path(doc["path"]).parent / proto["split"]["manifest"]).read_text())
    assert man["splitter"] == "example:block@1" and man["seed"] == 3 and len(man["assignment"]["test"]) == 1
    # The same seed gives the same split: no new version.
    code, again = new(capsys, blocks, "--data", "local:rd", "--splitter", "example:block@1",
                      "--template", "example:sentences-cer@1", "--fractions", "50,25,25", "--seed", "3")
    assert code == 0 and again["id"] == doc["id"] and not again["written"], again["lines"]


def test_plugin_parts_that_do_not_fit_are_refused(blocks, capsys):
    for argv, msg in [
        (["--splitter", "example:nope@1"], "no plugin splitter example:nope@1"),
        (["--splitter", "example:block@1", "--held-out", "sentence"], "holds out block, not sentence"),
        (["--held-out", "sentence", "--template", "example:nope@1"], "no plugin template example:nope@1"),
        ([], "give --held-out, or a plugin --splitter"),
    ]:
        code, doc = new(capsys, blocks, "--data", "local:rd", "--fractions", "50,25,25", *argv)
        assert code != 0 and msg in doc["error"], (argv, doc)


def test_a_plugin_splitter_whose_unit_is_not_a_column_is_refused(reading, capsys, monkeypatch, tmp_path):
    d = tmp_path / "site" / "synaptext_example_plugin-0.1.0.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text("Metadata-Version: 2.1\nName: synaptext-example-plugin\nVersion: 0.1.0\n")
    (d / "entry_points.txt").write_text("[synaptext.plugins]\nexample = synaptext_example_plugin.plugin:plugin\n")
    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    code, doc = new(capsys, reading, "--data", "local:rd", "--splitter", "example:block@1",
                    "--template", "example:sentences-cer@1", "--fractions", "50,25,25")
    assert code != 0 and "which is not a column of local:rd's index" in doc["error"], doc
