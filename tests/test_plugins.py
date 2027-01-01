"""synaptext.plugins: discovery, the contract tests, `python -m synaptext.plugins` and provenance in dev records
(docs/plugins.md).

The example plugin (examples/plugin/) is installed for a test by a dist-info directory on sys.path, which is what pip
writes; nothing is installed into the env.
"""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from synaptext import records
from synaptext.plugins import Control, Metric, Plugin, Splitter
from synaptext.plugins import __main__ as M
from synaptext.plugins import contract as C
from synaptext.plugins import registry as R

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "plugin"


def install(site, dist, version, entries, group="synaptext.plugins"):
    """A dist-info for `dist` whose entry points of `group` are `entries` {name: "module:attr"}."""
    d = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    (d / "entry_points.txt").write_text(f"[{group}]\n" + "".join(f"{k} = {v}\n" for k, v in entries.items()))


@pytest.fixture
def example(tmp_path, monkeypatch):
    site = tmp_path / "site"
    install(site, "synaptext-example-plugin", "0.1.0", {"example": "synaptext_example_plugin.plugin:plugin"})
    monkeypatch.syspath_prepend(str(EXAMPLE))
    monkeypatch.syspath_prepend(str(site))
    return site


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(capsys, *argv):
    code = M.main([str(a) for a in argv])
    doc = json.loads(capsys.readouterr().out)
    assert doc["exit_code"] == code, doc
    return code, doc


def test_every_built_in_contribution_keeps_its_contract():
    reg = R.discover(REPO, entry_points=False)
    assert reg.problems == []
    names = set(reg.contributions)
    assert {"bleu1.torchmetrics_word@1", "wer.jiwer@1", "f1_speech.binary@1", "session@1", "sentence@1",
            "sentences-generation@1", "sentences-generation@2", "wang_bart"} <= names
    for c in reg.contributions.values():
        assert c.source == "builtin" and c.plugin == ""
        assert C.check(c, reg) == [], c.name
    unit_stats = REPO / "synaptext" / "unit_stats.py"
    assert reg.get("wer.jiwer@1").provenance()["sha256"] == sha(unit_stats)  # the code it calls, not the wrapper
    assert reg.get("classes@1").provenance()["sha256"] == sha(REPO / "pipeline/protocols/templates/classes@1.toml")


def test_the_example_plugin_is_discovered_and_keeps_its_contracts(example, capsys):
    reg = R.discover(REPO)
    assert reg.problems == []
    mine = {c.name: c for c in reg.contributions.values() if c.plugin == "example"}
    assert set(mine) == {"example:cer.example@1", "example:wer.example@1", "example:block@1", "example:flip_time@1",
                         "example:shuffle_channels@1", "example:sentences-cer@1", "example:example_cer"}
    cer = mine["example:cer.example@1"].provenance()
    assert (cer["source"], cer["dist"], cer["version"]) == ("entry_point", "synaptext-example-plugin", "0.1.0")
    assert cer["sha256"] == sha(EXAMPLE / "synaptext_example_plugin" / "plugin.py")
    code, doc = run(capsys, "--repo", REPO, "check", "example")
    assert code == 0 and len(doc["results"]) == 7 and all(r["ok"] for r in doc["results"]), doc["lines"]
    code, doc = run(capsys, "--repo", REPO, "list", "--kind", "splitter")
    assert code == 0 and {c["name"] for c in doc["contributions"]} >= {"example:block@1", "trial@1"}
    assert [c["unit"] for c in doc["contributions"] if c["name"] == "example:block@1"] == ["block"]


def test_a_name_that_is_taken_is_refused_never_shadowed(example, tmp_path, capsys, monkeypatch):
    # A second package under the same plugin name, later on sys.path (so read after the example), and a TOML registry
    # that claims the example's template.
    install(tmp_path / "later", "other-lab", "2.0", {"example": "other_lab:plugin"})
    monkeypatch.setattr(sys, "path", sys.path + [str(tmp_path / "later")])
    ws = tmp_path / "ws"
    (ws / "plugins.d").mkdir(parents=True)
    (ws / "plugins.d" / "clash.toml").write_text('name = "example"\n[[template]]\npath = "t/sentences-cer@1.toml"\n')
    (ws / "plugins.d" / "t").mkdir()
    (ws / "plugins.d" / "t" / "sentences-cer@1.toml").write_text('id = "sentences-cer@1"\n')
    reg = R.discover(REPO, workspace=ws)
    assert reg.get("example:sentences-cer@1").source == "entry_point"  # the first keeps it
    assert len(reg.refused_of["example"]) == 2, reg.problems
    assert any("plugin name example is taken" in p for p in reg.problems)
    assert any("name is taken by" in p and "clash.toml" in p for p in reg.problems)
    code, doc = run(capsys, "--repo", REPO, "--workspace", ws, "check", "example")
    assert code == 1 and len(doc["problems"]) == 2


def test_a_toml_registry_adds_templates_and_cards(tmp_path, capsys):
    ws, project = tmp_path / "ws", tmp_path / "project"
    (ws / "plugins.d").mkdir(parents=True)
    tpl = EXAMPLE / "synaptext_example_plugin" / "templates" / "sentences-cer@1.toml"
    card = EXAMPLE / "synaptext_example_plugin" / "cards" / "example_cer"
    (ws / "plugins.d" / "lab.toml").write_text(f'name = "lab"\n[[template]]\npath = "{tpl}"\n')
    project.mkdir()
    (project / R.REGISTRY_FILE).write_text(f'name = "proj"\nmetric = 1\n[[card]]\npath = "{card}"\n')
    reg = R.discover(REPO, workspace=ws, project=project, entry_points=False)
    assert reg.get("lab:sentences-cer@1").source == "toml" and reg.get("lab:sentences-cer@1").dist == "toml:lab"
    assert reg.get("proj:example_cer").kind == "card"
    assert any("unknown keys metric" in p for p in reg.refused_of["proj"])
    # The template names the example's metric and its `block` splitter; without the example package installed, its
    # held-out unit `block` is one no splitter holds out.
    assert any("block" in p for p in C.check(reg.get("lab:sentences-cer@1"), reg))


@pytest.mark.parametrize("body,why", [
    ('[card]\npath = "c"\n', "`card` is not a list of tables (write [[card]]"),
    ('template = "t.toml"\n', "`template` is not a list of tables (write [[template]]"),
    ('card = ["c"]\n', "card 1 has no `path` string"),
    ('[[template]]\npath = 3\n', "template 1 has no `path` string"),
    ('[[card]]\nname = "c"\n', "card 1 has no `path` string"),
    ('# caf\u00e9\n', "codec can't decode"),  # saved as Latin-1
])
def test_a_toml_registry_with_a_wrong_entry_is_refused_and_named(tmp_path, capsys, body, why):
    """It stopped `plugins list` and `check` for every plugin, without the file's name."""
    ws = tmp_path / "ws"
    (ws / "plugins.d").mkdir(parents=True)
    (ws / "plugins.d" / "lab.toml").write_bytes(('name = "lab"\n' + body).encode("latin-1"))
    tpl = EXAMPLE / "synaptext_example_plugin" / "templates" / "sentences-cer@1.toml"
    (ws / "plugins.d" / "other.toml").write_text(f'name = "other"\n[[template]]\npath = "{tpl}"\n')
    reg = R.discover(REPO, workspace=ws, entry_points=False)
    assert len(reg.refused_of["lab"]) == 1 and reg.problems == reg.refused_of["lab"], reg.problems
    assert "lab.toml" in reg.problems[0] and why in reg.problems[0]
    assert reg.get("other:sentences-cer@1").source == "toml"
    code, doc = run(capsys, "--repo", REPO, "--workspace", ws, "list", "--kind", "template")
    assert code == 0 and any("lab.toml" in p for p in doc["problems"])


ROLES = ("train", "val", "test")
CALLS = itertools.count()  # a splitter that ignores its seed


def bad(kind, obj):
    return R.Contribution(kind, f"x:{kind}", "x", obj, "entry_point", "x", "1", "test")


@pytest.mark.parametrize("kind,obj,msg", [
    ("metric", Metric({"agg": "ratio"}, lambda r, h: [0.5, len(r)], False, [("a", "b"), ("c", "c")]), "whole numbers"),
    ("metric", Metric({"agg": "ratio"}, lambda r, h: [int(r != h), 1], True, [("a", "b"), ("c", "c")]),
     "higher_is_better"),
    ("metric", Metric({"agg": "median"}, lambda r, h: [0], True, [("a", "b"), ("c", "c")]), "unknown agg"),
    ("splitter", Splitter("block", lambda v, s, seed: {x: "train" for x in v}), "left val, test empty"),
    ("splitter", Splitter("block", lambda v, s, seed: {x: ROLES[(i + next(CALLS)) % 3] for i, x in enumerate(v)}),
     "different roles for the same seed"),
    ("control", Control(lambda x, meta, rng: x), "returned its input unchanged"),
    ("control", Control(lambda x, meta, rng: x.astype(np.float16)), "into"),
    ("control", Control(lambda x, meta, rng: x.__imul__(2)), "changed its input"),
])
def test_a_contribution_that_breaks_its_contract_is_named(kind, obj, msg):
    found = C.check(bad(kind, obj))
    assert any(msg in p for p in found), found


def test_a_plugin_that_is_not_a_plugin_is_refused(tmp_path, monkeypatch):
    mod = tmp_path / "src" / "notaplugin.py"
    mod.parent.mkdir()
    mod.write_text("plugin = 42\nboom = None\ndef broken():\n    raise RuntimeError('no')\n")
    install(tmp_path / "site", "nap", "0.1", {"nap": "notaplugin:plugin", "brk": "notaplugin:broken"})
    monkeypatch.syspath_prepend(str(mod.parent))
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    reg = R.discover(REPO)
    assert any("does not give" in p for p in reg.refused_of["nap"])
    assert any("RuntimeError: no" in p for p in reg.refused_of["brk"])


DECLS = {"wer.jiwer@1": {"agg": "ratio", "higher_is_better": False}}


def dev_rows():
    return [{"id": f"u{i}", "participant": "A" if i % 2 else "B", "seed": s, "cell": "ar_eeg",
             "scores": {"wer.jiwer@1": [i % 2, 4]}} for s in (1, 2) for i in range(4)]


def dev_record():
    return {"run_id": "r", "config": "c", "split": "val", "seeds": [1, 2], "lineage": {"kind": "anchor"},
            "guards": {"ok": True, "failed": [], "checks": {}}}


def test_a_dev_record_keeps_the_provenance_of_the_plugins_it_used(example, tmp_path):
    reg = R.discover(REPO)
    p = records.write_dev_record(tmp_path / "e" / "val", dev_record(), dev_rows(), DECLS, index=tmp_path / "i.jsonl",
                                 plugins=["example:cer.example@1", "wer.jiwer@1", "example:cer.example@1"])
    rec = json.loads(p.read_text())
    assert rec["plugins"] == R.provenance(["example:cer.example@1", "wer.jiwer@1"], reg)
    assert rec["plugins"][0]["dist"] == "synaptext-example-plugin"
    without = records.write_dev_record(tmp_path / "f", dev_record(), dev_rows(), DECLS, index=tmp_path / "i.jsonl")
    assert "plugins" not in json.loads(without.read_text())  # records without plugins are as before
    with pytest.raises(records.DevRecordError, match="no plugin contribution 'example:nope@1'"):
        records.write_dev_record(tmp_path / "g", dev_record(), dev_rows(), DECLS, index=tmp_path / "i.jsonl",
                                 plugins=["example:nope@1"])
    assert not (tmp_path / "g").exists()


def test_the_example_plugin_object_is_one(monkeypatch):
    import importlib
    monkeypatch.syspath_prepend(str(EXAMPLE))
    assert isinstance(importlib.import_module("synaptext_example_plugin.plugin").plugin, Plugin)
    # What a method env imports of it needs no `synaptext`.
    for f in ("__init__.py", "controls.py"):
        text = (EXAMPLE / "synaptext_example_plugin" / f).read_text()
        assert "import synaptext" not in text and "from synaptext" not in text, f


# ----------------------------------------------------------------------------- controls for method envs
def test_the_built_in_method_env_controls_are_listed_with_their_familys_code():
    reg = R.discover(REPO, entry_points=False)
    for n in ("gauss_clip10@1", "circshift_half@1"):
        c = reg.get(n)
        assert (c.kind, c.source, c.obj.native) == ("control", "builtin", "listening_meg")
        assert c.provenance()["sha256"] == sha(REPO / "families/listening_meg/dev/controls.py")
        assert C.check(c, reg) == []


def test_the_examples_channel_shuffle_keeps_every_channel_and_follows_the_seed(example):
    """Each channel comes back once, in a new order, and the same seed gives the same order."""
    import importlib
    shuffle = importlib.import_module("synaptext_example_plugin.controls").shuffle_channels
    x = np.random.default_rng(0).standard_normal((3, 5, 8)).astype(np.float32)
    meta = {"seed": 11, "index": list(range(len(x)))}
    y = shuffle(x, dict(meta), np.random.default_rng(11))
    assert np.array_equal(y, shuffle(x, dict(meta), np.random.default_rng(11)))
    assert not np.array_equal(y, x)
    order = [next(j for j in range(x.shape[-2]) if np.array_equal(y[..., i, :], x[..., j, :])) for i in range(5)]
    assert sorted(order) == list(range(5))
    one = x[..., :1, :]  # a single channel cannot be permuted: it comes back as it was
    assert np.array_equal(shuffle(one, dict(meta), np.random.default_rng(11)), one)


def test_a_plugins_method_env_controls_are_the_ones_it_lists(example, capsys):
    # The example registers flip_time under both groups: one contribution, not a clash.
    (next(example.glob("synaptext_example_plugin-*.dist-info")) / "entry_points.txt").write_text(
        "[synaptext.plugins]\nexample = synaptext_example_plugin.plugin:plugin\n"
        "[synaptext_sdk.plugins]\nexample = synaptext_example_plugin.controls:CONTROLS\n")
    reg = R.discover(REPO)
    assert reg.problems == [] and reg.get("example:flip_time@1").source == "entry_point"
    assert reg.get("example:flip_time@1").provenance()["sha256"] == sha(
        EXAMPLE / "synaptext_example_plugin" / "controls.py")


def test_method_env_controls_alone_are_listed_and_a_taken_plugin_name_is_refused(example, tmp_path, monkeypatch):
    mod = tmp_path / "src" / "labctl_core.py"
    mod.parent.mkdir()
    mod.write_text("def reverse(x, meta, rng):\n    return x[::-1].copy()\n\nCONTROLS = {'reverse@1': reverse}\n")
    monkeypatch.syspath_prepend(str(mod.parent))
    monkeypatch.delitem(sys.modules, "labctl_core", raising=False)  # a module name of this test only
    install(tmp_path / "s2", "lab-controls", "0.2", {"lab": "labctl_core:CONTROLS"}, group="synaptext_sdk.plugins")
    install(tmp_path / "s3", "intruder", "9", {"example": "labctl_core:CONTROLS"}, group="synaptext_sdk.plugins")
    monkeypatch.syspath_prepend(str(tmp_path / "s2"))
    monkeypatch.setattr(sys, "path", sys.path + [str(tmp_path / "s3")])
    reg = R.discover(REPO)
    c = reg.get("lab:reverse@1")
    assert (c.dist, c.version, c.kind) == ("lab-controls", "0.2", "control") and C.check(c, reg) == []
    assert any("plugin name example is taken by synaptext-example-plugin" in p for p in reg.refused_of["example"])
    assert "example:reverse@1" not in reg.contributions
