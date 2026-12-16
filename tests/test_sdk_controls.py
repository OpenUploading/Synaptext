"""synaptext_sdk.controls: the control registry of method envs (docs/plugins.md, "Controls in method envs").

Standard library only and never importing `synaptext`: checked here on the source, as the 3.8/3.9 import job will do
on real interpreters (docs/design/dev-layer.md 3.2).
"""
import ast
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SDK = REPO / "packaging" / "sdk" / "python"
sys.path.insert(0, str(SDK))

from synaptext_sdk import controls as SC  # noqa: E402

# the standard library of the core env's Python (3.10+); every module the SDK imports has been there since 3.8
STDLIB = set(getattr(sys, "stdlib_module_names", ())) or {
    "argparse", "collections", "hashlib", "importlib", "json", "pathlib", "re", "sys", "traceback"}


def install(site, dist, version, entries, group="synaptext_sdk.plugins"):
    d = site / f"{dist.replace('-', '_')}-{version}.dist-info"
    d.mkdir(parents=True)
    (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n")
    (d / "entry_points.txt").write_text(f"[{group}]\n" + "".join(f"{k} = {v}\n" for k, v in entries.items()))


def test_the_sdk_imports_the_standard_library_only():
    for f in sorted((SDK / "synaptext_sdk").glob("*.py")):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            for n in names:
                assert n.split(".")[0] in STDLIB and not n.startswith("synaptext."), (f.name, n)


def test_the_built_in_controls_are_the_listening_meg_and_example_cards():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10, the core env: the same parser as tomli
        import tomli as tomllib
    native = {}
    for card_id, family in (("libribrain_speech", "listening_meg"), ("linear_eeg_example", "example")):
        card = tomllib.loads((REPO / "pipeline" / "zoo" / card_id / "method.toml").read_text())
        native.update({name: family for name in card["controls"].values()})
    assert set(native) == set(SC.BUILTIN)
    sys.path.insert(0, str(REPO))
    for name in SC.BUILTIN:
        entry, apply = SC.load(name)
        assert (entry.native, entry.source) == (native[name], "builtin") and callable(apply)


def test_a_plugins_controls_are_found_by_their_full_name(tmp_path, monkeypatch):
    src = tmp_path / "src"
    src.mkdir()
    (src / "labctl_sdk.py").write_text("def reverse(x, meta, rng):\n    '''Reversed.'''\n    return x[::-1]\n\n"
                                   "class P:\n    controls = {'reverse@1': reverse, 'Bad Name': reverse}\n")
    install(tmp_path / "site", "lab-controls", "0.2",
            {"lab": "labctl_sdk:P", "Nope": "labctl_sdk:P", "gone": "nomod:X"})
    install(tmp_path / "old", "older", "1", {"old": "labctl_sdk:P"})
    for p in (src, tmp_path / "site", tmp_path / "old"):
        monkeypatch.syspath_prepend(str(p))
    monkeypatch.delitem(sys.modules, "labctl_sdk", raising=False)  # a module name of this test only
    entry, apply = SC.load("lab:reverse@1")
    assert (entry.source, entry.dist, entry.version, entry.native, entry.description) == \
        ("entry_point", "lab-controls", "0.2", "", "Reversed.")
    assert apply([1, 2, 3], {"seed": 0, "index": [0, 1, 2]}, None) == [3, 2, 1]
    assert SC.load("old:reverse@1")[0].dist == "older"
    found, problems = SC.plugin_controls()
    reasons = {plugin: msg for plugin, msg in problems}
    assert "not a lower-case plugin name" in reasons["Nope"] and "ModuleNotFoundError" in reasons["gone"]
    assert any("'Bad Name' is refused" in m for _, m in problems)
    assert set(SC.entries()) >= {"gauss_clip10@1", "circshift_half@1", "lab:reverse@1", "old:reverse@1"}
    with pytest.raises(SC.ControlError, match="no control lab:nope@1 in this env"):
        SC.load("lab:nope@1")
