"""docs/python-api.md, the Python API reference (scripts/docs/python_reference.py): current, and complete.

The batch builds the reference here, so a change to the SDK, the plugin API or unit_stats that leaves the committed
file stale fails.
"""
import ast
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "packaging" / "sdk" / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "packaging" / "sdk" / "python"))
_spec = importlib.util.spec_from_file_location("python_reference", REPO / "scripts/docs/python_reference.py")
PR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PR)


def test_the_committed_reference_is_what_the_generator_writes():
    assert (REPO / PR.OUT).read_text() == PR.render(), "run: python -I scripts/docs/python_reference.py"
    assert PR.main(["--check"]) == 0


def test_every_public_name_of_each_module_has_its_entry():
    text = PR.render()
    for module, rel in PR.MODULES:
        assert f"## `{module}`" in text, module
        tree = PR.parse(rel)
        names = PR.exported(tree)
        if names is None:
            names = [n for n in PR.defined(tree) if not n.startswith("_")]
        for name in names:
            assert f"`{name}`" in text, f"{module}.{name} has no entry"


def test_the_entry_point_groups_are_the_registry_s():
    from synaptext.plugins import registry
    from synaptext_sdk import controls

    text = PR.render()
    for g in (*registry.GROUPS, *registry.SDK_GROUPS, *controls.GROUPS):
        assert f"[`{g}`]" in text, g


def test_every_source_link_points_into_the_repository():
    text = PR.render()
    for line in text.splitlines():
        for part in line.split("](")[1:]:
            target = part.split(")", 1)[0].split("#", 1)[0]
            if target.startswith("../"):
                assert (REPO / "docs" / target).resolve().is_file(), target
            else:
                assert (REPO / "docs" / target).is_file(), target
    ast.parse((REPO / "scripts/docs/python_reference.py").read_text())
