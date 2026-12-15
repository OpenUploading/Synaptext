"""docs/stability.md, "Python": every name its table lists can be imported from its module; every module the Python
API reference (docs/python-api.md) documents has a row, which lists each function and class the reference gives it;
and `synaptext.plugins.__all__` has no name the table leaves out. The CLI's commands and flags are checked in
crates/bench-cli/src/stability.rs.
"""
import importlib
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "packaging" / "sdk" / "python"))

ROW = re.compile(r"^\| `([a-z_.]+)` \| (.+?) \| (stable|experimental|internal|deprecated) \| .* \|$")
NAME = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
ENTRY = re.compile(r"^### `([A-Za-z_][A-Za-z0-9_]*)`$")  # a function or class of docs/python-api.md
CONSTANT = re.compile(r"^\| \[`([A-Za-z_][A-Za-z0-9_]*)`\]\(")  # a row of a module's constants there


def python_rows():
    text = (REPO / "docs" / "stability.md").read_text()
    section = text.split("\n## Python\n", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        m = ROW.match(line)
        if m:
            # The names are the backticked identifiers before any parenthesis (which holds how the name is used).
            names = NAME.findall(m.group(2).split("(")[0])
            rows.append((m.group(1), names, m.group(3)))
    return rows


def reference_entries():
    """module -> (its functions and classes, its constants), as docs/python-api.md gives them."""
    out, cur = {}, None
    for line in (REPO / "docs" / "python-api.md").read_text().splitlines():
        m = re.match(r"^## `([a-z_.]+)`$", line)
        if m:
            cur = out.setdefault(m.group(1), (set(), set()))
            continue
        m = ENTRY.match(line) or CONSTANT.match(line)
        if m and cur is not None:
            cur[0 if line.startswith("###") else 1].add(m.group(1))
    return out


def test_the_python_table_is_there_and_names_something():
    rows = python_rows()
    assert {m for m, _, _ in rows} >= {"synaptext.plugins", "synaptext.text_free", "synaptext.audit"}, rows
    assert all(names for m, names, _ in rows if m != "synaptext_sdk"), rows


def test_every_module_of_the_python_reference_has_its_class():
    rows = {m: set(names) for m, names, _ in python_rows()}
    ref = reference_entries()
    assert len(ref) >= 7, ref
    for module, (entries, constants) in ref.items():
        assert module in rows, f"docs/python-api.md documents {module}; docs/stability.md gives it no class"
        assert entries <= rows[module], f"{module}: {sorted(entries - rows[module])} have no class"
        extra = rows[module] - entries - constants
        assert not extra, f"{module}: {sorted(extra)} are not in docs/python-api.md"


@pytest.mark.parametrize("module,names,klass", python_rows(), ids=lambda v: v if isinstance(v, str) else None)
def test_every_listed_name_imports(module, names, klass):
    mod = importlib.import_module(module)
    missing = [n for n in names if not hasattr(mod, n)]
    assert not missing, f"{module} has no {missing} ({klass} in docs/stability.md)"


def test_the_plugin_interface_is_listed_whole():
    import synaptext.plugins as P

    listed = next(names for m, names, _ in python_rows() if m == "synaptext.plugins")
    assert set(P.__all__) == set(listed), "synaptext.plugins.__all__ and docs/stability.md differ"
