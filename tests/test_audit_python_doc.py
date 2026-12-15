"""tests/audit_python_doc.py, the runner that keeps docs/audit-python.md's outputs true: how it reads cells and
output blocks, runs a cell as a notebook would, and writes paths and run ids. Running the tutorial itself needs the
real `synaptext`: tests/audit_python_azure.sh does it."""
import ast
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_python_doc", REPO / "tests" / "audit_python_doc.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)

REGION = """
prose
```python
x = 1
x + 1
```

```text
2
```
more prose
```python
def f():
    return None
```
text

```text
not an output: prose stands between
```
"""


def test_cells_pair_a_python_block_with_the_text_block_right_after_it():
    cs = D.cells(REGION)
    assert [(c[0].splitlines()[0], c[1]) for c in cs] == [("x = 1", "2\n"), ("def f():", None)]
    assert REGION[cs[0][2][0]:cs[0][2][1]] == "```text\n2\n```\n"


def test_a_cell_prints_its_output_and_the_repr_of_its_last_expression():
    ns = {}
    assert D.run_cell("x = 2\nprint('hi')\nx, 'a'", ns) == "hi\n(2, 'a')\n"
    assert D.run_cell("y = x * 3", ns) == "" and ns["y"] == 6
    assert D.run_cell("None", ns) == ""


def test_paths_under_the_workdir_and_run_ids_are_written_the_same_on_every_machine(tmp_path):
    t = f"  record: {tmp_path}/audits/audit/x/20261211T061234Z-audit.json\n"
    assert D.normalise(t, tmp_path) == "  record: audits/audit/x/<run_id>.json\n"


def test_the_printed_tutorial_keeps_its_empty_lines():
    region = "\n### 1\n\n```python\nx\n```\n\n"
    q = D.quoted(region)
    assert all(line.startswith("| ") for line in q.splitlines())
    assert D.unquoted(q) == region


def test_the_tutorial_has_its_cells_and_every_result_has_an_output_block():
    text = (REPO / "docs" / "audit-python.md").read_text()
    region = text[text.index(D.START) + len(D.START):text.index(D.END)]
    cs = D.cells(region)
    assert len(cs) >= 6
    for code, want, _ in cs:
        tree = ast.parse(code)
        shows = isinstance(tree.body[-1], ast.Expr) or "print(" in code
        assert shows == (want is not None), code
