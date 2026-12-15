"""Runs the tutorial in docs/audit-python.md as a notebook would and checks its output blocks.

    python tests/audit_python_doc.py [DOC] [--workdir DIR]

Between `<!-- tutorial:start -->` and `<!-- tutorial:end -->`, every ```python block is a cell: run in order in one
namespace, from WORKDIR (a new temporary folder by default), with the last expression's repr printed as a notebook
shows it. A ```text block right after a cell is that cell's output; a cell without one must print nothing. Paths under
WORKDIR are written relative to it and record run ids as <run_id>, so the blocks do not depend on the machine.

Exit status 0 when every block matches; 1 when one does not, after printing the whole tutorial as this run gives it,
to paste into the doc (as tests/quick_start.sh does for docs/audit.md's demo block; each line is printed after "| ", which
unquoted() strips); 2 on a usage error. Needs the real `synaptext`
(synaptext/audit_api.py find_cli) and the core env's packages. tests/audit_python_azure.sh runs it on Azure ML.
"""
import argparse
import ast
import contextlib
import difflib
import io
import os
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
START, END = "<!-- tutorial:start -->", "<!-- tutorial:end -->"
FENCE = re.compile(r"^```(\w*)\n(.*?)^```\n", re.S | re.M)
RUN_ID = re.compile(r"\d{8}T\d{6}Z-audit")


def cells(region: str):
    """[(code, expected output or None, (start, end) of the output block or of the cell)] in order."""
    blocks = [(m.group(1), m.group(2), m.span()) for m in FENCE.finditer(region)]
    out = []
    for i, (lang, body, span) in enumerate(blocks):
        if lang != "python":
            continue
        nxt = blocks[i + 1] if i + 1 < len(blocks) else None
        between = region[span[1]:nxt[2][0]] if nxt else ""
        if nxt and nxt[0] == "text" and not between.strip():
            out.append((body, nxt[1], nxt[2]))
        else:
            out.append((body, None, span))
    return out


def run_cell(code: str, ns: dict) -> str:
    """Run one cell; its stdout, plus the repr of a last expression that is not None (as a notebook shows it)."""
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        exec(compile(tree, "<cell>", "exec"), ns)
        if last is not None:
            v = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)
            if v is not None:
                print(repr(v))
    return buf.getvalue()


def normalise(text: str, workdir: Path) -> str:
    for w in {str(workdir), str(workdir.resolve())}:
        text = text.replace(w + os.sep, "")
    return RUN_ID.sub("<run_id>", text)


def quoted(region: str) -> str:
    """Each line after "| ": job logs drop empty lines, and the region has them."""
    return "".join("| " + line + "\n" for line in region.split("\n"))


def unquoted(text: str) -> str:
    """The region back from quoted() output (the lines between the markers)."""
    return "\n".join(line[2:] for line in text.rstrip("\n").split("\n"))


def run(doc: Path, workdir: Path):
    """(the doc's tutorial region, the region as this run gives it, [(cell number, problem)])."""
    text = doc.read_text()
    if START not in text or END not in text:
        raise SystemExit(f"{doc}: no {START} ... {END} region")
    region = text[text.index(START) + len(START):text.index(END)]
    sys.path.insert(0, str(REPO))
    os.chdir(workdir)
    ns = {"__name__": "__main__"}
    new, pos, problems = [], 0, []
    for k, (code, want, span) in enumerate(cells(region), 1):
        got = normalise(run_cell(code, ns), workdir)
        if want is None:
            if got:
                problems.append((k, "prints output but has no ```text block after it"))
                new.append(region[pos:span[1]] + "\n```text\n" + got + "```\n")
                pos = span[1]
            continue
        if got != want:
            problems.append((k, "".join(difflib.unified_diff(want.splitlines(True), got.splitlines(True),
                                                             "doc", "this run"))))
        new.append(region[pos:span[0]] + "```text\n" + got + "```\n")
        pos = span[1]
    new.append(region[pos:])
    return region, "".join(new), problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("doc", nargs="?", default=str(REPO / "docs" / "audit-python.md"))
    ap.add_argument("--workdir", help="run the cells here (default: a new temporary folder)")
    a = ap.parse_args(argv)
    doc = Path(a.doc).resolve()
    workdir = Path(a.workdir or tempfile.mkdtemp(prefix="audit-python-doc-")).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    region, new, problems = run(doc, workdir)
    if not problems:
        print(f"{doc.name}: every output block matches this run")
        return 0
    for k, p in problems:
        print(f"cell {k}: {p}", file=sys.stderr)
    print(f"{doc.name}'s tutorial differs from this run; this run gives (between the markers, each line after '| '):",
          file=sys.stderr)
    print("----- 8< -----\n" + quoted(new) + "----- 8< -----", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
