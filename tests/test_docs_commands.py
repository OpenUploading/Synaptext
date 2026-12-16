"""tests/docs_commands.py, without running a command: how it reads the docs, and that its skip list still names real
blocks. The commands themselves run in the Azure ML step tests/docs_commands_azure.sh (docs/ci.md)."""
import fnmatch
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import docs_commands as dc  # noqa: E402

SAMPLE = """# A page

```bash
synaptext data add ~/d --name d \\
    --licence CC0-1.0      # a comment
C=~/x.toml && synaptext train "$C" --anchor; synaptext compare r --split val
SYNAPTEXT_PROFILE=p.toml synaptext --repo x check
```

```console
$ synaptext audit --example honest
audit example-honest: PASS
```

```text
$ synaptext audit --example honest
```

   ```bash
   synaptext method new <id> --family f [--from m]
   ```

```toml
x = "synaptext check"
```
"""


def test_blocks_lines_and_commands():
    bs = dc.blocks("p.md", SAMPLE)
    assert [b.lang for b in bs] == ["bash", "console", "text", "bash", "toml"]
    assert bs[0].line == 4 and bs[3].line == 20
    assert [t for _, t in dc.logical_lines(bs[0])] == [
        "synaptext data add ~/d --name d --licence CC0-1.0",
        'C=~/x.toml && synaptext train "$C" --anchor; synaptext compare r --split val',
        "SYNAPTEXT_PROFILE=p.toml synaptext --repo x check",
    ]
    cmds = [w for _, w in dc.commands(bs[0])]
    assert cmds == [
        ["synaptext", "data", "add", "~/d", "--name", "d", "--licence", "CC0-1.0"],
        ["synaptext", "train", "$C", "--anchor"],
        ["synaptext", "compare", "r", "--split", "val"],
        ["synaptext", "--repo", "x", "check"],
    ]
    # a prompted block: the prompted lines only; ```text and other languages hold no commands
    assert [w for _, w in dc.commands(bs[1])] == [["synaptext", "audit", "--example", "honest"]]
    assert dc.commands(bs[2]) == [] and dc.commands(bs[4]) == []
    assert dc.runnable(bs[0]) and dc.runnable(bs[1]) and not dc.runnable(bs[3])


@pytest.mark.parametrize("text, placeholder", [
    ("synaptext method check <id>", True),
    ("synaptext method new x --upstream owner/repo@<40-character commit>", True),
    ("synaptext check <<EOF", False),
    ("synaptext audit SPEC.toml --out DIR", True),
    ("synaptext stop JOB", True),
    ("synaptext train … ; synaptext test …", True),
    ('synaptext method new x --title "..."', True),
    ("synaptext audit --record r.json --export latex|markdown", True),
    ("synaptext audit s.toml [--out d]", True),
    ("synaptext measure E1.1 --yes --json", False),
    ("synaptext data add ~/d --licence CC0-1.0 --access public", False),
    ('C=~/a/b.toml; synaptext dev setup "$C"', False),
    ("synaptext train c.toml --subjects S1 --gpu 2", False),
])
def test_placeholders(text, placeholder):
    assert dc.has_placeholder(text) == placeholder


HELP_TOP = """The bench.

Usage: synaptext [OPTIONS] <COMMAND>

Commands:
  check     Validate pipeline/
  data      Datasets
  help      Print this message
            or the help of a subcommand

Options:
      --json         Print one JSON document; see --repo
  -r, --repo <DIR>   The checkout
  -h, --help         Print help
"""
HELP_DATA = """Usage: synaptext data [OPTIONS] <COMMAND>

Commands:
  add   Describe a directory

Options:
      --json  Print one JSON document
"""
HELP_ADD = """Usage: synaptext data add [OPTIONS] <DIR>

Arguments:
  <DIR>
          The recordings

Options:
      --name <NAME>
          Its name. Unlike --title, ...
      --json
          Print one JSON document
"""


HELP_TOP_GROUPED = """The bench.

Usage: synaptext [OPTIONS] <COMMAND>

Commands:
  audit     Audit a decoder
  check     Validate pipeline/

Maintainer commands:
  dashboard  The results pages

Options:
      --json         Print one JSON document (exit codes: crates/bench-cli/README.md)
  -h, --help         Print help

Examples:
  synaptext audit --example honest   audit a synthetic decoder
  synaptext measure E1.1             measure a published experiment
"""


def test_help_pages_give_subcommands_and_flags():
    subs, flags = dc.parse_help(HELP_TOP)
    assert subs == {"check", "data"} and flags == {"--json", "-r", "--repo", "-h", "--help"}
    subs, flags = dc.parse_help(HELP_TOP_GROUPED)
    assert subs == {"audit", "check", "dashboard"}, "every group of commands counts; the examples are not commands"
    assert flags == {"--json", "-h", "--help"}, "an example's --example is not a flag of the page"
    subs, flags = dc.parse_help(HELP_ADD)
    assert subs == set() and flags == {"--name", "--json"}, "a description's --title is not a flag"


def test_unknown_commands_and_flags_are_reported():
    pages = {(): HELP_TOP, ("data",): HELP_DATA, ("data", "add"): HELP_ADD, ("check",): "Options:\n  --strict  x\n"}

    class P:
        def __init__(self, out):
            self.stdout, self.returncode = out or "", 0 if out else 2

    cli = dc.Cli(lambda argv: P(pages.get(tuple(argv[1:-1]))))
    assert cli.check(["synaptext", "data", "add", "~/d", "--name", "x", "--json"]) == []
    assert cli.check(["synaptext", "--repo", "x", "check"]) == []
    assert cli.check(["synaptext", "data", "add", "[--name", "N]"]) == []
    assert cli.check(["synaptext", "data", "import", "f.toml"])[0].startswith("unknown command `synaptext data import`")
    assert cli.check(["synaptext", "data", "add", "~/d", "--layout", "x"]) == [
        "unknown flag --layout for `synaptext data add`"]
    assert cli.check(["synaptext", "check", "--strict=yes"]) == []


def test_hidden_commands_come_from_the_stability_table():
    """A command --help hides is known when docs/stability.md classes it internal or deprecated, and its flags are
    checked against its own --help page; an unlisted hidden name is still unknown. The pages are shaped like the real
    `_span_edits`: its subcommands are hidden too, so its own page lists no commands, only options."""
    hidden = dc.hidden_commands((REPO / "docs" / "stability.md").read_text(encoding="utf-8"))
    assert {"_span_edits", "_span_edits apply", "_span_edits clean", "_span_edits from-patch"} <= hidden
    assert "check" not in hidden and "data add" not in hidden, "stable and experimental commands are shown"
    pages = {
        (): HELP_TOP,
        ("_x",): "Usage: synaptext _x [OPTIONS] <COMMAND>\n\nOptions:\n  --json  j\n  -h, --help  Print help\n",
        ("_x", "apply"): "Usage: synaptext _x apply [OPTIONS] --to <TO> <FILES>...\n\nOptions:\n  --to <TO>  t\n"
                         "  --check  c\n  -h, --help  Print help\n",
    }

    class P:
        def __init__(self, out):
            self.stdout, self.returncode = out or "", 0 if out else 2

    cli = dc.Cli(lambda argv: P(pages.get(tuple(argv[1:-1]))), frozenset({"_x", "_x apply"}))
    assert cli.check(["synaptext", "_x", "apply", "--to", "d", "--check", "series"]) == []
    assert cli.check(["synaptext", "_x", "apply", "--from", "d"]) == ["unknown flag --from for `synaptext _x apply`"]
    assert cli.check(["synaptext", "_x", "--json"]) == []
    assert cli.check(["synaptext", "_x", "clean", "--upstream", "u"]) == ["unknown flag --upstream for `synaptext _x`"], (
        "a hidden subcommand the table lacks is not descended into")
    assert cli.check(["synaptext", "_y"])[0].startswith("unknown command `synaptext _y`")


def test_every_skip_names_one_block_of_the_docs():
    found = {}
    for d in dc.doc_files(REPO):
        for b in dc.blocks(str(d.relative_to(REPO)), d.read_text(encoding="utf-8")):
            lines = dc.logical_lines(b)
            for doc, piece, reason in dc.SKIP:
                if doc == b.doc and lines and piece in lines[0][1] and dc.commands(b):
                    found.setdefault((doc, piece), []).append(b.line)
    for doc, piece, reason in dc.SKIP:
        assert reason.strip(), (doc, piece)
        assert len(found.get((doc, piece), [])) == 1, f"SKIP {doc}: {piece!r} names {found.get((doc, piece))}"


def test_the_docs_hold_commands_and_agents_md_its_table():
    total = sum(len(dc.commands(b)) for d in dc.doc_files(REPO)
                for b in dc.blocks(str(d.relative_to(REPO)), d.read_text(encoding="utf-8")))
    assert total > 50, total
    table = dc.agents_table_commands((REPO / "AGENTS.md").read_text(encoding="utf-8"))
    assert len(table) > 20 and all(w[0] == "synaptext" for _, w in table)


def test_the_export_keeps_the_step_and_its_helpers():
    keep = ["tests/docs_commands.py", "tests/docs_commands_azure.sh", "tests/public_snapshot_azure.sh",
            "README.md", "AGENTS.md", "docs/plugins.md"]
    lst = REPO / "scripts" / "release" / "public_snapshot.list"
    if not lst.is_file():   # the public tree: the export left its own list out, and kept these files
        assert all((REPO / f).is_file() for f in keep), [f for f in keep if not (REPO / f).is_file()]
        return
    text = lst.read_text(encoding="utf-8")
    exclude, section = [], ""
    for line in text.splitlines():
        if line.startswith("["):
            section = line.strip()
        elif section == "[exclude]" and line.strip() and not line.startswith("#"):
            exclude.append(line.split("\t")[0].strip())
    for f in keep:
        assert not any(fnmatch.fnmatch(f, p) or f.startswith(p.rstrip("/") + "/") for p in exclude), f


@pytest.mark.parametrize("script", ["tests/docs_commands_azure.sh", "tests/public_snapshot_azure.sh",
                                    "tests/fresh_user_azure.sh"])
def test_the_scripts_parse(script):
    assert subprocess.run(["bash", "-n", str(REPO / script)]).returncode == 0
