"""The commands of the public docs, checked against the CLI they document and run as written.

    python -I tests/docs_commands.py --repo CLONE --home HOME --path DIR[:DIR...] [--block-timeout S]

CLONE is a checkout of the public snapshot, HOME a new home directory, and --path the directories of the tools the
commands may use (the installed `synaptext`, uv, git). tests/docs_commands_azure.sh makes all three on an Azure ML
node, from the exported tree. Everything runs under `env -i` in HOME, from CLONE, as a newcomer would run it.

The docs are README.md, AGENTS.md, docs/*.md and docs/design/*.md. A command is a line of a fenced shell block (```bash, ```sh,
```shell, ```console or a fence without a language; ```text and the other languages are not commands) whose first
word is `synaptext`, `pip` or `uv`, after `$ ` prompts, comments and backslash continuations are taken off. In a block
with `$ ` prompts only the prompted lines are commands; the rest is output. Two checks:

1. Every `synaptext` command, and every `synaptext` command of AGENTS.md's command table, names commands and flags
   that `synaptext ... --help` lists: an unknown subcommand or flag fails. A command that --help hides is known when
   docs/stability.md's table "Commands and flags that are not stable" gives it the class internal or deprecated
   (the classes --help hides; the CLI's stability tests hold that table to the CLI), and its flags are checked
   against its own --help page.
2. Every block that holds such a command, has no placeholder (`<id>`, `[--flag]`, `a|b`, `...`, `…`, a metavariable
   such as `DATASET` or `SPEC.toml`) and is not in SKIP runs as written, the whole block in one shell with
   `set -euo pipefail`: a nonzero exit fails. Before the blocks, `synaptext setup core` builds the core env, as
   README's quick start does first. Blocks run in a fixed order (README.md, AGENTS.md, then docs/ by name) in the one
   HOME, so a later block finds what an earlier one made, as a reader who follows the docs in that order would.

Every failure is collected, so one run lists every drift; the summary is printed last. Exit 0 when nothing failed,
1 otherwise, 2 on a usage error.
"""
import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

SHELL_LANGS = {"", "bash", "sh", "shell", "console", "zsh"}
COMMAND_WORDS = ("synaptext", "pip", "uv")

# Blocks that are not run, each with its reason: (doc, a piece of the block's first command line). Their `synaptext`
# commands still get the flag check. Only blocks that need data, a GPU or a family env, or that another test runs.
SKIP = [
    ("README.md", "git clone https://github.com/OpenUploading/Synaptext",
     "clones from GitHub and builds from source: tests/fresh_user.sh runs this block against the snapshot"),
    ("README.md", "pip install dist/synaptext-",
     "installs the wheel that tests/fresh_user.sh builds; that step runs this block"),
    ("AGENTS.md", "synaptext doctor --json",
     "measures E1.1: downloads its dataset and fits in a family env (data)"),
    ("docs/audit.md", "uv venv --python 3.11 ~/.synaptext/envs/core",
     "builds the core env by hand, as `synaptext setup core` already did; it would replace the env later blocks use"),
    ("docs/data.md", "synaptext data add /lab/meg-bids",
     "a lab's own MEG recordings (data)"),
    ("docs/protocols-local.md", "synaptext protocol new --data local:labmeg",
     "the lab datasets of docs/data.md (data)"),
    ("docs/protocols-local.md", "synaptext protocol new --data local:labread --splitter example:block@1",
     "the lab dataset of docs/data.md (data)"),
    ("docs/protocols-local.md", "synaptext protocol export local:labread-sentence@1",
     "the lab dataset of docs/data.md (data)"),
    ("docs/extending.md", "synaptext audit my-decoder.toml",
     "the reader's own decoder and its predictions (data)"),
    ("docs/extending.md", "synaptext method check my_decoder",
     "the reader's own method, which the scaffold above makes from the reader's values; it exits 1 until the method's "
     "code, data and env are there"),
    ("docs/design/dev-layer.md", "synaptext zoo show wang_bart",
     "the design's Wang BART walkthrough: a GitHub fork of the reader's, ZuCo data and the reading_eeg family env"),
]

FENCE = re.compile(r"^(\s*)(```+|~~~+)\s*([A-Za-z0-9_+-]*)")
PLACEHOLDER_PATTERNS = [
    re.compile(r"<[A-Za-z0-9_][^<>]*>"),         # <id>, <run_id>, <40-character commit>
    re.compile(r"…"),
    re.compile(r"(^|[\s\"'])\.\.\.($|[\s\"'])"),  # ... as an argument, or "..."
    re.compile(r"\[-"),                          # [--flag VALUE]
    re.compile(r"\S\|\S"),                       # a|b
]
ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
METAVAR = re.compile(r"^(?:[A-Z]|[A-Z]{2,}[A-Z0-9_]*)(?:\.[a-z]+)?$")   # N, DIR, DATASET, SPEC.toml, RECORD.json


class Block:
    def __init__(self, doc, line, lang, lines):
        self.doc, self.line, self.lang, self.lines = doc, line, lang, lines

    def __repr__(self):
        return f"Block({self.doc}:{self.line})"


def blocks(doc, text):
    """The fenced blocks of a Markdown text: Block(doc, first line number, language, the lines inside)."""
    out, open_, indent, fence, lang, start, body = [], False, "", "", "", 0, []
    for n, raw in enumerate(text.splitlines(), 1):
        m = FENCE.match(raw)
        if not open_ and m:
            open_, indent, fence, lang, start, body = True, m.group(1), m.group(2), m.group(3).lower(), n + 1, []
        elif open_ and raw.strip().startswith(fence[:3]) and raw.strip().strip(fence[0]) == "":
            out.append(Block(doc, start, lang, body))
            open_ = False
        elif open_:
            body.append(raw[len(indent):] if raw.startswith(indent) else raw.lstrip())
    return out


def strip_comment(line):
    """`line` without its shell comment: a # outside quotes, at the start or after whitespace."""
    quote = None
    for i, c in enumerate(line):
        if quote:
            if c == quote:
                quote = None
            elif c == "\\" and quote == '"':
                continue
        elif c in "'\"":
            quote = c
        elif c == "#" and (i == 0 or line[i - 1].isspace()):
            return line[:i].rstrip()
    return line.rstrip()


def logical_lines(block):
    """(line number, text) of the block's shell lines: prompts and comments taken off, continuations joined. In a block
    with `$ ` prompts, only the prompted lines (and their continuations)."""
    prompted = any(l.lstrip().startswith("$ ") for l in block.lines)
    out, cur, cur_n, keep = [], "", 0, not prompted
    for i, raw in enumerate(block.lines):
        n = block.line + i
        if not cur:
            s = raw.strip()
            if prompted:
                keep = s.startswith("$ ")
                s = s[2:] if keep else s
            if not keep:
                continue
            cur_n = n
        else:
            s = raw.strip()
        if s.endswith("\\"):
            cur += s[:-1].rstrip() + " "
            continue
        cur += s
        text = strip_comment(cur).strip()
        if text:
            out.append((cur_n, text))
        cur = ""
    if cur and strip_comment(cur).strip():
        out.append((cur_n, strip_comment(cur).strip()))
    return out


def segments(line):
    """The simple commands of a line, split at unquoted `&&`, `||`, `;` and `|`."""
    out, quote, cur, i = [], None, "", 0
    while i < len(line):
        c = line[i]
        if quote:
            quote = None if c == quote else quote
            cur += c
        elif c in "'\"":
            quote = c
            cur += c
        elif line.startswith(("&&", "||"), i):
            out.append(cur)
            cur = ""
            i += 1
        elif c in ";|":
            out.append(cur)
            cur = ""
        else:
            cur += c
        i += 1
    out.append(cur)
    return [s.strip() for s in out if s.strip()]


def words(segment):
    try:
        return shlex.split(segment)
    except ValueError:
        return segment.split()


def has_placeholder(text):
    if any(p.search(text) for p in PLACEHOLDER_PATTERNS):
        return True
    return any(METAVAR.match(w) for w in words(text) if "=" not in w and not w.startswith("$"))


def commands(block):
    """(line number, words) of every command the block holds (first word synaptext, pip or uv)."""
    if block.lang not in SHELL_LANGS:
        return []
    out = []
    for n, line in logical_lines(block):
        for seg in segments(line):
            w = words(seg)
            while w and ASSIGNMENT.match(w[0]):   # NAME=value synaptext ...: the command after its environment
                w = w[1:]
            if w and w[0] in COMMAND_WORDS:
                out.append((n, w))
    return out


def skip_reason(block):
    lines = logical_lines(block)
    first = lines[0][1] if lines else ""
    for doc, piece, reason in SKIP:
        if doc == block.doc and piece in first:
            return reason
    return None


def runnable(block):
    """Whether the block runs as written: it holds a command, every line is concrete, and it is not skipped."""
    lines = logical_lines(block)
    return bool(commands(block)) and not any(has_placeholder(t) for _, t in lines) and skip_reason(block) is None


def agents_table_commands(text):
    """(line number, words) of the `synaptext ...` code spans in AGENTS.md's table rows."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.startswith("| `synaptext "):
            continue
        cell = re.split(r"(?<!\\)\|", line)[1]
        for span in re.findall(r"`(synaptext [^`]+)`", cell.replace("\\|", "|")):
            out.append((n, words(span)))
    return out


def doc_files(repo):
    docs = [repo / "README.md", repo / "AGENTS.md"] + sorted((repo / "docs").glob("*.md"))
    docs += sorted((repo / "docs" / "design").glob("*.md"))  # the design records, moved out of docs/
    return [d for d in docs if d.is_file()]


# ---- the CLI's commands and flags, from its own --help ----

HELP_SECTION = re.compile(r"^([A-Z][A-Za-z ]*):\s*$")


def parse_help(text):
    """(subcommands, flags) of one `--help` page."""
    subs, flags, section = set(), set(), ""
    for line in text.splitlines():
        m = HELP_SECTION.match(line)
        if m:
            section = m.group(1)
            continue
        if section.lower().endswith("commands"):   # "Commands", and the top level's "Maintainer commands"
            m = re.match(r"^\s{2}([a-z][a-z0-9_-]*)\b", line)
            if m and m.group(1) != "help":
                subs.add(m.group(1))
        elif re.match(r"^\s+-", line):
            spec = re.split(r"\s{2,}", line.strip(), maxsplit=1)[0]   # `-o, --out <DIR>`, not its description
            flags.update(re.findall(r"(?<![\w-])(--?[A-Za-z0-9][A-Za-z0-9-]*)", spec))
    return subs, flags


STABILITY_ROW = re.compile(r"^\| `synaptext ([^`]+)` \| (\w+) \| (.*) \|$")


def hidden_commands(text):
    """The command paths (`_span_edits apply`) that docs/stability.md's table "Commands and flags that are not
    stable" classes internal or deprecated: the classes `--help` hides. The row format is the one
    crates/bench-cli/src/stability.rs's test reads."""
    section = text.split("## Commands and flags that are not stable", 1)
    if len(section) < 2:
        return frozenset()
    out = set()
    for line in section[1].splitlines():
        if line.startswith("## "):
            break
        m = STABILITY_ROW.match(line)
        if m and m.group(2) in ("internal", "deprecated"):
            out.add(m.group(1))
    return frozenset(out)


class Cli:
    def __init__(self, run, hidden=frozenset()):
        self.run, self.cache, self.hidden = run, {}, hidden

    def help(self, path):
        key = tuple(path)
        if key not in self.cache:
            p = self.run(["synaptext", *path, "--help"])
            self.cache[key] = parse_help(p.stdout) if p.returncode == 0 else None
        return self.cache[key]

    def check(self, argv):
        """The problems of one `synaptext ...` command line (empty: it names real commands and flags)."""
        path, rest = [], argv[1:]
        while rest:
            page = self.help(path)
            if page is None:
                return [f"`synaptext {' '.join(path)} --help` fails"]
            subs, _ = page
            w = rest[0]
            if w.startswith("-"):
                break
            # A hidden subcommand is not on its parent's page, which may then list no commands at all
            # (`synaptext _span_edits --help`): it is known from the stability table before the page is asked.
            if " ".join([*path, w]) not in self.hidden:
                if not subs:
                    break
                if w not in subs:
                    return [f"unknown command `{' '.join(['synaptext', *path, w])}` "
                            f"(`{' '.join(['synaptext', *path, '--help'])}` lists {', '.join(sorted(subs))})"]
            path.append(w)
            rest = rest[1:]
        page = self.help(path)
        if page is None:
            return [f"`synaptext {' '.join(path)} --help` fails"]
        _, flags = page
        problems = []
        for w in rest:
            w = w.strip("[]()")
            if not w.startswith("-") or w in ("-", "--") or re.match(r"^-\d", w):
                continue
            name = w.split("=", 1)[0]
            if name not in flags:
                problems.append(f"unknown flag {name} for `synaptext {' '.join(path)}`")
        return problems


# ---- running ----

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--home", required=True, type=Path)
    ap.add_argument("--path", required=True, help="the tools' directories, joined with ':'")
    ap.add_argument("--block-timeout", type=int, default=900)
    a = ap.parse_args(argv)
    repo, home = a.repo.resolve(), a.home.resolve()
    if not (repo / "pipeline" / "experiments.toml").is_file():
        print(f"docs commands: {repo} is not a checkout", file=sys.stderr)
        return 2
    keep = {k: os.environ[k] for k in ("UV_CACHE_DIR", "CARGO_BUILD_JOBS") if os.environ.get(k)}
    env = {"HOME": str(home), "USER": os.environ.get("USER", "user"), "LANG": "C.UTF-8", "TERM": "dumb",
           "PATH": f"{a.path}:{home}/.local/bin:/usr/local/bin:/usr/bin:/bin", **keep}

    def run(argv_, timeout=120):
        return subprocess.run(argv_, cwd=repo, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=timeout)

    failures, t0 = [], time.time()
    docs = doc_files(repo)
    all_blocks = []
    for d in docs:
        all_blocks += blocks(str(d.relative_to(repo)), d.read_text(encoding="utf-8"))

    # 1. flags
    stability = repo / "docs" / "stability.md"
    cli = Cli(run, hidden_commands(stability.read_text(encoding="utf-8")) if stability.is_file() else frozenset())
    found = [(b.doc, n, w) for b in all_blocks for n, w in commands(b) if w[0] == "synaptext"]
    agents = repo / "AGENTS.md"
    if agents.is_file():
        found += [("AGENTS.md", n, w) for n, w in agents_table_commands(agents.read_text(encoding="utf-8"))]
    for doc, n, w in found:
        for problem in cli.check(w):
            failures.append(f"{doc}:{n}: {problem}: {shlex.join(w)}")
    print(f"== flags: {len(found)} synaptext commands checked, {len(failures)} problems")

    # 2. runs
    print("== prerequisite: synaptext setup core (README.md's quick start)")
    p = subprocess.run(["bash", "-c", "set -euo pipefail; synaptext setup core"], cwd=repo, env=env,
                       stdin=subprocess.DEVNULL, timeout=1800)
    if p.returncode != 0:
        failures.append(f"prerequisite `synaptext setup core` exit {p.returncode}")
    ran = skipped = placeholders = 0
    for b in all_blocks:
        if not commands(b):
            continue
        reason = skip_reason(b)
        if reason:
            skipped += 1
            print(f"== {b.doc}:{b.line}: skipped: {reason}")
            continue
        if not runnable(b):
            placeholders += 1
            print(f"== {b.doc}:{b.line}: has placeholders: flags checked, not run")
            continue
        script = "\n".join(t for _, t in logical_lines(b))
        print(f"== {b.doc}:{b.line}: run")
        print("\n".join(f"  | {t}" for _, t in logical_lines(b)), flush=True)
        s = time.time()
        try:
            p = subprocess.run(["bash", "-c", f"set -euo pipefail\nset -x\n{script}"], cwd=repo, env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               timeout=a.block_timeout)
            out, rc = p.stdout, p.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
        print(out, end="" if out.endswith("\n") else "\n")
        ran += 1
        if rc != 0:
            last = [l for l in out.splitlines() if l.startswith("+ ")]
            failures.append(f"{b.doc}:{b.line}: exit {rc} at `{last[-1][2:] if last else '?'}`; last output: "
                            + " / ".join(l for l in out.splitlines()[-4:] if not l.startswith("+ ")))
        print(f"== {b.doc}:{b.line}: {'ok' if rc == 0 else f'FAILED ({rc})'}, {time.time() - s:.0f} s", flush=True)

    print(f"== docs commands: {len(docs)} docs, {len(found)} synaptext commands flag-checked; blocks: {ran} run, "
          f"{skipped} skipped, {placeholders} with placeholders; {time.time() - t0:.0f} s")
    for f in failures:
        print(f"FAIL {f}")
    print("docs commands: " + ("every command passed" if not failures else f"{len(failures)} failures"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
