"""docs/protocol.md is what code, docs and tests cite for the evaluation and recording rules: every
`docs/protocol.md §N` and "evaluation rule N" they cite exists, and none of them cites the maintainers' working file
for those rules any more."""
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PROTOCOL = REPO / "docs" / "protocol.md"
SKIP_DIRS = {".git", "results", "target", "node_modules", ".venv", "__pycache__", ".pytest_cache"}
SUFFIXES = {".md", ".py", ".rs", ".toml", ".sh", ".lock", ".js", ".html", ".txt", ".yml", ".yaml", ".css", ".in"}
# The maintainers' working file itself and the maintainers' log (the latter leaves the public repository).
# Also the prose check's own files, which name the pattern on purpose: its ClaudeRefs rule, its fixtures and its test.
EXEMPT = {"CLAUDE.md", "internal/HANDOVER.md", "tests/test_vale.py"}
EXEMPT_DIRS = (".vale/", "tests/fixtures/vale/")

WORKING_FILE_REF = re.compile(r"CLAUDE\.md[`\])]*\s*(?:§|section\b)|§\s*\d+\w* of CLAUDE\.md")
SECTION_REF = re.compile(r"protocol\.md[`\])]*\s*(§\s*\d+(?:\s*,\s*§\s*\d+)*)")
RULE_REF = re.compile(r"evaluation rules? (\d+)")


def _files():
    for p in sorted(REPO.rglob("*")):
        rel = p.relative_to(REPO)
        if p.is_file() and not SKIP_DIRS.intersection(rel.parts) and (p.suffix in SUFFIXES or p.name == "Dockerfile"):
            if rel.as_posix() not in EXEMPT and not rel.as_posix().startswith(EXEMPT_DIRS):
                yield rel, p.read_text(encoding="utf-8", errors="replace")


def _sections():
    return {int(m) for m in re.findall(r"^## (\d+)\. ", PROTOCOL.read_text(encoding="utf-8"), re.M)}


def _rules():
    text = PROTOCOL.read_text(encoding="utf-8")
    body = text.split("## 3. Evaluation rules", 1)[1].split("\n## ", 1)[0]
    return {int(m) for m in re.findall(r"^(\d+)\. \*\*", body, re.M)}


def test_the_protocol_has_its_sections_and_seven_evaluation_rules():
    assert _sections() == {1, 2, 3, 4, 5, 6}
    assert _rules() == set(range(1, 8))


def test_no_file_cites_the_working_file_for_a_rule():
    hits = [f"{rel}:{text.count(chr(10), 0, m.start()) + 1}: {m.group(0)}"
            for rel, text in _files() for m in WORKING_FILE_REF.finditer(text)]
    assert not hits, "cite docs/protocol.md instead:\n" + "\n".join(hits)


def test_every_protocol_section_and_rule_cited_exists():
    sections, rules = _sections(), _rules()
    bad, seen = [], 0
    for rel, text in _files():
        for m in SECTION_REF.finditer(text):
            seen += 1
            bad += [f"{rel}: §{n}" for n in re.findall(r"\d+", m.group(1)) if int(n) not in sections]
        for m in RULE_REF.finditer(text):
            seen += 1
            if int(m.group(1)) not in rules:
                bad.append(f"{rel}: evaluation rule {m.group(1)}")
    assert seen >= 40 and not bad, bad  # 40: the walk found the citations at all


@pytest.mark.parametrize("pattern", [r"reproduc", r"replicat", r"first-hand", "复现", r"\bverdict\b", r"\bthe owner\b",
                                     r"owner's words", r"\bthe lead\b", r"\bJS5\b", r"HANDOVER", r"Azure"])
def test_the_protocol_page_keeps_to_the_public_vocabulary(pattern):
    assert not re.search(pattern, PROTOCOL.read_text(encoding="utf-8"), re.I)
