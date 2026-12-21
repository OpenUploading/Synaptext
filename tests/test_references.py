"""The references are written three times: docs/references.bib, docs/references.md with README.md's Citing section,
and the results site's citing section (docs/site/index.html). These tests keep the three in step: the same survey
BibTeX, and one list entry per BibTeX entry, found by its DOI or arXiv id, or by its URL when it has neither."""
import html
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SURVEY = "yang2026brain"


def _entries():
    """(key, ids, text) per BibTeX entry; ids are the DOI and the arXiv id, whichever the entry has, or its URL without either."""
    bib = (REPO / "docs/references.bib").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r"^@\w+\{([^,]+),\n.*?^\}\n", bib, re.S | re.M):
        body = m.group(0)
        doi = re.search(r"^\s*doi\s*=\s*\{([^}]*)\}", body, re.M)
        eprint = re.search(r"^\s*eprint\s*=\s*\{([^}]*)\}", body, re.M)
        ids = [f"arXiv:{eprint.group(1)}"] if eprint else []
        # arXiv's own DOI (10.48550/arXiv.<id>) is shown as the arXiv link.
        if doi and not doi.group(1).startswith("10.48550/"):
            ids.append(doi.group(1))
        url = re.search(r"^\s*url\s*=\s*\{([^}]*)\}", body, re.M)
        if not ids and url:
            ids = [url.group(1)]
        out.append((m.group(1), ids, body))
    return out


def _readme_lists():
    """The survey BibTeX from README.md's Citing section, and the list entries of docs/references.md."""
    text = (REPO / "README.md").read_text(encoding="utf-8")
    citing = text.split("\n## Citing\n", 1)[1].split("\n## ", 1)[0]
    bibtex = re.search(r"```bibtex\n(.*?)```", citing, re.S).group(1)
    refs = (REPO / "docs/references.md").read_text(encoding="utf-8")
    return bibtex, [line for line in refs.splitlines() if line.startswith("- ")]


def _page_lists():
    page = (REPO / "docs/site/index.html").read_text(encoding="utf-8")
    sec = re.search(r'<section id="cite">(.*?)</section>', page, re.S).group(1)
    bibtex = html.unescape(re.search(r'<pre id="bib-survey">(.*?)</pre>', sec, re.S).group(1))
    return bibtex, [html.unescape(li) for li in re.findall(r"<li>(.*?)</li>", sec, re.S)]


def test_the_bib_file_has_the_survey_first_and_unique_keys():
    entries = _entries()
    keys = [k for k, _, _ in entries]
    assert keys[0] == SURVEY
    assert len(keys) == len(set(keys))
    assert all(ids for k, ids, _ in entries), [k for k, ids, _ in entries if not ids]


@pytest.mark.parametrize("where", ["README.md", "docs/site/index.html"])
def test_the_survey_bibtex_is_the_bib_files_entry(where):
    bibtex, _ = _readme_lists() if where == "README.md" else _page_lists()
    assert bibtex == _entries()[0][2]


@pytest.mark.parametrize("where", ["README.md", "docs/site/index.html"])
def test_one_list_entry_per_bibtex_entry(where):
    _, items = _readme_lists() if where == "README.md" else _page_lists()
    entries = _entries()[1:]
    assert len(items) == len(entries)
    for key, ids, _ in entries:
        hits = [i for i in items if any(x.lower() in i.lower() for x in ids)]
        assert len(hits) == 1, f"{where}: {key} ({', '.join(ids)}) is in {len(hits)} list entries"
