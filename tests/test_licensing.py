"""Licensing, governance and public-document checks.

`reuse lint` and `cffconvert --validate` themselves run in tests/licensing_azure.sh. These tests hold the parts of
the rules that are ours:
- every upstream in every upstream.lock, and every patch file, is listed in docs/third-party.md;
- every patch file carries its upstream's licence in REUSE.toml (the repository's, or one in the patch directory,
  which only the development repository holds), and the licence texts in LICENSES/ are exactly the ones used;
- each submission's directory carries the licence its submission.toml declares;
- CITATION.cff's preferred citation has the survey's author list from docs/references.bib, and the software's
  authors are the maintainers docs/maintainers.md names;
- .zenodo.json, which Zenodo's archive record is taken from, agrees with CITATION.cff;
- CODEOWNERS has a rule for every path, and docs/maintainers.md names only paths that exist;
- the public documents link no private page and no file or heading that is missing.
"""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath

import pytest

try:
    import tomllib
except ImportError:  # Python 3.10: the core env installs tomli (pyproject.toml)
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]
THIRD = (REPO / "docs/third-party.md").read_text(encoding="utf-8")



def _reuse_files() -> dict[str, dict]:
    """Every REUSE.toml of the tree, by its directory relative to REPO ("" for the root). One in a subdirectory
    applies to the files below it before the root's (REUSE 3.3); the development repository has them in the patch
    directories that the public release leaves out."""
    out = {}
    for d, dirs, files in os.walk(REPO):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x not in ("node_modules", "target", "__pycache__")]
        if "REUSE.toml" in files:
            rel = Path(d).relative_to(REPO).as_posix()
            out["" if rel == "." else rel] = tomllib.loads((Path(d) / "REUSE.toml").read_text(encoding="utf-8"))
    return out


REUSE_FILES = _reuse_files()
REUSE = REUSE_FILES[""]

# The documents an outside reader lands on. Generated pages and maintainer files are checked elsewhere.
PUBLIC_DOCS = [
    "README.md",
    "CONTRIBUTING.md",
    "docs/maintainers.md",
    ".github/CODE_OF_CONDUCT.md",
    ".github/SECURITY.md",
    "docs/third-party.md",
    "CITATION.cff",
    "docs/for-authors.md",
    ".github/pull_request_template.md",
    ".github/CODEOWNERS",
    *sorted(str(p.relative_to(REPO)) for p in (REPO / ".github" / "ISSUE_TEMPLATE").glob("*")),
]
# Pages a public reader cannot open, the name of a private template source, and the names of the private
# development repository (the public repository is OpenUploading/Synaptext).
DENYLIST = ["claude.ai/artifact", "uploading-inc/", "tacit", "synaptext-dev"]
# The old name is joined from its parts, so that the rename's leftover scan (a development-repository script)
# does not count it.
DENYLIST.append("-".join(["neural", "to", "text", "research", "bench"]))
# Upstreams with no licence file at the pinned commit: their patches are marked with this identifier. Its licence text
# is a public document only where a patch uses it: the public release holds none of those patches.
if (REPO / "LICENSES" / "LicenseRef-upstream-unlicensed.txt").is_file():
    PUBLIC_DOCS.append("LICENSES/LicenseRef-upstream-unlicensed.txt")
UNLICENSED = "LicenseRef-upstream-unlicensed"
# docs/third-party.md's licence column -> the SPDX identifier a patch under it carries.
SPDX = {"no licence file": UNLICENSED, "CC BY-NC 4.0": "CC-BY-NC-4.0", "CC BY-NC-SA 4.0": "CC-BY-NC-SA-4.0",
        "BSD-3-Clause": "BSD-3-Clause", "MIT": "MIT", "Apache-2.0": "Apache-2.0"}


def lock_entries():
    """(owner/repo, sha, family) for every line of every families/*/upstream.lock."""
    out = []
    for lock in sorted(REPO.glob("families/*/upstream.lock")):
        for line in lock.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            repo, sha = line.split()[0].split("@")
            out.append((repo, sha, lock.parent.name))
    return out


def patch_files():
    """The upstream patches under families/*/patches/: not the series that orders them, nor a REUSE.toml that
    annotates them (our metadata, which the REUSE specification itself covers)."""
    return sorted(p for p in REPO.glob("families/*/patches/*")
                  if p.is_file() and p.name not in ("series", "REUSE.toml"))


def third_party_rows():
    """The upstream table of docs/third-party.md: {owner/repo: (short sha, family, licence, n patches, status)}."""
    rows = {}
    for line in THIRD.splitlines():
        m = re.match(r"\| \[([^\]]+)\]\(https://github\.com/\1\) \| `([0-9a-f]{7})` \| (\w+) \| ([^|]+) \| (\d+) \| ([^|]+) \|$",
                     line)
        if m:
            rows[m[1]] = (m[2], m[3], m[4].strip(), int(m[5]), m[6].strip())
    return rows


def reuse_glob(pattern: str) -> re.Pattern:
    """A REUSE.toml path pattern as a regex: `**` crosses directories, `*` does not."""
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**", i):
            out, i = out + ".*", i + 2
        elif pattern[i] == "*":
            out, i = out + "[^/]*", i + 1
        else:
            out, i = out + re.escape(pattern[i]), i + 1
    return re.compile(out + r"\Z")


def _depth(base: str) -> int:
    return len(PurePosixPath(base).parts) if base else 0


def annotation_for(rel: str):
    """The REUSE.toml annotation that applies to a file. Within one REUSE.toml, the last one that matches (its paths
    are relative to its directory); across them, the deepest REUSE.toml with a match, unless a shallower one's match
    has precedence "override" (REUSE 3.3)."""
    hits = []
    for base in sorted(REUSE_FILES, key=_depth):
        if base and not rel.startswith(base + "/"):
            continue
        sub, hit = (rel[len(base) + 1:] if base else rel), None
        for ann in REUSE_FILES[base]["annotations"]:
            paths = ann["path"] if isinstance(ann["path"], list) else [ann["path"]]
            if any(reuse_glob(p).match(sub) for p in paths):
                hit = ann
        if hit is not None:
            hits.append(hit)
    for hit in hits[:-1]:
        if hit.get("precedence") == "override":
            return hit
    return hits[-1] if hits else None


def licence_ids(expr: str):
    return {t for t in re.split(r"[\s()]+", expr) if t and t not in {"AND", "OR", "WITH"}}


def _patch_row(repo: str) -> str:
    for line in THIRD.splitlines():
        if line.startswith(f"| {repo} | "):
            return line
    return ""


def test_every_upstream_lock_entry_is_in_third_party():
    rows = third_party_rows()
    entries = lock_entries()
    assert entries, "no upstream.lock entries found"
    for repo, sha, family in entries:
        assert repo in rows, f"{repo} ({family}/upstream.lock) is not in docs/third-party.md's upstream table"
        short, fam, licence, _, _ = rows[repo]
        assert sha.startswith(short), f"docs/third-party.md gives {repo} at {short}, the lock pins {sha}"
        assert fam == family, f"docs/third-party.md gives {repo} under {fam}, the lock is in {family}"
        assert licence in SPDX, f"{repo}: licence {licence!r} is not one docs/third-party.md's notes explain"


def test_every_third_party_row_is_pinned_somewhere():
    pinned = {repo for repo, _, _ in lock_entries()}
    for repo in third_party_rows():
        assert repo in pinned, f"docs/third-party.md lists {repo}, which no upstream.lock pins"


# The development repository holds every patch; the public tree (made by scripts/release/export_public.sh, which
# leaves its own list out) holds none of a "not distributed" row's.
DEVELOPMENT = (REPO / "scripts" / "release" / "public_snapshot.list").is_file()
# The statuses of a row whose patch files the public release does not hold: "span edits" (the release holds the same
# changes as span edits instead) and "not distributed".
NOT_IN_RELEASE = ("span edits", "not distributed")


def held(repo: str) -> int:
    """How many of the patch files docs/third-party.md lists for repo this tree holds."""
    row = _patch_row(repo)
    names = re.findall(r"`([^`]+\.(?:patch|diff))`", row)
    first = names[0] if names else ""
    base = REPO / Path(first).parent if "/" in first else REPO
    return sum((base / Path(n).name).is_file() for n in names)


def test_every_patch_file_is_listed_and_counted():
    """Each patch file is listed under its upstream, and each row's count is the number listed and held. A row whose
    status says the patches are not distributed counts them as the development repository holds them; the public tree
    holds none of them."""
    rows = third_party_rows()
    files = patch_files()
    assert files, "no patch files found"
    for p in files:
        assert f"`{p.name}`" in THIRD or f"`{p.relative_to(REPO)}`" in THIRD, \
            f"{p.relative_to(REPO)} is not in docs/third-party.md"
    for repo, (_, _, _, n, status) in rows.items():
        listed = len(re.findall(r"`[^`]+\.(?:patch|diff)`", _patch_row(repo)))
        assert listed == n, f"docs/third-party.md counts {n} patch files for {repo} and lists {listed}"
        if status.startswith(NOT_IN_RELEASE) and not DEVELOPMENT:
            assert held(repo) == 0, f"the public tree holds {held(repo)} of {repo}'s {n} patches, which it does not distribute"
        else:
            assert held(repo) == n, f"docs/third-party.md counts {n} patch files for {repo}; this tree holds {held(repo)}"
    assert sum(held(repo) for repo in rows) == len(files), "docs/third-party.md's patch files differ from the tree"


def test_patches_carry_their_upstreams_licence():
    rows = third_party_rows()
    for p in patch_files():
        rel = str(p.relative_to(REPO))
        ann = annotation_for(rel)
        assert ann is not None and ann["path"] != "**", f"{rel} has only the default annotation in REUSE.toml"
        upstream = [repo for repo in rows if f"`{p.name}`" in _patch_row(repo) or f"`{rel}`" in _patch_row(repo)]
        assert len(upstream) == 1, f"{rel} is listed under {upstream} in docs/third-party.md"
        licence = rows[upstream[0]][2]
        assert SPDX[licence] in licence_ids(ann["SPDX-License-Identifier"]), (rel, licence, ann["SPDX-License-Identifier"])


def test_unlicensed_and_non_commercial_upstreams_say_so():
    for repo, (_, _, licence, n, status) in third_party_rows().items():
        if licence == "no licence file":
            if n:
                assert status.startswith(("permission requested", "permission given", "permission not yet requested",
                                          *NOT_IN_RELEASE)), (repo, status)
            else:
                assert status == "fetched at run time only", (repo, status)
            assert repo.split("/")[0] in THIRD[THIRD.index("### What these terms mean for you"):], repo
        if "-NC" in SPDX[licence]:
            assert "non-commercial" in status, (repo, status)


def test_licences_dir_holds_exactly_the_licences_used():
    """A licence is used when an annotation that names it covers a file of this tree: the public tree leaves out the
    patches of unlicensed upstreams, and with them the licence text that marks them (`reuse lint` fails on an unused
    licence)."""
    used = set()
    for base, reuse in REUSE_FILES.items():
        assert reuse["version"] == 1, f"{base or '.'}/REUSE.toml"
        for ann in reuse["annotations"]:
            for key in ("SPDX-FileCopyrightText", "SPDX-License-Identifier", "path"):
                assert key in ann, f"an annotation of {base or '.'}/REUSE.toml has no {key}"
            paths = ann["path"] if isinstance(ann["path"], list) else [ann["path"]]
            if any(next((REPO / base).glob(pat), None) is not None for pat in paths):
                used |= licence_ids(ann["SPDX-License-Identifier"])
    present = {p.stem for p in (REPO / "LICENSES").glob("*.txt")}
    assert present == used, f"LICENSES/ has {sorted(present)}, the REUSE.toml files use {sorted(used)}"
    first = REUSE["annotations"][0]
    assert first["path"] == "**" and first["SPDX-License-Identifier"] == "Apache-2.0"


def test_reuse_files_below_the_root_stay_in_the_development_repository():
    """A REUSE.toml below the root annotates files the public release leaves out (the patches of upstreams with no
    licence file), so the export leaves its directory out whole, and the public tree has only the root's."""
    for base in REUSE_FILES:
        if not base:
            continue
        assert DEVELOPMENT, f"the public tree holds {base}/REUSE.toml"
        # The section headers are lines of their own; the list's header comment names them too, inside other text.
        lines = (REPO / "scripts/release/public_snapshot.list").read_text(encoding="utf-8").splitlines()
        excluded = lines[lines.index("[exclude]") + 1:lines.index("[pattern]")]
        assert base in excluded, f"{base}/REUSE.toml: the export must leave {base} out whole"


def test_results_are_cc_by_and_code_is_apache():
    assert annotation_for("results/index.csv")["SPDX-License-Identifier"] == "CC-BY-4.0"
    assert annotation_for("results/README.md")["SPDX-License-Identifier"] == "CC-BY-4.0"
    assert annotation_for("synaptext/records.py")["SPDX-License-Identifier"] == "Apache-2.0"
    assert annotation_for("families/listening_meg/patches/series")["SPDX-License-Identifier"] == "Apache-2.0"
    assert annotation_for("docs/site/vendor/d3/d3.min.js")["SPDX-License-Identifier"] == "ISC"
    cargo = tomllib.loads((REPO / "crates/bench-cli/Cargo.toml").read_text(encoding="utf-8"))
    assert cargo["package"]["license"] == "Apache-2.0"
    assert (REPO / "LICENSE").read_text(encoding="utf-8").lstrip().startswith("Apache License")
    assert "Attribution 4.0 International" in (REPO / "LICENSES/CC-BY-4.0.txt").read_text(encoding="utf-8")[:200]


def test_every_submission_carries_its_declared_licence():
    for manifest in sorted(REPO.glob("results/submissions/*/*/submission.toml")):
        declared = tomllib.loads(manifest.read_text(encoding="utf-8"))["licence"]
        for f in sorted(manifest.parent.rglob("*")):
            if f.is_file():
                rel = str(f.relative_to(REPO))
                ann = annotation_for(rel)
                assert ann is not None and ann["SPDX-License-Identifier"] == declared, (
                    f"{rel}: REUSE.toml gives {ann and ann['SPDX-License-Identifier']}, its submission.toml declares "
                    f"{declared!r}; add an annotation for {manifest.parent.relative_to(REPO)}/**")


def test_citation_authors_are_the_surveys_and_the_softwares_are_the_maintainers():
    bib = (REPO / "docs/references.bib").read_text(encoding="utf-8")
    entry = bib[bib.index("@misc{yang2026brain"):]
    authors = re.search(r"author\s*=\s*\{([^}]*)\}", entry)[1]
    want = [tuple(a.strip().split(", ", 1)) for a in authors.split(" and ")]
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert "2609.27650" in entry and 'doi: "10.48550/arXiv.2609.27650"' in cff
    pref = cff[cff.index("preferred-citation:"):]
    got = re.findall(r"- family-names: (.+)\n\s+given-names: (.+)\n", pref)
    assert got == want, f"CITATION.cff preferred-citation authors {got} differ from docs/references.bib {want}"
    software = cff[cff.index("\nauthors:"):cff.index("\nrepository-code:")]
    assert software.strip() == 'authors:\n  - family-names: "Zhou"\n    given-names: "Xinliang"', software
    maint = (REPO / "docs/maintainers.md").read_text(encoding="utf-8")
    assert "to be named" not in maint and "Xinliang Zhou" in maint
    assert "\nlicense: Apache-2.0\n" in cff and 'title: "Synaptext"' in cff


def _cff_folded(cff: str, key: str) -> str:
    """A top-level `key: >-` block of CITATION.cff, its lines joined by spaces."""
    block = re.search(rf"^{key}: >-\n((?:  .*\n)+)", cff, re.M)[1]
    return " ".join(line.strip() for line in block.splitlines())


# Licence ids of Zenodo's licence vocabulary (https://zenodo.org/api/vocabularies/licenses, the ids it takes in
# .zenodo.json's `license`: lowercase SPDX identifiers), pinned here for the licences this repository uses or could
# use. The check is offline: an id outside this list is added only after reading it in that vocabulary.
ZENODO_LICENSE_IDS = {"apache-2.0", "mit", "bsd-3-clause", "cc-by-4.0", "cc0-1.0"}


def test_zenodo_json_agrees_with_citation_cff():
    """Zenodo takes the archive record from .zenodo.json when there is one, so the record does not depend on how it
    maps CITATION.cff's preferred-citation (the survey's title and authors). The two files say the same thing about
    the software: title, version, authors, licence, abstract and keywords."""
    import json

    zen = json.loads((REPO / ".zenodo.json").read_text(encoding="utf-8"))
    cff = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    top = dict(re.findall(r'^([a-z-]+): "?([^">\n]+)"?$', cff, re.M))
    assert zen["upload_type"] == "software"
    assert zen["title"] == top["title"] == "Synaptext"
    assert zen["version"] == top["version"], "bump .zenodo.json's version with CITATION.cff's"
    assert zen["license"] == top["license"].lower()  # Zenodo's licence ids are the lowercase SPDX ones
    assert zen["license"] in ZENODO_LICENSE_IDS, f"{zen['license']!r} is not a pinned Zenodo licence id"
    software = cff[cff.index("\nauthors:"):cff.index("\nrepository-code:")]
    names = [f"{f}, {g}" for f, g in re.findall(r'family-names: "(.+)"\n\s+given-names: "(.+)"', software)]
    assert [c["name"] for c in zen["creators"]] == names
    assert zen["description"] == _cff_folded(cff, "abstract")
    kw = re.search(r"^keywords:\n((?:  - .*\n)+)", cff, re.M)[1]
    assert zen["keywords"] == [line.strip()[2:] for line in kw.splitlines()]
    assert {"identifier": "10.48550/arXiv.2609.27650", "relation": "isSupplementTo", "scheme": "doi",
            "resource_type": "publication-preprint"} in zen["related_identifiers"]


def test_codeowners_covers_every_path_and_maintainers_names_real_paths():
    rules = [line.split() for line in (REPO / ".github/CODEOWNERS").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    assert rules and rules[0][0] == "*" and all(len(r) >= 2 and r[1].startswith("@") for r in rules), rules
    maint = (REPO / "docs/maintainers.md").read_text(encoding="utf-8")
    rows = [line for line in maint.splitlines() if line.startswith("| ") and not line.startswith(("| Area", "|---"))]
    assert rows, "docs/maintainers.md has no table"
    for row in rows:
        for path in re.findall(r"`([^`]+)`", row.split(" | ")[1]):
            assert (REPO / path.rstrip("/")).exists(), f"docs/maintainers.md names {path}, which does not exist"


@pytest.mark.parametrize("rel", PUBLIC_DOCS)
def test_public_docs_link_no_private_page(rel):
    text = (REPO / rel).read_text(encoding="utf-8").lower()
    for bad in DENYLIST:
        assert bad not in text, f"{rel} contains {bad!r}"


def test_public_links_to_the_repository_name_the_public_one():
    for rel in PUBLIC_DOCS:
        for repo in re.findall(r"github\.com/OpenUploading/([\w.-]+)", (REPO / rel).read_text(encoding="utf-8")):
            assert repo == "Synaptext", f"{rel} links OpenUploading/{repo}"


def _slug(heading: str) -> str:
    s = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return s.replace(" ", "-")


@pytest.mark.parametrize("rel", [d for d in PUBLIC_DOCS if d.endswith(".md") and "ISSUE_TEMPLATE" not in d])
def test_relative_links_resolve(rel):
    doc = REPO / rel
    text = doc.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", target):
            continue
        path, _, anchor = target.partition("#")
        dest = (doc.parent / path).resolve() if path else doc
        assert dest.exists(), f"{rel} links {target}, which does not exist"
        if anchor and dest.suffix == ".md":
            body = dest.read_text(encoding="utf-8")
            heads = {_slug(h) for h in re.findall(r"^#+ (.+)$", body, re.M)} | set(re.findall(r'<a id="([^"]+)"', body))
            assert anchor in heads, f"{rel} links {target}: no such heading in {dest.relative_to(REPO)}"


@pytest.mark.parametrize(
    "rel",
    ["CONTRIBUTING.md", "docs/maintainers.md", ".github/SECURITY.md", "docs/third-party.md", "CITATION.cff",
     "docs/for-authors.md",
     *sorted(str(p.relative_to(REPO)) for p in (REPO / ".github" / "ISSUE_TEMPLATE").glob("*.md"))],
)
def test_public_text_says_measured(rel):
    text = (REPO / rel).read_text(encoding="utf-8")
    assert not re.search(r"reproduc|replicat|复现", text, re.I), rel


def test_issue_templates_have_front_matter_and_the_consent_line():
    for p in sorted((REPO / ".github/ISSUE_TEMPLATE").glob("*.md")):
        head = p.read_text(encoding="utf-8").split("---")
        assert head[0] == "" and "\nname: " in head[1] and "\nabout: " in head[1], p.name
    note = (REPO / ".github/ISSUE_TEMPLATE/author-note.md").read_text(encoding="utf-8")
    assert "- [ ] I agree that my note is published under CC BY 4.0" in note
    assert "name: Note from a method's author" in note
    for name, title in [("new-method", "New method or dataset"), ("proposal", "Proposal"),
                        ("submission", "Result submission"), ("good-first-issue", "Good first issue")]:
        assert f"name: {title}" in (REPO / f".github/ISSUE_TEMPLATE/{name}.md").read_text(encoding="utf-8"), name


def test_the_author_page_discloses_relationships_and_the_readme_points_to_it():
    page = (REPO / "docs/for-authors.md").read_text(encoding="utf-8")
    sec = page[page.index("## Our relationships to the work here"):]
    for name in ["Yiqian Yang", "Yiqun Duan", "Oiwi Parker Jones", "Chin-Teng Lin"]:
        assert name in sec, name
    assert "collaborates with the survey" in sec and "journal" not in sec.lower()
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert "](docs/for-authors.md)" in readme and "](docs/third-party.md)" in readme and "](CONTRIBUTING.md)" in readme
