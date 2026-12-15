"""tests/links.py without the network: how it reads links, where it resolves them, and how it fetches (with a fake
opener). The check of the real pages runs in the Azure ML step tests/links_azure.sh (docs/ci.md)."""
import io
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import links  # noqa: E402

REPO = "https://github.com/Org/Thing"


def test_markdown_links_skip_code_and_comments_and_keep_every_kind():
    text = """# Page
<!-- description: see https://hidden.example.net/x -->
See [a](docs/a.md#b), ![img](fig.svg "title"), <https://auto.org/x>, and https://bare.org/y.
`[not](a link)` and `https://not.org` in code.

```bash
synaptext go https://in.fence.org
```

[ref]: https://ref.org/z
<a href="raw.html">r</a> [wiki](https://en.wikipedia.org/wiki/Foo_(bar))
"""
    got = [t for _, t in links.markdown_links(text)]
    assert got == ["docs/a.md#b", "fig.svg", "https://auto.org/x", "https://bare.org/y", "https://ref.org/z",
                   "https://en.wikipedia.org/wiki/Foo_(bar)", "raw.html"]
    assert links.markdown_links(text)[0][0] == 3


def test_github_anchors():
    assert links.slug("3. Evaluation rules") == "3-evaluation-rules"
    assert links.slug("`synaptext site --out DIR`") == "synaptext-site---out-dir"
    assert links.slug("Données: Ü & ß") == "données-ü--ß"
    assert links.slug("See [the guide](x.md) **now**") == "see-the-guide-now"
    heading = "`synaptext measure <experiment> [--gpu N] [--yes]`"
    assert links.slug(heading) == "synaptext-measure-experiment---gpu-n---yes"
    assert links.slug("A <b>bold</b> `<tag>`") == "a-bold-tag"
    text = "# A\n\n## Usage\n\n```\n## Not a heading\n```\n\n## Usage\n<a id=\"here\"></a>\n"
    assert links.markdown_anchors(text) == {"a", "usage", "usage-1", "here"}


@pytest.fixture
def tree(tmp_path):
    t, s = tmp_path / "public", tmp_path / "site"
    for p, body in {
        "README.md": "# Thing\n\n## Quick start\n",
        "docs/guide.md": "# Guide\n\n## 2. Usage\n",
        "tests/test_x.py": "",
        ".github/ISSUE_TEMPLATE/bug.md": "",
        ".github/SECURITY.md": "",
    }.items():
        (t / p).parent.mkdir(parents=True, exist_ok=True)
        (t / p).write_text(body)
    for p, body in {"index.html": '<h2 id="cite">C</h2>', "docs/guide.html": '<h2 id="usage">U</h2>'}.items():
        (s / p).parent.mkdir(parents=True, exist_ok=True)
        (s / p).write_text(body)
    return t, s


def check(tree, page, target, in_site=False):
    t, s = tree
    c = links.Checker(t, s, REPO, commit="abcdef1234567890")
    base = (s if in_site else t) / Path(page).parent
    c.link(page, base, target, in_site)
    return c


@pytest.mark.parametrize("page,target,why", [
    ("docs/guide.md", "../README.md#quick-start", None),
    ("docs/guide.md", "../README.md#gone", "README.md has no anchor #gone"),
    ("docs/guide.md", "missing.md", "has no docs/missing.md"),
    ("docs/guide.md", "../../etc/passwd", "leaves the repository"),
    ("docs/guide.md", "/tests/test_x.py", None),
    ("docs/guide.md", "../tests/", None),
])
def test_repository_links(tree, page, target, why):
    c = check(tree, page, target)
    assert (c.failures == []) if why is None else (len(c.failures) == 1 and why in c.failures[0]), c.failures


@pytest.mark.parametrize("page,target,why", [
    ("docs/guide.html", "../index.html#cite", None),
    ("docs/guide.html", "../index.html#gone", "has no anchor #gone"),
    ("docs/guide.html", "/index.html", "the host's root"),
    ("docs/guide.html", "other.html", "no such file"),
    ("index.html", "docs/", "no such file"),
    ("index.html", "{{repository}}/x", "unfilled template placeholder"),
])
def test_site_links(tree, page, target, why):
    c = check(tree, page, target, in_site=True)
    assert (c.failures == []) if why is None else (len(c.failures) == 1 and why in c.failures[0]), c.failures


@pytest.mark.parametrize("target,why", [
    (f"{REPO}/blob/main/docs/guide.md#2-usage", None),
    (f"{REPO}/blob/abcdef1/tests/test_x.py", None),
    (f"{REPO}/tree/v0.1.0/docs", None),
    (f"{REPO}/tree/abcdef1234567890", None),
    (f"{REPO}/tree/1234567", "has no ref 1234567"),
    (f"{REPO}/blob/main/internal/PLAN.md", "the export leaves it out"),
    (f"{REPO}/blob/main/docs/guide.md#gone", "no anchor #gone"),
    (f"{REPO}/blob/1234567/README.md", "has no ref 1234567"),
    (f"{REPO}/issues/12", "empty tracker"),
    (f"{REPO}/commit/9999999", "empty tracker"),
    (f"{REPO}/issues/new/choose", None),
    (f"{REPO}/issues/new?template=bug.md", None),
    (f"{REPO}/issues/new?template=owner-ruling.md", "has no .github/ISSUE_TEMPLATE/owner-ruling.md"),
    (f"{REPO}/security/policy", None),
    ("https://raw.githubusercontent.com/Org/Thing/main/tests/test_x.py", None),
    ("https://raw.githubusercontent.com/Org/Thing/main/scripts/x.sh", "has no scripts/x.sh"),
    ("https://org.github.io/Thing/#cite", None),
    ("https://org.github.io/Thing/docs/guide.html#gone", "has no anchor #gone"),
])
def test_links_to_this_repository_and_its_site(tree, target, why):
    c = check(tree, "README.md", target)
    assert c.external == {}, "never fetched"
    assert (c.failures == []) if why is None else (len(c.failures) == 1 and why in c.failures[0]), c.failures


def test_other_addresses_are_fetched_listed_or_skipped(tree):
    c = links.Checker(*tree, REPO)
    for t in [f"{REPO}", f"{REPO}/releases", "https://doi.org/10.1/x#frag", "https://example.org/a",
              "http://localhost:8000/", "https://<region>.api.azureml.ms", "mailto:a@b.org", "ftp://x.org/y"]:
        c.link("README.md", tree[0], t, False)
    assert c.failures == []
    assert list(c.external) == ["https://doi.org/10.1/x"]
    assert len(c.listed) == 6


class Answer:
    def __init__(self, status, retry_after=None):
        self.status, self.headers = status, {"Retry-After": retry_after} if retry_after else {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self, n):
        return b""


def opener(script):
    """A fake urlopen that answers each request from `script`: a status, or an exception to raise."""
    calls = []

    def open_(req, timeout):
        calls.append(req.get_method())
        a = script.pop(0)
        if isinstance(a, Exception):
            raise a
        if a >= 400:
            raise urllib.error.HTTPError(req.full_url, a, "x", {}, io.BytesIO())
        return Answer(a)
    open_.calls = calls
    return open_


@pytest.mark.parametrize("script,ok,calls,sleeps", [
    ([200], True, ["HEAD"], []),
    ([405, 200], True, ["HEAD", "GET"], []),
    ([urllib.error.URLError("reset"), 200], True, ["HEAD", "GET"], []),
    ([404, 404], False, ["HEAD", "GET"], []),
    ([503, 503, 200], True, ["HEAD", "GET", "HEAD"], [2]),
    ([TimeoutError(), TimeoutError(), 200], True, ["HEAD", "GET", "HEAD"], [2]),
    ([503] * 8, False, ["HEAD", "GET"] * 4, [2, 4, 8]),
])
def test_fetch_tries_get_and_retries_what_may_pass(script, ok, calls, sleeps):
    o, slept = opener(list(script)), []
    got, what = links.fetch("https://x.org/", retries=3, opener=o, sleep=slept.append)
    assert (got, o.calls, slept) == (ok, calls, sleeps), what


def test_a_doi_is_asked_of_the_registry_not_the_publisher():
    seen = []

    def open_(req, timeout):
        seen.append(req.full_url)
        return Answer(200)
    assert links.fetch("https://doi.org/10.1056/NEJMoa2314132", opener=open_)[0]
    assert links.fetch("https://example.net/x", opener=open_)[0]
    assert seen == ["https://doi.org/api/handles/10.1056/NEJMoa2314132", "https://example.net/x"]


def test_the_exit_status_and_the_allow_list(tree, monkeypatch, capsys):
    t, s = tree
    (t / "pipeline").mkdir()
    (t / "pipeline/dashboard.toml").write_text(f'repository = "{REPO}"\n')
    (t / "docs/guide.md").write_text("# Guide\n\n[x](https://dead.org/a) [y](https://shy.org/b)\n")
    monkeypatch.setattr(links, "fetch_all", lambda urls, **k: {u: (False, "HTTP 404") for u in urls})
    monkeypatch.setattr(links, "ALLOWED", [("https://shy.org/", "answers 403 to scripts")])
    assert links.main(["--repo", str(t), "--site", str(s)]) == 1
    out = capsys.readouterr().out
    assert "https://dead.org/a: HTTP 404, linked from docs/guide.md:3" in out
    assert "allowed: answers 403 to scripts" in out
    monkeypatch.setattr(links, "ALLOWED", [("https://shy.org/", "x"), ("https://dead.org/", "y")])
    assert links.main(["--repo", str(t), "--site", str(s)]) == 0
    assert links.main(["--repo", str(t / "none")]) == 2
