"""Every link of the public pages: the results site and the Markdown a visitor reads on GitHub.

    python -I tests/links.py --repo TREE --site SITE [--offline] [--rate S] [--retries N] [--timeout S]

TREE is a checkout of the public snapshot and SITE the site `synaptext site` built from it. tests/links_azure.sh makes
both on an Azure ML node, from the exported tree, as .github/workflows/pages.yml would. The pages are every HTML file
of SITE, and README.md, AGENTS.md, CONTRIBUTING.md and docs/**/*.md of TREE as GitHub shows them: links in fenced code,
inline code and HTML comments are not links.

1. A link inside the site, or inside the repository, must reach a file of the site (a directory means its index.html)
   or of TREE, and its #anchor an id of that page: for Markdown, a heading's anchor as GitHub writes it, or an
   explicit id. A site link may not start at the host's root (`/x`): GitHub Pages serves the site under /<repo>/.
2. A link to this repository on GitHub (blob, tree, raw, edit, raw.githubusercontent.com) must name a file TREE holds,
   at a ref the public repository will have: main, HEAD, a release tag, or TREE's own commit. The private repository's
   commits, issues and pull requests are not in it. A link to the site's own address on GitHub Pages is checked as a
   site link. The repository's other pages (its root, the tracker, releases) are listed, not fetched: the repository is
   private until launch.
3. Every other http(s) address is fetched, one request at a time per host, at most one every --rate seconds (default
   1), HEAD first and GET when HEAD fails, with --retries retries (default 3) on a timeout, a lost connection, 429 or
   a 5xx answer. A doi.org address is looked up in the DOI registry instead of followed to the publisher. An address
   that still fails is dead, and fails the check, unless ALLOWED lists it with its reason. Example addresses
   (example.org, localhost, ones with a <placeholder>) are not fetched. A #fragment of an external address is not
   checked.

Every failure is collected and the summary is printed last. Exit 0 when nothing failed, 1 otherwise, 2 on a usage
error. --offline skips step 3.
"""
import argparse
import concurrent.futures
import html.parser
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# External addresses that fail for a reason other than being dead, each with that reason: (address prefix, reason).
# An entry is still fetched; its failure is reported as allowed, and an entry no page uses, or that answers, is
# reported as stale.
ALLOWED = [
    ("https://eval.ai/web/challenges/challenge-page/2099",
     "EvalAI answered HTTP 503 in three checks on 2026-12-18 (two link-check runs and a direct fetch); it is the "
     "B2T'24 challenge's own page, which docs/COVERAGE.md cites"),
]

USER_AGENT = "Mozilla/5.0 (compatible; synaptext-link-check/1.0)"
MARKDOWN = ("README.md", "AGENTS.md", "CONTRIBUTING.md")
EXAMPLE_HOSTS = re.compile(r"(^|\.)(example\.(org|com|net)|localhost|local|test|invalid)$|^127\.|^0\.0\.0\.0$")
RELEASE_TAG = re.compile(r"^v\d+\.\d+\.\d+([-.+][0-9A-Za-z.-]+)?$")
SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
PLACEHOLDER = re.compile(r"[<>{}$]|\.\.\.|…")

# --- reading links ----------------------------------------------------------------------------------------------------

FENCE = re.compile(r"^\s*(```+|~~~+)")
INLINE_CODE = re.compile(r"(`+)(.+?)\1")
COMMENT = re.compile(r"<!--.*?-->", re.S)
TARGET = r"<([^<>\n]+)>|((?:[^()\s]|\((?:[^()\s])*\))+)"
TITLE = r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^)]*\)))?"
INLINE_LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(?:" + TARGET + ")" + TITLE + r"\s*\)")
REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(?:<([^<>]+)>|(\S+))")
AUTOLINK = re.compile(r"<((?:https?|mailto):[^<>\s]+)>")
HTML_ATTR = re.compile(r"""\b(?:href|src)\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.I)
BARE_URL = re.compile(r"""(?<![(<\["'=/\w])https?://[^\s<>"'`)\]]+""")
HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
EXPLICIT_ID = re.compile(r"""<[A-Za-z][\w-]*\s[^>]*\b(?:id|name)\s*=\s*["']([^"']+)["']""", re.I)


def blank(match):
    """The match as spaces, so the columns and lines of the rest stay where they were."""
    return re.sub(r"[^\n]", " ", match.group(0))


def markdown_links(text):
    """(line number, target) of every link GitHub shows in a Markdown text."""
    text = COMMENT.sub(blank, text)
    out, fenced = [], None
    for n, line in enumerate(text.splitlines(), 1):
        m = FENCE.match(line)
        if m:
            mark = m.group(1)[0] * 3
            if fenced is None:
                fenced = mark
            elif mark == fenced:
                fenced = None
            continue
        if fenced:
            continue
        line = INLINE_CODE.sub(blank, line)
        found = []
        for m in INLINE_LINK.finditer(line):
            found.append(m.group(1) or m.group(2))
        m = REF_DEF.match(line)
        if m:
            found.append(m.group(1) or m.group(2))
        found += [m.group(1) for m in AUTOLINK.finditer(line)]
        found += [m.group(1) or m.group(2) for m in HTML_ATTR.finditer(line)]
        # a bare address: GitHub links it too; trailing punctuation is the sentence's
        rest = INLINE_LINK.sub(blank, line)
        rest = AUTOLINK.sub(blank, rest)
        rest = HTML_ATTR.sub(blank, rest)
        if REF_DEF.match(line):
            rest = ""
        found += [m.group(0).rstrip(".,;:!?*_~") for m in BARE_URL.finditer(rest)]
        out += [(n, t.strip()) for t in found if t and t.strip()]
    return out


def slug(text):
    """The anchor GitHub gives a heading: its text without markup, lower case, punctuation dropped, spaces as -.
    Inside a code span every character is text (`<experiment>` is not a tag)."""
    out = []
    for part in re.split(r"(`+[^`]*`+)", text):
        if part.startswith("`"):
            out.append(part.strip("`"))
        else:
            part = re.sub(r"<[^>]+>", "", part)
            out.append(re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", part).replace("*", ""))
    return re.sub(r"[^\w\- ]", "", "".join(out).lower()).replace(" ", "-")


def markdown_anchors(text):
    """Every anchor of a Markdown page: its headings' (a repeated one gets -1, -2, ...) and explicit ids."""
    text = COMMENT.sub(blank, text)
    seen, out, fenced = {}, set(), None
    for line in text.splitlines():
        m = FENCE.match(line)
        if m:
            mark = m.group(1)[0] * 3
            fenced = mark if fenced is None else (None if mark == fenced else fenced)
            continue
        if fenced:
            continue
        out.update(EXPLICIT_ID.findall(line))
        h = HEADING.match(line)
        if h:
            base = slug(h.group(2))
            k = seen.get(base, 0)
            seen[base] = k + 1
            out.add(base if k == 0 else f"{base}-{k}")
    return out


class _Html(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.links, self.ids = [], set()

    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if v is None:
                continue
            if k in ("id", "name") and (k == "id" or tag == "a"):
                self.ids.add(v)
            if k in ("href", "src"):
                self.links.append((self.getpos()[0], v.strip()))


def html_page(text):
    """(links as (line, target), ids) of an HTML page."""
    p = _Html()
    p.feed(text)
    p.close()
    return p.links, p.ids


# --- checking ---------------------------------------------------------------------------------------------------------


class Checker:
    def __init__(self, tree, site, repository, commit=""):
        self.tree, self.site = Path(tree).resolve(), Path(site).resolve() if site else None
        self.repository = repository.rstrip("/")
        self.commit = commit
        owner, name = urllib.parse.urlparse(self.repository).path.strip("/").split("/")[:2]
        self.owner, self.name = owner, name
        o, r = re.escape(owner), re.escape(name)
        self.own = re.compile(rf"^https?://github\.com/{o}/{r}(?:\.git)?(?P<rest>[/?#].*)?$", re.I)
        self.raw = re.compile(rf"^https?://raw\.githubusercontent\.com/{o}/{r}/(?P<ref>[^/]+)/(?P<path>[^?#]*)", re.I)
        self.pages = re.compile(rf"^https?://{re.escape(owner.lower())}\.github\.io/{r}(?P<rest>[/?#].*)?$", re.I)
        self.failures, self.listed, self.external = [], [], {}
        self._anchors = {}

    def fail(self, where, target, why):
        self.failures.append(f"{where}: {target}: {why}")

    # anchors of a file of the tree or the site, read once
    def anchors(self, path):
        if path not in self._anchors:
            text = path.read_text(errors="replace")
            self._anchors[path] = markdown_anchors(text) if path.suffix == ".md" else html_page(text)[1]
        return self._anchors[path]

    def _anchor(self, where, target, path, frag):
        frag = urllib.parse.unquote(frag)
        if frag and path.is_file() and path.suffix in (".md", ".html") and frag not in self.anchors(path):
            self.fail(where, target, f"{path.name} has no anchor #{frag}")

    def tree_path(self, where, target, path, frag, how="the repository"):
        """A path of the tree, given from its root: it must exist (and its anchor)."""
        path = urllib.parse.unquote(path).strip("/")
        p = (self.tree / path).resolve()
        if p != self.tree and self.tree not in p.parents:
            return self.fail(where, target, "leaves the repository")
        if not p.exists():
            return self.fail(where, target, f"{how} has no {path or '/'} (the export leaves it out, or it moved)")
        self._anchor(where, target, p, frag)

    def site_path(self, where, target, path, frag):
        """A path of the site, given from its root."""
        p = (self.site / urllib.parse.unquote(path).lstrip("/")).resolve()
        if p != self.site and self.site not in p.parents:
            return self.fail(where, target, "leaves the site")
        if p.is_dir():
            p = p / "index.html"
        if not p.is_file():
            return self.fail(where, target, "the site has no such file")
        self._anchor(where, target, p, frag)

    def absolute(self, where, target):
        """An http(s) address: this repository, the site's own address, or an external one."""
        m = self.pages.match(target)
        if m and not self.site:
            return self.listed.append(("the site's own address, not checked without --site", target))
        if m:
            rest = m.group("rest") or "/"
            path, _, frag = rest.partition("#")
            return self.site_path(where, target, path.split("?")[0], frag)
        m = self.raw.match(target)
        if m:
            return self.own_ref(where, target, m.group("ref"), m.group("path"), "", "blob")
        m = self.own.match(target)
        if m:
            return self.own_page(where, target, m.group("rest") or "")
        host = (urllib.parse.urlparse(target).hostname or "").lower()
        if not host or EXAMPLE_HOSTS.search(host) or PLACEHOLDER.search(target):
            return self.listed.append(("an example address, not fetched", target))
        self.external.setdefault(target.split("#")[0], []).append(where)

    def own_ref(self, where, target, ref, path, frag, kind):
        own_commit = self.commit and len(ref) >= 7 and self.commit.startswith(ref)
        if not (ref in ("main", "HEAD") or RELEASE_TAG.match(ref) or own_commit):
            return self.fail(where, target,
                             f"the public repository has no ref {ref} (it has main, its tags and its own commit)")
        self.tree_path(where, target, path, frag, how="the public repository")

    def own_page(self, where, target, rest):
        path, _, frag = rest.partition("#")
        path, _, query = path.partition("?")
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("blob", "tree", "raw", "edit", "blame"):
            return self.own_ref(where, target, parts[1], "/".join(parts[2:]), frag, parts[0])
        tracker = ("issues", "pull", "pulls", "commit", "compare")
        if len(parts) >= 2 and parts[0] in tracker and parts[1] != "new":
            if parts[0] == "commit" and self.commit and len(parts[1]) >= 7 and self.commit.startswith(parts[1]):
                return None
            return self.fail(where, target, "the private repository's issue, pull request or commit: the public "
                             "repository starts with one commit and an empty tracker")
        if parts[:3] == ["issues", "new", "choose"]:
            return self.tree_path(where, target, ".github/ISSUE_TEMPLATE", "", how="the public repository")
        if parts[:2] == ["issues", "new"]:
            t = urllib.parse.parse_qs(query).get("template")
            if t:
                return self.tree_path(where, target, f".github/ISSUE_TEMPLATE/{t[0]}", "", how="the public repository")
        if parts[:2] == ["security", "policy"]:
            if not any((self.tree / p).is_file() for p in ("SECURITY.md", ".github/SECURITY.md", "docs/SECURITY.md")):
                self.fail(where, target, "the repository has no SECURITY.md")
            return None
        self.listed.append(("a page of this repository on GitHub, not fetched while it is private", target))

    def link(self, where, base, target, in_site):
        """One link of a page: `base` is the page's directory, `in_site` says whether the page is a site page."""
        if not target or target.startswith(("mailto:", "tel:", "data:", "javascript:")):
            return None
        if "{{" in target or "}}" in target:
            return self.fail(where, target, "an unfilled template placeholder")
        if target.startswith("//"):
            target = "https:" + target
        if re.match(r"^https?://", target, re.I):
            return self.absolute(where, target)
        if SCHEME.match(target):
            return self.listed.append((f"a {target.split(':')[0]}: link, not checked", target))
        path, _, frag = target.partition("#")
        path = path.split("?")[0]
        if in_site:
            if path.startswith("/"):
                return self.fail(where, target, "starts at the host's root, which on GitHub Pages is not the site's")
            rel = (base / urllib.parse.unquote(path)).resolve() if path else None
            root = self.site
        else:
            if path.startswith("/"):
                rel = (self.tree / urllib.parse.unquote(path).lstrip("/")).resolve()
            else:
                rel = (base / urllib.parse.unquote(path)).resolve() if path else None
            root = self.tree
        if rel is None:  # an anchor of the page itself
            return None
        if rel != root and root not in rel.parents:
            return self.fail(where, target, "leaves the site" if in_site else "leaves the repository")
        rp = rel.relative_to(root).as_posix()
        if in_site:
            return self.site_path(where, target, rp, frag)
        return self.tree_path(where, target, rp, frag)

    def run_pages(self):
        n = 0
        if self.site:
            for page in sorted(self.site.rglob("*.html")):
                links, _ = html_page(page.read_text(errors="replace"))
                rel = page.relative_to(self.site).as_posix()
                for line, t in links:
                    self.link(f"site/{rel}:{line}", page.parent, t, True)
                    n += 1
        for page in [self.tree / m for m in MARKDOWN] + sorted((self.tree / "docs").rglob("*.md")):
            if not page.is_file():
                continue
            rel = page.relative_to(self.tree).as_posix()
            # the page's own anchors: a link "#x" on it
            for line, t in markdown_links(page.read_text(errors="replace")):
                if t.startswith("#"):
                    self._anchor(f"{rel}:{line}", t, page, t[1:])
                else:
                    self.link(f"{rel}:{line}", page.parent, t, False)
                n += 1
        return n

    def run_site_self_anchors(self):
        """A site page's links to its own anchors (#x)."""
        if not self.site:
            return
        for page in sorted(self.site.rglob("*.html")):
            links, ids = html_page(page.read_text(errors="replace"))
            rel = page.relative_to(self.site).as_posix()
            for line, t in links:
                if t.startswith("#") and len(t) > 1 and urllib.parse.unquote(t[1:]) not in ids:
                    self.fail(f"site/{rel}:{line}", t, "the page has no such id")


# --- fetching ---------------------------------------------------------------------------------------------------------


def _request(url, method, timeout, opener):
    headers = {"User-Agent": USER_AGENT, "Accept": "text/html,*/*;q=0.8"}
    req = urllib.request.Request(url, method=method, headers=headers)
    try:
        with opener(req, timeout=timeout) as r:
            if method == "GET":
                r.read(65536)
            return r.status, r.headers.get("Retry-After")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Retry-After") if e.headers else None


DOI = re.compile(r"^https?://(?:dx\.)?doi\.org/(10\.[^?#]+)$", re.I)


def fetch(url, timeout=20.0, retries=3, opener=urllib.request.urlopen, sleep=time.sleep):
    """(ok, what) for one address: HEAD, then GET when HEAD does not answer below 400; a timeout, a lost connection,
    429 and 5xx are tried again after 2, 4, 8 ... seconds (a Retry-After of up to 60 s wins). A DOI is asked of the
    DOI registry (doi.org/api/handles/), which answers 404 for one it does not hold: many publishers answer a script
    with 403 whatever the page, so the publisher's page says nothing about the DOI."""
    m = DOI.match(url)
    if m:
        url = "https://doi.org/api/handles/" + m.group(1)
    what = ""
    for attempt in range(retries + 1):
        wait = 2 ** (attempt + 1)
        try:
            try:
                status, after = _request(url, "HEAD", timeout, opener)
            except (urllib.error.URLError, OSError):
                status, after = 0, None  # some servers drop a HEAD request; GET decides
            if status == 0 or status >= 400:
                status, after = _request(url, "GET", timeout, opener)
            if status < 400:
                return True, f"HTTP {status}"
            what = f"HTTP {status}"
            if status != 429 and status < 500:
                return False, what
            if after and after.strip().isdigit():
                wait = min(int(after), 60)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            what = f"{type(e).__name__}: {getattr(e, 'reason', e)}"
        if attempt < retries:
            sleep(wait)
    return False, what


def fetch_all(urls, rate=1.0, timeout=20.0, retries=3, workers=8, fetcher=fetch):
    """{url: (ok, what)}: one host at a time per worker, `rate` seconds between its requests."""
    hosts = {}
    for u in sorted(urls):
        hosts.setdefault((urllib.parse.urlparse(u).hostname or "").lower(), []).append(u)
    out, lock = {}, threading.Lock()

    def one_host(us):
        for i, u in enumerate(us):
            if i:
                time.sleep(rate)
            r = fetcher(u, timeout=timeout, retries=retries)
            with lock:
                out[u] = r

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one_host, hosts.values()))
    return out


def allowed(url):
    return next((why for prefix, why in ALLOWED if url.startswith(prefix)), None)


# --- the command ------------------------------------------------------------------------------------------------------


def repository_of(tree):
    """The repository's address, from pipeline/dashboard.toml (as `synaptext site` reads it)."""
    p = Path(tree) / "pipeline" / "dashboard.toml"
    m = re.search(r'^repository\s*=\s*"([^"]+)"', p.read_text(), re.M) if p.is_file() else None
    return m.group(1) if m else ""


def commit_of(tree):
    head = Path(tree) / ".git" / "HEAD"
    if not head.is_file():
        return ""
    ref = head.read_text().strip()
    if ref.startswith("ref: "):
        p = Path(tree) / ".git" / ref[5:]
        if p.is_file():
            return p.read_text().strip()
        packed = Path(tree) / ".git" / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(" " + ref[5:]):
                    return line.split()[0]
        return ""
    return ref


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", required=True, help="the public snapshot's checkout")
    ap.add_argument("--site", help="the site built from it (default: no site pages)")
    ap.add_argument("--repository", help="the repository's address (default: pipeline/dashboard.toml's)")
    ap.add_argument("--offline", action="store_true", help="do not fetch external addresses")
    ap.add_argument("--rate", type=float, default=1.0, help="seconds between two requests to one host")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=20.0)
    a = ap.parse_args(argv)
    tree = Path(a.repo)
    if not tree.is_dir() or (a.site and not Path(a.site).is_dir()):
        print("links: --repo and --site must be directories", file=sys.stderr)
        return 2
    repository = a.repository or repository_of(tree)
    if not repository.startswith("https://github.com/"):
        print("links: no repository address (pipeline/dashboard.toml or --repository)", file=sys.stderr)
        return 2
    c = Checker(tree, a.site, repository, commit_of(tree))
    n = c.run_pages()
    c.run_site_self_anchors()
    dead, allowed_dead, stale = [], [], []
    if not a.offline:
        t0 = time.time()
        res = fetch_all(c.external, rate=a.rate, timeout=a.timeout, retries=a.retries)
        print(f"links: fetched {len(res)} external addresses in {time.time() - t0:.0f} s", flush=True)
        for u, (ok, what) in sorted(res.items()):
            why = allowed(u)
            if not ok and why:
                allowed_dead.append(f"{u}: {what} (allowed: {why})")
            elif not ok:
                dead.append(f"{u}: {what}, linked from {', '.join(sorted(set(c.external[u]))[:5])}")
            elif why:
                stale.append(f"{u}: answers {what}, so its ALLOWED entry may go")
        for prefix, _ in ALLOWED:
            if not any(u.startswith(prefix) for u in c.external):
                stale.append(f"{prefix}: no page links it, so its ALLOWED entry may go")
    for title, rows in [
        ("not checked", sorted({f"{why}: {t}" for why, t in c.listed})),
        ("allowed to fail", allowed_dead),
        ("stale ALLOWED entries", stale),
        ("broken links", sorted(c.failures)),
        ("dead external addresses", dead),
    ]:
        if rows:
            print(f"\n{title} ({len(rows)}):")
            for r in rows:
                print(f"  {r}")
    bad = len(c.failures) + len(dead)
    print(f"\nlinks: {n} links on the pages, {len(c.external)} external addresses"
          f"{' (not fetched: --offline)' if a.offline else ''}; {len(c.failures)} broken, {len(dead)} dead, "
          f"{len(allowed_dead)} allowed to fail")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
