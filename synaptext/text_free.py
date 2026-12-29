"""Whether an audit record or its export holds item text: the check a record from restricted data passes
before it leaves the machine, and before it is committed.

A metrics-only record (`synaptext audit --no-text`) holds metrics, counts, ids, hashes, paths and the bench's own
sentences (check reasons, descriptions). Anything else is reported, in a value or a key:
  * an `examples` key (the group values or target texts a check found shared between train and test);
  * a string of more than MAX_FREE_WORDS words, or of more than MAX_UNSPACED characters of a script written without
    spaces (Chinese, Japanese, Thai, ...), with a word that is not in the vocabulary: the words of the files that
    write records and exports (VOCAB_SOURCES), of the citation an export carries (CITATION.cff, else README.md's
    "Citing" section, as `synaptext audit --export` picks it), plus the caller's extra files (the script that wrote the spec).
An installed wheel has the Rust files and the citation as one file, VOCAB_BUILT, which scripts/wheel/build.sh writes.
A word is a whitespace-separated token, stripped of punctuation, made of letters and their marks only; a token with a
digit, a slash, a dash or an underscore is an id, a path or a number. Messages give paths and counts, never the words
they found: a key that is reported stands in the paths as `<key N>`, its position in its object.

Stdlib only:
  python -m synaptext.text_free FILE... [--extra FILE]...   exit 1 when any file has a problem
"""
import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path

from .datacard.rules import _UNSPACED

REPO = Path(__file__).resolve().parents[1]
VOCAB_SOURCES = ("synaptext/audit.py", "synaptext/audit_models.py", "synaptext/records.py", "synaptext/unit_stats.py",
                 "synaptext/text_free.py", "crates/bench-cli/src/audit/mod.rs", "crates/bench-cli/src/audit/spec.rs",
                 "crates/bench-cli/src/audit/export.rs")
VOCAB_BUILT = "synaptext/_vocabulary.txt"  # in a wheel only: the sources outside synaptext/, and CITATION.cff
MAX_FREE_WORDS = 3
MAX_UNSPACED = 4  # few words are longer (datacard/rules.py, _is_phrase)
_PUNCT = ".,;:!?()[]{}\"'`*<>=|#$%&~^"
_LETTERS = re.compile(r"[^\W\d_]+")


def words(s):
    """The words of a string, lower case (see the module docstring)."""
    out = []
    for tok in s.split():
        t = tok.strip(_PUNCT)
        if t[:1].isalpha() and all(c.isalpha() or unicodedata.category(c)[0] == "M" for c in t):
            out.append(t.lower())
    return out


def citation_text(repo=REPO):
    """The citation an export carries: CITATION.cff, else README.md's "Citing" section; empty when neither is there."""
    cff = Path(repo) / "CITATION.cff"
    if cff.is_file():
        return cff.read_text(encoding="utf-8", errors="replace")
    readme = Path(repo) / "README.md"
    text = readme.read_text(encoding="utf-8", errors="replace") if readme.is_file() else ""
    start = text.find("\n## Citing")
    if start < 0:
        return ""
    end = text.find("\n## ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def vocabulary(extra_files=(), repo=REPO):
    """Every run of letters (any script) in the files that write records and exports, the citation, and `extra_files`, lower case."""
    texts = [citation_text(repo)]
    sources = [f for f in VOCAB_SOURCES if (Path(repo) / f).is_file()]
    if len(sources) < len(VOCAB_SOURCES):
        sources.append(VOCAB_BUILT)
    for f in sources + [str(x) for x in extra_files]:
        p = Path(f) if Path(f).is_absolute() else Path(repo) / f
        texts.append(p.read_text(encoding="utf-8", errors="replace"))
    return {w.lower() for t in texts for w in _LETTERS.findall(t)} | {w for t in texts for w in words(t)}


def _string_problem(where, s, vocab):
    ws = words(s)
    unknown = {w for w in ws if w not in vocab}
    if unknown and len(ws) > MAX_FREE_WORDS:
        return f"{where}: a string of {len(ws)} words, {len(unknown)} of them not in the bench's own text"
    # an absolute path may have folders named in any script
    text = "" if s.startswith("/") else " ".join(t for t in s.split() if not t.strip(_PUNCT).startswith("/"))
    n = len(_UNSPACED.findall(text))
    if n > MAX_UNSPACED and any(_UNSPACED.search(w) and w.lower() not in vocab for w in _LETTERS.findall(text)):
        return f"{where}: a string with {n} characters of a script without spaces, not all in the bench's own text"
    return None


def problems(obj, vocab, where="$"):
    """What in a parsed record is not metrics, counts, ids or the bench's own text."""
    out = []
    if isinstance(obj, dict):
        for i, (k, v) in enumerate(obj.items()):
            if k == "examples":
                out.append(f"{where}.examples: example values are kept (write the record with --no-text)")
                continue
            p = _string_problem(f"{where}, key {i}", str(k), vocab)
            if p:
                out.append(p)
            out += problems(v, vocab, f"{where}.<key {i}>" if p else f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out += problems(v, vocab, f"{where}[{i}]")
    elif isinstance(obj, str):
        p = _string_problem(where, obj, vocab)
        if p:
            out.append(p)
    return out


def text_problems(text, vocab, name="text"):
    """The same check on a text export (Markdown, LaTeX), line by line."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        p = _string_problem(f"{name}:{i}", line, vocab)
        if p:
            out.append(p)
    return out


def file_problems(path, vocab):
    """A .json file is a record: it must also say text_free. Any other file is checked as text."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        rec = json.loads(text)
        out = [] if rec.get("text_free") is True else [f"{path.name}: the record does not say text_free"]
        return out + problems(rec, vocab, path.name)
    return text_problems(text, vocab, path.name)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m synaptext.text_free", description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--extra", action="append", default=[], help="another file whose words are the bench's own")
    a = ap.parse_args(argv)
    # a relative --extra is a file here, else one of the checkout
    vocab = vocabulary([Path(x).resolve() if Path(x).is_file() else x for x in a.extra])
    bad = 0
    for f in a.files:
        found = file_problems(f, vocab)
        bad += bool(found)
        print(f"[text-free] {Path(f).name}: {'ok' if not found else f'{len(found)} problems'}")
        for p in found[:20]:
            print(f"[text-free]   {p}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
