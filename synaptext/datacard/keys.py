"""Label hashes and leak keys of the item index. Stdlib only.

A dataset card names the key its index was made with (`text_key`), and a local split manifest the key of its units. What
a name computes never changes: a different key is a new version, and the older ones stay for the files that name them.
"""
import hashlib
import re
import unicodedata

from . import TEXT_TASKS


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def loose(s):
    """loose@1: NFKD with accents dropped, case folded, only letters a-z and digits kept. The same function as
    families/reading_eeg/split_audit.loose, which keys the bench's own text-disjoint protocol (tests/test_datacard.py
    holds the two equal)."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s.casefold())


# The letters and marks Unicode says to ignore: the grapheme joiner, Hangul fillers, Khmer inherent vowels, and the
# Mongolian and general variation selectors.
_IGNORED = re.compile("[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180d\u180f\ufe00-\ufe0f\U000e0100-\U000e01ef]")


def loose2(s):
    """loose@2: NFKC, case folded, only letters, marks and digits kept, of every script. A mark counts only on a
    letter or digit, so an acute accent typed as an apostrophe is dropped. A text in ASCII, with or without
    typographic quotes and dashes, has its loose@1 key; one with accents does not (`café`; loose@1 has `cafe`)."""
    out, on = [], False
    for c in _IGNORED.sub("", unicodedata.normalize("NFKC", s).casefold()):
        kind = unicodedata.category(c)
        if kind == "Cf":  # joiners, soft hyphens, direction marks
            continue
        on = kind[0] in "LN" or (kind[0] == "M" and on)
        if on:
            out.append(c)
    return unicodedata.normalize("NFKC", "".join(out))


KEYS = {"loose@1": loose, "loose@2": loose2, "label@1": str}
EMPTY = sha256_text("")  # the key of a text without a letter or digit


def text_key_name(task):
    """The key of a new index or manifest: loose@2 of the text for text tasks, the class as written otherwise."""
    return "loose@2" if task in TEXT_TASKS else "label@1"


def text_key(label, name):
    """sha256 of the item's leak key `name`."""
    return sha256_text(KEYS[name](label))


_PLAIN = re.compile(r"^[A-Za-z0-9._:+-]{1,64}$")


def group_value(v):
    """A grouping value as the index keeps it: as given when it is a short code, else `h:` and 16 hex digits of its
    sha256, so that no text (a sentence in a `sentence` column) reaches the index."""
    v = str(v)
    return v if _PLAIN.match(v) else "h:" + sha256_text(v)[:16]
