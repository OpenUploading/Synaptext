"""Label hashes and leak keys of the item index. Stdlib only."""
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


def text_key_name(task):
    return "loose@1" if task in TEXT_TASKS else "label@1"


def text_key(label, task):
    """sha256 of the item's leak key: loose@1 of the text for text tasks, the class as written otherwise."""
    return sha256_text(loose(label) if task in TEXT_TASKS else label)


_PLAIN = re.compile(r"^[A-Za-z0-9._:+-]{1,64}$")


def group_value(v):
    """A grouping value as the index keeps it: as given when it is a short code, else `h:` and 16 hex digits of its
    sha256, so that no text (a sentence in a `sentence` column) reaches the index."""
    v = str(v)
    return v if _PLAIN.match(v) else "h:" + sha256_text(v)[:16]
