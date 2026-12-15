"""Ids written before the Synaptext rename, for files written before the rename.

Historical records, locked split manifests (whose sha256 a protocol pins) and audit records carry the ids the toolkit
had before it was called Synaptext. They are never rewritten, so a reader maps each older id to the current one with
`current()`; every writer writes the current id only. This table is the Python copy of crates/bench-cli/src/legacy.rs,
and the two are the only place the older ids appear in code. A test of the development repository, which the public
release does not hold, keeps the two equal.
"""

# (older id, current id): schema ids, a record field and the git tags of a dev fork.
IDS = (
    ("n2t.split_manifest/1", "synaptext.split_manifest/1"),
    ("n2t.split_manifest/2", "synaptext.split_manifest/2"),
    ("n2t.submission/1", "synaptext.submission/1"),
    ("n2t.prereg/1", "synaptext.prereg/1"),
    ("n2t.dev_resolved/1", "synaptext.dev_resolved/1"),
    ("n2t.dev_spec/1", "synaptext.dev_spec/1"),
    ("n2t.dev_attest/1", "synaptext.dev_attest/1"),
    ("n2t.labels/1", "synaptext.labels/1"),
    ("n2t.label_store/1", "synaptext.label_store/1"),
    ("n2t.dataset/1", "synaptext.dataset/1"),
    ("n2t.e25_rescore/1", "synaptext.e25_rescore/1"),
    ("n2t_version", "synaptext_version"),
    ("n2t/upstream", "synaptext/upstream"),
    ("n2t/pristine", "synaptext/pristine"),
)

_CURRENT = dict(IDS)
_OLDER = {new: old for old, new in IDS}


def current(id_):
    """The current id of `id_`: itself, unless it is an older id."""
    return _CURRENT.get(id_, id_)


def older(id_):
    """The older id of a current one, or None."""
    return _OLDER.get(id_)


def field(doc, key, default=None):
    """doc[key], else doc[<key's older id>] (a record written before the rename), else default."""
    if key in doc:
        return doc[key]
    old = older(key)
    return doc.get(old, default) if old else default
