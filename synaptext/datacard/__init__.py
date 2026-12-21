"""The data contract (docs/data.md; design: docs/design/extensibility.md): any recordings, BIDS or the minimal layout,
described by one dataset card, a files manifest, a recordings table, an item index and a local label store.

`synaptext data add|check|list|show` runs `python -m synaptext.datacard`. The recordings stay where they are: the toolkit
reads them and writes only under <workspace>/datasets/local/<name>/. The label store is the only file that holds
label text; the card, the tables and every message hold codes, ids, hashes and counts.
"""

SCHEMA = "synaptext.dataset/1"
MODALITIES = ("eeg", "meg", "ieeg", "ecog", "fmri", "emg")
TASKS = ("words", "sentences", "phonemes", "speech", "classes", "stories")
ACCESS = ("public", "on-request", "private")
# Tasks whose labels are text, so the leak key ignores case, punctuation and spacing (loose@2, keys.py); for the
# others the label is a class and the key is the label as written (label@1).
TEXT_TASKS = ("words", "sentences", "stories")

CARD = "dataset.toml"
FILES = "files.tsv"
RECORDINGS = "recordings.tsv"
ITEMS = "items.tsv"
LABELS = "labels.jsonl.gz"
