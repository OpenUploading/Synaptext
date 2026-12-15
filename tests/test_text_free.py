"""synaptext.text_free, and every audit record committed under docs/audits/.

The committed records come from restricted data (ZuCo): they must hold metrics, counts, ids and the bench's own text
only. This test holds them, and their exports, to that.
"""
import json
from pathlib import Path

import pytest

from synaptext import audit as A
from synaptext import text_free as T
from synaptext.legacy import current as current_id

REPO = Path(__file__).resolve().parents[1]
AUDITS = REPO / "docs" / "audits"
# The scripts that wrote the committed specs: their words (the dataset description) are the bench's own.
SPEC_WRITERS = [REPO / "families" / "reading_eeg" / "audit_e25.py"]


def committed():
    return sorted(p for p in AUDITS.rglob("*") if p.is_file() and p.suffix in (".json", ".md", ".tex"))


def test_words_skip_ids_paths_and_numbers():
    assert T.words("zuco1/task1-SR/12/ZAB 0.25 e25-wang the (Cat), sat") == ["the", "cat", "sat"]


def test_a_record_with_examples_or_free_text_is_reported_without_quoting_it():
    vocab = T.vocabulary()
    sentence = "quietly marmalade wanders beyond orchards"
    rec = {"text_free": True, "checks": [{"id": "sentence_overlap", "examples": ["a b"]}], "note": sentence}
    found = T.problems(rec, vocab)
    assert any(".examples" in p for p in found) and any("$.note" in p for p in found)
    assert not any(w in " ".join(found) for w in sentence.split())
    assert T.problems({"reason": "scored with teacher forcing; the reference text is an input"}, vocab) == []
    assert T.problems({"x": "marmalade orchards"}, vocab) == []  # short: a value, not a sentence


def test_a_no_text_record_from_a_generation_audit_passes(tmp_path):
    rows = [{"id": i, "y_true": s, "y_pred": s, "fold": f, "trial": f"t{i}", "participant": "p"}
            for i, (s, f) in enumerate([("quietly marmalade wanders beyond orchards", 0), ("c d", 1),
                                        ("quietly marmalade wanders beyond orchards", 1), ("e f", 0)])]
    import csv
    with open(tmp_path / "p.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    s = A.with_defaults({"label": "t", "task": "generation", "metric": "wer", "held_out_unit": "trial", "n_perm": 50,
                         "seed": 0, "decoding": "autoregressive", "groups": {"trial": "trial", "participant": "participant"},
                         "files": {"predictions": str(tmp_path / "p.csv"), "split_from_folds": True}})
    full_path, _ = A.run_spec(dict(s), tmp_path / "full")
    bare_path, _ = A.run_spec(dict(s, no_text=True), tmp_path / "bare")
    vocab = T.vocabulary()
    assert T.file_problems(full_path, vocab)  # examples kept, no text_free
    assert T.file_problems(bare_path, vocab) == []
    assert T.main([str(bare_path)]) == 0 and T.main([str(full_path)]) == 1


def test_the_committed_audits_exist():
    names = {p.name for p in committed()}
    assert any(n.endswith(".json") for n in names) and any(n.endswith(".md") for n in names), names


@pytest.mark.parametrize("path", committed(), ids=lambda p: str(p.relative_to(AUDITS)))
def test_every_committed_audit_is_text_free(path):
    vocab = T.vocabulary(SPEC_WRITERS)
    assert T.file_problems(path, vocab) == []
    if path.suffix == ".json":
        rec = json.loads(path.read_text())
        assert rec["text_free"] is True and "examples" not in json.dumps(rec)
        # an audit record, or the re-score of E2.5's outputs (families/reading_eeg/audit_e25.py rescore)
        assert rec.get("family") == "audit" or current_id(rec.get("schema")) == "synaptext.e25_rescore/1", path.name
