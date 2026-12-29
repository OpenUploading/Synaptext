"""synaptext.text_free, and every audit record committed under docs/audits/.

The committed records come from restricted data (ZuCo): they must hold metrics, counts, ids and the bench's own text
only. This test holds them, and their exports, to that.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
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


def test_a_key_that_is_a_sentence_is_reported_without_quoting_it():
    """`per_group` is keyed by the group's value. Keys were not checked, and stood in the path of any problem below."""
    vocab = T.vocabulary()
    sentence = "quietly marmalade wanders beyond orchards"
    rec = {"per_group": {"p1": {"n": 1}, sentence: {"n": 2, "note": sentence, "examples": []}}}
    found = T.problems(rec, vocab)
    assert [p.partition(":")[0] for p in found] == ["$.per_group, key 1", "$.per_group.<key 1>.note",
                                                    "$.per_group.<key 1>.examples"]
    assert not any(w in " ".join(found) for w in sentence.split())
    assert T.problems({"per_group": {"p1": 1, "marmalade orchards": 2, "zuco1 task1 SR 12 ZAB": 3}}, vocab) == []


@pytest.mark.parametrize("sentence", [
    "今天天气很好，我们去公园。",  # Chinese
    "これは新しい文章です",  # Japanese
    "ฉันไปโรงเรียนทุกวัน",  # Thai
    # Hindi has spaces, and vowel signs that str.isalpha does not take for letters
    "मैं आज सुबह बाजार गया था",
])
def test_a_sentence_in_any_script_is_reported(sentence, tmp_path):
    vocab = T.vocabulary()
    for rec in ({"note": sentence}, {"per_group": {sentence: 1}}):
        found = T.problems(rec, vocab)
        assert len(found) == 1 and not any(c in found[0] for c in sentence.replace(" ", "")), found
    assert len(T.text_problems(f"| participant |\n| {sentence} |", vocab)) == 1
    # a short value, a file's path, and the text of an --extra file are no item text
    assert T.problems({"id": sentence[:4], "path": f"/data/{sentence.replace(' ', '-')}/predictions.csv"}, vocab) == []
    (tmp_path / "spec.toml").write_text(f'dataset = "{sentence}"\n', encoding="utf-8")
    assert T.problems({"dataset": sentence}, T.vocabulary([tmp_path / "spec.toml"])) == []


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


def test_a_no_text_record_from_model_mode_passes(tmp_path):
    """Its `model.folds` is in the words of audit_models.py, which were not in the vocabulary."""
    y, trial = np.repeat(np.arange(20) % 2, 3), np.array([f"t{t}" for t in np.repeat(np.arange(20), 3)])
    np.savez(tmp_path / "d.npz", X=np.random.default_rng(0).standard_normal((60, 4, 8)), y=y, trial=trial)
    spec = {"label": "t", "task": "classification", "metric": "accuracy", "held_out_unit": "trial", "n_perm": 50,
            "seed": 0, "no_text": True, "groups": {"trial": "trial"},
            "model": {"entry": "synaptext.audit_models:logreg", "data": str(tmp_path / "d.npz"), "n_refit": 20}}
    path, rec = A.run_spec(spec, tmp_path / "out")
    assert rec["model"]["folds"] == "StratifiedGroupKFold, 5 folds (corrected shuffle)"
    vocab = T.vocabulary()
    assert T.file_problems(path, vocab) == []
    assert T.problems(["groups dealt at random into 5 folds", "fit_predict raised on this control: ValueError"], vocab) == []


def test_the_check_runs_from_an_installed_wheel(tmp_path):
    """site-packages has the package alone: neither the Rust files nor CITATION.cff, which the check reads."""
    site, work = tmp_path / "site-packages", tmp_path / "work"
    shutil.copytree(REPO / "synaptext", site / "synaptext", ignore=shutil.ignore_patterns("__pycache__"))
    (site / "synaptext" / "_version.py").write_text('__version__ = "0.0.0"\n')
    build = (REPO / "scripts" / "wheel" / "build.sh").read_text(encoding="utf-8")
    step = next(s for s in build.splitlines() if s.endswith('>"$snap/synaptext/_vocabulary.txt"'))
    subprocess.run(["bash", "-euc", step], env={**os.environ, "root": str(REPO), "snap": str(site)}, check=True)
    assert T.vocabulary(repo=site) == T.vocabulary()
    work.mkdir()
    dataset = "quietly marmalade wanders beyond orchards"
    (work / "r.json").write_text(json.dumps({"text_free": True, "dataset": dataset}))
    (work / "spec.toml").write_text(f'dataset = "{dataset}"\n')

    def check(*args):
        return subprocess.run([sys.executable, "-m", "synaptext.text_free", "r.json", *args], cwd=work,
                              env={**os.environ, "PYTHONPATH": str(site)}, capture_output=True, text=True)
    p = check()
    assert p.returncode == 1 and "r.json: 1 problems" in p.stdout and "marmalade" not in p.stdout, p.stderr
    p = check("--extra", "spec.toml")  # a file of the current directory
    assert p.returncode == 0 and "r.json: ok" in p.stdout, p.stdout + p.stderr


def test_the_wheel_carries_the_citation():
    """`synaptext audit --export` makes its BibTeX entry from the home's CITATION.cff, and left it out without one."""
    build = (REPO / "scripts" / "wheel" / "build.sh").read_text(encoding="utf-8")
    assert "CITATION.cff" in build.partition("\npaths=(")[2].partition(")")[0].split()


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
