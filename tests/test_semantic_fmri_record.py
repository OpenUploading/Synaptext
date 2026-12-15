"""record_tang2023.py (semantic_fmri E5.2/E5.3 run records): the patch list, the score summary on a synthetic score
file with known answers, and the record written end to end (notes, record_commit, scores_sha256)."""
import hashlib
import json
import sys

import numpy as np
import pytest

from synaptext.paths import REPO
from families.semantic_fmri import record_tang2023 as rec

TASK = "wheretheressmoke"
SERIES = REPO / "families" / "semantic_fmri" / "patches" / "series"


def test_patch_series_skips_comments_and_blank_lines(tmp_path):
    f = tmp_path / "series"
    f.write_text("# header comment with words like 0001-fake.patch\n"
                 "#   indented comment\n"
                 "\n"
                 "0001-a.patch\n"
                 "   \n"
                 "0002-b.patch -p1\n"
                 "0003-c.patch  # trailing comment\n")
    assert rec.patch_series(f) == ["0001-a.patch", "0002-b.patch", "0003-c.patch"]


# The development repository is the tree that holds the export's list (the export leaves the list out).
DEVELOPMENT = (REPO / "scripts" / "release" / "public_snapshot.list").is_file()


def test_patch_series_of_the_family_lists_six_patches_held_all_or_none():
    """The series names six patches, and this repository holds all of them; the public release holds neither the
    patches nor their series (docs/third-party.md), and never some."""
    if not DEVELOPMENT:
        assert not SERIES.parent.exists(), "the public release holds no patches/ for HuthLab/semantic-decoding"
        return
    names = rec.patch_series(SERIES)
    assert names == sorted(names) and len(names) == 6 and all(n.endswith(".patch") for n in names)
    held = [n for n in names if (SERIES.parent / n).is_file()]
    assert held == names, f"patches/ holds {held} of the series"
    on_disk = sorted(p.name for p in SERIES.parent.glob("*.patch"))
    assert on_disk == held, "every patch file in patches/ is in the series"



def test_the_edit_series_stands_for_the_patch_series_and_every_tree_holds_it():
    """edits/series names one edit file per patch, in the same order and with the same stem, and every tree holds all
    of them: they are what setup.sh applies, and what the records' patch names stand for. The records name the same
    six changes in either tree."""
    edits = rec.patch_series(SERIES.parent.parent / "edits" / "series")
    assert len(edits) == 6 and all((SERIES.parent.parent / "edits" / e).is_file() for e in edits)
    as_patches = [e.removesuffix(".toml") + ".patch" for e in edits]
    if DEVELOPMENT:
        assert as_patches == rec.patch_series(SERIES)
    assert rec.change_names() == as_patches


def _score_file(path, n_null=40, seed=0):
    """Score file shaped like patched evaluate_predictions.py output: dicts keyed (task, repo metric name)."""
    rng = np.random.default_rng(seed)
    ws, ss, wn, sn = {}, {}, {}, {}
    for m in rec.METRICS:
        k = (TASK, m)
        wn[k] = rng.uniform(0, 1, (n_null, 4))
        ws[k] = np.array([2.0, 2.0, -1.0, 0.5])  # two windows above every null, one below, one in the middle
        sn[k] = rng.uniform(0, 1, n_null)
        ss[k] = 0.2 if m == "WER" else 5.0  # WER: inside the null; the rest above every null
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, window_scores=np.array(ws, dtype=object), story_scores=np.array(ss, dtype=object),
             window_null_scores=np.array(wn, dtype=object), story_null_scores=np.array(sn, dtype=object),
             n_null=n_null)
    return ws, ss, wn, sn


def test_summarise_known_answers(tmp_path):
    f = tmp_path / "s.npz"
    ws, ss, wn, sn = _score_file(f)
    out, n_null = rec.summarise(f, TASK)
    assert n_null == 40
    k = (TASK, "WER")
    p_wer = (1 + np.sum(sn[k] >= 0.2)) / 41
    w = out["wer"]
    assert w["story"] == pytest.approx(0.8) and w["story_repo_scale"] == pytest.approx(0.2)  # Table 1 error rate
    assert w["null_mean"] == pytest.approx(1 - sn[k].mean(), abs=1e-6)
    assert w["null_sd"] == pytest.approx(sn[k].std(), abs=1e-6)
    assert w["p_one_sided"] == pytest.approx(p_wer, abs=1e-6)
    for key in ("bleu1", "meteor", "bertscore"):
        assert out[key]["p_one_sided"] == pytest.approx(1 / 41, abs=1e-6)  # the floor with 40 nulls
        # BH over 4 story p values: three at 1/41 below p_wer -> q = (1/41) * 4 / 3
        assert out[key]["q_fdr"] == pytest.approx(min(4 / 3 / 41, p_wer), abs=1e-6)
    assert w["q_fdr"] == pytest.approx(p_wer, abs=1e-6)
    for m in out.values():
        # windows: p = 1/41, 1/41, 1, ~0.5; BH over 4 gives q = 2/41 < 0.05 for the first two only
        assert m["n_windows"] == 4 and m["frac_windows_p05"] == 0.5 and m["frac_windows_q05"] == 0.5


def test_record_end_to_end_keeps_notes_patches_and_score_hash(tmp_path, monkeypatch):
    npz = tmp_path / "scores" / "S1" / "perceived_speech" / f"{TASK}.npz"
    _score_file(npz)
    d, e = tmp_path / "decode", tmp_path / "evaluate"
    d.mkdir()
    e.mkdir()
    (d / "run_info").write_text("start     x\nbench     a90b07b\n")
    monkeypatch.setattr(sys, "argv", [
        "record_tang2023.py", "--subject", "S1", "--run-id", "t1", "--score-dir", str(tmp_path / "scores"),
        "--decode-run-dir", str(d), "--evaluate-run-dir", str(e), "--results-root", str(tmp_path / "res"),
        "--note", "first note", "--note", "second note"])
    rec.main()
    r = json.loads((tmp_path / "res" / "semantic_fmri" / "tang2023_decoder_s1" / "t1.json").read_text())
    assert r["notes"] == ["first note", "second note"]
    assert r["patches"] == rec.change_names() and len(r["patches"]) == 6
    assert r["scores_sha256"] == hashlib.sha256(npz.read_bytes()).hexdigest()
    assert r["record_commit"] and r["record_commit"] == r["bench_commit"]
    assert r["decode_run"]["run_info"][1].split() == ["bench", "a90b07b"] and r["evaluate_run"]["run_info"] is None
    assert len(r["comparison"]) == 8 and r["meets_criterion"] is False  # synthetic numbers are nowhere near Table 1
    assert rec.OLD_KEY not in r and rec.meets_criterion(r) is False
    # tolerances come from the registry: E5.2's 2 points, and 1 point on the BERTScore rows (targets.csv)
    tol = {c["target_id"]: c["tolerance_points"] for c in r["comparison"]}
    assert tol == {f"tang-s1-{k}": (1.0 if k.endswith("bertscore") else 2.0) for k in
                   ("wer", "bleu1", "meteor", "bertscore", "null-wer", "null-bleu1", "null-meteor", "null-bertscore")}
    assert all(c["meets_criterion"] == (abs(c["gap_points"]) <= c["tolerance_points"] + 1e-9) for c in r["comparison"])


def test_meets_criterion_reads_the_new_key_and_the_one_committed_records_keep():
    """New records say "meets_criterion"; the committed decoder records, written before the rename, hold OLD_KEY and
    stay as they are. The reader takes either, and the new key wins when both are present."""
    old = sorted((REPO / "results" / "semantic_fmri").glob("tang2023_decoder_s*/*.json"))
    assert old, "the committed Tang decoder records"
    for f in old:
        r = json.loads(f.read_text())
        assert "meets_criterion" not in r and rec.meets_criterion(r) is r[rec.OLD_KEY], f
    assert rec.meets_criterion({"meets_criterion": True}) is True
    assert rec.meets_criterion({"meets_criterion": False, rec.OLD_KEY: True}) is False
