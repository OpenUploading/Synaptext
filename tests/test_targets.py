import csv
import subprocess
import sys

import pytest

from synaptext import targets as T
from synaptext.targets import compare

FIELDS = ["target_id", "family", "method", "dataset", "condition", "metric_key", "split_unit", "n", "value",
          "tolerance_points", "kind", "source", "notes"]


def _experiments(tmp_path, monkeypatch, body):
    """A synthetic pipeline/experiments.toml for compare() (synaptext.targets.EXPERIMENTS)."""
    p = tmp_path / "experiments.toml"
    p.write_text(body)
    monkeypatch.setattr(T, "EXPERIMENTS", p, raising=False)  # raising=False: the red-first run imports the old module
    return p


@pytest.fixture(autouse=True)
def _fam_m_at_half_a_point(tmp_path, monkeypatch):
    """Method m of family fam belongs to an experiment with tolerance_points 0.5 unless a test says otherwise."""
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\ntolerance_points = 0.5\n')


def _targets(tmp_path, rows):
    p = tmp_path / "targets.csv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: "" for k in FIELDS} | r)
    return p


def test_compare_nested_keys_points_and_counts(tmp_path):
    p = _targets(tmp_path, [
        {"target_id": "a", "family": "fam", "method": "m", "condition": "inner", "metric_key": "trial_cv_C1.null_mean", "value": "0.2252"},
        {"target_id": "b", "family": "fam", "method": "m", "condition": "inner", "metric_key": "trial_cv_C1.n_sig", "value": "0"},
        {"target_id": "c", "family": "fam", "method": "m", "condition": "pronounced", "metric_key": "1-12.rim32", "value": "0.3413"},
        {"target_id": "d", "family": "fam", "method": "other", "condition": "inner", "metric_key": "x", "value": "1"},
        {"target_id": "e", "family": "fam", "method": "m", "condition": "visualized", "metric_key": "x", "value": "1"},
    ])
    summary = {"inner": {"trial_cv_C1": {"null_mean": 0.2302, "n_sig": 1}},
               "pronounced": {"1-12": {"rim32": 0.34131}}}
    rows = {r["target_id"]: r for r in compare("fam", "m", summary, path=p)}
    assert set(rows) == {"a", "b", "c"}  # other method and absent condition skipped
    assert rows["a"]["gap_points"] == 0.5 and rows["a"]["meets_criterion"]
    assert rows["b"]["gap"] == 1 and not rows["b"]["meets_criterion"] and "gap_points" not in rows["b"]
    assert rows["c"]["measured"] == 0.3413 and rows["c"]["meets_criterion"]


def test_compare_flat_key_with_dots(tmp_path):
    p = _targets(tmp_path, [
        {"target_id": "a", "family": "fam", "method": "m", "condition": "inner", "metric_key": "leaky_step0.5", "value": "0.8432"},
    ])
    rows = compare("fam", "m", {"inner": {"leaky_step0.5": 0.84315252}}, path=p)
    assert rows[0]["measured"] == 0.8432 and abs(rows[0]["gap_points"]) <= 0.01 and rows[0]["meets_criterion"]


def test_compare_missing_metric_is_an_error(tmp_path):
    p = _targets(tmp_path, [
        {"target_id": "a", "family": "fam", "method": "m", "condition": "inner", "metric_key": "leaky_step0.5", "value": "0.8432"},
    ])
    with pytest.raises(KeyError):
        compare("fam", "m", {"inner": {"leaky_step0.25": 0.9}}, path=p)


def _gap_rows(tmp_path, cells):
    """One points target per (target_id, tolerance_points cell), each measured 0.8 points above its value."""
    p = _targets(tmp_path, [{"target_id": tid, "family": "fam", "method": "m", "condition": "c", "metric_key": tid,
                             "value": "0.300", "tolerance_points": cell} for tid, cell in cells])
    summary = {"c": {tid: 0.308 for tid, _ in cells}}
    return {r["target_id"]: r for r in compare("fam", "m", summary, path=p)}


def test_meets_criterion_uses_the_row_tolerance_else_the_experiments(tmp_path, monkeypatch):
    # A gap of 0.8 points is within a row tolerance of 1.0 and outside the experiment's 0.5.
    rows = _gap_rows(tmp_path, [("wide", "1.0"), ("plain", "")])
    assert rows["wide"]["gap_points"] == rows["plain"]["gap_points"] == 0.8
    assert (rows["wide"]["tolerance_points"], rows["wide"]["meets_criterion"]) == (1.0, True)
    assert (rows["plain"]["tolerance_points"], rows["plain"]["meets_criterion"]) == (0.5, False)

    # The experiment's own tolerance applies to rows without one, not a fixed 0.5; a row can also be stricter.
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\ntolerance_points = 1.0\n')
    rows = _gap_rows(tmp_path, [("plain", ""), ("strict", "0.5")])
    assert (rows["plain"]["tolerance_points"], rows["plain"]["meets_criterion"]) == (1.0, True)
    assert (rows["strict"]["tolerance_points"], rows["strict"]["meets_criterion"]) == (0.5, False)


def test_no_experiment_tolerance_means_no_verdict(tmp_path, monkeypatch):
    # As `synaptext report`: a row's tolerance only replaces the experiment's, so without one there is no within or outside state.
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\nstatus = "planned"\n')
    rows = _gap_rows(tmp_path, [("cell", "1.0"), ("plain", "")])
    assert all(r["tolerance_points"] is None and r["meets_criterion"] is None for r in rows.values()), rows
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["other"]\ntolerance_points = 0.5\n')
    rows = _gap_rows(tmp_path, [("plain", "")])
    assert rows["plain"]["meets_criterion"] is None, "no experiment lists the method"


def test_counts_use_the_experiments_tolerance_count(tmp_path, monkeypatch):
    assert T.is_count("session_C1.n_sig") and T.is_count("n_windows") and not T.is_count("trial_cv_C1.null_mean")
    p = _targets(tmp_path, [{"target_id": "k", "family": "fam", "method": "m", "condition": "c",
                             "metric_key": "session_C1.n_sig", "value": "1"}])
    summary = {"c": {"session_C1": {"n_sig": 2}}}
    r = compare("fam", "m", summary, path=p)[0]
    assert (r["gap"], r["tolerance_count"], r["meets_criterion"]) == (1, 0, False), "exact by default"
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'tolerance_points = 0.5\ntolerance_count = 1\n')
    r = compare("fam", "m", summary, path=p)[0]
    assert (r["tolerance_count"], r["meets_criterion"]) == (1, True)


def test_real_registry_matches_bench_report_tolerances():
    # E5.2 (tolerance_points 2.0) with targets.csv's 1.0 on the BERTScore rows; E1.2 (0.5) has no row cells.
    real = T.REPO / "pipeline" / "experiments.toml"  # not the autouse fixture's synthetic file
    keys = {"wer": 0.9, "bleu1": 0.2, "meteor": 0.2, "bertscore": 0.8}
    rows = compare("semantic_fmri", "tang2023_decoder_s1", {"S1": {**keys, "null_mean": dict(keys)}}, experiments=real)
    tol = {r["target_id"]: r["tolerance_points"] for r in rows}
    assert tol == {"tang-s1-wer": 2.0, "tang-s1-bleu1": 2.0, "tang-s1-meteor": 2.0, "tang-s1-bertscore": 1.0,
                   "tang-s1-null-wer": 2.0, "tang-s1-null-bleu1": 2.0, "tang-s1-null-meteor": 2.0,
                   "tang-s1-null-bertscore": 1.0}
    assert T.experiment_tolerance("inner_speech_eeg", "riemann_lr_h11", real) == (0.5, 0)


def _one(tmp_path, value, measured, target_id="t"):
    p = _targets(tmp_path, [{"target_id": target_id, "family": "fam", "method": "m", "condition": "c",
                             "metric_key": "x", "value": value}])
    return compare("fam", "m", {"c": {"x": measured}}, path=p)[0]


def test_relative_needs_the_same_sign_and_a_gap_within_the_fraction(tmp_path, monkeypatch):
    # As `verdict.rs` `Criterion::Relative`: same sign as the published value, |gap| <= fraction x |published| in points.
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'criterion = "relative"\nrelative_fraction = 0.5\n')
    r = _one(tmp_path, "0.3381", 0.20)  # gap -13.81 points, bound 16.905
    assert r["criterion"] == "relative" and r["fraction"] == 0.5
    assert abs(r["tolerance_points"] - 16.905) < 1e-9 and r["meets_criterion"] is True
    assert _one(tmp_path, "0.3381", 0.16)["meets_criterion"] is False  # gap -17.81: beyond half
    assert _one(tmp_path, "0.3381", 0.5071)["meets_criterion"] is True  # +16.90: within, above the published value
    assert _one(tmp_path, "-0.10", -0.06)["meets_criterion"] is True  # negative published, negative measured
    # Same sign: a fraction of 1 allows |gap| up to the published value, but not a measured value of 0 or below.
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'criterion = "relative"\nrelative_fraction = 1.0\n')
    assert _one(tmp_path, "0.10", 0.05)["meets_criterion"] is True
    assert _one(tmp_path, "0.10", 0.0)["meets_criterion"] is False  # |gap| 10 <= 10, but zero has no sign
    assert _one(tmp_path, "0.10", -0.0001)["meets_criterion"] is False
    # Without its fraction the experiment gives no criterion, as in the report.
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'criterion = "relative"\n')
    r = _one(tmp_path, "0.3381", 0.20)
    assert r["meets_criterion"] is None and r["tolerance_points"] is None and "criterion" not in r


def test_range_bounds_the_measured_value_by_the_targets_interval(tmp_path, monkeypatch):
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'criterion = "range"\nranges = { t = [0.62, 0.92] }\n')
    r = _one(tmp_path, "0.77", 0.62)
    assert (r["criterion"], r["low"], r["high"], r["tolerance_points"], r["meets_criterion"]) == \
        ("range", 0.62, 0.92, None, True)
    assert _one(tmp_path, "0.77", 0.9200001)["meets_criterion"] is True  # rounded to 4 places, as the record stores
    assert _one(tmp_path, "0.77", 0.93)["meets_criterion"] is False
    assert _one(tmp_path, "0.77", 0.61)["meets_criterion"] is False
    assert _one(tmp_path, "0.77", 0.8, target_id="other")["meets_criterion"] is None  # no interval for this target


def test_abs_gap_rows_are_unchanged_and_counts_ignore_the_criterion(tmp_path, monkeypatch):
    r = _one(tmp_path, "0.300", 0.304)
    assert set(r) == {"target_id", "condition", "metric", "split_unit", "published", "measured", "gap_points",
                      "tolerance_points", "meets_criterion", "source"}
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'criterion = "relative"\nrelative_fraction = 0.5\ntolerance_count = 1\n')
    p = _targets(tmp_path, [{"target_id": "k", "family": "fam", "method": "m", "condition": "c",
                             "metric_key": "n_sig", "value": "3"}])
    r = compare("fam", "m", {"c": {"n_sig": 4}}, path=p)[0]
    assert (r["gap"], r["tolerance_count"], r["meets_criterion"]) == (1, 1, True) and "criterion" not in r


def test_an_unknown_criterion_is_refused(tmp_path, monkeypatch):
    _experiments(tmp_path, monkeypatch, '[[experiment]]\nid = "E9.1"\nfamily = "fam"\nmethods = ["m"]\n'
                                        'criterion = "ratio"\ntolerance_points = 1\n')
    with pytest.raises(ValueError, match="ratio"):
        _one(tmp_path, "0.3", 0.3)


def test_e25_in_the_real_registry_uses_its_relative_criterion():
    real = T.REPO / "pipeline" / "experiments.toml"
    drop = {"wang_drop_tf": {"bleu1": 0.0046, "bleu1_nltk_bpe": 0.0036}}
    rows = compare("reading_eeg", "disjoint_split_e25", drop, experiments=real)
    r = next(r for r in rows if r["target_id"] == "yin-eeg2text-drop-tf")
    assert (r["metric"], r["measured"], r["gap_points"]) == ("bleu1_nltk_bpe", 0.0036, -33.45)  # not the word BLEU
    assert r["criterion"] == "relative" and abs(r["tolerance_points"] - 16.905) < 1e-9
    assert r["meets_criterion"] is False  # gap -33.45 points: beyond half of 33.81, as synaptext report has it


def test_the_toml_reader_is_imported_with_the_module():
    # compare() reads experiments.toml after a run; an env without tomllib or tomli must fail when the runner imports
    # synaptext.targets, not hours later when the record is written.
    assert T.tomllib.loads("a = 1") == {"a": 1}
    block = ("import sys\n"
             "class NoToml:\n"
             "    def find_spec(self, name, path=None, target=None):\n"
             "        if name in ('tomllib', 'tomli'):\n"
             "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
             "sys.meta_path.insert(0, NoToml())\n")
    ok = subprocess.run([sys.executable, "-c", block + "import synaptext.paths"], cwd=T.REPO, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr  # the block itself leaves other bench modules importable
    r = subprocess.run([sys.executable, "-c", block + "import synaptext.targets"], cwd=T.REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "No module named 'tomli'" in r.stderr, (r.returncode, r.stderr)
