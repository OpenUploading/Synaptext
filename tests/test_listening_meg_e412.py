"""E4.12 (families/listening_meg/SPEC.md, "E4.12"): synthetic word windows for MEG-XL, the model-free timing-cue
check, the scoring and the criteria fixed before the run. Tiny arrays only; numpy except the one test of SimpleB2T's own
generator, which needs torch and the pinned clone and skips without them."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from families.listening_meg import run_e412 as re412
from families.listening_meg import run_megxl as rx
from families.listening_meg import synthetic_windows as sw

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[1]
FAM = REPO / "families" / "listening_meg"


def smooth_stream(seed=0, width=3.0):
    """A numpy Stream standing in for SimpleB2T's generator: Gaussian-smoothed white noise, not periodic."""
    rng = np.random.default_rng(seed)
    t = np.arange(-12, 13)
    kernel = np.exp(-0.5 * (t / width) ** 2)

    def stream(n, channels, length):
        x = rng.standard_normal((n, channels, length + len(t) - 1))
        out = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), -1, x)
        return out.astype(np.float32)

    return stream


def onsets(n=12, seed=1, start=2.0):
    """Word onsets a few hundred milliseconds apart, as in continuous speech."""
    gaps = np.random.default_rng(seed).uniform(0.15, 0.6, size=n - 1)
    return [start, *(start + np.cumsum(gaps))]


def process(w, rng):
    """What MEG-XL's per-window processing does to a window, up to clipping: a per-channel shift and positive scale."""
    return (w - w[:, :25].mean(1, keepdims=True)) * rng.uniform(0.5, 2.0, size=(w.shape[0], 1))


# ---- windows -----------------------------------------------------------------------------------------------------------

def test_window_bounds_convert_start_and_end_separately_as_megxl_does():
    b = sw.window_bounds([1.013, 2.0, 2.4999])
    assert b == [(int(0.513 * 50), int(3.513 * 50)), (75, 225), (int(1.9999 * 50), int(4.9999 * 50))]
    assert {e - s for s, e in sw.window_bounds(onsets(200))} <= {149, 150, 151}


def test_joint_windows_share_their_overlapping_samples_and_isolated_ones_do_not():
    b = sw.window_bounds(onsets())
    j = sw.joint(b, 4, smooth_stream())
    i = sw.isolated(b, 4, smooth_stream())
    assert [w.shape for w in j] == [w.shape for w in i] == [(4, e - s) for s, e in b]
    assert all(w.dtype == np.float32 for w in j + i)
    for (s0, e0), (s1, e1), a, c in zip(b, b[1:], j, j[1:]):
        d, n = s1 - s0, min(e0, e1) - s1
        assert n > 0 and np.array_equal(a[:, d:d + n], c[:, :n])
    for (s0, e0), (s1, e1), a, c in zip(b, b[1:], i, i[1:]):
        d, n = s1 - s0, min(e0, e1) - s1
        assert not np.allclose(a[:, d:d + n], c[:, :n])


def test_shared_samples_and_fraction():
    b = [(0, 150), (10, 160), (200, 350)]
    assert sw.shared_samples(b) == [140, 0]
    assert sw.shared_fraction(b) == pytest.approx((140 / 150 + 0) / 2)
    assert sw.shared_fraction(b[:1]) == 0.0


def test_unknown_mode_and_empty_windows_are_refused():
    with pytest.raises(ValueError):
        sw.synthetic_subsegments("shuffled", [(0, 150)], 2, 0, stream=smooth_stream())
    with pytest.raises(ValueError):
        sw.joint([], 2, smooth_stream())
    with pytest.raises(ValueError):
        sw.isolated([(5, 5)], 2, smooth_stream())


def test_segment_seeds_are_fixed_per_segment_and_differ_between_segments():
    a = sw.segment_seed(4120, 3, 7)
    assert a == sw.segment_seed(4120, 3, 7) and 0 <= a < 2**62
    assert len({sw.segment_seed(4120, r, g) for r in range(5) for g in range(40)}) == 200
    assert sw.segment_seed(4120, 3, 7) != sw.segment_seed(4121, 3, 7)


# ---- the model-free cue check ----------------------------------------------------------------------------------------

def test_the_onset_interval_is_read_back_from_joint_windows_after_per_window_processing():
    rng = np.random.default_rng(5)
    b = sw.window_bounds(onsets(10))
    j = [process(w, rng) for w in sw.joint(b, 6, smooth_stream(2))]
    r = sw.cue_recovery(j, b)
    assert r["pairs"] == 9 and r["fraction"] == 1.0
    d = b[1][0] - b[0][0]
    assert sw.recover_lag(j[0], j[1]) == d


def test_isolated_windows_do_not_give_the_interval_back():
    rng = np.random.default_rng(6)
    b = sw.window_bounds(onsets(40, seed=3))
    i = [process(w, rng) for w in sw.isolated(b, 6, smooth_stream(4))]
    r = sw.cue_recovery(i, b)
    assert r["pairs"] == 39 and r["fraction"] < 0.2


def test_pairs_sharing_too_few_samples_are_not_counted():
    b = [(0, 150), (130, 280)]   # 20 shared samples < MIN_SHARED
    w = sw.joint(b, 2, smooth_stream())
    assert sw.cue_recovery(w, b) == {"pairs": 0, "recovered": 0, "fraction": None}


# ---- SimpleB2T's own generator (needs torch and the pinned clone) -------------------------------------------------------

def _simpleb2t_available():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    root = os.environ.get("SYNAPTEXT_SIMPLEB2T") or (
        os.path.join(os.environ["SYNAPTEXT_ROOT"], "upstream", sw.SIMPLEB2T_CLONE) if "SYNAPTEXT_ROOT" in os.environ
        else "")
    return bool(root) and Path(root, "simpleb2t", "synthetic.py").is_file()


@pytest.mark.skipif(not _simpleb2t_available(), reason="needs torch and the SimpleB2T clone (setup.sh env E4.12)")
def test_simpleb2t_generator_gives_fixed_joint_windows_per_seed():
    b = sw.window_bounds(onsets(6))
    a = sw.synthetic_subsegments("joint", b, 3, seed=11)
    c = sw.synthetic_subsegments("joint", b, 3, seed=11)
    d = sw.synthetic_subsegments("joint", b, 3, seed=12)
    assert all(np.array_equal(x, y) for x, y in zip(a, c))
    assert not all(np.array_equal(x, y) for x, y in zip(a, d))
    s0, s1 = b[0][0], b[1][0]
    n = b[0][1] - s1
    assert np.array_equal(a[0][:, s1 - s0:s1 - s0 + n], a[1][:, :n])
    assert sw.cue_recovery(a, b)["fraction"] == 1.0


# ---- scoring and the criteria ------------------------------------------------------------------------------------------

def fake(n=4000, vocab=120, dim=16, signal=0.0, seed=0):
    rng = np.random.default_rng(seed)
    emb = rng.normal(size=(vocab, dim))
    labels = np.minimum(rng.geometric(0.03, size=n) - 1, vocab - 1)
    return signal * emb[labels] + rng.normal(size=(n, dim)), labels, emb


def test_scores_use_upstreams_rule_for_top1_and_top10():
    pred, labels, emb = fake(signal=0.8)
    s = re412.scores(pred, labels, emb, np.random.default_rng(0), n_perm=20)
    for k in (1, 10):
        assert s[f"top{k}"]["balanced"] == rx.balanced_topk(pred, labels, emb, 50, k)
        assert s[f"top{k}"]["chance"] == k / 50
    keep = labels < 50
    pn = pred[keep] / np.linalg.norm(pred[keep], axis=1, keepdims=True)
    vn = emb[:50] / np.linalg.norm(emb[:50], axis=1, keepdims=True)
    guess, y = (pn @ vn.T).argmax(1), labels[keep]
    assert s["top1"]["balanced"] == pytest.approx(np.mean([(guess[y == c] == c).mean() for c in np.unique(y)]))
    assert s["top1"]["null"]["p"] == pytest.approx(1 / 21)


def test_the_null_of_random_predictions_sits_at_chance():
    pred, labels, emb = fake(signal=0.0, n=6000)
    s = re412.scores(pred, labels, emb, np.random.default_rng(1), n_perm=30)
    assert abs(s["top10"]["null"]["mean"] - 0.2) < 0.02 and abs(s["top1"]["null"]["mean"] - 0.02) < 0.01


def runs(vals1, vals10, p=0.001):
    return [{"top1": {"balanced": a, "null": {"p": p}}, "top10": {"balanced": b, "null": {"p": p}}}
            for a, b in zip(vals1, vals10)]


def test_a_timing_cue_is_shown_only_when_every_joint_seed_beats_every_isolated_seed_by_enough():
    per = {"real": runs([0.06, 0.06, 0.06], [0.62, 0.61, 0.62]),
           "joint": runs([0.05, 0.05, 0.06], [0.40, 0.41, 0.42]),
           "isolated": runs([0.02, 0.02, 0.021], [0.20, 0.21, 0.19])}
    t = re412.timing_cue(per)
    assert t["top10"]["timing_cue_shown"] and t["top1"]["timing_cue_shown"]
    assert t["top10"]["isolated_floor_at_chance"]
    assert t["top10"]["share_of_real_above_isolated"] == pytest.approx((0.41 - 0.20) / (0.6167 - 0.20), abs=1e-3)
    per["joint"] = runs([0.05, 0.05, 0.02], [0.40, 0.41, 0.20])       # one joint seed not above the isolated ones
    assert not re412.timing_cue(per)["top10"]["timing_cue_shown"]
    per["joint"] = runs([0.025, 0.025, 0.025], [0.212, 0.215, 0.218])  # above, but by less than 2 points
    assert not re412.timing_cue(per)["top10"]["timing_cue_shown"]
    per["joint"] = runs([0.05, 0.05, 0.06], [0.40, 0.41, 0.42], p=0.05)   # a joint seed not above its null
    assert not re412.timing_cue(per)["top10"]["timing_cue_shown"]
    per["isolated"] = runs([0.05, 0.05, 0.05], [0.30, 0.30, 0.30])    # a floor above chance is reported
    assert not re412.timing_cue(per)["top10"]["isolated_floor_at_chance"]


def test_the_exported_split_must_equal_e43s(tmp_path):
    rec = {"per_run": {"pct1_seed42": {"split": {"segments_total": 7599, "train_segments": 6016, "val_segments": 746,
                                                 "test_segments": 783, "train_incomplete_skipped": 54,
                                                 "train_subsampled": 6016}}}}
    counts = dict(rec["per_run"]["pct1_seed42"]["split"])
    (tmp_path / "split_seed42.json").write_text(json.dumps({"counts": counts}))
    assert re412.check_split(tmp_path, 42, rec) == counts
    (tmp_path / "split_seed42.json").write_text(json.dumps({"counts": {**counts, "test_segments": 782}}))
    with pytest.raises(SystemExit, match="test_segments"):
        re412.check_split(tmp_path, 42, rec)


def test_e43s_record_holds_the_split_and_values_e412_checks_against():
    rec = re412.e43_record()
    for s in re412.SEEDS:
        r = rec["per_run"][rx.seed_key(1.0, s)]
        assert set(re412.SPLIT_KEYS) <= set(r["split"]) and isinstance(r[rx.METRIC], float)


# ---- wiring ------------------------------------------------------------------------------------------------------------

def test_the_patch_is_off_by_default_and_follows_the_resume_patch():
    series = (FAM / "patches" / "series").read_text()
    line = next(ln for ln in series.splitlines() if ln.startswith("neural-processing-lab__MEG-XL"))
    assert line.split()[1:] == ["megxl_resume_rope", "megxl_02_synthetic_input"]
    diff = (FAM / "patches" / "megxl_02_synthetic_input.diff").read_text()
    files = re.findall(r"^\+\+\+ b/(\S+)", diff, re.M)
    assert files == ["brainstorm/data/libribrain_word_aligned_dataset.py",
                     "brainstorm/evaluate_criss_cross_word_classification.py"]
    assert "synthetic_input: Optional[str] = None" in diff
    assert 'if cfg.data.get("synthetic_input") else {}' in diff
    assert "from families.listening_meg.synthetic_windows import segment_seed, synthetic_subsegments" in diff


def test_a_permutation_that_ties_the_score_up_to_rounding_counts_in_p(monkeypatch):
    """0.1 + 0.2 is one rounding step above 0.3. The old `null >= obs` lost such a tie and gave p = 1 / 21."""
    assert 0.1 + 0.2 > 0.3
    values = iter(v for _ in re412.KS for v in [0.1 + 0.2] + [0.3] * 20)  # per k: the score, then 20 permutations
    monkeypatch.setattr(rx, "balanced_topk", lambda *a: next(values))
    y = np.arange(4)
    s = re412.scores(np.zeros((4, 2)), y, np.zeros((4, 2)), np.random.default_rng(0), n_perm=20)
    assert [s[f"top{k}"]["null"]["p"] for k in re412.KS] == [1.0] * len(re412.KS)


def test_e412_is_registered_with_its_finding():
    exps = {e["id"]: e for e in tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())["experiment"]}
    e = exps["E4.12"]
    assert e["status"] == "done" and "does not show what the models trained on MEG use" in e["finding"] and e["name"]
    assert e["module"] == "families.listening_meg.run_e412" and e.get("criterion") == "measured_only"
    assert e["methods"] == [re412.METHOD]
    assert (REPO / "pipeline" / "pipelines" / "e412.toml").is_file()
    assert "| E4.12 |" in (REPO / "docs" / "experiments.md").read_text()


def test_simpleb2t_is_pinned_where_its_generator_and_decoder_are_read():
    lock = (FAM / "upstream.lock").read_text()
    assert f"{sw.SIMPLEB2T}  {sw.SIMPLEB2T_CLONE}" in lock and re412.SB2T == sw.SIMPLEB2T


# ---- pre-run checks (SPEC "E4.12", Approval and pre-run checks) ---------------------------------------------------

def test_the_simpleb2t_condition_is_labelled_non_commercial_everywhere_it_is_described():
    assert re412.SB2T_LICENCE == "CC BY-NC 4.0, non-commercial"
    src = (FAM / "run_e412.py").read_text()
    assert '"licence": {"simpleb2t"' in src and "({SB2T_LICENCE})" in src
    exps = tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())["experiment"]
    e412 = next(e for e in exps if e["id"] == "E4.12")
    assert any(d.startswith("SimpleB2T rows: CC BY-NC 4.0, non-commercial") for d in e412["setup_differences"])
    assert "CC BY-NC 4.0, non-commercial" in (REPO / "docs" / "experiments.md").read_text()
    # The vendor code is never committed: no simpleb2t/vendor/ file in the tree.
    assert not list(REPO.glob("**/simpleb2t/vendor/*.py"))


def _channel_h5(path, names):
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as f:
        f.attrs["channel_names"] = ", ".join(names)


def test_the_channel_check_passes_in_layout_order_and_fails_when_two_channels_swap(tmp_path, capsys):
    mne = pytest.importorskip("mne")
    pytest.importorskip("h5py")
    from families.listening_meg import sb2t_channel_check as cc

    layout = mne.channels.read_layout("Vectorview-all")
    names = [n.replace(" ", "") for n in layout.names][:306]
    expected, missing = cc.expected_positions(names)
    assert not missing and expected.shape == (306, 2)
    np.save(tmp_path / "positions.npy", expected)
    _channel_h5(tmp_path / "a.h5", names)
    _channel_h5(tmp_path / "b.h5", names)
    args = ["--positions", str(tmp_path / "positions.npy"), "--h5", str(tmp_path / "a.h5"), str(tmp_path / "b.h5")]
    assert cc.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["rows_that_differ"] == 0
    # A file in another order: two rows differ, and the files disagree.
    swapped = names[:]
    swapped[0], swapped[1] = swapped[1], swapped[0]
    _channel_h5(tmp_path / "b.h5", swapped)
    assert cc.main(args) == 1
    assert "channel_names differ" in capsys.readouterr().out
    _channel_h5(tmp_path / "a.h5", swapped)
    assert cc.main(args) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["rows_that_differ"] == 2 and not out["ok"]
