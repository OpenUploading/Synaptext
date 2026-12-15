"""synaptext compare on a classifier (dev layer M4, LibriBrain speech detection): `decoding = "classify"` and a real input the
protocol names (`input = "meg"`), so the real cell is `cls_meg` and the controls are `cls_noise` and `cls_shuffled`.

The units are blocks of consecutive windows of one listener, each holding counts that add up (unit_stats `f1_binary`,
`balanced_accuracy`): the swap test exchanges whole blocks between the arms, so the autocorrelation of labels and
predictions within a block stays with it.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from synaptext import compare as C
from synaptext import unit_stats as U

sys.path.insert(0, str(Path(__file__).parent))
import test_compare as T  # noqa: E402  (its sidecar and record writers)

F1, BAL = "f1_speech.binary@1", "bal_acc.macro@1"
METRICS = {F1: {"agg": "f1_binary", "higher_is_better": True},
           BAL: {"agg": "balanced_accuracy", "classes": 2, "higher_is_better": True}}
SEEDS = [0, 1, 2]
CELLS = ["cls_meg", "cls_noise", "cls_shuffled"]
BLOCK, N_BLOCKS = 20, 60


def labels(seed=0):
    """Speech (1) and silence (0) per window: speech spans with short silences, about 77% speech."""
    rng = np.random.default_rng(seed)
    y, cur = [], 1
    while len(y) < BLOCK * N_BLOCKS:
        n = int(rng.integers(8, 30)) if cur else int(rng.integers(1, 6))
        y += [cur] * n
        cur = 1 - cur
    return np.array(y[:BLOCK * N_BLOCKS])


def arm_rows(y, rng, gain=None):
    """A window is predicted right with probability 0.8 + gain on the real cell and 0.55 + gain under a control."""
    gain = gain or {}
    rows = []
    for c in CELLS:
        q = (0.80 if c == "cls_meg" else 0.55) + gain.get(c, 0.0)
        for s in SEEDS:
            right = rng.random(len(y)) < q
            p = np.where(right, y, 1 - y)
            for b in range(N_BLOCKS):
                sl = slice(b * BLOCK, (b + 1) * BLOCK)
                rows.append({"id": f"libribrain/0/12/Sherlock1/2/b{b:03d}", "participant": "0", "seed": s, "cell": c,
                             "scores": {F1: U.f1_binary_unit(y[sl].tolist(), p[sl].tolist()),
                                        BAL: U.balanced_accuracy_unit(y[sl].tolist(), p[sl].tolist(), 2)}})
    return rows


def scenario(tmp, gain=None, input_="meg"):
    y = labels()
    rec = {"protocol": {"id": "libribrain-speech@1", "controls": {"noise": "gauss@1", "shuffled": "circshift@1"}},
           "method_env": {"name": "listening_meg_pnpl"}}
    va = T.write_eval(tmp / "v" / "test", arm_rows(y, np.random.default_rng(2), gain), "variant", seeds=SEEDS,
                      metrics=METRICS, **rec)
    an = T.write_eval(tmp / "a" / "test", arm_rows(y, np.random.default_rng(1)), "anchor", seeds=SEEDS,
                      metrics=METRICS, **rec)
    r = T.request(va, an, primary=(F1,), report=(BAL,), headline=F1, brain_specific=["noise", "shuffled"])
    r["protocol"].update(id="libribrain-speech@1", decoding="classify", input=input_,
                         controls={"required": ["noise", "shuffled"]})
    return r


def test_a_gain_on_the_meg_cell_is_better(tmp_path):
    d = C.compare(scenario(tmp_path, gain={"cls_meg": 0.08}))
    assert d["verdict"] == "better", d["reasons"]
    assert d["rule"]["decoding"] == "classify" and d["rule"]["input"] == "meg"
    assert d["cells"]["cls_meg"]["in_verdict"] and d["metrics"][F1]["diff"] > 0.03
    assert all(d["did"][c]["passes"] for c in ("noise", "shuffled"))
    assert d["n_units"] == N_BLOCKS and d["n_participants"] == 1


def test_a_gain_under_the_controls_too_is_not_brain_specific(tmp_path):
    d = C.compare(scenario(tmp_path, gain={c: 0.08 for c in CELLS}))
    assert d["verdict"] == "better_not_brain_specific", d["reasons"]


def test_no_gain_is_no_detectable_difference(tmp_path):
    assert C.compare(scenario(tmp_path))["verdict"] == "no_detectable_difference"


def test_the_real_cell_follows_the_protocols_input(tmp_path):
    with pytest.raises(C.NotComparable, match="the real cell cls_eeg"):
        C.compare(scenario(tmp_path, input_="eeg"))


@pytest.mark.parametrize("value", ["MEG", "noise", "", 3, "m-eg"])
def test_an_input_that_is_not_a_name_or_is_a_control_is_refused(tmp_path, value):
    with pytest.raises(C.CompareError, match="protocol.input must be a lower-case name that is not a control"):
        C.compare(scenario(tmp_path, input_=value))
