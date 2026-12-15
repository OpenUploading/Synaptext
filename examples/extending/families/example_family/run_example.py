"""Example run module for docs/extending.md: a nearest-centroid decoder on synthetic two-class data.

It does what a family's run module does, with data it makes itself, so nothing is downloaded:
  1. compute a summary keyed by condition (here one condition, "all");
  2. compare it with its rows of pipeline/published/targets.csv (synaptext.targets.compare);
  3. write the record with synaptext.records.write_record: <out>/<family>/<method>/<run_id>.json.

The data: 5 participants, 1,000 trials each, 8 channels of unit-variance Gaussian noise; class 1 adds a mean shift of
length 1 (in noise SD units). Each participant is held out in turn and the centroids come from the other four. The
example target is the Bayes accuracy of this data, Phi(1/2) = 0.6915, so the record has a known value to meet.

From the repository root (the core env, or any Python with numpy):

    PYTHONPATH=. python examples/extending/families/example_family/run_example.py --out /tmp/synaptext-example
"""
import argparse
from pathlib import Path

import numpy as np

from synaptext.records import new_run_id, write_record
from synaptext.targets import compare

FAMILY, METHOD = "example_family", "nearest_centroid"
HERE = Path(__file__).resolve().parents[2]  # examples/extending
N_PARTICIPANTS, N_TRIALS, N_CHANNELS, SHIFT = 5, 1000, 8, 1.0


def make_data(seed: int):
    """Trials (participant, trial, channel), labels, and the participant of each trial."""
    rng = np.random.default_rng(seed)
    shift = np.full(N_CHANNELS, SHIFT / np.sqrt(N_CHANNELS))
    y = rng.integers(0, 2, size=(N_PARTICIPANTS, N_TRIALS))
    x = rng.standard_normal((N_PARTICIPANTS, N_TRIALS, N_CHANNELS)) + y[..., None] * shift
    return x, y


def participant_held_out_accuracy(x, y) -> float:
    """Mean over participants of the accuracy on the held-out participant, centroids fit on the others."""
    accs = []
    for p in range(N_PARTICIPANTS):
        train = [q for q in range(N_PARTICIPANTS) if q != p]
        xt, yt = x[train].reshape(-1, N_CHANNELS), y[train].reshape(-1)
        c0, c1 = xt[yt == 0].mean(0), xt[yt == 1].mean(0)
        pred = (np.linalg.norm(x[p] - c1, axis=1) < np.linalg.norm(x[p] - c0, axis=1)).astype(int)
        accs.append(float((pred == y[p]).mean()))
    return float(np.mean(accs))


def main(argv=None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "results", help="results root (default: examples/extending/results)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--run-id", default=None, help="default: a UTC stamp plus '-example'")
    a = ap.parse_args(argv)
    per_seed = {str(s): participant_held_out_accuracy(*make_data(s)) for s in a.seeds}
    vals = np.array(list(per_seed.values()))
    summary = {"all": {"accuracy": float(vals.mean()),
                       "accuracy_seed_sd": float(vals.std(ddof=1)) if len(vals) > 1 else None}}
    rows = compare(FAMILY, METHOD, summary, path=HERE / "pipeline" / "published" / "targets.csv",
                   experiments=HERE / "pipeline" / "experiments.toml")
    for r in rows:
        if summary["all"]["accuracy_seed_sd"] is not None:
            r["seed_sd_points"] = round(100 * summary["all"]["accuracy_seed_sd"], 2)
    payload = {
        "dataset": "synthetic (made by the run module)",
        "metric": "accuracy",
        "split_units": {"all": "participant"},
        "n_participants": N_PARTICIPANTS,
        "seeds": a.seeds,
        "summary": summary,
        "per_seed": per_seed,
        "comparison": rows,
    }
    out = write_record(FAMILY, METHOD, a.run_id or new_run_id("example"), payload, root=a.out)
    print(out)
    return out


if __name__ == "__main__":
    main()
