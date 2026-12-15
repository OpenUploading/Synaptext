"""Audit inputs for E1.2's own saved predictions (docs/experiments.md T7.3): two specs, a split file and the model-mode data.

    python examples/audit/e12/prepare.py --run-dir RUN_DIR --out OUT [--condition inner] [--setting trial_cv_C1]

RUN_DIR is a run of `families.inner_speech_eeg.run_h11 --save-predictions`; its predictions/<condition>_<setting>.csv
is audited as it is. Writes to OUT:
  split.csv       the run's real split: in each participant, fold k tests that participant's fold-k trials and trains
                  on the participant's other trials (the predictions' fold column is the fold within the participant)
  files.toml      file mode: the predictions, that split, the score averaged as the record averages it (per fold within
                  each participant, then over participants), labels re-paired within session
  e12.npz         X (load_subject, the run's own loader and preprocessing), y, trial, participant, session, fold
  model.toml      model mode: the built-in riemann_lr (the pipeline of protocols.evaluate) on the run's folds, fitted
                  within each participant, refit null with labels permuted within session, 200 refits as the record
Needs the dataset (ds003626) under $SYNAPTEXT_DATA, as the run did.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

COMMON = '''task = "classification"
metric = "balanced_accuracy"
held_out_unit = "trial"
dataset = "OpenNeuro ds003626 derivatives (Nieto et al. 2022), condition {cond}; E1.2 ({setting}) re-run with --save-predictions"
perm_within = "session"
per_group = "participant"
n_perm = 1000

[aggregate]
per_fold = true
by = "participant"
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--condition", default="inner")
    ap.add_argument("--setting", default="trial_cv_C1")
    ap.add_argument("--n-refit", type=int, default=200, help="the record's permutation count")
    a = ap.parse_args()
    from families.inner_speech_eeg.data import load_subject

    preds = (a.run_dir / "predictions" / f"{a.condition}_{a.setting}.csv").resolve()
    with open(preds, newline="") as f:
        rows = list(csv.DictReader(f))
    a.out.mkdir(parents=True, exist_ok=True)
    order = list(dict.fromkeys(r["participant"] for r in rows))
    Xs, split = [], []
    for p in order:
        mine = [r for r in rows if r["participant"] == p]
        X, y, ses = load_subject(int(p.split("-")[1]), a.condition)
        if len(y) != len(mine) or any(int(r["y_true"]) != int(v) for r, v in zip(mine, y)):
            raise SystemExit(f"{p}: the loaded trials do not match the saved predictions (count or labels)")
        Xs.append(X)
        for k in sorted({r["fold"] for r in mine}, key=int):
            for r in mine:
                split.append({"id": r["id"], "fold": f"{p}/{k}", "role": "test" if r["fold"] == k else "train",
                              "participant": p, "session": r["session"]})
    with open(a.out / "split.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "fold", "role", "participant", "session"])
        w.writeheader()
        w.writerows(split)
    X = np.concatenate(Xs)
    np.savez(a.out / "e12.npz", X=X, y=np.array([int(r["y_true"]) for r in rows]),
             trial=np.array([r["id"] for r in rows]), participant=np.array([r["participant"] for r in rows]),
             session=np.array([r["session"] for r in rows]), fold=np.array([int(r["fold"]) for r in rows]))
    head = COMMON.format(cond=a.condition, setting=a.setting)
    (a.out / "files.toml").write_text(
        f'label = "e12-{a.condition}-{a.setting}-files"\n{head}\n[groups]\ntrial = "id"\nparticipant = "participant"\n'
        f'session = "session"\n\n[files]\npredictions = "{preds}"\nsplit = "split.csv"\n')
    (a.out / "model.toml").write_text(
        f'label = "e12-{a.condition}-{a.setting}-model"\n{head}\n[groups]\ntrial = "trial"\nparticipant = "participant"\n'
        f'session = "session"\n\n[model]\nentry = "synaptext.audit_models:riemann_lr"\ndata = "e12.npz"\nuser_folds = "fold"\n'
        f'fit_within = "participant"\nn_refit = {a.n_refit}\ncontrols = ["noise"]\n')
    print(f"{len(rows)} trials of {len(order)} participants, X {X.shape} {X.dtype}; wrote {a.out}/files.toml, "
          f"model.toml, split.csv, e12.npz")


if __name__ == "__main__":
    main()
