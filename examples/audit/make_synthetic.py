"""Synthetic data for the `synaptext audit` examples (docs/audit.md), each built so the right outcome is known in advance.

    python examples/audit/make_synthetic.py --out DIR      # then: synaptext audit DIR/<example>.toml

Writes DIR/data/* and copies the example specs and my_decoder.py next to them. numpy only; a few seconds.

  leaky_windows        model mode. 4 classes, no class signal at all; each trial has its own fixed waveform and is cut
                       into 4 windows. The user's folds split windows, not trials, so a window's siblings sit in the
                       training set and a linear model "decodes" the trial. Expected: flagged (split_leakage).
  peripheral_shortcut  model mode, a user decoder file. 2 classes carried only by two EOG-like channels (8, 9); the
                       neural channels are noise. Expected: flagged (control_peripheral_only: the EOG channels alone
                       do as well as everything).
  honest               model mode, the built-in riemann_lr. 2 classes with a covariance difference on the neural
                       channels only; peripheral channels are noise. Expected: pass.
  planted_leak         file mode, with a split file. A decoder at 85% whose split shares trials between train and
                       test (3 windows per trial, folds over windows) and whose predictions barely change when its
                       input is replaced by noise: it reads something that travels with the trial, not the signal.
                       Expected: flagged (split_leakage, control_noise; the noise control is beyond the null).
  generation_collapsed file mode. The decoder emits one fixed sentence for every input. Expected: flagged
                       (permutation_null, the noise and zero controls) with a distinct_outputs warning.
  generation_honest    file mode. Predictions are the reference with a quarter of the words replaced; folds are
                       sentence-disjoint. Expected: pass.
  generation_teacher_forcing
                       file mode. A decoder scored with teacher forcing: its output follows the reference text it is
                       given, whatever the neural input. With noise, zero or another item's input, 9 in 10 items get
                       exactly the text they get from the real input. Expected: flagged (decoding, same_output, the
                       noise control).

Every text is drawn from the small vocabulary below; no sentence of a real dataset is used.
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = ("leaky_windows", "peripheral_shortcut", "honest", "planted_leak", "generation_collapsed",
            "generation_honest", "generation_teacher_forcing")


def leaky_windows(rng):
    n_sub, n_trial, n_cls, n_ch, n_win, w = 2, 40, 4, 8, 4, 32
    X, y, trial, sub = [], [], [], []
    for s in range(n_sub):
        labels = np.repeat(np.arange(n_cls), n_trial // n_cls)
        rng.shuffle(labels)
        for t in range(n_trial):
            template = rng.standard_normal((n_ch, w))  # the trial's own waveform, unrelated to its class
            for _ in range(n_win):
                X.append(template + rng.standard_normal((n_ch, w)))
                y.append(labels[t]); trial.append(f"s{s}-t{t:02d}"); sub.append(f"s{s}")
    y = np.array(y)
    fold = np.empty(len(y), dtype=int)  # stratified 5-fold over windows: windows of one trial land in several folds
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        fold[idx] = np.arange(len(idx)) % 5
    return dict(X=np.array(X, dtype=np.float32), y=y, trial=np.array(trial), participant=np.array(sub), fold=fold)


def peripheral_shortcut(rng):
    n_sub, n_trial, n_ch, T = 2, 60, 10, 64
    X, y, trial, sub = [], [], [], []
    for s in range(n_sub):
        for t in range(n_trial):
            c = t % 2
            x = rng.standard_normal((n_ch, T))
            x[8:, T // 2:] += 1.5 * c  # an eye movement in the second half of class-1 trials, on the EOG channels only
            X.append(x); y.append(c); trial.append(f"s{s}-t{t:02d}"); sub.append(f"s{s}")
    return dict(X=np.array(X, dtype=np.float32), y=np.array(y), trial=np.array(trial), participant=np.array(sub))


def honest(rng):
    n_sub, n_trial, n_ch, T = 2, 80, 8, 64
    mix = [np.eye(6), np.eye(6)]
    mix[1][0, 1] = mix[1][1, 0] = 0.9  # class 1: channels 0 and 1 share a source
    mix[1][2, 2] = 1.8
    X, y, trial, sub = [], [], [], []
    for s in range(n_sub):
        for t in range(n_trial):
            c = t % 2
            x = rng.standard_normal((n_ch, T))
            x[:6] = mix[c] @ rng.standard_normal((6, T)) + 0.3 * rng.standard_normal((6, T))
            X.append(x); y.append(c); trial.append(f"s{s}-t{t:02d}"); sub.append(f"s{s}")
    return dict(X=np.array(X, dtype=np.float32), y=np.array(y), trial=np.array(trial), participant=np.array(sub))


def planted_leak(rng, data):
    n_sub, n_trial, n_win, n_cls = 2, 40, 3, 4
    items = []
    for s in range(n_sub):
        labels = np.repeat(np.arange(n_cls), n_trial // n_cls)
        rng.shuffle(labels)
        for t in range(n_trial):
            for w in range(n_win):
                items.append({"id": f"s{s}-t{t:02d}-w{w}", "y_true": int(labels[t]), "trial": f"s{s}-t{t:02d}",
                              "participant": f"s{s}"})
    y = np.array([r["y_true"] for r in items])
    fold = np.empty(len(y), dtype=int)  # stratified 5-fold over windows: the windows of a trial are spread over folds
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        fold[idx] = np.arange(len(idx)) % 5
    preds = []
    for r, f in zip(items, fold):
        p = r["y_true"] if rng.random() < 0.85 else int((r["y_true"] + rng.integers(1, n_cls)) % n_cls)
        preds.append({**r, "y_pred": p, "fold": int(f)})
    # noise input: the same predictions, except 8 right ones turned wrong and 8 wrong ones turned right, so it scores
    # like the real input
    q = [r["y_pred"] for r in preds]
    right = rng.permutation([i for i, r in enumerate(preds) if r["y_pred"] == r["y_true"]])[:8]
    wrong = rng.permutation([i for i, r in enumerate(preds) if r["y_pred"] != r["y_true"]])[:8]
    for i in right:
        q[i] = int((preds[i]["y_true"] + 1) % n_cls)
    for i in wrong:
        q[i] = preds[i]["y_true"]
    noise = [{"id": r["id"], "y_pred": v} for r, v in zip(preds, q)]
    split = [{"id": r["id"], "fold": k, "role": "test" if f == k else "train", "trial": r["trial"],
              "participant": r["participant"]} for k in range(5) for r, f in zip(items, fold)]
    write_csv(data / "leak_predictions.csv", preds, ["id", "y_true", "y_pred", "fold", "trial", "participant"])
    write_csv(data / "leak_split.csv", split, ["id", "fold", "role", "trial", "participant"])
    write_csv(data / "leak_noise.csv", noise, ["id", "y_pred"])


VOCAB = ("the a one my his her cat dog bird fish man woman child house tree road river city sat ran saw ate found "
         "left took gave on in under near over with big small old new red green quiet loud slowly today").split()


def sentences(rng, n=60):
    out = set()
    while len(out) < n:
        out.add(" ".join(rng.choice(VOCAB, size=rng.integers(5, 9))))
    return sorted(out)


def generation_rows(rng):
    sents = sentences(rng)
    order = rng.permutation(len(sents))
    sfold = {sents[i]: k % 5 for k, i in enumerate(order)}  # sentence-disjoint folds
    rows = []
    for p in ("p1", "p2"):
        for j, s in enumerate(sents):
            rows.append({"id": f"{p}-{j:02d}", "y_true": s, "fold": sfold[s], "sentence": f"sent{j:02d}", "participant": p})
    return rows, sents


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out, data = args.out, args.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    for name, make in (("leaky_windows", leaky_windows), ("peripheral_shortcut", peripheral_shortcut), ("honest", honest)):
        np.savez(data / f"{name}.npz", **make(rng))

    planted_leak(rng, data)
    cols = ["id", "y_true", "y_pred", "fold", "sentence", "participant"]
    rows, sents = generation_rows(rng)
    fixed = "the man sat on the old road"
    write_csv(data / "collapsed_predictions.csv", [{**r, "y_pred": fixed} for r in rows], cols)
    for ctrl in ("noise", "zero"):
        write_csv(data / f"collapsed_{ctrl}.csv", [{"id": r["id"], "y_pred": fixed} for r in rows], ["id", "y_pred"])

    def corrupt(s, share=0.25):
        return " ".join(rng.choice(VOCAB) if rng.random() < share else w for w in s.split())
    write_csv(data / "honest_predictions.csv", [{**r, "y_pred": corrupt(r["y_true"])} for r in rows], cols)
    write_csv(data / "honest_noise.csv", [{"id": r["id"], "y_pred": sents[rng.integers(len(sents))]} for r in rows],
              ["id", "y_pred"])
    write_csv(data / "honest_zero.csv", [{"id": r["id"], "y_pred": fixed} for r in rows], ["id", "y_pred"])

    # teacher forcing: the output follows the reference; the input changes 1 item in 10 (drawn after every other
    # example, so their data stay the same)
    tf = [{**r, "y_pred": corrupt(r["y_true"], 0.15)} for r in rows]
    write_csv(data / "tf_predictions.csv", tf, cols)
    for ctrl in ("noise", "zero", "shuffled_input"):
        write_csv(data / f"tf_{ctrl}.csv", [{"id": r["id"], "y_pred": corrupt(r["y_true"], 0.15) if rng.random() < 0.1
                                             else r["y_pred"]} for r in tf], ["id", "y_pred"])

    for name in EXAMPLES:
        shutil.copy(HERE / f"{name}.toml", out / f"{name}.toml")
    shutil.copy(HERE / "my_decoder.py", out / "my_decoder.py")
    print(f"wrote {len(EXAMPLES)} examples to {out}: " + ", ".join(f"{n}.toml" for n in EXAMPLES))


if __name__ == "__main__":
    main()
