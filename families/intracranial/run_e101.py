"""Entry point of E10.1 (its `module` in pipeline/experiments.toml): Verwoert et al. 2022, linear spectrogram
reconstruction from sEEG, with the bench's controls (families/intracranial/SPEC.md §2).

1. The method, as the authors run it: their reconstruction_minimal.py, from the patched copy
   ($SYNAPTEXT_ROOT/upstream/_patched/neuralinterfacinglab__SingleWordProductionDutch; patches/0001 fits on the GPU),
   in a run folder whose ./features is the output of their extract_features.py (setup.sh prepare E10.1). It writes
   linearResults.npy (Pearson r per participant, fold and mel bin), explainedVariance.npy, randomResults.npy (the
   authors' own control: the spectrogram against a circular shift of itself, nothing refitted), each participant's
   reconstructed spectrogram and the Griffin-Lim waveforms. The measured values are read from these files.
2. The controls, with the same steps (z-scoring on the training fold, PCA on 50 components and least squares,
   verwoert_torch.py) in this module, on the GPU. First the harness is checked against step 1: its reconstruction of
   every participant must equal the authors' within 1e-9 of the spectrogram's spread, or the run stops.
   - shift null, refitted: the spectrogram circularly shifted against the features by a split point drawn as the
     authors draw theirs (between 10% and 90% of the recording), the model fitted again on every fold and scored
     against the shifted spectrogram; --shifts per seed. p = (1 + #null >= measured) / (1 + shifts).
   - input controls at test time: the model fitted on the real training folds, then given in place of the z-scored
     test features: Gaussian noise N(0, 1) of the same shape, zeros, or the test frames in a random order. Zeros give
     every frame the same prediction, so r is undefined (null in the record, with the prediction's spread, 0).
   - shuffled word pairing: on the authors' reconstruction, each word (a run of frames with the same word label) is
     scored against another word's original spectrogram (a random derangement), both cut to the shorter length, and
     against its own, cut the same way. Words against words, so speech-versus-silence structure alone scores the same
     in both.
   Each control is drawn with each seed of --seeds (numpy default_rng(seed)).

The method itself has no random step: KFold without shuffling, an SVD-based PCA and least squares. Its values are the
same on every run, so it runs once; the seeds apply to the controls. (The authors' Griffin-Lim starts from unseeded
noise, which changes only the waveforms, and their own control is unseeded; neither enters the measured values.)

Raw output: $SYNAPTEXT_RUNS/intracranial/verwoert_linear/<run_id>/. Record: results/intracranial/verwoert_linear/<run_id>.json.
No published value is compared: E10.1 is measured only (SPEC §2).

Usage: synaptext run E10.1 --gpu 0 --foreground   (python -m families.intracranial.run_e101 [--seeds 0,1,2] [--shifts 1000])
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from synaptext.paths import data_root, runs_root, workspace_root  # noqa: E402
from synaptext.records import new_run_id, write_record  # noqa: E402
from families.intracranial import verwoert_torch as vt  # noqa: E402

FAMILY, METHOD = "intracranial", "verwoert_linear"
UP_DIR = "neuralinterfacinglab__SingleWordProductionDutch"
SCRIPT = "reconstruction_minimal.py"
NFOLDS, NUM_COMPS = 10, 50          # the authors' values (reconstruction_minimal.py)
HARNESS_TOL = 1e-9                   # harness vs the authors' reconstruction, relative to the spectrogram's spread
SHIFT_CHUNK = 50                     # shifted spectrograms solved at once (23 columns each)


def upstream_sha() -> str:
    for line in (HERE / "upstream.lock").read_text().splitlines():
        line = line.split("#", 1)[0].split()
        if len(line) == 2 and line[1] == UP_DIR:
            return line[0]
    raise SystemExit(f"{UP_DIR} is not in upstream.lock")


def folds(n):
    """The authors' KFold(10, shuffle=False): contiguous blocks, the first n % 10 one frame longer."""
    from sklearn.model_selection import KFold
    return list(KFold(NFOLDS, shuffle=False).split(np.arange(n)))


def zscore(data, train, test):
    """As the authors: mean and standard deviation of the training fold."""
    mu, sd = data[train].mean(axis=0), data[train].std(axis=0)
    return (data[train] - mu) / sd, (data[test] - mu) / sd


def run_authors(raw: Path, features: Path) -> Path:
    """Step 1: the authors' script in raw/authors, ./features -> the prepared features."""
    code = workspace_root() / "upstream" / "_patched" / UP_DIR
    if not (code / "verwoert_torch.py").is_file():
        raise SystemExit(f"no patched copy at {code}: run setup.sh env E10.1 first")
    work = raw / "authors"
    work.mkdir(parents=True, exist_ok=True)
    if not (work / "features").exists():
        (work / "features").symlink_to(features, target_is_directory=True)
    env = {**os.environ, "INTRACRANIAL_DEVICE": "cuda"}
    log = work / "reconstruction_minimal.log"
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run([sys.executable, str(code / SCRIPT)], cwd=work, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.stderr.write(log.read_text()[-4000:])
        raise SystemExit(f"{SCRIPT} exited {r.returncode} (log: {log})")
    print(f"authors' {SCRIPT}: {time.time() - t0:.0f} s", flush=True)
    sys.stdout.write("".join(l for l in log.read_text().splitlines(True) if "mean correlation" in l))
    return work / "results"


class Fold:
    """One of the authors' folds, fitted as they fit it: index arrays, the z-scored test features, and the PCA's
    components (comps), training projection (zt) and test projection (zs) on the device."""

    def __init__(self, data, train, test):
        import torch
        self.train, self.test = train, test
        tr, self.te = zscore(data, train, test)
        self.comps, _ = vt.pca_fit(tr, NUM_COMPS)
        self.zt = vt.as_tensor(tr) @ self.comps.T
        self.zs = vt.as_tensor(self.te) @ self.comps.T
        dev = self.zt.device
        self.train_t = torch.as_tensor(train, device=dev)
        self.test_t = torch.as_tensor(test, device=dev)


def fold_fits(data, spec):
    return [Fold(data, train, test) for train, test in folds(len(spec))]


def harness_reconstruction(fits, spec):
    rec = np.zeros(spec.shape)
    for f in fits:
        rec[f.test] = vt.ols_predict(f.zt, spec[f.train], f.zs).cpu().numpy()
    return rec


def mean_r(pred_by_fold, spec, fits):
    """Mean over folds and mel bins of the per-fold, per-bin Pearson r (the authors' summary); None when a
    prediction is constant, which leaves r undefined."""
    rs = np.array([vt.pearson_columns(p, spec[f.test]).cpu().numpy() for p, f in zip(pred_by_fold, fits)])
    return None if np.isnan(rs).any() else float(rs.mean())


def shift_null(fits, spec, rng, n_shifts):
    """Refitted shift null: n_shifts values of the mean r, each with the spectrogram circularly shifted against the
    features and the regression fitted again (the PCA depends on the features alone, so it is shared)."""
    import torch
    n, nb = spec.shape
    points = rng.choice(np.arange(int(n * 0.1), int(n * 0.9)), size=n_shifts)   # as the authors draw theirs
    out = np.empty(n_shifts)
    s_all = vt.as_tensor(spec)
    for c0 in range(0, n_shifts, SHIFT_CHUNK):
        pts = points[c0:c0 + SHIFT_CHUNK]
        shifted = torch.cat([torch.roll(s_all, -int(p), dims=0) for p in pts], dim=1)   # (n, nb * k)
        acc = torch.zeros(len(pts) * nb, dtype=torch.float64, device=s_all.device)
        for f in fits:
            pred = vt.ols_predict(f.zt, shifted[f.train_t], f.zs)
            acc += vt.pearson_columns(pred, shifted[f.test_t])
        out[c0:c0 + len(pts)] = (acc / len(fits)).reshape(len(pts), nb).mean(dim=1).cpu().numpy()
    return out


def input_controls(fits, spec, rng):
    """The model fitted on the real training fold, given noise, zeros or shuffled frames instead of the z-scored test
    features."""
    res = {}
    for kind in ("noise", "zero", "shuffled"):
        preds, spread = [], 0.0
        for f in fits:
            if kind == "noise":
                x = rng.standard_normal(f.te.shape)
            elif kind == "zero":
                x = np.zeros_like(f.te)
            else:
                x = f.te[rng.permutation(len(f.te))]
            p = vt.ols_predict(f.zt, spec[f.train], vt.as_tensor(x) @ f.comps.T)
            spread = max(spread, float(p.std(dim=0).max().item()))
            preds.append(p)
        res[kind] = {"mean_r": mean_r(preds, spec, fits), "max_prediction_sd": spread}
    return res


def as_text(labels):
    """The word labels as str. extract_features.py stores them as bytes (dtype S15), whose empty value b'' never
    equals "": read as bytes, every pause between words counted as a word (job modest_soccer_2dlr2ks9yx found 200
    segments per participant where the task has 100 words)."""
    return np.array([l.decode("ascii", errors="ignore") if isinstance(l, bytes) else str(l) for l in labels]).astype(str)


def words(labels):
    """(start, stop) of each run of frames with the same non-empty word label."""
    labels = as_text(labels)
    segs, i, n = [], 0, len(labels)
    while i < n:
        if labels[i] == "":
            i += 1
            continue
        j = i
        while j < n and labels[j] == labels[i]:
            j += 1
        segs.append((i, j))
        i = j
    return segs


def derangement(rng, k):
    while True:
        p = rng.permutation(k)
        if not (p == np.arange(k)).any():
            return p


def pairing(rec, spec, segs, rng):
    """Matched vs shuffled word pairing of the reconstruction, each pair cut to the shorter word."""
    perm = derangement(rng, len(segs))
    def score(partner):
        a, b = [], []
        for i, (s, e) in enumerate(segs):
            s2, e2 = segs[partner[i]]
            n = min(e - s, e2 - s2)
            a.append(rec[s:s + n]); b.append(spec[s2:s2 + n])
        r = vt.pearson_columns(np.concatenate(a), np.concatenate(b)).cpu().numpy()
        return float(np.nanmean(r))
    return {"matched_mean_r": score(np.arange(len(segs))), "shuffled_mean_r": score(perm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", default="0,1,2", help="seeds of the controls")
    ap.add_argument("--shifts", type=int, default=1000, help="refitted shift-null draws per seed and participant")
    ap.add_argument("--participants", default="", help="comma-separated ids such as sub-01 (smoke tests only)")
    ap.add_argument("--tag", default="e101")
    a = ap.parse_args()
    vt.require_cuda("run_e101")
    seeds = [int(s) for s in a.seeds.split(",")]

    features = data_root() / "verwoert2022" / "work" / "features"
    pts = sorted(p.name[:-len("_feat.npy")] for p in features.glob("sub-*_feat.npy"))
    if len(pts) != 10:
        raise SystemExit(f"{features} holds features for {len(pts)} participants, not 10: run setup.sh prepare E10.1")
    run_id = new_run_id(a.tag)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True)
    t0 = time.time()

    res_dir = run_authors(raw, features)
    lin = np.load(res_dir / "linearResults.npy")              # (10, folds, bins), participants in sub-01.. order
    ev = np.load(res_dir / "explainedVariance.npy")
    auth_null = np.load(res_dir / "randomResults.npy")        # (10, 1000, bins)
    chosen = [p for p in a.participants.split(",") if p] or pts

    per, harness = {}, []
    for k, pt in enumerate(pts):
        if pt not in chosen:
            continue
        spec = np.load(features / f"{pt}_spec.npy")
        data = np.load(features / f"{pt}_feat.npy")
        labels = np.load(features / f"{pt}_procWords.npy")[: len(spec)]
        rec = np.load(res_dir / f"{pt}_predicted_spec.npy")
        fits = fold_fits(data, spec)
        dev = float(np.max(np.abs(harness_reconstruction(fits, spec) - rec)) / np.std(spec))
        harness.append(dev)
        if dev > HARNESS_TOL:
            raise SystemExit(f"{pt}: the control harness differs from the authors' reconstruction by {dev:.3g} "
                             f"(tolerance {HARNESS_TOL}); no control is run on a harness that does not match")
        measured = float(lin[k].mean())
        segs = words(labels)
        if not 50 <= len(segs) <= 100:   # the task: 100 words, each on screen for 2 s with 1 s of rest between
            raise SystemExit(f"{pt}: {len(segs)} word segments, where the task has 100 words: the labels are misread")
        row = {"frames": int(len(spec)), "features": int(data.shape[1]), "words": len(segs),
               "mean_r": round(measured, 6), "fold_mean_r": [round(float(x), 6) for x in lin[k].mean(axis=1)],
               "fold_sd": round(float(lin[k].mean(axis=1).std()), 6),
               "explained_variance_50": round(float(ev[k].mean()), 6),
               "authors_control_no_refit": {"mean_r": round(float(auth_null[k].mean()), 6),
                                            "p95": round(float(np.percentile(auth_null[k].mean(axis=1), 95)), 6)},
               "seeds": {}}
        for seed in seeds:
            rng = np.random.default_rng([seed, k])
            null = shift_null(fits, spec, rng, a.shifts)
            row["seeds"][str(seed)] = {
                "shift_null": {"mean": round(float(null.mean()), 6), "sd": round(float(null.std()), 6),
                               "p95": round(float(np.percentile(null, 95)), 6), "max": round(float(null.max()), 6),
                               "p": round((1 + int((null >= measured - 1e-12).sum())) / (1 + len(null)), 6), "n": len(null)},
                "input": {k2: {"mean_r": None if v["mean_r"] is None else round(v["mean_r"], 6),
                               "max_prediction_sd": round(v["max_prediction_sd"], 6)}
                          for k2, v in input_controls(fits, spec, rng).items()},
                "word_pairing": {k2: round(v, 6) for k2, v in pairing(rec, spec, segs, rng).items()},
            }
        per[pt] = row
        s0 = row["seeds"][str(seeds[0])]
        print(f"{pt}: r {measured:.4f} | shift null {s0['shift_null']['mean']:.4f} (p {s0['shift_null']['p']}) | "
              f"noise {s0['input']['noise']['mean_r']} shuffled {s0['input']['shuffled']['mean_r']} | words matched "
              f"{s0['word_pairing']['matched_mean_r']:.4f} shuffled {s0['word_pairing']['shuffled_mean_r']:.4f} "
              f"[{time.time() - t0:.0f} s]", flush=True)

    rs = np.array([v["mean_r"] for v in per.values()])
    def across(f):
        vals = [f(v) for v in per.values()]
        return None if any(x is None for x in vals) else round(float(np.mean(vals)), 6)
    summary = {
        "participants": len(per),
        "mean_r": round(float(rs.mean()), 6), "sd_r_across_participants": round(float(rs.std(ddof=1)), 6) if len(rs) > 1 else None,
        "min_r": round(float(rs.min()), 6), "max_r": round(float(rs.max()), 6),
        "authors_control_no_refit_mean_r": across(lambda v: v["authors_control_no_refit"]["mean_r"]),
        "by_seed": {str(s): {
            "shift_null_mean": across(lambda v: v["seeds"][str(s)]["shift_null"]["mean"]),
            "participants_p_le_0.001": sum(v["seeds"][str(s)]["shift_null"]["p"] <= 1 / (1 + a.shifts) + 1e-12 for v in per.values()),
            "noise_mean_r": across(lambda v: v["seeds"][str(s)]["input"]["noise"]["mean_r"]),
            "shuffled_input_mean_r": across(lambda v: v["seeds"][str(s)]["input"]["shuffled"]["mean_r"]),
            "zero_input_mean_r": across(lambda v: v["seeds"][str(s)]["input"]["zero"]["mean_r"]),
            "words_matched_mean_r": across(lambda v: v["seeds"][str(s)]["word_pairing"]["matched_mean_r"]),
            "words_shuffled_mean_r": across(lambda v: v["seeds"][str(s)]["word_pairing"]["shuffled_mean_r"]),
        } for s in seeds},
    }
    path = write_record(FAMILY, METHOD, run_id, {
        "experiment": "E10.1",
        "dataset": "SingleWordProductionDutch-iBIDS (Verwoert et al. 2022), OSF nrgx6, the zip checked against OSF's sha256",
        "upstream": upstream_sha(), "patches": ["0001-reconstruction_minimal-PCA-and-regression-on-the-GPU.patch"],
        "pipeline": "the authors' extract_features.py (high-gamma 70-170 Hz envelope, 50 ms windows, 10 ms shift, "
                    "4 x 5 frames stacked either side) and reconstruction_minimal.py (z-score, PCA 50, linear "
                    "regression to a 23-bin log-mel spectrogram), the fit on the GPU (patches/0001)",
        "metric": "Pearson r between reconstructed and original log-mel spectrogram, per mel bin and fold, averaged "
                  "over 23 bins and 10 folds per participant",
        "split": "within participant, KFold(10, shuffle=False): 10 contiguous blocks of frames",
        "held_out_unit": "a contiguous tenth of one participant's recording",
        "deterministic": "the method has no random step (KFold without shuffling, SVD-based PCA, least squares): it "
                         "is run once; the seeds apply to the controls",
        "seeds": seeds, "shifts_per_seed": a.shifts, "harness_max_dev": max(harness),
        "criterion": "measured_only",
        "raw_dir": str(raw), "wall_secs": round(time.time() - t0),
        "summary": summary, "per_participant": per,
    })
    print(json.dumps(summary, indent=1))
    print(f"record: {path}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
