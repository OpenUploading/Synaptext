"""E4.5, MEG-XL side (docs/experiments.md "E4.5 controls"): the controls of E4.3's word retrieval on LibriBrain,
re-scored from the predictions E4.3's three 100% seeds saved (no model, no GPU, no retraining).

Upstream (neural-processing-lab/MEG-XL, `compute_balanced_top_k_accuracy_with_retrieval_set`) scores a test word
sample by the cosine similarity of its predicted T5 embedding to the embeddings of the N most frequent words of the
vocabulary, over the samples whose word is one of those N; a hit is the true word among the 10 most similar, and the
balanced score averages the hit rate over the words present. E4.3's metric is N = 50 (chance 10 / 50 = 20%).
run_megxl.balanced_topk is that function; each seed's best_test_predictions.npz, target_embeddings.npz and
best_test_random_noise_predictions.npz (upstream's random-noise test: the best checkpoint evaluated with the MEG
replaced by noise matched per sample and channel) are what E4.3 measured from.

What E4.5 defines on this side, and how it is measured here, per seed:
  shuffled word labels   the test words permuted across the test samples of the retrieval set, predictions fixed,
                         N_PERM times, at every N (E4.3's record holds 1,000 at N = 50 from its own generators; these
                         are drawn again, from one generator per seed, np.random.default_rng([4500, seed])).
  noise input            upstream's random-noise predictions, scored at every N.
  candidate-set size     N = 20, 100, 250 and E4.3's 50: the N most frequent words, as upstream defines the set (no
                         random draws); chance 10 / N. Balanced and plain top-10, the samples and words each N keeps.
Criterion (docs/experiments.md, fixed before E4.3 ran): shuffled MEG-XL lands at 20% +- 2 points, i.e. at N = 50 the mean
of each seed's label-permutation null is within [18%, 22%]. Noise input and the other sizes are reported, without a
criterion of their own.
Checks: the N = 50 score recomputed here must equal E4.3's recorded value for that seed exactly (same npz, same
function), and the run directory must be E4.3's recorded run.

    python -m families.listening_meg.run_e45_megxl --e43-run <E4.3 run dir> [--run-id <id>]
writes results/listening_meg/megxl_word_retrieval_controls/<run id>.json. On Azure ML: azure_e45_megxl.sh, with
E4.3's run state (state folder megxl) mounted read-only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from synaptext.paths import REPO
from synaptext.records import new_run_id, write_record
from families.listening_meg import run_megxl as rx

FAMILY = rx.FAMILY
METHOD = "megxl_word_retrieval_controls"
E43_RECORD = "results/listening_meg/megxl_word_retrieval/20261208T233757Z-megxl.json"
SIZES = [20, 50, 100, 250]
N_PERM = 1000
K = rx.K
CRITERION_N = rx.RETRIEVAL          # 50, E4.3's set
BAND = (0.18, 0.22)
# Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
CRITERION = ("shuffled MEG-XL lands at 20% +- 2 points (EXPERIMENTS.md E4.5, MEG-XL side): at N = 50, the mean of "
             "each seed's word-label permutation null (balanced top-10, chance 20%) within [18%, 22%]")

# How this side differs from E4.3's setup (also in pipeline/experiments.toml E4.5, setup_differences).
SETUP_DIFFERENCES = [
    "re-scored from E4.3's saved best-epoch test predictions; upstream's evaluation passes are random (dropout "
    "active in eval), so these are the predictions of one such pass, the one E4.3 measured",
    "label permutations drawn again here (1,000 per seed and size, generator [4500, seed]); E4.3's record holds "
    "its own 1,000 at N = 50",
    "N = 20 and 100 use upstream's retrieval-set definition (the N most frequent words), of which upstream "
    "prints 50 and 250 only",
]


def top_sets(pred: np.ndarray, vocab_emb: np.ndarray, size: int, k: int = K) -> np.ndarray:
    """The k most cosine-similar of the `size` most frequent words, per prediction, as run_megxl.balanced_topk ranks
    them (stable argsort of the negated similarity)."""
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    vn = vocab_emb[:size] / np.maximum(np.linalg.norm(vocab_emb[:size], axis=1, keepdims=True), 1e-12)
    return np.argsort(-(pn @ vn.T), axis=1, kind="stable")[:, :min(k, size)]


def balanced(top: np.ndarray, y: np.ndarray) -> float:
    """Hit rate per word, averaged over the words present (run_megxl.balanced_topk on precomputed top sets)."""
    hit = (top == y[:, None]).any(1)
    return float(np.mean([hit[y == c].mean() for c in np.unique(y)])) if len(y) else 0.0


def size_scores(pred, labels, vocab_emb, size, n_perm, rng, k=K) -> dict:
    """Balanced and plain top-k at one candidate-set size, with the word-label permutation null (labels permuted
    across the kept samples; the top sets do not depend on the labels, so they are ranked once)."""
    keep = labels < size
    y = labels[keep]
    top = top_sets(pred[keep], vocab_emb, size, k)
    obs = balanced(top, y)
    null = np.array([balanced(top, rng.permutation(y)) for _ in range(n_perm)])
    return {"N": size, "k": k, "chance": min(1.0, k / size), "n_samples": int(keep.sum()),
            "n_words_present": int(len(np.unique(y))), f"balanced_top{k}": obs,
            f"top{k}": float((top == y[:, None]).any(1).mean()) if len(y) else 0.0,
            "label_permutation_null": {"n": n_perm, "mean": float(null.mean()), "sd": float(null.std()),
                                       "max": float(null.max()), "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))}}


def noise_scores(pred, labels, vocab_emb, size, k=K) -> dict:
    keep = labels < size
    top = top_sets(pred[keep], vocab_emb, size, k)
    return {"N": size, "n_samples": int(keep.sum()), f"balanced_top{k}": balanced(top, labels[keep]),
            "chance": min(1.0, k / size)}


def seed_scores(out: Path, seed: int, sizes=SIZES, n_perm=N_PERM) -> dict:
    pred = np.load(out / "best_test_predictions.npz")
    emb = np.load(out / "target_embeddings.npz")["target_embeddings"]
    labels, p = pred["word_label"], pred["predicted_embeddings"]
    rng = np.random.default_rng([4500, seed])
    s = {"seed_dir": out.name, "n_test_words": int(len(labels)),
         "sizes": [size_scores(p, labels, emb, n, n_perm, rng) for n in sizes],
         "upstream_function_n50": rx.balanced_topk(p, labels, emb, CRITERION_N, K)}
    nz = out / "best_test_random_noise_predictions.npz"
    if not nz.exists():
        raise SystemExit(f"{nz} is missing: E4.3 ran upstream's random-noise test for every seed")
    z = np.load(nz)
    s["noise_input"] = [noise_scores(z["predicted_embeddings"], z["word_label"], emb, n) for n in sizes]
    return s


def check_against_e43(seeds: dict, rec: dict) -> None:
    """Each seed's N = 50 score, from this module and from run_megxl's function, equals E4.3's recorded value."""
    for key, s in seeds.items():
        want = rec["per_run"][key][rx.METRIC]
        got = next(e for e in s["sizes"] if e["N"] == CRITERION_N)[f"balanced_top{K}"]
        if got != want or s["upstream_function_n50"] != want:
            raise SystemExit(f"{key}: N = 50 re-scored {got} (run_megxl {s['upstream_function_n50']}), E4.3's record "
                             f"{want}")


def summarise(seeds: dict, sizes=SIZES) -> dict:
    """Per size: the mean and SD over seeds of each score, and the criterion on the N = 50 null means."""
    def at(s, n, part="sizes"):
        return next(e for e in s[part] if e["N"] == n)
    table = []
    for n in sizes:
        obs = [at(s, n)[f"balanced_top{K}"] for s in seeds.values()]
        nul = [at(s, n)["label_permutation_null"]["mean"] for s in seeds.values()]
        noi = [at(s, n, "noise_input")[f"balanced_top{K}"] for s in seeds.values()]
        table.append({"N": n, "chance": min(1.0, K / n), "n_seeds": len(obs),
                      f"balanced_top{K}_mean": float(np.mean(obs)), f"balanced_top{K}_sd": float(np.std(obs, ddof=1)),
                      "label_permutation_null_mean": float(np.mean(nul)),
                      "label_permutation_null_p_max": max(at(s, n)["label_permutation_null"]["p"]
                                                          for s in seeds.values()),
                      "noise_input_mean": float(np.mean(noi)),
                      "n_samples": sorted({at(s, n)["n_samples"] for s in seeds.values()}),
                      "n_words_present": sorted({at(s, n)["n_words_present"] for s in seeds.values()})})
    crit = {k: at(s, CRITERION_N)["label_permutation_null"]["mean"] for k, s in seeds.items()}
    return {"criterion": CRITERION, "criterion_band": list(BAND), "criterion_values": crit,
            "passed": all(BAND[0] <= v <= BAND[1] for v in crit.values()), "sizes": table}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e43-run", required=True, help="E4.3's run directory (holds pct1_seed<s>/)")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args(argv)
    rec = json.loads((REPO / E43_RECORD).read_text())
    run = Path(args.e43_run)
    if run.name != rec["run_id"]:
        raise SystemExit(f"{run} is not E4.3's recorded run {rec['run_id']}")
    keys = [rx.seed_key(1.0, s) for s in rec["seeds"]]
    if sorted(keys) != sorted(rec["per_run"]):
        raise SystemExit(f"E4.3's record has runs {sorted(rec['per_run'])}, expected the 100% seeds {keys}")
    seeds = {}
    for key, seed in zip(keys, rec["seeds"]):
        seeds[key] = seed_scores(run / key, seed, SIZES, N_PERM)
        n50 = next(e for e in seeds[key]["sizes"] if e["N"] == CRITERION_N)
        print(f"[e45-megxl] {key}: N=50 balanced top-10 {n50['balanced_top10']:.4f}, null mean "
              f"{n50['label_permutation_null']['mean']:.4f}", flush=True)
    check_against_e43(seeds, rec)
    body = summarise(seeds)
    run_id = args.run_id or new_run_id("megxl-controls")
    path = write_record(FAMILY, METHOD, run_id, {
        "experiment": "E4.5", "side": "MEG-XL",
        "dataset": rec["dataset"], "upstream": rec["upstream"], "models": rec["models"],
        "checkpoint": rec["checkpoint"],
        "e43": {"record": E43_RECORD, "run_id": rec["run_id"], "bench_commit": rec["bench_commit"],
                "seeds": rec["seeds"], "train_pct": rec["train_pct"]},
        "metric": f"balanced top-{K} among the N most frequent words (upstream "
                  "compute_balanced_top_k_accuracy_with_retrieval_set, run_megxl.balanced_topk), from E4.3's saved "
                  "best-epoch test predictions",
        "split_units": rec["split_units"], "n_participants": rec["n_participants"], "subjects": rec["subjects"],
        "candidate_sets": {"sizes": SIZES, "how": "the N most frequent words of the vocabulary, as upstream; the "
                                                  "samples whose word is among them", "n_perm": N_PERM},
        "upstream_evaluation_note": rec.get("upstream_evaluation_note"),
        "setup_differences": SETUP_DIFFERENCES,
        **body,
        "per_seed": seeds,
        "comparison": [],
        # Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
        "comparison_note": "E4.5 has no published values: its criterion is a control (EXPERIMENTS.md E4.5).",
        "not_in_this_record": "a MEG-XL training with shuffled word labels (needs retraining; not run); the "
                              "brainmagick side (results/listening_meg/brainmagick_gwilliams_controls/)",
        "device": "cpu (re-scoring of saved predictions)",
        "e43_run_dir": str(run),
    })
    print(json.dumps({k: body[k] for k in ("criterion_values", "passed")}, indent=1))
    print(f"record: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
