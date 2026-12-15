"""Read-only check of E4.3's recompute against upstream, for every seed directory of a run.

For each <run dir>/pct*_seed*/ with final_results.txt: the metric upstream printed, the one recomputed from
best_test_predictions.npz and target_embeddings.npz (run_megxl.balanced_topk) and their difference, and
run_megxl.provenance(): the epoch the npz was saved in, the epoch(s) whose logged test accuracies final_results.txt
prints, and the test counts of both. "within" is what run_megxl.check_provenance() decides: same epoch and same test
samples. There is no numeric tolerance on the difference (run_megxl docstring: upstream's evaluation is random).
Writes nothing; prints one JSON object per seed.

usage: python -m families.listening_meg.megxl_recompute_check <run dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

from families.listening_meg import run_megxl as rx


def check(out: Path) -> dict:
    up = rx.read_final_results(out / "final_results.txt").get(rx.METRIC)
    pred = np.load(out / "best_test_predictions.npz")
    emb = np.load(out / "target_embeddings.npz")["target_embeddings"]
    labels = pred["word_label"]
    mine = rx.balanced_topk(pred["predicted_embeddings"], labels, emb)
    prov = rx.provenance(out, labels)
    summary = rx.load_seed_summary(out)
    return {"seed_dir": out.name, "upstream_printed": up, "recomputed": round(mine, 6),
            "difference": None if up is None else round(mine - up, 6), **prov,
            "within": prov["npz_epoch"] is not None and prov["same_epoch"] and prov["same_test_samples"],
            "stored_summary": None if summary is None else {k: summary.get(k) for k in
                                                            (rx.METRIC, "recompute_minus_upstream")},
            "upstream_done": (out / rx.UPSTREAM_DONE).exists()}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    run = Path(argv[0])
    seeds = sorted(d for d in run.glob("pct*_seed*") if (d / "final_results.txt").exists())
    if not seeds:
        print(f"no seed directory with final_results.txt under {run}", file=sys.stderr)
        return 1
    for d in seeds:
        print(json.dumps(check(d)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
