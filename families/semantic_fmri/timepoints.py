"""Entry point of E5.4 (its `module` in pipeline/experiments.toml): Tang et al. 2023 time-point significance.

The share of 20 s windows whose BERTScore is significantly above the null (ED Fig. 5a: 72-82% for perceived speech),
recomputed from a saved decode and its scores (E5.2's, E5.3's, or the uncontrolled decode that E5.5's S1 job made on
E5.6's models). No decoding, no model fit, no metric model: CPU only, numpy only. Nothing on disk says which
experiment's models made a decode, so the caller names it (--source-experiment, required; recorded as
`source_experiment`), next to the sha256 of the files read (`recomputed_from`).

Inputs per subject (decode / evaluate stages of run_tang2023.py, $R = $SYNAPTEXT_RUNS/semantic_fmri):
  $R/results/<ID>/<experiment>/<task>.npz   run_decoder.py: decoded `words` and their predicted `times`
  $R/scores/<ID>/<experiment>/<task>.npz    evaluate_predictions.py --null 200 (patches 0003/0004): window_scores,
                                            window_null_scores (n_null x windows), null_words, n_null
  <work>/data_test/eval_segments.json       the scored span of the task ([10, 592] s for wheretheressmoke)

Windowing, as upstream's utils_eval.windows / segment_data (HuthLab/semantic-decoding@6b25dd5, config.WINDOW = 20):
a window of 20 s centred on every whole second c with start + 10 <= c <= end - 10 (the bounds truncated to int),
covering [c - 10, c + 10); a word belongs to a window when its time t satisfies c - 10 <= t < c + 10. wheretheressmoke
gives 563 windows. This module rebuilds that grid and segments the saved decoded words and every saved null sequence
with it (null sequences share the decode's predicted times: generate_null(pred_times, ...)). The recompute refuses
unless the grid has exactly as many windows as the saved scores and every null sequence puts as many words in each
window as the decode does, so the saved window scores are known to be on this grid.

Significance per window, one-sided against that window's own n_null null scores (the paper: nonparametric test
against 200 null sequences, FDR-corrected):
  p_w = (1 + #{null_w >= observed_w}) / (1 + n_null)   (record_tang2023.perm_p; floor 1/201 with 200 nulls)
  q   = Benjamini-Hochberg across the windows of the story (record_tang2023.bh)
  share = mean(q < 0.05). Also reported: share with raw p < 0.05, mean percentile rank (share of nulls strictly
  below the observed score, averaged over windows) and the same shares for the other three metrics (WER on the
  repo's similarity scale 1 - WER, so higher is better for all four); and, to show why a share is what it is, the
  smallest q, the number of windows at the p floor 1/(1 + n_null), and the share of windows whose score ties one
  of their own nulls.
These are the same formulas record_tang2023.py applies to the E5.2/E5.3 record (frac_windows_q05), imported from it,
so the BERTScore share here must equal that record's frac_windows_bertscore_q05 for the same score file.

Criterion (SPEC.md section 8): the BERTScore share within 62-92% (72-82% published, 10 points either side).
pipeline/published/targets.csv has no row for it: the paper's value is a range across S1-S3, not a per-subject number. Its
source is ED Fig. 5a, read from the paper's full text on 2026-12-10 (SPEC.md section 4a).

Writes results/semantic_fmri/tang2023_timepoints/<run_id>.json per subject (synaptext.records.write_record).

Usage (tang2023 env or core env; CPU):
  synaptext run E5.4 -- --subjects S1 --source-experiment E5.2
  python -m families.semantic_fmri.timepoints --subjects S1 --source-experiment E5.2 [--score-dir DIR]
      [--result-dir DIR] [--work DIR] [--run-id ID] [--note TEXT ...] [--results-root DIR] [--smoke]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from synaptext import records  # noqa: E402
from families.semantic_fmri import record_tang2023 as rec  # noqa: E402

FAMILY = "semantic_fmri"
METHOD = "tang2023_timepoints"
SUBJECTS = ("S1", "S2", "S3")
SOURCES = ("E5.2", "E5.3", "E5.6")  # experiments whose models a decode read here can come from
WINDOW = 20  # seconds, upstream decoding/config.py WINDOW
ALPHA = rec.ALPHA
HEADLINE = "BERT"  # the paper's time-point metric
CRITERION = (0.62, 0.92)  # SPEC.md section 8: 72-82% published, 10 points either side


def windows(start_time, end_time, duration=WINDOW, step=1):
    """(start, end) of every window, exactly as upstream utils_eval.windows: centres on whole seconds."""
    start_time, end_time = int(start_time), int(end_time)
    half = int(duration / 2)
    return [(c - half, c + half) for c in range(start_time + half, end_time - half + 1) if c % step == 0]


def segment_data(data, times, cutoffs):
    """Items of `data` whose time falls in [start, end) of each window, exactly as upstream utils_eval.segment_data."""
    return [[x for t, x in zip(times, data) if t >= start and t < end] for start, end in cutoffs]


def window_counts(times, cutoffs):
    """Number of time stamps in each [start, end) window (the shape segment_data gives, without the items)."""
    t = np.asarray(times, dtype=float)
    return np.array([int(np.sum((t >= s) & (t < e))) for s, e in cutoffs])


def check_grid(cutoffs, pred_words, pred_times, null_words, n_scored):
    """Refuse (ValueError) unless the saved window scores can be on this grid: as many windows as scored, the decode
    has one time per word, and every null sequence puts as many words in each window as the decode. Returns the
    decode's per-window word counts."""
    if len(cutoffs) != n_scored:
        raise ValueError(f"the window grid has {len(cutoffs)} windows, the saved scores {n_scored}")
    if len(pred_words) != len(pred_times):
        raise ValueError(f"decode: {len(pred_words)} words but {len(pred_times)} times")
    counts = np.array([len(w) for w in segment_data(pred_words, pred_times, cutoffs)])
    for i, words in enumerate(null_words):
        if len(words) != len(pred_times):
            raise ValueError(f"null sequence {i}: {len(words)} words but the decode has {len(pred_times)} times")
        c = np.array([len(w) for w in segment_data(list(words), pred_times, cutoffs)])
        if not np.array_equal(c, counts):
            raise ValueError(f"null sequence {i} segments differently from the decode")
    return counts


def window_significance(observed, null):
    """Per-window one-sided test against each window's own nulls (null: n_null x windows), BH across windows."""
    observed, null = np.asarray(observed, dtype=float), np.asarray(null, dtype=float)
    if null.ndim != 2 or null.shape[1] != observed.size:
        raise ValueError(f"null scores {null.shape} do not match {observed.size} windows")
    p = rec.perm_p(observed, null)
    q = rec.bh(p)
    floor = 1.0 / (1 + null.shape[0])  # the smallest p a window can get: higher than every one of its nulls
    return {
        "n_windows": int(observed.size),
        "n_null": int(null.shape[0]),
        "frac_q05": round(float(np.mean(q < ALPHA)), 4),
        "n_q05": int(np.sum(q < ALPHA)),
        "frac_p05": round(float(np.mean(p < ALPHA)), 4),
        "mean_percentile_rank": round(float(np.mean(np.mean(null < observed, axis=0))), 4),
        "min_p": round(float(p.min()), 6),
        # Why a share is what it is: BH passes a window only when some k windows have p < ALPHA * k / n_windows. With
        # 563 windows and 200 nulls that is, for example, 57 windows at the floor 1/201, or 113 with p <= 2/201. A
        # window whose score equals one of its nulls' (frequent for word-count metrics on few words) cannot reach
        # the floor.
        "min_q": round(float(q.min()), 6),
        "n_p_floor": int(np.sum(np.isclose(p, floor))),
        "frac_tied_with_a_null": round(float(np.mean(np.any(null == observed, axis=0))), 4),
    }


def summarise(score_npz, decode_npz, segment, reference):
    """Time-point significance of one subject from its saved score and decode files. segment = [start, end] s."""
    z = np.load(score_npz, allow_pickle=True)
    window_scores = z["window_scores"].item()
    window_null = z["window_null_scores"].item()
    n_null = int(z["n_null"])
    null_words = list(z["null_words"])
    d = np.load(decode_npz)
    pred_words, pred_times = list(d["words"]), np.asarray(d["times"], dtype=float)
    if len(null_words) != n_null:
        raise ValueError(f"{len(null_words)} saved null sequences, n_null {n_null}")
    cutoffs = windows(*segment, WINDOW)
    n_scored = len(np.asarray(window_scores[(reference, HEADLINE)]))
    counts = check_grid(cutoffs, pred_words, pred_times, null_words, n_scored)
    per_metric = {}
    for mname, key in rec.METRICS.items():
        k = (reference, mname)
        if k not in window_scores:
            continue
        per_metric[key] = window_significance(window_scores[k], window_null[k])
        if per_metric[key]["n_null"] != n_null:
            raise ValueError(f"{mname}: {per_metric[key]['n_null']} null rows, n_null {n_null}")
    grid = {"window_s": WINDOW, "segment_s": [float(segment[0]), float(segment[1])], "n_windows": len(cutoffs),
            "first": list(cutoffs[0]), "last": list(cutoffs[-1]),
            "decoded_words_scored": int(np.sum((pred_times >= cutoffs[0][0]) & (pred_times < cutoffs[-1][1]))),
            "empty_decoded_windows": int(np.sum(counts == 0))}
    return per_metric, grid, n_null


def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    runs = Path(os.environ.get("SYNAPTEXT_RUNS", "/nonexistent")) / FAMILY
    ap.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=list(SUBJECTS))
    ap.add_argument("--source-experiment", required=True, choices=SOURCES,
                    help="the experiment whose models made the decode read here (no default: nothing on disk says it)")
    ap.add_argument("--experiment", default="perceived_speech")
    ap.add_argument("--task", default="wheretheressmoke")
    ap.add_argument("--score-dir", type=Path, default=runs / "scores", help="evaluate_predictions.py output root")
    ap.add_argument("--result-dir", type=Path, default=runs / "results", help="run_decoder.py output root")
    ap.add_argument("--work", type=Path, help="patched working copy (default $SEMDEC_WORK or "
                    "$SYNAPTEXT_ROOT/work/semantic-decoding), for data_test/eval_segments.json")
    ap.add_argument("--run-id", help="record run id (one subject only; default <UTC>-timepoints-<id>)")
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--note", action="append", default=[], help="provenance note kept verbatim (repeatable)")
    ap.add_argument("--smoke", action="store_true", help="write <run_id>-smoke.json, which synaptext report ignores")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.run_id and len(a.subjects) > 1:
        raise SystemExit("--run-id names one record: give one subject")
    work = a.work or Path(os.environ.get("SEMDEC_WORK",
                                         Path(os.environ.get("SYNAPTEXT_ROOT", "/nonexistent")) / "work/semantic-decoding"))
    segments = json.loads((work / "data_test" / "eval_segments.json").read_text())
    if a.task not in segments:
        raise SystemExit(f"{a.task} has no entry in eval_segments.json")
    paths = {s: (a.score_dir / s / a.experiment / f"{a.task}.npz", a.result_dir / s / a.experiment / f"{a.task}.npz")
             for s in a.subjects}
    missing = [str(p) for pair in paths.values() for p in pair if not p.is_file()]
    if missing:
        raise SystemExit(f"missing saved outputs (run {a.source_experiment}'s decode and evaluate first):\n  "
                         + "\n  ".join(missing))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for s in a.subjects:
        score_npz, decode_npz = paths[s]
        per_metric, grid, n_null = summarise(score_npz, decode_npz, segments[a.task], a.task)
        frac = per_metric["bertscore"]["frac_q05"]
        within = CRITERION[0] <= frac <= CRITERION[1]
        payload = {
            "dataset": "Tang et al. 2023: OpenNeuro ds004510 test responses and TextGrids (pipeline/datasets/tang2023.toml)",
            "upstream": [l for l in (REPO / "families" / FAMILY / "upstream.lock").read_text().split() if "@" in l][0],
            "patches": rec.change_names(),
            "source_experiment": a.source_experiment,
            "split_units": {"story": f"{a.experiment}/{a.task} held out (not among the 82 training stories)",
                            "window": "20 s windows centred on every second of the scored span (heavily overlapping)"},
            "n_participants": 1,
            "subjects": [s],
            "metric": "share of 20 s windows whose BERTScore (recall, roberta-large, IDF, not rescaled) is above that "
                      "window's own null scores: one-sided permutation p with +1, BH q < 0.05 across the windows",
            "n_null": n_null,
            "windowing": grid,
            s: per_metric,
            "frac_windows_bertscore_q05": frac,
            # Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then), less the clause
            # "not yet checked against the PDF" that the records written before 2026-12-28 end with.
            "criterion": f"BERTScore share within {CRITERION[0]:.0%}-{CRITERION[1]:.0%} (EXPERIMENTS.md E5.4; "
                         "72-82% published, ED Fig. 5a)",
            "within_criterion": within,
            "comparison": [],
            "comparison_note": "no row in published/targets.csv: the published value is a range across S1-S3",
            "recomputed_from": {"scores_file": str(score_npz), "scores_sha256": rec.sha256_of(score_npz),
                                "decode_file": str(decode_npz), "decode_sha256": rec.sha256_of(decode_npz)},
            "compute": "CPU recompute from saved outputs; no decoding, no model fit, no metric model",
            "record_commit": records.bench_commit(),
        }
        if a.note:
            payload["notes"] = list(a.note)
        if a.smoke:
            payload["label"] = "SMOKE RUN - not a result"
        run_id = (a.run_id or f"{stamp}-timepoints-{s.lower()}") + ("-smoke" if a.smoke else "")
        out = records.write_record(FAMILY, METHOD, run_id, payload, root=a.results_root)
        print(out)
        print(json.dumps({"subject": s, "n_windows": grid["n_windows"], "frac_windows_bertscore_q05": frac,
                          "within_criterion": within,
                          "other_metrics_frac_q05": {k: m["frac_q05"] for k, m in per_metric.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
