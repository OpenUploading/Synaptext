"""Record of E5.6: Tang et al. 2023 secondary experiments (imagined speech, perceived movies, multi-speaker).

The share of 20 s windows whose BERTScore is significantly above the null, per subject and experiment, as Extended
Data Fig. 5 counts it, plus the imagined-speech identification of Fig. 3a / ED Fig. 2b. A CPU pass over what the
decode and evaluate stages saved (run_tang2023.py, run_decode.sh); no decoding, no model, no metric model.

Inputs per subject and scan ($R = $SYNAPTEXT_RUNS/semantic_fmri; one scan = one task):
  $R/results/<ID>/<experiment>/<task>.npz   run_decoder.py: decoded `words`, predicted `times`
  $R/scores/<ID>/<experiment>/<task>.npz    evaluate_predictions.py --null 200 --metrics BERT --references ...
                                            (patches 0003/0004 keep window_null_scores, story_null_scores, null_words)
  <work>/data_test/eval_segments.json       the scored span of each task

The scans (TASKS) and the references each was scored against (run_tang2023.REFERENCES):
  imagined_speech         alpha..echo, two repeats each (10 one-minute scans); every scan against all five
                          imagined-story transcripts. Its own story gives the share; all five give identification
                          and the mismatched-reference control.
  perceived_movie         laluna, partlycloudy, presto: the three clips with an audio-description reference (the paper
                          scores three movies; ds004510 has no sintel TextGrid). Each against its own description.
  perceived_multispeaker  attend-F, attend-M: each attention scan against both stories. The reference named attend-F
                          is taken as the female speaker's story and attend-M as the male's (the dataset's file
                          names; the transcripts do not say who speaks).

Per scan and reference (timepoints.py, E5.4's formulas; the grid and the null sequences are checked against the
decode there): per-window one-sided p = (1 + #{null >= observed}) / (1 + n_null) against that window's own nulls, BH
across the scan's windows, significant when q < 0.05. A window with no reference word scores 0 for the decode and for
every null, so it cannot be significant; such windows are counted (`windows_all_zero`).

Per subject and experiment (SPEC.md section 9c, fixed before any run):
  share           significant windows / windows, pooled over the experiment's scans (own reference)
  identification  imagined: per scan, the story score (mean window BERTScore) against each of the five transcripts;
                  correct when its own story scores highest. Candidate set 5, chance 1/5 (evaluation rule 6)
  multi-speaker   four cells: female story under attend-F (attended) and attend-M (unattended), male story under
                  attend-M (attended) and attend-F (unattended)
  also reported, no criterion: per-scan shares, the share with BH across the subject's pooled windows instead of
  per scan, story-level p and z per scan with BH across the experiment's scans, the mismatched-reference shares.
Added on 2026-12-28, not preregistered, no criterion:
  identification_null_relative  imagined: as identification, by the story z against each transcript (the story score
                  minus the mean of that transcript's 200 null scores, over their SD) instead of the raw score. The
                  null means differ by transcript, and the raw score contains them. A scan with a missing z (null SD 0)
                  is not ranked and not counted
Criterion (SPEC.md section 9d): each share within the published range across S1-S3 widened by 10 points on each
side (as E5.4); identification at least 9 of 10 scans. pipeline/published/targets.csv has no rows for these: each published
value is a range across subjects (the same reason as E5.4), so the record carries the range and its source.

Writes results/semantic_fmri/tang2023_secondary/<run_id>.json per subject (synaptext.records.write_record).

Usage (tang2023 env or core env; CPU):
  python -m families.semantic_fmri.secondary --subjects S2 [--experiments ...] [--score-dir DIR] [--result-dir DIR]
      [--work DIR] [--run-id ID] [--note TEXT ...] [--results-root DIR] [--smoke]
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
from families.semantic_fmri import timepoints as tp  # noqa: E402

FAMILY = "semantic_fmri"
METHOD = "tang2023_secondary"
SUBJECTS = ("S1", "S2", "S3")
ALPHA = rec.ALPHA
METRIC = "BERT"          # evaluate_predictions.py's name; the paper's time-point metric
METRIC_KEY = "bertscore"
STORIES = ("alpha", "bravo", "charlie", "delta", "echo")
TASKS = {
    "imagined_speech": [f"{s}_repeat-{r}" for s in STORIES for r in (1, 2)],
    "perceived_movie": ["laluna", "partlycloudy", "presto"],
    "perceived_multispeaker": ["attend-F", "attend-M"],
}
EXPERIMENTS = tuple(TASKS)
FEMALE, MALE = "attend-F", "attend-M"  # reference names: the female and the male speaker's story
CELLS = {  # multi-speaker cell -> (scan, reference)
    "female_attended": (FEMALE, FEMALE), "female_unattended": (MALE, FEMALE),
    "male_attended": (MALE, MALE), "male_unattended": (FEMALE, MALE),
}
SRC_5A = "Tang et al. 2023 Nat Neurosci 26:858, Extended Data Fig. 5a legend (range across S1-S3)"
SRC_5B = "Tang et al. 2023 Nat Neurosci 26:858, Extended Data Fig. 5b legend (range across S1-S3)"
SRC_ID = "Tang et al. 2023 Nat Neurosci 26:858, main text (imagined speech decoding) and Extended Data Fig. 2b legend"
# Published ranges in percent of windows (low, high), and the bench's band: 10 points either side, clamped to 0-100.
PUBLISHED = {
    ("imagined_speech", "share"): ((41, 74), SRC_5A),
    ("perceived_movie", "share"): ((21, 45), SRC_5A),
    ("perceived_multispeaker", "female_attended"): ((42, 68), SRC_5B),
    ("perceived_multispeaker", "female_unattended"): ((0, 1), SRC_5B),
    ("perceived_multispeaker", "male_attended"): ((63, 75), SRC_5B),
    ("perceived_multispeaker", "male_unattended"): ((0, 3), SRC_5B),
}
BAND_POINTS = 10
ID_PUBLISHED = (10, 10, SRC_ID)  # 100% top-1: all 10 scans of each subject
ID_MIN_CORRECT = 9                # the bench's tolerance: one miss


def band(published):
    lo, hi = published
    return max(0, lo - BAND_POINTS), min(100, hi + BAND_POINTS)


def own_reference(experiment, task):
    """The reference a scan's share is counted against: an imagined scan's story, otherwise the task itself."""
    return task.split("_")[0] if experiment == "imagined_speech" else task


def load_scan(score_npz):
    """(window scores, window nulls (n_null x windows), story score, story nulls) per reference, for METRIC."""
    z = np.load(score_npz, allow_pickle=True)
    ws, wn = z["window_scores"].item(), z["window_null_scores"].item()
    ss, sn = z["story_scores"].item(), z["story_null_scores"].item()
    n_null = int(z["n_null"])
    out = {}
    for (ref, mname), win in ws.items():
        if mname != METRIC:
            continue
        win, null = np.asarray(win, dtype=float), np.asarray(wn[(ref, mname)], dtype=float)
        story, story_null = float(ss[(ref, mname)]), np.asarray(sn[(ref, mname)], dtype=float)
        if null.shape != (n_null, win.size) or story_null.shape != (n_null,):
            raise ValueError(f"{score_npz} {ref}: null shapes {null.shape} / {story_null.shape}, n_null {n_null}")
        if not np.isclose(story, win.mean()):
            raise ValueError(f"{score_npz} {ref}: story score {story} is not the mean of its windows")
        out[ref] = (win, null, story, story_null)
    if not out:
        raise ValueError(f"{score_npz}: no {METRIC} scores")
    return out, n_null


def scan_reference(win, null, story, story_null):
    """Per-window significance (BH within the scan) and the story-level test of one scan against one reference."""
    sig = tp.window_significance(win, null)
    sd = float(story_null.std())
    sig.update({
        "windows_all_zero": int(np.sum((win == 0) & np.all(null == 0, axis=0))),
        "story": round(story, 6),
        "story_null_mean": round(float(story_null.mean()), 6),
        "story_null_sd": round(sd, 6),
        "story_z": round((story - float(story_null.mean())) / sd, 4) if sd > 0 else None,
        "story_p": round(float(rec.perm_p(story, story_null)), 6),
    })
    return sig


def pooled(entries):
    """Share pooled over scans: sum of significant windows / sum of windows."""
    n = sum(e["n_windows"] for e in entries)
    k = sum(e["n_q05"] for e in entries)
    return {"n_windows": n, "n_q05": k, "share_pct": round(100.0 * k / n, 2) if n else None}


def pooled_bh_share(pairs):
    """Sensitivity: BH across all windows of the given (window scores, nulls) pairs at once, share in percent."""
    p = np.concatenate([rec.perm_p(w, n) for w, n in pairs])
    return round(100.0 * float(np.mean(rec.bh(p) < ALPHA)), 2)


def top1(values, own):
    """(the transcript with the highest value, whether it is `own` and no other transcript ties with it)."""
    best = max(STORIES, key=lambda r: values[r])  # ties: the first in STORIES order
    return best, bool(best == own and sum(v == values[best] for v in values.values()) == 1)


def identification_null_relative(scans):
    """The imagined-speech identification by story z, beside the registered one by raw story score: {n_correct, the
    scans it is counted over, each scan's five z and top-1}. A scan without a z for every transcript gets no top-1."""
    rows = []
    for t, scan in scans.items():
        z = {r: scan["by_reference"][r]["story_z"] for r in STORIES}
        best, ok = (None, None) if any(v is None for v in z.values()) else top1(z, scan["own_reference"])
        rows.append({"scan": t, "story_z": z, "top1": best, "correct": ok})
    ranked = [r for r in rows if r["top1"] is not None]
    return {
        "preregistered": False,
        "similarity": "story z: (story score - mean) / SD over the scan's null sequences scored against the same "
                      "transcript",
        "candidate_set": len(STORIES), "chance": round(1 / len(STORIES), 4), "n_scans": len(rows),
        "n_scans_ranked": len(ranked), "n_correct": sum(r["correct"] for r in ranked), "scans": rows,
    }


def judged(value_pct, key):
    published, source = PUBLISHED[key]
    lo, hi = band(published)
    return {"measured_pct": value_pct, "published_range_pct": list(published), "source": source,
            "band_pct": [lo, hi], "within_criterion": value_pct is not None and lo <= value_pct <= hi}


def check_scan(score_npz, decode_npz, segment, own, data):
    """timepoints.summarise on the own reference: refuses unless the saved windows lie on upstream's grid of this
    segment and every null sequence segments like the decode (the nulls and the decode are shared by every reference);
    every other reference must have been scored on as many windows. Returns the grid."""
    _, grid, _ = tp.summarise(score_npz, decode_npz, segment, own)
    for ref, (win, *_rest) in data.items():
        if win.size != grid["n_windows"]:
            raise ValueError(f"{score_npz} {ref}: {win.size} windows, the grid has {grid['n_windows']}")
    return grid


def summarise_experiment(experiment, paths, segments):
    """Everything the record holds for one experiment of one subject. paths: task -> (score_npz, decode_npz)."""
    scans, raw, n_nulls = {}, {}, set()
    for task in TASKS[experiment]:
        score_npz, decode_npz = paths[task]
        data, n_null = load_scan(score_npz)
        n_nulls.add(n_null)
        own = own_reference(experiment, task)
        if own not in data:
            raise ValueError(f"{experiment}/{task}: not scored against its own reference {own}")
        need = STORIES if experiment == "imagined_speech" else ((FEMALE, MALE) if experiment ==
                                                                "perceived_multispeaker" else (own,))
        missing = [r for r in need if r not in data]
        if missing:
            raise ValueError(f"{experiment}/{task}: no {METRIC} scores against {missing}")
        grid = check_scan(score_npz, decode_npz, segments[task], own, data)
        scans[task] = {"own_reference": own, "windowing": grid,
                       "by_reference": {r: scan_reference(*data[r]) for r in need}}
        raw[task] = data
    if len(n_nulls) != 1:
        raise ValueError(f"{experiment}: scans differ in n_null {sorted(n_nulls)}")
    out = {"tasks": TASKS[experiment], "n_scans": len(scans), "n_null": n_nulls.pop(), "scans": scans}

    # story-level: BH across the experiment's scans (own reference)
    story_q = rec.bh([scans[t]["by_reference"][scans[t]["own_reference"]]["story_p"] for t in TASKS[experiment]])
    for t, q in zip(TASKS[experiment], story_q):
        scans[t]["story_q_fdr_across_scans"] = round(float(q), 6)

    if experiment == "perceived_multispeaker":
        cells = {}
        for cell, (scan, ref) in CELLS.items():
            e = scans[scan]["by_reference"][ref]
            cells[cell] = {"scan": scan, "reference": ref, "n_windows": e["n_windows"], "n_q05": e["n_q05"],
                           **judged(round(100.0 * e["frac_q05"], 2), (experiment, cell))}
        out["cells"] = cells
        out["attended_minus_unattended_story"] = {
            "female": round(scans[FEMALE]["by_reference"][FEMALE]["story"] - scans[MALE]["by_reference"][FEMALE]["story"], 6),
            "male": round(scans[MALE]["by_reference"][MALE]["story"] - scans[FEMALE]["by_reference"][MALE]["story"], 6),
        }
        return out

    own_entries = [scans[t]["by_reference"][scans[t]["own_reference"]] for t in TASKS[experiment]]
    share = pooled(own_entries)
    out["share"] = {**share, **judged(share["share_pct"], (experiment, "share"))}
    out["sensitivity"] = {
        "share_pct_bh_across_pooled_windows": pooled_bh_share(
            [raw[t][scans[t]["own_reference"]][:2] for t in TASKS[experiment]]),
        "mean_of_scan_shares_pct": round(100.0 * float(np.mean([e["frac_q05"] for e in own_entries])), 2),
    }
    if experiment == "imagined_speech":
        rows, correct = [], 0
        for t in TASKS[experiment]:
            sims = {r: scans[t]["by_reference"][r]["story"] for r in STORIES}
            best, ok = top1(sims, scans[t]["own_reference"])
            correct += ok
            rows.append({"scan": t, "story_similarity": sims, "top1": best, "correct": ok})
        lo = ID_MIN_CORRECT
        out["identification"] = {
            "similarity": "story score: mean window BERTScore between the scan's decode and each transcript",
            "candidate_set": len(STORIES), "chance": round(1 / len(STORIES), 4), "n_scans": len(rows),
            "n_correct": correct, "published_correct": ID_PUBLISHED[0], "published_of": ID_PUBLISHED[1],
            "source": ID_PUBLISHED[2], "criterion_min_correct": lo, "within_criterion": correct >= lo, "scans": rows,
        }
        out["identification_null_relative"] = identification_null_relative(scans)
        mism = [scans[t]["by_reference"][r] for t in TASKS[experiment] for r in STORIES
                if r != scans[t]["own_reference"]]
        out["mismatched_reference_control"] = {
            "what": "each scan's decode against the four other stories' transcripts, same nulls",
            **pooled(mism),
            "mean_story_z": round(float(np.mean([e["story_z"] for e in mism if e["story_z"] is not None])), 4),
            "matched_mean_story_z": round(float(np.mean([e["story_z"] for e in own_entries
                                                         if e["story_z"] is not None])), 4),
        }
    return out


def criteria(summary):
    """[(name, within)] of every judged item of one subject, in a fixed order."""
    out = []
    for exp, s in summary.items():
        if exp == "perceived_multispeaker":
            out += [(f"{exp}.{c}", s["cells"][c]["within_criterion"]) for c in CELLS]
        else:
            out.append((f"{exp}.share", s["share"]["within_criterion"]))
        if exp == "imagined_speech":
            out.append((f"{exp}.identification", s["identification"]["within_criterion"]))
    return out


def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    runs = Path(os.environ.get("SYNAPTEXT_RUNS", "/nonexistent")) / FAMILY
    ap.add_argument("--subjects", nargs="+", choices=SUBJECTS, default=list(SUBJECTS))
    ap.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    ap.add_argument("--score-dir", type=Path, default=runs / "scores", help="evaluate_predictions.py output root")
    ap.add_argument("--result-dir", type=Path, default=runs / "results", help="run_decoder.py output root")
    ap.add_argument("--models-dir", type=Path, default=runs / "models", help="fitted models, for their sha256")
    ap.add_argument("--work", type=Path, help="patched working copy (default $SEMDEC_WORK or "
                    "$SYNAPTEXT_ROOT/work/semantic-decoding), for data_test/eval_segments.json")
    ap.add_argument("--run-id", help="record run id (one subject only; default <UTC>-secondary-<id>)")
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
    absent = [t for e in a.experiments for t in TASKS[e] if t not in segments]
    if absent:
        raise SystemExit(f"no eval_segments.json entry for {absent}")
    paths = {s: {e: {t: (a.score_dir / s / e / f"{t}.npz", a.result_dir / s / e / f"{t}.npz") for t in TASKS[e]}
                 for e in a.experiments} for s in a.subjects}
    missing = [str(p) for s in paths.values() for e in s.values() for pair in e.values() for p in pair
               if not p.is_file()]
    if missing:
        raise SystemExit("missing saved outputs (run E5.6's decode and evaluate first):\n  " + "\n  ".join(missing))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for s in a.subjects:
        summary = {e: summarise_experiment(e, paths[s][e], segments) for e in a.experiments}
        models = {}
        for m in ["word_rate_model_speech", "word_rate_model_auditory", "encoding_model_perceived"] + (
                ["encoding_model_imagined"] if "imagined_speech" in a.experiments else []):
            f = a.models_dir / s / f"{m}.npz"
            models[m] = {"file": str(f), "sha256": rec.sha256_of(f)} if f.is_file() else None
        judged_items = criteria(summary)
        payload = {
            "dataset": "Tang et al. 2023: OpenNeuro ds004510 test responses and TextGrids (pipeline/datasets/tang2023.toml)",
            "upstream": [l for l in (REPO / "families" / FAMILY / "upstream.lock").read_text().split() if "@" in l][0],
            "patches": rec.change_names(),
            "split_units": {"scan": "every scored scan is a test scan; no test story or imagined segment is among the "
                                    "82 training stories (run_decoder.py asserts the task is not a training story)",
                            "window": "20 s windows centred on every second of the scored span (heavily overlapping)"},
            "n_participants": 1,
            "subjects": [s],
            "metric": "share of 20 s windows whose BERTScore (recall, roberta-large, IDF, not rescaled) is above that "
                      "window's own null scores: one-sided permutation p with +1, BH q < 0.05 across the scan's "
                      "windows; pooled over the experiment's scans",
            "n_null": sorted({v["n_null"] for v in summary.values()}),
            s: summary,
            "criteria": [{"item": n, "within_criterion": w} for n, w in judged_items],
            # Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
            "criterion": f"EXPERIMENTS.md E5.6: each share within its published range across S1-S3 widened by "
                         f"{BAND_POINTS} points on each side; imagined identification at least {ID_MIN_CORRECT} of 10",
            "comparison": [],
            "comparison_note": "no rows in published/targets.csv: each published value is a range across S1-S3; the "
                               "ranges, their sources and the bands are in this record",
            "controls": {
                "null": "200 null sequences per scan from the same language model with the decode's word times and "
                        "random likelihoods (no brain data): the permutation null and the LM-only baseline",
                "mismatched_reference": "imagined: the four other stories' transcripts (identification, "
                                        "mismatched_reference_control); multi-speaker: the unattended story",
            },
            "models": models,
            "recomputed_from": {t: {"scores_sha256": rec.sha256_of(sc), "decode_sha256": rec.sha256_of(dc)}
                                for e in paths[s].values() for t, (sc, dc) in e.items()},
            "compute": "CPU pass over saved decodes and scores; no decoding, no model fit, no metric model",
            "record_commit": records.bench_commit(),
        }
        if a.note:
            payload["notes"] = list(a.note)
        if a.smoke:
            payload["label"] = "SMOKE RUN - not a result"
        run_id = (a.run_id or f"{stamp}-secondary-{s.lower()}") + ("-smoke" if a.smoke else "")
        out = records.write_record(FAMILY, METHOD, run_id, payload, root=a.results_root)
        print(out)
        brief = {e: (v["cells"] if e == "perceived_multispeaker" else v["share"]) for e, v in summary.items()}
        print(json.dumps({"subject": s, "criteria": dict(judged_items),
                          "measured_pct": {e: ({c: x["measured_pct"] for c, x in b.items()}
                                               if e == "perceived_multispeaker" else b["measured_pct"])
                                           for e, b in brief.items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
