"""Run record of a Tang et al. 2023 decoding run (E5.2/E5.3; the windows also give E5.4), from the score files.

Reads <score_dir>/<subject>/<experiment>/<task>.npz as the patched evaluate_predictions.py writes it (patch 0003
keeps window_null_scores, story_null_scores, null_words and n_null) and writes
results/semantic_fmri/tang2023_decoder_<subject>/<run_id>.json with synaptext.records.write_record. Per metric:
  - the story score (mean over the 20 s windows) and the mean / sd of the n_null null story scores. WER is turned
    from the repo's similarity (1 - WER) into Table 1's error rate; everything else is reported as computed;
  - a one-sided permutation p, (1 + #{null >= observed}) / (1 + n_null), on the similarity scale (1 - WER for WER),
    and Benjamini-Hochberg q across the four metrics (Table 1: q(FDR) < 0.05 for every metric);
  - per window: p against that window's own null scores, BH q across the windows, and the share of windows with
    q < 0.05 (E5.4 uses BERTScore: 72-82% in ED Fig. 5a). The share with raw p < 0.05 is reported too.
Then the comparison rows against pipeline/published/targets.csv (synaptext.targets.compare) and whether the run meets the
docs/experiments.md criteria (the record's "meets_criterion"; records written before 2026-12-10 hold it under OLD_KEY,
and meets_criterion() reads both): every metric above its null with q < 0.05, each within 0.02 of Table 1 (BERTScore 0.01),
and the null means within the same tolerances. compare() takes these from the registry, as `synaptext report` does:
the experiment's tolerance_points 2.0 and the BERTScore rows' own 1.0 in targets.csv.

Usage (tang2023 env, after evaluate_predictions.py --null 200):
    python record_tang2023.py --subject S1 --run-id <id> --decode-run-dir <dir> --evaluate-run-dir <dir>
    [--score-dir DIR] [--results-root DIR] [--note TEXT ...] [--smoke]
--smoke writes <run_id>-smoke.json, which `synaptext report` ignores. Each --note is kept verbatim in "notes" (provenance
that the run dirs do not show). bench_commit / record_commit are the launch commit (synaptext.records.bench_commit():
under `synaptext run`, the job's job.json commit for SYNAPTEXT_JOB_ID; otherwise the checkout's commit when this module was
first imported); the decode and evaluate commits are in decode_run / evaluate_run (their run_info "bench" lines).
scores_sha256 pins the score file.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from synaptext import records, targets  # noqa: E402

FAMILY = "semantic_fmri"
METRICS = {"WER": "wer", "BLEU": "bleu1", "METEOR": "meteor", "BERT": "bertscore"}  # repo name -> metric key
ALPHA = 0.05


def patch_series(path):
    """Patch names from a quilt-style series file: first field of each line, skipping blanks and # comments."""
    names = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.append(line.split()[0])
    return names


def change_names():
    """Our changes to the upstream, by the names the records give them: the patches of patches/series where this tree
    holds that series (the development repository), else the edit files of edits/series under the name of the patch
    each stands for (the public release, which holds the edit files and not the patches; docs/third-party.md)."""
    fam = REPO / "families" / FAMILY
    if (fam / "patches" / "series").is_file():
        return patch_series(fam / "patches" / "series")
    return [n.removesuffix(".toml") + ".patch" for n in patch_series(fam / "edits" / "series")]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


OLD_KEY = "reproduced"  # the key's name in records written before 2026-12-10


def meets_criterion(record):
    """Whether a Tang record meets the E5.2 criteria. New records carry "meets_criterion"; records written before the
    key was renamed carry OLD_KEY, and the committed ones keep it (results/ is never edited by hand)."""
    return record["meets_criterion"] if "meets_criterion" in record else record[OLD_KEY]


def bh(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def perm_p(observed, null):
    """One-sided: share of null scores at least as high as the observed one, with the +1 correction (1e-12: a tie counts
    whatever the rounding)."""
    null = np.asarray(null)
    return (1 + np.sum(null >= observed - 1e-12, axis=0)) / (1 + null.shape[0])


def summarise(npz_path, reference):
    z = np.load(npz_path, allow_pickle=True)
    window_scores = z["window_scores"].item()
    story_scores = z["story_scores"].item()
    window_null = z["window_null_scores"].item()
    story_null = z["story_null_scores"].item()
    n_null = int(z["n_null"])
    out, story_p = {}, {}
    for mname, key in METRICS.items():
        k = (reference, mname)
        obs, nulls = float(story_scores[k]), np.asarray(story_null[k], dtype=float)
        win, win_null = np.asarray(window_scores[k], dtype=float), np.asarray(window_null[k], dtype=float)
        assert nulls.shape == (n_null,) and win_null.shape == (n_null, win.size), (nulls.shape, win_null.shape)
        story_p[key] = float(perm_p(obs, nulls))
        wp = perm_p(win, win_null)
        wq = bh(wp)
        to_table = (lambda s: 1.0 - s) if key == "wer" else (lambda s: s)  # Table 1 prints the WER error rate
        out[key] = {
            "story": round(to_table(obs), 6),
            "story_repo_scale": round(obs, 6),
            "null_mean": round(float(to_table(nulls.mean())), 6),
            "null_sd": round(float(nulls.std()), 6),
            "z": round(float((obs - nulls.mean()) / nulls.std()), 4) if nulls.std() > 0 else None,
            "p_one_sided": round(story_p[key], 6),
            "n_windows": int(win.size),
            "frac_windows_q05": round(float(np.mean(wq < ALPHA)), 4),
            "frac_windows_p05": round(float(np.mean(wp < ALPHA)), 4),
        }
    q = bh([story_p[k] for k in METRICS.values()])
    for key, qk in zip(METRICS.values(), q):
        out[key]["q_fdr"] = round(float(qk), 6)
    return out, n_null


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--experiment", default="perceived_speech")
    ap.add_argument("--task", default="wheretheressmoke")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--score-dir", type=Path,
                    default=Path(os.environ.get("SYNAPTEXT_RUNS", "/nonexistent")) / FAMILY / "scores")
    ap.add_argument("--decode-run-dir", type=Path, required=True)
    ap.add_argument("--evaluate-run-dir", type=Path, required=True)
    ap.add_argument("--results-root", type=Path)
    ap.add_argument("--note", action="append", default=[], help="provenance note kept verbatim (repeatable)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    npz = a.score_dir / a.subject / a.experiment / f"{a.task}.npz"
    per_metric, n_null = summarise(npz, a.task)
    method = f"tang2023_decoder_{a.subject.lower()}"
    summary = {a.subject: {**{k: m["story"] for k, m in per_metric.items()},
                           "null_mean": {k: m["null_mean"] for k, m in per_metric.items()}}}
    # Each row's tolerance_points is synaptext report's: E5.2/E5.3's 2.0 (experiments.toml), BERTScore rows 1.0 (targets.csv)
    comparison = targets.compare(FAMILY, method, summary)
    above = {k: m["q_fdr"] < ALPHA for k, m in per_metric.items()}
    meets = bool(comparison) and all(r["meets_criterion"] for r in comparison) and all(above.values())

    def run_info(d):
        f = d / "run_info"
        return f.read_text().splitlines() if f.exists() else None

    def gpu_line(d):
        log = d / "log"
        if not log.exists():
            return None
        lines = [l for l in log.read_text().splitlines() if l.startswith("[gpu_launch]")]
        return lines

    lock = (REPO / "families" / FAMILY / "upstream.lock").read_text().split()
    payload = {
        "dataset": "Tang et al. 2023: OpenNeuro ds003020 (training responses, TextGrids) and ds004510 (test "
                   "responses, TextGrids), plus the authors' Box zips data_train/data_test/data_lm "
                   "(pipeline/datasets/tang2023.toml)",
        "upstream": [l for l in lock if "@" in l][0],
        "patches": change_names(),
        "pipeline": "train_EM.py (GPT-1 perceived features, 82 stories, bootstrap ridge) -> train_WR.py -> "
                    "run_decoder.py (beam 200) -> evaluate_predictions.py (20 s windows, --null 200)",
        "split_units": {"story": f"{a.experiment}/{a.task} held out (not among the 82 training stories)"},
        "n_participants": 1,
        "subjects": [a.subject],
        "metric": "story-level mean over 20 s windows: WER (error rate), BLEU-1, METEOR, BERTScore (recall, "
                  "roberta-large, IDF, not rescaled)",
        "n_null": n_null,
        "null": "n_null sequences from the same language model and predicted word times without brain data "
                "(evaluate_predictions.py generate_null)",
        a.subject: per_metric,
        "frac_windows_bertscore_q05": per_metric["bertscore"]["frac_windows_q05"],
        "above_null_q05": above,
        "comparison": comparison,
        # Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
        "criterion": "each metric above its null with BH q < 0.05 across the four metrics; story scores and null "
                     "means within 0.02 of Table 1 (BERTScore 0.01) (EXPERIMENTS.md E5.2)",
        "meets_criterion": meets,
        "controls": "none in this record (E5.5)",
        "decode_run": {"dir": str(a.decode_run_dir), "run_info": run_info(a.decode_run_dir),
                       "gpu": gpu_line(a.decode_run_dir)},
        "evaluate_run": {"dir": str(a.evaluate_run_dir), "run_info": run_info(a.evaluate_run_dir),
                         "gpu": gpu_line(a.evaluate_run_dir)},
        "scores_file": str(npz),
        "scores_sha256": sha256_of(npz),
        "record_commit": records.bench_commit(),
    }
    if a.note:
        payload["notes"] = list(a.note)
    if a.smoke:
        payload["label"] = "SMOKE RUN - not a result"
    run_id = a.run_id + ("-smoke" if a.smoke else "")
    out = records.write_record(FAMILY, method, run_id, payload, root=a.results_root)
    print(out)
    print(json.dumps({"subject": a.subject, "meets_criterion": meets, "above_null_q05": above,
                      "story": {k: m["story"] for k, m in per_metric.items()},
                      "null_mean": {k: m["null_mean"] for k, m in per_metric.items()},
                      "frac_windows_bertscore_q05": payload["frac_windows_bertscore_q05"]}, indent=1))


if __name__ == "__main__":
    main()
