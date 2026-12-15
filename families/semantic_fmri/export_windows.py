"""Per-window scores of a Tang 2023 E5.3 run, exported next to its record.

The run state of E5.3 (S2, S3) lives on the Azure ML blob store, which the account cannot read: only a job can. This
module, run in such a job, reads the score file that the E5.3 record summarised,
  <state>/runs/semantic_fmri/scores/<ID>/perceived_speech/wheretheressmoke.npz
(as evaluate_predictions.py --null 200 writes it with patches 0003/0004), and writes
  results/semantic_fmri/tang2023_decoder_<id>/units/<E5.3 run id>.windows.json
with, on the repo's similarity scale (1 - WER for WER; higher is better), exactly as the score file holds them:
  units           every window of the held-out story: id (0-based, upstream's order), start_s, end_s. Upstream's 20 s
                  grid (utils_eval.windows, config.WINDOW = 20) on the scored segment, rebuilt with
                  timepoints.windows() from the segment that the E5.4 record of the same subject recorded
  metrics.<key>   for wer, bleu1, meteor, bertscore (upstream WER, BLEU, METEOR, BERT): `story` and its n_null null
                  story scores `story_null` as JSON numbers; `window`, the score of every window, as JSON numbers;
                  `window_null`, the n_null x windows null window scores, as float64 little-endian bytes in base64
                  with dtype, shape and the sha256 of the bytes (read_windows() below decodes them)
Scores and ids only: no decoded words and no null word sequences (decision 3 allows per-unit scores and item ids).

It refuses (SystemExit), and writes nothing, unless
  - the score file's sha256 equals the scores_sha256 of the E5.3 record and the E5.4 record's recomputed_from;
  - the grid has as many windows as every metric's scores, with the first and last windows the E5.4 record names;
  - record_tang2023.summarise(), run on the exported arrays read back from the file, gives every per-metric value
    of the E5.3 record (story score, null mean and sd, z, p, q, window shares).
The file is not a run record. It sits in units/, below the method dir, where the record listing of `synaptext` (the
*.json files of the method dir itself) never looks, so the dashboard and results/index.* do not change.

Usage (CPU, numpy only; pipeline/pipelines/e53_export.toml on Azure ML):
  python -m families.semantic_fmri.export_windows --subject S2 --state DIR --record E53.json \
      --timepoints-record E54.json [--results-root DIR]
"""
import argparse
import base64
import hashlib
import json
import sys
import tempfile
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
EXP, TASK = "perceived_speech", "wheretheressmoke"
SUBJECTS = ("S1", "S2", "S3")
KIND = "per-window scores of a Tang 2023 decode (issue #213, decision 4); not a run record"


def method_of(subject):
    return f"tang2023_decoder_{subject.lower()}"


def out_path(results_root, subject, run_id):
    return Path(results_root) / FAMILY / method_of(subject) / "units" / f"{run_id}.windows.json"


def encode_f8(a):
    """float64 array -> {dtype, shape, sha256, base64}: exact, and a third of the size of JSON numbers."""
    a = np.ascontiguousarray(np.asarray(a, dtype="<f8"))
    b = a.tobytes()
    return {"dtype": "<f8", "shape": list(a.shape), "sha256": hashlib.sha256(b).hexdigest(),
            "base64": base64.b64encode(b).decode("ascii")}


def decode_f8(d):
    b = base64.b64decode(d["base64"])
    if hashlib.sha256(b).hexdigest() != d["sha256"]:
        raise ValueError("window_null: sha256 of the decoded bytes differs from the recorded one")
    return np.frombuffer(b, dtype=d["dtype"]).reshape(d["shape"])


def read_windows(path):
    """An exported file -> (units {id, start_s, end_s} as arrays, {metric: {story, story_null, window,
    window_null}} as float arrays)."""
    d = json.loads(Path(path).read_text())
    units = {k: np.asarray(v) for k, v in d["units"].items()}
    metrics = {k: {"story": float(m["story"]), "story_null": np.asarray(m["story_null"], dtype=float),
                   "window": np.asarray(m["window"], dtype=float), "window_null": decode_f8(m["window_null"])}
               for k, m in d["metrics"].items()}
    return units, metrics


def summarise_exported(metrics, n_null):
    """record_tang2023.summarise() on exported arrays: written back into a score file of the patched evaluator's
    layout, so that the record's own code computes the comparison."""
    upstream = {v: k for k, v in rec.METRICS.items()}
    ws, ss, wn, sn = {}, {}, {}, {}
    for key, m in metrics.items():
        k = (TASK, upstream[key])
        ws[k], ss[k], wn[k], sn[k] = m["window"], m["story"], m["window_null"], m["story_null"]
    with tempfile.TemporaryDirectory() as d:
        npz = Path(d) / f"{TASK}.npz"
        np.savez(npz, window_scores=np.array(ws, dtype=object), story_scores=np.array(ss, dtype=object),
                 window_null_scores=np.array(wn, dtype=object), story_null_scores=np.array(sn, dtype=object),
                 n_null=n_null)
        return rec.summarise(npz, TASK)


def build(subject, score_npz, e53, e54):
    """The export payload; raises SystemExit when a check fails."""
    sha = rec.sha256_of(score_npz)
    want = {"E5.3 record scores_sha256": e53.get("scores_sha256"),
            "E5.4 record recomputed_from.scores_sha256": (e54.get("recomputed_from") or {}).get("scores_sha256")}
    for what, w in want.items():
        if w != sha:
            raise SystemExit(f"{score_npz}: sha256 {sha}, the {what} is {w}")
    if e53.get("subjects") != [subject] or e54.get("subjects") != [subject]:
        raise SystemExit(f"the records are not {subject}'s: {e53.get('subjects')}, {e54.get('subjects')}")
    win = e54["windowing"]
    cutoffs = tp.windows(win["segment_s"][0], win["segment_s"][1], win["window_s"])
    if len(cutoffs) != win["n_windows"] or list(cutoffs[0]) != win["first"] or list(cutoffs[-1]) != win["last"]:
        raise SystemExit(f"the grid of {win['segment_s']} gives {len(cutoffs)} windows {cutoffs[0]}..{cutoffs[-1]}, "
                         f"the E5.4 record {win['n_windows']} {win['first']}..{win['last']}")

    z = np.load(score_npz, allow_pickle=True)
    ws, ss = z["window_scores"].item(), z["story_scores"].item()
    wn, sn = z["window_null_scores"].item(), z["story_null_scores"].item()
    n_null = int(z["n_null"])
    metrics = {}
    for name, key in rec.METRICS.items():
        k = (TASK, name)
        w, wnull = np.asarray(ws[k], dtype=float), np.asarray(wn[k], dtype=float)
        snull = np.asarray(sn[k], dtype=float)
        if w.shape != (len(cutoffs),) or wnull.shape != (n_null, len(cutoffs)) or snull.shape != (n_null,):
            raise SystemExit(f"{key}: windows {w.shape}, nulls {wnull.shape}, story nulls {snull.shape}; "
                             f"the grid has {len(cutoffs)} windows and n_null is {n_null}")
        metrics[key] = {"upstream_name": name, "story": float(ss[k]), "story_null": [float(x) for x in snull],
                        "window": [float(x) for x in w], "window_null": encode_f8(wnull)}
    return {
        "kind": KIND,
        "family": FAMILY,
        "method": method_of(subject),
        "subject": subject,
        "experiment": EXP,
        "task": TASK,
        "source": {"experiment": e53.get("experiment", "E5.3" if subject != "S1" else "E5.2"),
                   "record_run_id": e53["run_id"], "record_bench_commit": e53.get("bench_commit"),
                   "scores_file": e53.get("scores_file"), "scores_sha256": sha,
                   "timepoints_record_run_id": e54["run_id"]},
        "unit": f"{win['window_s']} s window of the held-out story, one per whole second of the scored segment "
                "(upstream utils_eval.windows, config.WINDOW = 20); a word belongs to [start_s, end_s)",
        "segment_s": win["segment_s"],
        "n_units": len(cutoffs),
        "n_null": n_null,
        "scale": "repo similarity: higher is better, WER stored as 1 - WER, exactly as the score file holds it",
        "units": {"id": list(range(len(cutoffs))), "start_s": [int(a) for a, _ in cutoffs],
                  "end_s": [int(b) for _, b in cutoffs]},
        "metrics": metrics,
        "exported": {"module": "families.semantic_fmri.export_windows", "commit": records.bench_commit(),
                     "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
    }


def check_against_record(payload_text, subject, e53):
    """Read the file text back and recompute the E5.3 record's per-metric values from it."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "x.json"
        p.write_text(payload_text)
        _, metrics = read_windows(p)
    got, n_null = summarise_exported(metrics, json.loads(payload_text)["n_null"])
    if n_null != e53.get("n_null", n_null):
        raise SystemExit(f"n_null {n_null}, the E5.3 record {e53.get('n_null')}")
    for key, vals in got.items():
        have = e53[subject][key]
        diff = {k: (v, have.get(k)) for k, v in vals.items() if have.get(k) != v}
        if diff:
            raise SystemExit(f"{subject} {key}: the exported arrays give {diff} (exported, record)")
    return got


def parser():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    ap.add_argument("--subject", choices=SUBJECTS, required=True)
    ap.add_argument("--state", required=True, help="a run state: <state>/runs/semantic_fmri/scores/... is read")
    ap.add_argument("--record", type=Path, required=True, help="the E5.3 (E5.2 for S1) record of the subject")
    ap.add_argument("--timepoints-record", type=Path, required=True, help="the E5.4 record of the subject")
    ap.add_argument("--results-root", type=Path, default=REPO / "results")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if not a.state:
        raise SystemExit("--state is empty (is the state mounted? AZ_IN_<name> is unset)")
    npz = Path(a.state) / "runs" / FAMILY / "scores" / a.subject / EXP / f"{TASK}.npz"
    e53, e54 = json.loads(a.record.read_text()), json.loads(a.timepoints_record.read_text())
    payload = build(a.subject, npz, e53, e54)
    text = json.dumps(payload, indent=1) + "\n"
    check_against_record(text, a.subject, e53)
    out = out_path(a.results_root, a.subject, e53["run_id"])
    if out.exists():
        raise SystemExit(f"{out} exists: an export is never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(out)
    print(json.dumps({"subject": a.subject, "source_run_id": e53["run_id"], "scores_sha256": payload["source"][
        "scores_sha256"], "n_units": payload["n_units"], "n_null": payload["n_null"], "bytes": len(text.encode()),
        "file_sha256": hashlib.sha256(text.encode()).hexdigest(), "matches_record": True}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
