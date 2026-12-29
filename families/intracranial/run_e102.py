"""E10.2: Angrick et al. 2024 (CortiCom), the authors' models trained 3 times, every closed-loop session replayed.

Method code: cronelab/delayed-speech-synthesis@643d7d4 (the patched copy `setup.sh env E10.2` builds), driven by
angrick_replay.py (families/intracranial/SPEC.md §2b). Per seed (0, 1, 2):
  1. both models trained as `replicate.sh` stages 3 and 4 (angrick_replay.train, through angrick_seeded.py);
  2. each closed-loop session (2023-04-14, -18, -21) replayed in real time from its recording through the authors'
     development_amplifier.py and decode_online.py (stages 7 and 8), with that day's normalization (stage 5);
  3. each synthesized sample scored against the microphone over the same segment: Pearson r per mel bin of 80,
     averaged over bins (the paper's Methods; the bench's implementation, angrick_replay.score's functions).
The value compared with the paper's 0.67 (summary.online.mel80_r) is the mean over seeds of the mean r over every
synthesized sample of the three sessions, as eval/figure_2ab.py pairs them: each row of the decoder's log.vad.lab with
reco_{row+1:05d}.wav.

Controls, all per seed and session:
  - shuffled pairing: each synthesized sample against another sample's original (1,000 permutations without fixed
    points, within session); a p value for the pooled mean;
  - same word and different word: the pairing restricted to samples on a trial of the same word or of different
    words (the session's _trials.lab, a sample's word being the trial it overlaps most);
  - class mean: each original sample against the mean log-mel spectrogram of the other originals of its word,
    resampled to its length, an upper bound for an output that knows the word and nothing else;
  - noise input: the session's recording with every channel replaced by Gaussian noise of that channel's mean and SD,
    replayed through the same decoder;
  - time-shifted input: the recording rolled by half its length against its audio, replayed.
Every value of a seed is the mean over all its samples (or pairs of samples) of the three sessions, not over the sessions.
`--rescore RECORD` pools the controls of a finished run again from the values per session in its record, and writes a new
record (`rescored_from`); nothing is trained or replayed.

The decoder's input is checked on every replay: its raw log must be the streamed recording, sample for sample, to its
end (angrick_replay.align); a replay that drops a package is run again alone, once, and the run stops if it drops
one again.

Raw output: $SYNAPTEXT_RUNS/intracranial/angrick_delayed_synthesis/<run_id>/.
Record: results/intracranial/angrick_delayed_synthesis/<run_id>.json.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from synaptext.paths import runs_root  # noqa: E402
from synaptext.records import new_run_id, write_record  # noqa: E402
from synaptext.targets import compare  # noqa: E402
from families.intracranial import angrick_replay as ar  # noqa: E402

FAMILY, METHOD = "intracranial", "angrick_delayed_synthesis"
UP_DIRS = ("cronelab__delayed-speech-synthesis", "xiph__LPCNet")
CONDITIONS = ("main", "noise", "shifted")
PERMUTATIONS = 1000
AMP_PORT0, EZMSG_PORT0 = 5600, 30000   # replay k: amplifier port AMP_PORT0 + k, ezmsg servers EZMSG_PORT0 + 100 k


def upstream_pins() -> dict:
    pins = {}
    for line in (HERE / "upstream.lock").read_text().splitlines():
        parts = line.split("#", 1)[0].split()
        if len(parts) == 2 and parts[1] in UP_DIRS:
            pins[parts[1]] = parts[0]
    missing = [d for d in UP_DIRS if d not in pins]
    if missing:
        raise SystemExit(f"{missing} not in upstream.lock")
    return pins


# ---- inputs of the controls --------------------------------------------------------------------------------------
def control_mat(src: Path, dst: Path, kind: str, rng: np.random.Generator | None) -> Path:
    """A copy of the session's .mat whose signal is noise (per channel: the channel's mean and SD) or rolled by half
    its length; parameters and states (the stimulus codes) unchanged."""
    from scipy.io import loadmat, savemat
    m = {k: v for k, v in loadmat(str(src), simplify_cells=True).items() if not k.startswith("__")}
    sig = np.asarray(m["signal"])
    if kind == "noise":
        x = sig.astype(np.float64)
        new = rng.normal(x.mean(0), x.std(0), size=x.shape)
        if np.issubdtype(sig.dtype, np.integer):
            info = np.iinfo(sig.dtype)
            new = np.clip(np.round(new), info.min, info.max)
        m["signal"] = new.astype(sig.dtype)
    elif kind == "shifted":
        m["signal"] = np.roll(sig, len(sig) // 2, axis=0)
    else:
        raise ValueError(kind)
    dst.parent.mkdir(parents=True, exist_ok=True)
    savemat(str(dst), m, do_compression=False)
    return dst


# ---- scoring ------------------------------------------------------------------------------------------------------
def trials(lab: Path) -> list[tuple[float, float, str]]:
    out = []
    for line in lab.read_text(errors="replace").splitlines():
        p = line.strip().split("\t")
        if len(p) >= 3 and p[2].strip():
            out.append((float(p[0]), float(p[1]), p[2].strip()))
    return out


def word_of(a: float, b: float, tr: list[tuple[float, float, str]]) -> str | None:
    """The word of the trial the segment [a, b] overlaps most; None when it overlaps none."""
    best, word = 0.0, None
    for s, e, w in tr:
        ov = min(b, e) - max(a, s)
        if ov > best:
            best, word = ov, w
    return word


def resample(x: np.ndarray, n: int) -> np.ndarray:
    """frames x bins, linearly interpolated along time to n frames."""
    if len(x) == n:
        return x
    pos = np.linspace(0, len(x) - 1, n)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (pos - i0)[:, None]
    return x[i0] * (1 - w) + x[i1] * w


def samples(run_dir: Path, mat: Path, wav: Path, lab: Path, mel) -> dict:
    """The replay's synthesized samples with their originals (log-mel), words, and the alignment of its input."""
    from scipy.io.wavfile import read as wavread
    ecog, fs = ar.load_ecog(mat)
    al = ar.align(run_dir, ecog)
    sr, audio = wavread(str(wav))
    if sr != ar.AUDIO_FS:
        raise RuntimeError(f"{wav}: {sr} Hz, expected {ar.AUDIO_FS}")
    t0 = al["offset_samples"] / fs
    tr = trials(lab)
    segs = ar.read_segments(run_dir)
    orig, reco, words, times, missing = [], [], [], [], 0
    for i, (start, stop) in enumerate(segs):
        rf = run_dir / "reco" / f"reco_{i + 1:05d}.wav"   # eval/figure_2ab.py's pairing
        if not rf.is_file():
            missing += 1
            continue
        a, b = int(round((t0 + start) * ar.AUDIO_FS)), int(round((t0 + stop) * ar.AUDIO_FS))
        o = audio[a:b]
        r_ = wavread(str(rf))[1]
        if len(o) < 800 or len(r_) < 800:   # shorter than one spectrogram window
            missing += 1
            continue
        orig.append(ar.log_mel(o, mel))
        reco.append(ar.log_mel(r_, mel))
        words.append(word_of(t0 + start, t0 + stop, tr))
        times.append((round(t0 + start, 3), round(t0 + stop, 3)))
    detected = sum(any(min(e, b) - max(s, a) > 0 for a, b in times) for s, e, _ in tr)
    return {"alignment": al, "orig": orig, "reco": reco, "words": words, "times": times,
            "segments": len(segs), "unscored": missing, "trials": len(tr), "trials_with_a_sample": detected}


def r_matrix(orig: list, reco: list) -> np.ndarray:
    """R[i, j]: synthesized sample i against original j (the diagonal is the measured pairing)."""
    n = len(orig)
    R = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            R[i, j] = ar.binwise_r(orig[j], reco[i])[0]
    return R


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if n < 2 or not np.any(p == np.arange(n)):
            return p


def class_mean_r(orig: list, words: list) -> list[float]:
    out = []
    for i, w in enumerate(words):
        others = [orig[j] for j in range(len(orig)) if j != i and w is not None and words[j] == w]
        if not others:
            continue
        mean = np.mean([resample(o, len(orig[i])) for o in others], axis=0)
        out.append(ar.binwise_r(orig[i], mean)[0])
    return out


def mean(x) -> float | None:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return None if x.size == 0 else round(float(x.mean()), 6)


def finite(x) -> int:
    return int(np.isfinite(np.asarray(x, dtype=float)).sum())


def pooled(means: list, counts: list) -> float | None:
    """The mean over samples from the sessions' means, each weighted by its number of samples; None without a sample."""
    pairs = [(m, n) for m, n in zip(means, counts, strict=True) if m is not None and n]
    total = sum(n for _, n in pairs)
    return round(sum(m * n for m, n in pairs) / total, 6) if total else None


WORD_KEYS = ("same_word_other_sample_r", "different_word_r", "class_mean_r")


def counts(row: dict) -> dict:
    """How many values each mean of a session's row is over. Records written before 2026-12-28 do not say, so there
    the counts follow from the samples and their words, every r being defined."""
    if "n_r" in row:
        return row["n_r"]
    out = {"mel80_r": row["samples"]}
    if "per_sample" in row:
        n = collections.Counter(x["word"] for x in row["per_sample"] if x["word"] is not None)
        out.update(same_word_other_sample_r=sum(k * (k - 1) for k in n.values()),
                   different_word_r=sum(n.values()) ** 2 - sum(k * k for k in n.values()),
                   class_mean_r=sum(k for k in n.values() if k > 1))
    return out


def pool_controls(rows: dict, days) -> dict:
    """A seed's controls and references over all samples of its sessions (`rows`: the record's per_seed/<seed>)."""
    over = lambda cond, key: pooled([rows[f"{d}-{cond}"][key] for d in days],  # noqa: E731
                                    [counts(rows[f"{d}-{cond}"])[key] for d in days])
    out = {k: over("main", k) for k in WORD_KEYS}
    for cond in ("noise", "shifted"):
        out[f"{cond}_input"] = {"samples": sum(rows[f"{d}-{cond}"]["samples"] for d in days),
                                "mel80_r": over(cond, "mel80_r")}
    return out


def rescored(old: dict) -> dict:
    """The payload of a new record for the run of record `old`, its controls pooled over samples again."""
    if old.get("rescored_from"):
        raise SystemExit(f"{old['run_id']} is itself a re-score; name the record of the run, {old['rescored_from']}")
    if old["run_id"].endswith("-smoke"):
        raise SystemExit(f"{old['run_id']} is a smoke run; score a full run again")
    new = {k: v for k, v in old.items() if k not in ("family", "method", "run_id", "bench_commit", "written_utc")}
    days = sorted({k.rsplit("-", 1)[0] for rows in old["per_seed"].values() for k in rows})
    summary = json.loads(json.dumps(old["summary"]))
    for s, rows in old["per_seed"].items():
        summary["by_seed"][s].update(pool_controls(rows, days))
    new.update(summary=summary, rescored_from=old["run_id"], run_bench_commit=old["bench_commit"],
               rescore="The noise, time-shifted, same-word, different-word and class-mean values of each seed are means over "
                       "all samples (or pairs) of the three sessions; the first record has the means of the three "
                       "sessions' means. Computed from the first record's values per session. Every other value is unchanged.")
    return new


def sd(x) -> float | None:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    return None if x.size < 2 else round(float(x.std(ddof=1)), 6)


# ---- replays ------------------------------------------------------------------------------------------------------
def complete(al: dict) -> bool:
    """The decoder saw the whole recording, sample for sample, from where it started."""
    return al["first_mismatch"] is None and al["matched_samples"] == al["recording_samples"] - al["offset_samples"]


def run_replays(raw: Path, jobs: list[dict], parallel: int, env: dict) -> None:
    def one(k: int, job: dict) -> dict:
        run_dir = ar.replay(raw, job["name"], job["mat"], port=AMP_PORT0 + k, vad=job["vad"], decoder=job["decoder"],
                            stats=job["stats"], day=job["day"], norm_mat=job["norm"],
                            ezmsg_port=EZMSG_PORT0 + 100 * k, env=env)
        ecog, _ = ar.load_ecog(job["mat"])
        job["alignment"] = ar.align(run_dir, ecog)
        job["run_dir"] = run_dir
        return job

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(one, k, j): j for k, j in enumerate(jobs)}
        for f in cf.as_completed(futs):
            j = f.result()
            print(f"replay {j['name']}: {'complete' if complete(j['alignment']) else 'INCOMPLETE'} "
                  f"{json.dumps(j['alignment'])} [{time.time() - t0:.0f} s]", flush=True)
    for k, j in enumerate(jobs):
        if not complete(j["alignment"]):
            j["retried"] = True
            one(len(jobs) + k, j)
            print(f"replay {j['name']} again, alone: {json.dumps(j['alignment'])}", flush=True)
            if not complete(j["alignment"]):
                raise SystemExit(f"replay {j['name']} dropped input twice: {j['alignment']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--days", default=",".join(ar.ONLINE_DAYS))
    ap.add_argument("--parallel", type=int, default=6, help="replays at once, each in real time")
    ap.add_argument("--tag", default="e102")
    ap.add_argument("--rescore", type=Path, metavar="RECORD", help="pool a finished run's controls again; no replay")
    a = ap.parse_args()
    if a.rescore:
        path = write_record(FAMILY, METHOD, new_run_id(f"{a.tag}-rescored"), rescored(json.loads(a.rescore.read_text())))
        print(f"record: {path}")
        return
    seeds = [int(s) for s in a.seeds.split(",")]
    days = a.days.split(",")
    smoke = seeds != [0, 1, 2] or tuple(days) != ar.ONLINE_DAYS
    run_id = new_run_id(a.tag) + ("-smoke" if smoke else "")
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    pins = upstream_pins()
    corpus = ar.data_dir() / "work" / "corpus"
    child_env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        child_env[v] = "2"
    print(f"E10.2 run {run_id}: seeds {seeds}, days {days}, {a.parallel} replays at once; raw {raw}", flush=True)

    # 1. training, the seeds at once on the job's card
    with cf.ThreadPoolExecutor(max_workers=len(seeds)) as ex:
        weights = dict(zip(seeds, ex.map(lambda s: ar.train(raw / f"seed{s}", s, corpus), seeds)))
    for s, w in weights.items():
        print(f"seed {s}: trained in {w['train_s']} s", flush=True)

    # 2. normalization (deterministic, per day) and the control inputs
    files = {d: ar.session_files(d) for d in days}
    stats = {d: ar.normalization(raw, d) for d in days}
    inputs = {}
    for di, d in enumerate(days):
        inputs[("shifted", None, d)] = control_mat(files[d]["mat"], raw / "inputs" / f"shifted-{d}.mat", "shifted", None)
        for s in seeds:
            rng = np.random.default_rng([s, di])
            inputs[("noise", s, d)] = control_mat(files[d]["mat"], raw / "inputs" / f"noise-s{s}-{d}.mat", "noise", rng)

    # 3. replays: every seed x day x input
    jobs = []
    for s in seeds:
        for d in days:
            for c in CONDITIONS:
                mat = files[d]["mat"] if c == "main" else inputs[(c, None if c == "shifted" else s, d)]
                jobs.append({"name": f"s{s}-{d}-{c}", "seed": s, "day": d, "cond": c, "mat": mat,
                             "vad": weights[s]["vad"], "decoder": weights[s]["decoder"], "stats": stats[d],
                             "norm": files[d]["norm"]})
    run_replays(raw, jobs, a.parallel, child_env)

    # 4. scores
    mel = ar.mel_bank()
    per = {str(s): {} for s in seeds}
    for j in jobs:
        f = files[j["day"]]
        sm = samples(j["run_dir"], j["mat"], f["wav"], f["lab"], mel)
        diag = [ar.binwise_r(o, r)[0] for o, r in zip(sm["orig"], sm["reco"])]
        row = {"alignment": sm["alignment"], "retried": j.get("retried", False), "segments": sm["segments"],
               "unscored": sm["unscored"], "samples": len(diag), "trials": sm["trials"],
               "trials_with_a_sample": sm["trials_with_a_sample"], "mel80_r": mean(diag), "sd_over_samples": sd(diag),
               "on_trial_mel80_r": mean([r for r, w in zip(diag, sm["words"]) if w is not None]),
               "on_trial_samples": sum(w is not None for w in sm["words"]), "n_r": {"mel80_r": finite(diag)}}
        if j["cond"] == "main":
            R = r_matrix(sm["orig"], sm["reco"])
            same = [R[i, k] for i in range(len(diag)) for k in range(len(diag))
                    if i != k and sm["words"][i] is not None and sm["words"][i] == sm["words"][k]]
            diff = [R[i, k] for i in range(len(diag)) for k in range(len(diag))
                    if sm["words"][i] is not None and sm["words"][k] is not None and sm["words"][i] != sm["words"][k]]
            cm = class_mean_r(sm["orig"], sm["words"])
            row.update(per_sample=[{"t": t, "word": w, "r": None if not np.isfinite(r) else round(float(r), 6)}
                                   for t, w, r in zip(sm["times"], sm["words"], diag)],
                       same_word_other_sample_r=mean(same), different_word_r=mean(diff), class_mean_r=mean(cm))
            row["n_r"].update(same_word_other_sample_r=finite(same), different_word_r=finite(diff), class_mean_r=finite(cm))
            j["R"] = R
        per[str(j["seed"])][f"{j['day']}-{j['cond']}"] = row
        print(f"{j['name']}: {row['samples']} samples, r {row['mel80_r']} (SD {row['sd_over_samples']}), "
              f"{row['trials_with_a_sample']}/{row['trials']} trials with a sample", flush=True)

    # 5. per seed, pooled over the samples of the sessions; the shuffled-pairing null within each session
    by_seed = {}
    for s in seeds:
        mains = [j for j in jobs if j["seed"] == s and j["cond"] == "main"]
        rng = np.random.default_rng([s, 1002])
        diag = np.concatenate([np.diag(j["R"]) for j in mains])
        measured = float(np.nanmean(diag))
        null = np.empty(PERMUTATIONS)
        for p in range(PERMUTATIONS):
            vals = [j["R"][np.arange(len(j["R"])), derangement(len(j["R"]), rng)] for j in mains]
            null[p] = np.nanmean(np.concatenate(vals))
        by_seed[str(s)] = {
            "mel80_r": round(measured, 6), "sd_over_samples": sd(diag), "samples": int(np.isfinite(diag).sum()),
            "by_day": {d: per[str(s)][f"{d}-main"]["mel80_r"] for d in days},
            "on_trial_mel80_r": mean([x["r"] for d in days for x in per[str(s)][f"{d}-main"]["per_sample"]
                                      if x["word"] is not None]),
            "shuffled_pairing": {"null_mean": round(float(null.mean()), 6), "null_sd": round(float(null.std()), 6),
                                 "null_max": round(float(null.max()), 6), "n": PERMUTATIONS,
                                 "p": round((1 + int((null >= measured - 1e-12).sum())) / (1 + PERMUTATIONS), 6)},
            **pool_controls(per[str(s)], days),
        }
    seed_r = [by_seed[str(s)]["mel80_r"] for s in seeds]
    summary = {"online": {"mel80_r": float(np.mean(seed_r)), "seed_sd": sd(seed_r),
                          "sd_over_samples_mean": mean([by_seed[str(s)]["sd_over_samples"] for s in seeds]),
                          "samples_per_seed": [by_seed[str(s)]["samples"] for s in seeds]},
               "by_seed": by_seed}
    comparison = compare(FAMILY, METHOD, summary)
    for row in comparison:
        if summary["online"]["seed_sd"] is not None:
            row["seed_sd_points"] = round(100 * summary["online"]["seed_sd"], 2)
    summary["online"]["mel80_r"] = round(summary["online"]["mel80_r"], 6)

    path = write_record(FAMILY, METHOD, run_id, {
        "experiment": "E10.2",
        "dataset": "Angrick et al. 2024 (CortiCom participant), OSF 49rt7, every file checked against the hash OSF lists",
        "upstream": pins["cronelab__delayed-speech-synthesis"],
        "lpcnet": f"{pins['xiph__LPCNet']}, weights lpcnet_data-72061bc (sha256 pinned in setup.sh)",
        "patches": ["angrick-0001-decode_online-ZMQ-port-from-the-config.patch",
                    "angrick-0002-development_amplifier-port-option.patch"],
        "pipeline": "the authors' prepare_corpus.py, train_unidirectional_vad.py (8 epochs) and "
                    "train_bidirectional_model.py (20 epochs) as replicate.sh stages 2-4 (test day 2022_11_03, "
                    "validation 2022_11_04), seeded per run; baseline_offline.py (stage 5) per session day; each "
                    "closed-loop session's recording streamed in real time by development_amplifier.py to "
                    "decode_online.py (stages 7 and 8), on one node",
        "metric": "Pearson r between the original and synthesized sample's log-mel spectrograms (80 bands of the "
                  "authors' MelFilterBank on eval/figure_2ab.py's spectrogram), per band over time, averaged over "
                  "bands; the mean over every synthesized sample (each row of the decoder's log.vad.lab) of the "
                  "three closed-loop sessions; the bench's implementation, the paper's scoring code not being public",
        "split": "train 2022-09-22 to 2022-10-27, validation 2022-11-04, test 2022-11-03 (replicate.sh); scored on "
                 "the closed-loop sessions of 2023-04-14, -18 and -21, five months later",
        "held_out_unit": "a closed-loop session (a day not used in training)",
        "seeds": seeds, "permutations": PERMUTATIONS, "parallel_replays": a.parallel,
        "criterion": "abs_gap",
        "comparison": comparison,
        "raw_dir": str(raw), "wall_secs": round(time.time() - t_start),
        "training_secs": {str(s): w["train_s"] for s, w in weights.items()},
        "summary": summary, "per_seed": per,
    })
    print(json.dumps(summary, indent=1))
    print(f"record: {path}  ({time.time() - t_start:.0f} s)")


if __name__ == "__main__":
    main()
