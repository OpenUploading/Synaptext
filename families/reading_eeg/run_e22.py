"""E2.2: EEG-To-Text (Wang & Ji, BrainTranslator on BART-large) trained on ZuCo 1.0 SR+NR+TSR, 3 seeds.

Each seed trains the upstream recipe once (train_decoding.py --one_step --pretrained: step 2 only, SGD lr 5e-7,
30 epochs, batch 32, checkpoint with the lowest dev loss) and evaluates that checkpoint 8 ways with the upstream
eval_decoding.py: teacher forcing (tf) or autoregressive beam search (ar) x test input
  eeg       the recorded word-level EEG (the upstream eval);
  noise     upstream `-n True`: uniform [0, 1) noise in place of the whole input tensor (control C1);
  zero      all-zero EEG, masks unchanged (control C2, via upstream_shim);
  shuffled  EEG of another test sentence of the same participant (control C3, via upstream_shim).
The split is upstream's `unique_sent`: each task's sentence list cut 80/10/10 in file order (held-out unit:
sentence within a task; the 48 NR/TSR duplicate sentences are not removed, see E2.5). The record's
cross_task_overlap counts, per task, the test sentences that are also in a training split (cross_task_overlap.py).

Targets (pipeline/published/targets.csv, jo-wang-e22-*): Jo et al. arXiv 2405.06459v4 Table 2, BART trained and evaluated
on EEG, SR+NR+TSR v1.0, the same unique_sent split: ar_eeg BLEU-1 13.69 and tf_eeg 39.31, each within 2 points;
and the EEG - noise gap no larger than the seed SD.
Metric: Jo's numbers were scored by NeuSpeech's eval, so the criterion uses the same scorer on this run's outputs:
bleu1_nltk_bpe = NLTK corpus_bleu on BART subword tokens with NeuSpeech's token handling (bleu_matched.py, from
the ids the shim records). Wang's own metric, torchmetrics BLEUScore on words (bleu1..bleu4), is reported next
to it for continuity with Wang & Ji. All BLEU values are fractions.
Recipe: this run is Wang's recipe (SGD lr 5e-7; beam search without sampling); Jo's BART used NeuSpeech's (lr
2e-5; sampled generate). That difference stays: E2.4's bart_eeg_eeg cells are the matched run for Jo's
numbers. The SemKey v3 Table 2 value (11.90) is context only: different data and preprocessing (SPEC.md T2).
There is no chance level for generated text; the nulls are the noise / zero / shuffled inputs on the same
checkpoint.

Raw output: $SYNAPTEXT_RUNS/reading_eeg/eeg_to_text_wang_e22/<run_id>/; record: results/reading_eeg/
eeg_to_text_wang_e22/<run_id>.json (with --smoke the record stays in the raw directory).

Usage:
  synaptext run E2.2 --gpu <card> -- --device cuda          # full run, about 1-2 h per seed on an A100
  synaptext run E2.2 --gpu <card> -- --device cuda --resume <run_id>
  smoke (it trains, so on a GPU): synaptext run E2.2 --gpu <card> -- --device cuda --smoke --pickle-root <mini pickles> \
      --epochs 1 --seeds 312
  CPU (no model): python -m families.reading_eeg.run_e22 --device cpu --resume <run_id>   # re-scores a finished run only
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

from synaptext.paths import runs_root
from synaptext.records import new_run_id, write_record
from families.reading_eeg import eeg2text as E

METHOD = "eeg_to_text_wang_e22"
MODEL = "BrainTranslator"
CELLS = [(tf, v) for v in E.VARIANTS for tf in (True, False)]
# pipeline/published/targets.csv jo-wang-e22-ar-bleu1 / jo-wang-e22-tf-bleu1 (a test checks they match); tolerance_points 2.0
TARGET_BLEU1 = {"ar": 0.1369, "tf": 0.3931}
TARGET_METRIC = "bleu1_nltk_bpe"  # NeuSpeech's scorer, as Jo et al. scored the targets
TOLERANCE_POINTS = 2.0


def subjects_from_log(log: Path) -> dict:
    """Subjects per task as the upstream ZuCo_dataset printed them ('[INFO]using subjects:  [...]')."""
    if not log.exists():
        return {}
    found = re.findall(r"\[INFO\]using subjects:\s+(\[.*?\])", log.read_text(errors="replace"))
    out = []
    for f in found:
        s = json.loads(f.replace("'", '"'))
        if s not in out:
            out.append(s)
    return {"per_task": out, "union": sorted({x for s in out for x in s})}


def control_criteria(summary: dict, gaps: dict, k: str = TARGET_METRIC) -> dict:
    """EEG counts as decoded only where it beats each control by more than the seed SD, under scorer k."""
    out = {}
    for ctl in ("noise", "zero", "shuffled"):
        for mode in ("ar", "tf"):
            gg, base = gaps.get(f"{mode}_eeg_minus_{ctl}"), summary.get(f"{mode}_eeg", {})
            if gg and gg.get(k) is not None and base.get(f"{k}_seed_sd") is not None:
                out[f"{mode}_eeg_beats_{ctl}_by_more_than_seed_sd"] = gg[k] > base[f"{k}_seed_sd"]
    return out


def criteria(summary: dict, gaps: dict) -> dict:
    eeg = summary.get("ar_eeg", {})
    g = gaps.get("ar_eeg_minus_noise", {})
    out = {}
    for mode, target in TARGET_BLEU1.items():
        got = summary.get(f"{mode}_eeg", {}).get(TARGET_METRIC)
        if got is not None:
            out[f"{mode}_{TARGET_METRIC}_within_{TOLERANCE_POINTS:g}_points_of_{100 * target:.2f}"] = \
                abs(100 * (got - target)) <= TOLERANCE_POINTS
    k = TARGET_METRIC  # the EEG-vs-control criteria use the same scorer as the targets
    if g.get(k) is not None and eeg.get(f"{k}_seed_sd") is not None:
        out[f"ar_eeg_minus_noise_{k}_points"] = round(100 * g[k], 2)
        out[f"ar_eeg_{k}_seed_sd_points"] = round(100 * eeg[f"{k}_seed_sd"], 2)
        out["eeg_noise_gap_within_seed_sd"] = abs(g[k]) <= eeg[f"{k}_seed_sd"]
    out.update(control_criteria(summary, gaps, k))
    return out


def split_sizes_from_log(log: Path, task_name: str) -> dict:
    """Rows per split and task as upstream ZuCo_dataset printed them while training (train and dev).

    Upstream prints '[INFO]initializing a <split> set...' before each task and then the running total
    '++ adding task to dataset, now we have: N'; the test split is built only by the eval (n_test per cell).
    """
    if not log.exists():
        return {}
    phase, cum = None, {}
    for line in log.read_text(errors="replace").splitlines():
        m = re.search(r"initializing a (train|dev|test) set", line)
        if m:
            phase = m.group(1)
            cum.setdefault(phase, [])
            continue
        m = re.search(r"now we have: (\d+)", line)
        if m and phase:
            cum[phase].append(int(m.group(1)))
    tasks = E.tasks_of(task_name)
    out = {}
    for ph, c in cum.items():
        per = [b - a for a, b in zip([0] + c[:-1], c)]
        out[ph] = {"total": c[-1] if c else 0,
                   "per_task": dict(zip(tasks, per)) if len(per) == len(tasks) else per}
    return out


E22 = {
    "experiment": "E2.2", "method": METHOD, "task_name": "task1_task2_task3", "tag": "e22",
    "dataset": "ZuCo 1.0 (OSF q3zws) SR+NR+TSR, Wang v1 pickles (families/reading_eeg/preprocess.sh)",
    "metric": ("bleu*_nltk_bpe: NeuSpeech eval's NLTK corpus_bleu on BART subword tokens (bleu_matched.py; "
               "the criterion and the jo-wang-e22 targets use bleu1_nltk_bpe); bleu*: Wang eval's torchmetrics "
               "BLEUScore on words; ROUGE-1, WER from Wang's eval; all fractions, corpus level"),
    "notes": ("Recipe difference from the targets: E2.2 runs Wang's recipe (SGD lr 5e-7, beam search without "
              "sampling); Jo et al.'s BART EEG/EEG numbers come from NeuSpeech's (lr 2e-5, sampled generate). "
              "Only the scorer is matched here. E2.4's bart_eeg_eeg cells are the matched run."),
    "criteria": criteria,
    "extra": {},
}


def main(spec: dict | None = None):
    spec = spec or E22
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu", type=int, default=None, help="not used under bench (bench picks the card)")
    ap.add_argument("--seeds", default=",".join(map(str, E.SEEDS)))
    ap.add_argument("--epochs", type=int, default=30, help="step-2 epochs; lower only for smoke tests")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--task-name", default=spec["task_name"])
    ap.add_argument("--pickle-root", default=None, help="default: $RE_DERIVED or $SYNAPTEXT_DATA/zuco/derived/wang")
    ap.add_argument("--variants", default=",".join(E.VARIANTS))
    ap.add_argument("--resume", default=None, help="run_id of an interrupted run to continue")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="record goes to the raw directory, not results/")
    ap.add_argument("--tag", default=spec["tag"])
    args = ap.parse_args()
    device, gpu = E.device_from_bench(args.device, args.gpu)
    E.cpu_stage(device, args.resume)  # --device cpu: --resume re-aggregation only, no model on CPU
    seeds = [int(s) for s in args.seeds.split(",")]
    variants = args.variants.split(",")
    pickle_root = Path(args.pickle_root or os.environ.get("RE_DERIVED")
                       or Path(os.environ["SYNAPTEXT_DATA"]) / "zuco" / "derived" / "wang")
    run_id = args.resume or new_run_id(args.tag + ("-smoke" if args.smoke else ""))
    method = spec["method"]
    raw = runs_root() / E.FAMILY / method / run_id
    raw.mkdir(parents=True, exist_ok=True)
    home = E.make_home(raw / "home", pickle_root, args.task_name)
    print(f"run {run_id}: device {device}, seeds {seeds}, raw {raw}", flush=True)

    t0 = time.time()
    per_seed, trains = {}, {}
    for seed in seeds:
        wd = raw / f"{MODEL}_EEG_s{seed}"
        tr = E.train("wang", MODEL, args.task_name, seed, 5e-05, 5e-07, args.epochs, args.batch, wd, home, device)
        trains[seed] = {k: (str(v) if isinstance(v, Path) else v) for k, v in tr.items()}
        per_seed[seed] = {}
        for tf, v in CELLS:
            if v not in variants:
                continue
            cell = f"{'tf' if tf else 'ar'}_{v}"
            per_seed[seed][cell] = E.evaluate_wang(tr, args.task_name, MODEL, v, tf, wd, home, device)
            m = per_seed[seed][cell]
            nb = m.get("bleu1_nltk_bpe")
            nb = f"{nb:.4f} ({m.get('nltk_bpe_predictions_from')})" if nb is not None else "FAILED (see log)"
            print(f"  seed {seed} {cell}: BLEU-1 NeuSpeech/NLTK-BPE {nb}, torchmetrics words {m['bleu1']:.4f}; ROUGE-1 F "
                  f"{m['rouge1_f']:.4f} n={m.get('n_test')} distinct={m.get('n_distinct_predictions')} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
        if not args.keep_checkpoints:
            E.drop_checkpoints(wd)
        (raw / "per_seed.json").write_text(json.dumps({"per_seed": per_seed, "train": trains}, indent=1))

    summary = E.summarise_cells(per_seed)
    gaps = E.paired_gaps(per_seed, [(f"{m}_eeg_minus_{c}", f"{m}_eeg", f"{m}_{c}")
                                    for m in ("ar", "tf") for c in ("noise", "zero", "shuffled")])
    summary.update(gaps)
    subjects = subjects_from_log(raw / f"{MODEL}_EEG_s{seeds[0]}" / "train.log")
    full = not args.smoke and args.epochs == 30 and seeds == list(E.SEEDS) and set(variants) == set(E.VARIANTS)
    rows = E.compare_rows(E.FAMILY, method, summary) if full else []
    split_sizes = split_sizes_from_log(raw / f"{MODEL}_EEG_s{seeds[0]}" / "train.log", args.task_name)
    # the paper's own per-task split: test sentences whose text is also in a training split
    overlap = E.cross_task_overlap(pickle_root, args.task_name, raw / "cross_task_overlap.json",
                                   raw / "cross_task_overlap.log")
    if "total" in overlap:
        t = overlap["total"]
        print(f"cross-task overlap: {t['in_any_train']} of {t['test_sentences']} test sentences are in a training "
              f"split ({t['in_any_train_fuzzy_0.9']} with fuzzy 0.9)", flush=True)
    wall = round(time.time() - t0)
    payload = {
        "experiment": spec["experiment"],
        "dataset": spec["dataset"],
        "pipeline": ("upstream MikeWangWZHL/EEG-To-Text (upstream.lock), unmodified, run through upstream_shim.py; "
                     "BrainTranslator on facebook/bart-large; --one_step --pretrained: step 2 only, SGD momentum "
                     f"0.9, lr 5e-7, {args.epochs} epochs, batch {args.batch}; checkpoint = lowest dev loss; eval "
                     "batch 1; ar = generate(num_beams=5, repetition_penalty=5.0, max_length=100)"),
        "split_units": {"all": "sentence within task: upstream unique_sent, 80/10/10 in file order per task"},
        "metric": spec["metric"],
        "notes": spec["notes"],
        "null": "no chance level for generated text; nulls are noise / zero / shuffled input on the same checkpoint",
        "seeds": seeds, "seed_note": "training seed (312 = upstream); eval seed is upstream's 312 for every run",
        "epochs": args.epochs, "batch": args.batch, "task_name": args.task_name, "device": device, "gpu": gpu,
        "subjects": subjects.get("union"), "subjects_per_task": subjects.get("per_task"),
        "n_participants": len(subjects.get("union") or []) or None,
        "pickle_root": str(pickle_root), "raw_dir": str(raw), "train": trains, "wall_secs": wall,
        "invocations": E.invocations(E.record_path(method, run_id, raw, args.smoke), raw, device, gpu, wall),
        "split_sizes": split_sizes,
        "cross_task_overlap": overlap,
        "summary": summary, "criteria": spec["criteria"](summary, gaps), "comparison": rows,
        **spec["extra"],
    }
    if args.smoke:
        path = raw / f"{run_id}.json"
        path.write_text(json.dumps(payload, indent=1, default=str))
    else:
        path = write_record(E.FAMILY, method, run_id, payload)
    print(json.dumps({"criteria": payload["criteria"], "comparison": rows}, indent=1))
    print(f"record: {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
