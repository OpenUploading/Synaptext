"""E2.5: controls on a split disjoint by canonical sentence (C4), with the zero (C2) and shuffled-pairing (C3) inputs.

1. make_disjoint_split.py builds ZuCo 1.0 SR+NR+TSR pickles in which no canonical sentence (the text most subjects
   have at a slot) occurs twice: the 48 NR/TSR
   duplicate sentences (and any other sentence shared by two tasks) are dropped from every task, repeats inside a
   task keep their first slot, and the file order is otherwise unchanged; the upstream 80/10/10 cut is then
   disjoint by canonical sentence across tasks. A subject's own label can differ from its slot's canonical sentence
   (families/reading_eeg/SPEC.md, C4). It runs once; its manifest (counts, dropped slots, hashes) goes in the record.
2. Two methods are retrained on that split, 3 seeds each, with the recipes of E2.2 and E2.4:
     wang  Wang & Ji BrainTranslator (BART-large), lr 5e-7; evaluated tf / ar with the upstream eval;
     t5    NeuSpeech T5Translator (t5-large), train input EEG, lr 2e-5; one upstream eval pass gives tf and ar;
   each checkpoint is evaluated on EEG, noise, zero and shuffled test input.
3. The drop from the original split (the latest full E2.2 / E2.4 records) to the new split is compared with Yin
   et al.'s text-leakage drop for EEG2Text (51.22 -> 17.41 BLEU-1, Table 3 split (a)). The criterion is the same
   sign and at least half the size (16.9 points): criterion = "relative", relative_fraction = 0.5 in
   pipeline/experiments.toml.
   Scorer (2026-12-28): the comparison and the half-of-Yin test use NLTK corpus BLEU on subword tokens (MATCHED).
   Yin et al. name no scorer. 51.22 is already in their arXiv v1 (2023-12-18), and until commit 81470f7 (2024-03-25)
   the EEG-To-Text code scored BLEU only this way, so the scorer of 51.22 is inferred from dates. 17.41 first appears
   in v4 (2025-08-25). The drop in `bleu1` (torchmetrics word BLEU for Wang & Ji BART) stays in the record beside it.
   Yin et al. do not state the decoding mode of Table 3. 51.22 equals the teacher-forced column of their Appendix E
   Table 6 (inferred; the no-TF value is 21.99), and 17.41 has no stated mode. So the half-of-Yin test is applied
   to the teacher-forced drop only. The autoregressive drop is reported next to it and has no published
   counterpart.
   Separately, EEG counts as decoded only if it beats noise, zero and shuffled by more than the seed SD.

Summary cells: <method>_<variant>_<mode> on the new split (e.g. wang_eeg_ar); <method>_drop_<mode> = original
split minus new split for the EEG cell, in `bleu1` and, for the Wang arm, in `bleu1_nltk_bpe` too;
<method>_<mode>_eeg_minus_<control> on the new split.

Usage:
  synaptext run E2.5 --gpu <card> -- --device cuda [--methods wang] [--grad-ckpt t5] [--resume <run_id>]
  CPU (no model): python -m families.reading_eeg.run_e25 --device cpu --resume <run_id>   # re-scores a finished run only
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from synaptext.paths import results_root, runs_root
from synaptext.records import new_run_id, write_record
from families.reading_eeg import eeg2text as E
from families.reading_eeg.run_e22 import subjects_from_log

METHOD = "disjoint_split_e25"
REFS = {"wang": ("eeg_to_text_wang_e22", {"ar": "ar_eeg", "tf": "tf_eeg"}),
        "t5": ("neuspeech_e24", {"ar": "t5_eeg_eeg_ar", "tf": "t5_eeg_eeg_tf"})}
YIN_DROP = 0.5122 - 0.1741
# The score compared with Yin et al.: NLTK corpus BLEU on subword tokens. For Wang & Ji BART it is bleu_matched.py's
# bleu1_nltk_bpe. T5's own `bleu1` is that scorer already (NeuSpeech's eval), and its *_nltk_bpe fields are null.
MATCHED = {"wang": "bleu1_nltk_bpe", "t5": "bleu1"}
METRIC = ("wang: torchmetrics BLEUScore (bleu1) and NLTK corpus_bleu on subword tokens (bleu1_nltk_bpe, the scorer of the "
          "comparison with Yin et al.); t5: NLTK corpus_bleu on subword tokens (bleu1); fractions")


def drop_entry(old: dict, new: dict, record: str) -> dict | None:
    """Original split minus new split for one EEG cell: `bleu1`, and `bleu1_nltk_bpe` where both cells hold it.
    None when `bleu1` is missing on either side."""
    if old.get("bleu1") is None or new.get("bleu1") is None:
        return None
    out = {}
    for key, suffix in (("bleu1", ""), ("bleu1_nltk_bpe", "_nltk_bpe")):
        if old.get(key) is not None and new.get(key) is not None:
            out.update({key: old[key] - new[key], f"original_split{suffix}": old[key], f"new_split{suffix}": new[key]})
    return {**out, "original_record": record}


def drop_criteria(method: str, mode: str, drop: dict) -> dict:
    """The drop in points per scorer, and for teacher forcing the half-of-Yin test on the matched scorer."""
    out = {f"{method}_{mode}_drop_points": round(100 * drop["bleu1"], 2)}
    if "bleu1_nltk_bpe" in drop:
        out[f"{method}_{mode}_drop_points_nltk_bpe"] = round(100 * drop["bleu1_nltk_bpe"], 2)
    if mode == "tf" and MATCHED[method] in drop:  # Yin's original-test value is teacher-forced (inferred, their Table 6)
        out[f"{method}_tf_drop_same_sign_and_at_least_half_of_yin"] = drop[MATCHED[method]] >= YIN_DROP / 2
    return out


def build_split(pickle_root: Path, out_root: Path, log: Path) -> dict:
    man = out_root / "split_manifest.json"
    if not man.exists():
        script = (f"source {E._quote(str(E.HERE / 're_env.sh'))} wang && exec python -u "
                  f"{E._quote(str(E.HERE / 'make_disjoint_split.py'))} --pickle-root {E._quote(str(pickle_root))} "
                  f"--out-root {E._quote(str(out_root))}")
        with open(log, "w") as f:
            r = subprocess.run(["bash", "-c", script], stdout=f, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            raise SystemExit(f"make_disjoint_split failed, see {log}")
    m = json.loads(man.read_text())
    return {"manifest": str(man), "dropped_by_reason": m["dropped_by_reason"],
            "tasks": {d: {k: v[k] for k in ("n_slots_in", "n_slots_kept", "n_dropped", "dividers", "output_sha256")}
                      | {"splits": {sp: {k: x[k] for k in ("n_sentence_slots", "sha256_sentences_in_order")}
                                    for sp, x in v["splits"].items()}}
                      for d, v in m["tasks"].items()},
            "inputs": m["inputs"]}


def latest_full_record(method: str) -> tuple[Path | None, dict | None]:
    d = results_root() / E.FAMILY / method
    for p in sorted(d.glob("*.json"), reverse=True):
        if "smoke" in p.name:
            continue
        rec = json.loads(p.read_text())
        if rec.get("comparison"):
            return p, rec
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--methods", default="wang,t5")
    ap.add_argument("--seeds", default=",".join(map(str, E.SEEDS)))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--task-name", default="task1_task2_task3")
    ap.add_argument("--pickle-root", default=None, help="original-split pickles (default: $RE_DERIVED)")
    ap.add_argument("--split-root", default=None, help="default: <SYNAPTEXT_DATA>/zuco/derived/wang_disjoint")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--grad-ckpt", choices=["t5"], default=None,
                    help="gradient checkpointing for T5 training only (see E.GRAD_CKPT_NOTE)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="e25")
    args = ap.parse_args()
    device, gpu = E.device_from_bench(args.device, args.gpu)
    E.cpu_stage(device, args.resume)  # --device cpu: --resume re-aggregation only, no model on CPU
    methods = args.methods.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    data = Path(os.environ["SYNAPTEXT_DATA"])
    pickle_root = Path(args.pickle_root or os.environ.get("RE_DERIVED") or data / "zuco" / "derived" / "wang")
    split_root = Path(args.split_root or data / "zuco" / "derived" / "wang_disjoint")
    run_id = args.resume or new_run_id(args.tag + ("-smoke" if args.smoke else ""))
    raw = runs_root() / E.FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = build_split(pickle_root, split_root, raw / "make_disjoint_split.log")
    print(f"run {run_id}: split {json.dumps(split['dropped_by_reason'])}; device {device}", flush=True)
    home = E.make_home(raw / "home", split_root, args.task_name)

    per_seed, trains = {}, {}
    for seed in seeds:
        per_seed[seed] = {}
        for meth in methods:
            if meth == "wang":
                wd = raw / f"wang_BrainTranslator_s{seed}"
                tr = E.train("wang", "BrainTranslator", args.task_name, seed, 5e-05, 5e-07, args.epochs, args.batch,
                             wd, home, device)
                for v in E.VARIANTS:
                    for tf in (True, False):
                        per_seed[seed][f"wang_{v}_{'tf' if tf else 'ar'}"] = E.evaluate_wang(
                            tr, args.task_name, "BrainTranslator", v, tf, wd, home, device)
            elif meth == "t5":
                wd = raw / f"t5_T5Translator_EEG_s{seed}"
                tr = E.train("neuspeech", "T5Translator", args.task_name, seed, 2e-05, 2e-05, args.epochs,
                             args.batch, wd, home, device, train_input="EEG", grad_ckpt=args.grad_ckpt == "t5")
                for v in E.VARIANTS:
                    res = E.evaluate_neuspeech(tr, args.task_name, "T5Translator", "EEG", v, wd, home, device)
                    for mode in ("ar", "tf"):
                        per_seed[seed][f"t5_{v}_{mode}"] = res[mode]
            else:
                raise SystemExit(f"unknown method {meth}")
            trains[f"{meth}_s{seed}"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in tr.items()}
            for mode in ("ar", "tf"):
                r = per_seed[seed][f"{meth}_eeg_{mode}"]
                print(f"  seed {seed} {meth} eeg {mode}: BLEU-1 {r['bleu1']:.4f} n={r.get('n_test')} "
                      f"[{time.time() - t0:.0f}s]", flush=True)
            if not args.keep_checkpoints:
                E.drop_checkpoints(wd)
            (raw / "per_seed.json").write_text(json.dumps({"per_seed": per_seed, "train": trains}, indent=1))

    summary = E.summarise_cells(per_seed)
    summary.update(E.paired_gaps(per_seed, [(f"{m}_{mode}_eeg_minus_{c}", f"{m}_eeg_{mode}", f"{m}_{c}_{mode}")
                                            for m in methods for mode in ("ar", "tf")
                                            for c in ("noise", "zero", "shuffled")]))
    refs, crit = {}, {}
    for m in methods:
        ref_method, cells = REFS[m]
        p, rec = latest_full_record(ref_method)
        refs[m] = str(p) if p else None
        for mode in ("ar", "tf"):
            old = rec["summary"].get(cells[mode], {}) if rec else {}
            drop = drop_entry(old, summary.get(f"{m}_eeg_{mode}", {}), str(p))
            if drop is None:
                continue
            summary[f"{m}_drop_{mode}"] = drop
            crit.update(drop_criteria(m, mode, drop))
        for mode in ("ar", "tf"):
            sd = summary.get(f"{m}_eeg_{mode}", {}).get("bleu1_seed_sd")
            for c in ("noise", "zero", "shuffled"):
                g = summary.get(f"{m}_{mode}_eeg_minus_{c}", {}).get("bleu1")
                if g is not None and sd is not None:
                    crit[f"{m}_{mode}_eeg_beats_{c}_by_more_than_seed_sd"] = g > sd
    first = raw / (f"wang_BrainTranslator_s{seeds[0]}" if methods[0] == "wang" else f"t5_T5Translator_EEG_s{seeds[0]}")
    subjects = subjects_from_log(first / "train.log")
    full = not args.smoke and args.epochs == 30 and seeds == list(E.SEEDS)
    rows = E.compare_rows(E.FAMILY, METHOD, summary) if full else []
    wall = round(time.time() - t0)
    payload = {
        "experiment": "E2.5",
        "dataset": "ZuCo 1.0 (OSF q3zws) SR+NR+TSR, Wang v1 pickles cut to a sentence-disjoint split",
        "split": split,
        "pipeline": ("E2.2 recipe (wang: upstream Wang BrainTranslator, lr 5e-7) and E2.4 recipe (t5: upstream "
                     f"NeuSpeech T5Translator, train input EEG, lr 2e-5), {args.epochs} epochs, batch {args.batch}, "
                     "on the new split; controls via upstream_shim.py"),
        "split_units": {"all": "sentence, disjoint across tasks (C4): 80/10/10 in file order per task after "
                               "dropping cross-task duplicates and within-task repeats"},
        "metric": METRIC,
        "null": "no chance level; nulls are noise / zero / shuffled test input on the same checkpoint",
        "reference": {"yin_eeg2text_bleu1": {"original_test": 0.5122, "leak_free_test": 0.1741,
                                             "drop": round(YIN_DROP, 4),
                                             "decoding": ("not stated for Table 3; 51.22 equals the teacher-forced "
                                                          "column of Appendix E Table 6 (no-TF: 21.99); 17.41 has "
                                                          "no stated mode"),
                                             "scorer": ("not named by the paper; the comparison uses NLTK corpus BLEU "
                                                        "on BART subword tokens (bleu1_nltk_bpe): 51.22 is in arXiv v1 "
                                                        "(2023-12-18), and until 81470f7 (2024-03-25) the EEG-To-Text "
                                                        "code scored BLEU only this way (inferred from dates); 17.41 "
                                                        "first appears in arXiv v4"),
                                             "source": ("Yin et al., EMNLP 2025 (arXiv 2312.10987v4), Table 3, "
                                                        "split (a) (SPEC.md T8)")},
                      "original_split_records": refs},
        "seeds": seeds, "methods": methods, "epochs": args.epochs, "batch": args.batch, "device": device, "gpu": gpu,
        "subjects": subjects.get("union"), "subjects_per_task": subjects.get("per_task"),
        "n_participants": len(subjects.get("union") or []) or None,
        "raw_dir": str(raw), "train": trains, "wall_secs": wall,
        "invocations": E.invocations(E.record_path(METHOD, run_id, raw, args.smoke), raw, device, gpu, wall),
        "t5_training": E.t5_training(trains),
        "implementation_deviations": ([E.GRAD_CKPT_NOTE] if any(v["grad_checkpointing"]
                                                                for v in E.t5_training(trains).values()) else []),
        "summary": summary, "criteria": crit, "comparison": rows,
    }
    if args.smoke:
        path = raw / f"{run_id}.json"
        path.write_text(json.dumps(payload, indent=1, default=str))
    else:
        path = write_record(E.FAMILY, METHOD, run_id, payload)
    print(json.dumps({"criteria": crit, "comparison": rows}, indent=1))
    print(f"record: {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
