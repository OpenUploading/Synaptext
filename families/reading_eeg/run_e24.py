"""E2.4: NeuSpeech EEG-To-Text (Jo et al.): BART and T5, training input x test input (EEG / noise), 3 seeds.

Upstream NeuSpeech/EEG-To-Text (upstream.lock; no patch: the shim maps its pickle paths), run unmodified
through upstream_shim.py on ZuCo 1.0 SR+NR+TSR (Jo et al. Table 2's task set; the SR+NR+NRv2 set of their
Table 3 waits for ZuCo 2.0):
  models       BrainTranslator (facebook/bart-large) and T5Translator (t5-large), the upstream scripts' recipe:
               --one_step --pretrained, SGD momentum 0.9, lr 2e-5, 30 epochs, batch 32, lowest dev loss kept;
  train input  EEG, or noise (upstream --train_input noise: one N(0, 1) tensor per sample, drawn once);
  test input   EEG or noise (--test_input), plus zero and shuffled (controls C2, C3) for EEG-trained models.
Each upstream eval pass scores teacher-forced (tf) and generate() (ar: num_beams 5, do_sample=True,
repetition_penalty 5.0, no_repeat_ngram_size 2, max_length 56; eval seed 20) outputs together.
BLEU is upstream's NLTK corpus_bleu on subword tokens, as a fraction.

Summary cells are <model>_<train>_<test>_<mode>, e.g. t5_eeg_noise_ar. Targets: every Table 2 BLEU-1 cell of
Jo et al. arXiv 2405.06459v4 (16 cells), within 2 points; and the EEG-vs-noise ordering. Held-out unit:
sentence within task (upstream unique_sent 80/10/10). No chance level; nulls are the noise / zero / shuffled
inputs.

Usage:
  synaptext run E2.4 --gpu <card> -- --device cuda [--models t5] [--grad-ckpt t5] [--resume <run_id>]
  smoke (it trains, so on a GPU): synaptext run E2.4 --gpu <card> -- --device cuda --smoke --pickle-root <mini> --epochs 1 \
      --seeds 312
  CPU (no model): python -m families.reading_eeg.run_e24 --device cpu --resume <run_id>   # re-scores a finished run only
"""
import argparse
import json
import os
import time
from pathlib import Path

from synaptext.paths import runs_root
from synaptext.records import new_run_id, write_record
from families.reading_eeg import eeg2text as E
from families.reading_eeg.run_e22 import subjects_from_log

METHOD = "neuspeech_e24"
MODELS = {"t5": "T5Translator", "bart": "BrainTranslator"}
TRAIN_INPUTS = ("EEG", "noise")


def criteria(summary: dict, models: list[str]) -> dict:
    out = {}
    for m in models:
        for mode in ("ar", "tf"):
            ee, nn = summary.get(f"{m}_eeg_eeg_{mode}", {}), summary.get(f"{m}_noise_noise_{mode}", {})
            if ee.get("bleu1") is not None and nn.get("bleu1") is not None:
                out[f"{m}_{mode}_eeg_eeg_minus_noise_noise_points"] = round(100 * (ee["bleu1"] - nn["bleu1"]), 2)
                sd = ee.get("bleu1_seed_sd")
                if sd is not None:
                    out[f"{m}_{mode}_eeg_eeg_beats_noise_noise_by_more_than_seed_sd"] = ee["bleu1"] - nn["bleu1"] > sd
            for ctl in ("noise", "zero", "shuffled"):
                g = summary.get(f"{m}_{mode}_eeg_minus_{ctl}")
                if g and g.get("bleu1") is not None and ee.get("bleu1_seed_sd") is not None:
                    out[f"{m}_{mode}_eeg_beats_{ctl}_input_by_more_than_seed_sd"] = g["bleu1"] > ee["bleu1_seed_sd"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu", type=int, default=None, help="not used under bench (bench picks the card)")
    ap.add_argument("--models", default="t5,bart")
    ap.add_argument("--train-inputs", default=",".join(TRAIN_INPUTS))
    ap.add_argument("--seeds", default=",".join(map(str, E.SEEDS)))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--task-name", default="task1_task2_task3")
    ap.add_argument("--pickle-root", default=None)
    ap.add_argument("--controls", default="zero,shuffled", help="extra test inputs for EEG-trained models")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--grad-ckpt", choices=["t5"], default=None,
                    help="gradient checkpointing for T5 training only (see E.GRAD_CKPT_NOTE)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="e24")
    args = ap.parse_args()
    device, gpu = E.device_from_bench(args.device, args.gpu)
    E.cpu_stage(device, args.resume)  # --device cpu: --resume re-aggregation only, no model on CPU
    models = args.models.split(",")
    train_inputs = args.train_inputs.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    controls = [c for c in args.controls.split(",") if c]
    pickle_root = Path(args.pickle_root or os.environ.get("RE_DERIVED")
                       or Path(os.environ["SYNAPTEXT_DATA"]) / "zuco" / "derived" / "wang")
    run_id = args.resume or new_run_id(args.tag + ("-smoke" if args.smoke else ""))
    raw = runs_root() / E.FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    home = E.make_home(raw / "home", pickle_root, args.task_name)
    print(f"run {run_id}: device {device}, models {models}, train inputs {train_inputs}, seeds {seeds}", flush=True)

    t0 = time.time()
    per_seed, trains = {}, {}
    for seed in seeds:  # seed-major: one full 2x2 per seed before the next seed
        per_seed[seed] = {}
        for m in models:
            for ti in train_inputs:
                wd = raw / f"{MODELS[m]}_{ti}_s{seed}"
                tr = E.train("neuspeech", MODELS[m], args.task_name, seed, 2e-05, 2e-05, args.epochs, args.batch,
                             wd, home, device, train_input=ti, grad_ckpt=args.grad_ckpt == "t5")
                trains[f"{m}_{ti.lower()}_s{seed}"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in tr.items()}
                variants = ["eeg", "noise"] + (controls if ti == "EEG" else [])
                for v in variants:
                    res = E.evaluate_neuspeech(tr, args.task_name, MODELS[m], ti, v, wd, home, device)
                    for mode in ("ar", "tf"):
                        cell = f"{m}_{ti.lower()}_{v}_{mode}"
                        per_seed[seed][cell] = res[mode]
                        r = res[mode]
                        print(f"  seed {seed} {cell}: BLEU-1 {r['bleu1']:.4f} BLEU-4 {r['bleu4']:.4f} "
                              f"n={r.get('n_test')} distinct={r.get('n_distinct_predictions')} "
                              f"[{time.time() - t0:.0f}s]", flush=True)
                if not args.keep_checkpoints:
                    E.drop_checkpoints(wd)
                (raw / "per_seed.json").write_text(json.dumps({"per_seed": per_seed, "train": trains}, indent=1))

    summary = E.summarise_cells(per_seed)
    summary.update(E.paired_gaps(per_seed, [(f"{m}_{mode}_eeg_minus_{c}", f"{m}_eeg_eeg_{mode}", f"{m}_eeg_{c}_{mode}")
                                            for m in models for mode in ("ar", "tf") for c in ["noise"] + controls]))
    subjects = subjects_from_log(raw / f"{MODELS[models[0]]}_{train_inputs[0]}_s{seeds[0]}" / "train.log")
    full = not args.smoke and args.epochs == 30 and seeds == list(E.SEEDS)
    rows = E.compare_rows(E.FAMILY, METHOD, summary) if full else []
    wall = round(time.time() - t0)
    payload = {
        "experiment": "E2.4",
        "dataset": "ZuCo 1.0 (OSF q3zws) SR+NR+TSR, Wang v1 pickles (families/reading_eeg/preprocess.sh)",
        "pipeline": ("upstream NeuSpeech/EEG-To-Text (upstream.lock) through upstream_shim.py, which maps its pickle "
                     "paths; --one_step --pretrained, SGD momentum 0.9, lr 2e-5, "
                     f"{args.epochs} epochs, batch {args.batch}; checkpoint = lowest dev loss; eval batch 1; "
                     "ar = generate(num_beams=5, do_sample=True, repetition_penalty=5.0, no_repeat_ngram_size=2, "
                     "max_length=56)"),
        "split_units": {"all": "sentence within task: upstream unique_sent, 80/10/10 in file order per task"},
        "metric": "NLTK corpus_bleu on subword tokens (fraction); ROUGE-1 (rouge package, fraction); WER (fraction)",
        "null": "no chance level for generated text; nulls are noise / zero / shuffled test input and noise training",
        "seeds": seeds, "seed_note": "training seed (312 = upstream); eval seed is upstream's 20 for every run",
        "models": {m: MODELS[m] for m in models}, "train_inputs": train_inputs, "controls": controls,
        "epochs": args.epochs, "batch": args.batch, "task_name": args.task_name, "device": device, "gpu": gpu,
        "subjects": subjects.get("union"), "subjects_per_task": subjects.get("per_task"),
        "n_participants": len(subjects.get("union") or []) or None,
        "pickle_root": str(pickle_root), "raw_dir": str(raw), "train": trains, "wall_secs": wall,
        "invocations": E.invocations(E.record_path(METHOD, run_id, raw, args.smoke), raw, device, gpu, wall),
        "t5_training": E.t5_training(trains),
        "implementation_deviations": ([E.GRAD_CKPT_NOTE] if any(v["grad_checkpointing"]
                                                                for v in E.t5_training(trains).values()) else []),
        "summary": summary, "criteria": criteria(summary, models), "comparison": rows,
    }
    if args.smoke:
        path = raw / f"{run_id}.json"
        path.write_text(json.dumps(payload, indent=1, default=str))
    else:
        path = write_record(E.FAMILY, METHOD, run_id, payload)
    print(json.dumps({"criteria": payload["criteria"], "comparison": rows}, indent=1))
    print(f"record: {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
