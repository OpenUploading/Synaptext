"""One NeuralBench experiment of Meta's Universal Brain Model, run with the authors' code (families/foundation/SPEC.md).

Runs inside envs/foundation_ubm (Python 3.12, neuralbench 0.5.0), started by run_ubm.py through its launcher, one
(task, adaptation, seed, condition) per process:

    python nb_driver.py --out DIR --device-type eeg --task typing --checkpoint hf://facebook/universal-brain-base@<rev>
                        --adaptation lpft_no-agg_attentive --seed 33 [--condition main|participant_heldout|shuffled_labels]
                        [--debug]

What it changes, and only through public hooks of NeuralBench, never its files:
- the checkpoint, passed as NeuralBench's own `checkpoint` argument (`hf://<repo>@<revision>`);
- `condition = participant_heldout`: the task's split replaced by NeuralBench's `SklearnSplit` by subject
  (validation 0.2, test 0.2, random state 33), a stricter held-out unit (docs/protocol.md §3, rule 1);
- `condition = shuffled_labels`: a Lightning callback permutes the targets within every training batch, so the model
  never sees a brain window with its own label (rule 5); validation and test keep the real labels;
- after the test pass on the best checkpoint, two more test passes of the same model: the brain input replaced by
  Gaussian noise with each window's per-channel mean and SD (`noise`), and by zeros (`zero`) (rule 5);
- eeg/speech only: the study read from the bench's layout of NEMAR nm000180 (`Brennan2019Nemar` in nemar_study.py, a subclass of
  NeuralFetch's `Brennan2019Hierarchical` that keeps the 31 of its 33 recordings NEMAR has; families/foundation/SPEC.md
  §6, "E9.3 in detail"), in place of the Globus download of Deep Blue v2 that the task names.

Each test pass writes `<out>/pred_<pass>.npz` (y_pred logits, y_true as NeuralBench gives it: one-hot for typing) and
`<out>/pred_<pass>.csv` (one row per test window: id, timeline, start, subject, sentence, key or word, story position),
aligned row by row. Retrieval (an output wider than WIDE columns, eeg/speech: 4,096) keeps y_pred as float16 and, in
place of each window's target, the retrieval set NeuralBench ranks against: the mean target of each stimulus id
(`set_targets`, `set_stimulus_id`), with each window's `stimulus_id`. `<out>/events_split.csv` holds
every trigger event of the task with its split (train, val, test), so the audit can check that no sentence is in two
partitions. `<out>/result.json` holds NeuralBench's returned test metrics and the config that ran.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

PASSES = ("main", "noise", "zero")
CONDITIONS = ("main", "participant_heldout", "shuffled_labels")
PARTICIPANT_SPLIT = {"name": "SklearnSplit", "split_by": "subject", "valid_split_ratio": 0.2,
                     "test_split_ratio": 0.2, "valid_random_state": 33, "test_random_state": 33}
TRIGGER_FIELDS = ("sentence", "text", "button", "subject", "sequence_id", "word_id")
WIDE = 256   # outputs wider than this are retrieval embeddings: stored as float16, targets as the retrieval set
# eeg/speech: NeuralFetch's Brennan2019Hierarchical reads Deep Blue v2 through Globus (credentials required) and expects
# 33 recordings; the bench lays NEMAR nm000180 out in its layout (families/foundation/brennan_layout.py), 31 of them.
NEMAR_STUDY = "Brennan2019Nemar"
NEMAR_RECORDINGS = 31


def window_id(timeline, start) -> str:
    """One test window, by its recording and trigger time: the key that joins predictions and the split table."""
    return f"{timeline}|{float(start):.3f}"


def perturb(x, kind: str, generator=None):
    """The brain input of a control pass: zeros, or Gaussian noise with each window's per-channel mean and SD over
    time (the last axis). Shape and dtype are kept."""
    import torch

    if kind == "zero":
        return torch.zeros_like(x)
    if kind == "noise":
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        sd = xf.std(dim=-1, keepdim=True)
        noise = torch.randn(xf.shape, generator=generator, device="cpu").to(xf.device)
        return (mean + sd * noise).to(x.dtype)
    raise ValueError(kind)


def retrieval_set(targets, stimulus):
    """NeuralBench's retrieval set (neuraltrain RetrievalSetMetric): the mean target of each stimulus id, in the order
    of the sorted ids. float32, as the metric scores."""
    import numpy as np

    targets = np.asarray(targets, np.float64).reshape(len(targets), -1)
    ids, inverse = np.unique(np.asarray(stimulus), return_inverse=True)
    sums = np.zeros((len(ids), targets.shape[1]))
    np.add.at(sums, inverse, targets)
    return ids, (sums / np.bincount(inverse)[:, None]).astype(np.float32)


def register_nemar_study():
    """`Brennan2019Nemar` (nemar_study.py), registered in NeuralSet's study registry by importing it. It lives in a
    module of its own so that it pickles by reference into NeuralSet's worker processes. The env runs this file with
    -I, which leaves its folder off sys.path; the folder is added, and worker processes inherit or receive it."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import nemar_study

    assert nemar_study.NAME == NEMAR_STUDY and nemar_study.RECORDINGS == NEMAR_RECORDINGS
    return nemar_study.Brennan2019Nemar


def cap_memory() -> float | None:
    """synaptext.gpu.cap_memory, inlined (the env runs this file with -I, so the bench package is not importable): cap
    this process's CUDA memory at SYNAPTEXT_GPU_MEM_MIB on a shared card."""
    raw = os.environ.get("SYNAPTEXT_GPU_MEM_MIB", "").strip()
    if not raw:
        return None
    import torch

    if not torch.cuda.is_available():
        return None
    total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
    frac = min(1.0, int(raw) / total_mib)
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    return frac


def make_callbacks():
    """The Lightning callbacks, built inside the env (lightning is not in the core env)."""
    import numpy as np
    import torch
    from lightning.pytorch.callbacks import Callback

    class Collector(Callback):
        """Every test window's prediction, target, subject and trigger fields, in the order of the test loader;
        with `kind` set, the brain input of each test batch is replaced first (noise or zero)."""

        def __init__(self, kind: str | None = None, seed: int = 0):
            self.kind = kind
            self.gen = torch.Generator().manual_seed(seed)
            self.loaders = None
            self.reset()

        def reset(self):
            self.y_pred, self.y_true, self.subject, self.stimulus, self.rows = [], [], [], [], []

        def on_test_epoch_start(self, trainer, pl_module):
            self.reset()
            self.loaders = trainer.test_dataloaders

        def on_test_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
            if self.kind is not None:
                batch.data["neuro"] = perturb(batch.data["neuro"], self.kind, self.gen)

        def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
            y_pred, y_true = outputs
            self.y_pred.append(y_pred.detach().float().cpu().numpy())
            self.y_true.append(y_true.detach().cpu().numpy())
            subj = batch.data.get("subject_id")
            n = len(batch.segments)
            self.subject.append(np.full(n, -1) if subj is None else subj.detach().cpu().reshape(-1).numpy())
            stim = batch.data.get("stimulus_id")
            self.stimulus.append(np.full(n, -1) if stim is None else stim.detach().cpu().reshape(-1).numpy())
            for seg in batch.segments:
                trig = getattr(seg, "trigger", None)
                start = getattr(trig, "start", float("nan"))
                row = {"id": window_id(seg.timeline, start), "timeline": seg.timeline, "start": start}
                for f in TRIGGER_FIELDS:
                    row[f] = getattr(trig, f, None)
                self.rows.append(row)

        def save(self, out: Path, name: str):
            import pandas as pd

            y_pred, y_true = np.concatenate(self.y_pred), np.concatenate(self.y_true)
            subject, stimulus = np.concatenate(self.subject), np.concatenate(self.stimulus)
            if y_pred.ndim == 2 and y_pred.shape[1] > WIDE:
                set_stim, set_targets = retrieval_set(y_true, stimulus)
                np.savez(out / f"pred_{name}.npz", y_pred=y_pred.astype(np.float16), subject_id=subject,
                         stimulus_id=stimulus, set_targets=set_targets, set_stimulus_id=set_stim)
            else:
                np.savez(out / f"pred_{name}.npz", y_pred=y_pred, y_true=y_true, subject_id=subject,
                         stimulus_id=stimulus)
            pd.DataFrame(self.rows).to_csv(out / f"pred_{name}.csv", index=False)

    class ShuffleTrainTargets(Callback):
        """Targets permuted within every training batch: the model learns no pairing of brain window and label."""

        def __init__(self, seed: int):
            self.gen = torch.Generator().manual_seed(seed)

        def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
            y = batch.data["target"]
            batch.data["target"] = y[torch.randperm(len(y), generator=self.gen).to(y.device)]

    return Collector, ShuffleTrainTargets


def build_experiment(args):
    from neuralbench.experiment_config import build_experiment_configs
    from neuralbench.main import Experiment

    Collector, ShuffleTrainTargets = make_callbacks()
    nemar = (args.device_type, args.task) == ("eeg", "speech")
    if nemar:
        register_nemar_study()
    configs = build_experiment_configs(args.device_type, args.task, model=f"universal_brain_{args.device_type}",
                                       checkpoint=args.checkpoint, downstream_wrapper=args.adaptation,
                                       debug=args.debug, cluster=None)
    chosen = [c for c in configs if int(c.get("seed", -1)) == args.seed] or (configs[:1] if args.debug else [])
    if len(chosen) != 1:
        raise SystemExit(f"expected one config for seed {args.seed}, got seeds {[c.get('seed') for c in configs]}")
    cfg = chosen[0]   # an exca ConfDict: dotted keys address nested fields
    # --checkpoint reaches the model as UniversalBrain.adapt_neuralbench_config moves it: check that it did
    if cfg.get("brain_model_config.checkpoint") != args.checkpoint:
        raise SystemExit(f"brain_model_config.checkpoint is {cfg.get('brain_model_config.checkpoint')!r}, "
                         f"not {args.checkpoint!r}")
    cfg["seed"] = args.seed
    cfg["infra.cluster"] = None          # in this process: the callbacks below are closures
    cfg["save_test_predictions"] = False  # the bench's Collector writes them, with the trigger fields
    cfg["delete_checkpoints_on_exit"] = True
    if nemar:
        if cfg.get("data.study.source.name") != "Brennan2019Hierarchical":
            raise SystemExit(f"eeg/speech reads {cfg.get('data.study.source.name')!r}, not Brennan2019Hierarchical")
        cfg["data.study.source.name"] = NEMAR_STUDY
    if args.condition == "participant_heldout":
        study = cfg["data.study"]
        study.pop("split")               # replaced whole: a merge would keep SimilaritySplit's fields
        study["split"] = dict(PARTICIPANT_SPLIT)

    main = Collector(None)
    controls = {k: Collector(k, seed=args.seed) for k in PASSES[1:]}
    shuffle = ShuffleTrainTargets(args.seed) if args.condition == "shuffled_labels" else None

    class BenchExperiment(Experiment):
        """NeuralBench's Experiment with the bench's callbacks: the main test pass collected, then the noise and zero
        passes of the same model (the best checkpoint's weights, loaded by the main test pass) on the same test
        loader, before NeuralBench deletes the checkpoint."""

        def setup_trainer(self, is_test: bool = False, limit_train_batches=None):
            trainer = super().setup_trainer(is_test=is_test, limit_train_batches=limit_train_batches)
            if is_test:
                trainer.callbacks.append(main)
            elif shuffle is not None:
                trainer.callbacks.append(shuffle)
            return trainer

        def _cleanup(self, trainer):
            if trainer.global_rank == 0 and main.loaders is not None:
                for kind, col in controls.items():
                    tester = Experiment.setup_trainer(self, is_test=True)   # NeuralBench's test trainer, no `main`
                    tester.callbacks.append(col)
                    tester.test(self._brain_module, dataloaders=main.loaders, verbose=False)
                    print(f"[nb_driver] {kind} pass: {sum(len(r) for r in col.y_true)} windows", flush=True)
            super()._cleanup(trainer)

    return BenchExperiment(**cfg), cfg, main, controls


def events_split(exp, out: Path) -> int:
    """Every trigger event of the task with its split, for the audit's leakage check."""
    events = exp.data.study.run()
    trig = exp.data.trigger_event_type
    types = [trig] if isinstance(trig, str) else list(trig)
    ev = events[events.type.isin(types)].copy()
    cols = [c for c in ("timeline", "start", "split", "subject", "sentence", "text", "button", "sequence_id",
                        "word_id") if c in ev.columns]
    ev = ev[cols]
    ev.insert(0, "id", [window_id(t, s) for t, s in zip(ev.timeline, ev.start)])
    ev.to_csv(out / "events_split.csv", index=False)
    return len(ev)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device-type", required=True, choices=["eeg", "meg", "ieeg", "fmri", "fnirs"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--adaptation", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--condition", default="main", choices=CONDITIONS)
    ap.add_argument("--debug", action="store_true", help="NeuralBench's debug mode: a small subset, one seed")
    ap.add_argument("--prepare-only", action="store_true",
                    help="build the study and extractors (fills NeuralBench's cache on CPU) and exit; no model")
    args = ap.parse_args(argv)
    if not os.environ.get("NEURALBENCH_CONFIG"):
        raise SystemExit("NEURALBENCH_CONFIG is not set (run_ubm.py writes it)")
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exp, cfg, main_col, controls = build_experiment(args)
    if args.prepare_only:
        loaders = exp.data.prepare()
        print(f"[nb_driver] prepared: {({k: len(v.dataset) for k, v in loaders.items()})} windows "
              f"in {time.time() - t0:.0f} s", flush=True)
        return 0
    frac = cap_memory()
    if frac is not None:
        print(f"[nb_driver] CUDA memory capped at {frac:.3f} of the card (SYNAPTEXT_GPU_MEM_MIB)", flush=True)
    (args.out / "config.json").write_text(json.dumps(cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg),
                                                     indent=1, default=str) + "\n")
    metrics = exp.run()
    if not main_col.y_true:
        raise SystemExit("the test pass collected no window (a cached run? the cache folder must be fresh)")
    main_col.save(args.out, "main")
    for kind, col in controls.items():
        col.save(args.out, kind)
    n_events = events_split(exp, args.out)
    result = {"metrics": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                          for k, v in dict(metrics).items()},
              "n_test_windows": int(sum(len(r) for r in main_col.y_true)), "n_trigger_events": n_events,
              "args": {k: str(v) for k, v in vars(args).items()}, "wall_s": round(time.time() - t0, 1),
              "python": sys.version.split()[0]}
    (args.out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"[nb_driver] done: {result['metrics']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
