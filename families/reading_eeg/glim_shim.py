"""Run the pinned upstream GLIM test.py or train.py (justin-xzliu/GLIM@e1f202c) with a file logger, the bench's input
controls (test) and resume after preemption (train).

Runs inside envs/reading_eeg_glim (Python 3.9, torch 2.3.1, lightning 2.4.0), from a run directory that holds
  data/tmp/zuco_eeg_label_8variants.df          -> the STEP4 output (glim_prep.sh; a test-only copy is equivalent:
                                                   ZuCoDataset(df, 'test') keeps only phase == 'test' rows, in order)
  checkpoints/glim-zuco-epoch=199-step=49600.ckpt -> the official checkpoint (E2.1) or a retrained one (E2.6)
because upstream test.py reads both through those relative paths. test.py itself runs unmodified via runpy as
__main__, so its seed (42), precision (bf16-mixed), batch size (24), data module, checkpoint loading (strict=False)
and every metric in GLIM.test_step / cal_and_log are upstream's. The shim adds only:

  logger     lightning's WandbLogger is replaced by FileLogger before test.py imports it: every logged metric goes to
             metrics.json, the 'test/Samples' table (one row per test sample: generated text, the 8 target variants,
             the per-sample BLEU / ROUGE and classification outputs) to samples.json and samples.pkl. Upstream logs
             nothing else, so nothing is lost and wandb is never contacted.
  order      GLIM.test_step is wrapped (it then calls the original) to note, per test batch, each sample's text uid,
             (task, dataset, subject) prompt, raw task key and raw input text. cal_and_log orders its table by
             group key (task-dataset-subject-rawtask, sorted) and keeps batch order inside a group, so the notes,
             ordered the same way, give each table row its text uid; subject and raw task key are checked row by row.
  --variant  eeg       the upstream test as is;
             noise     upstream's own noise test: GLIMDataModule(eval_noise_input=True) (standard normal EEG, numpy
                       seed 42, mask all ones), forced because test.py hard-codes False;
             zero      every test EEG array set to 0, masks unchanged (control C2);
             shuffled  each test sample gets the EEG and mask of a sample with a different text uid, from the same
                       participant where possible (upstream_shim.derange, seed 0); prompts and targets unchanged
                       (control C3). The pairing goes to pairs.json.

The command refuses to start without a usable CUDA device: no model decoding on CPU
(test.py would itself fail on accelerator='gpu'). SYNAPTEXT_GPU_MEM_MIB caps this process's CUDA memory when set, and the
peak memory is printed at exit (upstream_shim helpers).

`train` (E2.6) runs upstream train.py unmodified as __main__ (run_as_main), from a run directory that holds
  data/tmp/zuco_eeg_label_8variants.df          -> the full STEP4 output (train, val and test rows)
so its seed (42), devices ([0..7]: eight GPUs, DDP), batch size (72 per GPU), 200 epochs, bf16-mixed, lr, model
configuration, full validation every 10 epochs and ModelCheckpoint (every 10 epochs, all kept, in
logger.experiment.dir + '-checkpoints') are upstream's. The shim adds only:

  logger     the same FileLogger (metrics.json holds the last value of every key; metrics.jsonl every logged step;
             each full validation's 'full_val/Samples' table goes to full_val_samples_NN.json). Its experiment.dir is
             --out on every rank, so the checkpoints go to <out>-checkpoints.
  ledger     after ModelCheckpoint saves a checkpoint, rank 0 appends a line to <out>/checkpoint_ledger.jsonl: the run
             id (--run-id), the attempt, the file name, epoch and global step. Only this run's ledger lines make a
             checkpoint a resume candidate: a file in <out>-checkpoints that the ledger does not list for this run id
             (another run's, a smoke test's, or one whose ledger line a crash cut off) is never resumed from, only
             reported. A fresh run has no ledger, so its first invocation always starts from scratch.
  resume     Trainer.fit is wrapped: training resumes from the newest ledger-listed checkpoint whose file loads and
             holds the ledger's epoch and step (a copy cut short by a preemption is skipped). GLIM.on_save_checkpoint
             drops the frozen flan-t5-large weights from every checkpoint, so the keys are checked before resuming:
             the checkpoint must hold exactly the model's other weights; then the model's strict_loading is switched
             off, which only lets the text model (loaded from the hub in setup()) stay as loaded.
  record     each invocation appends to <out>/resume_history.jsonl (attempt, what it resumed from, what it skipped or
             ignored); rank 0 writes <out>/train_done.json at the end: global step, epochs, world size, wall time,
             the ledger's checkpoints and the whole resume history. Each rank's CUDA peak goes to its log.

Lightning starts ranks 1-7 by running sys.argv again (its subprocess launcher), so train.py is executed in place
(run_as_main) rather than through runpy, which would put train.py in sys.argv[0]: every rank then runs the shim and
gets the same logger and resume. The shim refuses to start with fewer than eight visible GPUs, as train.py would
fail on devices=[0..7], and never caps CUDA memory in train mode (a cap would open a CUDA context on GPU 0 from every
rank; bench's gate only grants idle cards for this experiment).

Usage (the run modules start it; see run_e21.py and run_e26.py):
  source families/reading_eeg/re_env.sh glim && cd <run dir> && \
    python families/reading_eeg/glim_shim.py test --src $RE_GLIM_SRC --variant eeg --out <dir>
  source families/reading_eeg/re_env.sh glim && cd <train dir> && \
    python families/reading_eeg/glim_shim.py train --src $RE_GLIM_SRC --out <dir> --run-id <run id> --attempt <n>
"""
import argparse
import json
import os
import pickle
import re
import runpy
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import upstream_shim as U  # noqa: E402  (stdlib-only helpers: derange, CUDA checks, memory cap)

VARIANTS = ("eeg", "noise", "zero", "shuffled")
SAMPLES_KEY = "test/Samples"
VAL_SAMPLES_KEY = "full_val/Samples"   # GLIM.on_validation_epoch_end -> cal_and_log(prefix='full_val'), training only
TRAIN_DEVICES = 8          # upstream train.py: devices = [0, 1, 2, 3, 4, 5, 6, 7]
CKPT_RE = re.compile(r"epoch=(\d+)-step=(\d+)(?:-v(\d+))?\.ckpt$")
LEDGER = "checkpoint_ledger.jsonl"     # in <out>: one line per checkpoint this run saved (rank 0, after the save)
HISTORY = "resume_history.jsonl"       # in <out>: one line per invocation of `train`


def plain(v):
    """A JSON-able copy of one table cell: tensors and numpy scalars to numbers, tuples to lists, dicts recursively."""
    if hasattr(v, "item") and getattr(v, "ndim", 0) == 0:
        return v.item()
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, dict):
        return {k: plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    return v


def group_key(prompt, raw_task):
    """cal_and_log's group key: f"{task prompt}-{dataset}-{subject}-{raw task key}"."""
    return f"{prompt[0]}-{prompt[1]}-{prompt[2]}-{raw_task}"


def order_notes(notes):
    """The notes of all test batches in the order of cal_and_log's table: sorted by group key, batch order within."""
    by = {}
    for n in notes:
        by.setdefault(group_key(n["prompt"], n["raw_task"]), []).append(n)
    return [n for k in sorted(by) for n in by[k]]


def make_file_logger(out: Path):
    from lightning.pytorch.loggers.logger import Logger
    from lightning.pytorch.utilities import rank_zero_only

    class _Experiment:
        """Stands in for wandb's run object: GLIM.define_metrics calls define_metric on it."""
        dir = str(out)

        def define_metric(self, *a, **kw):
            return None

    class FileLogger(Logger):
        def __init__(self, *a, **kw):
            super().__init__()
            self.wandb_kwargs = {k: str(v) for k, v in kw.items()}
            self.metrics = {}
            self.val_tables = len(list(out.glob("full_val_samples_*.json")))   # numbering continues after a resume
            out.mkdir(parents=True, exist_ok=True)

        @property
        def name(self):
            return "bench-file-logger"

        @property
        def version(self):
            return 0

        @property
        def save_dir(self):
            return str(out)

        @property
        def experiment(self):
            return _Experiment()

        @rank_zero_only
        def log_hyperparams(self, params, *a, **kw):
            p = params if isinstance(params, dict) else vars(params)
            (out / "hparams.json").write_text(json.dumps(dict(p), indent=1, default=str))

        @rank_zero_only
        def log_metrics(self, metrics, step=None):
            m = {k: float(v) for k, v in metrics.items()}
            self.metrics.update(m)
            (out / "metrics.json").write_text(json.dumps(self.metrics, indent=1, sort_keys=True))
            with open(out / "metrics.jsonl", "a") as f:
                f.write(json.dumps({"step": step, **m}) + "\n")

        def log_table(self, key, columns=None, data=None, dataframe=None, step=None):
            rows = [{k: plain(v) for k, v in r.items()} for r in dataframe.to_dict("records")]
            if key == SAMPLES_KEY:
                with open(out / "samples.pkl", "wb") as f:
                    pickle.dump(dataframe, f)
                (out / "samples.json").write_text(json.dumps(rows, ensure_ascii=False))
                print(f"[glim_shim] {len(rows)} sample rows -> {out / 'samples.json'}", flush=True)
                return
            if key != VAL_SAMPLES_KEY:
                raise ValueError(f"unexpected table {key}")
            # training: GLIM's full validation (epoch 0, then every 10 epochs) logs its sample table on rank 0
            self.val_tables += 1
            path = out / f"full_val_samples_{self.val_tables:02d}.json"
            path.write_text(json.dumps(rows, ensure_ascii=False))
            print(f"[glim_shim] full validation table {self.val_tables}: {len(rows)} rows -> {path.name}", flush=True)

    return FileLogger


def install_logger(out: Path):
    import lightning.pytorch.loggers as loggers
    loggers.WandbLogger = make_file_logger(out)


def install_order_notes(notes: list):
    """Wrap GLIM.test_step to note each test sample's identity before upstream processes the batch."""
    from model.glim import GLIM
    orig = GLIM.test_step

    def test_step(self, batch, batch_idx):
        tasks, datasets, subjects = batch["prompt"]
        for i in range(len(batch["text uid"])):
            uid = batch["text uid"][i]
            notes.append({"batch": batch_idx, "text_uid": int(uid.item() if hasattr(uid, "item") else uid),
                          "prompt": [tasks[i], datasets[i], subjects[i]], "raw_task": batch["raw task key"][i],
                          "raw_input_text": batch["raw input text"][i]})
        return orig(self, batch, batch_idx)

    GLIM.test_step = test_step


def install_variant(variant: str, out: Path):
    import numpy as np
    import data.datamodule as dm

    if variant == "noise":
        base = dm.GLIMDataModule

        class NoiseDataModule(base):
            def __init__(self, *a, **kw):
                kw["eval_noise_input"] = True  # upstream's noise test (test.py passes False)
                super().__init__(*a, **kw)

        dm.GLIMDataModule = NoiseDataModule
        return
    if variant not in ("zero", "shuffled"):
        return
    base_ds = dm.ZuCoDataset

    class VariantDataset(base_ds):
        def __init__(self, df, phase, eval_noise_input=False):
            super().__init__(df, phase, eval_noise_input)
            if phase != "test":
                return
            d = self.data
            info = {"variant": variant, "n_samples": len(d["eeg"])}
            if variant == "zero":
                d["eeg"] = [np.zeros_like(e) for e in d["eeg"]]
            else:
                keys = [int(u) for u in d["text uid"]]
                subjects = [p[2] for p in d["prompt"]]
                donor = U.derange(keys, subjects)
                d["eeg"] = [d["eeg"][j] for j in donor]
                d["mask"] = [d["mask"][j] for j in donor]
                info.update(shuffle_seed=U.SHUFFLE_SEED,
                            same_subject_fraction=sum(subjects[j] == subjects[k] for k, j in enumerate(donor)) / len(donor),
                            n_same_text=sum(keys[j] == keys[k] for k, j in enumerate(donor)),
                            pairs=[[k, j] for k, j in enumerate(donor)])
            (out / "pairs.json").write_text(json.dumps(info))
            print(f"[glim_shim] test set changed: {variant}, {info['n_samples']} samples", flush=True)

    dm.ZuCoDataset = VariantDataset


def attach_uids(out: Path, notes: list):
    """Add text_uid and raw_input_text to every samples.json row, from the batch notes in table order."""
    rows = json.loads((out / "samples.json").read_text())
    ordered = order_notes(notes)
    if len(rows) != len(ordered):
        raise SystemExit(f"table has {len(rows)} rows but {len(ordered)} samples were tested")
    for r, n in zip(rows, ordered):
        if (r["Subject"], r["Raw Task Key"]) != (n["prompt"][2], n["raw_task"]):
            raise SystemExit(f"row order check failed: {r['Subject']}/{r['Raw Task Key']} vs {n}")
        r["text_uid"], r["raw_input_text"], r["batch"] = n["text_uid"], n["raw_input_text"], n["batch"]
    (out / "samples.json").write_text(json.dumps(rows, ensure_ascii=False))
    (out / "batches.json").write_text(json.dumps(notes, ensure_ascii=False))
    print(f"[glim_shim] text uids attached to {len(rows)} rows", flush=True)


def resume_key_problem(model_keys, ckpt_keys):
    """Why a checkpoint cannot resume this model, or None. GLIM drops every 'text_model' key when it saves and builds
    the text model in setup(), so the checkpoint must hold exactly the model's other weights."""
    want = {k for k in model_keys if "text_model" not in k}
    got = set(ckpt_keys)
    if "text_model" in " ".join(got):
        return "the checkpoint holds text_model weights, which GLIM.on_save_checkpoint drops"
    missing, extra = sorted(want - got), sorted(got - want)
    if missing or extra:
        return f"missing {len(missing)} keys {missing[:3]}, unexpected {len(extra)} keys {extra[:3]}"
    return None


def read_jsonl(path) -> list:
    """The lines of a JSON-lines file; a line cut short (a preemption during the state copy) is dropped."""
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def append_jsonl(path, row: dict):
    with open(path, "a") as f:
        f.write(json.dumps(row, default=str) + "\n")


def ledger_line(run_id: str, attempt: int, name: str, epoch: int, global_step: int) -> dict:
    return {"run_id": run_id, "attempt": attempt, "checkpoint": name, "epoch": int(epoch),
            "global_step": int(global_step), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def recorded_checkpoints(out: Path, ckdir: Path, run_id: str) -> list:
    """This run's own checkpoints, newest first by (epoch, step, version): the ledger lines of run_id whose file is in
    ckdir. Nothing else is ever a resume candidate."""
    seen = {}
    for e in read_jsonl(Path(out) / LEDGER):
        name = str(e.get("checkpoint", ""))
        m = CKPT_RE.search(name)
        p = Path(ckdir) / name
        if e.get("run_id") == run_id and m and p.name == name and p.is_file():
            seen[name] = dict(e, path=p, key=(int(e["epoch"]), int(e["global_step"]), int(m[3] or 0)))
    return sorted(seen.values(), key=lambda e: e["key"], reverse=True)


def unrecorded_checkpoints(out: Path, ckdir: Path, run_id: str) -> list:
    """Checkpoint files in ckdir that this run's ledger does not list: reported, never resumed from."""
    mine = {e["path"].name for e in recorded_checkpoints(out, ckdir, run_id)}
    return sorted(p.name for p in Path(ckdir).glob("*.ckpt") if p.name not in mine) if Path(ckdir).is_dir() else []


def pick_resume(out: Path, ckdir: Path, run_id: str, model) -> tuple:
    """(path, epoch, global_step, skipped) of the newest ledger-listed checkpoint of this run that loads, holds the
    ledger's epoch and step, and fits the model's keys; path None when there is none (a fresh run: no ledger)."""
    skipped = []
    for e in recorded_checkpoints(out, ckdir, run_id):
        p = e["path"]
        import torch
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as ex:  # noqa: BLE001  (a copy cut short by a preemption)
            skipped.append(f"{p.name}: does not load ({type(ex).__name__}: {ex})")
            continue
        if (ck.get("epoch"), ck.get("global_step")) != (e["epoch"], e["global_step"]):
            skipped.append(f"{p.name}: holds epoch {ck.get('epoch')} step {ck.get('global_step')}, the ledger says "
                           f"epoch {e['epoch']} step {e['global_step']}")
            continue
        why = resume_key_problem(model.state_dict().keys(), ck.get("state_dict", {}).keys())
        if why:
            raise SystemExit(f"[glim_shim] {p} cannot resume GLIM: {why}")
        return p, e["epoch"], e["global_step"], skipped
    return None, None, None, skipped


def install_ledger(out: Path, ckdir: Path, run_id: str, attempt: int):
    """After every ModelCheckpoint save, rank 0 appends the file to this run's ledger (the save has finished then:
    trainer.save_checkpoint ends with a barrier)."""
    from lightning.pytorch.callbacks import ModelCheckpoint
    orig = ModelCheckpoint._save_checkpoint

    def save(self, trainer, filepath):
        orig(self, trainer, filepath)
        if trainer.is_global_zero:
            p = Path(filepath)
            if p.parent.resolve() != Path(ckdir).resolve():
                raise SystemExit(f"[glim_shim] ModelCheckpoint wrote {p}, outside this run's {ckdir}")
            append_jsonl(Path(out) / LEDGER, ledger_line(run_id, attempt, p.name, trainer.current_epoch,
                                                         trainer.global_step))
            print(f"[glim_shim] ledger: {p.name} (epoch {trainer.current_epoch}, step {trainer.global_step})", flush=True)

    ModelCheckpoint._save_checkpoint = save


def install_train_hooks(out: Path, ckdir: Path, run_id: str, attempt: int, smoke_epochs=None):
    """Wrap Trainer.fit: resume from this run's newest usable checkpoint (ledger only), note the invocation in the resume
    history; at the end note the step count, the ledger's checkpoints and the CUDA peak."""
    import lightning as L
    import torch
    orig_fit = L.Trainer.fit
    rank0 = int(os.environ.get("LOCAL_RANK", "0")) == 0     # one node: the local rank is the global rank

    def fit(self, model, train_dataloaders=None, val_dataloaders=None, datamodule=None, ckpt_path=None):
        resumed, skipped = None, []
        ignored = unrecorded_checkpoints(out, ckdir, run_id)
        if ignored:
            print(f"[glim_shim] not resume candidates (not in run {run_id}'s ledger): {ignored}", flush=True)
        if ckpt_path is None:
            p, epoch, step, skipped = pick_resume(out, ckdir, run_id, model)
            for why in skipped:
                print(f"[glim_shim] skip {why}", flush=True)
            if p:
                resumed = {"checkpoint": p.name, "epoch": epoch, "global_step": step}
                ckpt_path = str(p)
                model.strict_loading = False   # only the text model is absent; resume_key_problem checked the rest
                print(f"[glim_shim] resuming run {run_id} from {p.name} (epoch {epoch}, global step {step})", flush=True)
            else:
                print(f"[glim_shim] run {run_id}: no checkpoint of this run, training from scratch", flush=True)
        if rank0:
            append_jsonl(out / HISTORY, {"run_id": run_id, "attempt": attempt,
                                         "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                         "resumed_from": resumed, "skipped": skipped, "unrecorded_ignored": ignored,
                                         "smoke_epochs": smoke_epochs})
        t0 = time.time()
        res = orig_fit(self, model, train_dataloaders, val_dataloaders, datamodule, ckpt_path=ckpt_path)
        rank = self.global_rank
        if torch.cuda.is_initialized():
            d = torch.cuda.current_device()
            print(f"[glim_shim] rank {rank} cuda:{d} CUDA peak reserved {torch.cuda.max_memory_reserved(d) / 2 ** 20:.0f}"
                  f" MiB, peak allocated {torch.cuda.max_memory_allocated(d) / 2 ** 20:.0f} MiB", flush=True)
        if rank == 0:
            info = {"run_id": run_id, "attempt": attempt, "global_step": int(self.global_step),
                    "current_epoch": int(self.current_epoch), "max_epochs": self.max_epochs,
                    "world_size": int(self.world_size), "num_training_batches": self.num_training_batches,
                    "resumed": resumed, "fit_wall_secs": round(time.time() - t0),
                    "checkpoints": [e["checkpoint"] for e in reversed(recorded_checkpoints(out, ckdir, run_id))],
                    "resume_history": read_jsonl(out / HISTORY)}
            (out / "train_done.json").write_text(json.dumps(info, indent=1, default=str))
            print(f"[glim_shim] training done: {info}", flush=True)
        return res

    L.Trainer.fit = fit


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("test")
    t.add_argument("--src", required=True, help="the pinned GLIM clone ($RE_GLIM_SRC)")
    t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--out", required=True, help="where metrics.json, samples.json, samples.pkl go")
    tr = sub.add_parser("train")
    tr.add_argument("--src", required=True, help="the pinned GLIM clone ($RE_GLIM_SRC)")
    tr.add_argument("--out", required=True, help="logger directory; checkpoints go to <out>-checkpoints")
    tr.add_argument("--run-id", required=True, help="the bench run id: the ledger key of this run's checkpoints")
    tr.add_argument("--attempt", type=int, required=True, help="invocation number within the run (1, 2, ...)")
    tr.add_argument("--smoke-epochs", type=int, default=None,
                    help="smoke test only: max_epochs and a checkpoint every epoch instead of train.py's 200 and 10")
    args = ap.parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.cmd == "train":
        return train(args, out)
    print(f"[glim_shim] test, variant {args.variant}, on {U.require_cuda('test', [])}", flush=True)
    U.cap_cuda_memory()
    U.report_cuda_peak()
    for p in ("data/tmp/zuco_eeg_label_8variants.df", "checkpoints/glim-zuco-epoch=199-step=49600.ckpt"):
        if not Path(p).exists():
            raise SystemExit(f"missing ./{p} in {os.getcwd()}: the run module links it before starting the shim")
    sys.path.insert(0, args.src)
    install_logger(out)
    notes = []
    install_order_notes(notes)
    install_variant(args.variant, out)
    path = os.path.join(args.src, "test.py")
    sys.argv = [path]
    runpy.run_path(path, run_name="__main__")
    attach_uids(out, notes)
    (out / "done").write_text("ok\n")


def train(args, out: Path):
    rank = os.environ.get("LOCAL_RANK", "0")
    U.require_cuda("train", [])
    import torch
    n = torch.cuda.device_count()
    if n < TRAIN_DEVICES:
        raise SystemExit(f"[glim_shim] train.py trains on devices [0..{TRAIN_DEVICES - 1}]; {n} visible. Run it under "
                         f"`synaptext run E2.6 --gpu 0 ... --gpu {TRAIN_DEVICES - 1}`")
    if not Path("data/tmp/zuco_eeg_label_8variants.df").exists():
        raise SystemExit(f"missing ./data/tmp/zuco_eeg_label_8variants.df in {os.getcwd()}: the run module links it")
    ckdir = Path(str(out) + "-checkpoints")
    print(f"[glim_shim] train, rank {rank}, {n} GPUs visible, logger {out}, checkpoints {ckdir}", flush=True)
    sys.path.insert(0, args.src)
    install_logger(out)
    install_ledger(out, ckdir, args.run_id, args.attempt)
    install_train_hooks(out, ckdir, args.run_id, args.attempt, args.smoke_epochs)
    if args.smoke_epochs:
        install_smoke(args.smoke_epochs)
    run_as_main(os.path.join(args.src, "train.py"))


def install_smoke(epochs: int):
    """Smoke test only (run_e26.py --smoke): train.py's max_epochs and ModelCheckpoint's every_n_epochs are overridden so
    that a short run still writes a checkpoint each epoch and can be resumed. Never used for a record."""
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    t_init, c_init = L.Trainer.__init__, ModelCheckpoint.__init__

    def trainer_init(self, *a, **kw):
        kw["max_epochs"] = epochs
        t_init(self, *a, **kw)

    def ckpt_init(self, *a, **kw):
        kw["every_n_epochs"] = 1
        c_init(self, *a, **kw)

    L.Trainer.__init__, ModelCheckpoint.__init__ = trainer_init, ckpt_init
    print(f"[glim_shim] SMOKE: max_epochs {epochs}, a checkpoint every epoch (not train.py's settings)", flush=True)


def run_as_main(path):
    """Execute a script as __main__ without touching sys.argv. runpy.run_path would set sys.argv[0] to the script while
    it runs, and lightning's subprocess launcher starts ranks 1-7 with [python, sys.argv[0], *sys.argv[1:]]: they would
    run train.py bare, without this shim's logger and resume. Here sys.argv stays the shim's command line."""
    with open(path) as f:
        code = compile(f.read(), path, "exec")
    exec(code, {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__})


if __name__ == "__main__":
    main()
