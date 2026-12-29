"""E2.6: GLIM (Liu, Shen, Liu, arXiv 2505.17099) trained from scratch with upstream train.py, then tested as in E2.1.

Upstream: justin-xzliu/GLIM@e1f202c. train.py runs unmodified through glim_shim.py train (file logger in place of
wandb; resume after a preemption from the newest checkpoint this run's own ledger lists): eight GPUs (devices = [0..7], DDP), batch 72 per GPU,
200 epochs, bf16-mixed, Adam lr 1e-4, seed 42, a full validation with generation every 10 epochs, a checkpoint every
10 epochs. The checkpoint of epoch 199 then goes through E2.1's four test passes (EEG, noise, zero, shuffled input;
run_e21.run_test) and E2.1's scoring (glim_scores.py): the same metrics, controls, nulls and leak check.

Step count: train.py is run as written. Its train set holds one row per (pair, target-text variant): 17,908 pairs x 8
variants = 143,264 rows. GLIMSampler cuts about 1,989 batches of 72 from them each epoch and gives each of the eight
GPUs an eighth: 248 steps per epoch. The smoke run (2026-12-10) took exactly 248, and 200 epochs give 49,600 steps,
the step count in the released checkpoint's name (epoch=199-step=49600). The record compares the step count this run
took with the released one; it does not assume they match.

Targets (pipeline/published/targets.csv glim-e26-*): GLIM arXiv 2505.17099 v1 Table 1, rows "Ours" and "Ours (N_in)", the
published values E2.1 compares with its run of the released checkpoint. Criteria, as E2.1: BLEU and ROUGE within 1.0
point (targets.csv), accuracies within 2 (pipeline/experiments.toml). The record also carries E2.1's measured values
beside this run's.

Split and held-out unit: GLIM STEP4 (glim_prep.py), sentence within (dataset, task) group, 17,908 / 2,200 / 2,227
pairs, 30 participants in every split; the test loader keeps 2,208 (whole batches of 24).

Raw output: $SYNAPTEXT_RUNS/reading_eeg/glim_e26/<run_id>/ (train_logs/, train_logs-checkpoints/, test_*/);
record: results/reading_eeg/glim_e26/<run_id>.json.

Run isolation: a smoke run's id ends in -smoke and a full run's never does (check_run_id), so they never share a
directory; within a directory, resume and the final checkpoint come only from train_logs/checkpoint_ledger.jsonl lines
carrying this run id (glim_shim.recorded_checkpoints). The record lists every invocation and what it resumed from.

Usage:
  synaptext run E2.6 --gpu 0 --gpu 1 ... --gpu 7 -- --device cuda --resume <run_id>   # about 7-9 h on 8 A100s
  synaptext run E2.6 --gpu 0 ... --gpu 7 -- --device cuda --smoke     # 2 epochs, a resume, one test pass; no record
  python -m families.reading_eeg.run_e26 --device cpu --resume <run_id>              # re-score and rewrite the record
"""
import argparse
import json
import os
import time
from pathlib import Path

from synaptext.paths import REPO, runs_root
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.reading_eeg import eeg2text as E
from families.reading_eeg import glim_shim as G
from families.reading_eeg import run_e21 as R

FAMILY = "reading_eeg"
METHOD = "glim_e26"
HERE = REPO / "families" / "reading_eeg"
VARIANTS = R.VARIANTS
EPOCHS = 200                     # train.py max_epochs
DEVICES = 8                      # train.py devices = [0..7]
RELEASED_STEPS = 49600           # the released checkpoint's name: epoch=199-step=49600


def check_run_id(run_id: str, smoke: bool) -> None:
    """A smoke run and a full run never share a run id, hence never a directory or a ledger."""
    if smoke != run_id.endswith("-smoke"):
        raise SystemExit(f"run id {run_id}: smoke runs end in -smoke and full runs never do (smoke={smoke})")


def final_checkpoint(raw: Path, epoch: int = EPOCHS - 1) -> Path | None:
    """The newest checkpoint of the given epoch that this run's ledger lists (raw.name is the run id); a file in the
    checkpoint folder that the ledger does not list for this run is never used."""
    for e in G.recorded_checkpoints(raw / "train_logs", raw / "train_logs-checkpoints", raw.name):
        if e["epoch"] == epoch:
            return e["path"]
    return None


def train(raw: Path, full_df: Path, device: str, smoke_epochs: int | None = None) -> dict:
    """Upstream train.py through glim_shim.py train, unless it already finished; resumes after a preemption.
    smoke_epochs (smoke test only) stops after that many epochs, with a checkpoint every epoch."""
    logs, ckdir = raw / "train_logs", raw / "train_logs-checkpoints"
    done = logs / "train_done.json"
    last = (smoke_epochs or EPOCHS) - 1
    if done.exists() and final_checkpoint(raw, last) and json.loads(done.read_text()).get("current_epoch", 0) > last:
        return json.loads(done.read_text())
    if device != "cuda":
        raise SystemExit(f"refusing to train on {device} (no model training on CPU): "
                         f"{raw} has no finished training; run under `synaptext run E2.6 --gpu 0 ... --gpu 7 -- "
                         f"--device cuda`")
    wd = raw / "train_work"
    R.link(full_df, wd / "data" / "tmp" / "zuco_eeg_label_8variants.df")
    attempt = 1 + len(list(raw.glob("train.attempt*.log")))
    q = E._quote
    smoke = f" --smoke-epochs {smoke_epochs}" if smoke_epochs else ""
    R.glim_env(f"python -u {q(str(HERE / 'glim_shim.py'))} train --src \"$RE_GLIM_SRC\" --out {q(str(logs))} "
               f"--run-id {q(raw.name)} --attempt {attempt}{smoke}", wd, raw / f"train.attempt{attempt}.log")
    if not done.exists() or not final_checkpoint(raw, last):
        raise SystemExit(f"training ended without {done} or the epoch-{last} checkpoint in {ckdir}'s ledger")
    return json.loads(done.read_text())


def smoke(raw: Path, full_df: Path, test_df: Path, device: str) -> None:
    """Two epochs on the eight GPUs in two invocations (stop after epoch 0, then resume into epoch 1), then the EEG test
    pass on the epoch-1 checkpoint: the DDP launch, the logger, epoch 0's full validation, checkpointing and resume.
    Writes <raw>/smoke.json; no record."""
    check_run_id(raw.name, smoke=True)
    t0 = time.time()
    first = train(raw, full_df, device, smoke_epochs=1)
    second = train(raw, full_df, device, smoke_epochs=2)
    ck = final_checkpoint(raw, 1)
    R.run_test("eeg", raw, test_df, ck, device)
    m = json.loads((raw / "test_eeg" / "metrics.json").read_text())
    logs = raw / "train_logs"
    hist = G.read_jsonl(logs / G.HISTORY)
    out = {"first": first, "second": second, "resume_history": hist, "test_checkpoint": ck.name,
           "ledger": G.read_jsonl(logs / G.LEDGER),
           "full_val_tables": sorted(p.name for p in logs.glob("full_val_samples_*.json")),
           "test_eeg": {k: m.get(k) for k in ("test/mean_BLEU1@MTV", "test/mean_ROUGE1@RAW", "test/mean_corpus_cls_acc")},
           "wall_secs": round(time.time() - t0)}
    out["checks"] = smoke_checks(out)
    ok = all(out["checks"].values())
    out["ok"] = bool(ok)
    (raw / "smoke.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str), flush=True)
    if not ok:
        raise SystemExit(f"smoke test failed: {raw / 'smoke.json'}")


def smoke_checks(out: dict) -> dict:
    """What the smoke must show: attempt 1 started from scratch, attempt 2 resumed from attempt 1's epoch-0 checkpoint
    of the same run, each epoch's checkpoint is in the ledger, epoch 0's full validation table was written, and the
    test pass produced GLIM's metrics."""
    h, led = out["resume_history"], out["ledger"]
    first_ck = [e["checkpoint"] for e in led if e["attempt"] == 1 and e["epoch"] == 0]
    return {
        "attempt_1_from_scratch": len(h) >= 1 and h[0]["attempt"] == 1 and h[0]["resumed_from"] is None,
        "attempt_2_resumed_epoch_0": len(h) >= 2 and h[1]["attempt"] == 2 and bool(first_ck) and
        (h[1]["resumed_from"] or {}).get("checkpoint") == first_ck[0],
        "one_run_id": len({e["run_id"] for e in h + led}) == 1,
        "ledger_epochs_0_1": sorted(e["epoch"] for e in led) == [0, 1],
        "full_val_table": bool(out["full_val_tables"]),
        "test_metrics": all(v is not None for v in out["test_eeg"].values()),
    }


def training_summary(info: dict, attempts: int) -> dict:
    """What the record says about the training run: its step count beside the released checkpoint's, and every
    resume."""
    steps = info.get("global_step")
    per_epoch = steps / EPOCHS if steps else None
    same = steps == RELEASED_STEPS
    return {
        "global_step": steps, "epochs": EPOCHS, "world_size": info.get("world_size"),
        "steps_per_epoch": per_epoch, "num_training_batches_per_rank": info.get("num_training_batches"),
        "released_checkpoint_steps": RELEASED_STEPS,
        "released_steps_per_epoch": RELEASED_STEPS / EPOCHS,
        "steps_equal_released": same,
        "step_count": ("train.py run as written (8 GPUs x batch 72; GLIMSampler gives each GPU an eighth of the "
                       f"batches): this run took {steps} optimizer steps, the released checkpoint's name says "
                       f"{RELEASED_STEPS}" + (", the same." if same else
                                              ". They differ; the authors' setting is not stated and not guessed.")),
        "run_id": info.get("run_id"), "attempts": attempts,
        "resume_history": [{"attempt": h.get("attempt"), "utc": h.get("utc"),
                            "resumed_from": h.get("resumed_from"), "skipped": h.get("skipped"),
                            "unrecorded_ignored": h.get("unrecorded_ignored")}
                           for h in info.get("resume_history", [])],
        "resumes": sum(1 for h in info.get("resume_history", []) if h.get("resumed_from")),
        "last_fit_wall_secs": info.get("fit_wall_secs"), "checkpoints": info.get("checkpoints"),
    }


def released_e21() -> dict | None:
    """E2.1's measured summary (the released checkpoint), for the side-by-side; the newest E2.1 record."""
    d = REPO / "results" / FAMILY / R.METHOD
    recs = sorted(d.glob("*.json")) if d.is_dir() else []
    if not recs:
        return None
    r = max((json.loads(p.read_text()) for p in recs), key=lambda x: (x.get("rescored_from") or x["run_id"], x["run_id"]))
    keep = R.GLIM_KEYS + ("bleu1_orig", "nway24", "n_samples")
    return {"run_id": r.get("run_id"), **{v: {k: r["summary"].get(v, {}).get(k) for k in keep}
                                          for v in VARIANTS if v in r.get("summary", {})}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu", type=int, default=None, help="not used under bench (bench picks the cards)")
    ap.add_argument("--glim-data", default=None, help="default: $SYNAPTEXT_DATA/zuco/derived/glim (glim_prep.py output)")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--tag", default="e26")
    ap.add_argument("--smoke", action="store_true",
                    help="2 epochs with a resume, then the EEG test pass; writes <raw>/smoke.json, no record")
    args = ap.parse_args()
    device, gpu = E.device_from_bench(args.device, args.gpu)
    E.cpu_stage(device, args.resume)
    bd = Path(os.environ["SYNAPTEXT_DATA"])
    gd = Path(args.glim_data or bd / "zuco" / "derived" / "glim")
    full_df, test_df, split = gd / "zuco_eeg_label_8variants.df", gd / "zuco_eeg_label_8variants.test.df", \
        gd / "split_rows.json"
    run_id = args.resume or new_run_id(args.tag + ("-smoke" if args.smoke else ""))
    check_run_id(run_id, args.smoke)
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id}: device {device}, raw {raw}", flush=True)
    if args.smoke:
        return smoke(raw, full_df, test_df, device)
    t0 = time.time()
    print("  train ...", flush=True)
    info = train(raw, full_df, device)
    print(f"  train done [{time.time() - t0:.0f}s]: global step {info.get('global_step')}", flush=True)
    ckpt = final_checkpoint(raw)
    for v in VARIANTS:
        print(f"  test {v} ...", flush=True)
        R.run_test(v, raw, test_df, ckpt, device)
        print(f"  test {v} done [{time.time() - t0:.0f}s]", flush=True)
    scores = R.score(raw, split)
    summary = {v: R.flat(scores[v]) for v in VARIANTS if v in scores}
    for c in ("noise", "zero", "shuffled"):
        d = scores.get(f"eeg_minus_{c}")
        if d:
            summary[f"eeg_minus_{c}"] = {f"{m}_diff": d[m]["mean_diff"] for m in ("bleu1_orig", "bleu1_mtv", "nway24")}
            summary[f"eeg_minus_{c}"].update({f"{m}_p": d[m]["p_eeg_greater"] for m in ("bleu1_orig", "bleu1_mtv", "nway24")})
    rows = compare(FAMILY, METHOD, summary)
    prep = json.loads((gd / "counts.json").read_text()) if (gd / "counts.json").exists() else None
    last_val = raw / "train_logs" / "metrics.json"
    wall = round(time.time() - t0)
    payload = {
        "experiment": "E2.6",
        "dataset": ("ZuCo 1.0 (OSF q3zws) SR/NR/TSR + ZuCo 2.0 (OSF 2urht) NR/TSR Matlab files, GLIM STEP3 + STEP4 "
                    "preprocessing (glim_prep.py, upstream notebooks executed unmodified)"),
        "upstream": {"repo": "justin-xzliu/GLIM", "commit": R.upstream_commit(),
                     "checkpoint": {"name": ckpt.name, "trained_by": f"this run ({run_id}, upstream train.py)",
                                    "sha256": R.sha256_file(ckpt)}},
        "pipeline": ("upstream train.py run unmodified through glim_shim.py train (file logger in place of wandb; "
                     "resume only from this run's ledger-listed checkpoints): 8 GPUs DDP, batch 72 per GPU, 200 epochs, bf16-mixed, "
                     "Adam lr 1e-4, seed 42; then upstream test.py on the epoch-199 checkpoint as in E2.1 (seed 42, "
                     "batch 24, flan-t5-large generate(num_beams=2, max_length=64), autoregressive)"),
        "training": training_summary(info, len(list(raw.glob("train.attempt*.log")))),
        "training_last_logged": json.loads(last_val.read_text()) if last_val.exists() else None,
        "split_units": {"all": ("sentence (text uid) within each (dataset, task) group: GLIM STEP4, 8:1:1 of unique "
                                "texts, numpy seed 42, recurring texts in train; participants shared across splits")},
        "metric": ("as E2.1: glim: GLIM's own test metrics (cal_and_log), as its Table 1, whose retrieval is read as "
                   "test_step's per-batch value (retrieval_acc1_batch, retrieval_acc5_batch); bleu*_orig: GLIM's per-"
                   "sample BLEU1@RAW / BLEU2@RAW against the raw sentence, averaged; nwayN: SemKey Eq. 3 generated-"
                   "text identification, exact expectation over distractors from the other unique test sentences. "
                   "All fractions."),
        "null": ("chance: retrieval top-1 1/24, top-5 5/24; N-way 1/N; sentiment 1/3, relation 1/9, corpus 1/2. "
                 "Permutation null of the output-reference pairing (1000 exchanges of the sentences of a dataset, "
                 "none kept, the same for every reader; within_task_*: of a (dataset, raw task) group) for "
                 "bleu1_orig and nway24, overall and per participant; noise / zero / shuffled input on the same "
                 "checkpoint, paired sign-flip p (EEG > control), the readers of a sentence flipping together"),
        "device": device, "gpu": gpu, "variants": list(VARIANTS), "raw_dir": str(raw), "wall_secs": wall,
        "invocations": E.invocations(E.record_path(METHOD, run_id, raw, False), raw, device, gpu, wall),
        "glim_env": R.glim_versions(raw), "preprocessing": prep,
        "n_test": summary.get("eeg", {}).get("n_samples"), "n_participants": summary.get("eeg", {}).get("n_participants"),
        "leak": scores.get("eeg", {}).get("leak"),
        "nway_setup": scores.get("eeg", {}).get("nway_setup"),
        "per_participant": {v: scores[v]["per_participant"] for v in VARIANTS if v in scores},
        "paired": {k: v for k, v in scores.items() if k.startswith("eeg_minus_")},
        "released_checkpoint_e21": released_e21(),
        "summary": summary, "criteria": R.criteria(rows, scores), "comparison": rows,
    }
    path = write_record(FAMILY, METHOD, run_id, payload)
    print(json.dumps({"criteria": payload["criteria"], "comparison": rows}, indent=1))
    print(f"record: {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
