"""E2.1: GLIM (Liu, Shen, Liu, arXiv 2505.17099) official checkpoint, test only, on ZuCo 1.0 + 2.0.

The pinned upstream test.py (justin-xzliu/GLIM@e1f202c) runs on the official checkpoint (figshare 29115161 v1,
glim-zuco-epoch=199-step=49600.ckpt, sha256 25fcd31d...c8ba) four times, through glim_shim.py: with the recorded EEG
and with three controls in its place:
  eeg       the upstream test;
  noise     upstream's noise test (eval_noise_input: standard normal EEG, mask all ones; GLIM's "N_in" row);
  zero      all-zero EEG, masks unchanged (C2);
  shuffled  the EEG of another sentence read by the same participant (C3).
Generation is upstream's: flan-t5-large generate(num_beams=2) on the EEG embeddings, autoregressive, no teacher
forcing. Data: GLIM's STEP3 + STEP4 preprocessing (glim_prep.py), split 17,908 / 2,200 / 2,227 EEG-text pairs, text-
disjoint within each (dataset, task) group (held-out unit: sentence within group; the 30 participants are in every
split). The test loader drops what does not fill a batch of 24 distinct sentences (upstream GLIMSampler), so n is
the number of samples actually tested; the record gives it.

Targets (pipeline/published/targets.csv glim-e21-*, glim-e21-noise-*, semkey-glim-e21-*):
  GLIM arXiv 2505.17099 v1 Table 1, rows "Ours" and "Ours (N_in)": BLEU1@MTV, BLEU2@MTV, ROUGE1@RAW, retrieval
  ACC-1 and ACC-5 (24 candidates, per batch of 24: glim_scores.py), sentiment ACC-1, relation ACC-1, corpus ACC;
  SemKey arXiv 2603.03312v3 (its run of this checkpoint): original-reference BLEU-1 7.84 (Table 2) and generated-
  text 24-way identification 10.74 (Table 1).
Criteria: BLEU and ROUGE values within 1.0 point (tolerance_points of their rows in targets.csv), accuracies within 2
points (tolerance_points of E2.1 in pipeline/experiments.toml). Scoring choices SemKey leaves open are fixed in
glim_scores.py and SPEC.md §2.3 before any number was measured.
Controls and nulls (docs/protocol.md §3): noise / zero / shuffled input on the same checkpoint, the permutation null of the
output-reference pairing with per-participant p values, the leak-free subset (test sentences that are in no training
split of any group), and the chance level of every N-way and retrieval number. The noise row is also the model's
output without EEG: the language model and the prompts alone (rule 7).

Raw output: $SYNAPTEXT_RUNS/reading_eeg/glim_e21/<run_id>/; record: results/reading_eeg/glim_e21/<run_id>.json.

Usage:
  synaptext run E2.1 --gpu <card> -- --device cuda [--resume <run_id>]      # about 5-10 min per variant on an A100
  python -m families.reading_eeg.run_e21 --device cpu --resume <run_id>   # re-score and rewrite the record only
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from synaptext.paths import REPO, runs_root
from synaptext.records import new_run_id, write_record
from synaptext.targets import compare
from families.reading_eeg import eeg2text as E

FAMILY = "reading_eeg"
METHOD = "glim_e21"
HERE = REPO / "families" / "reading_eeg"
VARIANTS = ("eeg", "noise", "zero", "shuffled")
CKPT_NAME = "glim-zuco-epoch=199-step=49600.ckpt"
CKPT_SHA256 = "25fcd31d1d6cafc9a0656c50a4916ba6ee106884b269d347284784cc0522c8ba"
# Table 1's metrics. Its retrieval values are the per-batch ones, retrieval_acc{1,5}_batch (glim_scores.py); the mean
# over subject-level groups, retrieval_acc{1,5}, is kept beside them.
GLIM_KEYS = ("bleu1_mtv", "bleu2_mtv", "rouge1_raw", "retrieval_acc1", "retrieval_acc5", "retrieval_acc1_batch",
             "retrieval_acc5_batch", "sentiment_acc1", "relation_acc1", "corpus_acc")
ALPHA = 0.05


def upstream_commit(name: str = "justin-xzliu/GLIM") -> str | None:
    for line in (HERE / "upstream.lock").read_text().splitlines():
        if line.startswith(name + "@"):
            return line.split()[0].split("@")[1]
    return None


def glim_env(cmd: str, cwd: Path, log: Path) -> None:
    """Run a shell command in envs/reading_eeg_glim (re_env.sh glim: caches, HF offline, wandb offline)."""
    q = E._quote
    script = f"source {q(str(HERE / 're_env.sh'))} glim && export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 && " \
             f"cd {q(str(cwd))} && {cmd}"
    cwd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "w") as f:
        r = subprocess.run(["bash", "-c", script], cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-40:])
        raise RuntimeError(f"step failed ({r.returncode}) after {time.time() - t0:.0f}s, log {log}:\n{tail}")


def link(target: Path, link_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink() or link_path.exists():
        link_path.unlink()
    link_path.symlink_to(target.resolve())


def run_test(variant: str, raw: Path, data: Path, ckpt: Path, device: str) -> None:
    """One upstream test pass (glim_shim.py) unless its output is complete."""
    out = raw / f"test_{variant}"
    if (out / "done").exists():
        return
    if device != "cuda":
        raise SystemExit(f"refusing to decode on {device} (no model decoding on CPU): "
                         f"{out} has no output yet; run under `synaptext run E2.1 --gpu <card> -- --device cuda`")
    wd = raw / f"work_{variant}"
    link(data, wd / "data" / "tmp" / "zuco_eeg_label_8variants.df")
    link(ckpt, wd / "checkpoints" / CKPT_NAME)
    q = E._quote
    glim_env(f"python -u {q(str(HERE / 'glim_shim.py'))} test --src \"$RE_GLIM_SRC\" --variant {variant} "
             f"--out {q(str(out))}", wd, raw / f"test_{variant}.log")


def score(raw: Path, split: Path) -> dict:
    out = raw / "scores.json"
    q = E._quote
    glim_env(f"python -u {q(str(HERE / 'glim_scores.py'))} --run {q(str(raw))} --split {q(str(split))} "
             f"--out {q(str(out))}", raw, raw / "scores.log")
    return json.loads(out.read_text())


def glim_versions(raw: Path) -> dict:
    out = raw / "glim_env.json"
    if not out.exists():
        glim_env("python - <<'PY' > glim_env.json\nimport importlib.metadata as m, json, platform\n"
                 "print(json.dumps({'python': platform.python_version(), **{p: m.version(p) for p in "
                 "('torch', 'lightning', 'transformers', 'torchmetrics', 'numpy', 'pandas', 'scipy', 'peft')}}))\nPY",
                 raw, raw / "glim_env.log")
    return json.loads(out.read_text())


def flat(s: dict) -> dict:
    """The summary entry of one variant: the values targets.csv rows look up, plus the main controls."""
    g = s["glim"]
    out = {k: g.get(k) for k in GLIM_KEYS}
    out.update({k: g.get(k) for k in ("retrieval_acc10", "retrieval_acc1_n_groups", "relation_acc3", "rouge1_mtv")})
    out["bleu1_orig"] = s["orig_ref"]["bleu1"]
    out["bleu2_orig"] = s["orig_ref"]["bleu2"]
    out["bleu1_orig_corpus"] = s["orig_ref"]["bleu1_corpus"]
    for k, v in s["nway"].items():
        out[f"nway{k[:-3]}"] = v["exact"]
        out[f"nway{k[:-3]}_mc_mean"] = v["mc_mean"]
        out[f"nway{k[:-3]}_mc_sd"] = v["mc_sd"]
        out[f"nway{k[:-3]}_pairs_mc"] = v["pairs_mc"]
    out["n_samples"] = s["n_samples"]
    out["n_unique_sentences"] = s["n_unique_sentences"]
    out["n_participants"] = s["n_participants"]
    out["n_distinct_outputs"] = s["n_distinct_outputs"]
    out["perm_p_bleu1_orig"] = s["null"]["bleu1_orig"]["p"]
    out["perm_null_mean_bleu1_orig"] = s["null"]["bleu1_orig"]["null_mean"]
    out["perm_p_nway24"] = s["null"]["nway24_exact"]["p"]
    out["perm_null_mean_nway24"] = s["null"]["nway24_exact"]["null_mean"]
    out["n_participants_p05_bleu1_orig"] = s["null"]["n_participants_p05_bleu1_orig"]
    out["n_participants_p05_nway24"] = s["null"]["n_participants_p05_nway24"]
    task = s.get("null_within_task")
    if task:
        for k, m in (("bleu1_orig", "bleu1_orig"), ("nway24", "nway24_exact")):
            out[f"within_task_perm_p_{k}"] = task[m]["p"]
            out[f"within_task_perm_null_mean_{k}"] = task[m]["null_mean"]
            out[f"within_task_n_participants_p05_{k}"] = task[f"n_participants_p05_{k}"]
    if "leak" in s and "leak_free" in s["leak"]:
        out["leak_free_bleu1_mtv"] = s["leak"]["leak_free"]["bleu1_mtv"]
        out["leak_free_bleu1_orig"] = s["leak"]["leak_free"]["bleu1_orig"]
        out["leak_free_nway24"] = s["leak"]["leak_free"]["nway24_exact"]
    return out


def criteria(rows: list, scores: dict) -> dict:
    out = {"all_targets_within_tolerance": bool(rows) and all(r.get("meets_criterion") for r in rows)}
    for r in rows:
        out[f"{r['target_id']}_within_{r.get('tolerance_points')}_points"] = r.get("meets_criterion")
    e = scores.get("eeg", {})
    if e:
        out["eeg_beats_pairing_null_bleu1_orig"] = e["null"]["bleu1_orig"]["p"] < ALPHA
        out["eeg_beats_pairing_null_nway24"] = e["null"]["nway24_exact"]["p"] < ALPHA
    for c in ("noise", "zero", "shuffled"):
        d = scores.get(f"eeg_minus_{c}")
        if d:
            for m in ("bleu1_orig", "bleu1_mtv", "nway24"):
                out[f"eeg_beats_{c}_{m}"] = d[m]["mean_diff"] > 0 and d[m]["p_eeg_greater"] < ALPHA
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--gpu", type=int, default=None, help="not used under bench (bench picks the card)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--glim-data", default=None,
                    help="default: $SYNAPTEXT_DATA/zuco/derived/glim (glim_prep.py output)")
    ap.add_argument("--ckpt", default=None, help=f"default: $SYNAPTEXT_DATA/zuco/checkpoints/glim/{CKPT_NAME}")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true", help="record goes to the raw directory, not results/")
    ap.add_argument("--tag", default="e21")
    args = ap.parse_args()
    device, gpu = E.device_from_bench(args.device, args.gpu)
    E.cpu_stage(device, args.resume)
    bd = Path(os.environ["SYNAPTEXT_DATA"])
    gd = Path(args.glim_data or bd / "zuco" / "derived" / "glim")
    data, split = gd / "zuco_eeg_label_8variants.test.df", gd / "split_rows.json"
    ckpt = Path(args.ckpt or bd / "zuco" / "checkpoints" / "glim" / CKPT_NAME)
    variants = args.variants.split(",")
    run_id = args.resume or new_run_id(args.tag + ("-smoke" if args.smoke else ""))
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    print(f"run {run_id}: device {device}, variants {variants}, raw {raw}", flush=True)
    t0 = time.time()
    if device == "cuda":
        got = sha256_file(ckpt)
        if got != CKPT_SHA256:
            raise SystemExit(f"{ckpt}: sha256 {got}, expected the figshare file's {CKPT_SHA256}")
    for v in variants:
        print(f"  test {v} ...", flush=True)
        run_test(v, raw, data, ckpt, device)
        print(f"  test {v} done [{time.time() - t0:.0f}s]", flush=True)
    scores = score(raw, split)
    summary = {v: flat(scores[v]) for v in VARIANTS if v in scores}
    for c in ("noise", "zero", "shuffled"):
        d = scores.get(f"eeg_minus_{c}")
        if d:
            summary[f"eeg_minus_{c}"] = {f"{m}_diff": d[m]["mean_diff"] for m in ("bleu1_orig", "bleu1_mtv", "nway24")}
            summary[f"eeg_minus_{c}"].update({f"{m}_p": d[m]["p_eeg_greater"] for m in ("bleu1_orig", "bleu1_mtv", "nway24")})
    full = not args.smoke and set(variants) == set(VARIANTS)
    rows = compare(FAMILY, METHOD, summary) if full else []
    prep = json.loads((gd / "counts.json").read_text()) if (gd / "counts.json").exists() else None
    wall = round(time.time() - t0)
    payload = {
        "experiment": "E2.1",
        "dataset": ("ZuCo 1.0 (OSF q3zws) SR/NR/TSR + ZuCo 2.0 (OSF 2urht) NR/TSR Matlab files, GLIM STEP3 + STEP4 "
                    "preprocessing (glim_prep.py, upstream notebooks executed unmodified)"),
        "upstream": {"repo": "justin-xzliu/GLIM", "commit": upstream_commit(),
                     "checkpoint": {"name": CKPT_NAME, "source": "figshare doi:10.6084/m9.figshare.29115161.v1",
                                    "sha256": CKPT_SHA256}},
        "pipeline": ("upstream test.py run unmodified through glim_shim.py (file logger in place of wandb; input "
                     "variants); seed 42, bf16-mixed, batch 24, GLIM.load_from_checkpoint(strict=False); "
                     "flan-t5-large generate(num_beams=2, max_length=64), autoregressive"),
        "split_units": {"all": ("sentence (text uid) within each (dataset, task) group: GLIM STEP4, 8:1:1 of unique "
                                "texts, numpy seed 42, recurring texts in train; participants shared across splits")},
        "metric": ("glim: GLIM's own test metrics (cal_and_log), as its Table 1, whose retrieval is read as test_step's "
                   "per-batch value (retrieval_acc1_batch, retrieval_acc5_batch); bleu*_orig: GLIM's per-sample "
                   "BLEU1@RAW / BLEU2@RAW (torchmetrics, the raw sentence as the only reference), averaged, for "
                   "SemKey's 'Standard (w/o MTV)'; nwayN: SemKey Eq. 3 generated-text identification, exact "
                   "expectation over distractor draws from the other unique test sentences (glim_scores.py). All "
                   "fractions."),
        "null": ("chance: retrieval top-1 1/24, top-5 5/24; N-way 1/N; sentiment 1/3, relation 1/9, corpus 1/2. "
                 "Permutation null of the output-reference pairing (1000 exchanges of the sentences of a dataset, "
                 "none kept, the same for every reader; within_task_*: of a (dataset, raw task) group) for "
                 "bleu1_orig and nway24, overall and per participant; noise / zero / shuffled input on the same "
                 "checkpoint, paired sign-flip p (EEG > control), the readers of a sentence flipping together"),
        "device": device, "gpu": gpu, "variants": variants, "raw_dir": str(raw), "wall_secs": wall,
        "invocations": E.invocations(E.record_path(METHOD, run_id, raw, args.smoke), raw, device, gpu, wall),
        "glim_env": glim_versions(raw), "preprocessing": prep,
        "n_test": summary.get("eeg", {}).get("n_samples"), "n_participants": summary.get("eeg", {}).get("n_participants"),
        "leak": scores.get("eeg", {}).get("leak"),
        "nway_setup": scores.get("eeg", {}).get("nway_setup"),
        "per_participant": {v: scores[v]["per_participant"] for v in VARIANTS if v in scores},
        "paired": {k: v for k, v in scores.items() if k.startswith("eeg_minus_")},
        "summary": summary, "criteria": criteria(rows, scores), "comparison": rows,
    }
    if args.smoke:
        path = raw / f"{run_id}.json"
        path.write_text(json.dumps(payload, indent=1, default=str))
    else:
        path = write_record(FAMILY, METHOD, run_id, payload)
    print(json.dumps({"criteria": payload["criteria"], "comparison": rows}, indent=1))
    print(f"record: {path} ({time.time() - t0:.0f}s)")


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


if __name__ == "__main__":
    main()
