"""E4.12: do overlapping windows leak word timing into MEG-XL's word retrieval (E4.3)? Synthetic-input control and an
independent word decoder, on E4.3's split, candidate words and scoring rule (families/listening_meg/SPEC.md, "E4.12";
public issue OpenUploading/Synaptext#27, part 3).

E4.3 gives MEG-XL all 50 word windows of a segment at once, and neighbouring windows share most of their samples, so
the intervals between words can be read from the input whatever the brain signal holds. Jayalath & Parker Jones (arXiv
2609.40359, Fig. 1b; synthetic data in Appendix A.2) found that, in another joint decoder, a signal unrelated to the
stimulus but cut like the MEG scored about as well as the MEG, and far better than independently generated windows.
E4.12 asks the same of MEG-XL, and adds a decoder that sees one window at a time.

Conditions (all on E4.3's split for each seed, 100% of the training split, E4.3's 50 most frequent words, upstream's
balanced top-k; trained and tested on the same kind of input):
  real        MEG train, MEG test: E4.3's three 100% seeds (run 20261208T233757Z-megxl), re-scored from their saved
              test predictions; no retraining. Balanced top-10 must equal E4.3's record exactly.
  joint       synthetic train, synthetic test: one continuous synthetic signal per segment, cut at the MEG windows'
              own sample bounds (onset - 0.5 s, 3 s), so neighbouring windows share samples as in E4.3. Training
              segments draw a new signal on every access; validation and test segments one fixed signal each.
  isolated    as joint, but one synthetic signal per window: the same bounds and lengths, nothing shared.
  simpleb2t   MEG train, MEG test, one window at a time: SimpleB2T's isolated CNN + MLP (sb2t_train.py) on E4.3's
              windows, split and targets.
Per seed and condition: balanced top-1 and balanced top-10 among the 50 words (chance 2% and 20%), each with its own
label-permutation null (1,000 permutations, predictions fixed) and the noise-input score (the trained model given
Gaussian noise matched per window and channel). Before any training, the export stage measures with no model how often
the onset interval of two neighbouring windows can be read back from their shared samples (cue.json).

Criteria, fixed before the run (SPEC "E4.12"), judged separately for top-10 (E4.3's metric) and top-1:
  timing cue shown in MEG-XL  mean(joint) - mean(isolated) >= MIN_DELTA[k] points, every joint seed above every
                              isolated seed, and every joint seed's label-permutation p <= 0.01;
  isolated floor at chance    mean(isolated) within FLOOR_BAND[k] points of chance (else the floor holds a cue other
                              than shared samples, reported as such);
  share of E4.3 explained     (joint - isolated) / (real - isolated), reported, no criterion.

Usage (one seed per GPU invocation, all under one run id; the aggregate pass on CPU writes the one record):
  python -m families.listening_meg.run_e412 --part export --device cpu
  synaptext run E4.12 --gpu <k> -- --part megxl --input joint --seeds 42 --resume <run_id>
  synaptext run E4.12 --gpu <k> -- --part simpleb2t --seeds 42 --resume <run_id>
  python -m families.listening_meg.run_e412 --device cpu --resume <run_id> --e43-run <E4.3 run dir>
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from synaptext.paths import REPO, data_root, runs_root
from synaptext.records import new_run_id, write_record
from families.listening_meg import run_megxl as rx
from families.listening_meg import synthetic_windows as sw
from families.listening_meg.cpu_rule import cpu_stage_env

FAMILY = rx.FAMILY
METHOD = "megxl_synthetic_control"
SEEDS = rx.SEEDS                     # E4.3's 42, 43, 44
PCT = 1.0                            # E4.3's 100% level
RETRIEVAL = rx.RETRIEVAL             # 50
KS = (1, 10)
CHANCE = {k: k / RETRIEVAL for k in KS}
MIN_DELTA = {1: 0.01, 10: 0.02}      # fixed before the run: 1 and 2 points
FLOOR_BAND = {1: 0.01, 10: 0.02}     # isolated mean within chance +- 1 and +- 2 points
P_MAX = 0.01
N_PERM = 1000
SYNTHETIC_SEED = 4120                # base seed of the fixed validation and test signals
INPUTS = ("joint", "isolated")
CONDITIONS = ("real", "joint", "isolated", "simpleb2t")
E43_RECORD = "results/listening_meg/megxl_word_retrieval/20261208T233757Z-megxl.json"
SPLIT_KEYS = ("segments_total", "train_segments", "val_segments", "test_segments", "train_incomplete_skipped",
              "train_subsampled")
SB2T = "neural-processing-lab/SimpleB2T@51ef95347877b788ea8e6f6704c8a5cc2f606115"
# SimpleB2T's simpleb2t/vendor/ (its CNN and loss) is CC BY-NC 4.0: every record and page row of its condition says so.
SB2T_LICENCE = "CC BY-NC 4.0, non-commercial"


def sb2t_python() -> Path:
    return Path(os.environ["SYNAPTEXT_ROOT"]) / "envs" / "listening_meg_sb2t" / "bin" / "python"


def export_dir() -> Path:
    """Shared by every run: the export depends on the data, the code and the seeds only."""
    return runs_root() / FAMILY / METHOD / "_export"


def seed_dir(raw: Path, cond: str, seed: int) -> Path:
    return raw / f"{cond}_seed{seed}"


# ---- scoring ----------------------------------------------------------------------------------------------------------

def scores(pred: np.ndarray, labels: np.ndarray, emb: np.ndarray, rng, n_perm: int = N_PERM) -> dict:
    """Balanced top-1 and top-10 among the RETRIEVAL most frequent words (run_megxl.balanced_topk, upstream's rule),
    each with its label-permutation null (test words shuffled across the samples of the set, predictions fixed)."""
    keep = labels < RETRIEVAL
    p, y = pred[keep], labels[keep]
    out = {"n_test_words_in_retrieval_set": int(keep.sum()), "n_words_present": int(len(np.unique(y)))}
    perms = [rng.permutation(y) for _ in range(n_perm)]
    for k in KS:
        obs = rx.balanced_topk(p, y, emb, RETRIEVAL, k)
        null = np.array([rx.balanced_topk(p, q, emb, RETRIEVAL, k) for q in perms])
        out[f"top{k}"] = {"balanced": obs, "chance": CHANCE[k],
                          "null": {"n": n_perm, "mean": float(null.mean()), "sd": float(null.std()),
                                   "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + n_perm))}}  # a tie counts
    return out


def noise_scores(path: Path, emb: np.ndarray) -> dict | None:
    if not path.exists():
        return None
    nz = np.load(path)
    return {f"top{k}": rx.balanced_topk(nz["predicted_embeddings"], nz["word_label"], emb, RETRIEVAL, k) for k in KS}


def score_dir(out: Path, seed: int, cond: str) -> dict:
    """Scores of one seed's saved best-epoch test predictions (MEG-XL's or sb2t_train.py's, same keys)."""
    pred = np.load(out / "best_test_predictions.npz")
    tgt = np.load(out / "target_embeddings.npz")
    emb = tgt["target_embeddings"]
    rng = np.random.default_rng([4120, seed, CONDITIONS.index(cond)])
    s = scores(pred["predicted_embeddings"], pred["word_label"], emb, rng)
    s["noise_input"] = noise_scores(out / "best_test_random_noise_predictions.npz", emb)
    s["retrieval_words"] = [str(w) for w in tgt["words"][:RETRIEVAL]]
    return s


def timing_cue(per_cond: dict) -> dict:
    """The criteria fixed before the run (module docstring), per metric, from the per-seed balanced scores."""
    out = {}
    for k in KS:
        key = f"top{k}"
        j = [r[key]["balanced"] for r in per_cond["joint"]]
        i = [r[key]["balanced"] for r in per_cond["isolated"]]
        pj = [r[key]["null"]["p"] for r in per_cond["joint"]]
        delta = float(np.mean(j) - np.mean(i))
        shown = delta >= MIN_DELTA[k] and min(j) > max(i) and max(pj) <= P_MAX
        floor = abs(float(np.mean(i)) - CHANCE[k]) <= FLOOR_BAND[k]
        r = per_cond.get("real") or []
        real = float(np.mean([x[key]["balanced"] for x in r])) if r else None
        share = (delta / (real - float(np.mean(i)))) if real is not None and real != float(np.mean(i)) else None
        out[key] = {"joint_mean": float(np.mean(j)), "isolated_mean": float(np.mean(i)), "real_mean": real,
                    "joint_minus_isolated": delta, "min_delta": MIN_DELTA[k], "every_joint_above_every_isolated":
                    min(j) > max(i), "joint_null_p_max": max(pj), "timing_cue_shown": bool(shown),
                    "isolated_floor_at_chance": bool(floor), "floor_band": FLOOR_BAND[k],
                    "share_of_real_above_isolated": share}
    return out


# ---- splits: the export's must be E4.3's ------------------------------------------------------------------------------

def e43_record() -> dict:
    return json.loads((REPO / E43_RECORD).read_text())


def check_split(export: Path, seed: int, record: dict | None = None) -> dict:
    """The export's split counts for the seed equal those E4.3's record logged for that seed (same hash, same data)."""
    rec = record or e43_record()
    want = rec["per_run"][rx.seed_key(PCT, seed)]["split"]
    have = json.loads((export / f"split_seed{seed}.json").read_text())["counts"]
    diff = {k: (have.get(k), want.get(k)) for k in SPLIT_KEYS if have.get(k) != want.get(k)}
    if diff:
        raise SystemExit(f"seed {seed}: the export's split differs from E4.3's ({{key: (export, E4.3)}}): {diff}")
    return have


# ---- parts ------------------------------------------------------------------------------------------------------------

def env_for(raw: Path | None, cache: Path) -> dict:
    up = rx.upstream_dir()
    return {**os.environ, "PYTHONPATH": f"{REPO}:{up}", "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1",
            "HF_HOME": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "hf"), "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1", "MNE_FORCE_SERIAL": "true",
            "SYNAPTEXT_H5_WRITABLE": os.pathsep.join(str(p) for p in (cache, raw, export_dir()) if p is not None),
            "SYNAPTEXT_SIMPLEB2T": sw.simpleb2t_root(),
            "MPLCONFIGDIR": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "mpl")}


def part_export(args) -> None:
    """CPU: megxl_e412_export.py in the MEG-XL env under hpo_launch's read-only guard (trains nothing)."""
    out = export_dir()
    if (out / "export.json").is_file() and not args.force:
        print(f"export: done earlier ({out / 'export.json'})")
        return
    cache = runs_root() / FAMILY / "megxl_cache"
    if rx.caches_ready(cache):
        raise SystemExit(f"run E4.3's prepare stage first: {'; '.join(rx.caches_ready(cache))}")
    out.mkdir(parents=True, exist_ok=True)
    env = {**env_for(None, cache), **cpu_stage_env("cpu", "prepare")}
    cmd = [str(rx.xl_python()), "-m", "families.listening_meg.hpo_launch",
           str(REPO / "families" / "listening_meg" / "megxl_e412_export.py"),
           "--tree", str(data_root() / "libribrain"), "--cache", str(cache), "--out", str(out),
           "--upstream", str(rx.upstream_dir()), "--seeds", ",".join(map(str, SEEDS)), "--train-pct", str(PCT),
           "--workers", str(args.export_workers), "--synthetic-seed", str(SYNTHETIC_SEED)]
    print(" ".join(cmd), flush=True)
    with open(out / "log", "a") as log:
        rc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"export exited {rc}; see {out / 'log'}")
    rec = e43_record()
    for s in SEEDS:
        check_split(out, s, rec)
    print(f"export: {out / 'export.json'}; splits equal E4.3's for seeds {list(SEEDS)}")


def megxl_cmd(out: Path, cache: Path, seed: int, inp: str, args):
    tree, up = data_root() / "libribrain", rx.upstream_dir()
    ckpt, tok = rx.checkpoint_path(args.checkpoint), up / "brainstorm" / "neuro_tokenizers" / "biocodec_ckpt.pt"

    def cmd_for(epochs, resume_ckpt):
        return [str(rx.xl_python()), "-m", "families.listening_meg.hpo_launch",
                str(up / "brainstorm" / "evaluate_criss_cross_word_classification.py"),
                *rx.overrides(tree, out, cache, ckpt, tok, seed, PCT, args.device, args.workers, args.grad_ckpt,
                              epochs, resume_ckpt),
                f"+data.synthetic_input={inp}", f"+data.synthetic_seed={SYNTHETIC_SEED}"]
    return cmd_for, tree


def finish(out: Path, cond: str, seed: int, extra: dict) -> dict:
    r = {"condition": cond, "seed": seed, **score_dir(out, seed, cond), **extra,
         "summarised_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "complete": True}
    rx.write_atomic(out / "e412_summary.json", json.dumps(r, indent=1, default=str))
    return r


def load_done(out: Path) -> dict | None:
    d = rx._read_json(out / "e412_summary.json")
    return d if isinstance(d, dict) and d.get("complete") is True else None


def part_megxl(args, raw: Path, seed: int, gpu) -> dict:
    out = seed_dir(raw, args.input, seed)
    out.mkdir(parents=True, exist_ok=True)
    cache = runs_root() / FAMILY / "megxl_cache"
    with rx.lock_seed(out):
        done = load_done(out)
        if done:
            return done
        if rx.seed_status(out) == "train":
            cmd_for, tree = megxl_cmd(out, cache, seed, args.input, args)
            rx.train_seed(out, cmd_for, tree, env_for(raw, cache), seed, PCT, args, gpu)
        up = rx.finish_seed(out, PCT, seed, args.perm)   # E4.3's summary of the seed (top-10, provenance, peak)
        return finish(out, args.input, seed, {"upstream_summary": {k: up.get(k) for k in (
            rx.METRIC, "recompute_minus_upstream", "provenance", "split", "secs", "peak_cuda", "attempts",
            "resumed", "readonly_guard")}})


def part_simpleb2t(args, raw: Path, seed: int, gpu) -> dict:
    out = seed_dir(raw, "simpleb2t", seed)
    out.mkdir(parents=True, exist_ok=True)
    exp = export_dir()
    if not (exp / "export.json").is_file():
        raise SystemExit("run --part export first (E4.3's windows, split and targets)")
    split = check_split(exp, seed)
    with rx.lock_seed(out):
        done = load_done(out)
        if done:
            return done
        if not (out / "done.json").is_file():
            if args.device != "cuda":
                raise SystemExit("simpleb2t: training needs a GPU")
            cmd = [str(sb2t_python()), "-m", "families.listening_meg.hpo_launch",
                   str(REPO / "families" / "listening_meg" / "sb2t_train.py"),
                   "--export", str(exp), "--seed", str(seed), "--out", str(out)] + (["--smoke"] if args.smoke else [])
            print(" ".join(cmd), flush=True)
            with open(out / "log", "a") as log:
                rc = subprocess.run(cmd, cwd=REPO, env=env_for(raw, runs_root() / FAMILY / "megxl_cache"),
                                    stdout=log, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                raise SystemExit(f"simpleb2t seed {seed} exited {rc}; see {out / 'log'}")
        d = json.loads((out / "done.json").read_text())
        return finish(out, "simpleb2t", seed, {"training": d, "split": split,
                                               "peak_cuda": rx.peak_cuda(out / "log")})


def real_condition(e43_run: Path, record: dict | None = None) -> list[dict]:
    """E4.3's three 100% seeds re-scored; each seed's balanced top-10 must equal E4.3's record exactly."""
    rec = record or e43_record()
    if e43_run.name != rec["run_id"]:
        raise SystemExit(f"{e43_run} is not E4.3's recorded run {rec['run_id']}")
    rows = []
    for s in SEEDS:
        key = rx.seed_key(PCT, s)
        r = score_dir(e43_run / key, s, "real")
        want = rec["per_run"][key][rx.METRIC]
        if r["top10"]["balanced"] != want:
            raise SystemExit(f"{key}: re-scored balanced top-10 {r['top10']['balanced']} != E4.3's {want}")
        rows.append({"condition": "real", "seed": s, **r, "e43_run": rec["run_id"]})
    return rows


def aggregate(args, raw: Path) -> None:
    if args.e43_run is None:
        raise SystemExit("the aggregate pass needs --e43-run <E4.3's run directory> (the real-MEG condition)")
    t0 = time.time()
    per = {"real": real_condition(args.e43_run)}
    missing = []
    for cond in ("joint", "isolated", "simpleb2t"):
        per[cond] = []
        for s in SEEDS:
            d = load_done(seed_dir(raw, cond, s))
            if d is None:
                missing.append(f"{cond}_seed{s}")
            else:
                per[cond].append(d)
    if missing:
        raise SystemExit(f"refusing to aggregate {raw.name}: not finished: {', '.join(missing)}")
    summary = {c: {f"top{k}": {"balanced_mean": float(np.mean([r[f'top{k}']['balanced'] for r in per[c]])),
                               "balanced_seed_sd": float(np.std([r[f'top{k}']['balanced'] for r in per[c]], ddof=1)),
                               "chance": CHANCE[k],
                               "null_mean": float(np.mean([r[f'top{k}']['null']['mean'] for r in per[c]])),
                               "null_p_max": max(r[f"top{k}"]["null"]["p"] for r in per[c]),
                               "noise_input_mean": (float(np.mean([r["noise_input"][f"top{k}"] for r in per[c]]))
                                                    if all(r.get("noise_input") for r in per[c]) else None)}
                   for k in KS} for c in CONDITIONS}
    exp = json.loads((export_dir() / "export.json").read_text())
    path = write_record(FAMILY, METHOD, raw.name, {
        "dataset": "LibriBrain 2025, HF pnpl/LibriBrain@5a7c332 (serialised H5 + events), $SYNAPTEXT_DATA/libribrain",
        "upstream": {**rx.UPSTREAM, "SimpleB2T": SB2T}, "models": rx.MODELS,
        "patches": ["megxl_resume_rope.diff", "megxl_02_synthetic_input.diff"],
        "split_units": {"test": "segment: 50-word segments, 80/10/10 by a seed-salted hash of the segment text "
                                "(E4.3's split)", "val": "same"},
        "n_participants": 1, "subjects": ["sub-0"], "seeds": list(SEEDS), "train_pct": PCT,
        "metric": "balanced top-1 and top-10 among the 50 most frequent words (E4.3's set and rule)",
        "conditions": {
            "real": "MEG train, MEG test: E4.3's 100% seeds re-scored, no retraining",
            "joint": "synthetic train, synthetic test: one continuous signal per segment cut at the MEG windows' "
                     "bounds (shared samples kept)",
            "isolated": "synthetic train, synthetic test: one signal per window (nothing shared)",
            "simpleb2t": "MEG train, MEG test: SimpleB2T's isolated CNN + MLP, one window at a time "
                         f"({SB2T_LICENCE})"},
        "licence": {"simpleb2t": f"{SB2T_LICENCE}: SimpleB2T's simpleb2t/vendor/ model code, fetched at run time "
                                 "from the pinned clone and never committed; this condition is a research control "
                                 "only. The other conditions use no non-commercial model code (MEG-XL: its own "
                                 "licence, docs/third-party.md); LibriBrain's data is CC BY-NC 4.0 throughout."},
        "synthetic_generator": f"{SB2T} simpleb2t/synthetic.py pulse_stream, 50 Hz; fixed seeds for validation "
                               f"and test segments (base {SYNTHETIC_SEED}), a new draw per access for training",
        "cue_check": exp.get("cue"), "export": {k: exp.get(k) for k in ("vocabulary_size", "vocabulary_sha256",
                                                                       "splits", "windows")},
        "criteria": {"min_delta": MIN_DELTA, "floor_band": FLOOR_BAND, "p_max": P_MAX,
                     "fixed": "families/listening_meg/SPEC.md E4.12, before the run"},
        "timing_cue": timing_cue(per), "summary": summary, "per_run": per, "comparison": [],
        "record_written_on": "cpu", "wall_secs": round(time.time() - t0),
    })
    print(json.dumps({"timing_cue": timing_cue(per), "summary": summary}, indent=1))
    print(f"record: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["export", "megxl", "simpleb2t"], default=None,
                    help="omit with --device cpu --resume <run_id> for the aggregate pass")
    ap.add_argument("--input", choices=INPUTS, default=None, help="--part megxl: the synthetic input")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--resume", default=None, help="the run id the parts share")
    ap.add_argument("--e43-run", type=Path, default=None, help="aggregate: E4.3's run directory (real condition)")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--checkpoint", choices=["meg-xl-med", "meg-xl-med-v2"], default="meg-xl-med")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--export-workers", type=int, default=16)
    ap.add_argument("--perm", type=int, default=N_PERM)
    ap.add_argument("--no-epoch-resume", action="store_true")
    ap.add_argument("--resume-only", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="simpleb2t only: 1%% of the training windows, 1 epoch")
    ap.add_argument("--force", action="store_true", help="--part export: export again")
    args = ap.parse_args()
    args.stage = "train"   # what run_megxl.train_seed reads
    if args.resume is not None and not rx.RUN_ID_RE.match(args.resume):
        raise SystemExit(f"--resume {args.resume!r} is not a run_id")
    if args.part == "export":
        os.environ.update(cpu_stage_env("cpu", "prepare"))
        return part_export(args)
    if args.part is None:
        if args.device != "cpu" or args.resume is None:
            raise SystemExit("the aggregate pass is --device cpu --resume <run_id> --e43-run <dir>")
        raw = runs_root() / FAMILY / METHOD / args.resume
        if not raw.is_dir():
            raise SystemExit(f"no run directory {raw}")
        return aggregate(args, raw)
    if args.part == "megxl" and args.input is None:
        raise SystemExit("--part megxl needs --input joint or isolated")
    if args.smoke and args.part != "simpleb2t":
        raise SystemExit("--smoke is for --part simpleb2t; MEG-XL's smoke run is E4.10")
    from synaptext import gpu as guard
    grant, gpu = guard.bench_grant(), None
    if grant is not None:
        args.device = guard.bench_device(args.device, args.gpu, grant)
        gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"],
               "mem_cap_mib": os.environ.get("SYNAPTEXT_GPU_MEM_MIB")}
    elif args.device == "cuda":
        if args.gpu is None:
            raise SystemExit("--device cuda needs --gpu <index> (or launch with `synaptext run E4.12`)")
        gpu = guard.acquire(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.update(cpu_stage_env(args.device, "train"))   # --device cpu: refused (no training on CPU)
    run_id = args.resume or new_run_id("e412" + ("-smoke" if args.smoke else ""))
    raw = runs_root() / FAMILY / METHOD / run_id
    raw.mkdir(parents=True, exist_ok=True)
    cache = runs_root() / FAMILY / "megxl_cache"
    if args.part == "megxl" and rx.caches_ready(cache):
        raise SystemExit(f"run E4.3's prepare stage first: {'; '.join(rx.caches_ready(cache))}")
    for s in (int(x) for x in args.seeds.split(",")):
        r = (part_megxl if args.part == "megxl" else part_simpleb2t)(args, raw, s, gpu)
        print(f"{args.part} {args.input or ''} seed {s}: balanced top-1 {r['top1']['balanced']:.4f} "
              f"(null {r['top1']['null']['mean']:.4f}), top-10 {r['top10']['balanced']:.4f} "
              f"(null {r['top10']['null']['mean']:.4f}); run {run_id}", flush=True)


if __name__ == "__main__":
    main()
