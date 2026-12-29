"""E4.5, brainmagick side (docs/experiments.md "E4.5 controls"): the controls of E4.4's segment retrieval on
Gwilliams MEG-MASC, measured with the authors' code (facebookresearch/brainmagick@1aa77d2 and the patch series).

What E4.5 defines, and where each part comes from:
  shuffled pairing, at test     E4.4's three trained seeds, re-scored from the probabilities their evaluation saved
                                (no retraining): the true segments shuffled across the test samples, 100 times
                                (bm_launch.py sweep). E4.4's record already holds a 1,000-permutation null per seed.
  shuffled pairing, at training one training (seed 2036) on E4.4's split and recipe with every train / valid brain
                                segment paired with another segment's features (run_brainmagick --variant
                                shuffled_pairing), evaluated on the true test pairs.
  candidate-set size            N = 50, 100, 250, 500, 1,000, 1,363 (and the full 1,428 of our split), from the same
                                saved probabilities: per size, 100 draws of N - 1 other candidates for each test
                                sample besides its true segment (families/listening_meg/candidate_sweep.py), for
                                every model above and below.
  participant held out          three folds of nine of the 27 participants, each trained (seed 2036) on the other 18
                                and tested on the fold's test blocks (--variant heldout_f0/1/2), with the authors'
                                ablation without the per-participant layer; and the same ablation on E4.4's split
                                (--variant no_subject_layers) as the within-participant reference. No published target.
Criterion (docs/experiments.md, fixed before the run): with shuffled pairing, top-1 below twice chance. Applied here on the
full candidate set (1,428: 2 / 1,428 = 0.140%), to the model trained on shuffled pairs and to the mean of each E4.4
seed's test-time permutation null. The MEG-XL side of E4.5 (shuffled word labels, noise input, N = 20, 100, 250; 20%
+- 2 points) is not part of this record: run_e45_megxl.py writes its own.

Stages (CPU; the controls' training and evaluation are `synaptext run E4.5` stages, pipeline/pipelines/e45_brainmagick.toml):
  --stage check-patch  before any training: check_e45_patch.py in brainmagick's env checks patch 03's two controls on
                     fake datasets, and that Hydra composes each variant's overrides (run_brainmagick.VARIANTS) to the
                     values the variant means (variant_values() here, written independently of the override strings).
  --stage sweep-e44  reads E4.4's saved evaluation outputs from E4.4's run state (--e44-state: the Azure ML state
                     folder of job sleepy_shelf_r16n58r25n, mounted read-only) and writes <raw>/e44/seed<s>.json. Each
                     must give back E4.4's recorded top-1 / top-10 exactly (upstream's torch.topk path).
  --stage aggregate  scores each control model's saved probabilities the same way (<raw>/<variant>/seed<s>/sweep.json)
                     and writes the record results/listening_meg/brainmagick_gwilliams_controls/<run_id>.json.
<raw> is $SYNAPTEXT_RUNS/listening_meg/brainmagick_gwilliams_controls/<run_id>.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from synaptext.paths import REPO, runs_root
from synaptext.records import write_record
from families.listening_meg import run_brainmagick as rb

E44_RECORD = "results/listening_meg/brainmagick_gwilliams/20261209T045755Z-all.json"
E44_JOB = "sleepy_shelf_r16n58r25n"   # Azure ML; its state folder brainmagick/
SIZES = [50, 100, 250, 500, 1000, 1363]
DRAWS = 100
N_PERM = 100
CONTROL_SEEDS = [2036]
# How E4.5's brainmagick side differs from E4.4's setup (also in pipeline/experiments.toml E4.5, setup_differences).
SETUP_DIFFERENCES = [
    "one training seed (2036) per control",
    "held-out folds and their within-participant reference trained without the per-participant input layer "
    "(simpleconv.subject_layers=False, the authors' ablation in bm/grids/nmi/ablation_final.py): that layer has no "
    "trained weights for a participant the model never saw",
    "a held-out participant's MEG scalers are fit, from MEG only, on that participant's own training-split blocks, "
    "which no model sees; their test blocks are not used (patch brainmagick_03_e45_controls.diff, "
    "BatchScaler.fit_meg). brainmagick otherwise fits each recording's scaler on its training-split blocks",
    "patch brainmagick_03_e45_controls.diff adds dset.shuffle_pairing_seed and dset.test_subjects (off by default)",
    "candidate sets from our split's 1,428 unique test segments (paper 1,363); N = 1,363 is a sampled subset",
]
# Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
CRITERION = ("with shuffled pairing, top-1 below twice chance (EXPERIMENTS.md E4.5; brainmagick side): on the full "
             "candidate set, the model trained on shuffled pairs and the mean of each E4.4 seed's test-time "
             "permutation null")


def variant_values() -> dict:
    """What each variant must set in brainmagick's composed config, from its meaning (not from its override text)."""
    out = {"shuffled_pairing": {"dset.shuffle_pairing_seed": 0},
           "no_subject_layers": {"simpleconv.subject_layers": False}}
    for k, uids in rb.HELDOUT_FOLDS.items():
        out[f"heldout_f{k}"] = {"dset.test_subjects": list(uids), "simpleconv.subject_layers": False}
    return out


def stage_check_patch(raw: Path) -> None:
    values = variant_values()
    if sorted(values) != sorted(rb.VARIANTS):
        raise SystemExit(f"variants {sorted(rb.VARIANTS)} against checked values {sorted(values)}")
    folds = sorted(u for uids in rb.HELDOUT_FOLDS.values() for u in uids)
    if folds != rb.GWILLIAMS_UIDS or any(len(u) != 9 for u in rb.HELDOUT_FOLDS.values()):
        raise SystemExit(f"the folds {rb.HELDOUT_FOLDS} do not split the 27 participants into three of nine")
    f = raw / "check_patch.json"
    f.write_text(json.dumps({v: {"overrides": rb.VARIANTS[v], "values": values[v]} for v in rb.VARIANTS}, indent=1))
    bm, py = rb.bm_dirs()
    r = subprocess.run([str(py), str(rb.HERE / "check_e45_patch.py"), str(bm), str(f)],
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "WANDB_MODE": "disabled"})
    if r.returncode != 0:
        raise SystemExit(f"check_e45_patch.py: exit {r.returncode}")


def e44_eval_dir(state: Path, run_id: str, seed: int, sig: str) -> Path:
    return state / "runs" / rb.FAMILY / rb.METHOD / run_id / f"seed{seed}" / "dora" / "eval" / "signatures" / sig


def sweep(eval_dir: Path, seed: int, out: Path) -> dict:
    """bm_launch.py sweep on one model's saved evaluation (envs/listening_meg_bm, CPU), cached in `out`."""
    if out.exists():
        return json.loads(out.read_text())
    _bm, py = rb.bm_dirs()
    cmd = [str(py), str(rb.LAUNCH), "sweep", str(eval_dir), ",".join(map(str, SIZES)), str(DRAWS), str(N_PERM),
           str(seed)]
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if r.returncode != 0:
        raise SystemExit(f"bm_launch sweep {eval_dir}: exit {r.returncode}\n{r.stderr[-3000:]}")
    res = json.loads(r.stdout.strip().splitlines()[-1])
    res["secs"] = round(time.time() - t0)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"{out}: full top1 {res['full']['top1']:.4f} top10 {res['full']['top10']:.4f} of "
          f"{res['full']['n_candidates']} ({res['secs']}s)", flush=True)
    return res


def check_same(what: str, sw: dict, top1: float, top10: float, n_candidates: int) -> None:
    """The sweep's upstream-path scores must be the evaluation's own, and its tie-aware ones within the tied share."""
    up, full = sw["upstream_topk"], sw["full"]
    if abs(up["top1"] - top1) > 1e-6 or abs(up["top10"] - top10) > 1e-6 or full["n_candidates"] != n_candidates:
        raise SystemExit(f"{what}: the saved probabilities give top1 {up['top1']} top10 {up['top10']} of "
                         f"{full['n_candidates']}, the evaluation said {top1} / {top10} of {n_candidates}")
    slack = full["tied_samples"] / full["n_samples"] + 1e-6
    if abs(full["top1"] - up["top1"]) > slack or abs(full["top10"] - up["top10"]) > slack:
        raise SystemExit(f"{what}: tie-aware {full['top1']} / {full['top10']} against torch.topk {up}, beyond the "
                         f"tied share {slack}")


def run_sweeps(jobs: list) -> list:
    """Each (eval_dir, seed, out) in its own process at once: they are independent CPU recomputes."""
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        return list(ex.map(lambda j: sweep(*j), jobs))


def e44_record() -> dict:
    return json.loads((REPO / E44_RECORD).read_text())


def stage_sweep_e44(raw: Path, state: Path) -> dict:
    rec = e44_record()
    seeds = rec["seeds"]
    dirs = {s: e44_eval_dir(state, rec["run_id"], s, rec["summary"]["per_seed"][str(s)]["sig"]) for s in seeds}
    missing = [str(d) for d in dirs.values() if not (d / "probs_segment.pth").exists()]
    if missing:
        raise SystemExit(f"E4.4's saved evaluation is not in its run state: {missing}")
    out = dict(zip(seeds, run_sweeps([(dirs[s], s, raw / "e44" / f"seed{s}.json") for s in seeds])))
    for s in seeds:
        p = rec["summary"]["per_seed"][str(s)]
        check_same(f"E4.4 seed {s}", out[s], p["top1"], p["top10"], p["n_candidates"])
    return out


def group_ids(sw: dict) -> list[int]:
    return sorted(int(g) for g in sw["groups"])


def uid(i: int) -> str:
    """Participant uid of subject index i: brainmagick numbers the sorted uids of the recordings it extracts, and all
    27 participants have recordings in every E4.4 / E4.5 run (heldout folds filter after the numbering)."""
    return rb.GWILLIAMS_UIDS[i]


def weighted(groups: dict, ids: list[int], k: int) -> float:
    """Top-k over the samples of participants `ids`, from their per-participant scores (same candidate set)."""
    n = sum(groups[str(i)]["n_samples"] for i in ids)
    return sum(groups[str(i)][f"top{k}"] * groups[str(i)]["n_samples"] for i in ids) / n


def per_participant(sw: dict) -> dict:
    return {uid(int(g)): {"n_samples": v["n_samples"], "top1": v["top1"], "top10": v["top10"],
                          "null_top1_mean": v["null"]["top1"]["null_mean"], "p_top1": v["null"]["top1"]["p"],
                          "p_top10": v["null"]["top10"]["p"]} for g, v in sw["groups"].items()}


def size_rows(sw: dict) -> list:
    return [{k: e.get(k) for k in ("N", "draws", "n_samples", "top1_mean", "top1_sd", "top10_mean", "top10_sd",
                                   "chance_top1", "chance_top10", "null_top1_mean", "null_top10_mean",
                                   "p_top1_paired", "p_top10_paired", "skipped")} for e in sw["sizes"]]


def full_row(sw: dict) -> dict:
    f = sw["full"]
    return {"N": f["n_candidates"], "n_samples": f["n_samples"], "top1": f["top1"], "top10": f["top10"],
            "chance_top1": f["chance_top1"], "chance_top10": f["chance_top10"], "tied_samples": f["tied_samples"],
            "null_100": f["null"]}


def summarise(e44: dict, ctl: dict, results: dict) -> dict:
    """The record's body from the sweeps (e44: seed -> sweep; ctl: variant -> sweep) and the controls' result.json."""
    rec = e44_record()
    n_full = rec["summary"]["all"]["n_candidates"][0]
    thr = 2 / n_full
    sh = results["shuffled_pairing"]
    test_time = {str(s): {"null_100": e44[s]["full"]["null"], "null_1000_e44_record": rec["summary"]["per_seed"][str(s)]["null"],
                          "below_two_x_chance": e44[s]["full"]["null"]["top1"]["null_mean"] < thr} for s in e44}
    trained = {"seed": CONTROL_SEEDS[0], "sig": sh["sig"], "top1": sh["top1"], "top5": sh["top5"], "top10": sh["top10"],
               "n_test_samples": sh["n_test_samples"], "n_candidates": sh["n_candidates"], "null_1000": sh["null"],
               "null_100": ctl["shuffled_pairing"]["full"]["null"], "epochs_run": sh.get("epochs_run"),
               "train_secs": sh["train_secs"], "below_two_x_chance": sh["top1"] < thr}
    passed = trained["below_two_x_chance"] and all(v["below_two_x_chance"] for v in test_time.values())

    sizes = {f"e44_seed{s}": size_rows(e44[s]) for s in e44}
    sizes.update({v: size_rows(sw) for v, sw in ctl.items()})
    mean_e44 = []
    for i, n in enumerate(SIZES):
        rows = [sizes[f"e44_seed{s}"][i] for s in e44]
        if any(r.get("skipped") for r in rows):
            continue
        mean_e44.append({"N": n, "top1": float(np.mean([r["top1_mean"] for r in rows])),
                         "top10": float(np.mean([r["top10_mean"] for r in rows])),
                         "chance_top1": 1 / n, "chance_top10": min(1.0, 10 / n)})
    full = {f"e44_seed{s}": full_row(e44[s]) for s in e44}
    full.update({v: full_row(sw) for v, sw in ctl.items()})

    folds = {}
    for k, uids in rb.HELDOUT_FOLDS.items():
        v = f"heldout_f{k}"
        want = [rb.GWILLIAMS_UIDS.index(u) for u in uids]
        got = group_ids(ctl[v])
        if got != want:   # the patch's hold-out must leave exactly the fold's participants in the test split
            raise SystemExit(f"{v}: test samples come from participants {[uid(i) for i in got]}, the fold is {uids}")
        r = results[v]
        folds[v] = {
            "test_participants": uids, "n_test_samples": r["n_test_samples"], "n_candidates": r["n_candidates"],
            "top1": r["top1"], "top10": r["top10"], "null_1000": r["null"], "null_100": ctl[v]["full"]["null"],
            "per_participant": per_participant(ctl[v]),
            "within_participant_same_samples": {
                "no_subject_layers": {f"top{kk}": weighted(ctl["no_subject_layers"]["groups"], want, kk) for kk in (1, 10)},
                "e44_paper_config_mean_of_seeds": {f"top{kk}": float(np.mean([weighted(e44[s]["groups"], want, kk)
                                                                              for s in e44])) for kk in (1, 10)}},
        }
    n_all = sum(f["n_test_samples"] for f in folds.values())
    heldout_mean = {f"top{kk}": sum(f[f"top{kk}"] * f["n_test_samples"] for f in folds.values()) / n_all
                    for kk in (1, 10)}
    return {
        "criterion": CRITERION,
        "criterion_threshold_top1": thr,
        "passed": passed,
        "passed_scope": "brainmagick side of E4.5 only; the MEG-XL side has its own record under "
                        "results/listening_meg/megxl_word_retrieval_controls/",
        "controls": {
            "shuffled_pairing_test_time": test_time,
            "shuffled_pairing_training": trained,
            "candidate_set_size": {"full_set": full, "sizes": sizes, "e44_mean_of_seeds": mean_e44},
            "participant_heldout": {"folds": folds, "all_folds_sample_weighted": heldout_mean,
                                    "no_subject_layers_on_e44_split": {
                                        "top1": results["no_subject_layers"]["top1"],
                                        "top10": results["no_subject_layers"]["top10"],
                                        "n_candidates": results["no_subject_layers"]["n_candidates"],
                                        "null_1000": results["no_subject_layers"]["null"]}},
            "per_participant_e44": {f"seed{s}": per_participant(e44[s]) for s in e44},
        },
    }


def stage_aggregate(run_id: str, raw: Path, state: Path | None) -> Path:
    e44 = {s: json.loads((raw / "e44" / f"seed{s}.json").read_text()) for s in e44_record()["seeds"]
           if (raw / "e44" / f"seed{s}.json").exists()}
    if len(e44) != len(e44_record()["seeds"]):
        if state is None:
            raise SystemExit("E4.4's sweeps are missing: run --stage sweep-e44 --e44-state <E4.4 state> first")
        e44 = stage_sweep_e44(raw, state)
    s = CONTROL_SEEDS[0]
    missing = [v for v in rb.VARIANTS if not (raw / v / f"seed{s}" / "result.json").exists()]
    if missing:
        raise SystemExit(f"run {run_id}: variants {missing} have no result.json for seed {s}; train and evaluate them "
                         f"first (synaptext run E4.5 -- --resume {run_id} --variant <v> --seeds {s} --no-record)")
    trains = {v: json.loads((raw / v / f"seed{s}" / "train.json").read_text()) for v in rb.VARIANTS}
    res = {v: json.loads((raw / v / f"seed{s}" / "result.json").read_text()) for v in rb.VARIANTS}
    results = {v: res[v]["result"] for v in rb.VARIANTS}
    for v, t in trains.items():
        if t.get("variant") != v or t["smoke"]:
            raise SystemExit(f"{raw / v}: train.json says variant {t.get('variant')}, smoke {t['smoke']}")
    jobs = [(raw / v / f"seed{s}" / "dora" / "eval" / "signatures" / results[v]["sig"], s,
             raw / v / f"seed{s}" / "sweep.json") for v in rb.VARIANTS]
    ctl = dict(zip(rb.VARIANTS, run_sweeps(jobs)))
    for v in rb.VARIANTS:
        check_same(v, ctl[v], results[v]["top1"], results[v]["top10"], results[v]["n_candidates"])
    body = summarise(e44, ctl, results)
    rec = e44_record()
    patches = rb.seeds_patches(trains)
    if patches != rb.PATCHES:
        raise SystemExit(f"E4.5's trainings held {patches}, not the patch series {rb.PATCHES}")
    split = rb.STUDIES["gwilliams2022"]["split"]
    path = write_record(rb.FAMILY, rb.CONTROLS_METHOD, run_id, {
        "experiment": "E4.5",
        "dataset": rb.STUDIES["gwilliams2022"]["dataset"],
        "upstream": rb.UPSTREAM, "patches": patches, "patches_checked": True,
        "wav2vec2": {"model": rb.W2V_MODEL, "revision": rb.seeds_wav2vec(trains, "gwilliams2022")},
        "e44": {"record": E44_RECORD, "run_id": rec["run_id"], "bench_commit": rec["bench_commit"], "azure_job": E44_JOB,
                "seeds": rec["seeds"], "sigs": {str(x): rec["summary"]["per_seed"][str(x)]["sig"] for x in rec["seeds"]}},
        "variants": {v: {"overrides": rb.VARIANTS[v], "seed": s, "sig": results[v]["sig"],
                         "train_start_utc": trains[v]["start_utc"], "train_end_utc": trains[v]["end_utc"],
                         "eval_end_utc": res[v]["end_utc"], "gpu": {"train": trains[v]["gpu"], "eval": res[v]["gpu"]},
                         "epochs_run": results[v].get("epochs_run")} for v in rb.VARIANTS},
        "config": "bm/grids/nmi/main_table.py: model=clip_conv, dset.selections=[gwilliams2022]; + optim.emulate_gpus=2 "
                  "(E4.4), + each variant's overrides",
        "metric": "segment-level top-1 / top-10 among the unique test segments (scripts/run_eval_probs.py); candidate "
                  "subsets and nulls re-scored from its saved probabilities (families/listening_meg/candidate_sweep.py)",
        "split_units": {"e44, shuffled_pairing, no_subject_layers": split,
                        **{f"heldout_f{k}": (f"participant: test = the test story blocks of participants {u} (9 of 27); "
                                             f"train and valid = the other 18 participants' train / valid blocks")
                           for k, u in rb.HELDOUT_FOLDS.items()}},
        "n_participants": 27,
        "candidate_sets": {"full": rec["summary"]["all"]["n_candidates"][0],
                           "paper": rb.STUDIES["gwilliams2022"]["paper_candidates"], "sizes": SIZES, "draws": DRAWS,
                           "n_perm": N_PERM,
                           "how": "per draw and sample, its true segment and N - 1 other unique test segments drawn "
                                  "uniformly (one shuffle of the candidates per draw: the first N if they hold the "
                                  "true one, else the first N - 1 and the true one); chance k / N"},
        "setup_differences": SETUP_DIFFERENCES,
        **body,
        "comparison": [],
        # Records keep this text as earlier runs wrote it (the plan was EXPERIMENTS.md then).
        "comparison_note": "E4.5 has no published values: its criterion is a control (EXPERIMENTS.md E4.5).",
        "not_in_this_record": "MEG-XL side of E4.5 (shuffled word labels, noise input, N = 20, 100, 250): "
                              "results/listening_meg/megxl_word_retrieval_controls/",
        "device": "cuda for the trainings and evaluations, cpu for the re-scoring",
        "raw_dir": str(raw),
    })
    print(json.dumps({k: body[k] for k in ("criterion_threshold_top1", "passed")}, indent=1))
    print(json.dumps(body["controls"]["shuffled_pairing_training"], indent=1))
    print(json.dumps(body["controls"]["participant_heldout"]["all_folds_sample_weighted"], indent=1))
    print(f"record: {path}")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["check-patch", "sweep-e44", "aggregate"], required=True)
    ap.add_argument("--resume", "--run-id", dest="resume", required=True, metavar="RUN_ID", help="the E4.5 run id")
    ap.add_argument("--e44-state", default=None, help="E4.4's run state (holds runs/listening_meg/...)")
    args = ap.parse_args(argv)
    raw = runs_root() / rb.FAMILY / rb.CONTROLS_METHOD / args.resume
    raw.mkdir(parents=True, exist_ok=True)
    state = Path(args.e44_state) if args.e44_state else None
    if args.stage == "check-patch":
        stage_check_patch(raw)
    elif args.stage == "sweep-e44":
        if state is None:
            raise SystemExit("--stage sweep-e44 needs --e44-state")
        stage_sweep_e44(raw, state)
    else:
        stage_aggregate(args.resume, raw, state)


if __name__ == "__main__":
    sys.exit(main())
