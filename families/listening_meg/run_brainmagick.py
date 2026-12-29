"""E4.4 and E4.6: brainmagick segment retrieval (Défossez et al. 2023) with the authors' code, on Gwilliams MEG-MASC
(--study gwilliams2022, E4.4, the default) or Brennan & Hale 2019 EEG (--study brennan2019, E4.6).

Upstream: facebookresearch/brainmagick@1aa77d2, with the patch series families/listening_meg/patches/series gives
(brainmagick_emulate_gpus.diff, then brainmagick_02_brennan_nemar.diff, which only adds a reader for NEMAR's BrainVision
copy of Brennan 2019). The paper's run is bm/grids/nmi/main_table.py: model=clip_conv, dset.selections=[<study>],
seeds 2036-2038, 2 GPUs, with no other override for either study. The CLIP loss takes its negatives inside each GPU's share of the batch (README: "the number of GPUs matter a
lot for contrastive losses"), so on one card we emulate two: optim.emulate_gpus=2 splits the batch of 256 into
micro-batches of 128 and averages their gradients per update, as DDP does. What still differs: BatchNorm running
statistics are updated once per micro-batch, and the data order comes from one shuffled loader, not two shards.

Metric (paper Table 2 / A.1): segment-level top-1 and top-10 accuracy, each test sample ranked against every unique
test segment (paper: 1,363 candidates for Gwilliams, 190 for Brennan), computed by upstream scripts/run_eval_probs.py
(acc.csv).
Chance: k / n_candidates. Control: a permutation null on the saved probabilities (true segments shuffled across
test samples, 1,000 times; bm_launch.py null). Split (upstream, = the paper's): blocks of the same stories assigned to
train / valid / test (70 / 10 / 20 % of blocks); the same participants in every split (27 for Gwilliams; for Brennan
the recordings check_brennan.py keeps: 31 of the paper's 33 at most, as NEMAR has no S04 or S16).

Brennan 2019 (E4.6) reads $SYNAPTEXT_DATA/brennan2019 as `setup.sh prepare E4.6` lays it out (download/ for brainmagick's
study loader, check.json from check_brennan.py). The record carries the recordings used, the ones excluded and why,
the data check and the deviations (families/listening_meg/SPEC.md, "Brennan 2019 from NEMAR nm000180").

The bench helpers need Python >= 3.10 and brainmagick needs 3.8, so this orchestrator runs in envs/core and starts
envs/listening_meg_bm through families/listening_meg/bm_launch.py.

Stages:
  --stage prepare   CPU, once, before any GPU run: preprocessing and wav2vec features into the shared cache
                    (download_only=true); writes <cache>/PREPARED.json
  --stage train     GPU: one training per seed; seed<s>/train.json lists its XP signature
  --stage eval      GPU: run_eval_probs for each seed's XP and the null (seed<s>/result.json), then the record
  --stage all       train, then eval (default)
  --stage aggregate CPU, with --resume: reads every seed's train.json and result.json and writes the record; trains
                    and evaluates nothing
Every seed has its own folder <raw>/seed<s>/ (dora folder, log, train.json, result.json), so seeds of one run can
train at the same time, each in its own invocation on its own card: --resume <run_id> --seeds <s> --no-record (train
and eval that seed, no record), then --stage aggregate --device cpu --resume <run_id>. A seed with train.json is not
trained again, one with result.json is not evaluated again. A training cut off mid-way is started again in the same
dora XP folder (same signature), where upstream's solver picks up its own checkpoint if it saved one.
Usage: python -m families.listening_meg.run_brainmagick --stage prepare --device cpu
             $SYNAPTEXT_ROOT/bin/synaptext run E4.4 --gpu <card> -- --device cuda
E4.6:        the same, with --study brennan2019 (synaptext run E4.6 passes it)
One seed per card: synaptext run E4.4 --gpu <k> -- --device cuda --resume <run_id> --seeds <s> --no-record   (per seed)
                   python -m families.listening_meg.run_brainmagick --stage aggregate --device cpu --resume <run_id>
E4.5 controls (--variant <name>, VARIANTS below; patches/brainmagick_03_e45_controls.diff): E4.4's run with one
             control switched on, one invocation per variant and seed under the E4.5 run id, never a record of its
             own (families/listening_meg/run_e45_brainmagick.py writes E4.5's):
             synaptext run E4.5 --gpu <k> -- --device cuda --resume <run_id> --variant <name> --seeds <s> --no-record
             into $SYNAPTEXT_RUNS/listening_meg/brainmagick_gwilliams_controls/<run_id>/<name>/seed<s>/
Smoke:       python -m families.listening_meg.run_brainmagick --smoke --gpu <card>   (2 recordings, 1 epoch x 5 updates)
             --device cpu is only for --stage prepare and --stage aggregate: no model training on CPU
             (cpu_rule.py)
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from synaptext.paths import REPO, data_root, runs_root
from synaptext.records import new_run_id, write_record
from families.listening_meg.cpu_rule import cpu_stage_env

FAMILY = "listening_meg"
HERE = Path(__file__).resolve().parent
UPSTREAM = {"brainmagick": "facebookresearch/brainmagick@1aa77d2dbd801b4901aeadfd8606d26a89ee7e3e"}
TOL_POINTS = 3.0          # experiments.toml E4.4 and E4.6
LAUNCH = HERE / "bm_launch.py"
STUDIES = {
    "gwilliams2022": {
        "experiment": "E4.4", "method": "brainmagick_gwilliams", "cache": "bm_cache",
        "dataset": "Gwilliams et al. 2022 MEG-MASC (OSF ag3kj, h2tzn, u5327), $SYNAPTEXT_DATA/gwilliams2022",
        "split": "segment: 20% of story blocks; same 27 participants in train, valid and test",
        "n_participants": 27, "paper_candidates": 1363,
        "one_sided_top1": 0.383,   # SPEC.md section 5, criterion A-G: mean top-1 within 3 points of 41.3% (>= 38.3%)
    },
    "brennan2019": {
        "experiment": "E4.6", "method": "brainmagick_brennan", "cache": "bm_cache_brennan",
        "dataset": ("Brennan & Hale 2019 EEG: NEMAR nm000180 @ e37db55 (BIDS conversion of Deep Blue v1's FieldTrip "
                    "files; proc/*.mat and wavs re-hosted from Deep Blue v2) and Deep Blue's own "
                    "AliceChapterOne-EEG.csv; $SYNAPTEXT_DATA/brennan2019 (pipeline/datasets/brennan2019.toml)"),
        "split": "segment: 20% of story blocks; the same participants (recordings) in train, valid and test",
        "n_participants": None, "paper_candidates": 190, "paper_recordings": 33,
        "one_sided_top1": None,
    },
}
METHOD = STUDIES["gwilliams2022"]["method"]   # the default study's (E4.4)

# E4.5, brainmagick side (docs/experiments.md "E4.5 controls"): E4.4's configuration with one control on, set
# by the overrides patches/brainmagick_03_e45_controls.diff adds (both off by default). Fixed before any E4.5 result.
#   shuffled_pairing   every train / valid brain segment takes the wav2vec features of another segment of its split
#                      (one fixed permutation per split, seeds 0 and 1); the test split keeps its true pairs.
#   heldout_f<k>       participant held out: the 27 participants (sorted uids 01-27) in three folds of nine, fold k =
#                      every third uid from the k-th; their recordings go to test only (test story blocks, so the test
#                      segments are unseen in both senses), the other 18 participants' to train and valid only. The
#                      paper's per-participant input layer (simpleconv.subject_layers) has no trained weights for a
#                      participant it never saw, so these folds use the authors' own ablation without it
#                      (bm/grids/nmi/ablation_final.py: simpleconv.subject_layers=False). Each held recording's MEG
#                      scaler is fit on its own train-split blocks, which no model sees (patch 03, BatchScaler.fit_meg).
#   no_subject_layers  that ablation on E4.4's split: the within-participant reference for the held-out folds.
CONTROLS_METHOD = "brainmagick_gwilliams_controls"
GWILLIAMS_UIDS = [f"{i:02d}" for i in range(1, 28)]
HELDOUT_FOLDS = {k: GWILLIAMS_UIDS[k::3] for k in range(3)}
VARIANTS = {
    "shuffled_pairing": ["dset.shuffle_pairing_seed=0"],
    **{f"heldout_f{k}": ["simpleconv.subject_layers=false",
                         "dset.test_subjects=[" + ",".join(f"'{u}'" for u in uids) + "]"]
       for k, uids in HELDOUT_FOLDS.items()},
    "no_subject_layers": ["simpleconv.subject_layers=false"],
}


def patch_series(clone: str = "facebookresearch__brainmagick") -> list[str]:
    """The patches setup applies to the clone's worktree, in order (patches/series)."""
    for line in (HERE / "patches" / "series").read_text().splitlines():
        f = line.split()
        if f and not f[0].startswith("#") and f[0] == clone:
            return [f"families/listening_meg/patches/{n}.diff" for n in f[1:]]
    return []


PATCHES = patch_series()
# the pretrained model brainmagick's Wav2VecTransformer feature loads (from_pretrained, offline, from HF_HOME)
W2V_MODEL = "facebook/wav2vec2-large-xlsr-53"


def wav2vec_revision(hf_home: Path) -> str | None:
    """The revision of W2V_MODEL that brainmagick loads under HF_HUB_OFFLINE=1: the commit huggingface_hub's cache
    resolves `main` to (<hf_home>/hub/models--facebook--wav2vec2-large-xlsr-53/refs/main). None when it is not there."""
    ref = hf_home / "hub" / f"models--{W2V_MODEL.replace('/', '--')}" / "refs" / "main"
    rev = ref.read_text().strip() if ref.is_file() else ""
    return rev if re.fullmatch(r"[0-9a-f]{40}", rev) else None


def prepared_wav2vec(cache: Path, w2v: str | None) -> None:
    """E4.6 trains on the wav2vec features its prepare stage cached, so the revision training loads must be the one
    prepare recorded in <cache>/PREPARED.json. Refuses a PREPARED.json without one, or another."""
    prep = json.loads((cache / "PREPARED.json").read_text()).get("wav2vec_revision")
    if prep is None or prep != w2v:
        raise SystemExit(f"{cache}/PREPARED.json: the features were cached with {W2V_MODEL} revision {prep}, training "
                         f"would load {w2v}: run --stage prepare again")


def seeds_wav2vec(trains: dict, study: str) -> str | None:
    """The wav2vec 2.0 revision the seeds loaded (train.json `wav2vec_revision`): their common one. Seeds that loaded
    different revisions are refused; so are E4.6 seeds without one (the record names it). For E4.4,
    None when a seed did not record it (seeds trained before this field existed)."""
    vals = {s: t.get("wav2vec_revision") for s, t in trains.items()}
    if len(set(vals.values()) - {None}) > 1:
        raise SystemExit(f"the seeds loaded different {W2V_MODEL} revisions: {vals}; one record cannot hold them")
    if None in vals.values():
        if study == "brennan2019":
            raise SystemExit(f"E4.6's seeds {[s for s, v in vals.items() if v is None]} recorded no {W2V_MODEL} revision")
        return None
    return next(iter(vals.values()), None)


def held_patches(worktree: Path, patches: list[str] = PATCHES, root: Path = REPO) -> list[str] | None:
    """The patches of the series that the worktree holds, in series order: those whose reverse applies there
    (`git apply --check -R` exits 0; it exits 1 for a patch that is not held. The series' patches change disjoint
    lines: emulate_gpus and 03_e45_controls both edit bm/conf/config.yaml, in sections far apart, so each one's
    reverse applies with or without the other). None when there is no worktree or a probe failed (any other exit). Each seed writes this into its
    train.json when it trains, and the record lists those, not the series: an env whose clone got one patch only
    holds emulate_gpus only."""
    if not (worktree / ".git").exists():
        return None
    held = []
    for p in patches:
        rc = subprocess.run(["git", "-C", str(worktree), "apply", "--check", "-R", str(root / p)],
                            capture_output=True).returncode
        if rc == 0:
            held.append(p)
        elif rc != 1:
            return None
    return held


def note_held_patches(d: Path, held: list[str] | None, resumed: bool) -> None:
    """Append this training start's probe (held_patches) to <seed dir>/held_patches.jsonl. A seed resumed from its
    checkpoint may have started on another worktree: when the seed's XP exists but no earlier start
    left a probe, that start is written as an unknown one first."""
    f = d / "held_patches.jsonl"
    earlier = f.read_text().splitlines() if f.exists() else []
    with f.open("a") as o:
        if resumed and not earlier:
            o.write(json.dumps({"utc": None, "held": None, "what": "an earlier training start left no probe"}) + "\n")
        o.write(json.dumps({"utc": utc(time.time()), "held": held}) + "\n")


def seed_held_patches(d: Path) -> tuple[list[str] | None, int]:
    """The patches every training start of the seed found (note_held_patches), and how many starts there were. None
    (not checked) when any start's probe is unknown or failed, or when two starts found different patches."""
    f = d / "held_patches.jsonl"
    probes = [json.loads(x)["held"] for x in f.read_text().splitlines()] if f.exists() else []
    same = bool(probes) and probes[0] is not None and all(p == probes[0] for p in probes)
    return (probes[0] if same else None), len(probes)


def seeds_patches(trains: dict) -> list[str] | None:
    """The patches the worktree held when the seeds trained (train.json `held_patches`): their common list, or None
    (not checked) when a seed did not record it or its probe failed. Seeds that trained on different patches are
    refused."""
    vals = {s: t.get("held_patches") for s, t in trains.items()}
    known = {s: v for s, v in vals.items() if v is not None}
    if len({tuple(v) for v in known.values()}) > 1:
        raise SystemExit(f"the seeds trained on different brainmagick patches: {known}; one record cannot hold them")
    return next(iter(known.values())) if known and len(known) == len(vals) else None


def bm_dirs():
    root = Path(os.environ["SYNAPTEXT_ROOT"])
    return (root / "upstream" / "_patched" / "facebookresearch__brainmagick",
            root / "envs" / "listening_meg_bm" / "bin" / "python")


def overrides(study: Path, cache: Path, workers: int, device: str, smoke: bool, name: str = "gwilliams2022") -> list[str]:
    o = ["model=clip_conv", f"dset.selections=[{name}]", f"study_paths.default.{name}={study}",
         f"cache={cache}", f"features_models={cache.parent / 'bm_features_models'}", f"num_workers={workers}",
         f"device={device}", "optim.emulate_gpus=2"]
    if smoke:
        o += ["dset.n_recordings=2", "optim.epochs=1", "optim.max_batches=5", "test.wer_recordings=2"]
    return o


def xps(dora: Path) -> set[str]:
    d = dora / "xps"
    return {p.name for p in d.iterdir()} if d.exists() else set()


def run(cmd: list, cwd: Path, env: dict, log: Path) -> None:
    print(" ".join(str(c) for c in cmd), flush=True)
    with open(log, "a") as f:
        rc = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        raise SystemExit(f"exit {rc}; see {log}")


def read_acc(eval_dir: Path) -> dict:
    acc = {int(r["topk"]): float(r["acc_segment"]) for r in csv.DictReader(open(eval_dir / "acc.csv"))}
    stats = {r[0]: float(r[1]) for r in csv.reader(open(eval_dir / "negative_stats.csv")) if r and r[0] != ""}
    return {"top1": acc[1], "top5": acc[5], "top10": acc[10],
            "n_test_samples": int(stats["n_test_samples"]), "n_candidates": int(stats["n_test_segments"])}


def check_recomputed(acc: dict, nul: dict) -> None:
    """The null recomputes top-1/top-10 from the saved probabilities: refuse a record whose metric disagrees."""
    for k in ("top1", "top10"):
        if abs(acc[k] - nul[k]["observed"]) > 1e-6:
            raise SystemExit(f"{k}: acc.csv says {acc[k]}, recomputed from probs_segment.pth {nul[k]['observed']}")
    if acc["n_candidates"] != nul["n_candidates"] or acc["n_test_samples"] != nul["n_samples"]:
        raise SystemExit(f"candidates/samples differ: acc.csv {acc}, saved tensors {nul}")


def read_order(dora: Path, cmd: str) -> list[str] | None:
    """The recording uids in brainmagick's recording-index order, as bm_launch.py logged them for `cmd` (train or
    eval) into the seed's dora folder; None when that run predates the log."""
    f = dora / f"recording_order.{cmd}.json"
    return [o["recording_uid"] for o in json.loads(f.read_text())["recordings"]] if f.exists() else None


def recording_orders(trains: dict, results: dict) -> dict:
    """The record's `recording_order`: per seed, the order its training and its evaluation numbered the recordings in
    (the checkpoint's per-recording scalers are keyed by that number), and whether the two are the same."""
    out = {}
    for s in trains:
        tr, ev = trains[s].get("recording_order"), results[s].get("recording_order")
        out[str(s)] = {"train": tr, "eval": ev, "same": None if tr is None or ev is None else tr == ev}
    return out


def utc(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def seed_dir(raw: Path, s: int) -> Path:
    """<raw>/seed<s>: the seed's dora folder (XP and eval outputs), log, train.json and result.json."""
    return raw / f"seed{s}"


def summarise(seeds: list, per_seed: dict, smoke: bool, study: str = "gwilliams2022") -> tuple[dict, list]:
    """Mean and seed SD of top-1 / top-10 over seeds, and the comparison rows against pipeline/published/targets.csv."""
    cfg = STUDIES[study]
    t1 = np.array([per_seed[s]["top1"] for s in seeds])
    t10 = np.array([per_seed[s]["top10"] for s in seeds])
    n_cand = sorted({per_seed[s]["n_candidates"] for s in seeds})
    summary = {"all": {"top1": float(t1.mean()), "top10": float(t10.mean()),
                       "top1_seed_sd": float(t1.std(ddof=1)) if len(seeds) > 1 else None,
                       "top10_seed_sd": float(t10.std(ddof=1)) if len(seeds) > 1 else None,
                       "n_candidates": n_cand, "chance_top1": 1 / n_cand[0], "chance_top10": 10 / n_cand[0],
                       "null_p_max": max(per_seed[s]["null"]["top1"]["p"] for s in seeds),
                       **({"meets_one_sided_top1": bool(t1.mean() >= cfg["one_sided_top1"])}
                          if cfg["one_sided_top1"] is not None else {}),
                       "candidates_match_paper": n_cand == [cfg["paper_candidates"]]},
               "per_seed": per_seed}
    rows = []
    if not smoke:
        for t in csv.DictReader(open(REPO / "pipeline" / "published" / "targets.csv")):
            if t["family"] != FAMILY or t["method"] != cfg["method"]:
                continue
            vals = t1 if t["metric_key"] == "top1" else t10
            m, pub = float(vals.mean()), float(t["value"])
            rows.append({"target_id": t["target_id"], "condition": t["condition"], "metric": t["metric_key"],
                         "split_unit": t["split_unit"], "published": pub, "measured": round(m, 4),
                         "gap_points": round(100 * (m - pub), 2),
                         "seed_sd_points": round(100 * vals.std(ddof=1), 2) if len(vals) > 1 else None,
                         "meets_criterion": abs(100 * (m - pub)) <= TOL_POINTS, "source": t["source"]})
    return summary, rows


def nemar_vhdr(download: Path, s: str) -> Path:
    """patches/brainmagick_02_brennan_nemar.diff `_nemar_vhdr`: NEMAR's BrainVision header of recording S<n>."""
    sub = f"sub-{int(s[1:]):03d}"
    return download / "nm000180" / sub / "eeg" / f"{sub}_task-alicelistening_eeg.vhdr"


def brennan_loadable(download: Path) -> list[str]:
    """The recordings patch 02's `iter` yields from brainmagick's download folder, sorted: its study (proc/S<n>.mat
    less its bads) with Deep Blue's S<n>.mat or NEMAR's header (`_nemar_vhdr`) there. A link that does not resolve
    does not count."""
    from families.listening_meg.check_brennan import BM_BADS
    study = sorted(p.stem for p in (download / "proc").glob("S*.mat") if p.stem not in BM_BADS)
    return [s for s in study if (download / f"{s}.mat").exists() or nemar_vhdr(download, s).exists()]


BM_ITER_LINE = re.compile(r"brennan2019: no EEG for \[([^\]]*)\]; (\d+) recordings")


def bm_recordings(log: Path, chk: dict) -> dict:
    """brainmagick's own count of E4.6's recordings: the line patch 02's `iter` prints in a seed's log when it leaves
    recordings out, against check.json. Every such line must name exactly the recordings of brainmagick's study that
    check.json leaves out (missing on NEMAR or excluded) and count exactly its used ones."""
    left_out = sorted(set(chk["missing_on_nemar"]) | set(chk["exclude"]))
    seen = [(sorted(re.findall(r"S\d\d", m.group(1))), int(m.group(2)))
            for m in BM_ITER_LINE.finditer(log.read_text(errors="replace"))]
    if left_out and not seen:
        raise SystemExit(f"{log}: brainmagick printed no recording count; check.json leaves out {left_out}")
    wrong = [x for x in seen if x != (left_out, len(chk["used"]))]
    if wrong:
        raise SystemExit(f"{log}: brainmagick left out {wrong[0][0]} and loaded {wrong[0][1]} recordings; check.json "
                         f"leaves out {left_out} and uses {len(chk['used'])}: run `setup.sh prepare E4.6` again")
    return {"loaded": len(chk["used"]), "left_out": left_out, "lines": len(seen)}


def brennan_data(study_path: Path) -> dict:
    """What E4.6's record says about its data: the recordings brainmagick finds in the prepared layout, every one left
    out with its reason (check.json `excluded`, copied as it is), the data check, and the deviations (SPEC "Brennan
    2019 from NEMAR nm000180")."""
    raw = (study_path / "check.json").read_bytes()
    chk = json.loads(raw)
    linked = brennan_loadable(study_path / "download")
    if linked != sorted(chk["used"]):
        raise SystemExit(f"brainmagick would load {linked} from {study_path}/download, check.json uses {chk['used']}: "
                         f"run `setup.sh prepare E4.6` again")
    differs = {s: chk["per_recording"][s]["v2_size_differs"] for s in chk["v2_size_differs"]}
    missing = chk["missing_on_nemar"]
    pv = chk["proc_v1"]
    from families.listening_meg.check_brennan import V1_PROC_BLOB, V1_PROC_COMMIT
    if pv.get("git_blob_sha1") != V1_PROC_BLOB:
        raise SystemExit(f"{study_path}/{pv['zip']} has git blob {pv.get('git_blob_sha1')}, not {V1_PROC_BLOB} (the file "
                         f"at SeanNobel/speech-decoding@{V1_PROC_COMMIT[:7]}): it is not Deep Blue v1's proc.zip")
    return {
        "n_recordings": {"used": len(linked), "of": STUDIES["brennan2019"]["paper_recordings"],
                         "missing_on_nemar": missing, "excluded_by_check": chk["exclude"],
                         "failed_check": chk["failed"]},
        "recordings": linked,
        "excluded_recordings": chk["excluded"],
        "data_check": {"tool": "families/listening_meg/check_brennan.py", "failed": chk["failed"],
                       "sha1_equal_to_deepblue_v2": f"{chk['sha1_equal']} of {chk['sha1_compared']}",
                       "v2_size_differs": differs, "proc_v1": pv, "check_json_sha256": hashlib.sha256(raw).hexdigest()},
        "deviations": [
            "EEG from NEMAR nm000180 @ e37db55, NEMAR's BrainVision conversion (mne_bids / pybv 0.7.6, float32 in 0.1 uV) "
            "of Deep Blue v1's FieldTrip S<n>.mat; Deep Blue blocks scripted downloads with a Cloudflare challenge. "
            "brainmagick reads it through patches/brainmagick_02_brennan_nemar.diff, which builds the same Raw as "
            "its .mat reader.",
            f"{len(linked)} of the paper's 33 recordings: NEMAR has no {' or '.join(missing)}"
            + (f"; check_brennan.py excluded {chk['exclude']}" if chk["exclude"] else "") + ".",
            "S05 and S38: NEMAR's .eeg is longer than Deep Blue v2's listed .eeg; check_brennan.py compares them with "
            "the word samples of proc/S<n>.mat (data_check.v2_size_differs): "
            + "; ".join(f"{s} {'kept' if v['matches_proc'] else 'excluded'}" for s, v in differs.items()) + ".",
            "AliceChapterOne-EEG.csv is Deep Blue's own file (SHA1 8b81752f, as Deep Blue v2 lists it), from "
            "SeanNobel/speech-decoding@1a4c61d; NEMAR's copy is the authors' later GitHub version (row 509 \"TRUE\").",
            "proc/S*.mat and the 12 wavs are NEMAR's re-hosted copies of Deep Blue v2's proc.zip and audio.zip; Deep "
            "Blue lists no per-file checksum for them. check_brennan.py compares each proc file with Deep Blue v1's "
            f"proc.zip, which the paper used (the file at SeanNobel/speech-decoding@{V1_PROC_COMMIT[:7]}, git blob "
            f"{pv['git_blob_sha1'][:8]}, sha256 {pv['sha256'][:12]}, data_check.proc_v1): "
            f"{len(pv['bytes_equal'])} of {pv['compared']} byte-identical, "
            f"{len(pv['equal_in_what_brainmagick_reads'])} equal in what brainmagick reads, "
            f"excluded as different {pv['differ']}.",
            "Two GPUs emulated on one (optim.emulate_gpus=2), as in E4.4.",
        ],
    }


def record(run_id: str, raw: Path, seeds: list, per_seed: dict, common: list, smoke: bool, launch: dict,
           study: str = "gwilliams2022", data: dict | None = None, patches: list[str] | None = None,
           wav2vec: str | None = None) -> Path:
    """Write the run's record from the per-seed results; `launch` holds device, gpu, workers, wall_secs and, for an
    aggregate pass, how the seeds were launched; `data` what brennan_data() says (E4.6); `patches` what the seeds'
    train.json say the worktree held when they trained (seed_provenance; None: not checked, and the record lists the
    series); `wav2vec` the wav2vec 2.0 revision they loaded (seeds_wav2vec; None: not recorded)."""
    cfg = STUDIES[study]
    summary, rows = summarise(seeds, per_seed, smoke, study)
    n_part = cfg["n_participants"] if cfg["n_participants"] is not None else (data or {}).get("n_recordings", {}).get("used")
    path = write_record(FAMILY, cfg["method"], run_id, {
        **({"experiment": cfg["experiment"]} if study != "gwilliams2022" else {}),
        "dataset": cfg["dataset"],
        "upstream": UPSTREAM, "patches": PATCHES if patches is None else patches, "patches_checked": patches is not None,
        "wav2vec2": {"model": W2V_MODEL, "revision": wav2vec},
        "config": f"bm/grids/nmi/main_table.py: model=clip_conv, dset.selections=[{study}]; + optim.emulate_gpus=2"
                  + (" SMOKE: 2 recordings, 1 epoch x 5 updates" if smoke else ""),
        "overrides": common,
        "metric": "segment-level top-1 / top-10 among the unique test segments (scripts/run_eval_probs.py acc.csv)",
        "split_units": {"test": cfg["split"]},
        "n_participants": None if smoke else n_part, "seeds": seeds, "n_seeds": len(seeds),
        **(data or {}),
        **launch, "smoke": smoke, "raw_dir": str(raw), "summary": summary, "comparison": rows,
    })
    print(json.dumps(summary["all"], indent=1))
    print(json.dumps(rows, indent=1))
    print(f"record: {path}")
    return path


def seed_provenance(trains: dict, study: str, data: dict | None) -> list[str] | None:
    """What the record takes from the seeds' train.json: the patches the worktree held when they trained (refused for
    E4.6 unless it is the whole series) and, for E4.6, how many recordings brainmagick loaded for each seed (it must be
    the record's count). Returns the patches; adds brainmagick's counts to `data`."""
    patches = seeds_patches(trains)
    if study == "brennan2019":
        if patches != PATCHES:
            raise SystemExit(f"E4.6's seeds trained on {patches}, not the patch series {PATCHES}")
        if data is not None:
            n = data["n_recordings"]
            left_out = sorted(set(n["missing_on_nemar"]) | set(n["excluded_by_check"]))
            counts = {str(s): t.get("bm_recordings") for s, t in trains.items()}
            bad = {s: c for s, c in counts.items() if not c or c["loaded"] != n["used"] or c["left_out"] != left_out}
            if bad:
                raise SystemExit(f"brainmagick's recordings of seeds {bad} are not the record's: {n['used']} loaded, "
                                 f"{left_out} left out")
            want = data["data_check"]["check_json_sha256"]
            other = {str(s): t.get("check_sha256") for s, t in trains.items() if t.get("check_sha256") != want}
            if other:
                raise SystemExit(f"seeds {other} trained with another check.json than the record's (sha256 {want})")
            data["data_check"]["brainmagick_loaded"] = counts
    return patches


def aggregate(run_id: str, raw: Path, seeds: list, study: str = "gwilliams2022", data: dict | None = None) -> Path:
    """--stage aggregate (CPU): read every seed's train.json and result.json, written by the GPU invocations, and
    write the run's one record. Starts no upstream code and recomputes nothing."""
    if not raw.is_dir():
        raise SystemExit(f"no run {run_id}: {raw} does not exist")
    missing = [s for s in seeds if not (seed_dir(raw, s) / "result.json").exists()]
    if missing:
        raise SystemExit(f"run {run_id}: seeds {missing} have no result.json; train and evaluate them on a GPU first "
                         f"(-- --device cuda --resume {run_id} --seeds <s> --no-record)")
    t0 = time.time()
    trains = {s: json.loads((seed_dir(raw, s) / "train.json").read_text()) for s in seeds}
    results = {s: json.loads((seed_dir(raw, s) / "result.json").read_text()) for s in seeds}
    per_seed = {s: results[s]["result"] for s in seeds}
    for s in seeds:
        print(f"seed {s}: top1 {per_seed[s]['top1']:.4f} top10 {per_seed[s]['top10']:.4f} of "
              f"{per_seed[s]['n_candidates']} candidates; null p {per_seed[s]['null']['top1']['p']:.4f}", flush=True)
    patches = seed_provenance(trains, study, data)
    smoke = any(t["smoke"] for t in trains.values())
    devices = sorted({t["device"] for t in trains.values()} | {r["device"] for r in results.values()})
    workers = sorted({t["workers"] for t in trains.values()})
    return record(run_id, raw, seeds, per_seed, trains[seeds[0]]["overrides"], smoke, {
        "device": devices[0] if len(devices) == 1 else devices,
        "gpu": {str(s): {"train": trains[s]["gpu"], "eval": results[s]["gpu"]} for s in seeds},
        "workers": workers[0] if len(workers) == 1 else workers,
        # from the first seed's training start to the last seed's eval end (seeds ran in separate invocations)
        "wall_secs": round(max(r["end"] for r in results.values()) - min(t["start"] for t in trains.values())),
        "seed_invocations": {str(s): {"train_start_utc": trains[s]["start_utc"], "train_end_utc": trains[s]["end_utc"],
                                      "eval_end_utc": results[s]["end_utc"]} for s in seeds},
        "recording_order": recording_orders(trains, results),
        "aggregate": {"device": "cpu", "utc": utc(time.time()), "secs": round(time.time() - t0),
                      "what": "read each seed's result.json (acc.csv metrics, null) and train.json; wrote this record"},
    }, study, data, patches, seeds_wav2vec(trains, study))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=sorted(STUDIES), default="gwilliams2022",
                    help="gwilliams2022 (E4.4, default) or brennan2019 (E4.6)")
    ap.add_argument("--stage", choices=["prepare", "train", "eval", "all", "aggregate"], default="all")
    ap.add_argument("--seeds", default="2036,2037,2038", help="the paper grid's seeds")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    ap.add_argument("--gpu", type=int, default=None, help="card index when launched without bench")
    ap.add_argument("--workers", type=int, default=5, help="DataLoader workers (clip_conv config: 5)")
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--resume", "--run-id", dest="resume", default=None, metavar="RUN_ID",
                    help="continue run RUN_ID's folder: seeds with train.json are not trained again, seeds with "
                         "result.json not evaluated again (eval after train, one invocation per seed, aggregate)")
    ap.add_argument("--no-record", action="store_true",
                    help="with --resume: train and evaluate the listed seeds, write no record (--stage aggregate does)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default=None,
                    help="E4.5: E4.4's run with one control on (VARIANTS), under the E4.5 run id; needs --resume and "
                         "--no-record")
    return ap


def check_variant(args) -> None:
    """An E4.5 variant runs E4.4's study only, inside an E4.5 run (--resume) whose record run_e45_brainmagick.py
    writes (--no-record), and trains or evaluates: prepare and aggregate are E4.4's."""
    if args.variant is None:
        return
    if args.study != "gwilliams2022" or args.smoke:
        raise SystemExit("--variant: E4.5's controls run on gwilliams2022 (E4.4), not as a smoke")
    if not (args.resume and args.no_record) or args.stage not in ("train", "eval", "all"):
        raise SystemExit("--variant needs --resume <E4.5 run id> --no-record and --stage train, eval or all")


def aggregate_command(study: str, run_id: str) -> str:
    """The aggregate pass that writes the record of a --no-record run; E4.4's (the default study) as it always was."""
    opt = "" if study == "gwilliams2022" else f" --study {study}"
    return (f"python -m families.listening_meg.run_brainmagick{opt} --stage aggregate --device cpu "
            f"--resume {run_id}")


def main():
    ap = parser()
    args = ap.parse_args()
    if (args.no_record or args.stage == "aggregate") and not args.resume:
        raise SystemExit("--no-record and --stage aggregate need --resume <run_id>: the seeds of one run share its "
                         "folder and record")
    if args.stage == "aggregate" and args.device != "cpu":
        raise SystemExit("--stage aggregate trains nothing and runs on CPU: pass --device cpu, without bench")
    check_variant(args)
    from synaptext import gpu as guard

    grant = guard.bench_grant()
    gpu = None
    if grant is not None:
        args.device = guard.bench_device(args.device, args.gpu, grant)
        gpu = {"bench_granted": grant, "bench_job": os.environ["SYNAPTEXT_JOB_ID"],
               "mem_cap_mib": os.environ.get("SYNAPTEXT_GPU_MEM_MIB")}
    elif args.device == "cuda":
        if args.gpu is None:
            raise SystemExit("--device cuda needs --gpu <index> (or launch with `synaptext run`)")
        gpu = guard.acquire(args.gpu)
        how = "shared, under the share gate" if gpu.get("shared") else "idle"
        guard.note(f"took GPU {args.gpu} ({how}) for brainmagick {STUDIES[args.study]['experiment']} (listening_meg); expected peak "
                   f"{os.environ.get('SYNAPTEXT_GPU_MEM_MIB') or 'not set'} MiB; one-shot, no restart")
    cpu_env = cpu_stage_env(args.device, args.stage)  # --device cpu: --stage prepare or aggregate only

    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = STUDIES[args.study]
    run_id = args.resume or new_run_id("smoke" if args.smoke else args.stage)
    if args.smoke and not run_id.endswith("-smoke"):
        run_id += "-smoke"
    raw = runs_root() / FAMILY / cfg["method"] / run_id
    if args.variant:   # E4.5: <controls run>/<variant>/seed<s>
        raw = runs_root() / FAMILY / CONTROLS_METHOD / run_id / args.variant
    study = data_root() / args.study
    data = None
    if args.study == "brennan2019" and args.stage != "prepare" and not args.smoke:
        data = brennan_data(study)
    if args.stage == "aggregate":   # the patches come from the seeds' train.json, not from today's worktree
        aggregate(run_id, raw, seeds, args.study, data)
        return
    held = held_patches(bm_dirs()[0]) if os.environ.get("SYNAPTEXT_ROOT") else None
    if args.study == "brennan2019" and held != PATCHES:   # patch 02 reads NEMAR's recordings
        raise SystemExit(f"E4.6 needs brainmagick's worktree to hold the patch series {PATCHES}; it holds {held}: "
                         f"run `families/listening_meg/setup.sh env E4.6`")
    if args.variant and held != PATCHES:   # patch 03 holds the controls
        raise SystemExit(f"E4.5 needs brainmagick's worktree to hold the patch series {PATCHES}; it holds {held}: "
                         f"run `families/listening_meg/setup.sh env E4.4`")

    bm, py = bm_dirs()
    cache = runs_root() / FAMILY / (cfg["cache"] + "_smoke" if args.smoke else cfg["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    # one invocation per seed may share the run folder (--no-record): each writes its pid into its seeds' folders
    for p in ([seed_dir(raw, s) / "pid" for s in seeds] if args.no_record else [raw / "pid"]):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(os.getpid()))
    env = {**os.environ, "PYTHONPATH": str(bm), "PYTHONHASHSEED": "0",
           "HF_HOME": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "hf"), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled", "PYTHONUNBUFFERED": "1",
           "MPLCONFIGDIR": str(Path(os.environ["SYNAPTEXT_ROOT"]) / "cache" / "mpl")}
    if cpu_env:
        env.update(cpu_env)
    elif grant is None:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    common = overrides(study, cache, args.workers, args.device, args.smoke, args.study) + VARIANTS.get(args.variant, [])
    t0 = time.time()

    if args.stage == "prepare":
        w2v = wav2vec_revision(Path(env["HF_HOME"]))   # the features are computed with it; train checks it
        if args.study == "brennan2019" and w2v is None:
            raise SystemExit(f"{env['HF_HOME']} holds no {W2V_MODEL} revision (refs/main): run "
                             f"`families/listening_meg/setup.sh env E4.6`")
        dora = raw / "dora"
        dora.mkdir(parents=True, exist_ok=True)
        run([py, LAUNCH, "train", *common, "download_only=true"], bm, {**env, "_BM_TEST_PATH": str(dora)}, raw / "log")
        (cache / "PREPARED.json").write_text(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                                         "overrides": common, "run_id": run_id,
                                                         "wav2vec_revision": w2v}, indent=1))
        print(f"prepared: {cache} ({time.time() - t0:.0f}s)")
        return

    if args.stage in ("train", "all"):
        if not args.smoke and not (cache / "PREPARED.json").exists():
            raise SystemExit(f"run --stage prepare (CPU) first: {cache}/PREPARED.json is missing")
        w2v = wav2vec_revision(Path(env["HF_HOME"]))   # what from_pretrained resolves offline; the record names it
        if args.study == "brennan2019" and w2v is None:
            raise SystemExit(f"{env['HF_HOME']} holds no {W2V_MODEL} revision (refs/main): run "
                             f"`families/listening_meg/setup.sh env E4.6`")
        if args.study == "brennan2019" and not args.smoke:   # the smoke has no prepare stage: it makes its features
            prepared_wav2vec(cache, w2v)
        for s in seeds:
            d = seed_dir(raw, s)
            dora = d / "dora"
            if (d / "train.json").exists():
                print(f"seed {s}: trained earlier ({d / 'train.json'})", flush=True)
                continue
            dora.mkdir(parents=True, exist_ok=True)
            note_held_patches(d, held, resumed=bool(xps(dora)))   # every start, also one resumed from a checkpoint
            ts = time.time()
            run([py, LAUNCH, "train", *common, f"seed={s}"], bm, {**env, "_BM_TEST_PATH": str(dora)}, d / "log")
            found = sorted(xps(dora))  # the seed's own dora folder: only this seed's XP (also after a restart)
            if len(found) != 1:
                raise SystemExit(f"seed {s}: expected one XP folder in {dora}/xps, found {found}")
            chk = (study / "check.json").read_bytes() if args.study == "brennan2019" else None
            loaded = bm_recordings(d / "log", json.loads(chk)) if chk is not None else None
            seed_held, starts = seed_held_patches(d)
            te = time.time()
            # written last: it marks the seed trained
            (d / "train.json").write_text(json.dumps({
                "seed": s, "sig": found[0], "train_secs": round(te - ts), "start": ts, "end": te,
                "start_utc": utc(ts), "end_utc": utc(te), "device": args.device, "gpu": gpu, "overrides": common,
                "workers": args.workers, "smoke": args.smoke, "held_patches": seed_held, "training_starts": starts,
                "wav2vec_revision": w2v, "recording_order": read_order(dora, "train"),
                **({"variant": args.variant} if args.variant else {}),
                **({"bm_recordings": loaded, "check_sha256": hashlib.sha256(chk).hexdigest()} if chk is not None
                   else {})}, indent=1))
    if args.stage == "train":
        print(json.dumps({s: json.loads((seed_dir(raw, s) / "train.json").read_text())["sig"] for s in seeds}, indent=1))
        return

    per_seed = {}
    for s in seeds:
        d = seed_dir(raw, s)
        dora = d / "dora"
        if (d / "result.json").exists():
            per_seed[s] = json.loads((d / "result.json").read_text())["result"]
            print(f"seed {s}: evaluated earlier ({d / 'result.json'})", flush=True)
            continue
        if not (d / "train.json").exists():
            raise SystemExit(f"seed {s} of run {run_id} is not trained: {d / 'train.json'} is missing")
        tr = json.loads((d / "train.json").read_text())
        sig = tr["sig"]
        senv = {**env, "_BM_TEST_PATH": str(dora)}
        ev = dora / "eval" / "signatures" / sig
        ts = time.time()
        if not (ev / "acc.csv").exists():
            run([py, LAUNCH, "eval", sig], bm, senv, d / "log")
        r = read_acc(ev)
        out = subprocess.run([str(py), str(LAUNCH), "null", str(ev), str(args.perm), str(s)], cwd=bm, env=senv,
                             capture_output=True, text=True, check=True).stdout
        r["null"] = json.loads(out.strip().splitlines()[-1])
        check_recomputed(r, r["null"])
        r["sig"] = sig
        r["train_secs"] = tr["train_secs"]
        r["eval_secs"] = round(time.time() - ts)
        hist = dora / "xps" / sig / "history.json"
        if hist.exists():  # training-time word-level retrieval (bm/wer.py), for reference only
            h = json.loads(hist.read_text())
            r["epochs_run"] = len(h)
            tests = [e["test"] for e in h if "test" in e]
            r["train_time_test_wer"] = tests[-1] if tests else None
        te = time.time()
        (d / "result.json").write_text(json.dumps({"result": r, "end": te, "end_utc": utc(te), "device": args.device,
                                                   "gpu": gpu, "recording_order": read_order(dora, "eval")}, indent=1))
        per_seed[s] = r
        print(f"seed {s}: top1 {r['top1']:.4f} top10 {r['top10']:.4f} of {r['n_candidates']} candidates; "
              f"null p {r['null']['top1']['p']:.4f}", flush=True)

    if args.no_record:
        agg = (f"python -m families.listening_meg.run_e45_brainmagick --stage aggregate --resume {run_id}" if args.variant
               else aggregate_command(args.study, run_id))
        print(f"run {run_id}: seeds {seeds} trained and evaluated ({time.time() - t0:.0f}s); the record comes from "
              f"{agg}", flush=True)
        return
    trains = {s: json.loads((seed_dir(raw, s) / "train.json").read_text()) for s in seeds}
    results = {s: json.loads((seed_dir(raw, s) / "result.json").read_text()) for s in seeds}
    record(run_id, raw, seeds, per_seed, common, args.smoke,
           {"device": args.device, "gpu": gpu, "workers": args.workers, "wall_secs": round(time.time() - t0),
            "recording_order": recording_orders(trains, results)},
           args.study, data, seed_provenance(trains, args.study, data), seeds_wav2vec(trains, args.study))


if __name__ == "__main__":
    sys.exit(main())
