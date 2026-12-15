"""Check the Tang et al. 2023 data as the working copy sees it, before any model is fit.

For one subject (repo ID, e.g. S1) it checks, through the working copy's data_train/ and data_test/
symlinks (so it also tests the wiring):
  - every training story of the given sessions has a response .hf5 and a TextGrid;
  - every response (train and test) has the expected voxel count (S1 = UTS01 = 81,126, spec 1a);
  - respdict.json TR counts agree with the .hf5 first dimension. The code needs
        n_TR(hf5) == respdict[story] - pad - (5 + TRIM) - TRIM  (= respdict - 20)
    because get_stim() simulates respdict - pad TRs (load_simulated_trfiles, pad = 5) and then keeps
    [5 + TRIM : -TRIM]; train_EM.py stacks stimulus and response row by row, so they must match;
  - ROI voxel indices (ROIs/<subject>.json) lie inside the voxel range;
  - the test stories are not among the training stories;
  - every task in eval_segments.json that has a response for this subject has a TextGrid.
Only metadata and shapes are read (h5py), not the data. Writes a JSON report and exits 1 on any failure.

Usage: python check_data.py --work $SYNAPTEXT_ROOT/work/semantic-decoding --subject S1 --expect-voxels 81126 \
           --out $SYNAPTEXT_RUNS/semantic_fmri/data_check_S1.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import h5py

DEFAULT_SESSIONS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 18, 20]  # train_EM.py default
PAD = 5  # load_simulated_trfiles(pad=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--expect-voxels", type=int, required=True)
    ap.add_argument("--sessions", nargs="+", type=int, default=DEFAULT_SESSIONS)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    sys.path.insert(0, str(args.work / "decoding"))
    import config  # the working copy's config: TRIM and data dirs

    train_dir, test_dir = Path(config.DATA_TRAIN_DIR), Path(config.DATA_TEST_DIR)
    s2s = json.loads((train_dir / "sess_to_story.json").read_text())
    respdict = json.loads((train_dir / "respdict.json").read_text())
    rois = json.loads((train_dir / "ROIs" / f"{args.subject}.json").read_text())
    eval_segments = json.loads((test_dir / "eval_segments.json").read_text())
    stories = [st for s in args.sessions for st in s2s[str(s)]]
    offset = PAD + 5 + config.TRIM + config.TRIM

    failures, train_rows, nvox_seen = [], [], set()
    for st in stories:
        row = {"story": st, "respdict": respdict.get(st)}
        h5 = train_dir / "train_response" / args.subject / f"{st}.hf5"
        tg = train_dir / "train_stimulus" / f"{st}.TextGrid"
        row["textgrid"] = tg.is_file()
        if not row["textgrid"]:
            failures.append(f"missing TextGrid {tg}")
        if not h5.is_file():
            failures.append(f"missing response {h5}")
            train_rows.append(row)
            continue
        try:
            with h5py.File(h5, "r") as f:
                ntr, nvox = f["data"].shape
                row.update(ntr=ntr, nvox=nvox, dtype=str(f["data"].dtype))
        except OSError as e:  # truncated / still downloading
            failures.append(f"unreadable response {h5}: {e}")
            train_rows.append(row)
            continue
        nvox_seen.add(nvox)
        if nvox != args.expect_voxels:
            failures.append(f"{st}: {nvox} voxels, expected {args.expect_voxels}")
        if row["respdict"] is None:
            failures.append(f"{st}: not in respdict.json")
        elif ntr != row["respdict"] - offset:
            failures.append(f"{st}: {ntr} TRs in .hf5, respdict {row['respdict']} - {offset} = {row['respdict'] - offset}")
        train_rows.append(row)

    test_rows = []
    for h5 in sorted((test_dir / "test_response" / args.subject).glob("*/*.hf5")):
        experiment, task = h5.parent.name, h5.stem
        try:
            with h5py.File(h5, "r") as f:
                ntr, nvox = f["data"].shape
        except OSError as e:
            failures.append(f"unreadable test response {h5}: {e}")
            continue
        tg = test_dir / "test_stimulus" / experiment / (task.split("_")[0] + ".TextGrid")
        row = {"experiment": experiment, "task": task, "ntr": ntr, "nvox": nvox,
               "textgrid": tg.is_file(), "in_eval_segments": task in eval_segments,
               "in_training": task in stories}
        if nvox != args.expect_voxels:
            failures.append(f"test {experiment}/{task}: {nvox} voxels, expected {args.expect_voxels}")
        if row["in_eval_segments"] and not row["textgrid"]:
            failures.append(f"test {experiment}/{task}: missing TextGrid {tg}")
        if row["in_training"]:
            failures.append(f"test {experiment}/{task} is also a training story")
        test_rows.append(row)
    if not any(r["task"] == "wheretheressmoke" for r in test_rows):
        failures.append("test response perceived_speech/wheretheressmoke.hf5 missing")

    roi_rows = {k: {"n": len(v), "min": min(v), "max": max(v)} for k, v in rois.items()}
    for k, r in roi_rows.items():
        if r["min"] < 0 or r["max"] >= args.expect_voxels:
            failures.append(f"ROI {k}: indices {r['min']}..{r['max']} outside 0..{args.expect_voxels - 1}")

    lm_dir = Path(config.DATA_LM_DIR)
    lm_files = ["decoder_vocab.json"] + [f"{c}/{f}" for c in ("perceived", "imagined")
                                         for f in ("vocab.json", "model/config.json", "model/pytorch_model.bin")]
    lm = {f: (lm_dir / f).is_file() for f in lm_files} if lm_dir.exists() else "data_lm not linked yet"

    have = [r for r in train_rows if "ntr" in r]
    report = {
        "subject": args.subject, "work": str(args.work),
        "train_dir": os.path.realpath(train_dir), "test_dir": os.path.realpath(test_dir),
        "sessions": args.sessions, "n_train_stories": len(stories), "n_train_responses": len(have),
        "expect_voxels": args.expect_voxels, "voxel_counts_seen": sorted(nvox_seen),
        "tr_offset_respdict_minus_hf5": offset,
        "train_trs_total": sum(r["ntr"] for r in have),
        "train_trs_respdict_minus_offset": sum(respdict[st] - offset for st in stories if st in respdict),
        "train": train_rows, "test": test_rows, "rois": roi_rows, "data_lm": lm,
        "failures": failures, "ok": not failures,
    }
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(json.dumps({k: report[k] for k in ("subject", "n_train_stories", "n_train_responses", "voxel_counts_seen",
                                             "train_trs_total", "train_trs_respdict_minus_offset", "rois",
                                             "data_lm", "ok")}))
    print(f"{len(test_rows)} test responses; " + ", ".join(f"{r['experiment']}/{r['task']}:{r['ntr']}x{r['nvox']}"
                                                         for r in test_rows))
    for msg in failures:
        print("FAIL", msg)
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
