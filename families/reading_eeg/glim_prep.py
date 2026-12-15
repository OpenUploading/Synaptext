"""GLIM preprocessing (E2.1, E2.6): run upstream's STEP3 and STEP4 notebooks headless, unmodified, then check them.

GLIM (justin-xzliu/GLIM@e1f202c) preprocesses ZuCo in four notebooks. STEP1 and STEP2 build the text-variant label
table with an LLM; the repo ships their result (data/tmp/zuco_label_8variants.df), and its README says to start from
STEP3 with that table. So:
  STEP3  __STEP3_eeg_preproc.ipynb: every sentence-level EEG of ZuCo 1.0 SR/NR/TSR (12 subjects) and ZuCo 2.0 NR/TSR
         (18) from the Matlab files: drop non-finite and too short / long records, 104 channels resampled 500 -> 128 Hz,
         padded to 128 x 1280, written to data/tmp/zuco_eeg_128ch_1280len.df;
  STEP4  __STEP4_eeg_text_match_split.ipynb: match each record to the label table (with upstream's typo book), split
         each (dataset, task) group's unique texts 8:1:1 with numpy seed 42 (texts that recur go to train), written to
         data/tmp/zuco_eeg_label_8variants.df, the file test.py and train.py read.
Both run with `jupyter nbconvert --execute` in envs/reading_eeg_glim, from a work directory laid out as upstream
expects (data/raw_data/ZuCo{1,2}/<task>/Matlab files/*.mat as links to the downloaded files; data/tmp/ with the shipped
label table, checked against its sha256 at the pinned commit). The executed notebooks are kept next to the outputs.

Checks against the outputs upstream's own executed notebooks print (the repo ships them with their outputs): STEP3
keeps 11113 of 13284 ZuCo 1.0 and 11222 of 13302 ZuCo 2.0 records (22335 rows); STEP4 matches every record (0
unmatched) and assigns train 17908, val 2200, test 2227. SemKey v3 reports the same 17,908 / 2,200 / 2,227 for its
rerun. Any difference fails the step.

Outputs in --out: zuco_eeg_label_8variants.df (all phases, for E2.6), zuco_eeg_label_8variants.test.df (phase ==
'test' rows only, in order: ZuCoDataset(df, 'test') reads exactly these, so test.py on it is the same test),
split_rows.json (dataset, task, subject, text uid, input text, phase per row, no EEG), counts.json, the executed
notebooks and their logs. Preprocessing is CPU work (docs/protocol.md §2: allowed); STEP3 holds about 15 GB in memory.

Usage (glim env): python families/reading_eeg/glim_prep.py --zuco-root $SYNAPTEXT_DATA/zuco --out <dir> --src $RE_GLIM_SRC
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

LABEL_TABLE_SHA256 = "417a9bc980cfb40b448c09806cf3d38b8aa88e77f6393fa550f5a1ac1544ea41"  # data/tmp/ at e1f202c
# Upstream folder name -> our download layout (families/reading_eeg/download.sh), and the files each must hold.
FOLDERS = {
    ("ZuCo1", "task1- SR"): ("ZuCo1/task1-SR/Matlab_files", 12),
    ("ZuCo1", "task2 - NR"): ("ZuCo1/task2-NR/Matlab_files", 12),
    ("ZuCo1", "task3 - TSR"): ("ZuCo1/task3-TSR/Matlab_files", 12),
    ("ZuCo2", "task1 - NR"): ("ZuCo2/task1-NR/Matlab_files", 18),
    ("ZuCo2", "task2 - TSR"): ("ZuCo2/task2-TSR/Matlab_files", 18),
}
STEP3 = "__STEP3_eeg_preproc.ipynb"
STEP4 = "__STEP4_eeg_text_match_split.ipynb"
STEP3_OUT = "data/tmp/zuco_eeg_128ch_1280len.df"
STEP4_OUT = "data/tmp/zuco_eeg_label_8variants.df"
EXPECTED = {"rows": 22335, "rows_zuco1": 11113, "rows_zuco2": 11222,
            "phase": {"train": 17908, "val": 2200, "test": 2227}}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def layout(work: Path, zuco_root: Path, src: Path) -> dict:
    """data/raw_data and data/tmp as upstream expects; links to the downloaded .mat files only."""
    files = {}
    for (corpus, task), (rel, n) in FOLDERS.items():
        mats = sorted((zuco_root / rel).glob("results*.mat"))
        if len(mats) != n:
            raise SystemExit(f"{zuco_root / rel}: {len(mats)} results*.mat files, upstream STEP3 asserts {n}")
        d = work / "data" / "raw_data" / corpus / task / "Matlab files"
        d.mkdir(parents=True, exist_ok=True)
        for m in mats:
            link = d / m.name
            if not link.is_symlink():
                link.symlink_to(m.resolve())
        files[f"{corpus}/{task}"] = [m.name for m in mats]
    tmp = work / "data" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    label = src / "data" / "tmp" / "zuco_label_8variants.df"
    if sha256(label) != LABEL_TABLE_SHA256:
        raise SystemExit(f"{label}: sha256 differs from the pinned commit's")
    shutil.copy2(label, tmp / label.name)
    for nb in (STEP3, STEP4):
        shutil.copy2(src / "data" / nb, work / nb)
    return files


def execute(work: Path, nb: str, log: Path) -> float:
    """jupyter nbconvert --execute in this interpreter's env; the kernel's working directory is `work`."""
    t0 = time.time()
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
           "--ExecutePreprocessor.timeout=-1", "--ExecutePreprocessor.kernel_name=python3",
           "--output", f"executed{nb}", nb]
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=work, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"{nb} failed ({r.returncode}); see {log}")
    return time.time() - t0


def check(df) -> dict:
    got = {"rows": int(len(df)), "rows_zuco1": int((df["dataset"] == "ZuCo1").sum()),
           "rows_zuco2": int((df["dataset"] == "ZuCo2").sum()),
           "phase": {k: int(v) for k, v in df["phase"].value_counts().items()},
           "participants": int(df["subject"].nunique()),
           "unique_text_uids": {p: int(g["text uid"].nunique()) for p, g in df.groupby("phase")},
           "per_task_test": {f"{d}/{t}": int(len(g)) for (d, t), g in df[df["phase"] == "test"].groupby(["dataset", "task"])}}
    bad = [k for k in EXPECTED if got[k] != EXPECTED[k]]
    got["matches_upstream_outputs"] = not bad
    if bad:
        raise SystemExit(f"preprocessing differs from upstream's printed outputs in {bad}: {got}")
    return got


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--zuco-root", required=True, help="$SYNAPTEXT_DATA/zuco (ZuCo1/ and ZuCo2/ from download.sh)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", required=True, help="the pinned GLIM clone ($RE_GLIM_SRC)")
    a = ap.parse_args(argv)
    import pandas as pd
    out, src = Path(a.out), Path(a.src)
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    files = layout(work, Path(a.zuco_root), src)
    secs = {}
    for nb, product in ((STEP3, STEP3_OUT), (STEP4, STEP4_OUT)):
        done = work / f"{nb}.done"
        if done.exists() and (work / product).exists():
            print(f"[glim_prep] {nb}: done earlier", flush=True)
            secs[nb] = float(done.read_text())
            continue
        print(f"[glim_prep] executing {nb} ...", flush=True)
        secs[nb] = execute(work, nb, out / f"{nb}.log")
        done.write_text(f"{secs[nb]:.0f}\n")
        print(f"[glim_prep] {nb}: {secs[nb]:.0f} s", flush=True)
    full = work / STEP4_OUT
    df = pd.read_pickle(full)
    counts = check(df)
    print(f"[glim_prep] counts match upstream: {counts}", flush=True)
    final = out / "zuco_eeg_label_8variants.df"
    if final.exists() or final.is_symlink():
        final.unlink()
    shutil.move(str(full), final)
    (work / STEP3_OUT).unlink(missing_ok=True)                 # the 15 GB intermediate is not needed again
    df[df["phase"] == "test"].to_pickle(out / "zuco_eeg_label_8variants.test.df")
    cols = ["dataset", "task", "subject", "text uid", "input text", "phase"]
    rows = [dict(zip(["dataset", "task", "subject", "text_uid", "input_text", "phase"], r))
            for r in df[cols].itertuples(index=False, name=None)]
    (out / "split_rows.json").write_text(json.dumps([{**r, "text_uid": int(r["text_uid"])} for r in rows],
                                                    ensure_ascii=False))
    for nb in (STEP3, STEP4):
        shutil.copy2(work / f"executed{nb}", out / f"executed{nb}")
    meta = {"counts": counts, "expected": EXPECTED, "secs": secs, "matlab_files": files,
            "label_table_sha256": LABEL_TABLE_SHA256,
            "test_df_sha256": sha256(out / "zuco_eeg_label_8variants.test.df")}
    (out / "counts.json").write_text(json.dumps(meta, indent=1))
    print(f"[glim_prep] done -> {out}", flush=True)


if __name__ == "__main__":
    main()
