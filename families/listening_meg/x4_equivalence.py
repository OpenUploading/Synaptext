"""X4's equivalence check (docs/views.md): three LibriBrain runs re-added through `synaptext data add` and
built into a view by `synaptext dev setup` give the same val and test blocks as E4.1's view of the same runs, the
manifest of `libribrain-speech-ses12@1` (sha256 291863fd...). Run on a node by
families/listening_meg/azure_x4_equivalence.sh; CPU only, no model is fitted.

    python families/listening_meg/x4_equivalence.py stage   --tree $SYNAPTEXT_DATA/libribrain --out DIR
        DIR in the minimal layout: recordings.tsv, the runs' serialised H5 (linked, not copied) and one events TSV
        per run (onset, duration, label). An events row of kind `silence` becomes an item labelled silence, every
        other row an item labelled speech; onsets and durations keep the source's text. Rows without a numeric
        onset or duration are skipped and counted.
    python families/listening_meg/x4_equivalence.py compare --setup SETUP_JSON --reference MANIFEST
        The view's manifest against the reference, run by run through view.json's run map: every val and test block
        must match on its windows and label_sha256, in order. Prints one line `X4-EQUIVALENCE {json}`; exit 1 when
        any block differs or a count differs. Nothing is adjusted to make the two agree.

Standard library only (the core env).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

TASK = "Sherlock1"
SUBJECT = "0"
PROC = "bads+headpos+sss+notch+bp+ds"
# (session, run, role in libribrain-speech-ses12@1): one training run, and E4.1's val and test runs
RUNS = (("1", "1", "train"), ("11", "2", "val"), ("12", "2", "test"))
EXPECT = {"val": 134, "test": 142}
EXAMPLES = 10


def number(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def stage(tree, out):
    tree, out = Path(tree), Path(out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "events").mkdir(exist_ok=True)
    rows, summary = [], {}
    for ses, run, role in RUNS:
        stem = f"sub-{SUBJECT}_ses-{ses}_task-{TASK}_run-{run}"
        h5 = tree / TASK / "derivatives" / "serialised" / f"{stem}_proc-{PROC}_meg.h5"
        ev = tree / TASK / "derivatives" / "events" / f"{stem}_events.tsv"
        for p in (h5, ev):
            if not p.is_file():
                raise SystemExit(f"{p} is missing (synaptext fetch libribrain)")
        link = out / "raw" / h5.name
        if not link.is_symlink():
            os.symlink(h5, link)
        kept, skipped, silence = [], 0, 0
        with open(ev, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if not (number(r.get("timemeg")) and number(r.get("duration"))):
                    skipped += 1
                    continue
                label = "silence" if r.get("kind") == "silence" else "speech"
                silence += label == "silence"
                kept.append((r["timemeg"].strip(), r["duration"].strip(), label))
        with open(out / "events" / f"{SUBJECT}_{ses}_{run}.tsv", "w", encoding="utf-8") as f:
            f.write("onset\tduration\tlabel\n" + "".join("\t".join(k) + "\n" for k in kept))
        rows.append([SUBJECT, ses, run, f"raw/{h5.name}", "h5", "sss"])
        summary[f"{ses}/{run}"] = {"role": role, "items": len(kept), "silence": silence, "skipped": skipped}
    with open(out / "recordings.tsv", "w", encoding="utf-8") as f:
        f.write("participant\tsession\trun\tpath\tformat\tpreprocessing\n" + "".join("\t".join(r) + "\n" for r in rows))
    print(json.dumps({"staged": str(out), "runs": summary}))


def blocks(manifest, role):
    """(original run key) -> [(windows, label_sha256)] of one role, in slot order."""
    out = {}
    for u in manifest["units"]:
        if u["role"] == role:
            out.setdefault(tuple(u["run"]), []).append((list(u["windows"]), u["label_sha256"]))
    return out


def compare(setup_path, reference_path):
    setup = json.loads(Path(setup_path).read_text())
    view = json.loads(Path(setup["view_map"]).read_text())
    ours_m = json.loads(Path(setup["manifest"]).read_text())
    ref = json.loads(Path(reference_path).read_text())
    back = {tuple(r["key"]): (SUBJECT, r["session"], TASK, r["run"]) for r in view["runs"]}
    result = {"pass": True, "attest": setup.get("attest"), "roles": {}, "mismatches": 0, "examples": []}

    def differ(example):
        result["mismatches"] += 1
        if len(result["examples"]) < EXAMPLES:
            result["examples"].append(example)

    for role in ("train", "val", "test"):
        ours = {back[k]: v for k, v in blocks(ours_m, role).items()}
        theirs = blocks(ref, role)
        row = {"runs": sorted("/".join(k) for k in ours), "ours": 0, "reference": 0, "match": 0}
        for key, mine in sorted(ours.items()):
            other = theirs.get(key, [])
            row["ours"] += len(mine)
            row["reference"] += len(other)
            row["match"] += sum(a == b for a, b in zip(mine, other))
            for i, (a, b) in enumerate(zip(mine, other)):
                if a != b and role in EXPECT:   # the training run is shown, not judged
                    differ({"role": role, "run": "/".join(key), "block": i, "ours": a[0], "reference": b[0],
                            "label_sha256_equal": a[1] == b[1]})
            if len(mine) != len(other) and role in EXPECT:
                differ({"role": role, "run": "/".join(key), "ours_blocks": len(mine), "reference_blocks": len(other)})
        result["roles"][role] = row
        if role in EXPECT:
            ok = row["ours"] == row["reference"] == row["match"] == EXPECT[role]
            result["pass"] = result["pass"] and ok
    result["pass"] = result["pass"] and result["mismatches"] == 0
    print("X4-EQUIVALENCE " + json.dumps(result, sort_keys=True))
    return 0 if result["pass"] else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--tree", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--setup", required=True)
    c.add_argument("--reference", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "stage":
        stage(a.tree, a.out)
        return 0
    return compare(a.setup, a.reference)


if __name__ == "__main__":
    sys.exit(main())
