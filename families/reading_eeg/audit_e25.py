#!/usr/bin/env python
"""The generation audit of E2.5's Wang BART test outputs (docs/audit.md, "Audit of a released method").

E2.5 (run 20261208T224706Z-e25) retrained Wang's BrainTranslator on its sentence-disjoint split of ZuCo 1.0, three
seeds, and decoded the test set with EEG, noise, zero and shuffled input, autoregressively and with teacher forcing.
Its decoded files are on the Azure ML state of the zuco job. This script turns them into `synaptext audit` inputs and runs
the audit on them, one spec per decoding mode:

  build  (reading_eeg_wang env)  the test units in the upstream loader's order (dev/units.py tagged_build), each with
         its id zuco1/<task>/<slot>/<subject>, participant and sentence key (sha256 of split_audit.loose of the label,
         16 hex digits); the train units the same way, as the split's train rows. Each decoded file is matched to the
         units: as many lines as units, every reference line a prefix of its unit's label (loose forms; Wang's targets
         are cut at 56 tokens), and the shuffled pass's pairs.json naming the same (task, subject, slot) in the same
         order. Then predictions.csv (EEG input), noise.csv, zero.csv, shuffled_input.csv and spec.toml per mode, and
         split.csv, all under --work.
  audit  (core env)  `synaptext audit <spec> --no-text` for each mode; exit 5 (flagged) and 6 (incomplete) are outcomes.
  rescore  (core env)  every cell scored on the full test set and without the test rows whose sentence key is
         the label of a unit protocol zuco1-srnrtsr-disjoint@1 leaves out (its 11 train units, its 21 val units, both),
         per seed; writes <work>/rescore/e25-rescore.json (values and counts, no text). The full set must give E2.5's
         BLEU-1 per seed. Pipeline pipeline/pipelines/e25_rescore.toml, step azure_e25_rescore.sh.
  emit   (core env)  checks every record with synaptext.text_free, then prints each into the job log as
         "RECORD <label>/<run_id>.json <sha256> <base64 of its gzip>"; prints nothing when any check fails.

The files under --work hold sentence text and never leave the node: the Azure step syncs nothing back, and what this
script prints is counts, ids and the metrics-only records.

  python families/reading_eeg/audit_e25.py build --view V --runs R --upstream U --e25-record REC --work W
  python families/reading_eeg/audit_e25.py audit --work W --cli SYNAPTEXT
  python families/reading_eeg/audit_e25.py emit --work W
  python families/reading_eeg/audit_e25.py rescore --work W --e25-record REC
  python families/reading_eeg/audit_e25.py emit --rescore --work W
"""
import argparse
import base64
import csv
import glob
import gzip
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RUN_ID = "20261208T224706Z-e25"
MODEL = "BrainTranslator"
# (the E2.5 eval variant, its control name in the audit)
VARIANTS = (("eeg", None), ("noise", "noise"), ("zero", "zero"), ("shuffled", "shuffled_input"))
# (mode, teacher forcing, the spec's decoding)
MODES = (("ar", False, "autoregressive"), ("tf", True, "teacher_forcing"))
LABEL = "e25-wang-bart-{}"
PROTOCOL = "zuco1-srnrtsr-disjoint@1"
# The re-score: each cell on the full test set and without the test rows whose sentence key is the label of a
# unit the protocol leaves out (train: the 11 ZKB train units; val: the 21 ZKB val units; both).
SUBSETS = (("full", ()), ("without_train_shared", ("train",)), ("without_val_shared", ("val",)),
           ("without_both", ("train", "val")))
RESCORE_METRICS = ("bleu1", "bleu2", "bleu3", "bleu4", "rouge1_f", "wer")
RESCORE_SCHEMA = "synaptext.e25_rescore/1"
DATASET = ("ZuCo 1.0 SR, NR and TSR (Wang's pickles), E2.5's sentence-disjoint split: {n} test items, {p} "
           "participants; Wang BART retrained by E2.5 (run {run}), seeds {seeds}")


SPECIAL = ("<s>", "</s>", "<pad>", "<unk>")


def bare(text):
    """A decoded line without BART's special tokens, for matching only (the audit scores the line as written)."""
    for t in SPECIAL:
        text = text.replace(t, " ")
    return text


def key(text, loose):
    return hashlib.sha256(loose(text).encode("utf-8")).hexdigest()[:16]


def result_txt(runs, seed, variant, tf):
    """The one decoded file of a seed, variant and mode (eeg2text.wang_result_path's name, .txt)."""
    d = os.path.join(runs, "wang_{}_s{}".format(MODEL, seed), "eval_" + variant, "results")
    suffix = "-{}{}{}-all_decoding_results.txt".format(MODEL, "-teacher_forcing" if tf else "",
                                                     "-intput_noise" if variant == "noise" else "")
    hits = sorted(glob.glob(os.path.join(d, "*" + suffix)))
    if len(hits) != 1:
        raise SystemExit("seed {} {} {}: {} files end with {} in {}".format(seed, variant, "tf" if tf else "ar",
                                                                          len(hits), suffix, d))
    return hits[0]


def parse(path):
    """(references, predictions) of a Wang decoded file, in its order."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    true = [l[len("True: "):] for l in lines if l.startswith("True: ")]
    pred = [l[len("Predicted: "):] for l in lines if l.startswith("Predicted: ")]
    if len(true) != len(pred):
        raise SystemExit("{}: {} reference lines and {} prediction lines".format(os.path.basename(path), len(true),
                                                                                 len(pred)))
    return true, pred


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def spec_text(label, decoding, dataset):
    q = json.dumps
    return "\n".join([
        "# written by families/reading_eeg/audit_e25.py",
        "label = {}".format(q(label)),
        'task = "generation"',
        'metric = "bleu1"',
        'held_out_unit = "sentence"',
        "dataset = {}".format(q(dataset)),
        "decoding = {}".format(q(decoding)),
        "no_text = true",
        'perm_within = "participant"',
        'per_group = "participant"',
        "",
        "[groups]",
        'participant = "participant"',
        'sentence = "sentence"',
        "",
        "[files]",
        'predictions = "predictions.csv"',
        'split = "../split.csv"',
        "",
        "[controls]",
        'noise = "noise.csv"',
        'zero = "zero.csv"',
        'shuffled_input = "shuffled_input.csv"',
        "",
    ])


def build(a):
    sys.path.insert(0, os.path.join(HERE, "dev"))
    sys.path.insert(0, HERE)
    import pickle
    import units as U  # families/reading_eeg/dev/units.py
    from split_audit import loose

    with open(a.e25_record) as f:
        record = json.load(f)
    if record.get("run_id") != RUN_ID:
        raise SystemExit("--e25-record is run {}, not {}".format(record.get("run_id"), RUN_ID))
    seeds = record["seeds"]
    pickles = U.check_view(a.view, U.TASKS, record)  # the view's sha256 against the E2.5 record
    dicts = []
    for task in U.TASKS:
        with open(pickles[task]["path"], "rb") as f:
            dicts.append(pickle.load(f))
    sys.path.insert(0, a.upstream)
    import data as data_mod  # upstream data.py, unmodified
    from transformers import BartTokenizer
    tok = BartTokenizer.from_pretrained("facebook/bart-large")

    train = U.tagged_build(data_mod, dicts, "train", tok)
    dev = U.tagged_build(data_mod, dicts, "dev", tok)
    test = U.tagged_build(data_mod, dicts, "test", tok)
    units = [{"id": U.unit_id(U.TASKS[t], i, s), "participant": s, "sentence": key(c, loose), "where": [t, s, i],
              "label": loose(c)} for t, s, i, c in test]
    train_keys = {key(c, loose) for _, _, _, c in train}
    os.makedirs(a.work, exist_ok=True)
    write_csv(os.path.join(a.work, "split.csv"), ["id", "fold", "role", "participant", "sentence"],
              [[U.unit_id(U.TASKS[t], i, s), 0, "train", s, key(c, loose)] for t, s, i, c in train]
              + [[u["id"], 0, "test", u["participant"], u["sentence"]] for u in units])

    # The sentence keys of the units protocol zuco1-srnrtsr-disjoint@1 leaves out (rescore): hashes only.
    excluded = set(U.exclusions(os.path.join(REPO, "pipeline", "protocols", PROTOCOL + ".toml")))
    excluded_keys = {}
    for role, built in (("train", train), ("val", dev)):
        hit = [(U.unit_id(U.TASKS[t], i, s), key(c, loose)) for t, s, i, c in built
               if U.unit_id(U.TASKS[t], i, s) in excluded]
        excluded_keys[role] = {"units": len(hit), "keys": sorted({k for _, k in hit})}
    with open(os.path.join(a.work, "excluded_keys.json"), "w") as f:
        json.dump(excluded_keys, f, sort_keys=True)

    report = {"test_units": len(units), "train_units": len(train), "val_units": len(dev),
              "excluded_units": {r: v["units"] for r, v in excluded_keys.items()}, "participants": len({u["participant"] for u in units}),
              "test_rows_whose_sentence_key_is_in_train": sum(u["sentence"] in train_keys for u in units),
              "seeds": seeds, "files": 0, "aligned": {}}
    for seed in seeds:
        pairs_path = os.path.join(a.runs, "wang_{}_s{}".format(MODEL, seed), "eval_shuffled", "pairs.json")
        with open(pairs_path) as f:
            pairs = json.load(f)["pairs"]
        order_ok = len(pairs) == len(units) and all(p[0] == u["where"] for p, u in zip(pairs, units))
        if not order_ok:
            raise SystemExit("seed {}: pairs.json does not list the loader's test units in order".format(seed))
    for mode, tf, decoding in MODES:
        out = os.path.join(a.work, mode)
        os.makedirs(out, exist_ok=True)
        rows = {v: [] for v, _ in VARIANTS}
        for seed in seeds:
            for variant, _ in VARIANTS:
                true, pred = parse(result_txt(a.runs, seed, variant, tf))
                report["files"] += 1
                if len(true) != len(units):
                    raise SystemExit("seed {} {} {}: {} decoded items, {} test units".format(
                        seed, variant, mode, len(true), len(units)))
                ok = sum(bool(loose(bare(t))) and u["label"].startswith(loose(bare(t))) for t, u in zip(true, units))
                report["aligned"]["{}_{}_s{}".format(mode, variant, seed)] = ok
                if ok != len(units):
                    raise SystemExit("seed {} {} {}: {} of {} reference lines are a prefix of their unit's label".format(
                        seed, variant, mode, ok, len(units)))
                for t, p, u in zip(true, pred, units):
                    rows[variant].append((u, seed, t, p))
        write_csv(os.path.join(out, "predictions.csv"), ["id", "seed", "y_true", "y_pred", "participant", "sentence"],
                  [[u["id"], seed, t, p, u["participant"], u["sentence"]] for u, seed, t, p in rows["eeg"]])
        for variant, control in VARIANTS[1:]:
            write_csv(os.path.join(out, control + ".csv"), ["id", "seed", "y_pred"],
                      [[u["id"], seed, p] for u, seed, _, p in rows[variant]])
        dataset = DATASET.format(n=len(units), p=report["participants"], run=RUN_ID,
                                 seeds=", ".join(str(s) for s in seeds))
        with open(os.path.join(out, "spec.toml"), "w", encoding="utf-8") as f:
            f.write(spec_text(LABEL.format(mode), decoding, dataset))
    print("[audit-e25] inputs " + json.dumps(report, sort_keys=True), flush=True)


def audit(a):
    os.makedirs(os.path.join(a.work, "records"), exist_ok=True)
    for mode, _, _ in MODES:
        spec = os.path.join(a.work, mode, "spec.toml")
        r = subprocess.run([a.cli, "audit", spec, "--no-text", "--out", os.path.join(a.work, "records"), "--json"],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        try:
            doc = json.loads(r.stdout)
        except ValueError:
            print("\n".join(r.stderr.splitlines()[-3:]), file=sys.stderr)
            raise SystemExit("synaptext audit {}: exit {} without a JSON document".format(mode, r.returncode))
        if r.returncode not in (0, 5, 6):
            raise SystemExit("synaptext audit {}: exit {}: {}".format(mode, r.returncode, doc.get("error")))
        print("[audit-e25] {} exit {}: {} {}".format(mode, r.returncode, doc.get("verdict"), json.dumps(
            [[c.get("id"), c.get("status")] for c in doc.get("checks", [])])), flush=True)


def _mean_sd(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else None
    return m, sd


def rescore(a):
    """Every cell (mode x input) scored on the full test set and on the subsets of SUBSETS, per seed, with the
    audit's text metrics (synaptext.audit.Metric, which give E2.5's values on the full set). Core env. Writes
    <work>/rescore/e25-rescore.json: counts, values and differences, no text."""
    sys.path.insert(0, REPO)
    import numpy as np
    from synaptext import audit as A

    with open(a.e25_record) as f:
        e25 = json.load(f)
    with open(os.path.join(a.work, "excluded_keys.json")) as f:
        excluded_keys = {r: set(v["keys"]) for r, v in json.load(f).items()}
    out = {"schema": RESCORE_SCHEMA, "text_free": True, "e25_run_id": RUN_ID, "protocol": PROTOCOL,
           "bench_commit": _commit(), "issue": 346,
           "description": "E2.5's decoded test outputs scored on the full test set and without the test rows whose "
                          "sentence key is the label of a unit the protocol leaves out; no retraining",
           "metrics": list(RESCORE_METRICS), "subsets": {}, "cells": {}}
    for mode, _, _ in MODES:
        real = A.read_table(os.path.join(a.work, mode, "predictions.csv"))
        ctrl = {c: A.read_table(os.path.join(a.work, mode, c + ".csv")) for _, c in VARIANTS[1:]}
        sid = np.array([r["seed"] for r in real], dtype=object)
        ids = [r["id"] for r in real]
        key_of = np.array([r["sentence"] for r in real], dtype=object)
        t = np.array([r["y_true"] for r in real], dtype=object)
        preds = {"eeg": np.array([r["y_pred"] for r in real], dtype=object)}
        for variant, c in VARIANTS[1:]:
            by = {(r["id"], r["seed"]): r["y_pred"] for r in ctrl[c]}
            preds[variant] = np.array([by[(i, s)] for i, s in zip(ids, sid)], dtype=object)
        seeds = sorted(set(sid), key=int)
        for name, roles in SUBSETS:
            drop = np.zeros(len(real), dtype=bool)
            for r in roles:
                drop |= np.isin(key_of, sorted(excluded_keys[r]))
            keep = ~drop
            n = {s: int((keep & (sid == s)).sum()) for s in seeds}
            if len(set(n.values())) != 1:
                raise SystemExit("subset {}: rows per seed differ {}".format(name, n))
            out["subsets"].setdefault(name, {"drop_rows_like": list(roles), "test_rows": next(iter(n.values())),
                                             "rows_dropped": 0 if not roles else int(drop[sid == seeds[0]].sum()),
                                             "sentence_keys_dropped": len(set(key_of[drop]))})
            for variant, _ in VARIANTS:
                cell = out["cells"].setdefault("{}_{}".format(mode, variant), {})
                d = cell[name] = {}
                for m in RESCORE_METRICS:
                    metric = A.Metric(m)
                    per = [metric(t[keep & (sid == s)], preds[variant][keep & (sid == s)]) for s in seeds]
                    mu, sd = _mean_sd(per)
                    d[m] = {"mean": mu, "seed_sd": sd, "seeds": dict(zip(seeds, per))}
        for variant, _ in VARIANTS:
            cell = out["cells"]["{}_{}".format(mode, variant)]
            for name, roles in SUBSETS[1:]:
                for m in RESCORE_METRICS:
                    diff = [cell[name][m]["seeds"][s] - cell["full"][m]["seeds"][s] for s in seeds]
                    mu, sd = _mean_sd(diff)
                    cell[name][m]["minus_full"] = {"mean": mu, "seed_sd": sd}
            # the full set against E2.5's own record (wang_<variant>_<mode>), per seed
            e = e25["summary"]["wang_{}_{}".format(variant, mode)]
            gap = {m: max(abs(cell["full"][m]["seeds"][s] - v) for s, v in zip(seeds, e[m + "_seeds"]))
                   for m in RESCORE_METRICS}
            cell["full_vs_e25_record_max_abs_diff"] = gap
            if gap["bleu1"] > 1e-5:  # E2.5's values are float32 (torchmetrics)
                raise SystemExit("{}_{}: BLEU-1 on the full set differs from E2.5's record by {}".format(
                    mode, variant, gap["bleu1"]))
    os.makedirs(os.path.join(a.work, "rescore"), exist_ok=True)
    path = os.path.join(a.work, "rescore", "e25-rescore.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("[audit-e25] rescore " + json.dumps(out["subsets"], sort_keys=True), flush=True)
    for c, cell in sorted(out["cells"].items()):
        print("[audit-e25] rescore {} bleu1 {}".format(c, " ".join(
            "{}={:.4f}".format(n, cell[n]["bleu1"]["mean"]) for n, _ in SUBSETS)), flush=True)


def _commit():
    path = os.path.join(REPO, "COMMIT")
    if os.path.isfile(path):
        with open(path) as f:
            return f.read().strip()
    r = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                       universal_newlines=True)
    return r.stdout.strip() or "unknown"


def records(work):
    return sorted(glob.glob(os.path.join(work, "records", "audit", "*", "*.json")))


def emit(a):
    sys.path.insert(0, REPO)
    from synaptext import text_free
    paths = records(a.work)
    if a.rescore:
        paths = [os.path.join(a.work, "rescore", "e25-rescore.json")]
    elif len(paths) != len(MODES):
        raise SystemExit("{} records under {}, expected {}".format(len(paths), a.work, len(MODES)))
    vocab = text_free.vocabulary([os.path.abspath(__file__)])
    found = {p: text_free.file_problems(p, vocab) for p in paths}
    for p, f in found.items():
        print("[text-free] {}: {}".format(os.path.basename(p), "ok" if not f else "{} problems".format(len(f))))
        for x in f[:20]:
            print("[text-free]   " + x)
    if any(found.values()):
        raise SystemExit("a record is not text-free: nothing printed")
    for p in paths:
        raw = open(p, "rb").read()
        name = "/".join(p.split(os.sep)[-2:])
        print("RECORD {} {} {}".format(name, hashlib.sha256(raw).hexdigest(),
                                       base64.b64encode(gzip.compress(raw)).decode("ascii")), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    for k in ("--view", "--runs", "--upstream", "--e25-record", "--work"):
        b.add_argument(k, required=True)
    au = sub.add_parser("audit")
    au.add_argument("--work", required=True)
    au.add_argument("--cli", required=True)
    r = sub.add_parser("rescore")
    r.add_argument("--work", required=True)
    r.add_argument("--e25-record", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--work", required=True)
    e.add_argument("--rescore", action="store_true", help="print the re-score file, not the audit records")
    a = ap.parse_args()
    {"build": build, "audit": audit, "rescore": rescore, "emit": emit}[a.cmd](a)


if __name__ == "__main__":
    main()
