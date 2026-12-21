"""The dev driver of `libribrain_speech` (pipeline/zoo/libribrain_speech/method.toml): LibriBrain speech detection, upstream's
libribrain-experiments on frozen-pnpl, trained and evaluated by the dev layer under a protocol (M4a;
docs/design/dev-layer.md 3.12 for the stage contract, section 6 for M4a).

`synaptext train` / `synaptext test` start one stage per process from the core env:

  python -m families.listening_meg.dev.libribrain prepare --resolved R --raw RAW
      E4.1's config and each seed's training config (dev/prep.py config), and the protocol's label store (dev/prep.py
      labels); CPU, in the LibriBrain env
  python -m families.listening_meg.dev.libribrain train   --resolved R --raw RAW --seed S      (one card)
      upstream's hpo.py under hpo_launch's guards with --dev-spec, on the training config (no test partition), then
      the val cells (dev/evaluate.py) and their scoring
  python -m families.listening_meg.dev.libribrain test    --resolved R --raw RAW --seed S      (one card)
      the test cells from the checkpoint the train stage kept; refuses without a finished training
  python -m families.listening_meg.dev.libribrain record  --resolved R --raw RAW --records DIR --run-id ID --split S
      DIR/<split>/{record.json, units.jsonl.gz} over all seeds (synaptext.records.write_dev_record), with the guards
  python -m families.listening_meg.dev.libribrain setup   --resolved R --raw DIR --spec SPEC
      a local protocol's view (`synaptext dev setup`, docs/views.md), before any other stage: the card's view builder
      (DIR/view), E4.1's config on it (DIR/config), and the card's manifest builder (DIR/split_manifest.json, the
      windows upstream's loader builds, checked against the spec's items); CPU, in the LibriBrain env: it builds
      files and fits no model

The upstream calls are E4.1's (families/listening_meg/run_libribrain.py): hpo.py with --config, --search-space,
--run-name and --run-index <seed> under hpo_launch, from the source tree `code.src` (the researcher's fork, or for an
anchor the patched worktree E4.1 ran) and frozen-pnpl's patched worktree. Differences from E4.1's invocation, all
listed in dev/recipe.py: the training config has no test partition, `--dev-spec` is passed, and the paths are the run's.

Cells: `cls_meg` (the real input), `cls_noise` and `cls_shuffled` (the protocol's controls; dev/evaluate.py). Units:
blocks of 20 windows (dev/windows.py). Metrics, from upstream's predictions against the protocol's label store:
speech-class F1 (`f1_speech.binary@1`, E4.1's) and balanced accuracy (`bal_acc.macro@1`). Each arm also gets E4.1's
circular-shift null on its `cls_meg` predictions, per seed. `native` keeps upstream's own metrics of `cls_meg` per
seed, under E4.1's record names (f1_speech, bal_acc, f1_macro, f1_micro), for the drift check against E4.1.

Layout of RAW:
  config/e41.yaml           E4.1's config (run_libribrain.write_config)
  s<seed>/train.yaml        the training config; s<seed>/log, results/, checkpoints/ (best kept; last.ckpt removed
                            unless [checkpoints] keep = "all"), dev_train/attest.json, train.done
  s<seed>/<split>/<cell>/   predictions.jsonl, native.json, attest.json; s<seed>/<split>/units.jsonl (+ .meta.json)
Nothing here prints labels or predictions.
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

from synaptext.legacy import current as current_id
from synaptext.paths import REPO, data_root, workspace_root
from synaptext.records import write_dev_record
from synaptext import unit_stats as U
from families.listening_meg.dev import recipe, windows as W

RESOLVED_SCHEMA = "synaptext.dev_resolved/1"
SPEC_SCHEMA = "synaptext.dev_spec/1"
METHOD = "libribrain_speech"
HERE = Path(__file__).resolve().parent
CELLS = ("cls_meg", "cls_noise", "cls_shuffled")
ROLES = ("val", "test")
PNPL = "neural-processing-lab__frozen-pnpl"   # not forkable in M4a: its dataset code holds the split and the labels
RUN_NAME = "dev-speech"
F1, BAL = "f1_speech.binary@1", "bal_acc.macro@1"
DECLS = {F1: {"agg": "f1_binary", "higher_is_better": True},
         BAL: {"agg": "balanced_accuracy", "classes": 2, "higher_is_better": True}}
SCORERS = {F1: "synaptext.unit_stats f1_binary, positive class 1 (speech)",
           BAL: "synaptext.unit_stats balanced_accuracy, torchmetrics macro rule"}
# upstream's run_validation keys -> E4.1's record names (results/listening_meg/libribrain_speech/*.json summary)
NATIVE = {"val_class_1_f1": "f1_speech", "val_bal_acc": "bal_acc", "val_f1_macro": "f1_macro",
          "val_f1_micro": "f1_micro"}
NULL_SEED = 20261204   # run_libribrain.NULL_SEED
NULL_N = 1000


class DriverError(SystemExit):
    pass


# ----------------------------------------------------------------------------- the resolved config
def load_resolved(path):
    raw = Path(path).read_bytes()
    r = json.loads(raw)
    if current_id(r.get("schema")) != RESOLVED_SCHEMA:
        raise DriverError(f"{path}: not a {RESOLVED_SCHEMA} file")
    if r.get("method", {}).get("id") != METHOD:
        raise DriverError(f"{path}: method {r.get('method', {}).get('id')!r} is not {METHOD} (this driver's card)")
    roles = r.get("protocol", {}).get("roles")
    if roles != W.ROLE_PARTITIONS:
        raise DriverError(f"{path}: protocol roles {roles!r} are not {W.ROLE_PARTITIONS} (upstream's partitions)")
    knobs = r.get("knobs", {})
    if set(knobs) != set(recipe.KNOBS):
        raise DriverError(f"{path}: knobs must be exactly {sorted(recipe.KNOBS)}, got {sorted(knobs)}")
    bad = [s for s in r.get("seeds", []) if s not in recipe.SEEDS]
    if bad or not r.get("seeds"):
        raise DriverError(f"{path}: seeds {r.get('seeds')} must be in 0..9 (hpo.py's --run-index k trains seed k)")
    m = r.get("protocol", {}).get("metrics", {})
    unknown = [x for x in [m.get("headline"), *(m.get("primary") or []), *(m.get("report") or [])] if x not in DECLS]
    if unknown:
        raise DriverError(f"{path}: protocol metrics {unknown} are not ones this driver scores ({sorted(DECLS)})")
    if r.get("replace"):
        raise DriverError(f"{path}: code.replace is not wired for {METHOD} in M4a; change the code in the fork")
    if r.get("checkpoints", "best") not in ("best", "all"):
        raise DriverError(f"{path}: checkpoints.keep {r.get('checkpoints')!r}: best or all (test needs one)")
    r["_sha256"] = hashlib.sha256(raw).hexdigest()
    return r


def env_python(R):
    py = workspace_root() / "envs" / R["method"]["env"]["name"] / "bin" / "python"
    if not py.exists():
        raise DriverError(f"{py} is missing: `bash families/listening_meg/setup.sh env E4.1` builds it")
    return py


def src(R):
    return Path(R["code"]["src"])


def pnpl_tree():
    return workspace_root() / "upstream" / "_patched" / PNPL


def labels_dir(R):
    return workspace_root() / "labels" / R["protocol"]["id"]


def manifest_path(R):
    # a bench protocol's manifest field is relative to pipeline/ (the directory that holds protocols/); a local
    # protocol's is absolute, which the join keeps
    return REPO / "pipeline" / R["protocol"]["manifest"]


def pnpl_env(R, sd=None):
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{pnpl_tree()}{os.pathsep}{src(R)}",
           "WANDB_MODE": "offline", "PYTHONUNBUFFERED": "1",
           "MPLCONFIGDIR": str(workspace_root() / "cache" / "mpl")}
    if sd is not None:
        env["WANDB_DIR"] = str(sd)
    return env


def run_logged(cmd, log, env, cwd=None):
    with open(log, "w") as f:
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-30:])
        raise DriverError(f"{Path(str(cmd[2] if cmd[1] == '-m' else cmd[1])).name} failed ({r.returncode}), log {log}:"
                          f"\n{tail}")


def cpu_step(R, args, log):
    """A step in the LibriBrain env on CPU: dev/prep.py, which reads data and trains nothing."""
    env = {**pnpl_env(R), "CUDA_VISIBLE_DEVICES": ""}
    run_logged([env_python(R), HERE / "prep.py", *args], log, env)


def granted_card():
    from synaptext import gpu as guard
    try:
        grant = guard.bench_grant()
        if grant is None:
            raise guard.GpuRefused("not launched by `synaptext train` / `synaptext test`")
        return guard.bench_device("cuda", None, grant)
    except guard.GpuRefused as e:
        raise DriverError(f"train and test run on a card `synaptext train` / `synaptext test` granted "
                          f"(no training on CPU): {e}") from None


# ----------------------------------------------------------------------------- stages
def stage_prepare(R, raw):
    raw.mkdir(parents=True, exist_ok=True)
    tree = data_root() / R["protocol"]["view"]   # a local protocol's view is an absolute path (`synaptext dev setup`)
    cfg = raw / "config"
    args = ["config", "--exp", src(R), "--tree", tree, "--out", cfg, "--knobs", json.dumps(R["knobs"]),
            "--seed-dirs", json.dumps({str(s): str(raw / f"s{s}") for s in R["seeds"]})]
    if R["protocol"].get("view_map"):   # a local dataset's view: the partitions are its run map
        args += ["--view", R["protocol"]["view_map"]]
    cpu_step(R, args, raw / "config.log")
    out = labels_dir(R)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpu_step(R, ["labels", "--config", cfg / "e41.yaml", "--manifest", manifest_path(R), "--out", out],
             raw / "labels.log")
    meta = json.loads((out / "meta.json").read_text())
    if meta["manifest_sha256"] != R["protocol"]["manifest_sha256"]:
        raise DriverError(f"the label store {out} was built from manifest {meta['manifest_sha256']}, not the "
                          f"protocol's {R['protocol']['manifest_sha256']}")
    print(f"prepare: configs under {cfg}; label store {out} ({meta['n']} labels, sha256 {meta['sha256'][:12]})",
          flush=True)


def sdk_step(R, args, log, env):
    """`python -m synaptext_sdk.views ...` in the LibriBrain env; its JSON document."""
    run_logged([env_python(R), "-m", "synaptext_sdk.views", *args], log, env)
    lines = [ln for ln in Path(log).read_text(errors="replace").splitlines() if ln.startswith("{")]
    doc = json.loads(lines[-1]) if lines else {}
    if not doc.get("ok"):
        raise DriverError(f"synaptext_sdk.views {args[0]}: {doc.get('error', 'no result')} (log {log})")
    return doc


def stage_setup(R, out, spec):
    """The view of a local dataset under a local protocol, and the split manifest the other stages score against."""
    data = R["method"].get("data") or {}
    if not (data.get("view_builder") and data.get("manifest_builder")):
        raise DriverError(f"card {METHOD} names no view_builder and manifest_builder ([data]), so it runs on no "
                          "local protocol")
    out.mkdir(parents=True, exist_ok=True)
    env = {**pnpl_env(R), "CUDA_VISIBLE_DEVICES": ""}
    env["PYTHONPATH"] += os.pathsep + str(REPO / "packaging" / "sdk" / "python")
    view, cfg, manifest = out / "view", out / "config", out / "split_manifest.json"
    built = sdk_step(R, ["build", "--builder", data["view_builder"], "--spec", spec, "--out", view],
                     out / "view.log", env)
    cpu_step(R, ["config", "--exp", src(R), "--tree", view, "--out", cfg, "--view", view / "view.json"],
             out / "config.log")
    made = sdk_step(R, ["manifest", "--builder", data["manifest_builder"], "--view", view, "--spec", spec,
                        "--protocol", R["protocol"]["id"], "--out", manifest,
                        "--context", json.dumps({"config": str(cfg / "e41.yaml")})], out / "manifest.log", env)
    doc = {"view": str(view), "view_map": str(built["path"]), "view_map_sha256": built["sha256"],
           "manifest": str(made["path"]), "manifest_sha256": made["sha256"], "counts": made["manifest"].get("counts"),
           "attest": made["manifest"].get("attest")}
    (out / "stage.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"setup: view {view} (view.json sha256 {built['sha256'][:12]}); manifest {manifest} "
          f"(sha256 {made['sha256'][:12]}, {doc['counts']['units'] if doc['counts'] else '?'} units)", flush=True)
    return doc


def hpo_cmd(R, raw, seed):
    sd = raw / f"s{seed}"
    exp = src(R)
    return [env_python(R), "-m", "families.listening_meg.hpo_launch", "--dev-spec", sd / "dev_spec_train.json",
            exp / "libribrain_experiments" / "hpo.py", "--config", sd / "train.yaml",
            "--search-space", exp / "configs" / "speech" / "full-training" / "search-space.yaml",
            "--run-name", RUN_NAME, "--run-index", str(seed)]


def best_checkpoint(sd):
    found = sorted((sd / "checkpoints").glob("best-*.ckpt"))
    if len(found) != 1:
        raise DriverError(f"{sd / 'checkpoints'}: {len(found)} best-*.ckpt files, expected 1 (save_top_k = 1)")
    return found[0]


def keep_checkpoints(R, sd):
    best = best_checkpoint(sd)
    if R.get("checkpoints", "best") != "all":
        for p in (sd / "checkpoints").glob("last*.ckpt"):
            p.unlink()
    f = sd / "checkpoints.json"
    if not f.exists():
        h = hashlib.sha256()
        with open(best, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        f.write_text(json.dumps([{"name": f"s{sd.name[1:]}/{best.name}", "path": str(best), "sha256": h.hexdigest(),
                                  "bytes": best.stat().st_size, "resolved_sha256": R["_sha256"]}], indent=1) + "\n")
    return best


def cell_controls(M):
    """The card's controls by cell (`noise` -> `cls_noise`), as dev/evaluate.py looks them up (synaptext_sdk)."""
    return {f"cls_{k}": M["controls"][k] for k in ("noise", "shuffled") if k in M["controls"]}


def plugin_controls(M):
    """The plugins' controls the card names (`<plugin>:<name>@<n>`): the record keeps their provenance."""
    return sorted({v for v in cell_controls(M).values() if ":" in v})


def evaluate(R, raw, seed, split):
    sd = raw / f"s{seed}"
    wd = sd / split
    wd.mkdir(parents=True, exist_ok=True)
    cells = {c: str(wd / c) for c in CELLS if not (wd / c / "attest.json").exists()}
    if cells:
        job = {"config": str(raw / "config" / "e41.yaml"), "knobs": R["knobs"], "role": split,
               "checkpoint": str(best_checkpoint(sd)), "seed": seed, "cells": cells,
               "controls": cell_controls(R["method"])}
        jf = wd / "evaluate_job.json"
        jf.write_text(json.dumps(job, indent=1) + "\n")
        run_logged([env_python(R), "-m", "families.listening_meg.hpo_launch", HERE / "evaluate.py", "--job", jf],
                   wd / "evaluate.log", pnpl_env(R, sd))
    score(R, wd, split, seed)


def stage_train(R, raw, seed):
    granted_card()
    sd = raw / f"s{seed}"
    if not (sd / "train.yaml").exists():
        raise DriverError(f"seed {seed}: no {sd / 'train.yaml'}; the prepare stage has not run")
    if not (sd / "train.done").exists():
        spec = {"schema": SPEC_SCHEMA, "out": str(sd / "dev_train")}
        (sd / "dev_spec_train.json").write_text(json.dumps(spec, indent=1) + "\n")
        for d in ("checkpoints", "results", "dev_train"):   # a cut-off attempt starts again from epoch 0
            for p in sorted((sd / d).rglob("*"), reverse=True) if (sd / d).exists() else []:
                p.unlink() if p.is_file() or p.is_symlink() else p.rmdir()
        run_logged(hpo_cmd(R, raw, seed), sd / "log", pnpl_env(R, sd), cwd=sd)
        if not (sd / "dev_train" / "attest.json").exists():
            raise DriverError(f"seed {seed}: training finished without the runtime's attestation ({sd / 'dev_train'})")
        keep_checkpoints(R, sd)
        (sd / "train.done").write_text("")
    evaluate(R, raw, seed, "val")
    print(f"train: seed {seed} trained and evaluated on val ({sd})", flush=True)


def stage_test(R, raw, seed):
    granted_card()
    sd = raw / f"s{seed}"
    if not (sd / "train.done").exists():
        raise DriverError(f"seed {seed}: no finished training in {sd}; run `synaptext train` first")
    evaluate(R, raw, seed, "test")
    print(f"test: seed {seed} evaluated on test ({sd})", flush=True)


# ----------------------------------------------------------------------------- scoring
def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DriverError(f"missing {path}: the stage that writes it has not finished") from None


def read_store(R):
    d = labels_dir(R)
    body = read_json(d / "labels.json")
    meta = read_json(d / "meta.json")
    if hashlib.sha256(W.canonical(body)).hexdigest() != meta["sha256"]:
        raise DriverError(f"{d}: labels.json does not match its meta.json sha256")
    return body["labels"], meta


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score_rows(manifest, role, store, seed, cells):
    """Sidecar rows of one seed: per cell, per block of the role, the statistics of each metric against the label
    store. `cells`: cell -> its prediction rows. Returns the rows and, per cell, the windows whose upstream target
    differs from the store's label."""
    rows, differ = [], {}
    for cell, preds in cells.items():
        by_window = {p["window"]: p for p in preds}
        differ[cell] = sum(1 for p in preds if store.get(p["window"]) != p["target"])
        for u in W.role_units(manifest, role):
            a, b = u["windows"]
            ids = [W.window_id(u["run"], i) for i in range(a, b)]
            missing = [w for w in ids if w not in by_window]
            if missing:
                raise DriverError(f"{cell}: no prediction for window {missing[0]} ({len(missing)} missing)")
            refs, hyp = [store[w] for w in ids], [by_window[w]["pred"] for w in ids]
            rows.append({"id": u["id"], "participant": u["participant"], "seed": seed, "cell": cell,
                         "scores": {F1: U.f1_binary_unit(refs, hyp), BAL: U.balanced_accuracy_unit(refs, hyp, 2)}})
    return rows, differ


def score(R, wd, split, seed):
    out = wd / "units.jsonl"
    if out.exists() and Path(str(out) + ".meta.json").exists():
        return
    store, meta = read_store(R)
    manifest = json.loads(manifest_path(R).read_text())
    cells = {c: read_predictions(wd / c / "predictions.jsonl") for c in CELLS}
    rows, differ = score_rows(manifest, split, store, seed, cells)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    Path(str(out) + ".meta.json").write_text(json.dumps({
        "labels_sha256": meta["sha256"], "labels_manifest_sha256": meta["manifest_sha256"], "decls": DECLS,
        "scorers": SCORERS, "targets_differ": differ}, indent=1, sort_keys=True) + "\n")


def circular_nulls(R, raw, split, seeds):
    """E4.1's circular-shift null of the speech-class F1 on each seed's cls_meg predictions, in window order:
    NULL_N rotations of the predictions against the labels by at least 10% of the windows."""
    import numpy as np
    from families.listening_meg.run_libribrain import circular_null, f1_class
    store, _ = read_store(R)
    out = {}
    for s in seeds:
        preds = read_predictions(raw / f"s{s}" / split / "cls_meg" / "predictions.jsonl")
        y = np.array([store[p["window"]] for p in preds])
        p = np.array([p["pred"] for p in preds])
        obs, null = circular_null(y, p, f1_class(1), NULL_N, np.random.default_rng([NULL_SEED, s]))
        out[str(s)] = {"observed": obs, "mean": float(null.mean()), "sd": float(null.std()),
                       "p": float((1 + np.sum(null >= obs - 1e-12)) / (1 + NULL_N))}
    return {"kind": "circular_shift", "n": NULL_N, "min_shift": "10% of the windows", "seeds": out}


# ----------------------------------------------------------------------------- the record
def checks(R, split, seeds, attests, rows, metas):
    """guards {ok, failed, checks} and the attestation block (docs/design/dev-layer.md 3.8, 3.11)."""
    man = json.loads(manifest_path(R).read_text())
    got = hashlib.sha256(manifest_path(R).read_bytes()).hexdigest()
    if got != R["protocol"]["manifest_sha256"]:
        raise DriverError(f"{manifest_path(R)}: sha256 {got} is not the protocol's {R['protocol']['manifest_sha256']}")
    train_runs = {W.run_name(u["run"]) for u in W.role_units(man, "train")}
    chapter = {W.run_name(u["run"]): u["text_key_sha256"] for u in man["units"]}
    want = {r: W.role_windows(man, r) for r in ROLES}
    failed, c = [], {}
    bad_eval, bad_train, overlap = [], [], 0
    for s in seeds:
        tr = attests[s]["train"]["phases"]
        if not set(tr.get("train", [])) <= train_runs:
            bad_train.append({"seed": s, "not_in_manifest": sorted(set(tr.get("train", [])) - train_runs)[:5]})
        if tr.get("val") != want["val"]:
            bad_eval.append({"seed": s, "phase": "train/val (model selection)", "n": len(tr.get("val", [])),
                             "manifest_n": len(want["val"])})
        for cell, att in sorted(attests[s]["eval"].items()):
            ids = att["phases"].get(split, [])
            if ids != want[split]:
                bad_eval.append({"seed": s, "cell": cell, "n": len(ids), "manifest_n": len(want[split])})
        held = {chapter[W.run_name(u["run"])] for u in man["units"] if u["role"] in ("val", split)}
        overlap = max(overlap, len({chapter.get(r) for r in tr.get("train", [])} & held))
    c["eval_ids_mismatch"] = {"failures": bad_eval}
    c["train_ids_not_subset"] = {"failures": bad_train}
    c["text_overlap"] = {"shared_text_keys": overlap}
    for name, bad in (("eval_ids_mismatch", bad_eval), ("train_ids_not_subset", bad_train), ("text_overlap", overlap)):
        if bad:
            failed.append(name)

    differ = {str(s): metas[s].get("targets_differ", {}) for s in seeds}
    c["targets_differ_from_labels"] = {"windows": differ}
    if any(n for d in differ.values() for n in d.values()):
        failed.append("targets_differ_from_labels")

    code = R.get("code") or {}
    undeclared = sorted(set(code.get("protected_paths_touched") or []) - set(code.get("declared") or []))
    c["protected_path_edit"] = {"touched": code.get("protected_paths_touched") or [],
                                "declared": code.get("declared") or [], "undeclared": undeclared}
    if undeclared:
        failed.append("protected_path_edit")

    stores = {m["labels_sha256"] for m in metas.values()}
    store_manifests = {m["labels_manifest_sha256"] for m in metas.values()}
    c["label_store_mismatch"] = {"labels_sha256": sorted(stores), "built_from_manifest": sorted(store_manifests)}
    if len(stores) != 1 or store_manifests != {R["protocol"]["manifest_sha256"]}:
        failed.append("label_store_mismatch")
    att = {"level": "ids", "eval_ids_match": not bad_eval, "train_ids_subset": not bad_train, "text_overlap": overlap}
    return {"ok": not failed, "failed": failed, "checks": c}, att, sorted(stores)[0] if len(stores) == 1 else None


def stage_record(R, raw, records, run_id, split):
    seeds = [int(s) for s in R["seeds"]]
    attests, rows, native, metas, artefacts = {}, [], {}, {}, []
    for s in seeds:
        sd = raw / f"s{s}"
        wd = sd / split
        attests[s] = {"train": read_json(sd / "dev_train" / "attest.json"),
                      "eval": {c: read_json(wd / c / "attest.json") for c in CELLS}}
        metas[s] = read_json(str(wd / "units.jsonl") + ".meta.json")
        with open(wd / "units.jsonl", encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
        # upstream's own metrics on the real input only: the drift check's side of E4.1's record
        native[str(s)] = {"cls_meg": {NATIVE[k]: v for k, v in read_json(wd / "cls_meg" / "native.json").items()
                                      if k in NATIVE}}
        if (sd / "checkpoints.json").exists():  # the record names and hashes them; the machine path stays out
            artefacts.extend({k: v for k, v in a.items() if k != "path"} for a in read_json(sd / "checkpoints.json"))
    guards, attestation, labels_sha = checks(R, split, seeds, attests, rows, metas)
    env = attests[seeds[0]]["train"].get("env") or {}
    M, P = R["method"], R["protocol"]
    record = {
        "family": "listening_meg", "method": M["id"], "kind": "dev", "project": R["project"], "config": R["config"],
        "run_id": run_id, "split": split, "seeds": seeds, "smoke": bool(R.get("smoke")), "host": socket.gethostname(),
        "lineage": {"kind": R["kind"],
                    "base": {"method": M["id"], "upstream": M["upstream"], "upstream_tree": M["upstream_tree"],
                             "fixed": {"frozen-pnpl": "neural-processing-lab/frozen-pnpl@dc85ce0 + "
                                                      "frozen_pnpl_readonly_stats.diff (not forkable in M4a)"},
                             "recipe_status": "measured (E4.1)"},
                    "code": R.get("code") or {}, "replaced": {},
                    "knobs": R["knobs"], "changed_knobs": R.get("changed_knobs") or {},
                    "config": {"resolved_sha256": R["_sha256"], "compare_sha256": R.get("compare_sha256")},
                    "anchor_key": R.get("anchor_key"), "init_from": None},
        "method_env": {"name": M["env"]["name"], "lock_sha256": M["env"]["lock_sha256"], "gpu": env.get("gpu"),
                       "python": env.get("python"), "torch": env.get("torch"), "cuda": env.get("cuda")},
        "protocol": {"id": P["id"], "sha256": P["sha256"], "manifest_sha256": P["manifest_sha256"],
                     "labels_sha256": labels_sha, "held_out_unit": P.get("held_out_unit"), "scorers": SCORERS,
                     "controls": {k: M["controls"][k] for k in ("noise", "shuffled") if k in M["controls"]},
                     # a local protocol (docs/design/extensibility.md §3.4) names its scope, dataset and view; a public
                     # protocol's record is as before
                     **({"protocol_scope": "local", "dataset_sha256": P.get("dataset_sha256"),
                         "view_map_sha256": P.get("view_map_sha256")} if P.get("scope") == "local" else {})},
        "attestation": attestation,
        "guards": guards,
        "native": native,
        "artefacts": artefacts,
        "comparison": [],
    }
    nulls = {"cls_meg": {F1: circular_nulls(R, raw, split, seeds)}}
    path = write_dev_record(Path(records) / split, record, rows, DECLS, nulls=nulls, plugins=plugin_controls(M) or None)
    state = "ok" if guards["ok"] else "FAILED " + ", ".join(guards["failed"])
    print(f"record: {path} ({len(rows)} unit rows; guards {state})", flush=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"dev driver of {METHOD} (docs/design/dev-layer.md 3.12)")
    ap.add_argument("stage", choices=["prepare", "train", "test", "record", "setup"])
    ap.add_argument("--resolved", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--records")
    ap.add_argument("--run-id")
    ap.add_argument("--split", choices=ROLES)
    ap.add_argument("--spec", help="setup: the view spec (python -m synaptext.datacard view-spec)")
    a = ap.parse_args(argv)
    R, raw = load_resolved(a.resolved), Path(a.raw)
    if a.stage in ("train", "test"):
        if a.seed is None or a.seed not in R["seeds"]:
            raise DriverError(f"{a.stage} needs --seed, one of {R['seeds']}")
        (stage_train if a.stage == "train" else stage_test)(R, raw, a.seed)
    elif a.stage == "prepare":
        stage_prepare(R, raw)
    elif a.stage == "setup":
        if not a.spec:
            raise DriverError("setup needs --spec")
        stage_setup(R, raw, Path(a.spec))
    else:
        if not (a.records and a.run_id and a.split):
            raise DriverError("record needs --records, --run-id and --split")
        stage_record(R, raw, Path(a.records), a.run_id, a.split)


if __name__ == "__main__":
    sys.exit(main())
