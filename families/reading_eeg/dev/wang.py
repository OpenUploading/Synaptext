"""The dev driver of `wang_bart` (pipeline/zoo/wang_bart/method.toml): Wang & Ji's BrainTranslator trained and evaluated by the
dev layer under a protocol (docs/design/dev-layer.md 2.1 "What synaptext train runs", 3.1, 3.12). Dev layer M1a.

`synaptext train` / `synaptext test` (crates/bench-cli, dev) start one stage per process from the core env:

  python -m families.reading_eeg.dev.wang prepare --resolved R --raw RAW
      the stand-in HOME and the protocol's label store (dev/labels.py in the Wang env), once per run
  python -m families.reading_eeg.dev.wang train   --resolved R --raw RAW --seed S      (one card)
      one training run, then the val evaluation: eeg, noise, zero, shuffled input x teacher-forced and autoregressive
      decoding (8 cells), then scoring (dev/score.py in the Wang env)
  python -m families.reading_eeg.dev.wang test    --resolved R --raw RAW --seed S      (one card)
      the same 8 cells on the test role, from the checkpoint the train stage kept
  python -m families.reading_eeg.dev.wang record  --resolved R --raw RAW --records DIR --run-id ID --split val|test
      the evaluation dir DIR/<split>/{record.json, units.jsonl.gz} of all seeds (synaptext.records.write_dev_record),
      with the attestation and guard checks

R is the resolved config (`resolved.json`, schema synaptext.dev_resolved/1, written by Rust; docs/design/dev-layer.md 3.12). The
upstream calls are the measurement runners' own: eeg2text.train and eeg2text.evaluate_wang, the functions run_e22.py
and run_e25.py call, with the source tree (`src=`: the researcher's fork, or the pinned clone for an anchor) and the
shim's --dev-spec added. With an empty delta they are E2.5's Wang invocations apart from those two arguments
(tests/test_reading_eeg_dev_wang.py checks this against tests/golden/reading_eeg/E2.5.json). The measurement runners
themselves are not changed.

Layout of RAW (a run's raw dir, $SYNAPTEXT_RUNS/_dev/<project>/<config>/<run_id> or an anchor's under _dev/_anchors):
  home/                         the stand-in HOME (links to the protocol's view)
  s<seed>/                      the training workdir: train.log, checkpoints/decoding/best/<name>.pt (kept; last/ is
                                deleted unless [checkpoints] keep = "all"), config/, dev_train/attest.json
  s<seed>/<split>/eval_<input>/ the upstream eval outputs, dev_<tf|ar>/{attest.json, predictions.jsonl}
  s<seed>/<split>/units.jsonl   the scorer's rows (and .meta.json), native.json (upstream's own metrics)
Nothing here prints label or prediction text.
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
from pathlib import Path

from synaptext.legacy import current as current_id
from synaptext.paths import REPO, data_root, workspace_root
from synaptext.records import write_dev_record
from families.reading_eeg import eeg2text as E

RESOLVED_SCHEMA = "synaptext.dev_resolved/1"
SPEC_SCHEMA = "synaptext.dev_spec/1"
HERE = Path(__file__).resolve().parent
# The native task name a protocol fixes (--task_name is a protected key: the protocol sets it, never a config)
PROTOCOL_TASKS = {f"zuco1-srnrtsr-disjoint@{v}": "task1_task2_task3" for v in (1, 2)}
KNOBS = ("model_name", "epochs_step1", "epochs", "lr1", "lr2", "batch")
MODES = (("tf", True), ("ar", False))
ROLES = ("val", "test")


class DriverError(SystemExit):
    pass


# ----------------------------------------------------------------------------- the resolved config
def load_resolved(path):
    raw = Path(path).read_bytes()
    r = json.loads(raw)
    if current_id(r.get("schema")) != RESOLVED_SCHEMA:
        raise DriverError(f"{path}: not a {RESOLVED_SCHEMA} file")
    if r.get("method", {}).get("id") != "wang_bart":
        raise DriverError(f"{path}: method {r.get('method', {}).get('id')!r} is not wang_bart (this driver's card)")
    pid = r.get("protocol", {}).get("id")
    if pid not in PROTOCOL_TASKS:
        raise DriverError(f"{path}: protocol {pid!r} is not one this driver runs ({sorted(PROTOCOL_TASKS)})")
    missing = [k for k in KNOBS if k not in r.get("knobs", {})]
    extra = [k for k in r.get("knobs", {}) if k not in KNOBS]
    if missing or extra:
        raise DriverError(f"{path}: knobs must be exactly {KNOBS} (missing {missing}, unknown {extra})")
    if r.get("checkpoints", "best") not in ("best", "all"):
        raise DriverError(f"{path}: checkpoints.keep {r.get('checkpoints')!r}: M1a keeps best or all (test needs one)")
    r["_sha256"] = hashlib.sha256(raw).hexdigest()
    return r


def task_name(R):
    return PROTOCOL_TASKS[R["protocol"]["id"]]


def tasks(R):
    return [E.TASK_DIRS[t] for t in E.tasks_of(task_name(R))]


def view_root(R):
    return data_root() / R["protocol"]["view"]


def labels_dir(R):
    return workspace_root() / "labels" / R["protocol"]["id"]


def src(R):
    return Path(R["code"]["src"])


def metrics(R):
    m = R["protocol"]["metrics"]
    return list(dict.fromkeys(list(m["primary"]) + list(m.get("report") or [])))


def gpu_device():
    device, _ = E.device_from_bench("cuda", None)
    return device


def write_spec(path, R, out, eval_role=None):
    """The shim's --dev-spec file (families/reading_eeg/dev/runtime.py)."""
    P = R["protocol"]
    spec = {"schema": SPEC_SCHEMA, "dataset": P["datasets"][0], "tasks": tasks(R), "roles": P["roles"],
            "exclude": list(P.get("exclude") or []), "replace": dict(R.get("replace") or {}),
            "count": list(R["method"].get("hooks_replace") or []), "out": str(out)}
    if eval_role is not None:
        spec["eval_role"] = eval_role
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n")
    return path


def wang_env(script, args, log, cwd=None):
    """A CPU step in the Wang env (no card): the label store builder or the scorer."""
    cmd = " ".join(E._quote(a) for a in args)
    line = (f"source {E._quote(str(E.HERE / 're_env.sh'))} wang && exec python -u {E._quote(str(script))} {cmd}")
    with open(log, "w") as f:
        r = subprocess.run(["bash", "-c", line], cwd=cwd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), stdout=f,
                           stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = "".join(open(log, errors="replace").readlines()[-30:])
        raise DriverError(f"{Path(script).name} failed ({r.returncode}), log {log}:\n{tail}")


# ----------------------------------------------------------------------------- stages
def stage_prepare(R, raw):
    raw.mkdir(parents=True, exist_ok=True)
    E.make_home(raw / "home", view_root(R), task_name(R))
    manifest = REPO / "pipeline" / R["protocol"]["manifest"]  # relative to pipeline/, which holds protocols/
    out = labels_dir(R)
    out.parent.mkdir(parents=True, exist_ok=True)
    wang_env(HERE / "labels.py", ["--view", str(view_root(R)), "--manifest", str(manifest), "--out", str(out)],
             raw / "labels.log")
    meta = json.loads((out / "labels.json").read_text())
    if meta["manifest_sha256"] != R["protocol"]["manifest_sha256"]:
        raise DriverError(f"the label store {out} was built from manifest {meta['manifest_sha256']}, not the "
                          f"protocol's {R['protocol']['manifest_sha256']}")
    print(f"prepare: home {raw / 'home'}; label store {out} ({meta['n']} labels, sha256 {meta['sha256'][:12]})",
          flush=True)


def train(R, seed, sd, home, device, dev_spec):
    k = R["knobs"]
    return E.train("wang", k["model_name"], task_name(R), seed, k["lr1"], k["lr2"], k["epochs"], k["batch"], sd, home,
                   device, ne1=k["epochs_step1"], src=src(R), dev_spec=dev_spec)


def evaluate(R, tr, sd, split, home, device):
    """The 8 cells of one split, in E2.5's order (eeg, noise, zero, shuffled; teacher-forced, then autoregressive)."""
    wd = sd / split
    native = {}
    for v in E.VARIANTS:
        ev = wd / f"eval_{v}"
        for mode, tf in MODES:
            out = ev / f"dev_{mode}"
            res = E.wang_result_path(ev, task_name(R), R["knobs"]["model_name"], tf, v == "noise")
            if res.exists() and not (out / "predictions.jsonl").exists():
                res.unlink()  # an eval whose runtime outputs are missing runs again
            spec = write_spec(ev / f"dev_spec_{mode}.json", R, out, eval_role=split)
            native[f"{mode}_{v}"] = E.evaluate_wang(tr, task_name(R), R["knobs"]["model_name"], v, tf, wd, home,
                                                    device, src=src(R), dev_spec=spec)
    (wd / "native.json").write_text(json.dumps(native, indent=1, sort_keys=True, default=str) + "\n")
    return native


def score(R, sd, split, seed):
    wd = sd / split
    out = wd / "units.jsonl"
    if out.exists() and Path(str(out) + ".meta.json").exists():
        return
    cells = {f"{mode}_{v}": str(wd / f"eval_{v}" / f"dev_{mode}" / "predictions.jsonl")
             for v in E.VARIANTS for mode, _ in MODES}
    job = {"labels": str(labels_dir(R)), "seed": seed, "role": split, "metrics": metrics(R), "cells": cells,
           "out": str(out)}
    jf = wd / "score_job.json"
    jf.write_text(json.dumps(job, indent=1, sort_keys=True) + "\n")
    wang_env(HERE / "score.py", ["--job", str(jf)], wd / "score.log", cwd=wd)


def checkpoints(R, sd, tr):
    """Keep the best checkpoint (test evaluates it); drop last/ unless keep = "all". Lists what is kept."""
    if R.get("checkpoints", "best") != "all":
        last = sd / "checkpoints" / "decoding" / "last"
        if last.exists():
            for p in last.glob("*.pt"):
                p.unlink()
    f = sd / "checkpoints.json"
    if not f.exists() and tr["checkpoint"].is_file():
        h = hashlib.sha256()
        with open(tr["checkpoint"], "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        f.write_text(json.dumps([{"name": f"s{sd.name[1:]}/best.pt", "path": str(tr["checkpoint"]),
                                  "sha256": h.hexdigest(), "bytes": tr["checkpoint"].stat().st_size,
                                  "best_dev_loss": tr.get("best_dev_loss"), "resolved_sha256": R["_sha256"]}],
                                indent=1) + "\n")


def stage_train(R, raw, seed):
    device = gpu_device()
    sd = raw / f"s{seed}"
    sd.mkdir(parents=True, exist_ok=True)
    home = E.make_home(raw / "home", view_root(R), task_name(R))
    spec = write_spec(sd / "dev_spec_train.json", R, sd / "dev_train")
    tr = train(R, seed, sd, home, device, spec)
    if not (sd / "dev_train" / "attest.json").exists():
        raise DriverError(f"seed {seed}: training finished without the runtime's attestation ({sd / 'dev_train'})")
    checkpoints(R, sd, tr)
    evaluate(R, tr, sd, "val", home, device)
    score(R, sd, "val", seed)
    print(f"train: seed {seed} trained and evaluated on val ({sd})", flush=True)


def stage_test(R, raw, seed):
    device = gpu_device()
    sd = raw / f"s{seed}"
    if not (sd / "train.done").exists():
        raise DriverError(f"seed {seed}: no finished training in {sd}; run `synaptext train` first")
    home = E.make_home(raw / "home", view_root(R), task_name(R))
    tr = train(R, seed, sd, home, device, None)  # train.done exists: returns the paths, starts nothing
    if not tr["checkpoint"].is_file():
        raise DriverError(f"seed {seed}: the checkpoint {tr['checkpoint']} was not kept")
    evaluate(R, tr, sd, "test", home, device)
    score(R, sd, "test", seed)
    print(f"test: seed {seed} evaluated on test ({sd})", flush=True)


# ----------------------------------------------------------------------------- the record
def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DriverError(f"missing {path}: the stage that writes it has not finished") from None


def manifest_roles(R):
    p = REPO / "pipeline" / R["protocol"]["manifest"]  # relative to pipeline/, which holds protocols/
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != R["protocol"]["manifest_sha256"]:
        raise DriverError(f"{p}: sha256 {got} is not the protocol's {R['protocol']['manifest_sha256']}")
    man = json.loads(p.read_text())
    by_id = {u["id"]: u for u in man["units"]}
    ids = {}
    for u in man["units"]:
        ids.setdefault(u["role"], set()).add(u["id"])
    return by_id, ids


def checks(R, split, seeds, attests, rows):
    """guards {ok, failed, checks} and the attestation block (docs/design/dev-layer.md 3.8, 3.11)."""
    by_id, man = manifest_roles(R)
    failed, c = [], {}

    def key_set(ids):
        return {by_id[i]["text_key_sha256"] for i in ids if i in by_id}

    bad_eval, bad_train, overlap = [], [], 0
    for s in seeds:
        tr = attests[s]["train"]
        train_ids, sel_ids = tr["phases"].get("train", []), tr["phases"].get("val", [])
        if not set(train_ids) <= man.get("train", set()):
            bad_train.append({"seed": s, "not_in_manifest": len(set(train_ids) - man.get("train", set()))})
        if set(sel_ids) != man.get("val", set()) or len(sel_ids) != len(set(sel_ids)):
            bad_eval.append({"seed": s, "phase": "train/val (model selection)", "n": len(sel_ids),
                             "manifest_n": len(man.get("val", ()))})
        for cell, att in sorted(attests[s]["eval"].items()):
            got = att["phases"].get(split, [])
            if set(got) != man.get(split, set()) or len(got) != len(set(got)):
                bad_eval.append({"seed": s, "cell": cell, "n": len(got), "manifest_n": len(man.get(split, ()))})
            scored = sorted(r["id"] for r in rows if r["seed"] == s and r["cell"] == cell)
            if scored != sorted(got):
                bad_eval.append({"seed": s, "cell": cell, "scored_units_differ_from_attested": True})
        overlap = max(overlap, len(key_set(train_ids) & key_set(set(sel_ids) | man.get(split, set()))))
    c["eval_ids_mismatch"] = {"failures": bad_eval}
    c["train_ids_not_subset"] = {"failures": bad_train}
    c["text_overlap"] = {"shared_text_keys": overlap}
    for name, bad in (("eval_ids_mismatch", bad_eval), ("train_ids_not_subset", bad_train), ("text_overlap", overlap)):
        if bad:
            failed.append(name)

    replaced = sorted(R.get("replace") or {})
    inst = {s: {"train": attests[s]["train"]["instantiated"],
                "eval": {cell: a["instantiated"] for cell, a in attests[s]["eval"].items()}} for s in seeds}
    not_built = [{"seed": s, "symbol": t, "where": w} for s in seeds for t in replaced
                 for w, n in [("train", inst[s]["train"].get(t, 0))]
                 + [(cell, cnt.get(t, 0)) for cell, cnt in sorted(inst[s]["eval"].items())] if n < 1]
    c["instantiated"] = {"replaced": replaced, "counts": inst, "failures": not_built}
    if not_built:
        failed.append("instantiated")

    want = R["method"].get("generate") or {}
    gen_bad = []
    for s in seeds:
        for cell, a in sorted(attests[s]["eval"].items()):
            if not cell.startswith("ar_"):
                continue
            got = a.get("generate_kwargs") or {}
            diff = {k: got.get(k) for k, v in want.items() if got.get(k) != v}
            if diff:
                gen_bad.append({"seed": s, "cell": cell, "got": diff})
    c["generate_kwargs"] = {"expected": want, "failures": gen_bad}
    if gen_bad:
        failed.append("generate_kwargs")

    code = R.get("code") or {}
    undeclared = sorted(set(code.get("protected_paths_touched") or []) - set(code.get("declared") or []))
    c["protected_path_edit"] = {"touched": code.get("protected_paths_touched") or [],
                                "declared": code.get("declared") or [], "undeclared": undeclared}
    if undeclared:
        failed.append("protected_path_edit")

    metas = {s: attests[s]["score"] for s in seeds}
    stores = {m["labels_sha256"] for m in metas.values()}
    store_manifests = {m["labels_manifest_sha256"] for m in metas.values()}
    store_bad = len(stores) != 1 or store_manifests != {R["protocol"]["manifest_sha256"]}
    c["label_store_mismatch"] = {"labels_sha256": sorted(stores), "built_from_manifest": sorted(store_manifests)}
    if store_bad:
        failed.append("label_store_mismatch")
    att = {"level": "ids", "eval_ids_match": not bad_eval, "train_ids_subset": not bad_train, "text_overlap": overlap}
    return {"ok": not failed, "failed": failed, "checks": c}, att, sorted(stores)[0] if len(stores) == 1 else None


def stage_record(R, raw, records, run_id, split):
    seeds = [int(s) for s in R["seeds"]]
    attests, rows, native, artefacts = {}, [], {}, []
    for s in seeds:
        sd = raw / f"s{s}"
        wd = sd / split
        attests[s] = {"train": read_json(sd / "dev_train" / "attest.json"),
                      "eval": {f"{mode}_{v}": read_json(wd / f"eval_{v}" / f"dev_{mode}" / "attest.json")
                               for v in E.VARIANTS for mode, _ in MODES},
                      "score": read_json(str(wd / "units.jsonl") + ".meta.json")}
        with open(wd / "units.jsonl", encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
        native[str(s)] = read_json(wd / "native.json")
        if (sd / "checkpoints.json").exists():  # the record names and hashes them; the machine path stays out
            artefacts.extend({k: v for k, v in a.items() if k != "path"} for a in read_json(sd / "checkpoints.json"))
    guards, attestation, labels_sha = checks(R, split, seeds, attests, rows)
    first = attests[seeds[0]]
    decls = first["score"]["decls"]
    scorers = first["score"]["scorers"]
    if any(attests[s]["score"]["scorers"] != scorers or attests[s]["score"]["decls"] != decls for s in seeds):
        raise DriverError("the seeds were scored by different scorers")
    env = first["train"].get("env") or {}
    M, P = R["method"], R["protocol"]
    record = {
        "family": "reading_eeg", "method": M["id"], "kind": "dev", "project": R["project"], "config": R["config"],
        "run_id": run_id, "split": split, "seeds": seeds, "smoke": bool(R.get("smoke")), "host": socket.gethostname(),
        "lineage": {"kind": R["kind"],
                    "base": {"method": M["id"], "upstream": M["upstream"], "upstream_tree": M["upstream_tree"],
                             "recipe_status": "measured (E2.2, E2.3); E2.5 holds this protocol's test units"},
                    "code": R.get("code") or {}, "replaced": R.get("replace") or {},
                    "knobs": R["knobs"], "changed_knobs": R.get("changed_knobs") or {},
                    "config": {"resolved_sha256": R["_sha256"], "compare_sha256": R.get("compare_sha256")},
                    "anchor_key": R.get("anchor_key"), "init_from": None},
        "method_env": {"name": M["env"]["name"], "lock_sha256": M["env"]["lock_sha256"], "gpu": env.get("gpu"),
                       "python": env.get("python"), "torch": env.get("torch"), "cuda": env.get("cuda")},
        "protocol": {"id": P["id"], "sha256": P["sha256"], "manifest_sha256": P["manifest_sha256"],
                     "labels_sha256": labels_sha, "held_out_unit": P.get("held_out_unit"), "scorers": scorers,
                     "controls": {k: M["controls"][k] for k in ("noise", "zero", "shuffled") if k in M["controls"]}},
        "attestation": attestation,
        "guards": guards,
        "native": native,
        "artefacts": artefacts,
        "comparison": [],
    }
    path = write_dev_record(Path(records) / split, record, rows, decls)
    print(f"record: {path} ({len(rows)} unit rows; guards {'ok' if guards['ok'] else 'FAILED ' + ', '.join(guards['failed'])})",
          flush=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="dev driver of wang_bart (docs/design/dev-layer.md 3.12)")
    ap.add_argument("stage", choices=["prepare", "train", "test", "record"])
    ap.add_argument("--resolved", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--records")
    ap.add_argument("--run-id")
    ap.add_argument("--split", choices=ROLES)
    a = ap.parse_args(argv)
    R, raw = load_resolved(a.resolved), Path(a.raw)
    if a.stage in ("train", "test"):
        if a.seed is None or a.seed not in R["seeds"]:
            raise DriverError(f"{a.stage} needs --seed, one of {R['seeds']}")
        (stage_train if a.stage == "train" else stage_test)(R, raw, a.seed)
    elif a.stage == "prepare":
        stage_prepare(R, raw)
    else:
        if not (a.records and a.run_id and a.split):
            raise DriverError("record needs --records, --run-id and --split")
        stage_record(R, raw, Path(a.records), a.run_id, a.split)


if __name__ == "__main__":
    main()
