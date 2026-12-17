"""The driver of the example card `linear_eeg_example` (pipeline/zoo/linear_eeg_example/method.toml): an example baseline the
bench wrote to show the dev loop on a CPU, not a published method. Log band power (theta, alpha, beta; Welch) of each
EEG channel over an item's samples, standardised on the training items, then a logistic regression (scikit-learn). It
is a light linear fit, so it runs on CPU (the bench's rule for model fits allows light linear fits there); it never
enters results/, and `synaptext measure` refuses it (docs/design/dev-layer.md, "Example cards").

It runs on a local protocol of an EEG dataset whose task is `classes` (`synaptext data add --task classes`,
`synaptext protocol new`, template classes@1), held out by run or coarser, so each recording is in one role.

`synaptext dev setup` / `train` / `test` start one stage per process, all in the core env:

  python -m synaptext.examples.linear_eeg setup   --resolved R --raw DIR --spec SPEC
      the view (epochs): view.json, each item's recording, sample range and label (no data copied), and the split
      manifest the other stages score against, attested against the spec's items
  python -m synaptext.examples.linear_eeg prepare --resolved R --raw RAW
      the classes (sorted labels of the manifest) and the label store's sha256
  python -m synaptext.examples.linear_eeg train   --resolved R --raw RAW --seed S
      fit on the train items, then evaluate the val cells
  python -m synaptext.examples.linear_eeg test    --resolved R --raw RAW --seed S
      evaluate the test cells with the model train kept; refuses without a finished training
  python -m synaptext.examples.linear_eeg record  --resolved R --raw RAW --records DIR --run-id ID --split S
      DIR/<split>/{record.json, units.jsonl.gz} over all seeds (synaptext.records.write_dev_record), with the guards

Cells: `cls_eeg` (the real input), `cls_noise` and `cls_shuffled` (the card's controls, applied to the role's epochs,
labels untouched). Units: items (the template's `sample` unit). Metric: balanced accuracy (`bal_acc.macro@1`).
Nothing here prints labels or predictions.
"""
import argparse
import hashlib
import json
import socket
import sys
from pathlib import Path

METHOD = "linear_eeg_example"
FAMILY = "example"
RESOLVED_SCHEMA = "synaptext.dev_resolved/1"
VIEW_SCHEMA = "synaptext.example.linear_eeg_view/1"
MANIFEST_SCHEMA = "synaptext.example.linear_eeg_manifest/1"
ROLES = ("train", "val", "test")
CELLS = ("cls_eeg", "cls_noise", "cls_shuffled")
CONTROL_CELLS = {"cls_noise": "noise", "cls_shuffled": "shuffled"}
BAL = "bal_acc.macro@1"
SCORER = {BAL: "synaptext.unit_stats balanced_accuracy, torchmetrics macro rule"}
BANDS = ((4.0, 8.0), (8.0, 13.0), (13.0, 30.0))  # theta, alpha, beta (Hz)
KNOBS = ("c", "max_iter")
FORMATS = ("npy",)


class DriverError(SystemExit):
    pass


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise DriverError(f"missing {path}: the stage that writes it has not finished") from None


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


# ----------------------------------------------------------------------------- the view and its manifest
def epochs(spec, out, knobs=None):
    """The view builder ([data] view_builder): view.json in `out`, naming each item's recording, sample range and
    label. Nothing is copied: the recordings stay where `synaptext data add` found them, checked by sha256."""
    if spec.get("modality") != "eeg" or spec.get("task") != "classes":
        raise DriverError(f"{METHOD} reads EEG datasets of task classes, not {spec.get('modality')} "
                          f"{spec.get('task')}")
    import numpy as np
    out = Path(out)
    recs = []
    for r in spec["recordings"]:
        if r["format"] not in FORMATS:
            raise DriverError(f"recording {r['path']}: format {r['format']}; {METHOD} reads {', '.join(FORMATS)}")
        hz = float(r["sampling_hz"] or 0)
        if hz <= 0:
            raise DriverError(f"recording {r['path']}: no sampling rate")
        shape = np.load(r["path"], mmap_mode="r").shape
        if len(shape) != 2:
            raise DriverError(f"recording {r['path']}: shape {shape}, not channels x samples")
        items = []
        for it in r["items"]:
            if it["duration_s"] is None:
                raise DriverError(f"item {it['id']}: no duration; an item's samples are its onset + duration")
            a = int(round(it["onset_s"] * hz))
            b = a + int(round(it["duration_s"] * hz))
            if a < 0 or b > shape[1] or b - a < int(hz // 2):
                raise DriverError(f"item {it['id']}: samples {a}..{b} are outside {r['path']} ({shape[1]}) or "
                                  f"shorter than half a second")
            items.append({"id": it["id"], "start": a, "stop": b, "label": it["label"]})
        recs.append({"participant": r["participant"], "session": r["session"], "run": r["run"], "role": r["role"],
                     "path": r["path"], "sha256": sha256_file(r["path"]), "sampling_hz": hz,
                     "n_channels": int(shape[0]), "items": items})
    view = {"schema": VIEW_SCHEMA, "builder": "synaptext.examples.linear_eeg:epochs",
            "spec_sha256": spec["spec_sha256"], "dataset_sha256": spec["dataset_sha256"], "recordings": recs}
    named = out / "view.json"
    if named.exists():
        old = read_json(named)
        if old != view:
            raise DriverError(f"{named} holds another view (spec {old.get('spec_sha256')}); this directory is the "
                              f"view of one spec")
        return old
    write_json(named, view)
    return view


def view_items(view):
    """Every item of a view with its recording, in the view's order."""
    for r in view["recordings"]:
        for it in r["items"]:
            yield r, it


def manifest(view_dir, spec, protocol, out, context=None):
    """The manifest builder ([data] manifest_builder): the units the driver scores, one per item, with their role,
    and the attestation that each role holds exactly the spec's items of that role."""
    view = read_json(Path(view_dir) / "view.json")
    if view["spec_sha256"] != spec["spec_sha256"]:
        raise DriverError(f"{view_dir}: built from spec {view['spec_sha256']}, not {spec['spec_sha256']}")
    units = [{"id": it["id"], "role": r["role"], "participant": r["participant"], "session": r["session"],
              "run": r["run"], "label_sha256": hashlib.sha256(it["label"].encode("utf-8")).hexdigest()}
             for r, it in view_items(view)]
    want = {role: sorted(it["id"] for r in spec["recordings"] if r["role"] == role for it in r["items"])
            for role in ROLES}
    got = {role: sorted(u["id"] for u in units if u["role"] == role) for role in ROLES}
    differ = [role for role in ROLES if want[role] != got[role]]
    counts = {"units": len(units), "by_role": {role: len(got[role]) for role in ROLES}}
    doc = {"schema": MANIFEST_SCHEMA, "protocol": protocol, "spec_sha256": spec["spec_sha256"],
           "counts": counts, "units": sorted(units, key=lambda u: (ROLES.index(u["role"]), u["id"]))}
    write_json(out, doc)
    attest = {"ok": not differ, "items": counts["units"], "roles_differ": differ}
    return {"attest": attest, "counts": counts}


# ----------------------------------------------------------------------------- features, model and controls
def features(x, hz):
    """Log band power of each channel in BANDS (Welch, 1 s segments or the whole item when shorter): channels x
    bands, flattened."""
    import numpy as np
    from scipy.signal import welch
    f, p = welch(np.asarray(x, dtype="float64"), fs=hz, nperseg=min(x.shape[-1], int(hz)), axis=-1)
    out = [np.log(p[:, (f >= lo) & (f < hi)].mean(axis=-1) + 1e-12) for lo, hi in BANDS]
    return np.stack(out, axis=-1).reshape(-1)


def gauss_epochs(inputs, meta, rng=None):
    """`example_gauss@1`: each item replaced by Gaussian noise of its shape, with each channel's standard deviation
    pooled over the whole role (so no item's own power reaches the model), seeded by (run seed, item index)."""
    import numpy as np
    sd = np.sqrt(np.mean([np.var(x, axis=-1) for x in inputs], axis=0))
    out = []
    for x, i in zip(inputs, meta["index"]):
        g = np.random.default_rng([int(meta["seed"]), int(i), 1])
        out.append((g.standard_normal(x.shape) * sd[:, None]).astype(x.dtype))
    return out


def derange_epochs(inputs, meta, rng=None):
    """`example_derange@1`: each item's input replaced by another item's input of the same participant (a
    derangement within participant, seeded by the run seed), labels untouched. A participant with one item keeps
    it; such items are counted in the record."""
    import numpy as np
    g = np.random.default_rng([int(meta["seed"]), 2])
    by = {}
    for k, p in enumerate(meta["participant"]):
        by.setdefault(p, []).append(k)
    src = list(range(len(inputs)))
    for ks in by.values():
        if len(ks) < 2:
            continue
        perm = list(ks)
        while any(a == b for a, b in zip(perm, ks)):
            perm = list(g.permutation(ks))
        for a, b in zip(ks, perm):
            src[a] = b
    return [inputs[s] for s in src]


CONTROLS = {"example_gauss@1": gauss_epochs, "example_derange@1": derange_epochs}


# ----------------------------------------------------------------------------- the resolved config
def load_resolved(path):
    raw = Path(path).read_bytes()
    r = json.loads(raw)
    if r.get("schema") != RESOLVED_SCHEMA:
        raise DriverError(f"{path}: not a {RESOLVED_SCHEMA} file")
    if r.get("method", {}).get("id") != METHOD:
        raise DriverError(f"{path}: method {r.get('method', {}).get('id')!r} is not {METHOD} (this driver's card)")
    if set(r.get("knobs", {})) != set(KNOBS):
        raise DriverError(f"{path}: knobs must be exactly {sorted(KNOBS)}, got {sorted(r.get('knobs', {}))}")
    m = r.get("protocol", {}).get("metrics", {})
    unknown = [x for x in [m.get("headline"), *(m.get("primary") or []), *(m.get("report") or [])] if x != BAL]
    if unknown:
        raise DriverError(f"{path}: protocol metrics {unknown}: this driver scores {BAL} only")
    if r.get("replace"):
        raise DriverError(f"{path}: code.replace: an example card has no replaceable symbols; change its knobs")
    controls = r.get("method", {}).get("controls", {})
    for cell, name in CONTROL_CELLS.items():
        if controls.get(name) not in CONTROLS:
            raise DriverError(f"{path}: control {name} is {controls.get(name)!r}, not one of {sorted(CONTROLS)}")
    r["_sha256"] = hashlib.sha256(raw).hexdigest()
    return r


def the_manifest(R):
    p = Path(R["protocol"]["manifest"])
    if sha256_file(p) != R["protocol"]["manifest_sha256"]:
        raise DriverError(f"{p}: not the manifest the resolved config names (sha256)")
    return read_json(p)


def the_view(R):
    v = Path(R["protocol"]["view"]) / "view.json"
    view = read_json(v)
    if R["protocol"].get("view_map_sha256") and sha256_file(v) != R["protocol"]["view_map_sha256"]:
        raise DriverError(f"{v}: not the view the resolved config names (sha256)")
    return view


def label_store(view):
    """item id -> label, and its sha256 (both arms score the same labels)."""
    labels = {it["id"]: it["label"] for _, it in view_items(view)}
    return labels, hashlib.sha256(canonical(labels)).hexdigest()


def role_data(R, role):
    """The role's items in manifest order: ids, participants, epochs (channels x samples) and sampling rates."""
    import numpy as np
    view, man = the_view(R), the_manifest(R)
    where = {it["id"]: (r, it) for r, it in view_items(view)}
    arrays = {}
    ids, parts, xs, hzs = [], [], [], []
    for u in man["units"]:
        if u["role"] != role:
            continue
        r, it = where[u["id"]]
        if r["path"] not in arrays:
            if sha256_file(r["path"]) != r["sha256"]:
                raise DriverError(f"{r['path']} changed since the view was built (sha256)")
            arrays[r["path"]] = np.load(r["path"], mmap_mode="r")
        ids.append(u["id"])
        parts.append(u["participant"])
        xs.append(np.array(arrays[r["path"]][:, it["start"]:it["stop"]], dtype="float32"))
        hzs.append(r["sampling_hz"])
    return ids, parts, xs, hzs


def matrix(xs, hzs):
    import numpy as np
    return np.stack([features(x, hz) for x, hz in zip(xs, hzs)])


# ----------------------------------------------------------------------------- stages
def stage_setup(R, out, spec_path):
    data = R["method"].get("data") or {}
    if data.get("view_builder") != "synaptext.examples.linear_eeg:epochs" or \
            data.get("manifest_builder") != "synaptext.examples.linear_eeg:manifest":
        raise DriverError(f"card {METHOD}'s [data] names other builders: {data}")
    spec = read_json(spec_path)
    out = Path(out)
    view_dir, man = out / "view", out / "split_manifest.json"
    epochs(spec, view_dir, R.get("knobs"))
    made = manifest(view_dir, spec, R["protocol"]["id"], man)
    if not made["attest"]["ok"]:
        raise DriverError(f"the view's items differ from the spec's in {made['attest']['roles_differ']}")
    doc = {"view": str(view_dir), "view_map": str(view_dir / "view.json"),
           "view_map_sha256": sha256_file(view_dir / "view.json"), "manifest": str(man),
           "manifest_sha256": sha256_file(man), "counts": made["counts"], "attest": made["attest"]}
    write_json(out / "stage.json", doc)
    print(f"setup: view {view_dir} ({made['counts']['units']} items: {made['counts']['by_role']}); manifest {man}",
          flush=True)
    return doc


def stage_prepare(R, raw):
    raw.mkdir(parents=True, exist_ok=True)
    labels, sha = label_store(the_view(R))
    man = the_manifest(R)
    classes = sorted({labels[u["id"]] for u in man["units"]})
    if len(classes) < 2:
        raise DriverError(f"the protocol's items have {len(classes)} class(es); a classifier needs two or more")
    write_json(raw / "prepare.json", {"classes": classes, "labels_sha256": sha,
                                      "manifest_sha256": R["protocol"]["manifest_sha256"]})
    print(f"prepare: {len(classes)} classes, label store sha256 {sha[:12]}", flush=True)


def prepared(R, raw):
    p = read_json(raw / "prepare.json")
    if p["manifest_sha256"] != R["protocol"]["manifest_sha256"]:
        raise DriverError(f"{raw / 'prepare.json'} was written for another manifest; run train again")
    return p


def stage_train(R, raw, seed):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    p = prepared(R, raw)
    sd = raw / f"s{seed}"
    if not (sd / "train.done").exists():
        labels, _ = label_store(the_view(R))
        ids, _, xs, hzs = role_data(R, "train")
        X = matrix(xs, hzs)
        y = np.array([p["classes"].index(labels[i]) for i in ids])
        mu, sdv = X.mean(axis=0), X.std(axis=0) + 1e-12
        clf = LogisticRegression(C=float(R["knobs"]["c"]), max_iter=int(R["knobs"]["max_iter"]), random_state=seed)
        clf.fit((X - mu) / sdv, y)
        sd.mkdir(parents=True, exist_ok=True)
        np.savez(sd / "model.npz", coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_, mu=mu, sd=sdv)
        write_json(sd / "train_attest.json", {"train": ids, "n": len(ids), "classes": p["classes"]})
        model = sd / "model.npz"
        write_json(sd / "checkpoints.json", [{"name": f"s{seed}/model.npz", "sha256": sha256_file(model),
                                              "bytes": model.stat().st_size, "resolved_sha256": R["_sha256"]}])
        (sd / "train.done").write_text("")
    evaluate(R, raw, seed, "val")
    print(f"train: seed {seed} fitted on CPU and evaluated on val ({sd})", flush=True)


def stage_test(R, raw, seed):
    sd = raw / f"s{seed}"
    if not (sd / "train.done").exists():
        raise DriverError(f"seed {seed}: no finished training in {sd}; run `synaptext train` first")
    evaluate(R, raw, seed, "test")
    print(f"test: seed {seed} evaluated on test ({sd})", flush=True)


def predict(model, X):
    import numpy as np
    z = ((X - model["mu"]) / model["sd"]) @ model["coef"].T + model["intercept"]
    if z.shape[1] == 1:  # binary: one column, positive class = classes_[1]
        return np.where(z[:, 0] > 0, model["classes"][1], model["classes"][0])
    return model["classes"][np.argmax(z, axis=1)]


def evaluate(R, raw, seed, split):
    import numpy as np
    from synaptext import unit_stats as U
    p = prepared(R, raw)
    sd = raw / f"s{seed}"
    wd = sd / split
    if (wd / "units.jsonl").exists():
        return
    model = dict(np.load(sd / "model.npz"))
    labels, _ = label_store(the_view(R))
    ids, parts, xs, hzs = role_data(R, split)
    k = len(p["classes"])
    refs = [p["classes"].index(labels[i]) for i in ids]
    meta = {"seed": seed, "index": list(range(len(ids))), "participant": parts}
    controls = R["method"]["controls"]
    inputs = {"cls_eeg": xs}
    for cell, name in CONTROL_CELLS.items():
        inputs[cell] = CONTROLS[controls[name]](xs, meta)
    rows = []
    for cell in CELLS:
        pred = [int(q) for q in predict(model, matrix(inputs[cell], hzs))]
        write_json(wd / cell / "attest.json", {"split": split, "ids": ids})
        for i, part, r, q in zip(ids, parts, refs, pred):
            rows.append({"id": i, "participant": part, "seed": seed, "cell": cell,
                         "scores": {BAL: U.balanced_accuracy_unit([r], [q], k)}})
    wd.mkdir(parents=True, exist_ok=True)
    tmp = wd / "units.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.replace(wd / "units.jsonl")


# ----------------------------------------------------------------------------- the record
def guards(R, split, seeds, attests, man):
    want = {role: [u["id"] for u in man["units"] if u["role"] == role] for role in ROLES}
    held = R["protocol"].get("held_out_unit") or "run"
    keyf = {"participant": lambda u: u["participant"], "session": lambda u: (u["participant"], u["session"]),
            "run": lambda u: (u["participant"], u["session"], u["run"])}.get(held)
    failed, c = [], {}
    bad_eval, bad_train = [], []
    for s in seeds:
        tr = attests[s]["train"]
        if sorted(tr["train"]) != sorted(want["train"]):
            bad_train.append({"seed": s, "n": len(tr["train"]), "manifest_n": len(want["train"])})
        for cell, att in sorted(attests[s]["eval"].items()):
            if att["ids"] != want[split]:
                bad_eval.append({"seed": s, "cell": cell, "n": len(att["ids"]), "manifest_n": len(want[split])})
    shared = 0
    if keyf:
        train_keys = {keyf(u) for u in man["units"] if u["role"] == "train"}
        shared = len(train_keys & {keyf(u) for u in man["units"] if u["role"] == split})
    c["eval_ids_mismatch"] = {"failures": bad_eval}
    c["train_ids_not_manifest"] = {"failures": bad_train}
    c["held_out_shared"] = {"unit": held, "shared_values": shared}
    for name, bad in (("eval_ids_mismatch", bad_eval), ("train_ids_not_manifest", bad_train),
                      ("held_out_shared", shared)):
        if bad:
            failed.append(name)
    att = {"level": "ids", "eval_ids_match": not bad_eval, "train_ids_match": not bad_train,
           "held_out_shared": shared}
    return {"ok": not failed, "failed": failed, "checks": c}, att


def stage_record(R, raw, records, run_id, split):
    from synaptext.records import write_dev_record
    p = prepared(R, raw)
    seeds = [int(s) for s in R["seeds"]]
    man = the_manifest(R)
    attests, rows, artefacts = {}, [], []
    for s in seeds:
        sd = raw / f"s{s}"
        attests[s] = {"train": read_json(sd / "train_attest.json"),
                      "eval": {c: read_json(sd / split / c / "attest.json") for c in CELLS}}
        with open(sd / split / "units.jsonl", encoding="utf-8") as f:
            rows.extend(json.loads(line) for line in f if line.strip())
        artefacts.extend(read_json(sd / "checkpoints.json"))
    g, attestation = guards(R, split, seeds, attests, man)
    M, P = R["method"], R["protocol"]
    import platform
    import sklearn
    decls = {BAL: {"agg": "balanced_accuracy", "classes": len(p["classes"]), "higher_is_better": True}}
    record = {
        "family": FAMILY, "method": M["id"], "kind": "dev", "project": R["project"], "config": R["config"],
        "run_id": run_id, "split": split, "seeds": seeds, "smoke": bool(R.get("smoke")), "host": socket.gethostname(),
        "example": "an example baseline of the bench (band power + logistic regression), not a published method",
        "lineage": {"kind": R["kind"],
                    "base": {"method": M["id"], "upstream": M["upstream"], "upstream_tree": M["upstream_tree"],
                             "recipe_status": "example (never measured, never in results/)"},
                    "code": R.get("code") or {}, "replaced": {},
                    "knobs": R["knobs"], "changed_knobs": R.get("changed_knobs") or {},
                    "config": {"resolved_sha256": R["_sha256"], "compare_sha256": R.get("compare_sha256")},
                    "anchor_key": R.get("anchor_key"), "init_from": None},
        "method_env": {"name": M["env"]["name"], "lock_sha256": M["env"]["lock_sha256"], "gpu": None,
                       "python": platform.python_version(), "sklearn": sklearn.__version__},
        "protocol": {"id": P["id"], "sha256": P["sha256"], "manifest_sha256": P["manifest_sha256"],
                     "labels_sha256": p["labels_sha256"], "held_out_unit": P.get("held_out_unit"), "scorers": SCORER,
                     "controls": {name: M["controls"][name] for name in CONTROL_CELLS.values()},
                     **({"protocol_scope": "local", "dataset_sha256": P.get("dataset_sha256"),
                         "view_map_sha256": P.get("view_map_sha256")} if P.get("scope") == "local" else {})},
        "attestation": attestation,
        "guards": g,
        "native": {},
        "artefacts": artefacts,
        "comparison": [],
    }
    path = write_dev_record(Path(records) / split, record, rows, decls)
    state = "ok" if g["ok"] else "FAILED " + ", ".join(g["failed"])
    print(f"record: {path} ({len(rows)} unit rows; guards {state})", flush=True)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"dev driver of the example card {METHOD} (docs/design/dev-layer.md)")
    ap.add_argument("stage", choices=["prepare", "train", "test", "record", "setup"])
    ap.add_argument("--resolved", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--records")
    ap.add_argument("--run-id")
    ap.add_argument("--split", choices=("val", "test"))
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
