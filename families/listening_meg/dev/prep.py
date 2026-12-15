"""CPU steps of the `libribrain_speech` dev driver in the LibriBrain env (Python 3.10, frozen-pnpl on PYTHONPATH). They
read the data and train nothing (M4a):

  python prep.py config   --exp EXP --tree TREE --out DIR [--knobs JSON --seed-dirs JSON --view VIEW_JSON]
      E4.1's config, as run_libribrain.write_config writes it (DIR/e41.yaml), and with --seed-dirs each seed's dev
      training config (<seed dir>/train.yaml: dev/recipe.py train_config, outputs under the seed dir; the knobs
      default to E4.1's). With --view (a local dataset's view, dev/views.py), each partition's run keys are the
      view's run map (dev/recipe.py view_partitions); without it the config is E4.1's
  python prep.py manifest --config DIR/e41.yaml --protocol ID --out MANIFEST
      the split manifest (dev/windows.py build_manifest) from upstream's own window labels
  python prep.py labels   --config DIR/e41.yaml --manifest MANIFEST --out STORE
      the protocol's label store: the label of every val and test window, each block checked against the manifest

Window labels come from upstream's own dataset class, `LibriBrainSpeech` (frozen-pnpl), built from E4.1's partitions
with standardisation off (so no H5 statistics are read; the class opens the first run's H5 for its sample rate and
reads every run's events file). A window's label is the speech label of its middle sample, as
`libribrain_speech_simplified` gives it to the model.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))  # the checkout, for families.listening_meg

from families.listening_meg.dev import recipe, windows as W  # noqa: E402

STORE_SCHEMA = "synaptext.labels/1"


def load_yaml(path):
    import yaml
    return yaml.safe_load(Path(path).read_text())


def dump_yaml(obj, path):
    import yaml
    Path(path).write_text(yaml.safe_dump(obj, sort_keys=False))


def cmd_config(a):
    from families.listening_meg.run_libribrain import write_config
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    e41 = write_config("speech", Path(a.exp), Path(a.tree), out, a.workers, False)  # E4.1's call (run_libribrain)
    e41 = e41.rename(out / "e41.yaml")
    cfg = load_yaml(e41)
    if a.view:
        cfg = recipe.view_partitions(cfg, json.loads(Path(a.view).read_text())["roles"])
        dump_yaml(cfg, e41)
    knobs = json.loads(a.knobs) if a.knobs else recipe.measured_knobs(cfg)
    trains = []
    for seed, sd in sorted(json.loads(a.seed_dirs or "{}").items()):
        sd = Path(sd)
        sd.mkdir(parents=True, exist_ok=True)
        dump_yaml(recipe.train_config(cfg, knobs, sd), sd / "train.yaml")
        trains.append(str(sd / "train.yaml"))
    print(json.dumps({"e41": str(e41), "train": trains, "measured_knobs": recipe.measured_knobs(cfg)}))


def partition_labels(cfg, partition):
    """Run name -> its windows' labels (middle sample), and the run keys in loader order, of one partition."""
    from pnpl.datasets.libribrain2025.speech_dataset import LibriBrainSpeech
    (conf,) = (list(d.values())[0] for d in cfg["data"]["datasets"][partition])
    conf = {k: v for k, v in conf.items() if k not in ("channel_means", "channel_stds")}
    ds = LibriBrainSpeech(**{**conf, "standardize": False, "preload_files": False})
    labels, keys = {}, []
    for subject, session, task, run, _onset, lab in ds.samples:
        key = (str(subject), str(session), str(task), str(run))
        if not keys or keys[-1] != key:
            if W.run_name(key) in labels:
                raise SystemExit(f"run {W.run_name(key)}: its windows are not contiguous in the dataset")
            keys.append(key)
            labels[W.run_name(key)] = []
        labels[W.run_name(key)].append(int(lab[len(lab) // 2]))
    return labels, keys


def all_labels(cfg):
    labels, runs = {}, {}
    for role in W.ROLES:
        lab, keys = partition_labels(cfg, W.ROLE_PARTITIONS[role])
        labels.update(lab)
        runs[role] = keys
    return labels, runs


def cmd_manifest(a):
    cfg = load_yaml(a.config)
    labels, runs = all_labels(cfg)
    m = W.build_manifest(a.protocol, runs, labels)
    Path(a.out).write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({"manifest": a.out, "sha256": hashlib.sha256(Path(a.out).read_bytes()).hexdigest(),
                      "counts": m["counts"], "runs": {r: len(k) for r, k in runs.items()}}))


def cmd_labels(a):
    cfg = load_yaml(a.config)
    raw = Path(a.manifest).read_bytes()
    man = json.loads(raw)
    store = {}
    for role in ("val", "test"):
        lab, _ = partition_labels(cfg, W.ROLE_PARTITIONS[role])
        for u in W.role_units(man, role):
            run = lab.get(W.run_name(u["run"]))
            if run is None:
                raise SystemExit(f"{u['id']}: run {W.run_name(u['run'])} is not in the {role} partition")
            a_, b_ = u["windows"]
            if b_ > len(run) or W.labels_sha256(run[a_:b_]) != u["label_sha256"]:
                raise SystemExit(f"{u['id']}: the windows' labels are not the manifest's (label_sha256)")
            for i in range(a_, b_):
                store[W.window_id(u["run"], i)] = run[i]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    body = {"schema": STORE_SCHEMA, "manifest_sha256": hashlib.sha256(raw).hexdigest(), "labels": store}
    meta = {"schema": STORE_SCHEMA, "manifest_sha256": body["manifest_sha256"], "n": len(store),
            "sha256": hashlib.sha256(W.canonical(body)).hexdigest()}
    (out / "labels.json").write_text(json.dumps(body) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--exp", required=True)
    c.add_argument("--tree", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--knobs")
    c.add_argument("--seed-dirs")
    c.add_argument("--view", help="view.json of a local dataset's view: its run map sets the partitions")
    c.add_argument("--workers", type=int, default=3)   # E4.1's --workers 3 (pipeline/experiments.toml)
    m = sub.add_parser("manifest")
    m.add_argument("--config", required=True)
    m.add_argument("--protocol", required=True)
    m.add_argument("--out", required=True)
    lb = sub.add_parser("labels")
    lb.add_argument("--config", required=True)
    lb.add_argument("--manifest", required=True)
    lb.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"config": cmd_config, "manifest": cmd_manifest, "labels": cmd_labels}[a.cmd](a)


if __name__ == "__main__":
    main()
