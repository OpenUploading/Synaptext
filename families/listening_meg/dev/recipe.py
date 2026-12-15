"""The `libribrain_speech` recipe of the dev layer (M4a): how a dev run's configs derive from E4.1's.

E4.1 runs upstream's hpo.py on one YAML config, written by families/listening_meg/run_libribrain.py `write_config`
(upstream's configs/speech/full-training/base-config.yaml with our paths, 3 DataLoader workers and W&B off). hpo.py
trains, picks the checkpoint of best validation balanced accuracy, and scores it on val and on test in one process.

A dev run takes the same config and changes exactly this:
- the training config drops `data.datasets.test`: hpo.py then scores val only (it checks `test_dataset is not None`),
  and test is touched only by `synaptext test`, through dev/evaluate.py on the kept checkpoint;
- the card's knobs (`yaml:` keys of pipeline/zoo/libribrain_speech/method.toml) take the config's values;
- output and checkpoint paths point into the run's raw dir.
The datasets, their run keys, the window length and the model are E4.1's. With no knob changed, the training config
is E4.1's config without its test partition (tests/test_listening_meg_dev.py).

Stdlib only (no yaml): the driver in the core env calls it on dicts; dev/prep.py reads and writes the YAML in the
LibriBrain env.
"""
import copy

# bench knob -> the YAML key path it sets (pipeline/zoo/libribrain_speech/method.toml [knobs]; checked against the card)
KNOBS = {"lr": ("optimizer", "config", "lr"), "epochs": ("trainer", "max_epochs"),
         "batch": ("data", "dataloader", "batch_size")}
SEEDS = range(10)   # hpo.py's search space is general.seed in [0..9]; --run-index k trains seed k


def get(cfg, path):
    cur = cfg
    for k in path:
        cur = cur[k]
    return cur


def put(cfg, path, value):
    cur = cfg
    for k in path[:-1]:
        cur = cur[k]
    if path[-1] not in cur:
        raise KeyError(f"{'.'.join(path)} is not in the config")
    cur[path[-1]] = value


def measured_knobs(cfg):
    """The knob values of E4.1's config."""
    return {name: get(cfg, path) for name, path in KNOBS.items()}


def train_config(cfg, knobs, out):
    """E4.1's config (a dict) -> the dev training config: no test partition, the knobs set, paths under `out`."""
    if set(knobs) != set(KNOBS):
        raise ValueError(f"knobs must be exactly {sorted(KNOBS)}, got {sorted(knobs)}")
    c = copy.deepcopy(cfg)
    if "test" not in c["data"]["datasets"]:
        raise ValueError("this config has no test partition (E4.1's has one)")
    del c["data"]["datasets"]["test"]
    for name, path in KNOBS.items():
        put(c, path, knobs[name])
    c["general"]["output_path"] = str(out / "results")
    c["general"]["checkpoint_path"] = str(out / "checkpoints")
    return c


def view_partitions(cfg, roles):
    """E4.1's config on a view of a local dataset (dev/views.py, docs/views.md): each partition holds exactly the run
    keys the view.json run map gives its role, as `include_run_keys`, and no other selector: frozen-pnpl's
    LibriBrainBase refuses `partition` beside run keys, and `exclude_run_keys` or `exclude_tasks` would drop view runs.
    Everything else (the window, the preprocessing string, the model) stays the base config's. `cfg` is changed in
    place and returned."""
    for role, partition in (("train", "train"), ("val", "val"), ("test", "test")):
        keys = roles.get(role) or []
        if not keys:
            raise ValueError(f"the view has no run in role {role}")
        entries = cfg["data"]["datasets"][partition]
        if len(entries) != 1:
            raise ValueError(f"partition {partition} has {len(entries)} datasets; a view fills one")
        (conf,) = entries[0].values()
        for selector in ("partition", "exclude_run_keys", "exclude_tasks"):
            conf.pop(selector, None)
        conf["include_run_keys"] = [[str(x) for x in k] for k in keys]
    return cfg


def eval_config(cfg, knobs, role):
    """The config dev/evaluate.py builds its datasets from: the training partition (whose channel means and stds
    standardise every partition, as in hpo.py) and the evaluated role's partition, with the run's batch size."""
    if role not in ("val", "test"):
        raise ValueError(f"role {role!r} is not val or test")
    c = copy.deepcopy(cfg)
    c["data"]["datasets"] = {"train": c["data"]["datasets"]["train"], role: c["data"]["datasets"][role]}
    put(c, KNOBS["batch"], knobs["batch"])
    return c
