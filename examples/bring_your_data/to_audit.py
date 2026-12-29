"""Arrays and a spec for `synaptext audit` from a local protocol: the audit step of docs/bring-your-data.md.

    <core env python> examples/bring_your_data/to_audit.py local:<name>@<v> OUT [--peripheral 3] [--entry MODULE:FN]

Reads the protocol's view spec (synaptext.datacard.views.view_spec: each recording of the dataset with the items the
protocol keeps, their onsets, durations and labels), cuts one epoch per item from its recording, and writes into OUT:
- data.npz: X (items x channels x samples, float32), y (class index per item), and the group arrays participant,
  session and run (ids such as `p01/s1/r2`), plus item (the dataset's item ids);
- classes.json: the class index of each label;
- spec.toml: a model-mode audit spec (docs/audit.md) whose held-out unit is the protocol's.

It handles what the synthetic example of the walkthrough has: npy recordings (channels x samples) in the minimal
layout, classification labels, and items of one duration. For other recordings or tasks, write the arrays your own way:
the audit reads only data.npz and the spec. The audit cross-validates over every item the protocol keeps, in folds
grouped by its held-out unit; the protocol's train, val and test roles are not used here (they are for `synaptext
train` and `synaptext test`). Labels are written into data.npz in the workspace only, never into the repository.

Exit status 0 when OUT is written; 1 with a message when the protocol, a recording or an item cannot be used.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from synaptext.datacard import store  # noqa: E402
from synaptext.datacard.views import ViewError, protocol_file, view_spec  # noqa: E402
from synaptext.paths import workspace_root  # noqa: E402

UNITS = ("participant", "session", "run")


def toml_str(s):
    return json.dumps(str(s), ensure_ascii=False)


def epochs(spec):
    """(X, items) with one epoch per item: items are dicts of id, label, participant, session and run ids."""
    xs, items, length = [], [], None
    for r in spec["recordings"]:
        where = f"recording {r['participant']}/{r['session']}/{r['run']}"
        if r["format"] != "npy":
            raise SystemExit(f"{where}: format {r['format']!r}; this example reads npy recordings only")
        if not r["sampling_hz"]:
            raise SystemExit(f"{where}: no sampling rate")
        hz = float(r["sampling_hz"])
        data = np.load(r["path"], mmap_mode="r")
        if data.ndim != 2:
            raise SystemExit(f"{where}: an array of shape {data.shape}; this example reads channels x samples")
        for it in r["items"]:
            if it["duration_s"] is None:
                raise SystemExit(f"item {it['id']}: no duration; an epoch is the item's onset + duration")
            a, n = int(round(it["onset_s"] * hz)), int(round(it["duration_s"] * hz))
            length = n if length is None else length
            if n != length:
                raise SystemExit(f"item {it['id']}: {n} samples where the first item has {length}; this example "
                                 f"cuts epochs of one length")
            if a < 0 or a + n > data.shape[1]:
                raise SystemExit(f"item {it['id']}: samples {a}-{a + n} are outside its recording ({data.shape[1]})")
            xs.append(np.asarray(data[:, a:a + n], dtype=np.float32))
            p, s = r["participant"], f"{r['participant']}/{r['session']}"
            items.append({"id": it["id"], "label": it["label"], "participant": p, "session": s,
                          "run": f"{s}/{r['run']}"})
    if not items:
        raise SystemExit(f"{spec['protocol']} keeps no items")
    return np.stack(xs), items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("protocol", help="a local protocol id, local:<name>@<v> (synaptext protocol new)")
    ap.add_argument("out", type=Path, help="directory for data.npz, classes.json and spec.toml")
    ap.add_argument("--peripheral", type=int, nargs="*", default=[],
                    help="indices of non-neural channels (EOG, EMG) for the peripheral-only control")
    ap.add_argument("--entry", default="synaptext.audit_models:riemann_lr",
                    help="the decoder: a built-in reference decoder (docs/audit.md) or your own file.py:function")
    ap.add_argument("--n-refit", type=int, default=50, help="refits for the refit null (docs/audit.md)")
    a = ap.parse_args(argv)

    ws = workspace_root()
    try:
        spec = view_spec(ws, a.protocol)
        proto = store.tomllib.loads(protocol_file(ws, a.protocol).read_text(encoding="utf-8"))
    except ViewError as e:
        raise SystemExit(f"{a.protocol}: {e}")
    held = proto["held_out_unit"]
    if spec["task"] != "classes":
        raise SystemExit(f"{spec['dataset']} has task {spec['task']!r}; this example audits classification "
                         f"(task `classes`)")
    if held not in UNITS:
        raise SystemExit(f"{a.protocol} is held out by {held!r}; this example groups by {', '.join(UNITS)}")
    X, items = epochs(spec)
    classes = sorted({it["label"] for it in items})
    if len(classes) < 2:
        raise SystemExit(f"{a.protocol}: one class only ({len(items)} items)")
    bad = [c for c in a.peripheral if not 0 <= c < X.shape[1]]
    if bad:
        raise SystemExit(f"--peripheral {bad}: the recordings have {X.shape[1]} channels")

    a.out.mkdir(parents=True, exist_ok=True)
    data = a.out.resolve() / "data.npz"
    np.savez(data, X=X, y=np.array([classes.index(it["label"]) for it in items], dtype=np.int64),
             item=np.array([it["id"] for it in items]),
             **{u: np.array([it[u] for it in items]) for u in UNITS})
    (a.out / "classes.json").write_text(json.dumps({c: i for i, c in enumerate(classes)}, indent=1) + "\n",
                                        encoding="utf-8")
    label = a.protocol.split(":", 1)[-1].replace("@", "-v")
    about = (f"{spec['dataset']}, protocol {a.protocol}: {len(items)} items, {len(classes)} classes, "
             f"{X.shape[1]} channels x {X.shape[2]} samples")
    mod, _, func = a.entry.rpartition(":")
    entry = f"{Path(mod).resolve()}:{func}" if mod.endswith(".py") else a.entry  # the audit looks next to spec.toml
    lines = [
        f"# Written by examples/bring_your_data/to_audit.py from {a.protocol} (docs/bring-your-data.md).",
        f"label = {toml_str(label)}",
        'task = "classification"',
        'metric = "balanced_accuracy"',
        f"held_out_unit = {toml_str(held)}",
        f"dataset = {toml_str(about)}",
        "",
        "[groups]",
        *(f"{u} = {toml_str(u)}" for u in UNITS),
        "",
        "[model]",
        f"entry = {toml_str(entry)}",
        f"data = {toml_str(data)}",
        f"n_refit = {a.n_refit}",
    ]
    if a.peripheral:
        lines.append(f"peripheral = {sorted(set(a.peripheral))}")
    (a.out / "spec.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{a.out / 'spec.toml'}: {len(items)} items, classes {classes}, X {list(X.shape)}, held out by {held}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
