"""Score a kept `libribrain_speech` checkpoint on val or test, with the protocol's controls (M4a). Runs on the
granted card in the LibriBrain env, under hpo_launch's guards:

    python -m families.listening_meg.hpo_launch families/listening_meg/dev/evaluate.py --job JOB.json

JOB: {"config": <E4.1's config YAML, RAW/config/e41.yaml>, "knobs": <the run's knobs>, "role": "val" | "test",
"checkpoint": <best .ckpt>, "seed": <the run's seed>, "cells": {"cls_meg": DIR, "cls_noise": DIR, "cls_shuffled": DIR},
"controls": {"cls_noise": <the card's noise control>, "cls_shuffled": <its shuffled control>}} (default: CONTROLS).
The evaluated config is dev/recipe.py `eval_config` of it: the training partition and the role's only.

The datasets come from upstream's own builder (`get_datasets_from_config`) on the training partition and the role's,
so the role is standardised with the training partition's channel means and stds, as in hpo.py. The model is upstream's
`ClassificationModule.load_from_checkpoint`, scored by upstream's `run_validation` (the function hpo.py scores val and
test with), one cell at a time:
- `cls_meg`: the windows as they are. For an anchor on test this is what hpo.py's test-best pass computes;
- `cls_noise` (`gauss_clip10@1`): each window replaced by standard Gaussian noise of its shape (the standardised
  scale), clipped at upstream's +-10, from a generator seeded by (NOISE_SEED, seed, window index);
- `cls_shuffled` (`circshift_half@1`): the role's N windows rotated against their labels by N // 2 (window i gets the
  data of window (i + N // 2) mod N), which keeps the labels' and the signal's autocorrelation and pairs every window
  with signal from far away in the session.
The controls are looked up by name in `synaptext_sdk.controls` (docs/plugins.md): the built-in ones are this family's
(dev/controls.py), applied lazily window by window; a plugin's control gets the role's windows as one numpy array and
returns one of the same shape and dtype.
Each cell writes predictions.jsonl (window id, prediction, upstream's target), native.json (run_validation's scalar
metrics) and attest.json (the window ids in loader order). Nothing it prints holds a label.
"""
import argparse
import json
import sys
from pathlib import Path

CHECKOUT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CHECKOUT))
sys.path.insert(1, str(CHECKOUT / "packaging" / "sdk" / "python"))  # synaptext_sdk, standard library only

from families.listening_meg.dev import recipe, runtime  # noqa: E402
from families.listening_meg.dev.controls import CLIP, NOISE_SEED, Lazy  # noqa: E402,F401
from synaptext_sdk import controls as SC  # noqa: E402

FAMILY = "listening_meg"
CONTROLS = {"cls_meg": None, "cls_noise": "gauss_clip10@1", "cls_shuffled": "circshift_half@1"}


class Signals:
    """The role's signals, window i = base[i][0]."""

    def __init__(self, base):
        self.base = base

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        return self.base[i][0]


def control_signals(base, name, seed):
    """The role's signals under the control `name` (None: as they are), as an indexable sequence of tensors."""
    xs = Signals(base)
    if name is None:
        return xs
    entry, apply = SC.load(name)
    meta = {"seed": seed, "index": list(range(len(xs)))}
    if entry.native:
        if entry.native != FAMILY:
            raise SystemExit(f"control {name} is built for {entry.native}'s inputs, not {FAMILY}'s")
        return apply(xs, meta, None)
    import numpy as np
    import torch
    first = xs[0]
    arr = np.stack([xs[i].numpy() for i in range(len(xs))])
    out = apply(arr.copy(), meta, np.random.default_rng(seed))
    if not isinstance(out, np.ndarray) or out.shape != arr.shape or out.dtype != arr.dtype:
        got = f"{type(out).__name__} {getattr(out, 'shape', '')} {getattr(out, 'dtype', '')}"
        raise SystemExit(f"control {name} returned {got}, not a {arr.dtype} array of shape {arr.shape}")
    return Lazy(len(out), lambda i: torch.from_numpy(np.ascontiguousarray(out[i])).to(first.dtype))


class Control:
    """A role's dataset with one control applied to the signal; labels untouched."""

    def __init__(self, base, cell, seed, controls=None):
        self.base, self.n = base, len(base)
        self.signals = control_signals(base, (controls or CONTROLS)[cell], seed)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return [self.signals[i], self.base[i][1]]


def ints(v):
    """A 1-d sequence of class ids as Python ints: run_validation returns numpy arrays (torch tensors also work)."""
    if hasattr(v, "cpu"):
        v = v.cpu()
    if hasattr(v, "tolist"):
        v = v.tolist()
    return [int(x) for x in v]


def size(v):
    return v.numel() if hasattr(v, "numel") else getattr(v, "size", 1)


def scalars(result):
    """run_validation's one-element values (Python, numpy or torch) as floats; anything else is left out."""
    out = {}
    for k, v in result.items():
        if hasattr(v, "item") and size(v) == 1:
            v = v.item()
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[k] = float(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    job = json.loads(Path(ap.parse_args(argv).job).read_text())
    import torch
    import yaml
    from libribrain_experiments.models.configurable_modules.classification_module import ClassificationModule
    from libribrain_experiments.utils import get_datasets_from_config, run_validation

    role = job["role"]
    cfg = recipe.eval_config(yaml.safe_load(Path(job["config"]).read_text()), job["knobs"], role)
    train, val, test, labels = get_datasets_from_config(cfg["data"])
    data = val if role == "val" else test
    if data is None or (val is not None and test is not None):
        raise SystemExit(f"the eval config must hold the training partition and {role} only")
    ids = runtime.window_ids(data)
    module = ClassificationModule.load_from_checkpoint(job["checkpoint"]).to("cuda")
    controls = {**CONTROLS, **(job.get("controls") or {})}
    for cell, out in job["cells"].items():
        if cell not in controls:
            raise SystemExit(f"cell {cell}: not one of {sorted(controls)}")
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        loader = torch.utils.data.DataLoader(Control(data, cell, int(job["seed"]), controls),
                                             **cfg["data"]["dataloader"])
        result, y, preds, _logits = run_validation(loader, module, labels)
        y, preds = ints(y), ints(preds)
        if len(preds) != len(ids):
            raise SystemExit(f"{cell}: {len(preds)} predictions for {len(ids)} windows")
        with open(out / "predictions.jsonl", "w") as f:
            for w, p, t in zip(ids, preds, y):
                f.write(json.dumps({"window": w, "pred": p, "target": t}) + "\n")
        (out / "native.json").write_text(json.dumps(scalars(result), indent=1, sort_keys=True) + "\n")
        runtime.write_attest(out, {role: ids})
        print(f"evaluate: {role} {cell}: {len(ids)} windows", flush=True)


if __name__ == "__main__":
    main()
