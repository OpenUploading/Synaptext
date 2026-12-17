"""`hpo_launch.py --dev-spec`: what a dev training run attests (M4a; docs/design/dev-layer.md 3.12).

Only the dev driver passes `--dev-spec`; without it hpo_launch never imports this module, so E4.1's invocation is
unchanged. With it, before hpo.py runs, `libribrain_experiments.utils.get_datasets_from_config` (which hpo.py imports
by name) is wrapped: after upstream builds the datasets, the run keys of the training partition and the window ids of
the validation partition, in loader order, are written to `<out>/attest.json` (schema synaptext.dev_attest/1) with the
interpreter, torch, CUDA and card. The driver's guards compare them with the protocol's manifest. Nothing else in
upstream's code is changed.
"""
import json
import os
import sys
from pathlib import Path

SPEC_SCHEMA = "synaptext.dev_spec/1"
ATTEST_SCHEMA = "synaptext.dev_attest/1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # the checkout, for families.listening_meg.dev.windows

from families.listening_meg.dev import windows as W  # noqa: E402


def leaves(dataset):
    """The upstream datasets (LibriBrainSpeech) inside a partition: ConcatDataset -> simplified wrapper -> dataset."""
    for d in getattr(dataset, "datasets", [dataset]):
        yield getattr(d, "dataset", d)


def run_keys(dataset):
    return [W.run_name(k) for d in leaves(dataset) for k in d.run_keys]


def window_ids(dataset):
    """Each sample's window id, in the dataset's order: its run and its index among that run's windows."""
    out, seen = [], {}
    for d in leaves(dataset):
        for s in d.samples:
            key = tuple(str(x) for x in s[:4])
            i = seen.get(key, 0)
            seen[key] = i + 1
            out.append(W.window_id(key, i))
    return out


def env_info():
    import platform
    info = {"python": platform.python_version()}
    torch = sys.modules.get("torch")
    if torch is not None:
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    return info


def write_attest(out, phases):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    doc = {"schema": ATTEST_SCHEMA, "phases": phases, "env": env_info(), "pid": os.getpid()}
    tmp = out / "attest.json.tmp"
    tmp.write_text(json.dumps(doc) + "\n")
    tmp.replace(out / "attest.json")


def install(spec_path):
    """Wrap upstream's dataset builder so the training run attests its run keys and validation windows."""
    spec = json.loads(Path(spec_path).read_text())
    if spec.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"{spec_path}: not a {SPEC_SCHEMA} file")
    import libribrain_experiments.utils as U
    orig = U.get_datasets_from_config

    def get_datasets_from_config(data_config):
        train, val, test, labels = orig(data_config)
        if test is not None:
            raise SystemExit("dev runtime: the training config has a test partition; a dev training run never "
                             "builds test (dev/recipe.py train_config)")
        write_attest(spec["out"], {"train": run_keys(train), "val": window_ids(val)})
        return train, val, test, labels

    U.get_datasets_from_config = get_datasets_from_config
    return spec
