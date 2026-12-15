"""One saved LibriBrain model (E4.1 / E4.2) tested on its test session with one input control.

Started by run_input_controls.py in the listening_meg_pnpl env, under hpo_launch.py (read-only H5, CUDA memory cap,
no CPU), with PYTHONPATH holding this repo, frozen-pnpl and libribrain-experiments as for hpo.py:

    python -m families.listening_meg.hpo_launch families/listening_meg/libribrain_control_eval.py \\
        --config <seed>/config.yaml --checkpoint <seed>/checkpoints/<tested>.ckpt --data <libribrain tree> \\
        --control <real|noise|zero|time_shuffle> --seed <k> --out <dir>

Everything but the input is upstream's, as hpo.py runs its test pass: get_datasets_from_config on the seed's own
config (the data path set to this node's tree), the test DataLoader with the config's dataloader settings (no
shuffling), ClassificationModule.load_from_checkpoint on the best-validation checkpoint hpo.py tested (the one its log
names: run_input_controls.tested_checkpoint), run_validation
and log_results. The one change is the loader: each batch's input goes through input_controls.make(control, seed)
before the model sees it. run_validation gets no training label counts (hpo.py passed them; they set only its
naive-baseline fields, which the controls do not use), so it does not iterate the training set.
Writes <out>/test-<control>/results.json (upstream's log_results: targets, preds, logits and upstream's metrics).
"""
import argparse
import sys
from pathlib import Path


class ControlledLoader:
    """Iterates a DataLoader and hands back each batch with its input (batch[0]) replaced by fn(input)."""

    def __init__(self, loader, fn):
        self.loader, self.fn = loader, fn

    def __iter__(self):
        for batch in self.loader:
            batch = list(batch)
            batch[0] = self.fn(batch[0])
            yield batch

    def __len__(self):
        return len(self.loader)


def set_data_path(config: dict, tree: str) -> dict:
    """The seed's config with every dataset's data_path set to `tree` (the same files on this node)."""
    for part in config["data"]["datasets"].values():
        for ds in part:
            (conf,) = ds.values()
            conf["data_path"] = tree
    return config


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--control", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    import yaml
    from libribrain_experiments.models.configurable_modules.classification_module import ClassificationModule
    from libribrain_experiments.utils import get_datasets_from_config, log_results, run_validation

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import input_controls

    config = set_data_path(yaml.safe_load(Path(args.config).read_text()), args.data)
    _train, _val, test_dataset, labels = get_datasets_from_config(config["data"])
    if test_dataset is None:
        raise SystemExit(f"{args.config} has no test dataset")
    test_loader = torch.utils.data.DataLoader(test_dataset, **config["data"]["dataloader"])
    module = ClassificationModule.load_from_checkpoint(args.checkpoint).to("cuda")
    loader = ControlledLoader(test_loader, input_controls.make(args.control, args.seed))
    result, y, preds, logits = run_validation(loader, module, labels, samples_per_class=None)
    log_results(result, y, preds, logits, args.out, f"test-{args.control}")
    print(f"libribrain_control_eval: {args.control}, seed {args.seed}: {len(y)} test windows -> "
          f"{Path(args.out) / f'test-{args.control}' / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
