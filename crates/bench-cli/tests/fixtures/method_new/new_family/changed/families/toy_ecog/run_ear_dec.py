"""The run module of experiment E8.1 (`synaptext run E8.1`): Ear decoder on synthetic ECoG, session held out.

Written by `synaptext method new`. Write run(): call the authors' code at the commit pinned in
families/toy_ecog/upstream.lock, with every change to it as a numbered patch, and return the summary; main() compares
it with pipeline/published/targets.csv and writes the record (docs/extending.md, section 2; examples/extending/
has a run module that works). Delete the SYNAPTEXT_METHOD_STUB line when run() is written: `synaptext method check ear_dec` reports
this module as a stub until then.
"""
import argparse

from synaptext.records import new_run_id, write_record
from synaptext.targets import compare

FAMILY, METHOD = "toy_ecog", "ear_dec"
SYNAPTEXT_METHOD_STUB = True


def run(args) -> dict:
    """The measured values by condition, as pipeline/published/targets.csv names them: {condition: {metric_key: value}}."""
    raise NotImplementedError("families/toy_ecog/run_ear_dec.py: write run() (docs/extending.md, section 2)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", default=None, help="default: a UTC stamp plus the method id")
    args = ap.parse_args(argv)
    summary = run(args)
    payload = {
        "dataset": "",          # the dataset and its version
        "metric": "",           # the metric and its unit
        "split_units": {},      # condition -> held-out unit
        "summary": summary,
        "comparison": compare(FAMILY, METHOD, summary),
    }
    print(write_record(FAMILY, METHOD, args.run_id or new_run_id(METHOD), payload))


if __name__ == "__main__":
    main()
