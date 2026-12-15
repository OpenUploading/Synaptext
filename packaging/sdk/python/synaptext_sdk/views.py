"""Runs a card's view builder or manifest builder in the method env (docs/views.md; `synaptext dev setup`).

    python -m synaptext_sdk.views build    --builder MOD:FN --spec SPEC.json --out DIR [--knobs JSON]
        FN(spec, out, knobs) -> view: writes the method's native view of a local dataset into DIR and returns its
        view.json document
    python -m synaptext_sdk.views manifest --builder MOD:FN --view DIR --spec SPEC.json --protocol ID --out FILE
                                           [--context JSON]
        FN(view, spec, protocol, out, context) -> dict: writes the split manifest the method's driver scores against
        (its units as the native loader builds them) and checks those against the spec's items; returns a summary
        with `attest`

Both print one JSON line: `exit_code`, `sha256` of the file that names the result (DIR/view.json, or FILE), and the
builder's own document. A builder refuses by raising SystemExit with a message, or any exception; the runner reports
it with exit code 1. The method's driver starts this with the env's interpreter and its own PYTHONPATH (the checkout,
the method's packages, this SDK). Standard library only; Python 3.8.
"""
import argparse
import hashlib
import importlib
import json
import re
import sys
import traceback
from pathlib import Path

REF = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*$")


def load(ref):
    """The function `module:function` names."""
    if not REF.match(ref or ""):
        raise SystemExit("builder {!r} is not module:function".format(ref))
    mod, fn = ref.split(":")
    return getattr(importlib.import_module(mod), fn)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(a):
    fn = load(a.builder)
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    if a.cmd == "build":
        view = fn(spec, Path(a.out), json.loads(a.knobs) if a.knobs else None)
        named = Path(a.out) / "view.json"
        if not named.is_file():
            raise SystemExit("{} wrote no {}".format(a.builder, named))
        return {"view": view, "sha256": sha256_file(named), "path": str(named)}
    out = fn(Path(a.view), spec, a.protocol, Path(a.out), json.loads(a.context) if a.context else {})
    if not Path(a.out).is_file():
        raise SystemExit("{} wrote no {}".format(a.builder, a.out))
    if not (isinstance(out, dict) and out.get("attest", {}).get("ok") is True):
        raise SystemExit("{}: its attestation did not pass: {}".format(a.builder, (out or {}).get("attest")))
    return {"manifest": out, "sha256": sha256_file(a.out), "path": str(a.out)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m synaptext_sdk.views", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    b = sub.add_parser("build")
    m = sub.add_parser("manifest")
    for p in (b, m):
        p.add_argument("--builder", required=True)
        p.add_argument("--spec", required=True)
        p.add_argument("--out", required=True)
    b.add_argument("--knobs")
    m.add_argument("--view", required=True)
    m.add_argument("--protocol", required=True)
    m.add_argument("--context")
    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.error("build or manifest")
    doc = {"command": "views " + a.cmd, "builder": a.builder}
    try:
        doc.update(run(a))
        doc.update(ok=True, exit_code=0)
    except SystemExit as e:
        doc.update(ok=False, exit_code=1, error=str(e.code if e.code is not None else "exited"))
    except Exception as e:  # a builder's failure, reported as the document
        traceback.print_exc(file=sys.stderr)
        doc.update(ok=False, exit_code=1, error="{}: {}".format(type(e).__name__, e))
    print(json.dumps(doc))
    return doc["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
