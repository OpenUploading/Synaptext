"""The view spec: what a card's view builder reads to write a method's native view of a local dataset under a local
protocol (docs/design/extensibility.md §3.3, X4).

    spec = view_spec(workspace, "local:labmeg-run@1")

A view builder runs in the method's env, which may lack this package's dependencies, so it gets one JSON document
instead of the dataset directory: the dataset's recordings (absolute path, format, sampling rate, channel count), each
with the role the protocol gives it and its items (id, onset, duration, label) in onset order. The labels stay on this
machine: the spec is written into the workspace, never into the repository.

A recording's role is the role of its units in the protocol's manifest. A view builder that cuts its own samples from
whole recordings (LibriBrain's windows) needs every unit of a recording in one role, so the protocol must be held out
by run or coarser; a recording whose units span roles is refused here, with the protocol named.
"""
import hashlib
import json
from pathlib import Path

from . import protocols as P
from . import store as S

SCHEMA = "synaptext.view_spec/1"
ROLES = ("train", "val", "test")


class ViewError(Exception):
    """A dataset and protocol a view cannot be built from; the message says why."""


def protocol_file(workspace, pid):
    """The file of a local protocol id `local:<name>@<v>`."""
    if not pid.startswith("local:") or "@" not in pid:
        raise ViewError(f"{pid} is not a local protocol id (local:<name>@<version>; synaptext protocol list)")
    p = P.protocols_dir(workspace) / f"{pid[len('local:'):]}.toml"
    if not p.is_file():
        raise ViewError(f"no local protocol {pid} in {P.protocols_dir(workspace)}")
    return p


def recording_key(r):
    return (r["participant"], r["session"], r["run"])


def view_spec(workspace, pid):
    """The view spec of local protocol `pid` (a dict; `spec_sha256` names its content)."""
    path = protocol_file(workspace, pid)
    proto = S.tomllib.loads(path.read_text(encoding="utf-8"))
    (dataset,) = proto["datasets"]
    ddir = S.datasets_dir(workspace) / S.name_of(dataset)
    if not (ddir / "dataset.toml").is_file():
        raise ViewError(f"{pid} names {dataset}, which is not in {S.datasets_dir(workspace)}")
    card = S.read_card(ddir)
    if proto.get("dataset_sha256", {}).get(dataset) != card["content_sha256"]:
        raise ViewError(f"{dataset} changed since {pid} was made (its content_sha256 is not the protocol's)")
    mpath = path.parent / proto["split"]["manifest"]
    mbytes = mpath.read_bytes()
    if S.sha256_bytes(mbytes) != proto["split"]["sha256"]:
        raise ViewError(f"{mpath}: not the manifest {pid} locks (sha256)")
    manifest = json.loads(mbytes)
    roles = {}
    for u in manifest["units"]:
        roles.setdefault(recording_key(u), set()).add(u["role"])
    split = {k: sorted(v) for k, v in roles.items() if len(v) > 1}
    if split:
        k = sorted(split)[0]
        raise ViewError(f"{pid} puts the items of recording {'/'.join(k)} in {' and '.join(split[k])} ({len(split)} "
                        f"such recordings): this view needs each recording in one role, a protocol held out by "
                        f"run or coarser (held out here by {proto.get('held_out_unit')})")
    _, recs, _, items, labels = S.read_tables(ddir)
    kept = {u["id"] for u in manifest["units"]}
    root = Path(card["root"])
    by_rec = {}
    for it in items:
        if it["id"] in kept:
            by_rec.setdefault(recording_key(it), []).append(
                {"id": it["id"], "onset_s": float(it["onset_s"]), "duration_s": _num(it["duration_s"]),
                 "label": labels[it["id"]]})
    out = []
    for r in sorted(recs, key=recording_key):
        role = roles.get(recording_key(r))
        if not role:
            continue  # none of its items is in the protocol
        out.append({"participant": r["participant"], "session": r["session"], "run": r["run"],
                    "path": str(root / r["path"]), "format": r["format"], "sampling_hz": _num(r["sampling_hz"]),
                    "n_channels": int(_num(r["n_channels"]) or 0), "role": next(iter(role)),
                    "items": sorted(by_rec.get(recording_key(r), []), key=lambda x: (x["onset_s"], x["id"]))})
    spec = {"schema": SCHEMA, "dataset": dataset, "dataset_sha256": card["content_sha256"],
            "modality": card["modality"], "task": card["task"], "protocol": pid,
            "protocol_sha256": S.sha256_file(path), "manifest_sha256": proto["split"]["sha256"],
            "recordings": out}
    spec["spec_sha256"] = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    return spec


def _num(v):
    return None if v in (None, "", "n/a") else float(v)


def write_spec(workspace, pid, out):
    """Writes the spec as JSON to `out` (a file in the workspace); returns the spec."""
    spec = view_spec(workspace, pid)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(spec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return spec

