#!/usr/bin/env python
"""The label store of a ZuCo protocol: each manifest unit's label text, keyed by unit id (docs/design/dev-layer.md 3.8
"Labels"; pipeline/protocols/<protocol>.toml [labels]). Dev layer M1a.

Scorers take targets only from this store, never from a run: a variant's code cannot change what it is scored
against. The store is built once per machine from the prepared view and never committed (ZuCo text is not CC0,
decision 3). Every label is checked against the manifest's ``label_sha256`` before it is written, and every view
pickle against the manifest's ``source.tasks[task].pickle_sha256``, so the store holds exactly the texts the
committed manifest describes.

Output, in --out:
  labels.jsonl.gz  one line per unit, sorted by id: {"id", "participant", "role", "text"}; gzip without a time stamp,
                   so the same manifest and view give the same bytes on any machine
  labels.json      {"schema", "protocol", "manifest_sha256", "sha256" (of labels.jsonl.gz), "n", "roles"}
A store whose labels.json names the same manifest and whose file has the stated sha256 is left as it is.

Runs in the reading_eeg_wang env (the view pickles hold numpy 1.x objects):
  python families/reading_eeg/dev/labels.py --view $SYNAPTEXT_DATA/zuco/derived/wang_disjoint \\
      --manifest pipeline/protocols/splits/zuco1-srnrtsr-disjoint@1.json --out $SYNAPTEXT_ROOT/labels/zuco1-srnrtsr-disjoint@1
Prints one JSON line (labels.json) on stdout. No label text is printed.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import pickle
import sys

SCHEMA = "synaptext.label_store/1"
STORE = "labels.jsonl.gz"
META = "labels.json"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def parse_id(dataset, uid):
    parts = uid.split("/")
    if len(parts) != 4 or parts[0] != dataset or len(parts[2]) != 4 or not parts[2].isdigit():
        raise SystemExit("{!r} is not a unit id of {}".format(uid, dataset))
    return parts[1], int(parts[2]), parts[3]


def gzip_bytes(lines):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9, filename="") as g:
        for line in lines:
            g.write(line.encode("utf-8"))
    return buf.getvalue()


def current(out, manifest_sha):
    """labels.json of an existing store built from this manifest whose file still has its sha256, else None."""
    meta = os.path.join(out, META)
    store = os.path.join(out, STORE)
    if not (os.path.isfile(meta) and os.path.isfile(store)):
        return None
    with open(meta, encoding="utf-8") as f:
        m = json.load(f)
    if m.get("schema") == SCHEMA and m.get("manifest_sha256") == manifest_sha and sha256_file(store) == m.get("sha256"):
        return m
    return None


def build(view, manifest_path, out, load=pickle.load):
    manifest_sha = sha256_file(manifest_path)
    have = current(out, manifest_sha)
    if have is not None:
        print("[labels] {} is current ({} labels)".format(out, have["n"]), file=sys.stderr)
        return have
    with open(manifest_path, encoding="utf-8") as f:
        man = json.load(f)
    dataset, tasks = man["dataset"], man["source"]["tasks"]
    dicts = {}
    for task, t in sorted(tasks.items()):
        path = os.path.join(view, task, "pickle", "{}-dataset.pickle".format(task))
        got = sha256_file(path)
        if got != t["pickle_sha256"]:
            raise SystemExit("{}: view pickle sha256 {} is not the manifest's {}".format(task, got, t["pickle_sha256"]))
        with open(path, "rb") as f:
            dicts[task] = load(f)
    rows, roles = [], {}
    for u in sorted(man["units"], key=lambda u: u["id"]):
        task, slot, subject = parse_id(dataset, u["id"])
        try:
            text = dicts[task][subject][slot]["content"]
        except (KeyError, IndexError, TypeError):
            raise SystemExit("{}: not a sample of the view".format(u["id"]))
        if sha256_text(text) != u["label_sha256"]:
            raise SystemExit("{}: the view's label is not the one the manifest hashes".format(u["id"]))
        rows.append(json.dumps({"id": u["id"], "participant": u["participant"], "role": u["role"], "text": text},
                               ensure_ascii=False, sort_keys=True) + "\n")
        roles[u["role"]] = roles.get(u["role"], 0) + 1
    data = gzip_bytes(rows)
    os.makedirs(out, exist_ok=True)
    meta = {"schema": SCHEMA, "protocol": man["protocol"], "manifest_sha256": manifest_sha,
            "sha256": hashlib.sha256(data).hexdigest(), "n": len(rows), "roles": roles}
    # Two runs of one protocol (an anchor and a variant started together) may build the store at once. Each writes
    # its own temporary files and renames them into place; the bytes are the same, so the last rename wins harmlessly.
    _replace(os.path.join(out, STORE), data)
    _replace(os.path.join(out, META), json.dumps(meta, indent=1, sort_keys=True).encode("utf-8"))
    print("[labels] wrote {} labels to {}".format(len(rows), out), file=sys.stderr)
    return meta


def _replace(path, data):
    tmp = "{}.{}.tmp".format(path, os.getpid())
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def read_store(out):
    """{id: row} of a store, after checking its file against labels.json's sha256."""
    with open(os.path.join(out, META), encoding="utf-8") as f:
        meta = json.load(f)
    store = os.path.join(out, STORE)
    if sha256_file(store) != meta.get("sha256"):
        raise SystemExit("{}: the label store's sha256 is not the one labels.json states".format(store))
    with gzip.open(store, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return meta, {r["id"]: r for r in rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--view", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    print(json.dumps(build(a.view, a.manifest, a.out), sort_keys=True))


if __name__ == "__main__":
    main()
