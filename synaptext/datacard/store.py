"""The dataset directory: <workspace>/datasets/local/<name>/ with dataset.toml, files.tsv, recordings.tsv, items.tsv and
labels.jsonl.gz (docs/data.md §3). Writing is deterministic: the same files and options give the same bytes (no
times in the card, gzip without a timestamp), so `content_sha256` names the data, not the moment it was added.
"""
import gzip
import hashlib
import io
import json
import os
import re
import shutil
from pathlib import Path

from . import CARD, FILES, ITEMS, LABELS, RECORDINGS, SCHEMA

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
FILES_HEADER = ("path", "bytes", "mtime", "algo", "hash", "status", "url")  # the format of synaptext fetch's manifests
RECORDING_COLUMNS = ("participant", "session", "run", "path", "events", "format", "declared_hz", "sampling_hz",
                     "duration_s", "n_channels", "channels", "preprocessing", "coil_3022")
ITEM_COLUMNS = ("id", "participant", "session", "run", "onset_s", "duration_s", "label_sha256", "text_key_sha256")
CHUNK = 1 << 20


def datasets_dir(workspace):
    return Path(workspace) / "datasets" / "local"


def name_of(ref):
    """`local:<name>` or `<name>` → `<name>`."""
    return ref[len("local:"):] if ref.startswith("local:") else ref


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(CHUNK), b""):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def mtime_of(st):
    return f"{st.st_mtime_ns // 10**9}.{st.st_mtime_ns % 10**9:09d}"


def num(x):
    return "n/a" if x is None else repr(float(x))


def tsv_bytes(columns, rows):
    out = io.StringIO()
    out.write("\t".join(columns) + "\n")
    for r in rows:
        out.write("\t".join(str(r[c]) for c in columns) + "\n")
    return out.getvalue().encode("utf-8")


def files_rows(root, rels, hash_files=True):
    rows = []
    for rel in rels:
        p = Path(root) / rel
        st = p.stat()
        rows.append({"path": rel, "bytes": st.st_size, "mtime": mtime_of(st), "algo": "sha256",
                     "hash": sha256_file(p) if hash_files else "-", "status": "ok", "url": "-"})
    return rows


def channels_text(d):
    return ",".join(f"{k}={v}" for k, v in sorted(d.items())) or "-"


def recording_rows(recs):
    return [{"participant": r.participant, "session": r.session, "run": r.run, "path": r.path,
             "events": r.events or "-", "format": r.format or "-", "declared_hz": num(r.declared_hz),
             "sampling_hz": num(r.sampling_hz), "duration_s": num(r.duration_s), "n_channels": r.n_channels,
             "channels": channels_text(r.channels), "preprocessing": r.preprocessing, "coil_3022": r.coil_3022}
            for r in recs]


def item_rows(dataset, items, group_columns, keyfn, shafn):
    rows = []
    for it in items:
        row = {"id": it.id(dataset), "participant": it.participant, "session": it.session, "run": it.run,
               "onset_s": num(it.onset_s), "duration_s": num(it.duration_s), "label_sha256": shafn(it.label),
               "text_key_sha256": keyfn(it.label)}
        row.update({c: it.groups.get(c, "") or "-" for c in group_columns})
        rows.append(row)
    return sorted(rows, key=lambda r: r["id"])


def labels_bytes(dataset, items):
    lines = sorted((it.id(dataset), it.label) for it in items)
    raw = "".join(json.dumps({"id": i, "label": lab}, ensure_ascii=False) + "\n" for i, lab in lines)
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as g:
        g.write(raw.encode("utf-8"))
    return buf.getvalue()


def content_sha256(card):
    parts = [card["files"]["sha256"], card["recordings"]["sha256"], card["items"]["sha256"],
             card["labels"]["sha256"], json.dumps(card["events"], sort_keys=True)]
    return sha256_bytes("\n".join(parts).encode("utf-8"))


# ---------------------------------------------------------------- the card as TOML (a writer for what it holds)

def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items()) + " }" if v else "{}"
    raise TypeError(f"no TOML form for {type(v).__name__}")


def _toml_key(k):
    return k if re.match(r"^[A-Za-z0-9_-]+$", k) else json.dumps(k)


TABLES = ("about", "summary", "events")
HEAD = ("# Written by `synaptext data add` (docs/data.md). Edit the [about] table only; `synaptext data check` reads it again.\n"
        "# Participant, session and run codes are kept as given: they must be pseudonymised codes, never names.\n")


def card_toml(card):
    out = [HEAD]
    for k, v in card.items():
        if k not in TABLES:
            out.append(f"{_toml_key(k)} = {_toml_value(v)}\n")
    for t in TABLES:
        out.append(f"\n[{t}]\n")
        for k, v in card.get(t, {}).items():
            out.append(f"{_toml_key(k)} = {_toml_value(v)}\n")
    return "".join(out)


def read_card(directory):
    return tomllib.loads((Path(directory) / CARD).read_text(encoding="utf-8"))


def write_dataset(dest, card, tables, replace=False):
    """Writes the directory next to `dest` and moves it into place, so a reader never sees half of it."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    for name, data in tables.items():
        (tmp / name).write_bytes(data)
    (tmp / CARD).write_text(card_toml(card), encoding="utf-8")
    if dest.exists():
        if not replace:
            shutil.rmtree(tmp)
            raise FileExistsError(dest)
        old = dest.with_name(f".{dest.name}.old-{os.getpid()}")
        dest.rename(old)
        tmp.rename(dest)
        shutil.rmtree(old)
    else:
        tmp.rename(dest)


def read_labels(directory):
    with gzip.open(Path(directory) / LABELS, "rt", encoding="utf-8") as f:
        labels = {}
        for line in f:
            if line.strip():
                o = json.loads(line)
                labels[o["id"]] = o["label"]
    return labels


def read_tables(directory):
    from .readers import read_tsv
    d = Path(directory)
    _, files = read_tsv(d / FILES, quoted=False)
    _, recs = read_tsv(d / RECORDINGS, quoted=False)
    cols, items = read_tsv(d / ITEMS, quoted=False)
    return files, recs, cols, items, read_labels(d)


def new_card(name, modality, task, reader, root, key_name, about, summary, events, tables):
    card = {"schema": SCHEMA, "id": f"local:{name}", "name": name, "modality": modality, "task": task,
            "scope": "local", "reader": reader, "root": str(root), "text_key": key_name}
    card["files"] = {"manifest": FILES, "sha256": sha256_bytes(tables[FILES]), "n": tables["_n_files"],
                     "bytes": tables["_bytes"]}
    card["recordings"] = {"table": RECORDINGS, "sha256": sha256_bytes(tables[RECORDINGS]), "n": tables["_n_recs"]}
    card["items"] = {"index": ITEMS, "sha256": sha256_bytes(tables[ITEMS]), "n": tables["_n_items"]}
    card["labels"] = {"store": LABELS, "sha256": sha256_bytes(tables[LABELS]), "n_distinct": tables["_n_distinct"]}
    card["events"] = events
    card["content_sha256"] = content_sha256(card)
    card["about"] = about
    card["summary"] = summary
    return card
