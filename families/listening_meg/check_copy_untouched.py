"""Check that our runs left the other project's LibriBrain copy untouched.

$SYNAPTEXT_DATA/libribrain links to /data/libribrain-word-20261110 (read-only, someone else's). For every H5 link listed in
$SYNAPTEXT_DATA/libribrain_tree.tsv (E4.0) this reports:
  - attributes: frozen-pnpl at dc85ce0 would add `channel_means` / `channel_stds` to the `data` dataset ("r+"); any
    file carrying them was written to;
  - size against the manifest, and the newest mtime (opened read-only, nothing is modified);
  - with --hash: sha256 against the manifest (59.5 GB of reads; run at nice 19).
Exits 1 if any file fails. Needs h5py: run with envs/listening_meg_pnpl.

  $SYNAPTEXT_ROOT/envs/listening_meg_pnpl/bin/python -m families.listening_meg.check_copy_untouched [--hash]
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

STAT_ATTRS = ("channel_means", "channel_stds")


def iso(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns / 1e9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=os.path.join(os.environ.get("SYNAPTEXT_DATA", ""), "libribrain"))
    ap.add_argument("--hash", action="store_true", help="also compare sha256 with the manifest")
    args = ap.parse_args()
    import h5py

    tree = Path(args.tree)
    rows = [r for r in csv.DictReader(open(tree.parent / "libribrain_tree.tsv"), delimiter="\t") if r["kind"] == "h5"]
    bad, mtimes = [], []
    for r in rows:
        p = tree / r["path"]
        st = os.stat(p)
        mtimes.append(st.st_mtime_ns)
        why = []
        if not p.is_symlink():
            why.append("not a link into the copy")
        if st.st_size != int(r["bytes"]):
            why.append(f"size {st.st_size} != {r['bytes']}")
        with h5py.File(p, "r") as f:
            found = [a for a in STAT_ATTRS if a in f["data"].attrs or a in f.attrs]
        if found:
            why.append(f"has attributes {found}")
        if args.hash and r["hash_type"] == "sha256" and sha256(p) != r["hash"]:
            why.append("sha256 differs from the manifest")
        if why:
            bad.append({"path": r["path"], "why": why})
    out = {"checked_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "n_h5": len(rows),
           "hashed": args.hash, "newest_mtime_utc": iso(max(mtimes)), "oldest_mtime_utc": iso(min(mtimes)),
           "failures": bad}
    print(json.dumps(out, indent=1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
