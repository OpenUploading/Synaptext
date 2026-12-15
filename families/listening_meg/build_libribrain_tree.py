#!/usr/bin/env python3
"""Build our own LibriBrain tree at $SYNAPTEXT_DATA/libribrain (E4.0) from the verified read-only copy plus HF.

Inputs (both written by check_libribrain.py):
  $SYNAPTEXT_DATA/libribrain_check.tsv                      per-file results against pnpl/LibriBrain@5a7c332
  $SYNAPTEXT_DATA/.cache/libribrain/hf_pnpl_LibriBrain_<rev>.json   the HF listing (`?blobs=true`) at that revision

What it does, never writing inside the other project's copy:
  1. every needed file whose check status is `ok` (size and sha256 / git blob sha1 matched) becomes an absolute
     symlink $SYNAPTEXT_DATA/libribrain/<path> -> <copy data root>/<path>;
  2. every needed file the check found `missing` (the 4 metadata files) is downloaded from HF at the pinned revision
     into our tree, and verified against the listing: size, plus lfs.sha256 for LFS files or the git blob sha1
     (sha1 of "blob <size>\\0" + content) otherwise. A mismatch is fatal and nothing is left at the final name;
  3. $SYNAPTEXT_DATA/libribrain/serialized/SherlockN -> ../SherlockN for every task directory, the layout the MEG-XL
     loader (brainstorm/data/libribrain_dataset.py) expects; the pnpl loader uses the HF layout directly;
  4. re-stats every needed file through the tree and compares count and bytes per kind with the listing.
Writes $SYNAPTEXT_DATA/libribrain_tree.tsv (kind, path, how, bytes, hash_type, hash) and prints a summary.
Idempotent: existing correct links and verified files are kept; a link pointing elsewhere is an error.

Usage (shared server): source env.sh; $SYNAPTEXT_ROOT/envs/core/bin/python -I families/listening_meg/build_libribrain_tree.py
Afterwards `synaptext fetch libribrain --verify-only` writes the canonical manifest the `synaptext run` data gate reads.
"""
import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
import urllib.request

REPO = "pnpl/LibriBrain"
REVISION = "5a7c332b34fc7be329c4df3e527a41f67bfd878f"
KINDS = [("h5", re.compile(r"^Sherlock[1-7]/derivatives/serialised/[^/]+\.h5$")),
         ("events", re.compile(r"^Sherlock[1-7]/derivatives/events/[^/]+_events\.tsv$")),
         ("metadata", re.compile(r"^metadata/.+"))]


def kind_of(name):
    for k, rx in KINDS:
        if rx.match(name):
            return k
    return None


def safe_rel(p):
    parts = p.split("/")
    if not p or p.startswith("/") or any(s in ("", ".", "..") for s in parts):
        raise SystemExit(f"unsafe path {p!r}")
    return p


def hash_bytes(algo, data):
    if algo == "sha256":
        return hashlib.sha256(data).hexdigest()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch_hf(name, endpoints):
    last = None
    for ep in endpoints:
        url = f"{ep.rstrip('/')}/datasets/{REPO}/resolve/{REVISION}/{name}"
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Synaptext/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read(), ep
            except Exception as e:  # noqa: BLE001 - retry, then the next endpoint
                last = e
                print(f"  {name} via {ep} attempt {attempt + 1}: {e}", file=sys.stderr)
                time.sleep(3 * (attempt + 1))
    raise SystemExit(f"could not download {name}: {last}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", help="default $SYNAPTEXT_DATA/libribrain_check.tsv")
    ap.add_argument("--tree", help="default $SYNAPTEXT_DATA/libribrain")
    args = ap.parse_args()
    bench = os.environ.get("SYNAPTEXT_DATA") or sys.exit("SYNAPTEXT_DATA not set: source env.sh first")
    check = args.check or os.path.join(bench, "libribrain_check.tsv")
    tree = os.path.abspath(args.tree or os.path.join(bench, "libribrain"))
    listing_path = os.path.join(bench, ".cache", "libribrain", f"hf_{REPO.replace('/', '_')}_{REVISION}.json")
    listing = json.load(open(listing_path))
    if listing.get("sha") != REVISION:
        sys.exit(f"{listing_path} is for {listing.get('sha')}, not {REVISION}")
    sib = {s["rfilename"]: s for s in listing["siblings"]}
    needed = {n: kind_of(n) for n in sib if kind_of(n)}

    rows = [line.rstrip("\n").split("\t") for line in open(check)]
    head, rows = rows[0], rows[1:]
    col = {c: i for i, c in enumerate(head)}
    summary = {r[col["path"]]: r[col["status"]] for r in rows if r[col["kind"]] == "summary"}
    if not summary.get("reference", "").endswith(REVISION):
        sys.exit(f"{check} was not made against {REPO}@{REVISION}")
    m = re.match(r"data root (\S+);", next(r[col["note"]] for r in rows
                                            if r[col["kind"]] == "summary" and r[col["path"]] == "copy"))
    root = m.group(1) if m else sys.exit("cannot find the copy's data root in the check TSV")
    if os.path.commonpath([os.path.realpath(root), os.path.realpath(bench)]) == os.path.realpath(bench):
        sys.exit("the copy must not live inside SYNAPTEXT_DATA")
    status = {r[col["path"]]: r[col["status"]] for r in rows if r[col["kind"]] == "needed"}
    if set(status) != set(needed):
        sys.exit(f"check TSV covers {len(status)} needed files, the listing has {len(needed)}")
    bad = {n: s for n, s in status.items() if s not in ("ok", "missing")}
    if bad:
        sys.exit(f"files the check did not verify: {dict(list(bad.items())[:5])}")

    endpoints = list(dict.fromkeys([os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "https://hf-mirror.com"]))
    out, counts = [], collections.Counter()
    os.makedirs(tree, exist_ok=True)
    for n in sorted(needed):
        safe_rel(n)
        s, k = sib[n], needed[n]
        dst = os.path.join(tree, n)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        lfs = s.get("lfs")
        algo, exp = ("sha256", lfs["sha256"]) if lfs else ("gitsha1", s["blobId"])
        if status[n] == "ok":
            src = os.path.join(root, n)
            if os.path.islink(dst):
                if os.readlink(dst) != src:
                    sys.exit(f"{dst} already links to {os.readlink(dst)}, not {src}")
            elif os.path.lexists(dst):
                sys.exit(f"{dst} exists and is not our link")
            else:
                os.symlink(src, dst)
            how = "link (verified by check_libribrain.py)"
        else:  # missing in the copy: fetch from HF into our tree
            have_ok = (os.path.isfile(dst) and not os.path.islink(dst) and os.path.getsize(dst) == s["size"]
                       and hash_bytes(algo, open(dst, "rb").read()) == exp)
            if not have_ok:
                data, ep = fetch_hf(n, endpoints)
                if len(data) != s["size"] or hash_bytes(algo, data) != exp:
                    sys.exit(f"{n}: downloaded {len(data)} bytes, hash {hash_bytes(algo, data)}; "
                             f"want {s['size']} bytes, {algo} {exp}")
                with open(dst + ".tmp", "wb") as fh:
                    fh.write(data)
                os.replace(dst + ".tmp", dst)
                print(f"fetched {n} ({len(data)} bytes, {algo} ok) via {ep}")
            how = f"downloaded from HF @{REVISION[:7]}, {algo} verified"
        out.append((k, n, how, s["size"], algo, exp))

    tasks = sorted(d for d in os.listdir(tree) if re.fullmatch(r"Sherlock\d+", d))
    os.makedirs(os.path.join(tree, "serialized"), exist_ok=True)
    for t in tasks:
        link = os.path.join(tree, "serialized", t)
        if os.path.islink(link):
            if os.readlink(link) != os.path.join("..", t):
                sys.exit(f"{link} links to {os.readlink(link)}")
        elif os.path.lexists(link):
            sys.exit(f"{link} exists and is not our link")
        else:
            os.symlink(os.path.join("..", t), link)

    # Final check through the tree: every needed file resolves, with the listed size.
    problems = []
    for k, n, how, size, algo, exp in out:
        p = os.path.join(tree, n)
        actual = os.path.getsize(p) if os.path.isfile(p) else None
        if actual != size:
            problems.append(f"{n}: {actual} bytes, want {size}")
        counts[(k, "files")] += 1
        counts[(k, "bytes")] += actual or 0
        q = os.path.join(tree, "serialized", n)
        if k == "h5" and not os.path.isfile(q):
            problems.append(f"serialized/{n} does not resolve")
    with open(os.path.join(bench, "libribrain_tree.tsv.tmp"), "w") as fh:
        fh.write("kind\tpath\thow\tbytes\thash_type\thash\n")
        for r in out:
            fh.write("\t".join(map(str, r)) + "\n")
    os.replace(os.path.join(bench, "libribrain_tree.tsv.tmp"), os.path.join(bench, "libribrain_tree.tsv"))
    for k, _ in KINDS:
        exp_n = sum(1 for n in needed if needed[n] == k)
        exp_b = sum(sib[n]["size"] for n in needed if needed[n] == k)
        print(f"{k}: {counts[(k, 'files')]}/{exp_n} files, {counts[(k, 'bytes')]}/{exp_b} bytes")
    print(f"serialized/ links: {', '.join(tasks)}")
    print(f"tree {tree}; report {os.path.join(bench, 'libribrain_tree.tsv')}")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems[:20]))
        return 1
    print(f"complete: {len(out)} needed files resolve with the sizes of {REPO}@{REVISION[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
