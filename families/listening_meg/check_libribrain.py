#!/usr/bin/env python3
"""Read-only check of an existing LibriBrain copy against the HF dataset pnpl/LibriBrain at a pinned revision.

Our runs need, from pnpl/LibriBrain (the original 52 h release, not LibriBrain2):
  Sherlock{1..7}/derivatives/serialised/*.h5          (all sub-0 runs at the revision)
  Sherlock{1..7}/derivatives/events/*_events.tsv
  metadata/*
The expected size and hash of every file come from the HF API (`?blobs=true`): lfs.sha256 for LFS files, the git
blob id (sha1 of "blob <size>\\0" + content) otherwise. The copy is never written to: files are opened read-only,
nothing is created, moved or chmod-ed inside it. Hashes are cached under $SYNAPTEXT_DATA/.cache/libribrain/ so a later
run only hashes new or changed files.

Writes $SYNAPTEXT_DATA/libribrain_check.tsv with columns
  kind  path  status  expected_bytes  actual_bytes  expected_hash  actual_hash  hash_type  note
kind is summary | needed | extra | workspace. With --link and a complete, verified needed set it creates the
symlink $SYNAPTEXT_DATA/libribrain -> <copy data root>.

Usage: nice -n 19 ionice -c3 $SYNAPTEXT_ROOT/envs/core/bin/python -I families/listening_meg/check_libribrain.py --copy DIR [--link]
Options: --copy DIR (required: the existing copy to check), --sha256 all|sample|none, --sample N.
HF endpoint: $HF_ENDPOINT, else huggingface.co, falling back to hf-mirror.com.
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
NEEDED = [("h5", re.compile(r"^Sherlock[1-7]/derivatives/serialised/[^/]+\.h5$")),
          ("events", re.compile(r"^Sherlock[1-7]/derivatives/events/[^/]+_events\.tsv$")),
          ("metadata", re.compile(r"^metadata/.+"))]


def fetch_listing(cache_dir, revision):
    path = os.path.join(cache_dir, f"hf_{REPO.replace('/', '_')}_{revision}.json")
    if os.path.exists(path):
        return json.load(open(path)), path
    endpoints = [os.environ.get("HF_ENDPOINT", "https://huggingface.co"), "https://hf-mirror.com"]
    last = None
    for ep in dict.fromkeys(endpoints):
        url = f"{ep.rstrip('/')}/api/datasets/{REPO}/revision/{revision}?blobs=true"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=120) as r:
                    d = json.load(r)
                if d.get("sha") != revision:
                    raise ValueError(f"API returned sha {d.get('sha')}, wanted {revision}")
                d["_endpoint"] = ep
                with open(path + ".tmp", "w") as fh:
                    json.dump(d, fh)
                os.replace(path + ".tmp", path)
                return d, path
            except Exception as e:  # noqa: BLE001 - report and try again / next endpoint
                last = e
                print(f"listing {ep} attempt {attempt + 1}: {e}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
    raise SystemExit(f"could not list {REPO}@{revision}: {last}")


class HashCache:
    def __init__(self, path):
        self.path, self.d = path, {}
        if os.path.exists(path):
            for line in open(path):
                algo, p, size, mtime, h = line.rstrip("\n").split("\t")
                self.d[(algo, p, int(size), int(mtime))] = h

    def get(self, algo, p, size):
        st = os.stat(p)
        key = (algo, p, st.st_size, st.st_mtime_ns)
        if key not in self.d:
            self.d[key] = hash_file(algo, p, size)
            with open(self.path, "a") as fh:
                fh.write("\t".join(map(str, key + (self.d[key],))) + "\n")
        return self.d[key]


def hash_file(algo, p, size):
    h = hashlib.sha256() if algo == "sha256" else hashlib.sha1(b"blob %d\0" % size)
    fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOATIME", 0))  # read-only, no atime update
    try:
        off = 0
        while True:
            b = os.read(fd, 16 << 20)
            if not b:
                break
            h.update(b)
            off += len(b)
            if hasattr(os, "posix_fadvise") and off % (256 << 20) < (16 << 20):
                os.posix_fadvise(fd, 0, off, os.POSIX_FADV_DONTNEED)  # do not crowd others out of the page cache
    finally:
        os.close(fd)
    return h.hexdigest()


def find_root(copy, needed_paths):
    """Directory under the copy (depth <= 2) whose relative paths match the most needed files."""
    best, best_n = copy, -1
    cands = [copy]
    for a in sorted(os.listdir(copy)):
        pa = os.path.join(copy, a)
        if os.path.isdir(pa) and not os.path.islink(pa):
            cands.append(pa)
            cands += [os.path.join(pa, b) for b in sorted(os.listdir(pa))
                      if os.path.isdir(os.path.join(pa, b)) and not os.path.islink(os.path.join(pa, b))]
    for c in cands:
        n = sum(os.path.isfile(os.path.join(c, p)) for p in needed_paths[:200])
        if n > best_n:
            best, best_n = c, n
    return best


def walk_files(top):
    for dp, dns, fns in os.walk(top, followlinks=False):
        for f in fns:
            p = os.path.join(dp, f)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            yield p, st.st_size, os.path.islink(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copy", required=True, help="the existing LibriBrain copy to check (read only)")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--sha256", choices=["all", "sample", "none"], default="all")
    ap.add_argument("--sample", type=int, default=10, help="number of H5 files to hash with --sha256 sample")
    ap.add_argument("--link", action="store_true", help="create $SYNAPTEXT_DATA/libribrain if the needed set is complete")
    args = ap.parse_args()
    bench = os.environ.get("SYNAPTEXT_DATA") or sys.exit("SYNAPTEXT_DATA not set: source env.sh first")
    copy = os.path.realpath(args.copy)
    if os.path.commonpath([copy, os.path.realpath(bench)]) == os.path.realpath(bench):
        sys.exit("the copy must not live inside SYNAPTEXT_DATA")
    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass
    cache_dir = os.path.join(bench, ".cache", "libribrain")
    os.makedirs(cache_dir, exist_ok=True)
    listing, listing_path = fetch_listing(cache_dir, args.revision)
    sib = {s["rfilename"]: s for s in listing["siblings"]}
    needed = {}
    for name, s in sib.items():
        for kind, rx in NEEDED:
            if rx.match(name):
                needed[name] = (kind, s)
    names = sorted(needed)
    root = find_root(copy, names)
    hc = HashCache(os.path.join(cache_dir, "hashes.tsv"))

    # The copy's own download manifest, when it has one (provenance only; our hashes are computed from the bytes).
    cm = {}
    for cand in ("downloads.verified-manifest.json",):
        p = os.path.join(copy, cand)
        if os.path.isfile(p):
            try:
                cm = json.load(open(p))
            except ValueError:
                cm = {}

    h5_names = [n for n in names if needed[n][0] == "h5"]
    if args.sha256 == "all":
        to_hash = set(names)
    elif args.sha256 == "sample":
        step = max(1, len(h5_names) // max(1, args.sample))
        to_hash = set(h5_names[::step][:args.sample]) | {n for n in names if needed[n][0] != "h5"}
    else:
        to_hash = {n for n in names if needed[n][0] != "h5"}

    rows, counts, t0 = [], collections.Counter(), time.time()
    for i, n in enumerate(names):
        kind, s = needed[n]
        exp_size = s["size"]
        lfs = s.get("lfs")
        algo, exp_hash = ("sha256", lfs["sha256"]) if lfs else ("gitsha1", s.get("blobId", ""))
        p = os.path.join(root, n)
        alt = os.path.join(root, "serialized", n)
        note = []
        if not os.path.isfile(p) and os.path.isfile(alt):
            p = alt
            note.append("found under serialized/ prefix")
        if n in cm:
            e = cm[n]
            note.append(f"copy manifest: {e.get('repo')}@{str(e.get('revision'))[:7]}"
                        + ("" if e.get("sha256") in (None, exp_hash) else " sha256 DIFFERS from HF"))
        if not os.path.isfile(p):
            status, act_size, act_hash = "missing", "", ""
        else:
            act_size = os.path.getsize(p)
            act_hash = ""
            if act_size != exp_size:
                status = "size_mismatch"
            elif n in to_hash:
                act_hash = hc.get(algo, p, exp_size)
                status = "ok" if act_hash == exp_hash else "hash_mismatch"
            else:
                status = "size_ok_unhashed"
            if os.path.exists(p + ".partial"):
                note.append("stale .partial sibling present")
        counts[(kind, status)] += 1
        rows.append(("needed", n, status, exp_size, act_size, exp_hash, act_hash, algo, "; ".join(note)))
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(names)} checked, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)

    # Everything else under the data root: individual rows, hidden top-level dirs summarised.
    needed_abs = {os.path.join(root, n) for n in names} | {os.path.join(root, "serialized", n) for n in names}
    hidden = collections.defaultdict(lambda: [0, 0])
    extra_bytes = 0
    for p, size, is_link in walk_files(root):
        if p in needed_abs:
            continue
        rel = os.path.relpath(p, root)
        top = rel.split(os.sep)[0]
        if top.startswith("."):
            hidden[top][0] += 1
            hidden[top][1] += size
            continue
        extra_bytes += size
        note = []
        if is_link:
            note.append("symlink")
        if rel.endswith(".partial"):
            note.append("partial download")
        if rel in cm:
            note.append(f"copy manifest: {cm[rel].get('repo')}@{str(cm[rel].get('revision'))[:7]}")
        if rel in sib:
            note.append(f"in {REPO}@{args.revision[:7]} but not needed")
        else:
            note.append(f"not in {REPO}@{args.revision[:7]}")
        rows.append(("extra", rel, "extra", "", size, "", "", "", "; ".join(note)))
    for top, (nf, nb) in sorted(hidden.items()):
        extra_bytes += nb
        rows.append(("extra", top + "/", "extra", "", nb, "", "", "", f"{nf} files (summarised)"))

    # Workspace content of the copy outside the data root (another project's code, envs, caches).
    if root != copy:
        root_top = os.path.relpath(root, copy).split(os.sep)[0]
        for e in sorted(os.listdir(copy)):
            if e == root_top:
                continue
            pe = os.path.join(copy, e)
            if os.path.isdir(pe) and not os.path.islink(pe):
                nf, nb = 0, 0
                for _, size, _ in walk_files(pe):
                    nf, nb = nf + 1, nb + size
                rows.append(("workspace", e + "/", "other", "", nb, "", "", "", f"{nf} files"))
            else:
                rows.append(("workspace", e, "other", "", os.lstat(pe).st_size, "", "", "", ""))

    n_need = len(names)
    n_ok = sum(1 for r in rows if r[0] == "needed" and r[2] == "ok")
    n_size_ok = sum(1 for r in rows if r[0] == "needed" and r[2] in ("ok", "size_ok_unhashed"))
    missing = [r[1] for r in rows if r[0] == "needed" and r[2] == "missing"]
    bad = [r[1] for r in rows if r[0] == "needed" and r[2] in ("size_mismatch", "hash_mismatch")]
    complete = not missing and not bad
    hashed_all = n_ok == n_need
    link_note = "not requested"
    link = os.path.join(bench, "libribrain")
    if args.link:
        if complete and hashed_all:
            if os.path.islink(link) and os.readlink(link) == root:
                link_note = f"exists: {link} -> {root}"
            elif os.path.lexists(link):
                link_note = f"NOT created: {link} already exists and points elsewhere"
            else:
                os.symlink(root, link)
                link_note = f"created: {link} -> {root}"
        else:
            link_note = "NOT created: needed set incomplete or not fully verified"
    layout = (f"data root {root}; HF layout <root>/<Task>/derivatives/... "
              + ("under a raw_data/ prefix" if os.path.basename(root) == "raw_data" else "")
              + "; no serialized/<Task>/ prefix (MEG-XL loader expects one: add symlinks in our own tree)"
              if not os.path.isdir(os.path.join(root, "serialized")) else f"data root {root}; has serialized/")
    summary = [
        ("summary", "reference", f"{REPO}@{args.revision}", "", "", "", "", "",
         f"listing {listing_path} via {listing.get('_endpoint')}; {len(sib)} files at the revision"),
        ("summary", "copy", copy, "", "", "", "", "", layout),
    ]
    for kind, _ in NEEDED:
        tot = sum(1 for n in names if needed[n][0] == kind)
        byt = sum(needed[n][1]["size"] for n in names if needed[n][0] == kind)
        st = ", ".join(f"{s}={c}" for (k, s), c in sorted(counts.items()) if k == kind)
        summary.append(("summary", f"needed_{kind}", st, byt, "", "", "", "", f"{tot} files expected"))
    summary += [
        ("summary", "verdict", "complete" if complete else "INCOMPLETE", "", "", "", "", "",
         f"{n_size_ok}/{n_need} needed present with matching size, {n_ok} hash-verified "
         f"(--sha256 {args.sha256}); missing {len(missing)}: {', '.join(missing[:8])}"
         f"{' ...' if len(missing) > 8 else ''}; mismatched {len(bad)}: {', '.join(bad[:8])}"),
        ("summary", "extra_under_root", "", "", extra_bytes, "", "", "", "files under the data root not in the needed set"),
        ("summary", "symlink", link_note, "", "", "", "", "", ""),
    ]
    out = os.path.join(bench, "libribrain_check.tsv")
    with open(out + ".tmp", "w") as fh:
        fh.write("kind\tpath\tstatus\texpected_bytes\tactual_bytes\texpected_hash\tactual_hash\thash_type\tnote\n")
        for r in summary + rows:
            fh.write("\t".join(str(x).replace("\t", " ") for x in r) + "\n")
    os.replace(out + ".tmp", out)
    for r in summary:
        print("\t".join(str(x) for x in r[1:3]), "|", r[3] or r[4] or "", r[8], sep="\t")
    print(f"report: {out}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
