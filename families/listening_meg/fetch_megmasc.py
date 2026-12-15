#!/usr/bin/env python3
"""Download Gwilliams et al. MEG-MASC from OSF (projects ag3kj, h2tzn, u5327; public, no login; about 107 GB).

Why not `synaptext fetch`: OSF limits every connection from the shared server to about 15-22 KiB/s, and the dataset holds 196 KIT
`.con` files of up to 1 GB. One stream per file would leave a tail of single 1 GB files at ~20 KiB/s (about 15 h
each). This script splits every file into byte ranges (HTTP Range answers 206 on the Oracle Cloud redirect target,
checked 2026-12-04) and keeps `--streams` ranges in flight at all times, in file order, so only a few files are open
at once. After it finishes, `synaptext fetch gwilliams2022 --verify-only` writes the canonical manifest that the
`synaptext run` data gate reads (pipeline/datasets/gwilliams2022.toml lists the same files).

Layout = what brainmagick expects (bm/studies/gwilliams2022.py + bm/studies/download.py::download_osf): the three
projects are merged into one BIDS tree under <study>/download/, and a marker file named after each project id
(`download/ag3kj`, ...) containing "success" tells brainmagick that project is complete, so it never re-downloads.
We write a project's marker only after every file of that project is verified.

Verification: every file is checked against the size, md5 and sha256 that the OSF API lists. A file is written as
`<name>.part` (sparse, ranges land at their offsets; finished ranges are appended to `<name>.part.ranges`) and is
renamed to its final name only after both hashes match. A mismatch moves it to `<name>.bad` and the file is fetched
again on the next start. Verified files are cached in `<dest>/../.megmasc_verified.tsv` (path, size, mtime, sha256),
so a restart does not re-hash them. A complete run writes `<dest>/../MANIFEST.tsv`.

Shared-machine rules (docs/protocol.md §2):
  - disk floor: a file is opened only if free space minus the bytes every open file still has to write stays above
    `--min-free-gib` (default 150); free space is re-checked before every range;
  - `--streams` parallel connections (default 16); a 429 or 503 makes every stream back off (Retry-After if given);
  - stdlib only; run it at nice 10 with the bench core env's python -I, never a shared machine's system
    python3 (it may load another project's code at startup; docs/protocol.md §2).

Usage (SYNAPTEXT_ROOT and SYNAPTEXT_RUNS set, or the default workspace):
  mkdir -p $SYNAPTEXT_RUNS/_downloads
  nohup nice -n 10 $SYNAPTEXT_ROOT/envs/core/bin/python -I families/listening_meg/fetch_megmasc.py \
      > $SYNAPTEXT_RUNS/_downloads/gwilliams2022.log 2>&1 &
  echo $! > $SYNAPTEXT_RUNS/_downloads/gwilliams2022.pid
Options: --dest DIR (default $SYNAPTEXT_DATA/gwilliams2022/download), --streams N, --chunk-mib N, --min-free-gib N,
         --nodes ag3kj h2tzn u5327, --list-only, --verify-only.
Stop with SIGTERM: streams finish their current write and exit; a restart resumes from the recorded ranges.
"""
import argparse
import hashlib
import json
import os
import queue
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request

NODES = ("ag3kj", "h2tzn", "u5327")  # titles: MASC-MEG, MASC-MEG Part 2, MASC-MEG Part 3
OSF_API = "https://api.osf.io/v2"
UA = "Synaptext-fetch/1.0 (python-urllib)"  # files.osf.io refuses aria2's UA with 403
GIB = 1 << 30


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg, flush=True)


def safe_rel(p):
    parts = p.split("/")
    if not p or p.startswith("/") or any(s in ("", ".", "..") for s in parts) or "\\" in p or "\t" in p or "\n" in p:
        raise SystemExit(f"unsafe path in OSF listing: {p!r}")
    return p


def api_get(url, stop):
    for attempt in range(10):
        if stop.is_set():
            raise SystemExit("stopped")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - flaky TLS (resets seen): retry with backoff
            wait = min(300, 10 * 2 ** attempt) if isinstance(e, urllib.error.HTTPError) and e.code == 429 else 5 * (attempt + 1)
            log(f"listing retry {attempt + 1} in {wait}s: {e}")
            time.sleep(wait)
    raise SystemExit(f"OSF listing failed: {url}")


def list_node(node, stop):
    """Every file of the project's osfstorage, recursively: (rel_path, size, md5, sha256, download_url)."""
    out, stack = [], [f"{OSF_API}/nodes/{node}/files/osfstorage/?page%5Bsize%5D=100"]
    while stack:
        url = stack.pop()
        while url:
            d = api_get(url, stop)
            for f in d["data"]:
                a = f["attributes"]
                if a["kind"] == "folder":
                    stack.append(f["relationships"]["files"]["links"]["related"]["href"] + "?page%5Bsize%5D=100")
                    continue
                h = a["extra"]["hashes"]
                if not (h.get("md5") and h.get("sha256") and isinstance(a["size"], int)):
                    raise SystemExit(f"{node}{a['materialized_path']}: OSF lists no size/md5/sha256")
                out.append({"node": node, "path": safe_rel(a["materialized_path"].lstrip("/")), "size": a["size"],
                            "md5": h["md5"], "sha256": h["sha256"], "url": f["links"]["download"]})
            url = d["links"].get("next")
    return out


def free_bytes(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize  # space available to unprivileged users, like bench's disk gate


def hash_file(path):
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(8 << 20)
            if not b:
                break
            md5.update(b)
            sha.update(b)
    return md5.hexdigest(), sha.hexdigest()


class Verified:
    """path -> (size, mtime_ns, sha256) of files already checked; append-only TSV."""

    def __init__(self, path):
        self.path, self.d, self.lock = path, {}, threading.Lock()
        if os.path.exists(path):
            for line in open(path):
                p, size, mtime, sha = line.rstrip("\n").split("\t")
                self.d[p] = (int(size), int(mtime), sha)

    def ok(self, f, full):
        e = self.d.get(f["path"])
        if not e or not os.path.isfile(full):
            return False
        st = os.stat(full)
        return e == (st.st_size, st.st_mtime_ns, f["sha256"]) and st.st_size == f["size"]

    def add(self, f, full):
        st = os.stat(full)
        with self.lock:
            self.d[f["path"]] = (st.st_size, st.st_mtime_ns, f["sha256"])
            with open(self.path, "a") as fh:
                fh.write(f"{f['path']}\t{st.st_size}\t{st.st_mtime_ns}\t{f['sha256']}\n")


class OpenFile:
    """A file being downloaded: its .part, the ranges still to fetch, and the ranges done."""

    def __init__(self, f, full, chunk):
        self.f, self.full, self.part, self.rec = f, full, full + ".part", full + ".part.ranges"
        os.makedirs(os.path.dirname(full), exist_ok=True)
        done = set()
        if os.path.exists(self.part) and os.path.getsize(self.part) == f["size"] and os.path.exists(self.rec):
            for line in open(self.rec):
                a, b = line.split()
                done.add((int(a), int(b)))
        else:
            with open(self.part, "wb") as fh:
                fh.truncate(f["size"])  # sparse: blocks are allocated as ranges land
            open(self.rec, "w").close()
        size = f["size"]
        all_ranges = [(a, min(a + chunk, size)) for a in range(0, size, chunk)] or [(0, 0)]
        self.todo = [r for r in all_ranges if r not in done]
        self.n_left = len(self.todo)
        self.remaining = sum(b - a for a, b in self.todo)
        self.lock = threading.Lock()
        self.failed = False

    def mark_done(self, rng):
        with self.lock:
            with open(self.rec, "a") as fh:
                fh.write(f"{rng[0]} {rng[1]}\n")
            self.n_left -= 1
            return self.n_left == 0


class Fetcher:
    def __init__(self, args, files, dest, verified):
        self.args, self.files, self.dest, self.verified = args, files, dest, verified
        self.chunk = args.chunk_mib << 20
        self.floor = args.min_free_gib * GIB
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.pending = [f for f in files if not verified.ok(f, os.path.join(dest, f["path"]))]
        self.open = []  # OpenFile, in file order
        self.next_file = 0
        self.backoff_until = 0.0
        self.bytes_done = 0
        self.files_ok = len(files) - len(self.pending)
        self.files_bad = []
        self.floor_hit = False

    # ------------------------------------------------------------------ scheduling
    def remaining_open(self):
        return sum(o.remaining for o in self.open)

    def take(self):
        """Next (OpenFile, range) in file order, opening a new file only if the disk floor allows it."""
        with self.lock:
            for o in self.open:
                if o.todo:
                    return o, o.todo.pop(0)
            if self.next_file >= len(self.pending):
                return None
            f = self.pending[self.next_file]
            full = os.path.join(self.dest, f["path"])
            part = full + ".part"
            held = os.stat(part).st_blocks * 512 if os.path.exists(part) else 0  # .part is sparse: count blocks
            need = max(0, f["size"] - held)
            if free_bytes(self.dest) - self.remaining_open() - need < self.floor:
                self.floor_hit = True
                return "floor"
            self.floor_hit = False
            self.next_file += 1
            o = OpenFile(f, full, self.chunk)
            self.open.append(o)
            if not o.todo:  # every range was already recorded: verify now
                return o, None
            return o, o.todo.pop(0)

    # ------------------------------------------------------------------ transfer
    def fetch_range(self, o, rng):
        a, b = rng
        got, attempt = 0, 0
        while got < b - a:
            if self.stop.is_set():
                return False
            wait = self.backoff_until - time.time()
            if wait > 0:
                time.sleep(min(wait, 30))
                continue
            if free_bytes(self.dest) < self.floor:
                log(f"disk floor reached ({free_bytes(self.dest) / GIB:.0f} GiB free < {self.args.min_free_gib}); stopping")
                self.floor_hit = True
                self.stop.set()
                return False
            start = a + got
            req = urllib.request.Request(o.f["url"], headers={"User-Agent": UA, "Range": f"bytes={start}-{b - 1}"})
            try:
                # The OSF link redirects to an Oracle Cloud URL signed for about 60 s, so every attempt re-resolves it.
                with urllib.request.urlopen(req, timeout=self.args.read_timeout) as r:
                    if r.status != 206 and not (r.status == 200 and start == 0 and b == o.f["size"]):
                        raise IOError(f"HTTP {r.status} for a Range request")
                    with open(o.part, "r+b") as fh:
                        fh.seek(start)
                        while got < b - a:
                            if self.stop.is_set():
                                return False
                            buf = r.read(min(1 << 20, b - a - got))
                            if not buf:
                                break
                            fh.write(buf)
                            got += len(buf)
                            with self.lock:
                                self.bytes_done += len(buf)
                                o.remaining -= len(buf)
                if got < b - a:
                    raise IOError(f"short read at {a + got} of range {a}-{b}")
            except Exception as e:  # noqa: BLE001 - retry anything, with backoff; 429/503 pause every stream
                attempt += 1
                code = getattr(e, "code", None)
                if code in (429, 503):
                    ra = e.headers.get("Retry-After") if getattr(e, "headers", None) else None
                    pause = int(ra) if ra and ra.isdigit() else min(600, 30 * 2 ** min(attempt, 4))
                    with self.lock:
                        self.backoff_until = max(self.backoff_until, time.time() + pause)
                    log(f"HTTP {code} on {o.f['path']}: every stream pauses {pause}s")
                    continue
                if code in (403, 404, 410) and attempt >= 6:
                    log(f"giving up on {o.f['path']}: HTTP {code} {attempt} times")
                    o.failed = True
                    return False
                if attempt >= self.args.tries:
                    log(f"giving up on {o.f['path']} range {a}-{b} after {attempt} attempts: {e}")
                    o.failed = True
                    return False
                time.sleep(min(120, 2 ** min(attempt, 6)) + random.random() * 3)
        return True

    def finish(self, o):
        """All ranges written: verify both hashes, then rename to the final name (or to .bad)."""
        md5, sha = hash_file(o.part)
        with self.lock:
            self.open.remove(o)
        if md5 == o.f["md5"] and sha == o.f["sha256"]:
            os.replace(o.part, o.full)
            os.remove(o.rec)
            self.verified.add(o.f, o.full)
            with self.lock:
                self.files_ok += 1
            log(f"ok {o.f['path']} ({o.f['size'] / 1e6:.1f} MB, md5+sha256)")
        else:
            os.replace(o.part, o.full + ".bad")
            os.remove(o.rec)
            log(f"HASH MISMATCH {o.f['path']}: md5 {md5} (want {o.f['md5']}); moved to .bad, refetched next start")
            with self.lock:
                self.files_bad.append(o.f["path"])

    def worker(self):
        while not self.stop.is_set():
            t = self.take()
            if t is None:
                return
            if t == "floor":
                with self.lock:
                    busy = any(o.todo or o.n_left for o in self.open)
                if not busy:
                    log("disk floor: no file can be opened and none is in flight; stopping")
                    self.stop.set()
                    return
                time.sleep(60)
                continue
            o, rng = t
            if rng is None:
                self.finish(o)
                continue
            if self.fetch_range(o, rng):
                if o.mark_done(rng):
                    self.finish(o)
            elif o.failed:
                with self.lock:
                    if o in self.open:
                        self.open.remove(o)  # keep .part and .ranges; the next start resumes it
                    self.files_bad.append(o.f["path"])
            else:
                with self.lock:
                    o.todo.insert(0, rng)  # stopped mid-range: nothing recorded for it

    def progress(self):
        total = sum(f["size"] for f in self.pending)
        last_b, last_t = 0, time.time()
        while not self.stop.wait(self.args.progress_s):
            now = time.time()
            with self.lock:
                b, n_ok, n_open = self.bytes_done, self.files_ok, len(self.open)
            rate = (b - last_b) / max(1e-9, now - last_t)
            eta = (total - b) / rate / 3600 if rate > 0 else float("inf")
            log(f"progress {b / 1e9:.2f}/{total / 1e9:.2f} GB this start, {rate / 1024:.0f} KiB/s, ETA {eta:.1f} h; "
                f"files ok {n_ok}/{len(self.files)}, open {n_open}; free {free_bytes(self.dest) / GIB:.0f} GiB")
            last_b, last_t = b, now

    def run(self):
        threads = [threading.Thread(target=self.worker, daemon=True) for _ in range(self.args.streams)]
        prog = threading.Thread(target=self.progress, daemon=True)
        for t in threads:
            t.start()
        prog.start()
        for t in threads:
            while t.is_alive():
                t.join(timeout=5)
        self.stop.set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    bench = os.environ.get("SYNAPTEXT_DATA")
    ap.add_argument("--dest", default=os.path.join(bench, "gwilliams2022", "download") if bench else None)
    ap.add_argument("--nodes", nargs="+", default=list(NODES))
    ap.add_argument("--streams", type=int, default=16)
    ap.add_argument("--chunk-mib", type=int, default=16)
    ap.add_argument("--min-free-gib", type=int, default=150)
    ap.add_argument("--tries", type=int, default=40, help="attempts per range before the file is left for a restart")
    ap.add_argument("--read-timeout", type=int, default=300)
    ap.add_argument("--progress-s", type=int, default=600)
    ap.add_argument("--include", help="only paths matching this regex (smoke tests); markers need every file")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--verify-only", action="store_true", help="hash files already present; download nothing")
    args = ap.parse_args()
    if not args.dest:
        sys.exit("SYNAPTEXT_DATA not set: source env.sh first, or pass --dest")
    if not 1 <= args.streams <= 32:
        sys.exit("--streams must be 1..32")
    dest = os.path.abspath(args.dest)
    root = os.path.dirname(dest)
    os.makedirs(dest, exist_ok=True)
    stop_list = threading.Event()

    files, seen = [], {}
    for node in args.nodes:
        fs = list_node(node, stop_list)
        log(f"{node}: {len(fs)} files, {sum(f['size'] for f in fs) / 1e9:.2f} GB listed")
        for f in fs:
            if f["path"] in seen:
                sys.exit(f"{f['path']} is in both {seen[f['path']]} and {node}")
            seen[f["path"]] = node
        files += fs
    if args.include:
        rx = re.compile(args.include)
        files = [f for f in files if rx.search(f["path"])]
    with open(os.path.join(root, ".osf_listing.json.tmp"), "w") as fh:
        json.dump({"listed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files}, fh)
    os.replace(os.path.join(root, ".osf_listing.json.tmp"), os.path.join(root, ".osf_listing.json"))
    total = sum(f["size"] for f in files)
    log(f"total {len(files)} files, {total / 1e9:.2f} GB; dest {dest}; free {free_bytes(dest) / GIB:.0f} GiB; "
        f"floor {args.min_free_gib} GiB; {args.streams} streams x {args.chunk_mib} MiB ranges")
    if args.list_only:
        return 0

    verified = Verified(os.path.join(root, ".megmasc_verified.tsv"))
    if args.verify_only:
        n_ok = 0
        for f in files:
            full = os.path.join(dest, f["path"])
            if verified.ok(f, full):
                n_ok += 1
            elif os.path.isfile(full) and os.path.getsize(full) == f["size"]:
                md5, sha = hash_file(full)
                if md5 == f["md5"] and sha == f["sha256"]:
                    verified.add(f, full)
                    n_ok += 1
                else:
                    log(f"HASH MISMATCH {f['path']}")
        log(f"verify-only: {n_ok}/{len(files)} files verified")
    else:
        fx = Fetcher(args, files, dest, verified)
        signal.signal(signal.SIGTERM, lambda *_: (log("SIGTERM: stopping after current writes"), fx.stop.set()))
        log(f"{len(fx.pending)} files to fetch ({sum(f['size'] for f in fx.pending) / 1e9:.2f} GB), "
            f"{fx.files_ok} already verified")
        fx.run()
        if fx.files_bad:
            log(f"{len(fx.files_bad)} files not completed this start (bad hash or gave up): {fx.files_bad[:10]}")

    # Markers and manifest, only for what is verified.
    done_nodes = []
    for node in args.nodes:
        nf = [f for f in files if f["node"] == node]
        if not args.include and all(verified.ok(f, os.path.join(dest, f["path"])) for f in nf):
            with open(os.path.join(dest, node), "w") as fh:
                fh.write("success")  # brainmagick download_osf's marker: skip this project
            done_nodes.append(node)
    n_ok = sum(verified.ok(f, os.path.join(dest, f["path"])) for f in files)
    log(f"verified {n_ok}/{len(files)} files; complete projects: {done_nodes or 'none'}")
    if n_ok == len(files) and not args.include:
        with open(os.path.join(root, "MANIFEST.tsv.tmp"), "w") as fh:
            fh.write("node\tpath\tbytes\tmd5\tsha256\n")
            for f in files:
                fh.write(f"{f['node']}\t{f['path']}\t{f['size']}\t{f['md5']}\t{f['sha256']}\n")
        os.replace(os.path.join(root, "MANIFEST.tsv.tmp"), os.path.join(root, "MANIFEST.tsv"))
        log(f"complete: {len(files)} files, {total / 1e9:.2f} GB, every md5 and sha256 matches; MANIFEST.tsv written")
        return 0
    return 0 if n_ok == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())
