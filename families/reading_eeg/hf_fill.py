#!/usr/bin/env python
"""Fill ZuCo files from a Hugging Face mirror of the OSF project, checked against the OSF hashes.

From the retired shared server, OSF gave about 12-35 KiB/s per connection and hf-mirror.com about 180 KiB/s. Two
public HF datasets mirror the OSF projects file for file (usst-ziyi/ZuCo1.0, usst-ziyi/ZuCo2.0). This script
uses one only for files whose OSF sha256 and size equal the mirror's LFS sha256 and size (checked against
the OSF API listing before any download). After download, each file must also match the OSF md5 that
download.sh checks. Only then does it move to the path download.sh uses.

Run download.sh <corpus> afterwards. It checks every md5 again, fetches anything still missing from OSF
(the task_materials CSVs are not on the mirror) and writes the manifest.

Provenance: OSF stays the canonical source; the manifests keep the OSF URLs. Each file taken from the mirror gets a
row in <dest>/hf_mirror_<corpus>.tsv (path, size, OSF md5 and sha256, OSF URL, mirror URL, UTC time, how). Files
fetched before that record existed are backfilled with --from-log <fill log>: a file is recorded only if its "ok"
line is in the log and its md5 on disk still equals OSF's.

Usage (core env, nice 10):
  python families/reading_eeg/hf_fill.py zuco1 --jobs 16
  python families/reading_eeg/hf_fill.py zuco2 --jobs 12
  python families/reading_eeg/hf_fill.py zuco1 --from-log runs/_downloads/zuco1_hf.log   # backfill the record
"""
import argparse
import concurrent.futures as cf
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request

CORPORA = {
    # corpus: (OSF node, mirror repo, {OSF folder id: (dest subdir, mirror folder)}, listing file)
    "zuco1": ("q3zws", "usst-ziyi/ZuCo1.0", {
        "5b4eee366d4eb300106ec69c": ("ZuCo1/task1-SR/Matlab_files", "task1-SR/Matlab files"),
        "5b4eee6d33f0b9000cba7151": ("ZuCo1/task2-NR/Matlab_files", "task2-NR/Matlab files"),
        "5b4eee966d4eb300106ec71c": ("ZuCo1/task3-TSR/Matlab_files", "task3-TSR/Matlab files"),
    }),
    "zuco2": ("2urht", "usst-ziyi/ZuCo2.0", {
        "5ddea2baab905e0009e77b0d": ("ZuCo2/task1-NR/Matlab_files", "task1-NR/Matlab files"),
        "5ddea32684c479000b6fd31a": ("ZuCo2/task2-TSR/Matlab_files", "task2-TSR/Matlab files"),
    }),
}
# lib/workspace.sh sets ZUCO_HF_MIRROR (huggingface.co unless a site profile says otherwise)
MIRROR = os.environ.get("ZUCO_HF_MIRROR", "https://hf-mirror.com")
FLOOR_GIB = 150
PROV_COLS = ("path", "bytes", "md5", "sha256", "osf_url", "mirror_url", "recorded_utc", "how")


def get_json(url, tries=5):
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - network errors of any kind are retried
            if t == tries - 1:
                raise
            print(f"retry {url}: {e}", flush=True)
            time.sleep(10 * (t + 1))


def osf_files(node, folder):
    url = f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/{folder}/?page%5Bsize%5D=100"
    out = []
    while url:
        d = get_json(url)
        for x in d["data"]:
            a = x["attributes"]
            if a["kind"] == "file":
                h = a["extra"]["hashes"]
                out.append({"name": a["name"], "size": a["size"], "md5": h["md5"], "sha256": h["sha256"],
                            "osf_url": (x.get("links") or {}).get("download", "")})
        url = d["links"].get("next")
    return out


def mirror_tree(repo):
    t = get_json(f"{MIRROR}/api/datasets/{repo}/tree/main?recursive=true")
    return {x["path"]: x for x in t if x.get("type") == "file"}


def plan(corpus, dest):
    node, repo, folders = CORPORA[corpus]
    tree = mirror_tree(repo)
    todo, skipped = [], []
    for fid, (sub, mfolder) in folders.items():
        for f in osf_files(node, fid):
            m = tree.get(f"{mfolder}/{f['name']}")
            rel = f"{sub}/{f['name']}"
            if m is None or m.get("size") != f["size"] or (m.get("lfs") or {}).get("oid") != f["sha256"]:
                skipped.append({"rel": rel, "why": "mirror copy missing or not identical to OSF (sha256/size)"})
                continue
            url = f"{MIRROR}/datasets/{repo}/resolve/main/" + urllib.parse.quote(f"{mfolder}/{f['name']}")
            todo.append({**f, "rel": rel, "url": url, "out": os.path.join(dest, rel)})
    return todo, skipped


def provenance_path(dest, corpus):
    return os.path.join(dest, f"hf_mirror_{corpus}.tsv")


def recorded(path):
    """Paths already in a provenance file."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.split("\t", 1)[0] for line in f.read().splitlines()[1:] if line}


def record(path, f, how):
    """Append one provenance row for file f (a plan entry) unless its path is already there."""
    if f["rel"] in recorded(path):
        return False
    new = not os.path.exists(path)
    row = {"path": f["rel"], "bytes": str(f["size"]), "md5": f["md5"], "sha256": f["sha256"],
           "osf_url": f.get("osf_url", ""), "mirror_url": f["url"],
           "recorded_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "how": how}
    with open(path, "a") as w:
        if new:
            w.write("\t".join(PROV_COLS) + "\n")
        w.write("\t".join(row[c] for c in PROV_COLS) + "\n")
    return True


def ok_lines(text):
    """Paths of the files a fill log reports as joined and md5-checked ("  ok <path> [...]")."""
    return {m.group(1) for m in re.finditer(r"^  ok (\S+) \[", text, flags=re.M)}


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def free_gib(path):
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2 ** 30


def fetch_part(url, start, end, part, tries=30):
    """Bytes start..end (inclusive) into part; kept only from a 206 answer of the right length."""
    want = end - start + 1
    if os.path.exists(part) and os.path.getsize(part) == want:
        return
    for t in range(1, tries + 1):
        r = subprocess.run(["curl", "-sSL", "--fail", "--connect-timeout", "30", "--speed-limit", "10000",
                            "--speed-time", "120", "-r", f"{start}-{end}", "-o", part + ".tmp",
                            "-w", "%{http_code}", url], capture_output=True, text=True)
        size = os.path.getsize(part + ".tmp") if os.path.exists(part + ".tmp") else 0
        if r.returncode == 0 and r.stdout.strip() == "206" and size == want:
            os.replace(part + ".tmp", part)
            return
        print(f"retry {t} {os.path.basename(part)} (curl {r.returncode}, http {r.stdout.strip()}, {size}/{want} bytes)"
              f" {r.stderr.strip()[:120]}", flush=True)
        time.sleep(min(300, 10 * t))
    raise RuntimeError(f"part {part} failed after {tries} tries")


def done_ok(f, md5_cache):
    out = f["out"]
    if not os.path.exists(out) or os.path.getsize(out) != f["size"]:
        return False
    key = (out, os.path.getmtime(out))
    if key not in md5_cache:
        md5_cache[key] = md5sum(out)
    return md5_cache[key] == f["md5"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=sorted(CORPORA))
    ap.add_argument("--dest", default=os.path.join(os.environ.get("SYNAPTEXT_DATA") or os.path.expanduser("~/.synaptext/datasets"), "zuco"))
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--part-mb", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-log", default=None, help="backfill the provenance record from an earlier fill log")
    args = ap.parse_args()
    t0 = time.time()
    todo, skipped = plan(args.corpus, args.dest)
    for s in skipped:
        print(f"not from the mirror: {s['rel']} ({s['why']})", flush=True)
    md5_cache = {}
    prov = provenance_path(args.dest, args.corpus)
    if args.from_log:
        with open(args.from_log) as fh:
            fetched = ok_lines(fh.read())
        n = sum(record(prov, f, f"backfilled from {os.path.basename(args.from_log)}")
                for f in todo if f["rel"] in fetched and done_ok(f, md5_cache))
        print(f"{args.corpus}: {n} rows added to {prov} ({len(fetched)} files in the log)", flush=True)
        return
    need = [f for f in todo if not done_ok(f, md5_cache)]
    print(f"{args.corpus}: {len(todo)} files identical on the mirror, {len(need)} still needed, "
          f"{sum(f['size'] for f in need) / 1e9:.2f} GB; {free_gib(args.dest):.0f} GiB free", flush=True)
    if args.dry_run or not need:
        return
    floor = float(os.environ.get("SYNAPTEXT_MIN_FREE_GB") or FLOOR_GIB)   # families/lib/workspace.sh; the shared server: 150
    if free_gib(args.dest) - sum(f["size"] for f in need) / 2 ** 30 < floor:
        sys.exit(f"refusing: the files would take {args.dest} below the {floor:g} GiB floor (SYNAPTEXT_MIN_FREE_GB)")
    psize = args.part_mb << 20
    stage = os.path.join(args.dest, ".hf_parts")
    jobs = []
    for f in need:
        d = os.path.join(stage, f["rel"])
        os.makedirs(d, exist_ok=True)
        for i, start in enumerate(range(0, f["size"], psize)):
            jobs.append((f, i, start, min(f["size"], start + psize) - 1, os.path.join(d, f"{i:05d}")))
    print(f"{len(jobs)} parts of up to {args.part_mb} MiB, {args.jobs} at a time", flush=True)
    left = {f["rel"]: sum(1 for j in jobs if j[0] is f) for f in need}
    failed = []
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        futs = {ex.submit(fetch_part, f["url"], a, b, p): f for f, i, a, b, p in jobs}
        for fut in cf.as_completed(futs):
            f = futs[fut]
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                failed.append(f["rel"])
                print(f"FAILED {f['rel']}: {e}", flush=True)
                continue
            left[f["rel"]] -= 1
            if left[f["rel"]] == 0:
                try:
                    assemble(f, os.path.join(stage, f["rel"]))
                except (RuntimeError, OSError) as e:  # one bad file must not stop the other files
                    failed.append(f["rel"])
                    print(f"FAILED {e}", flush=True)
                    continue
                record(prov, f, "fetched")
                print(f"  ok {f['rel']} [{time.time() - t0:.0f}s, {free_gib(args.dest):.0f} GiB free]", flush=True)
    if not failed:
        shutil.rmtree(stage, ignore_errors=True)
    print(f"{args.corpus}: done in {time.time() - t0:.0f}s; failed: {sorted(set(failed)) or 'none'}", flush=True)
    sys.exit(1 if failed else 0)


def assemble(f, d):
    """Join the numbered parts in d into f["out"] (creating its directory), kept only if size and md5 match OSF."""
    parts = sorted(p for p in os.listdir(d) if p.isdigit())  # never a curl leftover such as 00003.tmp
    os.makedirs(os.path.dirname(f["out"]), exist_ok=True)  # the first file of a task folder no OSF run created
    tmp = f["out"] + ".hfjoin"
    with open(tmp, "wb") as w:
        for p in parts:
            with open(os.path.join(d, p), "rb") as r:
                shutil.copyfileobj(r, w, 1 << 24)
    if os.path.getsize(tmp) != f["size"] or md5sum(tmp) != f["md5"]:
        os.remove(tmp)
        shutil.rmtree(d, ignore_errors=True)
        raise RuntimeError(f"{f['rel']}: joined file does not match the OSF size/md5; parts deleted")
    os.replace(tmp, f["out"])
    shutil.rmtree(f["out"] + ".segs", ignore_errors=True)  # download.sh's partial OSF segments, now unneeded
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
