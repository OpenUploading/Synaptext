"""Fetch files of a Hugging Face model repo at a pinned revision into an HF hub cache, with aria2c or curl.

    $SYNAPTEXT_ROOT/envs/core/bin/python -I families/listening_meg/hf_fetch.py REPO REVISION FILE [FILE ...] [--cache-as NAME] [--repo-type dataset]

Why not huggingface_hub: through hf-mirror.com from the retired shared server it downloaded on one connection with
10 s API timeouts, and on 2026-12-04 the wav2vec weights stalled at 402 of 1,270 MB. This writes the layout
`from_pretrained` reads offline (HF_HUB_OFFLINE=1):
    $HF_HOME/hub/models--<NAME>/blobs/<etag>
    $HF_HOME/hub/models--<NAME>/snapshots/<REVISION>/<FILE> -> ../../blobs/<etag>
    $HF_HOME/hub/models--<NAME>/refs/main                    (= REVISION)
(datasets--<NAME> with --repo-type dataset).
Every file is checked against what the hub reports for that revision (x-linked-etag, x-linked-size): the sha256 of
LFS files, the git blob sha1 of small files. A file already in the cache with the right hash is skipped.
--cache-as stores the repo under another id, e.g. google-t5/t5-large as t5-large, the id upstream code passes to
from_pretrained. Env: HF_ENDPOINT (default https://huggingface.co; https://hf-mirror.com with families/sites/cn-mirrors.sh),
HF_HOME (default $SYNAPTEXT_ROOT/cache/hf). Standard library only; downloads with aria2c (8 connections) when it is on
PATH, else with curl (one connection, resumed).
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

EP = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def resolve_url(repo, rev, path, repo_type="model"):
    return f"{EP}/{'datasets/' if repo_type == 'dataset' else ''}{repo}/resolve/{rev}/{path}"


def head(repo, rev, path, repo_type="model"):
    """(etag, size) the hub reports for repo@rev:path, from the resolve endpoint's headers (no redirect followed)."""
    url = resolve_url(repo, rev, path, repo_type)
    opener = urllib.request.build_opener(_NoRedirect)
    for attempt in range(6):
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "bench-hf-fetch"})
        try:
            r = opener.open(req, timeout=60)
            hdr = r.headers
        except urllib.error.HTTPError as e:  # 3xx arrive here because redirects are not followed
            if e.code >= 400:
                raise SystemExit(f"{url}: HTTP {e.code}")
            hdr = e.headers
        except OSError as e:
            print(f"HEAD retry {attempt + 1}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
            continue
        commit = hdr.get("x-repo-commit")
        if commit and commit != rev:
            raise SystemExit(f"{url}: the hub answered for commit {commit}, not {rev}")
        etag = (hdr.get("x-linked-etag") or hdr.get("etag") or "").replace("W/", "").strip('"')
        size = hdr.get("x-linked-size") or hdr.get("content-length")
        if len(etag) not in (40, 64) or size is None:
            raise SystemExit(f"{url}: no usable etag/size in the headers ({etag!r}, {size!r})")
        return etag, int(size)
    raise SystemExit(f"{url}: HEAD failed")


def digest(path, etag):
    """sha256 for LFS etags (64 hex), git blob sha1 for small files (40 hex)."""
    if len(etag) == 64:
        h = hashlib.sha256()
    else:
        h = hashlib.sha1()
        h.update(b"blob %d\0" % os.path.getsize(path))
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, part):
    """One download attempt of url into part, resuming what is there: aria2c with 8 connections, else curl."""
    if shutil.which("aria2c"):
        return subprocess.call(["aria2c", "-q", "-c", "-x", "8", "-s", "8", "-k", "8M", "--file-allocation=none",
                                "--connect-timeout=30", "--timeout=60", "--max-tries=20", "--retry-wait=5",
                                "--lowest-speed-limit=5K", "-d", os.path.dirname(part),
                                "-o", os.path.basename(part), url])
    return subprocess.call(["curl", "-sSL", "--fail", "--retry", "5", "--connect-timeout", "30", "--speed-limit", "5000",
                            "--speed-time", "120", "-C", "-", "-o", part, url])


def fetch(repo, rev, path, root, repo_type="model"):
    """Download repo@rev:path into the cache at root (if not there with the right hash); return the snapshot path."""
    etag, size = head(repo, rev, path, repo_type)
    blob = os.path.join(root, "blobs", etag)
    link = os.path.join(root, "snapshots", rev, path)
    os.makedirs(os.path.dirname(blob), exist_ok=True)
    os.makedirs(os.path.dirname(link), exist_ok=True)
    if not (os.path.exists(blob) and os.path.getsize(blob) == size and digest(blob, etag) == etag):
        part = blob + ".incomplete"
        url = resolve_url(repo, rev, path, repo_type)
        for attempt in range(10):
            if os.path.exists(part) and os.path.getsize(part) == size and not os.path.exists(part + ".aria2"):
                break  # complete from an earlier attempt (curl would answer a range past the end with an error)
            rc = download(url, part)
            if rc == 0 and os.path.getsize(part) == size and not os.path.exists(part + ".aria2"):
                break
            print(f"{path}: download rc {rc}, retry {attempt + 1}", flush=True)
            time.sleep(5)
        else:
            raise SystemExit(f"{path}: download failed")
        got = digest(part, etag)
        if got != etag:
            os.remove(part)
            raise SystemExit(f"{path}: hash {got} != {etag} reported by the hub; removed")
        os.replace(part, blob)
    target = os.path.relpath(blob, os.path.dirname(link))
    if not (os.path.islink(link) and os.readlink(link) == target):  # the cache is shared: never churn a correct link
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(target, link)
    print(f"ok {repo}@{rev[:7]} {path}: {size} B, {'sha256' if len(etag) == 64 else 'git-sha1'} {etag}", flush=True)
    return link


def cache_root(repo, repo_type="model", cache_as=None):
    home = os.environ.get("HF_HOME") or os.path.join(os.environ["SYNAPTEXT_ROOT"], "cache", "hf")
    kind = "datasets--" if repo_type == "dataset" else "models--"
    return os.path.join(home, "hub", kind + (cache_as or repo).replace("/", "--"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("revision")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--cache-as", help="repo id to store under (default: REPO)")
    ap.add_argument("--repo-type", choices=["model", "dataset"], default="model")
    a = ap.parse_args(argv)
    if len(a.revision) != 40:
        raise SystemExit("REVISION must be a full 40-character commit sha")
    root = cache_root(a.repo, a.repo_type, a.cache_as)
    for f in a.files:
        fetch(a.repo, a.revision, f, root, a.repo_type)
    os.makedirs(os.path.join(root, "refs"), exist_ok=True)
    with open(os.path.join(root, "refs", "main"), "w") as fh:
        fh.write(a.revision)


if __name__ == "__main__":
    sys.exit(main())
