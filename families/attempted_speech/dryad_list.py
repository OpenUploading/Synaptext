#!/usr/bin/env python3
"""List the Dryad files of the two attempted-speech datasets through the anonymous metadata API.

Writes dryad_files.tsv (metadata only: no token, no data). One row per file of the latest
version of each dataset, which is the version the download step fetches. Stdlib only. Run it
with the core env, never a shared machine's system python3, which may load another project's site hook
(docs/protocol.md §2):

    $SYNAPTEXT_ROOT/envs/core/bin/python -I dryad_list.py [--out dryad_files.tsv] [--check-401]

--check-401 also sends one anonymous GET to the download endpoint of the smallest file of each
dataset and prints the HTTP status. It should be 401: downloads need a bearer token, which only
a Dryad account holder can create (SPEC.md section 1). This script never sends credentials.
"""
import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://datadryad.org"
DATASETS = {
    "10.5061/dryad.x69p8czpq": "B2T'24 (Willett 2023)",
    "10.5061/dryad.dncjsxm85": "B2T'25 (Card 2024)",
}
UA = {"User-Agent": "synaptext-metadata/0.1", "Accept": "application/json"}
COLUMNS = ["doi", "version", "file_id", "path", "bytes", "sha256", "download_href"]


def get_json(path):
    req = urllib.request.Request(urllib.parse.urljoin(API, path), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def paged(path, key):
    """Yield embedded items, following _links.next."""
    while path:
        page = get_json(path)
        yield from page.get("_embedded", {}).get(key, [])
        path = page.get("_links", {}).get("next", {}).get("href")


def list_dataset(doi):
    enc = urllib.parse.quote("doi:" + doi, safe="")
    versions = list(paged(f"/api/v2/datasets/{enc}/versions", "stash:versions"))
    latest = max(versions, key=lambda v: v["versionNumber"])
    vpath = latest["_links"]["self"]["href"]
    rows = []
    for f in paged(vpath + "/files", "stash:files"):
        if f.get("digestType", "sha-256").replace("-", "").lower() != "sha256":
            raise SystemExit(f"unexpected digest type {f.get('digestType')} for {f['path']}")
        rows.append({
            "doi": "doi:" + doi,
            "version": latest["versionNumber"],
            "file_id": f["_links"]["self"]["href"].rstrip("/").split("/")[-1],
            "path": f["path"],
            "bytes": f["size"],
            "sha256": f.get("digest", ""),
            "download_href": urllib.parse.urljoin(API, f["_links"]["stash:download"]["href"]),
        })
    meta = {"n_versions": len(versions), "version": latest["versionNumber"],
            "version_id": vpath.rstrip("/").split("/")[-1],
            "publicationDate": latest.get("publicationDate"), "storageSize": latest.get("storageSize")}
    return rows, meta


def anon_status(url):
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read(200).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read(200).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dryad_files.tsv")
    ap.add_argument("--check-401", action="store_true")
    a = ap.parse_args()
    all_rows = []
    for doi, label in DATASETS.items():
        rows, meta = list_dataset(doi)
        total = sum(r["bytes"] for r in rows)
        print(f"{label} doi:{doi}: {meta['n_versions']} versions; latest v{meta['version']} "
              f"(id {meta['version_id']}, {meta['publicationDate']}): {len(rows)} files, "
              f"{total:,} bytes", file=sys.stderr)
        all_rows += rows
        if a.check_401:
            small = min(rows, key=lambda r: r["bytes"])
            code, body = anon_status(small["download_href"])
            print(f"  anonymous GET {small['download_href']} ({small['path']}): HTTP {code} {body!r}",
                  file=sys.stderr)
    with open(a.out, "w") as fh:
        fh.write("\t".join(COLUMNS) + "\n")
        for r in all_rows:
            fh.write("\t".join(str(r[c]) for c in COLUMNS) + "\n")
    print(f"wrote {len(all_rows)} rows to {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
