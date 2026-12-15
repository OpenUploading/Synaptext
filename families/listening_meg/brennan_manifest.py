"""E4.6: the dataset TOML and the provenance table of brainmagick's Brennan 2019 inputs, from NEMAR nm000180.

Deep Blue Data (v1 doi:10.7302/Z29C6VNH, v2 doi:10.7302/746w-g237) answers scripted downloads with a Cloudflare challenge,
so E4.6 reads NEMAR nm000180. This script writes
  pipeline/datasets/brennan2019.toml                   what `synaptext fetch brennan2019` downloads, each file with its
                                                       size and sha256 (git-annex keys for NEMAR's annexed files)
  families/listening_meg/brennan_nemar_provenance.tsv  each file against the Deep Blue v1 and v2 listings
from four inputs, none of them data:
  NEMAR   a clone of github.com/nemarDatasets/nm000180 at NEMAR_COMMIT (git metadata and annex pointers only; run
          `git clone https://github.com/nemarDatasets/nm000180` with GIT_LFS_SKIP_SMUDGE=1, then check out the commit)
  V1, V2  the Deep Blue landing pages as the Internet Archive kept them:
          https://web.archive.org/web/20250206055446id_/https://deepblue.lib.umich.edu/data/concern/data_sets/bg257f92t
          https://web.archive.org/web/20261203072050id_/https://deepblue.lib.umich.edu/data/concern/data_sets/bn999738r
          (file names and sizes rounded by Deep Blue to three significant digits, binary units)
  DB_SHA1 the SHA1 checksums on the Deep Blue v2 file-set pages the Internet Archive kept (2024-03-13 to 2024-07); the
          other file-set pages were not archived.
Usage: python families/listening_meg/brennan_manifest.py NEMAR V1.html V2.html OUT.toml OUT.tsv
"""
import hashlib, html, math, os, re, sys
from pathlib import Path


def listing(page: Path) -> dict:
    """{file name: size as Deep Blue shows it} from a Deep Blue landing page."""
    t = page.read_bytes()
    if t[:2] == b"\x1f\x8b":
        import gzip
        t = gzip.decompress(t)
    t = t.decode("utf-8", "replace")
    txt = re.sub(r"<script.*?</script>|<style.*?</style>", "", t, flags=re.S)
    txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", txt)))
    out = {}
    for m in re.finditer(r"(\S+) (\d{4}-\d\d-\d\d) (\d{4}-\d\d-\d\d) ([\d.]+ (?:Bytes|KB|MB|GB)) Open Access", txt):
        out.setdefault(m.group(1), m.group(4))
    return out


def main():
    nemar, v1page, v2page, out_toml, out_tsv = map(Path, sys.argv[1:6])
    COMMIT = "e37db55b334496f1602489963f94f354012ba580"
    S3 = "https://nemar.s3.us-east-2.amazonaws.com/nm000180/objects/"
    RAW = f"https://raw.githubusercontent.com/nemarDatasets/nm000180/{COMMIT}/"
    KEY = re.compile(r"(SHA256E-s(\d+)--([0-9a-f]{64})(\.[A-Za-z0-9]+)*)$")

    # brainmagick bm/studies/brennan2019.py @ 1aa77d2: the 42 proc files, minus its 9 bad subjects
    proc = sorted(p.name for p in (nemar / "sourcedata/proc").iterdir() if p.name.startswith("S") and p.name.endswith(".mat"))
    assert len(proc) == 42, len(proc)
    bads = {"S24", "S26", "S27", "S30", "S32", "S34", "S35", "S36", "S02"}
    bm_subjects = [p[:-4] for p in proc if p[:-4] not in bads]
    assert len(bm_subjects) == 33
    eeg_dir = lambda s: f"sub-{int(s[1:]):03d}/eeg"
    have = [s for s in bm_subjects if (nemar / eeg_dir(s)).is_dir()]
    missing = [s for s in bm_subjects if s not in have]
    print("brainmagick subjects:", len(bm_subjects), "in NEMAR:", len(have), "missing:", missing, file=sys.stderr)

    def entry(rel):
        p = nemar / rel
        if p.is_symlink():
            m = KEY.search(os.readlink(p)); assert m, rel
            return dict(path=rel, url=S3 + m.group(1), size=int(m.group(2)), sha256=m.group(3), store="annex")
        data = p.read_bytes()
        if data.startswith(b"/annex/objects/"):
            m = KEY.search(data.decode().strip()); assert m, rel
            return dict(path=rel, url=S3 + m.group(1), size=int(m.group(2)), sha256=m.group(3), store="annex")
        return dict(path=rel, url=RAW + rel, size=len(data), sha256=hashlib.sha256(data).hexdigest(), store="git")

    files = [entry("dataset_description.json"), entry("participants.tsv"), entry("sourcedata/README.md")]
    CSV_COMMIT = "1a4c61dea4e5681f673954c6b0ef3c5db3a158ea"
    csv_db = dict(path="AliceChapterOne-EEG.csv", url=f"https://raw.githubusercontent.com/SeanNobel/speech-decoding/{CSV_COMMIT}/data/Brennan2018/AliceChapterOne-EEG.csv",
                  size=284984, sha256="b731132c5b423b5daaecc06b0e0c259d9829f189f0174e4852a753a877e99b48", store="github copy of Deep Blue")
    # Deep Blue v1's proc.zip, which the paper used, from the same GitHub copy (added in review):
    # check_brennan.py compares NEMAR's proc files, which are v2's, with its members. Size from GitHub's contents API at
    # CSV_COMMIT (git blob af9657d556e7980025f621224dbef4ddc76156f5); PROC_V1_SHA256 is the sha256 a node computed of
    # the file whose git blob is that one (smoke nice_energy_8xsrrx6dkh at 2cda844, 2026-12-10).
    PROC_V1_SHA256 = "03ce981edb5742537d1092bf2aee57abcbfc7c56b7bb1eb1c7696fec4f35e307"
    proc_v1 = dict(path="proc.zip", url=f"https://raw.githubusercontent.com/SeanNobel/speech-decoding/{CSV_COMMIT}/data/Brennan2018/proc.zip",
                   size=2938735, sha256=PROC_V1_SHA256 or "-", store="github copy of Deep Blue v1")
    files += [entry(f"sourcedata/proc/{p}") for p in proc]
    files += [entry(f"stimuli/DownTheRabbitHoleFinal_SoundFile{i}.wav") for i in range(1, 13)]
    for s in have:
        for ext in ("vhdr", "eeg", "vmrk"):
            files.append(entry(f"{eeg_dir(s)}/sub-{int(s[1:]):03d}_task-alicelistening_eeg.{ext}"))

    def human(n):  # Hyrax / Rails number_to_human_size: base 1024, 3 significant digits, insignificant zeros stripped
        if n < 1024:
            return f"{n} Bytes"
        e = min(int(math.log(n, 1024)), 4)
        v = n / 1024 ** e
        d = max(0, 3 - len(str(int(v))))
        s = f"{round(v + 1e-12, d):.{d}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return f"{s} {['Bytes', 'KB', 'MB', 'GB', 'TB'][e]}"
    assert human(90898200) == "86.7 MB" and human(1729) == "1.69 KB" and human(1024) == "1 KB"

    v1, v2 = listing(v1page), listing(v2page)
    assert len(v1) == 56 and len(v2) == 156

    rows = []
    def row(f, v1name, v2name, note):
        h = human(f["size"])
        a, b = v1.get(v1name, ""), v2.get(v2name, "")
        rows.append([f["path"], str(f["size"]), f["sha256"], f["store"], h, v1name or "-", a or "-", v2name or "-", b or "-",
                     DB_SHA1.get(v2name, "-"), note(h, a, b)])

    def same(h, x): return "match" if x == h else ("differs" if x else "n/a")
    DB_SHA1 = {  # Deep Blue v2 file-set pages, Internet Archive copies (2024-03-13 to 2024-07): "Checksum <sha1>/SHA1"
        "S12.eeg": "81c26884e35596f1c6b6d680ed65316573d34fc3", "S13.eeg": "95fdf5be89c3f1b23474919cdceeed85183233bc",
        "S21.eeg": "0c7b5630f40317c9896079cebf805d366930966c", "S43.eeg": "a9ac937bbc97c3a017c813556047d6beca7a45dc",
        "AliceChapterOne-EEG.csv": "8b81752f6c98499534be7bbfa5263552016683f6"}
    NEMAR_CSV = entry("sourcedata/AliceChapterOne-EEG.csv")
    for f in files:
        p = f["path"]
        if p.startswith("sourcedata/proc/"):
            row(f, "proc.zip", "proc.zip", lambda h, a, b: "inside proc.zip in both Deep Blue versions: no per-file size or checksum listed")
        elif p.endswith(".wav"):
            row(f, "audio.zip", "audio.zip", lambda h, a, b: "inside audio.zip in both versions: no per-file size or checksum listed")
        elif p.endswith("AliceChapterOne-EEG.csv"):
            row(f, "AliceChapterOne-EEG.csv", "AliceChapterOne-EEG.csv", lambda h, a, b: f"v1 size {same(h, a)}, v2 size {same(h, b)} (rounded sizes only)")
        elif "/eeg/" in p:
            s = "S" + p.split("sub-")[1][1:3]
            ext = p.rsplit(".", 1)[1]
            if ext == "eeg":
                row(f, f"{s}.mat", f"{s}.eeg", lambda h, a, b: f"converted from v1 {s}.mat (FieldTrip, compressed: sizes not comparable); v2 {s}.eeg size {same(h, b)} (same channel count x samples x float32)")
            else:
                row(f, f"{s}.mat", f"{s}.{ext}", lambda h, a, b: f"written by pybv 0.7.6 when NEMAR converted v1 {s}.mat: not the Deep Blue file (v2 {s}.{ext} {b})")
        else:
            row(f, "", "", lambda h, a, b: "NEMAR metadata")

    row(csv_db, "AliceChapterOne-EEG.csv", "AliceChapterOne-EEG.csv",
        lambda h, a, b: f"FETCHED: SHA1 8b81752f equals Deep Blue v2's listed checksum (and the copy was committed 2022-09-06, before v2, so it is v1's file); sizes v1 {same(h, a)}, v2 {same(h, b)}")
    row(proc_v1, "proc.zip", "proc.zip",
        lambda h, a, b: f"FETCHED to check NEMAR's proc files (v2's) against: committed 2022-09-06, before v2, so it is v1's proc.zip; sizes v1 {same(h, a)}, v2 {same(h, b)}")
    row(NEMAR_CSV, "AliceChapterOne-EEG.csv", "AliceChapterOne-EEG.csv",
        lambda h, a, b: "NOT USED: NEMAR's copy is cnllab/alice-eeg-shared preprocessing/AliceChapterOne-EEG.csv (same sha256), not Deep Blue's (SHA1 52b7ead7, 242 KB); it adds a Trigger column, rounds the times and spells row 509's word 'TRUE' for Deep Blue's 'true'")
    files += [csv_db, proc_v1]
    head = ["path", "size", "sha256", "source", "size_rounded_as_deepblue", "deepblue_v1_file", "v1_listed_size",
            "deepblue_v2_file", "v2_listed_size", "deepblue_v2_sha1", "comparison"]
    out_tsv.write_text("\t".join(head) + "\n" + "".join("\t".join(r) + "\n" for r in rows))
    eegs = [r for r in rows if r[0].endswith(".eeg")]
    print("eeg size matches v2:", sum("size match" in r[10] for r in eegs), "of", len(eegs), file=sys.stderr)
    print("total bytes:", sum(f["size"] for f in files), "files:", len(files), file=sys.stderr)

    hdr = f'''name = "brennan2019"
    description = "Brennan & Hale 2019 EEG (Alice in Wonderland, chapter 1), NEMAR nm000180 @ {COMMIT[:7]} (BIDS, CC-BY-4.0, DOI 10.82901/nemar.nm000180): the files brainmagick's brennan2019 study reads ({sum(f['size'] for f in files) / 1e9:.2f} GB): the 42 proc/S*.mat and the 12 wavs (re-hosted from Deep Blue v2), the BrainVision EEG of the {len(have)} of brainmagick's 33 subjects NEMAR has (converted by NEMAR from Deep Blue v1's FieldTrip S*.mat with mne_bids / pybv 0.7.6), Deep Blue's own AliceChapterOne-EEG.csv (SHA1-checked), and Deep Blue v1's proc.zip to check the proc files against; families/listening_meg/SPEC.md, E4.6"
    license = "CC-BY-4.0 (NEMAR dataset_description.json); Deep Blue v1 and v2: CC BY 4.0"
    dest = "brennan2019"

    # Deep Blue (doi:10.7302/Z29C6VNH v1, 10.7302/746w-g237 v2) answers scripted downloads with a Cloudflare challenge, from
    # the Mac, the shared server and Azure alike, so NEMAR's copy was approved on 2026-12-10. Generated from a clone of
    # github.com/nemarDatasets/nm000180 at {COMMIT}: annexed files (git-annex pointer or link
    # SHA256E-s<size>--<sha256>) come from NEMAR's public S3 remote by key, with that size and sha256; files kept in git
    # come from raw.githubusercontent.com at the same commit, with the sha256 of their bytes. Not fetched: the other {45 - len(have)}
    # NEMAR subjects, which brainmagick excludes or never had. Missing from NEMAR: {", ".join(missing)} (in
    # brainmagick's 33; Deep Blue lists both). Per-file comparison with the archived Deep Blue listings:
    # families/listening_meg/brennan_nemar_provenance.tsv.
    #
    # AliceChapterOne-EEG.csv is not NEMAR's: theirs is the authors' later GitHub copy (cnllab/alice-eeg-shared), which
    # spells one word differently. Deep Blue's own file comes from a GitHub copy committed on 2022-09-06 whose SHA1
    # (8b81752f6c98499534be7bbfa5263552016683f6) equals the checksum Deep Blue lists for it. The same commit holds Deep
    # Blue v1's proc.zip, which the paper used; NEMAR's proc files are v2's, and check_brennan.py compares them with it.
    [[source]]
    kind = "http"
    dest_subdir = "deepblue"

    [[source.file]]
    url = "{csv_db['url']}"
    path = "AliceChapterOne-EEG.csv"
    size = {csv_db['size']}
    sha256 = "{csv_db['sha256']}"

    [[source.file]]
    url = "{proc_v1['url']}"
    path = "proc.zip"
    size = {proc_v1['size']}
    {f'sha256 = "{PROC_V1_SHA256}"' if PROC_V1_SHA256 else "# sha256: computed on a node, then added (PROC_V1_SHA256)"}

    [[source]]
    kind = "http"
    dest_subdir = "nm000180"
    '''
    body = "".join(f'''
    [[source.file]]
    url = "{f['url']}"
    path = "{f['path']}"
    size = {f['size']}
    sha256 = "{f['sha256']}"
    ''' for f in files if f not in (csv_db, proc_v1))
    out_toml.write_text(re.sub(r"(?m)^    ", "", hdr + body))   # the templates are indented with this function


if __name__ == "__main__":
    main()
