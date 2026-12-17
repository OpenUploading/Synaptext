"""E4.6: brainmagick's Brennan 2019 study on NEMAR nm000180.

The patched reader is tested as the patch adds it (families/listening_meg/patches/brainmagick_02_brennan_nemar.diff):
its new functions are taken from the diff and run on BrainVision files written the way NEMAR's are (pybv 0.7.6).
That the diff applies to brainmagick@1aa77d2 is checked where the patched checkout is built.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from families.listening_meg import check_brennan as C

REPO = Path(__file__).resolve().parents[1]
PATCH = REPO / "families/listening_meg/patches/brainmagick_02_brennan_nemar.diff"
TOML = REPO / "pipeline/datasets/brennan2019.toml"
PROV = REPO / "families/listening_meg/brennan_nemar_provenance.tsv"
NAMES = [str(i + 1 + (i >= 28)) for i in range(60)] + ["VEOG", "Aux5"]
# brainmagick bm/studies/brennan2019.py @ 1aa77d2: the 42 proc files minus its 9 bad subjects
BM_33 = (["S01"] + [f"S{i:02d}" for i in range(3, 24)] + ["S25"] + [f"S{i}" for i in range(37, 46)] + ["S48"])


def toml_files():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    d = tomllib.loads(TOML.read_text())
    return {(s["dest_subdir"], f["path"]): f for s in d["source"] for f in s["file"]}


def test_patch_02_runs_nothing_at_import_and_imports_nothing():
    """E4.4 and E4.6 share one worktree. bm.studies imports every study module, so
    brennan2019.py is imported for E4.4 too. Patch 02 adds two function definitions at module level and nothing that
    runs at import, adds no import, and every other added line is inside a function. `_read_eeg` changes only for a
    `.vhdr`, and the other changes are in Brennan2019Recording's own `iter` and `_load_raw`."""
    text = PATCH.read_text()
    added = [l[1:] for l in text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    top = [l for l in added if l.strip() and not l[0].isspace()]
    assert top == ["def _nemar_vhdr(download, subject_uid):", "def _read_eeg_brainvision(fname):"]
    assert not [l for l in added if re.match(r"\s*(import|from)\s", l)]
    hunks = re.split(r"^@@ ", text, flags=re.M)[1:]
    assert [h.splitlines()[0].split(" @@ ")[1] for h in hunks] == [
        "def _read_meta(fname):", "def _read_eeg(fname):", "class Brennan2019Recording(api.Recording):",
        "class Brennan2019Recording(api.Recording):"]


BM_CLONE = Path(os.environ.get("SYNAPTEXT_ROOT", "/nonexistent")) / "upstream" / "facebookresearch__brainmagick"


@pytest.mark.skipif(not (BM_CLONE / ".git").exists() and os.environ.get("SYNAPTEXT_REQUIRE_BM_CLONE") != "1",
                    reason="needs the pinned brainmagick clone ($SYNAPTEXT_ROOT/upstream, setup.sh env E4.4); the E4.6 "
                           "smoke (pipeline/pipelines/brennan_smoke.toml) runs it")
def test_e44_reads_every_file_as_before_patch_02(tmp_path):
    """On the pinned clone: the tree E4.4 ran on (pinned commit + emulate_gpus) and the tree with patch 02 differ in
    bm/studies/brennan2019.py only; patch 03 (E4.5's controls, off by default) then changes bm/conf/config.yaml,
    bm/dataset.py, bm/norm.py and bm/solver.py only; and bm/studies/gwilliams2022.py, E4.4's study class, is byte-identical in the pinned commit
    and in every tree. Trees are built in a throwaway index and object folder; nothing is written into the clone."""
    from families.listening_meg import run_brainmagick as rb
    objs = (BM_CLONE / subprocess.run(["git", "-C", str(BM_CLONE), "rev-parse", "--git-common-dir"], check=True,
                                      capture_output=True, text=True).stdout.strip()).resolve() / "objects"
    (tmp_path / "objects").mkdir()
    env = {**os.environ, "GIT_INDEX_FILE": str(tmp_path / "index"), "GIT_OBJECT_DIRECTORY": str(tmp_path / "objects"),
           "GIT_ALTERNATE_OBJECT_DIRECTORIES": str(objs)}

    def git(*a):
        return subprocess.run(["git", "-C", str(BM_CLONE), *a], check=True, capture_output=True, text=True,
                              env=env).stdout.strip()

    head = git("rev-parse", "HEAD")
    git("read-tree", head)
    trees = [git("write-tree")]
    for p in rb.PATCHES:
        git("apply", "--cached", "--whitespace=nowarn", str(REPO / p))
        trees.append(git("write-tree"))
    pinned, e44, e46, e45 = trees
    changed = git("diff-tree", "-r", "--name-only", e44, e46).splitlines()
    changed_03 = git("diff-tree", "-r", "--name-only", e46, e45).splitlines()
    blobs = [git("rev-parse", f"{t}:bm/studies/gwilliams2022.py") for t in trees]
    print(f"\nbrainmagick @ {head}: pinned + emulate_gpus (E4.4) vs + 02_brennan_nemar (E4.6) differ in {changed}; "
          f"+ 03_e45_controls (E4.5) changes {changed_03}; "
          f"bm/studies/gwilliams2022.py blob {blobs[0]} in the pinned commit, {blobs[1]} with emulate_gpus, "
          f"{blobs[2]} with the series")
    assert head == rb.UPSTREAM["brainmagick"].split("@")[1]
    assert changed == ["bm/studies/brennan2019.py"]
    assert changed_03 == ["bm/conf/config.yaml", "bm/dataset.py", "bm/norm.py", "bm/solver.py"]
    assert len(set(blobs)) == 1
    assert not re.search(r"^\s*(from|import)\s.*brennan", git("cat-file", "-p", blobs[0]), re.M)  # nor imports it


def patch_new_functions() -> str:
    """The run of added lines that defines `_nemar_vhdr` and `_read_eeg_brainvision`, exactly as in the diff."""
    lines = PATCH.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("+def _nemar_vhdr("))
    j = next(k for k in range(i, len(lines)) if not lines[k].startswith("+"))
    return "\n".join(l[1:] for l in lines[i:j])


def patched():
    mne = pytest.importorskip("mne")
    ns = {"mne": mne, "np": np, "Path": Path, "SFREQ": 500.0}
    exec(compile(patch_new_functions(), str(PATCH), "exec"), ns)
    return ns


def write_bv(d: Path, names=NAMES, n=1500, interval_us=2000.0, aux_unit="n/a", seed=0, sub="sub-005"):
    """A BrainVision set laid out as pybv 0.7.6 writes NEMAR's (float32, multiplexed, 0.1 uV)."""
    stored = (np.random.default_rng(seed).standard_normal((len(names), n)) * 300).astype("<f4")
    base = f"{sub}_task-alicelistening_eeg"
    (d / f"{base}.eeg").write_bytes(stored.T.tobytes())
    ch = "\n".join(f"Ch{k + 1}={nm},,0.1,{aux_unit if nm in ('Aux5', 'AUD') else 'µV'}" for k, nm in enumerate(names))
    (d / f"{base}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n; Written using pybv 0.7.6\n\n[Common Infos]\n"
        f"Codepage=UTF-8\nDataFile={base}.eeg\nMarkerFile={base}.vmrk\nDataFormat=BINARY\n"
        "; Data orientation: MULTIPLEXED=ch1,pt1, ch2,pt1 ...\nDataOrientation=MULTIPLEXED\n"
        f"NumberOfChannels={len(names)}\n; Sampling interval in microseconds\nSamplingInterval={interval_us}\n\n"
        f"[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n[Channel Infos]\n{ch}\n\n[Comment]\n", encoding="utf-8")
    (d / f"{base}.vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n; Exported using pybv 0.7.6\n\n[Common Infos]\n"
        f"Codepage=UTF-8\nDataFile={base}.eeg\n\n[Marker Infos]\n", encoding="utf-8")
    return d / f"{base}.vhdr", stored


def test_patched_reader_builds_the_raw_the_mat_reader_builds(tmp_path):
    ns = patched()
    vhdr, stored = write_bv(tmp_path)
    raw = ns["_read_eeg_brainvision"](vhdr)
    assert raw.ch_names == NAMES
    assert raw.get_channel_types() == ["eeg"] * 60 + ["eog", "misc"]
    assert raw.info["sfreq"] == 500.0 and raw.n_times == stored.shape[1]
    # the 61 recorded channels in volts: stored value x 0.1 uV, as `_read_eeg` gives .mat microvolts x 1e-6
    np.testing.assert_allclose(raw.get_data()[:61], stored[:61].astype(np.float64) * 1e-7, rtol=1e-6, atol=0)
    assert len(raw.annotations) == 0
    pos = raw.get_montage().get_positions()["ch_pos"]
    assert set(NAMES[:60]) <= set(pos)                       # easycap-M10, as upstream
    # brainmagick keeps only these (bm/studies/api.py: pick_types(eeg=True, meg=True, ref_meg=True, stim=False))
    assert raw.copy().pick_types(eeg=True, meg=True, ref_meg=True, stim=False).ch_names == NAMES[:60]


@pytest.mark.parametrize("change", ["channel 29 present", "VEOG moved", "61 channels", "1000 Hz"])
def test_patched_reader_refuses_what_the_mat_reader_refuses(tmp_path, change):
    ns = patched()
    names, interval = list(NAMES), 2000.0
    if change == "channel 29 present":
        names[28] = "29"
    elif change == "VEOG moved":
        names[59], names[60] = names[60], names[59]
    elif change == "61 channels":
        names = names[:61]
    else:
        interval = 1000.0
    vhdr, _ = write_bv(tmp_path, names=names, interval_us=interval)
    with pytest.raises(AssertionError):
        ns["_read_eeg_brainvision"](vhdr)


def test_nemar_path_of_a_brainmagick_subject():
    ns = patched()
    assert ns["_nemar_vhdr"](Path("/d"), "S05") == Path("/d/nm000180/sub-005/eeg/sub-005_task-alicelistening_eeg.vhdr")
    assert ns["_nemar_vhdr"]("/d", "S48").name == "sub-048_task-alicelistening_eeg.vhdr"


def test_patch_touches_only_brennan2019_and_keeps_the_mat_path():
    text = PATCH.read_text()
    assert re.findall(r"^diff --git a/(\S+) ", text, flags=re.M) == ["bm/studies/brennan2019.py"]
    added = [l[1:] for l in text.splitlines() if l.startswith("+") and not l.startswith("+++")]
    removed = [l[1:] for l in text.splitlines() if l.startswith("-") and not l.startswith("---")]
    assert removed == ['        raw = _read_eeg(paths.download / f"{self.subject_uid}.mat")']   # the only line replaced
    assert '    if fname.suffix == ".vhdr":  # Neural-to-Text-Research-Bench: NEMAR nm000180\'s copy, see _read_eeg_brainvision' in added
    assert '        if not fname.exists():  # Neural-to-Text-Research-Bench: NEMAR nm000180\'s BrainVision copy' in added
    assert any("subjects = [s for s in subjects if s not in missing]" in l for l in added)


def test_dataset_toml_holds_what_brainmagick_reads():
    files = toml_files()
    nm = {p for (d, p) in files if d == "nm000180"}
    assert {p for p in nm if p.startswith("sourcedata/proc/")} == {f"sourcedata/proc/S{i:02d}.mat" for i in
                                                                  list(range(1, 28)) + [30, 32] + list(range(34, 46)) + [48]}
    assert {p for p in nm if p.endswith(".wav")} == {f"stimuli/DownTheRabbitHoleFinal_SoundFile{i}.wav" for i in range(1, 13)}
    subs = sorted({p.split("/")[0] for p in nm if p.startswith("sub-")})
    assert [f"S{int(s[4:]):02d}" for s in subs] == [s for s in BM_33 if s not in ("S04", "S16")]   # 31 of 33
    for s in subs:
        assert {p for p in nm if p.startswith(s + "/")} == {f"{s}/eeg/{s}_task-alicelistening_eeg.{e}" for e in ("vhdr", "eeg", "vmrk")}
    assert "sourcedata/AliceChapterOne-EEG.csv" not in nm                 # NEMAR's CSV is not Deep Blue's
    csv = files[("deepblue", "AliceChapterOne-EEG.csv")]
    assert csv["size"] == 284984 and csv["sha256"] == "b731132c5b423b5daaecc06b0e0c259d9829f189f0174e4852a753a877e99b48"
    v1 = files[("deepblue", "proc.zip")]                                   # Deep Blue v1's proc.zip, from the CSV's commit
    assert v1["size"] == 2938735 and v1["url"] == csv["url"].replace("AliceChapterOne-EEG.csv", "proc.zip")
    assert f"/SeanNobel/speech-decoding/{C.V1_PROC_COMMIT}/data/Brennan2018/proc.zip" in v1["url"]
    assert v1["sha256"] == "03ce981edb5742537d1092bf2aee57abcbfc7c56b7bb1eb1c7696fec4f35e307"   # a node's, of the file with git blob C.V1_PROC_BLOB
    assert set(files) - {("deepblue", "AliceChapterOne-EEG.csv"), ("deepblue", "proc.zip")} == {("nm000180", p) for p in nm}
    for (d, p), f in files.items():
        assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["size"] > 0
        m = re.search(r"/objects/SHA256E-s(\d+)--([0-9a-f]{64})", f["url"])
        if m:                                                              # a git-annex key names its own size and sha256
            assert (int(m.group(1)), m.group(2)) == (f["size"], f["sha256"]), f["path"]
        else:
            assert f["url"].startswith("https://raw.githubusercontent.com/") and re.search(r"/[0-9a-f]{40}/", f["url"])
    assert C.recordings() == [s for s in BM_33 if s not in ("S04", "S16")]


def test_provenance_table_matches_the_toml():
    rows = [l.split("\t") for l in PROV.read_text().splitlines()]
    col = {k: i for i, k in enumerate(rows[0])}
    by_path = {r[col["path"]]: r for r in rows[1:]}
    for (d, p), f in toml_files().items():
        r = by_path[p]
        assert (int(r[col["size"]]), r[col["sha256"]]) == (f["size"], f.get("sha256", "-")), p
    v1 = by_path["proc.zip"]
    assert (v1[col["v1_listed_size"]], v1[col["v2_listed_size"]], v1[col["size_rounded_as_deepblue"]]) == \
        ("2.8 MB", "2.54 MB", "2.8 MB")                                    # v1's size, not v2's
    assert C.deepblue_sha1() == {"S12": "81c26884e35596f1c6b6d680ed65316573d34fc3",
                                 "S13": "95fdf5be89c3f1b23474919cdceeed85183233bc",
                                 "S21": "0c7b5630f40317c9896079cebf805d366930966c",
                                 "S43": "a9ac937bbc97c3a017c813556047d6beca7a45dc"}


def test_check_header_accepts_nemar_and_names_each_problem(tmp_path):
    vhdr, stored = write_bv(tmp_path)
    h = C.parse_vhdr(vhdr)
    assert C.header_problems(h) == [] and h["channels"][-1] == {"name": "Aux5", "resolution": "0.1", "unit": "n/a"}
    assert C.n_samples(vhdr.with_suffix(".eeg")) == (stored.shape[1], 0)
    bad = tmp_path / "bad"
    bad.mkdir()
    names = list(NAMES)
    names[28] = "29"
    vb, _ = write_bv(bad, names=names, interval_us=1000.0)
    probs = C.header_problems(C.parse_vhdr(vb))
    assert len(probs) == 2 and "order" in probs[0] and "1000.0 us" in probs[1]


def save_proc(path: Path, trl, **extra):
    from scipy.io import savemat
    savemat(path, {"proc": {"trl": np.asarray(trl, float), "tot_trials": len(trl), "tot_chans": 61,
                            "varnames": np.array(["segment", "tmin", "Order"], dtype=object), **extra}})


def v1_zip(root: Path, proc: Path, replace=None, drop=()):
    """root/deepblue/proc.zip as Deep Blue v1's: the files of `proc` under proc/, except `drop`, with `replace`'s bytes
    for some (and a macOS resource fork, which the check skips)."""
    (root / "deepblue").mkdir(exist_ok=True)
    with zipfile.ZipFile(root / "deepblue" / "proc.zip", "w") as z:
        for f in sorted(proc.glob("S*.mat")):
            if f.stem not in drop:
                z.writestr(f"proc/{f.name}", (replace or {}).get(f.stem, f.read_bytes()))
        z.writestr("__MACOSX/proc/._S01.mat", b"fork")


def test_proc_word_samples_reads_trl_as_brainmagick(tmp_path):
    save_proc(tmp_path / "S05.mat", [[101, 400, -50, 1, 0.1, 1], [450, 900, -50, 1, 0.9, 2], [1000, 1499, -50, 2, 0.0, 3]])
    got = C.proc_word_samples(tmp_path / "S05.mat")
    assert {k: got[k] for k in ("rows", "tot_trials", "first_start", "last_stop")} == \
        {"rows": 3, "tot_trials": 3, "first_start": 101, "last_stop": 1499}
    assert got["fields"] == ["tot_chans", "tot_trials", "trl", "varnames"] and got["sample_counts"] == {}
    save_proc(tmp_path / "S38.mat", [[10, 20, -50, 1, 0.1, 1]], hdr={"nSamples": 364150, "Fs": 500})
    assert C.proc_word_samples(tmp_path / "S38.mat")["sample_counts"] == {"proc.hdr.nSamples": 364150}


def test_listed_sizes_are_read_as_deep_blue_rounds_them():
    assert C.listed_bytes("86.8 MB") == pytest.approx((86.75 * 2 ** 20, 86.85 * 2 ** 20))
    assert C.listed_bytes("278 KB") == pytest.approx((277.5 * 1024, 278.5 * 1024))
    assert C.listed_bytes("1.1 GB") == pytest.approx((1.05 * 2 ** 30, 1.15 * 2 ** 30))


def test_only_s05_and_s38_differ_from_v2s_size():
    v2 = C.deepblue_v2_eeg()
    assert sorted(v2) == C.recordings() and len(v2) == 31
    assert sorted(s for s, (_, same) in v2.items() if not same) == ["S05", "S38"]
    assert v2["S05"] == ("86.8 MB", False) and v2["S38"] == ("84.7 MB", False)


def test_v2_size_verdict_needs_the_tail_of_the_size_matched_recordings_and_any_header_count():
    rec = {"samples": 372825, "problems": [], "proc": {"last_stop": 370000, "sample_counts": {}}}
    v = C.v2_size_verdict(rec, "86.8 MB", ref_tails=[1600, 2800, 5000])
    assert v["matches_proc"] and v["tail_samples"] == 2825 and v["size_matched_tail_range"] == [1600, 5000]
    assert v["v2_samples_range"] == [366790, 367213] and v["proc_last_stop_past_v2_end"]
    assert not C.v2_size_verdict(rec, "86.8 MB", ref_tails=[3000, 5000])["matches_proc"]      # tail too short
    assert not C.v2_size_verdict(rec, "86.8 MB", ref_tails=[])["matches_proc"]                # nothing to compare
    counted = {**rec, "proc": {"last_stop": 370000, "sample_counts": {"proc.hdr.nSamples": 372000}}}
    assert "header sample count" in C.v2_size_verdict(counted, "86.8 MB", [1600, 5000])["reasons"][0]
    assert not C.v2_size_verdict({**rec, "problems": ["x"]}, "86.8 MB", [1600, 5000])["matches_proc"]


def test_check_end_to_end_on_a_small_tree(tmp_path, monkeypatch):
    """S01 and S12 have v2's size and set the tail range (100..200 samples); S05 (tail 150) holds the proc words as the
    others do, S38 (tail 10) does not and is excluded; a size-matched recording whose last word ends after the data
    fails."""
    nm = tmp_path / "nm000180"
    proc = nm / "sourcedata" / "proc"
    proc.mkdir(parents=True)
    stops = {"S01": 1800, "S12": 1900, "S05": 1850, "S38": 1990}
    digests = {}
    for s, stop in stops.items():
        sub = f"sub-{int(s[1:]):03d}"
        (nm / sub / "eeg").mkdir(parents=True)
        vhdr, _ = write_bv(nm / sub / "eeg", n=2000, sub=sub)
        digests[s] = hashlib.sha1(vhdr.with_suffix(".eeg").read_bytes()).hexdigest()
        save_proc(proc / f"{s}.mat", [[10, 900, -50, 1, 0.1, 1], [950, stop, -50, 1, 0.9, 2]])
    for s in ("S02", "S16"):   # S02 is one of brainmagick's bads; S16 is in its study but not on NEMAR
        save_proc(proc / f"{s}.mat", [[10, 900, -50, 1, 0.1, 1]])
    v1_zip(tmp_path, proc)
    monkeypatch.setattr(C, "recordings", lambda: ["S01", "S05", "S12", "S38"])
    monkeypatch.setattr(C, "deepblue_sha1", lambda: {"S12": digests["S12"], "S01": "0" * 40})
    monkeypatch.setattr(C, "deepblue_v2_eeg", lambda: {"S01": ("86.7 MB", True), "S12": ("86.4 MB", True),
                                                      "S05": ("86.8 MB", False), "S38": ("84.7 MB", False)})
    res = C.check(tmp_path)
    assert res["failed"] == [] and res["v2_size_differs"] == ["S05", "S38"] and res["exclude"] == ["S38"]
    assert res["used"] == ["S01", "S05", "S12"]
    assert res["brainmagick_recordings"] == 5 and res["missing_on_nemar"] == ["S16"]
    assert [e["recording"] for e in res["excluded"]] == ["S16", "S38"]     # every recording left out, with its reason
    assert "not on NEMAR" in res["excluded"][0]["reason"] and "tail 10" in res["excluded"][1]["reason"]
    v = res["per_recording"]["S38"]["v2_size_differs"]
    assert v["tail_samples"] == 10 and v["size_matched_tail_range"] == [100, 200] and "tail 10" in v["reasons"][0]
    assert v["size_matched_n"] == 2 and "outside the 2 kept size-matched recordings' 100..200" in v["reasons"][0]
    assert res["per_recording"]["S05"]["v2_size_differs"]["matches_proc"]
    assert res["sha1_compared"] == 2 and res["sha1_equal"] == 1
    pv = res["proc_v1"]
    assert pv["bytes_equal"] == ["S01", "S05", "S12", "S38"] and pv["differ"] == [] and pv["members"] == 6
    z = (tmp_path / "deepblue" / "proc.zip").read_bytes()
    assert pv["size"] == len(z) and re.fullmatch(r"[0-9a-f]{64}", pv["sha256"])
    assert pv["git_blob_sha1"] == C.git_blob_sha1(z)
    assert C.main(["--root", str(tmp_path), "--out", str(tmp_path / "check.json"),
                   "--used-out", str(tmp_path / "used.txt")]) == 0
    assert (tmp_path / "used.txt").read_text() == "S01\nS05\nS12\n"
    assert json.loads((tmp_path / "check.json").read_text())["excluded"] == res["excluded"]
    save_proc(proc / "S12.mat", [[10, 900, -50, 1, 0.1, 1], [950, 2100, -50, 1, 0.9, 2]])   # ends after the data
    res = C.check(tmp_path)
    assert res["failed"] == ["S12"] and "after the recording's last (2000)" in res["per_recording"]["S12"]["problems"][0]
    assert res["per_recording"]["S05"]["v2_size_differs"]["size_matched_tail_range"] == [200, 200]
    (tmp_path / "used.txt").unlink()
    assert C.main(["--root", str(tmp_path), "--no-sha1", "--used-out", str(tmp_path / "used.txt")]) == 1
    assert not (tmp_path / "used.txt").exists()                            # no used list from a failed check


def test_check_leaves_out_a_recording_whose_proc_is_not_v1s(tmp_path, monkeypatch):
    """NEMAR's proc files are Deep Blue v2's; each is compared with Deep Blue v1's proc.zip (found in review). S01's
    trl differs from v1's: excluded, with the reason. v1's zip lacks S05's: excluded. S12's differs from v1's in bytes
    and in a field brainmagick never uses: kept, and reported. S38's bytes are v1's."""
    nm = tmp_path / "nm000180"
    proc = nm / "sourcedata" / "proc"
    proc.mkdir(parents=True)
    trl = [[10, 900, -50, 1, 0.1, 1], [950, 1800, -50, 1, 0.9, 2]]
    for s in ("S01", "S05", "S12", "S38"):
        sub = f"sub-{int(s[1:]):03d}"
        (nm / sub / "eeg").mkdir(parents=True)
        write_bv(nm / sub / "eeg", n=2000, sub=sub)
        save_proc(proc / f"{s}.mat", trl, impedence={"bads": ["T7"]})
    other = tmp_path / "v1"
    other.mkdir()
    save_proc(other / "S01.mat", [trl[0], [950, 1801, -50, 1, 0.9, 2]], impedence={"bads": ["T7"]})
    save_proc(other / "S12.mat", trl, impedence={"bads": ["T7", "T8"]}, subject="S12")
    v1_zip(tmp_path, proc, replace={s: (other / f"{s}.mat").read_bytes() for s in ("S01", "S12")}, drop=("S05",))
    monkeypatch.setattr(C, "recordings", lambda: ["S01", "S05", "S12", "S38"])
    monkeypatch.setattr(C, "deepblue_sha1", lambda: {})
    monkeypatch.setattr(C, "deepblue_v2_eeg", lambda: {s: ("86.7 MB", True) for s in ("S01", "S05", "S12", "S38")})
    res = C.check(tmp_path)
    assert res["failed"] == [] and res["exclude"] == ["S01", "S05"] and res["used"] == ["S12", "S38"]
    why = {e["recording"]: e["reason"] for e in res["excluded"]}
    assert "differs from Deep Blue v1's in what brainmagick reads: trl differs in 1 of 2 rows" in why["S01"]
    assert why["S05"].endswith("not in Deep Blue v1's proc.zip")
    pv = res["proc_v1"]
    assert pv["bytes_equal"] == ["S38"] and pv["equal_in_what_brainmagick_reads"] == ["S12"]
    assert pv["differ"] == ["S01", "S05"] and pv["unused_fields_differ"] == ["S12"]
    v = res["per_recording"]["S12"]["proc_v1"]
    assert v["same"] and not v["bytes_equal"] and not v["fields_equal"] and not v["equal"]["impedence.bads"]
    (tmp_path / "deepblue" / "proc.zip").unlink()
    with pytest.raises(SystemExit, match="proc.zip is missing"):
        C.check(tmp_path)


def test_the_tail_range_comes_only_from_recordings_e46_keeps(tmp_path, monkeypatch):
    """S05/S38's tail is compared with the size-matched recordings' (found in review). S12 has v2's size but its proc
    file is not v1's, so it is excluded, and its tail (5) must not widen the range: S38's tail 10 lies outside S01's
    200..200 and S38 is excluded too. Counting S12 would give 5..200 and keep S38."""
    nm = tmp_path / "nm000180"
    proc = nm / "sourcedata" / "proc"
    proc.mkdir(parents=True)
    for s, stop in {"S01": 1800, "S12": 1995, "S38": 1990}.items():
        sub = f"sub-{int(s[1:]):03d}"
        (nm / sub / "eeg").mkdir(parents=True)
        write_bv(nm / sub / "eeg", n=2000, sub=sub)
        save_proc(proc / f"{s}.mat", [[10, 900, -50, 1, 0.1, 1], [950, stop, -50, 1, 0.9, 2]])
    other = tmp_path / "v1"
    other.mkdir()
    save_proc(other / "S12.mat", [[10, 900, -50, 1, 0.1, 1], [950, 1996, -50, 1, 0.9, 2]])
    v1_zip(tmp_path, proc, replace={"S12": (other / "S12.mat").read_bytes()})
    monkeypatch.setattr(C, "recordings", lambda: ["S01", "S12", "S38"])
    monkeypatch.setattr(C, "deepblue_sha1", lambda: {})
    monkeypatch.setattr(C, "deepblue_v2_eeg", lambda: {"S01": ("86.7 MB", True), "S12": ("86.4 MB", True),
                                                      "S38": ("84.7 MB", False)})
    res = C.check(tmp_path)
    assert res["proc_v1"]["differ"] == ["S12"] and res["exclude"] == ["S12", "S38"] and res["used"] == ["S01"]
    v = res["per_recording"]["S38"]["v2_size_differs"]
    assert v["size_matched_tail_range"] == [200, 200] and not v["matches_proc"] and "tail 10" in v["reasons"][0]
    assert v["size_matched_n"] == 1                                       # S01 only: S12 is not kept


def test_v1_proc_verdict_compares_what_brainmagick_reads(tmp_path):
    trl = [[10, 900, -50, 1, 0.1, 1]]
    save_proc(tmp_path / "a.mat", trl)
    a = (tmp_path / "a.mat").read_bytes()
    assert C.v1_proc_verdict(a, a) | {"sha256_nemar": "", "sha256_v1": ""} == {
        "in_v1": True, "bytes_equal": True, "sha256_nemar": "", "sha256_v1": "", "same": True, "reasons": []}
    for change, needle in (({"tot_chans": 60}, "tot_chans 61 (v2) vs 60 (v1)"),
                           ({"varnames": np.array(["segment", "tmin"], dtype=object)}, "varnames"),
                           ({"trl": np.asarray(trl * 2, float), "tot_trials": 2}, "trl shape")):
        from scipy.io import savemat
        savemat(tmp_path / "b.mat", {"proc": {"trl": np.asarray(trl, float), "tot_trials": 1, "tot_chans": 61,
                                              "varnames": np.array(["segment", "tmin", "Order"], dtype=object),
                                              **change}})
        v = C.v1_proc_verdict(a, (tmp_path / "b.mat").read_bytes())
        assert not v["same"] and any(needle in r for r in v["reasons"]), (change, v["reasons"])
    assert C.v1_proc_verdict(a, None) == {"in_v1": False, "same": False, "reasons": ["not in Deep Blue v1's proc.zip"]}
    with zipfile.ZipFile(tmp_path / "z.zip", "w") as z:
        z.writestr("proc/S01.mat", a)
        z.writestr("S01.mat", a)
    with zipfile.ZipFile(tmp_path / "z.zip") as z, pytest.raises(SystemExit, match="two members for S01.mat"):
        C.v1_proc_members(z)


# ---- run_brainmagick --study (backward compatible: the default is gwilliams2022) ----------------------------------

GWILLIAMS_BEFORE = ["model=clip_conv", "dset.selections=[gwilliams2022]",
                    "study_paths.default.gwilliams2022=/d/gwilliams2022", "cache=/r/bm_cache",
                    "features_models=/r/bm_features_models", "num_workers=5", "device=cuda", "optim.emulate_gpus=2"]
SMOKE_BEFORE = ["dset.n_recordings=2", "optim.epochs=1", "optim.max_batches=5", "test.wer_recordings=2"]


def test_default_study_builds_the_same_arguments_as_before():
    """The overrides, method, cache and study folder E4.4 used before --study existed, literally."""
    from families.listening_meg import run_brainmagick as rb
    args = (Path("/d/gwilliams2022"), Path("/r/bm_cache"), 5, "cuda")
    assert rb.overrides(*args, False) == GWILLIAMS_BEFORE
    assert rb.overrides(*args, True) == GWILLIAMS_BEFORE + SMOKE_BEFORE
    assert rb.overrides(*args, False, "gwilliams2022") == GWILLIAMS_BEFORE
    a = rb.parser().parse_args([])
    assert (a.study, a.stage, a.seeds, a.device, a.workers) == ("gwilliams2022", "all", "2036,2037,2038", "cuda", 5)
    g = rb.STUDIES[a.study]
    assert (rb.METHOD, g["method"], g["cache"], g["experiment"]) == \
        ("brainmagick_gwilliams", "brainmagick_gwilliams", "bm_cache", "E4.4")
    assert (g["paper_candidates"], g["n_participants"], g["one_sided_top1"]) == (1363, 27, 0.383)


def test_brennan_study_changes_only_the_study_in_the_paper_grid():
    from families.listening_meg import run_brainmagick as rb
    b = rb.overrides(Path("/d/brennan2019"), Path("/r/bm_cache_brennan"), 5, "cuda", False, "brennan2019")
    swap = {"dset.selections=[gwilliams2022]": "dset.selections=[brennan2019]",
            "study_paths.default.gwilliams2022=/d/gwilliams2022": "study_paths.default.brennan2019=/d/brennan2019",
            "cache=/r/bm_cache": "cache=/r/bm_cache_brennan"}
    assert b == [swap.get(o, o) for o in GWILLIAMS_BEFORE]
    c = rb.STUDIES["brennan2019"]
    assert (c["method"], c["experiment"], c["paper_candidates"], c["cache"]) == \
        ("brainmagick_brennan", "E4.6", 190, "bm_cache_brennan")
    assert rb.parser().parse_args(["--study", "brennan2019"]).study == "brennan2019"


def test_records_list_the_patch_series_in_order():
    from families.listening_meg import run_brainmagick as rb
    assert rb.PATCHES == ["families/listening_meg/patches/brainmagick_emulate_gpus.diff",
                          "families/listening_meg/patches/brainmagick_02_brennan_nemar.diff",
                          "families/listening_meg/patches/brainmagick_03_e45_controls.diff"]
    assert all((REPO / p).is_file() for p in rb.PATCHES)


def test_the_no_record_hint_names_the_study_e44s_as_before():
    """A --no-record seed prints the aggregate pass that writes its record: E4.6's must aggregate brennan2019 (the
    default study is gwilliams2022); E4.4's line is the one it always printed (found in review)."""
    from families.listening_meg import run_brainmagick as rb

    assert rb.aggregate_command("brennan2019", "R") == ("python -m families.listening_meg.run_brainmagick --study "
                                                        "brennan2019 --stage aggregate --device cpu --resume R")
    assert rb.aggregate_command("gwilliams2022", "R") == ("python -m families.listening_meg.run_brainmagick --stage "
                                                          "aggregate --device cpu --resume R")
    src = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert "aggregate_command(args.study, run_id)" in src


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_record_lists_the_patches_the_worktree_holds(tmp_path):
    """held_patches: the series' patches whose reverse applies in the worktree, in series order (an env whose clone
    got one patch only holds emulate_gpus only); None without a worktree, and None when a probe fails (git exits other
    than 0 or 1: here a patch file that does not exist) rather than "not held"."""
    from families.listening_meg import run_brainmagick as rb
    wt, pdir = tmp_path / "wt", tmp_path / "p"
    wt.mkdir()
    pdir.mkdir()

    def git(*a):
        return subprocess.run(["git", "-C", str(wt), "-c", "user.email=t@t", "-c", "user.name=t",
                               "-c", "commit.gpgsign=false", *a], check=True, capture_output=True, text=True).stdout

    git("init", "-q")
    for f in ("a", "b"):
        (wt / f"{f}.py").write_text(f"{f} = 1\n")
    git("add", ".")
    git("commit", "-qm", "pinned")
    for name, f in (("one", "a"), ("two", "b")):
        (wt / f"{f}.py").write_text(f"{f} = 2\n")
        (pdir / f"{name}.diff").write_text(git("diff"))
        git("checkout", "--", f"{f}.py")
    series = ["p/one.diff", "p/two.diff"]
    assert rb.held_patches(tmp_path / "missing", series, tmp_path) is None
    assert rb.held_patches(wt, series, tmp_path) == []
    git("apply", str(pdir / "one.diff"))
    assert rb.held_patches(wt, series, tmp_path) == ["p/one.diff"]
    git("apply", str(pdir / "two.diff"))
    assert rb.held_patches(wt, series, tmp_path) == series
    assert rb.held_patches(wt, ["p/one.diff", "p/gone.diff"], tmp_path) is None


def test_the_record_takes_the_patches_the_seeds_trained_on():
    """Each seed writes held_patches into train.json when it trains; the aggregate uses those, not the worktree it
    finds later (found in review). Seeds that disagree are refused; a seed without it makes the record unchecked."""
    from families.listening_meg import run_brainmagick as rb
    a, b = ["p/one.diff"], ["p/one.diff", "p/two.diff"]
    assert rb.seeds_patches({1: {"held_patches": a}, 2: {"held_patches": a}}) == a
    assert rb.seeds_patches({1: {"held_patches": a}, 2: {}}) is None
    assert rb.seeds_patches({1: {"held_patches": a}, 2: {"held_patches": None}}) is None
    with pytest.raises(SystemExit, match="different brainmagick patches"):
        rb.seeds_patches({1: {"held_patches": a}, 2: {"held_patches": b}})
    assert rb.seed_provenance({1: {"held_patches": a}}, "gwilliams2022", None) == a
    with pytest.raises(SystemExit, match="not the patch series"):
        rb.seed_provenance({1: {"held_patches": a}}, "brennan2019", None)
    full = {"held_patches": rb.PATCHES, "bm_recordings": {"loaded": 31, "left_out": ["S04", "S16"], "lines": 2},
            "check_sha256": "h1"}
    data = {"n_recordings": {"used": 31, "missing_on_nemar": ["S04", "S16"], "excluded_by_check": []},
            "data_check": {"check_json_sha256": "h1"}}
    assert rb.seed_provenance({2036: full, 2037: full}, "brennan2019", data) == rb.PATCHES
    assert data["data_check"]["brainmagick_loaded"] == {"2036": full["bm_recordings"], "2037": full["bm_recordings"]}
    with pytest.raises(SystemExit, match="are not the record's"):
        rb.seed_provenance({2036: full, 2037: {"held_patches": rb.PATCHES}}, "brennan2019", data)
    swapped = {**full, "bm_recordings": {"loaded": 31, "left_out": ["S04", "S38"], "lines": 2}}   # same count
    with pytest.raises(SystemExit, match=r"are not the record's: 31 loaded, \['S04', 'S16'\] left out"):
        rb.seed_provenance({2036: full, 2037: swapped}, "brennan2019", data)
    with pytest.raises(SystemExit, match="another check.json than the record's"):
        rb.seed_provenance({2036: full, 2037: {**full, "check_sha256": "h2"}}, "brennan2019", data)
    src = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert '"held_patches": seed_held,' in src and "seed_provenance(trains, study, data)" in src
    assert '"check_sha256": hashlib.sha256(chk).hexdigest()' in src


def test_each_training_start_probes_the_patches(tmp_path):
    """held_patches is probed at every training start of a seed, also one resumed from its checkpoint, which may run
    on another worktree (found in review). The seed's train.json gets them only when every start found the same."""
    from families.listening_meg import run_brainmagick as rb
    a, b = ["p/one.diff"], ["p/one.diff", "p/two.diff"]
    d = tmp_path / "seed1"
    d.mkdir()
    assert rb.seed_held_patches(d) == (None, 0)
    rb.note_held_patches(d, a, resumed=False)
    assert rb.seed_held_patches(d) == (a, 1)
    rb.note_held_patches(d, a, resumed=True)
    assert rb.seed_held_patches(d) == (a, 2)
    rb.note_held_patches(d, b, resumed=True)
    assert rb.seed_held_patches(d) == (None, 3)                          # two starts found different patches
    d = tmp_path / "seed2"
    d.mkdir()
    rb.note_held_patches(d, a, resumed=True)                              # resumed, but no earlier probe
    assert rb.seed_held_patches(d) == (None, 2)
    d = tmp_path / "seed3"
    d.mkdir()
    rb.note_held_patches(d, None, resumed=False)                          # a failed probe
    assert rb.seed_held_patches(d) == (None, 1)
    src = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert "note_held_patches(d, held, resumed=bool(xps(dora)))" in src and "seed_held_patches(d)" in src


def test_the_record_names_the_wav2vec_revision_the_seeds_loaded(tmp_path, monkeypatch):
    """brainmagick loads wav2vec 2.0 with from_pretrained under HF_HUB_OFFLINE=1, so the revision is what the cache's
    refs/main names. Each seed writes it into train.json when it trains, and the record names the seeds' common one
    E4.6 refuses seeds without one; E4.4 records None for seeds trained before the field."""
    from families.listening_meg import run_brainmagick as rb
    rev, other = "c3f9d884181a224a6ac87bf8885c84d1cff3384f", "0" * 40
    assert rb.wav2vec_revision(tmp_path) is None
    ref = tmp_path / "hub" / "models--facebook--wav2vec2-large-xlsr-53" / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(rev)                                                   # huggingface_hub writes no newline
    assert rb.wav2vec_revision(tmp_path) == rev
    ref.write_text("main\n")
    assert rb.wav2vec_revision(tmp_path) is None
    one = {"wav2vec_revision": rev}
    assert rb.seeds_wav2vec({1: one, 2: one}, "brennan2019") == rev
    assert rb.seeds_wav2vec({1: one, 2: {}}, "gwilliams2022") is None
    with pytest.raises(SystemExit, match="recorded no facebook/wav2vec2-large-xlsr-53 revision"):
        rb.seeds_wav2vec({1: one, 2: {"wav2vec_revision": None}}, "brennan2019")
    with pytest.raises(SystemExit, match="different facebook/wav2vec2-large-xlsr-53 revisions"):
        rb.seeds_wav2vec({1: one, 2: {"wav2vec_revision": other}}, "gwilliams2022")

    raw = tmp_path / "20261210T000000Z-all"                              # the E4.4 aggregate writes the field
    d = rb.seed_dir(raw, 2036)
    d.mkdir(parents=True)
    (d / "train.json").write_text(json.dumps({
        "seed": 2036, "sig": "s", "train_secs": 1, "start": 1.0, "end": 2.0, "start_utc": "a", "end_utc": "b",
        "device": "cuda", "gpu": {}, "overrides": [], "workers": 1, "smoke": False, **one}))
    (d / "result.json").write_text(json.dumps({"result": _per_seed(0.4, 0.7, 1363), "end": 3.0, "end_utc": "c",
                                               "device": "cuda", "gpu": {}}))
    written = {}
    monkeypatch.setattr(rb, "write_record", lambda fam, method, run_id, rec: written.update(rec) or tmp_path / "r.json")
    rb.aggregate(raw.name, raw, [2036])
    assert written["wav2vec2"] == {"model": "facebook/wav2vec2-large-xlsr-53", "revision": rev}
    src = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert '"wav2vec_revision": w2v,' in src and "seeds_wav2vec(trains, args.study)" in src
    assert 'if args.study == "brennan2019" and w2v is None:' in src


def test_e46_trains_on_the_wav2vec_revision_its_features_were_prepared_with(tmp_path):
    """The prepare stage caches the wav2vec features and records the revision in PREPARED.json; E4.6's training
    refuses another revision, or a PREPARED.json without one (found in review). The smoke has no prepare stage."""
    from families.listening_meg import run_brainmagick as rb
    rev = "c3f9d884181a224a6ac87bf8885c84d1cff3384f"
    (tmp_path / "PREPARED.json").write_text(json.dumps({"utc": "x", "overrides": [], "run_id": "r"}))
    with pytest.raises(SystemExit, match="cached with facebook/wav2vec2-large-xlsr-53 revision None"):
        rb.prepared_wav2vec(tmp_path, rev)
    (tmp_path / "PREPARED.json").write_text(json.dumps({"wav2vec_revision": rev}))
    assert rb.prepared_wav2vec(tmp_path, rev) is None
    with pytest.raises(SystemExit, match=f"revision {rev}, training would load {'0' * 40}"):
        rb.prepared_wav2vec(tmp_path, "0" * 40)
    src = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert 'if args.study == "brennan2019" and not args.smoke:' in src and "prepared_wav2vec(cache, w2v)" in src
    assert '"wav2vec_revision": w2v}, indent=1))' in src


def test_each_e46_seed_checks_brainmagicks_own_recording_count(tmp_path):
    """patch 02's `iter` prints the recordings it leaves out and how many it loads; each E4.6 seed checks that line in
    its log against check.json (found in review)."""
    from families.listening_meg import run_brainmagick as rb
    used = [s for s in BM_33 if s not in ("S04", "S16")]
    chk = {"missing_on_nemar": ["S04", "S16"], "exclude": [], "used": used}
    log = tmp_path / "log"
    log.write_text("x\nbrennan2019: no EEG for ['S16', 'S04']; 31 recordings\nTrain\n"
                   "brennan2019: no EEG for ['S16', 'S04']; 31 recordings\n")
    assert rb.bm_recordings(log, chk) == {"loaded": 31, "left_out": ["S04", "S16"], "lines": 2}
    no38 = {**chk, "exclude": ["S38"], "used": [s for s in used if s != "S38"]}
    with pytest.raises(SystemExit, match=r"left out \['S04', 'S16'\] and loaded 31 .* leaves out \['S04', 'S16', 'S38'\] and uses 30"):
        rb.bm_recordings(log, no38)
    log.write_text("brennan2019: no EEG for ['S16', 'S04', 'S38']; 30 recordings\n")
    assert rb.bm_recordings(log, no38) == {"loaded": 30, "left_out": ["S04", "S16", "S38"], "lines": 1}
    log.write_text("Train\n")
    with pytest.raises(SystemExit, match="printed no recording count"):
        rb.bm_recordings(log, chk)
    src = (REPO / "families" / "listening_meg" / "run_brainmagick.py").read_text()
    assert 'chk = (study / "check.json").read_bytes() if args.study == "brennan2019" else None' in src
    assert 'loaded = bm_recordings(d / "log", json.loads(chk)) if chk is not None else None' in src


def test_the_brainmagick_series_touches_disjoint_files():
    """held_patches checks each patch on its own, which holds when no two patches of the series touch one file."""
    from families.listening_meg import run_brainmagick as rb
    files = [set(re.findall(r"^\+\+\+ b/(\S+)", (REPO / p).read_text(), re.M)) for p in rb.PATCHES]
    assert all(files) and not set.intersection(*files)
    assert files[1] == {"bm/studies/brennan2019.py"}


def _per_seed(top1, top10, n_cand):
    return {"top1": top1, "top10": top10, "n_candidates": n_cand, "null": {"top1": {"p": 0.001}}}


def test_brennan_summary_compares_with_the_brennan_targets_only():
    from families.listening_meg import run_brainmagick as rb
    seeds = [2036, 2037, 2038]
    per = {s: _per_seed(0.05 + i / 100, 0.25 + i / 100, 190) for i, s in enumerate(seeds)}
    summary, rows = rb.summarise(seeds, per, False, "brennan2019")
    assert sorted(r["target_id"] for r in rows) == ["brennan-bm-top1", "brennan-bm-top10"]
    assert summary["all"]["candidates_match_paper"] and "meets_one_sided_top1" not in summary["all"]
    assert summary["all"]["chance_top10"] == pytest.approx(10 / 190)
    g, _ = rb.summarise(seeds, {s: _per_seed(0.4, 0.7, 1363) for s in seeds}, False)
    assert g["all"]["meets_one_sided_top1"] and g["all"]["candidates_match_paper"]


def _brennan_tree(root: Path, used: list, exclude: list):
    """check.json and brainmagick's download/ as `setup.sh prepare E4.6` leaves them, in small: NEMAR's tree under
    nm000180/ (a proc file for brainmagick's 33 and one of its bads; a header for each used recording) and download/
    linking to it."""
    nm, dl = root / "nm000180", root / "download"
    (nm / "sourcedata" / "proc").mkdir(parents=True)
    for s in BM_33 + ["S02"]:
        (nm / "sourcedata" / "proc" / f"{s}.mat").write_bytes(b"m" * 10)
    (dl / "nm000180").mkdir(parents=True)
    (dl / "proc").symlink_to("../nm000180/sourcedata/proc")
    for s in used:
        sub = f"sub-{int(s[1:]):03d}"
        (nm / sub / "eeg").mkdir(parents=True)
        (nm / sub / "eeg" / f"{sub}_task-alicelistening_eeg.vhdr").write_text("vhdr\n")
        (dl / "nm000180" / sub).symlink_to(f"../../nm000180/{sub}")
    rec = {s: {"v2_size_differs": {"matches_proc": s not in exclude}} for s in ("S05", "S38")}
    excluded = ([{"recording": s, "reason": "not on NEMAR nm000180"} for s in ("S04", "S16")]
                + [{"recording": s, "reason": "tail outside"} for s in exclude])
    v1 = [s for s in BM_33 if s not in ("S04", "S16")]
    (root / "check.json").write_text(json.dumps({
        "used": used, "exclude": exclude, "failed": [], "sha1_equal": 4, "sha1_compared": 4,
        "missing_on_nemar": ["S04", "S16"], "excluded": excluded,
        "v2_size_differs": ["S05", "S38"], "per_recording": rec,
        "proc_v1": {"zip": "deepblue/proc.zip", "size": 2938735, "sha256": "ab" * 32, "git_blob_sha1": C.V1_PROC_BLOB,
                    "members": 42, "compared": 31,
                    "bytes_equal": v1, "equal_in_what_brainmagick_reads": [], "differ": [],
                    "unused_fields_differ": []}}))
    return excluded


def test_brennan_record_states_31_of_33_recordings_and_every_deviation(tmp_path):
    from families.listening_meg import run_brainmagick as rb
    used = [s for s in BM_33 if s not in ("S04", "S16")]
    excluded = _brennan_tree(tmp_path, used, [])
    d = rb.brennan_data(tmp_path)
    assert d["n_recordings"] == {"used": 31, "of": 33, "missing_on_nemar": ["S04", "S16"], "excluded_by_check": [],
                                 "failed_check": []}
    assert d["recordings"] == used
    assert d["excluded_recordings"] == excluded                          # check.json's list, copied as it is
    text = " ".join(d["deviations"])
    for needle in ("nm000180", "31 of the paper's 33", "S04 or S16", "S05 kept; S38 kept", "8b81752f",
                   "row 509", "emulate_gpus=2", "Deep Blue v1's proc.zip", "sha256 abababababab",
                   "SeanNobel/speech-decoding@1a4c61d, git blob af9657d5,",
                   "31 of 31 byte-identical", "excluded as different []"):
        assert needle in text, needle
    assert d["data_check"]["proc_v1"]["bytes_equal"] == used


def test_brennan_record_names_recordings_the_check_excluded(tmp_path):
    from families.listening_meg import run_brainmagick as rb
    used = [s for s in BM_33 if s not in ("S04", "S16", "S38")]
    excluded = _brennan_tree(tmp_path, used, ["S38"])
    d = rb.brennan_data(tmp_path)
    assert d["n_recordings"]["used"] == 30 and d["n_recordings"]["excluded_by_check"] == ["S38"]
    assert [e["recording"] for e in d["excluded_recordings"]] == ["S04", "S16", "S38"] == [e["recording"] for e in excluded]
    assert "check_brennan.py excluded ['S38']" in " ".join(d["deviations"])
    assert "S38 excluded" in " ".join(d["deviations"])


def test_git_blob_sha1_is_git_hash_object():
    """The blob id ties deepblue/proc.zip's bytes to the file at SeanNobel/speech-decoding@1a4c61d.
    Known ids: the empty blob, and `echo hello | git hash-object --stdin`."""
    assert C.git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert C.git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert C.V1_PROC_BLOB == "af9657d556e7980025f621224dbef4ddc76156f5"
    assert C.V1_PROC_COMMIT.startswith("1a4c61d") and len(C.V1_PROC_COMMIT) == 40


def test_brennan_run_refuses_a_v1_zip_that_is_not_the_commits(tmp_path):
    """The record's data block refuses check.json's proc.zip unless its git blob is the one at the pinned commit, so a
    size-only match (or a TOML pointing elsewhere) cannot reach a record."""
    from families.listening_meg import run_brainmagick as rb
    used = [s for s in BM_33 if s not in ("S04", "S16")]
    _brennan_tree(tmp_path, used, [])
    assert rb.brennan_data(tmp_path)["data_check"]["proc_v1"]["git_blob_sha1"] == C.V1_PROC_BLOB
    chk = json.loads((tmp_path / "check.json").read_text())
    for blob in ("0" * 40, None):
        chk["proc_v1"]["git_blob_sha1"] = blob
        (tmp_path / "check.json").write_text(json.dumps(chk))
        with pytest.raises(SystemExit, match="it is not Deep Blue v1's proc.zip"):
            rb.brennan_data(tmp_path)


def test_brennan_run_refuses_a_layout_that_disagrees_with_the_check(tmp_path):
    """The record counts the recordings brainmagick would load (patch 02's `iter`: a header behind the link), not the
    links (found in review): a missing link and a link whose header is gone both refuse the run."""
    from families.listening_meg import run_brainmagick as rb
    used = [s for s in BM_33 if s not in ("S04", "S16")]
    _brennan_tree(tmp_path, used, [])
    assert rb.brennan_loadable(tmp_path / "download") == used
    (tmp_path / "download" / "nm000180" / "sub-038").unlink()
    with pytest.raises(SystemExit, match="setup.sh prepare E4.6"):
        rb.brennan_data(tmp_path)
    (tmp_path / "download" / "nm000180" / "sub-038").symlink_to("../../nm000180/sub-038")
    assert rb.brennan_data(tmp_path)["recordings"] == used
    (tmp_path / "nm000180" / "sub-001" / "eeg" / "sub-001_task-alicelistening_eeg.vhdr").unlink()   # a dangling link
    assert (tmp_path / "download" / "nm000180" / "sub-001").is_symlink()
    with pytest.raises(SystemExit, match="brainmagick would load"):
        rb.brennan_data(tmp_path)



# ---- setup.sh: E4.6's env, data and prepare; E4.4's unchanged ------------------------------------------------------

SETUP = REPO / "families/listening_meg/setup.sh"
needs_shell = pytest.mark.skipif(any(shutil.which(t) is None for t in ("bash", "sha256sum", "nice")),
                                 reason="needs bash, sha256sum and nice")
MANIFEST_OK = "path\tbytes\tmtime\talgo\thash\tstatus\turl\nx\t1\t0\tsha256\th\tok\tu\n"


def setup_sh(home, *args, **env):
    """setup.sh as `synaptext reproduce` runs it: a clean environment, the workspace under HOME."""
    base = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(home), "LANG": "C.UTF-8"}
    return subprocess.run(["bash", str(SETUP), *args], env={**base, **env}, capture_output=True, text=True,
                          timeout=300)


def files_under(root: Path) -> dict:
    """Every file and link under root (links not followed) -> its content, or where the link points."""
    out = {}
    for dp, dns, fns in os.walk(root):
        for n in dns + fns:
            p = Path(dp) / n
            if p.is_symlink():
                out[str(p.relative_to(root))] = "-> " + os.readlink(p)
            elif p.is_file():
                out[str(p.relative_to(root))] = p.read_text(errors="replace")
    return out


def core_python(root: Path):
    """The core env bench_core_python looks for: the interpreter running these tests (numpy, scipy, pandas)."""
    b = root / "envs" / "core" / "bin"
    b.mkdir(parents=True)
    (b / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    (b / "python").chmod(0o755)


def brennan_fetched(data: Path, tails=None) -> Path:
    """NEMAR's layout as `synaptext fetch brennan2019` leaves it, with small recordings: the 31 of brainmagick's 33 that
    NEMAR has (600 samples each), proc files for the 33 and one of brainmagick's bads (tail 100 samples unless
    `tails` says otherwise), a wav and Deep Blue's CSV, and a complete manifest."""
    root = data / "brennan2019"
    nm = root / "nm000180"
    proc = nm / "sourcedata" / "proc"
    proc.mkdir(parents=True)
    for s in BM_33:
        if s not in ("S04", "S16"):
            sub = f"sub-{int(s[1:]):03d}"
            (nm / sub / "eeg").mkdir(parents=True)
            write_bv(nm / sub / "eeg", n=600, sub=sub)
    for s in BM_33 + ["S02"]:
        save_proc(proc / f"{s}.mat", [[10, 300, -50, 1, 0.1, 1], [320, 600 - (tails or {}).get(s, 100), -50, 1, 0.9, 2]])
    (nm / "stimuli").mkdir()
    (nm / "stimuli" / "DownTheRabbitHoleFinal_SoundFile1.wav").write_bytes(b"RIFF")
    (root / "deepblue").mkdir()
    (root / "deepblue" / "AliceChapterOne-EEG.csv").write_text("Word\n")
    v1_zip(root, proc)
    (data / "_manifests").mkdir(parents=True, exist_ok=True)
    (data / "_manifests" / "brennan2019.tsv").write_text(MANIFEST_OK)
    return root


def sub_names(recs):
    return [f"sub-{int(s[1:]):03d}" for s in recs]


@needs_shell
@pytest.mark.parametrize("args,code", [
    (["env", "E4.6", "--check"], 1), (["prepare", "E4.6", "--check"], 1), (["data", "brennan2019", "--check"], 1),
    (["prepare", "E4.7"], 2), (["data", "brennan2020"], 2), (["env", "E4.6", "--force"], 2), (["data", "E4.6"], 2),
    (["prepare", "E4.6"], 1)])
def test_e46_steps_on_an_empty_workspace(tmp_path, args, code):
    reason = tmp_path / "reason"
    r = setup_sh(tmp_path, *args, SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == code, (r.returncode, r.stderr)
    assert r.stdout == ""
    assert reason.exists() == (code == 2)
    if args == ["prepare", "E4.6"]:
        assert "brennan2019 is not downloaded" in r.stderr


@needs_shell
def test_e46_download_needs_consent(tmp_path):
    reason = tmp_path / "reason"
    r = setup_sh(tmp_path, "data", "brennan2019", SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 4 and "SYNAPTEXT_YES=1" in r.stderr and r.stdout == ""
    assert reason.read_text().startswith("brennan2019 needs a download") and "2.89 GB" in reason.read_text()


@needs_shell
def test_e44_consent_and_prepare_are_as_before(tmp_path):
    """E4.4's data consent, prepare, its markers and its --check, as on main before E4.6 (2026-12-10)."""
    root, reason = tmp_path / ".synaptext", tmp_path / "reason"
    data = root / "datasets"
    r = setup_sh(tmp_path, "data", "gwilliams2022", SYNAPTEXT_REASON_FILE=str(reason))
    assert r.returncode == 4 and reason.read_text() == (
        f"gwilliams2022 needs a download into {data} (MEG-MASC, about 107 GB, CC0 per OSF; see "
        "pipeline/datasets/gwilliams2022.toml and `synaptext fetch gwilliams2022 --dry-run`); set SYNAPTEXT_YES=1 to approve\n")
    for step in (["env", "E4.4", "--check"], ["prepare", "E4.4", "--check"], ["data", "gwilliams2022", "--check"]):
        r = setup_sh(tmp_path, *step)
        assert (r.returncode, r.stdout) == (1, ""), step
    (data / "gwilliams2022" / "download").mkdir(parents=True)
    r = setup_sh(tmp_path, "prepare", "E4.4")
    assert r.returncode == 1 and "gwilliams2022 is not downloaded" in r.stderr
    (data / "_manifests").mkdir()
    (data / "_manifests" / "gwilliams2022.tsv").write_text(MANIFEST_OK)
    want = {"datasets/_manifests/gwilliams2022.tsv": MANIFEST_OK,
            **{f"datasets/gwilliams2022/download/{n}": "success" for n in ("ag3kj", "h2tzn", "u5327")}}
    for _ in range(2):                                   # the same files, and no marker of its own, every time
        r = setup_sh(tmp_path, "prepare", "E4.4")
        assert (r.returncode, r.stdout) == (0, ""), r.stderr
        assert files_under(root) == want and not (root / "state").exists()
        r = setup_sh(tmp_path, "prepare", "E4.4", "--check")
        assert (r.returncode, r.stdout) == (0, "")
    assert not (data / "brennan2019").exists()


def _body(text, name):
    return text.split(f"\n{name}() {{")[1].split("\n}\n")[0]


def test_e44_and_e46_build_and_check_one_env_the_same_way():
    """E4.6 maps to E4.4's env (bm), as E4.5 does, and nothing that builds or checks an env depends on the
    experiment."""
    text = SETUP.read_text()
    assert re.search(r"^\s*E4\.4\|(E4\.5\|)?E4\.6\) ENV=bm ;;", text, re.M)
    for f in ("clones_of", "env_inputs", "env_done", "build_env", "step_env"):
        assert "TARGET" not in _body(text, f), f
    for f in ("prepare_done", "step_prepare"):           # E4.6 branches off before E4.4's own lines
        body = _body(text, f).splitlines()                 # "", "  local ...", then the E4.6 branch
        assert body[2].startswith('  if [[ "$TARGET" == E4.6 ]]; then brennan_'), f


@needs_shell
@pytest.mark.skipif(shutil.which("curl") is None, reason="setup.sh data needs curl on PATH")
def test_data_steps_call_bench_fetch_with_the_same_arguments(tmp_path):
    data, log = tmp_path / ".synaptext" / "datasets", tmp_path / "bench.log"
    stub = tmp_path / "bench"
    stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{log}"\nmkdir -p "{data}/_manifests"\n'
                    f'printf "{MANIFEST_OK}" > "{data}/_manifests/$4.tsv"\necho fetched "$4"\n')
    stub.chmod(0o755)
    for ds in ("gwilliams2022", "brennan2019"):
        log.write_text("")
        r = setup_sh(tmp_path, "data", ds, SYNAPTEXT_YES="1", SYNAPTEXT_BIN=str(stub))
        assert (r.returncode, r.stdout) == (0, ""), r.stderr
        assert log.read_text().split() == ["--repo", str(REPO), "fetch", ds]
        assert setup_sh(tmp_path, "data", ds, "--check").returncode == 0
        r = setup_sh(tmp_path, "data", ds, SYNAPTEXT_YES="1", SYNAPTEXT_BIN=str(stub))   # done: no second fetch
        assert r.returncode == 0 and log.read_text().split() == ["--repo", str(REPO), "fetch", ds]


@needs_shell
def test_prepare_e46_builds_brainmagicks_layout_once(tmp_path, monkeypatch):
    root = tmp_path / ".synaptext"
    core_python(root)
    b = brennan_fetched(root / "datasets")
    r = setup_sh(tmp_path, "prepare", "E4.6")
    assert (r.returncode, r.stdout) == (0, ""), r.stderr
    chk = json.loads((b / "check.json").read_text())
    used = [s for s in BM_33 if s not in ("S04", "S16")]
    assert chk["failed"] == [] and chk["missing_on_nemar"] == ["S04", "S16"] and chk["exclude"] == []
    assert [e["recording"] for e in chk["excluded"]] == ["S04", "S16"]
    assert all("not on NEMAR" in e["reason"] for e in chk["excluded"])
    assert chk["proc_v1"]["bytes_equal"] == [s for s in BM_33 if s not in ("S04", "S16")] and chk["proc_v1"]["differ"] == []
    assert chk["proc_v1"]["git_blob_sha1"] == C.git_blob_sha1((b / "deepblue" / "proc.zip").read_bytes())
    assert (b / "used.txt").read_text().split() == used and chk["used"] == used
    dl = b / "download"
    assert sorted(p.name for p in (dl / "nm000180").iterdir()) == sub_names(used)
    assert all((dl / "nm000180" / n).is_symlink() and (dl / "nm000180" / n / "eeg").is_dir() for n in sub_names(used))
    assert len(list((dl / "proc").glob("S*.mat"))) == 34
    assert (dl / "audio" / "DownTheRabbitHoleFinal_SoundFile1.wav").is_file()
    assert (dl / "AliceChapterOne-EEG.csv").read_text() == "Word\n"
    assert (dl / "success_download.txt").read_text() == "success" == (dl / "success_extract.txt").read_text()
    r = setup_sh(tmp_path, "prepare", "E4.6", "--check")
    assert (r.returncode, r.stdout, r.stderr) == (0, "", "")
    # the run module reads the same recordings and copies check.json's list of those left out
    from families.listening_meg import run_brainmagick as rb
    with pytest.raises(SystemExit, match="it is not Deep Blue v1's proc.zip"):   # the stand-in zip is not v1's
        rb.brennan_data(b)
    monkeypatch.setattr(C, "V1_PROC_BLOB", chk["proc_v1"]["git_blob_sha1"])     # as if it were
    d = rb.brennan_data(b)
    assert d["recordings"] == used and d["excluded_recordings"] == chk["excluded"]

    # a second run is a no-op: nothing is checked, written or linked again
    def stamps():
        ps = [b / "check.json", b / "used.txt", root / "state" / "setup" / "listening_meg" / "prepare-E4.6.ok"]
        ps += [Path(dp) / n for dp, dns, fns in os.walk(dl) for n in dns + fns]
        return {str(p): p.lstat().st_mtime_ns for p in ps}
    before = stamps()
    time.sleep(1.1)
    r = setup_sh(tmp_path, "prepare", "E4.6")
    assert (r.returncode, r.stdout) == (0, "") and "already done" in r.stderr and "check_brennan" not in r.stderr
    assert stamps() == before
    # a link removed by hand fails the check, and prepare puts it back
    (dl / "nm000180" / "sub-001").unlink()
    assert setup_sh(tmp_path, "prepare", "E4.6", "--check").returncode == 1
    assert setup_sh(tmp_path, "prepare", "E4.6").returncode == 0
    assert setup_sh(tmp_path, "prepare", "E4.6", "--check").returncode == 0


@needs_shell
def test_prepare_e46_leaves_out_a_recording_the_check_excludes(tmp_path):
    """After a new fetch (the manifest changes), S38's last word ends 5 samples before the end of its recording, out
    of the size-matched recordings' range: the check excludes it, with its reason, and its link goes."""
    root = tmp_path / ".synaptext"
    core_python(root)
    b = brennan_fetched(root / "datasets")
    assert setup_sh(tmp_path, "prepare", "E4.6").returncode == 0
    assert (b / "download" / "nm000180" / "sub-038").is_symlink()
    save_proc(b / "nm000180" / "sourcedata" / "proc" / "S38.mat", [[10, 300, -50, 1, 0.1, 1], [320, 595, -50, 1, 0.9, 2]])
    (root / "datasets" / "_manifests" / "brennan2019.tsv").write_text(MANIFEST_OK + "y\t2\t0\tsha256\th\tok\tu\n")
    assert setup_sh(tmp_path, "prepare", "E4.6", "--check").returncode == 1        # inputs changed
    r = setup_sh(tmp_path, "prepare", "E4.6")
    assert (r.returncode, r.stdout) == (0, ""), r.stderr
    chk = json.loads((b / "check.json").read_text())
    assert chk["exclude"] == ["S38"] and [e["recording"] for e in chk["excluded"]] == ["S04", "S16", "S38"]
    assert "tail 5 samples outside" in chk["excluded"][2]["reason"]
    used = [s for s in BM_33 if s not in ("S04", "S16", "S38")]
    assert (b / "used.txt").read_text().split() == used
    assert sorted(p.name for p in (b / "download" / "nm000180").iterdir()) == sub_names(used)
    assert setup_sh(tmp_path, "prepare", "E4.6", "--check").returncode == 0


@needs_shell
def test_prepare_e46_stops_when_a_recording_fails_its_check(tmp_path):
    root = tmp_path / ".synaptext"
    core_python(root)
    b = brennan_fetched(root / "datasets", tails={"S12": -50})      # S12's last word ends after its recording
    r = setup_sh(tmp_path, "prepare", "E4.6")
    assert r.returncode == 1 and "a recording failed its check" in r.stderr and r.stdout == ""
    assert json.loads((b / "check.json").read_text())["failed"] == ["S12"]
    assert not (b / "used.txt").exists() and not (b / "download").exists()
    assert not (root / "state" / "setup" / "listening_meg" / "prepare-E4.6.ok").exists()
    assert setup_sh(tmp_path, "prepare", "E4.6", "--check").returncode == 1


def _smoke_tree(root: Path, used: list):
    """What `synaptext fetch brennan2019` and `setup.sh prepare E4.6` leave, in small: the fetched files under nm000180/ and
    deepblue/, and download/ with brainmagick's links to the kept recordings."""
    excluded = _brennan_tree(root, used, [])
    nm, dl = root / "nm000180", root / "download"
    (nm / "stimuli").mkdir()
    (root / "deepblue").mkdir()
    (nm / "stimuli" / "DownTheRabbitHoleFinal_SoundFile1.wav").write_bytes(b"w" * 5)
    (root / "deepblue" / "AliceChapterOne-EEG.csv").write_text("csv\n")
    (root / "deepblue" / "proc.zip").write_bytes(b"z" * 7)
    (dl / "audio").symlink_to("../nm000180/stimuli")
    (dl / "AliceChapterOne-EEG.csv").symlink_to("../deepblue/AliceChapterOne-EEG.csv")
    return excluded


def test_smoke_helper_prints_the_data_and_the_smoke_result(tmp_path, capsys, monkeypatch):
    """brennan_smoke_load.py's core-env stages of brennan_smoke.toml (--load needs brainmagick's env and runs in the
    smoke job)."""
    from families.listening_meg import brennan_smoke_load as S
    used = [s for s in BM_33 if s not in ("S04", "S16")]
    monkeypatch.setattr(C, "V1_PROC_BLOB", C.git_blob_sha1(b"z" * 7))   # the small zip _smoke_tree writes
    excluded = _smoke_tree(tmp_path, used)
    assert S.main(["--data", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert (f"[smoke] deepblue/proc.zip: 7 bytes, sha256 {hashlib.sha256(b'z' * 7).hexdigest()}, git blob "
            f"{C.V1_PROC_BLOB}; SeanNobel/speech-decoding@1a4c61d data/Brennan2018/proc.zip is blob {C.V1_PROC_BLOB}: "
            "equal\n") in out
    assert f"[smoke] fetched: {34 * 10 + 31 * 5 + 5 + 4 + 7} bytes in {34 + 31 + 3} files\n" in out
    assert "[smoke]   proc -> ../nm000180/sourcedata/proc\n" in out and "[smoke]   nm000180 dir\n" in out
    assert "[smoke] 31 recording links: sub-001 sub-003 sub-005" in out
    assert "[smoke] through the links: 34 proc files, 1 wavs, CSV 4 bytes\n" in out
    d = json.loads(out.split("[smoke] record data: ")[1])
    assert d["n_recordings"]["used"] == 31 and d["excluded_recordings"] == excluded

    seed = tmp_path / "runs" / "20261210T000000Z-smoke" / "seed2036"
    seed.mkdir(parents=True)
    (seed / "log").write_text("\x1b[36mTrain | Epoch 1 | 2/10 | loss 4.8575\x1b[0m\nnothing\nTest Summary | wer=92%\n")
    (seed / "result.json").write_text(json.dumps({"result": _per_seed(0.01, 0.06, 190) | {"train_secs": 42}}))
    (seed / "train.json").write_text(json.dumps({"held_patches": ["a.diff", "b.diff"], "wav2vec_revision": "c3" * 20,
                                                 "bm_recordings": {"loaded": 31, "left_out": ["S04", "S16"], "lines": 2}}))
    monkeypatch.setattr(S, "REPO", tmp_path)
    assert S.main(["--result", str(seed)]) == 0
    out = capsys.readouterr().out
    assert "[smoke]   Train | Epoch 1 | 2/10 | loss 4.8575\n[smoke]   Test Summary | wer=92%\n" in out
    assert "nothing" not in out
    assert ("[smoke] seed2036 (smoke, not a result): top1 0.0100 top10 0.0600 of 190 candidates; null p 0.0010; "
            "train 42 s") in out
    assert "no record written for 20261210T000000Z-smoke" in out
    assert (f"[smoke] seed2036 train.json: held_patches ['a.diff', 'b.diff']; wav2vec_revision {'c3' * 20}; brainmagick "
            "loaded 31 recordings, left out ['S04', 'S16'] (2 lines)\n") in out
    rec = tmp_path / "results" / "listening_meg" / "brainmagick_brennan" / "20261210T000000Z-smoke.json"
    rec.parent.mkdir(parents=True)
    rec.write_text("{}")
    assert S.main(["--result", str(seed)]) == 1 and "UNEXPECTED: a record was written" in capsys.readouterr().out
    assert S.main([]) == 2 and S.main(["--what", "x"]) == 2 and S.main(["--load", "x"]) == 2
    (tmp_path / "deepblue" / "proc.zip").write_bytes(b"y" * 7)            # not the blob at the commit
    assert S.main(["--data", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert ": DIFFERENT\n" in out and "[smoke] record data" not in out


def _pipeline(name):
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    return tomllib.loads((REPO / "pipeline" / "pipelines" / f"{name}.toml").read_text())


def test_e46_pipeline_is_e44s_for_the_other_study():
    """brennan.toml runs brainmagick.toml's stages (E4.4) for Brennan 2019: e44 -> e46, R44 -> R46, and the command
    stages pass --study brennan2019, which the seed stages get from E4.6's own args."""
    e44, e46 = _pipeline("brainmagick"), _pipeline("brennan")
    assert [r | {"name": r["name"].replace("R44", "R46"), "file": r["file"].replace("e44", "e46")}
            for r in e44["run_id"]] == e46["run_id"]
    assert [s["name"] for s in e46["stage"]] == ["e46-prepare", "e46-seed2036", "e46-seed2037", "e46-seed2038", "e46"]
    for a, b in zip(e44["stage"], e46["stage"], strict=True):
        swap = json.loads(json.dumps(a).replace("e44", "e46").replace("R44", "R46").replace('"E4.4"', '"E4.6"'))
        if "command" in a:                                  # run_brainmagick -m ..., then --study before --stage
            i = swap["command"].index("--stage")
            swap["command"][i:i] = ["--study", "brennan2019"]
        assert swap == b, b["name"]
    exp = {e["id"]: e for e in tomllib_experiments()}
    assert exp["E4.6"]["args"][:2] == ["--study", "brennan2019"] and exp["E4.6"]["gpus"] == 1


def tomllib_experiments():
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib
    return tomllib.loads((REPO / "pipeline" / "experiments.toml").read_text())["experiment"]


def test_e46_smoke_pipeline_chains_the_helper_and_one_no_record_seed():
    smoke = _pipeline("brennan_smoke")
    assert smoke["run_id"] == [{"name": "R46S", "file": "e46_smoke_run_id", "tag": "smoke"}]
    check, *st = smoke["stage"]
    assert check["name"] == "e46-smoke-e44-unchanged" and "needs" not in check
    assert check["env"] == {"SYNAPTEXT_REQUIRE_BM_CLONE": "1"} and check["command"][1:3] == ["-m", "pytest"]
    k = check["command"][check["command"].index("-k") + 1].split(" or ")
    assert sorted(k) == ["e44_reads_every_file_as_before_patch_02", "patch_02_runs_nothing_at_import"]
    assert all(f"def test_{n}" in Path(__file__).read_text() for n in k)
    assert [s["name"] for s in st] == ["e46-smoke-data", "e46-smoke-load", "e46-smoke", "e46-smoke-result"]
    assert [s.get("needs") for s in st] == [None, ["e46-smoke-data"], ["e46-smoke-load"], ["e46-smoke"]]
    helper = "{repo}/families/listening_meg/brennan_smoke_load.py"
    assert [s["command"][:3] for s in st if "command" in s] == [
        ["{core_python}", helper, "--data"], ["{python:listening_meg_bm}", helper, "--load"],
        ["{core_python}", helper, "--result"]]
    assert st[1]["env"] == {"WANDB_MODE": "disabled", "CUDA_VISIBLE_DEVICES": ""}
    assert st[2]["experiment"] == "E4.6" and "--smoke" in st[2]["args"] and "--no-record" in st[2]["args"]
    assert st[2]["args"][st[2]["args"].index("--resume") + 1] == "{run_id:R46S}"
    assert st[3]["command"][-1].endswith("/{run_id:R46S}/seed2036")


def test_azure_brennan_orchestrates_nothing_itself():
    """The step script keeps envs and data and ends with one `synaptext pipeline run`."""
    lines = [x for x in (REPO / "families/listening_meg/azure_brennan.sh").read_text().splitlines()
             if x.strip() and not x.lstrip().startswith("#")]
    code = "\n".join(lines)
    assert "az_stage" not in code and not re.search(r"&\s*$", code, re.M) and "wait" not in code.split()
    assert sum("pipeline run" in x for x in lines) == 1
    assert lines[-1] == '"$BENCH" pipeline run "pipeline/pipelines/$PIPELINE.toml"'
    assert 'PIPELINE=brennan; [[ "${BRENNAN_SMOKE:-}" == 1 ]] && PIPELINE=brennan_smoke' in lines
    # The argument `controls` picks E4.6 trained again with its input controls; nothing else picks a pipeline.
    assert set(re.findall(r"\bPIPELINE=(\w+)", code)) == {"brennan", "brennan_smoke", "input_controls_e46_retrain"}
    assert 'bash "$HERE/setup.sh" prepare E4.6\n' in code + "\n" and 'setup.sh" prepare E4.6 --check' in code
    assert 'bash "$HERE/setup.sh" env E4.6\n' in code   # setup.sh only
