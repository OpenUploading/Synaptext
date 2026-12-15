"""E4.6: check the fetched NEMAR nm000180 copy against what brainmagick's brennan2019 study expects.

Run after `synaptext fetch brennan2019`, which has already checked every file's size and sha256 against
pipeline/datasets/brennan2019.toml:
  python -m families.listening_meg.check_brennan [--root $SYNAPTEXT_DATA/brennan2019] [--out check.json] [--used-out used.txt]

For each recording in the TOML:
  header   the BrainVision header gives the 62 channels in the order brainmagick's `_read_eeg` asserts for Deep Blue's
           .mat (1..61 without 29, VEOG, then AUD or Aux5), 500 Hz, IEEE_FLOAT_32, multiplexed, and 0.1 uV for
           the 61 recorded channels
  samples  the .eeg holds a whole number of 62 x float32 samples
  proc     no word's stop sample in proc/S<n>.mat (`trl`, as brainmagick's `_read_meta` reads it) lies after the end
           of the recording (the first start sample is reported)
  sha1     where the Internet Archive kept Deep Blue v2's checksum of S<n>.eeg (brennan_nemar_provenance.tsv), the
           SHA1 of NEMAR's .eeg against it. A match means NEMAR's conversion gives Deep Blue's bytes; a mismatch
           is reported, not a failure, because NEMAR converted Deep Blue v1's FieldTrip .mat, not v2's BrainVision.
  v2 size  for a recording whose NEMAR .eeg size differs from Deep Blue v2's listed .eeg size (S05,
           S38), whether NEMAR's copy (converted from v1's .mat) holds the words of proc/S<n>.mat as the other
           recordings do. brainmagick takes the word samples from proc/S<n>.mat (`trl`). NEMAR's proc files are Deep
           Blue v2's copies (re-hosted from v2's proc.zip; `proc v1` below compares them with v1's, which the paper
           used). The recording must hold them as the other recordings do:
           - its header passes, and its .eeg holds a whole number of samples;
           - every word's stop sample lies inside the recording;
           - its tail (samples after the last word's stop) lies within the range of the tails of the recordings
             E4.6 keeps whose size equals v2's: no header, samples or proc problem, and a proc file equal to v1's in
             what brainmagick reads (added in review);
           - wherever the proc struct carries a header sample count (nSamples), that count equals the recording's.
           Reported beside it: the samples v2's listed size allows, and whether proc's last word lies past them.
           A recording that fails goes into `exclude`. E4.6 runs without it, and the record states it. That is not
           an exit failure.
  proc v1  (added in review) NEMAR's proc/S<n>.mat are Deep Blue v2's copies; the paper used v1's.
           Each recording's file is compared with its member of Deep Blue v1's proc.zip (a GitHub copy committed
           before v2 existed, deepblue/proc.zip in the dataset TOML): equal bytes, or else equal in what brainmagick's
           `_read_meta` uses (trl, tot_trials, tot_chans and varnames, loaded as it loads them). impedence.bads and
           rejections.badchans, which `_read_meta` reads into a list it never uses, are compared and reported only. A
           recording whose file differs from v1's, or that v1's zip lacks, goes into `exclude` with its reasons.
           The result carries the zip's sha256 and its git blob SHA-1 (`git hash-object`), which ties its bytes to
           the commit it was fetched from: the E4.6 record refuses a zip whose blob is not V1_PROC_BLOB.
`excluded` lists every recording of brainmagick's study that E4.6 runs without, each with its reason: those NEMAR does
not have (brainmagick's recordings are the proc/S<n>.mat files less its `bads`; S04 and S16) and those in `exclude`.
Exit 1 when a header, samples or proc check fails for any other recording, or when v1's proc.zip is missing. `setup.sh prepare E4.6` writes the JSON to
<root>/check.json and the used recordings, one per line, to <root>/used.txt; the E4.6 record copies `excluded`.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

N_CHANNELS = 62
SFREQ = 500.0
HERE = Path(__file__).resolve().parent
PROVENANCE = HERE / "brennan_nemar_provenance.tsv"
TOML = HERE.parents[1] / "pipeline" / "datasets" / "brennan2019.toml"
# brainmagick bm/studies/brennan2019.py `bads`: recordings its study skips (of the 42 proc/S<n>.mat files)
BM_BADS = ["S24", "S26", "S27", "S30", "S32", "S34", "S35", "S36", "S02"]
# Deep Blue v1's proc.zip under the dataset root (pipeline/datasets/brennan2019.toml, source "deepblue")
V1_PROC_ZIP = Path("deepblue") / "proc.zip"
# the file it must be: SeanNobel/speech-decoding@V1_PROC_COMMIT data/Brennan2018/proc.zip, with the
# git blob GitHub's contents API lists for it. run_brainmagick.brennan_data refuses a check.json whose zip is not it.
V1_PROC_COMMIT = "1a4c61dea4e5681f673954c6b0ef3c5db3a158ea"
V1_PROC_BLOB = "af9657d556e7980025f621224dbef4ddc76156f5"
# what brainmagick's `_read_meta` uses of a proc struct; and what it reads into a list it never uses
PROC_USED = ("trl", "tot_trials", "tot_chans", "varnames")
PROC_UNUSED = ("impedence.bads", "rejections.badchans")


def expected_names() -> list:
    """brainmagick bm/studies/brennan2019.py `_read_eeg`: str(i + 1 + (i >= 28)) for the 60 scalp channels, VEOG, then
    AUD or Aux5."""
    return [str(i + 1 + (i >= 28)) for i in range(60)] + ["VEOG"]


def parse_vhdr(path: Path) -> dict:
    """The fields of a BrainVision header that the checks need."""
    sec, common, binary, channels = None, {}, {}, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(";"):
            continue
        m = re.fullmatch(r"\[(.+)\]", line)
        if m:
            sec = m.group(1)
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if sec == "Common Infos":
            common[k] = v
        elif sec == "Binary Infos":
            binary[k] = v
        elif sec == "Channel Infos" and re.fullmatch(r"Ch\d+", k):
            f = (v.split(",") + ["", "", ""])[:4]
            channels.append({"name": f[0].replace("\\1", ","), "resolution": f[2], "unit": f[3]})
    return {"n_channels": int(common.get("NumberOfChannels", -1)),
            "sampling_interval_us": float(common.get("SamplingInterval", "nan")),
            "orientation": common.get("DataOrientation"), "data_format": common.get("DataFormat"),
            "data_file": common.get("DataFile"), "marker_file": common.get("MarkerFile"),
            "binary_format": binary.get("BinaryFormat"), "channels": channels}


def header_problems(h: dict) -> list:
    """Empty when the header is what the patched brainmagick reader asserts and expects."""
    p = []
    names = [c["name"] for c in h["channels"]]
    if h["n_channels"] != N_CHANNELS or len(names) != N_CHANNELS:
        p.append(f"{h['n_channels']} channels declared, {len(names)} listed; brainmagick expects {N_CHANNELS}")
    elif names[:61] != expected_names() or names[61] not in ("AUD", "Aux5"):
        p.append(f"channel names or order differ from brainmagick's: {names}")
    if abs(1e6 / h["sampling_interval_us"] - SFREQ) > 1e-9:
        p.append(f"sampling interval {h['sampling_interval_us']} us, not {SFREQ} Hz")
    if h["binary_format"] != "IEEE_FLOAT_32" or h["orientation"] != "MULTIPLEXED" or h["data_format"] != "BINARY":
        p.append(f"format {h['data_format']} / {h['binary_format']} / {h['orientation']}")
    bad_units = [c["name"] for c in h["channels"][:61] if (c["resolution"], c["unit"]) not in (("0.1", "µV"), ("0.1", "uV"))]
    if bad_units:
        p.append(f"resolution or unit is not 0.1 uV for {bad_units}")
    return p


def n_samples(eeg: Path, n_channels: int = N_CHANNELS) -> tuple:
    """(samples, remainder bytes) of a float32 multiplexed .eeg."""
    size = os.path.getsize(eeg)
    return size // (4 * n_channels), size % (4 * n_channels)


def _sample_counts(node, path="proc") -> dict:
    """Every field named nSamples (any case) inside a loaded proc struct, by its path."""
    out = {}
    if isinstance(node, dict):
        for k, v in node.items():
            if str(k).lower() == "nsamples" and not isinstance(v, dict):
                try:
                    out[f"{path}.{k}"] = int(v)
                except (TypeError, ValueError):
                    pass
            else:
                out.update(_sample_counts(v, f"{path}.{k}"))
    return out


def proc_word_samples(mat: Path) -> dict:
    """Rows and the last stop sample of proc.trl, read as brainmagick's `_read_meta` reads it (start, stop, offset,
    then proc.varnames); the proc fields, and any header sample count it carries."""
    from scipy.io import loadmat
    proc = loadmat(str(mat), squeeze_me=True, chars_as_strings=True, struct_as_record=True,
                   simplify_cells=True)["proc"]
    trl = proc["trl"]
    if trl.ndim == 1:   # squeeze_me leaves a one-row trl 1-D
        trl = trl.reshape(1, -1)
    return {"rows": int(trl.shape[0]), "tot_trials": int(proc["tot_trials"]), "first_start": int(trl[:, 0].min()),
            "last_stop": int(trl[:, 1].max()), "fields": sorted(proc), "sample_counts": _sample_counts(proc)}


SIZE_UNITS = {"Bytes": 0, "KB": 1, "MB": 2, "GB": 3}


def listed_bytes(listed: str) -> tuple:
    """[low, high) bytes of a size Deep Blue lists Rails-style (base 1024, rounded to 3 significant digits)."""
    num, unit = listed.split()
    half = 0.5 * 10 ** -(len(num.split(".")[1]) if "." in num else 0)
    m = 1024 ** SIZE_UNITS[unit]
    return (float(num) - half) * m, (float(num) + half) * m


def deepblue_v2_eeg() -> dict:
    """{S<n>: (v2's listed size of S<n>.eeg, whether NEMAR's .eeg size equals it)} from brennan_nemar_provenance.tsv."""
    rows = [l.split("\t") for l in PROVENANCE.read_text().splitlines()]
    col = {k: i for i, k in enumerate(rows[0])}
    out = {}
    for r in rows[1:]:
        f = r[col["deepblue_v2_file"]]
        if re.fullmatch(r"S\d\d\.eeg", f) and r[col["path"]].endswith("_eeg.eeg"):
            out[f[:-4]] = (r[col["v2_listed_size"]], "v2 " + f + " size match" in r[col["comparison"]])
    return out


def v2_size_verdict(rec: dict, listed: str, ref_tails: list, n_channels: int = N_CHANNELS) -> dict:
    """Whether a recording whose size differs from v2's still holds the proc words as the others do (docstring)."""
    lo, hi = listed_bytes(listed)
    v2_samples = [int(lo // (4 * n_channels)), int(hi // (4 * n_channels))]
    tail = rec["samples"] - rec["proc"]["last_stop"]
    counts = rec["proc"]["sample_counts"]
    reasons = []
    if rec["problems"]:
        reasons.append("header, samples or proc check failed")
    if not ref_tails:
        reasons.append("no kept recording of v2's size to compare the tail with")
    elif not min(ref_tails) <= tail <= max(ref_tails):
        reasons.append(f"tail {tail} samples outside the {len(ref_tails)} kept size-matched recordings' "
                       f"{min(ref_tails)}..{max(ref_tails)}")
    if any(v != rec["samples"] for v in counts.values()):
        reasons.append(f"proc's header sample count {counts} differs from the recording's {rec['samples']}")
    return {"v2_listed_size": listed, "v2_samples_range": v2_samples,
            "proc_last_stop_past_v2_end": rec["proc"]["last_stop"] > v2_samples[1],
            "tail_samples": tail, "size_matched_tail_range": [min(ref_tails), max(ref_tails)] if ref_tails else None,
            "size_matched_n": len(ref_tails),
            "proc_sample_counts": counts, "matches_proc": not reasons, "reasons": reasons}


def _proc_struct(data: bytes) -> dict:
    """A proc struct, loaded as brainmagick's `_read_meta` loads it."""
    from scipy.io import loadmat
    return loadmat(io.BytesIO(data), squeeze_me=True, chars_as_strings=True, struct_as_record=True,
                   simplify_cells=True)["proc"]


def _field(proc: dict, dotted: str):
    for k in dotted.split("."):
        if not isinstance(proc, dict) or k not in proc:
            return None
        proc = proc[k]
    return proc


def _equal(a, b) -> bool:
    """Exact equality of two loaded proc fields (numbers, strings, or arrays of either); both missing counts as equal."""
    if a is None or b is None:
        return a is None and b is None
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        return False
    if x.dtype.kind in "OUS" or y.dtype.kind in "OUS":
        return [str(v) for v in x.ravel()] == [str(v) for v in y.ravel()]
    return bool(np.array_equal(x, y, equal_nan=True))


def git_blob_sha1(data: bytes) -> str:
    """git's object id of a file holding `data` (`git hash-object`): the SHA-1 of "blob <size>\\0" and the bytes."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _show(v) -> str:
    return "missing" if v is None else str(np.asarray(v).tolist())


def v1_proc_members(zf: zipfile.ZipFile) -> dict:
    """{S<n>: member name} of the proc files in Deep Blue v1's proc.zip, in any folder (brainmagick's `_prepare`
    extracts it so that they land in proc/); macOS resource forks are skipped."""
    out = {}
    for name in zf.namelist():
        base = name.rsplit("/", 1)[-1]
        if name.startswith("__MACOSX/") or not re.fullmatch(r"S\d\d\.mat", base):
            continue
        if base[:-4] in out:
            raise SystemExit(f"Deep Blue v1's proc.zip has two members for {base}: {out[base[:-4]]} and {name}")
        out[base[:-4]] = name
    return out


def v1_proc_verdict(nemar: bytes, v1: bytes | None) -> dict:
    """Whether NEMAR's proc/S<n>.mat (Deep Blue v2's copy) is what brainmagick would read from v1's (docstring)."""
    if v1 is None:
        return {"in_v1": False, "same": False, "reasons": ["not in Deep Blue v1's proc.zip"]}
    r = {"in_v1": True, "bytes_equal": nemar == v1, "sha256_nemar": hashlib.sha256(nemar).hexdigest(),
         "sha256_v1": hashlib.sha256(v1).hexdigest()}
    if r["bytes_equal"]:
        return {**r, "same": True, "reasons": []}
    a, b = _proc_struct(nemar), _proc_struct(v1)
    equal = {k: _equal(_field(a, k), _field(b, k)) for k in PROC_USED + PROC_UNUSED}
    reasons = []
    for k in PROC_USED:
        if equal[k]:
            continue
        x, y = _field(a, k), _field(b, k)
        if k == "trl" and x is not None and y is not None and np.shape(x) == np.shape(y):
            rows = int(np.any(np.atleast_2d(np.asarray(x)) != np.atleast_2d(np.asarray(y)), axis=1).sum())
            reasons.append(f"trl differs in {rows} of {np.atleast_2d(np.asarray(x)).shape[0]} rows")
        elif k == "trl":
            reasons.append(f"trl shape {np.shape(x)} (v2) vs {np.shape(y)} (v1)")
        else:
            reasons.append(f"{k} {_show(x)} (v2) vs {_show(y)} (v1)")
    return {**r, "equal": equal, "fields_equal": sorted(a) == sorted(b), "same": not reasons, "reasons": reasons}


def sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def recordings(toml: Path = TOML) -> list:
    """The S<n> ids whose BrainVision header the dataset TOML fetches, in order."""
    ids = re.findall(r'path = "sub-(\d{3})/eeg/sub-\d{3}_task-alicelistening_eeg\.vhdr"', toml.read_text())
    return [f"S{int(i):02d}" for i in ids]


def deepblue_sha1(tsv: Path = PROVENANCE) -> dict:
    """{S<n>: Deep Blue v2's SHA1 of S<n>.eeg} where the Internet Archive kept it."""
    rows = [l.split("\t") for l in tsv.read_text().splitlines()]
    col = {k: i for i, k in enumerate(rows[0])}
    out = {}
    for r in rows[1:]:
        f, s = r[col["deepblue_v2_file"]], r[col["deepblue_v2_sha1"]]
        if re.fullmatch(r"S\d\d\.eeg", f) and s != "-":
            out[f[:-4]] = s
    return out


def check(root: Path, with_sha1: bool = True) -> dict:
    nm, db = root / "nm000180", deepblue_sha1() if with_sha1 else {}
    out, failed = {}, []
    for s in recordings():
        sub = f"sub-{int(s[1:]):03d}"
        base = nm / sub / "eeg" / f"{sub}_task-alicelistening_eeg"
        h = parse_vhdr(base.with_suffix(".vhdr"))
        probs = header_problems(h)
        n, rem = n_samples(base.with_suffix(".eeg"), h["n_channels"] if h["n_channels"] > 0 else N_CHANNELS)
        if rem:
            probs.append(f".eeg size is not a whole number of {N_CHANNELS} x float32 samples ({rem} bytes left)")
        pw = proc_word_samples(nm / "sourcedata" / "proc" / f"{s}.mat")
        if pw["last_stop"] > n:
            probs.append(f"proc.trl ends at sample {pw['last_stop']}, after the recording's last ({n})")
        if any(v != n for v in pw["sample_counts"].values()):
            probs.append(f"proc's header sample count {pw['sample_counts']} differs from the recording's {n}")
        r = {"samples": n, "seconds": n / SFREQ, "aux_channel": h["channels"][-1]["name"] if h["channels"] else None,
             "proc": pw, "tail_samples": n - pw["last_stop"], "problems": probs}
        if s in db:
            got = sha1(base.with_suffix(".eeg"))
            r["sha1"] = {"nemar": got, "deepblue_v2": db[s], "equal": got == db[s]}
        out[s] = r
    zpath = root / V1_PROC_ZIP
    if not zpath.is_file():
        raise SystemExit(f"{zpath} is missing: run `synaptext fetch brennan2019`")
    zbytes = zpath.read_bytes()
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        members = v1_proc_members(zf)
        for s in out:
            out[s]["proc_v1"] = v1_proc_verdict((nm / "sourcedata" / "proc" / f"{s}.mat").read_bytes(),
                                                zf.read(members[s]) if s in members else None)
    v2 = deepblue_v2_eeg()
    differs = [s for s in out if s in v2 and not v2[s][1]]
    # the tail range comes only from size-matched recordings that E4.6 keeps: no problem, and v1's proc (added in
    # review), so a recording excluded for its proc file cannot widen it
    ref_tails = [out[s]["tail_samples"] for s in out
                 if s in v2 and v2[s][1] and not out[s]["problems"] and out[s]["proc_v1"]["same"]]
    for s in differs:
        out[s]["v2_size_differs"] = v2_size_verdict(out[s], v2[s][0], ref_tails)
    why = {}   # recording -> why E4.6 runs without it
    for s in out:
        if s in differs and not out[s]["v2_size_differs"]["matches_proc"]:
            why.setdefault(s, []).append(
                "NEMAR's .eeg size differs from Deep Blue v2's, and it does not hold the proc words as the size-matched "
                "recordings do: " + "; ".join(out[s]["v2_size_differs"]["reasons"]))
        if not out[s]["proc_v1"]["same"]:
            why.setdefault(s, []).append(
                f"its proc/{s}.mat (Deep Blue v2's copy, from NEMAR) differs from Deep Blue v1's in what brainmagick "
                "reads: " + "; ".join(out[s]["proc_v1"]["reasons"]))
    exclude = list(why)
    failed = [s for s in out if out[s]["problems"] and s not in differs]
    eq = [s for s in out if "sha1" in out[s]]
    study = sorted(p.stem for p in (nm / "sourcedata" / "proc").glob("S*.mat") if p.stem not in BM_BADS)
    missing = [s for s in study if s not in out]
    excluded = ([{"recording": s, "reason": "not on NEMAR nm000180 (brainmagick's study and Deep Blue have it)"}
                 for s in missing]
                + [{"recording": s, "reason": "; ".join(why[s])} for s in exclude])
    v1 = {s: out[s]["proc_v1"] for s in out}
    return {"root": str(root), "recordings": len(out), "failed": failed,
            "brainmagick_recordings": len(study), "missing_on_nemar": missing,
            "v2_size_differs": differs, "exclude": exclude, "excluded": excluded,
            "used": [s for s in out if s not in exclude and s not in failed],
            "sha1_compared": len(eq), "sha1_equal": sum(out[s]["sha1"]["equal"] for s in eq),
            "proc_v1": {"zip": str(V1_PROC_ZIP), "size": len(zbytes), "sha256": hashlib.sha256(zbytes).hexdigest(),
                        "git_blob_sha1": git_blob_sha1(zbytes),
                        "members": len(members), "compared": len(v1),
                        "bytes_equal": [s for s in v1 if v1[s].get("bytes_equal")],
                        "equal_in_what_brainmagick_reads": [s for s in v1 if v1[s]["same"] and not v1[s]["bytes_equal"]],
                        "differ": [s for s in v1 if not v1[s]["same"]],
                        "unused_fields_differ": [s for s in v1 if v1[s].get("equal")
                                                 and not all(v1[s]["equal"][k] for k in PROC_UNUSED)]},
            "per_recording": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path,
                    default=Path(os.environ.get("SYNAPTEXT_DATA") or Path.home() / ".synaptext" / "datasets") / "brennan2019")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--used-out", type=Path, help="write the used recordings here, one per line")
    ap.add_argument("--no-sha1", action="store_true", help="skip the SHA1 of the four .eeg files (about 360 MB read)")
    ap.add_argument("--json", action="store_true", help="print the whole result as JSON")
    a = ap.parse_args(argv)
    res = check(a.root, with_sha1=not a.no_sha1)
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))
    if a.used_out and not res["failed"]:
        a.used_out.write_text("".join(f"{s}\n" for s in res["used"]))
    if a.json:
        print(json.dumps(res, indent=1))
    else:
        print(f"brennan2019: {res['recordings']} recordings, {len(res['failed'])} failed {res['failed']}; "
              f"SHA1 equal to Deep Blue v2 for {res['sha1_equal']} of {res['sha1_compared']}; "
              f"size differs from v2 for {res['v2_size_differs']}, excluded {res['exclude']}; "
              f"{len(res['used'])} used of brainmagick's {res['brainmagick_recordings']}")
        pv = res["proc_v1"]
        blob = "equal" if pv["git_blob_sha1"] == V1_PROC_BLOB else f"NOT {V1_PROC_BLOB}"
        print(f"  proc/S<n>.mat against Deep Blue v1's {pv['zip']} ({pv['size']} bytes, sha256 {pv['sha256']}, git blob "
              f"{pv['git_blob_sha1']}, to SeanNobel/speech-decoding@{V1_PROC_COMMIT[:7]}'s: {blob}; "
              f"{pv['members']} proc files): {len(pv['bytes_equal'])} of {pv['compared']} byte-identical, "
              f"{len(pv['equal_in_what_brainmagick_reads'])} equal in what brainmagick reads "
              f"{pv['equal_in_what_brainmagick_reads']}, differ {pv['differ']}; unused fields differ "
              f"{pv['unused_fields_differ']}")
        for e in res["excluded"]:
            print(f"  excluded {e['recording']}: {e['reason']}")
        for s in res["v2_size_differs"]:
            v = res["per_recording"][s]["v2_size_differs"]
            print(f"  {s}: {'matches' if v['matches_proc'] else 'does not match'} the proc words (tail "
                  f"{v['tail_samples']} samples, the {v['size_matched_n']} kept size-matched "
                  f"{v['size_matched_tail_range']}; last word past v2's end: "
                  f"{v['proc_last_stop_past_v2_end']}) {'; '.join(v['reasons'])}")
        for s in res["failed"]:
            print(f"  {s}: {'; '.join(res['per_recording'][s]['problems'])}", file=sys.stderr)
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
