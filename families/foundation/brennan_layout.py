"""E9.3: NEMAR nm000180 laid out as NeuralFetch's Brennan2019Hierarchical reads Deep Blue v2.

families/foundation/SPEC.md §6, "E9.3 in detail".

NeuralFetch 0.5.0's loader reads, under <study>/download/:
  S<nn>.vhdr (+ the .eeg and .vmrk it names)   Deep Blue v2's BrainVision recordings
  easycapM10-acti61_elec.sfp                   the electrode positions
  timelock-preprocessing/S<nn>.mat             v2's proc.zip, extracted
  AliceChapterOne-EEG.csv                      the word table
  audio/DownTheRabbitHoleFinal_SoundFile<i>.wav
It downloads them through Globus, which needs credentials; Deep Blue answers scripted downloads with a Cloudflare
challenge. The bench reads NEMAR nm000180 instead (`synaptext fetch brennan2019`, E4.6's manifest; the electrode file from
`synaptext fetch brennan2019_elec`), and this script links those files into the layout above. It copies no data: every file
is a symbolic link, except each S<nn>.vhdr, a copy of NEMAR's header whose DataFile and MarkerFile lines name the
linked S<nn>.eeg and S<nn>.vmrk (BrainVision headers name their data file; NEMAR's say sub-<nnn>_...). Nothing else in
a header changes. NEMAR's sub-<nnn> is Deep Blue's S<nn> (NEMAR's code/convert_brennan2019.py; listening_meg SPEC).

Usage: python -I families/foundation/brennan_layout.py NEMAR_DIR DEEPBLUE_DIR ELEC_DIR OUT_STUDY_DIR [--check]
  NEMAR_DIR     $SYNAPTEXT_DATA/brennan2019/nm000180
  DEEPBLUE_DIR  $SYNAPTEXT_DATA/brennan2019/deepblue (Deep Blue's own AliceChapterOne-EEG.csv)
  ELEC_DIR      $SYNAPTEXT_DATA/brennan2019_elec
  OUT_STUDY_DIR $SYNAPTEXT_DATA/_neuralbench/Brennan2019Nemar (the study class's folder under NeuralBench's DATA_DIR)
--check: exit 0 when the layout is complete and its layout.json matches the inputs, 1 when not; writes nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ELEC = "easycapM10-acti61_elec.sfp"
CSV = "AliceChapterOne-EEG.csv"
N_WAV = 12
WAV = "DownTheRabbitHoleFinal_SoundFile{}.wav"
# NeuralFetch 0.5.0 Brennan2019Hierarchical.iter_timelines: S01-S49 minus these; 33 remain. NEMAR has 31 of them.
NO_PROC = {"S28", "S29", "S31", "S33", "S46", "S47", "S49"}
BAD_QUALITY = {"S02", "S24", "S26", "S27", "S30", "S32", "S34", "S35", "S36"}
LOADER = sorted({f"S{i:02d}" for i in range(1, 50)} - NO_PROC - BAD_QUALITY)
EXPECTED_MISSING = {"S04", "S16"}   # Deep Blue lists them; NEMAR nm000180 has no recording of either


def deepblue_name(sub: str) -> str:
    """sub-005 -> S05"""
    m = re.fullmatch(r"sub-(\d{3})", sub)
    if not m:
        raise ValueError(sub)
    return f"S{int(m.group(1)):02d}"


def rewrite_header(text: str, name: str) -> str:
    """NEMAR's header with DataFile and MarkerFile naming <name>.eeg and <name>.vmrk; every other line unchanged."""
    out, seen = [], set()
    for line in text.splitlines(keepends=True):
        key = line.split("=", 1)[0]
        if key in ("DataFile", "MarkerFile") and "=" in line:
            end = line[len(line.rstrip("\r\n")):]
            line = f"{key}={name}.{'eeg' if key == 'DataFile' else 'vmrk'}{end}"
            seen.add(key)
        out.append(line)
    if seen != {"DataFile", "MarkerFile"}:
        raise ValueError(f"header for {name} lacks {sorted({'DataFile', 'MarkerFile'} - seen)}")
    return "".join(out)


def plan(nemar: Path, deepblue: Path, elec: Path) -> tuple[dict[str, Path], dict]:
    """{path under download/: source file}, and the facts layout.json records. Raises on anything missing."""
    links: dict[str, Path] = {}
    recordings = {}
    for vhdr in sorted(nemar.glob("sub-*/eeg/sub-*_task-alicelistening_eeg.vhdr")):
        sub = vhdr.name.split("_", 1)[0]
        s = deepblue_name(sub)
        for ext in ("eeg", "vmrk"):
            f = vhdr.with_suffix(f".{ext}")
            if not f.is_file():
                raise SystemExit(f"{f} is missing")
            links[f"{s}.{ext}"] = f
        recordings[s] = sub
    used = [s for s in LOADER if s in recordings]
    missing = sorted(set(LOADER) - set(recordings))
    if set(missing) != EXPECTED_MISSING:
        raise SystemExit(f"of the loader's {len(LOADER)} recordings, NEMAR lacks {missing}, not "
                         f"{sorted(EXPECTED_MISSING)}: check the download")
    proc = sorted((nemar / "sourcedata" / "proc").glob("S*.mat"))
    for f in proc:
        links[f"timelock-preprocessing/{f.name}"] = f
    for s in used:
        if f"timelock-preprocessing/{s}.mat" not in links:
            raise SystemExit(f"no proc file for {s} under {nemar / 'sourcedata' / 'proc'}")
    for i in range(1, N_WAV + 1):
        f = nemar / "stimuli" / WAV.format(i)
        if not f.is_file():
            raise SystemExit(f"{f} is missing")
        links[f"audio/{WAV.format(i)}"] = f
    for rel, f in ((CSV, deepblue / CSV), (ELEC, elec / ELEC)):
        if not f.is_file():
            raise SystemExit(f"{f} is missing")
        links[rel] = f
    facts = {"recordings_used": {s: recordings[s] for s in used}, "laid_out_not_used": sorted(set(recordings) - set(used)),
             "loader_recordings_missing": missing, "n_proc": len(proc), "n_wav": N_WAV,
             "electrode_file_sha256": hashlib.sha256((elec / ELEC).read_bytes()).hexdigest()}
    return links, facts


def headers(nemar_links: dict[str, Path]) -> dict[str, str]:
    """{S<nn>.vhdr: rewritten header text}"""
    out = {}
    for rel, eeg in nemar_links.items():
        if rel.endswith(".eeg") and "/" not in rel:
            name = rel[:-4]
            text = eeg.with_suffix(".vhdr").read_bytes().decode("latin-1")   # bytes: keep NEMAR's CRLF
            out[f"{name}.vhdr"] = rewrite_header(text, name)
    return out


def complete(study: Path, links: dict[str, Path], hdrs: dict[str, str], facts: dict) -> bool:
    dl = study / "download"
    try:
        if json.loads((study / "layout.json").read_text()) != facts:
            return False
    except (OSError, ValueError):
        return False
    for rel, src in links.items():
        p = dl / rel
        if not p.is_symlink() or Path(p.readlink()) != src.resolve():
            return False
    return all((dl / rel).is_file() and (dl / rel).read_bytes() == text.encode("latin-1") for rel, text in hdrs.items())


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in args
    args = [a for a in args if a != "--check"]
    if len(args) != 4:
        print(__doc__, file=sys.stderr)
        return 2
    nemar, deepblue, elec, study = map(Path, args)
    try:
        links, facts = plan(nemar, deepblue, elec)
    except SystemExit as e:
        if check:
            return 1
        raise
    hdrs = headers(links)
    if check:
        return 0 if complete(study, links, hdrs, facts) else 1
    dl = study / "download"
    for rel, src in links.items():
        p = dl / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_symlink() or p.exists():
            p.unlink()
        p.symlink_to(src.resolve())
    for rel, text in hdrs.items():
        (dl / rel).write_bytes(text.encode("latin-1"))
    (study / "layout.json").write_text(json.dumps(facts, indent=1, sort_keys=True) + "\n")
    if not complete(study, links, hdrs, facts):
        raise SystemExit(f"layout under {dl} is incomplete after writing it")
    print(f"brennan_layout: {len(facts['recordings_used'])} recordings of the loader's {len(LOADER)} "
          f"(missing {', '.join(facts['loader_recordings_missing'])}), {facts['n_proc']} proc files, "
          f"{N_WAV} wavs, the word table and the electrode file under {dl}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
