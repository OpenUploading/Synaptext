"""Readers: from a directory of recordings to a Scan (recordings, items, the files they rest on, problems found).

Two layouts (docs/data.md §2):
  * minimal@1: `recordings.tsv` at the top (participant, session, run, path; optional format, sampling_hz, tr_s,
    preprocessing, events), one events file per recording (default `events/<participant>_<session>_<run>.tsv`; a
    Praat `.TextGrid` gives word items);
  * bids-<modality>@1: a BIDS directory (`dataset_description.json` at the top), EEG, MEG, iEEG and fMRI
    (`func/*_bold.nii[.gz]`).
A reader reads each recording's header, never its samples: MNE formats through MNE (a core-env dependency); `npy`
(channels x samples) as a memory map for its shape; H5 through h5py and NIfTI through nibabel, optional extras of the
core env (`synaptext setup core --extra h5py|nibabel`). An fMRI recording's channels are its voxels and its sampling
rate is 1 / TR. Nothing is copied or written here.
"""
import csv
import json
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .keys import group_value

NA = {"", "n/a", "na", "nan", "none"}  # no value, for a number or a grouping value
LABEL_NA = {"", "n/a"}  # no value, for a label (n/a is BIDS's mark): "none" is a word, and a class name
LABEL_COLUMNS = ("label", "word", "sentence", "text", "value", "trial_type")
GROUP_COLUMNS = ("story", "sentence", "trial", "block")
CORE_COLUMNS = ("id", "participant", "session", "run", "onset_s", "duration_s", "label_sha256", "text_key_sha256")
FORMATS = {".fif": "fif", ".fif.gz": "fif", ".edf": "edf", ".bdf": "bdf", ".gdf": "gdf", ".vhdr": "brainvision",
           ".set": "eeglab", ".cnt": "cnt", ".mff": "mff", ".ds": "ctf", ".con": "kit", ".sqd": "kit", ".npy": "npy",
           ".h5": "h5", ".hdf5": "h5", ".hf5": "h5", ".nii": "nifti", ".nii.gz": "nifti"}
BIDS_DATATYPE = {"eeg": "eeg", "meg": "meg", "ieeg": "ieeg", "ecog": "ieeg", "fmri": "func"}
BIDS_SUFFIX = {"func": "bold"}  # a datatype whose files end in another suffix than its own name
TEXTGRID_TIERS = ("word", "words")
TEXTGRID_SKIP = ("", "sp", "sil", "sl")  # pauses, not words; so are {...} markers
BIDS_SKIP_DIRS = ("derivatives", "sourcedata", "code")
SSS_PROC = ("sss", "tsss")
MEGIN_FILES = ("crosstalk", "calibration")  # sub-*_acq-crosstalk_meg.fif, sub-*_acq-calibration_meg.dat: for MaxFilter
# The readers this version has, by layout and modality (docs/design/extensibility.md §6).
READERS = {("minimal", m): "minimal@1" for m in ("eeg", "meg", "ieeg", "ecog", "emg", "fmri")}
READERS.update({("bids", m): f"bids-{m}@1" for m in ("eeg", "meg", "ieeg", "ecog", "fmri")})


@dataclass
class Recording:
    participant: str
    session: str
    run: str
    path: str                  # relative to the root, POSIX
    events: str                # relative path of its events file; "" when it has none
    format: str
    declared_hz: float = None  # recordings.tsv or the BIDS sidecar
    sampling_hz: float = None  # the header
    duration_s: float = None
    n_channels: int = 0
    channels: dict = field(default_factory=dict)  # channel type -> count
    preprocessing: str = "none"
    coil_3022: int = 0         # MEG magnetometers of coil type 3022
    header_error: str = ""     # why the header could not be read (a reason, never file content)
    missing_module: str = ""   # set when the header needs a module that is not installed


@dataclass
class Item:
    participant: str
    session: str
    run: str
    index: int                 # 1-based, among the recording's items in events-file order
    onset_s: float
    duration_s: float
    label: str
    groups: dict

    def id(self, dataset):
        return f"{dataset}/{self.participant}/{self.session}/{self.run}/{self.index:06d}"


@dataclass
class Scan:
    reader: str
    layout: str
    recordings: list
    items: list
    files: list                # relative POSIX paths of every file the dataset rests on, sorted
    problems: list             # (rule id, message, refs)
    options: dict              # what the reader used: written to the card's [events]


class LayoutError(Exception):
    """The directory is not a layout this reader knows; the message says what is missing."""


class TableError(LayoutError):
    """A tab-separated file that does not read as a table. `reason` says why, without the file's name or its text."""

    def __init__(self, path, reason):
        super().__init__(f"{Path(path).name} {reason}")
        self.reason = reason


def fmt_of(path):
    name = path.name.lower()
    for ext in sorted(FORMATS, key=len, reverse=True):
        if name.endswith(ext):
            return FORMATS[ext]
    return ""


def detect_layout(root):
    root = Path(root)
    if (root / "recordings.tsv").is_file():
        return "minimal"
    if (root / "dataset_description.json").is_file():
        return "bids"
    raise LayoutError(f"{root}: neither recordings.tsv (the minimal layout) nor dataset_description.json (BIDS) "
                      "at the top")


def _refuse_rows_in_a_cell(path, line, cells, beyond=(), short=False):
    """Raises TableError when a cell holds the rows after it, or the cells after it in its own row. A value that starts
    with a double quote and is not quoted runs on to the next double quote. Its cell then holds a line break and a tab
    or, when that quote is in a row's first cell, a line break in a row longer than the header (`beyond`: the cells the
    header has no name for). When the next double quote is in the same row, the cell holds a tab and the row has fewer
    cells than the header (`short`)."""
    if any(("\n" in c or "\r" in c) and ("\t" in c or any(beyond)) for c in [*cells, *beyond]):
        raise TableError(path, f"has a value, up to line {line}, that starts with a double quote and runs over several "
                               "rows: quote the whole value and double each double quote in it (a value may hold a "
                               "tab or a line break, not both)")
    if short and any("\t" in c for c in cells):
        raise TableError(path, f"has a value on line {line} that starts with a double quote and takes in the cells after "
                               "it: quote the whole value and double each double quote in it; if it is quoted "
                               "already, write the row's empty cells too")


def read_tsv(path, quoted=True):
    """The columns and rows of a tab-separated file. A cell may be quoted, as csv.writer and pandas do it; the tables
    the toolkit stores are not (store.tsv_bytes), and are read with quoted=False."""
    r = None
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:  # Excel's UTF-8 files start with a byte-order mark
            r = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL if quoted else csv.QUOTE_NONE)
            cols, rows = r.fieldnames or [], []
            _refuse_rows_in_a_cell(path, r.line_num, cols)
            for row in r:
                beyond = row.pop(None, [])
                _refuse_rows_in_a_cell(path, r.line_num, [v or "" for v in row.values()], beyond,
                                       short=None in row.values())
                rows.append({k.strip(): (v or "").strip() for k, v in row.items()})
            return [c.strip() for c in cols], rows
    except UnicodeDecodeError:
        raise TableError(path, "is not UTF-8 text: save it as UTF-8") from None
    except csv.Error as e:  # a quote never closed in a long file ends at csv's field limit
        # line_num is still that of the last row that read
        line = f" from line {r.line_num + 1} on" if r is not None else ""
        raise TableError(path, f"does not read as a tab-separated table{line} ({e}); is a value's double quote never "
                               "closed?") from None


def _float(v):
    if v is None or str(v).strip().lower() in NA:
        return None
    return float(v)


def _rel(root, p):
    return Path(os.path.relpath(p, root)).as_posix()


def _walk(p):
    """A path's files: itself, or every file under a directory (a CTF .ds, an MFF)."""
    p = Path(p)
    if p.is_dir():
        return sorted(q for q in p.rglob("*") if q.is_file())
    return [p] if p.is_file() else []


def _siblings(p):
    """Files beside a recording that its reader opens too (BrainVision .eeg/.vmrk, EEGLAB .fdt, FIF splits)."""
    p = Path(p)
    stem = p.name.split(".")[0]
    if p.is_dir() or not p.parent.is_dir():
        return []
    return sorted(q for q in p.parent.iterdir() if q.is_file() and q != p and q.name.split(".")[0] == stem
                  and q.suffix.lower() in (".eeg", ".vmrk", ".fdt", ".dat"))


def read_header(path, fmt, declared_hz, channel_types=None, modality=None):
    """Sampling rate, duration, channel counts, SSS and coil types from a recording's header. For fMRI the
    channels are voxels and the rate is 1 / TR."""
    out = {}
    if modality == "fmri":
        return _fmri_header(path, fmt, declared_hz)
    if fmt == "npy":
        import numpy as np
        a = np.load(path, mmap_mode="r")
        if a.ndim != 2:
            raise ValueError(f"an npy recording is channels x samples; this one has {a.ndim} dimensions")
        if not declared_hz:
            raise ValueError("an npy recording needs sampling_hz in recordings.tsv")
        n_ch, n = a.shape
        types = list(channel_types or ["misc"] * n_ch)
        if len(types) != n_ch:
            raise ValueError(f"its channels table lists {len(types)} channels; the array has {n_ch}")
        out.update(sampling_hz=float(declared_hz), duration_s=n / float(declared_hz), n_channels=n_ch,
                   channels=dict(sorted(Counter(types).items())), sss=False, coil_3022=0)
        return out
    if fmt == "h5":  # LibriBrain's serialised layout: a `data` dataset (channels x samples), `sample_frequency`
        import h5py
        with h5py.File(path, "r") as f:
            d = f.get("data")
            if d is None or len(d.shape) != 2:
                raise ValueError("an h5 recording holds a 2-d `data` dataset, channels x samples")
            hz = f.attrs.get("sample_frequency")
            hz = float(hz) if hz is not None else declared_hz
            if not hz:
                raise ValueError("an h5 recording needs a sample_frequency attribute or sampling_hz in recordings.tsv")
            n_ch, n = d.shape
        types = list(channel_types or ["misc"] * n_ch)
        if len(types) != n_ch:
            raise ValueError(f"its channels table lists {len(types)} channels; the array has {n_ch}")
        out.update(sampling_hz=float(hz), duration_s=n / float(hz), n_channels=n_ch,
                   channels=dict(sorted(Counter(types).items())), sss=False, coil_3022=0)
        return out
    if fmt == "nifti":
        raise ValueError("a NIfTI file is an fMRI recording: add the dataset with --modality fmri")
    import mne
    from mne.io.constants import FIFF
    raw = mne.io.read_raw(str(path), preload=False, verbose="error")
    hz = float(raw.info["sfreq"])
    sss = any((ph.get("max_info") or {}).get("sss_info") for ph in (raw.info.get("proc_history") or []))
    coil = sum(1 for ch in raw.info["chs"] if ch["kind"] == FIFF.FIFFV_MEG_CH and int(ch["coil_type"]) == 3022)
    types = raw.get_channel_types()
    if channel_types is not None:   # a BIDS channels.tsv: its types win over the header's (EDF says "eeg" for ECoG)
        if len(channel_types) != len(types):
            raise ValueError(f"its channels.tsv lists {len(channel_types)} channels; the header has {len(types)}")
        types = channel_types
    out.update(sampling_hz=hz, duration_s=raw.n_times / hz, n_channels=len(raw.ch_names),
               channels=dict(sorted(Counter(types).items())), sss=bool(sss), coil_3022=coil)
    return out


def _fmri_header(path, fmt, declared_hz):
    """An fMRI run: a 4-d NIfTI (x, y, z, TRs; TR from pixdim[4] in its xyzt unit) or a preprocessed response array
    (`.hf5` / `.h5`: a 2-d `data` dataset, TRs x voxels, as ds003020's derivatives; TR from a `tr_s` or
    `sample_frequency` attribute, else declared)."""
    if fmt == "nifti":
        import nibabel
        img = nibabel.load(str(path))
        if len(img.shape) != 4:
            raise ValueError(f"an fMRI run is a 4-d image (x, y, z, TRs); this one has {len(img.shape)} dimensions")
        tr = float(img.header.get_zooms()[3])
        unit = img.header.get_xyzt_units()[1]
        tr *= {"msec": 1e-3, "usec": 1e-6}.get(unit, 1.0)
        hz = 1.0 / tr if tr > 0 else declared_hz
        n_t, n_vox = img.shape[3], int(img.shape[0] * img.shape[1] * img.shape[2])
    elif fmt == "h5":
        import h5py
        with h5py.File(path, "r") as f:
            d = f.get("data")
            if d is None or len(d.shape) != 2:
                raise ValueError("an fMRI response file holds a 2-d `data` dataset, TRs x voxels")
            n_t, n_vox = d.shape
            if "tr_s" in f.attrs:
                hz = 1.0 / float(f.attrs["tr_s"])
            elif "sample_frequency" in f.attrs:
                hz = float(f.attrs["sample_frequency"])
            else:
                hz = declared_hz
    else:
        raise ValueError(f"an fMRI run is NIfTI or an H5 response array (.hf5, .h5), not {fmt or 'this format'}")
    if not hz:
        raise ValueError("no TR: give RepetitionTime in the BIDS sidecar, or tr_s in recordings.tsv")
    return {"sampling_hz": float(hz), "duration_s": n_t / float(hz), "n_channels": int(n_vox),
            "channels": {"voxel": int(n_vox)}, "sss": False, "coil_3022": 0}


def fill_header(rec, root, channel_types=None, preprocessing=None, modality=None):
    try:
        h = read_header(Path(root) / rec.path, rec.format, rec.declared_hz, channel_types, modality)
    except ModuleNotFoundError as e:
        rec.missing_module = e.name or str(e)
        rec.header_error = f"needs the Python module {rec.missing_module}"
        return
    except Exception as e:  # noqa: BLE001 - any reader error is reported per recording, never raised
        rec.header_error = f"{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"
        return
    rec.sampling_hz, rec.duration_s = h["sampling_hz"], h["duration_s"]
    rec.n_channels, rec.channels, rec.coil_3022 = h["n_channels"], h["channels"], h["coil_3022"]
    if preprocessing:
        rec.preprocessing = preprocessing
    elif h["sss"]:
        rec.preprocessing = "maxfilter-sss"
    elif modality == "fmri" and rec.format == "h5" and rec.preprocessing == "none":
        rec.preprocessing = "derivative"   # a TRs x voxels response array is never raw BOLD


_TG_TOKEN = re.compile(r'"(?:[^"]|"")*"|<exists>|<absent>|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?')


def parse_textgrid(path):
    """The interval tiers of a Praat TextGrid, long or short text format: [(name, [(xmin, xmax, text)])]. Both formats
    hold the same values in the same order, so the parser reads the values and skips the keys. UTF-8 or UTF-16."""
    raw = Path(path).read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    text = re.sub(r"\b(item|intervals|points)\s*\[\s*\d*\s*\]", " ", text)   # `item [1]:` in the long format
    toks = [m.group(0) for m in _TG_TOKEN.finditer(text)]

    def string(t):
        if not t.startswith('"'):
            raise ValueError(f"expected a quoted string, found {t[:20]!r}")
        return t[1:-1].replace('""', '"')

    try:
        if string(toks[0]) != "ooTextFile" or string(toks[1]) != "TextGrid":
            raise ValueError("not a Praat TextGrid (ooTextFile, TextGrid)")
        pos = 4
        if toks[pos] == "<absent>":
            return []
        pos += toks[pos] == "<exists>"
        tiers = []
        for _ in range(int(float(toks[pos]))):
            pos += 1
            cls, name = string(toks[pos]), string(toks[pos + 1])
            pos += 4   # class, name, xmin, xmax
            n = int(float(toks[pos]))
            if cls == "IntervalTier":
                iv = [(float(toks[pos + 1 + 3 * i]), float(toks[pos + 2 + 3 * i]), string(toks[pos + 3 + 3 * i]))
                      for i in range(n)]
                tiers.append((name, iv))
                pos += 3 * n
            else:          # a TextTier: (time, mark) points
                pos += 2 * n
        return tiers
    except (IndexError, ValueError) as e:
        raise ValueError(f"not a readable Praat TextGrid ({e})") from None


class EventsReader:
    """Reads events files into items with one set of options, which it settles from the first file it reads."""

    def __init__(self, label_column=None, item_column=None, item_values=(), group_columns=None):
        self.label_column = label_column
        self.item_column = item_column
        self.item_values = list(item_values or [])
        self.group_columns = None if group_columns is None else list(group_columns)
        self.duration_column = "duration"

    def options(self):
        return {"label_column": self.label_column or "", "item_column": self.item_column or "",
                "item_values": self.item_values, "group_columns": self.group_columns or [],
                "duration_column": self.duration_column}

    def _settle(self, cols):
        if not self.label_column:
            found = [c for c in LABEL_COLUMNS if c in cols]
            if not found:
                raise LayoutError(f"no label column: none of {', '.join(LABEL_COLUMNS)} in the events file; pass "
                                  "--label-column")
            self.label_column = found[0]
        if self.group_columns is None:
            self.group_columns = [c for c in GROUP_COLUMNS if c in cols and c != self.label_column]
        clash = [c for c in self.group_columns if c in CORE_COLUMNS]
        if clash:
            raise LayoutError(f"grouping columns may not be named {', '.join(clash)}")

    def read(self, path, rec, problems, ref):
        if Path(path).suffix.lower() == ".textgrid":
            return self._read_textgrid(path, rec, problems, ref)
        try:
            cols, rows = read_tsv(path)
        except TableError as e:
            problems.append(("events_readable", f"{ref}: its events file {e.reason}", [ref]))
            return []
        if self.label_column is None or self.group_columns is None:
            self._settle(cols)
        need = ["onset", self.label_column] + ([self.item_column] if self.item_column else []) + self.group_columns
        missing = [c for c in need if c not in cols]
        if missing:
            problems.append(("events_readable", f"{ref}: the events file lacks the columns {', '.join(missing)}",
                             [ref]))
            return []
        items, bad = [], 0
        for row in rows:
            if self.item_column and row.get(self.item_column, "") not in self.item_values:
                continue
            try:
                onset = _float(row.get("onset"))
                dur = _float(row.get(self.duration_column)) if self.duration_column in cols else None
            except ValueError:
                onset = None
            if onset is None:
                bad += 1
                continue
            label = row.get(self.label_column, "")
            label = "" if label.lower() in LABEL_NA else label
            groups = {c: ("" if row.get(c, "").lower() in NA else group_value(row.get(c, ""))) for c in self.group_columns}
            items.append(Item(rec.participant, rec.session, rec.run, len(items) + 1, onset, dur, label, groups))
        if bad:
            problems.append(("events_readable", f"{ref}: {bad} item rows without a numeric onset", [ref]))
        return items

    def _read_textgrid(self, path, rec, problems, ref):
        """Word items from a TextGrid's word tier (`--label-column` names another tier): one per interval with a
        word, pauses (empty, sp, sil) and {...} markers left out. Its story is the file's name up to the first '.'
        (ds003020 names each TextGrid after its story)."""
        try:
            tiers = parse_textgrid(path)
        except ValueError as e:
            problems.append(("events_readable", f"{ref}: {e}", [ref]))
            return []
        by_name = {name.lower(): (name, iv) for name, iv in tiers}
        want = [self.label_column.lower()] if self.label_column else list(TEXTGRID_TIERS)
        found = next((by_name[w] for w in want if w in by_name), None)
        if found is None:
            have = ", ".join(n for n, _ in tiers) or "none"
            problems.append(("events_readable", f"{ref}: its TextGrid has no tier named {' or '.join(want)} (it has "
                                                f"{have}; --label-column names one)", [ref]))
            return []
        if self.label_column is None:
            self.label_column = found[0]
        if self.group_columns is None:
            self.group_columns = ["story"]
        story = group_value(Path(path).name.split(".")[0])
        items = []
        for xmin, xmax, text in found[1]:
            word = text.strip()
            if word.lower() in TEXTGRID_SKIP or (word.startswith("{") and word.endswith("}")):
                continue
            groups = {c: story if c == "story" else "" for c in self.group_columns}
            dur = round(xmax - xmin, 9)   # 2.4 - 2.0 is 0.3999999999999999 in floats
            items.append(Item(rec.participant, rec.session, rec.run, len(items) + 1, xmin, dur, word, groups))
        return items


def _channel_types(path):
    if not path.is_file():
        return None
    cols, rows = read_tsv(path)
    if "type" not in cols:
        return None
    return [r["type"].lower() or "misc" for r in rows]


def read_minimal(root, modality, ev, preprocessing=None):
    root = Path(root)
    cols, rows = read_tsv(root / "recordings.tsv")
    missing = [c for c in ("participant", "session", "run", "path") if c not in cols]
    if missing:
        raise LayoutError(f"recordings.tsv lacks the columns {', '.join(missing)}")
    recs, items, files, problems = [], [], {"recordings.tsv"}, []
    for n, row in enumerate(rows, 1):
        ref = f"recording {n}"
        p = root / row["path"]
        try:
            declared = _float(row.get("sampling_hz"))
            tr = _float(row.get("tr_s"))   # fMRI: the repetition time, in seconds
            if tr:
                declared = 1.0 / tr
        except ValueError:
            declared = None
            problems.append(("sampling_consistent", f"{ref}: sampling_hz or tr_s is not a number", [ref]))
        evp = row.get("events") or f"events/{row['participant']}_{row['session']}_{row['run']}.tsv"
        rec = Recording(row["participant"], row["session"], row["run"], Path(row["path"]).as_posix(),
                        evp if (root / evp).is_file() else "", row.get("format") or fmt_of(p), declared,
                        preprocessing=row.get("preprocessing") or "none")
        recs.append(rec)
        if not p.exists():
            problems.append(("files_match", f"{ref}: its file is missing", [ref]))
            rec.header_error = "missing file"
            continue
        files.update(_rel(root, q) for q in _walk(p) + _siblings(p))
        types = None
        # npy and h5 carry no channel types; EDF and BrainVision carry none for iEEG (they say eeg)
        if rec.format in ("npy", "h5") or (modality in ("ieeg", "ecog") and rec.format in ("edf", "brainvision")):
            for c in (p.with_name(p.name[:-len(p.suffix)] + "_channels.tsv"), root / "channels.tsv"):
                if c.is_file():
                    files.add(_rel(root, c))
                    types = _channel_types(c)
                    break
        fill_header(rec, root, types, preprocessing or (row.get("preprocessing") or None), modality)
        if rec.events:
            files.add(rec.events)
            items += ev.read(root / rec.events, rec, problems, ref)
    return recs, items, sorted(files), problems


_ENT = re.compile(r"^([a-zA-Z]+)-([a-zA-Z0-9]+)$")


def bids_entities(name, suffix):
    stem = name.split(f"_{suffix}.")[0]
    out = []
    for part in stem.split("_"):
        m = _ENT.match(part)
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def read_bids(root, modality, ev, preprocessing=None):
    root = Path(root)
    dtype = BIDS_DATATYPE[modality]
    suffix = BIDS_SUFFIX.get(dtype, dtype)
    found = []
    for p in sorted(root.glob(f"sub-*/**/{dtype}/*_{suffix}.*")):
        if not fmt_of(p) or p.suffix in (".json", ".tsv"):
            continue
        ents = bids_entities(p.name, suffix)
        e = dict(ents)
        if modality == "meg" and "task" not in e and e.get("acq") in MEGIN_FILES:
            continue
        split = e.get("split")
        if split and int(split) != 1:
            continue
        found.append((p, ents))
    if not found:
        raise LayoutError(f"no {dtype} recordings (sub-*/[ses-*/]{dtype}/*_{suffix}.<ext>) under {root}")
    recs, items, problems = [], [], []
    for n, (p, ents) in enumerate(found, 1):
        ref = f"recording {n}"
        e = dict(ents)
        rest = [(k, v) for k, v in ents if k not in ("sub", "ses", "split")]
        base = "_".join(f"{k}-{v}" for k, v in ents if k != "split")
        sidecar = p.with_name(f"{base}_{suffix}.json")
        if not sidecar.is_file() and "task" in e:
            sidecar = root / f"task-{e['task']}_{suffix}.json"
        declared = None
        key = "RepetitionTime" if modality == "fmri" else "SamplingFrequency"
        if sidecar.is_file():
            try:
                v = _float(json.loads(sidecar.read_text(encoding="utf-8")).get(key))
                declared = (1.0 / v if v else None) if modality == "fmri" else v
            except (ValueError, TypeError, ZeroDivisionError):
                problems.append(("sampling_consistent", f"{ref}: its sidecar's {key} is not a number", [ref]))
        evp = p.with_name(f"{base}_events.tsv")
        rec = Recording(f"sub-{e['sub']}", f"ses-{e['ses']}" if "ses" in e else "-",
                        "_".join(f"{k}-{v}" for k, v in rest) or "-", _rel(root, p),
                        _rel(root, evp) if evp.is_file() else "", fmt_of(p), declared,
                        preprocessing="maxfilter-sss" if e.get("proc") in SSS_PROC else "none")
        recs.append(rec)
        types = None
        if dtype == "ieeg":   # iEEG channel types (ecog, seeg, ...) are in channels.tsv, not in EDF or BrainVision
            types = _channel_types(p.with_name(f"{base}_channels.tsv"))
        fill_header(rec, root, types, preprocessing, modality)
        if rec.events:
            items += ev.read(evp, rec, problems, ref)
    return recs, items, bids_files(root), problems


def bids_files(root):
    root = Path(root)
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel = Path(dirpath).relative_to(root)
        if rel == Path("."):
            dirnames[:] = [d for d in dirnames if d not in BIDS_SKIP_DIRS and not d.startswith(".")]
        else:
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        out += [(rel / f).as_posix() for f in filenames if not f.startswith(".")]
    return sorted(out)


def scan(root, modality, layout="auto", label_column=None, item_column=None, item_values=(), group_columns=None,
         preprocessing=None):
    """Reads the directory; raises LayoutError when it is not a layout this version reads."""
    root = Path(root)
    layout = detect_layout(root) if layout == "auto" else layout
    reader = READERS.get((layout, modality))
    if reader is None:
        raise LayoutError(f"no {layout} reader for {modality} in this version")
    ev = EventsReader(label_column, item_column, item_values, group_columns)
    fn = read_minimal if layout == "minimal" else read_bids
    recs, items, files, problems = fn(root, modality, ev, preprocessing)
    opts = ev.options()
    opts.update(layout=layout, preprocessing=preprocessing or "")
    return Scan(reader, layout, recs, items, files, problems, opts)
