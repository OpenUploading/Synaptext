"""Synthetic recordings for `synaptext data add` (docs/data.md): small, generated, never real data.

  python examples/datacard/make_synthetic.py OUT [--layout LAYOUT] [--break RULE]

minimal: an EEG dataset in the minimal layout, 2 participants x 1 session x 2 runs, npy arrays (4 channels x 8 s at
250 Hz) with a channels table, and sentence items with a `story` and a `sentence` grouping column.
bids-meg: a BIDS MEG dataset, 2 participants x 1 session x 1 run of FIF (3 magnetometers, 2 gradiometers, 6 s at
200 Hz), word items. Needs MNE.
bids-fmri (needs nibabel), minimal-fmri (`.hf5` derivatives and TextGrids; needs h5py), bids-ieeg (ECoG in EDF and
sEEG in BrainVision, written by hand): see their functions.

--break makes the fixture break one rule of `synaptext data check`, to test that the rule fires:
  onset (an item starts after its recording ends), label (an item has an empty label), code (a participant code
  with a space and an @), run (two recordings of p01 have the run code r1), sampling (a FIF recording whose header
  rate differs from recordings.tsv; needs MNE),
  coil3022 (bids-meg: magnetometers of coil type 3022 and no SSS), words (bids-meg: a label with two tokens).
The words are made up ("w03 w11 w07"): no text from any corpus.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

STORIES = ("s1", "s2")


def _tsv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)


def sentence(i):
    return " ".join(f"w{(i * 7 + k * 3) % 13:02d}" for k in range(3 + i % 3))


def minimal(out, broken=None, participants=("p01", "p02")):
    out = Path(out)
    rng = np.random.default_rng(0)
    hz, seconds = 250.0, 8
    _tsv(out / "channels.tsv", ["name", "type"], [["c1", "eeg"], ["c2", "eeg"], ["c3", "eeg"], ["v1", "eog"]])
    rows = []
    for p in participants:
        code = "john doe@lab" if broken == "code" and p == participants[0] else p
        for run in ("r1", "r2"):
            rel = f"raw/{p}_s1_{run}.npy"
            if broken == "sampling" and p == participants[0] and run == "r1":
                rel = f"raw/{p}_s1_{run}_raw.fif"
                _fif(out / rel, hz=hz, seconds=seconds)
                rows.append([code, "s1", run, rel, "fif", "500"])
            else:
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                np.save(out / rel, rng.standard_normal((4, int(hz * seconds))).astype("float32"))
                listed = "r1" if broken == "run" and p == participants[0] else run
                rows.append([code, "s1", listed, rel, "npy", str(int(hz))])
            ev = []
            for i in range(6):
                k = i + (0 if run == "r1" else 6)
                ev.append([f"{0.5 + i:.3f}", "0.9", sentence(k), STORIES[k % 2], sentence(k)])
            if broken == "onset" and p == participants[0] and run == "r1":
                ev[-1][0] = "100.0"
            if broken == "label" and p == participants[0] and run == "r1":
                ev[0][2] = "n/a"
            _tsv(out / "events" / f"{code}_s1_{run}.tsv", ["onset", "duration", "label", "story", "sentence"], ev)
    _tsv(out / "recordings.tsv", ["participant", "session", "run", "path", "format", "sampling_hz"], rows)
    return out


def _fif(path, hz=200.0, seconds=6, mags=3, grads=2, coil=None):
    import mne
    info = mne.create_info([f"MAG{i}" for i in range(mags)] + [f"GRAD{i}" for i in range(grads)] + ["STI"],
                           hz, ["mag"] * mags + ["grad"] * grads + ["stim"])
    if coil is not None:
        for ch in info["chs"][:mags]:
            ch["coil_type"] = coil
    data = np.random.default_rng(1).standard_normal((len(info.ch_names), int(hz * seconds))) * 1e-12
    path.parent.mkdir(parents=True, exist_ok=True)
    mne.io.RawArray(data, info, verbose="error").save(str(path), overwrite=True, verbose="error")


def bids_meg(out, broken=None, sss=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_description.json").write_text('{"Name": "synthetic", "BIDSVersion": "1.8.0"}\n')
    _tsv(out / "participants.tsv", ["participant_id"], [["sub-01"], ["sub-02"]])
    for sub in ("01", "02"):
        d = out / f"sub-{sub}" / "ses-1" / "meg"
        proc = "_proc-sss" if sss else ""
        base = f"sub-{sub}_ses-1_task-listen_run-01{proc}"
        _fif(d / f"{base}_meg.fif", coil=3022 if broken == "coil3022" else None)
        (d / f"{base}_meg.json").write_text('{"SamplingFrequency": 200}\n')
        ev = [[f"{0.2 + 0.5 * i:.3f}", "0.3", f"w{(i * 5) % 11:02d}", "word"] for i in range(10)]
        ev.append(["5.5", "0.1", "beep", "tone"])
        if broken == "words":
            ev[2][2] = "w01 w02"
        _tsv(d / f"{base}_events.tsv", ["onset", "duration", "word", "trial_type"], ev)
    return out


def textgrid(path, words, xmax, short=False):
    """A Praat TextGrid with one interval tier `word`: `words` is [(xmin, xmax, text)], gaps filled with ""."""
    iv, t = [], 0.0
    for a, b, w in words:
        if a > t:
            iv.append((t, a, ""))
        iv.append((a, b, w))
        t = b
    if t < xmax:
        iv.append((t, xmax, ""))
    if short:
        lines = ['"ooTextFile"', '"TextGrid"', "", "0", f"{xmax}", "<exists>", "1", '"IntervalTier"', '"word"', "0",
                 f"{xmax}", str(len(iv))]
        for a, b, w in iv:
            lines += [f"{a}", f"{b}", f'"{w}"']
    else:
        lines = ['File type = "ooTextFile"', 'Object class = "TextGrid"', "", "xmin = 0", f"xmax = {xmax}",
                 "tiers? <exists>", "size = 1", "item []:", "    item [1]:", '        class = "IntervalTier"',
                 '        name = "word"', "        xmin = 0", f"        xmax = {xmax}",
                 f"        intervals: size = {len(iv)}"]
        for n, (a, b, w) in enumerate(iv, 1):
            lines += [f"        intervals [{n}]:", f"            xmin = {a}", f"            xmax = {b}",
                      f'            text = "{w}"']
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _story_words(k, n=8, step=1.5):
    return [(round(2.0 + i * step, 3), round(2.0 + i * step + 0.4, 3), f"w{(k * 3 + i * 5) % 17:02d}")
            for i in range(n)]


def _nifti(path, tr=2.0, trs=20, grid=(4, 4, 3)):
    import nibabel
    img = nibabel.Nifti1Image(np.random.default_rng(2).standard_normal((*grid, trs)).astype("float32"), np.eye(4))
    img.header.set_zooms((3.0, 3.0, 3.0, tr))
    img.header.set_xyzt_units("mm", "sec")
    path.parent.mkdir(parents=True, exist_ok=True)
    nibabel.save(img, str(path))


def _hf5(path, trs=20, voxels=48, tr=None):
    import h5py
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("data", data=np.random.default_rng(3).standard_normal((trs, voxels)).astype("float32"))
        if tr is not None:
            f.attrs["tr_s"] = tr


def bids_fmri(out, broken=None):
    """BIDS fMRI: 2 participants x 2 stories (task-<story>), a 4x4x3 grid x 20 TRs of 2 s, word events. Needs
    nibabel. broken: tr (one run of sub-01 has a TR of 1.5 s, in its header and sidecar), sidecar (a sidecar says
    1.5 s, the header 2 s)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_description.json").write_text('{"Name": "synthetic", "BIDSVersion": "1.8.0"}\n')
    _tsv(out / "participants.tsv", ["participant_id"], [["sub-01"], ["sub-02"]])
    for sub in ("01", "02"):
        for k, story in enumerate(("storya", "storyb")):
            d = out / f"sub-{sub}" / "ses-1" / "func"
            base = f"sub-{sub}_ses-1_task-{story}"
            tr = 1.5 if broken == "tr" and sub == "01" and k == 1 else 2.0
            _nifti(d / f"{base}_bold.nii.gz", tr=tr)
            side = 1.5 if broken == "sidecar" and sub == "01" and k == 0 else tr
            (d / f"{base}_bold.json").write_text(f'{{"RepetitionTime": {side}, "TaskName": "{story}"}}\n')
            ev = [[f"{a:.3f}", f"{b - a:.3f}", w, story] for a, b, w in _story_words(k)]
            _tsv(d / f"{base}_events.tsv", ["onset", "duration", "word", "story"], ev)
    return out


def minimal_fmri(out, broken=None):
    """Minimal-layout fMRI as preprocessed derivatives: 2 participants x 2 stories, `.hf5` response arrays (20 TRs x
    48 voxels, TR 2 s in recordings.tsv) and one TextGrid per story (`stories/<story>.TextGrid`, one long and one
    short format). Needs h5py. broken: voxels (one run of p01 has 40 voxels), onset (a word of storyb ends after its
    run, 40 s), tr (one run of p01 declares a TR of 1.5 s and holds it in the file)."""
    out = Path(out)
    for k, story in enumerate(("storya", "storyb")):
        words = _story_words(k) + ([(40.5, 41.0, "w16")] if broken == "onset" and k == 1 else [])
        textgrid(out / "stories" / f"{story}.TextGrid", words, max(42.0, words[-1][1]), short=k == 1)
    rows = []
    for p in ("p01", "p02"):
        for k, story in enumerate(("storya", "storyb")):
            rel = f"responses/{p}/{story}.hf5"
            odd = p == "p01" and k == 1
            tr = 1.5 if broken == "tr" and odd else 2.0
            _hf5(out / rel, voxels=40 if broken == "voxels" and odd else 48, tr=1.5 if broken == "tr" and odd else None)
            rows.append([p, "s1", story, rel, "h5", f"{tr}", f"stories/{story}.TextGrid"])
    _tsv(out / "recordings.tsv", ["participant", "session", "run", "path", "format", "tr_s", "events"], rows)
    return out


def _edf(path, names, hz=256, seconds=10):
    """A minimal EDF (int16, one 1-s record per second), written by hand: no writer package needed."""
    n, ns = int(hz), len(names)
    head = "0".ljust(8) + "X X X X".ljust(80) + "Startdate 01-JAN-2020 X X X".ljust(80) + "01.01.20" + "00.00.00"
    head += str(256 * (ns + 1)).ljust(8) + "".ljust(44) + str(seconds).ljust(8) + "1".ljust(8) + str(ns).ljust(4)
    fields = [(16, names), (80, [""] * ns), (8, ["uV"] * ns), (8, ["-3200"] * ns), (8, ["3200"] * ns),
              (8, ["-32768"] * ns), (8, ["32767"] * ns), (80, [""] * ns), (8, [str(n)] * ns), (32, [""] * ns)]
    for width, vals in fields:
        head += "".join(v.ljust(width) for v in vals)
    data = (np.random.default_rng(4).standard_normal((seconds, ns, n)) * 1000).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(head.encode("ascii") + data.tobytes())


def _brainvision(path, names, hz=500, seconds=10):
    """A minimal BrainVision triple (.vhdr, .vmrk, float32 .eeg), written by hand."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.name[:-len(".vhdr")]
    chans = "\n".join(f"Ch{i}={c},,1,µV" for i, c in enumerate(names, 1))
    path.write_text("Brain Vision Data Exchange Header File Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\n"
                    f"DataFile={stem}.eeg\nMarkerFile={stem}.vmrk\nDataFormat=BINARY\n"
                    f"DataOrientation=MULTIPLEXED\nNumberOfChannels={len(names)}\nSamplingInterval={1e6 / hz:g}\n\n"
                    f"[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n[Channel Infos]\n{chans}\n", encoding="utf-8")
    path.with_name(f"{stem}.vmrk").write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\n"
        f"DataFile={stem}.eeg\n\n[Marker Infos]\nMk1=New Segment,,1,1,0\n", encoding="utf-8")
    data = np.random.default_rng(5).standard_normal((int(hz * seconds), len(names))).astype("<f4")
    path.with_name(f"{stem}.eeg").write_bytes(data.tobytes())


def bids_ieeg(out, broken=None):
    """BIDS iEEG: sub-01 ECoG in EDF (4 ECOG + 1 EOG at 256 Hz), sub-02 sEEG in BrainVision (4 SEEG + 1 EOG at
    500 Hz), 10 s each, channels.tsv and electrodes.tsv, word events. broken: channels (sub-01's channels.tsv lists
    one channel fewer than its EDF), onset (a word of sub-02 starts at 12 s)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_description.json").write_text('{"Name": "synthetic", "BIDSVersion": "1.8.0"}\n')
    _tsv(out / "participants.tsv", ["participant_id"], [["sub-01"], ["sub-02"]])
    for sub, kind, hz, ext in (("01", "ECOG", 256, "edf"), ("02", "SEEG", 500, "vhdr")):
        d = out / f"sub-{sub}" / "ses-1" / "ieeg"
        base = f"sub-{sub}_ses-1_task-listen_run-01"
        names = [f"{kind[0]}{i}" for i in range(1, 5)] + ["EOG1"]
        (_edf if ext == "edf" else _brainvision)(d / f"{base}_ieeg.{ext}", names, hz=hz)
        (d / f"{base}_ieeg.json").write_text(f'{{"SamplingFrequency": {hz}, "iEEGReference": "average"}}\n')
        listed = names[:-1] if broken == "channels" and sub == "01" else names
        _tsv(d / f"{base}_channels.tsv", ["name", "type", "units", "low_cutoff", "high_cutoff"],
             [[c, "EOG" if c.startswith("EOG") else kind, "uV", "n/a", "n/a"] for c in listed])
        _tsv(d / f"sub-{sub}_ses-1_electrodes.tsv", ["name", "x", "y", "z", "size"],
             [[c, f"{i * 0.01:.2f}", "0.00", "0.00", "4"] for i, c in enumerate(names[:-1])])
        ev = [[f"{0.5 + i:.3f}", "0.4", f"w{(i * 4) % 9:02d}"] for i in range(8)]
        if broken == "onset" and sub == "02":
            ev.append(["12.000", "0.4", "w01"])
        _tsv(d / f"{base}_events.tsv", ["onset", "duration", "word"], ev)
    return out


def minimal_ieeg(out, broken=None):
    """Minimal-layout ECoG: one participant, two runs of EDF (4 ECOG + 1 EOG at 256 Hz, 10 s) with their types in a
    top-level channels.tsv, word events."""
    out = Path(out)
    _tsv(out / "channels.tsv", ["name", "type"], [["E1", "ecog"], ["E2", "ecog"], ["E3", "ecog"], ["E4", "ecog"],
                                                  ["EOG1", "eog"]])
    rows = []
    for run in ("r1", "r2"):
        rel = f"raw/p01_s1_{run}.edf"
        _edf(out / rel, ["E1", "E2", "E3", "E4", "EOG1"])
        rows.append(["p01", "s1", run, rel, "edf", "256"])
        ev = [[f"{0.5 + i:.3f}", "0.4", f"w{(i * 4 + (run == 'r2')) % 9:02d}"] for i in range(8)]
        _tsv(out / "events" / f"p01_s1_{run}.tsv", ["onset", "duration", "word"], ev)
    _tsv(out / "recordings.tsv", ["participant", "session", "run", "path", "format", "sampling_hz"], rows)
    return out


LAYOUTS = {"minimal": minimal, "bids-meg": bids_meg, "bids-fmri": bids_fmri, "minimal-fmri": minimal_fmri,
           "bids-ieeg": bids_ieeg, "minimal-ieeg": minimal_ieeg}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--layout", default="minimal", choices=tuple(LAYOUTS))
    ap.add_argument("--break", dest="broken")
    ap.add_argument("--sss", action="store_true", help="bids-meg: name the files proc-sss")
    a = ap.parse_args(argv)
    LAYOUTS[a.layout](a.out, a.broken, **({"sss": a.sss} if a.layout == "bids-meg" else {}))
    print(a.out)


if __name__ == "__main__":
    main()
