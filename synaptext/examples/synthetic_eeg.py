"""Synthetic EEG for the first dev run (`synaptext data example eeg-classes DIR`; README, "Your first dev run"):
generated here, never real recordings.

The minimal layout (docs/data.md): recordings.tsv, channels.tsv (three EEG channels and one EOG), one npy array per
run (channels x samples, 250 Hz) and one events TSV per run. Two participants, one session, three runs each; every run
holds 16 one-second items of two classes, `a` and `b`, alternating. Items of class `a` carry a 10 Hz rhythm on the EEG
channels (amplitude 1.5 against unit-variance noise), so a band-power classifier can tell the classes apart from the
signal, and its noise and shuffled controls cannot. The EOG channel carries noise only.
"""
import csv
from pathlib import Path

NAME = "eeg-classes"
HZ = 250.0
PARTICIPANTS = ("p01", "p02")
RUNS = ("r1", "r2", "r3")
ITEMS = 16
CLASSES = ("a", "b")
AMPLITUDE = 1.5


def _tsv(path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(cols)
        w.writerows(rows)


def eeg_classes(out, seed=0):
    """Writes the dataset into `out` (which must be empty or absent); returns a summary."""
    import numpy as np
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    rng = np.random.default_rng(seed)
    n = int(HZ * (ITEMS + 1))
    t = np.arange(int(HZ)) / HZ
    rhythm = AMPLITUDE * np.sin(2 * np.pi * 10.0 * t)
    _tsv(out / "channels.tsv", ["name", "type"], [["c1", "eeg"], ["c2", "eeg"], ["c3", "eeg"], ["v1", "eog"]])
    rows, items = [], 0
    for p in PARTICIPANTS:
        for run in RUNS:
            x = rng.standard_normal((4, n)).astype("float32")
            ev = []
            for i in range(ITEMS):
                label = CLASSES[i % 2]
                onset = 0.5 + i
                if label == "a":
                    a = int(round(onset * HZ))
                    x[:3, a:a + int(HZ)] += rhythm.astype("float32")
                ev.append([f"{onset:.3f}", "1.0", label])
            rel = f"raw/{p}_s1_{run}.npy"
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            np.save(out / rel, x)
            rows.append([p, "s1", run, rel, "npy", str(int(HZ))])
            _tsv(out / "events" / f"{p}_s1_{run}.tsv", ["onset", "duration", "label"], ev)
            items += len(ev)
    _tsv(out / "recordings.tsv", ["participant", "session", "run", "path", "format", "sampling_hz"], rows)
    return {"dir": str(out), "layout": "minimal", "modality": "eeg", "task": "classes",
            "participants": len(PARTICIPANTS), "recordings": len(rows), "items": items, "classes": list(CLASSES),
            "sampling_hz": HZ}
