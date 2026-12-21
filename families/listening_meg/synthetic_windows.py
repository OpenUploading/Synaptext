"""E4.12: synthetic word windows for MEG-XL's word retrieval, and a model-free check of the timing cue they carry.

E4.3's input to MEG-XL is, for each 50-word segment, one 3 s window per word, starting 0.5 s before the word's onset,
cut from the continuous 50 Hz recording at sample bounds (int(start * 50), int(end * 50)) and processed window by window
(baseline, robust scaling, clipping). Neighbouring words are a few hundred milliseconds apart, so neighbouring windows
share most of their samples, shifted by the onset difference: a model that sees all windows of a segment at once can
read the intervals between words from the shared samples alone (Jayalath & Parker Jones, arXiv 2609.40359, Section
2.2). E4.12 replaces the MEG with a signal that is unrelated to the stimulus, in two ways
(families/listening_meg/SPEC.md, "E4.12"):

  joint      one continuous synthetic signal per segment, long enough for all its windows, cut at the windows' own
             sample bounds: neighbouring windows share samples exactly as the MEG windows do;
  isolated   one synthetic signal per window: the same bounds and lengths, no sample shared between windows.

The signal is SimpleB2T's generator (neural-processing-lab/SimpleB2T@51ef953, simpleb2t/synthetic.py, MIT):
`pulse_stream`, a stationary field of Gaussian-smoothed random pulses (three widths, 3 Hz in total, pulse times shared
across channels, amplitudes drawn per channel, fixed population scale) at 50 Hz. It is imported from the pinned clone,
not copied. Its own `pulse_windows` (cut at onsets, baseline, clip) is not used: MEG-XL's dataset applies its own
per-window processing to these windows exactly as to MEG windows (patches/megxl_02_synthetic_input.diff).

This module needs numpy only, except `pulse_stream_fn`, which imports torch and the SimpleB2T clone when called (in
envs/listening_meg_xl, inside MEG-XL's DataLoader workers). Every window function takes the stream as an argument,
so the windowing and the cue check are tested without torch (tests/test_listening_meg_e412.py).
"""
from __future__ import annotations

import os
from typing import Callable, Sequence

import numpy as np

SFREQ = 50.0            # MEG-XL's target_sfreq, and SimpleB2T's generator rate
MODES = ("joint", "isolated")
SIMPLEB2T = "neural-processing-lab/SimpleB2T@51ef95347877b788ea8e6f6704c8a5cc2f606115"
SIMPLEB2T_CLONE = "neural-processing-lab__SimpleB2T"   # under $SYNAPTEXT_ROOT/upstream (families/listening_meg/upstream.lock)
MIN_SHARED = 25         # samples (0.5 s) two windows must share before the cue check compares them

# stream(n_streams, n_channels, length) -> float array [n_streams, n_channels, length]
Stream = Callable[[int, int, int], np.ndarray]


def window_bounds(onsets_s: Sequence[float], offset_s: float = -0.5, duration_s: float = 3.0,
                  sfreq: float = SFREQ) -> list[tuple[int, int]]:
    """Sample bounds of each word's window, as MEG-XL's LibriBrain dataset computes them: start = onset + offset, end =
    start + duration, each converted with int(t * sfreq) on its own (so a window may be one sample shorter or longer
    than duration * sfreq)."""
    out = []
    for t in onsets_s:
        start = float(t) + offset_s
        out.append((int(start * sfreq), int((start + duration_s) * sfreq)))
    return out


def _check(bounds: Sequence[tuple[int, int]]) -> None:
    if not bounds:
        raise ValueError("no windows")
    for s, e in bounds:
        if e <= s:
            raise ValueError(f"empty window {(s, e)}")


def joint(bounds: Sequence[tuple[int, int]], n_channels: int, stream: Stream) -> list[np.ndarray]:
    """One continuous signal for the whole segment, each window cut at its own bounds (relative to the first start):
    two windows that overlap in time hold the same samples of the same signal."""
    _check(bounds)
    first = min(s for s, _ in bounds)
    length = max(e for _, e in bounds) - first
    x = np.asarray(stream(1, n_channels, length))[0]
    return [np.array(x[:, s - first:e - first], dtype=np.float32) for s, e in bounds]


def isolated(bounds: Sequence[tuple[int, int]], n_channels: int, stream: Stream) -> list[np.ndarray]:
    """One signal per window, with the window's own length: nothing is shared between windows."""
    _check(bounds)
    longest = max(e - s for s, e in bounds)
    x = np.asarray(stream(len(bounds), n_channels, longest))
    return [np.array(x[i, :, :e - s], dtype=np.float32) for i, (s, e) in enumerate(bounds)]


def segment_seed(base: int, rec_idx: int, group_idx: int) -> int:
    """The fixed seed of one validation or test segment (recording index, segment index within the recording), so
    its synthetic signal is the same in every epoch, every seed's run and every invocation."""
    return int(np.random.SeedSequence([int(base), int(rec_idx), int(group_idx)]).generate_state(1, np.uint64)[0]
               % (2**62))


def simpleb2t_root() -> str:
    """The pinned SimpleB2T clone (setup.sh env E4.12 clones it); SYNAPTEXT_SIMPLEB2T overrides the path."""
    return os.environ.get("SYNAPTEXT_SIMPLEB2T") or os.path.join(os.environ["SYNAPTEXT_ROOT"], "upstream",
                                                                 SIMPLEB2T_CLONE)


def pulse_stream_fn(seed: int) -> Stream:
    """SimpleB2T's pulse_stream on CPU with a torch generator seeded by `seed`, as a numpy Stream."""
    import sys
    import torch
    root = simpleb2t_root()
    if root not in sys.path:
        sys.path.insert(0, root)
    from simpleb2t.synthetic import pulse_stream  # simpleb2t/__init__.py imports nothing

    gen = torch.Generator().manual_seed(int(seed))

    def stream(n: int, channels: int, length: int) -> np.ndarray:
        with torch.no_grad():
            return pulse_stream(n, channels, length, gen).numpy()

    return stream


def synthetic_subsegments(mode: str, bounds: Sequence[tuple[int, int]], n_channels: int, seed: int,
                          stream: Stream | None = None) -> list[np.ndarray]:
    """The raw (unprocessed) windows of one segment in `mode`; MEG-XL's dataset then processes each as it would a MEG
    window. `stream` defaults to SimpleB2T's generator seeded by `seed`."""
    if mode not in MODES:
        raise ValueError(f"synthetic_input must be one of {MODES}, not {mode!r}")
    s = stream or pulse_stream_fn(seed)
    return joint(bounds, n_channels, s) if mode == "joint" else isolated(bounds, n_channels, s)


# ---- what the windows share, and whether the onset intervals can be read back from them -----------------------------

def shared_samples(bounds: Sequence[tuple[int, int]]) -> list[int]:
    """Samples each window shares in time with the next one (0 when they do not overlap)."""
    return [max(0, min(e0, e1) - max(s0, s1)) for (s0, e0), (s1, e1) in zip(bounds, bounds[1:])]


def shared_fraction(bounds: Sequence[tuple[int, int]]) -> float:
    """Mean over adjacent pairs of the shared samples as a fraction of the shorter window."""
    sh = shared_samples(bounds)
    if not sh:
        return 0.0
    return float(np.mean([n / min(e0 - s0, e1 - s1)
                          for n, (s0, e0), (s1, e1) in zip(sh, bounds, bounds[1:])]))


def _overlap_score(a: np.ndarray, b: np.ndarray, lag: int) -> float:
    """Mean over channels of the Pearson correlation between a[:, lag:] and b[:, :n] on their common length n.
    Correlation is unchanged by a per-channel shift and positive scale, which is what MEG-XL's per-window baseline
    and robust scaling apply to each window."""
    n = min(a.shape[1] - lag, b.shape[1])
    x, y = a[:, lag:lag + n].astype(np.float64), b[:, :n].astype(np.float64)
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    den = np.sqrt((x * x).sum(1) * (y * y).sum(1))
    ok = den > 0
    if not ok.any():
        return float("-inf")
    return float(np.mean((x * y).sum(1)[ok] / den[ok]))


def recover_lag(a: np.ndarray, b: np.ndarray, min_shared: int = MIN_SHARED) -> int:
    """The lag (samples, >= 0) at which window b best continues window a over their shared samples: the argmax of the
    overlap correlation over every lag that leaves at least min_shared samples in common (a correlation version of the
    squared-difference search of arXiv 2609.40359, Eq. 4)."""
    lags = range(0, a.shape[1] - min_shared + 1)
    scores = [_overlap_score(a, b, k) for k in lags]
    return int(np.argmax(scores))


def cue_recovery(windows: Sequence[np.ndarray], bounds: Sequence[tuple[int, int]],
                 min_shared: int = MIN_SHARED) -> dict:
    """For each adjacent pair whose windows share at least min_shared samples: is the true start difference (the
    onset interval in samples) the lag recover_lag reads from the two windows alone? Returns the pairs checked and
    the fraction recovered exactly. Chance is about 1 / (window length - min_shared + 1)."""
    hit = n = 0
    for (wa, wb), (s0, e0), (s1, e1) in zip(zip(windows, windows[1:]), bounds, bounds[1:]):
        d = s1 - s0
        if d < 0 or min(e0, e1) - max(s0, s1) < min_shared:
            continue
        n += 1
        hit += int(recover_lag(wa, wb, min_shared) == d)
    return {"pairs": n, "recovered": hit, "fraction": (hit / n) if n else None}
