"""E4.12, CPU stage in envs/listening_meg_xl: E4.3's word windows, split and targets for the independent decoder, and
the model-free timing-cue check. Trains nothing (run_e412.py --part export starts it with --device cpu).

It builds MEG-XL's own LibriBrain dataset exactly as upstream's hashed-split branch does
(brainstorm/evaluate_criss_cross_word_classification.py at 97da041 with the patch series; the YAML's sessions, 150 s
segments of 50 words, 3 s windows from 0.5 s before each onset, 0.1-40 Hz, 50 Hz), from the preprocessing cache E4.3's
prepare stage filled, and writes into --out:

  windows.f32.npy    float32 .npy memmap [n_words, 306, 150]: every word window of every segment as MEG-XL
                     receives it (after its per-window baseline, robust scaling and clipping), in segment order
                     (about 70 GB for 7,599 segments, an estimate). MEG-XL's windows are 149 to 151 samples long
                     (int() of start and end separately); here each is cut or zero-padded at the end to 150, the only
                     change.
  words.npz          per word: segment, position in segment, vocabulary label (upstream's frequency-ordered vocabulary
                     of all segments, so label < 50 is E4.3's retrieval set); and the channel names
  segments.json      per segment: recording, segment index in the recording, number of words, first and last onset
  split_seed<s>.json upstream's split for seed s: hash_sentence_to_split on the segment text salted with s, incomplete
                     training segments dropped, the training split subsampled to train_pct with random_split seeded by
                     s (as upstream), and the counts, which run_e412.py compares with E4.3's record
  targets.npz        the vocabulary and its T5-large layer-12 embeddings from upstream's generate_word_embeddings (a hit
                     in E4.3's T5 cache: no T5 is run)
  cue.json           the timing-cue check: for the first --cue-segments test segments of the first seed, the fraction
                     of adjacent word pairs whose onset interval recover_lag reads back exactly from the two processed
                     windows (synthetic_windows.cue_recovery), for the MEG, joint synthetic and isolated synthetic input

    python -m families.listening_meg.megxl_e412_export --tree <libribrain> --cache <megxl_cache> --out <dir>
        [--seeds 42,43,44] [--train-pct 1.0] [--workers 16] [--cue-segments 200] [--synthetic-seed 4120]
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from families.listening_meg import synthetic_windows as sw

LENGTH = 150   # 3 s at 50 Hz


def upstream():
    """MEG-XL's evaluation module and LibriBrain dataset class from the patched clone on sys.path."""
    import brainstorm.evaluate_criss_cross_word_classification as ev
    from brainstorm.data.libribrain_word_aligned_dataset import LibriBrainWordAlignedDataset
    return ev, LibriBrainWordAlignedDataset


def load_config(up_dir: Path):
    from omegaconf import OmegaConf
    return OmegaConf.load(up_dir / "configs" / "eval_criss_cross_word_classification_libribrain.yaml")


def build_dataset(cls, cfg, tree: Path, cache: Path):
    """The dataset of upstream's hashed-split branch, with the same arguments."""
    tasks = cfg.data.get("tasks")
    return cls(data_root=str(tree), subjects=list(cfg.data.subjects), sessions=list(cfg.data.all_sessions),
               tasks=list(tasks) if tasks else None, segment_length=cfg.data.segment_length,
               subsegment_duration=cfg.data.subsegment_duration, words_per_segment=cfg.data.words_per_segment,
               window_onset_offset=cfg.data.window_onset_offset, cache_dir=str(cache / "preproc"),
               l_freq=cfg.data.l_freq, h_freq=cfg.data.h_freq, target_sfreq=cfg.data.target_sfreq,
               max_channel_dim=cfg.data.max_channel_dim, allow_incomplete_segments=True)


def split_for(ev, ds, cfg, seed: int, train_pct: float) -> dict:
    """Upstream's hashed split for one seed, in global segment indices (the code of its hashed-split branch)."""
    import torch
    from torch.utils.data import random_split
    train, val, test, skipped = [], [], [], 0
    idx = 0
    for groups in ds.word_groups:
        for g in groups:
            words = [w["word"] for w in g]
            s = ev.hash_sentence_to_split(words, list(cfg.data.split_ratios), seed)
            if s == "train":
                if len(g) == cfg.data.words_per_segment:
                    train.append(idx)
                else:
                    skipped += 1
            elif s == "val":
                val.append(idx)
            else:
                test.append(idx)
            idx += 1
    n = int(train_pct * len(train))
    sub, _ = random_split(train, [n, len(train) - n], generator=torch.Generator().manual_seed(seed))
    kept = [train[i] for i in sub.indices]
    return {"seed": seed, "train_pct": train_pct, "train": kept, "val": val, "test": test,
            "counts": {"segments_total": idx, "train_segments": len(train), "val_segments": len(val),
                       "test_segments": len(test), "train_incomplete_skipped": skipped, "train_subsampled": n}}


def vocabulary(ds) -> list[str]:
    """Upstream's vocabulary: every word of every segment, most frequent first (Counter.most_common order)."""
    from collections import Counter
    c = Counter()
    for groups in ds.word_groups:
        for g in groups:
            c.update(w["word"] for w in g)
    return [w for w, _ in c.most_common()]


def fit(x: np.ndarray) -> np.ndarray:
    """A window cut or zero-padded at the end to LENGTH samples."""
    out = np.zeros((x.shape[0], LENGTH), dtype=np.float32)
    n = min(LENGTH, x.shape[1])
    out[:, :n] = x[:, :n]
    return out


def windows_of(sample: dict) -> list[np.ndarray]:
    meg = sample["meg"].numpy()
    return [meg[:, b["start_sample"]:b["end_sample"]] for b in sample["subsegment_boundaries"]]


def export_windows(ds, vocab: list[str], out: Path, workers: int) -> dict:
    import torch
    lookup = {w: i for i, w in enumerate(vocab)}
    n_words = sum(len(g) for groups in ds.word_groups for g in groups)
    n_ch = int(ds[0]["meg"].shape[0])
    mm = np.lib.format.open_memmap(out / "windows.f32.npy", mode="w+", dtype=np.float32,
                                   shape=(n_words, n_ch, LENGTH))
    seg, pos, lab, lengths = (np.zeros(n_words, np.int32) for _ in range(4))
    segments = []
    loader = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers)
    row = 0
    t0 = time.time()
    for i, sample in enumerate(loader):
        rec_idx, group_idx = ds.segment_index[i]
        g = ds.word_groups[rec_idx][group_idx]
        for k, (w, x) in enumerate(zip(sample["words"], windows_of(sample))):
            mm[row] = fit(x)
            seg[row], pos[row], lab[row], lengths[row] = i, k, lookup[w], x.shape[1]
            row += 1
        segments.append({"recording": int(rec_idx), "segment": int(group_idx), "words": len(g),
                         "first_onset": float(g[0]["onset"]), "last_onset": float(g[-1]["onset"])})
        if i % 500 == 0:
            print(f"export: segment {i} of {len(ds)} ({time.time() - t0:.0f}s)", flush=True)
    mm.flush()
    if row != n_words:
        raise SystemExit(f"export wrote {row} windows, expected {n_words}")
    names = ds.recordings[0].get("filtered_channels", [])
    np.savez(out / "words.npz", segment=seg, position=pos, label=lab, length=lengths,
             channel_names=np.array(names))
    (out / "segments.json").write_text(json.dumps(segments))
    return {"n_words": int(n_words), "n_channels": n_ch, "n_segments": len(segments),
            "window_lengths": {str(int(v)): int(c) for v, c in zip(*np.unique(lengths, return_counts=True))},
            "secs": round(time.time() - t0)}


def cue_check(ds, test: list[int], n_segments: int, synthetic_seed: int) -> dict:
    """cue_recovery for the MEG, joint synthetic and isolated synthetic input of the first n_segments test segments
    (fixed synthetic seeds, as the validation and test segments of a run get)."""
    out = {}
    sfreq = float(ds.target_sfreq)
    for mode in (None, "joint", "isolated"):
        ds.synthetic_input, ds.synthetic_seed = mode, synthetic_seed
        pairs = rec = 0
        shared = []
        for i in test[:n_segments]:
            sample = ds[i]
            rec_idx, group_idx = ds.segment_index[i]
            g = ds.word_groups[rec_idx][group_idx]
            bounds = [(int(w["window_start"] * sfreq), int(w["window_end"] * sfreq)) for w in g]
            r = sw.cue_recovery(windows_of(sample), bounds)
            pairs, rec = pairs + r["pairs"], rec + r["recovered"]
            shared.append(sw.shared_fraction(bounds))
        out[mode or "meg"] = {"segments": min(n_segments, len(test)), "pairs": pairs, "recovered": rec,
                              "fraction": rec / pairs if pairs else None,
                              "mean_shared_fraction": float(np.mean(shared)) if shared else None}
        print(f"cue check {mode or 'meg'}: {out[mode or 'meg']}", flush=True)
    ds.synthetic_input = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--cache", required=True, type=Path, help="E4.3's megxl_cache (preproc/, t5/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--upstream", required=True, type=Path, help="the patched MEG-XL worktree")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--train-pct", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cue-segments", type=int, default=200)
    ap.add_argument("--synthetic-seed", type=int, default=4120)
    ap.add_argument("--skip-windows", action="store_true", help="split, targets and cue check only")
    args = ap.parse_args()
    sys.path.insert(0, str(args.upstream))
    ev, cls = upstream()
    cfg = load_config(args.upstream)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ds = build_dataset(cls, cfg, args.tree, args.cache)
    seeds = [int(s) for s in args.seeds.split(",")]
    splits = {}
    for s in seeds:
        sp = split_for(ev, ds, cfg, s, args.train_pct)
        (args.out / f"split_seed{s}.json").write_text(json.dumps(sp))
        splits[s] = sp["counts"]
    vocab = vocabulary(ds)
    emb = ev.generate_word_embeddings(vocab, vocab_size=len(vocab), layer=cfg.t5.layer,
                                      cache_dir=str(args.cache / "t5"), device="cpu", dataset_type="libribrain")
    np.savez(args.out / "targets.npz", words=np.array(vocab), target_embeddings=emb.float().numpy())
    info = {"vocabulary_size": len(vocab),
            "vocabulary_sha256": hashlib.sha256(" ".join(vocab).encode()).hexdigest(), "splits": splits}
    if not args.skip_windows:
        info["windows"] = export_windows(ds, vocab, args.out, args.workers)
    info["cue"] = cue_check(ds, json.loads((args.out / f"split_seed{seeds[0]}.json").read_text())["test"],
                            args.cue_segments, args.synthetic_seed)
    info["cue_note"] = (f"test segments of seed {seeds[0]}; a pair counts when its windows share >= "
                        f"{sw.MIN_SHARED} samples; chance about 1 / (window length - {sw.MIN_SHARED} + 1)")
    info["secs"] = round(time.time() - t0)
    (args.out / "export.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    os.environ.setdefault("MNE_FORCE_SERIAL", "true")
    main()
