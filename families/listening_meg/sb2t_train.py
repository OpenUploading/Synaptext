"""E4.12, independent word decoder: SimpleB2T's isolated CNN + residual MLP ("ours") trained and tested on E4.3's split,
one word window at a time. Runs in envs/listening_meg_sb2t on a GPU, started by run_e412.py --part simpleb2t through
hpo_launch.py (no training on CPU; CUDA memory cap; peak printed at exit).

Upstream: neural-processing-lab/SimpleB2T@51ef953 (Jayalath & Parker Jones, arXiv 2609.40359). What is SimpleB2T's,
unchanged, imported from the pinned clone: the model (simpleb2t.models.ClinicalCNN around SimpleConvTimeAgg built from
assets/experiment.json "cnn", as simpleb2t.training.build("ours") builds it), the sensor layout (assets/positions.npy),
the loss (vendor SigLipLoss with models.ours.loss), the optimiser and schedule (AdamW, weight decay 0, lr 1e-4, cosine
over max_epochs = 30), the batch of 128 windows, early stopping on validation balanced top-1 with patience 10, and the
lazy-parameter warm-up before the optimiser is built. simpleb2t/vendor/ is CC BY-NC 4.0 (THIRD_PARTY_NOTICES.md); the
clone is used on the node and never committed.

What is the bench's, because SimpleB2T's own loop reads its own PNPL split and 92-word vocabulary
(simpleb2t.training.run): this loop, which reads E4.3's export (megxl_e412_export.py): E4.3's word windows (3 s from
0.5 s before each onset, MEG-XL's per-window processing, cut or padded to 150 samples), E4.3's split for the seed,
E4.3's targets (upstream MEG-XL's T5-large layer-12 vectors; SimpleB2T's own targets.npz is not used), validation on
E4.3's validation split among E4.3's 50 retrieval words, and the test scoring of run_megxl.balanced_topk (top-1 and
top-10 among the 50, balanced over words). Every training window of the split is used, whatever its word, as SimpleB2T
trains on every word.

Writes into --out: best.pt, last.pt (resume), history.json, best_test_predictions.npz and
best_test_random_noise_predictions.npz (keys predicted_embeddings, word_label, as MEG-XL writes them),
target_embeddings.npz, done.json.

    python -m families.listening_meg.hpo_launch families/listening_meg/sb2t_train.py --export <dir> --seed 42 --out <dir>
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

RETRIEVAL = 50
BATCH = 128


def simpleb2t():
    root = os.environ.get("SYNAPTEXT_SIMPLEB2T") or os.path.join(os.environ["SYNAPTEXT_ROOT"], "upstream",
                                                                 "neural-processing-lab__SimpleB2T")
    sys.path.insert(0, root)
    from simpleb2t.io import DATA, bundled
    from simpleb2t.models import ClinicalCNN
    from simpleb2t.vendor.loss import SigLipLoss
    from simpleb2t.vendor.simpleconv import SimpleConvTimeAggConfig
    return DATA, bundled, ClinicalCNN, SigLipLoss, SimpleConvTimeAggConfig


def word_rows(words: dict, segments: list[int]) -> np.ndarray:
    """Rows of the export (word windows) that belong to the given segments, in segment order."""
    keep = np.isin(words["segment"], np.asarray(segments, dtype=np.int64))
    return np.flatnonzero(keep)


def balanced_top1(pred, labels, cand):
    """Balanced top-1 among the retrieval words (labels < RETRIEVAL): SimpleB2T's validation metric on E4.3's set."""
    import torch
    keep = labels < RETRIEVAL
    if not keep.any():
        return 0.0
    guess = (torch.nn.functional.normalize(pred[keep], dim=-1) @ cand.T).argmax(-1).cpu().numpy()
    y = labels[keep].cpu().numpy()
    return float(np.mean([(guess[y == c] == c).mean() for c in np.unique(y)]))


def predict(model, x_mm, rows, positions, device, noise_seed=None):
    """Predicted embeddings for the given rows; with noise_seed, each window replaced by Gaussian noise with that
    window's own per-channel mean and SD over time (the noise-input control)."""
    import torch
    model.eval()
    out = []
    rng = None if noise_seed is None else np.random.default_rng(noise_seed)
    with torch.inference_mode():
        for s in range(0, len(rows), 512):
            x = np.asarray(x_mm[rows[s:s + 512]], dtype=np.float32)
            if rng is not None:
                m, sd = x.mean(-1, keepdims=True), x.std(-1, keepdims=True)
                x = (m + sd * rng.standard_normal(x.shape)).astype(np.float32)
            xb = torch.from_numpy(x).to(device)
            out.append(model(xb, positions.expand(len(xb), -1, -1)).float().cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-epochs", type=int, default=None, help="default: experiment.json models.ours.max_epochs")
    ap.add_argument("--smoke", action="store_true", help="1%% of the training windows, 1 epoch")
    args = ap.parse_args()
    import torch
    from torch.nn import functional as F
    DATA, bundled, ClinicalCNN, SigLipLoss, SimpleConvTimeAggConfig = simpleb2t()

    t0 = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = bundled("experiment.json")
    conf = cfg["models"]["ours"]
    max_epochs = 1 if args.smoke else (args.max_epochs or conf["max_epochs"])
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")

    x_mm = np.load(args.export / "windows.f32.npy", mmap_mode="r")
    words = dict(np.load(args.export / "words.npz"))
    split = json.loads((args.export / f"split_seed{seed}.json").read_text())
    tg = np.load(args.export / "targets.npz")
    emb = torch.from_numpy(tg["target_embeddings"]).float().to(device)
    np.savez(args.out / "target_embeddings.npz", target_embeddings=tg["target_embeddings"], words=tg["words"])
    labels_all = torch.from_numpy(words["label"].astype(np.int64))
    train = word_rows(words, split["train"])
    val = word_rows(words, split["val"])
    test = word_rows(words, split["test"])
    if args.smoke:
        train = np.random.default_rng(seed).choice(train, size=max(BATCH, len(train) // 100), replace=False)
    if x_mm.shape[1] != 306:
        raise SystemExit(f"{x_mm.shape[1]} channels; SimpleB2T's model and positions.npy are for 306")
    positions = torch.from_numpy(np.load(DATA / "positions.npy")).float().to(device)[None]
    cand = F.normalize(emb[:RETRIEVAL], dim=-1)

    cnn = SimpleConvTimeAggConfig(**cfg["cnn"]).build(n_in_channels=306, n_outputs=1024)
    model = ClinicalCNN(cnn).to(device)
    with torch.no_grad():   # as simpleb2t.training.run: materialise lazy parameters before the optimiser
        model(torch.from_numpy(np.asarray(x_mm[train[:2]], dtype=np.float32)).to(device), positions.expand(2, -1, -1))
    criterion = SigLipLoss(**conf["loss"]).to(device)
    params = [p for p in model.parameters() if not isinstance(p, torch.nn.parameter.UninitializedParameter)]
    opt = torch.optim.AdamW(params + list(criterion.parameters()), lr=conf["lr"], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=conf["max_epochs"])

    epoch, bad, best, history = 0, 0, -float("inf"), []
    last = args.out / "last.pt"
    if last.exists():   # resume after a preemption: model, optimiser, schedule, counters and RNG states
        s = torch.load(last, map_location=device, weights_only=False)
        if s["seed"] != seed or s["smoke"] != args.smoke:
            raise SystemExit(f"{last} is for seed {s['seed']}, smoke {s['smoke']}")
        model.load_state_dict(s["model"]); criterion.load_state_dict(s["criterion"])
        opt.load_state_dict(s["optimizer"]); sched.load_state_dict(s["scheduler"])
        epoch, bad, best, history = s["epoch"], s["bad"], s["best"], s["history"]
        torch.set_rng_state(s["torch_rng"].cpu()); torch.cuda.set_rng_state_all([r.cpu() for r in s["cuda_rng"]])
        print(f"sb2t: resuming at epoch {epoch} (best {best:.4f}, bad {bad})", flush=True)

    while epoch < max_epochs and bad < conf["patience"]:
        order = train[np.random.default_rng(seed + epoch).permutation(len(train))]
        batches = [order[s:s + BATCH] for s in range(0, len(order), BATCH)]
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2] = np.concatenate([batches[-2], batches.pop()])
        model.train(); criterion.train()
        loss_sum = 0.0
        for b in batches:
            rows = np.sort(b)   # memmap reads in file order; the batch is a set
            x = torch.from_numpy(np.asarray(x_mm[rows], dtype=np.float32)).to(device, non_blocking=True)
            y = labels_all[rows].to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x, positions.expand(len(x), -1, -1)), emb[y])
            if not torch.isfinite(loss):
                raise SystemExit("non-finite training loss")
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach())
        pv = torch.from_numpy(predict(model, x_mm, val, positions, device)).to(device)
        score = balanced_top1(pv, labels_all[val].to(device), cand)
        if score > best:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "epoch": epoch + 1, "val_balanced_top1": score},
                       args.out / "best.pt.tmp")
            (args.out / "best.pt.tmp").replace(args.out / "best.pt")
        else:
            bad += 1
        history.append({"epoch": epoch + 1, "loss": loss_sum / max(1, len(batches)), "val_balanced_top1": score,
                        "best": best, "bad_epochs": bad})
        print(f"sb2t: {history[-1]}", flush=True)
        sched.step()
        epoch += 1
        torch.save({"seed": seed, "smoke": args.smoke, "model": model.state_dict(),
                    "criterion": criterion.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": epoch, "bad": bad, "best": best, "history": history,
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
                   args.out / "last.pt.tmp")
        (args.out / "last.pt.tmp").replace(last)
        (args.out / "history.json").write_text(json.dumps(history, indent=1))

    b = torch.load(args.out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(b["model"])
    y_test = words["label"][test].astype(np.int64)
    np.savez(args.out / "best_test_predictions.npz", predicted_embeddings=predict(model, x_mm, test, positions, device),
             word_label=y_test)
    np.savez(args.out / "best_test_random_noise_predictions.npz",
             predicted_embeddings=predict(model, x_mm, test, positions, device, noise_seed=seed + 1000),
             word_label=y_test)
    done = {"seed": seed, "smoke": args.smoke, "best_epoch": b["epoch"], "val_balanced_top1": b["val_balanced_top1"],
            "epochs_run": epoch, "n_train_windows": int(len(train)), "n_val_windows": int(len(val)),
            "n_test_windows": int(len(test)), "secs": round(time.time() - t0)}
    tmp = args.out / "done.json.tmp"
    tmp.write_text(json.dumps(done, indent=1))
    tmp.replace(args.out / "done.json")
    print(f"sb2t: done {done}", flush=True)


if __name__ == "__main__":
    main()
