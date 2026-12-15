"""Compact EEGNet-style CNN (Lawhern et al. 2018 architecture family) for H4.

Ported from Neural-to-Text-Research silent_speech/leakage_audit/src/eegnet.py. Architecture, optimiser,
early stopping and the order of random draws are unchanged. The changes: the device is an argument (the audit
picked MPS when available, else CPU), CPU threads are capped and CPU kernels deterministic, GPU memory is capped
per process, and fit_predict also returns per-fold info (epochs run, best epoch, best validation accuracy).

temporal conv -> depthwise spatial conv -> separable conv -> linear. Trained with early stopping on a
validation split carved from the TRAINING fold only; standardisation uses training-fold statistics only.

Do not run this on Apple MPS. With torch 2.6.0 on MPS, the depthwise spatial conv (kernel (128, 1), groups 8)
returns outputs that differ from CPU's for batches of 16 or more (check_mps_conv.py). The audit's H4 numbers were
computed on MPS, and this port runs on CUDA (a setup difference of E1.6). On the same Mac, the audit's training
loop gives the audit's pronounced trial-CV accuracies on MPS but about 13 points higher on CPU (participants 2, 4,
7, 10 checked), in line with this port on CUDA (record results/inner_speech_eeg/eegnet_h4/20261204T023726Z-h4.json).
"""
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score


GPU_MEM_GIB = 3.5  # allocator cap per process; with the CUDA context (~0.5 GiB) each process stays under 4 GiB


def setup_torch(device: str) -> None:
    """Thread caps for a shared CPU (docs/protocol.md §2), deterministic kernels, and a per-process GPU memory cap.

    On a GPU the caching allocator is capped at SYNAPTEXT_GPU_MEM_GIB (default GPU_MEM_GIB) per process, so that a
    card shared under the share gate (synaptext/gpu.py) is never squeezed: 5 processes stay under 20 GiB.
    """
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set in this process
        pass
    if device == "cpu":
        torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cap = float(os.environ.get("SYNAPTEXT_GPU_MEM_GIB", GPU_MEM_GIB)) * 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap / torch.cuda.get_device_properties(0).total_memory), 0)


def gpu_peak_mib() -> float | None:
    return torch.cuda.max_memory_reserved() / 2 ** 20 if torch.cuda.is_initialized() else None


class EEGNet(nn.Module):
    def __init__(self, n_ch, n_times, n_classes=4, F1=8, D=2, F2=16, k1=32, drop=0.5):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, k1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1),
                                nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
                                nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.b2 = nn.Sequential(nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                                nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)),
                                nn.Dropout(drop))
        with torch.no_grad():
            n = self.b2(self.b1(torch.zeros(1, 1, n_ch, n_times))).numel()
        self.fc = nn.Linear(n, n_classes)

    def forward(self, x):
        return self.fc(self.b2(self.b1(x.unsqueeze(1))).flatten(1))


def _std(Xtr):
    m = Xtr.mean(axis=(0, 2), keepdims=True)
    s = Xtr.std(axis=(0, 2), keepdims=True) + 1e-6
    return m, s


def fit_predict(Xtr, ytr, Xte, epochs=150, lr=1e-3, batch=32, seed=0, patience=25, val_frac=0.2, device="cpu"):
    """Train on Xtr (with an internal validation split for early stopping), predict Xte.

    Returns (predictions, info) where info records the epochs run and the best validation accuracy.
    """
    dev = torch.device(device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, s = _std(Xtr)
    Xtr = (Xtr - m) / s
    Xte = (Xte - m) / s
    idx = rng.permutation(len(ytr))
    nv = max(8, int(val_frac * len(ytr)))
    va, tr = idx[:nv], idx[nv:]
    net = EEGNet(Xtr.shape[1], Xtr.shape[2]).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    best, best_state, bad, best_ep, ep = -1, None, 0, -1, -1
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(net(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = balanced_accuracy_score(ytr[va], net(Xt[va]).argmax(1).cpu().numpy())
        if acc > best:
            best, bad, best_ep, best_state = acc, 0, ep, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net(torch.tensor(Xte, dtype=torch.float32, device=dev)).argmax(1).cpu().numpy()
    return pred, {"epochs_run": ep + 1, "best_epoch": best_ep + 1, "best_val_bacc": float(best)}


def eegnet_bacc(Xtr, ytr, Xte, yte, **kw):
    pred, info = fit_predict(Xtr, ytr, Xte, **kw)
    return float(balanced_accuracy_score(yte, pred)), info
