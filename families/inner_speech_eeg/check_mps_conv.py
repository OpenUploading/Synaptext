"""Compares EEGNet's depthwise spatial conv on CPU and on Apple MPS (see eegnet.py). Mac only.

Compares EEGNet's depthwise spatial conv (8 -> 16 channels, kernel (128, 1), groups 8) on CPU and MPS with
identical weights. With torch 2.6.0 the outputs agree for batches up to 12 and differ (relative error ~1)
from 16 up; EEGNet trains with batch 32 and evaluates folds of 16-48 trials.
Usage: python -m families.inner_speech_eeg.check_mps_conv
"""
import torch
import torch.nn as nn


def main():
    if not torch.backends.mps.is_available():
        raise SystemExit("needs Apple MPS")
    torch.manual_seed(0)
    cpu = nn.Conv2d(8, 16, (128, 1), groups=8, bias=False)
    mps = nn.Conv2d(8, 16, (128, 1), groups=8, bias=False).to("mps")
    mps.load_state_dict(cpu.state_dict())
    print("torch", torch.__version__)
    for n in (1, 4, 8, 12, 16, 24, 32, 48):
        x = torch.randn(n, 8, 128, 321)
        a = cpu(x)
        b = mps(x.to("mps")).cpu()
        print(f"batch {n:2d}: max |cpu - mps| / max |cpu| = {float((a - b).abs().max() / a.abs().max()):.1e}")


if __name__ == "__main__":
    main()
