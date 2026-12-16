"""Run one of Angrick et al.'s training scripts with Python, numpy and torch seeded first (E10.2).

    python angrick_seeded.py --seed N <script.py> [script args...]

The authors' training scripts set no seed, so two runs differ in their initial weights and in the order of their
shuffled batches. The bench trains each model with seeds 0, 1 and 2: this wrapper seeds the global generators, puts
the script's folder first on sys.path (as `python script.py` would) and runs it as __main__, unchanged. cuDNN's LSTM
kernels are not made deterministic, so a seed fixes the draws, not every last bit of the weights.
"""

import random
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    if len(sys.argv) < 4 or sys.argv[1] != "--seed":
        sys.exit("usage: angrick_seeded.py --seed N <script.py> [args...]")
    seed, script = int(sys.argv[2]), Path(sys.argv[3]).resolve()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    sys.argv = [str(script), *sys.argv[4:]]
    sys.path[0] = str(script.parent)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
