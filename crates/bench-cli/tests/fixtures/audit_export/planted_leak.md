Table: Leakage and shortcut audit of example-planted-leak with Synaptext 0.1.0 (commit 151b88b); record 20261211T081505Z-audit.

| Check | Measured (balanced_accuracy) | Compared with | p | Outcome |
|---|---|---|---|---|
| Split leakage (held-out unit: trial) | 237 of 240 test rows share a trial | 0 | – | fail |
| Pairing permutation null | 0.8333 | null mean 0.2507 (q95 0.3000) | 0.000999 | pass |
| Per-group nulls | 2 of 2 groups with p < 0.05 | – | – | pass |
| Noise-input control | 0.8333 | 0.8333 | 0.606 | fail |

We audited example-planted-leak with Synaptext 0.1.0 (commit 151b88b) [@synaptext] on its test predictions. The classification predictions were scored by balanced_accuracy on 240 test items, with the trial as the held-out unit and 5 folds. Dataset: synthetic: 2 participants x 40 trials x 3 windows, 4 classes (examples/audit/make_synthetic.py). Every test used α = 0.05, 1000 permutations and seed 0. Split leakage (held-out unit: trial): 237 of 240 test rows share their trial with the training set of the same fold (5 of 5 folds). Pairing permutation null: balanced_accuracy 0.8333 vs pairing null mean 0.2507 (q95 0.3000, 1000 permutations within participant); p = 0.000999. Per-group nulls: 2 of 2 participant groups have p < 0.05 on their own. Noise-input control: real 0.8333 vs noise input 0.8333: real does not beat it (paired swap test p = 0.606); the control itself is beyond the null's 95% range: the decoder scores without neural signal. Outcome: flagged; checks that did not pass: Split leakage (held-out unit: trial); Noise-input control. Audit record: 20261211T081505Z-audit.

```bibtex
@software{synaptext,
  title   = {Synaptext},
  author  = {Zhou, Xinliang},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/OpenUploading/Synaptext},
  doi     = {10.5281/zenodo.25258291},
  note    = {commit 151b88b}
}
```
