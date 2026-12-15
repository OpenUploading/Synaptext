Table: Leakage and shortcut audit of example-honest with Synaptext 0.1.0 (commit 151b88b); record 20261211T081506Z-audit.

| Check | Measured (balanced_accuracy) | Compared with | p | Outcome |
|---|---|---|---|---|
| Split leakage (held-out unit: trial) | 0 of 160 test rows share a trial | 0 | – | pass |
| Pairing permutation null | 1.0000 | null mean 0.5000 (q95 0.5625) | 0.000999 | pass |
| Per-group nulls | 2 of 2 groups with p < 0.05 | – | – | pass |
| Noise-input control | 1.0000 | 0.5000 | 0.000999 | pass |
| All-zero-input control | 1.0000 | 0.5000 | 0.000999 | pass |
| Peripheral-channels-only control | 1.0000 | 0.4250 | 0.000999 | pass |
| Refit null (labels permuted, model refitted) | 1.0000 | refit null mean 0.4717 | 0.0196 | pass |

We audited example-honest with Synaptext 0.1.0 (commit 151b88b) [@synaptext], which ran its fit_predict function on every fold and under every control, and refitted it on permuted labels. The classification predictions were scored by balanced_accuracy on 160 test items, with the trial as the held-out unit and 5 folds. Dataset: synthetic: 2 classes with a covariance difference on channels 0-5; 6-7 are noise (examples/audit/make_synthetic.py). Every test used α = 0.05, 1000 permutations, 50 refits and seed 0. Split leakage (held-out unit: trial): no trial is in both train and test of a fold (5 folds). Pairing permutation null: balanced_accuracy 1.0000 vs pairing null mean 0.5000 (q95 0.5625, 1000 permutations within participant); p = 0.000999. Per-group nulls: 2 of 2 participant groups have p < 0.05 on their own. Noise-input control: real 1.0000 vs noise input 0.5000: real beats it (paired swap test p = 0.000999). All-zero-input control: real 1.0000 vs all-zero input 0.5000: real beats it (paired swap test p = 0.000999). Peripheral-channels-only control: real 1.0000 vs peripheral (EOG/EMG) channels alone 0.4250: real beats it (paired swap test p = 0.000999). Refit null (labels permuted, model refitted): balanced_accuracy 1.0000 vs refit null mean 0.4717 (50 refits on permuted labels); p = 0.0196. Outcome: pass. Audit record: 20261211T081506Z-audit.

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
