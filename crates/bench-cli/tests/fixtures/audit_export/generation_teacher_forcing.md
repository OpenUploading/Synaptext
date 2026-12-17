Table: Leakage and shortcut audit of example-generation-teacher-forcing with Synaptext 0.1.0 (commit 65ef293); record 20261211T083847Z-audit.

| Check | Measured (bleu1) | Compared with | p | Outcome |
|---|---|---|---|---|
| Split leakage (held-out unit: sentence) | 0 of 120 test rows share a sentence | 0 | – | pass |
| Pairing permutation null | 0.8757 | null mean 0.1398 (q95 0.1627) | 0.000999 | pass |
| Per-group nulls | 2 of 2 groups with p < 0.05 | – | – | pass |
| Noise-input control | 0.8757 | 0.8704 | 0.138 | fail |
| Shuffled-input control (another item's input) | 0.8757 | 0.8770 | 0.656 | fail |
| All-zero-input control | 0.8757 | 0.8757 | 0.605 | fail |
| Same text with and without the signal | noise input: 108 of 120 items; another item's input: 108 of 120 items; all-zero input: 110 of 120 items | at most 50% | – | fail |
| Distinct outputs | 110 distinct of 120 items | at least 10% | – | pass |
| Decoding mode | teacher forcing | autoregressive | – | fail |

Table: Text metrics of example-generation-teacher-forcing on the real input and on each control input; each metric over all predictions of a seed (pooled).

| Input | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-1 F | WER |
|---|---|---|---|---|---|---|
| real input | 0.8757 | 0.8121 | 0.7522 | 0.7005 | 0.8756 | 0.1296 |
| noise input | 0.8704 | 0.8020 | 0.7384 | 0.6846 | 0.8705 | 0.1349 |
| all-zero input | 0.8757 | 0.8172 | 0.7628 | 0.7164 | 0.8753 | 0.1283 |
| another item's input | 0.8770 | 0.8169 | 0.7590 | 0.7083 | 0.8772 | 0.1270 |

We audited example-generation-teacher-forcing with Synaptext 0.1.0 (commit 65ef293) [@synaptext] on its test predictions. The generation predictions were scored by bleu1 on 120 test items, with the sentence as the held-out unit and 5 folds. Dataset: synthetic: 60 sentences x 2 participants (examples/audit/make_synthetic.py). Every test used α = 0.05, 1000 permutations and seed 0. Split leakage (held-out unit: sentence): no sentence is in both train and test of a fold (5 folds). Pairing permutation null: bleu1 0.8757 vs pairing null mean 0.1398 (q95 0.1627, 1000 permutations within participant); p = 0.000999. Per-group nulls: 2 of 2 participant groups have p < 0.05 on their own. Noise-input control: real 0.8757 vs noise input 0.8704: real does not beat it (paired swap test p = 0.138); the control itself is beyond the null's 95% range: the decoder scores without neural signal. Shuffled-input control (another item's input): real 0.8757 vs another item's input 0.8770: real does not beat it (paired swap test p = 0.656); the control itself is beyond the null's 95% range: the decoder scores without neural signal. All-zero-input control: real 0.8757 vs all-zero input 0.8757: real does not beat it (paired swap test p = 0.605); the control itself is beyond the null's 95% range: the decoder scores without neural signal. Same text with and without the signal: 108 of 120 items get the same text from noise input as from the real input; 110 of 120 items get the same text from all-zero input as from the real input; 108 of 120 items get the same text from another item's input as from the real input (case and spacing ignored; at most 50% allowed). Distinct outputs: 110 to 110 distinct predictions for 120 test items per seed. Decoding mode: scored with teacher forcing; the reference text is an input. Outcome: flagged; checks that did not pass: Noise-input control; Shuffled-input control (another item's input); All-zero-input control; Same text with and without the signal; Decoding mode. Audit record: 20261211T083847Z-audit.

```bibtex
@software{synaptext,
  title   = {Synaptext},
  author  = {Zhou, Xinliang},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/OpenUploading/Synaptext},
  doi     = {10.5281/zenodo.25258291},
  note    = {commit 65ef293}
}
```
