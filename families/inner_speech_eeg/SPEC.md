# SPEC — inner speech EEG (Nieto et al. 2022)

| item | value | status |
|---|---|---|
| Dataset | OpenNeuro ds003626, `derivatives/` only: 10 participants × 3 sessions, MNE epochs (128 EEG + 8 EXG channels, 256 Hz) and pickled event arrays; 150 files, 7.2 GB | verified (S3 listing 2026-12-03) |
| Download | `bash families/inner_speech_eeg/download.sh` → `$SYNAPTEXT_DATA/ds003626` (public S3, no login, resumable, size-checked) | verified |
| Code | ported from the survey's leakage-audit code, `silent_speech/leakage_audit/src` in its repository, which is not public (no external upstream) | — |
| Targets | our own leakage-audit results, `pipeline/published/targets.csv` rows `nieto-h1-*` | verified (copied from `h1_summary.json`) |
| Compute | CPU only for H1/H2/H6/H7; H4 (EEGNet) needs one GPU | estimate |

## Requirements

System packages for this family's setup (families/SETUP.md, "System packages"), once per machine:

```bash
sudo apt-get install coreutils findutils
```

Also uv and the `synaptext` CLI. `bash families/inner_speech_eeg/setup.sh need <experiment>` lists anything still missing.

## Runs (one `run` issue each)

1. **H1 split unit** — trial-CV vs session held-out (1,000 within-session permutations) vs LOSO, inner and pronounced. `python -m families.inner_speech_eeg.run_h1`. Criterion: every summary value within 0.5 points of the audit.
2. H2 window leakage — leaky vs trial-grouped sub-window CV.
3. H6 peripheral channels — EXG-only, EEG-only, EXG regressed out, fused.
4. H4 EEGNet — trial-CV and session held-out (GPU).

## Controls

Within-session label permutation (null distribution per participant), trial-grouped windowing, EXG-only decoding as a peripheral-leak control.
