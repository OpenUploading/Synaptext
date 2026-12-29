# Intracranial (ECoG / sEEG) speech and language decoding: family spec

Status: E10.1 and E10.2 have run (records under `results/intracranial/`). This file
records the candidates found on 2026-12-14, what is public for each, and the setup of E10.1 and E10.2.

Every candidate below was checked for three things: the authors' code is public, the data can be downloaded with no
account, agreement or request, and the paper gives a value the bench can set its measured value beside. A dataset
behind an agreement or "on request" is listed and not started.

## Requirements

System packages for this family's setup (families/SETUP.md, "System packages"), once per machine:

```bash
sudo apt-get install git curl tar unzip coreutils findutils gcc
```

Also uv and the `synaptext` CLI. `bash families/intracranial/setup.sh need <experiment>` lists anything still missing.

## 1. Candidates, in the order they can run

| Id | Method | Signal | Code (licence, commit) | Data (host, licence, size) | Published value | Compute |
|---|---|---|---|---|---|---|
| E10.1 | Verwoert et al. 2022, Sci Data 9:434: high-gamma features, PCA 50, linear regression to a 23-bin log-mel spectrogram, Griffin-Lim | sEEG, 10 participants, 100 Dutch words each | neuralinterfacinglab/SingleWordProductionDutch, MIT, `cfb5636` | OSF nrgx6, CC BY 4.0, one zip of 2,794,936,886 bytes with the OSF sha256 | Pearson r of reconstructed and original spectrogram per participant, Fig. 4a (bars only; no number in the text): measured only, no target registered | one GPU, minutes: the PCA and regression ported to torch |
| E10.2 | Angrick et al. 2024, Sci Rep 14:9617: neural voice-activity detector and bidirectional LSTM to LPCNet features, LPCNet vocoder | ECoG, 1 participant with ALS (two 8x8 grids), 6 keywords | cronelab/delayed-speech-synthesis, MIT, `643d7d4` | OSF 49rt7, CC BY 4.0, 132 files, about 4.06 GB | spectrogram Pearson r 0.67 ± 0.18, Results text (Fig. 2); listener accuracy 80% (not measurable here) | one GPU, small LSTMs; LPCNet on CPU |
| E10.3 | Chen et al. 2024, Nat Mach Intell 6:467: ECoG decoder (ResNet, Swin or LSTM) to speech parameters, differentiable synthesizer | ECoG, participant HB02 (the one of 48 whose data are public) | flinkerlab/neural_speech_decoding, GPL-3.0, `fb20e56` | Mendeley Data fp4bv9gtwk v2, CC BY 4.0, `HB02.h5` 1,180,837,672 bytes with Mendeley's sha256 | Measured only, no target registered: the bench registers a target only when the paper gives it as a number for the same participant and split. The paper gives HB02's PCC in no form that can be read: the Source Data of Fig. 2 (sha256 `b1078a9e90507438f097c64d6af1b83288d79ac1d63abe103a46d5a1e32bd174`, read in job loving_dress_930xxbkg6t, not committed) lists 48 unlabelled rows per model in sheet `fig2a`, with no participant ids. As context only: the text gives the mean PCC over 48 participants (Fig. 2a), a value of the cohort, not of HB02 | about 16 A100 hours (README) |
| E10.4 | Neuroprobe (Zahorodnii et al., arXiv 2509.21671) on the Brain Treebank: linear and PopT/BrainBERT baselines on 15 binary tasks, the language ones included (speech, sentence onset, GPT-2 surprisal, part of speech) | sEEG, 10 participants watching movies | insight-neuro/neuroprobe, MIT, `f23c7fc` | braintreebank.dev, CC BY 4.0, 26 sessions and side files, about 145 GB, no checksums listed | AUROC per task, Supp. Tables 3 to 5 (within-session, cross-session, cross-subject) | one GPU: PopT, and the linear baselines ported from sklearn |
| E10.5 | Angrick et al. 2025, J Neural Eng 22:056023: unsupervised neural voice-activity labels (TICC), then LR, CNN and RNN detectors | ECoG, the participant of E10.2 | cronelab/corticom-neural-vad, MIT, `f9e470b` | OSF s9juc, CC BY 4.0, 118 files, about 5.74 GB | alignment error (ms) and detection probability per held-out day, Sec. 3.4, Fig. 5 | one GPU, small models (the logistic-regression detector ported from sklearn) |
| E10.6 | Du-IN (Zheng et al., NeurIPS 2024): self-supervised sEEG encoder, 61-word classification | sEEG, 12 participants, Mandarin | liulab-repository/Du-IN, MIT, `c2e289c` | Hugging Face liulab-repository/Du-IN, CC BY 4.0, about 94 GB; the 12 h pretraining data is not released | top-1 accuracy 62.70 ± 4.69%, Table 2 | about 1.2 V100 days of pretraining per participant |

Not ranked, for later: VocalMind (He et al. 2025, Sci Data; Zenodo, CC BY 4.0, 3.7 GB; code Apache-2.0; values
only in Fig. 5); Angrick et al. 2021, Commun Biol (OSF cng9b, CC BY 4.0; code with no licence file; open-loop r
0.62 ± 0.15, Fig. 3b); the Podcast ECoG dataset (OpenNeuro ds005574, CC0, 6 GB; code with no licence file; encoding
maps, no decoding value); Berezutskaya et al. 2022 (OpenNeuro ds003688, CC0, 16.3 GB; no decoding value in the
paper); Livezey et al. 2019 (DANDI 000019, CC BY 4.0, 55.6 GB; code in Theano on Zenodo).

Listed, not started (data behind a request, an agreement or an embargo): Chen et al. 2024's other 47 participants;
Berezutskaya et al. 2023 (high-density ECoG, embargo); Komeiji et al. 2024 (not public); Luo et al. 2023 and
Candrea et al. 2024 (on request); the Chang lab's MOCHA-TIMIT ECoG (on request); Goldstein et al. 2022 (data
promised later; possibly the cohort of ds005574, not checked).

Meta's NeuralBench (the harness of the foundation family, phase 9) has iEEG tasks `produced_speech` and
`produced_word` on the data of E10.5 (OSF s9juc) and `syllable` on DANDI 000019. They could run like E9.1 and E9.3
(measured only; no published value for the released checkpoint).

## 2. E10.1, Verwoert et al. 2022

- **Code**: `neuralinterfacinglab/SingleWordProductionDutch@cfb563696a8d44207532e3777ba6c5aabaf68805` (MIT). The
  scripts run in this order: `extract_features.py` (reads `./SingleWordProductionDutch-iBIDS`, writes `./features`),
  `reconstruction_minimal.py` (10-fold `KFold(shuffle=False)` over frames within each participant, prints
  `sub-XX has mean correlation of …`, saves `results/linearResults.npy`, shape 10 × 10 × 23), `viz_results.py`
  (draws Fig. 4).
- **GPU port**: every model fit runs on a GPU (docs/protocol.md §2), and upstream fits sklearn's PCA and
  LinearRegression on the CPU. `patches/0001` sends that step of `reconstruction_minimal.py` to
  `verwoert_torch.pca_ols_fold`: the same SVD-based PCA, the same uncentred projection onto 50 components and the
  same least squares with an intercept, in float64 torch on one card. The patched script stops unless a CUDA device
  is there. `verwoert_equivalence.py` runs the pristine script on the CPU and the patched one on a GPU over the first
  4000 frames of each participant and compares their outputs (Pearson r within 1e-6, explained variance within
  1e-9, predicted spectrograms within 1e-6 of the spectrogram's spread); `azure_e101_check.sh` runs it. In job
  dreamy_pot_9fhgxb5t3j (on f8ad4ef, 10 participants) the largest differences were 3.4e-13 in r, 3.5e-14 in
  explained variance and 3.8e-12 in the predicted spectrograms. Feature
  extraction (filtering, Hilbert envelope) is preprocessing and stays on the CPU, in the authors' code.
- **Data**: OSF nrgx6, CC BY 4.0, `SingleWordProductionDutch-iBIDS.zip`, iBIDS with one `_ieeg.nwb` per
  participant (iEEG, audio and word stream). `pipeline/datasets/verwoert2022.toml`.
- **Published value**: Fig. 4a, mean Pearson r over 23 mel bins and 10 folds, one bar per participant with its
  spread. The text gives no number. No value is read off the figure: E10.1 is measured only, with its controls,
  like E9.3, and has no row in `published/targets.csv`.
- **Split**: within participant, 10 contiguous folds (no shuffling).
- **Controls**:
  - chance: the paper's null is 1000 circular shifts of the spectrogram. Its code correlates the original
    spectrogram with its own shifted copy and refits nothing, so the bench runs its own null: the decoder refit on
    spectrograms shifted against the features, per fold;
  - noise, zero and shuffled input: the same pipeline on features replaced by noise or zeros, and on features
    shuffled in time across folds;
    Note (2026-12-28): the code does not refit and does not shuffle across folds. For each fold, the model fitted on
    the real training frames is tested on that fold's own test frames in shuffled time order, and with its z-scored
    test features replaced by N(0, 1) noise or by zeros (`run_e101.py`, `input_controls`);
  - shuffled pairing: each reconstructed word segment correlated with a different word's original spectrogram, so
    that speech-versus-silence structure alone is measured;
  - the authors' acoustic-contamination check is reported as published.
- **Compute**: minutes on one GPU for the fits; feature extraction and Griffin-Lim on the CPU.
- **Setup**: `families/intracranial/setup.sh` (env, data, prepare, need, lock, as families/SETUP.md says):
  `prepare E10.1` unpacks the iBIDS tree and runs the authors' `extract_features.py`.
  `families/intracranial/azure_data.sh` downloads and verifies the datasets on a node.

## 2b. E10.2, Angrick et al. 2024

- **Code**: `cronelab/delayed-speech-synthesis@643d7d48d8b97d69c01e9431e8666ba75ccd53a1` (MIT), with its LPCNet
  submodule `xiph/LPCNet@2159b4f85d9839d9627f1843a1cb5ea298c63159` (BSD-3-Clause). LPCNet's build downloads its
  pretrained vocoder weights (`lpcnet_data-72061bc.tar.gz`, media.xiph.org); `setup.sh` checks them against a pinned
  sha256. `replicate.sh` runs eight stages:
  1. contamination analysis (MATLAB; not run here);
  2. `prepare_corpus.py`: high-gamma features, LPC targets and speech labels, z-scored per day;
  3. `train_unidirectional_vad.py`, 8 epochs;
  4. `train_bidirectional_model.py`, 20 epochs; both with test day 2022_11_03 and validation day 2022_11_04;
  5. `baseline_offline.py`: the day's normalization statistics from its syllable-repetition recording;
  6. a figure;
  7. `development_amplifier.py`, which streams a recorded `.mat` over ZMQ in real time;
  8. `decode_online.py`, the closed-loop decoder (ezmsg), which writes its speech segments (`log.vad.lab`) and one
     synthesized wav per segment (`reco/`).
- **Published value**: r = 0.67 ± 0.18 (SD over samples), Results, "Synthesis performance". It is Pearson r between
  the original and the synthesized speech spectrograms over 80 mel-scaled bins (Methods), averaged over the bins of
  each sample, then over samples. The samples are from the closed-loop sessions (Fig. 2: "recorded during one of the
  closed-loop sessions"; three days, about 5.5 months after the training days). The paper gives no value for the
  offline test day. This is a number in the text, for the same participant and the same recorded sessions, so it is
  registered: `pipeline/published/targets.csv`, `angrick-online-mel80-r`.
- **What the run differs in** (all in `pipeline/experiments.toml`, E10.2's `setup_differences`), so that a gap reads as
  setup, not as a claim about the paper:
  - **Retrained models.** The models are trained again, three times (seeds 0, 1, 2, through `angrick_seeded.py`;
    upstream sets no seed). The participant heard the authors' own models.
  - **Offline replay.** Each closed-loop session is replayed offline from its recording, through the authors'
    `development_amplifier.py` and `decode_online.py`, in real time, not live. `patches/angrick-0001` and `-0002`
    set the ZMQ port per replay, so that several replays run on one node at once.
  - **The bench's metric.** The scoring code is not public; `eval/figure_2ab.py` only plots. The bench implements the
    Methods sentence (`angrick_replay.score`) with the authors' spectrogram call (from `figure_2ab.py`) and their
    `MelFilterBank` (`local/common.py`). The original sample is cut from the session's microphone recording over the
    decoder's speech segment, as `figure_2ab.py` cuts it. The decoder's stream is placed on the recording by matching
    its raw log to the `.mat`.
  - **ezmsg.** The authors used ezmsg 3.0.0 with an eeg extension, from a local copy. Neither was ever released:
    ezmsg-org/ezmsg's public history starts at 3.1.0 (2022-12-13), which keeps 3.0's `System`, `run_system` and
    `Message` as deprecated aliases. The one class the code imports from `ezmsg.eeg` (`TimeSeriesMessage`) is
    `angrick_ezmsg_eeg.py`.
  - **LPCNet.** Built by the authors' `setup.py` (which compiles the listed C files with Python's flags, as on their
    machine). One of those files, `ceps_vq_train.c` (a codebook training tool), includes `<valgrind/memcheck.h>` for
    `VALGRIND_CHECK_MEM_IS_DEFINED`, a no-op outside valgrind. The nodes have no valgrind headers (job
    sincere_longan_12hwgpkn4p), so `angrick_valgrind_memcheck.h` supplies the same no-op. The vocoder weights
    (32,972,197 bytes) are pinned by the sha256 of that job's download.
  - **No contamination analysis.** Stage 1 needs MATLAB and is not run. The contaminated channels stored in the
    recordings are used as the authors' code reads them.
  - **Two recordings read differently.** In the OSF files of 2022-10-27 (`KeywordReading_Overt_R01.mat`, one of 26
    training runs, and that day's `SyllableRepetition_Overt.mat`), `states` is a bare `uint16` vector, not the struct
    with a `StimulusCode` field that the other 43 recordings have and `BCI2000MatFile.trial_indices()` indexes (jobs
    gray_neck_cd1syb4h34, good_potato_3jcpzkb0d0). `angrick_replay.py mirror` links the offline recordings under
    `work/recordings` and writes these two as copies whose `states` holds that vector as `StimulusCode`, only if it is
    as long as the signal and holds only codes 0 to the recording's number of stimuli. `prepare_corpus.py` is given
    the offline days' syllable-repetition recordings only; it computes every day's statistics under its folder, and
    each of those days' statistics is unchanged.
  - **Audio as 16-bit PCM.** The OSF wav files hold 4 bytes per sample (64 kB per second at 16 kHz), and the
    authors' LPC encoder (`LPCNet.pyx`, `compute_LPC_features`) takes int16 only (job gray_forest_07pp0sjcjp). The
    mirror writes the offline days' audio as int16 by a standard conversion, one log line per file. The score reads
    the online sessions' audio as it is: a log-mel Pearson r does not change with the waveform's scale.
- **Split**: training days 2022-09-22 to 2022-10-27, validation 2022-11-04, test 2022-11-03 (stages 3 and 4); scored on
  the closed-loop sessions of 2023-04-14, 2023-04-18 and 2023-04-21, which no model trains on.
- **Scored samples**: every synthesized sample, as `eval/figure_2ab.py` pairs them: row i of the decoder's
  `log.vad.lab` with `reco/reco_{i+1:05d}.wav`, the original cut from the session's microphone recording over the same
  segment. The record also gives the mean over the samples that overlap a trial of the session's `_trials.lab`.
- **Controls** (`run_e102.py`, per seed and session): shuffled pairing (each synthesized sample against another
  sample's original, 1,000 permutations without fixed points within each session, a p value for the pooled mean);
  the same pairing restricted to samples of the same word and of different words (a sample's word is the trial it
  overlaps most); the class mean (each original against the mean log-mel spectrogram of the other originals of its
  word, resampled to its length); noise input (each channel replaced by Gaussian noise of its mean and SD) and
  time-shifted input (the recording rolled by half its length against its audio), each replayed through the same
  decoder.
  Note (2026-12-28): the first record's noise, time-shifted, same-word, different-word and class-mean values are means
  of the three sessions' means. Sessions differ in samples (25, 7 and 62 with noise input and seed 0), so
  `run_e102.py --rescore` pools them over samples, as the measured value and the pairing null are, and writes a second
  record of the same run (`rescored_from`). Noise input goes from 0.0066 to 0.0047 and time-shifted input from -0.042 to
  -0.044. The measured value, the pairing null and the class mean of 0.702 stay.
- **Replay checks**: the decoder's raw log must be the streamed recording, sample for sample, to its end; a replay
  that drops a package runs again alone, once, and the run stops if it drops one again. Each decoder starts its own
  ezmsg servers (`EZMSG_PORT`), checked in its log, so replays running at once never share a graph.
- **Compute**: the three seeds' training at once on one card (about 10 minutes each alone, job
  gentle_parcel_9jsl6sdwww); 27 replays in real time (a session is 380 to 389 s), six at once on the same card;
  LPCNet synthesis on the CPU, inside the authors' code.
- **Setup**: `setup.sh env E10.2` and `prepare E10.2` (stage 2). `azure_e102_check.sh` runs one seed and one session
  end to end; `azure_e102.sh` runs `run_e102.py` through `pipeline/pipelines/e102.toml`.

## 3. Data access

| Dataset | Host | Access | Size | Checksums |
|---|---|---|---|---|
| `verwoert2022` | OSF nrgx6 | public, no account | 2.8 GB | OSF API sha256 |
| `angrick2024` | OSF 49rt7 | public, no account | about 4.06 GB | OSF API hashes |
| `chen2024_hb02` | Mendeley Data fp4bv9gtwk v2 | public, no account | 1.18 GB | Mendeley API sha256 |
| `braintreebank` | braintreebank.dev | public, no account | 145.09 GB | none listed by the host: size and sha256 of each of the 36 files pinned from the first download (job funny_heart_2xr4ypd94s, 2026-12-14) |

Datasets are never stored in this repository; each job downloads and verifies them on its node.
