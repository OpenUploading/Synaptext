# Run specification: family `foundation` (foundation encoders across devices)

Written 2026-12-11, before the runs; E9.1 and E9.3 have run since, and their records are under `results/foundation/`. For this text nothing was trained, and no weights and no dataset were downloaded. Facts come from
Meta's own pages and files: the universal-brain repository and the paper PDF in it, the Hugging Face API and model
cards, PyPI, the neuroai repository (NeuralBench, NeuralFetch) and its documentation, and the published wheels
(`universal-brain` 0.1.1, `neuralbench` 0.5.0, `neuralfetch` 0.5.0, `neuralset` 0.5.0), read as code.
Marks: **[V]** verified directly (code, HTTP/API response, the PDF's text), **[U]** unverified or an estimate.

The first method is Meta FAIR's **Universal Brain Model** (UBM; method directory `ubm`). Each experiment runs one
NeuralBench task with the authors' code, on the dataset that task names, with a pinned checkpoint.

## Requirements

System packages for this family's setup (families/SETUP.md, "System packages"), once per machine:

```bash
sudo apt-get install git curl coreutils findutils g++ pkg-config libicu-dev
```

Also uv and the `synaptext` CLI. `bash families/foundation/setup.sh need <experiment>` lists anything still missing.

## 0. Why a new family

UBM is one encoder for EEG, MEG, iEEG, fMRI and fNIRS. Meta evaluates it with its own harness, NeuralBench (74 tasks,
132 task–device pairs), which builds the dataset, the split, the probe and the metric of every task. So one
environment, one harness and one set of pins serve every device. Placing it under each modality family
(`listening_meg`, `semantic_fmri`, `reading_eeg`) would split that one setup across four families and four lock
files. Placing it in a family of its own keeps the existing families' files untouched (E4.3, E4.5 and E5.6 are
being worked on there) and leaves room for other cross-device encoders run through NeuralBench later
(NeuralBench ships the code of 60 models [V, NeuralBench model registry]). Its experiments are phase 9 of
docs/experiments.md.

## 1. Sources

| What | Where | Facts |
|---|---|---|
| Paper | `paper/universal_brain_model.pdf` in the code repository (59 pages) [V] | "Universal Brain Model: a unified architecture to scale with human brain activity", Banville, d'Ascoli, Dahan, Gadonneix, Aristimunha et al. (32 authors; last author Jean-Rémi King), 2026. **No arXiv id was found**, and the PDF carries no date or version. NeuralBench's model page cites it under another title, "A unified and scalable architecture for human brain activity" [V]. The bench cites the PDF at the pinned commit |
| Announcement | `aidemos.atmeta.com/universal-brain/blog/` [V] | 113,000 h, 526 studies, more than 35,000 people, 74 tasks, 60 models |
| Code | `github.com/facebookresearch/universal-brain` [V] | MIT ("Copyright (c) Meta Platforms, Inc. and affiliates."). Default branch `main` is one squashed commit, `8bb91c7dfe6336eb3839436aee4568d4b9bad0ed` (2026-12-09T14:07Z, "Initial commit", no parent). Tags: `v0.1.0` → `477f8f0e5ef9b4cfbc40f370bd42786cd154ccfb`, `v0.1.1` → `8c70c6383f466d627f1efa59ae22bc38068f78ad` (2026-12-09T10:58Z), which `main` does not contain. PyPI `universal-brain` 0.1.0 and 0.1.1, Python >= 3.12 |
| Harness | `github.com/facebookresearch/neuroai` (`neuralbench-repo`, `neuralfetch-repo`, `neuralset-repo`, `neuraltrain-repo`) [V] | MIT. Tag `v0.5.0` → `d275466cd2b5eba2bd4b874e0bcd2b9707d53538` (2026-12-09T08:10Z); PyPI `neuralbench`, `neuralfetch`, `neuralset`, `neuraltrain` 0.5.0, Python >= 3.12. `universal-brain` 0.1.1 pins all four at `==0.5.0`. torch comes in through neuralbench (`torch>=2.5.1`) |
| Weights | HF `facebook/universal-brain-{xtiny,tiny,small,base}` [V, HF API] | CC BY-NC 4.0, **not gated** (`"gated": false`), no login. Large is "coming soon" (README); the HF API answers 401 for `facebook/universal-brain-large` |

### Released weights are not the paper's runs

Table S6 (the model card, PDF p. 43) [V]: the paper's results are from the **Large** model (308M-parameter encoder)
trained for 396,000 steps. "The four smallest are released, facebook/universal-brain-{xtiny, tiny, small, base} on the
Hugging Face Hub (version 0.1), trained with the 90,000-step recipe of the scaling experiments (Figure 4) on the
pretraining studies cleared for release, so they are not the runs of this work."

Consequences for the bench:
- **No published value exists for any released checkpoint.** The paper prints no per-task numbers at all: per-task
  results are bar plots (Figures S3–S7, AP-FT, mean and standard error over three seeds), and the values behind them are
  in Meta's leaderboard data (`facebookresearch.github.io/neuroai/stable/_static/landing/data-02.json`,
  `results_date` 2026-12-08) [V]. Those are the Large model's values.
- Experiments on the released Base checkpoint are **measured only**: our values with our own controls, no comparison.
- The Large model's values are registered against an experiment that runs Large once it is released (E9.2). Whether
  the Large that Meta releases is the 396k-step run of the paper is not known yet; E9.2 checks the model card before
  it runs, and records it.

## 2. Checkpoints

| HF repo | Revision (`sha`, HF API 2026-12-11) | Encoder parameters (README) | Parameters with the five input projections (safetensors, F32) | `model.safetensors` bytes | Licence | Gated |
|---|---|---|---|---|---|---|
| `facebook/universal-brain-xtiny` | `7efc94d6b562e96b2ac4f0c1746153bc999e8488` | 1.6M | 46,131,310 | 184,541,024 | CC BY-NC 4.0 | no |
| `facebook/universal-brain-tiny` | `ff11aae548ba58e318f041e2aed581ee69f85383` | 5.3M | 49,957,568 | 199,851,968 | CC BY-NC 4.0 | no |
| `facebook/universal-brain-small` | `06466d9424becca14997151837f888865ccfa0f7` | 21M | 66,150,336 | 264,623,160 | CC BY-NC 4.0 | no |
| `facebook/universal-brain-base` | `dacd78fe5461a94a094c3fbba84858eff74de3a7` | 85M | 130,386,368 | 521,567,528 | CC BY-NC 4.0 | no |
| `facebook/universal-brain-large` | not public | 308M (354M with input layers; Table S6) | — | — | — | — |

Meta's files disagree on some counts [V]: `configs/model_sizes.yaml` comments say 302M for large and 1.2M for xtiny,
and the documentation data gives 313,025,156 parameters for the leaderboard model. The bench quotes Table S6.

NeuralBench caches results by checkpoint name, not by weights, so every run passes a pinned revision
(`hf://facebook/universal-brain-base@<revision>`), as NeuralBench's model page advises [V]. NeuralBench's
`universal_brain_<device>` model configs default to `hf://facebook/universal-brain-base` without a revision [V,
`neuralbench/models/universal_brain_*.yaml` at 0.5.0].

## 3. NeuralBench, as UBM's evaluation

- 74 tasks, 132 task–device pairs, 99 primary datasets; per device EEG 35, MEG 24, iEEG 27, fMRI 26, fNIRS 20 tasks
  (Figure S1) [V]. NeuralBench-Extended adds datasets; the Lite suites keep one dataset per category (Table S1).
- **Protocol** (§A.1.4–A.1.7) [V]: one fixed train/validation/test split per dataset, three seeds. Four adaptations:
  a frozen linear probe on the mean token (`frozen_mean_linear`), a frozen attentive probe
  (`frozen_no-agg_attentive`), attentive probe with LoRA (`lplora-r8_no-agg_attentive`) and **AP-FT**
  (`lpft_no-agg_attentive`: 3 epochs of probe, then the whole encoder, up to 40 epochs, early stopping with patience
  10), the headline. Stimulus tasks hold out stimuli with the same participants; state, trait and clinical tasks hold
  out about 20% of participants.
- Metrics: balanced accuracy, macro-F1, Pearson r, retrieval AUC (chance 0.5). Summaries normalise each task so that
  the dummy predictor scores 0 and a perfect model 100; the bench reports raw metrics.
- Hardware per run (§A.1.9) [V]: each training run requests 1 GPU, 10 CPU cores and 64 GB of memory. Figure S2c plots
  the peak GPU memory of each device benchmark's largest run, across all models; its labels do not survive text
  extraction well enough to tie a value to UBM on one device [U]. The largest runs need an 80 GB card [V, Figure S2c's
  80 GB line and NeuralBench's run-benchmark page].
- Data: NeuralBench redistributes none. NeuralFetch downloads each study from its original host; some need manual
  steps (Brennan 2019: Globus; HCP, NSD, ADNI, TUH, Schoffelen MOUS: accounts or agreements) [V, §A.1.10 and the
  run-benchmark page].
- **Pretraining overlap.** UBM's pretraining corpus includes many NeuralBench datasets, with each task's test
  stimuli or test participants removed by `universal_brain/neuralbench_holdout.py` [V code]. For the released v0.1
  weights, which studies were "cleared for release" is not listed [U].
- Saved predictions: `save_test_predictions: true` (a top-level config field) writes every test window's prediction
  and target with a metadata table (`timeline`, `subject_id`, `group`) next to the cached result;
  `Experiment.test_predictions()` reads them back [V, NeuralBench guide "Saving and reusing test predictions"].
  This is what the bench's controls and `synaptext audit` read (section 7).

## 4. Which reported results touch the bench's data and topic

UBM-Large values below are AP-FT unless marked LP (frozen linear probe), raw metric, mean of three seeds, from Meta's
leaderboard data (`data-02.json`, `results_date` 2026-12-08), which are the values of the bar plots in Figures S3–S7
[V; the per-device totals match Table S6]. "Loader" is whether NeuralFetch 0.5.0 ships the study class the task reads.

| Bench topic / dataset | NeuralBench task (metric) | UBM-Large | Loader | Data access | Bench status |
|---|---|---|---|---|---|
| Typing → text, DECOMEG EEG (Lévy et al. 2026) | eeg/typing, 29 keys (balanced accuracy %; dummy 3.448) | 10.17 (SD 0.10); LP 9.631 | `Levy2026NoninvasiveEeg` [V] | HF `bcbl190626/SpanishBCBL`, CC BY-NC 4.0, not gated; `EEG/` 413 files, 12.79 GB [V, HF API at `88f9096`] | **E9.1** (Base), **E9.2** (Large) |
| Typing → text, DECOMEG MEG | meg/typing (balanced accuracy %; dummy 3.448) | 23.65 (SD 0.29); LP 10.46 | `Levy2026NoninvasiveMeg` [V] | same repo, `MEG/` 315 files, 267.6 GB [V] | later, after E9.1 |
| Listening EEG, Brennan & Hale 2019 (E4.6) | eeg/speech (retrieval AUC, w2v-BERT 2.0 targets) | 0.6611; LP 0.5226 | `Brennan2019Hierarchical` [V]: reads Deep Blue v2's BrainVision files and `easycapM10-acti61_elec.sfp` through Globus | the bench holds NEMAR nm000180 (31 of 33 recordings, converted from Deep Blue v1; families/listening_meg/SPEC.md), and NEMAR's `sourcedata/` holds the electrode file | **E9.3**: the bench lays NEMAR out for the loader (§6, "E9.3 in detail") |
| Reading EEG, ZuCo 1.0 (E2.x) | eeg/sentence (retrieval AUC per item; Qwen3-0.6B targets) | 0.5939 | `Hollenstein2018Zuco` [V]: reads `Rawdata/*_EEG.mat` and `*_ET.mat` of OSF q3zws | the bench fetched the `Matlab files` only, not `Rawdata` (size not checked) [U] | not registered |
| fMRI listening, LeBel et al. 2023 (the data of Tang 2023, E5.x) | fmri/speech; fmri/word (retrieval AUC; test story `wheretheressmoke`, E5.2's) | 0.9369, LP 0.6703; 0.7876 | **not shipped**: `Lebel2023Natural` is in no released package (searched all four 0.5.0 wheels) [V] | reads an fMRIPrep tree `ds003020-fmriprep-fsaverage-full`, public source not found [U] | **E9.4**, blocked on the loader |
| Listening MEG, Armeni et al. 2022 | meg/speech; meg/word; meg/sentence | 0.9473 (LP 0.6455); 0.7103; 0.582 | not shipped (`Armeni2022Ten`) [V] | Donders repository, account and agreement | out of scope |
| LibriBrain (E4.1–E4.3) | meg/word, NeuralBench-Extended only; no numbers found | — | not shipped (`Ozdogan2025LibriBrain`) [V] | — | out of scope. Note: UBM's MEG pretraining config lists LibriBrain Sherlock1–7 and Gwilliams MEG-MASC [V, `configs/meg.yaml`] |
| fNIRS | fnirs/word_generation (Shin 2018); fnirs/auditory_stimulus (Luke 2021), balanced accuracy % | 70.46; 40.97 | shipped [V] | open | not registered (no bench topic yet) |

Not tasks in NeuralBench or the paper [V]: Broderick EEG, Willett/Card intracortical speech, Nieto inner speech, Gwilliams
MEG-MASC as a primary dataset (its only paper result is a zero-shot reconstruction, Figure 6a).

The paper's own typing comparison (Figure 5b, §A.6) is on MEG typing through a language model: median character
accuracy 0.71 for UBM against 0.63 for Brain2Qwerty v1, 23 participants [V]. It is not registered: it is MEG, Large, and
its language-model stage is not in the released code.

## 5. Environment and pins

- `upstream.lock` pins `facebookresearch/universal-brain@8c70c63…` (tag v0.1.1, the PyPI 0.1.1 release) and
  `facebookresearch/neuroai@d275466…` (tag v0.5.0, the source of the four 0.5.0 packages). They are cloned for
  reading and for patches; the env installs the PyPI releases of the same versions.
- Env `foundation_ubm` (planned, `lock/foundation_ubm.in`, resolved by `setup.sh lock` on a node): Python 3.12,
  `universal-brain==0.1.1` with `neuralbench`, `neuralfetch`, `neuralset`, `neuraltrain[pretrain]` `==0.5.0`, torch
  2.7.x for CUDA 12.6 [U: pick the build the A100 nodes run], `huggingface_hub`, and the DECOMEG loader's requirements
  `polyglot>=16.7.4`, `pyicu>=2.12`, `pycld2>=0.41`, `morfessor>=2.0.6` [V, loader `requirements`]. PyICU builds
  against the system ICU (`libicu-dev`, `pkg-config`), a tool `setup.sh need` must list [U].
- Weights: `facebook/universal-brain-base@dacd78f…` fetched by revision with the bench's HF fetch (hashes checked),
  loaded offline. Nothing is fetched at run time.

## 6. Experiments

| ID | What | Checkpoint | Data | Published value | Status |
|---|---|---|---|---|---|
| E9.1 | NeuralBench-EEG `typing` on DECOMEG EEG, AP-FT and frozen linear probe, 3 seeds each | Base v0.1 | DECOMEG `EEG/` (12.79 GB) | none for Base: measured only | run |
| E9.2 | the same, with Large | Large (not released) | same | 10.17 (AP-FT), balanced accuracy %, Figure S3. The LP value 9.631 is in the leaderboard data only, in no figure or table, and is not registered | planned, waits for the release |
| E9.3 | NeuralBench-EEG `speech` on Brennan 2019, AP-FT and frozen linear probe, 3 seeds each | Base v0.1 | NEMAR nm000180 (31 of the loader's 33 recordings) and its electrode file | none for Base: measured only | run (`pipeline/pipelines/ubm_e93.toml`) |
| E9.4 | NeuralBench-fMRI `speech` and `word` on LeBel 2023 | Base v0.1 | ds003020 fMRIPrep derivatives | none for Base | blocked (loader not released) |

### E9.1 in detail

- **Task** [V, `neuralbench/tasks/eeg/typing/config.yaml` at 0.5.0]: study `Levy2026NoninvasiveEeg`; trials 0 and 1 of
  each block dropped; target = which of 29 keys was pressed (`LabelEncoder` on the `Keystroke` button, a fixed mapping);
  chance (NeuralBench's dummy predictor) 3.448% balanced accuracy = 1/29.
- **Split**: `SimilaritySplit` on the typed sentences (similar sentences share a split, threshold 0.7; validation 0.2,
  test 0.2, random state 33), so no test sentence is a near copy of a training one; the same participants are in every
  split. **Held-out unit: sentence (cluster of similar sentences)**, participants shared. The clusters depend on BLAS
  near-ties and are cached once and read by every run (`cluster_cache`) [V, the config's own comment]; the bench saves
  the split (every window's id, sentence cluster, participant, partition) with the record.
- **Recordings**: 20 participants, 62 timelines after the loader's 15 known-bad files [V, `StudyInfo` and `BADS`];
  1,000 Hz, 61 channels after the 3 EOG channels are dropped. The processor resamples to 200 Hz, band-passes
  0.1–75 Hz, notches 50 and 60 Hz, robust-scales, clips at ±20 [V, README "Expected inputs"].
- **Model**: NeuralBench's `universal_brain_eeg` with `checkpoint = hf://facebook/universal-brain-base@dacd78f…`;
  adaptations `lpft_no-agg_attentive` (AP-FT) and `frozen_mean_linear` (LP); NeuralBench's three seeds;
  `save_test_predictions: true`.
- **Metric**: balanced accuracy over the test keystrokes, as NeuralBench reports it, and recomputed by the bench from the
  saved logits (the two must agree to 4 decimals).
  Note (2026-12-28): the bench's value is the mean recall over the keys present among the test labels
  (`run_ubm.balanced_accuracy`). In the record `20261211T061206Z-ubm.json` seven of the eight units agree with
  NeuralBench's `test/bal_acc` within 1e-8. The participant-held-out unit does not: 0.04556 against 0.04393, a ratio
  of 27/28. That ratio fits an average that also counts one key which is predicted but absent from the test labels;
  NeuralBench's metric code was not read to confirm it. The unit is above its null mean (0.0371, 95th percentile
  0.0396) by either value.
- **Pretraining overlap**: DECOMEG EEG and MEG are UBM pretraining studies, with NeuralBench's test sentences (and the
  sentences of the five people recorded on both devices) removed [V, `neuralbench_holdout.py`]. Whether the v0.1
  weights' "cleared for release" studies include DECOMEG is not stated [U]. Either way the test sentences were not in
  pretraining, by Meta's code; the bench cannot check what the weights saw.
- **Criteria** (the bench's): no published value for Base, so no tolerance. Each seed must beat its
  pairing null (p < 0.05); the noise-input and shuffled-label controls are reported against the dummy's 3.448%.

### E9.3 in detail

- **Task** [V, `neuralbench/tasks/eeg/speech/config.yaml` at 0.5.0]: study `Brennan2019Hierarchical`; windows locked to
  each word onset, 0 to 3 s; target = w2v-BERT 2.0 features (`facebook/w2v-bert-2.0`, layer 2/3, 20 Hz, 30 s context)
  of the audio around the word, mean-aggregated in 4 groups (4,096 values); CLIP loss; retrieval metrics against the
  test split's stimuli. Headline: `full_retrieval/inv_norm_rank_mean`, the inverse normalized rank averaged over test
  windows (a per-query AUC; chance 0.5) [V, `metric_configs.py`, neuraltrain `InverseNormalizedRank`].
- **Split**: `PredefinedSplit` on the story: test = audio files 10–12 of 12 (from sentence 67, word 7), validation =
  files 8–9, training the rest; every participant in every partition. **Held-out unit: story position** (a word token:
  its sentence and word number). Sentence 67 starts in validation and ends in test, by the config's cut at an audio
  file boundary; the bench counts test tokens and test sentences also in training or validation and records both.
- **Data, and how it differs from what the loader reads.** NeuralFetch 0.5.0's `Brennan2019Hierarchical` downloads
  Deep Blue v2 through Globus (service-account credentials) and reads its BrainVision files; it expects 33 recordings
  (S01–S49 less 7 without a proc file and 9 excluded for quality). The bench reads NEMAR nm000180@e37db55 instead,
  E4.6's download (`synaptext fetch brennan2019`; families/listening_meg/SPEC.md, "Brennan 2019 from NEMAR nm000180"), plus
  NEMAR's `sourcedata/easycapM10-acti61_elec.sfp` (`synaptext fetch brennan2019_elec`, 1,398 bytes, sha256 c2560923…; Deep
  Blue v2 lists the same name at 1.37 KB [V, Internet Archive 2026-12-03]; its bytes cannot be compared).
  `families/foundation/brennan_layout.py` links the files into the loader's layout (each `S<nn>.vhdr` a copy of
  NEMAR's header naming the linked `.eeg` and `.vmrk`, nothing else changed), and `nb_driver.py` reads it with
  `Brennan2019Nemar` (`nemar_study.py`), a subclass of the loader that yields only the recordings laid out and states
  31 timelines. No file of NeuralFetch is changed. **Stated deviations:**
  1. **31 of the loader's 33 recordings**: NEMAR has no S04 or S16 (Deep Blue lists both). The layout script refuses
     any other set of missing recordings.
  2. **NEMAR's EEG is converted from Deep Blue v1's FieldTrip files** (mne_bids / pybv, float32 in 0.1 µV), where the
     loader reads Deep Blue v2's own BrainVision files. 29 of the 31 `.eeg` files have the size of v2's `.eeg` of the
     same recording; S05 and S38 do not (listening_meg SPEC, stated deviation 3).
  The proc files are v2's copies (NEMAR re-hosts v2's proc.zip), which is what this loader reads. The word table is
  Deep Blue's own CSV, not NEMAR's (listening_meg SPEC). Channels [V, sub-001's `channels.tsv`]: 60 numbered scalp
  channels (no 29), `VEOG` and `Aux5`; the loader types channels absent from the montage as EOG or misc and checks 60
  EEG channels on every recording when it loads it.
- **Model, seeds, adaptations**: as E9.1 (Base v0.1, AP-FT and LP, NeuralBench's three seeds).
- **Metric**: NeuralBench's value as it reports it, and the bench's recomputation from the saved predictions (float16)
  and the retrieval set (the mean target of each test stimulus): neuraltrain's cosine with the candidates normalized,
  ranks with ties averaged.
- **Pretraining overlap**: whether Brennan 2019 is among the v0.1 weights' pretraining studies is not stated [U].
- **Criteria**: no published value for Base, so no tolerance. Each seed must beat its pairing
  null within participant (p < 0.05); the noise, zero and shuffled-target controls are reported against chance 0.5.

## 7. Controls (docs/protocol.md §3)

| Rule | E9.1 |
|---|---|
| 1. Held-out unit | sentence cluster (NeuralBench's split), participants shared; plus a **participant-held-out** control run: `SklearnSplit` by subject (validation 0.2, test 0.2, random state 33), AP-FT, the first seed only, no published value |
| 2. Permutation null | **pairing nulls** from the saved test predictions, predictions fixed, `y_true` permuted 1,000 times: within participant (the reference, also `synaptext audit`'s file-mode null), within participant and typed sentence, and over all test windows (see below). A refit null would fine-tune the encoder 1,000 times and is not run; the shuffled-label training below stands in for it once |
| 3. Window splits grouped | each keystroke takes its sentence's split [V, `neuralbench/transforms.py`]; the audit's `split_leakage` check reads the saved split and fails if a sentence cluster is in two partitions |
| 4. Peripheral channels | the loader drops DECOMEG's 3 EOG channels [V]; a control on the EOG channels alone needs a loader patch and is listed as not run |
| 5. Shortcut controls | **noise input** (the fine-tuned model tested on Gaussian noise with each test window's own per-channel mean and SD) and **zero input**, from the same checkpoint; **shuffled labels at training** (keystroke labels permuted within every training batch), AP-FT, 1 seed; sentence-disjointness from the split. Autoregressive decoding: not applicable (classification) |
| 6. Candidate-set size | 29 classes; chance 1/29 |
| 7. Language model | none in this task |

E9.3 (retrieval) differs from E9.1 in these rows only:
- **Rule 1:** the held-out unit is the story position (NeuralBench's split). The participant-held-out control replaces
  the split with `SklearnSplit` by subject. Its test participants hear the whole story, so their stimuli are also in
  training (heard by other participants): it holds out people, not stimuli.
- **Rule 2:** the pairing nulls permute which test stimulus each window is paired with, the ranks fixed: within
  participant, within participant and sentence, and over all test windows.
- **Rule 5:** the shuffled training permutes the w2v-BERT targets within every training batch.
- **Rule 6:** the candidate set is every test stimulus, which the record states (`n_candidates`), with chance 0.5 for
  the inverse normalized rank. `synaptext audit` checks top-5 against 5 / candidates.

### Reading the pairing null

A pairing null keeps the predictions and permutes the labels among some test keystrokes. Balanced accuracy is the mean
over keys of the share of a key's keystrokes predicted as that key. Permuted over all test windows, that share is, on
average, the share of all predictions that name the key, and the mean over the 29 keys is 1/29 = 3.448% whatever the
model predicts. Permuted within participant, it is the share of the participant's own predictions that name the key,
weighted by how many of the key's keystrokes the participant made. The null mean then rises above 1/29 exactly as far
as a participant's predicted key frequencies follow that participant's own key frequencies in the test set: a
participant-level key prior in the predictions. Every participant is in every partition of NeuralBench's split, so a
model can learn such a prior from training. The within-participant null charges the model for it, and is the
reference E9.1 reports against; nominal chance is shown beside it.

Two neighbouring nulls bracket it, from the same saved predictions (no model is trained again). Over all test windows:
the overall key frequencies only; it sits at 1/29 by construction and checks the computation. Within participant and
typed sentence: the labels move only among the keystrokes of one sentence as one participant typed it, so a model that
knew which keys each typed sentence holds, but not their order, would sit on this null; a value above it is information
about single keystrokes beyond the sentence's bag of keys. The record has all three (`pairing_null`,
`pairing_null_sentence`, `pairing_null_all` per unit; their means per adaptation in `summary`).

The noise and zero inputs and the shuffled-label training need a hook into NeuralBench's data pipeline: a numbered
patch under `families/foundation/patches/`, or a wrapper in the run module that changes the batches only, with a test
that the unchanged path gives the same predictions as upstream.

## 8. Compute and disk (estimates [U] unless cited)

- GPU memory: no value for Base on EEG is published. Base's encoder is about a quarter of Large's; `gpu_mem_mib` =
  40,960 until a measured peak replaces it (a whole A100 80GB per run on Azure ML in any case).
- Time: NeuralBench gives no per-task time for Base. A100 estimate 1–3 h per (adaptation, seed) [U]; E9.1's 6 runs plus
  2 control runs (1 participant-held-out, 1 shuffled-label; corrected 2026-12-28, this line said 4 with 3
  participant-held-out seeds, where section 7 has the first seed only) fit on one 8-card low-priority node in about
  one working day, the 12.8 GB download included.
- Disk: data 12.8 GB; NeuralBench's preprocessed cache at 200 Hz about the data's size or less [U]; env about 10 GB
  [U]; weights 0.52 GB.
- E9.3: data 2.89 GB plus w2v-BERT 2.0 (2.32 GB); the w2v-BERT extraction over the story's 12 minutes of audio runs in
  the prepare stage on one card. Its eight units have about half E9.1's windows (about 66,000 word windows against
  about 140,000 keystrokes) [U]. One low-priority node: about 1.5–2 h, plus a smoke of about 0.5 h. Predictions
  are 4,096 values per window, stored as float16 (about 135 MB per unit and pass) [U].

## 9. Licences

- Code: universal-brain and neuroai are MIT [V]: usable, patches may be published.
- **Weights: CC BY-NC 4.0** [V]. The bench is non-commercial research; the weights are downloaded on the node at run
  time and never committed or redistributed. Each record names the checkpoint, its revision and its licence.
- **DECOMEG data: CC BY-NC 4.0** [V], like LibriBrain: never redistributed; the record states it.
- **Brennan 2019 (NEMAR nm000180): CC BY 4.0** [V, its dataset_description.json]. **w2v-BERT 2.0: MIT** [V, HF], not
  gated; fetched by revision on the node, never committed.
- Measured numbers are the bench's own results (records CC BY 4.0). Whether publishing measured values of a CC BY-NC
  model needs any notice beyond attribution is an open question for the repository's maintainers.

## 10. Toolkit

- `synaptext measure E9.1` (`synaptext run E9.1 --gpu <card>`): `families/foundation/setup.sh` sets up the env, `data
  decomeg_eeg` through `synaptext fetch` with the HF listing's sha256, and `prepare`: the NeuralFetch layout and its
  download marker, so NeuralFetch never downloads the 280 GB repository itself. `families/foundation/run_ubm.py` runs
  the eight units of E9.1 on the granted card one after another and writes the record; on an Azure ML node,
  `families/foundation/azure_ubm.sh` runs them one per card (`pipeline/pipelines/ubm_e91.toml`).
- `families/foundation/nb_driver.py` runs one NeuralBench experiment in the env with the bench's callbacks: the test
  predictions with their trigger fields, the noise and zero passes, the shuffled-label training and the
  participant-held-out split. Nothing in NeuralBench is patched.
- `synaptext audit` example: run_ubm.py's aggregate pass writes each adaptation's predictions, split and controls in the
  audit's file mode, with a spec (classification, `held_out_unit = "sentence"`, `per_group = "participant"`, noise,
  zero and shuffled-label controls); `examples/audit/ubm_typing/run.sh` audits them from an E9.1 record.
- E9.3: `setup.sh env E9.3` also fetches w2v-BERT 2.0 by revision; `data brennan2019` and `data brennan2019_elec`;
  `prepare E9.3` runs `brennan_layout.py`. The aggregate pass writes retrieval audit files (each window's rank of its
  own stimulus, `held_out_unit = "token"`, `[retrieval] candidates`, `top_k = 5`). On Azure ML:
  `pipeline/pipelines/ubm_e93.toml`.
- The record written again from a run's saved units (CPU only, nothing trained): `families/foundation/azure_ubm_aggregate.sh`
  with `UBM_EXPERIMENT=E9.1` or `E9.3` (`pipeline/pipelines/ubm_e91_aggregate.toml`, `ubm_e93_aggregate.toml`).
  Each record's `licences.data` is its task's data licence.

## 11. Open items

1. Large's release, and whether it is the run of the paper (E9.2).
2. E9.3: NEMAR's electrode file is checked by size against Deep Blue v2's listing only, and the channel layout on
   sub-001 only; the loader's 60-EEG check runs on every recording at load time.
3. E9.4: the `Lebel2023Natural` loader and the public source of the fMRIPrep derivative tree it reads.
4. The PyICU build on the Azure image (section 5).
5. An arXiv or journal version of the paper, to cite in place of the PDF.
