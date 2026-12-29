# Family: semantic decoding of continuous language from fMRI - run specification

Scope: Tang et al. 2023 (Nature Neuroscience 26:858, doi 10.1038/s41593-023-01304-9) as method 1; CogReader (Lu et al., NeurIPS 2025) as method 2 (partial).
Tags: **[V]** verified on 2026-12-03 by direct query or by reading cloned code; **[U]** unverified (paper text, secondary source, or estimate).
All checks ran from a macOS workstation, not the China GPU server. Reachability from the server is therefore [U] for every host.

## Requirements

System packages for this family's setup (families/SETUP.md, "System packages"), once per machine:

```bash
sudo apt-get install git curl unzip coreutils findutils
```

Also uv and the `synaptext` CLI. `bash families/semantic_fmri/setup.sh need <experiment>` lists anything still missing.

## 0. Headline findings

1. Every input of Tang et al. is public (OpenNeuro S3 + three Box zips), so the whole pipeline can be run. The upstream **evaluation code does not run as released at HEAD** (four open GitHub issues, section 2), so we carry a patch. [V]
2. The survey's fMRI benchmark numbers (CogReader Table 1) are **not on Tang's data** (they use Narratives, a different dataset, different task). They cannot be used as targets for method 1, and the two families do not share a target. [V]
3. CogReader's public repo has blank paths and no licence, needs HCP S1200 (restricted access) plus a Narratives preprocessing that it does not describe, ships only a 51 MB encoder checkpoint, and contains none of the four baselines. Its values cannot be recomputed from public code and data today. [V]
4. The survey table (tab_results.tex line 31) lists Tang et al. with no numbers, only qualitative text. There is no numeric survey value to cross-check against Tang's Table 1. [V]

## 1. Datasets

### 1a. Subject-ID mapping (needed because the repo and OpenNeuro name subjects differently)

| Repo ID | OpenNeuro ID | Evidence | Tag |
|---|---|---|---|
| S1 | UTS01 | Upstream issue HuthLab/semantic-decoding#4 says S1 has 81,126 cortical voxels. `mask_thick.nii.gz` of UTS01 has exactly 81,126 non-zero voxels (UTS02: 94,251; UTS03: 95,556) | V |
| S2 | UTS02 | Voxel counts alone do not decide it: repo ROI indices for S2 (max 91,909) and S3 (max 88,584) fit under both UTS02 and UTS03. ROI geometry does (`map_subjects.py`, 2026-12-04): mapped through a subject's `mask_thick.nii.gz` (voxel order = pycortex's, `flatnonzero` of the volume), each repo ROI forms compact clusters only under the right mask. Auditory ROI, 26-connected components / mean ROI neighbours per voxel: S1 under UTS01 2 / 17.8, under UTS02 89 / 5.4, under UTS03 102 / 5.0 (the known pair checks the method); S2 under UTS02 2 / 19.9, under UTS01 81 / 6.9, under UTS03 57 / 9.8; S3 under UTS03 2 / 18.7, under UTS01 86 / 5.6, under UTS02 46 / 7.4. The speech ROI agrees (4 components under the right mask, 56-84 under the wrong ones). After download, `tr_check.py` also checks that each subject's `.hf5` voxel count equals its mask count | V |
| S3 | UTS03 | As for S2 | V |

Mask path: `ds003020/derivatives/pycortex-db/UTS0X/transforms/UTS0X_auto/mask_thick.nii.gz` (upstream issue HuthLab/semantic-decoding#4 gives another path; this one works). [V]
The test-set subjects in ds004510 are only UTS01, UTS02, UTS03. [V]

### 1b. What to download (preprocessed derivatives only; raw BIDS is NOT needed)

Bucket `s3://openneuro.org` (anonymous). Sizes below are from S3 ListObjectsV2. [V]

| Need | S3 prefix | Size | Notes |
|---|---|---|---|
| Train responses, 82 stories x 3 subj | `ds003020/derivatives/preprocessed_data/UTS0{1,2,3}/<story>.hf5` | UTS01 17.81 GB, UTS02 20.70 GB, UTS03 20.98 GB (59.5 GB for the 82 train stories; the prefix holds 84 files per subject) | The 82 names come from `sess_to_story.json`, sessions 2-12,14,15,18,20 (the `train_EM.py` default). Extra 2 files are `wheretheressmoke`, `fromboyhoodtofatherhood`; do not use them for training |
| Train transcripts | `ds003020/derivatives/TextGrids/` | 84 files, 0.08 GB | Goes to `data_train/train_stimulus/<story>.TextGrid` |
| Test responses | `ds004510/derivative/preprocessed_data/UTS0X/<experiment>/<task>.hf5` | 3.26 GB total (UTS01 0.98, UTS03 1.15; 17 files each) | Goes to `data_test/test_response/S?/<experiment>/<task>.hf5`. Note OpenNeuro file names `attend-F`, `attend-M`, `alpha_repeat-1` match `eval_segments.json` keys |
| Test transcripts | `ds004510/derivative/TextGrids/` | 11 files, 1.7 MB | Goes to `data_test/test_stimulus/<experiment>/<task-prefix>.TextGrid` (code does `task.split("_")[0]`) |
| Cortical masks (optional, for ROI/voxel-count check) | `ds003020/derivatives/pycortex-db/UTS0X/transforms/UTS0X_auto/mask_thick.nii.gz` | ~15 KB each | |

Not needed: `ds003020/stimuli/` (85 wav, 9.69 GB), `sub-UTS*/` raw BIDS (UTS03 alone 23.5 GB), `freesurfer_subjdir` (3.5 GB), `pycortex-db` beyond the masks (2.1 GB), the other 7 subjects (about 80 GB). [V]
Whole `preprocessed_data` is 139.97 GB / 494 files (8 subjects; participants.tsv lists 10). [V]

Commands (non-interactive; untested on the server [U]; S3 listing and ranged GETs work from the Mac [V]):

```bash
export AWS_EC2_METADATA_DISABLED=true
B=s3://openneuro.org
aws s3 cp --no-sign-request --recursive $B/ds003020/derivatives/TextGrids  data_train/train_stimulus
for s in UTS01 UTS02 UTS03; do   # fetch only the 82 names listed in sess_to_story.json (sessions above)
  while read st; do aws s3 cp --no-sign-request $B/ds003020/derivatives/preprocessed_data/$s/$st.hf5 raw/$s/$st.hf5; done < train_stories.txt
done
aws s3 cp --no-sign-request --recursive $B/ds004510/derivative/preprocessed_data raw_test
aws s3 cp --no-sign-request --recursive $B/ds004510/derivative/TextGrids raw_test_tg
# then move into the repo layout: data_train/train_response/S1 <- UTS01, etc. (section 1a)
```
`train_stories.txt` is derived from `data_train/sess_to_story.json` (the file is in the Box train zip). HTTPS fallback if `aws` is unavailable: `https://s3.amazonaws.com/openneuro.org/<key>` returned 200 for `dataset_description.json` of both datasets. [V]
`openneuro-py` and datalad were not tested. [U]
Dataset licenses: ds003020 v4.0.0 CC0, ds004510 v1.1.0 CC0. [V]

### 1c. Extra model/LM data (Box.com) - host and reachability

README links four Box items. Probed with ranged GET `-r`, following redirects, from the Mac:

| Item | URL | Result | Size | Tag |
|---|---|---|---|---|
| `data_lm.zip` | `https://utexas.box.com/shared/static/7ab8qm5e3i0vfsku0ee4dc6hzgeg7nyh.zip` | 206, redirects to `public.boxcloud.com/.../download`; no login, plain curl works | 2,180,654,319 B (2.18 GB) | V |
| `data_train.zip` | `.../3go1g4gcdar2cntjit2knz5jwr3mvxwe.zip` | 206 | 29,389 B | V |
| `data_test.zip` | `.../ae5u0t3sh4f46nvmrd3skniq0kk2t5uh.zip` | 206 | 3,289,188 B | V |
| pre-fit models folder | `https://utexas.box.com/s/ri13t06iwpkyk17h8tfk0dtyva7qtqlz` | 200 but it is an interactive Box web app (JS page). Shows folders `S1`, `S2`, `S3`, `prefit_decoders`. **Not fetchable with curl** without reverse-engineering Box's API. HEAD requests on the zips return 404; use GET with a Range header | n/a | V |

Notes. [V] unless tagged.
- `data_lm.zip` contents (read from the zip central directory): `perceived/` and `imagined/` each with `model/{pytorch_model.bin 408 MB, optimizer.pt ~790 MB, config.json, ...}` and `vocab.json`, plus `decoder_vocab.json`. These are the fine-tuned GPT-1 checkpoints. `optimizer.pt` is not needed for inference (saves 1.6 GB).
- `data_test.zip` ships `eval_segments.json`, `idf_segments.npy` (49 MB, BERTScore IDF corpus) and **empty** `test_response/S?/...` directories; responses come from OpenNeuro (section 1b).
- `data_train.zip` ships `sess_to_story.json`, `respdict.json` (story -> TR count), `ROIs/S{1,2,3}.json` (speech and auditory voxel indices). Empty `train_response/` and `train_stimulus/`.
- Upstream issue HuthLab/semantic-decoding#12: README text says "pre-fit encoding models" but links to the pre-fit decoders folder. Whether pre-fit encoders exist in the S1-S3 folders is not known. [U]
- Box reachability **from mainland China is untested** [U]. Mitigation: download the three zips (about 2.2 GB) on the Mac and `scp`, or mirror them. Then record sha256 in the bench manifest. The pre-fit folder is optional (we train our own; the point is to run the training).
- Zip layout quirk: contains `__MACOSX/` and `.DS_Store`; extract with `unzip -x '__MACOSX/*'`.

## 2. Method 1: Tang et al. 2023

Our changes to the upstream are the span edits of `edits/series` ([docs/span-edits.md](../../docs/span-edits.md)):
one edit file per patch, with the same stem, giving the same files byte for byte, with none of the upstream's text.
`setup.sh` `prepare` applies them to the pinned commit with `synaptext _span_edits apply`; the last one adds our
`ridge_torch.py` (section 2b) as `decoding/utils_ridge/ridge_torch.py`. The public release holds the edit files and not
the patches, which carry upstream lines ([docs/third-party.md, HuthLab
changes](../../docs/third-party.md#huthlab-changes-semantic_fmri)). The patches stay in the development repository,
where `tests/test_span_edits.py` checks that both give the same files; this SPEC describes each change by its patch
number.

| Item | Value | Tag |
|---|---|---|
| Repo | https://github.com/HuthLab/semantic-decoding , default branch `main` | V |
| HEAD commit | `6b25dd5720ced1c4199cd9b9149061683b77ba6b` (2023-04-23, "refactor and add evaluation code"); `pushed_at` 2024-08-08 (no newer commit on main) | V |
| License | none found by the GitHub API | V |
| Dependencies | **No requirements file.** Imports: numpy, h5py, torch, transformers (`AutoModelForCausalLM`, `openai-gpt` config), jiwer, datasets (`load_metric`), bert_score, nltk (SnowballStemmer), scipy, tables. Upstream issue HuthLab/semantic-decoding#11 reporter ran: numpy 1.24.0, h5py 3.11.0, torch 2.0.0, jiwer 3.0.4, datasets 2.7.0, bert_score 0.3.13, transformers 4.28.1, tables 3.8.0, scipy 1.11.3, nltk 3.8.1 (no maintainer reply). Authors' versions are not published | V (issue) / U (that this set matches the authors' environment) |
| Python | not stated. Recommend Python 3.10 with the issue-#11 pins; `datasets==2.7.0` is required to keep `load_metric` (removed in later versions). `meteor` needs nltk `wordnet`, `punkt`, `omw-1.4` data (internet at first use) | U |
| Hardware code assumes | `GPT_DEVICE=EM_DEVICE=SM_DEVICE="cuda"` in `decoding/config.py`; ridge fitting in `utils_ridge/ridge.py` is NumPy on CPU (no torch). Bench: patch 0006 fits on the GPU (section 2b) | V |

Entry points (run from repo root):

```bash
python3 decoding/train_EM.py --subject S1 --gpt perceived     # encoding model -> models/S1/encoding_model_perceived.npz
python3 decoding/train_WR.py --subject S1                      # word-rate models (speech, auditory ROI)
python3 decoding/run_decoder.py --subject S1 --experiment perceived_speech --task wheretheressmoke
python3 decoding/evaluate_predictions.py --subject S1 --experiment perceived_speech --task wheretheressmoke --null 200
```
Use `--gpt imagined` for imagined speech (the repo selects the `imagined` checkpoint automatically at decode time).
Key config (`decoding/config.py`): GPT layer 9, 5 context words, stimulus delays 1-4 TR, ridge alphas logspace(1,3,10), 50 bootstraps, chunk 40, top 10,000 voxels, beam WIDTH 200, 5 extensions, LM_TIME 8 s, nucleus mass 0.9, eval WINDOW 20 s. [V]

**Upstream code at HEAD: points we patch or pin** (from reading code and open upstream issues HuthLab/semantic-decoding#9, HuthLab/semantic-decoding#10 and HuthLab/semantic-decoding#13; we confirmed the code lines; we have not run a patched copy) [V for presence, U for fix completeness]:
1. `utils_eval.py` uses `datasets.load_metric`, removed in current `datasets`. Either pin `datasets==2.7.0` or switch to `evaluate.load`.
2. `WER.score` has `use_score.append(error)` (undefined name; only hit when `use_score=False`, which `evaluate_predictions.py` does not use). Also the lists passed to `wer` are word lists, not strings (upstream issue HuthLab/semantic-decoding#9: "WER expects the length of ref and pred lists to be the same"); join to strings.
3. `evaluate_predictions.py` computes `story_scores` identically to `window_scores` (per-window array), then averages for the z-score. Behaviour is equivalent to the paper's story-level z-score only through the `.mean()`; the stored `story_scores` is per-window, not a scalar (upstream issue HuthLab/semantic-decoding#10). Compute the story-level score as mean over windows.
4. `run_decoder.py` tests `["perceived_movie", "perceived_multispeaker"]` for the +10 s shift but sets word-rate voxels using `"perceived_movies"` in the other branch of `run_decoder.py`'s `args.experiment in ["imagined_speech", "perceived_movies"]` (the task is named `perceived_movie`, so movie decoding takes the auditory ROI rather than the speech ROI). Only matters for the movie experiment.
5. `evaluate_predictions.py --null` defaults to **10**; the paper used **200** null sequences. Pass `--null 200`.
6. Reference transcript loading drops filler tokens; `run_decoder.py` for perceived speech uses `starttime=-10`, evaluation crops with `eval_segments.json` (`wheretheressmoke`: 10-592 s). Do not alter.

### 2b. Bench change: model fitting on the GPU, no CPU fit, decode or evaluation (patch 0006)

No model training runs on CPU in this bench, at all. Upstream fits both models with numpy on the CPU
(`utils_ridge/ridge.py`); S1's models (E5.2) were fitted that way before that rule (train_EM 4 h 15 min on 10
threads, 09:12-13:28Z; they are kept and not refitted). The S2 word-rate fit had run 9 h on 10 CPU threads when it was
stopped. S2 and S3 are fitted on the GPU with patch 0006:

- **Dtype.** Upstream computes in float64: the response `.hf5` files are `<f8`, `make_delayed` and `get_stim` build
  float64 arrays, so numpy's SVD and products run in float64 (the `dtype=np.single` argument of `ridge_corr` and
  `bootstrap_ridge` is never used). `utils_ridge/ridge_torch.py` computes in float64 too (`torch.float64`; TF32 only
  affects float32 matmuls) and returns numpy float64 arrays. That file is ours, not part of the patch:
  `families/semantic_fmri/ridge_torch.py`, which `setup.sh prepare` copies into the working copy after the series. [V]
- **Same algorithm.** `ridge()`, `ridge_corr()` and `bootstrap_ridge()` dispatch to ridge_torch when `SEMDEC_DEVICE`
  starts with `cuda`; otherwise upstream's numpy code runs unchanged. Step for step: the same Python `random.shuffle`
  held-out chunk selection called in the same order; the same SVD; `singcutoff` truncation where upstream truncates
  (every bootstrap sample, through ridge_corr) and not where it does not (`ridge()`, the final weights); `normalpha`;
  R^2 (`use_corr=False`, what train_EM and train_WR use) or correlation, NaN -> 0; the argmax of the bootstrap mean
  (numpy, verbatim); the final weights from the SVD of the full training set. train_EM's noise model calls `ridge()`
  82 times (so it runs on the GPU too), and its residual covariance goes through a new `resid_cov()`. cuSOLVER SVD
  driver: `gesvd` (`SEMDEC_SVD_DRIVER`).
- **Memory.** Responses (voxels) are processed in column blocks within `SEMDEC_RIDGE_MEM_MIB` (default 6144 MiB) on
  top of the stimulus SVD factors; every number is per column, so blocking changes none. The stimulus side cannot be
  blocked: the word-rate model's stimulus is the delayed ROI response, largest for S2's auditory ROI (3,701 voxels x 4
  delays = 14,804 columns, 27,449 rows), whose full-data SVD holds the input, cuSOLVER's working copy and U (3.0 GiB
  each) plus Vh (1.6 GiB). Measured on Azure ML (A100, E5.3, 2026-12-08/09): S2's word-rate fit peaked at 22,226 MiB
  allocated (it ran out of memory under a 16,384 MiB cap), S3's at 11,136, each encoding fit at 7,276. E5.3's
  `gpu_mem_mib` (pipeline/experiments.toml, with every measured peak) is 24,576. [V]
- **Equivalence.** `families/semantic_fmri/ridge_equiv.py` runs upstream numpy and ridge_torch on a seeded problem with
  rank-deficient stimulus (singcutoff exercised), seven different chosen alphas, a constant and a NaN response, in one
  block and in blocks of two responses, with `random` seeded identically: identical chosen alphas and random state,
  weights and fit metrics within 1e-9 of the largest weight / 1e-10 absolute. Torch on CPU (2026-12-04): all
  differences at or below 4e-15 relative. `tests/test_semantic_fmri_ridge_gpu.py` runs it; its CUDA variant runs on
  a gated card when `SEMDEC_TEST_GPU` names one, which the E5.3 pipeline's stage `e53-ridge-gpu-test` does on every
  E5.3 job (`pipeline/pipelines/e53.toml`). `azure_ridge_test.sh` runs that stage alone, without data
  (`pipeline/pipelines/e53_ridge_test.toml`), for a change to 0006. Each check prints a digest of the torch outputs
  (`torch_sha256`), so two versions of ridge_torch.py can be compared exactly on the same seeds. [V]
- **No CPU fallback.** Patch 0001 keeps `SEMDEC_DEVICE` defaulting to `cpu`, so 0006 adds `config.require_cuda()`:
  train_EM.py, train_WR.py, run_decoder.py and evaluate_predictions.py exit non-zero right after parsing their
  arguments unless `SEMDEC_DEVICE` is a CUDA device and torch sees one. `gpu_launch.py`, where every GPU stage starts,
  checks the same before the script runs. A job that lost its card fails instead of running on CPU. CPU is left
  only for stages that fit and decode nothing: data checks (`check_data.py`, `tr_check.py`, `map_subjects.py`), the
  run record (`record_tang2023.py`) and recomputes from saved outputs. `run_s1_cpu.sh`, `run_cpu.sh` and the CPU
  smoke decode (`smoke_decode.py`, E5.1) are removed. [V]
- **Not identical to an upstream run, on any device.** Upstream seeds numpy (`np.random.seed(42)`) but not Python's
  `random`, so the held-out chunks, and with them the chosen alphas, differ from run to run. GPT features for
  train_EM are computed on the GPU (float32, as upstream's `GPT_DEVICE = "cuda"`); S1's CPU-built features differ
  from GPU-built ones by float32 rounding only.
- **How to run.** `synaptext run E5.3 --gpu <card> -- --subjects S2 --stage models`: run_tang2023.py -> run_models.sh
  (train_WR.py, then train_EM.py) -> run_gpu.sh -> gpu_launch.py, on the granted card. Run dirs
  `$SYNAPTEXT_RUNS/semantic_fmri/train_WR_<ID>` and `train_EM_<ID>`; ridge_torch logs seconds and peak GPU memory per
  bootstrap.

Resources (all [U]; no run done; note 2026-12-28: these are estimates from before the runs; the E5.2 row of
docs/experiments.md gives measured times):
- RAM: train_EM loads all 82 stories for one subject. float32 on disk, `np.nan_to_num` copies; 81k voxels x ~27k TR is about 9 GB float32 (about 18 GB if promoted to float64) plus delayed stimulus 3072 x 27k. Bootstrap ridge holds per-alpha SVD and weights (3072 x 81k x 8 B is about 2 GB). Expect peak 60-120 GB; well inside 1 TB.
- Encoding model: upstream fits it with NumPy SVD/ridge on the CPU, 50 bootstraps x 10 alphas over all cortical voxels. S1 took 4 h 15 min on 10 CPU threads; S2 and S3 are fitted on the GPU (section 2b).
- Word-rate model: minutes.
- Decoding one story on one A100: beam 200 x 5 extensions per word-time slot with a GPT-1 forward per hypothesis; `wheretheressmoke` has 1,839 words. Estimate 1-3 h on one A100 (original authors reported GPU-hours on the order of hours per story; exact figure not read). Null generation x200: same LM without the encoding model, beam 10; estimate 0.5-1 h per 10 nulls on GPU, so 200 nulls is about 10+ h. Plan for it, or parallelize across GPU processes (80 GB is ample; GPT-1 is 0.5 GB).
- Metrics: BERTScore (downloads `roberta-large` from HF on first use) over about 580 windows x 200 nulls; minutes to an hour on GPU.

## 3. Method 2: CogReader (survey's fMRI benchmark)

| Item | Value | Tag |
|---|---|---|
| Paper | Lu, Nie, Xue, Cui, Li, Zhang, Wen, "Brain-Inspired fMRI-to-Text Decoding via Incremental and Wrap-Up Language Modeling", NeurIPS 2025, https://proceedings.neurips.cc/paper_files/paper/2025/file/dca63f2650fe9e88956c1b68440b8ee9-Paper-Conference.pdf | V (survey receipt: sha256 `6c1de137...fc0e`, 1,263,786 B) |
| Code | https://github.com/WENXUYUN/CogReader , single commit `9e06c9011b38d5521e51c2eec2474bed4a5e55b0` ("init", 2025-12-10). No license file | V |
| Content | `Phase1.py` (MAE pre-train on **HCP S1200**), `Phase2.py` (fine-tune on Narratives), `Phase3.py` (BART fine-tune), `Inference.py`, `Dataset/`, `Model/`, `environment.yml` (Python 3.10.15, torch 2.5.1, transformers 4.46.3, nibabel 5.3.2). Only checkpoint shipped: `Model/checkpoint/encoder.pth` (51 MB). No `decoder.pth` | V |
| Blockers | Every data/model path is an empty string (`model_path = ''`, `save_path = ""`); `NarrativesDataset.py` expects preprocessed `.pt` files under `train/` and `test/` per subject/task with **no preprocessing script or documented format**; Phase1 needs HCP S1200 (requires an HCP data-use agreement, so cannot be fetched non-interactively); the train/val/test story split (60/20/20 by story, per paper App. A.2) is not shipped | V |
| Narratives data | README: https://datasets.datalad.org/?dir=/labs/hasson/narratives (datalad). Size and which derivative CogReader used are not stated | V (URL in README) / U (size) |
| Baselines in the survey table | UniCoRN, EEG-Text, BP-GPT, PREDFT: **none are runnable from CogReader's repo**. `gh search repos` for BP-GPT, PredFT and UniCoRN returned no hits; their official repos were not located in this pass. EEG-Text was "retrained for fMRI" by the CogReader authors with unreleased code | V (search empty) / U (repos may exist under other names) |

Status: **CogReader is not runnable** until the authors release the preprocessing and split, or we re-implement it. Recommended: run it as a "blocked" row and email the authors for the Narratives `.pt` preprocessing, the split lists and `decoder.pth`. We have not contacted anyone.

## 4. Published targets

### 4a. Tang et al. (method 1) - source: Table 1 of the Nature Neuroscience paper (read from PMC11304553, https://pmc.ncbi.nlm.nih.gov/articles/PMC11304553/) [V for transcription of this page; numbers copied from the fetched summary, recheck against the PDF before publishing]

Story "Where There's Smoke" (Moth story, 1,839 words), perceived speech, whole-story scores:

| | WER | BLEU-1 | METEOR | BERTScore |
|---|---|---|---|---|
| Null (200 sequences, mean) | 0.9637 | 0.1908 | 0.1323 | 0.7899 |
| S1 | 0.9407 | 0.2331 | 0.1621 | 0.8077 |
| S2 | 0.9354 | 0.2426 | 0.1677 | 0.8104 |
| S3 | 0.9243 | 0.2470 | 0.1703 | 0.8116 |
| Machine-translation ceiling | 0.7459 | 0.4363 | 0.3991 | 0.8797 |

- Window: scores over a 20 s window centred on every second of the stimulus (Methods, "Language similarity metrics"); story score is the mean over windows. The repo's `WER` returns `1 - error`, so repo output for WER is a similarity, not Table 1's error rate. Convert before comparing. [V for code; U for the paper's convention beyond Table 1]
- BERTScore in the repo: `rescale=False`, `score="recall"`, IDF from `idf_segments.npy`. Table 1's ~0.8 magnitude is consistent with un-rescaled BERTScore. [U]
- BLEU-1 in the repo: HuggingFace `bleu`, `max_order=1`. METEOR: HuggingFace `meteor`. [V]
- Significance: story-level one-sided non-parametric test against the null, q(FDR) < 0.05 for all four metrics and all three subjects. Also 72-82% of time-points with BERTScore significantly above chance, mean percentile rank 0.85-0.91. [U beyond the fetched summary]
- Participants: S1, S2, S3 for the main analyses (cross-subject analysis uses 7; not needed). [V from page]
- Other test experiments: imagined speech (five 1-min Modern Love segments, `alpha`-`echo`, two repeats each), perceived movies (laluna, presto, partlycloudy, sintel; three have a reference), multi-speaker (`attend-F`, `attend-M`). Extended Data Fig. 5 gives the fraction of significant time-points under BERTScore: 72-82% perceived, 41-74% imagined, 21-45% movies (5a), and the four multi-speaker cells (5b). Read from the paper's full text on 2026-12-10; the E5.6 plan is section 9. Per-story score tables are in Supplementary Tables (not read). [V]
- Training data: 82 stories, 16 sessions, about 16 h per subject (paper says "sixteen hours"; repo default sessions list gives 15 sessions and 82 stories; the 16th is presumably session 1 or localizer; mismatch not resolved). [U]
- Null procedure: the same language model and beam search with the same predicted word times but random likelihoods, repeated 200 times. Paper text: beam 10, nucleus sampling. Repo: `Decoder(pred_times, 2*EXTENSIONS)` = beam 10. [V]

### 4b. Survey values (CogReader Table 1, method 2) - source: `fmri_results.json`, locator "Table 1 (p. 8); Section 4.3; Appendix A.2 (p. 21)"; receipt read pages 6-7 only

- Dataset: **Narratives**; split: different stories in train/validation/test, 60/20/20 percent; metrics on 0-100 scale; no uncertainty printed. [V from survey JSON]
- Windows 20 / 40 / 60 TR. CogReader row: BLEU-1 25.4 / 31.2 / 36.2; BERTScore-F 46.3 / 50.0 / 53.5. Baselines at 60 TR (BLEU-1 / BERTScore-F): UniCoRN 18.0 / 43.2, EEG-Text 22.1 / 47.7, BP-GPT 19.3 / 41.6, PREDFT 26.4 / 48.1. [V from survey JSON; not re-read from the PDF in this pass]

### 4c. Cross-check and mismatches

| # | Observation | Severity |
|---|---|---|
| 1 | The survey has **no numeric value for Tang et al.**; `tab_results.tex` line 31 says only "Gist recovered; transfer to imagined stories". Our Table 1 numbers are new to the survey. | info |
| 2 | CogReader Table 1 and Tang Table 1 are **incomparable**: dataset (Narratives vs ds003020/ds004510), window unit (20/40/60 TR vs 20 s), BERTScore (F, scaled 0-100 vs recall, raw 0-1), BLEU variant (reported as BLEU-1 on 0-100 vs HF BLEU-1 on 0-1). Do not put them in one column. | high |
| 3 | The survey JSON notes the test-prefix policy for baselines is not enumerated and that "no claim of independently audited autonomous decoding" is made. Tang's pipeline is the opposite: fully autonomous beam search with no reference prefix, so no leakage of this kind. | info |
| 4 | The survey receipt covers PDF pages 6-7, while the JSON locator cites p. 8 (Table 1) and p. 21 (App. A.2). The receipt does not list those pages. Re-read pages 8 and 21 before relying on the numbers. | medium |
| 5 | Narrative-set ROUGE and BLEU-2..4 values exist in the JSON but are outside this benchmark's targets. | info |

## 5. Controls

| Control | Paper / repo | How to run | Tag |
|---|---|---|---|
| Null-text baseline | LM-only decoding: same beam search and predicted word times, random continuation likelihoods; 200 repeats; z-score against null mean/std (story and per window) | `generate_null()` in `utils_eval.py`, via `evaluate_predictions.py --null 200`. Needs `data_lm` and a GPU | V (code) |
| Story-disjoint | Native. Train = 82 stories of ds003020 (sessions in `sess_to_story.json`); the test story `wheretheressmoke` is from ds004510 and `run_decoder.py` asserts `args.task not in encoding_model["stories"]`. Imagined-speech GPT checkpoint excludes the imagined stories from LM fine-tuning; for everything else use `--gpt perceived`. Check that the perceived GPT was not fine-tuned on `wheretheressmoke`: **not verifiable from the repo**; the paper states stories held out | V (assert) / U (LM fine-tuning corpus) |
| Within-story split | Not part of Tang's design. Not provided. If we add one (first 80% of an already-seen story for training, last 20% for test), it must be labelled as a bench-added ablation and is not compared with Tang's values | n/a |
| Shuffled-response control | Not in the repo. Bench-added (E5.5, `run_controls.py`): (a) the TR order of the test story's `resp` permuted (`numpy.random.default_rng(--seed)`), (b) a training story's response of the same subject substituted (seeded pick among stories with at least as many TRs, never the test story; cropped to the test length). A wrapper outside the upstream code writes the control response under `$SYNAPTEXT_RUNS/semantic_fmri/controls/<ID>/<control>/`, points `config.DATA_TEST_DIR` there and runs the unmodified `run_decoder.py`; `evaluate_predictions.py --null 200` scores it against the real transcript with fresh nulls. Expect every story-level z < 2. No new patch. S2 and S3 ran on their E5.3 states; S1 (`pipeline/pipelines/e55_s1.toml`) ran on the E5.6 S1 job's state, whose models were fitted on the GPU there, with its own uncontrolled wheretheressmoke decode on those models as the contrast | V (ran 2026-12-10 and 2026-12-11; 12 records in `results/semantic_fmri/tang2023_controls/`) |
| Cross-subject / chance on time-points | Paper reports percentile rank vs null per window. E5.4 (`timepoints.py`) recomputes it on CPU from the saved decode and score files: upstream's 20 s grid, per-window one-sided permutation p against that window's 200 nulls, BH across windows, share with q < 0.05 (same formulas as `record_tang2023.py`) | U |
| Sanity checks on training | Encoding-model voxel correlations: bootstrap `bscorrs` printed? (not saved). Add a held-out-story correlation check on cortex | U |

**Note (2026-12-28), S1's E5.5 records.** The four S1 records (`20261211T174158Z-controls-s1.json`,
`20261211T174158Z-controls-s1-seed1.json`, `20261211T174158Z-controls-s1-seed2.json` and
`20261211T192824Z-controls-s1-seed3.json`) say in `pipeline` that the decodes used "the subject's E5.2/E5.3 models".
They used the models fitted in the E5.6 S1 job, as each record's `notes` says. The two fits are not interchangeable:
the unaltered decode has BERTScore z 12.69 on the E5.6 S1 job's models and 14.58 on E5.2's. `run_controls.py` now takes
`--source-experiment`, as `timepoints.py` does, and records it as `source_experiment` and in `pipeline`.

## 6. Compute and disk estimate

| Item | Estimate | Tag |
|---|---|---|
| Disk, one subject (S1) | 17.8 GB train + 0.98 GB test + ~2.2 GB LM + models/results small = about 22 GB | V (inputs) |
| Disk, three subjects | 59.5 + 3.3 + 2.2 = about 65 GB inputs; add 20-50 GB of scratch/results. About 100 GB total, far below the 550 GB free | V inputs / U scratch |
| Disk if raw BIDS fetched by mistake | +23.5 GB per subject for ds003020 `sub-UTS0X` only | V |
| Time, 3 subjects, perceived speech only | Encoding: S1 4.3 CPU-hours (before the no-CPU-training rule), S2/S3 on the GPU (section 2b); decode 3 x 1-3 GPU-hours; null 3 x ~10 GPU-hours (parallelizable) | U |
| CPU RAM | peak 60-120 GB for train_EM; 1 TB is ample | U |

## 7. Recommended run order

1. Fetch `data_train.zip`, `data_test.zip`, `data_lm.zip`, verify sizes against section 1c, record sha256. Confirm Box from the server first (`curl -r 0-1000`).
2. Download S1 only: 82 train `.hf5` (17.8 GB) + TextGrids + the test `wheretheressmoke` response and TextGrid. Check `respdict.json` TR counts against the `.hf5` first dimension for all 82 stories.
3. Smoke test: `train_EM.py --subject S1 --sessions 2 3` (a 2-session subset) to validate shapes, then decode a 60 s imagined-speech segment (`alpha_repeat-1`) or the first minutes of `wheretheressmoke`. If the first full-length run is outside tolerance, check the evaluation patches first (section 2).
4. Apply the evaluation changes (section 2 items 1-3, 5); keep them in the family directory (`families/semantic_fmri/edits/`), never in the clone.
5. Full S1: train_EM, train_WR, run_decoder on `wheretheressmoke`, evaluate with `--null 200`.
6. Repeat for S2 (= UTS02) and S3 (= UTS03); mapping resolved in section 1a.
7. Only then, shuffled-response control (section 5) and secondary experiments (section 9).
8. CogReader: blocked (section 3). Contact the authors; do not start Narratives/HCP downloads.

## 8. Criterion

- **Tang Table 1, perceived speech, per subject**: with `--null 200`, our story-level BLEU-1, METEOR, BERTScore and (1-WER) of the decoded `wheretheressmoke` each lie above our own null mean with q(FDR) < 0.05 (one-sided), and each is within 0.02 absolute (BERTScore: 0.01) of the published S1-S3 value; ordering S1 < S2 < S3 is not required. The null mean must be within the same tolerance of the published null row.
- **Tang time-point significance**: 72-82% of windows with BERTScore above the null at q < 0.05 (published range for perceived speech; tolerance of 10 points).
- **Control**: shuffled-response story-level scores fall within the null distribution (z < 2).
- **Tang secondary experiments (E5.6)**: per subject, each share of significant windows within its published range across S1-S3 widened by 10 points on each side, and imagined-speech identification at least 9 of 10 scans (section 9d).
- **CogReader Table 1**: not defined until runnable. Provisional: at 60 TR, our BLEU-1 and BERTScore-F within 2.0 points of 36.2 and 53.5, on the authors' Narratives split, with seed spread reported (the paper prints none). The baselines' rows stay "quoted only".
- Tolerances are our proposal, not from the paper. [U]

## 9. E5.6 plan: secondary experiments (imagined speech, perceived movies, multi-speaker)

Paper read on 2026-12-10 from its full text (PMC11304553, the JATS XML that NCBI E-utilities `efetch`
serves; the PMC web page answers automated clients with a browser check). Everything below tagged [V] comes from that
text or from code and listings read the same day; the run has not happened yet.

**Note (2026-12-28).** E5.6 ran on 2026-12-11, after this plan was fixed. Its records, one per subject, are in
`results/semantic_fmri/tang2023_secondary/`.

### 9a. What the paper reports

| Item | Paper | Where | Tag |
|---|---|---|---|
| Statistic | Fraction of time-points whose BERTScore is significantly above the null, q(FDR) < 0.05; chosen "because it does not depend on the length of the stimuli" | ED Fig. 5 legend | V |
| Imagined speech | 41-74% of time-points | ED Fig. 5a | V |
| Perceived movies | 21-45% of time-points | ED Fig. 5a | V |
| Multi-speaker | female speaker attended 42-68%; female speaker while attending the male 0-1%; male speaker attended 63-75%; male speaker while attending the female 0-3% | ED Fig. 5b | V |
| Imagined identification | 100% top-1 for each subject: each scan's decode is most similar to the transcript of the story imagined; mean cross-entropy 0.23-0.83 bits (the similarities are normalised into probabilities; the normalisation is not described) | Main text, Methods, ED Fig. 2b | V |
| Attention | decode more similar to the attended than the unattended story, one-sided paired t-test across subjects, t(2) = 12.76 (female), 7.26 (male) | Main text | V |
| Tests | 200 null sequences; one-sided p = share of nulls scoring at least the observed score; "all tests were performed within each subject"; "the range across subjects was reported"; n = 3 (S1-S3) | Methods, Statistical testing | V |
| References | imagined: the subjects retold each story outside the scanner, transcribed by hand; movies: official audio descriptions, "for three movies" | Methods | V |
| Design | imagined: five 1-min segments, each cued twice in one 14-min scan; movies: four 4-6 min clips without sound; multi-speaker: two repeats of a 6-min overlay of two Moth stories, attending a different speaker on each | Methods | V |

Not stated in the text read: whether the FDR correction runs within each scan or over a subject's pooled windows,
how the shares of a subject's scans are combined, and which similarity the identification uses. The bench's choices
are fixed below, before any run (docs/protocol.md section 4).

### 9b. Data, code and models

- **Data** (CC0, no new download). ds004510 holds 17 test scans per subject, all fetched by `download.sh`
  (`ls_n(..., 17)`) and linked by `setup.sh prepare`: `perceived_speech/wheretheressmoke`,
  `imagined_speech/{alpha,bravo,charlie,delta,echo}_repeat-{1,2}`, `perceived_movie/{laluna,partlycloudy,presto,sintel}`,
  `perceived_multispeaker/attend-{F,M}`. Transcripts (`derivative/TextGrids/`): the five imagined stories, three movies
  (no `sintel`), `attend-F` and `attend-M`. Lengths of UTS01's files, from their sizes (81,126 voxels x 8 B a TR):
  imagined 30 TRs a scan, laluna 175, partlycloudy 141, presto 127, sintel 135, attend-F and attend-M 167 each
  (wheretheressmoke 291). [V: S3 listing, 2026-12-10]
- **Language model**: `data_lm.zip` has an `imagined/` GPT checkpoint next to `perceived/` (section 1c);
  `run_decoder.py` and `evaluate_predictions.py` select it for `imagined_speech`. [V]
- **Upstream code covers the three experiments** [V, read]: `run_decoder.py` picks the GPT checkpoint and the
  word-rate ROI per experiment (speech ROI for imagined speech and, with patch 0005, movies; auditory ROI for
  multi-speaker), starts word times at 0 s for every experiment but perceived speech, and shifts movie and
  multi-speaker word times by +10 s; `evaluate_predictions.py --references` scores one decode against several
  transcripts with the same nulls. Imagined speech loads `encoding_model_imagined.npz`: `train_EM.py --gpt imagined`,
  the same 82 stories with features from the imagined checkpoint. No identification or attention code is released.
- **What the bench adds** (no new patch): `run_models.sh em-imagined`; `REFS` and `METRICS` in `run_decode.sh`;
  E5.6 defaults in `run_tang2023.py` (tasks with a transcript, references, BERTScore, `--stage models-imagined`, one
  record per subject); `secondary.py`, the record; `pipeline/pipelines/e56.toml` and `azure_e56.sh`.
- **Models.** S2 and S3: the word-rate and perceived encoding models E5.3 fitted on Azure ML, in that job's run state
  (the E5.6 job is submitted under E5.3's job name, as E5.5 was), plus the imagined encoding model fitted in the E5.6
  job. S1: E5.2's models were fitted on CPU on the shared server before the GPU-only rule and are not on Azure ML, so the E5.6 job fits S1's word-rate, perceived
  and imagined models on the GPU (patch 0006); S1's E5.6 decodes therefore do not use E5.2's models, and its record says so.

### 9c. Bench choices

1. **Scans.** Imagined: all 10. Movies: laluna, partlycloudy, presto, the three with a reference (sintel is not
   decoded). Multi-speaker: both.
2. **Metric.** BERTScore only (recall, roberta-large, IDF from `idf_segments.npy`, not rescaled; `--metrics BERT`).
   ED Fig. 5 counts BERTScore. E5.4 showed that WER, BLEU-1 and METEOR cannot reach q < 0.05 with 200 nulls, and the
   HF `bleu` metric divides by the reference length, which is 0 in a window with no reference word (likely in the
   movies' audio descriptions). [U whether such windows occur]
3. **References.** Imagined: every scan against all five transcripts in one evaluate, so all share the same 200
   nulls; its own story gives the share, all five give identification and the mismatched-reference control.
   Multi-speaker: each scan against both stories; the transcript named `attend-F` is taken as the female speaker's
   story and `attend-M` as the male's (the dataset's names). Movies: their own description.
4. **Per scan and reference**, E5.4's formulas (`timepoints.py`): per-window one-sided p = (1 + #{null >= observed})
   / (1 + 200), BH across the scan's windows, significant when q < 0.05. A window with no reference word scores 0 for
   the decode and for every null (bert_score sets empty-reference scores to 0 [U, from its source; the run log shows
   the warning]) and so cannot be significant; the record counts such windows.
5. **Share** per subject and experiment: significant windows / windows, pooled over the experiment's scans (equal to
   the mean of the scan shares when the scans have the same length). Also reported, no criterion: the mean of the scan
   shares, and the share with BH across the subject's pooled windows.
6. **Identification**: a scan's similarity to a transcript is its story score against that transcript (mean window
   BERTScore); correct when its own story scores highest. Candidate set 5, chance 1/5 (evaluation rule 6).
7. **Story level**, reported: each scan's story score against its 200 null story scores (one-sided p, z), BH across
   the experiment's scans.

**Note (2026-12-28), item 2.** "Cannot reach" is too strong: WER, BLEU-1 and METEOR did not reach q < 0.05 in E5.4.
Over the three time-point records (S1 on the E5.6 S1 job's models) the smallest q is 0.056 to 0.097, with 29 to 50 of
the 563 windows at the p floor of 1/201. BH passes a window when some k windows have p at or below 0.05 k / 563, for
example 57 at the floor or 113 at p <= 2/201. An imagined scan has 41 windows, where 5 at the floor are enough, so
E5.4's result does not carry over to it by itself.

**Note (2026-12-28), item 6.** The raw story BERTScore depends on the transcript. The mean story score of the 200 null
sequences, averaged over the 30 imagined scans, is 0.805 for bravo, 0.801 for delta, 0.794 for alpha, 0.785 for
charlie and 0.781 for echo; the SD of a scan's nulls is 0.002 to 0.005. By the raw score the 30 scans pick bravo 17
times, delta 11 times and alpha twice. By imagined story, 6 of 6 bravo and 6 of 6 delta scans are correct, 2 of 6
alpha, 0 of 6 charlie and 0 of 6 echo. The preregistered count stays as measured: S1 5, S2 5, S3 4 of 10, below the
bound of 9 of 10. A post hoc analysis of the same records, not preregistered, ranks the five transcripts by the story
z against the same nulls (`by_reference.*.story_z`): 10 of 10 for each subject. By the story score minus the null mean
it is 9, 10 and 9 of 10 (S1, S2, S3). Chance stays 2 of 10 for both.

### 9d. Criterion (docs/experiments.md E5.6)

Per subject, the published range across S1-S3 widened by 10 points on each side, as for E5.4 (clamped to 0-100):

| Item | Published | Within tolerance when |
|---|---|---|
| Imagined share | 41-74% | 31-84% |
| Movie share | 21-45% | 11-55% |
| Female story, attend-F scan | 42-68% | 32-78% |
| Female story, attend-M scan | 0-1% | 0-11% |
| Male story, attend-M scan | 63-75% | 53-85% |
| Male story, attend-F scan | 0-3% | 0-13% |
| Imagined identification | 10 of 10 scans | at least 9 of 10 |

Each item is its own comparison per subject. `pipeline/published/targets.csv` gets no rows: each published value is a range
across subjects, not a per-subject number (the reason E5.4 has none); the record carries the range, its source and
the band.

### 9e. Controls (docs/protocol.md section 3)

- Rules 2 and 7: 200 null sequences per scan from the same language model, with the decode's word times and random
  likelihoods instead of the brain data: the permutation null and the language-model-only baseline.
- Rule 5, shuffled pairing: the decode against a mismatched reference. Imagined: the four other stories'
  transcripts (identification and the mismatched-reference share and z). Multi-speaker: the unattended story (two of
  the published cells). Movies get none: the clips differ in length, so another movie's description would leave
  windows empty by construction. E5.5 ran the shuffled and substituted responses on perceived speech.
- Story-disjoint: native. No scan's story is among the 82 training stories (`run_decoder.py` asserts the task is not
  a training story); the paper fine-tuned the language model on stories "not used for decoder training or testing".
- Rule 1: held-out unit scan; n = 10 imagined, 3 movie and 2 multi-speaker scans per subject; 3 subjects.

### 9f. Compute

Decode and evaluate scale with the number of predicted words, so with the TRs: per subject 1,077 scored TRs (imagined
300, movies 443, multi-speaker 334) against 291 for wheretheressmoke, whose decode took about 1.7 h on Azure ML (E5.5).
About 6-7 GPU-h of decode and a similar evaluate (BERTScore only, five references for imagined) per subject, plus the
imagined encoding fit (E5.3's perceived fits peaked at 7,276 MiB) and, for S1, the word-rate and perceived fits. One
`a100x8-lp` job per subject, its 15 scans in eight card chains (`e56.toml`): about 3-5 h for S2 and S3, 5-7 h for
S1. [U: estimates] GPU memory: decode 1.7 GiB and evaluate 1.5 GiB peaks in E5.3, so the Azure pipeline caps them at
4096 MiB; the fits there keep E5.3's 24576. E5.6's `gpu_mem_mib` is 8192, for `synaptext run E5.6 --stage
models-imagined` (E5.3's encoding fits peaked at 7,276 MiB). Disk: no new data.
