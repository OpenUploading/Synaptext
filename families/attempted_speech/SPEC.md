# Family: attempted speech -> text (intracortical arrays) - run specification

Scope: Willett et al. 2023 (Nature, participant T12, "B2T'24" data) and Card et al. 2024 (NEJM, participant T15, "B2T'25" data).
Status tags: **[V]** verified on 2026-12-03 by direct query or by reading cloned code; **[U]** unverified (stated from the paper, a secondary source, or an estimate).
Checks were run from a macOS workstation, not from the China GPU server. Reachability results for the server are therefore [U].

## 1. Datasets

| Item | Value | Tag |
|---|---|---|
| B2T'24 (Willett 2023) | https://doi.org/10.5061/dryad.x69p8czpq ; title "Data for: A high-performance speech neuroprosthesis"; Dryad version 9, 2023-09-01; license CC0; 80.44 GB total | V |
| B2T'25 (Card 2024) | https://doi.org/10.5061/dryad.dncjsxm85 ; title "Data for: An accurate and rapidly calibrating speech neuroprosthesis"; Dryad version 5, 2025-07-03; license CC0; 11.59 GB total | V |
| Metadata API | `GET https://datadryad.org/api/v2/datasets/doi%3A<DOI>/versions` and `/api/v2/versions/<id>/files` work with no token | V |
| File download | **Requires an OAuth bearer token.** `GET /api/v2/files/<id>/download` returns 401 `{"error":"Unauthorized, must have current bearer token"}`. `/downloads/file_stream/<id>` returns 403. The whole-version zip returns 405 ("too large", download per file) | V |
| Upstream `download_data.py` (B2T'25 repo) | Uses anonymous `urllib` against the same endpoint. **It will fail with HTTP 401 as written.** Patch it to send the `Authorization` header (below) | V |

### B2T'24 file list (per-file sha-256 in the API `digest` field)

| File | Bytes | Needed for |
|---|---|---|
| competitionData.tar.gz | 3,669,638,707 | **Core.** train/test/competitionHoldOut `.mat` for the PyTorch baseline |
| languageModel.tar.gz | 14,106,240,558 | **Core.** 3-gram WFST |
| languageModel_5gram.tar.gz | 38,245,502,441 | **Core** for the 5-gram + OPT target |
| derived.tar.gz | 8,062,039,321 | Optional: TFRecords and original TF RNN weights (speechBCI path) |
| sentences.tar.gz | 14,803,440,418 | Raw sentence blocks; not needed |
| tuningTasks.tar.gz | 941,344,404 | Not needed |
| diagnosticBlocks.tar.gz | 612,391,492 | Not needed |
| README.md and `*_readme.txt` (6 files) | under 9 KB each | Fetch for provenance |

Core download is about 56 GB compressed. [V] for sizes, [U] for extracted size (see section 6).

### B2T'25 file list

| File | Bytes | Needed for |
|---|---|---|
| t15_copyTask_neuralData.zip | 11,051,034,483 | **Core.** 45 sessions, 10,948 sentences, `hdf5_data_final/` |
| t15_pretrained_rnn_baseline.zip | 484,944,889 | Checkpoint, for a sanity check and as a reference |
| t15_copyTask.pkl | 57,786,348 | Online copy-task results (Card Fig. 2) |
| t15_personalUse.pkl | 1,132,664 | Conversation-mode data (Card Fig. 4) |
| README.md | 3,183 | Provenance |

### Non-interactive download (token is a prerequisite)

A human must register once. Create a Dryad account, create an API application under the account page, and obtain `client_id` and `client_secret`.
The token endpoint exists: POST to `/oauth/token` with bad credentials returns `invalid_client`. [V]
A successful token exchange was **not** tested, because that needs the user's credentials. [U]

```bash
export DRYAD_ID=...; export DRYAD_SECRET=...      # supplied by the user, never committed
TOK=$(curl -s -X POST https://datadryad.org/oauth/token \
  -d client_id=$DRYAD_ID -d client_secret=$DRYAD_SECRET -d grant_type=client_credentials \
  | "$SYNAPTEXT_ROOT/envs/core/bin/python" -I -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
# one file (resumable; token lifetime is short, so re-mint it between big files)
curl -L -C - -H "Authorization: Bearer $TOK" -o competitionData.tar.gz \
  https://datadryad.org/api/v2/files/2547369/download
sha256sum -c <<< "5b5c9784d80d5286e69352621366be2e4ff468e043e082e7aa7cbc90d18336b3  competitionData.tar.gz"
```

File IDs (all [V], taken from the API listing):

| B2T'24 file | ID |
|---|---|
| competitionData.tar.gz | 2547369 |
| languageModel.tar.gz | 2547356 |
| languageModel_5gram.tar.gz | 2547359 |
| derived.tar.gz | 2547370 |

| B2T'25 file | ID |
|---|---|
| t15_copyTask_neuralData.zip | 4150350 |
| t15_pretrained_rnn_baseline.zip | 4150349 |
| t15_copyTask.pkl | 4150348 |
| t15_personalUse.pkl | 4150347 |

Whether the token redirects to a pre-signed object-store URL, and whether that URL is fast from mainland China, is [U]. Fallback: download on a machine with better access and `rsync` to the server.

Hosted mirrors on HuggingFace or OSF were not searched. [U]

## 2. Language-model resources

| Item | Value | Tag |
|---|---|---|
| 3-gram WFST | `languageModel.tar.gz`, 14.1 GB compressed, **~60 GB RAM** | V (size); RAM from upstream README |
| 5-gram WFST | `languageModel_5gram.tar.gz`, 38.2 GB compressed, **~300 GB RAM** (server has ~1 TB, so OK) | V (size); RAM from upstream README |
| 1-gram WFST | Shipped inside the B2T'25 repo: `language_model/pretrained_language_models/openwebtext_1gram_lm_sil`. Useful as a smoke test and as the weak-LM baseline | V |
| Rescoring LLM | `facebook/opt-6.7b` from HuggingFace, auto-downloaded on first run. Needs ~12.4 GB VRAM (fits one A100). `huggingface.co` and `hf-mirror.com` both returned 200 for its config from this workstation | V (reachability), [U] from the server |
| Decoder code | B2T'25 repo `language_model/` (Kaldi/WeNet-derived `lm_decoder`, built by `setup_lm.sh`); original in speechBCI `LanguageModelDecoder/` (see pitfalls: the two copies differ) | V |
| Build from scratch | SRILM 1.7.3 (`make MAKE_PIC=yes World`), then CMake + `make -j8` in `runtime/server/x86`, then `run.sh` in `examples/speech/s0`. Only needed for a custom LM. The released WFSTs make it unnecessary | V (documented) |

### Build recipe (B2T'25 repo, env `b2txt25_lm`)

- Python 3.9, torch **1.13.1**, transformers 4.40.0, numpy 1.24.4, redis 5.0.6 (pins in `setup_lm.sh`). [V]
- System packages: CMake >= 3.14, gcc >= 10.1, redis-server. [V]
- Run `./setup_lm.sh` from the repo root. It runs `python setup.py install` in `language_model/runtime/server/x86`. [V]

### Known build pitfalls

1. **libtorch download will fail in China.** `CMakeLists.txt` in `language_model/runtime/server/x86` (lines 82-93) fetches `https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-1.13.1+cpu.zip` (SHA256 pinned). The user reports 403 from that host on the server. Workaround: obtain the same zip elsewhere, check the SHA256 from `CMakeLists.txt`, unzip it, and run cmake with `-DFETCHCONTENT_SOURCE_DIR_LIBTORCH=<unzipped dir>`. The `setup.py` honours `CMAKE_ARGS`. Alternative: `pip install torch==1.13.1` from PyPI or a local mirror (`pypi.org` returned 200 here) and point `Torch_DIR` at the wheel's `torch/share/cmake/Torch`. The CMake uses `-D_GLIBCXX_USE_CXX11_ABI=0`, so use the pre-cxx11-ABI libtorch (the `shared-with-deps` zip), and note that the PyPI wheel is also built with the old ABI. The wheel alternative has not been tried. [U]
2. Other FetchContent sources are on GitHub (gflags 2.2.1, glog 0.4.0, googletest 1.10.0, cnpy master, openfst 1.6.5 from `mjansche/openfst`) and Boost 1.75.0 from `archives.boost.io` (HEAD returned 200 from here). All have pinned SHA256. The `cnpy` source is `refs/heads/master.zip` with a pinned hash, so it can break if upstream moves. [V] for URLs, [U] for reachability from the server.
3. Delete `runtime/server/x86/build` and `runtime/server/x86/fc_base` before a rebuild, or the build fails (upstream `setup_lm.sh` aborts if they exist). [V]
4. torch 1.13.1 and CUDA: wheels from PyPI bundle CUDA 11.7 and run on A100. Training needs a **second env** (`b2txt25`: Python 3.10, torch from `download.pytorch.org/whl/cu126` per `setup.sh`). That index returns 403 on the server. Substitute `https://mirrors.aliyun.com/pytorch-wheels/cu126/` or `https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/` (both returned 200 here) via `--index-url` / `--find-links`, or just install the default PyPI torch. [V] for mirror reachability, [U] for wheel contents.
5. Two envs on purpose: LM decoding (torch 1.13.1) and RNN training (torch 2.x) communicate through Redis. Both processes must run on the same host. `bitsandbytes` (0.41.1 in the LM env) is only needed for 8-bit OPT; with 80 GB VRAM load OPT in fp16 and drop it if the build is troublesome. [U]
6. The speechBCI copy of `LanguageModelDecoder` and the B2T'25 copy differ (build scripts, an added `make_position_dependent_phones.py`, `dict.txt`). Use the B2T'25 copy for both datasets. Confirm with a decode of the 1-gram model that the B2T'24 LMs load under it. [V] for the difference, [U] for compatibility.
7. 5-gram decoding needs the `--rescore` flag in `language-model-standalone.py`. 3-gram and 1-gram runs do not use it. [V]

## 3. Methods

| Method | Repo | HEAD (git ls-remote, 2026-12-03) | Tag |
|---|---|---|---|
| Original TF RNN + LM decoder (Willett 2023) | github.com/fwillett/speechBCI | `522a9605ccf0818def80b6fd80007598e790408e` (2025-02-04, "Update boost link") | V |
| PyTorch GRU baseline for B2T'24 | github.com/cffan/neural_seq_decoder | `e01c313fb88c2158e55724bef0922e795eb81f55` (2024-07-31) | V |
| B2T'25 PyTorch baseline + LM + analyses (Card 2024) | github.com/Neuroprosthetics-Lab/nejm-brain-to-text | `980a5b7e96392210edf976d76bdb5d15d2e0e62b` (2025-07-28) | V |

Pin these SHAs in the runner. Do not track `main`.

### speechBCI (TF, reference only)

- `NeuralDecoder/setup.py` pins `tensorflow-gpu==2.7.0`, torch 1.13.1, transformers 4.28.1, numpy 1.25.0, Python 3.9. TF 2.7 with an A100 (CUDA 11.x) is awkward. Treat this repo as a reference, not the first run target. [V] (pins), [U] (A100 viability).
- Entry points are notebooks: `AnalysisExamples/rnn_step1_makeTFRecords.ipynb`, `rnn_step2_trainBaselineRNN.ipynb`, `rnn_step3_baselineRNNInference.ipynb`, `5gram+llm_rescoring.ipynb`, `buildLanguageModel.ipynb`. [V]
- Training time on one A100: [U], no figure found.

### cffan/neural_seq_decoder (primary for Willett data)

- Install: `pip install -e .` Pins in `setup.cfg`: torch==1.13.1, numpy==1.25.0, scipy==1.11.1, numba==0.58.1, scikit-learn==1.3.2, g2p_en==2.1.0, edit_distance==1.0.6, hydra 1.3.2. Python >= 3.9. [V]
- Entry points: `notebooks/formatCompetitionData.ipynb` (converts `competitionData` `.mat` to a pickle) then `python scripts/train_model.py`. [V]
- `train_model.py` config: 5-layer bidirectional GRU, 1024 units, 10,000 batches of 64, lr 0.02 constant, stride 4, kernel 32, 256 input features (area 6v only), white noise 0.8, offset 0.2. [V]
- **Hard-coded Stanford paths** in `train_model.py`, `formatCompetitionData.ipynb` and `eval_competition.py` (`/oak/stanford/...`). Patch to local paths. [V]
- **`scripts/eval_competition.py` does not run as written.** It imports `nnDecoderModel` and `neuralDecoder.utils.lmDecoderUtils` (from the TF repo), and its loop `for i, testDayIdx in testDayIdxs` unpacks ints. It also needs a 400 GB-RAM node (SLURM script). Plan to write our own evaluation wrapper on top of the B2T'25 LM-decoding code. [V]
- The trainer reports CER over phonemes (variable `cer`) on the `test` partition during training; no WER. [V]
- Training time on one A100: [U]. Rough estimate under 1 h (10k batches, small data), unmeasured. Measure and record.

### nejm-brain-to-text (primary for Card data)

- Training env `b2txt25`: Python 3.10, torch (cu126 index), numpy 2.1.2, transformers 4.53.0, h5py 3.13.0, etc. (`setup.sh`). LM env `b2txt25_lm` as in section 2. [V]
- Train: `cd model_training && python train_model.py` (reads `rnn_args.yaml`: day-specific 512x512 input layers, 5-layer GRU x 768, CTC, AdamW, 120,000 batches, AMP, 41 classes). Upstream states about **3.5 h on one RTX 4090** and an aggregate **val PER of 10.1%**. [V] (stated in README), [U] (A100 timing, expect similar or faster).
- Evaluate: `python evaluate_model.py --model_path ../data/t15_pretrained_rnn_baseline --data_dir ../data/hdf5_data_final --eval_type {val,test}` with Redis and `language-model-standalone.py` running. `val` prints PER and aggregate WER. `test` has no labels and writes a submission CSV. [V]
- Tested upstream on Ubuntu 22.04 with 2x 4090 and 512 GB RAM. [V]
- `rnn_args.yaml` has `gpu_number: '1'`. Set it to `'0'` on a single-GPU run. [V]

## 4. Published targets, splits, and cross-check with the survey

Survey sources, in the survey's own repository (not public; these paths are not in this repository):
`silent_speech/submission_version/tables/tab_results.tex`, `silent_speech/paper/evidence/editorial_revision_20260920/performance_results.csv` (P001-P024), `performance_sources.md`.

| ID | Target | Value | Split / setting | Source and locator | Can be recomputed offline? | Tag |
|---|---|---|---|---|---|---|
| W1 | Willett 2023, 125,000-word vocabulary | **23.8% WER**, 62 wpm | **Online, real-time, closed-loop** sessions with the participant (held-out sentences, 4 days) | Nature 2023 abstract (checked via Europe PMC); survey `tab_results.tex` row "Willett et al." matches | **No.** Online results cannot be recomputed from the released data | V (abstract); online detail [U] |
| W2 | Willett 2023, 50-word vocabulary | 9.1% WER | Online | Same abstract. Not in the survey table | No | V |
| W3 | speechBCI README, offline | **18.8% WER** (RNN + 3-gram), **13.7% WER** (RNN + 5-gram + OPT) | Trained on `train`, evaluated on the labelled `test` partition (last block of each day, 40 sentences total as stated by README) | speechBCI `README.md`, "Results" section | **Yes. This is the offline anchor for Willett** | V (README text) |
| W4 | B2T'24 baseline on the competition set | **9.7% WER** (RNN baseline; official 5-gram + OPT) | `competitionHoldOut`: 1,200 sentences, **labels hidden**, scored by EvalAI | Willett et al. 2024, arXiv:2412.17227 Sec. 1 (text checked); survey CSV P001 | Yes, but only through a submission | V (value); platform status [U] |
| W5 | B2T'24 system comparison | Linderman 11.05 / 9.22 / 8.00, LISA 8.9, TeamCyber 8.26, DCoND 8.09 / LI 7.29 / LIFT 5.77 | competition private set | arXiv:2412.17227 per survey CSV P002-P009; not re-read in this session | Context only; not a target | U |
| W6 | Original GRU + WFST baseline, B2T'24 | 9.76% (single seed); LightBeam's own reimplementation 9.71 +/- 0.08 SEM (10 seeds) | private test | arXiv:2603.14002 Table 1, per survey CSV P010 and P022 | Yes, same route as W4 | U |
| C1 | Card 2024, 125,000-word vocabulary | **97.5% word accuracy** (i.e. 2.5% WER), about 32 wpm | **Online** copy task | NEJM abstract: "sustained 97.5% accuracy over a period of 8.4 months", "approximately 32 words per minute" | **No** (online) | V (abstract) |
| C2 | Card 2024, first days | 99.6% (50 words, day 1), 90.2% (125k words, day 2) | Online | NEJM abstract | No | V |
| C3 | B2T'25 baseline RNN | **val PER 10.1%** | Labelled `val` split of `hdf5_data_final` | B2T'25 `model_training/README.md` | **Yes. Offline anchor for Card (PER)** | V (README text) |
| C4 | B2T'25 baseline WER with 5-gram + OPT | 6.67% (public partition), 7.00% (private partition) for the original official baseline; LightBeam reimplementation 6.31 +/- 0.12 / 6.72 +/- 0.05 | Kaggle test (1,450 sentences, public/private split), labels hidden | arXiv:2603.14002 Table 1, per survey CSV P012, P014, P023, P024 | Yes, only through a Kaggle submission | U |

### Cross-check against the survey

1. **W1 matches.** 23.8% WER, 125,000 words, 62 wpm are identical to the Nature abstract. The survey boundary ("LM contribution reported separately") is fair.
2. **C1 partly matches.** 97.5% accuracy matches the NEJM abstract. Two survey items could not be confirmed from the abstract: the "Final five copy-task sessions" boundary and "31.6 wpm" (the abstract says "approximately 32"). The 31.6 and the five-session wording are probably from the main text or Fig. 2. **Flag for a check against the NEJM full text** before this row is used as a comparison.
3. **Mismatch in comparability, not in values.** The survey's headline numbers (23.8% and 97.5%) are online closed-loop figures and cannot be recomputed from the released offline data. The quantities that can be recomputed offline are W3/W4 and C3/C4. The bench must not compare offline runs with 23.8% or 97.5%, and should say so in its table.
4. The 9.7% (survey/CSV P001) and 9.76% (CSV P022) both describe the B2T'24 baseline. They are not the same measurement: 9.7 is rounded from the organisers' text, 9.76 is the single-seed figure cited by LightBeam. Quote one and label it.
5. The retrospective page cites a validation count of 600 in one paper and 880 in another (survey `performance_sources.md`). The released B2T'24 data defines its own `test` partition, so use ours and do not try to match either.
6. **Competition test labels are hidden** for both families. B2T'24: `competitionHoldOut` redacted, EvalAI challenge 2099 (the page returned 200; whether the leaderboard still accepts submissions is [U]). B2T'25: Kaggle `brain-to-text-25` (anonymous request returned 404; the page is probably login-gated; submission status is [U]). A fully self-contained run can therefore only be scored on labelled splits (W3, C3). Anything on the hidden test needs a human to submit and paste the score back. [V] for hidden labels, [U] for platform availability.

## 5. Controls (none are provided upstream; we implement all of them)

All controls reuse the same trained-decoder pipeline and differ in one input. They are [U] as designs, not verified runs.

1. **Shuffled-neural-input control.** At evaluation, permute trial neural features across trials within a day (labels and lengths kept from the original trials; trim or pad to the target frame count). A real decoder should lose almost all accuracy. Report PER and WER with the same LM. Do this on the labelled splits only.
2. **Time-shuffled control.** Permute time bins within each trial, keeping per-trial feature statistics. This separates temporal structure from the day-level statistics a decoder can exploit.
3. **Noise-input control.** Replace features with Gaussian noise matched to per-day mean and std. This estimates what the LM alone produces.
4. **LM-only baseline (WER contribution of the LM).** Decode the shuffled/noise logits through the same 1-gram, 3-gram, and 5-gram (+OPT) settings, and compare with the real logits. LM contribution = WER(noise logits) minus WER(real logits). Also report the real-logit WER at each LM order (1-gram, 3-gram, 5-gram, 5-gram + OPT) as an LM ladder. Sentence overlap between LM training text and test sentences is a known leakage route: record LM corpus (OpenWebText-derived per upstream README) and check overlap against test transcripts. [U]
5. **Phoneme-only baseline.** Report PER alone (no LM) so decoder quality and LM strength are separated.
6. **Day-held-out evaluation.** The upstream splits hold out **blocks within every day**, not days, so both train and test see all days (and the day-specific input layers). A held-out-day control needs a custom split: train on all days except the last N (suggest N=3 for B2T'24 and N=5 for B2T'25, chronological), test on those days. Day-specific input layers cannot be fitted for unseen days; evaluate (a) with the nearest-previous-day layer and (b) with the layer fitted on a small labelled block. Both are our design choices. Record the split in a manifest. B2T'25 sessions that have only a `data_train.hdf5` (e.g. t15.2023.08.11, per the upstream README tree) must stay in training. [U]
7. **Seeds.** At least 3 training seeds for each target. Report mean and range, not a single run. LightBeam used 10 seeds for its comparison. [U]

## 6. Compute, disk, and run order

### Estimates (all [U] unless stated)

| Item | Estimate |
|---|---|
| Downloads (compressed) | B2T'24 core 56 GB [V sizes]; B2T'25 11.6 GB [V sizes]; OPT-6.7b ~13 GB fp16 [U] |
| Extracted disk | competitionData ~4-8 GB, 3-gram ~30-50 GB, 5-gram ~80-150 GB, B2T'25 ~15-25 GB; plan ~300 GB total including archives. 550 GB free is enough if tarballs are deleted after checksum |
| RAM | 3-gram ~60 GB, 5-gram ~300 GB [V from upstream README]. One 5-gram process at a time |
| GPU | Training fits in well under 80 GB. OPT-6.7b needs ~12.4 GB |
| Training, one A100 | B2T'25 baseline: upstream 3.5 h on a 4090 [V as stated], expect 2-4 h. cffan GRU: unmeasured, expect around 1 h. Controls reuse the trained model (inference only). 3 seeds is roughly 10-15 GPU-hours for B2T'25 |
| LM decoding | 5-gram + OPT over 1,200 to 1,450 sentences: unmeasured, expect hours per full pass. Decode in parallel shards, each with its own LM process, only if RAM allows (300 GB each) |

### Recommended run order

1. Get a Dryad token (human step). Download B2T'25 first (11.6 GB), then verify sha-256.
2. Build the `b2txt25` env (torch from a mirror) and the `b2txt25_lm` env (libtorch workaround from section 2). Smoke-test with the **1-gram LM** and the pretrained checkpoint on `val`. Pass criterion: runs end to end.
3. **C3**: retrain the B2T'25 baseline from scratch (seed 10, as in `rnn_args.yaml`) and score val PER.
4. **C4-offline**: val WER with 3-gram, then 5-gram + OPT, using the pretrained and the retrained checkpoint.
5. Download B2T'24 `competitionData`, `languageModel`, `languageModel_5gram`. Convert with `formatCompetitionData.ipynb` (patched paths).
6. **W3**: train the cffan GRU and score PER/WER on the `test` partition with 3-gram, then 5-gram + OPT. The decoding wrapper is our own (see section 3).
7. Controls (section 5) on the trained models: shuffled, time-shuffled, noise, LM ladder, day-held-out.
8. Hidden-test submissions (W4, C4) by a human, last.

### Criterion (one line each)

- **W3:** our retrained RNN + 3-gram test WER is within +/-3 points absolute of 18.8%, and RNN + 5-gram + OPT within +/-3 points of 13.7%, over at least 3 seeds (mean). The tolerance is our proposal, because upstream gives no seed variance. [U]
- **C3:** retrained baseline val PER (aggregate) is within +/-1 point of 10.1%, and the pretrained checkpoint re-evaluates to within +/-0.1 point of its own logged value. [U tolerance]
- **W4 / C4:** a submitted hidden-test WER is within +/-1 point of the cited baseline (9.7 / 9.76 for B2T'24; 6.67 public and 7.00 private for B2T'25). Marked "quoted only" if no submission was made (a hidden test set with nothing submitted; docs/experiments.md). Tolerance [U].
- **W1 / C1 (23.8% WER, 97.5% accuracy):** **cannot be recomputed offline.** Status is "quoted only" by definition. Only a labelled-offline analogue (W3, C3) is scored.
- **Controls:** a control meets its criterion when the shuffled-input WER is at least 10x (PER at least 3x) the real-input value, and the LM ladder is monotone in LM strength. This is a sanity criterion of ours, not a published number. [U]

## 7. Open items

- Test a real Dryad token exchange and a 1 MB range request with auth (not done: needs the user's credentials).
- Confirm the survey's "final five copy-task sessions" and "31.6 wpm" against NEJM full text.
- Verify libtorch 1.13.1 CPU zip availability on the server (user reports download.pytorch.org gives 403 there; from this workstation the URL answered with a 301).
- Measure A100 training time and 5-gram decode time; replace the estimates.
- Check EvalAI 2099 and Kaggle `brain-to-text-25` submission status with a logged-in account.
- Re-read arXiv:2412.17227 and arXiv:2603.14002 for W5/W6/C4 numbers (currently taken from the survey evidence CSV; W4's 9.7 was checked in the arXiv text).
