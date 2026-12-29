# Run specification: reading EEG -> text (ZuCo)

Written on 2026-12-03, before the runs. E2.1–E2.6 have run since, on Azure ML, and their records are under
`results/reading_eeg/`; sections that say how a run was done describe those runs. Every item is tagged
**[verified]** (checked against the named source when it was written) or **[unverified]** (inferred,
quoted from the survey, or not checked). "Survey evidence" = the survey's own notes on the reading papers, from its
earlier benchmark expansion (not public).

## Requirements

System packages for this family's setup (families/SETUP.md, "System packages"), once per machine:

```bash
sudo apt-get install git curl coreutils findutils util-linux
```

Also uv and the `synaptext` CLI. `bash families/reading_eeg/setup.sh need <experiment>` lists anything still missing.

## 1. Datasets

Both corpora are public OSF projects. The OSF API listed them with no login. [verified]

| Corpus | OSF project | Title (API) | Last modified (API) |
|---|---|---|---|
| ZuCo 1.0 | https://osf.io/q3zws/ (node `q3zws`) | Zurich Cognitive Language Processing Corpus | 2022-03-17 |
| ZuCo 2.0 | https://osf.io/2urht/ (node `2urht`) | ZuCo 2.0 | 2023-08-25 |

Layout of OSF Storage [verified via `https://api.osf.io/v2/nodes/<id>/files/osfstorage/`]:

- ZuCo 1.0: `task1- SR/`, `task2 - NR/`, `task3 - TSR/` (folder names contain spaces and an
  irregular hyphen), each with `Matlab files/`, `Raw data/`, `Preprocessed/`; plus `scripts/`,
  `task_materials/` (4 CSVs, about 0.2 MB, including `duplicate_sentences.csv`), `answers/`.
- ZuCo 2.0: `task1 - NR/`, `task2 - TSR/`, each with `Matlab files/`, `Raw data/`,
  `Preprocessed/`; plus `scripts/`, `task_materials/` (21 CSVs), `answers/`.

Files each method loads. All three read only the per-subject `results<SUBJ>_<TASK>.mat` files from
the `Matlab files/` folders. None uses Raw data or Preprocessed.

| Folder | Files | Size (sum of OSF `size`) [verified] | Used by |
|---|---|---|---|
| ZuCo1 `task1- SR/Matlab files` | 12 | 11.00 GB | Wang, NeuSpeech, GLIM |
| ZuCo1 `task2 - NR/Matlab files` | 12 | 10.35 GB | Wang, NeuSpeech, GLIM |
| ZuCo1 `task3 - TSR/Matlab files` | 12 | 8.37 GB | Wang/NeuSpeech (variant `task1_task2_task3`), GLIM |
| ZuCo2 `task1 - NR/Matlab files` | 18 | 34.59 GB | Wang/NeuSpeech (variant `task1_task2_taskNRv2`), GLIM |
| ZuCo2 `task2 - TSR/Matlab files` | 18 | 32.75 GB | GLIM only |

Totals: Wang/NeuSpeech SR+NR+TSR is about 29.7 GB. Wang/NeuSpeech SR+NR+NRv2 is about 55.9 GB.
GLIM (all five folders) is about 97.1 GB, plus the `task_materials` text and label files.
Wang's v2 converter drops subject YMH (dyslexia, incomplete data) [verified in
`util/construct_dataset_mat_to_pickle_v2.py`]. GLIM's ZuCo1 subject list has 12 subjects including
ZDN [verified in its STEP3 notebook]; Wang's `unique_subj` setting names 11 ZuCo1 subjects. Subject
counts per method after filtering are [unverified].

**Access conditions.** The OSF API reports both projects as `public: True`. A direct download URL
returned `302` to `files.osf.io` with no authentication, and the redirected URL answered `200` with
`Content-Length: 473607789` for `resultsZDN_SR.mat` (HEAD requests only). No registration or
click-through was encountered. [verified] The ZuCo licence terms were not located. [unverified]
Yin et al. state they used ZuCo "with the authorization from their respective maintainers"
[verified in the paper]. Check the OSF wiki or licence field before redistributing derived data.

**Download, non-interactive.** Implemented as `families/reading_eeg/download.sh zuco1|zuco2` (md5 per file,
resumable, byte-range segments for ZuCo2; see its header). Measured on the retired shared server on 2026-12-04: one OSF
connection got 23-35 KiB/s at best, and that server topped out near 1 MiB/s in total to OSF; by 10:20Z it had fallen to about
12 KiB/s per connection. The public Hugging Face datasets usst-ziyi/ZuCo1.0 and usst-ziyi/ZuCo2.0 mirror both
OSF projects: all 72 `Matlab files` have the OSF sha256 and size (OSF API vs the mirror's LFS oid, checked
2026-12-04). `families/reading_eeg/hf_fill.py zuco1|zuco2` fetches them through hf-mirror.com (about
4.2 MiB/s with 16 connections), uses only identical files, and checks each against the OSF md5. download.sh
then re-checks everything against OSF and writes the manifest; the task_materials CSVs are not on the
mirror and still come from OSF.

**On any machine** (families/SETUP.md): `families/reading_eeg/setup.sh env|prepare <E2.1..E2.6>` and
`setup.sh data <zuco1|zuco2>` do all of the above with no site knowledge (workspace `~/.synaptext` unless
`SYNAPTEXT_ROOT` is set; official package sources unless a site profile in `families/sites/` says otherwise; the Hugging
Face mirror is `$ZUCO_HF_MIRROR`, huggingface.co by default). Contract and exit codes:
`families/lib/workspace.sh`. For GLIM (E2.1, E2.6), `env` builds `envs/reading_eeg_glim` and fetches
google/flan-t5-large@0613663 and sentence-transformers/all-MiniLM-L6-v2@1110a24. Each file is checked against the hub
at that commit, and each weight file also against a sha256 in `setup.sh`. For E2.1 it also fetches the official
checkpoint, checked against figshare's published size and md5 and the sha256 in `run_e21.py`. `prepare` runs
`glim_prep.py`. `setup.sh lock <experiment>` re-resolves an env's `lock/<env>.in` (maintainers). The Azure step scripts
call `setup.sh` too.

**Provenance of the downloaded bytes** (a mirror is accepted because every file is checked against
OSF's own hashes before it counts, and the files are `.mat` data, not code):
- OSF (`q3zws`, `2urht`) stays the canonical source. Both manifests (`$SYNAPTEXT_DATA/_manifests/zuco1.tsv` from
  `synaptext fetch --verify-only`, and download.sh's `MANIFEST[_zuco2].tsv`) give the OSF download URL for every file.
  A file counts only when its md5 equals the OSF API md5.
- The bytes of some or all Matlab files come from usst-ziyi/ZuCo1.0 and usst-ziyi/ZuCo2.0 via hf-mirror.com.
  `hf_fill.py` takes a file only when the mirror's LFS sha256 and size equal the OSF API sha256 and size. The
  joined file must match the OSF md5 before it is moved into place.
- Which files came from the mirror is recorded per file in `$SYNAPTEXT_DATA/zuco/hf_mirror_<corpus>.tsv`: path, size,
  OSF md5 and sha256, OSF download URL, mirror URL, UTC time. The files fetched before this record existed were
  backfilled from the `ok` lines of the fill log, after re-checking each md5 (`hf_fill.py <corpus> --from-log`).
- The dataset tomls (`pipeline/datasets/zuco1.toml`, `zuco2.toml`) say the same.

The original outline follows. The loop below was
tested only up to the listing and HEAD stage. The download itself was not run. The file list comes from the OSF API, which pages at 100 entries and
is unauthenticated.

```bash
# scripts/download_zuco.sh  (outline; needs $SYNAPTEXT_ROOT/envs/core/bin/python, curl, ~100 GB free)
set -euo pipefail
ROOT=${ZUCO_ROOT:-$HOME/datasets/ZuCo_raw}
fetch_folder () {   # node  folder_id  dest_dir
  mkdir -p "$3"
  "$SYNAPTEXT_ROOT/envs/core/bin/python" -I - "$1" "$2" <<'PY' | while IFS=$'\t' read -r name url; do
import sys, json, urllib.request
node, fid = sys.argv[1], sys.argv[2]
u = f"https://api.osf.io/v2/nodes/{node}/files/osfstorage/{fid}/?page%5Bsize%5D=100"
while u:
    d = json.load(urllib.request.urlopen(u, timeout=60))
    for f in d["data"]:
        if f["attributes"]["kind"] == "file":
            print(f["attributes"]["name"], f["links"]["download"], sep="\t")
    u = d["links"].get("next")
PY
    curl -L --fail --retry 5 -C - -o "$3/$name" "$url"
  done
}
# Matlab-files folder ids as returned by the OSF API on 2026-12-03 [verified]
fetch_folder q3zws 5b4eee366d4eb300106ec69c "$ROOT/ZuCo1/task1-SR/Matlab_files"
fetch_folder q3zws 5b4eee6d33f0b9000cba7151 "$ROOT/ZuCo1/task2-NR/Matlab_files"
fetch_folder q3zws 5b4eee966d4eb300106ec71c "$ROOT/ZuCo1/task3-TSR/Matlab_files"
fetch_folder q3zws 5af93ed67bf0b90012e5d340 "$ROOT/ZuCo1/task_materials"
fetch_folder 2urht 5ddea2baab905e0009e77b0d "$ROOT/ZuCo2/task1-NR/Matlab_files"   # Wang/NeuSpeech NRv2 + GLIM
fetch_folder 2urht 5ddea32684c479000b6fd31a "$ROOT/ZuCo2/task2-TSR/Matlab_files"  # GLIM only
fetch_folder 2urht 5de509d784c479000b746d99 "$ROOT/ZuCo2/task_materials"
# Each file's md5 is in the API response (attributes.extra.hashes); verify after download.
```

Alternative: `pip install osfclient` (0.0.5 on PyPI [verified]) and
`osf -p q3zws clone <dir>`. That clones whole projects, including Raw data and Preprocessed. The
folder sizes were not measured, so prefer the per-folder script above. [unverified for osfclient
behaviour]

Directory layouts expected by each repo:
- Wang/NeuSpeech: `~/datasets/ZuCo/{task1-SR,task2-NR,task3-TSR,task2-NR-2.0}/Matlab_files/*.mat`.
  [verified from README and converters]
- GLIM: `data/raw_data/ZuCo1/{task1- SR,task2 - NR,task3 - TSR}/Matlab files/` and
  `data/raw_data/ZuCo2/{task1 - NR,task2 - TSR}/Matlab files/`, plus `task_materials/`.
  [verified from README]

Cross-task duplicate sentences. ZuCo1 `task_materials/duplicate_sentences.csv` lists 48 sentences
that appear in both normal reading and task-specific reading (columns:
`sentence,sentence-id-normal-reading,sentence-id-task-specific-reading`). [verified: parsed the
CSV; it is CR-delimited]. This matters for any split that pools NR and TSR (section 2).

## 2. Methods

Common caveat: all three cite sentence-level ZuCo data of about 10^4 (subject, sentence) pairs
with roughly 10^3 unique sentences per corpus. The exact counts per split were not computed.
[unverified]

### 2.1 EEG-To-Text (Wang & Ji, AAAI 2022), the "original" code

- Repo: https://github.com/MikeWangWZHL/EEG-To-Text. HEAD `a07cf91452a4ee67eb413c38ff7bab56c6987545`
  (2024-06-30, `main`). The repo is **archived** and its README points to NeuSpeech. [verified via
  `git ls-remote` and `gh api`]
- Licence: none reported by GitHub. [verified]
- Env (`environment.yml`): conda env `EEGToText`, pytorch 1.9.0, cudatoolkit 11.1, transformers
  4.6.1, nltk 3.5, scipy 1.6.2, h5py 2.10.0, pip packages `fuzzy-match`, `rouge`. Python version is
  not pinned. `torchmetrics` is imported by `metrics.py` but is **not** in the env file. [verified]
  Whether torch 1.9/cu111 runs on an A100 is [unverified] (CUDA 11.1 does include sm_80).
- Preprocess: `bash scripts/prepare_dataset.sh`. It runs `util/construct_dataset_mat_to_pickle_v1.py
  -t {task1-SR,task2-NR,task3-TSR}`, then `..._v2.py` (ZuCo2 NR), `get_sentiment_labels.py` and
  `get_SST_ternary_dataset.py`. The last step needs the Stanford Sentiment Treebank; it is not
  needed for text decoding. Output: `~/datasets/ZuCo/<task>/pickle/<task>-dataset.pickle`.
  [verified]
- Train: `scripts/train_decoding.sh` runs `train_decoding.py --model_name BrainTranslator
  --task_name task1_task2_taskNRv2 --one_step --pretrained --not_load_step1_checkpoint
  --num_epoch_step1 20 --num_epoch_step2 30 -lr1 5e-5 -lr2 5e-7 -b 32`. The model is BART-large
  with an EEG encoder. [verified for the script; BART-large from the reading of the model name,
  unverified]
- Eval: `scripts/eval_decoding.sh`. `eval_decoding.py -tf True|False -n True|False`. [verified]
  `-tf False` uses `model.generate(max_length=100, num_beams=5, repetition_penalty=5.0)`.
  `-tf True` takes the argmax of the teacher-forced logits. `-n True` replaces the input with
  `torch.rand_like` (uniform [0,1)).
- Split: `setting='unique_sent'` in `data.py`. For each task pickle, sentences in file order are
  cut at 80% / +10% / rest, and all subjects are included in every split. So splits are
  slot-disjoint within a task, which is sentence-disjoint only when the task's materials present
  each sentence once (ZuCo 2.0 NR does not, pitfall 6), and have no cross-task guard.
  `unique_subj` (train on 9 subjects, dev ZMG, test ZPH) exists for SR only. [verified from
  `data.py`]
- Known pitfalls:
  1. The AAAI-era evaluation used teacher forcing implicitly. NeuSpeech's README quotes the code
     and shows garbled predictions. HEAD adds explicit `-tf`; the commit "new version enabling
     non-teacher forcing eval" is 81470f7 (2024-03-25). [verified]
  2. The published 40.1 BLEU-1 is a teacher-forced number (survey flag: `teacher_forcing=yes`).
     A comparison with it uses `-tf True`. The arXiv text never mentions teacher forcing; v3 adds an
     "[Edit]" footnote about a bug in the original evaluation code. [verified: Table 3 read
     2026-12-04; the teacher forcing is in the code, below]
     The scorer of the paper's time: `eval_decoding.py` at 9e8b99c (2021-07-30, the only version
     before arXiv v1) runs the model with the labels, takes the argmax over all positions, cuts at
     the first `</s>`, and scores NLTK `corpus_bleu` on BART subword tokens
     (`convert_ids_to_tokens(..., skip_special_tokens=True)`) with the four uniform weights. That
     is `bleu_matched.py`'s tf mode exactly, so E2.3 reads `bleu*_nltk_bpe` of `tf_eeg`. [verified
     against the GitHub file at 9e8b99c]
     The pinned a07cf91 trains as 9e8b99c did: `train_decoding.py`, `data.py`, both converters and
     `BrainTranslator.forward` differ only in paths, makedirs, comments, the sentiment-label lookup
     and the added `generate()` (whitespace- and AST-level diff, 2026-12-04). [verified]
     Training rows: on our ZuCo 1.0, Wang's loader logs SR 3609, NR 2645 and TSR 3697 (E2.2 seed
     312), against the paper's Table 2 counts of 3391, 2406 and 3372, although the converter and
     loader logic is unchanged since the paper. The cause is open (a different ZuCo release? a
     different NaN filter at the time?). E2.3 records its own `split_sizes` next to the paper's.
     [measured]
     Note (2026-12-28): the total is the paper's. E2.3 trains on 3609 + 2645 + 4456 = 10710 rows, and Table 3 (v1 and
     v3) prints 10710 for this row. Table 2's counts for SR, NR and NRv2 sum to 10253. Table 3's rows without NRv2
     (3391, 5797 and 9169) follow Table 2. Jo et al. Table 1 lists the same 3609 and 2645. The likely reading is that
     Wang & Ji trained their two 10710 rows on these per-task counts. [E2.3 record; papers read]
  3. Cross-task duplicates (48 NR/TSR sentences, section 1) can land in different splits when
     `task1_task2_task3` is used, and ZuCo 2.0 NR draws on the same Wikipedia pool as ZuCo 1.0
     NR / TSR. The recipe keeps the paper's per-task cut. The E2.2 and E2.3 records count the
     leak as `cross_task_overlap` (`cross_task_overlap.py`): per task, the
     unique test sentences whose loose key (make_disjoint_split's normalisation) is also in a
     training split of any task in the run, plus a superset with make_disjoint_split's 0.9
     fuzzy rule. [measured per run]
     **Note (2026-12-28).** The fuzzy counts in the two records, 8 of 112 test sentences in E2.2 and
     4 of 106 in E2.3 (`in_any_train_fuzzy_0.9`), are lower bounds, and so is the fuzzy count of 3 in
     item 6. They were made with difflib's default autojunk and in one order. That score can fall far
     below the plain ratio when the training key has 200 or more characters, so a near copy of a long
     sentence can be missed (`split_audit.ratio`). `split_audit.best_fuzzy` now scores without autojunk,
     in both orders. The records are not edited. The next aggregation of E2.2 and E2.3 counts again
     once the run's saved `cross_task_overlap.json` is removed. The exact counts, 7 of 112 and 4 of 106,
     do not use difflib.
  4. Order-based split: the split depends on the order of sentences in the converter output.
     Record the sentence list per split as a hash.
  5. `metrics.py` uses torchmetrics `BLEUScore(n_gram=i)` (uniform weights, cumulative), which is
     a different implementation from NeuSpeech's NLTK `corpus_bleu`. Numeric equivalence was not
     checked. [unverified]
  6. Within-task repeats: `unique_sent` cuts by slot index and never deduplicates, so a sentence
     the materials present twice can sit in train and in test of the same task. ZuCo 2.0 NR
     presents 6 sentences in two reading blocks each (`task_materials` nr_1/nr_2, nr_1/nr_3,
     nr_2/nr_7 and three in nr_4/nr_7), so 12 of the NRv2 pickle's 349 slots are repeats. The
     repeats come from the materials, not the converter: every subject that has a slot has the
     same sentence there (13 to 18 subjects per slot). Both converters keep the slots in file
     order, so the nr_7 copies, last, land in dev and test. Of NRv2's 36 unique test sentences, 3
     are in NRv2's own training split under the loose key (slots 318, 320 and 326 repeat 192, 193
     and 96), 2 of them with identical raw text (326 and 96 differ only by a hyphen-minus vs an
     en dash), and 3 under the 0.9 fuzzy rule. One dev sentence (slot 312) repeats a training
     one (190). E2.3's `cross_task_overlap` counts the 3 as `in_own_task_train`. In E2.2's task
     set (ZuCo 1.0 SR + NR + TSR) no test sentence is in its own task's training split.
     `make_disjoint_split` (E2.5) drops later copies as `within_task_repeat`. [measured on the
     full 18-subject pickle, 2026-12-04]

### 2.2 NeuSpeech/EEG-To-Text (Jo et al., noise-input audit)

- Repo: https://github.com/NeuSpeech/EEG-To-Text. HEAD `01582402809aa4fd8079dfb397faf04babc5d9e8`
  (2025-08-11, `main`; `main` is the only branch even though the README says "master").
  Licence: none reported. [verified]
- Env: the same pins as Wang (torch 1.9.0, cudatoolkit 11.1, transformers 4.6.1, h5py 3.4.0).
  `eval_decoding.py` also imports `evaluate` (`evaluate.load("sacrebleu")`, which needs network
  access at run time) and `rouge`; `evaluate` is not in `environment.yml`. [verified]
- Preprocess: same scripts as Wang (`scripts/prepare_dataset.sh`). [verified]
- Train: `scripts/train_decoding*.sh`, `train_decoding.py --model_name T5Translator
  --task_name {task1_task2_task3|task1_task2_taskNRv2} --one_step --pretrained
  --not_load_step1_checkpoint --num_epoch_step1 20 --num_epoch_step2 30 -lr1 2e-5 -lr2 2e-5 -b 32
  --train_input {EEG|noise}`. BrainTranslator (BART) is also available. [verified]
- Eval: `scripts/eval_decoding_*.sh`, `eval_decoding.py --test_input {EEG|noise}
  --train_input {EEG|noise}`; decoding is `model.generate(max_length=56, num_beams=5)`. The code
  also logs the teacher-forced strings alongside, so one run gives both modes. [verified]
- Split: same `unique_sent` 80/10/10 per task as Wang (identical `data.py` logic). [verified]
  Jo et al. describe it as "partitioned by unique sentences (Section 2.2)". [from a summariser
  read of arXiv HTML; unverified at the wording level]
- Pitfalls: `ZuCo_dataset(..., test_input='noise')` has **noise as the constructor default**
  [verified at `data.py:161`]. Any caller that omits the argument silently gets random input. Pin
  it explicitly in our wrapper. Noise here is `torch.randn`, whereas Wang uses uniform `rand_like`
  (verified). Do not mix the two across methods without saying so.

### 2.3 GLIM (Liu, Shen, Liu; arXiv 2505.17099)

- Repo: https://github.com/justin-xzliu/GLIM. HEAD `e1f202cb793cfe7292fbc0072a4c26a7dd0660d9`
  (2025-06-01, `main`). Licence: CC BY-NC-SA 4.0 (non-commercial; check that it fits this repo's
  use). [verified]
- Framework: PyTorch Lightning 2.4.0, transformers 4.40.*, peft 0.12.0, python 3.9, numpy 1.26.4,
  torchmetrics 1.3.1, timm 0.9.16, einops 0.8.0. The torch pin is commented out in
  `environment.yml` (comment says 2.3.1); CUDA version not stated. [verified]
- Text decoder: `google/flan-t5-large` by default (`flan-t5-xl`, `bart-large-cnn` and
  `madlad400-3b-mt` also supported); `generate(num_beams=2)` with EEG embeddings fed as encoder
  outputs, i.e. no teacher forcing. [verified in `model/glim.py`]
- Preprocess: notebooks `data/__STEP1..4_*.ipynb`. The repo ships `data/tmp/zuco_label_8variants.df`
  (1.7 MB), so one can start at STEP3 (`__STEP3_eeg_preproc.ipynb`: .mat to 128 Hz EEG
  dataframe) and skip the LLM text-variant generation. [verified]
- Train: `python train.py` (200 epochs by default; wandb logger; 8 GPUs, `devices = [0,1,2,3,4,5,6,7]`).
  Test: `python test.py` loads `checkpoints/glim-zuco-epoch=199-step=49600.ckpt`, `bsz_test=24`, seed 42, bf16-mixed.
  [verified]
- Domain labels (the paper's "domain prompts"): each sample carries its reading task (`<NR>` or `<TSR>`), dataset and
  participant. `PromptEmbedder` (`model/modules.py`) turns them into one vector that conditions the EEG encoder. The
  model's `prompt_dropout_probs` sets which labels it gets: with probability 1.0, a label is replaced with the unknown
  entry (`<UNK>`) in training and at test. The paper's best model (Table 1, row Ours) is trained with 0, 0.1 and 0.1 for
  task, dataset and participant, and tested with all three (Section 4.4 and Table 3). The published `train.py` sets
  `(0.0, 1.0, 1.0)`: the task label only, the variant in Table 3's row Train {t}, Test {t}. [verified in the code at
  e1f202c and in the paper's LaTeX source]
- Checkpoint: figshare doi 10.6084/m9.figshare.29115161.v1, one file of 226,695,792 bytes
  (about 227 MB). The licence field was empty in the API. [verified via figshare API]
- Split (STEP4): per (dataset, task) group, unique texts are shuffled with `np.random.default_rng(42)`
  and cut so that train/val/test is about 8:1:1; texts that appear more than once in a group are
  forced into train. So it is text-disjoint, but the cut is made per group, so cross-task or
  cross-dataset duplicates (for example the 48 NR/TSR pairs) are not handled by this code. [verified
  from the notebook; the consequence for our data is unverified]
- Noise test: `GLIMDataModule(eval_noise_input=True)`; the repo ships generated texts from a noise
  test and a prompt-free test in `results/`. [verified]
- Pitfalls: wandb is required by default (set `WANDB_MODE=offline`). The data and results are
  tied to the 8-variant label table, so "reference text" is not the single original sentence
  unless the scoring step picks it; SemKey reports both original-reference and augmented-reference
  BLEU for GLIM (7.84 vs 26.30). Use the original-reference value for comparison. [survey evidence]

#### E2.1 run design (written 2026-12-09, before any GLIM number was measured)

- **Preprocessing** (`glim_prep.py`): upstream STEP3 and STEP4 notebooks executed headless and unmodified
  (`jupyter nbconvert --execute` in envs/reading_eeg_glim) on links to our md5-checked Matlab files and the shipped
  label table (sha256 checked at e1f202c). The step fails unless the counts equal those printed in upstream's own
  executed notebooks: STEP3 keeps 11,113 of 13,284 ZuCo 1.0 and 11,222 of 13,302 ZuCo 2.0 records (22,335), STEP4
  matches all of them and assigns train 17,908 / val 2,200 / test 2,227. These are also the counts in GLIM Appendix A.4
  and in SemKey v3 §4, so SemKey's rerun used this split. [verified: notebook outputs, GLIM LaTeX source, SemKey HTML]
- **Test** (`glim_shim.py`): upstream `test.py` via runpy with three additions only: a file logger in place of
  WandbLogger (metrics and the per-sample table to JSON), a wrapper on `GLIM.test_step` that notes each sample's text
  uid (to map table rows back to sentences), and the input variant (noise = upstream `eval_noise_input`; zero; shuffled
  within participant, `upstream_shim.derange`). `GLIMSampler` drops test samples that do not fill a batch of 24
  distinct texts, so n is reported as tested.
- **Labels at test** (added after the run): the released checkpoint holds `prompt_dropout_probs = (0.0, 0.1, 0.1)` and
  `evaluate_prompt_embed = 'src'`, so in every test pass the model gets the reading task, dataset and participant labels
  of the sample (§2.3, "Domain labels"). Noise, zero and shuffled input replace the EEG only (noise and shuffled also its
  mask): the labels stay those of the tested sample, also when its EEG comes from another one. So the score of each
  control includes what the labels alone tell. The same holds for E2.6, whose model gets the task label only. [verified
  in upstream's `data/datamodule.py`, in `glim_shim.py`, and in the settings the runs saved (`hparams.json`)]
- **GLIM's own metrics** (targets from GLIM arXiv 2505.17099 v1 Table 1, checked in the paper's LaTeX source): the
  logged `test/mean_*` values; retrieval = the mean over (task, dataset, subject, raw task) groups of the group-level
  top-1/top-5 among the first 24 samples (Table 1 caption: "average across subgroups of 24 sentences"; §4.1). The
  per-batch retrieval of `test_step` is reported beside it.
  Note (2026-12-28): Table 1's retrieval is now read as the per-batch value, not as the group mean above. `test.py` tests
  batches of 24 distinct texts. `GLIMSampler` (`data/datamodule.py` at e1f202c) drops the pairs that do not fill one, so
  92 batches hold 2,208 of the 2,227 test pairs, and `test_step` logs the retrieval of each batch
  (`test/retrieval_acc_top01-batch<i>`). All 16 ACC-1 and ACC-5 values of Table 1 are k/2208 to 4 decimals (180, 775, 81
  and 457 for the rows Ours and Ours (N_in)); 5 of the 16 are k/1416, the denominator of the group mean (59 groups x 24).
  The paper does not name the logged metric, so this is inferred from the denominators. Its Section 4.1 points the other
  way: it describes the subgroups of 24 as grouped by reading task, subject, dataset and corpus source, which is the
  group mean's wording. From this date the targets use `retrieval_acc1_batch` and `retrieval_acc5_batch`; the records
  keep the group mean as `retrieval_acc1` and `retrieval_acc5`. Measured with EEG input, per batch (group mean): E2.1 ACC-1 7.97 (7.13), ACC-5 35.28 (36.23); E2.6 ACC-1 7.43 (7.20), ACC-5 32.43
  (31.00). With noise input: E2.1 3.62 (3.67) and 20.43 (20.90); E2.6 4.53 (4.24) and 21.01 (21.47).
- **SemKey's metrics** (SemKey arXiv 2603.03312v3; its code is not public, "will be released upon acceptance").
  SemKey leaves open the BLEU implementation, the embedding model and the distractor pool. Fixed here, before any run:
  original-reference BLEU-1 = GLIM's per-sample `BLEU1@RAW` (torchmetrics, whitespace tokens, the T5-decoded raw
  sentence as the only reference) averaged over samples, corpus-level reported beside it; 24-way = SemKey Eq. 3 with
  `sentence-transformers/all-MiniLM-L6-v2` @ 1110a24 (mean pooling, L2 norm), distractors drawn without replacement from
  the other unique test sentences, measured as the exact expectation of the 1000-trial estimate; the literal estimate
  (7 seeds x 1000 trials) and a pair-weighted pool are reported beside it. If the SemKey values are outside
  tolerance while the GLIM Table 1 values are within it, the likely cause is one of these unstated choices, and the
  record says so.
- **Controls** ([protocol](../../docs/protocol.md) §3): noise / zero / shuffled input on the same checkpoint (paired sign-flip p, EEG >
  control; the readers of a sentence flip together); the permutation null of the output-reference pairing (1000 exchanges
  of the sentences of a dataset, none kept, the same for every reader; overall and per-participant p) for
  original-reference BLEU-1 and 24-way, and the same null with the sentences exchanged within one (dataset, raw task)
  group, which an output that tells only the task does not beat; the leak-free subset (test sentences found, by NFKC or
  letters-only key, in no training split of any group: GLIM's STEP4 forces texts that recur anywhere in the label table
  into train, so this should be close to all of the test set); chance for every accuracy.

#### E2.6 run design (written 2026-12-10, before training)

- **Training** (`glim_shim.py train`, `run_e26.py`): upstream `train.py` executed unmodified, as written: eight GPUs
  (`devices = [0..7]`, DDP), batch 72 per GPU (`GLIMSampler` shards the batches over the GPUs), 200 epochs,
  bf16-mixed, Adam lr 1e-4, seed 42, a full validation with generation every 10 epochs, a checkpoint every 10 epochs
  (all kept). The shim adds the same file logger as the test (its `experiment.dir` names the checkpoint directory),
  a checkpoint ledger and a wrapper on `Trainer.fit` that resumes after a preemption. Lightning starts ranks 1-7 from
  `sys.argv`, so the shim executes `train.py` in place (not through `runpy`, which would put `train.py` in
  `sys.argv[0]`).
- **Resume and isolation**:
  - After each save, rank 0 appends the file, epoch and step to `train_logs/checkpoint_ledger.jsonl`, keyed by the run
    id. Only that run's ledger lines are resume candidates. A fresh run has no ledger, so its first invocation starts
    from scratch. Checkpoint files the ledger does not list for the run are reported and never used, for resuming or
    as the final checkpoint.
  - A smoke run's id ends in `-smoke` and a full run's never does, so they never share a folder. The step script
    removes a smoke's checkpoints, on the node and on the state mount, once the smoke has passed.
  - `GLIM.on_save_checkpoint` drops the frozen flan-t5-large weights. So before resuming, the checkpoint must hold the
    ledger's epoch and step and exactly the model's other weights; only then is `strict_loading` switched off.
  - Every invocation is appended to `train_logs/resume_history.jsonl`: the attempt, what it resumed from, and what it
    skipped or ignored. The record carries the whole history.
- **Step count** (corrected 2026-12-10 after the smoke run, before any full run): the earlier note here expected about
  31 steps per epoch, which was wrong.
  - `ZuCoDataset(df, 'train')` builds one row per pair and target-text variant: 17,908 pairs × 8 variants = 143,264
    rows. `GLIMSampler` cuts about 1,989 batches of 72 from them each epoch and gives each of the eight GPUs an
    eighth: 248 steps per epoch.
  - The smoke run took exactly 248 per epoch on eight GPUs. 200 epochs give 49,600 steps, the step count in the
    released checkpoint's name (`epoch=199-step=49600`).
  - The record compares the step count the run took with the released one (`training.steps_equal_released`); it does
    not assume they match.
- **Labels** (added after the run, from the code and the paper): `train.py` as written gives the model the reading task
  label only, in training and in all four test passes; the dataset and participant labels are the unknown entry (§2.3,
  "Domain labels"). The `glim-e26-*` targets are the paper's Table 1 row Ours, a model trained and tested with all three
  labels. This is a known difference between the run and that row, and it is in E2.6's `setup_differences`
  (`pipeline/experiments.toml`) with the paper's Table 3 values for the task-only variant.
- **Test, metrics, controls:** the epoch-199 checkpoint goes through E2.1's four test passes and scoring unchanged
  (same targets as E2.1's GLIM Table 1 rows, `glim-e26-*`; the SemKey rows are about the released checkpoint and are
  not E2.6 targets). The record also carries E2.1's measured values beside this run's.
- **Compute**: one low-priority a100x8 node, about 7-9 h (GLIM paper: about 7 h on
  8 GPUs) plus about 1 h of setup and testing; the preprocessing is restored from the `glim` state mount.

Other survey methods (DeWave, C-SCL, CET-MAE, BELT-2, EEG2Text multi-view, SEE, Brain-CLIPLM,
SemKey): public code was **not checked** here; they are out of scope for this run.
[unverified]

## 3. Published targets

"Survey" = survey evidence CSV. All values percent.

| # | Method | Metric | Value | Setting | Source locator | Cross-check |
|---|---|---|---|---|---|---|
| T1 | EEG-To-Text (Wang & Ji) | BLEU-1 | 40.1 | teacher-forced; `unique_sent` per task (not sentence-disjoint within NRv2, §2.1 pitfall 6); ZuCo1+NRv2 | arXiv 2112.02690 v1 and v3, Table 3, row "SR v1.0 + NR v1.0 + NR v2.0" [verified 2026-12-04: BLEU-1/2/3/4 40.1/23.1/12.5/6.8, ROUGE-1 P/R/F 31.7/28.8/30.1, 10710 training samples; identical in v1 and v3] | matches survey CSV and CET-MAE Table 1. E2.3 target `wang-e23-tf-bleu1`. Table 2 lists 3391 / 2406 / 4456 training samples for SR / NR / NRv2 (sum 10253, not 10710); the paper names no BLEU implementation. Note 2026-12-28: E2.3's own counts, 3609 / 2645 / 4456, sum to 10710 (§2.1 pitfall 2) |
| T2 | EEG-To-Text, autoregressive | BLEU-1 (original ref) | 11.90 (BLEU-2 1.58) | no teacher forcing; SemKey authors' rerun on the full ZuCo 1.0 + 2.0 (over 22K pairs) with GLIM's raw-EEG preprocessing (104 channels) and a unique-sentence split of 17,908 / 2,200 / 2,227; SemKey notes this baseline outputs identical sentences for all inputs | SemKey arXiv 2603.03312v3, Table 2 ("Prior Model (w/o tf)", "Standard (w/o MTV)" column) | paper re-read 2026-12-04. Context only, not a target: not Wang & Ji's word-level SR+NR+TSR on ZuCo1. E2.2's targets are T4/T6 BART EEG/EEG |
| T3 | EEG-To-Text, autoregressive | 24-way generated-text accuracy | 4.17 (chance 4.17) | same SemKey setup as T2 | SemKey v3 Table 1 | matches survey CSV; context only |
| T4 | BART/T5 on ZuCo, autoregressive | BLEU-1 | BART EEG/EEG 13.69; T5 EEG/EEG 16.64 (Table 2: SR v1.0 + NR v1.0 + TSR v1.0) | no TF; unique-sentence 80/10/10 (the same `unique_sent` code as Wang's repo); BLEU type not stated in the paper, the upstream eval computes NLTK corpus_bleu on subword tokens. BART EEG/EEG (13.69 AR, 39.31 TF, T6) is also E2.2's target | Jo et al. arXiv 2405.06459v4 Table 2 [all 16 BLEU-1 cells transcribed from the arXiv HTML on 2026-12-04 into `pipeline/published/targets.csv`; the journal PDF is still unread] | not in survey evidence; new row. Table 1 gives the test set: SR 456 + NR 350 + TSR 601 = 1,407 samples. Note 2026-12-28: Table 1's rows for NR v2.0 and TSR v1.0 are exchanged. Its NR v2.0 row (3,697 training / 458 development) has our TSR v1.0 counts, and its TSR v1.0 row (4,456 / 522) our NR v2.0 counts. SR + NR + TSR has 456 + 350 + 392 = 1,198 test samples, as in the E2.2 and E2.4 records |
| T5 | same, noise inputs | BLEU-1 | BART Random/Random 14.22; T5 Random/Random 15.54 (Table 2) | no TF | Jo et al. Table 2 | supports survey phrase "noise inputs scored similarly" |
| T6 | same, teacher-forced | BLEU-1 | BART EEG/EEG 39.31; Random/Random 39.69; T5 43.50 vs 43.63 (Table 2) | TF | Jo et al. Table 2 | noise matches or exceeds EEG |
| T7 | UniCoRN on ZuCo, split (a) | BLEU-1 | 58.09 on original test, 18.54 on leak-free additional test | Yin et al., "Rethinking Cross-Subject Data Splitting for Brain-to-Text Decoding", EMNLP 2025 (https://aclanthology.org/2025.emnlp-main.289, arXiv 2312.10987v4), Table 3; decoding mode: see mismatch 1 | the survey quotes "58.1 fell to 18.5" | numbers verified in the paper PDF; see mismatch 1 |
| T8 | EEG2Text (Wang & Ji) in Yin et al. | BLEU-1 | 51.22 original / 17.41 additional (split a); leak-free split (f) 24.49 | Yin Tables 3 and 5; original-test values teacher-forced (inferred from Appendix E Table 6: no-TF 21.99 for (a), 13.52 for (f)); additional-test values: mode not stated | Yin et al., EMNLP 2025 (arXiv 2312.10987v4) | verified in PDF; values re-checked 2026-12-04 |
| T9 | GLIM (official checkpoint) | BLEU-1 (original ref) / 24-way | 7.84 / 10.74 | autoregressive; SemKey rerun | SemKey v3 Tables 2 and 1 | matches survey CSV; GLIM's own paper not re-read [unverified] |
| T10 | GLIM (its own Table 1) | BLEU1@MTV / BLEU2@MTV / ROUGE1@RAW / retrieval ACC-1, ACC-5 (24) / sentiment / relation / corpus | 26.04 / 10.56 / 12.27 / 8.15, 35.10 / 42.69 / 32.45 / 93.48; noise input 18.24 / 4.51 / 11.11 / 3.67, 20.70 / 35.73 / 14.49 / 62.73 | autoregressive; GLIM's split 17,908 / 2,200 / 2,227 | GLIM arXiv 2505.17099 v1 Table 1, rows Ours and Ours (N_in) | read in the paper's LaTeX source 2026-12-09 (tab:main); E2.1 targets glim-e21-* |

Mismatches and flags:

1. **Survey table row (Yin et al.).** The values 58.1 and 18.5 are real (Yin et al. Table 3, UniCoRN
   split (a): 58.09 on the original test set, 18.54 on the additional leak-free test set). But the
   model is **UniCoRN**, not EEG-To-Text, the split is a cross-subject split family, and the
   paper's own term is "text stimuli leakage", not sentence overlap. Yin et al. do not say
   whether Table 3 is teacher-forced. The original-test values (EEG2Text 51.22, split (f) 24.49,
   UniCoRN 58.09) equal the "With Teacher-Forcing" column of Appendix E Table 6, so they are
   teacher-forced. This is inferred, not stated. The no-TF counterparts are EEG2Text (a) 21.99,
   EEG2Text (f) 13.52 and UniCoRN (a) 19.47. The additional-test values (17.41, 18.54) have no
   stated mode (checked against the paper, 2026-12-04). The survey evidence
   directory has no receipt for Yin or Jo; the survey row is not backed by the files in
   `reading/`. Suggest rewording to name UniCoRN or giving the EEG2Text numbers.
2. **Jo et al. venue.** The survey bib cites Scientific Reports 16:350 (2026,
   doi 10.1038/s41598-025-29587-x). The Nature page redirected to an auth wall in this session and
   was not read. The numbers in T4-T6 come from arXiv v4 (2405.06459) and may differ from the
   journal version. [unverified]
3. **Survey evidence.** DeWave BLEU-1 41.35 (original) vs BELT-2 table 43.35; GLIM BLEU-1 MTV 26.32
   (SemKey Table 1) vs 26.30 (Table 2); SemKey older v1/v2 values (19.5, 16.2) are superseded by v3
   (16.24). All are already noted in HANDOFF.md. Not relevant to our three methods except GLIM.
4. **Wang repo HEAD already contains non-TF evaluation.** "Published" 40.1 therefore needs `-tf True`
   for a comparison, and our autoregressive number will be near T4, not near T1.

## 4. Controls (run for every method, same split and checkpoint recipe)

| Control | Wang | NeuSpeech | GLIM | Status |
|---|---|---|---|---|
| C1 noise EEG at test (train on EEG) | `eval_decoding.py -n True` (uniform [0,1)) | `--test_input noise --train_input EEG` (normal) | `GLIMDataModule(eval_noise_input=True)` | built in [verified] |
| C1b noise at train and test | not built in | `--train_input noise --test_input noise` | not built in | partial [verified] |
| C2 zero EEG input | not built in | not built in | not built in (`evaluate_prompt_embed='zero'` zeros the prompt, not the EEG) | Wang, NeuSpeech: `upstream_shim.py eval --variant zero` (word-level EEG set to 0, masks unchanged); GLIM: `glim_shim.py test --variant zero` (EEG 0, masks unchanged) |
| C3 shuffled EEG-sentence pairing | none found by grep | none found by grep | none found by grep | Wang, NeuSpeech: `upstream_shim.py eval --variant shuffled` (each test sample takes the EEG, masks and length of a different sentence, same participant where possible; seed 0; the pairing is saved); GLIM: `glim_shim.py test --variant shuffled` (same derangement on text uid) |
| C4 sentence-disjoint split, across tasks and corpora | within-task only | within-task only | within-group text-disjoint | ZuCo1: `make_disjoint_split.py` (§4.1); ZuCo1 NR vs ZuCo2 NR waits for ZuCo2 |
| C5 autoregressive decoding | `-tf False` | default `generate` | default (`generate`, beams 2) | built in [verified] |

Report every metric for the EEG run and for C1-C3 side by side, and report the TF and non-TF
numbers for Wang and NeuSpeech. A result is only called "decoding" if the EEG run beats noise,
zero and shuffled by more than the seed spread (3 seeds minimum; the seed spread itself is
[unverified] until measured).

### 4.1 How the runners apply the controls (E2.2, E2.4, E2.5)

`run_e22.py`, `run_e24.py` and `run_e25.py` run in the core env (for `synaptext/records.py`) and start the pinned
upstream code in `envs/reading_eeg_wang` one subprocess at a time through `upstream_shim.py`
(`eeg2text.py` holds the shared code). The shim runs the upstream `train_decoding.py` / `eval_decoding.py`
unmodified with `runpy` as `__main__` and adds only:

- **Training seed.** Both upstream train scripts hard-code seed 312. The shim wraps `np.random.seed`,
  `torch.manual_seed` and `torch.cuda.manual_seed_all` so that 312, and only 312, becomes the run's seed
  (312, 1312, 2312; 312 is the upstream run). The eval seeds stay upstream's (Wang 312, NeuSpeech 20).
- **Zero and shuffled test input.** `data.ZuCo_dataset` is replaced by a subclass that builds the split
  exactly as upstream does, records (task, subject, slot, sentence) for every kept sample, and then changes
  the test split. Noise input stays the upstream flag (Wang `-n True`, NeuSpeech `--test_input noise`).
- **CUDA memory cap** at `SYNAPTEXT_GPU_MEM_MIB` (the experiment's `gpu_mem_mib`), for shared cards.
- **Decode-id capture** (Wang eval only, env `SYNAPTEXT_DECODE_IDS_OUT`). `tokenizer.batch_decode` is wrapped
  to write the target and prediction ids it is given, one JSON line per sample, before decoding as
  usual. `bleu_matched.py` builds NeuSpeech's token lists from these ids, including the TF cut at the
  first `</s>` that Wang's saved strings lack, and scores them with NeuSpeech's `corpus_bleu` call
  (`bleu*_nltk_bpe`, E2.2 and E2.5). A known-answer self-test pins it to NeuSpeech's eval lines.
- **T5 gradient checkpointing** (`train --grad-ckpt t5`, runners `--grad-ckpt t5`).
  t5-large at batch 32 needs an estimated 26-30 GiB (E2.4's first run ran out of memory at its 24 GiB cap),
  and no shared card admits that with 10 GiB headroom (measured with the flag: a 1-epoch probe peaked at 15564 MiB
  reserved on an A100, which sets E2.4's and E2.5's `gpu_mem_mib`, 17408). With the flag, every `T5ForConditionalGeneration` built by
  `from_pretrained` gets `gradient_checkpointing_enable()`. transformers 4.34.1 then runs each T5 block through
  torch 1.9's reentrant `torch.utils.checkpoint`, with the RNG state kept. BART and Wang runs never get it. This
  is an implementation deviation, not a recipe change. `t5_ckpt_equivalence.py` (run by the tests)
  checks on a fixed batch, dropout on, that the loss, every parameter gradient and one SGD-momentum step equal
  upstream's. Records list each T5 training run's `grad_checkpointing`, CUDA peak and wall time
  (`t5_training`) and carry the note in `implementation_deviations`.
- **Model weights from `pytorch_model.bin`** (every shim run). The shim loads `pytorch_model.bin` explicitly
  (`use_safetensors=False`), whatever else the shared bench HF cache holds: transformers 4.34.1 prefers a cached
  `model.safetensors`, and torch < 1.10 cannot read safetensors (no `torch.frombuffer`). Any new torch < 1.10
  env on this cache needs the same guard.

Each evaluation runs in its own directory (`eval_<variant>/`), because the upstream output file names
depend only on the TF / noise flags. Checkpoints are deleted once a seed's evaluations are done. A run
continues with `--resume <run_id>`: finished steps are skipped. The resume rewrites the record, so its top-level `gpu`,
`wall_secs` and `written_utc` describe the latest invocation only; `invocations` lists every invocation
that wrote the record, oldest first (bench job, granted card, memory cap, device, wall time, time
written, commit). The commit of an entry with a bench job is the launch commit in that job's
`job.json`, not the tree's commit when the record was written. A resume that only re-aggregates may run on CPU outside `synaptext run`
(bench refuses a GPU experiment without `--gpu`); its entry has no bench job and no card. That is the runners'
only CPU stage (`--device cpu --resume <run_id>`, §5): a step that would still start upstream refuses.

**C4 split (`make_disjoint_split.py`).** Slots get the canonical sentence of their index. Slots with equal
loose keys (accents, case, punctuation and spacing ignored) or a difflib ratio ≥ 0.9 between loose keys form
one sentence group. A group spanning two tasks is dropped from every task. A group inside one task keeps
its first slot. File order is otherwise kept, so the upstream 80/10/10 cut gives a split in which no
canonical sentence occurs twice. The script checks that no loose key or fuzzy match of the canonical sentences is
shared between train, dev and test.

**Note (2026-12-28).** The grouping and this check use difflib's default autojunk in one order, so they can miss a
near copy of a sentence whose loose key has 200 or more characters. The rule is not changed: E2.5's record and the
`zuco1-srnrtsr-disjoint` protocols rest on the split it gives. The script now also prints a warning with the pairs
between two splits that match at 0.9 without autojunk, as hashes and ratios. It does not stop on them.

On the provisional single-subject (ZAB) pickles, it drops:
- 50 NR and 53 TSR cross-task slots. These are the sentences in `duplicate_sentences.csv` (48 rows) and
  their spelling variants. 5 of the NR slots match their TSR twin only through a variant, for example
  "Marić" / "Maria", "Württemberg" / "Wuerttemberg" and "1902—1989" / "1902 - 1989";
- 19 TSR repeats.

The slots kept are SR 400, NR 250 and TSR 335. The counts on the full pickles go in the E2.5 record.

**Note (2026-12-10).** The split is disjoint by canonical sentence, the text most participants have at a
slot. It is not disjoint by each participant's own label. On E2.5's view, `families/reading_eeg/dev/units.py`
found 32 texts in two roles, all from one participant: ZKB's task3-TSR labels at train slots 257–267 and val slots
268–271 and 274–290 are the canonical sentences of slots 293–334. The canonical sentences of train, dev and test
stay disjoint.
- Of the 11 train units, 3 carry the text of test slots, which 27 of the 1068 test units have; the other 8 carry the
  text of val slots.
- The 21 val units carry the text of test slots, which 197 test units have. E2.5 uses val only to select its
  checkpoint (the best dev loss), so these reach the test numbers only through that choice.
- Protocol `zuco1-srnrtsr-disjoint@1` leaves the 32 units out (`pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml`).

**Note (2026-12-11): the re-score.** E2.5's saved test outputs were scored again with no retraining, on four row
sets:
- the full test set;
- the set without the 27 test rows whose sentence key (sha256 of `split_audit.loose` of the label) is the label of
  one of the 11 train units (3 keys);
- the set without the 197 rows tied in the same way to the 21 val units (21 keys);
- the set without both (844 rows).

How it ran: `families/reading_eeg/audit_e25.py rescore`, Azure ML job `boring_yogurt_1ws2lnzxd7` at `cf1915a`. The
result, with every metric per seed, is `docs/audits/e25-rescore/e25-rescore.json`. On the full set every metric
matches E2.5's record per seed to within 3e-7.

BLEU-1 below is the mean over the 3 seeds ± seed SD. Each change is the mean ± SD over seeds of the per-seed
difference from the full set:

| Cell | Full set (1068 rows) | Without the 27 rows | Without the 197 rows | Without both (844 rows) |
|---|---|---|---|---|
| AR real | 0.0887 ± 0.0090 | +0.0006 ± 0.0005 | -0.0014 ± 0.0035 | -0.0008 ± 0.0042 |
| AR noise | 0.0948 ± 0.0117 | +0.0007 ± 0.0004 | -0.0014 ± 0.0036 | -0.0006 ± 0.0042 |
| AR zero | 0.0815 ± 0.0178 | +0.0004 ± 0.0006 | -0.0018 ± 0.0039 | -0.0014 ± 0.0047 |
| AR shuffled | 0.0874 ± 0.0104 | +0.0005 ± 0.0005 | -0.0023 ± 0.0043 | -0.0017 ± 0.0050 |
| TF real | 0.2424 ± 0.0036 | +0.0022 ± 0.0012 | +0.0030 ± 0.0094 | +0.0056 ± 0.0084 |
| TF noise | 0.2455 ± 0.0036 | +0.0021 ± 0.0011 | +0.0036 ± 0.0083 | +0.0063 ± 0.0075 |
| TF zero | 0.2400 ± 0.0060 | +0.0021 ± 0.0011 | +0.0037 ± 0.0087 | +0.0064 ± 0.0079 |
| TF shuffled | 0.2413 ± 0.0044 | +0.0021 ± 0.0011 | +0.0028 ± 0.0095 | +0.0053 ± 0.0085 |

- Within a mode and a row set, the changes of the four inputs differ by at most 0.0011.
- Real input stays below noise input in all four row sets: AR 0.0887 vs 0.0948 on the full set, 0.0879 vs 0.0942
  without both; TF 0.2424 vs 0.2455, 0.2480 vs 0.2519.
- This measures how much those rows move the score. It does not measure what the model learned from the 11 train
  units, which would need a retrain on `@1`.

## 5. Compute and disk (1x A100 80 GB)

All numbers are planning estimates, not measurements. [unverified]

- Disk: raw .mat 29.7 GB (ZuCo1 only) to 97.1 GB (all five folders). Pickles/dataframes: unknown;
  plan 20-50 GB. Checkpoints: BART-large about 1.6 GB each in fp32, flan-t5-large about 3 GB, GLIM
  figshare checkpoint 0.23 GB. Budget about 250 GB total including a pip/conda cache and a few
  seeds.
- Wang/NeuSpeech: 50 epochs, batch 32, on about 10^4 samples. Estimate 2-6 GPU-hours per
  training run. Eval with beams 5 and batch size 1 is slow; estimate 0.5-1 GPU-hour per condition.
  Multiply by 3 seeds x 5 controls for the full matrix.
- GLIM: 200 epochs; the repo comment gives about 3 min 15 s and 4.7 GB for a test pass with batch
  24 and beams 2 on one RTX 4090D [verified comment]. Training estimate 10-30 GPU-hours; needs a
  profile first.
- Preprocessing (.mat to pickle): CPU and RAM bound; the files are 0.4-2 GB each, loaded with
  h5py/scipy. Estimate 1-3 hours per corpus. Plan 64 GB RAM.

**No model training on CPU** (every phase). CPU is for light checks,
I/O, preprocessing, recomputes from saved outputs and unit tests. Both upstream trees choose their device
themselves (`train_decoding.py` / `eval_decoding.py`: `if torch.cuda.is_available(): ... else: dev = 'cpu'`,
NeuSpeech's included). So if CUDA failed inside a granted job, training and decoding would
go on silently on CPU. Two checks close this:
- `upstream_shim.py` runs every upstream step (train, eval). It exits non-zero without a usable CUDA device,
  and when upstream's `-cuda` argument asks for the CPU. It checks before torch, the weights or the script
  are loaded. Eval is a decode run, so it gets no CPU exception.
- The runners (`run_e22` / `run_e23`, `run_e24`, `run_e25`) accept `--device cpu` only for their one CPU
  stage, "aggregate" (`eeg2text.cpu_stage`): `--resume <run_id>` of a finished run, which re-scores the
  saved outputs (`bleu_matched.py`, `cross_task_overlap.py`) and rewrites the record.
  `eeg2text.shim()` refuses any train or eval step on CPU before a subprocess starts.
- Smoke tests train, so they run on a gated GPU (`synaptext run <id> --gpu <card> -- --device cuda --smoke ...`).
  `smoke_cpu.sh` ran the upstream scripts directly with the GPUs hidden and is removed.
- `t5_ckpt_equivalence.py` stays a CPU unit test: one tiny batch, an equivalence check for the
  `--grad-ckpt t5` path.

## 6. Run order and criteria

Order is smallest first. Each criterion is judged under the same split and decoding mode as its
target.

1. **GLIM test-only** (checkpoint 227 MB, no training). Run `test.py` on the shipped label table.
   Criterion (T9): BLEU-1 within 1.0 point of 7.84 under original references, 24-way accuracy
   within 2 points of 10.74. Needs ZuCo1+2 `.mat` only if the preprocess is re-run.
2. **Wang eval-mode ladder on ZuCo1 SR+NR+TSR** (no ZuCo2). Train once, evaluate `-tf True` and
   `-tf False`, with and without `-n True`. Criterion (T4/T6, Jo et al.'s BART EEG/EEG on the same
   tasks and split): non-TF BLEU-1 within 2 points of 13.69 and TF within 2 points of 39.31, and no
   noise gap above the seed spread. The targets changed on 2026-12-04, before any E2.2 number existed,
   from SemKey's 11.90 (T2, different data). The metric is matched: the criteria read `bleu1_nltk_bpe`,
   NeuSpeech's NLTK `corpus_bleu` on BART subword tokens applied to Wang's eval outputs
   (`bleu_matched.py`); Wang's torchmetrics word BLEU is reported beside it as `bleu1`. The recipe is
   not: Jo et al. used NeuSpeech's (lr 2e-5, sampled `generate`), E2.2 uses Wang's (lr 5e-7, beam
   search), so E2.4's BART cells are the matched run for these values.
3. **Wang training on SR+NR+NRv2** (the published recipe). Criterion (T1): teacher-forced BLEU-1
   within 2 points of 40.1 and BLEU-4 within 1 point of 6.8. A result outside these tolerances is
   reported as "outside tolerance", with the split hash and the metric implementation noted.
4. **NeuSpeech T5 runs** on both task sets, `EEG/EEG`, `EEG/noise`, `noise/EEG`, `noise/noise`.
   Criterion (T4-T6): each cell within 2 points BLEU-1 of the Jo et al. arXiv v4 value, and the
   EEG-vs-noise ordering the same.
5. **Add controls C2-C4** to steps 2-4 and to GLIM. Criterion (T7/T8 style): the leak-free
   split lowers BLEU-1 versus the within-task split by a gap of the same sign and at least half the
   size reported by Yin et al. (their drop: about 40 points for UniCoRN, about 34 for EEG2Text).
   This is a direction-and-size check, because the models differ. The half-size test uses our
   teacher-forced drop, since Yin's original-test values are the teacher-forced ones (mismatch 1). The
   autoregressive drop is reported next to it and has no published counterpart.
   Our setup differs (2026-12-10). E2.5 uses ZuCo 1.0 SR+NR+TSR; Yin et al. v4 Appendix B names NR and TSR. E2.5's
   value is E2.2's within-task split minus a model we retrained on a cross-task-disjoint split, with all 12
   participants in every split; Yin et al.'s split (a) value is one model scored on its original test set minus a
   held-out zero-leakage test set. So the comparison is this step's direction-and-size check. E2.5's split also has
   the 32 ZKB units of the C4 note (§4.1).
   Note (2026-12-28), which corrects two statements above and adds the scorer.
   - Model and recipe. The Wang & Ji BART arm is the model Yin et al. call EEG2Text (T8; their Section 4.1). The T5 arm
     (Jo et al.) is another model and has no published counterpart. What differs from Yin et al. for the BART arm is the
     design above and the recipe: their 51.22 was trained for 50 epochs at learning rate 1e-4 (Table 8, row
     50+1e-4+(a); 63.32 at 80 epochs), E2.2 and E2.5 train for 30 epochs at 5e-7.
   - Data. Appendix B describes normal and task-specific reading of movie-review and Wikipedia sentences and does not
     list the task files, so the task set is not a known difference.
   - Scorer. Yin et al. name none. 51.22 is already in their arXiv v1 (2023-12-18). Until commit 81470f7 (2024-03-25) the
     EEG-To-Text code scored BLEU only with NLTK `corpus_bleu` on BART subword tokens, so 51.22 is inferred to be that
     score. 17.41 first appears in v4 (2025-08-25), and its scorer is not known. From this date the comparison and the
     half-size test use `bleu1_nltk_bpe`. The drop of the BART arm is 0.36 points teacher-forced and -2.30
     autoregressive; on torchmetrics word BLEU, used before, it is 0.46 and -0.97. T5's `bleu1` is NLTK on subword tokens
     already (0.91 and 1.76).
6. **GLIM retrain** from `train.py`. Criterion (T9): BLEU-1 and 24-way accuracy within the
   tolerances of step 1, using the same seed and label table. Do this last because it is the
   most expensive.

## Open items

- Open Jo et al. in the journal version and confirm T4-T6. The arXiv v4 HTML tables were read on
  2026-12-04 (all cells are in `pipeline/published/targets.csv`); the journal PDF has not been read.
- Yin et al. Table 3 decoding mode: settled as far as the paper allows (mismatch 1). The original-test values
  are teacher-forced, inferred from Appendix E Table 6; the additional-test values have no stated mode.
- Confirm the number of unique sentences per task and per split by running the converters
  (no data was fetched here).
- Check ZuCo licence text on the OSF wiki.
- Verify torch 1.9/cu111 on an A100; otherwise port to a newer torch and re-check T1 against its
  criterion.
