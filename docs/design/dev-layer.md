# Development layer: building on the measured methods

<!-- description: Design of the development layer: change a measured method, retrain it under a locked protocol, and compare it with its baseline and controls. -->
<!-- nav: Development layer (design) -->

**Status.** This page is the design of the development layer, written and approved in December 2026 before most of
it was built, and kept as the record of why it works as it does. Built so far: `synaptext zoo`, `protocol`,
`dev new|check|setup|prereg|drift`, `train`, `test`, `tune` (experimental), `compare`, `submit` and `recompute`, with
the measured method cards `wang_bart` and `libribrain_speech` and the example card `linear_eeg_example` (section 6).
The command pages describe what exists: [compare.md](../compare.md), [submit.md](../submit.md), [views.md](../views.md), and
the [CLI guide](../../crates/bench-cli/README.md). Section 6 keeps the log of the runs that checked each slice; their job
names identify them in the maintainers' logs.

**Built and not built.** This page is the design as approved, and its command blocks are the design's sketches. Some of
what it sketches was not built, or was built differently. These commands do not exist: `synaptext dev fork`, `dev plan`,
`dev export`, `dev rebase`, `dev diff`, `dev anchor`, `dev gc`, `data import`, `protocol verify`, `protocol
materialize`, `protocol labels`, `protocol controls`, `zoo fetch`, `zoo search`, `score` and `ui`. `synaptext train` has no
`--smoke`, `--subjects` or `--stage`, and `synaptext dev setup` takes no `--yes`. The blocks that use them are marked
as sketches. For the commands as built, see `synaptext <command> --help`, [AGENTS.md](../../AGENTS.md) and README's
first run.

The pairing null of the ZuCo protocols is declared but not computed. `zuco1-srnrtsr-disjoint` and the template
`sentences-generation` declare `controls.null` (`pairing_derangement` within participant, 1,000 draws). `synaptext
protocol show` prints it as a control. The scorer of `wang_bart` computes no null, and its dev records hold none.
Sections 2.1, 3.4 and 3.9 describe the null as designed.

The design started from three candidate designs, each reviewed independently twice; the appendix maps every item those
reviews asked for to its section.

---

## 1. Goal and non-goals

**Goal.** Anyone with a GPU server, for research or for an application, should be able to take any measured method in the bench and do the next step on it:
- change a hyperparameter, a module (encoder, aligner, head), the loss, or the language model;
- add training data, or fine-tune on their own recordings;
- add a whole new method.

They then train and evaluate the result under the same sentence-disjoint split (`zuco1-srnrtsr-disjoint@1`), the same named metrics and the same leakage and shortcut controls as the measured run. They get a paired comparison against the measured baseline that takes the controls into account, with full provenance: code identity, environment, protocol hashes, scorer versions, attestation of the item ids used, and how often the test split was used.

The surface should feel like mmseg:
- configs in a naming convention;
- a model zoo that shows measured values with their controls, configs, logs and checkpoints;
- standard protocols (dataset, split, metrics, controls);
- `synaptext train` / `synaptext test`;
- pip-installable.

Everything that only reads should work on a laptop: browsing the zoo, `synaptext doctor`, re-scoring and auditing saved predictions, and comparing records.

**Non-goals.**
- The bench never reimplements a method or defines model classes. Research code lives in the researcher's fork or plugin files, and the authors' code still runs through the existing shims.
- No shared environment across methods.
- No change to the measurement path or its meaning: `synaptext run <id>`, `synaptext measure`, `results/`, `pipeline/published/targets.csv`, tolerances and `synaptext report` states stay as they are.
- Not a sandbox against adversarial code. The threat model is honest mistakes; a `verified` tier, which a maintainer re-runs, covers the rest.
- No hidden test set: ZuCo, LibriBrain and Tang test labels are public. Test use is counted, not prevented.
- No multi-node training, no hosted leaderboard service, no hosting of data or checkpoints before the maintainers decide on it.
- No web UI in the core (section 8).
- E3 (Brain-to-Text) waits until the hold on its data lifts.

---

## 2. How it looks to a researcher

### 2.0 Vocabulary

| Term | File | Meaning |
|---|---|---|
| Method card | `pipeline/zoo/<method>/method.toml` (in the bench repo) | One measured method. It holds:<br>- the upstream pin (read from `upstream.lock`) and the patch series;<br>- the git tree hash of the upstream tree;<br>- the env lock and CUDA archs;<br>- the driver;<br>- knobs with their measurement values;<br>- the replaceable symbols;<br>- protected keys and paths;<br>- controls, allowed protocols and resources. |
| Protocol | `pipeline/protocols/<id>.toml` plus `pipeline/protocols/splits/…json` | The locked evaluation unit:<br>- data view, split manifest (ids and text hashes only) and held-out unit;<br>- label source and decoding mode;<br>- metrics and required controls;<br>- the comparison rule and the drift reference. |
| Project | the researcher's own directory or repo | `bench-project.toml`, `configs/`, optional `src/` (plugin files), optional `fork/`, and `records/`. |
| Config | `configs/<base>_<change>_<gpus>xb<batch>-<sched>_<protocol>.toml` | Base method, protocol and the delta (knobs, replaced symbols, fork, data, checkpoint to start from, comparison choice). |
| Anchor | under `$SYNAPTEXT_RUNS/_dev/_anchors/…` | The base method's measurement recipe, run by the dev path on the same machine, GPU model, env lock, protocol and seeds. It is the default baseline. |
| Dev record | `<project>/records/<config>/<run_id>/record.json` | What a dev run writes. It never goes into `results/`. |

### 2.1 Story 1: swap the encoder and change the loss of Wang's BrainTranslator on the sentence-disjoint split (`zuco1-srnrtsr-disjoint@1`, milestone M1)

**The researcher's question:** does a conformer encoder with an auxiliary CTC loss beat the measured Wang model on the sentence-disjoint ZuCo split, beyond what it gains on noise and shuffled input?

**Files the researcher touches**

```
~/eeg2text-conformer/                         # own git repo, made by `synaptext dev new`
  bench-project.toml                          # name, bench release it targets, licence note
  configs/wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint.toml
  fork/                                       # separate git repo (gitignored here), made by `synaptext dev fork`
    model_decoding.py                         #   + class ConformerTranslator
    train_decoding.py                         #   + auxiliary CTC term in the loss
  records/                                    # written by bench; commit if you like
  .bench/                                     # resolved configs, ledger, preregistration (gitignored)
```

```toml
# configs/wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint.toml
base = "wang_bart"                           # pipeline/zoo/wang_bart/method.toml
protocol = "zuco1-srnrtsr-disjoint@1"        # E2.5's view less 32 ZKB units; test units = E2.5's 1068
                                             # locked: view, split, labels, metrics, controls, rule
description = "BrainTranslator encoder replaced by a 4-layer conformer; auxiliary CTC loss (weight 0.3)"

[code]
fork = "fork"                                # omit to run the upstream tree unchanged
replace = { "model_decoding.BrainTranslator" = "model_decoding:ConformerTranslator" }
# replace swaps the class in train and eval alike, so the protected eval_decoding.py needs no edit

[knobs]                                      # names from the card; anything unset keeps the measurement value
lr2 = 5e-7
epochs = 30
batch = 32

[run]
seeds = [312, 1312, 2312]                    # the measurement seeds, so anchor and variant pair by seed

[checkpoints]
keep = "best"                                # best | all | none (dev keeps; measurement still deletes by default)

[compare]                                    # frozen at the first test evaluation (section 3.8)
against = "anchor"                           # anchor | zoo:<method>@<protocol> (unpaired) | records/<…>
headline = "bleu1.torchmetrics_word@1"       # must be one of the protocol's primary metrics
```

**On the laptop.** Only git and the network are needed.

```bash
synaptext zoo show wang_bart                      # measured values (E2.2, E2.3, E2.5 Wang arm), protocols, knobs, env, licence
synaptext protocol show zuco1-srnrtsr-disjoint@1  # counts, held-out unit, metrics, controls, compare rule
synaptext dev new ~/eeg2text-conformer --from wang_bart --fork
cd ~/eeg2text-conformer
$EDITOR fork/model_decoding.py fork/train_decoding.py
git -C fork commit -am "ConformerTranslator; auxiliary CTC loss"
git -C fork remote add mine git@github.com:me/eeg2text-fork.git && git -C fork push mine dev
synaptext dev check configs/wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint.toml --static
git add -A && git commit -m "conformer+CTC variant" && git push
```

`--static` checks the following, without data or a GPU:
- the knob names exist on the card;
- no protected key is set;
- the replaced symbol is listed on the card;
- the fork's `synaptext/upstream` tree hash equals the card's `upstream_tree`;
- the diff against `synaptext/upstream` does not touch protected paths (`data.py`, `eval_decoding.py`), or the config declares the edit.

**On the GPU server**

```text
git clone git@github.com:me/eeg2text-conformer.git && cd eeg2text-conformer
synaptext dev fork wang_bart --dir fork --from-git git@github.com:me/eeg2text-fork.git#dev
C=configs/wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint.toml
synaptext dev setup $C --yes            # families/reading_eeg/setup.sh need|env|data|prepare for E2.5
                                    # (ZuCo1 ~30 GB .mat, pickles ~3 GiB); exits 4 without --yes if a download is needed
synaptext dev check $C                  # + contract test in reading_eeg_wang on CPU: the class constructs,
                                    #   2-batch forward/backward, the attestation dry run
synaptext train $C --anchor --gpu 0 --gpu 1 --gpu 2   # once per (method, protocol, env lock, GPU model, seeds)
synaptext train $C --gpu 0 --gpu 1 --gpu 2            # 3 seeds, one card each; evaluates on the val ("dev") split
synaptext compare records/wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint/<run_id>   # val; iterate freely
synaptext test $C --run <run_id> --split test         # final; first use freezes [compare]; counted in the ledger
synaptext compare records/…/<run_id> --split test --json
```

Cost: from E2.2's record, training takes 52–58 minutes per seed on an A100, and 4.4 hours for the whole 3-seed run with 24 eval cells on one card. Three cards in parallel should bring one variant run to about 2 hours (estimate).

**What `synaptext train` runs.** `synaptext dev plan $C --json` prints the plan. Every stage is one `synaptext run --spec` job behind the same six gates (section 3.4).

| Stage | Env | What |
|---|---|---|
| `train-s<seed>` (3 at once, one card each) | core → `reading_eeg_wang` | The driver `families/reading_eeg/dev/wang.py` builds argv with `eeg2text.train_args(..., src=fork)` and spawns `upstream_shim.py train --src fork --dev-spec stage.json`. The shim installs the runtime: the class replacement and its instantiation counter, the seed remap (as today), the CUDA cap, and attestation of the ids `data.ZuCo_dataset` built. Then `train_decoding.py` runs through runpy. |
| `predict-s<seed>` | `reading_eeg_wang` | AR and TF decoding on the val split for the inputs `eeg`, `noise`, `zero`, `shuffled` and `blind`. The SDK builds the controls at the dataset-item boundary, using the measured run's own definitions. The runtime checks that `generate()` received the protocol's kwargs. Writes `predictions.jsonl` and decode ids. |
| `score-s<seed>` | a separate process (Wang env in M1, `envs/score` from M2) | Joins labels from the label store by item id. Computes the named metrics, the pairing null and per-unit scores. Never imports fork code. |
| `record`, `compare` | core | Writes the dev record, then compares it with the anchor if one exists. |

**What the researcher gets.** Below is an example of the final test comparison. The anchor numbers are E2.5's Wang test cells (torchmetrics word BLEU-1 in points), used here for illustration. The variant numbers are invented.

```text
$ synaptext compare records/wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint/20261220T0812Z-r3 --split test
variant  wang-bart_conformer-ctc_…_zuco1-disjoint  run 20261220T0812Z-r3  split test (sentence across SR/NR/TSR)
against  anchor 20261219T2210Z-anchor  [paired: base tree, env lock, protocol, seeds 312/1312/2312, A100 80GB]
code     MikeWangWZHL/EEG-To-Text@a07cf91 + series ∅ + 2 commits (diff 51a0…, clean); protected paths untouched
anchor   vs E2.5 Wang cells (same metric key): within 2.0 points on 8 of 8 cells
split    attested ids = manifest (level ids); train/test text overlap 0
guards   ConformerTranslator instantiated (train 1, eval 5); key audit clean; blind pass 1.000 (anchor 1.000)
rule     bleu1.torchmetrics_word@1, AR, unit sample, swap test 10,000 draws, Holm over primary metrics, seeds_min 3
cell             anchor        variant        Δ      p
ar_eeg           8.9 ± 0.9     10.4 ± 0.8     +1.5   0.003
ar_noise         9.5 ± 1.2     10.9 ± 1.0     +1.4
ar_shuffled      8.7 ± 1.0     10.2 ± 0.9     +1.5
eeg−noise   DiD                               +0.1   0.58
eeg−zero    DiD                               +0.4   0.21
eeg−shuffled DiD                              +0.0   0.83
tf_eeg          24.2 ± 0.4     24.9 ± 0.5     (teacher forced: shown, never in a verdict)
per participant  2 of 12 significant (BH)     pairing null: anchor p 0.41, variant p 0.37
test use         this config 1; project 3 configs against this anchor → family-adjusted p 0.009
verdict          better_not_brain_specific: AR BLEU-1 rises by more than both seed SDs,
                 and by the same amount on noise and shuffled input
```

**Story 1b: the same on GLIM with a plugin (milestone M3).**

```toml
# configs/glim_conformer-enc_4xb72-200e_zuco-glim-textdisjoint.toml
base = "glim"
protocol = "zuco-glim-textdisjoint@1"          # baseline: E2.7 (GLIM recipe on this split, 3 seeds)
[code]
plugins = [{ file = "src/conformer_encoder.py", replace = { "model.glim.EEGEncoder" = "ConformerEncoder" } }]
[knobs]
"model.hidden_dim" = 256
[run]
seeds = [42, 43, 44]
devices = 4                                     # card invariant: devices × 72 × accumulate = 576 → accumulate 2, recorded
```

- **The replacement target.** The card names `model.glim.EEGEncoder`, because `glim.py` imports the class from `.modules` at import time. Replacing `model.modules.EEGEncoder` would do nothing, so the runtime asserts that the plugin class was instantiated.
- **Key audit.** `test.py` loads with `strict=False`, so the runtime audits the checkpoint keys. `text_model.*` is the only pattern allowed to be missing, because `on_save_checkpoint` drops it.
- **Blind pass.** It catches a replaced Aligner that routes the reference text into generation.
- **Cost.** Until E2.6 is within tolerance, every GLIM training comparison is labelled `recipe unverified`. E2.7 costs about 3 node-days on 8×A100.

### 2.2 Story 2: a lab fine-tunes MEG-XL on its own MEG (milestone M4)

**Files the lab touches**

```
lab-meg/
  bench-project.toml
  data/import.toml                     # what to convert
  protocols/labmeg-sessions@1.toml     # a local protocol: comparable inside the project, never in a submission
  configs/megxl_finetune_1xb-50e_labmeg-sessions.toml
  configs/megxl_scratch_1xb-50e_labmeg-sessions.toml
```

```toml
# data/import.toml
kind = "meg-words"                     # converter families/listening_meg/dev/import_meg_words.py (env listening_meg_xl)
dataset = "labmeg"                     # → $SYNAPTEXT_DATA/local/labmeg/, referenced as local:labmeg
layout = "libribrain"                  # MEGIN/Elekta after SSS
[[recording]]
subject = "sub-01"
session = "ses-1"
task = "story1"
run = "run-1"
raw = "/lab/meg/sub01_ses1_story1_tsss.fif"
words = "/lab/meg/sub01_ses1_story1_words.tsv"   # onset (s, MEG clock), word
```

The converter writes the files the upstream `LibriBrainWordAlignedDataset` globs for:
- serialised H5 files with `sample_frequency` and `channel_names`;
- events TSVs with `kind=word`;
- `meg_sensors_information.json`, as `make_sensor_info.py` does;
- a `manifest.json` with the sha256 of every file, so the data-manifest gate of `synaptext run` applies.

It refuses two kinds of input:
- magnetometers of coil type 3022 (raw data, not passed through SSS), which MEG-XL would silently drop;
- word onsets that fall outside the recording.

```toml
# protocols/labmeg-sessions@1.toml
id = "local:labmeg-sessions@1"
inherits = "libribrain-megxl-hashed@1"   # metric (balanced top-10 of 50), controls, compare rule: not overridable
dataset = "local:labmeg"
subjects = ["sub-01", "sub-02", "sub-03"]
split = { kind = "sessions", train = ["ses-1", "ses-2", "ses-3"], val = ["ses-4"], test = ["ses-5"] }
# → data.use_hashed_split=false and the session keys. With the session split the seed no longer salts the split,
#   so init seeds are free.
```

```toml
# configs/megxl_finetune_1xb-50e_labmeg-sessions.toml   (no code delta: this is the anchor on the lab's data)
base = "megxl"                          # recipe E4.3: fine-tune from pnpl/MEG-XL@7983898 meg-xl-med.ckpt
protocol = "local:labmeg-sessions@1"
[knobs]
"model.use_gradient_checkpointing" = true
"training.num_epochs" = 50
[run]
seeds = [42, 43, 44]
gpu_mem_mib = 79872                     # E4.3's whole 80 GB card; --smoke measures the real peak
[checkpoints]
init_from = "zoo:megxl/meg-xl-med"      # sha256-checked; recorded in the lineage chain
```

```toml
# configs/megxl_scratch_1xb-50e_labmeg-sessions.toml
extends = "megxl_finetune_1xb-50e_labmeg-sessions.toml"   # one level of extends, no deeper
[knobs]
"model.train_from_scratch" = true
[checkpoints]
init_from = ""
```

**Commands**

```text
synaptext dev setup configs/megxl_finetune_1xb-50e_labmeg-sessions.toml --yes   # listening_meg_xl env, MEG-XL weights, T5; no LibriBrain
synaptext data import data/import.toml --json
synaptext protocol verify protocols/labmeg-sessions@1.toml   # builds the segment index once (upstream, 0 epochs, CPU),
        # captures (subject, session, partition, sha256 of the words) per segment, runs synaptext audit's
        # split_leakage grouped by segment text; refuses the split if a story is read in two sessions;
        # prints the 50 retrieval words, their test counts and chance 10/50
synaptext dev check configs/megxl_finetune_1xb-50e_labmeg-sessions.toml
synaptext train configs/megxl_finetune_1xb-50e_labmeg-sessions.toml --smoke --gpu 3
synaptext train configs/megxl_finetune_1xb-50e_labmeg-sessions.toml --gpu 3 --gpu 4 --gpu 5   # one seed per card, 12–24 h each
synaptext train configs/megxl_scratch_1xb-50e_labmeg-sessions.toml  --gpu 6 --gpu 7 --gpu 0
synaptext compare records/megxl_scratch_…/<run> --against records/megxl_finetune_…/<run>   # does MEG-XL pretraining help here?
synaptext zoo show megxl          # the E4.3 LibriBrain record with its controls: shows that the recipe runs,
                              # so a weak number on lab data is not a broken install
```

**What the driver and the guards do**
- The driver reuses `run_megxl.overrides()`, the seed directories, the resume plan, the recompute against upstream (tied to upstream's printed value by epoch and test samples, `check_provenance()`), the 1000-shuffle label permutation and upstream's random-noise test.
- Bench-owned Hydra keys come first: `data.root`, the split keys, `seed`, the cache and output paths. The config's allowed keys are appended after them. A config that sets a locked key is refused before anything runs (exit 2).
- **The split seed under the public hashed protocol.** There, `seed` salts the 80/10/10 split. It is protected, split manifests exist per seed (`s42`, `s43`, `s44`), and `[run] init_seeds` reaches the model through the runtime's seeding remap (as `upstream_shim` already remaps Wang's seed 312). Arms are paired only on the same split seed.

**Status.** E4.3 (MEG-XL word retrieval) has run records; the `megxl` card is planned (section 6).

### 2.3 Story 3: a group adds a new fMRI decoder next to Tang 2023 (milestone M5)

**Files the group touches.** These live in the group's own repo and environment, with any Python or torch version.

```
fmri-lmdec/
  bench-project.toml
  configs/fmri-lmdec_1xgpu_tang2023-perceived.toml
  mydec/train.py  mydec/predict.py  requirements.lock
```

```toml
# configs/fmri-lmdec_1xgpu_tang2023-perceived.toml
kind = "external"
name = "fmri-lmdec"
protocol = "tang2023-perceived@1"
subjects = ["S1", "S2", "S3"]
code = { repo = "https://github.com/<group>/fmri-lmdec", commit = "<sha>" }   # a dirty tree is refused except with --smoke
env = { python = "/opt/envs/lmdec/bin/python", lock = "requirements.lock" }    # lock hashed, pip freeze captured
[stages.train]
argv = ["{python}", "-m", "mydec.train", "--train-dir", "{split.train}", "--subject", "{subject}", "--out", "{work}/model"]
gpus = 1
gpu_mem_mib = 30000
[stages.predict]                       # run once on the real test input and once per bench-built control input
argv = ["{python}", "-m", "mydec.predict", "--model", "{work}/model", "--responses", "{inputs}", "--out", "{predictions}"]
gpus = 1
gpu_mem_mib = 16000
```

**The prediction contract.** The protocol fixes it as `{predictions}/<S>/perceived_speech/wheretheressmoke.npz`, containing `words` (strings) and `times` (seconds on the stimulus clock). This is exactly the file the upstream `evaluate_predictions.py` reads; patch 0001 makes its directory redirectable with `SEMDEC_RESULT_DIR`.

**Commands**

```text
synaptext zoo show tang2023                          # measured E5.2/E5.3 (S1–S3); protocol; contract
synaptext dev setup configs/fmri-lmdec_1xgpu_tang2023-perceived.toml --yes   # families/semantic_fmri/setup.sh (env, data, work copy)
synaptext protocol materialize tang2023-perceived@1  # split views and control inputs, once per machine
synaptext dev check configs/fmri-lmdec_1xgpu_tang2023-perceived.toml          # placeholders resolve, interpreter exists, commit clean
synaptext train configs/fmri-lmdec_1xgpu_tang2023-perceived.toml --smoke --subjects S1 --gpu 2   # 10 null sequences instead of 200
synaptext train configs/fmri-lmdec_1xgpu_tang2023-perceived.toml --gpu 2 --gpu 3 --gpu 4
synaptext compare records/fmri-lmdec/<run> --against zoo:tang2023@tang2023-perceived@1
synaptext submit records/fmri-lmdec/<run> --licence CC-BY-4.0   # builds a submission for a PR; uploads nothing
```

**Route A, for groups that train on their own cluster:**
1. `synaptext protocol export tang2023-perceived@1 --out split/` gives the 82 training stories, the test story, and per-subject file lists with sha256.
2. `synaptext protocol controls tang2023-perceived@1 --out controls/` gives the control inputs.
3. The group trains and predicts on their own cluster.
4. `synaptext score tang2023-perceived@1 --predictions preds/ --gpu 2` scores the predictions. The tier is `scored (self-run)`.

**What runs**
- **Launch.** The launched module is the in-checkout driver `families/external/run.py`. The group's argv is data to it, so the `synaptext run` module gate keeps its meaning.
- **Split views.**
  - `{split.train}` is a farm of links to the training stories' responses and stimuli.
  - `{inputs}` holds the test responses only, without the transcript.
  - This is a guard, not a sandbox.
- **Controls** follow E5.5's definition: the test responses with their TR order shuffled, and responses to another story. Both should fall to the null.
- **Scoring.**
  - The patched upstream evaluator runs in the `tang2023` env with `--null 200`.
  - The null sequences come from `generate_null` applied to the group's own predicted times, which gives a language-model-only baseline matched to their timing (evaluation rule 7, [protocol](../protocol.md) §3).
  - Then `record_tang2023.py`'s statistics: story-level p, BH q across metrics, window-level q.
- **Compare.**
  - The unit is the 20 s window per subject, and the test is a circular block sign-flip (blocks of 5 windows), with BH across the 4 metrics.
  - With 3 subjects, `better` requires all three to move in the same direction, and the verdict states n = 3.
- **No validation story.** Tang's paper defines none, so the protocol has `val = "none"` and every evaluation counts as a test use. Groups may hold out stories from the 82 training stories themselves.

**Cost.** About 2 hours of evaluation per subject per input (S3's evaluation took 2 h on an A100), × 3 inputs × 3 subjects, plus their own prediction time.

### 2.4 Which mechanism serves which change

| Change | Mechanism | First available |
|---|---|---|
| Hyperparameters | `[knobs]` or `--set k=v`; names and measurement defaults from the card | M1 Wang/NeuSpeech; M3 GLIM; M4 LibriBrain, MEG-XL; M5 Tang; M6 brainmagick |
| Swap a module (encoder, aligner, head) | `replace` with a class from the fork or from a plugin file; instantiation asserted | M1 (Wang/NeuSpeech, fork class); M3 (plugins, GLIM) |
| Change the loss or the training loop | edit the fork (any file except protected paths, or declare the edit) | M1 for reading EEG, then per method |
| Change the language model | knob such as `text_model` plus `[assets]` with repo, 40-hex revision and sha256, fetched once online by `synaptext dev setup`; runs stay offline | M3 GLIM. Wang/NeuSpeech are limited by torch 1.9 / transformers 4.34.1, so newer LMs need a port env (section 3.5) |
| Add training data | `[data] extra_train`; items whose text sha256 is in the protocol's val or test set are refused and counted | M1 (e.g. ZuCo2 NR into Wang training); M4 LibriBrain |
| Fine-tune on your own data | `synaptext data import`, a local protocol, `synaptext protocol verify`, `init_from` | M4 (MEG) |
| Add a new method | `kind = "external"` (any env), or `synaptext dev new --template method` for a published method entering the zoo | M5 (external), M6 (zoo method) |
| Different Python or torch | overlay (extras on top of the method lock) or port (own lock plus a port anchor) | M2 overlay, M4 port |

### 2.5 Laptop vs GPU server

| Laptop (the binary; `envs/score` for text metrics) | GPU server |
|---|---|
| `synaptext zoo list/show`, `synaptext protocol show/verify --static`, `synaptext report`, `synaptext dashboard --check`, `synaptext doctor` | `synaptext dev setup` (CUDA envs, data, prepare), `synaptext protocol verify --against-view`, `synaptext protocol materialize` |
| `synaptext dev new/fork/check --static/status/export`, editing, pushing | `synaptext dev check` (contract test), `synaptext train`, `synaptext test`, anchors |
| `synaptext compare` on pulled records | Scorers that need a method env (Tang's BERTScore in `tang2023`) |
| `synaptext score` on saved predictions, with a label store copied from the server (`synaptext protocol labels <id> --out FILE`) and `envs/score` | Building the label store from the prepared view |
| `synaptext audit` file mode on any run's `audit/` folder | `synaptext data import` (needs the raw data) |

---

## 3. Architecture

### 3.1 Picture

```
 researcher project (own repo)        configs/*.toml   src/*.py (plugins)   fork/ (git: synaptext/pristine, synaptext/upstream)    records/
        │
        ▼
 bench (Rust, crates/bench-cli)      zoo · protocol · dev · train · test · score · compare · submit · data import
   resolve  card knobs (= measurement values) → protocol (locked) → config (+1 extends) → --set  ⇒ resolved.json + sha256
   plan     train-s<k> → predict-s<k> (eeg|noise|zero|shuffled|blind) → score-s<k> → record → compare
   launch   each stage = `synaptext run --spec stage.json` → the six gates → supervisor → job.json   (markers per run)
        │
        ▼   python -m families.<family>.dev.<method> <stage> --spec stage.json   (core env; pnpl env for LibriBrain)
 DRIVER (in checkout; reuses runner functions: eeg2text.train_args, run_e21.run_test, write_config, overrides, run_tang2023 stages)
        │   subprocess in the METHOD env
        ▼
 SHIM (existing: upstream_shim · glim_shim · hpo_launch · bm_launch · gpu_launch) with the new opt-in --dev-spec
   synaptext_sdk (stdlib only, Python ≥ 3.8, never imports bench): replace/wrap/kwargs · instantiation · key audit ·
   generate-kwargs check · attestation · control inputs · predictions writer · method-env probe
        │   runpy, unmodified
        ▼
 AUTHORS' CODE   --src = pristine clone / _patched worktree / Tang work copy  (measurement and anchor)
                       = the researcher's fork at a recorded HEAD              (variant)
        │   predictions.jsonl · attest.json · checkpoints · native outputs
        ▼
 SCORER (separate process; never imports variant code; core env, envs/score, or the protocol's env)
   labels from the local label store · named, versioned metrics · nulls · per-unit scores
        ▼
 synaptext/compare.py (core): swap / sign-flip / block tests · brain-specific DiD · per participant · verdict
        ▼
 dev record → <project>/records/… and $SYNAPTEXT_RUNS/_dev/index.jsonl        (never results/; report never reads it)
```

### 3.2 Components

| Component | Where | Language | Notes |
|---|---|---|---|
| Commands: `synaptext zoo`, `protocol`, `dev`, `train`, `test`, `score`, `compare`, `submit`, `data import` | `crates/bench-cli/src/{zoo,protocol,dev,train,score,compare,submit,data_import}/` | Rust | All follow §5: `--json`, no prompts without a TTY, non-zero exit on failure, no site paths. Exit codes as `families/SETUP.md` and `synaptext audit`: 0 ok, 1 failed or not comparable, 2 usage or refused config, 3 this machine cannot, 4 a download needs `--yes`, 5 flagged (a guard failed), 6 incomplete or inconclusive. |
| Config resolver, protected keys, `resolved.json` | `src/dev/resolve.rs` | Rust | 4 layers, one `extends` level (avoids mmseg's documented inheritance pitfalls). |
| Fork builder, `rebase`, `export` | `src/dev/fork.rs` | Rust, calls git | Section 3.6. |
| Stage launch `synaptext run --spec`, generated plans, multi-card stages, per-run markers | `src/jobs/`, `src/pipeline/` | Rust | Section 3.4. |
| Method cards and recipe configs | `pipeline/zoo/<method>/method.toml`, `pipeline/zoo/<method>/configs/*.toml` | TOML | About 11 cards: `wang_bart`, `neuspeech_bart`, `neuspeech_t5`, `glim`, `libribrain_speech`, `libribrain_phoneme`, `megxl`, `brainmagick`, `tang2023`, `riemann_lr`, `eegnet`. |
| Protocols and split manifests | `pipeline/protocols/<id>.toml`, `pipeline/protocols/splits/<id>[/seed<k>].json` | TOML, JSON | Ids, roles, text sha256 and counts; never text. The Python reader is `synaptext/protocol_spec.py`, to avoid confusion with `synaptext/protocols.py` (E1 fold generators). |
| Drivers | `families/<family>/dev/<method>.py`, `families/external/run.py` | Python | Thin. They call existing runner functions, whose source path becomes an explicit parameter with an unchanged default. |
| Shims | existing files, plus `--dev-spec` | Python, method env | Without the flag the shim does not import `synaptext_sdk` (tested). |
| Method-env SDK and runtime | `packaging/sdk/python/synaptext_sdk/` (pip `synaptext-sdk`) | Python, stdlib only, ≥ 3.8 | Never imports `synaptext` (`synaptext/paths.py` and `synaptext/records.py` fail on 3.8/3.9). Takes over `derange`, `cuda_available` and `cap_cuda_memory` from `upstream_shim.py`, which re-exports them so nothing breaks. |
| Scorer registry | `synaptext/eval/scorers.py` | Python | Wraps `glim_scores.py`, `bleu_matched.py`, the `run_libribrain` metric functions, the `run_megxl` recompute, and the patched Tang evaluator. Also registered as `synaptext audit` metrics. |
| Comparator | `synaptext/compare.py` | Python, core | Uses `synaptext/audit.py` `swap_test` and `pairing_null`. Rust renders; Python computes (the `synaptext audit` split). |
| Label store builder | `synaptext/labels.py` | Python, core | `$SYNAPTEXT_ROOT/labels/<protocol>/labels.jsonl.gz` plus `labels.json` (sha256, n). Never committed. |
| Lineage and dev records | `synaptext/lineage.py`; `synaptext/records.py: write_dev_record` | Python, core | `write_dev_record` refuses any path inside `<repo>/results/`. |
| Scoring env | `envs/score`, lock `families/score/lock/score.txt` | CPU | nltk, torchmetrics, the BART and T5 tokenizers, jiwer, rouge, with versions pinned to the method envs; parity-tested. |
| Community submissions | `results/submissions/<family>/<slug>/` | TOML, JSON | PR-reviewed; `synaptext check` validates them ([submit.md](../submit.md)). `synaptext dashboard` and `synaptext site` show them in a Community results section, apart from the measured values. |
| Templates | `templates/project/`, `templates/method/`, `templates/external/`, `templates/tutorial/` | files | Tutorials double as milestone acceptance tests. |

### 3.3 Method card (abridged)

```toml
# pipeline/zoo/wang_bart/method.toml
id = "wang_bart"
family = "reading_eeg"
title = "EEG-To-Text (Wang & Ji 2022): BrainTranslator on BART-large"
paper = "arXiv:2112.02690"
adapter_api = 1
version = 1                                    # upstream, knobs, controls, seeds and env lock are frozen per version (stability.md)
measured_in = ["E2.2", "E2.3"]                 # their results/ records are this method's measured runs
control_runs = ["E2.5"]                        # bench runs of this method on other protocols (Wang arm)

[upstream.wang]
lock_key = "MikeWangWZHL/EEG-To-Text"          # pin read from families/reading_eeg/upstream.lock, not retyped
series = []                                    # NeuSpeech has none either: the shim maps its pickle paths
upstream_tree = "<git tree sha>"               # checked by synaptext check, fork, and verify_upstream in the runners
licence = "none"                               # export ships diffs only, with a notice

[env]
name = "reading_eeg_wang"
lock = "families/reading_eeg/lock/reading_eeg_wang.txt"
setup = ["families/reading_eeg/setup.sh", "E2.2"]
python = "3.8.20"
torch = "1.9.0+cu111"
cuda_archs = ["sm_37", "sm_50", "sm_60", "sm_70", "sm_75", "sm_80", "sm_86"]   # no Hopper: doctor and dev check warn

[driver]
module = "families.reading_eeg.dev.wang"
shim = "families/reading_eeg/upstream_shim.py"

[knobs]                                        # bench name = [native flag, measurement value]
model_name = ["--model_name", "BrainTranslator"]
lr1 = ["-lr1", 5e-5]
lr2 = ["-lr2", 5e-7]
epochs_step1 = ["--num_epoch_step1", 20]
epochs = ["--num_epoch_step2", 30]
batch = ["-b", 32]

[hooks]
replace = ["model_decoding.BrainTranslator"]   # contract: same constructor and forward; checked by dev check
deny = []                                      # GLIM: GLIM.test_step, cal_and_log, ZuCoDataset, test_dataloader
key_audit_allow_missing = []                   # GLIM: ["text_model.*"]
reference_at_test = true                       # test batches carry the reference text → blind pass required

[protected]
keys = ["--task_name", "-s", "-cuda"]          # set by the protocol or the harness
paths = ["data.py", "eval_decoding.py"]        # split, targets, decoding, the noise flag: a diff must be declared
generate = { num_beams = 5, repetition_penalty = 5.0, max_length = 100 }   # E2.3's AR settings; checked at run time

[controls]                                     # the measured run's own definitions, versioned
noise = "wang_rand_like@1"                     # uniform rand_like over the whole input, as upstream's -n
zero = "zero@1"
shuffled = "derange_within_participant@1"      # fixed derangement seed
blind = "blank_reference@1"

[protocols]
allowed = ["zuco1-srnrtsr-paper@1", "zuco1-srnrtsr-disjoint@1"]
default = "zuco1-srnrtsr-disjoint@1"

[resources]
gpus_per_seed = 1
gpu_mem_mib = 15360                            # E2.2's measured peak plus margin
```

`synaptext check` validates every card in the same pass as `experiments.toml`:
- the `measured_in` ids exist;
- the protocols exist and their manifest hashes match;
- knobs and protected keys do not overlap, under any spelling that `[protected] aliases` lists;
- `upstream_tree` equals the tree that `setup.sh` builds from the lock and the series.

A card with `status = "planned"` (the default is `"measured"`) describes a method not measured yet: `synaptext method new`
writes one ([extending.md](../extending.md), section 2). `synaptext check` reports its problems as warnings, `synaptext method check`
lists them with what `synaptext measure` still needs, and `synaptext dev new` refuses to build on it.

A card with `status = "example"` is one of the bench's own example baselines, not a published method (section 3.14).

### 3.4 Protocol (abridged) and the comparison rule

```toml
# pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml
id = "zuco1-srnrtsr-disjoint@1"
datasets = ["zuco1"]
view = "zuco/derived/wang_disjoint"            # built by make_disjoint_split.py in setup.sh prepare
split = { manifest = "protocols/splits/zuco1-srnrtsr-disjoint@1.json", sha256 = "…" }   # relative to pipeline/; built by dev/units.py from E2.5's view less [exclude]
held_out_unit = "sentence, across SR/NR/TSR"   # 103 cross-task duplicates and 19 within-task repeats dropped
exclude = { reason = "…", units = ["zuco1/task3-TSR/0257/ZKB", …] }   # units left out by id, None in place
roles = { train = "train", val = "dev", test = "test" }
labels = { source = "view", key = "id", text = "content" }  # synaptext protocol labels builds the store; targets never come from the variant
decoding = "autoregressive"                    # teacher-forced cells are reported, never in a verdict
attestation = "ids"                            # the lowest attestation level a run may have
[metrics]
headline = "bleu1.torchmetrics_word@1"         # the verdict's metric, one of primary
primary = ["bleu1.torchmetrics_word@1"]        # word-level: tokenizer-independent, comparable across methods
report = ["bleu1.nltk_corpus_subword@1", "bleu4.torchmetrics_word@1", "rouge1_f.rouge@1", "wer.jiwer@1"]
[controls]
required = ["noise", "zero", "shuffled", "blind"]
null = { kind = "pairing_derangement", within = "participant", n = 1000 }
[compare]
unit = "sample"
test = "swap"                                  # corpus metrics: swap arms per item, recompute the corpus metric
n = 10000
alpha = 0.05
correction = "holm"
seeds_min = 3
brain_specific = ["noise", "zero", "shuffled"]
per_participant = "bh"
[drift]
experiment = "E2.5"
tolerance_points = 2.0                         # E2.2's experiment tolerance; changed only by PR before results
metric = { "bleu1.torchmetrics_word@1" = "bleu1" }   # protocol key -> the field the record's cells hold
cells = { wang_bart = "wang_{input}_{decoding}", neuspeech_t5 = "t5_{input}_{decoding}" }
```

The first M1 slice's file is [`pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml`](../../pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml): its controls are E2.5's (`zero`, `shuffled` required and brain-specific; `noise` shown), and its manifest is built from E2.5's view by `families/reading_eeg/dev/units.py`. `synaptext check` validates protocols, manifests and cards (crates/bench-cli/README.md, `synaptext check`).

Its second version, [`zuco1-srnrtsr-disjoint@2`](../../pipeline/protocols/zuco1-srnrtsr-disjoint@2.toml), changes one key, `compare.unit = "text"`, and names the first version's manifest. The 1068 test units are 99 sentences read by up to 12 people, so one coin per unit (`"sample"`) gives p values that are too small; `"text"` swaps a sentence for everyone who read it ([compare.md](../compare.md), "What is computed"). It is the card's default from here on. The runs in this document were made under the first version.

`exclude` leaves units of the view out by id. Each is set to None in the loaded view, so the native loader skips it as it skips a missing sample, and every slot keeps its position: a file-order cut does not move. The manifest lists them under `excluded`, with the role their slot would have had, and `synaptext check` requires that list to equal the protocol's. The first M1 slice's protocol excludes 32 units. E2.5's view is disjoint by canonical sentence (the text most participants have at a slot), but one participant's TSR labels at 32 train and val slots are the sentences of later val and test slots. The units are left out, so the test units stay E2.5's and only train and val differ. `units.py` refuses a manifest in which a unit's own label, or a difflib >= 0.9 match of it, is in two roles.

Everything in a protocol is locked. A config that sets a protocol key is refused with exit 2, naming the key and the protocol. A local protocol may only replace the dataset, view, split and labels; it inherits the metrics, controls and comparison rule.

### 3.5 Launch path: closing the pipeline-engine gaps

Today three things block dev runs:
- an experiment stage takes one card (`pipeline/mod.rs` rejects `gpus > 1`);
- it starts a child `synaptext run <id>`, which must exist in `experiments.toml`;
- markers are global names in `$SYNAPTEXT_RUNS/_azure/`.

Changes:
1. **`synaptext run --spec stage.json`** (new). It builds an in-memory `Experiment` with `id = "dev:<project>/<config>/<stage>"`, the env, the in-checkout driver module, args, procs, gpus, `gpu_mem_mib` and datasets. It runs the same six gates (module, python, CPU, disk, data manifest, GPU) and the same supervisor and job registry. `job.json` gains the spec sha256 and the code identity: the fork HEAD and tree, and plugin sha256s. `synaptext run <id>` is unchanged. The module gate is unchanged: what launches is always a driver in this checkout; forks, plugins and external argv are data.
2. **Generated plans.** `synaptext train` builds the same `Plan` structure the TOML pipelines use, with spec stages. TOML pipelines keep the one-card rule, child `synaptext run <id>` and `_azure` markers, byte for byte.
3. **Multi-card spec stages.** A spec stage may ask for k cards on one host, granted all or nothing by the GPU gate. GLIM training uses 8, or 4 with gradient accumulation, which the card's invariant records.
4. **Markers per run.** They go in `$SYNAPTEXT_RUNS/_dev/<project>/<config>/<run_id>/_stages/<stage>.done`, so two dev runs never share a marker name.
5. **One stage at a time.** `synaptext train CONFIG --stage train-s312 --resume <run_id>` runs one stage alone. Slurm users wrap it in `sbatch`, while orchestration stays in Rust. `synaptext dev plan CONFIG --json` lists stages and their dependencies. Azure step scripts may end in `synaptext train …` the way they end in `synaptext pipeline run` today.

### 3.6 Code identity and forks

- **How `synaptext dev fork <method>` builds the fork.** It never touches the pristine clones or Tang's work copy: `setup.sh` stops on local edits, and semantic fMRI's `setup.sh prepare` runs `reset --hard` on Tang's work copy (it took this over from the reference server's setup script, since retired). The steps:
  1. `git archive <pinned sha>` from `$SYNAPTEXT_ROOT/upstream/<dir>` (read-only), or a fresh download at the pinned sha, unpacked into a new repo.
  2. Commit it as an **orphan root commit** whose message records `owner/repo@sha`, and tag it `synaptext/pristine`. Its tree hash equals the upstream commit's tree hash. Because the history is not shallow, pushing the fork to a new remote works.
  3. Apply the card's patch series as commits: `git am` for Tang's numbered patches; `git apply` plus a commit for each `.diff`. Tag the result `synaptext/upstream` and assert its tree equals the card's `upstream_tree`. Then create branch `dev`.
  4. A card names one forkable source tree. LibriBrain has two (libribrain-experiments and frozen-pnpl): its card forks libribrain-experiments, and frozen-pnpl, whose dataset classes hold the split and the window labels, stays a fixed dependency at its pin and patch (the first M4 slice, section 3.13).
- **The anchor's tree.** An anchor runs the code our measurement ran: the pinned clone `$SYNAPTEXT_ROOT/upstream/<dir>` for a card with no series, and the patched worktree `$SYNAPTEXT_ROOT/upstream/_patched/<dir>` (the series staged by `setup.sh`, not committed) for a card with one. `synaptext train` checks that worktree's staged tree, computed on a copy of its index, against `upstream_tree`, and refuses a tracked file that differs from the staged series; a fork made with `synaptext dev fork` has the same tree.
- **`synaptext dev rebase <fork>`.** When a card's series changes, it runs `git rebase --onto <new synaptext/upstream> <old synaptext/upstream> dev` and marks old anchors stale.
- **`synaptext dev export CONFIG --out DIR`.** It writes the config, `git format-patch synaptext/upstream..dev`, `resolved.json`, the records and `UPSTREAM.txt`. For `licence = "none"` (Wang, NeuSpeech, Tang) it ships diffs only and prints that the authors' code cannot be redistributed. For GLIM (CC BY-NC-SA) and brainmagick (CC BY-NC) it states the terms that derived code inherits. `synaptext dev fork --from-export DIR` re-creates the fork elsewhere.
- **Measurement runners.** They call `synaptext.lineage.verify_upstream(src, card)`, which checks the tree hash before training, so measurement records state verified code identity too.

### 3.7 Environments

| Case | Interpreter | Rule |
|---|---|---|
| Variant of a measured method (default) | the method env, used read-only (`reading_eeg_wang` py3.8.20/torch 1.9.0; `reading_eeg_glim` py3.9.25/torch 2.3.1; `listening_meg_xl` py3.12.12/torch 2.7.1; `tang2023` py3.10/torch 2.0.0; …) | `synaptext zoo show <m> --env` prints what plugin code must target |
| Overlay | method env plus extras | `requirements.dev.txt` is compiled with the method lock as constraints. If any locked pin would change, exit 1 naming the conflict. Extras go to `uv pip install --target $SYNAPTEXT_ROOT/envs/_dev/<env>+<sha8>`, prepended to `PYTHONPATH`; the overlay hash is recorded. Setup markers (sha256 of the locks) are unaffected. |
| Port | own lock, e.g. Wang on torch 2.x for Hopper or modern LMs | Needs a **port anchor**: the upstream tree in the port env, within the drift tolerance of the measurement record. A variant in a port env is compared only with its port anchor. |
| External method | the group's interpreter | Lock hashed, `pip freeze` captured, clean commit required; scoring runs in the protocol's env |
| Scorers | core, `envs/score`, or the protocol's env (`tang2023` for Tang) | The same scorer and version for both arms |
| Core | `$SYNAPTEXT_ROOT/envs/core` | Pinned by a lock in M2 (it is unpinned today) |

- **Method-env provenance.** `synaptext_sdk.probe` runs inside the interpreter that ran the stage and records python, torch, CUDA, GPU name, the freeze sha256, the lock sha256 and the overlay sha256 as `method_env`. This fixes the gap where `environment` describes only the core interpreter.
- **Card-level checks.** `cuda_archs` on the card lets `synaptext doctor` say before a run that the torch 1.9/1.12 envs have no Hopper kernels.

### 3.8 How the pieces flow

- **Configs.**
  - Layers, in order: card knobs (= measurement values) → protocol (locked) → config (one optional `extends`) → command line (`--set`, `--seeds`, `--gpu`, `--smoke`).
  - Rust writes canonical `resolved.json`; its sha256 is the spec hash. The driver turns it into the native form and saves that under `native/`:
    - argv for Wang/NeuSpeech (`train_args(..., extra=)`);
    - YAML for LibriBrain (`write_config(..., overrides)`, applied after path substitution);
    - a Hydra list for MEG-XL and brainmagick (`overrides(..., extra)`);
    - runtime keyword wrapping of `GLIM.__init__` and runtime constants for Tang's `decoding/config.py`.
  - No `dev_series` patches are needed, so `synaptext/upstream` is the base tree for every method.
  - Recipe configs in `pipeline/zoo/<method>/configs/` restate the measurement values per protocol and serve as `extends` targets. Their names follow `{method}_{change}_{gpus}xb{batch}-{schedule}_{protocol}`.
- **Data.**
  - A protocol names a view that the existing `setup.sh prepare` steps build: Wang pickles, `wang_disjoint`, the GLIM DataFrame, LibriBrain H5, the MEG-XL cache, Tang's links.
  - Views stay in upstream format. There are no neutral copies, because a GLIM memmap would duplicate 14.6 GB on disks with floors.
  - Dev never writes into `$SYNAPTEXT_DATA`, except `synaptext data import` into `$SYNAPTEXT_DATA/local/<name>/`.
  - `[data] extra_train` refuses any item whose normalized-text sha256 is in the protocol's val or test set and reports the count. The NR/TSR shared ZuCo sentences are the known case.
- **Splits.**
  - Manifests are committed by PR. `synaptext protocol export-split --from-run <run>` builds a manifest from a run's attestation, or from E2.5's `split_manifest.json`. This closes the gap that splits are not files.
  - Where the seed salts the split (MEG-XL), there is one manifest per seed.
  - `synaptext protocol verify` checks hashes and the leak profile on a laptop, and checks against the view (`--against-view`) on a server.
- **Attestation.** The shim reports the ids the authors' loader actually built, at level `ids`, `counts` or `none`. The harness checks:
  - the test and val ids equal the manifest's;
  - the train ids are a subset of the manifest's train set;
  - no text sha256 appears in both training and evaluation (`synaptext/audit.py` `split_leakage`).
  - The level is printed next to every number.
- **Labels.** The label store is built on the server from the prepared view, or from small metadata files where they exist (ZuCo `task_materials`, LibriBrain events TSV, the Tang test transcript), keyed by item id and hashed.
  - Scorers take targets only from it.
  - For BPE BLEU, a one-time parity test per protocol checks that re-tokenizing the label text with the method's tokenizer gives back the target ids the anchor's loader captured.
  - The store is copied to a laptop only by the user, and never committed.
- **Metrics.** Scorers are named and versioned (`bleu1.torchmetrics_word@1`, `bleu1.nltk_corpus_subword@1` with its tokenizer, `glim_table1@1`, `nway24.minilm_l6_1110a24@1`, `speech_f1@1`, `balanced_top10_of_50@1`, `topk_of_1363@1`, `tang_window@1`).
  - Each runs in a separate process that never imports variant code.
  - A version bump re-scores cached predictions without retraining.
- **Controls.**
  - Built by `synaptext_sdk` at the dataset-item boundary, using **each method's measurement definition**: Wang's noise is uniform `rand_like` over the whole input, NeuSpeech's is per-sample `randn`, plus zero, a derangement within participant with a fixed seed, and the blind reference.
  - Both arms run the same versions. A site test checks each SDK control against the upstream code path on the same RNG state.
  - The anchor drift check also covers the control cells. If a protocol ever adopts a control that differs from the measurement record's, the anchor is re-run through the dev path and the drift reference is updated by PR.
- **Silent-failure guards**, on every dev run:
  - the replaced symbol was instantiated in train and in eval;
  - checkpoint key audit after every `load_state_dict` / `load_from_checkpoint`, with allowed-missing patterns from the card;
  - `generate()` kwargs equal the protocol's;
  - the blind pass for cards with `reference_at_test`: about 200 samples with the reference blanked, greedy, fp32. The identical fraction must be at least the anchor's fraction minus 1 point; it is calibrated on the anchor, not fixed at 99%.
  - Teacher-forced numbers are never in a verdict.
  - Any guard failure makes the run `invalid` (exit 5).
- **Protected paths.** A diff between `synaptext/upstream` and the fork HEAD that touches the card's protected paths makes the run `invalid` unless the config lists the path in `[declare] protocol_paths` with a reason.
  - A declared edit keeps the verdict, but adds a visible flag and the diff sha256.
  - `synaptext dev diff --protected` prints the diff.
  - A submission with declared edits needs reviewer sign-off before it can be `verified`.
- **Checkpoints.**
  - Run-scoped under `$SYNAPTEXT_RUNS/_dev/<project>/<config>/<run_id>/s<seed>/ckpt/`; dev keeps `best` by default. `checkpoints.json` lists sha256, bytes, epoch, val metric and the resolved sha256.
  - `init_from` accepts `run:<run_id>/s312` or `zoo:<method>/<name>`, sha256-checked, and the chain goes into the lineage.
  - `synaptext test CONFIG --ckpt run:<id>/s42` evaluates an existing checkpoint with all guards.
  - `synaptext dev gc` is a dry run unless given `--yes`.
- **Records.** `write_dev_record` writes `<project>/records/<config>/<run_id>/{record.json, units.jsonl.gz, resolved.json, attest/, method_env.json}` and one line in `$SYNAPTEXT_RUNS/_dev/index.jsonl`. `comparison` is always empty, so `synaptext report` could never use a dev record even if one were misplaced. Abridged example:

```json
{"family": "reading_eeg", "method": "wang_bart", "kind": "dev", "project": "eeg2text-conformer",
 "config": "wang-bart_conformer-ctc_1xb32-30e_zuco1-disjoint", "run_id": "20261220T0812Z-r3",
 "bench_commit": "…", "host": "…", "environment": {"…": "core interpreter, as today"},
 "lineage": {"kind": "variant",
   "base": {"method": "wang_bart", "upstream": "MikeWangWZHL/EEG-To-Text@a07cf91", "upstream_tree": "…",
            "recipe_status": "measured (E2.2, E2.5)"},
   "code": {"fork_head": "9c1e2d4", "fork_remote": "git@github.com:me/eeg2text-fork.git", "diff_sha256": "51a0…",
            "dirty": false, "protected_paths_touched": [], "declared": [], "plugins": [],
            "replaced": {"model_decoding.BrainTranslator": "model_decoding:ConformerTranslator"}},
   "config": {"resolved_sha256": "…"}, "init_from": null},
 "method_env": {"name": "reading_eeg_wang", "lock_sha256": "…", "overlay": null, "python": "3.8.20",
                "torch": "1.9.0+cu111", "gpu": "NVIDIA A100 80GB PCIe", "freeze_sha256": "…"},
 "protocol": {"id": "zuco1-srnrtsr-disjoint@1", "sha256": "…", "manifest_sha256": "…", "labels_sha256": "…",
              "held_out_unit": "sentence, across tasks", "scorers": {"bleu1.torchmetrics_word@1": "…"},
              "controls": {"noise": "wang_rand_like@1", "shuffled": "derange_within_participant@1"}},
 "split": "test", "seeds": [312, 1312, 2312],
 "attestation": {"level": "ids", "eval_ids_match": true, "train_ids_subset": true, "text_overlap": 0},
 "guards": {"instantiated": {"train": 1, "eval": 5}, "key_audit": {"missing": [], "unexpected": []},
            "blind_identical": 1.0, "generate_kwargs": "as protocol"},
 "preregistration": {"sha256": "…", "frozen_utc": "…"},
 "test_evaluations": {"config": 1, "project": 3, "against_this_anchor": 3},
 "summary": {"ar_eeg": {}, "ar_noise": {}}, "units": {"path": "units.jsonl.gz", "sha256": "…"},
 "artefacts": [{"name": "s312/ckpt/best.pt", "sha256": "…", "bytes": 0}],
 "comparison_dev": {"against": "anchor:20261219T2210Z-anchor", "paired": true, "verdict": "better_not_brain_specific"},
 "comparison": []}
```

### 3.9 Baselines, statistics, verdicts, test use

- **Baseline identity.**
  - **Anchor (default, paired).** `synaptext train CONFIG --anchor` runs the base recipe under the protocol with the config's seeds. It is keyed by card, `upstream_tree`, env lock, protocol sha256, control and scorer versions, GPU model and seeds, and shared by every project on that machine.
  - **Drift check.** Before any variant row, compare checks the anchor's test cells against the measurement record named in `[drift]`, using that experiment's tolerance. Where no record exists (NeuSpeech BART on the disjoint split), the anchor is labelled `unreferenced`. `synaptext dev drift <anchor run>` runs the same check alone and exits 1 when a cell is outside the tolerance.
  - **Unpaired fallback.** `--against zoo:<method>@<protocol>` is labelled `unpaired, other run`. A comparison never falls back to paper-split numbers under a leak-free protocol.
  - **Registering a measurement run as the anchor.** A future measurement run with prediction sidecars and kept checkpoints can be registered with `synaptext dev anchor register`, but only on the same GPU model, env lock and protocol. This matters for GLIM, MEG-XL and brainmagick, where anchors are expensive.
  - **Unverified recipes.** GLIM training is labelled `recipe unverified` until E2.6 is within tolerance.
- **Statistics** (`synaptext/compare.py`, following [protocol](../protocol.md) §3):
  - **Raw difference.** Per protocol unit, on the seed-averaged metric with seeds paired:
    - corpus metrics (corpus BLEU, corpus WER, balanced accuracy): a swap test on predictions (`synaptext.audit.swap_test`);
    - per-sample metrics (GLIM per-sample BLEU, nway24): a sign-flip;
    - autocorrelated fMRI windows: a circular block sign-flip per subject.
    - Each seed's own p is also printed.
  - **Holm** across the primary metrics. The E2.x criterion still applies: |Δ| > the larger of the two arms' seed SDs.
  - **Brain-specific DiD** for every required control: (variant_real − variant_ctrl) − (base_real − base_ctrl), tested by swapping arms jointly on the real and control predictions. A DiD passes when it is positive with p < α **and** larger than the larger of the two arms' seed SDs of (real − control). The swap test holds each seed's model fixed, so it does not count the spread between two trainings of one seed, which a non-deterministic upstream shows (run 2, section 6).
  - **Per-participant significance** with BH (rule 2), shown as k of n.
  - **Each arm's own null:** pairing derangement; LibriBrain circular shift; MEG-XL and brainmagick label permutation; Tang's 200 LM nulls.
  - **Candidate-set size and chance** for retrieval (rule 6). Changing the set is a protocol change; GLIM's `bs_retrieval = 24` is locked.
  - **LM contribution** (rule 7): the noise and zero cells and Tang's LM null per arm; for E3 later, WER with the LM removed.
- **Verdicts.**

  | Verdict | When |
  |---|---|
  | `better` | The raw difference passes, and every DiD passes (positive, p < α, above the seed spread). |
  | `better_not_brain_specific` | The raw difference passes, and at least one DiD does not. |
  | `worse` | The raw difference is significant and negative. |
  | `no_detectable_difference` | Otherwise. |
  | `inconclusive` (exit 6) | Fewer seeds than `seeds_min`, a missing control, attestation below the protocol's level, or a smoke run. |
  | `invalid` (exit 5) | A guard failed. The writer of the dev record checks undeclared protected-path edits and attestation mismatches (eval ids, training ids, text overlap, the label store the run used against the protocol's) and lists each failure in `guards.failed`; compare reads that list. compare itself checks the sidecar against its record. A label-store difference between the two arms is a refusal (below). |
  | `exploratory` (label) | Ad hoc `--metric` / `--alpha`, or `[compare]` changed after the first test evaluation. |

  "Passes" and "significant" are the same rule in both directions: the Holm-adjusted p < α **and** |Δ| larger than the larger of the two arms' seed SDs. A significant difference inside the seed spread is `no_detectable_difference`, whether positive or negative.

- **Refusals.** `synaptext compare` refuses with exit 1 and `{"error": "not comparable: …"}` when the arms differ in any of: protocol sha256, manifest, label store, scorer or control versions, env lock (port runs need their port anchor), seed lists, split seed, or base tree (stale anchor after a rebase).
- **Test use.**
  - `synaptext train` evaluates on val. Only `synaptext test --split test` touches test.
  - Every test evaluation appends to `<project>/.bench/ledger.jsonl` and `$SYNAPTEXT_RUNS/_dev/ledger.jsonl` (config, its sha256, fork HEAD, run, time).
  - The first test evaluation of a config freezes the hash of its `[compare]` block together with the protocol's.
  - **Preregistration**: `synaptext dev prereg <config> --hypothesis TEXT [--direction better|worse|different]`, before the first test evaluation. It writes the hypothesis, the direction, the headline metric, the protocol and the `[compare]` block to `.bench/prereg/<config>.json`, once. `synaptext test` refuses a `[compare]` block that is not the preregistered one and writes the preregistration's sha256 into the ledger line. `synaptext compare` reports whether the preregistration was in place at the first test use. A comparison without one is reported as not preregistered; its outcome does not change.
  - Every compared number shows the counts. When several configs in a project were tested against the same anchor, compare prints the p values adjusted across them (Holm) next to the unadjusted ones.
  - The ledger is cooperative. A submission includes it, and the `verified` tier re-runs.
- **Tuning** (`crates/bench-cli/src/dev/tune.rs`). `synaptext tune` searches a card's knobs on val. It is experimental: the command, its flags and its files may change in any release ([stability.md](../stability.md)). Test stays untouched until a chosen config is preregistered and tested.
  - **The space is declared first.** It is a file in the project, `tunes/<name>.toml` (`synaptext tune new <config> --name N` writes a starter). It holds:
    - the base config;
    - the knobs, as a list of values each (`search = "grid"`), or as a distribution each (`search = "random"`, `trials = N`, `sampler_seed`: `[values]`, `{ uniform = [a, b] }`, `{ loguniform = [a, b] }`, `{ int = [a, b] }`);
    - the metric (one of the protocol's primary metrics) and its `goal`, `max` or `min`;
    - each trial's seeds, a subset of the base's;
    - the budget, `max_trials`. A space with more trials than its budget is refused before anything runs.

    The trial list is drawn once, deterministically. At the first trial it is locked in `.bench/tune/<name>/space.json` with the space file's sha256 and the base config's. From then on, a changed space or base is refused. Another space is another name, and the tuning count adds every tune of the project together.
  - **Trials are ordinary configs.** Trial k is `.bench/tune/<name>/configs/<base>.<name>-tNNN.toml`: the base with the trial's knobs and seeds, and a `[tune]` block. It is trained with every gate by `synaptext train`, under the run id `<name>-tNNN`, one trial per card at a time.
    - A tune that stops resumes: trials that have a val record are skipped.
    - `synaptext train` refuses a trial config that has no ledger line.
  - **Every trial is counted.** Before a trial starts, the ledger gets its line: `kind = "tune"`, `split = "val"`, with the tune, its space sha256 and the trial. A trial that fails or is killed keeps its line, because it was a look at val. A trial started again after a failure is the same trial.
  - **Selection reads val only.** The score is the mean over the trial's seeds of the metric in the protocol's real cell (`ar_eeg`, `cls_meg`), in `records/<trial>/<run>/val/record.json`.
    - The best by the goal is chosen. Ties go to the lower trial index.
    - A trial whose guards failed cannot be chosen.
    - Selection waits until every trial has a val record. A trial that keeps failing is left out only with `--allow-failed`, and it stays counted.
    - No test record is opened.
    - The result is `.bench/tune/<name>/result.json`. The chosen config, `configs/<base>_tuned-<name>.toml`, holds the base, the chosen knobs and the card's seeds, plus a `[tune]` block with the result's sha256.
  - **From the choice to test.**
    - The chosen config is trained again at the card's seeds, so its test comparison pairs with the anchor's seeds as any other config does. The card's seeds are kept even where they overlap a trial's seed: the overlap touches val only, and test is unaffected by it. The search's val scores never become the result.
    - `synaptext test` refuses a trial config at any time. It refuses the chosen config while its tune's result is missing or differs from the one its `[tune]` block names, its knobs are not the chosen ones, or it has no preregistration. For a tuned config, `synaptext dev prereg` is required, and it writes the tune (name, space sha256, trials started, rule) into the preregistration.
  - **What compare and submit show.** `synaptext compare` shows how many configs each arm was chosen from on val (`tuning.configs_on_val`): a tuned variant counts its project's trials, failed ones included, and the anchor counts 1. On val, a tuned config's scores are marked as selection-affected, and only test counts. `synaptext submit` includes `tune_result.json` and refuses a tuned config whose result is not the one named, whose trials lack ledger lines, or whose comparison's tuning count is not the ledger's.
  - **On a node (X6b).** [`pipeline/pipelines/x6b_tune.toml`](../../pipeline/pipelines/x6b_tune.toml), started by [`families/listening_meg/azure_x6b_tune.sh`](../../families/listening_meg/azure_x6b_tune.sh), runs a tune on `libribrain_speech` under `libribrain-speech-ses12@1`, from the search to `synaptext submit`:
    - the space [`families/listening_meg/dev/tunes/lr.toml`](../../families/listening_meg/dev/tunes/lr.toml): lr in {1e-4, 1e-3} at seed 0, budget 2;
    - the chosen config trained at seeds 0–2 beside the anchor;
    - prereg, test of both arms, compare on val and test, and submit.

    As of 2026-12-11 it has not run.

### 3.10 Tests and where they run

- **In the automated checks on each pull request** (Python 3.10, no GPU):
  - Rust unit tests: resolve, plan, compare refusals, fork tree checks with a tiny fixture repo;
  - golden snapshots (section 4);
  - `synaptext check` over cards, protocols and manifests;
  - one job that installs Python 3.8.20 and 3.9.25 with `uv` and imports every `synaptext_sdk` module and runs its unit tests (about 2 minutes). `py_compile` alone is not accepted.
- **On a site** (`scripts/azure/pytest.sh`, or an Azure step script ending in `synaptext train`):
  - the per-method GPU smoke test of the dev path on a data slice;
  - scorer parity, `envs/score` vs the method env;
  - control equivalence tests;
  - anchors.

### 3.11 Comparison sidecars: the contract between the scorer and `synaptext compare`

Agreed between the scorer side (sidecars, run dirs, Rust `synaptext compare`) and `synaptext/compare.py` on 2026-12-10. Changes go through both sides, then into this section. [`docs/compare.md`](../compare.md) describes the result document.

**Evaluation dir.** One per run and split: `<run_dir>/<split>/{record.json, units.jsonl.gz[, predictions.jsonl.gz]}`, with `<split>` `val` or `test`. `synaptext test` evaluates the same checkpoints on test later, so val and test never share a record. Anchors are laid out the same way. Rust maps `<run_id> --split X` to that dir.

**What compare reads from `record.json`:**
- `kind`, `run_id`, `config`, `lineage.kind`, `split`, `seeds`;
- `protocol.{id, sha256, manifest_sha256, labels_sha256, scorers, controls}`, `method_env.{lock_sha256, gpu}`, `lineage.base.upstream_tree`;
- `attestation.level`; `smoke` (true → `inconclusive`); `guards.failed`, the names of failed guards (any → `invalid`), with details under `guards.checks[name]`. The writer puts every check §3.9 calls invalid there. The silent-failure guards (§3.8) keep their own names; the others are:

  | Name | Fails when |
  |---|---|
  | `protected_path_edit` | the fork touched a protected path without declaring it |
  | `eval_ids_mismatch` | the evaluated unit ids differ from the protocol manifest's ids for the split |
  | `train_ids_not_subset` | the training ids are not a subset of the manifest's train role |
  | `text_overlap` | training and evaluation text overlap under the protocol's rule |
  | `label_store_mismatch` | the run's label store sha256 differs from the protocol's `labels_sha256` |

  compare only reads the list and names the failures in its reasons;
- `units: {path, sha256, n, metrics}`: the sidecar's sha256 and row count are checked before it is read;
- `summary[cell][metric]["seeds"]["<seed>"]`: values as the scorer returns them (fractions; WER a ratio). The scorer computes them from the sidecar's statistics.

**Sidecar rows** (`units.jsonl.gz`), one per (unit, seed, cell):

```json
{"id": "zuco1/task1-SR/0123/ZAB", "participant": "ZAB", "seed": 312, "cell": "ar_eeg",
 "scores": {"bleu1.torchmetrics_word@1": [3, 9, 9, 11], "wer.jiwer@1": [7, 11], "rouge1_f.rouge@1": [0.31]}}
```

- `id` is the label-store key from the protocol manifest. For ZuCo it is `zuco1/<task>/<slot>/<subject>`, where slot is the sentence index in the view's file order.
- `participant` is required (per-participant BH).
- `cell` is `<decoding>_<input>`. The first M1 slice's cells are {`ar`, `tf`} × {`eeg`, `noise`, `zero`, `shuffled`}, with no `blind` before M2. The controls are cells of the same run, and `tf` cells never enter the comparison outcome. The decoding prefix comes from the protocol's `decoding`: `ar` for `autoregressive`, `cls` for `classify` (one label per sample, M4). The real input is the protocol's `input`, `eeg` when it names none; the first M4 slice's real cell is `cls_meg`.
- `prediction` is optional. For data that is not CC0 (ZuCo, decision 3) the text goes to `predictions.jsonl.gz` beside the sidecar, keyed by (id, seed, cell), and is never committed. `units.jsonl.gz` itself is always committable.
- `scores` holds, per metric key, the unit's sufficient statistics (numbers). `record.json` declares each key once in `units.metrics`, e.g. `{"agg": "corpus_bleu", "order": 1, "higher_is_better": true}`. `higher_is_better` is a required boolean: a declaration without it is `invalid`.
- Every (cell, seed) the record lists or summarises has rows in the sidecar; a missing block is `invalid`.

| `agg` | Statistics per unit | The metric over a set of units |
|---|---|---|
| `corpus_bleu` (order N) | `[m_1..m_N, c_1..c_N, hyp_len, ref_len]`: clipped and candidate n-gram counts, whitespace tokens, one reference; non-negative whole-number counts with m_k ≤ c_k ≤ hyp_len | sums M_k, C_k, H, R; 0 if any M_k = 0, else BP · exp(Σ_k (1/N) log(M_k / C_k)), BP = 1 if H > R else exp(1 − R/H) (torchmetrics `BLEUScore`, no smoothing) |
| `ratio` | `[numerator, denominator]`, non-negative whole-number counts; the denominator depends on the reference only. WER: `[S + D + I, H + S + D]` | Σ numerator / Σ denominator |
| `mean` | `[value]` (ROUGE-1 F, per-sample metrics) | the mean over units |
| `f1_binary` | `[tp, pred_pos, ref_pos]` over the unit's samples (a unit may be a block of windows); ref_pos depends on the reference only | 2 TP / (PRED + REF), 0 when both are 0 (torchmetrics `BinaryF1Score`, LibriBrain's speech-class F1) |
| `balanced_accuracy` (`classes` K) | `[hit_0..hit_{K-1}, n_0..n_{K-1}, pred_0..pred_{K-1}]`: per class, right predictions, reference samples, predictions; the n_c depend on the reference only | the mean of hit_c / n_c (0 when n_c = 0) over the classes with n_c + pred_c > 0 (torchmetrics `MulticlassAccuracy(average="macro")`) |

`synaptext/unit_stats.py` holds these definitions. It is stdlib-only Python 3.8, so the scorer in a method env can use the same code. A parity test checks the statistics against torchmetrics 1.2.1 and jiwer 3.0.4 on E2.5-shaped text.

**Consistency.** Any failure below is `invalid` (exit 5):
- Each (cell, metric, seed) value recomputed from the statistics must equal the summary within 1e-9.
- Every statistic is a finite number of magnitude at most 2^53, checked row by row by `synaptext/unit_stats.py`'s `check_unit` together with the count rules in the table above.
- Every number anywhere in `summary` is finite (no `NaN` or `Infinity`), checked by compare over the whole summary, `null` entries included, since compare echoes them. So is every number in the other fields the result echoes: `run_id`, `config`, `split`, `lineage.kind`, `method_env.gpu` and `attestation.level`.
- The statistics that depend on the reference alone (BLEU's `ref_len`, a ratio's denominator) are identical in both arms for each (cell, seed, unit): both arms score the same labels.
- The record fields compare reads have the shapes given above. `record.json` is a JSON object. `units`, `units.metrics`, each declaration and `guards` are objects. Each declaration has a known `agg` (BLEU with an integer `order` of at least 1) and a boolean `higher_is_better`. `guards.failed` is a list of guard names and `guards.ok` a boolean. `units.path` and `units.sha256` are strings and `units.n` an integer. `seeds` is a non-empty list of integers, and `summary` is an object. Neither `record.json` nor a sidecar row nests more than 64 levels deep, and neither holds a string or key with a lone surrogate (JSON's `"\ud800"`), which is not valid Unicode.
- The sidecar exists at `units.path`, has the sha256 `units.sha256` and `units.n` rows, and its seeds are exactly the record's `seeds`. Each row is an object with `id`, `participant`, `seed`, `cell` and `scores`; `id`, `participant` and `cell` are strings and `seed` an integer. No two rows share a (cell, seed, unit), and a unit belongs to one participant.
- Every metric is defined on every subset of units compare scores (per participant, per seed, under each swap). A ratio whose denominators sum to 0 over one participant is undefined there; then the result is invalid, with no partial statistics. So is any statistic that comes out non-finite, a backstop the rules above leave no way to.

**The call.** `python -m synaptext.compare`, with one JSON request on stdin; the last stdout line is the result. The request holds:
- `variant` and `against`, the evaluation dirs;
- `paired: true`;
- `protocol`: `id`, `sha256`, `metrics.{primary, report}`, `headline`, `decoding`, `controls.required`, `compare` (the protocol's block) and optionally `attestation` (the minimum level);
- `test_use`, the ledger counts, which Rust reads and passes in;
- `exploratory` and `rng_seed`.

`required` and `brain_specific` come from the request and are never hard-coded; for the first M1 slice both are `zero, shuffled`. `brain_specific` must name at least one control and `seeds_min` must be at least 2; otherwise the request is refused (exit 1). `synaptext check` rejects a protocol file that breaks either rule, so this refusal is the backstop. A later `family: [{config, p_raw}]` will let compare apply Holm across the configs tested against one anchor.

### 3.12 The dev driver's stage contract (the first M1 slice, `wang_bart`)

Rust (`synaptext train`, `synaptext test`) resolves a config, then starts the card's `[driver] module` from the core env, one stage per process. For `wang_bart` that is [`families/reading_eeg/dev/wang.py`](../../families/reading_eeg/dev/wang.py):

| Stage | Arguments | What it does |
|---|---|---|
| `prepare` | `--resolved R --raw RAW` | the stand-in HOME and the protocol's label store, once per run (CPU) |
| `train` | `… --seed S` | one training run on the granted card, then the 8 val cells (eeg, noise, zero, shuffled × tf, ar) and their scoring |
| `test` | `… --seed S` | the 8 cells on the test role from the checkpoint `train` kept; refuses without a finished training |
| `record` | `… --records DIR --run-id ID --split val\|test` | `DIR/<split>/{record.json, units.jsonl.gz}` over all seeds, with the guards (section 3.11) |

The upstream calls are the measurement runners' own functions (`eeg2text.train`, `eeg2text.evaluate_wang`) with two added arguments: `src=` (the fork, or the pinned clone for an anchor) and the shim's `--dev-spec`. With an empty delta they equal E2.5's Wang invocations once those two are mapped back; `tests/test_reading_eeg_dev_wang.py` checks this against the golden snapshot. The measurement runners are not changed.

**`resolved.json`** (schema `synaptext.dev_resolved/1`, written by Rust; the driver reads only these keys):
- `kind` (`anchor` | `variant`), `project`, `config`, `seeds`, `smoke`, `checkpoints` (`best` | `all`);
- `method`: `id`, `upstream`, `upstream_tree`, `env.{name, lock_sha256}`, `controls`, `generate` (the protected generate kwargs), `hooks_replace`;
- `protocol`: `id`, `sha256`, `datasets`, `view`, `exclude`, `roles`, `manifest` (path from the checkout), `manifest_sha256`, `held_out_unit`, `metrics.{primary, report}`;
- `knobs`: exactly `model_name, epochs_step1, epochs, lr1, lr2, batch`, resolved (the card's defaults with the config's overrides);
- `replace`: `{"<module>.<symbol>": "<module>:<symbol>"}` from the config's `[code]`;
- `code`: `src`, `protected_paths_touched`, `declared`; optionally `changed_knobs`, `compare_sha256`, `anchor_key`.

The driver refuses another card, a protocol it has no task mapping for, and a knob set that is not exactly the card's.

**The shim's `--dev-spec`** (schema `synaptext.dev_spec/1`, [`dev/runtime.py`](../../families/reading_eeg/dev/runtime.py)): `dataset`, `tasks` (the pickles in load order), `roles`, `exclude`, `replace`, `count` (the card's replaceable symbols), `out`, and for eval `eval_role`. The runtime replaces classes before the authors' script imports them (both modules must come from `--src`), counts instantiations, sets excluded units to None in the loaded view, builds the loader's `dev` phase in place of `test` when `eval_role` is `val`, and applies the zero and shuffled controls (the shim's `apply_variant`) to the evaluated role. It writes `out/attest.json` (schema `synaptext.dev_attest/1`: the unit ids per phase in loader order, the excluded ids, what is bound at each target and how often it was built, the first `generate()` kwargs, the interpreter, torch, CUDA and card) and, for eval, `out/predictions.jsonl` (index, unit id, the prediction string the authors' eval scored, its decoded target). Without `--dev-spec` the shim never imports the runtime.

**Labels and scoring.** [`dev/labels.py`](../../families/reading_eeg/dev/labels.py) builds the label store under `$SYNAPTEXT_ROOT/labels/<protocol>` from the view, after checking every pickle and every label against the manifest's sha256s; it is never committed. [`dev/score.py`](../../families/reading_eeg/dev/score.py) takes each prediction from the runtime and its target from the store by unit id, and writes per-unit statistics with `synaptext/unit_stats.py`. Both run in the Wang env on CPU.

**Two scorings.** The record's `summary` is the protocol's scorer against the store's full sentence. E2.5 scored upstream's decoded target, which the loader truncates to 56 BART tokens, so the two can differ on long sentences. The record also keeps upstream's own metrics per seed and cell under `native`. The anchor's drift check against E2.5 (`[drift]`, 2.0 points) reads `native`, the same scorer on the same targets as E2.5; it shows the protocol scorer's value beside it.

**Guards** written by `record`: `eval_ids_mismatch` (each cell's attested ids, and the ids the train run selected the checkpoint on, equal the manifest's role; the scored ids equal the attested ids), `train_ids_not_subset`, `text_overlap` (the manifest's `text_key_sha256` shared between the train ids and the evaluated or selection ids), `instantiated` (every replaced symbol was built in train and in every eval cell), `generate_kwargs` (the autoregressive cells used the card's protected values), `protected_path_edit` and `label_store_mismatch`. `synaptext.records.write_dev_record` refuses `results/`, statistics that break `unit_stats.check_unit`, duplicate rows, nesting deeper than 64 levels, non-finite numbers and lone surrogates, and writes nothing then.

### 3.13 The `libribrain_speech` driver (the first M4 slice)

[`families/listening_meg/dev/libribrain.py`](../../families/listening_meg/dev/libribrain.py) follows the stage contract of section 3.12 for LibriBrain speech detection (card [`pipeline/zoo/libribrain_speech/method.toml`](../../pipeline/zoo/libribrain_speech/method.toml), E4.1's method). Where it differs:

- **Configured by a file.** Upstream's `hpo.py` reads one YAML config, so the card's knobs and protected keys name YAML keys (`yaml:optimizer.config.lr`, `yaml:trainer.max_epochs`, `yaml:data.dataloader.batch_size`; protected `yaml:data.datasets`, `yaml:general.seed` and the paths). [`dev/recipe.py`](../../families/listening_meg/dev/recipe.py) derives a dev run's training config from E4.1's (`run_libribrain.write_config`): the `test` partition is removed, the knobs set their keys, the paths point into the run. With no knob changed it is E4.1's config without its test partition, so `hpo.py` scores val only and test is touched only by `synaptext test`. The seed is `hpo.py`'s `--run-index`, so seeds are 0 to 9.
- **Stages.** `prepare` (CPU, LibriBrain env, [`dev/prep.py`](../../families/listening_meg/dev/prep.py)) writes E4.1's config, each seed's training config and the label store. `train` runs `hpo.py` under `hpo_launch.py --dev-spec` with E4.1's arguments, keeps the best checkpoint (upstream's `save_top_k = 1` on validation balanced accuracy), then evaluates the val cells. `test` evaluates the test cells from that checkpoint. [`dev/evaluate.py`](../../families/listening_meg/dev/evaluate.py) loads the checkpoint with upstream's `ClassificationModule.load_from_checkpoint`, builds the role with upstream's `get_datasets_from_config` (standardised with the training partition's statistics, as in `hpo.py`) and scores it with upstream's `run_validation`.
- **Cells and controls.** `cls_meg` (the windows as they are), `cls_noise` (`gauss_clip10@1`: standard Gaussian noise of the window's shape, clipped at upstream's ±10, seeded per seed and window) and `cls_shuffled` (`circshift_half@1`: the role's N windows rotated by N // 2 against their labels).
- **Units.** A 0.5 s window is one sample of the classifier; the comparison unit is a block of 20 consecutive windows of one run ([`dev/windows.py`](../../families/listening_meg/dev/windows.py)). The split manifest holds one unit per training run and one per val or test block; a unit's text key is its chapter (`<task>/ses-<session>`). Block statistics are sums, so the metric over blocks equals the metric over their windows.
- **Metrics.** `f1_speech.binary@1` (speech-class F1, E4.1's headline) and `bal_acc.macro@1`, from upstream's predictions against the label store. Each seed's `cls_meg` also gets E4.1's circular-shift null (1000 rotations of at least 10% of the windows), in `summary.cls_meg.<f1>.null`.
- **Native values.** `native` keeps upstream's own `run_validation` metrics of `cls_meg` per seed, under E4.1's record names (`f1_speech`, `bal_acc`, `f1_macro`, `f1_micro`): the drift check's side of E4.1's record. E4.1's record has no cells, only `summary.all`, so the protocol's `[drift] cells` maps the card onto that fixed key, and the drift check compares the real cell `cls_meg` with it, not the controls.
- **Seeds.** The card names E4.1's seeds (`seeds = [0, 1, 2]`); `synaptext dev new` writes a card's seeds into the starter config (E2.5's when a card names none), because `hpo.py` takes seeds 0 to 9 only.
- **The runtime's attestation.** `--dev-spec` makes [`dev/runtime.py`](../../families/listening_meg/dev/runtime.py) wrap upstream's `get_datasets_from_config`: the training run attests its training run keys and its validation window ids, and refuses a config with a test partition. The eval attests each cell's window ids. Without `--dev-spec`, E4.1's invocation is unchanged.
- **The manifest job.** Run on main fe45600 as job `teal_pillow_xwsz5rv3rc` (4 min on one a100x8-lp node, CPU): 360 units, 84 training runs, 134 val blocks (2,670 windows), 142 test blocks (2,832 windows, E4.1's), no chapter in two roles. The protocol pins its manifest's sha256, so the manifest is built on a node before any dev run: [`families/listening_meg/azure_m4a_manifest.sh`](../../families/listening_meg/azure_m4a_manifest.sh) sets up E4.1's env and data, then [`pipeline/pipelines/dev_m4a_manifest.toml`](../../pipeline/pipelines/dev_m4a_manifest.toml) writes E4.1's config, the manifest, and the label store built back from it, and prints the manifest to the job log (CPU only).
- **The run job.** [`families/listening_meg/azure_m4a.sh`](../../families/listening_meg/azure_m4a.sh) sets up the node and runs [`pipeline/pipelines/dev_m4a.toml`](../../pipeline/pipelines/dev_m4a.toml), the whole loop in a fresh project:
  - `synaptext dev new --fork` and `dev check`;
  - `train` for the anchor and the empty-delta variant;
  - `compare --split val`;
  - `dev prereg` before any test use;
  - `test` for both arms;
  - `compare --split test`;
  - `submit --out` to a directory on the node.

  Its last stage prints the records, the ledger, the preregistration and the submission bundle into the job log as one checksummed tar.gz. Nothing is pushed or uploaded.
- **Guards.** As in section 3.12, plus `targets_differ_from_labels` (a window whose upstream target is not the label store's label). There is no `instantiated` or `generate_kwargs` guard: the card replaces no symbol and decodes no text.

### 3.14 Example cards (`linear_eeg_example`)

An example card shows the dev loop on a laptop's CPU, on data anyone can make. [`pipeline/zoo/linear_eeg_example/method.toml`](../../pipeline/zoo/linear_eeg_example/method.toml) is a **band-power + logistic-regression example baseline, not a published method**: log band power (theta 4–8 Hz, alpha 8–13 Hz, beta 13–30 Hz; Welch) of each channel over an item, standardised on the training items, then scikit-learn's `LogisticRegression` (knobs `c` and `max_iter`; `random_state` is the seed). Its code is the bench's own, [`synaptext/examples/linear_eeg.py`](../../synaptext/examples/linear_eeg.py), and it follows the stage contract of section 3.12. Where an example card differs from a measured one:

- **Never measured.** It names no paper, upstream or experiment (`measured_in` and `control_runs` are empty, and no experiment lists it in `methods`). It never enters `results/`, and `synaptext measure` refuses its id. Its records are dev records, under the project, like every dev run's (section 4), and each says `"example": "an example baseline of the bench …"`.
- **CPU.** `resources.gpus_per_seed = 0`: `synaptext train`, `test` and `tune run` run its seeds one after another on CPU, and refuse `--gpu`. The fit is a light linear one, which the bench's rule for model fits allows on CPU; network training stays on GPUs. `synaptext check` refuses `gpus_per_seed = 0` for every card whose status is not `example`.
- **Its pin is the bench's code.** Its anchor's tree is the sha256 of the driver's file (records name it `synaptext@<sha>`), so an edit to the example's code makes a new anchor key. There is no upstream to fork: `dev new --fork` is refused, and a variant changes the card's knobs.
- **Core env, local protocols only.** It runs in the core env (`env.lock = "pyproject.toml"`) on local protocols of EEG datasets whose task is `classes` (`synaptext data add --modality eeg --task classes`, `synaptext protocol new` with template `classes@1`), held out by run or coarser so each recording is in one role. Recordings are `npy` arrays, channels × samples; an item's samples are its onset and duration.
- **Cells and controls.** `cls_eeg` (the items as they are), `cls_noise` (`example_gauss@1`: each item replaced by Gaussian noise of its shape, each channel's SD pooled over the role, seeded per seed and item) and `cls_shuffled` (`example_derange@1`: each item's input taken from another item of the same participant, a derangement seeded by the seed; labels untouched).
- **Units and metric.** One item is one unit; the metric is `bal_acc.macro@1`. The view builder (`epochs`) copies no data: `view.json` names each item's recording (checked by sha256), its sample range and its label. The manifest builder attests that each role holds exactly the spec's items of that role.
- **Guards.** `eval_ids_mismatch`, `train_ids_not_manifest` and `held_out_shared` (a held-out value in both training and the evaluated role).

---

## 4. What stays exactly as it is, and how that is enforced

**Unchanged:**
- `upstream.lock` pins and patch series;
- the pristine clones, the `_patched` worktrees and Tang's work copy;
- `setup.sh` behaviour;
- `synaptext run <id>`, `synaptext measure`, `synaptext pipeline run <toml>` with `_azure` markers and the one-card rule;
- `experiments.toml` semantics;
- `pipeline/published/targets.csv`, tolerances and how a measured value is compared with its target;
- `synaptext report`, `synaptext dashboard` and `results/index.json`, which read only `results/`;
- `run_e21`'s refusal of non-official checkpoints. The dev driver calls `run_e21.run_test` directly, and `main` keeps the sha check.

**Enforcement:**
1. **No environment variable changes measurement behaviour.** Dev runs pass `--src` and `--dev-spec` explicitly to the shims. Measurement runners keep their fixed source paths and read no override variable. A test asserts that a shim run without `--dev-spec` never has `synaptext_sdk` in `sys.modules`.
2. **Golden snapshots** (core env, no GPU, in GitHub CI). For each measurement runner (`run_e21/22/23/24/25/26`, `run_libribrain`, `run_megxl`, `run_brainmagick`, `run_tang2023`), the snapshot holds:
   - the upstream argv;
   - the working-directory links;
   - the env passed to the subprocess;
   - the YAML or Hydra lists.

   Every runner refactor must leave the snapshots byte-identical. The dev path with an empty delta under the paper protocol must equal the snapshot apart from the added `--src` / `--dev-spec`.

   A golden is generated from main's unchanged runner code (the first ones: E2.2, E2.3 and E2.5 from fcebe32). A PR that changes a golden shows the golden's diff in its description and names which permitted change below it is; a golden is never regenerated just to make a failing test pass. The rule is also in the docstring of `tests/test_reading_eeg_wang_golden.py`.
3. **Code identity.** `verify_upstream` in the measurement runners checks the tree hash against the card before training and writes it into the record.
4. **Records.**
   - `write_record` keeps its signature. Its default lineage is `upstream`, so every existing runner works unchanged.
   - `write_dev_record` refuses paths under `results/`.
   - `synaptext check` fails on any record under `results/` whose `kind` is `dev` or whose lineage is not `upstream`, or whose method directory no registered experiment owns.
   - `synaptext report` skips any such record.
5. **Separate locations.**
   - Forks are built with `git archive`, never with `git worktree add` on the pristine clones.
   - Overlays live in `envs/_dev/`, runs and markers in `$SYNAPTEXT_RUNS/_dev/`, anchors in `$SYNAPTEXT_RUNS/_dev/_anchors/`.
6. **Governance.** The dev layer never edits `targets.csv`, tolerances, experiment status or `results/`. A new bench baseline (E2.7) is an ordinary experiment, registered by issue and PR before results.

**Permitted changes to measurement runners.** Each comes in its own PR with a golden test:
- (a) an explicit `src=` parameter with an unchanged default;
- (b) hard-coded constants (learning rates, model names in `run_e22/24/25`) moved into spec dicts;
- (c) after upstream finishes, the runner writes a small prediction and per-unit sidecar (`units.jsonl.gz`: ids, seed, cell, prediction, per-unit scores) into the raw dir, and the record gains `sidecar: {sha256, n}`. From now on this lets baselines travel with records, because past raw outputs are out of reach (the reference server unreachable, the Azure blob store unreadable);
- (d) `lineage` and `method_env` fields in the record;
- (e) Tang's `SEMDEC_MODEL_DIR`, `SEMDEC_RESULT_DIR` and `SEMDEC_SCORE_DIR` set per run for measurement too, before any variant runs, so a re-run can no longer overwrite `models/`, `results/` or `scores/`;
- (f) `run_e26.py` parameterised with method dir, experiment id, targets and a required `split_rows.json` in the `--glim-data` dir, so E2.7 cannot write into `glim_e26` and shadow E2.6.

Upstream invocations and verdict semantics do not change.

---

## 5. Model zoo and community results

**The zoo** (mmseg-style).
- `pipeline/zoo/<method>/method.toml` and `pipeline/zoo/<method>/configs/` are hand-written.
- `pipeline/zoo/<method>/README.md` and `pipeline/zoo/index.json` are generated by `synaptext dashboard`, so `--check` catches staleness.
- Numbers are read from `pipeline/published/targets.csv` and `results/`, never retyped.
- `synaptext zoo list|show|fetch`, plus `synaptext zoo search --condition 'protocol=zuco1-srnrtsr-disjoint@1 and held_out=sentence'` (planned).

**A zoo row** (one per method × protocol) contains:
- method, paper and source table;
- upstream `repo@sha`, patch series and `upstream_tree`;
- env name, lock sha256, python/torch and `cuda_archs`;
- protocol id, manifest sha256, held-out unit and n;
- **measured** value(s): record path, seeds and seed SD;
- control cells (EEG − noise/zero/shuffled) and the null p;
- the recipe config, with its `resolved.json` sha256;
- the training log (a per-epoch CSV of a few KB);
- the checkpoint (URI, sha256 and licence, or `rebuild only` with the exact `synaptext train … --anchor` command);
- the per-unit sidecar sha256;
- attestation level;
- whether the recipe is verified (`recipe unverified` until its training run is measured).

**Community results**. A result produced with the dev layer, or a `synaptext audit` of someone's own decoder, enters as a pull request to `results/submissions/<family>/<slug>/`. `synaptext dashboard` (results/README.md) and `synaptext site` show the submissions in a "Community results" section, apart from the bench's own measurements. This replaces the `leaderboard/<protocol>/` directory and the `LEADERBOARD.md` page that this section planned before. Like every results page, the section shows measured values with their controls only (docs/protocol.md §1): no published value, tolerance or drift row, and no outcome label.

Each dev submission shows:
- the primary and report metrics, mean ± seed SD, for the submitted run and its same-machine anchor, with the difference and its p (Holm across primary metrics);
- each control cell, and the DiD per `brain_specific` control with its one-sided p;
- per-participant k of n;
- the test-use counts, with a note when the config was evaluated on test more than 5 times (decision 8);
- the preregistration, if any, and whether the ledger shows it in place before the first test use;
- seeds, n, the held-out unit and the GPU;
- the fork, its commit and diff sha256, the pinned upstream, the project and its commit;
- the submitter, the declared licence and the tier.

An audit submission shows its metric, the pairing null, each control with its swap-test p, and the split-leakage count. Local protocols never appear.

**How a result gets in** ([submit.md](../submit.md)).
1. `synaptext submit <run dir> --licence LICENCE` runs `synaptext compare --split test` itself and writes `results/submissions/<family>/<slug>/` with:
   - `submission.toml`;
   - the variant's and the anchor's test `record.json` and `units.jsonl.gz`;
   - `resolved.json` and `compare.json`;
   - the project's `ledger.jsonl`;
   - the `[compare]` block frozen at the first test use;
   - `preregistration.json` when there is one, and `fork.patch` with `--include-diff`;
   - `CHECKLIST.md` and `SHA256SUMS`.

   It refuses, writing nothing, when a required control, the test evaluation, the anchor, the ledger's test use or the frozen block is missing, or when the record's guards, attestation, seeds or protocol do not meet the protocol. `synaptext submit <audit record.json>` packages an audit record, with its text examples emptied and local paths cut to file names.
2. The submitter opens a PR. `synaptext check` validates every submission:
   - schema and hashes;
   - the protocol and its split manifest are current;
   - required controls present, seeds ≥ `seeds_min`;
   - the anchor pairs with the variant;
   - the ledger and the comparison agree;
   - the preregistration covers the tested block;
   - no data text.
3. Review follows the results-PR rule: never self-merged.
4. Tiers:
   - `submitted`: the files pass `synaptext check`;
   - `recomputed`: `synaptext recompute`, which the test batch runs on every submission, recomputes the aggregates and the comparison from the per-unit scores (no labels needed); `--mark` sets the tier of a submission that matches;
   - `verified`: a maintainer re-runs the entry from its commit, within the protocol's re-run tolerance (e.g. E5.2's 0.02, 0.01 for BERTScore).

**What makes a row trustworthy:**
- identical protocol and scorer hashes on every row of a page;
- attestation of the items the loader actually used;
- controls and DiD shown next to the raw score;
- every test use counted;
- preregistration frozen before the first test use;
- the `verified` re-run.

---

## 6. Phased plan

Each milestone is usable on its own. "Fresh machine" means a GPU node with only `scripts/install.sh`, `SYNAPTEXT_ROOT` on the large volume and `SYNAPTEXT_YES=1`; a fresh Azure ML node through a step script counts. Effort figures are estimates.

| Milestone | Methods first | Delivers | Done when (fresh machine) |
|---|---|---|---|
| **M1 Guards and the Wang/NeuSpeech dev loop** (~5 weeks) | `wang_bart`, `neuspeech_bart`, `neuspeech_t5`; protocols `zuco1-srnrtsr-paper@1`, `zuco1-srnrtsr-disjoint@1` | **Guards:** golden snapshots for all runners; `verify_upstream`; record defaults and `synaptext check`/`report` rules; Tang `SEMDEC_*` per run; E2.x prediction sidecars.<br>**Launch:** `synaptext run --spec`, generated plans, per-run markers, `--stage/--resume`.<br>**SDK and CI:** `synaptext_sdk` core with the 3.8/3.9 import CI.<br>**Dev loop:** cards, drivers and shim `--dev-spec`; fork, rebase and export; ZuCo label store; scorers (in the Wang env); anchors and drift; compare (swap tests, DiD, per participant, outcomes); val default, ledger, preregistration.<br>**Read-only views:** `synaptext zoo show` and `synaptext protocol show/labels` for E2.x.<br>**Docs:** `AGENTS.md` and the skill updated. | `families/reading_eeg/setup.sh env/data/prepare E2.5`, then `synaptext dev fork wang_bart` with `templates/tutorial/wang-conformer/` applied, then `synaptext train` (3 seeds), `synaptext test --split test` and `synaptext compare --json`, which prints the outcome.<br>The anchor is within 2.0 points of E2.5's Wang cells.<br>The empty-delta dev run equals the snapshot.<br>A dev record copied into `results/` makes `synaptext check` fail. |
| **M2 Laptop audit, scoring, GLIM eval-only** (~3 weeks) | `glim` (official checkpoint); protocols `zuco-glim-paper@1` and its text-disjoint test subset | `envs/score` with parity tests; `synaptext score`; core env lock; GLIM in `reading_eeg/setup.sh` (E2.1/E2.6); hook runtime plugins; key audit and blind pass; GLIM decoding and prompt variants on the figshare checkpoint; `synaptext audit` file mode on dev predictions; overlays | On a laptop with only the binary and `synaptext dev setup --score`, `synaptext score` on the M1 anchor's predictions and a copied label store equals the server record to 1e-6.<br>On a fresh GPU machine, `setup.sh … E2.1`, then `synaptext test pipeline/zoo/glim/configs/glim_official_zuco-glim-paper.toml`, is within tolerance on E2.1's 18 comparisons. |
| **M3 GLIM training and its text-disjoint baseline** (~3 weeks + compute) | `glim` training; protocol `zuco-glim-textdisjoint@1` | Multi-card spec stages; GLIM card invariants (global batch 576); `glim_shim` reads the resolved device count; parameterised `run_e26`; E2.7 registered by PR (split fixed before results); `[assets]` for LM swaps.<br>**Depends on:** E2.6 run and within tolerance (7–9 h on one 8-GPU node); E2.7, 3 seeds, about 3 node-days. | E2.6 and E2.7 records on main; `templates/tutorial/glim-conformer.py` runs train, test and compare with all guards green on 8 cards and on 4 cards (accumulation recorded). |
| **M4 Listening MEG and own data** (~4 weeks) | `libribrain_speech`, `libribrain_phoneme`, `megxl` | YAML and Hydra knobs; two source trees; seed protection, an `init_seeds` hook and per-seed manifests; `synaptext data import meg-words`; local protocols and `synaptext protocol verify`; `init_from` chains; port envs with port anchors.<br>**Depends on:** the E4.3 record for the MEG-XL reference row. | The LibriBrain anchor equals E4.1 within tolerance. A LibriBrain session re-imported through `synaptext data import` gives the same attested item set as the original. `verify` refuses a deliberately leaky session-split fixture. |
| **M5 Tang, external methods, community results** (~4 weeks) | `tang2023`; protocol `tang2023-perceived@1` | Runtime constants for `config.py` (`WINDOW` and data dirs locked); control-input builders (shuffled TRs, another story = the bench half of E5.5, after the E5.4/E5.5 run modules); `families/external/run.py`; `synaptext score`; `synaptext protocol export/controls/materialize`; `synaptext submit` for Tang (`synaptext submit` and `results/submissions/` already exist).<br>**Depends on:** E5.5 on main; Tang per-window baseline scores (decision 4). | `templates/external/fmri-toy` runs through `synaptext train` and `synaptext submit`; `synaptext check` accepts the PR fixture; the Community results section shows it. |
| **M6 Breadth, new zoo methods, packaging** (~4 weeks) | `brainmagick`, `riemann_lr`, `eegnet` | Hydra after the fixed overrides (`dset.selections` locked, `PYTHONHASHSEED`); GPU gate for `synaptext audit` model mode; `families/inner_speech_eeg/setup.sh` and a lock for `inner_speech_eeg_cu128`; `synaptext dev new --template method` with milestones P1 (predict-only matches the paper), P2 (training matches), P3 (attestation, controls, anchor); pip wheels; MCP tools `bench_zoo_show`, `bench_protocol_show`, `bench_dev_status`, `bench_compare`, plus `bench_train` behind `--allow-launch` | In a clean venv, `pip install synaptext`, then `synaptext check`, `synaptext doctor` and `synaptext zoo list --json` pass in the release test. The EEGNet anchor equals E1.6 within tolerance. |
| **M7 `synaptext ui`** (~2 weeks) | — | Section 8 | Every page equals its CLI `--json` document. |
| **E3** (after the data hold) | attempted speech | Written adapter-first: two env roles (`attempted_speech_train`, `attempted_speech_lm`); per-stage outputs (phoneme logits, text); WER with and without the LM | — |

**Order (2026-12-11).** The toolkit is there so others build on our baselines and controls, for research and for applications. Building on ZuCo EEG-to-text is the least useful place for that, since its measured values match its noise controls. The methods whose measured values beat their controls are LibriBrain speech and phoneme (E4.1, E4.2), MEG-XL (E4.3) and brainmagick (E4.4, E4.6). So after the first M1 slice and two parts of the rest of M1 (the read-only views; per-participant statistics, generalized drift and preregistration), M4 comes next. It starts with its smallest slice (below); `synaptext data import meg-words` follows in a later M4 slice. The rest of M1 (fork rebase and export, NeuSpeech, `synaptext run --spec`, `synaptext_sdk`) comes after that first M4 slice.

**The first M1 slice (2026-12-10).** M1 is large, so it starts with the smallest slice that closes the loop for one method. The rest of M1 follows it.

The first M1 slice covers `wang_bart` on `zuco1-srnrtsr-disjoint@1` (E2.5's view less 32 ZKB units; test units = E2.5's 1068) only:
- a golden snapshot of the reading-EEG Wang runner (E2.2, E2.3 and E2.5 invocations byte-identical);
- `pipeline/zoo/wang_bart/method.toml` and `pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml`;
- `--dev-spec` in the Wang shim (class replacement and fork paths);
- `synaptext dev new --from wang_bart --fork`;
- `synaptext train` for the anchor and the variant, 3 seeds each, evaluated on the val split;
- `synaptext test --split test`, counted in the ledger;
- `synaptext compare` with E2.5's zero and shuffled-input controls, the difference-in-differences and the outcome;
- `synaptext check` failing when a dev record is under `results/`.

Status (2026-12-11): the first M1 slice is done. Everything above is on `main`: the golden snapshot, the card, the protocol and its manifest; the shim's `--dev-spec`, the driver, the label store, the scorer and the dev-record writer (section 3.12); the Rust commands and the `synaptext check` rule for dev records; and the fresh-machine pipeline. The fresh-machine run is described below.

The first M1 slice is done on a fresh machine when:
- the M1 sequence above runs for `wang_bart` alone;
- the anchor is within 2.0 points of E2.5's Wang cells;
- the empty-delta dev run equals the snapshot.

**The run of the first M1 slice on a fresh machine (2026-12-11).** Azure ML job `zen_nose_j6pyk8gbl8` on one `a100x8-lp` node, from `main` at b8727c9, took 2 h 05 min. The step script is `families/reading_eeg/azure_m1a.sh` and the pipeline `pipeline/pipelines/dev_m1a.toml`. The node set up the Wang env and ZuCo 1.0 and built E2.5's view with the family's own `setup.sh`. It then ran the M1 sequence:
- `synaptext dev new --from wang_bart --fork`, then `synaptext dev check` on the anchor and on the variant (0 problems each);
- `synaptext train` for the anchor (cards 0–2) and for the empty-delta variant (cards 3–5), with seeds 312, 1312 and 2312; the two trainings ran in parallel and took 1 h 19 min;
- `synaptext compare --split val`;
- `synaptext test --split test` for both arms, each counted once in the project's ledger; the variant's `[compare]` block was frozen at its first test use;
- `synaptext compare --split test`.

The dev records stay on the node's run store; their `record.json` and `resolved.json` files came out through the job log (`m1a-evidence`, a tar.gz with sha256 `346ec960…0f9c` that matched after decoding). Nothing was written under `results/`.

*The anchor against E2.5's Wang cells.* These are the test split's 1068 units, with upstream's own scorer (BLEU-1 in points). The anchor is the mean of 3 seeds; E2.5 is the cell of record `results/reading_eeg/disjoint_split_e25/20261208T224706Z-e25.json`. These are the drift rows of `synaptext compare --split test`; each must be within 2.0 points.

| Cell | Anchor | E2.5 | Gap | |
|---|---|---|---|---|
| `ar_eeg` | 7.52 | 8.87 | −1.35 | within 2.0 |
| `ar_noise` | 7.62 | 9.48 | −1.86 | within 2.0 |
| `ar_zero` | 6.93 | 8.15 | −1.22 | within 2.0 |
| `ar_shuffled` | 7.52 | 8.74 | −1.22 | within 2.0 |
| `tf_eeg` | 24.29 | 24.24 | +0.05 | within 2.0 |
| `tf_noise` | 24.12 | 24.55 | −0.43 | within 2.0 |
| `tf_zero` | 24.30 | 24.00 | +0.30 | within 2.0 |
| `tf_shuffled` | 24.31 | 24.13 | +0.18 | within 2.0 |

*The empty-delta run against the snapshot.* The variant's fork has no commit on the pinned upstream: its code `diff_sha256` is the hash of the empty diff, and no knob changed. For each seed, its `best.pt` has the same sha256 as the anchor's. Its `native` and `summary` blocks are equal to the anchor's on val and on test, and so is every score `synaptext compare` reads. The anchor runs the measurement path's own invocation: the driver's golden test holds the driver's train and val calls byte-identical to E2.5's.

*The comparison.* Both arms are 3 seeds × 12 participants. Val has 1095 units and test has 1068. The headline is autoregressive BLEU-1 (`bleu1.torchmetrics_word@1`, the protocol scorer).

| Split | Anchor | Variant | Difference | Holm p | Seed SD | Real − zero (both arms) | Real − shuffled (both arms) | DiD vs zero, p | DiD vs shuffled, p | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| val | 8.28 | 8.28 | 0.00 | 1 | 1.22 | 0.70 | 0.005 | 0.00, 1 | 0.00, 1 | `no_detectable_difference` |
| test | 7.40 | 7.40 | 0.00 | 1 | 1.09 | 0.58 | 0.003 | 0.00, 1 | 0.00, 1 | `no_detectable_difference` |

Values are in points. The swap tests drew 10000 times. Both runs of `synaptext compare` exited 0. For an empty delta this outcome is the expected one; the run shows the loop end to end, not a change.

The rest of M1 adds:
- the NeuSpeech cards and `zuco1-srnrtsr-paper@1`;
- `verify_upstream` and golden snapshots for all runners;
- `synaptext run --spec` and `--stage/--resume`;
- `synaptext_sdk` with the 3.8/3.9 import CI;
- fork rebase and export, anchor drift, preregistration and per-participant statistics;
- the read-only `synaptext zoo` and `synaptext protocol` views;
- `AGENTS.md` and the skill.

Status of the rest of M1 (2026-12-11):
- the read-only views `synaptext zoo [list|show <method>]` and `synaptext protocol [list|show <id>]` are merged;
- per-participant statistics, generalized anchor drift and preregistration are merged;
- `synaptext protocol labels` builds its store from the view, so it needs a server and comes later;
- the remaining items come after the first M4 slice (order above).

**The first M4 slice.** It covers `libribrain_speech` on E4.1's split only. It is the cheapest of the three M4 methods to anchor:
- E4.1's 3 seeds took 40 min on one shared A100 80GB, 13.4 min per seed;
- E4.2 needs about 9.5 h for 3 seeds;
- MEG-XL needs 12–24 h per seed on a whole card.

The protocol `libribrain-speech-ses12@1`:
- train is the 84 runs upstream's dataset class builds for the training partition (every sub-0 Sherlock run but Sherlock1 ses-11 and ses-12);
- val is Sherlock1 ses-11 and test is Sherlock1 ses-12, each split into upstream's 0.5 s windows;
- the label of a window is the speech label at its middle sample, as upstream's `libribrain_speech_simplified` gives it;
- one listener, so per-participant statistics have n = 1;
- `decoding = "classify"` and `input = "meg"`, so the real cell is `cls_meg`;
- the comparison unit is a block of 20 consecutive windows (10 s; 142 on test). A window's labels and predictions are autocorrelated, so the swap test exchanges whole blocks between the arms. The statistics are counts (section 3.11, `f1_binary` and `balanced_accuracy`), so a block's statistics are its windows' sums, and the metric over any set of blocks equals the metric over their windows;
- the headline is E4.1's speech-class F1; balanced accuracy is a second primary metric, because always predicting speech scores F1 0.869 on the test session.

The controls, as cells of the same run:
- `noise`: each standardized window replaced by Gaussian noise of the same shape, clipped at upstream's ±10;
- `shuffled`: the session's windows circularly shifted against their labels by a fixed offset of at least 10% of the session;
- each arm also keeps E4.1's circular-shift null on its predictions.

The drift check holds the anchor's speech-class F1 within 2.0 points of E4.1's record (E4.1's tolerance). E4.1's record keeps its values per seed and over all seeds (`summary.per_seed`, `summary.all`), not per cell, so PR 2 maps the anchor's `cls_meg` cell onto it in `[drift]`.

Three PRs:
1. The generic pieces:
   - the two classifier aggs in `synaptext/unit_stats.py`;
   - the protocol keys `decoding = "classify"` and `input`, through `synaptext check`, `synaptext protocol show` and `synaptext compare`.
2. The pieces for this method:
   - the card `pipeline/zoo/libribrain_speech/method.toml`;
   - the protocol and its manifest, built on a node from the val and test sessions and every run's events file;
   - the driver `families/listening_meg/dev/libribrain.py` and `--dev-spec` in `hpo_launch.py`;
   - a golden test that holds the empty-delta invocation byte-identical to E4.1's.
3. The fresh-machine run, once its node-hours are approved. One `a100x8-lp` node:
   - about 0.5 node-h for the manifest job;
   - about 1.5 node-h for the run: setup and the 60 GB fetch, the anchor and the empty-delta variant with 3 seeds each on six cards side by side, then test, scoring and compare.

The first M4 slice is done on a fresh machine when:
- the M4 sequence runs for `libribrain_speech`: `synaptext dev new --from libribrain_speech --fork`, `synaptext train` with 3 seeds per arm, `synaptext test --split test` and `synaptext compare`;
- the anchor is within 2.0 points of E4.1's speech-class F1;
- the empty-delta run equals the anchor.

**The run of the first M4 slice on a fresh machine (2026-12-11), called run 2 below.** Azure ML job `amiable_onion_ybybqhwk1r` ran on one `a100x8-lp` node from `main` at 3dba409 and took 29 min. The step script is `families/listening_meg/azure_m4a.sh` and the pipeline `pipeline/pipelines/dev_m4a.toml`. The node built the LibriBrain env with the family's `setup.sh` and fetched LibriBrain (186 of 186 files; 95 of them are checked by size only, because the source lists no checksum for them). It then ran the M4 sequence:
- `synaptext dev new --from libribrain_speech --fork`, then `synaptext dev check` on the anchor and on the variant (0 problems each);
- `synaptext train` for the anchor (cards 0–2) and for the empty-delta variant (cards 3–5), with seeds 0, 1 and 2; the two trainings ran side by side and took 15 min;
- `synaptext compare --split val`;
- `synaptext test` for both arms, each counted once in the project's ledger;
- `synaptext compare --split test`.

An earlier job, `mango_deer_zbg1tn969p` on 008371b, trained both arms and then stopped in the driver's val evaluation, because upstream's `run_validation` returns numpy arrays (since fixed). It wrote no records.

The dev records stay on the node's run store. Their `record.json` and `resolved.json` files came out through the job log (`m4a-evidence`, a tar.gz with sha256 `354dd7af…1dda06` that matched after decoding). Nothing was written under `results/`. Every guard of the driver passed on both arms and both splits: the window ids each loader built equal the manifest's, the training windows are a subset of the training role, no chapter is in two roles, and upstream's targets equal the label store.

*The anchor against E4.1.* Test is the 2,832 windows of Sherlock1 ses-12, in 142 blocks. The anchor is the mean of 3 seeds of upstream's own `run_validation`. E4.1 is `summary.all` of record `results/listening_meg/libribrain_speech/20261204T103328Z-speech.json`. This is the drift row of `synaptext compare --split test`; it must be within 2.0 points.

| Cell | Anchor | E4.1 | Gap | |
|---|---|---|---|---|
| `cls_meg`, speech-class F1 | 89.94 | 90.13 | −0.20 | within 2.0 |

*The empty-delta run against the anchor.* The variant's fork has no commit on the pinned upstream: its code `diff_sha256` is the hash of the empty diff, and no knob changed. Unlike the first M1 slice's run, its checkpoints are not the anchor's. Upstream's `Trainer` seeds every generator (`seed_everything`) but does not ask for deterministic GPU kernels, so two trainings of the same seed on two cards follow different paths. The best epochs differ (seed 0: epoch 9 for the anchor, 8 for the variant; seed 1: 6 and 9; seed 2: 7 and 7), and so do the checkpoints' sha256. The run-to-run spread this gives, per seed on test, in points:

| Seed | Anchor F1 | Variant F1 | Difference | Anchor balanced accuracy | Variant balanced accuracy | Difference |
|---|---|---|---|---|---|---|
| 0 | 89.46 | 89.80 | +0.35 | 72.08 | 72.98 | +0.90 |
| 1 | 90.40 | 90.09 | −0.31 | 73.26 | 72.97 | −0.30 |
| 2 | 89.96 | 90.06 | +0.10 | 72.67 | 73.39 | +0.72 |

E4.1's own seeds scored 89.82, 90.33 and 90.26 (`summary.per_seed`).

*The comparison.* Both arms are 3 seeds × 1 listener. Val has 134 blocks (2,670 windows) and test has 142 (2,832). The headline is the speech-class F1 (`f1_speech.binary@1`); balanced accuracy (`bal_acc.macro@1`) is the second primary metric. The swap tests exchange whole blocks between the arms and drew 10000 times.

| Split | Anchor F1 | Variant F1 | Difference | Holm p | Seed SD (anchor / variant) | Balanced accuracy difference, Holm p | Outcome |
|---|---|---|---|---|---|---|---|
| val | 89.93 | 90.03 | +0.09 | 1 | 0.42 / 0.15 | −0.02, 1 | `no_detectable_difference` |
| test | 89.94 | 89.98 | +0.04 | 0.82 | 0.48 / 0.16 | +0.44, 0.67 | `no_detectable_difference` |

The controls, as cells of the same runs (F1, points):

| Split | Real − noise (anchor / variant) | DiD vs noise, p | Real − shuffled (anchor / variant) | DiD vs shuffled, p |
|---|---|---|---|---|
| val | 19.47 / 21.48 | +2.01, 0.0002 | 10.02 / 9.88 | −0.14, 0.67 |
| test | 20.64 / 22.64 | +2.00, 0.0001 | 10.29 / 10.74 | +0.45, 0.044 |

The noise cell's F1 varies more across seeds than the real cell's: its seed SD is 1.41 (anchor) and 2.51 (variant) points on test, against 0.48 and 0.16 for `cls_meg`. The block swap test holds each seed's model fixed, so it does not count the spread between two trainings of the same seed. Here, with no code change, it gives p 0.0001 for the difference-in-differences against noise and p 0.044 against shuffled on test. The headline outcome is not affected: it also requires the difference to exceed both arms' seed SDs, and it does not. A DiD now needs the same: it passes only when it also exceeds both arms' seed SDs of (real − control). On run 2's test split, the DiD against noise (+2.00 points) is inside the larger seed SD of real − noise (2.41, the variant's), so it would not pass. The DiD against shuffled (+0.45, p 0.044) is just above the larger seed SD of real − shuffled (0.44), so it would still pass. Three seeds give a rough SD.

Each arm also keeps E4.1's circular-shift null on its own predictions (1000 shifts of at least 10% of the session). On test, every seed of both arms scored above all 1000 shifts (p 0.001); the null means were 79.5–80.1 F1 points.

*The ledger and preregistration.* `synaptext compare --split val` is marked exploratory, with no test use. `synaptext compare --split test` counted one test use for the project, the config and the anchor (`test_use` 1, 1, 1). The pipeline runs no `synaptext dev prereg`, so both comparisons report preregistration `none`. The first M4 slice's conditions do not ask for one.

*The conditions.* The M4 sequence ran for `libribrain_speech`, and the anchor is within 2.0 points of E4.1's speech-class F1. The empty-delta run does not equal the anchor bit for bit, as the first M1 slice's did.

For an upstream that trains with non-deterministic GPU kernels, the third condition is read at the level of the outcome. The bench does not force deterministic kernels, because that would change upstream's training. Bit-identity stays the condition where the upstream is deterministic, as for the first M1 slice. The rule was set in two steps on 2026-12-11, both before run 3:

1. **First rule, set after run 2.** The empty delta gives `no_detectable_difference` on val and on test, and each per-seed gap is within the anchor's seed SD.
2. **Revised rule, set before run 3.** The first rule was badly calibrated, as run 2's numbers showed. Suppose two trainings of one seed vary as much as two seeds do. Then the gap between them has a spread of √2 times the seed SD. Each gap is within one seed SD with probability about 0.52, and all three with about 0.14, even with the same code. So the per-seed bound became 1.96 · √2 ≈ 2.77 times the anchor's seed SD, a two-sided 95% bound for two trainings of the same seed if the seed SD were known (it is estimated from 3 seeds; see run 3 below). The outcome part is unchanged. The bound applies to each primary metric: the headline F1 and balanced accuracy.

Run 2's per-seed gaps, in points and in units of the anchor's seed SD:

| Split | Metric | Anchor seed SD | Gaps (seeds 0, 1, 2) | In seed SDs | First rule (1 SD) | Revised rule (2.77 SD) |
|---|---|---|---|---|---|---|
| val | F1 | 0.42 | +0.56, −0.05, −0.22 | 1.34, 0.13, 0.53 | no (seed 0) | yes |
| val | balanced accuracy | 1.12 | +1.39, −0.38, −1.07 | 1.24, 0.34, 0.96 | no (seed 0) | yes |
| test | F1 | 0.48 | +0.35, −0.31, +0.10 | 0.73, 0.66, 0.20 | yes | yes |
| test | balanced accuracy | 0.59 | +0.90, −0.30, +0.72 | 1.52, 0.50, 1.22 | no (seeds 0 and 2) | yes |

With the outcome `no_detectable_difference` on both splits, run 2 passes the revised rule; the largest gap is 1.52 seed SDs. Run 2 is the run the rule was set on, so it does not confirm the rule. The first M4 slice is done only when run 3, a fresh run under the same rule, passes it.

**Run 3, the run that confirms or fails the rule (2026-12-11).** Azure ML job `jovial_basket_kqhwszw80n` ran in a fresh project from `main` at a27671d, with the revised rule already in this section and the prereg and submit stages in the pipeline. It ran the M4 sequence with `synaptext dev prereg` before the first test use: new, check, prereg, train (both arms side by side, 15 min), test, compare on val and test. `synaptext submit` then stopped: it looked up the required controls of a classify protocol as `ar_noise` and `ar_shuffled`, while the record names them `cls_noise` and `cls_shuffled`. A later change fixed this. A second attempt under the same job name, `serene_bottle_198nbslmkj` from `main` at 37a72af, resumed run 3's state and ran only `synaptext submit`, which refused the fork as having uncommitted changes. The fork, a git work tree in the run state, had gone to the state mount and back between the attempts, and neither copy keeps file modes. A later change made the restore put back each tracked file's executable bit from the git index and log each path it changes. The third attempt, `sincere_lobster_hj4ts46t77` from `main` at 7b5d5d4, logged all 25 tracked files set back to not executable (index `100644`) and none missing; submit then wrote the bundle and `synaptext check` passed on it. Training, test and both comparisons are those of the first attempt, on a27671d. The evidence tar (sha256 `8dff0d18…52ee49c`, matched after decoding) holds the records, the ledger, the preregistration and the submission bundle, whose 12 files match its `SHA256SUMS`; its `fork.patch` is empty, as the empty delta's diff is.

*The anchor against E4.1.* `cls_meg`, speech-class F1 on test: anchor 90.03, E4.1 90.13, gap −0.10, within 2.0.

*The empty-delta run against the anchor.* Both arms are 3 seeds × 1 listener; val has 134 blocks and test 142.

| Split | Anchor F1 | Variant F1 | Difference | Holm p | Seed SD (anchor / variant) | Balanced accuracy difference, Holm p | Outcome |
|---|---|---|---|---|---|---|---|
| val | 89.94 | 89.92 | −0.02 | 0.89 | 0.33 / 0.18 | −0.42, 0.77 | `no_detectable_difference` |
| test | 90.03 | 89.71 | −0.32 | 0.29 | 0.33 / 0.86 | −0.72, 0.29 | `no_detectable_difference` |

Per-seed gaps (variant − anchor), in points and in units of the anchor's seed SD, against the rule fixed before this run (2.77):

| Split | Metric | Anchor seed SD | Gaps (seeds 0, 1, 2) | In seed SDs | Within 2.77 |
|---|---|---|---|---|---|
| val | F1 | 0.33 | +0.05, −0.26, +0.14 | 0.14, 0.79, 0.44 | yes |
| val | balanced accuracy | 0.38 | −0.23, −0.97, −0.07 | 0.60, 2.58, 0.18 | yes |
| test | F1 | 0.33 | −0.92, −0.20, +0.16 | 2.79, 0.61, 0.49 | no (seed 0) |
| test | balanced accuracy | 0.56 | −1.03, −1.05, −0.08 | 1.84, 1.87, 0.13 | yes |

The controls on test (F1, points): real − noise 19.68 (anchor) and 20.36 (variant), DiD +0.68, one-sided p 0.073; real − shuffled 10.72 and 10.58, DiD −0.13, one-sided p 0.64 (raw p; one listener, so no BH adjustment). Every seed of both arms scored above all 1000 circular shifts (p 0.001) on val and on test.

*The ledger and preregistration.* The preregistration (direction `different`, headline `f1_speech.binary@1`, sha256 `fdd58993…`) was frozen at 17:24:04 UTC, before the first test use; both comparisons report it as `before_first_test_use`, with the headline matching. The test comparison counted one test use for the project, the config and the anchor.

*The outcome.* Run 3 fails the rule fixed before it, at one value: test F1, seed 0, a gap of 2.79 anchor seed SDs against the bound of 2.77. The other eleven per-seed gaps are within the bound, and the outcome is `no_detectable_difference` on both splits. The first M4 slice stays open.

*The bound.* The 2.77 bound was derived as if the anchor's seed SD were known. It is estimated from 3 seeds, and an SD from 3 seeds has a wide interval (for normal draws, the 95% interval of σ is about 0.52 to 6.3 times the estimate). The rule also takes the largest of three gaps. Computed after run 3, with normal seed draws and the same code in both arms, the rule fails about 0.33 of the time for one split and metric, and up to about 0.8 across the four (an upper bound, since the four are correlated). The probabilities given above for the first rule also treated the SD as known. These facts do not change run 3's outcome under the rule. A confirmation with more seeds and a pooled-SD bound whose false-fail rate is fixed before the run is proposed; nothing runs until that proposal is decided.

After the first M4 slice come `libribrain_phoneme` (the same driver; about 10 node-h for both arms side by side), then `megxl` (about a node-day for 3 seeds per arm, unless E4.3's checkpoints can be registered as the anchor, section 3.9), then `synaptext data import meg-words`.

**Packaging (M6).**
- **`synaptext`.** A maturin `bin` wheel with the Rust binary and, as package data, a snapshot of `pipeline/` (with its `protocols/`, `zoo/` and `published/`), `families/`, `packaging/sdk/` and `synaptext/` at the release tag. `synaptext` finds its home in this order: `--repo`, `$SYNAPTEXT_REPO`, the git checkout around the current directory, then the bundled snapshot, whose launch commit is the release tag. The snapshot is copied once to `<workspace>/home/<version>-<commit>/` and used from there, so the env pip installed into is never written. Landed with the wheel packaging (`packaging/synaptext/`, `scripts/wheel/build.sh`; the snapshot also carries `examples/audit/` and `pyproject.toml`; `tests/wheel_install.sh` is the clean-venv test). The wheel also installs a copy of the `synaptext` package into the env's site-packages, so `import synaptext` works there.
- **The core env.** `synaptext` still builds it from the pinned lock into `$SYNAPTEXT_ROOT/envs/core`, never into the user's pip env.
- **`synaptext-sdk`.** A stdlib-only package for external methods.
- **Development.** Developing the bench itself, and the recommended path for dev-loop users, stays a git checkout, as mmseg's `pip install -e .` is.

**Rough size:**
- Rust: about 4–5k lines plus tests;
- Python: about 2.5–3k (`synaptext/eval`, `synaptext/compare.py`, `synaptext/labels.py`, `synaptext/lineage.py`);
- `synaptext_sdk`: about 600;
- per method: a card (60–100 lines), a driver (150–300, mostly moved out of runners), a golden test and a site smoke test.

---

## 7. Risks and design decisions (2026-12-10)

Every recommendation below was adopted on 2026-12-10. Each is now the rule until changed by a later decision.

1. **Adopt this design and its new top-level directories** (`zoo/`, `protocols/`, `sdk/`, `leaderboard/`, `templates/`). Dev output never enters `results/`.
   *Decided:* approve, with M1 as the first issue and PR.
   *Changed (2026-12-13):* `zoo/` and `protocols/` are under `pipeline/`, `sdk/` under `packaging/`.
2. **The six permitted changes to measurement runners** (section 4): explicit source parameters, spec dicts, prediction sidecars, lineage and `method_env`, per-run Tang outputs, parameterised `run_e26`.
   *Decided:* approve, one PR each, each with byte-identical golden tests.
3. **What may be committed or hosted.** ZuCo's licence is unverified. Wang, NeuSpeech and Tang code have no licence. GLIM is CC BY-NC-SA, brainmagick CC BY-NC, and the figshare checkpoint's licence field is empty.
   *Decided:*
   - commit per-unit scores and item ids next to records and in the zoo;
   - commit generated text only for CC0 datasets until the ZuCo licence is verified;
   - mark checkpoints `rebuild only` until a ruling per dataset and code licence.
4. **Past raw outputs are out of reach** (the raw outputs of the earliest runs are not retrievable, and Wang checkpoints are deleted after evaluation).
   *Decided:*
   - one Azure job that mounts the state folder and prints Tang E5.3 S2/S3 per-window score files into the job log, now, before any Tang re-run;
   - E5.2 S1 waits for the reference server;
   - for E2.x, accept re-running anchors (about 4.5 h on one A100 for Wang).
5. **Baseline compute.**
   *Decided:*
   - E2.6 first (approved, 7–9 h on one 8-GPU node);
   - E2.7 (about 3 node-days) only after E2.6 is within tolerance;
   - the MEG-XL anchor = an E4.3 measurement run with sidecars and kept checkpoints, registered as the anchor, rather than a second 80 GB, 12–24 h-per-seed run;
   - brainmagick anchors after E4.4's shared-memory failure is fixed.
6. **E2.7 as a registered bench experiment**, with the text-disjoint split defined by PR before any result.
   *Decided:* yes, with no published target, like E2.5.
7. **Statistical defaults for shared protocols.**
   *Decided:* `seeds_min = 3`, α = 0.05, Holm across primary metrics, BH across participants, a verdict only on the preregistered headline, and the DiD required for `better`.
8. **Test-use policy.** Test labels are public, so the ledger is cooperative.
   *Decided:* show counts everywhere, no hard cap, and flag leaderboard entries with more than 5 test evaluations of the submitted config.
9. **Leaderboard location and review.**
   *Decided:* `leaderboard/` in this repo, reviewed like results PRs, rendered separately from `results/README.md`, not before M5.
   *Changed (2026-12-11):* `submissions/<family>/<slug>/`, reviewed like results PRs, shown in a Community results section of `results/README.md` and the site, apart from the measured values.
   *Changed (2026-12-13):* the directory is `results/submissions/<family>/<slug>/`.
10. **`verified` re-runs of outside entries on our GPUs.**
    *Decided:* allowed at low priority, a maintainer approving each, as with other shared-GPU use.
11. **Forks of unlicensed upstreams.**
    *Decided:* `synaptext dev fork` prints a notice and recommends private remotes; `export` ships diffs only; never host such forks under the organization.
12. **Attestation and guards are not a sandbox.** Fork code runs in the same process and can read public test text.
    *Decided:* accept the honest-mistake threat model; show attestation level and test counts; rely on `verified` re-runs for anything on the leaderboard.
13. **Old envs cap what variants can do** (torch 1.9.0+cu111 and 1.12.1+cu113 have no Hopper kernels; the Wang env cannot host modern LMs).
    *Decided:* `cuda_archs` warnings now, port envs with port anchors in M4, no in-place upgrade of measurement envs.
14. **Upkeep when upstream pins or series change.** Hook tables and `upstream_tree` must be refreshed, and forks rebased.
    *Decided:* `synaptext check` fails on a stale `upstream_tree`; `synaptext dev rebase`; compare refuses stale anchors. Pins rarely change.
15. **Scope creep into a framework.**
    *Decided:* the bench defines config in, predictions and attestation out, and the evaluation. It never adds model classes or registries inside the authors' code.
16. **CI budget.**
    *Decided:* add only the 3.8/3.9 import job (about 2 minutes) to GitHub CI; keep GPU, parity and anchor tests on Azure.
17. **Timing of pip packaging.**
    *Decided:* M6, after the dev loop is proven on three families. Until then the checkout plus `scripts/install.sh` is the documented path.

---

## 8. Where a UI fits later

`synaptext ui [--port 8737] [--records DIR]` (M7, Rust):
- serves `127.0.0.1` only, prints a one-time token on stderr, and is reached with `ssh -L 8737:127.0.0.1:8737 server`;
- every page is one CLI `--json` document, served at `/api/v1/<command>` and computed in-process by the same Rust functions; the UI holds no logic of its own;
- `synaptext ui --records ~/project/records` on a laptop shows pulled records.

Pages:
- the zoo, measured values with their controls (`zoo show`);
- protocols (`protocol show`);
- community results by protocol;
- dev status and plans (stages, log tails, GPUs);
- compare (DiD rows, guards, attestation badges, test counts);
- a per-item browser that shows predictions for eeg, noise, zero, shuffled and blind next to the local label and the anchor's prediction (the most useful auditing view);
- `doctor`.

Launching from the UI, if ever, sits behind `--allow-launch`, as `synaptext mcp` does, and goes through `synaptext train` and the same gates. Because a dev run takes everything from its config, which carries the device, the MCP gap that `bench_run` cannot pass `-- --device cuda` does not affect the dev path. The same JSON documents become the MCP tools listed in M6.

---

## Appendix: must-fix items and where they are handled

| Must-fix item | Section |
|---|---|
| Pipeline engine: one card per stage, child `synaptext run <id>`, global `_azure` markers | 3.5 |
| Python 3.8/3.9 imports (`Path \| None` in `synaptext/`); CI must import-test, not `py_compile` | 3.2 (`synaptext_sdk`), 3.10 |
| Past raw outputs unreachable; sidecars from now on | 4 (c), 7.4, 7.5 |
| Measurement path byte-identical; no env-var behaviour; default lineage; dev out of `results/` | 4 |
| New baselines need parameterised runners (`run_e26` → E2.7, `split_rows.json`) | 4 (f), M3 |
| MEG-XL split seed: protected, init seed separate, per-seed manifests, pairing on the same split | 2.2, 3.8, 3.9 |
| Paired statistics for corpus metrics (swap tests) | 3.9 |
| Shallow clones: orphan root commit; never touch pristine clones or Tang's work copy | 3.6, 4.5 |
| Setup coverage: GLIM in `setup.sh`, lock for `inner_speech_eeg_cu128` | M2, M6 |
| Tang outputs per run (measurement too); export per-window scores | 4 (e), 7.4 |
| Laptop scoring: label store, pinned CPU scorer env with parity tests | 2.5, 3.8, M2 |
| CI budget and placement | 3.10, 7.16 |
| Pip packaging: how the wheel finds its files; fresh-machine install test | 6 (M6, packaging) |
| Test reuse: val default, ledger, counts, preregistration, selection disclosure | 3.9 |
| Evaluation path owned by the bench: protected paths, targets from the label store | 3.3, 3.8 |
| Identical controls in both arms, matching the measured run's definitions | 3.3, 3.8 |
| Explicit baseline identity: anchor, drift check, unpaired label, recipe unverified | 3.9 |
| Silent-failure guards: instantiation, key audit, blind pass, TF never in a verdict | 3.8 |
| Compare refusals, seed pairing, `seeds_min` | 3.9 |
| Provenance of every number | 3.8 (record) |
| Statistics per [protocol](../protocol.md) §3 | 3.9 |
| Short time to a first modified-model result; costs stated | 2.1, M1, 7.5 |
| Own and extra data must not leak; local protocols never in a submission | 2.2, 3.8, 5 |
