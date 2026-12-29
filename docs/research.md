# Research and applications

<!-- description: Where to start a research or application project: audit your decoder, build on a measured baseline, add a method, and the open problems we measured. -->

This page is for anyone who wants to start a project on top of the bench, for research or for an application: a
student with a decoder or a question about brain-to-text decoding, a lab with recordings of its own, or a team
taking a decoder toward use. Build on a measured baseline, train it on your own data, tune it, compare it against
the controls, and take a model toward use. The bench runs the authors' code on the paper's own data and split,
measures each value with leakage and shortcut controls, and keeps every run as a record. Each path below starts
from that.

Install `synaptext` first ([README, Quick start](../README.md#quick-start)): a clone with `cargo install`, or the
`synaptext` wheel. `synaptext setup core` builds the core Python env with [uv](https://docs.astral.sh/uv/), and
`synaptext doctor` says what this machine has and which experiments it can run. Everything goes under `~/.synaptext` unless `SYNAPTEXT_ROOT` is set.

## Your first dev run (CPU, a few minutes)

The whole dev loop on a laptop, after the quick start and from the same checkout:

1. make a small synthetic EEG dataset and add it;
2. split it into a locked protocol;
3. start a project on an example method;
4. change one knob;
5. train and test both arms;
6. compare them against the anchor and the controls.

The method is `linear_eeg_example`, a band-power + logistic-regression **example baseline, not a published method**.
It fits on CPU, is never measured and never enters `results/` ([design/dev-layer.md](design/dev-layer.md) section 3.14).
The data are generated, never real recordings: two classes of one-second items, one class carrying a 10 Hz rhythm.

<!-- first-run:start; tests/test_first_run.py runs the block below as written -->
```bash
synaptext data example eeg-classes ~/first-run/eeg      # synthetic EEG: 2 participants x 3 runs, two classes
synaptext data add ~/first-run/eeg --name first-eeg --modality eeg --task classes --licence CC0-1.0 --access public
synaptext protocol new --data first-eeg --held-out run --val s1/r2 --test s1/r3   # writes local:first-eeg-run@1
synaptext dev new ~/first-run/project --from linear_eeg_example --protocol local:first-eeg-run@1
C=~/first-run/project/configs/linear_eeg_example_local-first-eeg-run-1.toml
perl -pi -e 's/^\[knobs\].*/[knobs]\nc = 0.01/' "$C"    # the variant: 100x stronger L2 than the anchor's c = 1.0
synaptext dev setup "$C"                                  # the method's view of the protocol
synaptext train "$C" --anchor --run-id anchor             # the anchor: the card's default recipe, 3 seeds, val
synaptext train "$C" --run-id strong-l2                   # the variant on the same seeds, val
synaptext compare ~/first-run/project/records/linear_eeg_example_local-first-eeg-run-1/strong-l2 --split val
synaptext dev prereg "$C" --hypothesis "a 100x stronger L2 changes balanced accuracy" --direction different
synaptext test "$C" --anchor --run anchor                 # each test use is counted in the project's ledger
synaptext test "$C" --run strong-l2
synaptext compare ~/first-run/project/records/linear_eeg_example_local-first-eeg-run-1/strong-l2 --split test
```
<!-- first-run:end -->

`synaptext compare` prints the variant and the anchor per cell: the real EEG (`cls_eeg`) and the two controls,
Gaussian noise (`cls_noise`) and inputs shuffled within participant (`cls_shuffled`). It then gives the outcome of the
protocol's locked rule: a swap test with Holm correction and a difference-in-differences against each control.
With a measured method whose card accepts your data, the same commands run on your own recordings, with `--gpu`
(path 2 below). To audit a decoder on your own recordings and share the result as a submission, without a GPU,
follow [bring-your-data.md](bring-your-data.md).

## Three paths

### 1. Audit your own decoder

For a decoder you already have, in any framework: does it pass the controls the bench runs on its own methods?

```bash
synaptext audit my-decoder.toml                                  # file mode (your predictions) or model mode (your fit_predict)
synaptext audit --record <record.json> --export latex            # the checks table, a Methods paragraph and a BibTeX entry
```

From a notebook, the same audit is one call:

```python
from synaptext.audit import audit
result = audit(fit_predict, X, y, trials=trial)            # the same checks and record as `synaptext audit`
```

`synaptext.audit` is in the `synaptext` Python package, which the wheel installs with the CLI, and which is a clone's
`synaptext/` directory. The v0.1.0 wheel installs no Python package: use a later wheel or a clone
([docs/audit-python.md](audit-python.md#before-you-start)).

- **Needs:** the core env, no GPU (model mode can use one with `--gpu`), and your own data or predictions. Nothing in
  this repository changes.
- **Docs:** the spec, the checks and the examples with known results are in [audit.md](audit.md); the Python API, with a
  five-minute tutorial, is in [audit-python.md](audit-python.md); the export is in
  [audit.md, "For a paper"](audit.md#for-a-paper).

### 2. Build on a measured baseline

For a change to a method the bench has measured: a new encoder, a loss, a decoding scheme, your own recordings or
tuned knobs. The comparison with the unchanged method runs under a locked protocol (split, labels, metrics, controls
and the comparison rule).

`synaptext zoo list` and `synaptext protocol list` show the method cards and the locked protocols to build on.

```bash
synaptext dev new ~/my-project --from wang_bart --fork           # a project, a starter config and a fork of the pinned code
synaptext train <config> --gpu 0 --gpu 1 --gpu 2                 # 3 seeds (and once with --anchor); synaptext compare on val
synaptext dev prereg <config> --hypothesis "..."                 # before the first test use; then synaptext test and synaptext compare
```

- **Needs:** a Linux machine with NVIDIA GPUs (one card per seed), the method's env and its data. The zoo's
  measured cards are `wang_bart` (EEG-To-Text) under the protocol `zuco1-srnrtsr-disjoint@2` (ZuCo 1.0, sentences
  disjoint across tasks) and `libribrain_speech` under `libribrain-speech-ses12@1` (`synaptext zoo list`). For
  `wang_bart`: ZuCo 1.0 is public on OSF (about 30 GB); from a clone, `bash families/reading_eeg/setup.sh env E2.5` (E2.5 is the sentence-disjoint EEG-To-Text experiment),
  `data zuco1` and `prepare E2.5` set up the env, the data and the view ([families/SETUP.md](../families/SETUP.md)).
- **What you get:** `synaptext compare` tests the change against its anchor with the protocol's rule and gives the outcome;
  `synaptext test` counts every use of the test split in the project's ledger. `synaptext dev prereg` records the hypothesis,
  its expected direction, the headline metric, the protocol and the `[compare]` block once, before the first test use;
  `synaptext test` and the ledger check it, and `synaptext compare` reports it.
- **Your own data:** `synaptext data add` describes your recordings as a dataset without copying them
  ([data.md](data.md)), `synaptext protocol new` locks a split of it ([protocols-local.md](protocols-local.md)), and
  `synaptext dev new --protocol local:<name>@<v>` with `synaptext dev setup` builds a card's view of it, for a card
  whose `[data]` section accepts the data ([views.md](views.md)).
- **Tuning:** `synaptext tune` searches a card's knobs on val only, within a space and a trial budget declared before
  the first trial; test stays untouched until the chosen config is preregistered and tested
  ([design/dev-layer.md](design/dev-layer.md), "Tuning").
- **Docs:** [design/dev-layer.md](design/dev-layer.md), with a walk-through in section 2.1 and the run of this sequence on a fresh
  machine in section 6; [compare.md](compare.md) for the comparison rule.

### 3. Add a method

For a published method the bench does not run yet: its card, its run module and its experiment.

```bash
synaptext method new <id> --family <family> [--from <method>]    # scaffold: card, run module, SPEC section, experiment entry
synaptext method check <id>                                      # what `synaptext measure` still needs; exit 0 when nothing
synaptext measure <experiment>                                   # env, data (asks before downloading), run, record
```

- **Needs:** the authors' code at a pinned commit, the method's data, and the hardware its paper used (most methods
  train on a GPU; the bench does not train on a CPU, except light linear fits).
- **Docs:** [extending.md](extending.md), with a worked example that passes `synaptext check`;
  [protocol.md](protocol.md) for the evaluation rules every run follows.

## What the toolkit does, and its state

| To | Use | State on `main` |
|---|---|---|
| Measure a published experiment | `synaptext measure <id>` ([details](../crates/bench-cli/README.md#synaptext-measure-experiment---gpu-n---yes)) | Wired for E1.1–E1.8, E2.1–E2.6, E4.1–E4.3, E9.1, E9.3, E10.1 and E10.2 (experiment ids: `synaptext list` names each; `synaptext doctor` says which this machine can run); a GPU experiment takes `--gpu N`. Run end to end on a fresh machine so far: E1.1, E1.5 and E2.2 |
| See what this machine can run | `synaptext doctor` | Available |
| Read the measured values | [`results/index.csv`](../results/index.csv), [`results/index.json`](../results/index.json), `synaptext report --json` | Available; nothing to run |
| Audit your own decoder | `synaptext audit spec.toml` ([audit.md](audit.md)); for EEG/MEG-to-text, `task = "generation"` checks teacher forcing, the same text with and without the signal, and noise, zero and shuffled-input controls ([Generated text](audit.md#generated-text)); `synaptext audit --example NAME` runs a synthetic example; from a notebook, `synaptext.audit.audit(fit_predict, X, y, trials=...)`, with the wheel installed in the notebook's Python or from a clone ([audit-python.md](audit-python.md#before-you-start)); for a paper, `--export latex` prints a table of the checks, a Methods paragraph and a BibTeX entry ([audit.md](audit.md#for-a-paper)) | Available; needs the core env (`synaptext setup core`). Give prediction files from any framework, or a Python `fit_predict` that the bench runs under each control. Seven synthetic examples with known results are in [`examples/audit/`](../examples/audit/). A fit that needs a GPU asks for it in the spec and passes `synaptext run`'s GPU gates (`--gpu N`) |
| Use it from a coding agent | [AGENTS.md](../AGENTS.md), the skill [`packaging/skills/synaptext/`](../packaging/skills/synaptext/SKILL.md), `synaptext mcp` ([MCP server](../crates/bench-cli/MCP.md)) | Available. Commands print one JSON document with `--json` (all but `run`, `fetch`, `dashboard` and `mcp`) and use fixed exit codes; MCP tools that start or download something are off unless `--allow-launch` is given |
| Add a method, a dataset or a family | `synaptext method new <id> --family <family> [--from <method>]` scaffolds the method; `synaptext method check <id>` lists what `synaptext measure` still needs ([extending.md](extending.md)) | By pull request ([Contributing a method](../CONTRIBUTING.md#contributing-a-method)). A worked example that `synaptext check` accepts is in [`examples/extending/`](../examples/extending/) |
| Train a variant of a measured method and compare it with a same-machine baseline | The development layer ([design/dev-layer.md](design/dev-layer.md)): `synaptext zoo` and `synaptext protocol` show what can be built on; `synaptext dev new`, `synaptext train`, `synaptext test` and `synaptext compare` run the loop | Available for two measured methods: [`pipeline/zoo/wang_bart`](../pipeline/zoo/wang_bart/method.toml) (EEG-To-Text) under the protocol `zuco1-srnrtsr-disjoint@2` (run end to end on a fresh machine on 2026-12-11 under `@1`, which differs only in the unit of the comparison's tests), and [`pipeline/zoo/libribrain_speech`](../pipeline/zoo/libribrain_speech/method.toml) (LibriBrain speech detection) under `libribrain-speech-ses12@1` |

## Toward an application

A model trained with the toolkit comes with its records: the code commit and patches, the environment lock, the
protocol (data, split, labels and metrics), the measured values on val and test with their controls and seed
spread, and how often the test split was used. That is what the bench gives an application to start from: a measured
value with its controls on a named split. It does not say how the model does on other people, sessions, hardware or
settings, or in real time, and it says nothing about whether a model is ready for any use. Those need their own
evaluation, on the data and in the conditions of the application, and the same controls can be run there with
`synaptext audit`.

## Data and access

Every dataset the bench uses has a file in [`pipeline/datasets/`](../pipeline/datasets/) with its source, licence and
any access step, and its family's `SPEC.md` describes it ([`families/`](../families/)). `synaptext list` shows each
dataset and whether it is on this machine; `synaptext fetch <dataset>` downloads it with checksums. Most are public
(OpenNeuro, OSF, Hugging Face). Some differ: the Brain-to-Text '24 and '25 data on Dryad need a Dryad API token
(`DRYAD_TOKEN`), and LibriBrain and DECOMEG are licensed for non-commercial use only (CC BY-NC 4.0). Each file gives
its dataset's licence.

## Open problems from the measurements

Each row is one quantity of the [detail results figure](figures/results-detail.svg): our measured value, and the
controls we ran on the same split, split into those it is separated from and those it is not. "Open" says what the
measurements leave open: what those two lists show, and what the controls run so far do not test. All values are ours,
from the records under [`results/`](../results/); every experiment links to its section of [results/README.md](../results/README.md), where its runs and records are.

<!-- open-problems:start -->
<!-- Generated by `synaptext dashboard` from pipeline/figure.toml and the records under results/; do not edit by hand. -->

A value is *separated* from a control when it is better than the control by more than its margin: twice its seed SD, and at least 0.01 on the metric's 0–1 scale (a single run has no SD, so its margin is 0.01). Where the record tests each participant, chance and the permutation null also need more participants above their own null than no signal would often give (3 of 10 at p < 0.05). This is a screen, not a test; the records hold the tests. A quantity's *reference* is its permutation null when it has one, else chance, and a constant prediction where one was run: the lines below say how many quantities of each experiment are separated from theirs, so an experiment without input controls is not read as one without signal.

- **No quantity separated from every input control it needs (noise, zero, shuffled or timing-only input):** Wang & Ji EEG-To-Text · ZuCo 1.0; Wang & Ji EEG-To-Text · authors' recipe (ZuCo 1.0 + 2.0); Jo et al. · BART and T5 (ZuCo 1.0); Wang & Ji BART · revised ZuCo split; MEG-XL · word retrieval (2 of 2 quantities separated from their reference: permutation null 0.200); MAD · MEG-MASC held-out story.
- **No input control run yet:** Held-out unit: trial vs session vs participant (2 of 6 quantities separated from their reference: chance 0.250; permutation null 0.250).
- **At least one quantity separated from every input control run for it:** GLIM · released checkpoint (1 of 1 quantity separated from its reference: pairing null within a dataset and task 0.086); GLIM · trained from scratch (1 of 1 quantity separated from its reference: pairing null within a dataset and task 0.081); LibriBrain · speech detection (1 of 1 quantity separated from its reference: circular-shift null 0.801; constant prediction 0.869); LibriBrain · phoneme classification (1 of 1 quantity separated from its reference: circular-shift null 0.081; constant prediction 0.103); brainmagick · MEG-MASC segment retrieval (1 of 1 quantity separated from its reference: permutation null 0.0070); brainmagick · Brennan EEG segment retrieval (1 of 1 quantity separated from its reference: permutation null 0.053); Timing-cue control · MEG-XL, SimpleB2T, 2 of 3 quantities (3 of 3 quantities separated from their reference: permutation null 0.020, 0.200); NeuSpeech · MEG-MASC held-out story; Semantic decoder · subject S1 (2 of 2 quantities separated from their reference: permutation null 0.790, 0.966); Semantic decoder · subjects S2 and S3 (2 of 2 quantities separated from their reference: permutation null 0.790); Universal Brain Model (Meta) · EEG typing, Base, 2 of 3 quantities (2 of 3 quantities separated from their reference: pairing null within participant 0.064, 0.066); Universal Brain Model (Meta) · EEG speech, Base (3 of 3 quantities separated from their reference: pairing null within participant 0.500); Verwoert 2022 · sEEG → spectrogram (linear) (2 of 2 quantities separated from their reference: refitted shift null 0.291; pairing null across words 0.444); Angrick 2024 · ECoG → speech synthesis (ALS, 6 words) (1 of 1 quantity separated from its reference: pairing null within session 0.341).

| Experiment | Measured quantity | Measured | Separated from | Not separated from | Open |
|---|---|---:|---|---|---|
| [Held-out unit: trial vs session vs participant](../results/README.md#E1.1) | inner · trial CV (balanced accuracy, higher is better) | 0.222 | — | chance 0.250 | Not yet separated from its chance control. |
| [Held-out unit: trial vs session vs participant](../results/README.md#E1.1) | inner · session held out (balanced accuracy, higher is better) | 0.263 | —; 1 of 10 participants above the permutation null (p < 0.05, each) | chance 0.250 · null 0.250 | Not yet separated from its chance and null controls. |
| [Held-out unit: trial vs session vs participant](../results/README.md#E1.1) | inner · participant held out (balanced accuracy, higher is better) | 0.252 | — | chance 0.250 | Not yet separated from its chance control. |
| [Held-out unit: trial vs session vs participant](../results/README.md#E1.1) | pronounced · trial CV (balanced accuracy, higher is better) | 0.412 | chance 0.250 | — | Separated from its chance control; no noise, zero or shuffled input has been run for it yet. |
| [Held-out unit: trial vs session vs participant](../results/README.md#E1.1) | pronounced · session held out (balanced accuracy, higher is better) | 0.321 | chance 0.250 · null 0.250; 7 of 10 participants above the permutation null (p < 0.05, each) | — | Separated from its chance and null controls; no noise, zero or shuffled input has been run for it yet. |
| [Held-out unit: trial vs session vs participant](../results/README.md#E1.1) | pronounced · participant held out (balanced accuracy, higher is better) | 0.255 | — | chance 0.250 | Not yet separated from its chance control. |
| [GLIM · released checkpoint](../results/README.md#E2.1) | 24-way sentence match after text generation (nway24, higher is better) | 0.101 | chance 0.042 · null 0.086 · noise 0.048 · zero 0.044 · shuffled 0.074 | — | Separated from every control listed here. |
| [GLIM · released checkpoint](../results/README.md#E2.1) | BLEU-1 (MTV) (bleu1_mtv, higher is better) | 0.265 | noise 0.180 · zero 0.171 · shuffled 0.231 | — | Separated from every control listed here. |
| [Wang & Ji EEG-To-Text · ZuCo 1.0](../results/README.md#E2.2) | teacher forcing · BLEU-1, NLTK on subwords (bleu1_nltk_bpe, higher is better) | 0.377 ± 0.0045 | — | noise 0.375 · zero 0.374 · shuffled 0.376 | Not yet separated from its noise, zero and shuffled controls. |
| [Wang & Ji EEG-To-Text · ZuCo 1.0](../results/README.md#E2.2) | generation · BLEU-1, NLTK on subwords (bleu1_nltk_bpe, higher is better) | 0.088 ± 0.011 | — | noise 0.106 · zero 0.080 · shuffled 0.088 | Not yet separated from its noise, zero and shuffled controls. |
| [Wang & Ji EEG-To-Text · authors' recipe (ZuCo 1.0 + 2.0)](../results/README.md#E2.3) | teacher forcing · BLEU-1, NLTK on subwords (bleu1_nltk_bpe, higher is better) | 0.404 ± 0.0015 | — | noise 0.401 · zero 0.403 · shuffled 0.404 | Not yet separated from its noise, zero and shuffled controls. |
| [Jo et al. · BART and T5 (ZuCo 1.0)](../results/README.md#E2.4) | BART · teacher forcing · BLEU-1, NLTK on subwords (bleu1, higher is better) | 0.389 ± 0.0045 | — | noise 0.389 · zero 0.389 · shuffled 0.388 · noise-trained 0.394 | Not yet separated from its noise, zero, shuffled and noise-trained controls. |
| [Jo et al. · BART and T5 (ZuCo 1.0)](../results/README.md#E2.4) | T5 · teacher forcing · BLEU-1, NLTK on subwords (bleu1, higher is better) | 0.436 ± 0.0011 | — | noise 0.433 · zero 0.435 · shuffled 0.435 · noise-trained 0.435 | Not yet separated from its noise, zero, shuffled and noise-trained controls. |
| [Wang & Ji BART · revised ZuCo split](../results/README.md#E2.5) | Wang & Ji BART · teacher forcing · word BLEU-1 · all 1,068 test rows (bleu1, higher is better) | 0.242 ± 0.0036 | — | noise 0.246 · zero 0.240 · shuffled 0.241 | Not yet separated from its noise, zero and shuffled controls. |
| [Wang & Ji BART · revised ZuCo split](../results/README.md#E2.5) | Wang & Ji BART · teacher forcing · word BLEU-1 · 844 test rows, re-scored (bleu1, higher is better) | 0.248 ± 0.012 | — | noise 0.252 · zero 0.246 · shuffled 0.247 | Not yet separated from its noise, zero and shuffled controls. |
| [GLIM · trained from scratch](../results/README.md#E2.6) | 24-way sentence match after text generation (nway24, higher is better) | 0.100 | chance 0.042 · null 0.081 · noise 0.037 · zero 0.047 · shuffled 0.070 | — | Separated from every control listed here. |
| [GLIM · trained from scratch](../results/README.md#E2.6) | BLEU-1 (MTV) (bleu1_mtv, higher is better) | 0.205 | noise 0.136 · zero 0.123 · shuffled 0.180 | — | Separated from every control listed here. |
| [LibriBrain · speech detection](../results/README.md#E4.1) | speech vs silence · F1 (f1_speech, higher is better) | 0.900 ± 0.0009 | chance 0.774 · null 0.801 · constant 0.869 · noise 0.879 · shuffled 0.878 | — | Separated from every control listed here. Zero input was run too and is not listed, because its three seeds have no common value: two models then predict speech for every test window (F1 0.869, the constant prediction's score) and one predicts it for none (F1 0.000). |
| [LibriBrain · phoneme classification](../results/README.md#E4.2) | 39 phonemes · micro-F1 (f1_micro, higher is better) | 0.119 ± 0.0002 | chance 0.044 · null 0.081 · constant 0.103 · noise 0.085 · zero 0.103 · shuffled 0.087 | — | Separated from every control listed here. |
| [MEG-XL · word retrieval](../results/README.md#E4.3) | 100% of training · top-10 of 50 (balanced_top10_accuracy_retrieval50, higher is better) | 0.617 ± 0.0022 | chance 0.200 · null 0.200 · noise 0.200 | timing-only 0.634 | Not yet separated from its timing-only control; separated from its chance, null and noise controls. Each segment's 50 word windows go to the model together, and the samples that neighbouring windows share show when each word began. Trained and tested on a synthetic signal that keeps these overlaps and holds no brain activity (E4.12), MEG-XL scores as high as on MEG at 100% of training. So the score at 100% does not show that the words were decoded from brain activity. The 13% level has not been given this control. MEG-XL's authors described the same timing cue in another joint decoder (arXiv 2609.40359). |
| [MEG-XL · word retrieval](../results/README.md#E4.3) | 13% of training · top-10 of 50 (balanced_top10_accuracy_retrieval50, higher is better) | 0.560 ± 0.013 | chance 0.200 · null 0.200 · noise 0.199 | — | Separated from every control listed here. No timing-only control has been run for it yet. Each segment's 50 word windows go to the model together, and the samples that neighbouring windows share show when each word began. Trained and tested on a synthetic signal that keeps these overlaps and holds no brain activity (E4.12), MEG-XL scores as high as on MEG at 100% of training. So the score at 100% does not show that the words were decoded from brain activity. The 13% level has not been given this control. MEG-XL's authors described the same timing cue in another joint decoder (arXiv 2609.40359). |
| [brainmagick · MEG-MASC segment retrieval](../results/README.md#E4.4) | segment retrieval · top-10 (top10, higher is better) | 0.696 ± 0.0031 | chance 0.0070 · null 0.0070 · noise 0.0074 · zero 0.0070 · shuffled 0.0074 | — | Separated from every control listed here. |
| [brainmagick · Brennan EEG segment retrieval](../results/README.md#E4.6) | segment retrieval · top-10 (top10, higher is better) | 0.244 ± 0.059 | chance 0.053 · null 0.053 · noise 0.055 · zero 0.053 · shuffled 0.055 | — | Separated from every control listed here. |
| [Timing-cue control · MEG-XL, SimpleB2T](../results/README.md#E4.12) | MEG-XL on MEG · top-1 of 50 (balanced_top1_accuracy_retrieval50, higher is better) | 0.169 ± 0.0008 | chance 0.020 · null 0.020 · noise 0.019 | timing-only 0.197 | Not yet separated from its timing-only control; separated from its chance, null and noise controls. Trained and tested on a synthetic signal without brain activity whose neighbouring word windows share samples as in the recording, MEG-XL scores as high as on MEG, and it is at chance when nothing is shared. This does not show what the models trained on MEG use: the timing, brain activity, or both. |
| [Timing-cue control · MEG-XL, SimpleB2T](../results/README.md#E4.12) | SimpleB2T on MEG (CC BY-NC 4.0, non-commercial) · top-10 of 50 (balanced_top10_accuracy_retrieval50, higher is better) | 0.495 ± 0.0069 | chance 0.200 · null 0.200 · noise 0.199 | — | Separated from every control listed here. SimpleB2T reads one word window at a time, so it cannot use the shared samples. It was not trained on synthetic windows, so these controls do not rule out that something in the window other than brain activity carries some or all of its score. |
| [Timing-cue control · MEG-XL, SimpleB2T](../results/README.md#E4.12) | SimpleB2T on MEG (CC BY-NC 4.0, non-commercial) · top-1 of 50 (balanced_top1_accuracy_retrieval50, higher is better) | 0.105 ± 0.0047 | chance 0.020 · null 0.020 · noise 0.020 | — | Separated from every control listed here. SimpleB2T reads one word window at a time, so it cannot use the shared samples. It was not trained on synthetic windows, so these controls do not rule out that something in the window other than brain activity carries some or all of its score. |
| [NeuSpeech · MEG-MASC held-out story](../results/README.md#E4.13) | corpus BLEU-1 (bench scorer) (bleu1_corpus, higher is better) | 0.074 ± 0.011 | random words 0.018 · noise 0.0097 | random sentence 0.075 | Not yet separated from its random sentence control; separated from its random words and noise controls. On noise input the model writes far fewer words than on MEG (brevity penalty 0.01 to 0.27 on noise, 0.84 to 1.00 on MEG), and the noise also hides the sequence length, so the gap to noise does not show that the recorded waveform is used. |
| [MAD · MEG-MASC held-out story](../results/README.md#E4.14) | corpus BLEU-1 (bench scorer) (bleu1_corpus, higher is better) | 0.053 ± 0.0023 | random words 0.011 | random sentence 0.066 · noise 0.052 | Not yet separated from its random sentence and noise controls; separated from its random words control. |
| [Semantic decoder · subject S1](../results/README.md#E5.2) | S1 · BERTScore (bertscore, higher is better) | 0.807 | null 0.790 | — | Separated from its null control; no noise, zero or shuffled input has been run for it yet. |
| [Semantic decoder · subject S1](../results/README.md#E5.2) | S1 · WER (wer, lower is better) | 0.934 | null 0.966 | — | Separated from its null control; no noise, zero or shuffled input has been run for it yet. |
| [Semantic decoder · subject S1](../results/README.md#E5.2) | S1 · BERTScore · models refit on the GPU (bertscore, higher is better) | 0.805 | shuffled 0.791 · substitute 0.790 | — | Separated from every control listed here. |
| [Semantic decoder · subjects S2 and S3](../results/README.md#E5.3) | S2 · BERTScore (bertscore, higher is better) | 0.809 | null 0.790 · shuffled 0.793 · substitute 0.791 | — | Separated from every control listed here. |
| [Semantic decoder · subjects S2 and S3](../results/README.md#E5.3) | S3 · BERTScore (bertscore, higher is better) | 0.811 | null 0.790 · shuffled 0.794 · substitute 0.791 | — | Separated from every control listed here. |
| [Universal Brain Model (Meta) · EEG typing, Base](../results/README.md#E9.1) | AP-FT · sentence held out (balanced accuracy, higher is better) | 0.087 ± 0.0051 | chance 0.034 · null 0.064 · within-sentence null 0.064 · noise 0.037 · zero 0.034 · shuffled-label 0.037 | — | Separated from every control listed here. |
| [Universal Brain Model (Meta) · EEG typing, Base](../results/README.md#E9.1) | linear probe · sentence held out (balanced accuracy, higher is better) | 0.086 ± 0.0017 | chance 0.034 · null 0.066 · within-sentence null 0.067 · noise 0.035 · zero 0.034 | — | Separated from every control listed here. |
| [Universal Brain Model (Meta) · EEG typing, Base](../results/README.md#E9.1) | AP-FT · participant held out · 1 seed (balanced accuracy, higher is better) | 0.046 | — | chance 0.037 · null 0.037 · within-sentence null 0.037 · noise 0.037 · zero 0.037 | Not yet separated from its chance, null, within-sentence null, noise and zero controls. |
| [Universal Brain Model (Meta) · EEG speech, Base](../results/README.md#E9.3) | AP-FT · story's last part held out (retrieval AUC, higher is better) | 0.574 ± 0.021 | chance 0.500 · null 0.500 · within-sentence null 0.507 · noise 0.506 · zero 0.500 · shuffled-label 0.497 | — | Separated from every control listed here. |
| [Universal Brain Model (Meta) · EEG speech, Base](../results/README.md#E9.3) | linear probe · story's last part held out (retrieval AUC, higher is better) | 0.512 ± 0.0001 | chance 0.500 · null 0.500 · within-sentence null 0.501 · noise 0.501 · zero 0.500 | — | Separated from every control listed here. |
| [Universal Brain Model (Meta) · EEG speech, Base](../results/README.md#E9.3) | AP-FT · participant held out · 1 seed (retrieval AUC, higher is better) | 0.543 | chance 0.500 · null 0.500 · noise 0.509 · zero 0.500 | within-sentence null 0.539 | Not yet separated from its within-sentence null control; separated from its chance, null, noise and zero controls. |
| [Verwoert 2022 · sEEG → spectrogram (linear)](../results/README.md#E10.1) | 10 participants · 23-bin spectrogram (Pearson r, higher is better) | 0.694 | null 0.291 · noise 0.0006 · shuffled -0.0007 | — | Separated from every control listed here. Zero input was run too and is not listed: every frame of a test fold then gets the same prediction, for which r is undefined. |
| [Verwoert 2022 · sEEG → spectrogram (linear)](../results/README.md#E10.1) | 995 word segments · own word (Pearson r, higher is better) | 0.677 | null 0.444 | — | Separated from its null control; no noise, zero or shuffled input has been run for it yet. |
| [Angrick 2024 · ECoG → speech synthesis (ALS, 6 words)](../results/README.md#E10.2) | 3 closed-loop sessions · every sample (mel80_r, higher is better) | 0.601 ± 0.0097 | null 0.341 · noise 0.0047 · time-shifted -0.044 | — | Separated from every control listed here. Told which word was spoken, the mean spectrogram of that word's other samples scores 0.702, more than the 0.625 measured on the samples of a word, so this score alone does not show detail beyond which word it was. |
<!-- open-problems:end -->

The table changes when the records do: `synaptext dashboard` writes it, and `synaptext dashboard --check` fails when it is out of
date. To work on a row, start from path 2 when the method is in the zoo, or path 3 when it is not, and give your
change the same controls.
