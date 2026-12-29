# Extensibility: new data, local protocols and plugins

<!-- description: The design record behind local datasets, local protocols, view builders and plugins; the pages of each command describe what was built. -->
<!-- nav: Extensibility (design record) -->

**Who this page is for:** readers who want to know why local datasets, local protocols, view builders and plugins
work as they do. To use them, read [data.md](../data.md), [protocols-local.md](../protocols-local.md),
[views.md](../views.md) and [plugins.md](../plugins.md). To add a method or dataset to the bench itself, read
[extending.md](../extending.md).

**Status.** This page is the design record for extending the toolkit with your own data, written and approved on
2026-12-11 before any of it was built. Its phases X1 to X4 are built: datasets ([data.md](../data.md)), local protocols
with `protocol export` ([protocols-local.md](../protocols-local.md)), the plugin registry ([plugins.md](../plugins.md)) and
view builders ([views.md](../views.md)). Those pages describe the commands as they work; where this page differs, they
are right. Sections 6 and 7 are the build plan as it stood, kept as a record.

**Naming.** The toolkit is Synaptext: the CLI `synaptext`, the Python package `synaptext`, environment variables `SYNAPTEXT_*`. `<workspace>` is the toolkit's workspace (`$SYNAPTEXT_ROOT`).

It extends the development layer ([`dev-layer.md`](dev-layer.md)) and does not change the measurement path (`synaptext run`, `synaptext measure`, `results/`, `pipeline/published/targets.csv`, `synaptext report`).

**Requirement (2026-12-11).** The toolkit must let others keep training and tuning the bench's methods on new data of their own, through one unified path, with strong extensibility. This is for research and for applications alike: build on the baselines, train on your own data, tune, compare against the controls, and take a model toward use. The records and the controls are the same either way; a measured value says nothing about whether a model is ready for any use ([`research.md`](../research.md), "Toward an application").

**Basis.** origin/main `fe45600`. As read at that commit, the dev layer runs only the bench's own protocols:
- `zuco1-srnrtsr-disjoint@1` is the one protocol on main;
- `libribrain-speech-ses12@1` is in flight (the dev layer's first M4 slice);
- `synaptext data import meg-words` is a plan line in M4.

Three pieces describe data today, each in its own way:

| Piece | What it describes | Where |
|---|---|---|
| `pipeline/datasets/<name>.toml` | where a public dataset is downloaded from, and its licence | `synaptext fetch` |
| the protocol and its split manifest | the items a method's native loader builds, with roles and text hashes | `pipeline/protocols/`, `synaptext protocol`, `synaptext check` |
| the `synaptext audit` spec | prediction rows with grouping columns (trial, session, participant, sentence) and a split | `synaptext audit` |

`synaptext method new` writes a method card with no statement of which data the method can read. This design gives one contract that all four use.

---

## 1. The picture

```
  your recordings (BIDS, or the minimal layout)
        │  synaptext data add <dir> --modality … --task …        reader plugin (bids-eeg, bids-meg, bids-ieeg, bids-fmri, minimal)
        ▼
  DATASET  local:<name>   card (dataset.toml) + files manifest (sha256) + item index (items.tsv, no text)
        │                 + label store (labels.jsonl.gz: the text, never leaves the machine)
        │  synaptext data check
        │  synaptext protocol new --data local:<name> --held-out session …     splitter plugin; template by task
        ▼
  PROTOCOL local:<name>-<held>@1   roles per item, leakage-checked by synaptext.audit.split_leakage,
        │                          metrics, controls and compare rule from its template, locked
        │  synaptext dev new --from <method> --protocol local:<name>-<held>@1
        │  synaptext dev setup …   → the card's view builder writes the method's NATIVE view from dataset + protocol
        ▼
  synaptext train / synaptext test / synaptext compare        (unchanged: drivers read protocol.view as today)
        ▼
  dev record with protocol_scope = "local"  → synaptext submit refuses it unless the dataset and protocol are shared
```

The method's own code never learns a new format. Each card names a **view builder**: a function that writes the files the authors' loader already reads, from any dataset of a modality and task the card accepts. That is the one adapter per method. Adding a dataset never needs an adapter per dataset and method pair.

---

## 2. The data contract

### 2.1 `synaptext data add`

```bash
synaptext data add /lab/meg-bids --modality meg --task words --name labmeg [--licence "CC BY 4.0"] [--json] [--dry-run]
synaptext data add /lab/eeg-sentences --modality eeg --task sentences --layout minimal --name labread
```

- **Inputs.** A BIDS directory (reader chosen from `--modality`), or the minimal layout of section 2.3 (`--layout minimal`, or detected when `recordings.tsv` is at the top).
- **Outputs.** `<workspace>/datasets/local/<name>/`, never inside the repository:
  - `dataset.toml`, the card (section 2.2);
  - `files.tsv`, the sha256 and size of every input file; the existing data-manifest gate of `synaptext run` reads this format;
  - `items.tsv`, the item index (section 2.4);
  - `labels.jsonl.gz`, the label store: item id → label text. It is the only file that holds text.
- **The data stays where it is.** The card records the directory it was added from (`root`). The toolkit never copies, moves or uploads a recording.
- **Runs** in the core env. Readers that need heavy libraries (`mne`, `mne-bids`, `nibabel`) use optional extras of the core env, installed with `synaptext setup core --extra nibabel --extra h5py` (MNE is part of the core env). `synaptext data check` reports a reader whose extra is missing (rule `reader_available`). The minimal layout's reader and the item index use the standard library only. CPU only.
- It reads every recording's header, not the signal, except where a check needs samples (section 2.5).
- Like every command: `--json`, no prompt without a TTY, non-zero exit on failure, no site paths ([`protocol.md`](../protocol.md) §5).

Exit codes, as the rest of the CLI: 0 ok, 1 refused (with the failing checks), 2 usage, 3 this machine cannot (a reader's extra is missing). Warnings do not change the exit code ([data.md](../data.md)).

### 2.2 The dataset card

```toml
# <workspace>/datasets/local/labmeg/dataset.toml   (written by synaptext data add; edit the [about] block only)
schema = "synaptext.dataset/1"
id = "local:labmeg"
modality = "meg"                      # eeg | meg | ieeg | ecog | fmri | emg
task = "words"                        # words | sentences | phonemes | speech | classes | stories
scope = "local"                       # local | public (public: pipeline/datasets/<name>.toml has a fetch source)
reader = "bids-meg@1"                 # the reader plugin and its version
root = "/lab/meg-bids"               # where the files are; never copied
files = { manifest = "files.tsv", sha256 = "…", n = 412, bytes = 61203998720 }
items = { index = "items.tsv", sha256 = "…", n = 184233 }
labels = { store = "labels.jsonl.gz", sha256 = "…", text_key = "loose@2" }   # text_key: how the leak key is made

[about]                               # the only part a person writes; synaptext data check requires each field
title = "Lab MEG, five stories, three listeners"
licence = "CC BY 4.0"                 # required; "none" is allowed and blocks sharing (section 3.4)
access = "private"                    # required: public | on-request | private; submit refuses private (section 3.4)
consent_note = "consent covers research use within the lab"   # required when access is not public
source = "internal"
citation = ""

[summary]                             # read from the files; synaptext data check compares it with them
participants = 3
sessions = 15
runs = 45
sampling_hz = [1000.0]                # every distinct rate
channels = { meg_mag = 102, meg_grad = 204, eog = 2, ecg = 1, stim = 1 }
preprocessing = "maxfilter-sss"       # from BIDS *_meg.json, or `none`; MEG without SSS is refused (section 2.5)

[events]                              # events → labels: what an item is
source = "events.tsv"                 # BIDS *_events.tsv; minimal: the recording's events file
item = "trial_type == 'word'"         # which rows are items
label = "value"                       # the column that holds the label text or class
onset = "onset"                       # seconds, recording clock
duration = "duration"                 # optional; a task template may fix a window instead
group_columns = ["story"]             # extra columns kept in the index as grouping columns
```

`[summary]` and the hashes are written by the reader; `synaptext data check` rewrites nothing and reports any difference.

**No identifiers.** Participant, session and run names are taken as the layout gives them. They must be pseudonymised codes (`sub-01`, `p01`); the card holds no names, birth dates or other identifiers, and `synaptext data add` never reads the BIDS `participants.tsv` columns beyond `participant_id`. The card says so in a comment it writes, and `data check` refuses a participant code that contains a space or an `@` (rule `pseudonymised_codes`): a name or an e-mail address, not a code.

### 2.3 The minimal non-BIDS layout

For data not in BIDS. Two files at the top, and the recordings anywhere below:

```
recordings.tsv    participant  session  run  path                          format  sampling_hz
                  p01          s1       r1   raw/p01_s1_r1.fif             fif     1000
                  p01          s1       r2   raw/p01_s1_r2.edf             edf     500
events/<participant>_<session>_<run>.tsv   onset  duration  label  [story]  [any grouping column]
```

`format` is one of the formats MNE reads (fif, edf, bdf, brainvision, eeglab, set, cnt, mff, ctf, kit, nwb) or `npy` (a channels × samples array plus `channels.tsv`). fMRI in this layout is `nii`/`nii.gz` with a `tr_s` column in place of `sampling_hz`.

### 2.4 The item index

One row per item, as a tab-separated file with a header; no text. It is what the protocol splits, what the audit groups by, and what a view builder iterates.

| Column | Meaning |
|---|---|
| `id` | `<dataset>/<participant>/<session>/<run>/<index: 6 digits>`; stable for the same files |
| `participant`, `session`, `run` | from the layout |
| `onset_s`, `duration_s` | from the events; fMRI: in seconds of the run |
| `label_sha256` | sha256 of the label as written |
| `text_key_sha256` | sha256 of the label's text key (`loose@2`: case, punctuation and spacing ignored, in any script; `loose@1`, as `split_audit.loose`, for older indexes); for class labels, of the class |
| grouping columns | `story`, `sentence`, `trial` and the card's `group_columns`, when the events have them |

`synaptext.split_manifest/1` units (`id`, `participant`, `role`, `label_sha256`, `text_key_sha256`) are this index plus a role, so a protocol manifest built from a dataset is the index with roles (section 3.2). The `/1` id form (`<dataset>/<task>/<slot>/<subject>`) stays valid for the bench's protocols; `/2` accepts both forms.

### 2.5 `synaptext data check`

```bash
synaptext data check local:labmeg [--json] [--deep]
```

It re-hashes the files (or only their sizes and times without `--deep`), validates the card against the files and the index, and runs the modality and task rules. Each rule has a stable id, as `synaptext audit` checks have:

| Rule | Refuses |
|---|---|
| `files_match` | a file whose sha256 differs from `files.tsv`, a missing file, a file not listed |
| `card_complete` | an `[about]` without `licence`, `access`, or (access not public) `consent_note` |
| `pseudonymised_codes` | a participant, session or run code with a space or an `@` |
| `recordings_unique` | two recordings with the same participant, session and run codes: item ids are made of them |
| `reader_available` | a reader whose core-env extra is not installed (exit 3) |
| `onsets_inside` | an item whose onset or onset + duration falls outside its recording |
| `labels_present` | an item with an empty or `n/a` label; a label store whose keys differ from the index |
| `text_key_present` | a word, sentence or story label without a letter or digit |
| `sampling_consistent` | a run whose header rate differs from `recordings.tsv` or the BIDS sidecar |
| `meg_sss` | MEG magnetometers of coil type 3022 with `preprocessing = "none"` (raw, not passed through SSS; MEG-XL drops them silently) |
| `fmri_tr` | a run with no TR, or a TR that differs from its JSON sidecar |
| `task_shape` | `words`: one token per label; `sentences`: at least two tokens in some label, or five characters of a script written without spaces; `classes`: at least two classes, each with 10 items |

Warnings (exit 0, the dataset stays usable): label text repeated across participants (expected for reading and listening; it decides which held-out units are leak-free), one participant only (per-participant statistics then have n = 1).

---

## 3. Local protocols

### 3.1 `synaptext protocol new`

```bash
synaptext protocol new --data local:labmeg --held-out session --test ses-5 --val ses-4 \
    [--template words-retrieval@1] [--name labmeg-sessions] [--json] [--dry-run]
synaptext protocol new --data local:labread --held-out sentence --fractions 80,10,10 --seed 0
```

- **The split.** A splitter plugin assigns train, val and test to each item, so that no value of the held-out unit is in two roles. Built in: `participant`, `session`, `run`, `story`, `sentence` and `trial`; explicit lists (`--test ses-5`) or fractions with a seed.
- **The disjointness key.** The template sets it, not a flag:
  - `sentences`: the sentence text key;
  - `words`: the word's identity, when words repeat across items;
  - `stories`: the story;
  - `speech`, `phonemes` and `classes`: none, because the classes repeat by design.
  When a key is set, items are moved or dropped so that no key value is in two roles. Each dropped item is listed by id in the manifest's `excluded`, as `zuco1-srnrtsr-disjoint@1` does. `protocol new` prints which key it used and how many items it dropped, and the protocol records it as `disjoint_on`.
- **The leak check** is `synaptext.audit.split_leakage` on the index with roles, grouped by every grouping column and the text key. Code is shared with `synaptext audit`, not copied. The protocol is refused when the held-out unit or the disjointness key is shared; overlaps in other columns are listed.
- **The template.** Metrics, controls, the null and the compare rule come from a protocol template chosen by task, and cannot be overridden (as `inherits` in Story 2 of the dev layer):

  | Template | Task | Headline metric | Required controls |
  |---|---|---|---|
  | `sentences-generation@1` | sentences | `bleu1.torchmetrics_word@1` (plus WER, ROUGE-1 F) | noise, zero, shuffled |
  | `words-retrieval@1` | words | balanced top-10 of 50 (as in MEG-XL word retrieval, E4.3) | shuffled, noise |
  | `speech-detection@1` | speech | `f1_speech.binary@1`, `bal_acc.macro@1` (as in LibriBrain speech detection, E4.1) | noise, shuffled |
  | `phonemes-classification@1` | phonemes | micro F1 over 39 classes (as in LibriBrain phoneme classification, E4.2), with macro F1 | noise, shuffled |
  | `classes@1` | classes | balanced accuracy | shuffled labels, noise |
  | `stories-semantic@1` | stories (fMRI) | the window metrics of Tang et al.'s semantic decoder (as E5) | shuffled TRs, another story |

  Templates are TOML files under `pipeline/protocols/templates/`, and a plugin can add one (section 4).
- **Output.** `<workspace>/protocols/local/<name>@<v>.toml`, on the user's machine and never in the repository (the id is `local:<name>@<v>`; the file name drops the prefix). It has `scope = "local"`, `datasets = ["local:<dataset>"]`, `template = "<template>"` and `disjoint_on`, and the manifest `<workspace>/protocols/local/splits/<name>@<v>.json` (schema `synaptext.split_manifest/2`), whose sha256 the TOML pins. `synaptext protocol list/show` read them beside the bench's protocols, marked local.
- **Sharing.** `synaptext protocol export local:<name>@<v> --dataset <public dataset>` writes the protocol and its manifest into a checkout, for a PR. Once reviewed and merged, it is a shared protocol with a public id.

### 3.2 What a local protocol holds

```toml
# <workspace>/protocols/local/labmeg-sessions@1.toml   (written by synaptext protocol new; locked)
id = "local:labmeg-sessions@1"
scope = "local"
template = "words-retrieval@1"        # metrics, controls, null, compare: from the template, not overridable
datasets = ["local:labmeg"]
dataset_sha256 = { "local:labmeg" = "<sha256 of dataset.toml + files.tsv + items.tsv>" }
held_out_unit = "session"
disjoint_on = "text"                  # set by the template: text (the word or sentence) | story | none
split = { manifest = "splits/labmeg-sessions@1.json", sha256 = "…", splitter = "session@1" }   # relative to the file
roles = { train = "train", val = "val", test = "test" }
labels = { source = "dataset", key = "id", text = "label" }
view = "{method_view}"                 # filled per method by its view builder (section 3.3)
```

The bench's own protocols keep their form (`scope` defaults to `public`, `view` is a fixed path).

### 3.3 Running a method on it

```bash
synaptext dev new lab-meg --from megxl --protocol local:labmeg-sessions@1
synaptext dev setup configs/megxl_finetune_1xb-50e_labmeg-sessions.toml   # runs the card's view builder (docs/views.md)
synaptext train … ; synaptext test … ; synaptext compare …                                   # unchanged
```

- `synaptext dev new` refuses a card that does not accept the dataset's modality and task (section 4.2, `[data] accepts`), naming what it accepts.
- `synaptext dev setup` runs the card's view builder once per (dataset sha256, protocol sha256, builder version). It writes the native view under `<workspace>/views/<method>/<protocol>/`, with a view manifest of its own (files and sha256). It then checks that the items the native loader builds equal the protocol's items for each role, by id and label sha256: the same attestation as `dev/units.py` gives for ZuCo today.
- The anchor on local data is the card's measurement recipe on the local protocol (no code delta), as in Story 2. Drift against a measured record does not apply (`[drift]` is absent); the comparison rule and the controls do.
- **Keep training.** `[checkpoints] init_from` (a zoo checkpoint or another dev run) and `[data] extra_train = ["local:other"]` work as the dev layer describes. Items of `extra_train` whose `text_key_sha256` is in the protocol's val or test are refused and counted.
- **Tuning** stays on val: `[knobs]` and configs, with test use counted in the ledger. `synaptext tune run tunes/<name>.toml` (X6, docs/design/dev-layer.md §3.9) runs a grid or random search over knobs declared before the first trial, each trial a dev run counted in the ledger, and chooses on val only. The chosen config is trained again at the card's seeds. The test split stays untouched until `synaptext dev prereg` and `synaptext test` on that config.

### 3.4 Records and sharing

- Every dev record gains `protocol_scope` (`public` or `local`) and, for local, the `dataset_sha256` map.
- `synaptext compare` compares only records of the same protocol id and sha256, as today.
- `synaptext submit` refuses a run on a dataset with `access = "private"`.
- Sharing any other local-scope run (planned, not built) needs:
  - the dataset is public (`pipeline/datasets/<name>.toml` with a fetch source, so anyone can rebuild it), or `on-request` with the access route in its card;
  - its licence is not `none`;
  - the protocol was exported (`synaptext protocol export`) and merged by review under a public id.
- The toolkit never copies or uploads data, in `submit` or anywhere else: a submission holds records, the protocol and hashes.
- `synaptext dashboard`, `results/README.md` and the site never read dev records, local or public, as now.

---

## 4. Plugins: one interface per kind

### 4.1 The kinds

| Kind | Interface | Built in today | Discovered as |
|---|---|---|---|
| **reader** | `read(root, card) -> Dataset` (recordings, item index, label store) | new: `bids-eeg`, `bids-meg`, `bids-ieeg`, `bids-fmri`, `minimal` | Python entry point |
| **view builder** | `build(dataset, protocol, out, knobs) -> ViewManifest` | new; the M4 `meg-words` converter becomes `libribrain-h5@1` | named in a card's `[data]`; Python |
| **splitter** | `split(index, held_out, spec, seed) -> roles` | new: section 3.1's six | Python entry point |
| **metric** | a unit function `unit(ref, hyp) -> stats` plus an aggregate from `unit_stats.AGGS`, as a versioned name `<metric>.<impl>@<n>` | `synaptext/unit_stats.py` (`corpus_bleu`, `ratio`, `mean`, `f1_binary`, `balanced_accuracy`) and the scorers of `families/*/dev/score.py` | Python entry point |
| **control** | `apply(inputs, meta, rng) -> inputs`, a versioned name such as `zero@1` | `upstream_shim.apply_variant`, the first M4 slice's `gauss_clip10@1` and `circshift_half@1` | Python entry point in `synaptext_sdk` (method envs, Python ≥ 3.8, stdlib only) |
| **method card / driver** | `pipeline/zoo/<method>/method.toml` + driver module (dev-layer §3.12) | `pipeline/zoo/` | a card directory, from a package or a TOML registry |
| **protocol template** | `pipeline/protocols/templates/<name>@<n>.toml` | new: section 3.1's six | a template file, from a package or a TOML registry |

Each Python interface is one function with a typed signature in `synaptext/plugins/api.py`, and one contract test in `synaptext/plugins/contract.py` that any plugin can run on itself (`synaptext plugins check <name>`):
- a metric's stats are sums, so the swap and block tests stay valid; the contract test checks that the metric over a union of blocks equals the metric over the summed stats;
- a control's output has the input's shape and dtype and differs from it;
- a splitter's roles leave the held-out unit in one role;
- a reader's index passes `synaptext data check`;
- a view builder's native items equal the protocol's items.

### 4.2 What a card adds: `[data]`

```toml
# pipeline/zoo/megxl/method.toml (new section)
[data]
accepts = [{ modality = "meg", task = "words" }, { modality = "meg", task = "sentences" }]
view_builder = "families.listening_meg.dev.views:libribrain_h5"   # module:function, in the method env or core
view_builder_version = 1
needs = { preprocessing = ["maxfilter-sss"], sampling_hz = "any", channels = ["meg_mag", "meg_grad"] }
```

A card without `[data]` runs only on the protocols it lists in `[protocols] allowed`, as today.

### 4.3 Discovery

- **Python.** One entry point group, `synaptext.plugins`. Each entry point returns a `Plugin` object that lists what it contributes by kind, and the directories of its non-Python parts (cards, templates):

  ```toml
  # pyproject.toml of an outside package
  [project.entry-points."synaptext.plugins"]
  mylab = "mylab_synaptext:plugin"
  ```
  Controls run in method envs, which cannot import `synaptext` (Python 3.8). They are discovered through `synaptext_sdk.plugins`, a group with the same shape that the SDK reads.
- **Non-Python parts without a package.** A TOML registry, `synaptext-plugins.toml` in the project, or files in `<workspace>/plugins.d/*.toml`:

  ```toml
  [[card]]
  path = "vendor/mymethod"             # a card directory
  [[template]]
  path = "templates/words-retrieval-k20@1.toml"
  ```
- **Listing.** `synaptext plugins list [--kind …] [--json]` asks the core env (`python -m synaptext.plugins list --json`) and reads the TOML registries. It shows each contribution with its package, version and file sha256, and whether its contract test passed. `synaptext zoo list` and `synaptext protocol list` include plugin cards and local protocols, each marked with where it came from.
- **Identity in records.** A dev record lists every plugin contribution it used, with the distribution name, version and sha256 of its files, beside the fork HEAD and tree it already records.
- **Names.** A plugin name that already exists is refused at discovery, never shadowed. Built-in names have no prefix; outside names take their package's (`mylab:words-k20@1`).

### 4.4 Trust

The dev layer's threat model holds: honest mistakes, not adversarial code. Plugins are code that runs on your machine, as forks are. The bench's own protections stay:
- the protocol locks;
- the ledger;
- scoring in a separate process that never imports variant code;
- the attestation of item ids.

A plugin metric or control may be used in a local protocol's template only. The bench's public protocols name built-in contributions only, so a public comparison never depends on outside code.

---

## 5. One way, not three

| Today | Becomes |
|---|---|
| `synaptext data import meg-words` with `data/import.toml` (M4 plan, dev-layer Story 2; never built) | `synaptext data add <dir> --modality meg --task words`. The LibriBrain H5 conversion moves into the `libribrain-h5@1` view builder of the `libribrain_*` and `megxl` cards. Its two refusals (coil type 3022 without SSS, onsets outside the recording) become `synaptext data check` rules `meg_sss` and `onsets_inside`. |
| Story 2's `protocols/labmeg-sessions@1.toml` with `inherits` and hand-written `split = { kind = "sessions", … }` | `synaptext protocol new --data local:labmeg --held-out session …`, which writes it, with `template` in place of `inherits`. A `synaptext protocol verify` command, planned as the check on an existing protocol with the same leak check, was not built. |
| `pipeline/datasets/<name>.toml` (fetch sources) | Unchanged for downloading. A public dataset gets its card and index the same way (`synaptext data add $SYNAPTEXT_DATA/<dest> --name <name>`), so public and local data share one contract. `scope = "public"` links the card to its fetch file. |
| Split manifest `synaptext.split_manifest/1` | `/2`: the item index plus roles and `excluded`, with either id form. `/1` files stay valid; `synaptext check` reads both. |
| The `synaptext audit` file-mode spec (`[groups]`, `split.csv`) | The item index is an audit split. `synaptext audit --protocol <id> predictions.csv` takes the roles and grouping columns from the protocol, with no `[groups]` or split file to write. The audit's metric names become the metric registry's names, and `--no-text` stays as is. |
| `synaptext method new` (card, run module, SPEC section, experiment entry) | Unchanged for adding a method to the bench. It gains `--accepts <modality>/<task>`, which writes `[data]` and a view-builder stub in the family's `dev/views.py`. |
| Controls in `upstream_shim.apply_variant` and the `libribrain_speech` driver | Registered under their versioned names (`zero@1`, `derange_within_participant@1`, `gauss_clip10@1`, `circshift_half@1`), with the shims calling the registry. The invocations stay byte-identical, which the golden snapshots check. |
| `unit_stats.AGGS` (a closed tuple) | The registry's aggregates. A plugin adds a metric by a unit function on an existing aggregate; a new aggregate needs a PR, because `synaptext compare` relies on its stats being sums. |

---

## 6. Phases

Each phase is usable on its own and is tested with synthetic fixtures. No real recordings go into the repository; the fixtures are generated by a script, as `examples/audit/make_synthetic.py` does.

| Phase | Delivers | Done when |
|---|---|---|
| **X1 Data contract** | The dataset card, item index and label store; `synaptext data add` (minimal layout, BIDS EEG and MEG), `data check`, `data list/show`; the `mne` extra of the core env | A generated BIDS MEG fixture and a minimal-layout EEG fixture are added and checked. Each refusal rule fires on a fixture made to break it. `--json` documents are covered by golden tests. |
| **X2 Local protocols** | `synaptext protocol new` with the six splitters and the template's disjointness key; `protocol export`; templates `sentences-generation@1`, `words-retrieval@1`, `speech-detection@1`; manifest `/2`; `protocol_scope` in dev records; the `synaptext submit` refusal; `synaptext audit --protocol` | A protocol built from each fixture passes `synaptext check`. A leaky hand-edited manifest is refused with the audit's numbers. `synaptext submit` refuses a local run with the reason. |
| **X3 Plugin registry** | `synaptext.plugins` (api, discovery, contract tests); `synaptext_sdk.plugins` for controls; `synaptext plugins list/check`; built-in metrics, controls, splitters and readers moved behind it; `synaptext zoo list` and `synaptext protocol list` mark where each entry came from | `examples/plugin/`, a pip-installable package with one metric, one splitter and one card, shows up in `synaptext plugins list`. Its contract tests pass. A name clash is refused. Every golden snapshot of the measurement path is unchanged. |
| **X4 View builders, first methods** | `[data]` in cards; `synaptext dev new --protocol local:…`; `synaptext dev setup` runs the builder and attests items. Builders `libribrain-h5@1` (for `libribrain_speech`, then `megxl`), which takes over M4's `data import meg-words`, and `zuco-wang-pickle@1` (for `wang_bart`, sentences) | Re-adding one LibriBrain session through `synaptext data add`, building the view and running the anchor gives the same attested item set as E4.1's view of that session (M4's acceptance line, kept). The Wang builder on the minimal EEG fixture trains one smoke epoch. |
| **X5 fMRI and iEEG readers, `stories-semantic@1`** | `bids-fmri`, `bids-ieeg`; the Tang view builder | After M5 (Tang in the dev layer). |
| **X6 Tuning** | `synaptext tune run tunes/<name>.toml`: a grid or random search over knobs on val, declared and locked before the first trial with a `max_trials` budget. Each trial is a dev run with its own record and a ledger line, failed ones included. The best is chosen on val only and retrained at the card's seeds. Test stays untouched until the chosen config is preregistered and tested | A grid of two knobs on the first M1 slice's fixture picks by val and never touches test. |

**Order.** X1 and X2 touch none of the dev layer's open files and can start at once. X3 moves built-ins behind the registry, so it waits for the first M4 slice to merge. X4's `libribrain-h5@1` comes after the first M4 slice and replaces M4's planned `data import meg-words` slice.

---

## 7. Interfaces to agree with the dev layer (first M4 slice)

These are the points where this design meets files that the first M4 slice has open. They are proposed here and are not changed until it agrees.

1. **Protocol keys.** New optional keys on `Protocol` (`crates/bench-cli/src/protocol.rs`): `scope` (default `public`), `template`, `dataset_sha256`, and `split.splitter`. `view` may be `"{method_view}"` for a local protocol. Every existing protocol stays valid unchanged.
2. **Manifest schema.** `synaptext.split_manifest/2`: the `/1` unit fields plus optional `session`, `run` and grouping columns, and either id form. The first M4 slice's LibriBrain manifest (block units, chapter text keys) fits `/1` and needs no change.
3. **Card section.** `[data]` with `accepts`, `view_builder`, `view_builder_version` and `needs`, optional (`zoo.rs` `Card`). `libribrain_speech` has it since the X4 equivalence check passed (docs/views.md §2).
4. **Driver contract.** A driver reads `protocol.view` as it does now. For a local protocol, `synaptext dev setup` fills `view` before the driver runs. So the stage contract of dev-layer §3.12 does not change.
5. **Controls.** The first M4 slice's `gauss_clip10@1` and `circshift_half@1` keep their names and code. X3 only registers them.
6. **Records.** `protocol_scope` and `dataset_sha256` are added by `write_dev_record`; absent means `public`.

---

## 8. Decisions (2026-12-11)

1. **Local protocols live on the user's machine**, under `<workspace>/protocols/local/<name>@<v>.toml`, never in the repository. `synaptext protocol export` writes one into a checkout when a user wants to share it; it becomes a shared protocol by review.
2. **No separate data env.** Readers run in the core env; heavy readers (`nibabel`, `h5py`) are optional extras of it (`synaptext setup core --extra nibabel`), and `synaptext data check` reports a missing one.
3. **Lab data.** Hashes, and a card that never holds participant identifiers: codes are pseudonymised as given. The card has `access` (`public`, `on-request` or `private`) and `consent_note`. The toolkit never copies or uploads data, and `submit` refuses a private dataset with or without `--shared`.
4. **Disjointness by task.** Text-disjointness does not apply to class tasks. The template sets the key (sentence text for sentences, the word's identity for words when items repeat, none for speech detection, phonemes and classes), and `protocol new` says which key it used. As built, `speech-detection@1` and `phonemes-classification@1` also keep stories apart when the dataset has a `story` column: the classes repeat, but a story heard in test is never heard in train (a note from the dev layer's side on this design). The held-out unit is kept apart in every template.
