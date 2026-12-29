# Your own recordings as a dataset: `synaptext data`

<!-- description: Describe a directory of your own EEG, MEG, iEEG or fMRI recordings as a checked dataset with synaptext data add, without copying or uploading it. -->
<!-- nav: Your recordings as a dataset -->

`synaptext data add` describes a directory of recordings as a dataset the toolkit can use. `synaptext data check` checks it, and `synaptext data list` and `synaptext data show` read it. [`synaptext protocol new`](protocols-local.md) builds a locked protocol on a dataset, and `synaptext dev new --protocol local:…` trains a method on it ([views.md](views.md)). The design is in [`design/extensibility.md`](design/extensibility.md).

## 1. What it does, and what it never does

- **It reads, and never copies.** The recordings stay where they are. The toolkit writes only under `<workspace>/datasets/local/<name>/`, outside the repository, and never uploads anything.
- **One file holds text.** The label store (`labels.jsonl.gz`) is the only file with label text. The card, the tables and every message hold codes, ids, hashes and counts.
- **Codes, not names.** Participant, session and run codes are kept as given, so they must be pseudonymised codes (`sub-01`, `p01`). The card holds no identifiers, and from a BIDS `participants.tsv` only the file's hash is kept.
- **It runs in the core env** (`synaptext setup core`). MNE, which reads every EEG, MEG and iEEG header, is part of the core env. Two readers need an optional extra of the core env: NIfTI (fMRI) needs `nibabel`, and H5 recordings (LibriBrain's layout, `.hf5` fMRI responses) need `h5py`. Add them with `synaptext setup core --extra nibabel --extra h5py`. A reader that needs a module the env lacks is reported by the rule `reader_available`, with exit 3, and the message names the extra.
- **It reads headers, not samples.** An `npy` recording is opened as a memory map for its shape only.

## 2. Layouts

**BIDS** (`dataset_description.json` at the top). EEG, MEG, iEEG and ECoG (the BIDS `ieeg` datatype), and fMRI (the BIDS `func` datatype, `*_bold.nii[.gz]`).

| Part | How it is used |
|---|---|
| Recordings | `sub-*/[ses-*/]<datatype>/*_<datatype>.<ext>`; for fMRI `sub-*/[ses-*/]func/*_bold.nii[.gz]` |
| Items | rows of the recording's `*_events.tsv` |
| Declared sampling rate | `SamplingFrequency` of the recording's sidecar (or the top-level `task-<task>_<datatype>.json`); for fMRI 1 / `RepetitionTime` |
| iEEG channel types | the recording's `*_channels.tsv` (`ECOG`, `SEEG`, ...), which EDF and BrainVision headers do not carry; `*_electrodes.tsv` is in the files manifest |
| Ids | the participant is `sub-<label>`; the session is `ses-<label>`, or `-` when there is none; the run code is the other entities of the file name (`task-listen_run-01`) |
| Splits | `split-01` is the recording; MNE reads the other splits with it |
| MEGIN (Elekta) files | the crosstalk and fine-calibration files (`*_acq-crosstalk_meg.fif`, `*_acq-calibration_meg.dat`, with no `task` in the name) are in the files manifest and are not recordings |
| SSS | the entity `proc-sss` or `proc-tsss`, or a FIF header with MaxFilter's processing history, marks a recording as passed through SSS |
| Files manifest | every file under the root except `derivatives/`, `sourcedata/`, `code/` and hidden files |

**Minimal** (`recordings.tsv` at the top). For data not in BIDS.

```
recordings.tsv   participant  session  run  path                     format  sampling_hz  [tr_s]  [preprocessing]  [events]
                 p01          s1       r1   raw/p01_s1_r1_raw.fif    fif     1000
                 p01          s1       r2   raw/p01_s1_r2.npy        npy     250
events/<participant>_<session>_<run>.tsv    onset  duration  label  [story]  [sentence]  [any column]
```

The `run` code may be a story's name (an fMRI story is one run), and `events` may point at a Praat TextGrid:

```
recordings.tsv   participant  session  run     path                       format  tr_s  events
                 p01          s1       storya  responses/p01/storya.hf5   h5      2.0   stories/storya.TextGrid
```

- **`path`** may be any format MNE reads, detected from its extension (fif, edf, bdf, gdf, brainvision, eeglab, cnt, mff, ctf, kit), or `npy`: a channels × samples array, with its channel types in `<stem>_channels.tsv` or a top-level `channels.tsv` (column `type`), or `h5` (LibriBrain's serialised layout: a `data` dataset of channels × samples and a `sample_frequency` attribute; channel types as for `npy`; needs the `h5py` module, `reader_available` otherwise).
- **fMRI** (`--modality fmri`). A recording is a 4-d NIfTI (`nifti`: x × y × z × TRs, TR from `pixdim[4]` in its time unit; needs `nibabel`) or a preprocessed response array (`h5` / `.hf5`: a 2-d `data` dataset of TRs × voxels, as the derivatives of ds003020; TR from a `tr_s` or `sample_frequency` attribute, else `tr_s` in `recordings.tsv`; needs `h5py`). Its channels are its voxels (`voxel` in the summary) and its sampling rate is 1 / TR. A response array's `preprocessing` is `derivative` unless given; raw BOLD's is `none`. The toolkit preprocesses no fMRI.
- **iEEG** (`--modality ieeg` or `ecog`). EDF and BrainVision recordings take their channel types from `<stem>_channels.tsv` or a top-level `channels.tsv`, as `npy` does.
- **`events`** is optional and overrides the default events path.
- **The files manifest** lists `recordings.tsv`, each recording and the files read with it (`.vmrk` and `.eeg`, `.fdt`), the channels tables and the events files.

**Tables, in both layouts.** `recordings.tsv`, the events files and the channels tables are tab-separated UTF-8 text with a header row, with or without a byte-order mark at the start. A value may be quoted, as pandas and Python's `csv` module do it: between double quotes, with each double quote in it doubled. A quoted value may hold a tab or a line break, not both. A value that starts with a double quote but is not quoted (`"Yes, she said`) runs on to the next double quote. A file is refused when such a value takes in other rows, or the other cells of its own row, and the message gives the line; an opening quote that takes in nothing else is dropped. A quoted line break in a row with more cells than the header is refused too, and so is a quoted tab in a row with fewer.

**Events, in both layouts.**
- An item is an events row with a numeric `onset`, in seconds on the recording's clock.
- `--item-column trial_type --item-value word` keeps only some rows.
- The label is `--label-column`, else the first of `label`, `word`, `sentence`, `text`, `value` and `trial_type`. A label is missing when its cell is empty or `n/a`, BIDS's mark for a missing value; `none`, `nan` and `na` are labels like any other. In a number or a grouping column these three are missing values too.
- `duration` is optional.
- Grouping columns (`--group`, else `story`, `sentence`, `trial` and `block` where present) go into the index. A value that is not a short code becomes `h:` plus 16 hex digits of its sha256, so that a `sentence` column holding sentences puts no text into the index.
- **Praat TextGrids** (`.TextGrid`, long or short text format, UTF-8 or UTF-16). The items are the intervals of the tier named `word` or `words` (`--label-column` names another tier), with onset `xmin` and duration `xmax - xmin`. Pauses (empty, `sp`, `sil`, `sl`) and `{...}` markers are left out. The grouping column is `story`, taken from the file name up to its first `.` (ds003020 names each TextGrid after its story). A stdlib parser reads them; no Praat library is needed.

## 3. The dataset

```bash
synaptext data add /lab/meg-bids --modality meg --task words --name labmeg \
    --licence "CC-BY-4.0" --access private --consent-note "research use within the lab" \
    --item-column trial_type --item-value word --json
```

`--licence` and `--access` (`public`, `on-request` or `private`) are required. `--consent-note` is required unless the access is public. `--dry-run` reads and checks everything and writes nothing. `--replace` adds a dataset again over one of the same name.

`<workspace>/datasets/local/labmeg/` then holds:

| File | Holds |
|---|---|
| `dataset.toml` | The card: `id` (`local:labmeg`), `modality`, `task`, `scope` (`local`), `reader` (`bids-meg@1`, `minimal@1`), `root`, `text_key`, the sha256 and size of each table, `content_sha256`, and the tables `[about]` (the only part to edit by hand), `[summary]` (participants, sessions, recordings, duration, sampling rates, channel counts by type, preprocessing) and `[events]` (the options the items were read with) |
| `files.tsv` | One row per file: `path bytes mtime algo hash status url`, the format of `synaptext fetch`'s manifests, with sha256 |
| `recordings.tsv` | One row per recording: codes, path, events file, format, declared and header sampling rate, duration, channel counts, preprocessing, the number of coil-type-3022 magnetometers |
| `items.tsv` | The item index, one row per item: `id` (`<name>/<participant>/<session>/<run>/<6-digit index>`), `participant`, `session`, `run`, `onset_s`, `duration_s`, `label_sha256`, `text_key_sha256`, then the grouping columns. No text |
| `labels.jsonl.gz` | `{"id", "label"}` per item: the only file with label text |

- **The text key** is the leak key that protocols keep apart. For words, sentences and stories it is `loose@2`: the sha256 of the label's letters, marks and digits, in any script, after Unicode NFKC and case folding; punctuation, spacing and symbols are ignored. For phonemes, speech and classes it is `label@1`: the sha256 of the class as written.
- **`loose@1`, the older key,** keeps only the letters a–z and digits, with accents dropped. It is the key of the bench's own text-disjoint protocol, whose manifest does not change, and of datasets whose card names it. An English text has the same key under both, also with curly quotes, long dashes or an ellipsis. A text with accented letters does not: `loose@2` keeps `café` apart from `cafe`. `synaptext data check` reads a dataset under the key its card names; `synaptext protocol new` always uses `loose@2`.
- **The same files give the same bytes.** There are no times in the card, and gzip writes no timestamp. So `content_sha256`, over the four tables and `[events]`, names the data, not the moment it was added; editing `[about]` leaves it unchanged.

`synaptext data list --json` lists the datasets; `synaptext data show local:labmeg --json` gives one card.

To try it without recordings of your own, `synaptext data example eeg-classes DIR` writes a synthetic EEG dataset in the minimal layout (generated, never real recordings): two participants, three runs each, 16 one-second items of two classes per run, the first class carrying a 10 Hz rhythm. [Your first dev run](research.md#your-first-dev-run-cpu-a-few-minutes) adds it, splits it and runs the example card `linear_eeg_example` on it.

## 4. The rules

`synaptext data add` runs every rule and writes nothing when a `refuse` rule fails. `synaptext data check <dataset>` runs them on the stored tables. It compares the files by size and time and re-hashes a file whose time changed. `--deep` re-hashes every file, reads every header again and requires the tables to come out the same. Each rule has a stable id; messages give counts and references (`recording 3`, item ids, file paths), never label text.

| Rule | Severity | Fails when |
|---|---|---|
| `files_match` | refuse | a file is missing or changed; a file was added under a BIDS root |
| `tables_match` | refuse | (`check`) a table differs from the card's sha256, or `content_sha256` from the tables |
| `rescan_matches` | refuse | (`check --deep`) reading the files again changes a table, or they no longer read |
| `card_complete` | refuse | `[about]` lacks `licence`, a valid `access`, or (access not public) `consent_note` |
| `pseudonymised_codes` | refuse | a participant, session or run code is not 1–64 letters, digits, `.`, `_`, `+` or `-` (a space or an `@` means a name or an address, not a code) |
| `recordings_unique` | refuse | two recordings have the same participant, session and run codes, so their items would have the same ids; the message gives the recording numbers. Give each recording a run code of its own, and list a recording saved in two formats once (in BIDS, keep one file of it under the datatype folder and move the other to `sourcedata/` or `derivatives/`) |
| `reader_available` | cannot (exit 3) | a reader needs a Python module the env lacks |
| `headers_readable` | refuse | a recording's header cannot be read |
| `events_readable` | refuse | an events file does not read as a table (it is not UTF-8, or a value takes in the rows after it; section 2) or lacks a column asked for, or an item row has no numeric onset |
| `items_present` | refuse | the dataset has no items |
| `labels_present` | refuse | an item's label is empty or `n/a`; the label store and the index differ |
| `text_key_present` | refuse | a label of a words, sentences or stories dataset has no letter or digit (`?!`), so it has no text key; the message names the items |
| `onsets_inside` | refuse | an item starts before 0 or ends after its recording |
| `sampling_consistent` | refuse | a header's sampling rate differs from the one `recordings.tsv` or the sidecar declares (fMRI: its TR from `RepetitionTime` or `tr_s`) |
| `tr_consistent` | refuse | (fMRI) a participant's runs have more than one TR |
| `voxels_consistent` | refuse | (fMRI) a participant's runs have more than one voxel count (one grid, or one mask for derivatives) |
| `meg_sss` | refuse | an MEG recording has coil-type-3022 magnetometers and no SSS (pass it through MaxFilter or `mne.preprocessing.maxwell_filter`, or give `--preprocessing` if that was done) |
| `task_shape` | refuse | `words`: a label has more than one token; `sentences`: every label is a single token (in a script written without spaces, such as Chinese, Japanese or Thai: none is longer than four characters); `phonemes`, `classes`: fewer than two classes, or a class with fewer than 10 items; `speech`: fewer than two classes |
| `events_present` | warn | a recording has no events file |
| `shared_text_keys` | warn | label keys occur for more than one participant (expected for reading and listening; it decides which held-out units are leak-free) |
| `single_participant` | warn | one participant only (per-participant statistics then have n = 1) |

Exit codes: 0 when nothing refused (warnings allowed), 1 refused or an error, 2 a usage error, 3 a reader's module is missing.

## 5. Try it on synthetic data

`examples/datacard/make_synthetic.py` writes small generated datasets (made-up tokens, no corpus text). There is one in each layout, and variants that break one rule each:

```bash
synaptext setup core --extra nibabel --extra h5py                            # the core env, with the fMRI and H5 readers
PY=${SYNAPTEXT_ROOT:-~/.synaptext}/envs/core/bin/python                      # it has MNE; the system Python may not
"$PY" examples/datacard/make_synthetic.py /tmp/syn-eeg                       # minimal layout, EEG, sentences
"$PY" examples/datacard/make_synthetic.py /tmp/syn-meg --layout bids-meg     # BIDS MEG, words (MNE)
"$PY" examples/datacard/make_synthetic.py /tmp/syn-bold --layout bids-fmri   # BIDS fMRI, NIfTI (nibabel)
"$PY" examples/datacard/make_synthetic.py /tmp/syn-hf5 --layout minimal-fmri # .hf5 responses, TextGrids (h5py)
"$PY" examples/datacard/make_synthetic.py /tmp/syn-ieeg --layout bids-ieeg   # BIDS iEEG: ECoG EDF, sEEG BrainVision
synaptext data add /tmp/syn-eeg --modality eeg --task sentences --name syn-eeg \
    --licence none --access private --consent-note "synthetic" --json
synaptext data check syn-eeg --deep --json
```

`tests/test_datacard.py` and `tests/test_datacard_fmri_ieeg.py` run each of these, and each broken variant, through the rules.

From a dataset to a locked protocol, an audit with the bench's controls and a submission, in one block that a test runs as written: [bring-your-data.md](bring-your-data.md).
