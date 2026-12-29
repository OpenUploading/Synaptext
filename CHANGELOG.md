# Changelog

Changes to what [docs/stability.md](docs/stability.md) lists as stable: commands and flags, `--json` fields, exit
codes, environment variables, file formats, and the plugin interface. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org):
before 1.0.0, a minor version may change the stable surface, and the change is listed under "Changed". Measured
values are not listed here: they are on the results site and in results/README.md. Each pull request that changes the
stable surface adds its line under "Unreleased".

## [Unreleased]

### Added

- A run record may name `rescored_from`, the run whose saved outputs it scores again. `synaptext report`, the pages, the
  results site and `results/index.json` show the newer record and count the two as one run (docs/results-schema.md).
- `synaptext stop <job> --json`: one document with the job, the signals sent and `ended_within_grace`.
- macOS binaries of `synaptext` for Apple silicon and Intel (macOS 11 or newer), `synaptext-aarch64-apple-darwin.tar.gz`
  and `synaptext-x86_64-apple-darwin.tar.gz`. Before the release is made, each is run on the macOS runner that builds
  it (the Intel one under Rosetta 2), and the Apple silicon one is also installed and run on a clean macOS runner.
  `scripts/install.sh` installs them on macOS (docs/releasing.md).
- A `dryad` source of a dataset file may name `client_id_env` and `client_secret_env`: `synaptext fetch` then mints a
  fresh Dryad token from an API application's id and secret for every request, so a download that outlasts one token
  (the B2T'24 language models) completes (crates/bench-cli/README.md).
- The wheel installs the `synaptext` Python package into site-packages, so `import synaptext` works in the environment
  it is installed in, and `synaptext.__version__` is the wheel's version (docs/audit-python.md).
- `compare.unit = "text"` in a protocol: the comparison's swap tests toss one coin per reference text, for everyone who
  read it. `zuco1-srnrtsr-disjoint@2`, `sentences-generation@2` and `words-retrieval@2` use it. They are the defaults for
  `wang_bart` and for new local protocols; the first versions stay valid. The result document has `n_texts`, and `note`
  when a protocol counts people who read the same text as independent (docs/compare.md).
- A protocol version may name the split manifest of an earlier version of the same protocol.
- `perm_unit` in an audit spec, and `perm_unit=` in `audit_files()`: which rows the permutation null and the paired tests
  move as one. `perm_within = "none"` permutes over all participants (docs/audit.md, "What is permuted").
- `gpu_args` in an experiment of `pipeline/experiments.toml`: what its script needs for a GPU launch. `synaptext run E2.2
  --gpu 0` now starts E1.6 and E2.1–E2.6 on the card without `-- --device cuda`. `synaptext list --json` has the field.
- A method card's `[protected]` may have `aliases`, the upstream parser's other spellings of a flag. `synaptext check`
  refuses a knob that sets a protected flag or another knob's flag under a second spelling, and a YAML knob that lies
  under or over a protected key path. `synaptext zoo show --json` has `protected.aliases`.
- An audit record's `thresholds` have `perm_unit` and `n_perm_units`; `summary.null` has `unit`, `n_units`, `joint` and
  `arrangements`.
- `synaptext audit --dry-run` reports a `trial` or, for classification, a held-out unit whose column is in neither the
  predictions nor the split (not for generated text, nor with `perm_unit`).
- The wheel carries `CITATION.cff` and the word list that `python -m synaptext.text_free` needs.
- `synaptext submit` refuses an `--out` in a checkout's `results/submissions/` that is not the submission's own
  `<family>/<slug>`, and names `--slug` and `--family`.
- `synaptext dev check` and `synaptext train` warn about a config `description` over 500 characters, which `synaptext
  submit` does not take.

### Changed

- `synaptext audit` permutes and swaps whole units: all windows of a trial, all readers of a sentence, and all seeds of an
  item together. Audits with one row per unit and one seed give the numbers they gave; the others give larger p-values.
- `synaptext audit` gives `incomplete` where it gave an outcome without a basis: a split that does not list the predicted
  items or has no training rows, a control on which `fit_predict` raised, and too few units for any p-value below
  alpha. A prediction on a training item of the split is flagged.
- `synaptext audit` scores each draw of a null against its own chance level when units differ in rows or participants
  lack some of them, and when the score is a mean over folds, so that naming the commonest label is no evidence
  (`summary.null.chance_corrected`). With trials of different length it also tests the score with each trial counted once
  (`summary.null.p_each_unit_once`); with trials that cross the held-out unit or the true candidate it tests both; the
  larger p counts. A trial with several labels moves them together.
- `synaptext audit` refuses input it read wrongly: ranks that are not whole or lie beyond the candidates, rows with too few
  or too many cells, empty labels or groups (in the split file too), labels written in two ways (`1` and `1.0`), a
  different `y_true` for one id in two seeds, two-dimensional output of `fit_predict`, and `n_perm` or `n_refit` too
  small for alpha.
- Two audits with one label in the same second write two records (`<run_id>-2`).
- `synaptext list`'s text table has a TITLE column (each experiment's display name). The top-level `--help` lists the
  user commands first and the maintainer commands in a group of their own, and ends with examples; every argument has a
  description.
- `synaptext compare` gives `inconclusive` (exit 6), not `no_detectable_difference`, when there are too few units or texts
  for any p-value of the headline below alpha.
- `synaptext recompute` takes the comparison's rule from the checkout's protocol file, not from the submission's
  `compare.json`, and does not recompute a submission whose protocol sha256 is not that file's (`status` `error`). It also
  checks the stored `rule`, and a statistic that `compare.json` lacks is a difference (`status` `differs`; docs/submit.md).
- The text key of `synaptext data add` and `synaptext protocol new` is `loose@2`, which keeps the letters, marks and
  digits of every script. `loose@1` kept a–z and 0–9 only, so texts in Chinese or Cyrillic had one key. An English text
  without accented letters has the same key under both. Cards that name `loose@1` and existing manifests stay valid
  (docs/data.md).
- A local split manifest names its key in `text_key`.
- `synaptext data add` and `synaptext data check` refuse a word, sentence or story label without a letter or digit (rule
  `text_key_present`), and `synaptext protocol new` refuses a dataset that has one. Both name the items.
- `synaptext audit`: a `trial` or, for classification, a held-out unit that the spec names in `[groups]` and only the
  split file has is taken from it by `id`, so the null moves whole units. When neither file gives it for every
  predicted row, that is an error. Before, the null moved single rows without saying so. This does not apply to
  generated text or with `perm_unit`. `audit_files()` does it only for a unit named in `groups`.
- `synaptext audit` refuses a tab-separated file with a value that holds both a tab and a line break, also when the
  value is quoted. CSV and JSON Lines files may hold such values.
- `synaptext audit`, generated text: vowel, tone and accent marks count in the reference text that is the unit.
  References in ASCII are grouped as before.
- `python -m synaptext.text_free` checks the keys of a record as well as its values, and finds sentences in scripts
  without spaces and in scripts with vowel signs. A relative `--extra` file is looked up in the current directory
  first.
- The CLI starts Python in UTF-8 mode for `audit`, `data`, `protocol new`, `plugins`, `zoo`, `dev setup`, `compare`,
  `submit` and `recompute`. Code of a plugin that these commands load runs in that mode too.
- `synaptext data add` and `synaptext data check` refuse two recordings with the same participant, session and run
  codes (rule `recordings_unique`): their items had the same ids, so labels were mixed. A dataset already stored with
  such recordings is refused by `data check` too; give each recording a run code of its own and add it again with
  `--replace`.
- `synaptext data add` refuses a table with a value that starts with a double quote and takes in the rows or the cells
  after it (rule `events_readable` for an events file). They were lost without a message. Quoted values read as
  before, but a value may not hold both a tab and a line break. `synaptext data check --deep` refuses a dataset stored
  with lost rows, and says why a file reads differently (docs/data.md).
- `none`, `nan` and `na` are labels in `synaptext data add`; only an empty cell and `n/a` are missing labels. In
  numbers and grouping columns they are still missing values.
- `synaptext dev prereg` refuses a hypothesis over 500 characters, the longest text `synaptext submit` packages. A
  preregistration already written stays valid.
- Dev records no longer hold the name of the machine they ran on (`host`).
- `synaptext check` refuses a submission whose fork or project remote holds a password.
- `synaptext method check --json` gives `ready_to_measure: false` for a card with status `example`; `ok` and the exit
  code are unchanged.
- The MCP tool `synaptext_audit` takes at most 100,000 permutations and 10,000 refits, the limits of the audit itself;
  its schema gave larger ones.
- E4.14 (MAD) is compared with the published BLEU-1 on a corpus BLEU-1, computed as in the notebook that the MAD README
  gives as the source of its torchmetrics result. Before, it was compared on the mean of per-window scores that
  upstream's `evaluation.py` saves. The metric was changed after the runs were scored; results/README.md (E4.14) gives
  the values on both. The target is now `mad-megmasc-story-bleu1-corpus`, was `mad-megmasc-story-bleu1`.

### Fixed

- `synaptext report` does not compare a record's row that holds another metric than the target's `metric_key`, and
  `synaptext check` names it as an error. The old value was shown under the new metric's name.
- With `--json`, a usage error prints the error document on stdout (`ok` false, `exit_code` 2); the message on stderr and
  the exit code are unchanged.
- `synaptext protocol export --json` has `ok`.
- A command whose reader closes its output (`synaptext list | head -1`) stops without a message and exits 141.
- The help of `--json` names the commands that have no document: `run`, `fetch`, `dashboard` and `mcp`.
- `synaptext data add --task sentences` takes sentences written without spaces, such as Chinese, Japanese and Thai.
  The rule `task_shape` refused them as single tokens.
- `synaptext audit`: in a tab-separated table, a value that starts with an unquoted double quote no longer swallows
  the rows after it; it is an error that names the row.
- `synaptext audit`: JSON Lines rows that hold U+2028, U+2029 or U+0085 are read.
- `audit_files()`: a mapping of columns of unequal length is an error. Before, the rows beyond the shortest column
  were left out.
- The audit's spec, tables and records are UTF-8 in every locale.
- `python -m synaptext.text_free` works from an installed wheel, and passes the `--no-text` record of a model-mode
  audit.
- `synaptext audit --export` from an installed wheel has its BibTeX entry.
- `examples/bring_your_data/to_audit.py --entry my_decoder.py:fit_predict` writes a spec that finds the file.
- `synaptext data add` reads tables that start with a byte-order mark, as Excel writes them. A dataset stored from
  such a file may lack its first column. `data check --deep` now reports that for `duration` and `type`, but not for a
  grouping or label column that `data add` chooses itself (such as `trial` or `label`). `data add --replace` stores
  the dataset again with the column.
- `synaptext data check --deep` on a dataset whose folder is gone, and `synaptext data add` on a table that is not
  UTF-8 or on a minimal layout without `recordings.tsv`, give their JSON document with the reason.
- `synaptext data add` on a BIDS MEG dataset leaves out a MEGIN system's `acq-crosstalk` and `acq-calibration` files,
  which are not recordings. The dataset was refused before.
- `synaptext data check` finds a stored path that starts with a double quote.
- A wrong `[[card]]` or `[[template]]` entry in a TOML plugin registry, or a registry that is not UTF-8, is listed
  under `problems` with the file's name. It stopped `synaptext plugins list` and `check` for every plugin.
- A relative `--repo`, `--python`, run directory, `--against`, `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS`,
  `SYNAPTEXT_REPO`, `SYNAPTEXT_PYTHON` or `SYNAPTEXT_PROFILE` file is taken from the directory the command was started
  in, also by the processes it starts.
- `synaptext test --anchor` and `synaptext train --anchor --resume` accept an anchor that another project or a tuned
  config trained, and a continued run keeps the config it was trained with.
- A config's `[compare]` block may change until its first test use; the test and its comparison use the block frozen
  then.
- `synaptext submit` takes a generation audit that ran a noise or zero control. It refused every one before.
- `synaptext submit` leaves the user name and password of an http(s) git remote out of a submission.
- Numbers read from JSON are exactly the ones written, so a config chosen by a random search is no longer refused as
  edited.
- `synaptext dashboard`, `site`, `zoo show`, the time estimate of `measure` and the drift check of the dev layer read
  a run record that holds a bare NaN or Infinity, as `check` and `report` do.
- `synaptext stop` and the MCP task cancel confirm on macOS that a process belongs to the job before they signal it.
  `stop` on a lost job whose process group is alive but cannot be confirmed says so and signals nothing. `synaptext
  status` uses the same check on macOS: a job with processes left that cannot be confirmed shows as `lost`, and a
  running job started by an earlier build, whose record has no start time, shows as `orphaned` or `lost`.
- `synaptext fetch` writes a listed file of zero bytes; it ended in an error.
- `synaptext fetch --dry-run` counts DRYAD_ID with DRYAD_SECRET as set credentials, as the download does.
- The GPU gate of the CLI and of `synaptext/gpu.py` judges each card by its own readings. A card for which nvidia-smi
  gives no memory value no longer refuses the others.
- `synaptext pipeline run` stops its stages when the terminal closes (SIGHUP), except under nohup, and a closed output
  no longer ends the runner while stages run.
- docs/research.md counts the quantities separated from their reference by the rule of its table (E1.1: 2 of 6), and a
  constant prediction stays in the reference beside a permutation null.
- The results pages show the circular-shift null of E4.1 and E4.2, say which zero inputs were run without a value to
  list, how a shuffled input is made in the listening, fMRI and sEEG rows, how the nulls of E10.1 and E10.2 are built,
  and that the Wang & Ji rows use uniform noise.
- `packaging/docker/install.sh runtime` puts uv in `~/.local/bin` when the prefix (default `/usr/local`) is not
  writable, so it works without root as docs/docker.md shows it.
- docs/compare.md states the whole rule of a difference-in-differences: it must also be larger than both arms' seed
  SDs of (real - control). The rule itself is unchanged.
- docs/releasing.md says to clone the tag of the installed release: the v0.1.0 binary cannot read the pipeline files
  of `main`. README, docs/audit-python.md, docs/research.md and the wheel's README say that the v0.1.0 wheel installs
  no Python package.
- `synaptext dev drift` and the drift rows of `synaptext compare` read our record of the latest run, as `report` and
  the pages do: a later re-score of an older run no longer hides a newer run.
  An input-control record of the experiment is not taken for its measurement.
- The time estimate of `synaptext measure` times the run, not the step that scored it again, and adds up the seeds of
  a run that trained them at the same time on separate cards (E4.1).
- The results site gives the wall time of the run, not of the step that scored it again or of the last resume, and
  counts invocations that ran at the same time once (E2.1, E2.3 to E2.6 and E4.14).
- `synaptext check` refuses a full record that scores a smoke run again.
- results/README.md links, under each control table, the records of its values and controls that the heading does not
  link.
- `synaptext protocol new --version` is marked `[experimental]`, as docs/stability.md says of a flag that AGENTS.md does
  not name.
- docs/research.md names the current version of the EEG-To-Text card's protocol, and docs/experiments.md gives the
  values of E10.1 and E10.2.
- The results site's `measured.csv` and `site.json` have every row of the page's tables. The rows of E4.12, E9.1, E9.3
  and E10.1 were missing, and selecting one opened nothing. Both files give what the page calls a row's condition
  (`condition_text`), and E2.5's row is named the difference it is.
- A run's drawer on the results site gives the date the run started, the hardware as the index reads it (none was shown
  for E5.2, E5.3 and E10.2, and one GPU for runs on several), and the family's pin file when the record names no upstream
  code. It no longer links commits that are not in this repository.
- The results site no longer says that every value its charts draw is in a table (docs/site/README.md names those in
  `site.json` only), links the re-score file of a re-scored control line, and says what only some run records have.
  E9.1's and E9.3's participant-held-out rows are marked as one seed. The filters offer every dataset and metric.
- The results site gives the cards of E9.1's and E9.3's runs, and no wall time for a run whose record gives no total but
  the time of the step that wrote it (E4.12). `synaptext measure` does not estimate from such a time either.
- The labels of the results site's listening MEG and EEG chart are no longer cut off, and the page fits a phone's width.
- docs/references.md, docs/references.bib and the results site cite SimpleB2T's paper (E4.12).

## [0.1.0] - 2026-12-15

The first public release.

Upstream method code is fetched from its authors' repositories at the commits pinned in each family's
`upstream.lock`; it is not redistributed. This release holds no patch to an upstream without a licence file
([docs/third-party.md](docs/third-party.md)):
- NeuSpeech/EEG-To-Text (E2.4, E2.5) runs from its pristine clone; `upstream_shim.py` maps its four data paths at run
  time.
- The GPU ridge solver of the semantic decoder, `families/semantic_fmri/ridge_torch.py`, is Synaptext's own file.
- The semantic decoder's other changes to HuthLab/semantic-decoding (E5.2–E5.6) are span edits in
  `families/semantic_fmri/edits/`, which hold none of the upstream's text; `families/semantic_fmri/setup.sh` applies
  them to the fetched code and checks the hash of every passage it changes ([docs/span-edits.md](docs/span-edits.md)).
  `synaptext measure` does not run these experiments yet.
- The attempted-speech patches are not in this release either; no experiment of that family has been run.

### Added

- **Measured experiments.** Published decoders run with the authors' code on the public data their papers used, each with our own controls. Grouped as the results pages group them:
  - **Inner speech · EEG** (8): held-out unit (trial vs session vs participant), below-chance trial-CV null, class-balanced folds, overlapping-window leakage, transfer across conditions, EEGNet vs Riemannian classifier, peripheral channels only, frequency bands.
  - **Reading · EEG → text** (6): GLIM (released checkpoint; trained from scratch), EEG-To-Text (ZuCo 1.0; the authors' recipe), NeuSpeech BART and T5, input controls.
  - **Listening · MEG / EEG** (6): LibriBrain speech detection and phoneme classification, MEG-XL word retrieval, brainmagick segment retrieval on MEG-MASC and on Brennan EEG, the controls of shuffled pairing, held-out participants and set size.
  - **Listening · fMRI → meaning** (5): the semantic decoder for subjects S1, S2 and S3, time-point significance, input controls, imagined speech and movies.
  - **Foundation models** (2): the Universal Brain Model (Base) on EEG typing and EEG speech.
- **Running.**
  - `synaptext measure <experiment>`: from a fresh clone to a measured value. It checks the machine, builds the environment, asks before downloading data, runs, and writes the record.
  - `synaptext doctor`, `check`, `list`, `fetch`, `run`, `status` and `stop`, with resource gates on cores, memory, disk and GPUs.
  - `synaptext pipeline` for multi-stage runs.
- **Auditing.** `synaptext audit` runs the leakage and shortcut controls on any decoder's saved predictions or on a dataset, with seven built-in examples (`--example`).
- **Developing against measured baselines** (docs/design/dev-layer.md).
  - `synaptext zoo` and `protocol` browse the method cards and the locked protocols.
  - `synaptext dev new|check|setup|prereg|drift`, `train`, `test` and `compare`: a variant against its anchor under a locked comparison rule, with a test-use ledger and preregistration.
  - `synaptext tune` searches knobs on validation data only, and every trial is counted.
  - `synaptext submit` packages a tested run or an audit for the community results. `synaptext recompute [DIR...] [--mark]` recomputes each dev submission's comparison from its per-unit scores and checks it against `compare.json`; `--mark` sets the `recomputed` tier, which `synaptext check` accepts for a dev submission.
  - Method cards carry `version` (1 when absent), which `synaptext zoo --json` and `zoo show` give. `pipeline/frozen.toml` and its check in `synaptext check` keep a merged `@N` file under `pipeline/protocols/` unchanged, and a measured card's anchor fields fixed per `version`.
- **Your own data.**
  - `synaptext data add|check|list|show` describe recordings of your own: BIDS or a minimal layout, for EEG, MEG, fMRI and iEEG.
  - `synaptext protocol new|export` builds locked local protocols; `protocol export --json` gives `frozen`, the paths it added to `pipeline/frozen.toml`.
  - `docs/bring-your-data.md`: from your own recordings to a dataset, a locked protocol, an audit with the bench's controls and a submission, on CPU, in one block that `tests/test_bring_your_data.py` runs as written; `examples/bring_your_data/to_audit.py` writes the audit's arrays and spec from a local protocol.
  - Method cards can declare the datasets they accept (`[data]`); `libribrain_speech` accepts MEG speech datasets.
- **Extending.**
  - `synaptext method new` adds a method to the bench.
  - `synaptext plugins` lists external metrics, splitters, controls, protocol templates and cards, and runs their contract tests.
- **Reporting.** `synaptext dashboard` writes results/README.md and the results index; `synaptext site` builds the results site, with a community board (`community.html`: one unranked row per submission and each submission's block with how to cite it), and its documentation pages, with a CLI reference generated from the CLI and a Python API reference (docs/python-api.md), and checks every internal link.
- **For agents.**
  - Every command has `--json` output and documented exit codes (AGENTS.md). A `--json` document lists the deprecated names the command was called with under `deprecations` (`[{old, new, since}]`).
  - `synaptext mcp` serves the commands as MCP tools.
  - There is an agent skill under `packaging/skills/`.
- **Stability.** `docs/stability.md`: what stays stable between releases, how it is versioned, and how a name is retired. Every command and flag has a stability class (stable, experimental, internal, deprecated) in `crates/bench-cli/src/stability.rs`, listed in docs/stability.md; `--help` marks the ones that are not stable `[experimental]` or `[internal]`. docs/stability.md also lists the Python names and the file formats by class.
- **Install.**
  - Static Linux binaries (x86_64, aarch64) with `SHA256SUMS`, and an installer script (docs/releasing.md).
  - A `synaptext` Python wheel that carries the bench's files (x86-64 Linux, manylinux2014), and its sdist, both
    attached to each release and listed in `SHA256SUMS`: `pip install` the attached wheel. PyPI comes in a later
    release.
  - A tag without a suffix publishes a full release, marked latest, only after the fresh-machine check has passed;
    only a tag with a suffix makes a prerelease.
  - CPU and GPU container image specs with the core env (`packaging/docker/`, docs/docker.md), built from one install script, for building locally; no image is published.
- **Older names kept as aliases:** the `bench` binary, `synaptext reproduce` (now `synaptext measure`) and the
  `BENCH_*` environment variables (now `SYNAPTEXT_*`); docs/stability.md says when they go.

[Unreleased]: https://github.com/OpenUploading/Synaptext/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/OpenUploading/Synaptext/releases/tag/v0.1.0
