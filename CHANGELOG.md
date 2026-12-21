# Changelog

Changes to what [docs/stability.md](docs/stability.md) lists as stable: commands and flags, `--json` fields, exit
codes, environment variables, file formats, and the plugin interface. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org):
before 1.0.0, a minor version may change the stable surface, and the change is listed under "Changed". Measured
values are not listed here: they are on the results site and in results/README.md. Each pull request that changes the
stable surface adds its line under "Unreleased".

## [Unreleased]

### Added

- `synaptext stop <job> --json`: one document with the job, the signals sent and `ended_within_grace`.
- macOS binaries of `synaptext` for Apple silicon and Intel (macOS 11 or newer), `synaptext-aarch64-apple-darwin.tar.gz`
  and `synaptext-x86_64-apple-darwin.tar.gz`, each checked on a clean macOS runner before the release is made;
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

### Changed

- `synaptext list`'s text table has a TITLE column (each experiment's display name); `list --json` is unchanged. The
  top-level `--help` lists the user commands first and the maintainer commands in a group of their own, and ends with
  examples; every argument has a description.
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

### Fixed

- With `--json`, a usage error prints the error document on stdout (`ok` false, `exit_code` 2); the message on stderr and
  the exit code are unchanged.
- `synaptext protocol export --json` has `ok`.
- A command whose reader closes its output (`synaptext list | head -1`) stops without a message and exits 141.
- The help of `--json` names the commands that have no document: `run`, `fetch`, `dashboard` and `mcp`.
- `synaptext data add --task sentences` takes sentences written without spaces, such as Chinese, Japanese and Thai.
  The rule `task_shape` refused them as single tokens.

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
