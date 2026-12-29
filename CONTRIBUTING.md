# Contributing

<!-- description: How to contribute corrections, results, datasets, protocols, methods or code to Synaptext, what checks each kind, and how decisions are made. -->

Thank you for looking. Synaptext runs published brain-to-text decoding methods with the authors' code, and reports
each measured value with its controls. The most useful contributions make a value easier to check, or the toolkit
easier to build on:

- **a correction**: a published value we copied wrongly, a split or a control that is missing, a record that does
  not match its raw output;
- **a result** you measured with the toolkit, packaged with `synaptext submit` ([docs/submit.md](docs/submit.md));
- **a dataset, a protocol or a method** (the paths below);
- **a fix** to the Python code in `synaptext/` or to the `synaptext` command-line tool in `crates/bench-cli/`;
- **documentation**.

If you wrote one of the papers, code bases or datasets used here, [docs/for-authors.md](docs/for-authors.md) is
for you. Everyone taking part follows the [code of conduct](.github/CODE_OF_CONDUCT.md). Who maintains what is in
[docs/maintainers.md](docs/maintainers.md).

## How this repository is maintained

Many changes here are written by AI coding agents, and pull requests written with AI are welcome under the same
rules as any other. Maintainers run the test batch on every pull request: it runs the Python and Rust tests,
`synaptext check` and `synaptext recompute`, including the tests that need a GPU. A pull request is merged only
after the batch passes on its exact head commit. Changes to `results/`, `pipeline/published/` and
`pipeline/experiments.toml` also need a maintainer's approval.

## Contribution paths

| Path | What you provide | What checks it | Who reviews |
|---|---|---|---|
| **Result submission** | The directory `synaptext submit --slug <slug> --out results/submissions/<family>/<slug>` writes ([docs/submit.md](docs/submit.md)), the regenerated pages from `synaptext dashboard`, and the pull request's Submission section | `synaptext check` (every rule of docs/submit.md) and `synaptext dashboard --check`; in the test batch, `synaptext recompute` recomputes the comparison from the per-unit scores | A maintainer of the family. Its tier becomes `verified` only after a maintainer runs it again on the project's own GPUs |
| **New dataset** | `pipeline/datasets/<id>.toml` with its public source, checksums or sizes, licence and host terms ([docs/data.md](docs/data.md)). Data never enters git; for local use nothing needs to be committed (`synaptext data add`) | `synaptext check`; the tests that refuse data and weight files and files over 10 MiB in the tree | A maintainer. A dataset that needs a data-use agreement is not added |
| **New protocol** | `pipeline/protocols/<id>@1.toml` and its split manifest, made with `synaptext protocol new` and `synaptext protocol export` ([docs/protocols-local.md](docs/protocols-local.md)); built-in metrics and controls only | `synaptext check`: it parses, its manifest's sha256 matches, and a merged `@N` file never changes (`pipeline/frozen.toml`); a change is `@N+1` | Two maintainers, after a proposal issue |
| **New metric, control, splitter or template** | A plugin package outside this repository ([docs/plugins.md](docs/plugins.md)) | `synaptext plugins check`, in the plugin's own repository. Making one built-in is a core-code pull request with a new `@1` id | The plugin's author; for a built-in, the toolkit maintainers |
| **New method** | A method card in `pipeline/zoo/<id>/`, the family driver, the pin in `upstream.lock` with the upstream's licence in [docs/third-party.md](docs/third-party.md) and [REUSE.toml](REUSE.toml), numbered patches, and the published values registered before any run ([docs/extending.md](docs/extending.md)). Start with `synaptext method new` | `synaptext method check`, `synaptext check`, the card and licensing tests; the anchor run that marks the card measured is run by maintainers in the test batch | The family's maintainer, and a maintainer for the measured status |
| **Core code** (`crates/`, `synaptext/`, `packaging/sdk/`) | Code and tests, and a line in [CHANGELOG.md](CHANGELOG.md) when it changes what [docs/stability.md](docs/stability.md) lists | The local checks below; the test batch for anything that needs a GPU | The toolkit maintainers. A change to the stable surface needs a proposal first |
| **Documentation** | Text | Vale on the lines you add, and the link tests | Any maintainer |

Every path keeps the evaluation rules ([docs/protocol.md](docs/protocol.md) §3). A pull request is never merged on
the strength of its own checks alone.

## Contributing a method

A method you add is measured the same way as the ones here: the authors' code at a pinned commit, the published
values registered before the run, the controls declared, and the record written by the run.

1. Open an issue with the `run` template: one per method and dataset.
2. Scaffold the method and see what it lacks:

   ```bash
   synaptext method new my_decoder --family reading_eeg --from wang_bart --title "..." --display-name "..." \
       --target ar_eeg/bleu1=0.13 --source "Author et al. 2026, Table 2" --held-out-unit sentence
   synaptext method check my_decoder        # exit 0 once nothing `synaptext measure` needs is missing
   ```

   It writes a method card (`status = "planned"`), a run-module stub, a SPEC section and an experiment entry, and
   target rows only for the values you give.
3. Fill in what `synaptext method check` lists: the run module, the family `setup.sh` step, the upstream pin and licence,
   the env lock, the controls, the tolerance (fixed before the run) and the docs/experiments.md row
   ([docs/extending.md](docs/extending.md), section 2).
4. Open a pull request with the template in [`.github/`](.github/). `synaptext check` and `synaptext dashboard --check` must pass.
   The results PR adds the record that `synaptext measure <id>` writes; records are never edited by hand.

## Issues and pull requests

Issues and pull requests go to [OpenUploading/Synaptext](https://github.com/OpenUploading/Synaptext)
([open an issue](https://github.com/OpenUploading/Synaptext/issues/new/choose)). Questions, ideas and help with your
own data go to [Discussions](https://github.com/OpenUploading/Synaptext/discussions); an issue is for a problem or
a change. `main` takes changes only through pull requests.

1. **Open an issue** with one of the templates: "Bug", "Run" (one method on one dataset), "New method or dataset",
   "Result submission", "Proposal", or "Note from a method's author".
2. **Branch from the latest `main`**, not from an unmerged branch. Name the branch `<area>/<short-description>`,
   for example `reading-eeg/glim-seeds` or `docs/install`.
3. **Open a pull request** and fill in every field of the template; write `N/A — reason` where a field does not
   apply. Values in the description come from runs on the pull request's head commit; published values give their
   source and table or figure.
4. A maintainer runs the test batch on the head commit. The pull request is merged with a merge commit once the
   batch passes on that commit, it has no conflicts, a code owner has approved it, and nothing in it is still
   pending.

## Decisions

- **Ordinary changes** are decided on the pull request, by lazy consensus: a change that a code owner approves and
  no maintainer objects to is merged.
- **Proposals first** for a change to the stable surface ([docs/stability.md](docs/stability.md)), a new protocol, a
  tolerance, or a new family: open an issue with the "Proposal" template, and leave it open for at least 7 days
  before the pull request. Maintainers agree on it in the issue.
- **Reserved to the repository owner:** licences, spending, the list of maintainers, and which values the survey
  cites.

## Response times

These are targets, not promises:
- a first response to an issue or a pull request within 3 working days;
- a result submission reviewed within 7 working days;
- a security report acknowledged within 2 working days ([.github/SECURITY.md](.github/SECURITY.md)).

## Development setup and local checks

You need no GPU and no account to run these. Python (the shared code and its tests):

```bash
uv venv --python 3.10 .venv && uv pip install --python .venv/bin/python -e ".[test]"
```

Rust (the `synaptext` command-line tool) needs a stable toolchain. Before you open a pull request, run:

```bash
cargo fmt --manifest-path crates/bench-cli/Cargo.toml --check
```

```bash
cargo clippy --manifest-path crates/bench-cli/Cargo.toml --all-targets -- -D warnings
```

```bash
cargo test --manifest-path crates/bench-cli/Cargo.toml
```

```bash
.venv/bin/python -m pytest
```

```bash
cargo run --manifest-path crates/bench-cli/Cargo.toml -- check
```

```bash
cargo run --manifest-path crates/bench-cli/Cargo.toml -- dashboard --check
```

Tests that need PyTorch, a GPU or a family environment skip themselves; the test batch runs them. If you have
[Vale](https://vale.sh), `vale sync` and then `vale <files>` checks the wording rules on the files you changed.

## Style

- English everywhere: documents, code, comments and commit messages.
- A measured value is a measured value: the comparison is "published vs measured", and each comparison is within
  tolerance, outside tolerance, or not yet run. Results pages show measured values with their controls only.
- Say what was run and what was not. "Not verified" is a normal section of a pull request here.
- Published values are quoted with their source and table or figure.
- Data, model weights, checkpoints and credentials stay out of git.
- One logical step per commit, with a subject that names the area (`docs:`, `submit:`, `listening MEG:`) and a body
  that says why.

## Licence of contributions

By opening a pull request you agree that your code is offered under the [Apache License 2.0](LICENSE), and your
results, records and documentation under [CC BY 4.0](LICENSES/CC-BY-4.0.txt) (the licence texts are in
[LICENSES/](LICENSES/)). You keep your copyright: contributions come in
under the licence they go out under, and there is no contributor licence agreement. A result submission declares
CC BY 4.0 (the default of `synaptext submit`) or CC0 1.0 in its `submission.toml`; the submission check refuses any
other licence, so every community result can be shared with the bench's results. A patch to upstream code carries the terms
of the code it changes; [docs/third-party.md](docs/third-party.md) lists them, and [REUSE.toml](REUSE.toml) gives the
licence of every file.
