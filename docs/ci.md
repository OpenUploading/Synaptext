# Continuous integration

<!-- description: What the automated checks run on each pull request, when they run, and which tests run on GPU nodes instead. -->
<!-- nav: Continuous integration -->

The checks that need no GPU run on GitHub Actions ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)).
Tests that need a GPU, a family environment or an upstream clone run on the project's GPU nodes on Azure ML
(`scripts/azure/pytest.sh`), started by a maintainer; contributors do not need access to them.

## When it runs

| Event | Runs |
|---|---|
| Push to `main` (every merge) | yes |
| PR opened, pushed to or reopened, when it is **not a draft** | yes |
| Draft PR marked ready for review | yes |
| Draft PR with the label **`ci`** | yes: adding the label starts a run, and every later push runs again |
| Draft PR without the label | no |
| By hand: `gh workflow run ci --ref <branch>` (option `all`, default true: every job, whatever changed) | yes |

A newer push to the same PR cancels the run still in progress.

## What it runs

| Job | When | Steps |
|---|---|---|
| `changes` | always | Which groups of files changed (`dorny/paths-filter`) |
| `lint` | workflows, `scripts/install.sh`, `scripts/release/**` or `.vale/*.sh` changed | actionlint (with shellcheck on `run:` blocks); shellcheck on the installer, release and Vale scripts |
| `rust` | `crates/**` changed | `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings`, `cargo build --locked`, `cargo test --locked` (capped at 15 minutes) |
| `rust` | `crates`, `pipeline`, `results`, `families`, `docs/experiments.md`, `results/README.md` or `docs/research.md` changed | `synaptext check` and `synaptext dashboard --check` with the binary just built |
| `python` | any `*.py`, `pyproject.toml`, `tests`, `families`, `pipeline` or `results` changed | `pytest -rs` on Python 3.10 with the core env's packages (`pyproject.toml` plus `h5py`, `huggingface_hub<1`, as `scripts/azure/pytest.sh` installs); tests that need torch, a family env, an upstream clone or a GPU skip themselves |
| `quick-start` | `README.md`, `crates`, `synaptext`, `examples/audit`, `pyproject.toml` or `tests/quick_start.sh` changed | The README's quick-start block, run as written in a new HOME on Linux and macOS (`tests/quick_start.sh`: clone, `cargo install`, `synaptext setup core`, `synaptext audit --example`), then a second `synaptext setup core` that must build nothing. The same check runs on Azure ML as `tests/quick_start_azure.sh` |
| `ci-ok` | after the others | Prints the minutes the run used, then fails if any job failed or was cancelled; a skipped job counts as passed |

A change to `ci.yml` itself runs every job. The checks to require on `main` are `ci-ok` and `vale` (below).

The Rust toolchain is pinned (`RUST_TOOLCHAIN` in the workflow, 1.98.1), so a new Rust release cannot turn CI red
overnight. Bump it in a PR together with whatever new clippy findings it brings. Every action is pinned to a
commit SHA, with its version in a comment.

## Prose style (Vale)

[`.github/workflows/vale.yml`](../.github/workflows/vale.yml) runs [Vale](https://vale.sh) 3.29.0 with the project
style in [`.vale/styles/Synaptext`](../.vale/styles/Synaptext) on pull requests, behind the same draft gate as `ci`. It reports
only the lines a PR adds, so older text never blocks a PR and there is no baseline file. Any finding fails the check,
however many there are (`fail_on_error`).

| Rule | Flags |
|---|---|
| `Terms` | `reproduc*`, `replicat*`, `first-hand` and `verdict` in prose |
| `TermsZh` | `复现` |
| `Process` | phrases that name the project's internal roles, people, process or machines, which public text describes neutrally ("the maintainers", "a review decision", "the reference server"); the list is in `.vale/styles/Synaptext/Process.yml` |
| `ClaudeRefs` | a section reference into the maintainers' working-rules file, which is not part of the public release, with or without backticks, in prose, code spans and strings |

[`.vale.ini`](../.vale.ini) sets the scope: Markdown and HTML, and the comments and docstrings of Rust, Python and
JavaScript files. Vale skips code blocks and inline code, so identifiers such as `verdict::owner()` and the
`<owner>/<repo>` lock format pass. Vale reads code comments with tree-sitter grammars, which `.vale.ini` pins by
digest; run `vale sync` once in the repository root to install them. The Views in `.vale/styles/config/views` read
comments and docstrings as Markdown, so code spans in them pass too. Never read: `LICENSE*`, `references.bib` and
`results/**`. Exempt for now:
- `results/README.md` and the README's generated results block, until the generators use the new vocabulary;
- the maintainers' working notes, which are not part of the public release, from `Process` and `ClaudeRefs`, and
  their two wording-rule bullets also from `Terms` and `TermsZh`, since they name the words they ban (`.vale.ini`);
- `tests/fixtures/vale/`, which breaks the rules on purpose.

To quote a title or a license that uses a flagged word, wrap the passage in `<!-- vale Synaptext.Terms = NO -->` and
`<!-- vale Synaptext.Terms = YES -->`.

While Actions cannot run, [`tests/test_vale.py`](../tests/test_vale.py) does the same check, and also lints the
fixtures in `tests/fixtures/vale/`: each line marked `[expect: Rule]` must get exactly that rule, and every other
line none. It needs `vale` on `PATH` or in `$VALE` (without it the test skips) and the synced grammars.
`test_lines_the_branch_adds` takes the added lines from git, compared with `$VALE_BASE` (default `origin/main`). An
Azure ML job runs a snapshot without git history, so pass the lines from the machine that submits it;
`scripts/azure/pytest.sh` installs Vale and syncs the grammars:

```bash
AZ_CLUSTER=a100x8 AZ_PASS=VALE_ADDED VALE_ADDED="$(.vale/added-lines.sh origin/main)" AZ_TIMEOUT=3600 scripts/azure/submit.sh pytest-<name> scripts/azure/pytest.sh
```

The same job installs a pinned Node LTS release (`NODE_VERSION` and its sha256 in `scripts/azure/pytest.sh`) and sets
`$NODE`, so [`tests/test_site.py`](../tests/test_site.py) checks the results site's ES modules with `node --check`
instead of skipping; with `$NODE` set, a missing binary fails the test.

After `synaptext check`, `pytest.sh` runs docs/research.md's "Your first dev run" as written with the CLI it has just built
([`tests/test_first_run.py`](../tests/test_first_run.py), `SYNAPTEXT_BIN` set; the main pytest run skips that test).
It runs in a new HOME and a new workspace whose core env is linked to the job's, under the default `local` profile, and
logs `first run exit N`; a failure fails `pytest.sh`.

## The container images' install steps on Azure ML

`tests/docker_install_azure.sh` runs the steps of `packaging/docker/Dockerfile.cpu` and `packaging/docker/Dockerfile.gpu` on a
node: `packaging/docker/install.sh build` and `runtime`, then `packaging/docker/entrypoint.sh` on an empty workspace, which must pass
`synaptext audit --example honest` twice. The node has no Docker daemon and the account may not build images, so it does
not run `docker build`: the base images and the Dockerfiles' own lines are untested ([docker.md](docker.md)). It runs
alone or as a batch extra step:

```bash
AZ_BATCH_EXTRA=tests/docker_install_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>
```

## The pip wheel on Azure ML

`tests/wheel_install_azure.sh` checks the `synaptext` wheel the way PyPI and an outsider
would use it, without uploading it. It builds a release binary (about 10 minutes), so it is not part of `pytest.sh`.
It runs as a job of its own, or as an extra step of every head in a test batch (`AZ_BATCH_EXTRA`, below):

```bash
AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh wheel-<sha7> tests/wheel_install_azure.sh
AZ_BATCH_EXTRA=tests/wheel_install_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
scripts/azure/logs.sh <job> | grep -E 'wheel|twine|help:|doctor|setup core|audit --example|uv tool|check:'
```

On the node it installs rustup (official servers; in a batch, the batch's shared toolchain). Then it runs
[`scripts/wheel/release_dist.sh`](../scripts/wheel/release_dist.sh), the script the release workflow's `wheel` job
runs, so the files a release publishes are built and checked by the same commands. The script installs the Rust
version it names, the one the release builds with, and uses it for every cargo call. It installs maturin, zig (the
`ziglang` wheel), twine and their dependencies from
[`scripts/wheel/build-tools.txt`](../scripts/wheel/build-tools.txt) with `--require-hashes`, into a venv of its own.
That file is generated on Azure ML by `tests/build_tools_lock_azure.sh`, which also checks the committed file (below).
It builds the wheel with
`scripts/wheel/build.sh` from the job's code snapshot, with `--zig --compatibility manylinux2014 --locked`, so the
wheel is tagged `manylinux_2_17` and installs on any x86-64 Linux with glibc 2.17 or newer. Then it builds the sdist
and checks both:
- `twine check --strict` on the wheel and the sdist;
- [`tests/wheel_metadata.py`](../tests/wheel_metadata.py): the name, Cargo.toml's version, a `py3-none` tag on a
  platform PyPI accepts, the licence (Apache-2.0, with no licence classifier beside the expression), the Markdown
  long description, the URLs, the `synaptext` entry point, the snapshot's COMMIT, and no stage, git, cache or env
  file, under 100 MiB;
- the snapshot's COMMIT is the tree's commit.

The step prints the wheel's name, size, sha256 and the files outside the snapshot.

Then `tests/wheel_install.sh` runs, under `env -i` in a new HOME with no checkout around:
`pip install` into a new venv, `synaptext --help` (its usage line),
`synaptext doctor --json` (the home must be the snapshot, copied under `~/.synaptext/home/`),
`synaptext setup core --json` (the core env in the workspace; the venv's `pip freeze` unchanged),
`synaptext audit --example honest` and `--example planted_leak` (each must give its known result), the honest example
with `--no-text` (its record and the Markdown export, with the BibTeX entry, must pass `python -m synaptext.text_free`),
`uv tool install` of
the same wheel (its linked `synaptext` must find the same copy and copy nothing), and `synaptext check --json` (no errors).
The log ends with `wheel install: ok`, or with the check that failed.

## The install matrix on Azure ML

`tests/install_matrix_azure.sh` installs the wheel and the sdist of the public export in fresh Ubuntu 22.04 and 24.04
root filesystems, with the distro's own Python and with every Python from 3.8 to 3.14 (the range of the wheel's
`requires-python`). It builds the CLI once on the node and three times in each root filesystem, so it is not part of
`pytest.sh`. Its first run took 9 minutes on a node that allows chroot. It runs alone or as a batch extra:

```bash
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh matrix-<sha7> tests/install_matrix_azure.sh
AZ_BATCH_EXTRA=tests/install_matrix_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
scripts/azure/logs.sh <job> | grep -E '^\[matrix\]|install matrix'
```

1. The development repository's exporter (`scripts/release/export_public.sh --check-only`, not part of the public
   release) exports the commit's tree, from `HEAD.tar.gz` when the job has it
   (`AZ_ARCHIVE=1`). `scripts/wheel/build.sh OUT --sdist --zig --compatibility manylinux2014` builds the wheel and the
   sdist from that tree, and the sdist must carry the packaged snapshot.
2. The Ubuntu Base root filesystems come from cdimage.ubuntu.com and are checked against the release's `SHA256SUMS`.
   The node has no Docker daemon, so they are entered with chroot when the node may mount `/proc` and make device
   nodes, and with proot otherwise; the log says which.
3. In each, apt installs ca-certificates, curl, git, build-essential, python3 and python3-venv. Rust stable comes
   from rustup, uv is the node's, and uv installs Python 3.8 to 3.14.
4. One cell per Python and artifact, each in a new HOME under `env -i`:
   - the wheel, with `pip` in a `python -m venv` venv, for every Python, with no Rust on PATH;
   - the sdist, with `pip` for the distro's Python and with `uv pip` for 3.8 to 3.14 (uv builds it once).

   Each cell runs `synaptext --version`, `synaptext doctor --json` (the home must be the packaged snapshot),
   `synaptext setup core --json` and `synaptext audit --example honest --json` (its known result).
5. The README quick start (`tests/quick_start.sh`) runs on a git checkout of the exported tree.

The log has one `[matrix]` line per release and kind, giving each cell's result and Python version. It ends with
`install matrix: ok` or `install matrix: FAILED`.

## A newcomer with the public snapshot

`tests/fresh_user_azure.sh` shows that what we publish works on its own, with no access to the development tree. It
runs as an extra step of every head in a test batch, or as a job of its own:

```bash
AZ_BATCH_EXTRA=tests/fresh_user_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh fresh-user-<sha7> tests/fresh_user_azure.sh
scripts/azure/logs.sh <job> | grep -E '^== |fresh user|export_public'
```

On the node it unpacks the head's `git archive` with its file modes: in a batch, the `heads/<sha>.tar.gz` that the
driver ships; in a job of its own, the `HEAD.tar.gz` of `AZ_ARCHIVE=1`. It never uses the node's copy of the code,
which the upload changes (every file executable, `.gitignore` rewritten). It commits that tree and exports it with
the development repository's exporter (`scripts/release/export_public.sh --check-only`, not part of the public
release), run in that repository. The export applies the exclusions
and runs the name, issue-reference and gitleaks checks; a failed check stops the step. It lists the open items and
does not fail on them (`--allow-open-items`; see "Open items" below). `FRESH_USER_EXPORT_FINDINGS=warn`
(handed to the job with `AZ_PASS="$AZ_PASS_DEFAULT FRESH_USER_EXPORT_FINDINGS"`) logs a failed check with its
findings and goes on with the exported files. It exists only for runs before the export is clean; without it, a
failed check stops the step. It commits the exported tree
as the one commit of a new repository, the stand-in for the public one. Then the exported copy of
[`tests/fresh_user.sh`](../tests/fresh_user.sh) runs under `env -i` in a new HOME. It has only that repository, git,
cargo, maturin and uv, and the package cache. Each stage prints its time:

1. **clone:** the quick start's `git clone` line, as written.
2. **wheel:** `scripts/wheel/build.sh` in the clone, a new venv outside it, and README's wheel block as written
   (`pip install dist/synaptext-*.whl`, `synaptext setup core`, `synaptext audit --example honest`). The `synaptext`
   on PATH must be the venv's, and its repository the clone.
3. **quick start:** the rest of the quick-start block, after its from-source install lines.
4. **first run:** docs/research.md's first-run block.
5. **own data:** docs/bring-your-data.md's block.
6. **submit:** docs/submit.md's "The pull request" steps 1 to 3: the submission copied under `results/submissions/`,
   `synaptext check`, `synaptext dashboard`, then `synaptext dashboard --check`. A regenerated page must name the
   submission.

The log ends with `fresh user: every stage passed`, or with the stage that failed. `tests/test_fresh_user.py` holds
the script to the blocks it runs, on every head.

### Open items

A page can hold a marker for a question a maintainer has not settled yet: a bracket that opens with `To be
confirmed` or with `AUTHORS:`. The exporter's list, which like the exporter stays in the development repository,
names these openings in its `[open-item]` section. The export fails on
each line that holds one, as `<file>:<line>: open item <marker>`, so the snapshot is never committed with an open
item in it. That holds for the release's export, for `scripts/azure/export_check.sh` and for the launch dry run.
`[open-item-allow]` exempts a file or a directory, with its reason; it lists none today. The batch's snapshot step
passes `--allow-open-items`, so a head's tests list the open items without failing on them; the flag works only with
`--check-only`.

## Every family's setup, from the public snapshot

`tests/families_public_azure.sh` runs every family's documented setup entry ([families/SETUP.md](../families/SETUP.md))
from the public snapshot, as a newcomer would. It is an extra step, or a job of its own:

```bash
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=28800 scripts/azure/submit.sh families-public-<sha7> tests/families_public_azure.sh
scripts/azure/logs.sh <job> | grep -E '\[family\]|families public'
```

It makes the public repository as the newcomer's step does, and lists the files of the head's tree that the export
leaves out. It installs the system packages a step would ask a newcomer for (a C compiler, `pkg-config`), and moves
a `/data` link on the node aside for the run. The exported copy of
[`tests/families_public.sh`](../tests/families_public.sh) then clones that repository under `env -i` in a new HOME,
installs the wheel with README's wheel block, and for every family under `families/` that has a SPEC.md:

1. **static:** the family's code must not name a file the export left out; names in its prose are listed.
2. **no setup.sh:** the family is listed with its experiments (none means plan only), and nothing runs.
3. **need** and **env** for each experiment.
4. **data** for each dataset: downloaded when `synaptext fetch <dataset> --dry-run` lists at most
   `FAMILIES_PUBLIC_DATA_MAX_GB` (default 15) GB (for a dataset of URLs, the sizes its card gives), else run without approval (it must stop with exit 4 and its reason)
   and with `--check`.
5. **prepare** for each experiment whose datasets are there, else `prepare --check`.

Each step is `ok`, `not done` (a `--check` step's exit 1), `stopped` (exit 3 or 4 with the reason line the contract
requires), `not covered` (exit 2 with a reason, for an experiment the family's setup.sh does not cover; `synaptext
measure` reports it as not supported) or `FAILED`: any other exit, a stop with no reason, a Python traceback, a left-out file or a development
path (the node's copy of the tree, an absolute `/data/` or `/mnt/` path) in its output. A step that stops on a
missing system package (exit 3) has the packages its `apt-get install` hint names installed, and runs once more. Each step logs a
`[family]` line with its exit, time and change in used disk; the table of every step closes the log. The step
exits 0 only when no step failed.

## semantic_fmri from the public snapshot

`tests/semantic_fmri_public_azure.sh` shows that semantic_fmri (Tang 2023, E5.2–E5.6) can be set up from the public
snapshot, where the changes to HuthLab/semantic-decoding are span edits and the patches are absent
([third-party.md](third-party.md)). It downloads about 65 GB and needs a card, so it runs when that path changes, not
on every head:

```bash
AZ_BATCH_EXTRA=tests/semantic_fmri_public_azure.sh AZ_BATCH_EXTRA_S=10800 AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=14400 scripts/azure/submit.sh semfmri-public-<sha7> tests/semantic_fmri_public_azure.sh
scripts/azure/logs.sh <job> | grep -E 'semantic_fmri public|\[dev\]|\[negative'
```

It exports and commits the snapshot as `tests/fresh_user_azure.sh` does. Then, under `env -i` in a new HOME with the
default workspace, each stage printing its time:

1. **public:** the snapshot holds `edits/series` and every edit file it names, and none of the patches.
2. **negative:** in a clone with `families/semantic_fmri/edits/` removed, `setup.sh env`, `data` and `prepare` each
   exit 3 with the reason and create nothing; their `--check` exits 1.
3. **install:** README's `git clone` and `cargo install` lines, as written.
4. **env, data, prepare:** `setup.sh env E5.3`, `setup.sh data tang2023` (with `SYNAPTEXT_YES=1`) and `setup.sh prepare
   E5.3`: the pinned upstream fetched, the span edits applied, the data checked, the metric tests run.
   `SEMFMRI_PUBLIC_SUBJECTS=S2` (handed to the job with `AZ_PASS`) downloads that subject only, with `download.sh`.
5. **gpu:** `synaptext pipeline run pipeline/pipelines/e53_ridge_test.toml` in the clone: the GPU ridge against
   upstream's numpy ridge, on CPU and on a card.
6. **dev:** the working copy's files must be byte for byte the ones that the development repository's patches and
   `ridge_torch.py` give the pinned commit. `ridge_equiv.py` run on that build must give the same `torch_sha256` for
   every check, on CPU and on a card, as stage 5.

The log ends with `semantic_fmri public: every stage passed`, or with the stage that failed.
`tests/test_semantic_fmri_public.py` holds the script to the files and the stop text it relies on.

## The docs' commands, as written

`tests/docs_commands_azure.sh` checks the commands a newcomer copies from the public docs: README.md, AGENTS.md and
`docs/*.md`. It runs as an extra step, like the newcomer's:

```bash
AZ_BATCH_EXTRA=tests/docs_commands_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh docs-commands-<sha7> tests/docs_commands_azure.sh
scripts/azure/logs.sh <job> | grep -E '^== |^FAIL|docs commands'
```

It makes the public repository as the newcomer's step does (`tests/public_snapshot_azure.sh`; a failed export check
stops it, and `DOCS_COMMANDS_EXPORT_FINDINGS=warn` goes on, only for runs before the export is clean). It clones that
repository into a new HOME and installs `synaptext` from the clone with `cargo install --locked --path
crates/bench-cli`, reusing the head's build directory. Then the exported copy of
[`tests/docs_commands.py`](../tests/docs_commands.py), under `env -i` in that HOME:

1. **Flags.** Every `synaptext` command in a fenced shell block (`bash`, `sh`, `shell`, `console` or no language),
   and every command of AGENTS.md's command table, must name commands and flags that `synaptext ... --help` lists.
2. **Runs.** After `synaptext setup core`, every such block runs as written, in one shell with `set -euo pipefail`,
   in a fixed order: README.md, AGENTS.md, then `docs/` by name. A block with a placeholder (`<id>`, `[--flag]`,
   `a|b`, `...`, `…`, or a metavariable such as `DATASET`) is only flag-checked. The script's `SKIP` list names the
   other blocks it does not run, each with its reason: data, a GPU or a family env, or another step that runs it.

A ```` ```text ```` block is not a command: it is output, or a sketch. Every failure is collected and listed last, after
a `FAIL` prefix, so one run shows every drift. `tests/test_docs_commands.py` checks the parser and that every `SKIP`
entry still names a block, on every head.

## The links of the public pages

`tests/links_azure.sh` checks every link a visitor can follow: the results site and README.md, AGENTS.md,
CONTRIBUTING.md and `docs/` as GitHub shows them. It runs as an extra step, or alone:

```bash
AZ_BATCH_EXTRA=tests/links_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh links-<sha7> tests/links_azure.sh
scripts/azure/logs.sh <job> | grep -E -A400 '^(broken links|dead external|not checked|allowed|stale)|^links:'
```

It makes the public repository as the other steps do (`tests/public_snapshot_azure.sh`;
`LINKS_EXPORT_FINDINGS=warn` goes on past a failed export check) and runs `reuse lint` in it: the licensing step lints
the development tree, so a licence the public tree no longer uses, or a file it leaves unlabelled, shows only here.
Then it builds `synaptext` from the public repository and builds the site as `.github/workflows/pages.yml` does (`synaptext dashboard --check`, then `synaptext site`). Then the exported copy of
[`tests/links.py`](../tests/links.py):

1. **Inside.** A link within the site or the repository must reach a file, and its `#anchor` a heading or id of that
   page (GitHub's anchors for Markdown). A site link may not start at the host's root: GitHub Pages serves the site
   under the repository's name.
2. **This repository.** A link to the repository on GitHub (blob, tree, raw) must name a file the public snapshot
   keeps, at a ref the public repository will have (`main`, a release tag, or its own commit); an issue, pull request
   or commit of the private repository fails. Links to the site's own GitHub Pages address are checked as site
   links. The repository's other pages (its root, the tracker, releases) are listed, not fetched, while it is private.
3. **Outside.** Every other address is fetched, one request at a time per host and at most one a second: HEAD, then
   GET, with three retries on a timeout, a lost connection, 429 or a 5xx answer. A `doi.org` address is looked up in
   the DOI registry, since many publishers answer a script with 403 whatever the page. A dead address fails unless the
   script's `ALLOWED` list names it with its reason. `LINKS_ARGS=--offline` (passed with `AZ_PASS`) skips this step.

`tests/test_links.py` checks the parser, the resolution and the retries without the network, on every head.

## The dependency audit on Azure ML

`tests/deps_audit_azure.sh` audits what a user installs, on the public snapshot. It runs as an extra step of every head
in a test batch, or as a job of its own:

```bash
AZ_BATCH_EXTRA=tests/deps_audit_azure.sh AZ_BATCH_FULL_LOG=1 AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
AZ_ARCHIVE=1 AZ_CLUSTER=a100x8 AZ_TIMEOUT=3600 scripts/azure/submit.sh deps-audit-<sha7> tests/deps_audit_azure.sh
scripts/azure/logs.sh <job> | grep -E '^deps-audit|deps audit|== '
```

It makes the public repository as the newcomer's step does (`tests/public_snapshot_azure.sh`). That export's own
findings are the newcomer step's to report, so here they are logged and the audit goes on. On the exported files:
- the Rust crate and its `Cargo.lock`: `cargo audit`, and `cargo deny check` with
  [`crates/bench-cli/deny.toml`](../crates/bench-cli/deny.toml) (advisories, the licences allowed, bans, sources);
- Python: `pip-audit` on the core env as `synaptext setup core` resolves it from `pyproject.toml` that day, on the
  Python it uses (`CORE_PYTHON`) with every extra included, and on the wheel's declared dependencies
  (`packaging/synaptext/pyproject.toml`: none at run time; maturin to build). The core env on `pyproject.toml`'s
  oldest Python is audited too and listed, without failing the step ([third-party.md](third-party.md), "Known
  advisories");
- licences: one line per crate and per Python distribution, and their counts. A copyleft licence, or none stated, is
  a finding unless [third-party.md](third-party.md) names the package; so is a vendored directory it does not name.

The tools are built or installed at pinned versions. The log ends with a summary: each check's exit, the advisory ids
each named, and the licence findings. The step exits 1 when any check has a finding. The method families' own envs
run the authors' code and are not distributed: `pip-audit` runs over each lock in `families/*/lock/` (a lock that a
method card pins by sha256 is marked so) and the summary lists its advisories, without failing the step.

## The workflows on Azure ML

`tests/workflow_lint_azure.sh` checks the workflow files in the test batch, so a broken workflow is caught before it
runs on GitHub:

```bash
AZ_BATCH_EXTRA=tests/workflow_lint_azure.sh AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh <head>...
scripts/azure/logs.sh <job> | grep -E 'workflow lint|^(ok|FAIL) '
```

It runs four checks:
- `actionlint` at the version and sha256 that `ci.yml` pins, with shellcheck on the `run:` blocks;
- `zizmor` (pinned, `--offline`), which reports insecure workflow patterns;
- the publishing rules of [`release.yml`](../.github/workflows/release.yml), read from its YAML:
  - no permission at the top, and each job states its own;
  - every `uses:` is pinned by a full commit sha;
  - `id-token: write` and an environment are set only in the `pypi` job, and there is no TestPyPI job;
  - `pypi` runs only for a tag without a pre-release suffix, in the `pypi` environment, after the fresh-machine
    check, the full release and the environment check;
  - the full release is made only for a tag without a suffix, only after the fresh-machine check, and the job
    fails rather than replace an existing release's files;
  - prereleases are made only for a tag with a suffix, and no job edits a release;
  - every job below one that runs past skipped jobs (`always()` or `!cancelled()` in its `if`) says `!cancelled()`
    and names each need's result. Otherwise GitHub's implicit `success()`, which also looks further up the chain,
    would skip it: on a final tag, `prerelease` is skipped above `release` and `pypi`;
  - the public release notes the `dist` job writes say nothing about the development repository or its private
    state;
- no `run:` block of any workflow calls `cargo <subcommand> --version` (or `-V`). Cargo hands the flag to the
  subcommand, which may refuse it (cargo-zigbuild's `zigbuild` does) and fail the step; the probe is the tool's own
  binary, `cargo-zigbuild --version`. The check first runs on small workflows of its own: it must find
  `cargo zigbuild --version` and `cargo deny -V`, and pass `cargo --version`, `cargo -V`, `cargo-zigbuild --version`
  and a commented-out probe.

`release.yml` must pass the first three: it is the workflow that publishes. The other workflows' findings there are
listed without failing the step. The fourth fails the step in any workflow.

## The release's build tools, pinned by hash

The Python tools that build a release (maturin, ziglang, twine and cargo-zigbuild) are listed in
[`scripts/wheel/build-tools.in`](../scripts/wheel/build-tools.in). Every one of them, and every dependency, is pinned
by sha256 in [`scripts/wheel/build-tools.txt`](../scripts/wheel/build-tools.txt), which both the release workflow and
the batch install with `--require-hashes`. The `.txt` is generated on Azure ML, never on a maintainer's machine:

```bash
AZ_CLUSTER=a100x8-lp AZ_TIMEOUT=1800 scripts/azure/submit.sh build-tools-lock-<sha7> tests/build_tools_lock_azure.sh
scripts/azure/logs.sh <job> 1000000 | sed -n '/\[build-tools-begin\]/,/\[build-tools-end\]/p' | sed '1d;$d' > scripts/wheel/build-tools.txt
```

`uv pip compile --universal --generate-hashes` (uv pinned) resolves the file once for pip on GitHub's runner and for
uv on Azure. The same step, as a batch extra (`AZ_BATCH_EXTRA=tests/build_tools_lock_azure.sh`), checks the committed
file:
- every pin of the `.in` is in it;
- it installs with `--require-hashes` under both uv and pip;
- the installed tools run.

Its difference from a fresh compile is printed without failing the step: a dependency's new release does not make the
committed hashes wrong.

## Several PR heads in one Azure ML job

A PR's exact-head test takes a whole node for a few minutes, and PR tests run on the dedicated cluster `a100x8`,
which has one node: jobs there wait for each other. When more than one PR is ready, test their heads in one job:

```bash
AZ_CLUSTER=a100x8 scripts/azure/submit_batch.sh 291 285 "$(git rev-parse HEAD)" [-- pytest args]
scripts/azure/logs.sh <job> | grep -E '^\[batch\]|^\[[0-9a-f]{7}\] [a-z. ]+ exit '
```

A head is a PR number (resolved with `gh pr view`) or a commit; each must be on a branch of origin. Every head gets
its own `VALE_ADDED` (the lines it adds since its merge base with origin/main), so no `AZ_PASS` is needed.
`AZ_DRY_RUN=1` stages everything and prints the job file without calling `az`. On the node,
`scripts/azure/pytest_batch.sh` runs each head's own `pytest.sh`, unchanged, in a workspace of its own, up to
`AZ_BATCH_JOBS` (default 3) at a time.

Reading the log: every line about a head starts with `[<sha7>]`. When a head ends, its log follows (only the summary
and the test counts when it passed, all of it when it failed), then `[<sha7>] pytest exit N`, `bench check exit N`,
`cargo test exit N` and `pytest.sh exit N` (124: it hit `AZ_BATCH_HEAD_S`, default 1800 s; `-`: the step never
ran). The `[batch]` table at the end has one row per head; a head passed only when its row says `ok`. The job exits
1 when any head failed, after running all of them.

Extra steps: `AZ_BATCH_EXTRA` names step scripts of the head's own tree, space-separated, that run
after each head's `pytest.sh` in the same workspace, each capped by `AZ_BATCH_EXTRA_S` (default 3600 s). A step runs
with `SYNAPTEXT_ROOT` set to its head's root and must find `env.sh` from its own path, as `pytest.sh` does
(`source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/env.sh"` for a script under `tests/`), never from an
inherited root: that one is the node's, and its checkout is the batch driver's. Each logs
`[<sha7>] extra <name> exit N` after its last 40 lines (all of them with `AZ_BATCH_FULL_LOG=1`), its result is added
to the table's last column, and a head passes only when every extra step exits 0. The job's default time limit grows
by `AZ_BATCH_EXTRA_S` a round for each step. Unset, the batch runs as before.

## Tests the batch skips, and where they run

The batch runs each head's `scripts/azure/pytest.sh` in the core env, without a card, a family env or an upstream
clone. These tests skip in its main `pytest` pass and run elsewhere:

| Tests | Need | Where they run |
|---|---|---|
| `tests/test_first_run.py`, `tests/test_bring_your_data.py` | `SYNAPTEXT_BIN` | `pytest.sh`'s second pass, with the CLI the head builds |
| `tests/test_audit_api.py::test_audit_api_end_to_end` | `SYNAPTEXT_BIN`, `SYNAPTEXT_AUDIT_E2E=1` | `pytest.sh`'s second pass (about 10 s); also `tests/audit_python_azure.sh` |
| `crates/bench-cli/tests/audit_cli.rs` | a Python with the core env's packages | `cargo test` in `pytest.sh`, which sets `SYNAPTEXT_AUDIT_E2E=1`: without a core env the test fails instead of passing unrun |
| `tests/test_semantic_fmri_ridge_gpu.py` | the tang2023 env, the pristine upstream clone; the CUDA test also a card in `SEMDEC_TEST_GPU` | Stage `e53-ridge-gpu-test` of every E5.3 job (`pipeline/pipelines/e53.toml`), which sets `SEMDEC_TEST_GPU` to its card; a missing env or clone then fails the stage. Alone, without E5.3's data or fits: `families/semantic_fmri/azure_ridge_test.sh` (`pipeline/pipelines/e53_ridge_test.toml`) |
| `tests/test_windows.py`'s test that needs scikit-learn 1.8 | scikit-learn 1.8 or later | Where scikit-learn 1.8 is installed; the core env has an older one |
| Tests that need torch, a family env or an upstream clone | that env or clone | Some in their family's pipelines, as test stages (`e45_brainmagick.toml`, `input_controls_*.toml`, `brennan_smoke.toml`); the others only where the family is set up |

`pytest.sh` prints every skip with its reason (`-rs`).

## Branch protection

`main` is protected by one rule, which an admin of the repository sets with this command:

```bash
echo '{"required_status_checks":{"strict":false,"checks":[{"context":"ci-ok","app_id":15368},{"context":"vale","app_id":15368}]},"enforce_admins":true,"required_pull_request_reviews":{"required_approving_review_count":0},"restrictions":null,"allow_force_pushes":false,"allow_deletions":false}' | gh api -X PUT repos/OpenUploading/Synaptext/branches/main/protection --input -
```

What it sets:
- `ci-ok` and `vale` must pass. `app_id` 15368 is GitHub Actions, so only a check from Actions counts.
- A pull request is required, with 0 approving reviews: a maintainer reviews, and merges after checking.
- Force pushes and deletion of `main` are refused.
- `enforce_admins: true`: the rule binds admins too. Merges are made with an admin's token, so without it the rule
  would not bind the maintainers at all.
- `strict: false`: a PR need not be brought up to date with `main` before merging. That saves a CI run per
  merge; CI runs again on `main` after every merge.

Check the result with
`gh api repos/OpenUploading/Synaptext/branches/main/protection --jq '{checks: .required_status_checks.checks, admins: .enforce_admins.enabled, reviews: .required_pull_request_reviews.required_approving_review_count, force: .allow_force_pushes.enabled}'`.

## Run time

GitHub's standard runners cost nothing for a public repository. Expected minutes per run (estimates from the job
layout, not yet measured; `ci-ok` prints the real figure at the end of every run, in the log and the run summary):

| What the PR changes | Jobs that run | Expected minutes |
|---|---|---|
| Docs only (`README.md`, `docs/`) | `changes`, `ci-ok` | 2 |
| Records or pipeline files (`results/`, `pipeline/`) | + `rust` (build, check, dashboard), `python` | 7–9 |
| Python code or tests | + `python` | 4–5 |
| Rust code (`crates/`) | + `rust` (fmt, clippy, build, test, check) | 7–10 (more on a cold cache) |
| The workflow itself | every job | 12–15 |

The cargo and uv caches are written from `main` only and read by every PR, so the first runs after a dependency
change are slower.

Keep work-in-progress PRs as drafts without the `ci` label, so the queue stays short, and use
`gh workflow run ci --ref <branch>` for a one-off check.
