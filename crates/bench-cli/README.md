# synaptext: the CLI guide

<!-- description: How each synaptext command works: the workspace, resource gates, JSON documents and exit codes, pipeline files and where files live. -->

`synaptext` is the orchestrator for Synaptext. It downloads and verifies datasets, checks the
resource gates of the machine it runs on, launches and supervises runs, and builds the measured-vs-published
report. Its inputs are declarative files under `pipeline/`. The methods themselves are not part of it.

The same command is the toolkit for building on those measurements, for research and for applications: audit a
decoder of your own (`audit`), build on a measured baseline (`dev`), train it on your own data (`data`, `protocol
new`, `train`), tune it (`tune`), compare it against its anchor and the controls (`test`, `compare`), and take a model
toward use with its records. Its outputs are measured values with their controls; no command says whether a model
is ready for any use ([docs/research.md](../../docs/research.md)).

## Names

The project, the CLI and its variables are named Synaptext, `synaptext` and `SYNAPTEXT_*`. The CLI's older
name is `bench`, with `BENCH_*`; it keeps working until it is removed.

- **Binary.** The crate (package and library `synaptext`; the directory stays `crates/bench-cli`) builds two binaries
  from one library: `synaptext`, and `bench`, its older name. They are the same program. Each shows the name it was
  started under in `--help`, `--version` and usage errors and prints nothing else extra; any other file name shows
  `synaptext`. `bench` is built only with the feature `legacy-name`, so a plain `cargo install` gives `synaptext`
  alone and never collides with another crate's `bench`; the wheel turns the feature on. A release ships `synaptext`
  only, and `scripts/install.sh` installs `bench` as a link to it when no other `bench` is in its directory.
- **Variables the CLI reads.** Each is read under its `SYNAPTEXT_*` name. When that is unset or empty, the `BENCH_*`
  name is read, and one line on stderr lists every older name read:
  `note: read BENCH_ROOT as SYNAPTEXT_ROOT, …; set the SYNAPTEXT_* names, the BENCH_* names are deprecated, to be removed in a later minor release`.
  When both are set, `SYNAPTEXT_*` wins.
- **Variables the CLI sets for the processes it starts** (run scripts, family `setup.sh`, `synaptext/` in Python): each
  is set under both names.
- **`families/lib/workspace.sh`, the `synaptext` Python package and `scripts/install.sh`** read their variables the
  same way, with the same note.
- **Default workspace.** `~/.synaptext`.
- **Files written before the rename.** Records, locked split manifests, audit records and dev forks from before
  the rename carry older schema ids, a record field and git tags. Readers map them to the current ids through one table,
  `src/legacy.rs` (its Python copy is `synaptext/legacy.py`); writers write the current ids only.

| Variable | Older name | Read by the CLI | Set for the processes it starts |
|---|---|---|---|
| `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS` | `BENCH_*` | yes: the workspace | yes: the resolved workspace |
| `SYNAPTEXT_PROFILE` | `BENCH_*` | yes: the resource profile | yes |
| `SYNAPTEXT_GPU_APPROVED` | `BENCH_*` | yes: replaces the profile's `gpu.approved` | inherited |
| `SYNAPTEXT_PYTHON` | `BENCH_*` | yes: `audit`'s interpreter | inherited |
| `SYNAPTEXT_REPO` | none | yes: the home, when there is no `--repo` | inherited |
| `SYNAPTEXT_JOB_ID`, `SYNAPTEXT_GPU_GRANTED`, `SYNAPTEXT_GPU_MEM_MIB` | `BENCH_*` | no | yes: a `run` job |
| `SYNAPTEXT_BIN`, `SYNAPTEXT_JOBS`, `SYNAPTEXT_MIN_FREE_GB`, `SYNAPTEXT_REASON_FILE`, `SYNAPTEXT_YES` | `BENCH_*` | no | yes: a family `setup.sh` under `measure` |
| `SYNAPTEXT_VERSION`, `SYNAPTEXT_INSTALL_DIR`, `SYNAPTEXT_REPO_SLUG`, `SYNAPTEXT_INSTALL_FROM` | `BENCH_*` | `scripts/install.sh` only | no |

In the column of older names, `BENCH_*` stands for the same name with `BENCH_` in place of `SYNAPTEXT_` (`BENCH_ROOT`
for `SYNAPTEXT_ROOT`). The CLI's own lists are in `src/env.rs`. A job registered before a rename, which carries only
the older name of `SYNAPTEXT_JOB_ID`, is still recognised by `status` and `stop`.

## Why Rust for orchestration and Python for the methods

- **The methods stay in Python.** A number only counts as a measured value when it comes from the authors'
  code. Each family's run scripts (`families/<family>/run_*.py`) call the pinned upstream code, in the family's
  own Python environment (`$SYNAPTEXT_ROOT/envs/<env>`). `synaptext` never reimplements a method.
- **Orchestration is in Rust, for stability.** Every problem we have hit so far was in orchestration: a job that
  took all of the shared CPU, transient download failures, and GPU reservations checked by hand. `synaptext` is one
  static binary with typed configuration, and its gates are pure functions with unit tests. It does not depend
  on whichever Python environment happens to be active.

## Build

**From a checkout (development):**

```bash
cd crates/bench-cli
cargo build                    # target/debug/synaptext
cargo test
cargo run -- --repo ../.. check
```

**A Linux x86_64 server, building into the workspace:**

```bash
scripts/build_bench.sh         # installs $SYNAPTEXT_ROOT/bin/synaptext and prints its version
```

An Azure ML job calls it through `az_build_bench` (`scripts/azure/lib.sh`). It keeps everything under the workspace
(`$SYNAPTEXT_ROOT`, default `~/.synaptext`), so a node whose system disk is small builds on its data volume:

- the toolchain goes in `$SYNAPTEXT_ROOT/toolchains/{rustup,cargo}`, installed on first use from the official Rust
  servers (or the mirror that `RUSTUP_DIST_SERVER` and `RUSTUP_UPDATE_ROOT` name);
- build artefacts go in `$SYNAPTEXT_ROOT/build/bench-cli`;
- the binary goes in `$SYNAPTEXT_ROOT/bin/synaptext`.

It builds with `--locked` and `-j 2` at `nice -n 19`, so parallel builds and running stages keep their cores.

### The pip wheel

`synaptext` (`packaging/synaptext/`) is a maturin `bin` wheel. It holds the `synaptext` binary (and
`bench`, its older name, until it is removed) and, as data, a snapshot of the files `synaptext` reads at the build commit:
`pipeline/` (with its `protocols/`, `zoo/` and `published/`), `families/`, `synaptext/`, `packaging/sdk/`,
`examples/audit/`, `examples/datacard/`, `examples/plugin/`, `pyproject.toml` and `CITATION.cff`, with a
`COMMIT` file. It also installs the `synaptext` Python package (the wheel's `.data/purelib/synaptext/`, a copy of the
snapshot's) into the env's site-packages, so `import synaptext` works in the env the wheel is installed in;
`scripts/wheel/build.sh` writes `synaptext/_version.py` into both copies, with the wheel's version as
`synaptext.__version__`, and `synaptext/_vocabulary.txt`, the text `synaptext.text_free` reads outside the package. It has no Python dependencies. The core env is still built by `synaptext setup core` in the
workspace, never in the env the wheel is installed in.

```bash
scripts/wheel/build.sh [OUT_DIR] [maturin args]   # needs cargo and maturin; the tree must be clean
pip install dist/synaptext-*.whl                  # or: uv tool install dist/synaptext-*.whl
```

The build stages the snapshot under `packaging/synaptext/stage/` (`git archive HEAD`, or a copy plus the tree's
`COMMIT` in a code snapshot without `.git`) and runs `maturin build --release`. pip and uv put it in
`<prefix>/share/synaptext/snapshot/`; `synaptext` finds it from its own path, through a link such as `uv tool install`'s
`~/.local/bin/synaptext`. On its first command outside a checkout it copies the snapshot to
`<workspace>/home/<version>-<commit>/`, through a temporary directory renamed into place, and says so on stderr;
later commands use that copy, and a wheel from another commit gets a copy of its own. Runs launched from the copy
record its `COMMIT` as their launch commit. `tests/wheel_install.sh` installs a wheel in a new HOME with no checkout
and runs `--help`, `doctor`, `setup core`, `audit --example honest` / `planted_leak`, an `audit --export` checked by
`synaptext.text_free`, and `check` (docs/ci.md). Before
that, `tests/wheel_install_azure.sh` builds the wheel for `manylinux2014` with zig and checks it with
`twine check --strict` and `tests/wheel_metadata.py` (name, version, licence, entry point, platform tag, snapshot,
size). The wheel is not on PyPI yet.

## Commands

All commands accept `--repo <checkout>`. Without it, `synaptext` takes its home (pipeline/, families/, synaptext/ ...)
from, in order: `$SYNAPTEXT_REPO`; the nearest parent directory that contains `pipeline/experiments.toml` (a checkout);
the snapshot the `synaptext` wheel installs next to the binary (`<prefix>/share/synaptext/snapshot/`, see
[The pip wheel](#the-pip-wheel)), which it copies once to `<workspace>/home/<version>-<commit>/` and uses from there.
The JSON documents' `workspace` object names the home (`repo`) and where it came from (`repo_origin`: `flag`, `env`,
`checkout` or `snapshot`). A site's env file sets `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA` and `SYNAPTEXT_RUNS`. Elsewhere they may
be left unset: the workspace then defaults to `~/.synaptext` (see [Workspace and profiles](#workspace-and-profiles)).
Commands that only read the repository (`check`, `list`, `report`) never create the workspace.

| Command | What it does |
|---|---|
| `synaptext check [--strict]` | Validate `pipeline/`, `pipeline/published/targets.csv` and `results/` before anything starts |
| `synaptext list` | Experiments (status, cores, GPUs, data readiness) and datasets (sources, manifest status) |
| `synaptext fetch <dataset> [...]` | Download a dataset with resume and checksum verification, and write its manifest |
| `synaptext run <experiment> [...]` | Check the resource gates, then launch the experiment under a supervisor |
| `synaptext pipeline run <file>` | Run a multi-stage pipeline: stages in dependency order, one GPU stage per card, with resume |
| `synaptext pipeline check <file>` | Validate a pipeline and print its plan; start nothing |
| `synaptext status [--all]` | Show bench jobs and the CPU share in use |
| `synaptext stop <job> [--grace S]` | Stop a job started by `synaptext run` |
| `synaptext report [--out FILE]` | Build the published-vs-measured table |
| `synaptext dashboard [--check] [--out FILE]` | Write `results/README.md` (measured values only), `results/index.{json,csv}`, README.md's results section and docs/research.md's open-problems table; `--check` fails when any is stale |
| `synaptext site --out DIR` | Experimental ([docs/stability.md](../../docs/stability.md)). Build the results site (docs/site/) from `results/index.json` and the run records: one static page with every measured value, its runs and the control charts, the community board (`community.html`, every submission, never ranked), plus the data it reads; measured values only |
| `synaptext doctor` | What this machine has and lacks, and which experiments it can run |
| `synaptext setup core` | Build the core Python env (`<workspace>/envs/core`) with uv, as `measure`'s env step does, with `--extra nibabel` or `--extra h5py` for optional readers; idempotent |
| `synaptext measure <experiment> [--gpu N] [--yes]` | From a fresh clone to a measured value: env, data, `synaptext run`, published vs. measured. `synaptext reproduce`, its old name, still works and prints a note |
| `synaptext method new <id> --family <family> [--from <method>]` | Scaffold a method to add: its card (`status = "planned"`), a run-module stub, a SPEC section, an experiment entry, and target rows only for the `--target` values given; overwrites nothing, `--dry-run` writes nothing ([docs/extending.md](../../docs/extending.md)) |
| `synaptext method check <id>` | List what a method still needs before `synaptext measure` can run it (experiment, run module, setup, data, upstream pin, licence, env lock, controls, targets, SPEC, docs/experiments.md row, status); reads the repository only; exit 1 while anything is missing |
| `synaptext zoo list` (or `synaptext zoo`), `synaptext zoo show <method>` | The method cards the dev layer builds on (`pipeline/zoo/`, then the plugins' cards, each with its `origin`; [docs/plugins.md](../../docs/plugins.md)): `list` shows each card as measured, planned or example, with its experiments (and how many `results/` records each has), protocols and env. `show` gives one card in full: the upstream pins read from `upstream.lock`, the env lock's sha256, the driver, knobs, hooks, protected keys, controls, protocols, resources, and the experiments and record files behind it. Reads the checkout only; no published values (`synaptext report` has them); `show` of an unknown id exits 1 |
| `synaptext protocol [list]`, `synaptext protocol show <id>` | The locked protocols (`pipeline/protocols/`): `list` shows each with its datasets, held-out unit, headline metric, required controls, unit and participant counts and the cards that allow it. `show` gives one in full: view, exclusions, the split manifest (sha256 checked; units by role, task and participant), roles, labels, metrics, controls, the comparison rule and the anchor's drift rule. Reads the checkout only; `show` of an unknown id exits 1 |
| `synaptext dev new <dir> --from <method> [--fork]` | Make a dev-layer project: a starter config (the card's recipe, empty delta), `records/`, and with `--fork` a fork of the pinned upstream tree |
| `synaptext dev check <config> [--anchor] [--static]` | Resolve a dev config against its card and protocol and list its problems; start nothing |
| `synaptext dev setup <config>` | For a config on a local protocol (`local:<name>@<v>`): write the view spec (`python -m synaptext.datacard view-spec`), then run the driver's `setup` stage, a CPU job that builds files and fits no model, which runs the card's `[data]` view builder and manifest builder in the method env; `setup.json` under `<workspace>/views/<method>/<protocol>/v<n>/` names the view, its manifest and their sha256, and resolution checks it before every run (docs/views.md) |
| `synaptext train <config> [--anchor] --gpu N ...` | Train a dev config (or its anchor) on the protocol's seeds, one card per seed, and evaluate val (an example card runs its seeds on CPU, with no `--gpu`; [docs/design/dev-layer.md](../../docs/design/dev-layer.md) §3.14); writes a dev record outside `results/` |
| `synaptext test <config> --run <id> [--anchor] --gpu N ...` | Evaluate a trained dev run on test, counted in the project's test-use ledger |
| `synaptext recompute [DIR...] [--mark]` | Recompute each dev submission's comparison from its per-unit scores and check it against `compare.json`; `--mark` sets the tier of a matching one to `recomputed` ([docs/submit.md](../../docs/submit.md), "Recompute") |
| `synaptext submit <run dir or audit record> [--licence CC-BY-4.0\|CC0-1.0] [--out DIR] [--include-diff]` | Package a tested dev run or a `synaptext audit` record as a community submission (`results/submissions/<family>/<slug>/`): records, per-unit scores, the comparison it runs itself, the ledger, the preregistration, `CHECKLIST.md` and `SHA256SUMS`. Refuses, writing nothing, when controls, the ledger, the anchor or the frozen block are missing, or the licence is not CC-BY-4.0 (the default) or CC0-1.0 ([docs/submit.md](../../docs/submit.md)) |
| `synaptext compare <run> [--split val\|test] [--against DIR]` | Compare a dev run with its anchor under the protocol's locked rule. Shows the outcome, the controls' DiD, the per-participant table (BH), the preregistration and, for an anchor on test, the drift rows |
| `synaptext tune new <config> --name N`, `synaptext tune run <space> --gpu N ... [--dry-run] [--allow-failed]`, `synaptext tune show <space>` | Experimental ([docs/stability.md](../../docs/stability.md)). A val-only search over a card's knobs ([docs/design/dev-layer.md](../../docs/design/dev-layer.md) §3.9, `src/dev/tune.rs`). The space (`tunes/<name>.toml`: base, knobs as a grid or random distributions, metric and goal, seeds, the `max_trials` budget) is locked at the first trial. Each trial is a generated config trained by `synaptext train` under a fixed run id, with a ledger line written before it starts. The best on val is written as `configs/<base>_tuned-<name>.toml` at the card's seeds. `synaptext test` refuses trials, and refuses the chosen config until it is preregistered |
| `synaptext dev prereg <config> --hypothesis TEXT [--direction better\|worse\|different]` | Preregister a config's test comparison before its first test use: the hypothesis, the direction, the headline metric, the protocol and the `[compare]` block, in `.bench/prereg/<config>.json`. It is written once: the same statement again changes nothing, and a different one, or one after the first test use, exits 1 |
| `synaptext dev drift <anchor run>` | An anchor's test cells against our measured record of the protocol's `[drift]` experiment, each within or outside its tolerance, or `unreferenced` when the protocol names no record for the method. Exit 1 when a cell is outside |
| `synaptext data add <dir> --modality M --task T --name N --licence L --access A`, `synaptext data check <name> [--deep]`, `synaptext data list`, `synaptext data show <name>`, `synaptext data example eeg-classes <dir>` | Describe recordings of one's own (BIDS or the minimal layout) as a dataset under `<workspace>/datasets/local/<name>/`: card, files manifest, recordings table, item index, local label store; never copies the recordings. Runs `python -m synaptext.datacard` in the core env, as `audit` does; exit 0, 1 refused, 3 a reader's module is missing ([docs/data.md](../../docs/data.md)). `data example` writes a synthetic dataset (never real recordings) to try it on |
| `synaptext protocol new --data <dataset> (--held-out <unit> \| --splitter <plugin>:<name>@<n>) (--test V --val V \| --fractions T,V,T)` | A local protocol from a dataset: roles by the held-out unit (or a plugin's splitter), the template's key kept apart, the audit's leak check, the template's rules (a repository template or a plugin's, `--template`); written to `<workspace>/protocols/local/` ([docs/protocols-local.md](../../docs/protocols-local.md)). The plugin parts it uses are listed in its `plugins`, with their provenance. `synaptext protocol list` and `show local:<id>` include local protocols |
| `synaptext protocol export local:<id> --dataset <pipeline dataset> [--name N] [--dry-run]` | Share a local protocol: writes `pipeline/protocols/<name>@<v>.toml` and its split manifest (`scope = "shared"`) for a PR; refuses private or changed datasets ([docs/protocols-local.md](../../docs/protocols-local.md) §3). `synaptext check` warns about problems in local protocols |
| `synaptext plugins list [--kind K]`, `synaptext plugins check [NAME...]` | The plugin registry ([docs/plugins.md](../../docs/plugins.md)): every contribution, built in or from installed packages and TOML registries, with its distribution, version and sha256; `check` runs the contract tests (exit 1 when one fails or a name was refused) |
| `synaptext mcp [--allow-launch] [--timeout-s S]` | An MCP server on stdio, for agents that do not use a shell: some of these commands as tools. Read-only tools by default (`list`, `check`, `report`, `status`, `doctor`, the results index, `dashboard --check`, and the dry runs of `run` and `audit`); `--allow-launch` also offers `run`, `stop`, `fetch` and `audit`. Each tool returns what its command prints; tools, arguments and limits are in [MCP.md](MCP.md) |

`--json` (a global flag) works with `list`, `status`, `check`, `report`, `doctor`, `setup`, `measure`, `method`, `zoo`,
`protocol`, `data`, `plugins`, `pipeline`, `site`, `dev`, `train`, `test`, `tune`, `compare`, `submit`, `recompute` and
`stop`; `run`, `fetch`, `dashboard` and `mcp` have no document; see [JSON output and exit codes](#json-output-and-exit-codes). `synaptext audit` takes it before or after the subcommand and
prints its own document ([docs/audit.md](../../docs/audit.md)); `synaptext audit --example NAME` runs a synthetic example
from `examples/audit/` and exits 0 when it gives its known result (without NAME it lists them, each with what it
demonstrates). In model mode a spec whose fit needs GPUs asks for them with `[model] gpus`, and `synaptext audit SPEC --gpu
N` (once per card) applies `synaptext run`'s GPU gates (`jobs/gate.rs` `gpu_gates`) before anything starts; without it,
fit_predict sees no GPU. `--export latex|markdown` prints the audit for a paper (a table of every check, a Methods
paragraph and a BibTeX entry, `audit/export.rs`), and `synaptext audit --record RECORD --export FORMAT` does so for an
existing record without running anything ([docs/audit.md](../../docs/audit.md#for-a-paper)).

### Workspace and profiles

**Workspace.** `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA` and `SYNAPTEXT_RUNS` are used as they are when set. A relative path in
them, in `SYNAPTEXT_REPO`, `SYNAPTEXT_PYTHON`, `--repo` or `--python` is taken from the directory `synaptext` was started in, also
for the processes it starts. When `SYNAPTEXT_ROOT` is unset the workspace is `~/.synaptext`; when `SYNAPTEXT_DATA` or `SYNAPTEXT_RUNS` is unset it is `<workspace>/datasets` or
`<workspace>/runs`. The first command that uses a default path says so once on stderr (`workspace: root ...
(default), ...`). `synaptext/paths.py` applies the same rules, so run scripts and `synaptext` agree.

**Profiles.** The resource rules come from a profile. The built-in `local` profile is the default; a machine shared
with other people opts in to its own limits (a CPU budget for all bench jobs, a disk floor, a shared reservations
file) with `SYNAPTEXT_PROFILE`. Setting `SYNAPTEXT_ROOT` does not change the profile.

| `SYNAPTEXT_PROFILE` | File |
|---|---|
| unset, empty or `local` | `pipeline/profiles/local.toml` |
| a name (`[a-z0-9][a-z0-9_-]*`) | `pipeline/profiles/<name>.toml` |
| `site` | `pipeline/bench.toml`: an example for a server shared with other people; copy it and set its numbers |
| a path (contains `/` or ends in `.toml`) | that file; a relative path is taken from the current directory |

`BENCH_PROFILE` is read when `SYNAPTEXT_PROFILE` is unset. A profile whose file is missing is refused. Every profile has
the same keys and `synaptext` applies the same gates with each (module, env, CPU budget, disk floor, data manifests, GPU
idle / not-full rules, reservation notes). The local numbers are for a machine one person owns: a 64-core budget (it
counts bench jobs, so it limits how many run at once), a 20 GiB disk floor, every card approved, lower "not full"
thresholds, and a reservations file inside the workspace (a relative `gpu.reservations` path is taken relative to
`SYNAPTEXT_ROOT`). `synaptext check` prints the profile in use. An Azure ML node selects `scripts/azure/bench.azure.toml`
by path (`scripts/azure/entry.sh`).

### JSON output and exit codes

With `--json`, a command prints exactly one JSON document on stdout and nothing else; progress and warnings go to
stderr, and no prompt is ever shown. Every document has `"schema_version"` (2), `"command"` and `"ok"`. When a
command fails, the document is `{"schema_version": 2, "command": "...", "ok": false, "error": "<message>",
"exit_code": N}`; a usage error (exit 2) gives it too, with the argument parser's message, which stderr also has. `run`,
`fetch`, `dashboard` and `mcp` have no document of their own: with `--json` they do nothing and give the error document
(exit 1). Object keys are sorted. Version 2 renamed the report rows' `verdict` to `state` and its id
`reproduced` to `within_tolerance`; a document without `schema_version` is version 1. Without
`--json`, the text output is what it was.

| Exit code | Meaning |
|---|---|
| 0 | Success. `check`: no errors. `measure`: the run finished and wrote a record. |
| 1 | Error: invalid input, a failed step, a refused gate, `check` found errors, `dashboard --check` is stale. |
| 2 | Usage error (unknown command or flag, or a missing argument), from the argument parser. |
| 3 | `measure`: this machine cannot run the experiment, or `measure` does not support it yet. `data add` / `data check`: a reader's module is missing. |
| 4 | `measure`: a download needs confirmation; pass `--yes`. |
| 5 | `compare`: the comparison is invalid (a guard failed, a required control is missing, the runs are not comparable under the protocol). `audit`: flagged (a required check failed). |
| 6 | `compare`: inconclusive (too few seeds, or a statistic cannot be decided). `audit`: incomplete (a required check could not run for lack of input). |
| 141 | The reader of the output closed it (`synaptext list \| head -1`). Nothing is printed about it. |

The documents, field by field (values in angle brackets are placeholders):

- `synaptext list --json`: `{"command": "list", "ok": true, "workspace": {...}, "cpu": {"budget_cores", "in_use",
  "in_use_error"}, "experiments": [{"id", "name", "title", "status", "family", "issue", "env", "module", "args",
  "procs", "cores_per_proc", "cores", "gpus", "gpu_mem_mib", "gpu_args", "methods", "tolerance_points", "finding", "datasets":
  [{"name", "manifest"}]}], "datasets": [{"name", "description", "license", "dest", "sources", "manifest"}]}`. A `manifest`
  is `{"state": "complete" | "partial" | "none" | "unknown" | "unreadable", "ok", "total", "size_only"}`.
- `synaptext stop <job> [--grace N] --json`: `{"command": "stop", "ok": true, "job": {the fields of an entry of `jobs`
  in `status --json`}, "signals": ["SIGTERM", "SIGKILL"], "grace_secs", "ended_within_grace", "warnings"}`. `signals`
  holds those that were sent; `ended_within_grace` is false after a SIGKILL or when processes are left.
- `synaptext status [--all] --json`: `{"command": "status", "ok": true, "all", "jobs": [{"id", "experiment", "live",
  "state", "holds_resources", "cores", "gpus", "created", "started", "ended", "wall_secs", "exit_code", "signal",
  "commit", "log", "note"}], "hidden_finished", "cpu": {"budget_cores", "in_use"}, "load_average", "jobs_dir",
  "warnings"}`. `live` is `starting`, `running`, `finishing`, `orphaned`, `lost`, or the recorded final state.
- `synaptext check [--strict] --json`: `{"command": "check", "ok", "strict", "workspace", "experiments", "datasets",
  "targets", "errors": [...], "warnings": [...]}`; exit 1 when `errors` is not empty.
- `synaptext method new <id> --json`: `{"command": "method new", "ok": true, "method", "family", "experiment", "dry_run",
  "files": [{"path", "action"}], "next": [...]}`, where `action` is `create`, `append` or `insert`.
- `synaptext method check <id> --json`: `{"command": "method check", "ok", "method", "card_status": "planned" |
  "measured" | "example", "experiment", "ready_to_measure", "missing": [{"item", "detail"}], "items": [{"item", "ok",
  "detail"}], "card_problems": [...]}`; exit 1 while `missing` is not empty. `ready_to_measure` is true when `missing`
  is empty and the card is not an example, which `synaptext measure` refuses.
- `synaptext zoo [list] --json`: `{"command": "zoo list", "ok": true, "measured", "planned", "methods": [{"id",
  "version", "family", "title", "paper", "status": "measured" | "planned" | "example", "experiments": [{"id", "role": "measured" |
  "control", "name", "status", "records"}], "protocols", "default_protocol", "upstream": ["owner/repo@sha"], "env",
  "python", "torch", "problems", "name", "origin": {"kind": "repo"} | {"kind": "plugin", "name", "source", "dist",
  "version", "sha256"}}], "unreadable": [{"dir", "error"}], "plugin_cards": {"read", "note"}}`. `problems` is the number
  `synaptext check` reports for the card. An example card is in neither count (`measured`, `planned`). A plugin card's `name` is `<plugin>:<card>`; `plugin_cards.read` is false, with
  a `note`, when the core env could not list them (the repository's cards are listed all the same).
- `synaptext zoo show <method> --json`: `{"command": "zoo show", "ok": true, "id", "name", "version", "origin" (as in `zoo list`), "family", "title", "paper", "status",
  "adapter_api", "experiments": [... with "record_files": [{"path", "run_id", "bench_commit", "written_utc"}]],
  "upstream": {<name>: {"lock_key", "commit", "series", "upstream_tree", "licence"}}, "env": {"name", "lock",
  "lock_sha256", "setup", "python", "torch", "cuda_archs"}, "driver", "knobs": {<name>: {"flag", "value"}}, "hooks",
  "protected", "controls", "protocols": {"allowed", "default"}, "resources", "data": {"accepts": [{"modality", "task"}],
  "view_builder", "view_builder_version", "manifest_builder", "needs"} | null, "problems": [...], "next": [...]}`.
- `synaptext protocol [list] --json`: `{"command": "protocol list", "ok": true, "protocols": [{"id", "origin": {"kind"},
  "datasets", "held_out_unit", "decoding", "input", "headline", "required_controls", "units", "by_role", "participants",
  "manifest_sha256_matches", "cards", "problems"}], "unreadable": [{"file", "error"}], "local": [the local
  protocols]}`.
- `synaptext protocol show <id> --json`: `{"command": "protocol show", "ok": true, "id", "datasets", "view",
  "held_out_unit", "decoding", "input", "attestation", "exclude": {"reason", "units"}, "split": {"manifest", "sha256",
  "sha256_matches"}, "manifest": {"schema", "dataset", "units", "by_role", "by_task", "excluded", "participants":
  {"n", "by_role"}}, "roles", "labels", "metrics", "controls", "compare", "drift", "cards", "problems": [...],
  "next": [...]}`.
- `synaptext report --json`: `{"schema_version": 2, "command": "report", "ok": true, "summary": {"within_tolerance",
  "outside_tolerance", "stale", "no_comparison_row", "not_run", "no_tolerance", "total", "by_kind": {"published":
  {...}, "own_prior": {...}}}, "rows": [<index row>], "notes": [...]}`. An index row has the keys of a row of
  `results/index.json`: the columns of `results/index.csv` (see `synaptext dashboard`), with the state id in `state`, and
  the lists `runs` and `setup_differences`. `--out` cannot be combined with
  `--json`.
- `synaptext doctor --json`: `{"command": "doctor", "ok": true, "machine": {"os", "arch", "cpu_cores", "memory_bytes",
  "workspace", "env_vars_set", "disk": {"workspace_free_bytes", "floor_bytes"}, "gpus": [{"index", "name",
  "memory_total_mib", "memory_used_mib"}] | null, "gpu_error", "tools": [{"name", "found", "version",
  "used_for"}], "envs", "datasets"}, "experiments": [<assessment>]}`, where an assessment is `{"id", "readiness":
  "ready" | "needs_setup" | "blocked", "blockers", "setup", "warnings", "measure": {"supported", "run_end_to_end",
  "run_end_to_end_job", "run_end_to_end_commit", "reason"}, "family_setup": null | {"script", "env": <check>, "prepare": <check>}}`, and a check is `{"state": "done" |
  "not_done" | "not_covered" | "cannot" | "unknown", "reason"}` (`reason` for the last three).
- `synaptext setup core --json`: `{"command": "setup", "ok", "env": "core", "extras", "python", "steps": [{"id",
  "what", "status", "detail"}], "error", "exit_code"}`, with the step statuses of `measure`.
- `synaptext measure <id> --json`: `{"command": "measure", "ok", "experiment", "exit_code", "error",
  "assessment", "steps": [{"id", "what", "status", "detail"}], "downloads": [{"dataset", "license", "size",
  "listing", "destination", "description"}], "records": [<path>], "report": {"summary", "rows", "notes"},
  "estimate": {"secs", "n_records", "runs": [{"run_id", "secs"}], "card", "card_matched", "cards_recorded",
  "text"} | null}`. A step's `status` is
  `already_done`, `done`, `failed`, `needs_confirmation`, `cannot_run_here` or `not_reached`. At exit 4, `downloads`
  lists every dataset a re-run with `--yes` downloads (`size` is `synaptext fetch --dry-run`'s listed size; `listing` is
  `ok`, `no_size` or `failed`, and `size` is null unless it is `ok`); otherwise it is empty. `estimate` is how long
  the run step takes, from the committed records of the experiment (src/measure/estimate.rs): the median of their
  run times (each record's `invocations[].wall_secs` summed, else the times of its `seed_invocations` summed, else its
  `wall_secs`, unless a step on a CPU wrote the record after the run (`record_written_on`): steps in sequence), with the
  count. Where records name their card model, only those of the first `--gpu` card's model count; where none does,
  every record counts and the line says "on GPUs not recorded" (`cards_recorded` false; no model is guessed).
  Null when no record states a run time. `measure`
  prints its `text` on stderr before the first step, and at exit 4 `error` ends with it.

### `synaptext check [--strict]`

Runs static validation and prints every warning and error. It exits 1 if there is any error. Run it before
opening a PR that touches `pipeline/` and before launching anything.

What it checks:

- **`bench.toml`:** positive core budget, threads and `cores_per_proc`, `nice` in 0..=19, `fetch.jobs` in
  1..=16.
- **Experiment ids and status:** ids are unique, without `/` or whitespace; status is `planned`, `ready` or
  `done`.
- **Experiment resources:**
  - `procs`, `threads` and `cores_per_proc` are positive, and `cores_per_proc` is at least the thread cap;
  - `procs × cores_per_proc` fits in the whole CPU budget (and does not overflow);
  - a `--jobs` (or `-j`, `--n-jobs`, `--n_jobs`) value in `args` equals `procs`;
  - at most 8 GPUs;
  - every listed dataset exists.
- **Experiment names:** `family`, `env` and each method are single path segments, and `module` is a dotted
  Python module name. A warning is given when the module lies outside `families.<family>.`.
- **Once an experiment is not `planned`:**
  - `tolerance_points` is required, and must be finite and positive;
  - an empty `methods` list is a warning, because `synaptext report` could not attribute its results.
- **Files in the checkout:** a missing module file, Python environment or `families/<family>/` directory is a
  warning. With `--strict`, it is an error for experiments that are not `planned`; use `--strict` on a
  machine where the environments exist. Python environments are not checked while the default workspace
  (`~/.synaptext`) does not exist yet.
- **Shared results directories:** two experiments that write the same `results/<family>/<method>/` give a
  warning. If their tolerances differ, it is an error.
- **Dataset destinations:**
  - `dest`, `dest_subdir` and HTTP file paths must be safe relative paths;
  - two datasets may not share a `dest` or have nested ones;
  - no `dest` may lie inside `_manifests`.
- **Dataset sources:**
  - every dataset has at least one `[[source]]`;
  - include and exclude filters are valid regexes;
  - an HF `revision` is a full 40-hex commit;
  - HTTP checksums are well formed (64 hex characters for sha256, 32 for md5), and no two HTTP files write the
    same path;
  - an HTTP file with no size and no checksum is a warning, because it cannot be verified.
- **`pipeline/published/targets.csv`** (if present): it must parse, and an optional `tolerance_points` cell must be
  finite and positive. A target whose method no experiment lists is a warning, because it would have no
  tolerance. A target that sets `tolerance_points` is an error when it is a count target, or when its
  experiment has no `tolerance_points` for it to replace (or no experiment lists its method).
- **`results/`:** a `done` experiment without a non-smoke record in this checkout is a warning.
- **Only upstream-run records in `results/`** ([docs/design/dev-layer.md](../../docs/design/dev-layer.md) section 4). Dev
  records stay in their project and in `$SYNAPTEXT_RUNS/_dev/`, so each of these is an error:
  - a record whose `kind` is `dev`, whose `lineage` is not `upstream`, that has a `comparison_dev`, or whose
    `raw_dir` lies under a `_dev` directory. A record without `kind` and `lineage` (every record written before
    the dev layer) counts as an upstream run;
  - a directory or a non-JSON file in a method directory (a copied run directory, `units.jsonl.gz`), a `_dev`
    directory, a file directly under a family, or a method directory that no experiment lists in `methods`.
  - The one subdirectory allowed is `results/<family>/<method>/units/`, for per-unit exports of the records beside
    it (for example Tang's per-window scores). It holds flat `<run_id>.<what>.json` files only, each named after a
    `<run_id>.json` record beside units/ and checked like a record. A directory, a non-JSON file
    (`units.jsonl.gz`) or an export that no record names is an error.
  - At the top of `results/`, only `index.json`, `index.csv`, the results page `README.md`, family directories,
    `submissions/` (community submissions, checked apart) and, in the public repository, the `REDACTIONS.md` its export
    writes. Only OS clutter (`.DS_Store`) is skipped. JSON is read as `synaptext report` reads it, so Python's bare `NaN` is accepted.
- **Method cards and protocols of the dev layer** ([docs/design/dev-layer.md](../../docs/design/dev-layer.md) sections 3.3
  and 3.4). Every `pipeline/zoo/<method>/method.toml` and `pipeline/protocols/<id>.toml` is read with unknown keys refused. Errors:
  - a card whose `id` is not its directory, whose `measured_in` or `control_runs` name no experiment of its family,
    whose `upstream.<name>.lock_key` is not pinned in `families/<family>/upstream.lock`, whose `upstream_tree` is not
    a git tree id, whose env lock, setup script or driver files are missing, whose knobs set a protected key or the
    same flag twice, or name neither a native flag (`--lr`) nor a YAML key path (`yaml:optimizer.config.lr`, for
    upstream code configured by a file), or whose controls, hooks or generate kwargs are malformed. Two spellings of one
    flag count as that flag when `[protected] aliases` names them (`"--cuda" = "-cuda"`), and a YAML key path counts as
    every path under it;
  - a card that allows a protocol which does not exist, lacks a control the protocol requires, has no experiment
    using the protocol's datasets, or has no entry in the protocol's `drift.cells`;
  - a protocol whose `id` is not its file name or not `<name>@<version>`, with an empty `held_out_unit`, a
    `decoding` other than `autoregressive` or `classify`, an `input` (the real cell's input, `eeg` when unset)
    that is not a lower-case name or is a control, roles other than `train`, `val` and `test`, a `headline` outside
    `primary`, a metric key that is not `<metric>.<implementation>@<version>`, an empty `controls.required` or
    `compare.brain_specific`, a `brain_specific` control that is not required, `seeds_min` below 2, or a `drift`
    experiment that does not exist;
  - a split manifest:
    - that is neither `protocols/splits/<id>.json` (relative to `pipeline/`) nor the manifest of an earlier version of
      the same protocol, or whose sha256 is not the protocol's `split.sha256`;
    - whose header (schema, protocol, dataset, roles) disagrees with the protocol (an earlier version's manifest names
      that version);
    - whose `source.tasks` lacks a task's role range, has one that is inverted or ends past the task's slots, or
      lets two overlap;
    - with a unit or excluded id that repeats, is not `<dataset>/<task>/<slot: four digits>/<subject>`, names
      another dataset or a task outside `source.tasks`, or has a slot outside its role's range; or with one
      (task, slot) in two roles;
    - with a unit whose participant is not its id's subject, or that lacks a role, a `label_sha256` or a
      `text_key_sha256`;
    - whose counts (units, by role, by task, excluded by role) disagree with its lists, or that leaves a role empty;
    - whose `excluded` is not the protocol's `[exclude] units`, or lists one of its units;
    - in which one `text_key_sha256` is in two roles;
  - and a manifest no protocol names.

  The check line counts them: `..., 1 method cards, 1 protocols: 0 errors`.
- **Community submissions** ([docs/submit.md](../../docs/submit.md)): `results/submissions/` holds family directories of
  submission directories, and a README. Each `results/submissions/<family>/<slug>/` must pass what `synaptext submit` checks before
  it writes. That covers the schema of `submission.toml`, `SHA256SUMS` against the files present, the allowed files and
  the 5 MiB limit, the generated `CHECKLIST.md`, and no data text in any JSON file or units row. For a dev
  submission it also covers:
  - the record's refusal rules (test split, guards, current protocol, attestation, seeds, required controls);
  - the anchor pairing;
  - the resolved config and the frozen `[compare]` block;
  - the ledger and `compare.json` counts;
  - the preregistration's hash and timing;
  - `fork.patch`.

  For an audit submission it covers the required checks and the redactions.

`synaptext run` and `synaptext run --dry-run` repeat the per-experiment checks (resources and names) before any gate,
so an experiment with `threads = 0` or a mismatched `--jobs` never launches. The checks on `pipeline/published/` and
`results/` run only in `synaptext check`, never in the launch path. A broken targets file therefore fails the
check but cannot block a run.

### `synaptext list`

```text
$ synaptext list
Experiments
ID    TITLE                                     STATUS   FAMILY            CORES      GPUS  DATASETS
E1.1  Held-out unit: trial vs session vs part…  done     inner_speech_eeg  30 (10x3)  0     ds003626 [complete]
E1.2  Below-chance trial-CV null                done     inner_speech_eeg  12 (4x3)   0     ds003626 [complete]
...
bench cores in use: 30 of 32 (live bench jobs)

Datasets
NAME      SOURCES  DEST      MANIFEST OK/TOTAL  LICENSE
ds003626  s3       ds003626  150/150            CC0
```

- **`TITLE`** is the experiment's display name (`name` in `pipeline/experiments.toml`), cut to 40 characters with
  "…"; `--json` gives `name` and the full `title`.
- **`CORES`** is `procs × cores_per_proc` (shown as `cores (procs x cores_per_proc)`).
- **Dataset state** comes from the manifest:
  - `complete` when every file is `ok`;
  - `ok/total` while a fetch is incomplete;
  - `no manifest` before the first fetch;
  - `?` when there is no workspace (a site env file exists but was not sourced).
- **`bench cores in use`** is the sum over live registered jobs.

### `synaptext fetch <dataset>`

```bash
synaptext fetch ds003626 --dry-run                  # list remote files and show the plan; write nothing
synaptext fetch ds003626                            # download what is missing, verify, write the manifest
synaptext fetch ds003626 --verify-only              # never download; verify files already on disk
synaptext fetch ds003626 --include 'sub-0[12]/'     # only matching dataset-relative paths
synaptext fetch ds003626 --jobs 2 --rehash          # 2 parallel transfers; re-hash even verified files
synaptext fetch ds003626 --dest $SYNAPTEXT_ROOT/tmp/ds  # download elsewhere (must be under $SYNAPTEXT_ROOT)
```

`fetch` works through these steps:

1. **List.** It lists the remote files of every `[[source]]` in `pipeline/datasets/<dataset>.toml`.
2. **Download.** It downloads in parallel (`fetch.jobs` transfers). Partial files of files with a checksum are
   resumed with a Range request, and transient failures are retried with exponential backoff (`fetch.retries`,
   plus connect and read timeouts).
3. **Verify.** It checks each file's size and its md5 or sha256, whichever the source provides. A file that
   fails goes to `<file>.bad`, never to the final name.
4. **Record.** It writes the manifest to `$SYNAPTEXT_DATA/_manifests/<dataset>.tsv`, with one row per file and
   its status. A file is `ok` once its size matches and, where the source lists one, its checksum matches.

**Files verified by size only.** When a source lists no checksum for a file (HF files outside LFS, HTTP files
given with a size only), its content cannot be checked. Such files:

- are marked with algo `size` in the manifest, and counted as `size-only` by `synaptext list`;
- give a warning in the data gate of `synaptext run`;
- never resume: a `.part` or a short file at the final name is discarded (the short file goes to `.bad`), and
  the file is fetched from 0, because bytes already held may belong to another version of the file.

`synaptext list` reads these manifests, and so does the data gate of `synaptext run`. `fetch` refuses a download that
would take the disk below `disk.min_free_gb`. The floor holds for the whole fetch: each parallel transfer
reserves the bytes it still has to write, and the check counts all of them. `.bad` copies stay on disk for
inspection; `fetch` reports how many there are and how much space they use, and you delete them by hand.
Fetch's own download and hashing threads (up to `fetch.jobs`) are not counted in `cpu.budget_cores`.

**Credentials.** A Dryad bearer token is sent only to `https://datadryad.org` URLs (exact host). If a listing
gives a download link anywhere else, `fetch` refuses that file instead of sending the token, and a redirect
is followed without it. Query strings of URLs are removed from error and retry lines, so a presigned
redirect URL never appears in a log.

### `synaptext run <experiment>`

```bash
synaptext run E1.1 --dry-run                # show every gate decision and the exact command; start nothing
synaptext run E1.1                          # launch detached; prints the job id
synaptext run E1.6 --gpu 4                  # an experiment with gpus = 1 names its card explicitly
synaptext run E1.1 --procs 4                # 4 workers instead of procs: rewrites its --jobs, counts 4 x 3 cores
synaptext run E1.1 --foreground -- --perm 10   # supervise in this terminal; extra args go to the module
```

Before any gate, `run` repeats the per-experiment checks of `synaptext check` and checks the extra arguments:

- **Extra arguments may not set the worker count.** `--jobs`, `--jobs=N`, `-j`, `-jN`, `--n-jobs`,
  `--n_jobs`, their `=` forms and their argparse abbreviations (`--job`) are refused: the CPU gate counts
  `procs`, so a hidden `--jobs 64` would break the budget. Change `procs` (and the `--jobs` in `args`) in
  `experiments.toml`, or resize one run with `--procs N`.
- **A CPU-only experiment takes no GPU flags.** With `gpus = 0`, `--device` and `--gpu` (and their
  abbreviations) in the extra arguments are refused; set `gpus` and pass `synaptext run --gpu N` instead.
- **A GPU experiment takes no card in its extra arguments.** bench picks the card: `--gpu` (and its
  abbreviations) after `--` is refused; name the card with `synaptext run --gpu N`, which the job gets in
  `SYNAPTEXT_GPU_GRANTED`. What the run script needs for a GPU launch (`--device cuda`) is the experiment's
  `gpu_args`, passed after `args`. Arguments after `--` come last, so they win where the script reads a flag twice.

`run` then checks six gates. If any gate refuses, nothing starts and `synaptext` exits non-zero. It never waits
for a resource to become free.

- **Module:** the module file exists in this checkout.
- **Python:** `$SYNAPTEXT_ROOT/envs/<env>/bin/python` exists.
- **CPU:** the run's `procs × cores_per_proc`, plus the cores of the live bench jobs, must fit in
  `cpu.budget_cores`.
- **Disk:** the free space must be at least `disk.min_free_gb`.
- **Data:** the manifest of every dataset the experiment lists must be complete. Files verified by size only
  are a warning (see `synaptext fetch`).
- **GPU:** the experiment needs as many `--gpu` flags as its `gpus` value. Each card must pass the GPU guard
  (see "Safety rules enforced" below).

A `done` experiment also gives a passing `status` line: the run measures it again and writes a record of its own. When every gate passes, a supervisor process
(`synaptext _supervise <job>`, internal) runs this command from the repository root:

```text
$SYNAPTEXT_ROOT/envs/<env>/bin/python -m <module> <args...> <extra...>
```

The supervisor:

- runs the job at `nice` = `cpu.nice`, with the thread limits and GPU visibility described below;
- starts it in its own process group;
- detaches from the terminal, so the job survives an ssh disconnect;
- writes `job.json` (pid, process start time, cores, GPUs, command) and `log` to `$SYNAPTEXT_RUNS/_jobs/<job_id>/`;
- records the exit code when the main process ends;
- holds the job while processes are left in its process group after the main process exited (state
  `finishing`): the job keeps its cores and GPUs, and no GPU release is noted. The left-over processes get 30 s
  to finish on their own, then SIGTERM, then SIGKILL every 30 s until the group is empty. Only then is the job
  recorded as `exited` (or `stopped`) and its GPUs noted as released.

`synaptext _supervise <job>` refuses a job that another supervisor already claimed, or that was registered more
than 60 s ago: its gates are stale, so start a new run.

### `synaptext pipeline run <file>` and `synaptext pipeline check <file>`

```bash
synaptext pipeline check pipeline/pipelines/zuco.toml   # validate, print the plan (selection, markers, run ids, argv)
synaptext pipeline run pipeline/pipelines/zuco.toml     # run it; a bare name (`zuco`) is looked up in pipeline/pipelines/
```

A pipeline is a set of stages with dependencies, for an experiment that is more than one launch: a CPU prepare
pass, one `synaptext run` per seed on its own card, then a CPU aggregate pass that writes the record. The
Azure step scripts (`families/<family>/azure_*.sh`) keep only the node setup that is genuinely shell (envs, data,
weights) and end with one `synaptext pipeline run`. The file format is under "The `pipeline/` formats" below.

`run` works as follows:

- **Order.** Stages run in dependency order, and every stage whose needs are done starts at once. Among stages that
  are ready together, the file's order decides who gets a card first.
- **Experiment stages** run `synaptext --repo <checkout> run <id> [--gpu <card>] [--procs N] --foreground -- <args>` as a
  child process, so the gates, the job registry, the reservation notes and the memory caps work as for a run started
  by hand. **Command stages** run their command from the repository root with `SYNAPTEXT_JOB_ID` and
  `SYNAPTEXT_GPU_GRANTED` removed from the environment (a plain command is not a `synaptext run` job).
- **Cards.** A GPU stage takes one free card from the approved cards (`SYNAPTEXT_GPU_APPROVED`, else `gpu.approved`)
  and waits while none is free; a card is held by one stage at a time. A stage prefers the card of a stage it needs,
  so a chain of GPU stages stays on one card. With `card_stagger_s = N`, card k of the list is first handed out
  k x N s after the start.
- **Markers and resume.** A stage that exits 0 is marked in `$SYNAPTEXT_RUNS/_azure/<stage>.done`: the same file
  `az_stage` in `scripts/azure/lib.sh` writes, so step scripts and pipelines share their progress, and a job that
  restarts after a preemption skips what is marked ("done in an earlier attempt"). A stage that is not marked, but
  whose dependents are all marked or not needed, is skipped too ("not needed"): once the aggregate is marked, its
  inputs never run again. A stage is never marked after it was sent a stop signal, even if it then exits 0.
- **Run ids** are created once, as `<UTC %Y%m%dT%H%M%SZ>-<tag>`, when `run` starts and a stage that will run uses
  them, and kept in `$SYNAPTEXT_RUNS/_azure/<file>` as shell assignments (`R43=20261208T101112Z-megxl`, or
  `R3=... R4=... R5=...` for ids that share a file and so one timestamp). A file an older step script wrote is read as it is; a file that
  does not set the id is an error, never overwritten.
- **Workspace.** Every stage gets the workspace the run resolved (`SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`,
  `SYNAPTEXT_RUNS`, `SYNAPTEXT_PROFILE`, also when they are the defaults under `~/.synaptext`), as `synaptext run`
  passes it; a stage's own `env` wins on a clash.
- **Output.** Every line a child writes (stdout and stderr) is printed with the prefix `[<stage> gpu<k>]` (or
  `[<stage>]`). `synaptext run --foreground` keeps the job's own output in `$SYNAPTEXT_RUNS/_jobs/<job_id>/log`.
- **Failure.** A stage that exits non-zero (or cannot start) is reported with the last 40 lines of up to four logs
  (`log`, `*.log`) under `$SYNAPTEXT_RUNS` modified in the last two minutes, newest first. Stages that need it, directly
  or not, are skipped; independent stages run to the end. `run` then exits non-zero and lists the failed stages.
- **Signals.** Children run in their own process groups. SIGTERM, SIGINT or SIGHUP (a closed terminal) to
  `synaptext pipeline run` stops new launches and forwards SIGTERM to every running stage's group (each further signal
  forwards another, which `synaptext run --foreground` turns into SIGKILL); `run` exits non-zero once they have ended.
  Under `nohup` a hang-up is ignored and the run goes on. While stages run, a closed output does not end the runner: its
  lines are dropped.

`check` reads the same file and the markers, and prints the selection, the run ids (an id that does not exist yet is
shown as `<new: ...>`, and nothing is written), and each stage with its fate and exact command. It exits 1 when a
stage that would run cannot be built (for example a placeholder that cannot be resolved). `synaptext check` also
validates every file in `pipeline/pipelines/`.

With `--json`, `check` prints one document instead: `{"command": "pipeline check", "ok", "error", "file",
"description", "selection": null | {"env", "value", "default"}, "run_ids", "stages": [{"name", "gpu", "needs",
"fate": "run" | "done" | "not_needed" | "not_selected", "command", "env", "error", "start_delay_s"}], "would_run",
"gpu_stages", "approved_cards", "markers_read"}` (`command` and `env` only for a stage that would run). `run --json`
prints its progress and the stages' output on stderr and, at the end, the same document with `"command":
"pipeline run"`, an `outcome` per stage that ran (`{"status": "done" | "failed" | "skipped" | "interrupted" |
"not_started", "card", "wall_s", "reason"}`), and `failed` and `not_run`; it exits 1 when a stage failed or a stop
signal ended it.

### `synaptext status [--all]` and `synaptext stop <job> [--grace 30]`

```bash
synaptext status            # live jobs and the CPU share they use
synaptext status --all      # include finished jobs and their exit codes
synaptext stop <job_id>     # SIGTERM to the job's process group, SIGKILL after 30 s
```

`stop` acts only on jobs in the registry. It checks the recorded pid and process start time before it sends
any signal, on Linux and on macOS; a record without a start time is never trusted.

`synaptext status` shows these states:

| State | Meaning | Holds cores and GPUs |
|---|---|---|
| `starting` | registered; the supervisor has not started the main process yet | yes |
| `running` | the main process is alive (pid and start time match) | yes |
| `finishing` | the main process exited; its supervisor waits for processes left in its group, or records the result | yes |
| `orphaned` | the main process and its supervisor are gone, but processes of the job are left in its group | yes |
| `lost` | nothing alive is confirmed as the job's, but no final state was recorded | no |
| `exited`, `stopped`, `failed_to_start` | final (shown with `--all`) | no |

`synaptext stop` works on `starting`, `running`, `finishing` and `orphaned` jobs. After the main process exited, it
signals the group only while a process of the job is left in it: a member of the group must carry the
job's `SYNAPTEXT_JOB_ID` in its environment, so a reused group id is never signalled. For an `orphaned` job,
`stop` records the final state and the GPU release itself. When a process group with the recorded id is alive but
cannot be confirmed as the job's, the job is `lost`: `stop` signals nothing, says so and exits 1. macOS hides the
environment of its own tools, such as `/bin/sh`, so a group that holds only those cannot be confirmed there.

### `synaptext report [--out FILE]`

```bash
synaptext report                    # Markdown to stdout
synaptext report --out report.md    # write a file; prints a one-line summary
synaptext report --json             # the same rows as data (the rows of results/index.json)
```

`report` builds one row per line of `pipeline/published/targets.csv`:

1. **Record.** Per target, it takes the latest record in `results/<family>/<method>/*.json` that has a
   `comparison` row for its `target_id`. Run ids start with a UTC stamp, so file names sort by time.
   - Smoke records (`*-smoke.json`) are skipped.
   - Subset runs are skipped, with a note: records whose `subjects` (or `n_participants`) cover fewer
     participants than the target's `n` ("10 participants"; else the most any record of the method covers).
     An untagged `--subjects 1` run therefore never replaces the full run. Participants a record lists in
     `excluded_recordings` with a non-empty `reason` count as covered: a full run that leaves recordings out as a
     stated deviation (E4.6: 31 of 33, NEMAR has no S04 or S16) is compared, and a note names it.
   - When the latest full record has no row for a target that an older record has, the older record is used
     and a note names the dropped targets.
   - A row whose `metric` is not the target's `metric_key` is not compared, and a note names both. `synaptext check`
     fails when the latest record with a row for a target holds another metric.
   - A record with `rescored_from` scores the saved outputs of that run again. The newer record is shown, and the two
     count as one run. It takes that run's place in time: a run that started later is shown instead.
2. **Comparison row.** It takes `measured`, the gap and the optional `seed_sd_points` from that row.
   - **Points** (most targets): the gap is `gap_points`, 100 × (measured − published). If it is missing, it
     is recomputed from `measured`, with a note.
   - **Counts** (targets whose `metric_key` ends in an `n_…` component, such as `session_C1.n_sig`): the gap
     is measured − published in counts, from `measured` (else the row's `gap`).
   - **Stale published value**: if the row's `published` differs from the current `targets.csv` value, the
     gap is recomputed from `measured` against the current value, with a note. Without `measured`, the
     state is `stale`.
3. **Tolerance.** It takes `tolerance_points` (points) or `tolerance_count` (counts; default 0, i.e. exact)
   from the experiment whose `family` matches and whose `methods` include the method.
   - A target may set its own `tolerance_points` in `targets.csv` (optional column; empty means the
     experiment's). It replaces the experiment's value for that target only, for papers whose criterion is
     stricter for one metric (E5.2: BERTScore within 1 point, the other metrics within 2). It never creates a
     tolerance: if the experiment has none, the state stays `no_tolerance`.
   - The tol column of the report and the dashboard shows the tolerance actually applied.
   - A target whose value the source does not print sets `computed_from` in `targets.csv` (optional column): the
     printed values and the arithmetic, e.g. `A − B`. Every published cell then reads "<value> (computed by
     the bench: A − B)".
4. **State.** The state names the furthest stage the comparison reached. The id is what `--json` and
   `results/index.*` carry; the label is what a tool shows; the results pages show measured values only, never a state.
   `synaptext dashboard --check` fails while any comparison is in one of the first three.

| Id | Label | When |
|---|---|---|
| `no_comparison_row` | no comparison row | a full record exists, but none has a usable row for this `target_id` |
| `stale` | stale | the row was compared against an older published value and has no `measured` to recompute from |
| `no_tolerance` | no tolerance | there is a row, but no experiment gives a tolerance for the method |
| `not_run` | not yet run | no full (non-smoke, non-subset) record for the method |
| `within_tolerance` | within tolerance | \|gap\| ≤ tolerance |
| `outside_tolerance` | outside tolerance | \|gap\| > tolerance |

The output has:

- one section per family; the gap and tol columns carry their unit (`pts` or `count(s)`);
- a Notes section, when needed. It flags, for example, a target whose published value changed after the run,
  a skipped subset run, targets a newer record dropped, or a record whose `family` or `method` disagrees
  with its directory;
- counts by state at the end (the CLI's own output; public pages print no state counts).

The report is informational, so it always exits 0. If `pipeline/published/targets.csv` does not exist yet, `report`
prints a notice and exits 0. Python's `NaN` and `Infinity` in a record are read as missing values.

Its layout, for one target of an E1.1 record (values shown as placeholders):

```markdown
| target | experiment | condition | metric | split unit | n | published | measured | gap | seed SD (pts) | tol | state | run id |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| nieto-h1-inner-loso | E1.1 | inner | loso | participant | 10 participants | <published> | <measured> | <gap> pts | — | <tol> pts | <state> | <run id> |
```

### `synaptext dashboard [--check] [--out FILE]`

```bash
synaptext dashboard            # write results/README.md, results/index.{json,csv}, README.md's results section, docs/research.md's table
synaptext dashboard --check    # write nothing; fail if any of them is out of date, or a comparison cannot be judged
```

**Results as data.** Next to the page, `dashboard` writes `results/index.json` and `results/index.csv`: one row per
target of `pipeline/published/targets.csv`, from the same report. Columns: `target_id`, `family`, `experiment`,
`experiment_name`, `method`,
`dataset`, `condition`, `metric`, `held_out_unit`, `n`, `published`, `computed_from`, `measured`, `gap`, `gap_unit` (`points` or
`count`), `tolerance` (in the gap's unit), `criterion`, `tolerance_source`, `state` (a state id: `within_tolerance`, `outside_tolerance`, `stale`,
`no_comparison_row`, `not_run`, `no_tolerance`), `seed_sd_points`, `run_id`, `n_runs`, `commit` (the record's
`bench_commit`), `device`, `kind` and `source`. Missing values are empty in the CSV and `null` in the JSON. The CSV keeps
`published` as written in targets.csv; `index.json` also carries `schema_version` (2), the column list, the state
ids and the counts by state, in all and by kind (`published`, `own_prior`), for tools. The format is described in
[docs/results-schema.md](../../docs/results-schema.md). With `--out`, only the page is written elsewhere and the
index and README are left alone.

`--check` also fails while a comparison cannot be judged (`stale`, `no_comparison_row` or `no_tolerance`), naming
each; `synaptext dashboard` still writes the files and prints the same message as a warning.

**The README section.** If README.md has a `<!-- results:start -->` … `<!-- results:end -->` section, `dashboard`
rewrites what lies between the markers. It shows only our own measured values. In order:

- the results figure, `docs/figures/results.svg` with `docs/figures/results-dark.svg` for GitHub's dark theme (a
  `<picture>`), which `dashboard` writes with the section, one sentence that explains it, and one line linking the
  detail figure. The README figure has one row per experiment, its headline: the row marked `headline = true` in its
  panel, or the first. Every headline is drawn on one shared axis, 0 to 1, higher is better: a ring at the row's
  strongest control (the control with the highest value among all of the row's controls, chance included), a filled
  dot at our measured value, a line joining them, and at the right the signed difference, measured minus that control,
  with the control's kind. Rows are grouped by family under display names (no experiment id is visible), and one
  footer line counts, by family, the experiments not yet run. A headline row that is lower-is-better makes
  `dashboard` and `--check` fail, naming the panel and the row;
- the detail figure, `docs/figures/results-detail.svg` with `docs/figures/results-detail-dark.svg`, written with the
  README figure from the same file and linked from it and from results/README.md. What both figures draw is
  declared in `pipeline/figure.toml` (its header comment is the format): one panel per experiment, headed in the
  detail figure by its display name with its id as a small tag, one row per measured quantity, each value a JSON
  pointer into the latest record of a `results/<family>/<method>/` directory (optionally filtered by a run-id tag), a
  list of pointers drawn as their mean. A detail row draws our measured value (a dot, with ±1 seed SD when the
  record has one) against the controls we ran on the same split: chance, permutation null mean, noise / zero /
  shuffled input, input shifted in time against the target, a model trained and tested on noise, a constant
  prediction, another story's responses; each kind has its own mark. A control that produced nothing to score (a null
  value where its `samples` count is 0) is never drawn as a value: with output in none of its values it is a
  labelled no-output mark beside the row ("noise: no output (0 samples)", in the README table, results/README.md and
  docs/research.md too), and with output in some it is their mean and says how many gave none. Every detail row spans its metric's
  whole scale, 0 to 1 (from below 0, rounded down to a tenth, when a value such as a correlation is negative; the
  README figure's shared axis likewise), with better to the right (a lower-is-better axis is turned around, and the row says so), and
  the values are written at the right. Panels are grouped by family (the plan's phase, under the family's name in
  `pipeline/dashboard.toml`) in plan order; a panel whose record does not exist yet says "not yet run", and each
  family covered (`phases` in the file) lists, by display name, its plan experiments that have not started. A display
  name is `name` in `pipeline/experiments.toml`, or, for an experiment only in the plan so far, `name` in
  `pipeline/dashboard.toml`'s `[experiment."<id>"]`. A pointer that does not resolve to a number in an existing record
  makes `dashboard` fail, so nothing is drawn from a guess; the one value the file may give itself is a nominal chance
  level (`value`, with a `note`). Each SVG is text with no timestamp, so `--check` compares all four like the other
  files; without `pipeline/figure.toml` there is no figure and the section says "No measured values yet.";
- inside a collapsed `<details>`, the same values as a table: experiment (its display name, linked to its anchor in
  results/README.md), measured quantity, metric and direction, measured value, our controls, held-out unit, runs;
- one link line, "Every experiment run, with its runs and records", to results/README.md, `results/index.csv` (named as
  the data table that also holds the published values the checks use) and, when
  `pipeline/dashboard.toml` has a `[site]` table (`url` and `repository`), the results site (`synaptext site`).

It gives no published value, gap, tolerance, state, count of comparisons, percentage, emoji or raster image. A README
without the markers is left alone and gets no figure. `--check` needs no browser. The `[own_prior]` table of
`pipeline/dashboard.toml` (`title`, optional `note` and `source`, each one line) titles the comparisons with our own
earlier values on results/README.md; without it the title is "Comparisons with our own earlier values".

### `synaptext site --out DIR`

Experimental: the site's pages and data may change in any release ([docs/stability.md](../../docs/stability.md)).

```bash
synaptext site --out /tmp/synaptext-site                       # then serve it, e.g. python3 -m http.server -d /tmp/synaptext-site
synaptext site --out /tmp/synaptext-site --json                # {"command": "site", "ok", "out", "quantities", "not_run", "experiments", "experiments_in_records", "records", "doc_pages", "commands", "doc_pages_left_out", "commit"}
```

The first line it prints, and the counts of `--json`, are what the page shows: `quantities`, the measured values (the
index rows with a value and the quantities of the measured-only experiments); `not_run`, the rows not yet run;
`experiments`, the experiments with a value on the page; `experiments_in_records`, those run whose values are only in
their run records (the coverage table's "run; its values are in its run records"); `records`, the run records, smoke
runs left out. A test reads the same numbers back from the built page.

Builds the results site from `docs/site/`, `results/index.json` (schema version 2) and the run records. The site shows
measured values only (`docs/protocol.md` §1): no published value, gap, tolerance or within/outside state. The index
rows are read without those fields, the data is written from an allowlist and the records are not copied. The page
is `docs/site/index.html` with its generated parts filled in: the count line (measured quantities, experiments and runs,
and the same for the leakage audit), the filters, one table row per measured quantity grouped by family and
experiment (the `own_prior` rows in a section of their own) with its spread across seeds and a strip on its group's
scale, a link to the community board, and the coverage table. `docs/site/community.html` becomes the board: one overview
row per submission under `results/submissions/` (value with its spread across seeds, chance or null, real minus each
control, tier, preregistration, test uses, submitter, licence), in order of kind, protocol and date and never ranked,
then each submission's block with how to cite it. Every value of the tables is in the HTML itself; the ES modules in `docs/site/assets/` add the filters,
the row drawer (runs, code, patches, data, split, seeds, hardware, wall time) and the control charts, with d3 7.9.0
vendored in `docs/site/vendor/d3/`. Next to the page it writes `data/site.json` and `data/measured.csv`, with every row of the page's tables. Each experiment
is headed by its display name (`name` in `pipeline/experiments.toml`), with its id as a small grey tag; the id stays
the key of the anchors, the data and the links. Family names and order, each experiment's method label, the
own-prior title and the repository address come from `pipeline/dashboard.toml`. The build fails when a row names a run whose record is missing, when the template lacks
one of its markers, or when the index has another schema version. No clock is read: one commit gives the same files.
GitHub Pages serves the site (`.github/workflows/pages.yml`); see `docs/site/README.md`.

**The documentation pages** (`src/report/docs.rs`), under `docs/` next to the results page, from `docs/site/docs.html`:
README.md, AGENTS.md, CONTRIBUTING.md, every `docs/*.md` but docs/README.md, every `docs/design/*.md`, this guide, and two references. No page shows a published value: a page with a
number of `pipeline/published/targets.csv` (as written, or as a percentage) on a line that says "published", "reported" or
"paper" is left out, listed on stderr and in `doc_pages_left_out`, and links to it go to the repository (today
none is); README.md, AGENTS.md, CONTRIBUTING.md and this guide stop the build instead. A
number that only looks like one goes in `ALLOWED` of `src/report/docs.rs`, with the reason. The **CLI reference** (`docs/cli.html`) is built from the CLI's own definition: every command and
subcommand it offers, with its usage, every argument and flag with its help, default and values, and a link to this
guide's section on its JSON document; this guide's "JSON output and exit codes" section heads it. The **Python API
reference** is `docs/python-api.md`, which `scripts/docs/python_reference.py` writes from the source
(`--check` exits 1 when it is stale; `tests/test_python_reference.py` runs it). Markdown is rendered as GitHub renders
it, headings with GitHub's anchors. A relative link to a rendered page goes to its page, one to an image is copied
under `docs/files/`, and one to any other path of the repository goes to it on the repository's host at the build's
commit. The build fails when a link names a path the repository does not hold, when a command the CLI offers is not
named in this guide, or when any local link of any page the build wrote (the results page too) names a file the site
does not have or an anchor its page does not hold. Nothing is loaded from another host.

**The open-problems table.** If docs/research.md has a `<!-- open-problems:start -->` …
`<!-- open-problems:end -->` section, `dashboard` rewrites it from the same figure rows (`src/report/open_problems.rs`).
There is one row per quantity of the figure: the measured value, the controls it is separated from and those
it is not, and an "Open" statement built from those two lists. A value is separated from a control when it is better
by more than twice its seed SD and at least 0.01 on the 0–1 scale; the page says so, and calls it a screen, not a test.
Above the table, three lines name the experiments by where they stand against the same model given noise, zero or
shuffled input: no quantity separated, no such control run yet, or at least one quantity separated from all of them.
Each experiment there also says how many of its quantities are separated from their reference: the permutation null
when the row has one (named by the control's `note` in `pipeline/figure.toml`, such as "pairing null within
participant"), else chance, and in both cases a constant prediction where one was run. No published value, gap or tolerance appears. `--check` fails when the table is stale.

**results/README.md.** `dashboard` writes one page of measured values only (`docs/protocol.md` §1): no published value,
gap, tolerance or within/outside-tolerance state, and no plan. It has:
1. **At a glance**: "{e} experiments, {q} quantities: {m} measured, {i} not yet run; {r} runs" for the methods'
   experiments (measured and not yet run count quantities), and the same for the comparisons with our own earlier
   values under the `[own_prior]` title.
2. **One section per family**, in the order of `[[family]]` in `pipeline/dashboard.toml`, then the leakage audit.
   Each experiment is headed by its display name (`name` in `pipeline/experiments.toml`) with its id as a small tag
   (`<sub>E2.1</sub>`), has an anchor (`results/README.md#E2.1`, which README.md's table links), and a line with its method
   label, data, held-out units, how many quantities are measured, its run records (linked) and seeds, then how its
   null is built (`null` of `[experiment."<id>"]` in `pipeline/dashboard.toml`, one line), and one row per
   measured quantity: condition, metric, held-out unit, n, measured value, ± one SD across seeds, how many runs
   have a value for it (`runs` of the index) and the latest run. Our controls (noise, zeros or shuffled input,
   permutation nulls, stricter held-out units) are rows of their own: under the rows, the quantities
   `[[experiment."<id>".quantity]]` of `pipeline/dashboard.toml` names from the experiment's latest run record, or
   from the latest whose file name ends in `-<tag>.json` ("Also in the run record", E2.5's drops between two splits);
   a quantity with `below`, a control's preregistered bound, shows per value whether it held and the page counts the
   values at or above their bound. Then come the README figure's rows for the experiment with every control
   `pipeline/figure.toml` gives on the same split, the participants above their own permutation null where the row
   counts them (`above_null`), and the number of run records that measured each (README.md's "Runs" counts the
   same). An experiment with no published value and no figure panel whose values `pipeline/dashboard.toml` names
   (E5.5) has a section of its own with those values. Under the tables come the experiment's setup
   notes (`setup_differences`), without those that cite the paper, a table or figure, or a published value (they
   carry the paper's numbers and stay in the index and the record), with a count of those left out.
3. **Not in the tables above**: the experiments of `pipeline/experiments.toml` with nothing measured in the
   index, by display name, each as run (its values are in its run records), ready to run, or not yet run.
4. **Sources**.

Published values stay as data in `pipeline/published/targets.csv`, the records and `results/index.json`, where the toolkit's
checks use them. A test asserts that no published value, gap, tolerance or state reaches the page.

`dashboard` still reads `docs/experiments.md`: every status cell in a table must start with one of the four legend marks
(✅ 🟨 ⛔ ⬜), and a missing mark, a row whose cell count differs from its header, an ID under the wrong phase or a
repeated ID is an error. It warns about each experiment whose status differs between `docs/experiments.md` and
`pipeline/experiments.toml`, or that only the latter lists. The page carries no timestamp: the same inputs give the
same bytes, which is what `--check` compares.

### `synaptext doctor`

```bash
synaptext doctor           # text
synaptext doctor --json    # the same facts and readiness as one document
```

`doctor` downloads and builds nothing. Besides reading the machine, it asks every family's `setup.sh env|prepare
<id> --check`; those source the family's env file, which can create cache directories in the workspace (or in a
throwaway one when there is none). It reports:

- the machine: OS, architecture, CPU cores, memory, and GPUs from `nvidia-smi` (index, name, memory; a machine
  without `nvidia-smi` simply has no GPU);
- the workspace paths and where they came from, the profile, and free disk at the workspace against the
  profile's floor;
- tools: `git`, `curl`, `uv`, `cc` (a C compiler), `aria2c` (listening_meg and reading_eeg model downloads) and
  `nvidia-smi`, with their versions or `MISSING` and what needs them;
- per experiment, its readiness on this machine (`readiness`):
  - `blocked`, with the reasons: the experiment is `planned`, its module is missing, it fails `synaptext check`'s
    resource checks, it needs more GPUs than the machine has, no card has its `gpu_mem_mib`, the workspace disk
    is below the floor, `uv` is missing to build the core env, a Dryad download token is not set, or the family's
    `setup.sh` says this machine cannot do a step (its `--check` exits 3, with the script's reason);
  - `needs_setup`: only env, data or family setup steps are missing (listed);
  - `ready`: env built and data verified;
  - and whether `synaptext measure` supports it (`measure`), with the reason when it does not.

For a family with `families/<family>/setup.sh` (the contract in [families/SETUP.md](../../families/SETUP.md)),
`doctor` asks the script about each of the family's experiments that is not `planned`: `setup.sh env <id> --check`
and `setup.sh prepare <id> --check`. These checks build and download nothing. Without a workspace they run in a
throwaway one, so they only say which experiments the script covers (it exits 2 for the others).

It also notes when an experiment starts more threads than the machine has cores (it runs, slower), and which
cards have enough memory for a GPU experiment. Whether a card is idle or "not full" is decided by `synaptext run` at
launch, not by `doctor`.

### `synaptext setup core`

```bash
synaptext setup core           # the workspace, then <workspace>/envs/core with uv from pypi.org
synaptext setup core --json    # the same, one document on stdout; uv's output goes to stderr
synaptext setup core --extra nibabel --extra h5py   # also the optional extras some data readers need
```

Runs the first two steps of `measure` (`workspace` and `env:core`, the same code) without an experiment: the env
gets `pyproject.toml`'s packages on Python 3.11, and it is done when it imports them. A second call checks and
builds nothing (both steps `already_done`). It asks nothing, with or without a terminal. Exit 0 when the env is
ready; 1 when a step failed, or when uv is missing (the error says how to install it). `audit` uses this env by
default. `--extra <name>` (repeatable) adds a third step, `extra:<names>`, that installs `pyproject.toml`'s optional
extras of that name and is done when the env imports them: `nibabel` (NIfTI headers, for fMRI) and `h5py` (H5
recordings and `.hf5` fMRI responses). `synaptext data add` names the extra a reader needs (docs/data.md).

### `synaptext measure <experiment> [--gpu N] [--yes]`

```bash
synaptext measure E1.1                # asks before downloading when stdin is a terminal
synaptext measure E1.1 --yes          # no question; the datasets are still listed with size and licence first
synaptext measure E1.1 --yes --json   # one document on stdout; never prompts (exit 4 without --yes)
```

`measure` does, in order:

1. **Doctor checks** for this experiment. If `measure` does not support it, or the machine cannot run it, it
   stops with exit code 3 and the reasons. A GPU experiment needs `--gpu N` (one per card it uses).
2. **Steps**, each skipped when already done, so running the command again resumes:
   - `workspace`: create `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS` (and, for the local profile, the reservations
     file in the workspace);
   - `env:core`: `uv venv --python 3.11 $SYNAPTEXT_ROOT/envs/core` and `uv pip install --index-url
     https://pypi.org/simple -r pyproject.toml`. Variables that point uv or pip at a mirror (`UV_INDEX_URL`,
     `UV_DEFAULT_INDEX`, `UV_EXTRA_INDEX_URL`, `UV_INDEX`, `UV_PYTHON_INSTALL_MIRROR`, `PIP_INDEX_URL`,
     `PIP_EXTRA_INDEX_URL`) are removed, so packages come from pypi.org and the Python build from GitHub. Done
     when the env imports numpy, scipy, scikit-learn, mne, pyriemann, joblib and pandas;
   - `setup:env` (only for a family with `families/<family>/setup.sh`): `setup.sh env <id>`, the family's upstream
     clones, Python envs and model weights. It downloads (for reading EEG about 10–25 GiB of packages and
     weights), so it is confirmed first, as a dataset is: `measure` prints `setup.sh need <id>` (envs, the GiB the
     experiment's setup writes in all, the CUDA version) and runs the step only after `--yes` or a "y" on the
     terminal; without either it stops with exit 4 and status `needs_confirmation`, before anything is set up.
     The `--yes` given after it also covers the data steps, so its question and `detail` also list each dataset
     still to download, with its licence, destination and size (below). `need` covers every tool of the
     experiment's setup (env, data and prepare), and it runs once per invocation, before the first question: here, or
     at the first data step when the env was built before. When it reports a missing tool (`"ok": false`), that step
     stops with exit 3 and the script's install hint before it asks, even with `--yes`. `need` reports the tools of
     all three steps as one list, so with the env already built a tool only the env step uses (`uv`, `git`) still
     stops the run at the first data step: install it, or run the remaining `setup.sh` steps by hand.
     Done when `setup.sh env <id> --check` exits 0;
   - `data:<dataset>`: print the description, licence and destination, run `synaptext fetch <dataset> --dry-run`
     (remote listing and size), then download only after `--yes` or a "y" on the terminal. When the env is
     already built (another experiment of the family built it), this is the first stop, and the `--yes` after it
     downloads the later datasets too: its question and `detail` name each of them as well. A dataset's own step
     always lists it afresh (its disk verdict changes as the env is built and earlier datasets download); a question
     that names it as a later download uses a listing already made in this invocation. A dataset whose listing fails
     is named with its description. `synaptext fetch` resumes,
     verifies sizes and checksums, and writes the manifest. For a family with `setup.sh`, the download is
     `setup.sh data <dataset>` with `SYNAPTEXT_YES=1` (the family's faster path, which ends with
     `synaptext fetch <dataset> --verify-only`). Done when the manifest is complete;
   - `setup:prepare` (a family with `setup.sh`): `setup.sh prepare <id>`, the derived files the run reads. Done
     when its `--check` exits 0;
   - `run`: `synaptext run <id> --foreground [--gpu N] [-- <args>]` with every gate. Done when it exited 0 and a new non-smoke
     record appeared in the experiment's `results/<family>/<method>/`; the record paths are kept in
     `$SYNAPTEXT_RUNS/_measure/<id>.json`, so a second invocation does not run it again (delete that file to re-run). A
     `$SYNAPTEXT_RUNS/_reproduce/` directory, from the command's old name, is moved to `_measure/` once, with one line
     on stderr, so a run started before the rename resumes.
3. **Report**: the experiment's rows of the published-vs-measured report (the `synaptext report` rules), each
   with its state.

Exit 0 only when the run finished and a record was written. The workspace variables and the profile
(`SYNAPTEXT_PROFILE`) are passed to every subprocess, so `synaptext fetch`, `synaptext run` and the run script see the same workspace and rules.
A family `setup.sh` also gets `SYNAPTEXT_BIN` (this `synaptext`), `SYNAPTEXT_MIN_FREE_GB` and `SYNAPTEXT_JOBS` (the profile's
`[disk] min_free_gb` and `[fetch] jobs`) and `SYNAPTEXT_REASON_FILE`. When it exits 3 (this machine cannot do the step)
`measure` stops with exit 3 and status `cannot_run_here`; 4 (a download needs approval) gives exit 4; 2 (usage)
is a bug in `synaptext` or the script and gives exit 1. The step's `detail` is the line the script wrote to
`SYNAPTEXT_REASON_FILE`.

The run gets the experiment's `args` and `gpu_args`: `--device cuda` for E1.6 and E2.1–E2.6 (the E2 runners default to
`--device cpu`), and `--grad-ckpt t5` for E2.4 and E2.5, whose `gpu_mem_mib` was measured with it.
The core env's packages are not pinned (pyproject.toml), so a measured run may use newer library versions
than the recorded run; each record lists the versions it ran with.

**Supported experiments.**

- Every experiment that is not `planned`, that the table below does not list and that a family `setup.sh` covers (the
  contract in [families/SETUP.md](../../families/SETUP.md): `env`, `data`, `prepare`, which `measure` runs; `need`, which
  prints the tools, disk and CUDA version an experiment's setup needs; `lock`, for maintainers, never called by
  `synaptext`). Today:
  - E1.1–E1.8, inner-speech EEG, through `families/inner_speech_eeg/setup.sh`: dataset ds003626 from OpenNeuro,
    6.8 GB (CC0). E1.1–E1.5, E1.7 and E1.8 run on the core env, CPU only. E1.6 (EEGNet) runs in
    `inner_speech_eeg_cu128` (torch 2.7.1+cu126; the name is historical) on one card with `--device cuda`.
  - E2.1–E2.6, reading EEG, through `families/reading_eeg/setup.sh`: ZuCo 1.0 about 31 GB, and for E2.1, E2.3 and
    E2.6 also ZuCo 2.0 about 68 GB; one card of 15–17 GiB (`gpu_mem_mib`), E2.6 eight cards of 40 GiB.
    `measure` runs E2.3–E2.5 as one job on one card, seeds and models one after another; the project's cluster job
    (`families/reading_eeg/azure_zuco.sh`) spreads them over cards.
  - E4.1, E4.2 and E4.3, listening MEG, through `families/listening_meg/setup.sh`: LibriBrain about 60 GB
    (CC BY-NC 4.0), one card; E4.3 (MEG-XL, all three seeds in one job, which fills its preprocessing and T5
    caches itself) needs a whole 80 GB card.
  - E9.1, the Universal Brain Model Base on NeuralBench-EEG typing, through `families/foundation/setup.sh`: DECOMEG
    EEG from Hugging Face, 12.79 GB, and the Base checkpoint, 0.52 GB (both CC BY-NC 4.0, used at run time, never
    redistributed); env `foundation_ubm` (torch 2.10.0+cu126). `measure` runs its eight units (two adaptations ×
    three seeds, two controls) one after another on one card (peak 5.4 GiB); the project's cluster job
    (`families/foundation/azure_ubm.sh`) puts one unit on each of eight cards.
  - E9.3, the Universal Brain Model Base on NeuralBench-EEG speech, through `families/foundation/setup.sh`: Brennan &
    Hale 2019 EEG from NEMAR nm000180, 2.89 GB (CC BY 4.0), with its electrode file (1,398 bytes), laid out for
    NeuralFetch's loader; w2v-BERT 2.0, 2.32 GB (MIT), and the Base checkpoint, 0.52 GB (CC BY-NC 4.0), used at run
    time, never redistributed; env `foundation_ubm`. `prepare` runs on a card (the w2v-BERT extraction); `measure`
    runs the eight units one after another on one card (peak 12.7 GiB); the project's cluster job puts one unit on each of
    eight cards.
  - E10.1 and E10.2, intracranial ECoG / sEEG, through `families/intracranial/setup.sh`. E10.1: Verwoert et al.
    2022 sEEG from OSF nrgx6, one zip of 2.79 GB (CC BY 4.0); env `intracranial_verwoert` (torch 2.7.1+cu126), one
    card (8 GiB). E10.2: Angrick et al. 2024 ECoG from OSF 49rt7, about 4.06 GB (CC BY 4.0); env
    `intracranial_angrick` with the authors' LPCNet build (`need` lists the C compiler); one card and 48 cores, since
    the run trains the three seeds at once and then replays the three closed-loop sessions in real time, six
    replays at once (57 min in the project's cluster job on one A100 node).

Supported means wired: the steps exist and the family script says it covers the experiment. Run end to end on a
fresh machine so far: E1.1, E1.5 and E2.2, in one clean-machine job on 2026-12-11
(`tests/fresh_measure_azure.sh`). The outsider there has a new home directory,
`env -i`, no `SYNAPTEXT_*` variables and nothing but git, uv and Rust; it runs the README's Quick start block as written,
`synaptext doctor`, `synaptext measure E1.1` without `--yes` (exit 4, before any download), then `synaptext measure <id> --yes --json`
for each experiment (`--gpu 0` for E2.2) and the same call again. Every call exited as expected, the second call
found all six steps `already_done`, and each new record equals main's (20261210T232609Z-h1, 20261204T045857Z-h3,
20261204T131905Z-e22) in every number of its `summary`: 50, 8 and 782 values. Wall time: Quick start 39 s; E1.1
32 min with the 7.2 GB download; E1.5 6 min; E2.2 4 h 35 min, of which 15 min were its env, ZuCo 1.0 (29.7 GB) and
the derived files, and 4 h 19 min the run on one card. The records are kept in that job's log, not committed. The
other supported experiments have not been run through `measure` yet. `synaptext doctor` and `--json` say which:
`measure.run_end_to_end` is true, with `run_end_to_end_job` and `run_end_to_end_commit`, for these three only
(`recipes::RUN_END_TO_END`).

The others are not wired, and `measure` and `doctor` say why:

| Experiments | Why not |
|---|---|
| E5.2–E5.6 | `families/semantic_fmri/setup.sh` covers them, but `synaptext run` runs the default stage `all`, which leaves out `models` (the subjects' word-rate and encoding models, a separate GPU fit; E5.6 also `models-imagined`), so decoding would stop on missing files; E5.4 recomputes from E5.2's and E5.3's saved scores. They are wired together with an end-to-end run (`recipes::NOT_FINISHABLE`, checked before the status, so they stay here now that they are done) |
| E4.4, E4.6 | `families/listening_meg/setup.sh` covers them, but `synaptext run` runs `--stage all` (train, then eval), which needs the feature cache of run_brainmagick.py's CPU-only `--stage prepare`, a stage no step runs yet (`recipes::NOT_FINISHABLE`, checked before the status, so E4.6 stays here now that it is done) |
| E4.5 | `families/listening_meg/setup.sh` sets it up as E4.4 (same env, data and prepare step), but `synaptext run E4.5` alone runs none of its controls: they are the stages of `pipeline/pipelines/e45_brainmagick.toml` and `run_e45_megxl.py`, which re-score E4.4's saved evaluations and E4.3's saved test predictions. E4.4 is not finishable yet, and `measure` has no step that runs an experiment's prerequisites first (`recipes::NOT_FINISHABLE`) |
| E4.12 | `synaptext run E4.12` runs one part of it and stops when no part is named: the experiment is the stages of `pipeline/pipelines/e412.toml`, and its aggregate re-scores E4.3's saved test predictions (`recipes::NOT_FINISHABLE`) |
| E4.10 | a memory probe for E4.3 with no published value: a smoke run (1% of the training data, 1 epoch) that measures the training peak and writes a smoke record, and `measure` finishes only when the run writes a new non-smoke record. With `families/listening_meg/setup.sh`: `setup.sh env E4.10`, `SYNAPTEXT_YES=1 setup.sh data libribrain`, `setup.sh prepare E4.10`, then `synaptext run E4.10 --gpu N`, runs the probe itself (`recipes::NOT_FINISHABLE`) |
| the `planned` experiments (E4.15, E9.2) | their runs are not set up yet |
| an experiment its family's `setup.sh` does not cover | the script's usage line (its `--check` exits 2) |
| a family without `setup.sh` | `families/<family>/setup.sh` does not exist |

### The dev layer: `synaptext dev`, `synaptext train`, `synaptext test`, `synaptext compare`

The development layer ([docs/design/dev-layer.md](../../docs/design/dev-layer.md)) runs a changed version of a
measured method (a *variant*: other knobs, a replaced class, commits on a fork of the upstream tree) against its
*anchor* (the card's measurement recipe on the pinned tree), same protocol, same seeds, same machine. It never
touches the measurement path: dev records go to the project's `records/` and to `$SYNAPTEXT_RUNS/_dev/`, never to
`results/`, and `synaptext check` fails on a dev record under `results/`.

```bash
synaptext dev new ~/proj --from wang_bart --fork        # bench-project.toml, configs/wang_bart_<protocol>.toml, fork/
synaptext dev check ~/proj/configs/wang_bart_zuco1-srnrtsr-disjoint-2.toml
synaptext train ~/proj/configs/<c>.toml --anchor --gpu 0 --gpu 1 --gpu 2   # the anchor: 3 seeds, val
synaptext train ~/proj/configs/<c>.toml --gpu 3 --gpu 4 --gpu 5            # the variant
synaptext compare ~/proj/records/<c>/<run_id> --split val                  # exploratory
synaptext dev prereg ~/proj/configs/<c>.toml --hypothesis "..."            # before the first test use
synaptext test ~/proj/configs/<c>.toml --run <run_id> --gpu 3 ...          # counted in .bench/ledger.jsonl
synaptext compare ~/proj/records/<c>/<run_id> --split test
```

- **Project.** `bench-project.toml` (the project's name), `configs/<name>.toml` (base, protocol, `[code]` fork /
  replace / declare, `[knobs]`, `[run] seeds`, `[checkpoints] keep`, `[compare]`), `records/`, `fork/` and the state
  directory `.bench/` (the test-use ledger and the frozen `[compare]` blocks). A config may not be named `anchor`.
- **Resolution** (`dev check`, and the first step of `train` / `test`): the knobs against the card's (types, protected
  keys), the replaced symbols against the card's `hooks.replace`, the seeds and checkpoints, the fork (clean, its
  `synaptext/upstream` tree is the card's `upstream_tree`, edits to protected paths declared), or for the anchor the pinned
  clone (a card with no patch series) or the patched worktree `upstream/_patched/<dir>` (its staged tree must be the
  card's `upstream_tree`). The resolved config (`synaptext.dev_resolved/1`, docs/design/dev-layer.md 3.12) names everything a run depends on; its
  hash of the anchor's inputs is the anchor key, under which the anchor's runs are kept
  (`$SYNAPTEXT_RUNS/_dev/_anchors/<key>/<run_id>/`). A variant's raw outputs go to `$SYNAPTEXT_RUNS/_dev/<project>/<config>/<run_id>/`
  and its records to `<project>/records/<config>/<run_id>/<split>/` (`record.json`, `units.jsonl.gz`).
- **Stages.** Every stage is a job of the same registry as `synaptext run`, behind the same gates, running the card's
  driver (`[driver] module`) in the core env: `prepare` and `record` on CPU, one `train` / `test` job per seed on one
  card (the card's `resources.gpu_mem_mib` sizes a shared card); with fewer cards than seeds, the seeds queue.
  `--resume <run_id>` continues a run whose config still resolves the same; `--run-id <id>` starts the run under
  that id, or continues it when it exists (pipelines fix their ids up front: `pipeline/pipelines/dev_m1a.toml`);
  `--dry-run` shows the plan. A fork's clean check ignores untracked Python bytecode caches (`__pycache__/`, `*.pyc`),
  which running the code writes into it. One run evaluated on test again counts once in the ledger.
- **Test use.** `synaptext test` appends to `.bench/ledger.jsonl` before it starts, and a config's first test use freezes its
  `[compare]` block (`.bench/frozen/<config>.json`); a later change to it is refused. The test and its comparison use
  the frozen block, also when it was changed after the training. `compare` passes the counts on.
- **Shared anchors.** An anchor run serves every project whose configs give its anchor key: each of them may test it or
  continue it with `--resume`, and it keeps the resolved config it was trained with.
- **Preregistration** (`dev/prereg.rs`; `synaptext dev drift` is in `dev/compare.rs`). `synaptext dev prereg <config> --hypothesis TEXT [--direction better|worse|different]` writes
  `.bench/prereg/<config>.json` (`synaptext.prereg/1`). The file holds the hypothesis, the direction, the headline metric,
  the protocol id and sha256, the `[compare]` block and its sha256, and `frozen_utc`. Its `sha256` covers all but
  the time. It is refused after the config's first test use, and never changed.
  A hypothesis holds at most 500 characters, the longest text `synaptext submit` packages; `dev check` warns about a
  longer config `description`.
  - `synaptext test` refuses a config whose `[compare]` block is no longer the preregistered one, and writes the
    preregistration's sha256 into its ledger line.
  - `synaptext compare` reports `preregistration.state`: `before_first_test_use` (the ledger's first test use of the
    config carries its sha256), `after_first_test_use`, or `none`. It also reports `headline_matches`.
  - A comparison without a preregistration is reported as such; its outcome is unchanged.
- **Compare** calls `python -m synaptext.compare` (core env) with the locked rule of the protocol: the paired swap
  test per unit or per reference text (`compare.unit`), Holm over the primary metrics, the outcome on the headline metric, the difference-in-differences
  against each brain-specific control (zero and shuffled input for `zuco1-srnrtsr-disjoint@2`; a DiD passes only above
  both arms' seed SDs of real − control), and the per-participant
  counts with a row per participant. Val comparisons are exploratory. For an anchor evaluated on test, it adds the
  drift rows (also `synaptext dev drift <anchor run>`).
  - Each cell of the anchor's record (upstream's own scorer, mean over seeds) is compared with our measured record
    of the protocol's `[drift] experiment` (E2.5), with the gap in points and within or outside the tolerance.
  - The cells come from the anchor's record, the record cell from `drift.cells`. A fixed key there (E4.1's `all`,
    for a record without cells) is compared with the protocol's real cell only.
  - `drift.state` is `checked`, with `outside` listing the cells outside the tolerance, or `unreferenced` with a
    `reason`: the protocol has no `[drift]`, its `drift.cells` has no entry for the method, or the checkout has no
    record of the experiment whose summary has one of those cells.
- **JSON.** `dev new`: `{"command": "dev new", "project", "dir", "config", "method", "protocol", "fork"}`;
  `dev check`: `{"problems", "warnings", "resolved"}` (exit 1 with problems); `dev setup`: `{"built", "method",
  "protocol", "dataset", "root", "setup"}`; `train`: `{"kind", "config", "run_id",
  "raw", "records", "seeds", "record", "anchor_key"}` (with `--dry-run`, `"plan"`); `test`: `{"kind", "config",
  "run_id", "records", "record", "test_use"}`; `dev prereg`: `{"config", "written", "path", "preregistration"}`;
  `dev drift`: `{"ok", "exit_code", "anchor", "method", "protocol", "drift": {"state", "experiment", "record",
  "tolerance_points", "outside", "rows"}}`; `compare`: `{"exit_code", "variant", "against", "request", "result",
  "drift", "preregistration", "tuning": {"tuned", "tunes", "trials", "attempts", "configs_on_val": {"variant",
  "anchor"}}}`, where `result` is synaptext.compare's document ([docs/compare.md](../../docs/compare.md)). Progress
  lines go to stderr.
- **Submit.** `synaptext submit <records/<config>/<run_id>>` packages the tested run for a pull request to
  `results/submissions/<family>/<slug>/` ([docs/submit.md](../../docs/submit.md)); `synaptext check` validates every submission, and
  `synaptext dashboard` / `synaptext site` show them under Community results (the site on its community board,
  `community.html`), apart from the measured values. JSON:
  `{"kind", "family", "slug", "dir", "tier", "files"}`.
- **Recompute.** `synaptext recompute [DIR...] [--mark]` runs `synaptext.compare` again on each dev submission's own
  records and sidecars (staged in a temporary directory), under the rule of the protocol its `compare.json` names. The
  rule is read from this checkout's protocol file, whose sha256 must be the one named. It checks the outcome, rule,
  seeds, units and statistics against the stored result at a relative tolerance of 1e-9 (`submit/recompute.rs`); one
  that the stored result lacks is a difference.
  `--mark` sets a matching submission's tier to `recomputed`. `scripts/azure/pytest.sh` runs it on every submission.
  JSON: `{"submissions": [{"dir", "kind", "tier", "status", "differences", "n_differences", "reasons", "marked"}],
  "counts"}`; exit 1 when one differs or cannot be recomputed.

## The `pipeline/` formats

### `pipeline/bench.toml`: resource rules

The rules of profile `site`. `pipeline/profiles/local.toml` (the default) and every other profile have the same
keys; see [Workspace and profiles](#workspace-and-profiles).

| Key | Meaning |
|---|---|
| `cpu.budget_cores` | All bench jobs together may use at most this many cores (the sum of `procs × cores_per_proc`). |
| `cpu.threads_per_proc` | Default thread cap per BLAS/OpenMP pool (`OMP_NUM_THREADS` and friends). It sets the environment only; it is not what the gate counts. |
| `cpu.cores_per_proc` | Default cores one worker process counts against the budget. 3 in the example profiles: with 2 threads per pool, a worker with capped pools still keeps about 3 cores busy. |
| `cpu.nice` | Nice level of every job (0..=19). |
| `gpu.reservations` | Optional. Reservations file: a relative path is under the workspace (`GPU_RESERVATIONS.md` in the local profile); a shared machine names the file its users share. Read for `GUARD_RESERVED:`; append only. Unset (as in the `site` example): no notes and no `GUARD_RESERVED:` check. Run scripts outside `bench run` (`synaptext/gpu.py`) use `SYNAPTEXT_GPU_RESERVATIONS`, else the same workspace file, and `SYNAPTEXT_GPU_NOTE_TAG` (default `synaptext`). |
| `gpu.idle_mib` | A card using this much memory, or running any compute process, counts as busy. |
| `gpu.share.*` | Optional. When set, a busy approved card may be shared if it is not full: at least `max(min_free_mib, gpu_mem_mib + headroom_mib)` free, and mean utilization over `util_samples` readings `util_interval_ms` apart at most `max_util_pct`. Without it, only idle cards pass. |
| `gpu.approved` | Cards bench jobs may use. `SYNAPTEXT_GPU_APPROVED=4,5` replaces the list. |
| `gpu.note_tag` | The tag that starts each reservation note (`synaptext` in the local and Azure profiles). |
| `disk.min_free_gb` | Never let a download take the disk below this, in GiB (the unit `df -h` shows). `synaptext run` refuses to start below it too. |
| `fetch.jobs` | Parallel transfers per dataset (1..=16). |
| `fetch.retries` | Retries per file, with exponential backoff. |
| `fetch.connect_timeout_s`, `fetch.read_timeout_s` | HTTP timeouts. |

### `pipeline/experiments.toml`: what `synaptext run` can launch

One `[[experiment]]` table per experiment. Ids follow `docs/experiments.md`; targets are rows of
`pipeline/published/targets.csv`, and tolerances are set here (`tolerance_points`) or on a target row.

```toml
[[experiment]]
id = "E1.1"                                   # unique; used on the command line
title = "H1 split unit: Riemannian tangent space + LR (trial-CV / session held-out / LOSO)"
name = "Held-out unit: trial vs session vs participant"   # display name on the results surfaces; required
issue = 2                                     # optional: the run issue
family = "inner_speech_eeg"                   # families/<family>/ and results/<family>/
env = "core"                                  # Python at $SYNAPTEXT_ROOT/envs/<env>/bin/python
module = "families.inner_speech_eeg.run_h1"   # run as `python -m <module>` from the repo root
args = ["--perm", "1000", "--jobs", "10"]     # optional
procs = 10                                    # worker processes the command starts; must equal its --jobs
# threads = 2                                 # optional; thread cap per BLAS/OpenMP pool (default cpu.threads_per_proc)
# cores_per_proc = 3                          # optional; cores one worker counts (default cpu.cores_per_proc)
gpus = 0                                      # optional; cards needed, each passed with --gpu
datasets = ["ds003626"]                       # names in pipeline/datasets/; their manifests must be complete
methods = ["riemann_lr_h1"]                   # results/<family>/<method>/ directories this experiment writes
tolerance_points = 0.5                        # fixed before running; required unless planned
# tolerance_count = 0                         # optional; for count targets (n_sig), in counts (default 0: exact)
# gpu_mem_mib = 20480                         # optional; expected peak per card: sizes a shared card, exported as SYNAPTEXT_GPU_MEM_MIB
# gpu_args = ["--device", "cuda"]             # optional, with gpus; passed after args. No card and no --jobs in it
status = "done"                               # planned | ready | done
# finding = "..."                            # optional; what the result shows, for synaptext dashboard
```

**`cores = procs × cores_per_proc`** is what counts against `cpu.budget_cores`. The example above uses
10 × 3 = 30 cores. `threads` only caps the thread pools; `synaptext run --procs N` counts N × `cores_per_proc` for
that run and rewrites the `--jobs` value in `args`.

### `pipeline/pipelines/<name>.toml`: what `synaptext pipeline` runs

```toml
description = "E4.3 MEG-XL: CPU prepare, one seed per card under one run id, CPU aggregate"
card_stagger_s = 0              # optional; card k is first handed out k x this many seconds after the start

[select]                        # optional; runs a subset
env = "ZUCO_EXPERIMENTS"        # its words select stages; unset or empty: `default`
default = ["E2.3", "E2.4", "E2.5"]

[[run_id]]                      # {run_id:R43}: created once, kept in $SYNAPTEXT_RUNS/_azure/<file> as R43=<stamp>-<tag>
name = "R43"
file = "e43_run_id"
tag = "megxl"

[[stage]]
name = "e43-prepare"            # unique; also the marker $SYNAPTEXT_RUNS/_azure/<name>.done
command = ["{core_python}", "-m", "families.listening_meg.run_megxl", "--stage", "prepare", "--device", "cpu"]

[[stage]]
name = "e43-seed43"
needs = ["e43-prepare"]         # stages that must finish first
experiment = "E4.3"             # synaptext run E4.3 --gpu <card> --foreground -- <args> <$E43_EXTRA>
args = ["--seeds", "43", "--resume", "{run_id:R43}"]
extra_args_env = "E43_EXTRA"    # optional; the words of this variable are appended to the arguments
start_delay_s = 60              # optional; waits this long after its needs are done
# procs = 1                     # optional, experiment stages: synaptext run --procs 1
# gpu = true                    # optional; experiment stages follow the experiment's gpus (0 or 1)
# select = "E2.4"               # optional; the stage runs only when this word is selected
# env = { PEAK_MIB = "{env:E53_PEAK_MIB}" }   # optional; variables set for this stage only
```

A stage has exactly one of `experiment` (with optional `args` and `procs`) and `command`. `procs` resizes the
experiment's `--jobs`, so it is an error on an experiment whose `args` carry none. An experiment stage takes
a card when its experiment has `gpus = 1` (an experiment that needs more than one card cannot be a stage). A command
stage takes a card with `gpu = true`, and must then receive it through `{gpu}`. Needs on a stage that is not selected
are dropped. Placeholders, in `args`, `command` and `env` values:

| Placeholder | Value |
|---|---|
| `{run_id:<name>}` | The run id declared by `[[run_id]] name = "<name>"` |
| `{python:<env>}`, `{core_python}` | `$SYNAPTEXT_ROOT/envs/<env>/bin/python`; `{core_python}` is `{python:core}` |
| `{repo}` | The repository checkout |
| `{gpu}` | The card of a GPU command stage (not allowed in experiment stages: `synaptext run` passes the card) |
| `{env:<VAR>}` | The value of an environment variable, empty when unset (one argument, never split) |

Any other `{...}` is an error. `synaptext check` and `synaptext pipeline check` report every problem: unknown or repeated
stage names, unknown needs, cycles, unknown experiments, card mismatches, `procs` on an experiment without `--jobs`,
unknown placeholders and run ids, and selection values that select nothing.

### `pipeline/datasets/<name>.toml`: what `synaptext fetch` downloads

The file name must equal `name`. A dataset has one or more `[[source]]` tables, and `kind` selects the
source type.

These keys are common to every source:

| Key | Meaning |
|---|---|
| `dest_subdir` | Optional. Subdirectory of the dataset directory for this source's files. |
| `include`, `exclude` | Optional; not used by `http`. Lists of regexes matched against the listed paths. |

```toml
name = "ds003626"                  # must equal the file name
description = "Nieto et al. 2022 inner-speech EEG, OpenNeuro ds003626, derivatives only (150 files, 6.8 GB)"
license = "CC0"
dest = "ds003626"                  # directory under $SYNAPTEXT_DATA (safe relative path, unique, not nested)
```

The examples below show one source per kind. Only `s3` is a real entry (`pipeline/datasets/ds003626.toml`).
The other four are illustrative, so replace the placeholder identifiers.

**`s3`**: an anonymous S3 bucket over HTTPS, such as OpenNeuro, listed with ListObjectsV2.

```toml
[[source]]
kind = "s3"
bucket_url = "https://s3.amazonaws.com/openneuro.org"
prefix = "ds003626/derivatives/"   # list keys under this prefix
strip_prefix = "ds003626/"         # optional; removed from each key to form the local path
# dest_subdir = ""
# include = ['sub-0[1-5]/']
# exclude = ['\.html$']
```

**`osf`**: an OSF storage folder, listed with the OSF v2 API. md5 and sha256 come from the API.

```toml
[[source]]
kind = "osf"
node = "abcde"                     # OSF project or component id (placeholder)
folder = "task1-SR/Matlab files"   # folder in osfstorage
recursive = true                   # optional, default false
dest_subdir = "task1-SR"
include = ['\.mat$']
```

**`hf`**: a HuggingFace repository at a pinned commit. sha256 is available for LFS files.

```toml
[[source]]
kind = "hf"
repo = "some-org/some-dataset"     # placeholder
repo_type = "dataset"              # optional, default "dataset"
revision = "0123456789abcdef0123456789abcdef01234567"   # full 40-hex commit, never a branch
# endpoint = "https://hf-mirror.com"   # optional mirror
include = ['^data/']
```

**`dryad`**: a Dryad dataset by DOI. Listing is anonymous. Downloads need a bearer token, read from the
environment variable named by `token_env`. When that variable is unset and the source names `client_id_env` and
`client_secret_env` (both or neither), the client id and secret of a Dryad API application are read from those
instead, and a fresh token is minted from them (`POST https://datadryad.org/oauth/token`) for every download request:
a token expires within hours, before a large file finishes. The id and secret go only to that endpoint, the token
only to `https://datadryad.org`, and none of them is ever printed.

```toml
[[source]]
kind = "dryad"
doi = "10.5061/dryad.xxxxxxxx"     # placeholder
token_env = "DRYAD_TOKEN"          # the token itself never goes in the file
client_id_env = "DRYAD_ID"         # optional, with client_secret_env
client_secret_env = "DRYAD_SECRET"
```

**`http`**: explicit URLs. Give at least a size or a checksum for each file, so it can be verified.

```toml
[[source]]
kind = "http"
dest_subdir = "extra"
[[source.file]]
url = "https://example.org/files/labels.csv"
path = "labels.csv"                # safe relative path under dest/dest_subdir
size = 123456                      # optional
sha256 = "<64 hex characters>"     # optional
# md5 = "<32 hex characters>"      # optional
```

## Safety rules enforced

These are the shared-machine rules of [`docs/protocol.md`](../../docs/protocol.md) §2. `synaptext` enforces them in code instead of leaving them to memory.

- **CPU share, under a lock.**
  - `synaptext run` adds the new job's `procs × cores_per_proc` to the cores of the live registered jobs. It
    refuses the job if the total would exceed `cpu.budget_cores`.
  - Extra arguments cannot change the worker count behind the gate (see `synaptext run`).
  - The check and the registration happen under an exclusive file lock, so two launches at the same moment
    cannot both pass.
  - Jobs run at `cpu.nice`, with their BLAS and OpenMP threads capped.
- **GPU guard.** It follows the same rules as `synaptext/gpu.py`:
  - only cards in the approved list (`gpu.approved` or `SYNAPTEXT_GPU_APPROVED`) may be used;
  - a card is busy if `nvidia-smi` shows any compute process on it, or `gpu.idle_mib` or more of memory in use;
  - a busy card passes only with `[gpu.share]` set, and only when it is not full: free memory at least `max(min_free_mib, gpu_mem_mib + headroom_mib)`, and mean
    utilization over the launch sample (5 readings, 2 s apart) at most `max_util_pct`. A card in use whose utilization
    nvidia-smi does not give (`[N/A]`, as in MIG mode) is refused, and so is any card whose memory it does not give; the
    other cards are judged as usual. A card already granted to
    a running bench job is refused, so there is one bench job per card;
  - a job gets `SYNAPTEXT_GPU_MEM_MIB` (its experiment's `gpu_mem_mib`) and should cap itself with
    `synaptext.gpu.cap_memory()`;
  - the last `GUARD_RESERVED:` line of the reservations file only explains a refusal: a card on it is refused
    only when it is not approved. With every card approved (`approved = [0, …, 7]`) the line
    has no effect, as in `synaptext/gpu.py`; the PASS line still says when an approved card is on it;
  - taking and releasing a card each append one UTC-stamped line to the reservations file. Lines written by
    others are never edited.

  The guard never waits for a card, and it never touches other users' processes.
- **Disk floor.** A download that would take the filesystem below `disk.min_free_gb` is refused. Free space is
  measured as the space available to unprivileged users, and the check counts the bytes every parallel
  transfer still has to write.
- **Bearer tokens only to their host.** The Dryad token goes only to `https://datadryad.org`; any other download
  link is refused rather than sent the token. URLs in error lines lose their query strings.
- **Path safety.**
  - Every path from a remote listing or a manifest must be a plain relative path (no root, no `..`, no `.`, no
    empty segments) before it is joined under a dataset directory.
  - `--dest` must lie under `$SYNAPTEXT_ROOT`.
  - Symlinks are resolved before deciding where a write lands.
- **Manifests outside dataset directories.** Manifests live in `$SYNAPTEXT_DATA/_manifests/`, never inside a
  dataset directory, and `synaptext check` refuses a `dest` inside `_manifests`.
- **Read-only dataset symlinks can only be verified.** A dataset directory that resolves outside `$SYNAPTEXT_ROOT`
  is a read-only symlink to a copy that another project on the same machine keeps. `synaptext fetch --verify-only` can check it, but
  nothing is ever downloaded into it.
- **Left-over processes keep their resources.** A job whose main process exited still holds its cores and GPUs
  while processes are left in its process group, and the supervisor ends them after a grace period (see
  `synaptext run`). A worker that calls `setsid` or `setpgrp` leaves the group and escapes this and `synaptext stop`.
- **Only registered jobs can be stopped.**
  - `synaptext stop` signals only jobs in `$SYNAPTEXT_RUNS/_jobs/`.
  - It sends the signal to the job's own process group, which also reaches joblib workers.
  - It first confirms that the recorded pid still belongs to the same process (start time from
    `/proc/<pid>/stat` on Linux, from `proc_pidinfo` on macOS), so a recycled pid is never signalled.
- **`CUDA_VISIBLE_DEVICES=""` for CPU jobs.** An experiment with `gpus = 0` cannot see any GPU, so it cannot
  land on a card by accident, and `synaptext run` refuses `--device` or `--gpu` in its extra arguments. A GPU
  experiment sees only its granted cards, and `synaptext run` refuses `--gpu` in its extra arguments.

## How Python run scripts see synaptext

The supervisor launches the module with the environment `synaptext run` was started with (on a site, `env.sh`), plus these
variables:

| Variable | Value |
|---|---|
| `SYNAPTEXT_JOB_ID` | The job id: the registry directory `$SYNAPTEXT_RUNS/_jobs/<job_id>/`. |
| `SYNAPTEXT_GPU_GRANTED` | The physical GPU indices the guard granted, comma-separated. Empty for CPU jobs. |
| `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS`, `SYNAPTEXT_PROFILE` | The workspace `synaptext` resolved, also when it is the default `~/.synaptext` and nothing was exported, and the resource profile (its name, or the absolute path of its file). |
| `CUDA_VISIBLE_DEVICES` | The granted indices, so the cards appear as `cuda:0..n-1`. `""` for CPU jobs. |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS` | The experiment's `threads`, or `cpu.threads_per_proc` if unset. |

A run script must also do the following:

- **Size its workers.** It starts `procs` worker processes through its `--jobs` argument (the value `args`
  gives, or the one `synaptext run --procs N` wrote).
- **Use the granted cards.** Under bench (`SYNAPTEXT_JOB_ID` set), it uses the cards in `SYNAPTEXT_GPU_GRANTED` as
  `cuda:0..n-1` and runs no GPU guard of its own.
- **Write records.** It writes its summary with `synaptext/records.py` to
  `results/<family>/<method>/<run_id>.json`. The method must appear in the experiment's `methods`.
- **Fill the `comparison` list.** The list has one row per matching `pipeline/published/targets.csv` line, with these
  fields:
  - `target_id`, `published`, `measured`;
  - `gap_points` = 100 × (measured − published), computed from the unrounded measurement; for a count
    target, `gap` = measured − published instead;
  - `seed_sd_points`, for multi-seed methods only;
  - optionally `tolerance_points` (or `tolerance_count`) and `meets_criterion`, for the run's own log.
    `synaptext report` ignores them and recomputes the state. `synaptext/targets.py` `compare()` fills every field
    above, with the report's criterion: for `abs_gap` the row's `tolerance_points` in targets.csv, else the
    experiment's; for `relative` same sign and |gap| ≤ `relative_fraction` × |published|; for `range` the target's
    interval in `ranges`. A `relative` or `range` row also carries `criterion` and its parameters.
- **Record who was covered.** It writes `subjects` (or `n_participants`), so `synaptext report` can skip subset
  runs.
- **Tag smoke runs.** Smoke runs use the tag `smoke`, so their file name ends in `-smoke.json` and
  `synaptext report` skips them.
- **Exit cleanly.** It exits non-zero on failure and stops cleanly on SIGTERM, within the `synaptext stop` grace
  period.

## Where things live

| Path | Content |
|---|---|
| `pipeline/` | Declarative inputs: `bench.toml`, `experiments.toml`, `datasets/*.toml`, `pipelines/*.toml` (in git). |
| `pipeline/published/targets.csv` | Published values to compare with, with source and table or figure (in git). |
| `results/<family>/<method>/<run_id>.json` | Run records with their `comparison` rows (in git, never edited by hand). |
| `$SYNAPTEXT_DATA/<dest>/` | Dataset files. |
| `$SYNAPTEXT_DATA/_manifests/<dataset>.tsv` | Dataset manifests, one row per file with its verification status. |
| `$SYNAPTEXT_RUNS/_azure/<stage>.done`, `$SYNAPTEXT_RUNS/_azure/<run id file>` | Stage markers and run ids of pipelines and step scripts. |
| `$SYNAPTEXT_RUNS/_jobs/<job_id>/` | Job registry: `job.json` (pid, start time, cores, GPUs, command, exit code) and `log`. |
| `$SYNAPTEXT_RUNS/<family>/<method>/<run_id>/` | Raw run outputs, written by the run scripts (not in git). |
| `$SYNAPTEXT_ROOT/envs/<env>/` | Per-family Python environments. |
| `$SYNAPTEXT_ROOT/toolchains/`, `$SYNAPTEXT_ROOT/build/bench-cli/`, `$SYNAPTEXT_ROOT/bin/synaptext` | Rust toolchain, build artefacts and the installed binary that `scripts/build_bench.sh` builds. |
| `$SYNAPTEXT_ROOT/GPU_RESERVATIONS.md` | GPU reservation notes of the local profile (a site profile may name a shared file instead; read, append only). |
| `pipeline/profiles/local.toml` | Resource rules of the `local` profile (in git). |
| `results/index.json`, `results/index.csv` | Every target as data, generated by `synaptext dashboard` (in git, never edited by hand). |
| `$SYNAPTEXT_RUNS/_measure/<id>.json` | Records a finished `synaptext measure` run wrote; lets a second invocation skip the run. |
| `~/.synaptext/` | Default workspace when `SYNAPTEXT_ROOT` is unset. |

## Source layout

| Module | Responsibility |
|---|---|
| `lib.rs` | Command-line interface (clap) and the entry point of the two binaries: `bin/synaptext.rs`, and `bin/bench.rs` for the older name. |
| `env.rs` | The `SYNAPTEXT_*` variable names and their `BENCH_*` fallback (see Names). |
| `legacy.rs` | The ids written before the rename (schema ids, a record field, fork tags) and their current ids (see Names). |
| `config.rs` | `pipeline/` types and static validation (`Config::validate`). |
| `paths.rs` | Repository and workspace roots (with the `~/.synaptext` default), manifest and job paths, `safe_relative`, `resolves_under`. |
| `gpu.rs` | The GPU guard (port of `synaptext/gpu.py`). |
| `sys.rs` | POSIX helpers: free space, pid liveness and start time, process-group signals, `flock`. |
| `fetch/` | `synaptext fetch` and the manifest reader (`manifest::status`). |
| `jobs/` | `synaptext run`, `status`, `stop` and the supervisor; `running_cores`; `status_json.rs` (`synaptext status --json`). |
| `pipeline/` | `synaptext pipeline`: the file format, validation and plan (`mod.rs`), the scheduler (`exec.rs`). |
| `report/` | `synaptext report`, `list` and `check` (targets parser, record selection, states, Markdown); `json.rs` (their `--json` documents) and `index.rs` (`results/index.{json,csv}`). |
| `profile.rs` | Which resource rules apply: `local` (`pipeline/profiles/local.toml`) unless `SYNAPTEXT_PROFILE` names another profile or a file. |
| `output.rs` | `--json` documents and exit codes. |
| `doctor.rs` | `synaptext doctor`: machine facts and the per-experiment readiness. |
| `measure/` | `synaptext measure`: step plan, executor, and which experiments are wired (`recipes.rs`). |
| `setup.rs` | `synaptext setup core`: the workspace and core env steps of `measure`, on their own. |
| `stability.rs` | The stability class of every command and flag (docs/stability.md), and the `[experimental]` / `[internal]` marks it puts into `--help`. |
| `method.rs` | `synaptext method new` (the scaffold) and `synaptext method check` (what `synaptext measure` still needs). |
| `browse.rs` | The read-only views `synaptext zoo [list\|show]` and `synaptext protocol [list\|show]`. |
| `submit/` | `synaptext submit`: packaging a dev run or an audit record (`mod.rs`), the checks `synaptext check` runs on `results/submissions/`, the Community results section of results/README.md and the site (`pages.rs`), and `synaptext recompute` (`recompute.rs`). |
| `dev/` | The dev layer: projects and configs (`project.rs`), forks (`fork.rs`), resolution (`resolve.rs`), the test-use ledger (`ledger.rs`), `synaptext compare` (`compare.rs`), and `dev new`, `dev check`, `train`, `test` (`mod.rs`). |
