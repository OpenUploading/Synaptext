# Stability: what you can build on

<!-- description: Which synaptext commands, flags, formats and Python names stay stable between releases, how each is versioned, and how a name is retired. -->
<!-- nav: Stability -->

Synaptext is used by people, by scripts and by coding agents, and it takes contributions from all of them. This page
says which parts of it keep working from one release to the next, how they are versioned, and how a part is retired.
Anything not listed under [The stable surface](#the-stable-surface) can change in any release.

## Classes

Every command, flag and Python name has one of four classes:

| Class | Means | Shown as |
|---|---|---|
| stable | Kept from one release to the next; changed only as this page says | AGENTS.md names it |
| experimental | Offered and documented, but may change or go in any release, with a CHANGELOG line | `[experimental]` in `synaptext --help`; "Experimental" where AGENTS.md names it |
| internal | For the bench's own scripts and processes; may change without notice | hidden from `--help`, or `[internal]` there |
| deprecated | Being retired, as [Deprecation](#deprecation) says | hidden from `--help`; a note on stderr when used |

The class of every command and flag is in one table in the CLI's code,
[`crates/bench-cli/src/stability.rs`](../crates/bench-cli/src/stability.rs), which also puts the marks into `--help`.
Its tests fail when a command or flag has no class, when AGENTS.md names an item that is not stable without saying so
or misses a stable one, and when [the table below](#commands-and-flags-that-are-not-stable) differs from it.

## Versions

Three things carry a version of their own, each following [Semantic Versioning](https://semver.org):

| What | Version | Where you read it |
|---|---|---|
| The `synaptext` command-line tool | `MAJOR.MINOR.PATCH` | `synaptext --version`; the release tag `vX.Y.Z` |
| `synaptext_sdk`, the Python package method envs and plugins import | `MAJOR.MINOR.PATCH` | Versioned from its first packaged release; until then it changes with the toolkit |
| Each data format | `<format>/<N>` | The `schema` field of the file (`synaptext.submission/1`, …) or `schema_version` of a `--json` document |

**Before 1.0** (today: 0.1.0), a minor release may change the stable surface. It does so only with a
[CHANGELOG](../CHANGELOG.md) entry and the [deprecation](#deprecation) below. A patch release never does. **From 1.0**,
only a major release changes the stable surface.

## The stable surface

| Part | What is kept | Where it is defined |
|---|---|---|
| Commands and flags | Every command and flag [AGENTS.md](../AGENTS.md) names, in its Commands table and the code block after it, except the rows it marks Experimental. One test parses each of them with the CLI; another fails when the CLI offers a command AGENTS.md does not name. A flag AGENTS.md does not name is not stable: [the table below](#commands-and-flags-that-are-not-stable) lists each | AGENTS.md; `crates/bench-cli/src/stability.rs` |
| MCP tools | The `synaptext_*` tool names and their arguments | [crates/bench-cli/MCP.md](../crates/bench-cli/MCP.md) |
| `--json` documents | The fields AGENTS.md names for each command keep their name, type and meaning. New fields may appear in any release; readers must ignore fields they do not know | AGENTS.md; [results-schema.md](results-schema.md) |
| Exit codes | 0–6, with the meanings in AGENTS.md: 3 also for `data add` / `data check` (a reader's module is missing), 5 and 6 also for `audit` (flagged, incomplete) | AGENTS.md |
| Environment variables | The `SYNAPTEXT_*` variables of the table in the CLI's README (`SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS`, `SYNAPTEXT_REPO`, `SYNAPTEXT_PROFILE`, …) | [crates/bench-cli/README.md](../crates/bench-cli/README.md) |
| Run records and `results/index.*` | Schema version 2 | [results-schema.md](results-schema.md) |
| Submissions | The directory `synaptext submit` writes, schema `synaptext.submission/1` | [submit.md](submit.md) |
| Protocols and split manifests | The TOML of `pipeline/protocols/<id>@<N>.toml` and its manifest | [design/dev-layer.md](design/dev-layer.md), [protocols-local.md](protocols-local.md) |
| Method cards | `pipeline/zoo/<id>/method.toml`, `adapter_api = 1`, `version` | [design/dev-layer.md](design/dev-layer.md) |
| Dataset cards | `dataset.toml` of `synaptext data add`, schema `synaptext.dataset/1` | [data.md](data.md), [design/extensibility.md](design/extensibility.md) |
| Plugins | The entry point group `synaptext.plugins`, the five kinds and their contract tests; the names a plugin imports from `synaptext.plugins` (`KINDS`, `Control`, `Metric`, `Plugin`, `Splitter`); the group `synaptext_sdk.plugins`, where a plugin registers its controls for method envs | [plugins.md](plugins.md) |
| Audit records | The record `synaptext audit` writes, `audit_schema` 1; an audit submission holds one | [audit.md](audit.md) |
| Metric, control and scorer ids | `<name>@<N>`: what an id computes never changes | [plugins.md](plugins.md) |

**Not stable:** the Python modules under `synaptext/` and `synaptext_sdk` other than the names under
[Python](#python), the bench's own experiment and pipeline files under `pipeline/`, `scripts/`, the results site, its
community board (`community.html`) and their code (`synaptext site` is experimental), every generated page
(results/README.md, the README's results section, `docs/research.md`'s table), and the `bench` binary, the CLI's older name,
which is the same program and goes in a later release.

**Formats that are not stable.** Experimental: the search space and result of `synaptext tune`
(`synaptext.tune_space/1`, `synaptext.tune_result/1`), and the files between the toolkit and a card's driver or view
builder (`synaptext.dev_resolved/1`, `synaptext.dev_spec/1`, `synaptext.dev_attest/1`, `synaptext.view_spec/1`,
`synaptext.view/1`, `synaptext.view_setup/1`; [design/dev-layer.md](design/dev-layer.md), [views.md](views.md)). Internal: the
local label store of `synaptext data add` (`synaptext.label_store/1`, `synaptext.labels/1`), which only the toolkit
reads. The files a dev submission holds (its records, comparison, ledger and preregistration, `synaptext.prereg/1`)
are stable as part of `synaptext.submission/1`.

## Python

| Module | Names | Class | Where it is defined |
|---|---|---|---|
| `synaptext.plugins` | `KINDS`, `Control`, `Metric`, `Plugin`, `Splitter` (its `__all__`) | stable | [plugins.md](plugins.md), [python-api.md](python-api.md) |
| `synaptext.plugins.contract` | `check`, `metric`, `splitter`, `control`, `template`, `card` | experimental | [python-api.md](python-api.md); what each kind must meet is stable, as `synaptext plugins check` runs it |
| `synaptext.plugins.registry` | `Contribution`, `Registry`, `discover`, `provenance`, `builtin_plugin`, `sdk_controls` | experimental | [python-api.md](python-api.md) |
| `synaptext.unit_stats` | `StatsError`, `tokens`, `bleu_unit`, `edit_distance`, `wer_unit`, `rouge_tokens`, `rouge1_unit`, `f1_binary_unit`, `balanced_accuracy_unit`, `stats_len`, `check_unit`, `reference_side`, `bleu_from_sums`, `aggregate`, `value` | experimental | [python-api.md](python-api.md) |
| `synaptext.text_free` | `main` (`python -m synaptext.text_free FILE...`) | stable | AGENTS.md, [audit.md](audit.md) |
| `synaptext.audit` | `audit`, `audit_files`, `AuditResult` | experimental | [audit-python.md](audit-python.md) |
| `synaptext_sdk` | the package of the two modules below | experimental | [python-api.md](python-api.md) |
| `synaptext_sdk.controls` | `load`, `entries`, `plugin_controls`, `ControlError` | experimental | [plugins.md](plugins.md), "Controls in method envs" |
| `synaptext_sdk.views` | `load`, `sha256_file`, `run`, `main` (`python -m synaptext_sdk.views`) | experimental | [views.md](views.md) |

Every other module and name under `synaptext/` and `synaptext_sdk` is internal. `synaptext_sdk` is versioned from its
first packaged release ([Versions](#versions)); until then its names stay experimental. `tests/test_stability.py`
fails when a name in this table cannot be imported, when a module that [python-api.md](python-api.md) documents has
no row here, and when `synaptext.plugins.__all__` has a name the table does not list.

## Commands and flags that are not stable

One row per command that is not stable or has a flag that is not stable; every other command and flag of
`synaptext --help` is stable. Global flags (`--repo`, `--json`) are stable. A flag of a group (`data`'s `--python`)
covers its subcommands.

| Command | Class | Flags that are not stable |
|---|---|---|
| `synaptext check` | stable | experimental: `--strict` |
| `synaptext fetch` | stable | experimental: `--verify-only`, `--include`, `--dest`, `--jobs`, `--rehash` |
| `synaptext run` | stable | experimental: `--foreground`, `--procs` |
| `synaptext pipeline run` | internal | — |
| `synaptext status` | stable | experimental: `--all` |
| `synaptext report` | stable | experimental: `--out` |
| `synaptext dashboard` | stable | experimental: `--out` |
| `synaptext site` | experimental | experimental: `--out` |
| `synaptext audit` | stable | experimental: `--out`, `--n-perm`, `--seed`, `--alpha`, `--n-refit`, `--distinct-warn`, `--python`, `--dry-run` |
| `synaptext data` | stable | experimental: `--python` |
| `synaptext data add` | stable | experimental: `--layout`, `--title`, `--source`, `--citation`, `--label-column`, `--item-column`, `--item-value`, `--group`, `--preprocessing`, `--replace` |
| `synaptext plugins` | stable | experimental: `--python` |
| `synaptext mcp` | stable | experimental: `--timeout-s` |
| `synaptext reproduce` | deprecated | deprecated: `--gpu`, `--yes` |
| `synaptext method new` | stable | experimental: `--experiment`, `--title`, `--display-name`, `--paper`, `--dataset`, `--env`, `--upstream`, `--n`, `--source`, `--held-out-unit` |
| `synaptext protocol new` | stable | experimental: `--seed`, `--name`, `--version`, `--dry-run`, `--python` |
| `synaptext dev check` | stable | experimental: `--static` |
| `synaptext train` | stable | experimental: `--resume`, `--dry-run` |
| `synaptext test` | stable | experimental: `--split` |
| `synaptext tune` | experimental | — |
| `synaptext tune new` | experimental | experimental: `--name` |
| `synaptext tune run` | experimental | experimental: `--gpu`, `--dry-run`, `--allow-failed` |
| `synaptext tune show` | experimental | — |
| `synaptext compare` | stable | experimental: `--against`, `--exploratory` |
| `synaptext submit` | stable | experimental: `--title`, `--slug`, `--submitter`, `--notes`, `--fork-url`, `--include-diff`, `--family` |
| `synaptext _supervise` | internal | — |
| `synaptext _mcp_task` | internal | — |
| `synaptext _span_edits` | internal | — |
| `synaptext _span_edits apply` | internal | internal: `--to`, `--check` |
| `synaptext _span_edits clean` | internal | internal: `--upstream` |
| `synaptext _span_edits from-patch` | internal | internal: `--upstream`, `--add-dir`, `--before` |

**Experimental flags the guides use.** Some experimental flags appear in the guides' commands: `synaptext submit`'s
`--submitter`, `--title`, `--slug` and `--family`, `synaptext audit`'s `--dry-run` and `--out`, and `synaptext run`'s
`--foreground`. For these, as for every experimental flag, `[experimental]` means:

- the flag works as its guide and `--help` describe in this release, and the tests run it;
- a later release may rename it, change what it takes or remove it, with a CHANGELOG line;
- nothing more is promised: unlike a stable flag, it gets no [deprecation](#deprecation) period first.

A script that must keep working from one release to the next uses only stable flags, or checks the CHANGELOG when it
upgrades.

## Versioned files never change

A file whose name or id carries `@<N>` is fixed once it is on `main`: a protocol, its split manifest, a protocol
template, a metric, a control or a scorer. A change is a new file with `@<N+1>`; the old one stays, so every record
that names it can still be checked. `synaptext submit` refuses a protocol whose sha256 differs from the one the run
used.

[`pipeline/frozen.toml`](../pipeline/frozen.toml) holds the sha256 of every `@<N>` file under `pipeline/protocols/`, and
`synaptext check` fails when:

- a listed file changed or is gone;
- an `@<N>` file under `pipeline/protocols/` is not listed. The error gives the line to add, and `synaptext protocol export`
  adds the lines for the files it writes;
- a measured method card changed what its anchors measure without a new `version` (below).

Metric, control and scorer ids are code, not files: review and their own tests keep their definitions, not this check.

**Method cards** carry `version = N` (1 when absent). What a card's anchors measure is its `[upstream]`, `[knobs]`,
`[controls]` and `seeds`, and the bytes of its env lock. `pipeline/frozen.toml` holds a fingerprint of these for each
version of each measured card. Changing any of them means raising `version` and adding the new version's line, which
the error gives. A title, a comment, the protocols a card allows or its resources can change within a version. A
version never goes back, and a frozen card is never removed. A card with `status = "planned"` is not frozen until it
is measured.

## Reading old files

A reader keeps accepting every format version the toolkit has written. Records under `results/` are never rewritten by
hand; when a format changes, readers migrate on read. `synaptext check` keeps accepting every submission that passed
it when it was merged. A PR that adds a format version also adds a file of the old version under `tests/fixtures/`,
with a test that the new reader still reads it.

## Deprecation

A name on the stable surface (a command, a flag, a `--json` field, an environment variable, a format version) is
retired in three steps:

1. **Deprecated.** It keeps working. Using it prints one note on stderr that names its replacement, and a `--json`
   document lists it under `deprecations`. The CHANGELOG lists it under "Deprecated".
2. **Kept** for at least two minor releases or 90 days, whichever is longer.
3. **Removed** in a later minor release before 1.0, or a major release from 1.0. The CHANGELOG lists it under
   "Removed".

Deprecated in 0.1.0, with removal planned for a later minor release:

- `synaptext reproduce`, the old name of `synaptext measure`;
- the `BENCH_*` environment variables, the old names of the `SYNAPTEXT_*` ones. Each is read as its `SYNAPTEXT_*`
  name with one note on stderr, printed by the CLI, the family scripts' workspace library and the Python package.
  A `--json` document does not list them under `deprecations`: they are read before a command starts.

## Changing the stable surface

Open an issue that proposes the change before the PR, and leave it open for at least 7 days. The PR then adds a line to
the "Unreleased" section of the [CHANGELOG](../CHANGELOG.md), and keeps the old behaviour as a deprecated alias where
it can.
