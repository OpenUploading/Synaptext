# Plugins: `synaptext plugins`

<!-- description: Add metrics, splitters, controls, protocol templates or method cards to Synaptext as a plugin package, with contract tests and recorded provenance. -->
<!-- nav: Plugins -->

A plugin adds metrics, splitters, controls, protocol templates or method cards to the toolkit without a change to this repository. Each kind has one interface and one contract test. Everything a plugin adds is listed with its provenance, and a dev record that used it keeps that provenance. The design is in [`design/extensibility.md`](design/extensibility.md), section 4.

```bash
synaptext plugins list --json                     # every contribution: built in, installed, from TOML registries
synaptext plugins list --kind metric --json
synaptext plugins check <name> --json             # the contract tests of one plugin's contributions (`example`: section 5)
synaptext plugins check --json                    # of every contribution; exit 1 when one fails
```

Both commands run in the core env (`<workspace>/envs/core`, or `--python`), where the plugin packages are installed.

## 1. The kinds

| Kind | What it is | Its contract test |
|---|---|---|
| `metric` | `Metric(decl, unit, higher_is_better, examples)`: a declaration of `synaptext.unit_stats` (its `agg` is one of `corpus_bleu`, `ratio`, `mean`, `f1_binary`, `balanced_accuracy`) and `unit(ref, hyp) -> stats` | Every example's stats are well formed under the declaration. Scoring is deterministic. `hyp = ref` scores at least as well as the examples. The value over all units is the aggregate of any two halves' summed stats, so the swap and block tests of `synaptext compare` are valid on it. |
| `splitter` | `Splitter(unit, split)`: the item-index column it holds out, and `split(values, spec, seed) -> {value: role}` | With fractions, and with explicit test and val values, each value gets exactly one of train, val and test. Every role has a value. The same seed gives the same roles. |
| `control` | `Control(apply)`: `apply(inputs, meta, rng) -> inputs`, for a whole role's inputs (a numpy array, items first; `meta` holds the run's `seed` and the items' `index`) | On float32 and float64 arrays: the output has the input's shape and dtype, is finite, differs from the input, and is the same for the same seed. The input is left as it was. |
| `template` | a protocol template file ([`pipeline/protocols/templates/README.md`](../pipeline/protocols/templates/README.md)) | It parses, and its id is its file name. Its tasks, held-out units (a built-in or a plugin splitter's), `disjoint_on` and decoding are known. The headline is a primary metric. The brain-specific controls are required ones. The comparison block is the bench's. |
| `card` | a method card directory (`method.toml`, [`design/dev-layer.md`](design/dev-layer.md)) | `method.toml` parses, its id is the directory's name, and it names a family and a title. |

The contract tests check the interface, not whether a method is good: they run the contribution's own code on synthetic inputs.

**Readers and view builders** cannot come from a plugin yet: `synaptext data add` uses the built-in readers, and a method card names its own view builder ([views.md](views.md)).

**Taking part in commands.**
- `synaptext protocol new --template <plugin>:<name>@<n>` builds from a plugin's template, and `--splitter <plugin>:<name>@<n>` (in place of `--held-out`) assigns the roles by a plugin's splitter, which holds out its own unit: a grouping column of the dataset's index. The protocol lists the plugin parts it uses, the template's plugin metrics included, under `plugins` with their provenance. It stays local: `synaptext protocol export` refuses it, and `synaptext check` refuses a shared or public protocol that names a plugin ([`protocols-local.md`](protocols-local.md)).
- `synaptext compare` compares a plugin metric when each arm's record lists it under `plugins` (section 3) and both arms were scored by the same code: the same sha256. A plugin metric a record does not list makes it invalid; different code makes the arms not comparable. Compare does not run plugin code: it reads the scores the run wrote.
- `synaptext zoo` lists the plugins' cards after the repository's, each with its `origin` (`repo`, or the plugin with its distribution, version and sha256); `synaptext zoo show <plugin>:<card>` shows one. Without a core env, `zoo` lists the repository's cards and says the plugin cards were not read. `synaptext protocol list` gives each protocol's origin: public, shared, or local with the plugins it uses.

## 2. Writing one

[`examples/plugin/`](../examples/plugin/) is a package with contributions of each kind (two metrics, two controls), to copy:

```toml
# pyproject.toml
[project.entry-points."synaptext.plugins"]
example = "synaptext_example_plugin.plugin:plugin"

[project.entry-points."synaptext_sdk.plugins"]          # its controls, for method envs (below)
example = "synaptext_example_plugin.controls:CONTROLS"
```

```python
from synaptext.plugins import Control, Metric, Plugin, Splitter

plugin = Plugin(
    metrics={
        "cer.example@1": Metric({"agg": "ratio"}, cer_unit, False, cer_examples),
        "wer.example@1": Metric({"agg": "ratio"}, wer_unit, False, wer_examples),
    },
    splitters={"block@1": Splitter("block", by_block)},
    controls={"flip_time@1": Control(flip_time), "shuffle_channels@1": Control(shuffle_channels)},
    templates=[HERE / "templates" / "sentences-cer@1.toml"],
    cards=[HERE / "cards" / "example_cer"],
)
```

```bash
uv pip install --python "${SYNAPTEXT_ROOT:-$HOME/.synaptext}/envs/core/bin/python" -e examples/plugin   # into the core env
synaptext plugins check example --json
```

- **Names.** The entry point's name (`example`) is the plugin's name and the prefix of what it adds: `example:cer.example@1`. A metric is named `<metric>.<implementation>@<n>`; the other kinds `<name>@<n>`, and a card by its directory. Built-in contributions have no prefix.
- **Name clashes.** A name that is already taken is refused, with the reason, and never shadows the first: the built-in ones come first, then installed packages in `sys.path` order, then the TOML registries. A refused name makes `synaptext plugins check` exit 1.

### Without a package

Templates and cards need no Python. Use a TOML registry instead:
- `synaptext-plugins.toml` in the directory the command runs in;
- or any `<workspace>/plugins.d/*.toml`.

The paths in it are relative to the file:

```toml
name = "mylab"                        # the prefix
version = "2026-12"                   # optional
[[template]]
path = "templates/words-retrieval-k20@1.toml"
[[card]]
path = "vendor/mymethod"
```

### Controls in method envs

A control runs where the method runs: in the method's own env, which has its pinned Python and packages and no `synaptext`. There the control registry is `synaptext_sdk.controls` (`packaging/sdk/python/`, standard library only, Python 3.8 and later):
- **Built-in controls** are the bench's measured definitions, in their family's code, and take that method's own inputs. `gauss_clip10@1` and `circshift_half@1` are LibriBrain's (`families/listening_meg/dev/controls.py`); `example_gauss@1` and `example_derange@1` are the example card's (`synaptext/examples/linear_eeg.py`, [design/dev-layer.md](design/dev-layer.md) section 3.14); `synaptext plugins list --kind control` lists them with their family and the sha256 of that file. The EEG-To-Text (Wang and Ji) controls `zero@1`, `derange_within_participant@1` and `wang_rand_like@1` are applied by that method's own wrapper and are not in the registry yet.
- **A plugin's controls** take the whole role as one numpy array and return one of the same shape and dtype, the contract `synaptext plugins check` tests. The plugin registers them for method envs under the entry point group `synaptext_sdk.plugins`, with the same plugin name, and the entry point gives a mapping `{name: apply}` or an object with such a mapping as `controls`. The module it names must import nothing from `synaptext`. In the example, that module is `controls.py`, and the package's `__init__.py` imports nothing.
- **In the core env**, `synaptext plugins list` and `check` read that group too. A control both entry points give is listed once, and the `synaptext_sdk.plugins` group cannot take a plugin name another distribution holds.
- **Where they are used.** A method card's `[controls]` names its controls. The LibriBrain dev driver hands them to `dev/evaluate.py`, which looks each one up by name. A built-in control is applied window by window; a plugin's gets the role's windows as one array. The dev record lists the plugin controls it used under `plugins`, with their provenance.

## 3. Provenance

Every contribution carries its provenance:
- where it came from: `builtin`, `entry_point` or `toml`;
- the distribution and its version;
- the sha256 of its files. A Python contribution's file is the module that defines its function; for a built-in, the bench module it calls. A template's is the file, and a card's is every file of its directory.

`synaptext plugins list` shows it. A dev record that used plugin contributions names them in `write_dev_record(..., plugins=[...])` (`synaptext/records.py`), and the record keeps each one's provenance under `plugins`. A record that names none is written as before.

## 4. Trust

Plugins are code that runs on your machine, as forks are. The dev layer's protections stay:
- the protocol locks;
- the test-use ledger ([design/dev-layer.md](design/dev-layer.md));
- scoring in a separate process;
- the attestation of item ids.

A plugin metric or control belongs in a local protocol's template only. The bench's public protocols name built-in contributions, so a public comparison never depends on outside code.
