# Extending the bench

<!-- description: Add a method, dataset or family to the bench: scaffold with synaptext method new, register its published values, pin the authors' code, write the run module. -->
<!-- nav: Add a method or dataset -->

**Who this page is for:** developers who want to add a published method, a public dataset or a new family to the bench itself. To work with your own recordings without adding them to the bench, start with [bring-your-data.md](bring-your-data.md); the design behind that path is the design record [design/extensibility.md](design/extensibility.md).

This page is for developers outside the project. It covers three tasks: auditing your own decoder, adding a method, and adding a new dataset or family. Two commands do most of the work of adding a method:

```bash
synaptext method new <id> --family <family> [--from <method>]   # scaffold: card, run module, SPEC section, experiment entry
synaptext method check <id>                                      # what `synaptext measure` still needs; exit 0 when nothing
```

Every step names the file or command that does the work. A small worked example in [`examples/extending/`](../examples/extending/) passes `synaptext check`, and tests run it.

`synaptext` is the CLI built from `crates/bench-cli` (`cargo install --locked --path crates/bench-cli`); `cargo install --locked --path crates/bench-cli --features legacy-name` also installs `bench`, its older name, a deprecated alias. The rules every run follows are in [`protocol.md`](protocol.md).

## 1. Audit your own decoder

You need no change to this repository. Write a spec and run:

```bash
synaptext audit my-decoder.toml          # --json for one JSON document; --dry-run to see the plan
```

- **File mode:** give your predictions, labels and the trial, session, participant or sentence of each item, from any framework.
- **Model mode:** give a Python `fit_predict` that the bench calls under each control.

The audit checks for a group that falls in both training and test, computes a permutation null, and runs noise, zero and shuffled-pairing controls. The result is pass or flagged. It is written as a record with the same envelope as the records under `results/`, in `<out>/audit/<label>/<run_id>.json`. The spec format, the checks and seven synthetic examples with known results are in [`audit.md`](audit.md) and [`examples/audit/`](../examples/audit/).

## 2. Add a method

The families are the directories of [`families/`](../families/): `inner_speech_eeg`, `reading_eeg`, `attempted_speech`, `listening_meg`, `semantic_fmri`, `foundation`, `intracranial`. Passing a family name that does not exist yet creates that family; section 3 covers its dataset.

### Scaffold it

```bash
synaptext method new my_decoder --family reading_eeg --from wang_bart \
    --title "My decoder on ZuCo 1.0, sentence held out" --display-name "My decoder" --paper arXiv:0000.00000 \
    --upstream owner/repo@<40-character commit> \
    --target ar_eeg/bleu1=0.13 --source "Author et al. 2026, Table 2" --held-out-unit sentence --n "4,000 sentences"
```

It asks nothing, overwrites nothing, takes `--dry-run` to show the files without writing them, and `--json` for one document. It writes:

| File | What it gets |
|---|---|
| `pipeline/zoo/<id>/method.toml` | A method card with `status = "planned"`. With `--from`, the other card's upstream pins, env, driver, knobs, controls, protocols and resources; `--upstream` replaces the pins. Without it, empty fields to fill in, listed in the file's header comment |
| `families/<family>/run_<id>.py` | A run-module stub: `main()` compares the summary with `pipeline/published/targets.csv` and writes the record; you write `run()` (step 4 below) |
| `families/<family>/SPEC.md` | A section for the method with the parts every SPEC has: data and split, upstream code, published values, controls, compute, criterion. The file is created for a new family |
| `pipeline/experiments.toml` | An `[[experiment]]` entry after the family's last one: the next free id of the family's phase (`--experiment` to choose one, required for a new family), the `name` every results page shows, the run module, `--dataset`, `status = "planned"` and no tolerance |
| `pipeline/published/targets.csv` | One row per `--target CONDITION/METRIC=VALUE`, with `--source`, `--held-out-unit` and `--n`; no row without `--target` |
| `families/<family>/upstream.lock` | The `--upstream` pin |

Then run `synaptext dashboard`: the generated pages list the new experiment as not yet run.

A planned card's gaps are warnings for `synaptext check`, not errors, and the dev layer ([design/dev-layer.md](design/dev-layer.md)) does not build on it. Once the method is measured, delete `status = "planned"` from the card.

### See what is missing

```bash
synaptext method check my_decoder        # --json: {"ready_to_measure", "missing": [{item, detail}], "items", "card_problems"}
```

It reads the repository only: nothing runs and nothing is downloaded. Exit 0 when nothing `synaptext measure` needs is missing, else 1. An example card (`status = "example"`) has nothing missing, but `ready_to_measure` is false for it: `synaptext measure` refuses it. The items, and the step below that fills each one:

| Item | Missing until | Step |
|---|---|---|
| `experiment` | an experiment lists the method in `methods` and has a `name` | 1 |
| `run_module` | the module exists and is no longer the stub (its `SYNAPTEXT_METHOD_STUB` line is deleted) | 4 |
| `setup` | `families/<family>/setup.sh` names the experiment | 3 |
| `data` | each dataset has `pipeline/datasets/<name>.toml` with a licence and a source: the data gate `synaptext run` checks | section 3 |
| `upstream_pin` | each `[upstream.<name>]` of the card is pinned to a full commit in `upstream.lock` | 2 |
| `licence` | each upstream licence is stated (`"none"` when the repository states none) | 2 |
| `env_lock` | the card's env lock exists (the core env's is `pyproject.toml`) | 2 |
| `controls` | the card declares a noise or a zero control, each as `"<definition>@<version>"` | [protocol.md](protocol.md) §3 |
| `targets` | the method has rows in `pipeline/published/targets.csv` (or the experiment is `criterion = "measured_only"`), a tolerance and `setup_differences` | 1 |
| `spec` | the SPEC section is written (its marker line is deleted) | 1 |
| `experiments_md` | docs/experiments.md has the experiment's row | 1 |
| `status` | the experiment's status is no longer `planned` | 1 |

The card's own problems follow the items (`card_problems`).

### What each item needs

Each step below is a pull request, or a part of one.

1. **Register the experiment before it runs.** In one PR:
   - **A row in [`docs/experiments.md`](experiments.md)**, under the family's phase. It gives the ID (`E<phase>.<n>`), the experiment, the held-out unit, its source (the paper and table or figure, with no value), the compute needed, any blockers, and the status `⬜`. The page shows measured values only ([`protocol.md`](protocol.md) §1): published values and tolerances go in the files below.
   - **One row per target in [`pipeline/published/targets.csv`](../pipeline/published/targets.csv)**: the value each run is checked against.
     - `value` is in the unit the run records: a fraction for an accuracy.
     - `source` gives the paper and its table or figure.
     - `kind` is `published` for a value a paper reports.
     - `computed_from` is set only when you computed the value from numbers the paper prints.
     - `tolerance_points` is left empty unless that one metric has a tolerance other than the experiment's.
   - **An `[[experiment]]` entry in [`pipeline/experiments.toml`](../pipeline/experiments.toml):**
     - `id`, `title`, `family`;
     - `name`, the short display name the results surfaces show in place of the id (required: `synaptext check` fails
       without it), e.g. "Held-out unit: trial vs session vs participant";
     - `env`, the Python environment under `$SYNAPTEXT_ROOT/envs/`;
     - `module`, run as `python -m <module>`;
     - `args` and `procs`;
     - `gpus`, plus `gpu_mem_mib` if the experiment needs GPUs, and `gpu_args` if its script needs arguments for that, such as `["--device", "cuda"]`;
     - `datasets`;
     - `methods`, the directories under `results/<family>/` that the experiment writes;
     - `setup_differences`: one item per way your setup differs from the paper's (fewer GPUs, a different library version, evaluation code you wrote), or `["none"]`. It is shown with the results and never changes a state;
     - the criterion: `tolerance_points` (or `tolerance_count` for a count) for the default `abs_gap`; `criterion = "relative"` with `relative_fraction`, or `criterion = "range"` with `ranges`, only where the family SPEC fixes such a bound before the run; `criterion = "measured_only"` for an experiment with no published value ([`results-schema.md`](results-schema.md), Criteria);
     - `status = "planned"`.

     `synaptext method new` writes the entry and the rows; you add the tolerance, the setup differences and the docs/experiments.md row. `synaptext check` requires `tolerance_points` once the status is `ready`, and `setup_differences` once the experiment has targets and is no longer planned. It warns when a targets.csv row has no experiment that lists its method.
2. **Pin the authors' code.** The bench runs the authors' code and never reimplements a method ([`protocol.md`](protocol.md) §5):
   - Add `owner/repo@sha` to `families/<family>/upstream.lock`.
   - Put every change to that code in a numbered patch under `families/<family>/patches/`.
     When the upstream has no licence, a patch file would publish lines of its code; [span edits](span-edits.md) hold only our text.
   - Pin the environment in `families/<family>/lock/<env>.txt`.
3. **Set it up on any machine.** Teach `families/<family>/setup.sh` the new experiment ID. The steps are `env`, `data`, `prepare`, `need` and `lock`; each of the first three has a `--check`. The exit codes and what each step does are in [`families/SETUP.md`](../families/SETUP.md). For an ID the script does not know, it exits 2. `synaptext measure` and `synaptext doctor` read that exit code as "not wired".
4. **Write the run module**, `families/<family>/run_<method>.py`, which `module` names:
   - Compute a `summary` keyed by condition. `synaptext.targets.lookup` finds a target as `summary[condition]` followed by the dot-separated parts of `metric_key`.
   - Call `synaptext.targets.compare(family, method, summary)`. It returns the `comparison` rows: `target_id`, `published`, `measured`, `gap_points` (or `gap` for a count), the tolerance and whether the experiment's criterion is met: `abs_gap`, `relative` or `range` ([docs/protocol.md](protocol.md) §4; a `relative` or `range` row also names its criterion and parameters). Add `seed_sd_points` for a multi-seed run.
   - Write the record with `synaptext.records.write_record(family, method, run_id, payload)`. The record goes to `results/<family>/<method>/<run_id>.json`. `write_record` adds the commit, the time and the library versions, and `run_id` comes from `synaptext.records.new_run_id(tag)`.
   - Name a smoke run with the tag `smoke`. The report ignores those records.
5. **Run it:**
   - `synaptext run <id>` runs one experiment under the resource gates (`--dry-run` shows the command; a GPU experiment needs `--gpu N`).
   - `synaptext measure <id> --yes` runs the whole chain from a fresh clone: environment, data, run and comparison.
6. **Open the results PR:**
   - Add the record under `results/`, set `status = "done"` and a one-line `finding` in `experiments.toml`, and set `✅` in docs/experiments.md.
   - Run `synaptext dashboard` to regenerate `results/README.md`, `results/index.json`, `results/index.csv` and the README results section. The pages show measured values with their controls; the comparison with `pipeline/published/targets.csv` and its state stay in the records and `results/index.json` ([`protocol.md`](protocol.md) §1). Write the `finding` and the status cell the same way: measured values, controls, spread, n and run ids.
   - `synaptext check` and `synaptext dashboard --check` must pass.

   Records under `results/` are never edited by hand; to change one, run again. When only the scoring changes, score the run's saved outputs again and write a new record with `rescored_from`, the run id of the first one. Both records stay, the pages read the newer one, and the run counts once.

## 3. Add a dataset or a family

This section adds a public dataset to the bench. To train or evaluate a measured method on your own recordings, without adding them to the bench, see [`bring-your-data.md`](bring-your-data.md); the design is in [`design/extensibility.md`](design/extensibility.md).

1. **The dataset:**
   - Add `pipeline/datasets/<name>.toml`, with `name` (equal to the file name), `description`, `license`, `dest` (a directory under `$SYNAPTEXT_DATA`) and one or more `[[source]]` tables.
   - A source is of kind `s3`, `osf`, `hf`, `dryad` or `http`; their fields are in `crates/bench-cli/src/config.rs` (`enum Source`). [`ds003626.toml`](../pipeline/datasets/ds003626.toml) is a short example.
   - `synaptext fetch <name>` downloads with resume, checks each file and writes `$SYNAPTEXT_DATA/_manifests/<name>.tsv`. `synaptext run` refuses to start while a dataset's manifest is incomplete.
2. **The family:**
   - `synaptext method new <id> --family <family> --experiment E<phase>.1` creates `families/<family>/` with its `__init__.py`, a `SPEC.md` and, with `--upstream`, the `upstream.lock`. You add the `setup.sh`.
   - By hand: create `families/<family>/` with an `__init__.py`, a `SPEC.md`, an `upstream.lock` and a `setup.sh` that sources `families/lib/workspace.sh` and follows [`families/SETUP.md`](../families/SETUP.md).
   - The family name is also the directory under `results/` and the `family` of its experiments and targets.
   - Then add its methods as in section 2, under a new phase of docs/experiments.md.

## Worked example

[`examples/extending/`](../examples/extending/) is laid out like this repository, with one experiment and one target:

| File | What it shows |
|---|---|
| `pipeline/experiments.toml` | experiment `X1.1`: family `example_family`, method `nearest_centroid`, `setup_differences = ["none"]`, tolerance 2 points |
| `pipeline/published/targets.csv` | one target, `example-nc-accuracy`. The data are synthetic and the target is their Bayes accuracy, Φ(1/2), so `computed_from` is set. It is not a value from a paper |
| `families/example_family/run_example.py` | a run module: it makes the data (5 participants, each held out in turn, 3 seeds), then calls `synaptext.targets.compare` and `synaptext.records.write_record` |
| `results/example_family/nearest_centroid/*.json` | the record that module wrote |

From the repository root:

```bash
SYNAPTEXT_PROFILE=pipeline/profiles/local.toml synaptext --repo examples/extending check          # 0 errors
SYNAPTEXT_PROFILE=pipeline/profiles/local.toml synaptext --repo examples/extending report          # the target, measured
PYTHONPATH=. python examples/extending/families/example_family/run_example.py --out /tmp/synaptext-example
```

`SYNAPTEXT_PROFILE` points at this repository's resource profile, because the example directory has none of its own. Without a core env in the workspace, `check` also warns that its Python is missing.

Two tests run the example:
- `crates/bench-cli/tests/extending_example.rs` runs `check` and `report` on it;
- `tests/test_extending_example.py` checks that the run module writes the committed record.
