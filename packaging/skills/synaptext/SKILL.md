---
name: synaptext
description: Run a published brain-to-text decoder with the authors' code and compare the measured value with the published one. Uses the Synaptext `synaptext` command, which also gives the reference numbers (published vs. measured). Use when asked to run an experiment of this repository (E1.1 etc.), check which experiments a machine can run, or look up a measured or published value, its held-out unit and tolerance. Also use it to build on a measured method, for research or an application, by training it on the user's own data, tuning it and comparing it against its anchor and the controls.
---

# synaptext

Synaptext runs published brain-to-text decoders with the authors' code on the papers' public data and splits, and
records each measured value with its controls; published values are kept as data for its checks. Its toolkit is for research and for applications: build on a
measured baseline, train it on the user's own data, tune it, compare it against the controls, and take a model toward
use. Report a model by its measured values with their controls, held-out unit and split; never call a model ready
for a use, since no record measures that. The `synaptext` command (Rust, `crates/bench-cli`) does
everything below; every command used here except `synaptext dashboard` accepts `--json` and then prints exactly one
JSON document on stdout.
Read `AGENTS.md` at the repository root for the full command list and the rules.

## Read the reference numbers (no run needed)

1. Open `results/index.csv` (or `results/index.json`, same rows, with `"schema_version": 2`). One row per
   comparison: `target_id`, `family`, `experiment`, `experiment_name`, `method`, `dataset`, `condition`, `metric`, `held_out_unit`,
   `n`, `published`, `computed_from` (set when the bench computed the published value from printed ones; say
   "computed by the bench" when you quote it), `measured`, `gap`, `gap_unit` (`points` = 100 x the difference, or `count`), `tolerance`, `criterion`, `tolerance_source`,
   `state` (`within_tolerance`, `outside_tolerance`, `not_run`, `stale`, `no_comparison_row`, `no_tolerance`),
   `seed_sd_points`, `run_id`, `n_runs`, `commit`, `device`, `kind` (`own_prior` = our own earlier values, listed apart from
   published values), `source` (paper and table or figure). Report each comparison's state on its own row; do
   not summarise them as a share or a total.
2. Or run `synaptext report --json` and read `rows` and `summary`.
3. When quoting a number, give its held-out unit and n, and the null or chance level from the record
   (`results/<family>/<method>/<run_id>.json`): a trial-CV score below 25% on a 4-class task can be the
   permutation null, not a failure.

## Measure an experiment

1. Install once, from the repository root: `cargo install --locked --path crates/bench-cli`. `uv` must be
   installed. No environment variable is needed: the workspace defaults to `~/.synaptext`.
2. `synaptext doctor --json`: find the experiment in `experiments`. If `readiness` is `blocked`, report `blockers` to
   the user and stop. If `measure.supported` is false, report `measure.reason` and stop. `supported` means the
   steps are wired; `run_end_to_end` says whether `synaptext measure` has actually been run that way on a fresh
   machine (with `run_end_to_end_job` and `run_end_to_end_commit`). Say which when you report.
3. `synaptext measure <id> --json`. Exit code 4 means a download needs confirmation: the family's env setup
   (upstream code, packages, weights; `detail` gives the GiB from `setup.sh need`) or a dataset. Wherever the run
   stops, the step's `detail` and the document's `downloads` name every dataset still to download, each with its
   licence, size and destination; `estimate.text` (also at the end of `error`) says how long the run step took in
   the committed records, from how many. Show the user the `detail` and the estimate and ask: the `--yes` that follows covers the step and
   every download after it, and nothing that is not named there. Only after a yes, run
   `synaptext measure <id> --yes --json`. A GPU experiment also needs `--gpu N`, with a card from the doctor's
   warnings.
4. Exit 0: the run finished and wrote a record (`records`). Report `report.rows`: for each target, published,
   measured, gap with its unit, tolerance and state.
   Exit 1: report the failed step's `detail`; re-running the same command resumes after the finished steps.
   Exit 3: this machine cannot run it, or `measure` does not support it yet (`error` says which).

Wired today: E1.1, E1.2, E1.3, E1.4, E1.5, E1.7, E1.8 (inner-speech EEG, no GPU, about 7 GB from OpenNeuro;
E1.1 took about 30 minutes with 10 worker processes), and on a GPU these, through their
family's `setup.sh`, which `measure` calls: E2.1–E2.6 (reading EEG, ZuCo from OSF and its Hugging Face
mirror, 31 GB, with ZuCo 2.0 99 GB; E2.6 needs eight cards), E4.1–E4.3 (listening MEG, LibriBrain about 60 GB; E4.3 a whole 80 GB card),
E1.6 (inner-speech EEG, EEGNet), E9.1 and E9.3 (an EEG foundation model's released checkpoint), and E10.1 and E10.2
(intracranial sEEG and ECoG, 2.79 GB and 4.06 GB from OSF; E10.2 also needs 48 cores and a C compiler).
Only E1.1, E1.5 and E2.2 have been run end to end on a fresh machine. `bash families/<family>/setup.sh need <id>` prints what an experiment's setup
needs (tools, disk, CUDA version) as one JSON line. A step with status `cannot_run_here` (exit 3) names what
this machine lacks in its `detail`.

## Develop a variant against its anchor

The dev layer (docs/design/dev-layer.md) compares a changed version of a measured method with its anchor (the card's
measurement recipe), same protocol, seeds and machine. Wired today: `wang_bart` under `zuco1-srnrtsr-disjoint@2`;
`libribrain_speech` (LibriBrain speech detection, knobs as YAML keys, seeds 0-9) under
`libribrain-speech-ses12@1`, and on local protocols of MEG speech datasets (its card's `[data]`).

1. `synaptext zoo --json` lists the method cards: build only on one with `status` `measured`. `synaptext zoo show <method>
   --json` gives its knobs, replaceable symbols (`hooks.replace`), protected keys and paths, and allowed protocols;
   `synaptext protocol show <id> --json` gives the protocol's units, metrics, controls and comparison rule.
2. `synaptext dev new <dir> --from wang_bart --fork --json`, then edit the config (`[knobs]`, `[code] replace`) or commit
   to `fork/`. `synaptext dev check <config> --json` must show no `problems`.
   On the user's own data, pass `--protocol local:<name>@<v>` (from `synaptext protocol new`); the card must accept the
   dataset's modality and task (`[data]`). Then `synaptext dev setup <config> --json` builds the method's view once, and
   checks the loader's items against the protocol's (`setup.attest`); `dev check` names it while the view is missing.
3. `synaptext train <config> --anchor --gpu N ... --json` and `synaptext train <config> --gpu N ... --json` (one card per seed; an example card, `status = "example"`, runs on CPU with no `--gpu`).
4. `synaptext compare <records/<config>/<run_id>> --split val --json`: exploratory. Only when the user decides, run
   `synaptext test <config> --run <run_id> --gpu N ... --json` (each test use is counted) for both arms, then
   `synaptext compare ... --split test --json`. Report `result.verdict` as the outcome with the DiD rows and the reasons;
   exit 5 is invalid, 6 inconclusive. Dev records never go under `results/`.

To tune knobs, declare the search in `tunes/<name>.toml` (`synaptext tune new <config> --name N --json`, then edit
its `[knobs]` and `max_trials`) and run `synaptext tune run tunes/<name>.toml --gpu N ... --json`. Each trial is a dev run
on val, counted in the ledger; the space is locked at the first trial. The result names `chosen_config`: train it (the
card's seeds), `synaptext dev prereg` it (required for a tuned config), then test it. Never test a trial config, and
report `tuning.configs_on_val` beside the outcome: the variant was chosen among that many configs, the anchor among 1.

Before the first `synaptext test` of a config, `synaptext dev prereg <config> --hypothesis "..." --json` freezes the hypothesis,
the direction and the headline metric. It cannot be added after the first test use. `synaptext compare` then reports
`preregistration.state` `before_first_test_use`; report that state with the outcome. `synaptext dev drift <anchor run>
--json` checks an anchor against its measured record: report each row, and the cells in `drift.outside`, if any.

To share a tested variant, or a `synaptext audit` record of the user's own decoder, run `synaptext submit <run dir or record>
--licence CC-BY-4.0|CC0-1.0 --slug <slug> --out results/submissions/<family>/<slug> --json` (the user chooses between the two;
CC-BY-4.0 is the default, and any other licence is refused) from a fork of the bench, with `--family <family>` for an
audit record (a dev run's family is its record's), then
`synaptext check` and `synaptext dashboard`; the user opens the pull request (docs/submit.md). It refuses, writing nothing, when
a control, the ledger, the anchor or the frozen `[compare]` block is missing: report the reasons, never work around
them. `synaptext recompute results/submissions/<family>/<slug> --json` then recomputes its comparison from the per-unit scores in
the core env; report each entry in `differences`. A submission that differs is not ready for a pull request.

## Check the audit on this machine

1. `synaptext setup core --json` builds the core Python env with uv (idempotent; exit 1 with an install hint when uv is
   missing). The audit needs it. `--extra nibabel` / `--extra h5py` add what the fMRI (NIfTI) and H5 data readers
   need; `synaptext data add` names the extra when it is missing (exit 3).
2. `synaptext audit --example --json` lists the synthetic examples in `examples/audit/`, each with its known result;
   `synaptext audit --example leaky_windows --json` runs one end to end and exits 0 when the known result came out
   (`example.matches`), 1 when not. Then audit a real decoder with `synaptext audit spec.toml --json` (docs/audit.md),
   or from Python with `synaptext.audit.audit(fit_predict, X, y, trials=...)`, which runs the same command
   (docs/audit-python.md). For data whose text may not leave the machine, add `--no-text` (a metrics-only record)
   and check the record with `python -m synaptext.text_free RECORD.json` before it leaves (docs/audit.md).

## Describe the user's own recordings

`synaptext data add <dir> --modality eeg|meg|ieeg|ecog|fmri|emg --task words|sentences|phonemes|speech|classes|stories
--name <name> --licence <licence> --access public|on-request|private [--consent-note <note>] --json` (docs/data.md)
reads BIDS or the minimal layout (EMG: the minimal layout only) and writes a dataset under
`<workspace>/datasets/local/<name>/`; it never copies or uploads the recordings. Ask the user for the licence, the
access and the consent note: never invent them. Exit 1 lists the failing rules in `checks` (ids, counts, references,
never label text): report them and let the user fix the data. Then
`synaptext data check <name> --json`. To train or test on it, make a local protocol: `synaptext protocol new --data <name>
--held-out <unit> (--test <value> --val <value> | --fractions 80,10,10) --json` (docs/protocols-local.md). Exit 1 lists
`problems` (an empty role, a value in two roles): report them; the user chooses another held-out unit or split. To share
one, `synaptext protocol export local:<id> --dataset <pipeline dataset> --dry-run --json`, then without `--dry-run`, and open
a PR with the two files; never for a private dataset (it refuses).

To audit a decoder on that dataset and package the audit as a submission, on CPU, follow `docs/bring-your-data.md`:
`examples/bring_your_data/to_audit.py local:<id>@<v> OUT` (run with the core env's Python) writes `data.npz` and a
model-mode `spec.toml` held out by the protocol's unit; then `synaptext audit OUT/spec.toml --json` and `synaptext submit`
on the record. Report every check of the audit, with its outcome; never submit the walkthrough's synthetic example.

What outside packages add (metrics, splitters, controls, protocol templates, method cards): `synaptext plugins list --json`;
before relying on one, `synaptext plugins check <plugin> --json` (exit 1: report its `results[].problems` and
`problems`, do not use it). A plugin metric or control belongs in a local protocol's template only (docs/plugins.md):
`synaptext protocol new --data <name> --splitter <plugin>:<splitter> --template <plugin>:<template> --fractions 60,20,20
--json` lists them under `plugins`, and such a protocol is never exported. `synaptext zoo --json` marks each card's
`origin` (`repo` or a plugin); build on a plugin's card only when the user chose it.

## Add a method

1. `synaptext method new <id> --family <family> [--from <method>] --dry-run --json` shows the files it would write (`files`);
   without `--dry-run` it writes them: a method card with `status = "planned"`, a run-module stub, a SPEC section and
   an experiment entry. It overwrites nothing. Give `--target CONDITION/METRIC=VALUE` only for a value the paper
   prints, with `--source` (paper, table or figure) and `--held-out-unit`; without `--target` no target row is written.
2. `synaptext method check <id> --json`: `missing` lists what `synaptext measure` still needs (`item` and `detail`), and
   `ready_to_measure` is true when nothing is missing and the card is not an example card (`card_status` `example`),
   which `measure` refuses. The exit code is 0 when nothing is missing, else 1. Fill the items in as
   docs/extending.md section 2 says; a tolerance is fixed before the run.
3. `synaptext check --json` must show no `errors` (a planned card's gaps are `warnings`), then `synaptext dashboard`.

## Rules

- Never edit `results/`, `results/index.*`, `results/README.md` or `pipeline/published/targets.csv` by hand; never change a
  tolerance after seeing a result.
- Never run a model fit on CPU that the experiment declares for a GPU, and never bypass `synaptext run`'s gates. Only
  the small linear fits declared with `gpus = 0` (E1.1-E1.5, E1.7, E1.8) run on CPU.
- Never pass `--yes` without the user's agreement to the download size and licence.
- Build only on what [docs/stability.md](../../../docs/stability.md) lists as stable; a command or flag that
  `synaptext --help` marks `[experimental]` may change in any release. When a `--json` document has
  `deprecations`, switch to the new name it gives.
