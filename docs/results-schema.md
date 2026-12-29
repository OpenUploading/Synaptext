# results/index.json and results/index.csv

<!-- description: The columns and states of results/index.json and results/index.csv, the machine-readable files that hold every measured value. -->
<!-- nav: Results data format -->

`synaptext dashboard` writes both files from `pipeline/published/targets.csv`, the run records under `results/` and
`pipeline/experiments.toml`. `synaptext dashboard --check` fails when either is out of date. They have one row per
comparison: one measured value set against one published value, or against a value from the survey's leakage
audit. The files carry no timestamp, so the same inputs give the same bytes. Never edit them by hand.

## Schema version 2

`index.json` has `"schema_version": 2`, and so does every `--json` document of the `synaptext` CLI. A file or document
without `schema_version` is version 1, which named the state column `verdict` and used the id `reproduced` where
version 2 has `within_tolerance`.

### Columns

`index.csv` has these columns in this order. Each row of `index.json` has the same keys, sorted, and two more that
hold lists: `runs` and `setup_differences` (below).

| Column | Meaning |
|---|---|
| `target_id` | The comparison's id in `pipeline/published/targets.csv` |
| `family` | The method family, e.g. `reading_eeg` |
| `experiment` | The experiment that owns the method (`pipeline/experiments.toml`); empty or null when none does |
| `experiment_name` | That experiment's display name (`name` in `pipeline/experiments.toml`); empty or null when no experiment owns the method |
| `method` | The method directory under `results/<family>/` |
| `dataset` | The dataset id |
| `condition` | The condition the value is reported for, e.g. `tf_eeg` |
| `metric` | The metric key |
| `held_out_unit` | The unit held out from training: trial, session, participant, story, sentence, segment and so on |
| `n` | The sample the published value covers, as targets.csv states it |
| `published` | The published value, or our own earlier value for `own_prior`. The CSV keeps it as written in targets.csv |
| `computed_from` | Set when the source does not print `published` and the bench computed it from values the source does print: those values and the arithmetic, e.g. `51.22 − 17.41`. Every page that shows the value says "computed by the bench". Empty or null otherwise |
| `measured` | The measured value from the run record shown; empty or null when there is none. Where the record's comparison row holds one seed and its summary the mean over every seed (`<metric>_all_seeds_mean`, or `<metric>_all_seeds` for a difference; E1.6), it is the mean, and `gap` is taken from it |
| `gap` | measured − published, in `gap_unit` |
| `gap_unit` | `points` (100 × the difference, for 0–1 metrics) or `count` |
| `tolerance` | The bound on \|gap\| of the criterion, in `gap_unit`; empty or null for a `range` criterion |
| `criterion` | The rule the comparison is checked with; see Criteria. The CSV has its text, e.g. `±2 pts`; the JSON has `{kind, tolerance, text}`, plus `fraction` for `relative` and `low` and `high` for `range` |
| `tolerance_source` | Where the criterion is set and since when; see Tolerance source. The CSV has `<file>@<commit, 7 characters> <date>`; the JSON has `{file, commit, date}` |
| `state` | A state id; see below |
| `seed_sd_points` | The seed-to-seed SD in points, for multi-seed methods. For records written without it, `synaptext report` reads the summary's `<metric>_seed_sd`, or the sample SD of the per-seed values that the experiment's `seed_values` in `pipeline/experiments.toml` points to (E4.13, E4.14), when their mean is the row's measured value |
| `run_id` | The run record shown |
| `n_runs` | The number of runs of this comparison: records of the method with a row for it, subset runs left out. A record that scores a run again (`rescored_from`) and the run it names count once |
| `commit` | That record's `bench_commit` |
| `device` | The hardware of the shown run, read from its record, never typed by hand: device kind, card model, cards granted, torch and CUDA versions, driver, each only when the record states it; `device not recorded` when it states none. The CSV has the text; the JSON has `{text, kinds, cards, card_indices, torch, cuda, driver}`. Empty or null without a measured value. Card indices are per node, so the same index on two nodes is two cards |
| `kind` | `published` (a paper's value) or `own_prior` (our own earlier value: the inner-speech leakage audit, listed apart from published values) |
| `source` | Where the value comes from: paper and table or figure, or the audit file |

Missing values are empty in the CSV and `null` in the JSON.

`index.json` only:

| Key | Meaning |
|---|---|
| `runs` | Every run of the comparison, newest first: `{run_id, commit, date, measured, gap}`. `run_id` of the first is the run shown. `date` is when the run started, from its run id (ISO 8601, UTC), or from the id of the run it scores again (`rescored_from`); `gap` is against the current published value, null when it cannot be computed |
| `setup_differences` | How the bench's setup differs from the paper's, one item per difference, from the owning experiment in `pipeline/experiments.toml`; `["none"]` when there are none. It is never part of the state |

### Criteria

| Kind | Holds when | Parameter |
|---|---|---|
| `abs_gap` | \|gap\| ≤ tolerance. The default | `tolerance_points` of the experiment, replaced for one target by that target's `tolerance_points` in targets.csv; `tolerance_count` for count targets |
| `relative` | the measured value has the published value's sign, and \|gap\| ≤ fraction × \|published\| | `criterion = "relative"` and `relative_fraction` of the experiment |
| `range` | low ≤ measured ≤ high | `criterion = "range"` and the target's `[low, high]` in the experiment's `ranges`. Only for a paper that reports a range |
| `measured_only` | no comparison: the experiment has no published value and owns no target (`synaptext check` refuses one that does) | `criterion = "measured_only"`, no parameter. For an experiment whose method has no published value, such as a released checkpoint that no paper reports on |

A run script that checks a comparison itself writes the tolerance it used on the record's row (`tolerance` as a
fraction, or `tolerance_points`). `synaptext check` fails when that is not the row's declared criterion.

### Tolerance source

`file` is `pipeline/published/targets.csv` when the target's own `tolerance_points` sets the tolerance, and
`pipeline/experiments.toml` otherwise. `commit` and `date` (the committer date, ISO 8601, UTC) are the first commit
of the unbroken run, back from HEAD, in which that setting already had its current value: the targets.csv row's
`tolerance_points`; the experiment's `criterion`, `tolerance_points`, `relative_fraction` and `ranges` for point
comparisons; its `tolerance_count` for counts. Edits elsewhere in either file do not move it.

- `synaptext dashboard` walks the history of both files, so it needs a full clone, not a shallow one (CI checks out with `fetch-depth: 0`).
  Without it (no git, or a shallow clone) the sources are kept from the committed `index.json`, with a warning.
- A history that starts later than a setting (a repository made from a snapshot, whose first commit has no parents)
  keeps the source the committed `index.json` gives that setting when the walk ends at that first commit. A setting
  changed in any later commit takes that commit as its source.
- A setting changed in the working tree but not committed has `commit` and `date` null. Commit the change, then run
  `synaptext dashboard` again.
- When `date` is later than the shown run's date, the tolerance was set after that run.

### States

| Id | Label | When |
|---|---|---|
| `within_tolerance` | within tolerance | the criterion holds |
| `outside_tolerance` | outside tolerance | it does not hold |
| `not_run` | not yet run | no full record for the method yet |
| `stale` | stale | the run compared against a published value that targets.csv no longer has, and has no `measured` to recompute the gap from |
| `no_comparison_row` | no comparison row | a record exists, but it has no usable row for this comparison |
| `no_tolerance` | no tolerance | no experiment gives this comparison a tolerance |

No state appears on the results pages, which show measured values only; the states are for tools.
`synaptext dashboard --check` fails while any comparison is in one of the last three.

### Other members of index.json

- `columns`: the column list above; `json_only_columns`: `runs` and `setup_differences`.
- `states`: the state ids above, in this order.
- `summary`: the count of comparisons in each state and `total`, then the same by kind in `by_kind.published` and
  `by_kind.own_prior`. The counts are for tools; the README, results/README.md and the results page print no state
  counts.
- `generated_by`, `inputs` and `gap`: what wrote the file, from what, and how the gap is computed.
