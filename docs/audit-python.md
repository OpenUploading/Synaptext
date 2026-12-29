# Audit a decoder from Python

<!-- description: A short notebook tutorial: audit a scikit-learn decoder with synaptext.audit, see a planted split leak flagged, then see grouped folds pass. -->
<!-- nav: Audit from Python -->

`synaptext.audit.audit()` runs the leakage and shortcut audit of [`synaptext audit`](audit.md) on a decoder you have in a
notebook. Give it your `fit_predict` and your arrays, and it returns the same checks and the same record as
`synaptext audit spec.toml`. `audit_files()` does the same for predictions you already have. This page takes about five
minutes: an sklearn decoder on synthetic data with a planted leak is flagged, then the same decoder on folds grouped by
trial passes.

These functions are experimental: their arguments and `AuditResult` may change in any release
([stability.md](stability.md)). The record they write is the stable audit record.

## Before you start

- **The `synaptext` CLI.** The functions run it. Build it in a clone of this repository
  (`cargo build --release --manifest-path crates/bench-cli/Cargo.toml`) or install the `synaptext` wheel
  ([README](../README.md#quick-start)). They look for `$SYNAPTEXT_BIN`, then `synaptext` on `PATH`, then the clone's
  `crates/bench-cli/target/release/synaptext`; `cli=PATH` names it.
- **A Python with numpy, scipy, scikit-learn and pandas** for the notebook. The core env (`synaptext setup core`, at
  `~/.synaptext/envs/core`) has them, and so may your own. The audit runs your code with this same interpreter.
- **The `synaptext` Python package.** `pip install` of the wheel into the notebook's Python installs the package
  with the CLI, so `import synaptext` works there (`synaptext.__version__` is the wheel's version). The
  v0.1.0 wheel installs no Python package: use a wheel of a later release, or one built in a clone
  (`scripts/wheel/build.sh`). In a clone, the package is the clone's `synaptext/` directory: start the notebook in the
  clone. The audit modules need Python 3.10 or newer.

Records go to `<out>/audit/<label>/<run_id>.json`; without `out`, to the workspace `synaptext audit` uses (`$SYNAPTEXT_ROOT`, else
`~/.synaptext`). The tutorial writes to `audits/`, next to the notebook.

## Tutorial

Every output below is the real output of a run. A test runs these cells in order and fails when
an output no longer matches.

<!-- tutorial:start -->
### 1. Data with a planted leak

Sixty trials of two classes, each cut into four windows. The class is a small shift on channel 0. Each trial also has
its own random pattern, unrelated to its class: a decoder that sees windows of a test trial during training can learn
that pattern and score without the class signal.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from synaptext.audit import audit, audit_files

rng = np.random.default_rng(0)
n_trials, n_windows, n_channels, n_times = 60, 4, 8, 32
X, y, trial = [], [], []
for t in range(n_trials):
    label = t % 2
    pattern = rng.standard_normal((n_channels, n_times))  # the trial's own pattern, unrelated to its class
    for _ in range(n_windows):
        x = pattern + rng.standard_normal((n_channels, n_times))
        x[0] += 0.5 if label else -0.5  # the class signal: a shift on channel 0
        X.append(x)
        y.append(label)
        trial.append(f"trial{t:02d}")
X, y, trial = np.array(X), np.array(y), np.array(trial)
X.shape
```

```text
(240, 8, 32)
```

### 2. A decoder

Any function `fit_predict(X_train, y_train, X_test, *, seed)` that returns one prediction per test row. It never sees
the test labels.

```python
def fit_predict(X_train, y_train, X_test, *, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    clf.fit(X_train.reshape(len(X_train), -1), y_train)
    return clf.predict(X_test.reshape(len(X_test), -1))
```

### 3. Folds over windows: the leak is flagged

A common first evaluation: KFold over the rows. Windows of one trial then land in both the training and the test set
of a fold. Pass your folds as `folds`, and the trial of each row as `trials`:

```python
folds = np.empty(len(y), dtype=int)
for k, (_, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=0).split(X)):
    folds[test] = k

result = audit(fit_predict, X, y, trials=trial, folds=folds, n_refit=50, label="kfold-windows", out="audits")
result
```

```text
audit kfold-windows (model mode, classification): FLAGGED
  balanced_accuracy 0.9875 on 240 test items, held-out unit trial
  FAIL  split_leakage     236 of 240 test rows share their trial with the training set of the same fold (5 of 5 folds)
  ok    permutation_null  balanced_accuracy 0.9875 vs pairing null mean 0.4988 (q95 0.6042, 1000 permutations of 60 trials); p = 0.000999
  ok    control_noise     real 0.9875 vs noise input 0.4875: real beats it (paired swap test p = 0.000999)
  ok    control_zero      real 0.9875 vs all-zero input 0.5167: real beats it (paired swap test p = 0.000999)
  ok    refit_null        balanced_accuracy 0.9875 vs refit null mean 0.8727 (50 refits on permuted labels); p = 0.0196
  warn  split_comparison  the user's split gives 0.9875, folds grouped by trial give 0.9417 (+4.58 points) (advisory)
  record: audits/audit/kfold-windows/<run_id>.json
```

The audit ran your decoder on your folds, under noise and all-zero input, on 50 label permutations, and on folds
grouped by trial. `split_leakage` fails: test rows share their trial with the training set. `split_comparison`, an
advisory warning, shows what the shared trials add to the score.

`refit_null` shows the leak too. Its labels are permuted by trial, so they say nothing about the signal. The mean score
is still 0.87 and not 0.5, because the decoder finds a test window's label in the training windows of the same trial.

The result is plain Python:

```python
result.outcome, result.failed
```

```text
('flagged', ['split_leakage'])
```

### 4. Folds grouped by trial: it passes

Without `folds`, the audit makes its own, grouped by the held-out unit (`trials` here), and runs the same checks:

```python
grouped = audit(fit_predict, X, y, trials=trial, n_refit=50, label="grouped-by-trial", out="audits")
grouped
```

```text
audit grouped-by-trial (model mode, classification): PASS
  balanced_accuracy 0.9417 on 240 test items, held-out unit trial
  ok    split_leakage     no trial is in both train and test of a fold (5 folds)
  ok    permutation_null  balanced_accuracy 0.9417 vs pairing null mean 0.4992 (q95 0.6000, 1000 permutations of 60 trials); p = 0.000999
  ok    control_noise     real 0.9417 vs noise input 0.5292: real beats it (paired swap test p = 0.000999)
  ok    control_zero      real 0.9417 vs all-zero input 0.5000: real beats it (paired swap test p = 0.000999)
  ok    refit_null        balanced_accuracy 0.9417 vs refit null mean 0.4928 (50 refits on permuted labels); p = 0.0196
  record: audits/audit/grouped-by-trial/<run_id>.json
```

The score is the grouped one that `split_comparison` reported in step 3. The rest of the KFold score came from
windows of the test trials seen in training.

### 5. Predictions you already have

When the cross-validation happens elsewhere, give its predictions to `audit_files()`: one row per test item, with
`id`, `y_true`, `y_pred`, `fold` and the grouping columns. `split_from_folds=True` rebuilds the split from the `fold`
column; when some items were only ever trained on, pass the split itself (`split=`, every item of every fold). Noise or
zero-input predictions go in `controls={"noise": ...}`.

```python
import pandas as pd
from sklearn.model_selection import GroupKFold

rows = []
for k, (train, test) in enumerate(GroupKFold(n_splits=5).split(X, y, groups=trial)):
    for i, p in zip(test, fit_predict(X[train], y[train], X[test])):
        rows.append({"id": i, "y_true": y[i], "y_pred": p, "fold": k, "trial": trial[i]})
audit_files(pd.DataFrame(rows), split_from_folds=True, label="my-own-cv", out="audits")
```

```text
audit my-own-cv (files mode, classification): PASS
  balanced_accuracy 0.9417 on 240 test items, held-out unit trial
  ok    split_leakage     no trial is in both train and test of a fold (5 folds)
  ok    permutation_null  balanced_accuracy 0.9417 vs pairing null mean 0.4981 (q95 0.5917, 1000 permutations of 60 trials); p = 0.000999
  record: audits/audit/my-own-cv/<run_id>.json
```

Without control predictions, file mode checks the split and the pairing null; `controls=` adds the noise and
zero-input checks.
<!-- tutorial:end -->

## What `audit()` and `audit_files()` return

An `AuditResult`. Its repr is the text report above. All of its fields are plain Python, with no DataFrames:

| Field | Content |
|---|---|
| `outcome` | `"pass"`, `"flagged"` or `"incomplete"` |
| `checks` | one dict per check: `id`, `status` (`pass`, `fail`, `warn`, `skipped`), `reason`, `required` |
| `failed` | the ids of the checks that failed |
| `check(id)` | one check, by id |
| `record_path`, `record` | the record's path, and the record itself (read from that path) |
| `value`, `metric`, `label`, `run_id` | the real score and what it is |
| `exit_code` | what `synaptext audit` exits with: 0 pass, 5 flagged, 6 incomplete |
| `report` | the text report |
| `inputs_dir` | the spec and the inputs the audit read |

An audit that cannot run (a bad argument, no `synaptext`) raises `synaptext.audit.AuditError` with the CLI's message.

## For a paper

`result.to_latex()` and `result.to_markdown()` turn the record into text for a paper:
- a table of every check, with its measured value, what it is compared with, the p-value and the outcome;
- a Methods paragraph made of the record's facts and each check's reason;
- a BibTeX entry for the bench.

They run `synaptext audit --record <record_path> --export latex|markdown`, so the text is the CLI's; `result.export("latex")` gives the parts (`table`, `methods`, `bibtex`) apart. `synaptext.audit_api.export_record(path, "markdown")` does the same for any audit record. What each part holds: [docs/audit.md](audit.md#for-a-paper).

```python
print(result.to_latex())   # the table, the paragraph, and the BibTeX entry in % comments
```

## Arguments

`audit(fit_predict, X, y, ...)`:

| Argument | Meaning |
|---|---|
| `fit_predict` | a function, or a spec's entry string: `"my_decoder.py:fit_predict"`, or a built-in reference decoder, `"synaptext.audit_models:logreg"` or `"synaptext.audit_models:riemann_lr"` |
| `X`, `y` | the data (n rows on axis 0) and one label per row |
| `trials`, `participants`, `sessions`, `groups` | the group of each row; `groups={"sentence": ...}` for any other role |
| `held_out_unit` | the role no fold may have in both train and test; default: trial, sentence, story, session or participant, the first given |
| `folds` | your own fold label per row, audited as given and compared with folds grouped by the held-out unit |
| `n_folds`, `fit_within` | the audit's own folds; `fit_within="participant"` fits within each participant |
| `controls`, `peripheral` | a subset of `["noise", "zero", "peripheral_only"]`; channel indices on axis 1 for `peripheral_only` |
| `task`, `metric` | default `"classification"`, `"balanced_accuracy"` ([docs/audit.md](audit.md#the-spec)) |
| `n_perm`, `n_refit`, `seed`, `alpha` | permutations, refits for the refit null (0 skips it), seed, significance level |
| `gpus`, `gpu_mem_mib` | cards fit_predict may use; each passes the GPU gates of `synaptext run` ([docs/audit.md](audit.md#model-mode)) |
| `label`, `out`, `dataset` | the record's name and folder, and a free-text dataset name |
| `cli`, `python`, `verbose` | which `synaptext` binary, which interpreter runs fit_predict (default: this one), and whether to show the CLI's progress |

`audit_files(predictions, ...)` takes `split`, `split_from_folds`, `controls` (`{name: table}`), `groups`
(`{role: column}`, or a list of columns; default: the columns of the predictions named trial, participant, session,
sentence or story; when only the split has the trial or the held-out unit, name it in `groups`, otherwise single rows are
the unit),
`columns` (renames), `retrieval`, `aggregate`, `decoding`, `perm_within`, `perm_unit`, `per_group`, `distinct_warn`,
`same_output_max`, `no_text` (a metrics-only record, [docs/audit.md](audit.md#metrics-only-records)), and the same `task`, `metric`, `held_out_unit`, `n_perm`, `seed`, `alpha`, `label`, `out` and `cli`.
A table is a pandas DataFrame, a path (CSV, TSV, JSON Lines), a mapping of columns (all of one length) or a list of row dicts. The file
formats are those of [docs/audit.md](audit.md#file-mode).

For generated text, the references and the generated text are the `y_true` and `y_pred` columns, and each input
control is a table of the decoder's text for the same items
([docs/audit.md, "Generated text"](audit.md#generated-text)):

```python
audit_files(preds, split_from_folds=True, task="generation", metric="bleu1", decoding="autoregressive",
            controls={"noise": noise_preds, "zero": zero_preds, "shuffled_input": shuffled_preds})
```

## How it works

Both functions write the inputs and a spec to `<out>/audit/<label>/inputs-<time>/`. The inputs are an `.npz` of `X`,
`y` and the groups plus the pickled `fit_predict`, or the tables as CSV. The functions then run
`synaptext audit spec.toml --json --python <this interpreter>`, which checks the spec, runs your `fit_predict` under the
controls and writes the record. Nothing in Python judges the audit: the checks and the outcome are those of the CLI
(`crates/bench-cli/src/audit`, `synaptext/audit.py`), whether you call it from a terminal, a script or a notebook.
`fit_predict` is pickled with cloudpickle (or joblib's copy of it), so a function defined in a notebook cell works. A
function that cannot be pickled can be put in a file and passed as `"file.py:fit_predict"`.

The spec it wrote is `inputs_dir/spec.toml`; `synaptext audit` runs it again from a terminal.
