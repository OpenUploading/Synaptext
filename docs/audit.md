# `synaptext audit`: check a decoder or dataset that is not ours

<!-- description: Run synaptext audit on a decoder's predictions or fit_predict: the spec, the leakage and shortcut checks, the outcome, exit codes and paper export. -->
<!-- nav: Audit a decoder -->

`synaptext audit` applies this bench's evaluation rules ([`docs/protocol.md`](protocol.md) §3) to someone else's decoding result: grouped splits, permutation nulls, shuffled pairing, noise and zero input, peripheral channels and language-model-only baselines. It writes the result as a record with the same envelope as every run record in `results/` (`synaptext/records.py`).

```bash
synaptext audit SPEC.toml [--out DIR] [--alpha A] [--n-perm N] [--n-refit N] [--distinct-warn F] [--seed S]
            [--no-text] [--python PATH] [--gpu N] [--dry-run] [--export latex|markdown] [--json]
synaptext audit --example [NAME] [--json]
synaptext audit --record RECORD.json --export latex|markdown [--json]
```

There are two ways in:

- **File mode** works with any framework. You give prediction files and nothing of yours runs here.
- **Model mode** takes a Python function `fit_predict`. The bench runs it under every control for you, then audits the predictions exactly as in file mode.

From a notebook, `synaptext.audit.audit(fit_predict, X, y, trials=...)` and `audit_files(predictions, ...)` run the same command on arrays and DataFrames, with no spec to write: [docs/audit-python.md](audit-python.md), a five-minute tutorial.

## Try it

```bash
synaptext setup core                       # once: the core Python env, with uv
synaptext audit --example leaky_windows    # data into the workspace, then the audit; exit 0 when the known result comes out
synaptext audit --example                  # the seven examples
```

`--example` writes the data and specs with `examples/audit/make_synthetic.py` into `<workspace>/examples/audit/`. By
hand, with any Python that has numpy: `python examples/audit/make_synthetic.py --out DIR`, then
`synaptext audit DIR/leaky_windows.toml`.

There are seven examples, and each outcome is known in advance (see `examples/audit/make_synthetic.py`):

| Example | Demonstrates | Mode | Built so that | Outcome |
|---|---|---|---|---|
| `leaky_windows` | the split-leakage check, on windows of one trial that fall in both train and test (evaluation rule 3) | model, built-in `logreg` | windows of one trial fall in both train and test; there is no class signal | flagged: `split_leakage` |
| `peripheral_shortcut` | the peripheral-only control, on a user's own fit_predict file (evaluation rule 4) | model, `my_decoder.py` | the class sits only in two EOG-like channels | flagged: `control_peripheral_only` |
| `honest` | a decoder that passes every check in model mode: refit null and the noise, zero and peripheral controls | model, built-in `riemann_lr` | the class is a covariance difference on the neural channels | pass |
| `planted_leak` | file mode with a split file: the split-leakage check, and a noise control beyond the null (rules 3 and 5) | files, with a split file | trials are shared between train and test, and a noise control scores like the real input | flagged: `split_leakage`, `control_noise` (beyond the null) |
| `generation_collapsed` | text generation: the pairing null and the noise and zero controls flag a decoder that ignores its input | files | the decoder writes the same sentence for every input | flagged: `permutation_null`, noise and zero controls, `same_output` |
| `generation_honest` | text generation that passes: sentence-disjoint folds, distinct outputs, controls below the real score | files | predictions follow the reference; folds are sentence-disjoint | pass |
| `generation_teacher_forcing` | text generation scored with teacher forcing: the decoding check, the same text with and without the signal, and controls that score like the real input | files | the output follows the reference it is given; the input changes 1 item in 10 | flagged: `decoding`, `same_output`, noise, zero and shuffled-input controls |

### What the output looks like

Two of the examples: a decoder whose split shares trials between train and test is flagged, and an honest one
passes. This is the output of a real run; the quick-start test (`tests/quick_start.sh`) fails when it no longer
matches.

<!-- demo:start; tests/quick_start.sh compares this block with the output of the commands in it -->
```text
$ synaptext audit --example planted_leak
audit example-planted-leak (files mode, classification): FLAGGED
  balanced_accuracy 0.8333 on 240 test items, held-out unit trial
  FAIL  split_leakage     237 of 240 test rows share their trial with the training set of the same fold (5 of 5 folds)
  ok    permutation_null  balanced_accuracy 0.8333 vs pairing null mean 0.2506 (q95 0.3250, 1000 permutations of 80 trials within participant); p = 0.000999
  ok    per_group         2 of 2 participant groups have p < 0.05 on their own
  FAIL  control_noise     real 0.8333 vs noise input 0.8333: real does not beat it (paired swap test p = 0.594); the control itself is beyond its own pairing null (p = 0.000999): the decoder scores without neural signal
  record: ~/.synaptext/audit/example-planted-leak/<run_id>.json
example planted_leak: flagged (split_leakage, control_noise), the result it was built to give

$ synaptext audit --example honest
audit example-honest (model mode, classification): PASS
  balanced_accuracy 1.0000 on 160 test items, held-out unit trial
  ok    split_leakage            no trial is in both train and test of a fold (5 folds)
  ok    permutation_null         balanced_accuracy 1.0000 vs pairing null mean 0.5000 (q95 0.5625, 1000 permutations of 160 trials within participant); p = 0.000999
  ok    per_group                2 of 2 participant groups have p < 0.05 on their own
  ok    control_noise            real 1.0000 vs noise input 0.5000: real beats it (paired swap test p = 0.000999)
  ok    control_zero             real 1.0000 vs all-zero input 0.5000: real beats it (paired swap test p = 0.000999)
  ok    control_peripheral_only  real 1.0000 vs peripheral (EOG/EMG) channels alone 0.4250: real beats it (paired swap test p = 0.000999)
  ok    refit_null               balanced_accuracy 1.0000 vs refit null mean 0.4717 (50 refits on permuted labels); p = 0.0196
  record: ~/.synaptext/audit/example-honest/<run_id>.json
example honest: pass, the result it was built to give
```
<!-- demo:end -->

### Auditing a measured run

`examples/audit/ubm_typing/run.sh` audits the Universal Brain Model's saved test predictions on NeuralBench-EEG
typing (E9.1) in file mode: the run's aggregate pass writes each adaptation's predictions, its split with the sentence
groups, its noise, zero and shuffled-label controls and a spec under the run's raw directory, and the script runs
`synaptext audit` on each spec named in the record (`audit_specs`). The held-out unit is the sentence, and labels are
re-paired within participant.
It demonstrates file mode on a foundation model's real predictions, with the run's own controls.

`examples/audit/e12/run.sh` demonstrates that the audit agrees with a measured run: it runs E1.2 with
`--save-predictions`, audits its `inner/trial_cv_C1` predictions in file mode and in model mode, and `compare.py`
checks the audit's score and null against the E1.2 records. It needs a bench workspace with E1.2's data.

## The spec

```toml
label = "my-decoder"            # names the record: <out>/audit/<label>/<run_id>.json
task = "classification"         # classification | generation | retrieval
metric = "balanced_accuracy"    # classification: accuracy, balanced_accuracy; generation: wer, cer, bleu1..bleu4,
                                # rouge1_f; retrieval: top_k
held_out_unit = "participant"   # the unit that must never be in both train and test of a fold: a role under [groups],
                                # or "item" (each row is its own unit)
dataset = "free text"           # optional, copied into the record
decoding = "autoregressive"     # generation only: autoregressive | teacher_forcing (or teacher_forced) | unknown
alpha = 0.05                    # optional, default 0.05; --alpha overrides
n_perm = 1000                   # optional, default 1000 (pairing null, paired swap tests, per-group nulls); --n-perm
seed = 0                        # optional; --seed
distinct_warn = 0.10            # generation only, optional, default 0.10; --distinct-warn
same_output_max = 0.5           # generation only, optional, default 0.5: see "Generated text"
no_text = false                 # optional; true or --no-text: a metrics-only record (see "Output")
perm_within = "participant"     # optional; default "participant" if that role exists; "none" permutes over all of them
perm_unit = "trial"             # optional: the rows that move as one: a role, or "item"; default: see "What is permuted"
per_group = "participant"       # optional; default "participant" if that role exists

[groups]                        # role = column name in the files (file mode) or array name in the .npz (model mode)
trial = "trial_id"
participant = "subject"

[columns]                       # optional renames; defaults shown
id = "id"
y_true = "y_true"
y_pred = "y_pred"
fold = "fold"
seed = "seed"
rank = "rank"
role = "role"

[aggregate]                     # optional: how predictions become one score (default: pooled; see below)
per_fold = true                 # score each fold, then take the mean over folds
by = "participant"              # do that within each participant, then take the mean over participants
```

Relative paths are relative to the spec file. `synaptext audit --dry-run` checks the spec and the headers of every file, prints the normalised spec and runs nothing. Without `perm_unit`, and except for generated text, it also reports a `trial` or, for classification, a held-out unit whose column is in neither the predictions nor the split. Every problem is reported at once.

### File mode

```toml
[files]
predictions = "preds.csv"       # CSV, TSV (.tsv) or JSON Lines (.jsonl)
split = "split.csv"             # optional: every item of every fold, train rows included
# split_from_folds = true       # instead of split: k-fold CV over exactly the predicted items

[controls]                      # optional: same schema as the predictions (id and y_pred are enough)
noise = "preds_noise.csv"       # the trained model, tested on noise input
zero = "preds_zero.csv"         # ... on all-zero input
shuffled_train = "preds_shuf.csv"  # a model trained on shuffled input-label pairs
lm_only = "preds_lm.csv"        # the language model alone (evaluation rule 7)
peripheral_only = "preds_eog.csv"  # trained and tested on EOG/EMG channels alone (rule 4)
```

- **Predictions:** one row per test item, with `id`, `y_true` and `y_pred`. Optional columns are `fold`, `seed` (several seeds of the same items) and the grouping columns (a `trial` or a held-out unit may be in the split file instead: "What is permuted"). Labels are compared as text: `1` and `"1"` are the same label, `1` and `1.0` are not. Predictions that share no label with `y_true` are an error, not a score of zero. A classification row without a prediction counts as wrong, and `missing_predictions` counts such rows. For retrieval, give `rank` (the 1-based rank of the true candidate, a whole number) instead of `y_pred`, and add `[retrieval] candidates = K` and `top_k = k`; `y_true` is then optional and names the true candidate. Files are UTF-8, and every row has the header's number of cells. A value that starts with a double quote must itself be quoted, with the quotes in it doubled, as csv writers do. In a tab-separated file, a cell that holds both a tab and a line break is an error, because an unquoted one of these runs on over the next rows.
- **Split:** `id`, `fold`, `role` (`train` or `test`) and the grouping columns, for every item in every fold. Without a split, the leakage check cannot run and the audit is `incomplete`. `split_from_folds` derives the split from the predictions' `fold` column. Use it only when the folds cover every item: an item that was only ever used for training is invisible to it. When seeds have folds of their own, each seed's folds are checked.
- **Controls** are matched to the predictions by `(seed, id)`. A control file without a `seed` column is used for every seed.

[`examples/audit/my-decoder.toml`](../examples/audit/my-decoder.toml) is a commented file-mode spec to copy: a
classifier tested on windows of trials, with the trial as the held-out unit. It reads three files under `data/`,
which you write from your own run. Three rows of each, for two participants:

`data/preds.csv`, one row per test item:

```csv
id,y_true,y_pred,fold,trial,participant
s01-t017-w0,left,left,0,s01-t017,s01
s01-t042-w1,right,left,0,s01-t042,s01
s02-t003-w0,right,right,1,s02-t003,s02
```

`data/split.csv`, every item of every fold, train rows included:

```csv
id,fold,role,trial,participant
s01-t005-w0,0,train,s01-t005,s01
s01-t017-w0,0,test,s01-t017,s01
s02-t003-w0,1,test,s02-t003,s02
```

`data/preds_noise.csv`, the same model on noise input; `id` and `y_pred` are enough:

```csv
id,y_pred
s01-t017-w0,right
s01-t042-w1,left
s02-t003-w0,left
```

Then `synaptext audit my-decoder.toml --dry-run` checks the spec and the headers, and `synaptext audit my-decoder.toml` runs the audit.

### Model mode

```toml
[model]
entry = "my_decoder.py:fit_predict"   # or a module: "synaptext.audit_models:logreg" / "synaptext.audit_models:riemann_lr"
data = "data.npz"                     # arrays X (n, ...), y (n,), and one array per [groups] role
x = "X"                               # optional array names
y = "y"
user_folds = "fold"                   # optional: your own fold label per item, audited as given and compared with ours
fit_within = "participant"            # optional: folds and fits within each participant (subject-specific decoders)
n_folds = 5                           # folds grouped by held_out_unit when user_folds is not given
n_refit = 100                         # refits for the refit null (0 to skip); --n-refit overrides
peripheral = [64, 65]                 # optional channel indices on axis 1 of X, for the peripheral-only control
controls = ["noise", "zero", "peripheral_only"]   # default: noise and zero, plus peripheral_only when channels are named;
                                                 # "shuffled_input" (opt-in) gives each test item another test item's
                                                 # input from the same fold
gpus = 1                              # optional: GPUs fit_predict needs (default 0: it sees none); name them with --gpu
gpu_mem_mib = 16000                   # optional, with gpus: expected peak per card in MiB
```

The contract is `fit_predict(X_train, y_train, X_test, *, seed) -> one prediction per test row`: a label, not a row of probabilities. The `seed` keyword is passed only if the function accepts it. A control on which the function raises leaves the outcome `incomplete`; if the decoder cannot take such input, leave that control out of `controls`. The function never sees test labels, so teacher forcing cannot happen through this interface.

**GPUs.** By default fit_predict sees no GPU (`CUDA_VISIBLE_DEVICES` is empty), as a CPU job of `synaptext run` does. The built-in reference decoders (`logreg`, `riemann_lr`) are small linear fits and need none. A spec whose fit needs cards asks for them with `[model] gpus` (and `gpu_mem_mib`, its expected peak per card), and the command names them: `synaptext audit spec.toml --gpu 3`. Each card then passes the same gates as `synaptext run`'s, from the machine's profile (`pipeline/bench.toml` on a bench site, the local profile elsewhere): it is approved, no running bench job holds it, and it is idle or not full (`gpu.share`: enough free memory for `gpu_mem_mib` plus headroom, utilization under the limit). The gates print on stderr; one that fails refuses the audit before anything runs. A taken card is noted in the profile's reservations file and noted again when the audit ends. fit_predict sees only the granted cards (`CUDA_VISIBLE_DEVICES`, in nvidia-smi's order) and `SYNAPTEXT_GPU_MEM_MIB`, which `synaptext.gpu.cap_memory()` reads to cap the process on a shared card. The audit runs in the foreground and is not a registered job: `synaptext status` does not list it.

What runs, all on the same folds:

| Run | Train on | Test on |
|---|---|---|
| real | the data | the data |
| noise | the data | Gaussian noise with the training rows' per-feature mean and SD |
| zero | the data | zeros of the same shape |
| peripheral_only | the named channels only | the named channels only |
| refit null (`n_refit` times) | labels permuted (see "What is permuted"), the whole cross-validation refitted | the same permuted labels: the null of the survey's leakage audit |
| grouped (only with `user_folds`) | the data, on folds grouped by `held_out_unit` | — : shows how much your split inflates the score |

Folds are your own (`user_folds`) if you give them; otherwise they are grouped by the held-out unit. Classification uses `StratifiedGroupKFoldFixed` from `synaptext/protocols.py`. When the unit is `item`, the folds are stratified trial folds. Generation deals the groups into folds at random. When there are fewer groups than folds, each group is its own fold. The run writes the predictions, the split and each control as files under `<out>/audit/<label>/<run_id>/`, then audits them.

`fit_within = "participant"` (any role under `[groups]`) makes the folds inside each participant, and every fit sees one participant's items only, as most EEG and MEG decoders are trained. The fold labels in the written files are then `<participant>/<k>`. Without it, a fit's training set holds items of every participant. With `fit_within`, permute labels within a role that does not span participants (`perm_within = "session"` with session ids that carry the participant), or within the participant itself.

The built-in reference decoders let you audit a dataset that is not ours:

- `synaptext.audit_models:logreg`: standardised, flattened features, then logistic regression.
- `synaptext.audit_models:riemann_lr`: the inner-speech pipeline (OAS covariance, tangent space, logistic regression, C = 1), the same code as `synaptext/protocols.py` `evaluate`, so on the same folds it gives the same predictions as our inner-speech records. X must be shaped (n, channels, time). A covariance that is not positive definite (all-zero input, as the zero control gives, or a flat channel) has its eigenvalues raised to a floor set from the training covariances (`floor_spd`), so the zero control runs; the covariances real recordings give are left as they are. Its features do not depend on the labels, so it keeps them in memory per (training set, test set), keyed by a hash of the arrays' bytes, and the refit null refits only the classifier, as `evaluate` does. The cache holds at most 4 GiB of features (`FEATURE_CACHE_BYTES`) and drops the oldest entries beyond that.

## Checks and outcome

| Check | Pass when | Required |
|---|---|---|
| `split_leakage` | no test item shares its held-out unit with that fold's training set (overlap in the other grouping columns is listed, not failed), and no predicted item is a training item of the split. A predicted item the split does not list, or a fold without training rows, leaves it unchecked (`skipped`) | yes |
| `sentence_overlap` | generation: no target text is in both train and test of a fold (rule 5); otherwise `warn` (`skipped` when the split has no `y_true`) | advisory |
| `permutation_null` | the score beats re-pairing `y_true` with `y_pred` at random (`n_perm` times; see "What is permuted"), p < alpha. The record shows nominal chance next to the null mean, and notes a gap of more than 2 points | yes (not retrieval) |
| `refit_null` | model mode: the score beats `n_refit` refits on permuted labels, p < alpha | yes |
| `per_group` | at least one participant is significant on their own; the count is reported | advisory |
| `control_<name>` | the real predictions beat the control (noise, zero, shuffled_input, shuffled_train, lm_only, peripheral_only, or any name): paired swap test, p < alpha. Each draw swaps each unit's real and control predictions with probability 1/2 and recomputes the metric difference, so the test works for corpus metrics (WER, BLEU, balanced accuracy). A control that beats its own pairing null is called out; for noise, zero and lm_only, the decoder then scores without neural signal | yes |
| `input_controls` | generation: a noise or zero control is present (rule 5) | yes |
| `distinct_outputs` | generation: at least 10% of predictions per seed are distinct (E2.3 found 1 to 4 distinct outputs) | advisory |
| `decoding` | generation: `autoregressive` declared. `teacher_forcing` fails, stated as "scored with teacher forcing; the reference text is an input" (E2.2/E2.3); undeclared is a warning | yes for `teacher_forcing`, else advisory |
| `same_output` | generation: for each input control (noise, zero, shuffled_input), at most `same_output_max` of the items get the same text as from the real input | yes |
| `retrieval_chance` | retrieval: top-k hits beat top_k / candidates, one-sided binomial p < alpha (rule 6); when a unit has several rows, a t-test over the units has to give p < alpha too. `skipped` when a hit in every row could not give p < alpha, or when chance is above 1/2 and the result depends on whether units are hits or misses as a whole | yes |
| `missing_predictions` | classification: only there when rows have no prediction, with their number | advisory |
| `split_comparison` | model mode with `user_folds`: your split's score is within 2 points of grouped folds | advisory |

`split_leakage` and `sentence_overlap` count per fold, then sum over folds. In each fold, a test row counts when its value (held-out unit, other grouping column or target text) is among that fold's training rows. A row that is a test row in several folds counts once in each of them. The check also gives the folds with an overlap, the number of shared values and up to three of them (`examples`, left out by `--no-text`).

The verdict is `pass` when every required check passes, `flagged` when a required check fails, and `incomplete` when a required check could not run for lack of input. The check's reason says what is missing.

### What is permuted

Rows are often not independent. The windows of one trial, the readers of one sentence and the seeds of one test set tend to be right or wrong together, so a test that treats every row as its own observation finds significance in a decoder at chance. The nulls and the paired tests therefore move whole units: every row of a unit, in every seed, takes its new label together, and swaps its real and control predictions together.

| Task | The unit, unless `perm_unit` names one |
|---|---|
| classification | the held-out unit, when each has one label, and the `trial`, when that role is given; else the item |
| generation | the reference text, case, spacing and punctuation aside (vowel, tone and accent marks count): everyone who read a sentence |
| retrieval | the true candidate, when the predictions have `y_true`, and the `trial`, when that role is given; else the item |

- **Two units.** When one lies inside the other (each trial has one candidate), the larger one is the unit. When they cross (every trial has the same 50 words), each test is made with both, and the larger p counts.
- **Within a participant.** Labels are exchanged between the units of one `perm_within` group, the participant by default. When participants share units (they read the same sentences), one exchange is made for all of them.
- **A trial with several labels** takes all its labels from one other trial that has as many, and they change places in it together, by one step around their order. So a decoder that is right or wrong on whole trials gains nothing from a trial's many windows.
- **Units that are not alike.** When trials differ in length, or some participants did not read some sentences, an exchange makes some labels more common than they are in `y_true`, and that alone changes the score of a decoder that always gives the commonest one. The same happens when the score is a mean over folds and the folds hold the classes in different shares. Each draw is then scored against its own chance level: the mean score of its labels against the outputs shuffled within each participant and seed. `summary.null.chance_corrected` says whether this was done.
- **Units with different numbers of rows** (classification). When a few long trials carry one label, the score rests on these few. The pairing null, also per group, and the refit null are then tested a second time, on the pooled score with each unit counted once, and the larger p counts (`p_each_unit_once`). The refit null's p-values per group are made with the score alone.
- **Ids.** A `trial` is told apart by its participant and session, because trials are often numbered anew in each. Number trials uniquely within them, also across runs and blocks. Any other id that occurs twice is one unit, unless its labels differ between participants.
- **Where the unit is read.** Without `perm_unit`, the `trial` and, for classification, the held-out unit may be left out of the predictions when the split file has them: the audit takes each row's value from the split by `id`. With a `trial` it takes the session and participant that tell it apart, when the predictions lack them too. The columns that `perm_within` and `per_group` name (by default `participant`, when the spec has it) must still be in the predictions. When a spec names a `trial` or, for classification, a held-out unit, and neither file gives one value of it for every predicted row, the audit ends in an error. For generated text the unit is the reference text, so this does not apply.

The reason of `permutation_null` states what moved, for example `1000 permutations of 80 trials within participant`, and the record has it in `thresholds` (`perm_unit`, `n_perm_units`; for two units, both names and the smaller number).

If several rows come from one recording, give its column as `trial` under `[groups]`, or name the role in `perm_unit`: the audit cannot see it otherwise. The paired test keeps the trained models fixed, so it says nothing about the spread between trainings; the record has the gap of each seed and its SD.

With few units, a permutation test may be unable to give p < alpha: four trials can be swapped in 16 ways, so p is at least 1/16, and labels that are the same in every trial of a participant cannot move at all. The check is then `skipped` and says so.

The pairing null is still too lenient when a few rows carry much of the score. Two cases are known: a short fold or session with mostly one label, in a mean over folds or sessions, and generated text in which one reference text makes up much of the test set. In simulations of such designs, 11 to 22% of decoders at chance passed at alpha 0.05. Check the pooled score as well, or use a test set in which the texts repeat about equally often.

A number of draws whose smallest p-value, 1 / (`n_perm` + 1), is not below alpha is an error in the spec.

### Which score: pooled or averaged

By default, a score is one metric over all test predictions of a seed, pooled, then the mean over seeds. Most papers, and this bench's own records, average instead: the metric of each fold, the mean over folds, and for subject-specific decoders that per participant, then the mean over participants. Give `[aggregate]` to match the number you are checking:

| `[aggregate]` | The score of one seed |
|---|---|
| (none) | the metric over all predictions (pooled) |
| `per_fold = true` | the metric per fold, then the mean over folds |
| `by = "participant"` | the metric over each participant's predictions, then the mean over participants |
| `per_fold = true`, `by = "participant"` | the metric per fold within each participant, the mean over that participant's folds, then the mean over participants (the inner-speech records, e.g. E1.2) |

The two differ when groups or folds differ in size or accuracy. Pooled is right when the claim is about all test items at once; use the averaged form when the number you are auditing was averaged. The same aggregation is used for every score the audit computes: the real score, the permutation and refit nulls, the per-group scores and every control. The record states it (`aggregate`, with a sentence in `description`), and so does the `--json` document. `per_fold` needs a `fold` column; `by` needs the role's column. Retrieval is always scored pooled.

### Which null: pairing or refit

The audit reports two different nulls, and they answer different questions.

- The **pairing null** (`permutation_null`, both modes) keeps the predictions fixed and re-pairs them with the true labels at random. It asks whether the predictions match their own labels better than chance pairing does. Its mean sits at nominal chance, because nothing was refitted.
- The **refit null** (`refit_null`, model mode only) permutes the labels and runs the whole cross-validation again, so the classifier learns from the permuted labels. This is the null of the survey's leakage audit and of our inner-speech records. With random trial-level folds it can sit *below* nominal chance. For accuracy, or balanced accuracy pooled over the folds (the default), it is enough that a fold's training set holds fewer of the classes its test set holds more of. Balanced accuracy averaged per fold is not moved by that alone. There the null can fall below chance when labels are permuted within session and the folds mix sessions, because each session's training trials hold fewer of the classes its test trials hold more of. E1.2 permutes within session and averages per fold: for 4 classes and C = 1 its null is 22.5% with stratified random folds over the pooled sessions and 25.0% with the session held out.

So the pairing null cannot stand in for a refit null, and a score below nominal chance can still be at its refit null. To check a refitted decoder's claim against its own null, use model mode; file mode can only give the pairing null. In model mode the record keeps both: `chance.null_mean` is the pairing null's mean and `chance.refit_null_mean` the refit null's.

### Metrics

Metrics are corpus-level within each scored set (all predictions of a seed, or one fold, see above). Generated text is scored with `synaptext/unit_stats.py`, the definition this bench's reading-EEG scorers and `synaptext compare` use, so an audit's numbers and our records' are computed the same way: per-item statistics, summed over the scored set.
- `bleu1`–`bleu4`: corpus BLEU on whitespace tokens with uniform weights and no smoothing (torchmetrics `BLEUScore`).
- `wer`: total word edit distance over total reference words (jiwer); `cer`: the same on characters, spaces included.
- `rouge1_f`: the mean ROUGE-1 F of the items (torchmetrics `rouge_score`, lower-cased, punctuation removed, no stemming). Its tokenizer keeps the letters a-z and digits only, so it is refused when most reference texts have none.

BLEU and WER split text at spaces. For text written without them, such as Chinese or Japanese, use `cer`, or put spaces between the words first.

None of them needs a package beyond numpy. `tests/test_compare_parity.py` holds them to torchmetrics and jiwer.

`balanced_accuracy` is the mean recall over the classes present in `y_true`. P-values are (1 + #null at least as good) / (1 + n), ties included. For WER and CER, lower is better, and every comparison accounts for that.

### Generated text

For EEG or MEG to text, set `task = "generation"`. Each row's `y_true` is the reference text and `y_pred` the text the decoder generated. Give one control file per input control, with the decoder's text for the same items:
- `noise`: noise in place of the recording;
- `zero`: an all-zero input;
- `shuffled_input`: another item's recording.

Columns are `id`, `y_pred`. The checks that matter most here:

- **Decoding.** Under teacher forcing, the reference text is fed to the decoder as its previous tokens. Its scores then follow the reference, not the recording. `decoding = "teacher_forcing"` is a required check that fails, with the reason "scored with teacher forcing; the reference text is an input". Score autoregressive generation to audit the decoder itself.
- **Real against each control.** This is the paired swap test on the metric, as for any control.
- **The pairing null.** It scores the generated text against other items' references. A decoder that writes text matching its own item beats it.
- **`same_output`.** This counts the items whose text, once case and spacing are ignored, is the same with the real input and with an input control. A decoder that writes the same text with and without the signal fails when more than `same_output_max` (default 0.5) of the items do so for any input control.
- **`distinct_outputs` and `sentence_overlap`.** These warn about a decoder that writes a few fixed sentences, and about a target sentence that is in both train and test.

Every generation record also has `summary.text_metrics`: BLEU-1 to BLEU-4, ROUGE-1 F and WER for the real input and for each control, aggregated as the checks are. `--export` prints them as a second table. The example `generation_teacher_forcing` (`synaptext audit --example generation_teacher_forcing`) shows these checks on synthetic text. The text is drawn from a small fixed vocabulary, never from a dataset.

## Output

Exit codes (also in `synaptext audit --help`) work like a linter's, so CI and agents can gate on them:

| Code | Meaning |
|---|---|
| 0 | verdict `pass` |
| 5 | verdict `flagged`: a required check failed |
| 6 | verdict `incomplete`: a required check could not run for lack of input |
| 1 | error: bad spec, missing column, no Python, Python failed |
| 2 | usage error (unknown flag) |

With `--example NAME` the code says whether the example gave its known result: 0 when it did (whether that result
is pass or flagged), 1 when it did not; the JSON document adds `example` (`name`, `expected`, `expected_failures`,
`matches`).

With `--json`, stdout carries exactly one JSON document and messages go to stderr:

```json
{"command": "audit", "ok": true, "verdict": "flagged", "exit_code": 5, "record_path": ".../audit/my-decoder/<run_id>.json",
 "label": "my-decoder", "run_id": "...", "mode": "files", "task": "classification", "metric": "balanced_accuracy",
 "value": 0.91, "aggregate": {"per_fold": false, "by": null, "pooled": true, "description": "..."},
 "held_out_unit": "participant", "n": {...}, "chance": {...}, "checks": [...], "summary": {...},
 "bench_commit": "...", "report": "audit my-decoder (files mode, classification): FLAGGED\n  ..."}
```

`report` is the text report the command prints without `--json`.

On an error the document is `{"command": "audit", "ok": false, "error": "...", "exit_code": 1, "verdict": null}`. Every document has `verdict`; it is null when no audit ran, as with `--dry-run`. Like every `--json` document, it also has `"schema_version": 2`. No prompt is ever shown.

The record (`<out>/audit/<label>/<run_id>.json`) has the run-record envelope (`family` = "audit", `method` = label, `run_id`, `bench_commit`, `written_utc`, `environment`) plus `kind`, `audit_schema`, `mode`, `task`, `metric`, `higher_is_better`, `dataset`, `alpha`, `n_perm`, `seed`, `aggregate` (how the scores were averaged, see above), `thresholds` (every value the outcome depends on: alpha, n_perm, seed, perm_within, perm_unit and the number of its units, per_group, distinct_warn, same_output_max, n_refit, and the 2-point null-vs-chance and split-comparison notes), `held_out_unit`, `split_units`, `inputs` (paths and sha256), `n`, `chance` (nominal and pairing-null mean; in model mode also `refit_null_mean`), `summary` (real, null, and one entry per control: value, difference, swap p, seed SD; generation also `text_metrics`), `per_group`, `split_leakage`, `checks`, `verdict`. Model mode adds `model` (entry, folds, `fit_within`, fits, the refit null with per-group means, the split comparison, the data's sha256) and `raw_dir`. Audit records never go into this repository's `results/`: they are not our measured values, and `synaptext report` and `synaptext dashboard` do not read them.

`<out>` is `--out`, else the workspace: `$SYNAPTEXT_ROOT` when it is set, else `~/.synaptext` (the toolkit's default).

A record written from this version on also has `synaptext_version`, the version of the `synaptext` that ran the audit (a record written before the Synaptext rename has it under the field's older id, listed in `crates/bench-cli/src/legacy.rs`; `--export` reads both).

### Metrics-only records

A record keeps a few example values: the group values that `split_leakage` found in both train and test, and, for generation, the target texts that `sentence_overlap` found. When the data's text may not leave the machine (a dataset whose terms forbid sharing it), run with `--no-text` (spec `no_text = true`; `audit_files(..., no_text=True)`). Every `examples` list is then left out, the counts stay, and the record says `"text_free": true`. Two things stay as given, so keep them free of text: the group values that key `per_group` (use ids, such as a participant code or a hash of the sentence, not the sentence itself), and the spec's `dataset` string.

`python -m synaptext.text_free RECORD.json [EXPORT.md] [--extra FILE]` checks a record, or its export, before it leaves the machine. It reports an `examples` key, a record that does not say `text_free`, and any string, value or key, of more than three words with a word that is not in the bench's own text (the audit's source files, the citation the export carries, and each `--extra` file, such as the script that wrote the spec). In a script written without spaces, such as Chinese, Japanese or Thai, more than four characters count as such a string; absolute paths do not. Its messages give paths and counts, never the words they found; a reported key stands in them as its position. It exits 1 when any file has a problem.

## For a paper

`--export latex` or `--export markdown` prints an audit as text to paste into a paper, in place of the report (the report then goes to stderr). `synaptext audit --record RECORD.json --export FORMAT` does the same for a record already written: nothing runs, and no Python is needed. The export has three parts:

1. **A table of every check**, one row each:
   - the check;
   - the measured value (in the record's metric);
   - what it is compared with: the pairing null's mean and 95th percentile, the control's score, the refit null's mean, the grouped folds' score, or chance;
   - the p-value;
   - the outcome (`pass`, `fail`, `warn`, `skipped`; "advisory" for checks that do not decide the outcome).
2. **A Methods paragraph.** It names the decoder (the spec's label), the synaptext version and commit, and the mode. It gives the task, metric, number of test items, held-out unit and folds, then alpha, the number of permutations, the number of refits and the seed. Then each check follows, as `<check>: <its reason in the record>.`, and finally the outcome, the checks that did not pass, and the record's run id.
3. **A BibTeX entry for the bench**, which the paragraph cites (`\cite{...}` in LaTeX, `[@...]` in Markdown). It is built from the repository's `CITATION.cff`, with the version and commit of the record. A repository without `CITATION.cff` cites the entry of README.md's "Citing" section as written. In LaTeX the entry is printed in `%` comments, for your `.bib` file.

Every word of the table and the paragraph comes from the record: no adjective, no statement about the decoder beyond the checks, nothing about the paper. The same record and citation give the same bytes. The exports of the README's two examples (`planted_leak`, `honest`) are in [`crates/bench-cli/tests/fixtures/audit_export/`](../crates/bench-cli/tests/fixtures/audit_export/), with the records they come from; a test holds them to the command's output.

With `--json`, the document has `export`: `format`, `table`, `methods`, `bibtex`, `citation_source` (`CITATION.cff` or `README.md`) and `text` (the three together). From Python: `AuditResult.to_latex()` and `.to_markdown()` ([docs/audit-python.md](audit-python.md#for-a-paper)).

## Audit of a released method

The first audit of a released method's outputs is in [`docs/audits/`](audits/). It covers Wang's BART decoder ([MikeWangWZHL/EEG-To-Text](https://github.com/MikeWangWZHL/EEG-To-Text)), as retrained and decoded by this bench's experiment E2.5 (run `20261208T224706Z-e25`, `results/reading_eeg/disjoint_split_e25/`). Nothing was retrained for the audit: it read the decoded files of that run.

**Inputs.**
- ZuCo 1.0 SR, NR and TSR, on E2.5's sentence-disjoint split: 1068 test items from 12 participants and 99 sentences.
- Three seeds (312, 1312, 2312), so 3204 rows.
- For every item, the decoder's text with the real recording and with three input controls: noise, all-zero input, and another item's recording. These come from E2.5's `eval_noise`, `eval_zero` and `eval_shuffled` passes.
- Two decoding modes: autoregressive, and teacher forcing, where the reference tokens are fed to the decoder.
- The split's train rows are E2.5's training units. The held-out unit is the sentence: a 16-digit hash of the normalised label, so no text is in the inputs' group columns.

**How it ran.**
- The pipeline `audit_e25` ([`pipeline/pipelines/audit_e25.toml`](../pipeline/pipelines/audit_e25.toml)) ran it on one GPU node of the project's cluster.
- It matched each decoded line to its test unit: the upstream loader's order, each reference line a prefix of its unit's label, and the shuffled pass's pairs in the same order. All 24 files matched all 1068 units.
- It then ran `synaptext audit --no-text`: metric `bleu1`, pooled over the predictions of each seed, `n_perm = 1000`, alpha 0.05. The unit of the nulls and the paired tests is the reference text ("What is permuted", above): 99 sentences, each moved once for all its readers and seeds.
- The inputs never left the node. The records passed `synaptext.text_free` there before they were printed into the job log, and `tests/test_text_free.py` holds the committed records and exports to the same check.
- The BLEU-1 values in the records match E2.5's own record for the same files to four digits.

| Check | Autoregressive | Teacher forcing |
|---|---|---|
| `split_leakage` (sentence) | `fail`: 27 of 1068 test rows have a sentence that is also a training unit's label (3 sentences) | `fail`: the same 27 rows |
| `sentence_overlap` (advisory) | `skipped`: the split file holds no texts; `split_leakage` compares the sentences by their hash | `skipped`, the same |
| `permutation_null` | `pass`: 0.0887 against a null mean of 0.0877 (q95 0.0882), p = 0.002 | `pass`: 0.2424 against 0.0866 (q95 0.0955), p = 0.001 |
| `per_group` | `pass`: 4 of 12 participants with p < 0.05 | `pass`: 12 of 12 |
| `control_noise` | `fail`: noise input 0.0948, paired swap p = 1 | `fail`: noise input 0.2455, p = 0.965 |
| `control_shuffled_input` | `pass`: 0.0874, p = 0.029 | `pass`: 0.2413, p = 0.038 |
| `control_zero` | `pass`: 0.0815, p = 0.001 | `pass`: 0.2400, p = 0.036 |
| `same_output` (at most 50%) | `fail`: same text as with the real input for 1883 (noise), 2058 (zero) and 2070 (shuffled) of 3204 rows | `pass`: 887, 1251 and 1496 of 3204 |
| `distinct_outputs` (advisory) | `warn`: 1 to 13 distinct texts per seed for 1068 items | `pass`: 157 to 674 |
| `decoding` | `pass` | `fail`: teacher forcing |
| Outcome | flagged | flagged |

This is the audit of 2026-12-21. An earlier one, of 2026-12-11, read the same outputs and moved each row on its own, so a sentence counted once for each of its up to 12 readers. Every score is the same in both, and so is the outcome of every check that both have. These p-values changed: for the autoregressive outputs, the permutation null (0.001 to 0.002) and shuffled input (0.010 to 0.029); with teacher forcing, shuffled input (0.001 to 0.038), zero input (0.001 to 0.036) and noise input (1 to 0.965).

The autoregressive outputs match their own sentences a little better than random pairing gives, by 0.001 BLEU-1. That is no sign of decoding from EEG: noise input scores higher (0.0948), and most outputs are the same text with and without the recording.

Each record's `summary.text_metrics` also gives BLEU-2 to BLEU-4, ROUGE-1 F and WER for the real input and each control.

**Where the 27 rows come from.**
- E2.5's split is disjoint by canonical sentence: the text most participants have at a slot. It is not disjoint by each participant's own label.
- In E2.5's view, 11 train units of one participant (ZKB, task3-TSR, slots 257–267) carry as their label the canonical sentence of another slot.
- 3 of those 11 labels are test sentences, which 27 of the 1068 test units have. The other 8 are val sentences.
- `families/reading_eeg/dev/units.py` found this before the audit ([`families/reading_eeg/SPEC.md`](../families/reading_eeg/SPEC.md) §4.1, note of 2026-12-10). The audit's sentence key is the same as the manifest's `text_key_sha256`: a hash of `split_audit.loose` of the label.
- Protocol `zuco1-srnrtsr-disjoint@1` leaves out these 11 units, and 21 val units of the same kind ([`pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml`](../pipeline/protocols/zuco1-srnrtsr-disjoint@1.toml)). Its manifest (`pipeline/protocols/splits/zuco1-srnrtsr-disjoint@1.json`) shares no `text_key_sha256` between any two of train, val and test.
- E2.5 trained on its view, which holds the 11 units, before that protocol existed. Its record stays tied to that view, and the audit reads E2.5's view.
- The audit's split holds the train role only. The 197 test units whose sentence is the label of one of the 21 val units are not counted here; E2.5 uses val only to choose its checkpoint.

**The re-score.** E2.5's outputs were scored again with no retraining, without those 27 rows, without the 197, and without both (844 rows left). The result is [`docs/audits/e25-rescore/e25-rescore.json`](audits/e25-rescore/e25-rescore.json). On the full set, every metric matches E2.5's record per seed to within 3e-7.

BLEU-1 is the mean over 3 seeds ± seed SD. Each change is the mean ± SD of the per-seed difference from the full set:

| Cell | Full set (1068 rows) | Without the 27 rows | Without the 197 rows | Without both (844 rows) |
|---|---|---|---|---|
| AR real | 0.0887 ± 0.0090 | +0.0006 ± 0.0005 | -0.0014 ± 0.0035 | -0.0008 ± 0.0042 |
| AR noise | 0.0948 ± 0.0117 | +0.0007 ± 0.0004 | -0.0014 ± 0.0036 | -0.0006 ± 0.0042 |
| AR zero | 0.0815 ± 0.0178 | +0.0004 ± 0.0006 | -0.0018 ± 0.0039 | -0.0014 ± 0.0047 |
| AR shuffled | 0.0874 ± 0.0104 | +0.0005 ± 0.0005 | -0.0023 ± 0.0043 | -0.0017 ± 0.0050 |
| TF real | 0.2424 ± 0.0036 | +0.0022 ± 0.0012 | +0.0030 ± 0.0094 | +0.0056 ± 0.0084 |
| TF noise | 0.2455 ± 0.0036 | +0.0021 ± 0.0011 | +0.0036 ± 0.0083 | +0.0063 ± 0.0075 |
| TF zero | 0.2400 ± 0.0060 | +0.0021 ± 0.0011 | +0.0037 ± 0.0087 | +0.0064 ± 0.0079 |
| TF shuffled | 0.2413 ± 0.0044 | +0.0021 ± 0.0011 | +0.0028 ± 0.0095 | +0.0053 ± 0.0085 |

Real input stays below noise input in every row set, in both modes. Notes: [`families/reading_eeg/SPEC.md`](../families/reading_eeg/SPEC.md) §4.1.

The files, under `docs/audits/<label>/`, are not in `results/`:
- the records: `e25-wang-bart-ar/20261221T074346Z-audit.json` and `e25-wang-bart-tf/20261221T074436Z-audit.json`;
- next to each record, its `synaptext audit --record … --export markdown`.

To run it again, run the pipeline `audit_e25` on a machine that holds E2.5's outputs and the ZuCo 1.0 data.

## Python

`synaptext audit` runs `python -m synaptext.audit` from the repository. The interpreter comes from `--python`, else `$SYNAPTEXT_PYTHON`, else `<workspace>/envs/core/bin/python`; the system `python3` is never used. File mode needs numpy and scipy. Model mode also needs scikit-learn, and `riemann_lr` needs pyriemann. When no interpreter is found, the command exits 1 and points to `synaptext setup core`, which builds the bench's core env (it has all of them except nltk), and prints the commands that do the same by hand:

```bash
uv venv --python 3.11 ~/.synaptext/envs/core
uv pip install --python ~/.synaptext/envs/core/bin/python --index-url https://pypi.org/simple -r pyproject.toml
```

From Python itself, [docs/audit-python.md](audit-python.md) shows the notebook entry, which runs `synaptext audit`:

```python
from synaptext.audit import audit, audit_files
result = audit(fit_predict, X, y, trials=trial_ids)      # an AuditResult; its repr is the text report
```

Lower down, without the CLI's spec checks:

```python
from synaptext.audit import run_spec, load_spec
path, record = run_spec(load_spec("my_audit.toml"), out_root="audits")

from synaptext.audit_models import audit_model   # an in-memory fit_predict, no files needed
from synaptext.audit import with_defaults
payload = audit_model(fit_predict, X, y, {"trial": trial_ids}, with_defaults({...spec...}), raw_dir="audits/raw")
```
