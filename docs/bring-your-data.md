# Bring your data: from recordings to a submission

<!-- description: One tested block that takes your own recordings to a checked dataset, a locked split, an audit with controls and a submission, on CPU. -->
<!-- nav: Bring your data -->

This page takes recordings of your own through the toolkit to a result you can share, on a laptop and without a GPU:

1. describe the recordings as a dataset, and check it;
2. lock a split of it into a protocol;
3. audit a decoder on it with the bench's controls;
4. package the audit as a submission.

Each step has its own page with the details: [data.md](data.md), [protocols-local.md](protocols-local.md),
[audit.md](audit.md) and [submit.md](submit.md). Run the block from the checkout of the [quick start](../README.md#quick-start),
which has built `synaptext` and the core Python env. Here the recordings are synthetic EEG that `synaptext data example`
writes, two participants with three runs each and two classes of one-second items, one class carrying a 10 Hz rhythm;
they stand in for yours. The decoder is the bench's built-in Riemannian reference decoder (covariance, tangent space,
logistic regression), a small linear fit that needs no GPU.

<!-- bring-your-data:start; tests/test_bring_your_data.py runs the block below as written -->
```bash
synaptext data example eeg-classes ~/own-data/eeg          # stands in for your recordings
synaptext data add ~/own-data/eeg --name own-eeg --modality eeg --task classes --licence CC0-1.0 --access public
synaptext data check own-eeg --deep                          # every rule again, every file re-hashed
synaptext protocol new --data own-eeg --held-out run --val s1/r2 --test s1/r3   # writes local:own-eeg-run@1
PY=${SYNAPTEXT_ROOT:-~/.synaptext}/envs/core/bin/python      # the core env (`synaptext setup core`)
"$PY" examples/bring_your_data/to_audit.py local:own-eeg-run@1 ~/own-data/spec --peripheral 3   # channel 3 is EOG
synaptext audit ~/own-data/spec/spec.toml --out ~/own-data   # exit 0: every check passed
synaptext submit ~/own-data/audit/own-eeg-run-v1/*.json --licence CC-BY-4.0 --submitter your-handle \
    --title "Riemannian decoder on synthetic EEG, audited" --slug own-eeg-run-v1 \
    --out ~/own-data/submission/audit/own-eeg-run-v1
```
<!-- bring-your-data:end -->

## What each step does

**`synaptext data add`** reads the recordings where they are and writes a card, a files manifest with sha256, a
recordings table, an item index and a label store under `<workspace>/datasets/local/own-eeg/`. It never copies or
uploads the recordings. The licence, the access and an optional consent note are yours to give; the toolkit never
guesses them. Your own recordings can be BIDS or the minimal layout ([data.md](data.md) section 2). **`synaptext data
check`** runs every rule again; `--deep` also re-hashes every file and reads every header. A failing rule is named by
its id, with counts and item references, never label text.

**`synaptext protocol new`** locks a split: here the held-out unit is the run, with run 2 of each participant for
validation and run 3 for test. The protocol and its split manifest are hashed, and any later change to the dataset is
refused under it ([protocols-local.md](protocols-local.md)).

**`to_audit.py`** reads the protocol's view of the dataset (each recording with the items the protocol keeps) and
writes the arrays the audit's model mode reads: one epoch per item, the class of each item, and the participant,
session and run of each item as group ids. It also writes `spec.toml`, whose held-out unit is the protocol's. The
script handles what this example has: npy recordings, class labels and items of one length. For other recordings,
write `data.npz` your own way: the audit reads only the arrays and the spec. The labels stay in your workspace. The
audit cross-validates over every item the protocol keeps, in folds grouped by run; the protocol's validation and test
roles are for `synaptext train` and `synaptext test` ([Your first dev run](research.md#your-first-dev-run-cpu-a-few-minutes)).

**`synaptext audit`** fits the decoder on the same folds with the real input, then runs the controls
([audit.md](audit.md)):
- the split-leakage check: no run is in both the training and the test set of a fold;
- the refit null: the whole cross-validation refitted on permuted labels;
- the pairing null: the predictions re-paired with permuted labels;
- the noise and zero controls: test inputs replaced by Gaussian noise with the training set's mean and SD, or by
  zeros;
- the peripheral-only control: the decoder fitted on the EOG channel alone, which carries no class signal here.

It prints each check and writes a record to `~/own-data/audit/own-eeg-run-v1/<run_id>.json`. It exits 0 when every
check passes, 5 when a check flags the result, and 6 when a check could not run for lack of input. On these synthetic data the 10 Hz rhythm is in the EEG channels only,
so the real input should score well above the nulls, and the noise, zero and EOG-only controls should not.

**`synaptext submit`** packages the record as a community submission: `submission.toml` (with the licence you
grant), `record.json`, `CHECKLIST.md` and `SHA256SUMS`. It refuses, writing nothing, when the audit lacks the
split-leakage check, the null or an input control. It cuts local paths to file names and records each change with the
sha256 of your original record ([submit.md](submit.md)).

## Sharing it

To share a result on your own recordings, copy the submission directory to `results/submissions/audit/<slug>/` in your fork
of the repository. `<slug>` is the one `synaptext submit` printed: here `own-eeg-run-v1`, from `--slug`; without
`--slug`, the method and the run id, and `synaptext check` refuses a directory whose name is not the slug. Then run
`synaptext check` and `synaptext dashboard`, and open a pull request with the "Result submission" template
([CONTRIBUTING.md](../CONTRIBUTING.md#contribution-paths)). A maintainer reviews it; the result shows under
**Community results** in results/README.md and on the results site, apart from the bench's own measured values.
Do not submit the synthetic example of this page.

The submission holds the audit record only: no recordings, epochs or labels. Before you share it, check that the
spec's `dataset` text and the group ids (`p01/s1/r2` here) reveal nothing your data's terms keep private. For data
whose text may not leave your machine, run the audit with `--no-text` ([audit.md](audit.md), "Metrics-only records").

## Next

- Train and compare a method on the same protocol: [Your first dev run](research.md#your-first-dev-run-cpu-a-few-minutes)
  does it on the same synthetic EEG with the example card, and the rest of [docs/research.md](research.md) with
  measured methods.
- Audit a decoder of your own: pass `--entry my_decoder.py:fit_predict` to `to_audit.py`; the contract is in
  [audit.md](audit.md), "Model mode".
- Add a public dataset to the bench for everyone: [CONTRIBUTING.md](../CONTRIBUTING.md#contribution-paths).
