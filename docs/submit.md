# Submitting a result: `synaptext submit`

<!-- description: Package a tested change to a measured method, or an audit of your own decoder, as a pull request with synaptext submit, and what is checked. -->
<!-- nav: Submit a result -->

You changed a measured method with the development layer ([design/dev-layer.md](design/dev-layer.md)) and tested it, or you audited your own decoder with `synaptext audit`. This page explains how to bring the result to the bench as a pull request. The bench checks the files and shows the result in the **Community results** section of [results/README.md](../results/README.md) and of the results site. That section is separate from the bench's own measurements. Design and decisions: [design/dev-layer.md](design/dev-layer.md) section 5.

The whole path from your own recordings to an audit submission, on CPU, is one block in [bring-your-data.md](bring-your-data.md).

A submission is a directory, `results/submissions/<family>/<slug>/`, in this repository:
- `synaptext submit` writes it;
- `synaptext check` validates it;
- a maintainer reviews the pull request, which is never self-merged.

Nothing is uploaded, and no data is ever part of a submission: only records, per-unit scores and checksums.

## Two kinds of submission

| Kind | From | What it shows |
|---|---|---|
| `dev` | A dev-layer variant after `synaptext test` ([design/dev-layer.md](design/dev-layer.md)) | The submitted run against its anchor on the same machine, under a shared protocol: the metrics with seed SD, the difference and its p, the control cells, the difference in differences per control, per-participant counts, the test-use counts and the preregistration |
| `audit` | A `synaptext audit` record of your own decoder ([audit.md](audit.md)) | The metric, the pairing null, each control with its swap-test p, and the split-leakage count |

An audit is the lighter path: it needs no anchor, ledger or fork.

## A dev run

Train and test the variant and its anchor as [design/dev-layer.md](design/dev-layer.md) describes. Preregister before the first test use if you want the page to say so (`synaptext dev prereg`). Then:

```bash
synaptext submit ~/proj/records/<config>/<run_id> --licence CC-BY-4.0 \
    --title "CTC auxiliary loss on the decoder" --submitter your-handle --slug ctc-aux-loss \
    --out results/submissions/reading_eeg/ctc-aux-loss    # from the root of your fork of the bench
```

`--slug` is the name of the submission's directory. Without it the slug is made from the config and the run id.

The user name and password in an `https://` address of the fork (its `origin`, or `--fork-url`) or of the project are left out of the submission, and `synaptext check` refuses an address that holds a password.

`synaptext submit` runs `synaptext compare --split test` itself, so the comparison in the submission is the one the bench's code produced, not a pasted one. It writes:

| File | What |
|---|---|
| `submission.toml` | Schema `synaptext.submission/1`: kind, family, slug, title, licence, submitter, time, tier, `synaptext` version, bench commit; `[protocol]` id and sha256s; `[code]` method, project, config, run ids, upstream pin, fork remote, head and diff sha256, declared protected edits |
| `record.json`, `units.jsonl.gz` | The variant's test evaluation and its per-unit scores, byte for byte |
| `anchor/record.json`, `anchor/units.jsonl.gz` | The anchor's test evaluation and its per-unit scores |
| `resolved.json` | The resolved config the test evaluation read (its sha256 is the record's `resolved_sha256`) |
| `compare.json` | `synaptext compare`'s request, result and preregistration state; local paths are replaced by `.` and `anchor` |
| `ledger.jsonl` | The project's test-use ledger: config names, run ids, times, splits, preregistration hashes |
| `frozen_compare.json` | The `[compare]` block frozen at the config's first test use |
| `preregistration.json` | The preregistration, when there is one |
| `fork.patch` | The fork's diff against the pinned upstream, with `--include-diff` |
| `CHECKLIST.md` | What `synaptext check` verified, what is self-reported, and what the reviewer looks at |
| `SHA256SUMS` | The sha256 of every other file |

A dev record written by version 0.1.0 names the machine it ran on, in its `host` field. Submit copies records byte for byte, so that name would become public with them. Run `synaptext test` again on the run, and with `--anchor` on its anchor: it writes the records without the field.

**It refuses, and writes nothing,** when:
- the run has no test evaluation, is a smoke run, or is an anchor;
- a guard failed, or the attestation level is below the protocol's;
- a control the protocol requires has no cell, or there are fewer seeds than `seeds_min`;
- the per-unit scores are missing or are not the recorded ones;
- no anchor was evaluated on test, or the comparison is invalid;
- the ledger has no test use of the run, or no `[compare]` block was frozen;
- the fork has uncommitted changes (the refusal names the first ten `git status --porcelain` lines) or a HEAD other than the run's, or a protected path was edited without a declaration;
- the protocol is a local one, or has changed since the run;
- `--out` is a directory of a checkout's `results/submissions/` other than the submission's own `<family>/<slug>`;
- a file would be larger than 5 MiB.

## An audit record

```bash
synaptext submit ~/.synaptext/audit/my-decoder/<run_id>.json --licence CC-BY-4.0 --family reading_eeg \
    --title "My decoder on ZuCo, audited" --slug my-decoder-audit --out results/submissions/reading_eeg/my-decoder-audit
```

The audit must have run `split_leakage`, the null (`permutation_null`; `retrieval_chance` for retrieval) and at least one input control (`noise`, `zero`, `shuffled_input` or `shuffled_train`). For generation at least one of the controls must be `noise` or `zero`. Before packaging, `synaptext submit` empties the text examples a generation audit records (the sentences found in both train and test) and cuts local paths to file names. `submission.toml` lists each change and the sha256 of your original record. The files are `submission.toml`, `record.json`, `CHECKLIST.md` and `SHA256SUMS`.

## What is verified and what is self-reported

**Verified by `synaptext check`** (on every pull request, and by `synaptext submit` before it writes anything; the
maintainers' test batch also runs `synaptext recompute`, below under [Recompute](#recompute)):
- **The manifest:** the schema, a declared licence (CC-BY-4.0 or CC0-1.0), and the family and slug of its directory.
- **The files:** `SHA256SUMS` lists every file with its sha256, and no other file is present; every file is at most 5 MiB; `CHECKLIST.md` is the generated one.
- **No data text:** no JSON string is longer than 500 characters, and no data-text key holds text (`predictions`, `references`, `sentences`, `text`, `y_true`, `y_pred` and the like). Per-unit rows hold `id`, `participant`, `seed`, `cell` and numeric `scores` only.
- **The record (dev):** the variant's test evaluation; not a smoke run; guards passed; no comparison rows; a current shared protocol and split manifest; the protocol's attestation level, seed count and required control cells.
- **The pair (dev):** both units files hash to their records' `units.sha256` and have `units.n` rows. The anchor shares the variant's protocol, label store, environment lock, base tree, seeds and anchor key.
- **The config and the ledger (dev):**
  - `resolved.json` hashes to the record's `resolved_sha256`;
  - `frozen_compare.json` is the block the record was tested under;
  - the ledger holds the run's test use, and its counts are `compare.json`'s;
  - `compare.json` names these two runs, the test split and the current protocol.
- **The preregistration (dev):**
  - it hashes to its own sha256;
  - it covers the tested `[compare]` block;
  - the ledger's first test use shows whether it came before that use, and `compare.json` must agree.
- **The fork (dev):** `fork.patch`, when included, hashes to the record's diff sha256.
- **The record (audit):** the required checks ran; the manifest matches the record; no text examples or local paths are left.

**Self-reported** (the page says so, and the checklist lists it for the reviewer):
- that training and evaluation ran as the record says (code, environment, GPU);
- that the ledger is complete: it is cooperative, as [design/dev-layer.md](design/dev-layer.md) 3.9 says;
- the fork's change, unless `fork.patch` is included or the fork can be fetched;
- for an audit, that the predictions, split and controls are the decoder's own, and that the record is the one `synaptext audit` wrote;
- the submitter's identity and the right to share the files under the declared licence.

## Tiers

| Tier | Set by | Meaning |
|---|---|---|
| `submitted` | `synaptext submit`, held by `synaptext check` | The files pass every check above |
| `recomputed` | `synaptext recompute --mark` | The aggregates and the comparison are recomputed from the per-unit scores and match the files |
| `verified` | a maintainer | Re-run from the fork's commit on the bench's hardware, within the protocol's re-run tolerance |

A submission enters as `submitted`. `synaptext check` refuses `verified` for now, and `recomputed` for an audit
submission, which holds no per-unit scores.

### Recompute

`synaptext recompute [DIR...]` runs the comparison again for each dev submission (default: every one under
`results/submissions/`). It uses the code `synaptext compare` runs (`synaptext.compare` in the core env) on the
submission's own files: `record.json` and `units.jsonl.gz` for the variant, and the same two under `anchor/`.
- The rule comes from the protocol file in the checkout, `pipeline/protocols/<id>.toml`, with the id that `compare.json`
  names. The file's sha256 must be the one `compare.json` names, or the submission is not recomputed. The rest of the
  stored request's rule is not used. The headline is the one in `resolved.json`, else the protocol's.
- The comparison first recomputes each (cell, metric, seed) value in each record's summary from the per-unit scores. A
  record whose summary does not follow from its scores makes the comparison invalid.
- The result is then checked against `compare.json`, value by value, at a relative tolerance of 1e-9. This covers the
  outcome, the rule, the seeds, the units, and every statistic: per metric, the differences in differences, per
  participant, per cell and the nulls. A value that `compare.json` lacks is a difference. The wording of the reasons and
  of the rule's description, and the arms' directories, are not compared.

It needs no labels, predictions or GPU, and it exits 1 when a submission differs or cannot be recomputed.
`--mark` sets each matching `submitted` entry to `recomputed`, and writes its `submission.toml`, `CHECKLIST.md`
and `SHA256SUMS` again; `synaptext check` must still pass on it. Maintainers run the test batch on every pull
request. The batch runs `synaptext recompute` on every submission in the tree, so a `recomputed` tier is checked
again on each later pull request.

## Licence

A submission is shared under CC BY 4.0, the licence of the bench's own records and of [LICENSES/CC-BY-4.0.txt](../LICENSES/CC-BY-4.0.txt), or under CC0 1.0. `--licence` defaults to `CC-BY-4.0`; `--licence CC0-1.0` gives up every right instead. Any other value is refused, by `synaptext submit` before it writes anything and by `synaptext check` on a stored submission, so every community result can be shared with the bench's results. The page shows the declared licence next to the result. A submission under CC0 1.0 also adds `LICENSES/CC0-1.0.txt` and its annotation in [REUSE.toml](../REUSE.toml).

## The pull request

1. Fork the bench and run `synaptext submit ... --slug <slug> --out results/submissions/<family>/<slug>` from the root of your fork, for an audit record with `--family <family>` as well. Or copy the directory there, under the family and slug that `synaptext submit` printed: `synaptext check` refuses a directory whose names are not those of its `submission.toml`.
2. Run `synaptext check`: it must show 0 errors.
3. Run `synaptext dashboard`. results/README.md then shows your result under Community results. Commit both.
4. Open the pull request and fill in its **Submission** section.

A reviewer reads `CHECKLIST.md`, the title, the notes, and the fork's change. A submission is never merged on the strength of its own checks alone.

## What the page shows

Measured values with their controls, as every results page of the bench does ([protocol.md](protocol.md) §1). It shows no published value, tolerance or drift row, and no outcome label: the difference, its p and the difference in differences are shown as numbers. Each block names:
- the protocol, the held-out unit, n and the seeds;
- the fork, its commit and diff sha256, the pinned upstream, the project and its commit;
- the preregistration, with its hypothesis;
- the test-use counts, flagged when a config was evaluated on test more than 5 times;
- the submitter, the declared licence and the tier.

The results site shows the same blocks on its community board (`community.html`, linked from the main page). Above
them, an overview table has one row per submission: the protocol or data, the held-out unit, n and seeds, the value on
real input with its spread across seeds, the chance level or null, real input minus each control, the tier, the
preregistration, the test uses, the submitter and the licence. Rows are in order of kind, protocol and submission
date, never ranked by value. Each block says how to cite the submission: its directory and the site's commit.
