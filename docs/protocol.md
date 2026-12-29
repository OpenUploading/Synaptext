# Evaluation protocol

<!-- description: The evaluation rules every Synaptext run follows: terms, where runs happen, the leakage and shortcut controls, and how records are kept. -->

This page holds the rules that every run, record and results page of the bench follows. Code, docs and tests cite its sections as `docs/protocol.md §N`, and the rules of §3 as "evaluation rule N". The tolerances themselves are in `pipeline/experiments.toml` and `pipeline/published/targets.csv`; §4 says how they may change.

## 1. Terms

| Term | Meaning |
|---|---|
| published value | A number a paper reports, registered in `pipeline/published/targets.csv` with the paper and its table or figure (`kind = published`). |
| survey audit value | A number from the leakage audit in the survey this bench accompanies (arXiv:2609.27650), registered with `kind = own_prior`. It is always listed apart from published values. |
| measured value | The number a run of the bench computed, read from its run record. |
| comparison | One measured value set against one published or survey audit value: an (experiment, condition, metric) row. |
| gap | Measured minus published, in points (100 × the difference for a 0-1 metric) or in counts. |
| tolerance | How far the measured value may lie from the published one. It is set per experiment in `pipeline/experiments.toml` or per row in `pipeline/published/targets.csv` (§4). |
| within tolerance, outside tolerance, not yet run | The three states of a comparison. A comparison is "not yet run" while no run record holds its measured value. |
| run, run record | One execution of an experiment, and its summary `results/<family>/<method>/<run_id>.json`. |
| control | A run with the brain signal replaced, shuffled, or held out at a stricter unit. It has no published value unless a paper reports one. |
| held-out unit | What a split keeps out of training: trial, session, participant, sentence, story or day. |
| upstream code | The authors' repository at a pinned commit, with the bench's numbered patches (§5). |
| pinned environment | An environment built from a lock file. |

**Wording.** A value from a run is a measured value. The toolkit checks each run against the published value registered for it in `pipeline/published/targets.csv` and stores the state, "within tolerance", "outside tolerance" or "not yet run", in the record and in `results/index.json`.

**Results pages show measured values.** The README, `results/README.md`, the site, docs/experiments.md (its source column and status cells) and docs/COVERAGE.md show our measured values with our own controls: nominal chance, the permutation null, noise or shuffled input. They also give the per-seed spread, the held-out unit, n and the run count, drawn as figures where they help. They show no published value, gap, tolerance band or within/outside-tolerance state. A paper is cited as the source of its method.

**One exception (issue OpenUploading/Synaptext#27).** The repository owner allowed seven published comparisons
from that issue's table on README.md's results section, for that issue only. They are in `pipeline/published/comparisons.toml`, shown in a
block of their own below our tables, each labelled as a published value with the paper and figure or table it comes
from. They are not compared with our values. Synaptext has since run two of the methods itself, NeuSpeech and MAD on
the same story split (E4.13, E4.14), and SimpleB2T's word decoder on another split (E4.12); their measured values are on
the results pages like every other. No other page
shows the published values, and the rule above holds for everything else.

**Counting.** A results page counts only what was run: "{e} experiments, {q} quantities: {m} measured, {i} not yet run", with the number of runs; e counts the experiments with a measured quantity, and measured and not yet run count quantities. The README figure's footer counts experiments not yet run, by family. Survey audit values are listed apart from the bench's own runs.

**Results text holds numbers.** It gives no causes, does not rank methods, and hides no measured row.

## 2. Running

### Model fits run on a GPU

- Every model fit runs on a GPU that passes the GPU gate: network training, ridge and encoding-model fits, probes and long decodes. The CPU is for light checks, I/O, preprocessing, recomputing from saved outputs, and tests.
- Small linear fits are exempt. The experiments declared with `gpus = 0` in `pipeline/experiments.toml` (the logistic regressions on tangent-space features of the inner-speech experiments E1.1–E1.5, E1.7 and E1.8) run on the CPU.
- When upstream code fits on the CPU only, the fit is ported to the GPU in a numbered patch, with a test that the patched fit matches upstream's.
- If no card passes the gate, the job does not start. It does not fall back to the CPU, and it does not wait or poll for a card.

### Shared machines

`synaptext run` reads the limits of the machine from its site profile and refuses a job that would break them. The profile is `pipeline/profiles/local.toml`, for a machine that one person owns, unless `SYNAPTEXT_PROFILE` names another; a shared machine names its own. Every profile has the same keys and the same gates:

- **GPU.** A card is used when it is idle. A card that other users are on may be shared when, at launch, it has enough free memory for the job's expected peak (`gpu_mem_mib` in `pipeline/experiments.toml`) plus a margin, and its mean utilization is under the profile's threshold (`[gpu.share]`). One bench job runs per card, and a job on a shared card caps its own memory with `synaptext.gpu.cap_memory()`.
- **CPU.** Processes × threads per process stay within the profile's core budget, and BLAS and OpenMP threads are capped per process (`[cpu]`).
- **Disk.** A job or a download that would take the data volume below the profile's free-space floor is refused.

A bench job checks its card before it starts, never restarts on its own, and never takes a card back. Other users' processes, files and reservations are never touched.

### Workspace

Data, environments, caches and temporary files live under one workspace on a data volume, never on a system disk. Where a tool insists on a path under `/` or `$HOME`, a link points it to the workspace.

| Path | Contents |
|---|---|
| `$SYNAPTEXT_ROOT` | The workspace; `~/.synaptext` when unset. |
| `$SYNAPTEXT_DATA/<dataset>` | Datasets (default `<workspace>/datasets`). A dataset already downloaded by another user is linked read-only, never moved or changed. |
| `$SYNAPTEXT_RUNS/<family>/<method>/<run_id>/` | Raw output, logs and checkpoints of each run (default `<workspace>/runs`). |
| `$SYNAPTEXT_ROOT/envs/<family>` | One Python environment per family, since upstream codebases pin conflicting versions; `envs/core` for the bench's own code. |
| `$SYNAPTEXT_ROOT/upstream/` | Clones of the pinned upstream code (§5). |
| `$SYNAPTEXT_ROOT/cache`, `$SYNAPTEXT_ROOT/tmp` | Caches and temporary files. |

### Interpreter

Bench code, one-line helpers included, runs with the core environment's interpreter or the family's, never with a system Python. A system interpreter's site-packages hooks (`.pth` files) can load unrelated code at startup, and `python -I` does not stop them.

## 3. Evaluation rules

Every run follows these rules.

1. **State the held-out unit.** Every number is labelled with its held-out unit (trial, session, participant, sentence, story or day) and n. Where the split differs from the paper's, both are reported.
2. **Compare with the permutation null, not nominal chance.** With no signal, cross-validation over random trials can score below nominal chance: in the survey's leakage audit, the inner-speech trial-CV permutation null is 22.5% where nominal chance is 25%. A permutation test is run wherever one is possible, and significance is reported per participant.
3. **Group window splits by trial.** When sub-windows of one trial fall in both the training and the test set, they can give accuracy above 90% on recordings where grouping by trial gives chance (97.8% against 23.3% for 4 classes, in the survey's leakage audit).
4. **Run the peripheral channels as a control.** When an EEG dataset records EOG or EMG, the peripheral channels alone are run as a control (in the survey's leakage audit, pronounced-speech accuracy is 87.4% on the peripheral channels and 32.1% on the EEG).
5. **Control generation tasks for shortcuts:** noise or all-zero input, shuffled pairing of brain signal and text, splits with no sentence or story in both training and test, and autoregressive decoding without teacher forcing.
6. **State the candidate-set size for retrieval,** and the chance level it gives.
7. **Report the language model's contribution separately,** for example with a language-model-only baseline, or the error rate with the language model removed.

## 4. Records and results

### Run records

- A run script writes one summary per run with `synaptext/records.py`: `results/<family>/<method>/<run_id>.json`. It holds the method, the dataset and its version, the upstream commit, this repository's commit, the split and held-out unit, n, the metric, the measured value, the null distribution or chance level, the control results, the GPU and the wall-clock time.
- Raw output, logs and checkpoints stay in `$SYNAPTEXT_RUNS`, never in git.
- A record is never edited by hand. To change one, the run is repeated.
- A number appears in a document only when a record under `results/` holds it.

### Published values and tolerances

- Every published value is a row of `pipeline/published/targets.csv`, with its source and its table or figure. Records are matched to rows by `target_id`.
- Tolerances are the bench's, not the papers'. An experiment's tolerance is set in `pipeline/experiments.toml`: `tolerance_points`, or `tolerance_count` for a count. Where one metric has a different tolerance (E5.2's BERTScore: 0.01), that row of `pipeline/published/targets.csv` sets its own `tolerance_points`, and `synaptext report` uses it. The family SPEC says where each published value and bound comes from; no results page shows them.
- Each comparison row declares its criterion: `abs_gap` (|gap| within the tolerance), `relative` (the gap within a fraction of a stated quantity, as E2.5 does) or `range` (the measured value inside a stated interval). The index records, per row, `tolerance_source`: the file, commit and date at which the criterion took its current value, read from git history.
- A tolerance or a published value changes only through a PR, so git history dates every value. A page does not claim that a tolerance was set before the run it is compared with.

### Generated files

- `synaptext dashboard` writes `results/README.md`, `results/index.json`, `results/index.csv` and the results section of README.md from the records, `pipeline/published/targets.csv`, `pipeline/experiments.toml` and docs/experiments.md. None of them is edited by hand.
- A PR that changes `results/`, `pipeline/published/targets.csv`, `pipeline/experiments.toml` or a status in docs/experiments.md regenerates them in the same PR. `synaptext dashboard --check` fails while any of them is stale.
- The results site is built from `results/index.json` and the run records by `synaptext site` (`docs/site/README.md`) and published by GitHub Pages; nothing on it is edited by hand. Like every results page it shows measured values only (§1): the build leaves the published values, gaps, tolerances and states out of the page and its data.
- When an experiment is done, its one-line `finding` goes into `pipeline/experiments.toml`, and its status mark in docs/experiments.md becomes ✅.

## 5. Code

- **The bench runs the authors' code and never reimplements a method.** Upstream code is pinned as `owner/repo@sha` in `families/<family>/upstream.lock` and cloned into `$SYNAPTEXT_ROOT/upstream/`. Every change to it is a numbered patch in `families/<family>/patches/`.
- **The bench's own orchestration is in the `synaptext` CLI** (Rust, `crates/bench-cli`): scheduling, gates, stage bookkeeping, fetching and reporting, typed and unit-tested. Python is for the authors' method code, the run modules that call it, and the evaluation helpers in `synaptext/`. Shell scripts stay thin.
- **Every command works on any machine.** A command needs no knowledge of a particular site, offers `--json` (all but the four that AGENTS.md names), never prompts when stdin is not a terminal, and exits non-zero on failure. AGENTS.md and `packaging/skills/synaptext/` describe the commands and change with them.

## 6. What stays out of git

Datasets, model weights, raw neural data, checkpoints, raw run output, credentials, and full copies of upstream repositories. Datasets keep their hosts' terms and are never redistributed here.
