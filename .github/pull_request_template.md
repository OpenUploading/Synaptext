<!-- Synaptext pull request. CONTRIBUTING.md says how a pull request is checked and merged; the evaluation and
     recording rules it checks are in docs/protocol.md. Every field needs content or `N/A — reason`. -->

## Outcome

<!-- What changes: a method now runs, a number is measured, a protocol or control is added,
     a harness bug is fixed. One or two sentences. -->

## Scope and impact

- Family / method: <!-- e.g. reading_eeg / EEG-To-Text, or N/A — harness only -->
- Harness changed (`synaptext/` splits, metrics, run records): no / yes — red-first test and mutation under Negative controls
- Data or upstream pins changed (dataset release, upstream commit, LM resource): no / yes — source and checksum
- Existing measured numbers change: no / yes — which rows in `results/`, and why
- Stable surface changed (docs/stability.md): no / yes — the proposal issue, and the CHANGELOG line

## Evidence

<!-- Commands and output from the exact head under review. Mark estimates as estimates. -->

- Bench commit / upstream commit: `<sha>` / `<owner/repo>@<sha>`
- Local checks on this head (CONTRIBUTING.md): <!-- which ran, and their result -->
- Test batch on this head: <!-- run by a maintainer: pytest, cargo test, `synaptext check`, `synaptext recompute` -->
- Run: <!-- run id, where it ran, GPU, wall time — or N/A -->
- Measured vs published:

| metric | split unit | n | measured | null / chance | published (source, table) | gap |
|---|---|---|---|---|---|---|
|  |  |  |  |  |  |  |

<!-- Every number carries its held-out unit (trial / session / participant / story / day), n, and
     its chance level or permutation null. A number without its held-out unit is not reported.
     Published values are quoted with source and table/figure locator, never from another PR body. -->

## Negative controls

- Controls run on this head: <!-- shuffled labels / noise or zero input / permutation null / held-out unit — results, or N/A — reason -->
- <!-- Harness change: the test that goes red when the change is reverted, and the mutation that proves each new check can fail. -->

## Not verified

<!-- What this PR does NOT prove: subjects, splits, seeds or controls not run; numbers that are
     estimates; checks done by hand. An empty section is a claim of total coverage — say so
     explicitly if you mean it. -->

## Issues and docs

<!-- Every field needs a path/link/issue or `N/A — reason`. -->

- Related issues: <!-- Closes #... or Refs #..., and why -->
- Docs updated: <!-- README, AGENTS.md, a SPEC, docs/, or N/A — reason -->
- Follow-ups: <!-- issues opened for what this PR leaves, or N/A — reason -->

## Submission

<!-- Only for a community submission under results/submissions/<family>/<slug>/ (docs/submit.md); otherwise `N/A — not a submission`. -->

- Directory and kind: <!-- results/submissions/<family>/<slug>/, dev or audit -->
- Tier: <!-- submitted (synaptext check passes on this head) -->
- Checklist: <!-- link to the submission's CHECKLIST.md; the reviewer ticks its "For the reviewer" items -->
- Licence (declared in submission.toml): <!-- e.g. CC-BY-4.0 -->
- Fork and commit: <!-- the fork's URL and head, or `no fork (knob changes)`; fork.patch included: yes / no -->
- Declared protected-path edits: <!-- paths and why, or none -->
- `synaptext check` and `synaptext dashboard --check` on this head: <!-- 0 errors; up to date -->

## Checklist

- [ ] This branch started from the latest `main` and is not stacked on an unmerged PR.
- [ ] Every number states its held-out unit, n, and chance level or permutation null; published values cite source and table.
- [ ] The controls listed in the family `SPEC.md` were run, or each skipped one is under Not verified.
- [ ] Summaries in `results/` were written by the run script from raw outputs; nothing there is hand-edited.
- [ ] No dataset, model weight, raw neural data or credential is committed; large files stay in `$SYNAPTEXT_DATA` / `$SYNAPTEXT_RUNS` on the run machine.
- [ ] GPU runs went through `synaptext run` and its resource gates.
- [ ] Related issues say what this PR delivers and what it leaves; an issue closes when the PR is merged.
- [ ] Affected docs and the `docs/experiments.md` status are updated, or each is `N/A — reason` above.
- [ ] The test batch passed on this exact head (a maintainer runs it).
