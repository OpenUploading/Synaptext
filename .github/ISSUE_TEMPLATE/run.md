---
name: Run (one method on one dataset)
about: Run one published method on one dataset and compare the measured value with the published one
title: "run: <family> / <method> on <dataset>"
labels: ["run"]
---

<!-- One issue per method × dataset. The PR that delivers it says `Closes #this`. -->

## Target

<!-- The published value to compare with: metric, value, split, n, source and table/figure locator.
     Copy the row from `pipeline/published/targets.csv`; add it there first if missing. -->

## Setup

- Family SPEC: `families/<family>/SPEC.md`
- Upstream code and commit: <!-- owner/repo@sha -->
- Data: <!-- dataset release and its `pipeline/datasets/<name>.toml` -->
- Compute: <!-- GPU model and number of cards, or CPU; estimated wall time -->

## Protocol

- Held-out unit: <!-- trial / session / participant / story / day — same as the published split, plus the stricter one if different -->
- Controls: <!-- from the SPEC: shuffled labels, noise input, permutation null, ... -->
- Criterion: <!-- the tolerance, set before the run; e.g. within 2 points of the published value under the same split -->

## Result

<!-- Filled in by the PR: published vs measured table, controls, run id. -->

## Runs in progress

<!-- If a run for this issue is going on, say where it runs and its run id, so that nobody starts the same run twice. -->
