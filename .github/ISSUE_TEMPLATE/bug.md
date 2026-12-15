---
name: Bug
about: Something in the harness, a dataset, an upstream method, a run or a reported number may be wrong
title: "bug: "
labels: ["bug"]
---

## What happens

<!-- Observed vs expected, in one or two sentences. -->

## Evidence

<!-- Commands and output, file paths, subject/session/story ids. Name the run id, family/method,
     dataset release, split unit and n, the bench commit and the upstream commit.
     No raw neural data, credentials or participant-identifying information pasted here. -->

## Steps to see it

```bash

```

## Does it change a reported number?

<!-- Pick one and say why. -->

- No — e.g. it affects only logging, or a control that was not reported
- Yes / maybe — which rows in `results/` move, on which dataset and split
- Unknown — what would tell

## Runs affected

<!-- If you know of a run that uses the affected code or data, name it, and say whether it should be run again. -->
