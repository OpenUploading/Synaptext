---
name: Result submission
about: You measured a result with Synaptext and want it shown under Community results
title: "submission: <family> / <slug>"
labels: ["submission"]
---

<!-- docs/submit.md explains what `synaptext submit` packages, what is checked and what is self-reported.
     Open the pull request with the directory once `synaptext check` passes on it; this issue tracks it. -->

## The result

- Directory: <!-- results/submissions/<family>/<slug>/ -->
- Kind: <!-- dev (a trained variant against its anchor) or audit (a `synaptext audit` record) -->
- Protocol: <!-- e.g. zuco1-srnrtsr-disjoint@2 -->
- What changed from the anchor: <!-- one or two sentences; no data text -->

## Checks you ran

- [ ] `synaptext check` gives 0 errors with the directory in place.
- [ ] `synaptext recompute results/submissions/<family>/<slug>` gives `match` (needs the core env; maintainers run it too).
- [ ] `synaptext dashboard` was run and its pages are committed.

## Licence and credit

- Licence declared in submission.toml: <!-- CC-BY-4.0 (the default) or CC0-1.0; the check refuses any other -->
- Name or handle to show: <!-- as in submission.toml's `submitter` -->
