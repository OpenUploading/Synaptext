# Documentation

Every page under `docs/`, grouped by what you want to do, with one line each. New here? Start with the
[README](../README.md) and its quick start, then [research.md](research.md). `synaptext site` renders the same pages
with a sidebar.

## Use the bench

| Page | What it is for |
|---|---|
| [research.md](research.md) | Where to start a project: audit your decoder, build on a measured baseline, add a method |
| [releasing.md](releasing.md) | Install the CLI from a release, with checksums; how a release is built and published |
| [docker.md](docker.md) | The CPU and GPU container images, what each holds, and how they are tested |
| [protocol.md](protocol.md) | The evaluation rules every run follows: terms, where runs happen, controls, records |
| [experiments.md](experiments.md) | Every experiment, with its compute, criterion, blockers and status |
| [COVERAGE.md](COVERAGE.md) | Every method the survey reports a result for, and what the bench does with it |
| [provenance.md](provenance.md) | Where the run records were made, and how to check one |

## Audit your decoder

| Page | What it is for |
|---|---|
| [audit.md](audit.md) | `synaptext audit`: leakage and shortcut checks on a decoder's predictions or `fit_predict` |
| [audit-python.md](audit-python.md) | A short notebook tutorial: the same audit from Python |
| [audits/](audits/) | The first audit of a released method's outputs, with its files |
| [bring-your-data.md](bring-your-data.md) | One tested block from your own recordings to a dataset, a locked split, an audit and a submission |
| [data.md](data.md) | `synaptext data`: describe your recordings as a checked dataset, without copying them |
| [protocols-local.md](protocols-local.md) | `synaptext protocol new`: lock a leak-checked split of your dataset, and share it |

## Build on a baseline

| Page | What it is for |
|---|---|
| [views.md](views.md) | How a view builder writes a method's own input files from your dataset, so its loader runs unchanged |
| [compare.md](compare.md) | What `synaptext compare` computes: paired tests, differences against the controls, outcomes |
| [submit.md](submit.md) | `synaptext submit`: package a tested change, or an audit, as a pull request |
| [plugins.md](plugins.md) | Add metrics, splitters, controls, protocol templates or method cards as a plugin package |

The commands of the development layer (`synaptext zoo`, `dev`, `train`, `test`, `tune`) are described in its design
record, [design/dev-layer.md](design/dev-layer.md), and in the [CLI guide](../crates/bench-cli/README.md).

## Contribute

| Page | What it is for |
|---|---|
| [CONTRIBUTING.md](../CONTRIBUTING.md) | How a change goes in: issues, pull requests, decisions |
| [extending.md](extending.md) | Add a method, dataset or family to the bench |
| [for-authors.md](for-authors.md) | For authors of the methods and datasets used here: what we run and change, how to tell us |
| [maintainers.md](maintainers.md) | Who maintains each part, and where questions and reports go |
| [ci.md](ci.md) | What the checks run on each pull request, and which tests run on GPU nodes |
| [span-edits.md](span-edits.md) | The format for changes to upstream code that hold only our text |

## Reference

| Page | What it is for |
|---|---|
| [CLI guide](../crates/bench-cli/README.md) | Every `synaptext` command, its JSON output and exit codes |
| [AGENTS.md](../AGENTS.md) | For coding agents: the commands, their output and the rules an agent follows |
| [python-api.md](python-api.md) | The Python names code outside this repository may import |
| [results-schema.md](results-schema.md) | The columns and states of `results/index.json` and `results/index.csv` |
| [stability.md](stability.md) | Which commands, flags, formats and Python names stay stable between releases |
| [third-party.md](third-party.md) | Licences and terms of the upstream code, patches, datasets and models |
| [references.md](references.md) | Citations for the methods, models and datasets, with a BibTeX file |

## Design records

How a part was designed and approved before it was built, kept as the record of why it works as it does. Where a
record and a command's page differ, the command's page is right.

| Page | What it is for |
|---|---|
| [design/dev-layer.md](design/dev-layer.md) | The development layer: change a measured method, retrain it under a locked protocol, compare it with its baseline |
| [design/extensibility.md](design/extensibility.md) | Local datasets, local protocols, view builders and plugins |
