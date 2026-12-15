# Run specification: toy

## Method: toy_base (E7.1)

The toy decoder on synthetic data, participant held out.

## Method: toy_wide (E7.4, planned)

<!-- synaptext method new: unfinished -->
Written by `synaptext method new`. Fill in each part, then delete the line above; `synaptext method check toy_wide` reports
this section as unfinished until then.

### Data and split

The dataset and its version and licence; the held-out unit and how the folds are made.

### Upstream code

The authors' repository, the commit pinned in `upstream.lock`, and each patch with its reason.

### Published values

Each value the run is compared with: the paper and its table or figure, the condition, the metric and its unit, as in `pipeline/published/targets.csv`.

### Controls

Each control the run applies (noise, zero, shuffled input, ...) and how, as in the card's `[controls]`.

### Compute

GPUs, memory per card, disk and wall-clock time.

### Criterion

The tolerance, fixed before the run (`tolerance_points` in `pipeline/experiments.toml`, or on a row of `pipeline/published/targets.csv`).
