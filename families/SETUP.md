# Family setup on any machine

How a family's environments, data and derived files are set up without site knowledge, and the
contract `synaptext measure` calls. Families that follow it have a `families/<family>/setup.sh`; today: `reading_eeg`, `listening_meg`, `semantic_fmri`, `inner_speech_eeg`, `intracranial`.

## Workspace

One root holds everything: `SYNAPTEXT_ROOT` when set, else `~/.synaptext`, by the rules of the `synaptext` CLI and
`synaptext/paths.py`. Under the root:

| Path | Contents |
|---|---|
| `datasets/` (`SYNAPTEXT_DATA`) | raw datasets, `_manifests/<dataset>.tsv` written by `synaptext fetch` |
| `runs/` (`SYNAPTEXT_RUNS`) | run output, setup logs under `runs/<family>/_setup/`, download logs under `runs/_downloads/` |
| `envs/<env>/` | one Python env per family env name (uv) |
| `toolchains/python/` | the CPython builds uv installs |
| `upstream/<dir>`, `upstream/_patched/<dir>` | pinned upstream clones (pristine) and patched worktrees |
| `cache/` | `HF_HOME`, uv, pip, torch and other caches, unless set |
| `state/setup/<family>/` | done markers (`*.ok`), each holding the sha256 of its inputs (lock file, patch, script); `inner_speech_eeg/env-cu128.owned`, the note that `setup.sh env E1.6` created that env |

`families/lib/workspace.sh` resolves all of this; every setup script and run-time env file sources it.

## Package and model sources

Official by default: pypi.org, download.pytorch.org (find-links pages per CUDA build), huggingface.co, uv's Python
builds. A site that needs others writes `families/sites/<name>.sh` and its env file sets `SYNAPTEXT_SITE=<name>`;
`SYNAPTEXT_SITE=cn-mirrors` picks `families/sites/cn-mirrors.sh` (aliyun, npmmirror, hf-mirror.com) for machines in
mainland China. Nothing is picked from the workspace path. Every value can be set on its own: `PYPI_INDEX`, `TORCH_CU111_LINKS`, `TORCH_CU113_LINKS`,
`TORCH_CU126_LINKS`, `HF_ENDPOINT`, `UV_PYTHON_INSTALL_MIRROR`, `ZUCO_HF_MIRROR`, `SYNAPTEXT_MIN_FREE_GB`. No script
reads `/data`; disk checks are made on the disk a download goes to.

## System packages

Install these before a family's first `setup.sh env`, once per machine. Each line covers every external command that
family's `env`, `data` and `prepare` steps check for, and the libraries its envs build against:

| Family | Debian, Ubuntu |
|---|---|
| `foundation` | `sudo apt-get install git curl coreutils findutils g++ pkg-config libicu-dev` |
| `inner_speech_eeg` | `sudo apt-get install coreutils findutils` |
| `intracranial` | `sudo apt-get install git curl tar unzip coreutils findutils gcc` |
| `listening_meg` | `sudo apt-get install git curl coreutils findutils` |
| `reading_eeg` | `sudo apt-get install git curl coreutils findutils util-linux` |
| `semantic_fmri` | `sudo apt-get install git curl unzip coreutils findutils` |

On Fedora or RHEL, use `dnf install` with the same names, except `libicu-devel` for `libicu-dev` and `gcc-c++` for
`g++`. Every family also needs uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`, or `pip install uv`) and the
`synaptext` CLI. `bash families/<family>/setup.sh need <experiment>` lists anything still missing, without changing
anything. A step that finds a package missing stops with exit 3 and names the package. `attempted_speech` has no
`setup.sh` yet.

## The contract

    bash families/<family>/setup.sh env     <experiment> [--check]
    bash families/<family>/setup.sh data    <dataset>    [--check]
    bash families/<family>/setup.sh prepare <experiment> [--check]
    bash families/<family>/setup.sh need    <experiment>
    bash families/<family>/setup.sh lock    <experiment>     (maintainers)

| Step | Does | Done when |
|---|---|---|
| `env` | upstream clones and patches, uv toolchains, the family envs from `lock/*.txt`, the model weights and assets the experiment loads | its marker matches the current inputs |
| `data` | one dataset of `pipeline/datasets/` into `$SYNAPTEXT_DATA/<dest>`, by the family's fastest checked path, ending with `synaptext fetch <dataset> --verify-only` | `$SYNAPTEXT_DATA/_manifests/<dataset>.tsv` has every row `ok` (the rule of `synaptext run`'s data gate) |
| `prepare` | derived files the run reads (preprocessing, trees, links) | its markers match the current inputs |
| `need` | reports what the three steps above need for the experiment; no network, writes nothing | (not a step) |
| `lock` | maintainers only: resolves the env's `lock/<env>.in` afresh in a scratch env and rewrites `lock/<env>.txt` in this checkout; `env` then syncs the env to it. `synaptext measure` never calls it | (not a step) |

- `--check`: exit 0 when the step is done, 1 when not; no network, no builds, no downloads, nothing on stdout.
- A download needs `SYNAPTEXT_YES=1`; without it `data` exits 4 and says what it would fetch. Nothing ever prompts.
- Every step is idempotent and resumable: run it again and it finishes the missing part or returns at once.
- Progress goes to stderr; stdout stays empty, except for `need`.
- `need` prints one JSON line on stdout, for `synaptext doctor` and agents, for example:

      {"family":"reading_eeg","experiment":"E2.2","envs":["reading_eeg_wang"],"datasets":["zuco1"],
       "tools":["git","curl","uv","sha256sum","flock","md5sum","xargs"],"missing_tools":[],"disk_gb":48,
       "cuda_min":"11.1","ok":true}

  (one line in the real output). `datasets` are the experiment's datasets in `pipeline/experiments.toml`.
  `tools` are the external commands its `env`, `data` and `prepare` steps call; the steps check the same list.
  `disk_gb` is the GiB those steps write into a fresh workspace (envs, models, data, derived files), on top of
  `SYNAPTEXT_MIN_FREE_GB`. `cuda_min` is the CUDA version the env's torch build targets (null for an experiment that runs
  on the core env, which has no torch: E1.1-E1.5, E1.7, E1.8): the driver should support at
  least that one (`nvidia-smi`). It exits 0 when every tool is present, 3 when one is missing (the JSON line is printed
  first, `ok` is false), 2 for an unknown experiment.
- A missing tool stops a step with exit 3 and one line naming each tool and how to install it, for example
  `missing on this machine: flock. Install them, then run again: flock: apt-get install util-linux (Debian, Ubuntu)
  or dnf install util-linux (Fedora, RHEL)`.
- Exit codes (the same as the `synaptext` CLI's): 0 done; 1 failed (with `--check`: not done); 2 usage (unknown step,
  experiment, or a dataset of another family); 3 this machine cannot (missing tool, disk floor, an unsourced site env
  file); 4 a download needs `SYNAPTEXT_YES=1`.
- When `SYNAPTEXT_REASON_FILE` is set, a step that exits 2, 3 or 4 first writes the reason to it as one line, for example
  `/w/datasets: 12 GiB free, 31 GiB needed, and 20 GiB must stay free (SYNAPTEXT_MIN_FREE_GB)`.
  `synaptext measure --json` gives that line to agents as the step's reason.
- Inputs from the environment: `SYNAPTEXT_ROOT`, `SYNAPTEXT_DATA`, `SYNAPTEXT_RUNS` (default as above), `SYNAPTEXT_BIN` (the `synaptext`
  CLI; default `$SYNAPTEXT_ROOT/bin/synaptext`, then `synaptext` on PATH), `SYNAPTEXT_YES`, `SYNAPTEXT_SITE`, `SYNAPTEXT_MIN_FREE_GB`
  (default 20), `SYNAPTEXT_JOBS` (parallel transfers), `SYNAPTEXT_REASON_FILE`.

`lock` resolves an env from its direct pins: it runs `uv pip install -r lock/<env>.in` with the
env's own sources and then `uv pip freeze`, starting from an empty env. Review the diff of the lock file and commit
it in a PR, like any change to the pins. `semantic_fmri` resolves with pip instead: its `lock`
installs the direct pins of `lock/tang2023.in` with pip 24.2 in a scratch env and writes its `pip freeze --all`,
pip and setuptools included, to `lock/tang2023.txt`. Its `env` installs that file with `uv pip sync`, like the other
families (it once installed the pins, and the .txt was only a record).

`inner_speech_eeg` has one family env, `inner_speech_eeg_cu128`, for E1.6 (EEGNet); its other experiments run on the
core env. The env keeps its historical name, but its torch is the 2.7.1+cu126 build that E1.6's record names (the name
dates from when the retired shared server's driver could not run the cu130 torch of the family's first env;
pipeline/experiments.toml). The env E1.6 ran in was built by hand and its full freeze was never committed: `lock/inner_speech_eeg_cu128.in` pins the six package
versions the record names (numpy, scipy, scikit-learn, mne, pyriemann, torch); its Python, 3.10.12, is setup.sh's
`PY_CU128`. The lock holds those seven direct versions, not that env's transitive freeze, and its header says so on
every `lock`. For the same reason `env E1.6` never syncs over an `envs/inner_speech_eeg_cu128` it did not build (one with
neither its done marker nor the `env-cu128.owned` note it writes before creating the env, such as a hand-built one): it stops with
exit 3 and asks for that env to be moved aside, so the only copy stays whole. A first build that fails or is stopped
after the env exists keeps the note, so the next `env E1.6` carries on with it.

The shared server's per-family setup scripts were retired as their families moved here, and are removed;
git history keeps them.

`synaptext measure <id>` runs, for a family with `setup.sh`: the core env, `setup.sh env <id>`, for each dataset of
the experiment its licence and size and then `setup.sh data <dataset>`, `setup.sh prepare <id>`, then `synaptext run`.

## Checking it on a clean machine

`families/check_clean_setup.sh [--home DIR] <family> <experiment>...` runs every step as a new user would (under
`env -i`, with `HOME=DIR`, so the workspace is `DIR/.synaptext`), checks each with `--check`, runs every step again
to show it is a no-op, probes CUDA in each family env, then runs pytest against what it built.
