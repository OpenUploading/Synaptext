# Security policy

This repository holds research code and result records. It runs no service and stores no credentials.

## Reporting a problem

Report privately, through **Security → Report a vulnerability** on
[OpenUploading/Synaptext](https://github.com/OpenUploading/Synaptext/security/advisories/new), or by writing to
[xinliang.stanford@gmail.com](mailto:xinliang.stanford@gmail.com), when you find:

- a credential, token or private address in the tree or its history;
- a way for `synaptext fetch` to send a bearer token to a host other than the one it belongs to;
- a download or patch step that runs code from a source that the family's `upstream.lock` does not pin;
- a way for a submission, a plugin or a protocol file to run code when `synaptext check` reads it.

Please do not open a public issue for these. A wrong value, or a split or run script that does not do what its
documentation says, is not a security problem: open a normal issue for it. We aim to acknowledge a report within 2
working days.

## What the code does

- `synaptext fetch` checks downloaded files against the sizes and checksums recorded for the dataset and writes a
  manifest, which a run checks before it starts.
- Upstream code is pinned by commit in `families/<family>/upstream.lock`.
- A bearer token is read from an environment variable, never from a file in the repository, and is sent only to the
  host it belongs to.
- `synaptext check` reads submissions, protocols and cards as data; a public protocol may not name plugin code.

## Known advisories in dependencies

`tests/deps_audit_azure.sh` audits the dependencies, as a step of the test batch ([docs/ci.md](../docs/ci.md)). What
Synaptext installs for you, the `synaptext` binary and the core Python env that `synaptext setup core` builds, had no
known advisory at the last audit (2026-12-12). [docs/third-party.md](../docs/third-party.md#known-advisories) lists
the one exception: the core env built by hand on Python 3.10.

### The method families' environments

Each method family runs the authors' code in an environment of its own, built from a lock in `families/<family>/lock/`.
These locks hold the package versions the authors' code needs, many of them old, and some are pinned by sha256 in a
method card, so they stay as they are: a newer version would change what is measured. The audit lists their known
advisories without failing (pip-audit, 2026-12-12). It skips versions that PyPI does not have, such as local CUDA builds
of torch, so torch is not listed for every lock that pins it.

| Lock | Pinned by | Packages with advisories | Among them, packages that load files (below) |
|---|---|---:|---|
| `attempted_speech/lock/lm.txt` | — | 25 | torch 1.13.1, transformers 4.40.0, accelerate 0.33.0, nltk 3.9.1 |
| `attempted_speech/lock/train.txt` | — | 23 | transformers 4.53.0, accelerate 1.8.1, nltk 3.9.1 |
| `foundation/lock/foundation_ubm.txt` | — | 2 | lightning 2.6.1 |
| `inner_speech_eeg/lock/inner_speech_eeg_cu128.txt` | — | 2 | — |
| `listening_meg/lock/listening_meg_bm.txt` | — | 16 | transformers 4.26.1 |
| `listening_meg/lock/listening_meg_pnpl.txt` | `pipeline/zoo/libribrain_speech` | 5 | lightning 2.5.1 |
| `listening_meg/lock/listening_meg_xl.txt` | — | 0 | — |
| `reading_eeg/lock/reading_eeg_glim.txt` | — | 22 | torch 2.3.1, transformers 4.40.2, lightning 2.4.0, accelerate 1.10.1, datasets 4.5.0, pyarrow 21.0.0 |
| `reading_eeg/lock/reading_eeg_wang.txt` | `pipeline/zoo/wang_bart` | 14 | transformers 4.34.1, nltk 3.5, datasets 2.14.7, pyarrow 17.0.0 |
| `semantic_fmri/lock/tang2023.txt` | — | 12 | torch 2.0.0, transformers 4.28.1, tables 3.8.0, nltk 3.8.1, datasets 2.7.0, pyarrow 10.0.1 |

The advisories fall into four kinds.

- **Loading a model, checkpoint or data file can run code in it.** torch (`torch.load`), transformers
  (`from_pretrained` of pickled weights), lightning (`load_from_checkpoint`), accelerate (sharded checkpoints),
  tables (pickled HDF5 attributes), pyarrow (Arrow IPC and Parquet), datasets (folder-based datasets) and nltk (its
  data packages and downloader). Reached: yes. These methods load checkpoints, tokenizers and data files with these
  functions. What they load is what the experiment names: datasets that `synaptext fetch` checks against the recorded
  sizes and checksums, and the checkpoints and tokenizers the family's SPEC names, from their hosts. accelerate's and
  tables' advisories have no fixed release yet. **What to do:** in these environments, load only the files the
  experiment names. Do not point them at a model, checkpoint or data file from a source you do not trust.
- **Network clients, and servers the bench never starts.** aiohttp, urllib3, requests, anyio, certifi, idna, fsspec,
  multidict and sentry-sdk on the client side; tornado, jupyter-server, jupyterlab and notebook, which the upstream
  requirements install; and gitpython, which runs `git`. Reached: the methods download over HTTPS from the hosts their
  SPEC names; no Synaptext step starts a server or a notebook. **What to do:** do not start a Jupyter server from
  these environments on a shared or public network.
- **Parsers that a crafted input can crash or slow down.** pillow, mistune, bleach, nbconvert, soupsieve, pygments,
  fonttools, scipy, msgpack, orjson, protobuf, and regular expressions in nltk and transformers. Reached: the methods
  read their datasets and their own text; none opens an image or HTML from elsewhere. orjson's advisories have no
  fixed release yet. **What to do:** nothing beyond the first point.
- **Tools that build or lock the environment.** pip, setuptools, wheel, filelock, pytest, tqdm and hydra-core. pip and
  setuptools run only while an environment is built from its lock. filelock's advisories concern lock files in a
  directory that another user can write. hydra-core's concern configs from untrusted sources; the methods read the
  upstream's own configs. **What to do:** keep `SYNAPTEXT_ROOT`, its environments and its caches in a directory that
  only you can write.

To check a lock yourself, run `pip-audit -r <file> --no-deps --disable-pip` on the lock's `name==version` lines, as
the audit does.
