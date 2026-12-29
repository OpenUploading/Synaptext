# synaptext

The `synaptext` command of [Synaptext](https://github.com/OpenUploading/Synaptext), a bench that runs published brain-to-text decoding methods on their own data and split, and audits decoders for leakage and shortcuts.

Install the wheel attached to the [GitHub release](https://github.com/OpenUploading/Synaptext/releases/latest), from its URL or a downloaded file; PyPI comes in a later release.

```bash
pip install <wheel URL or file>    # or: uv tool install <wheel URL or file>
synaptext doctor                   # what this machine has and lacks
synaptext setup core               # the core Python env, in ~/.synaptext/envs/core (needs uv)
synaptext audit --example honest   # an end-to-end audit of a synthetic decoder
```

The wheel carries the bench's experiment, dataset and protocol files as of its build commit. On first use, `synaptext` copies them to `~/.synaptext/home/<version>-<commit>/`; `$SYNAPTEXT_ROOT` moves the workspace. Inside a git checkout of the repository, `synaptext` uses the checkout instead. `--repo DIR` or `$SYNAPTEXT_REPO` names one explicitly. The Python envs are built in the workspace, never in the environment pip installed into.

Platforms: a wheel for x86-64 Linux (manylinux_2_17, glibc 2.17 or newer), tested on Ubuntu 22.04 and 24.04 with Python 3.8 to 3.14. There are no macOS or Windows wheels yet; there, pip would build the sdist, which needs Rust and a C compiler and is untested. The wheel also installs the `synaptext` Python package into the environment pip installed into, so `import synaptext` works there (the audit from a notebook, `synaptext.audit`, needs Python 3.10 or newer and numpy, scipy, scikit-learn and pandas). The v0.1.0 wheel does not have this package. The wheel has no Python dependencies; the core env uses its own Python.

Developing the bench itself, or a method on top of it, works from a git checkout: see the repository's README.
