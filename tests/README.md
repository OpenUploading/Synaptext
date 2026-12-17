# Tests

- **`test_*.py`** are the Python tests. They run with pytest and need no GPU. The Rust tests are in
  `crates/bench-cli` (`cargo test`).
- **`*_azure.sh`** are end-to-end steps that run on the maintainers' GPU nodes on Azure ML, not on your machine and
  not on hosted CI. Examples are the quick start in a fresh home, the wheel install matrix, the link check of the
  public pages and `synaptext measure` on a fresh node. Each one builds what it needs on an empty node and prints its
  result into the job log. [docs/ci.md](../docs/ci.md) says what each step checks and when it runs.
- **The other scripts** (`quick_start.sh`, `wheel_install.sh`, `fresh_user.sh`, `families_public.sh`, `links.py`,
  `docs_commands.py` and others) are what those steps run. Each says at its top how to call it and what it takes.
- **`fixtures/` and `golden/`** hold the inputs and the expected outputs that the tests compare with.
