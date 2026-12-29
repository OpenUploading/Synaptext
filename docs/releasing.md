# Releasing and installing `synaptext`

<!-- description: Install the synaptext CLI from a release with checksum verification, and how maintainers build, check and publish a release. -->
<!-- nav: Install and release -->

How a release of the `synaptext` CLI and its pip wheel is built, checked, published and installed. The workflow
is [`.github/workflows/release.yml`](../.github/workflows/release.yml), the installer is
[`scripts/install.sh`](../scripts/install.sh), and the clean-machine check is
[`scripts/release/fresh_machine.sh`](../scripts/release/fresh_machine.sh).

## What a release contains

| Asset | What it is |
|---|---|
| `synaptext-x86_64-unknown-linux-musl.tar.gz` | `synaptext` for 64-bit x86 Linux, statically linked (musl), plus `LICENSE` and the CC BY 4.0 text for results |
| `synaptext-aarch64-unknown-linux-musl.tar.gz` | The same for 64-bit ARM Linux |
| `synaptext-aarch64-apple-darwin.tar.gz` | `synaptext` for macOS on Apple silicon (macOS 11 or newer), linked only to system libraries |
| `synaptext-x86_64-apple-darwin.tar.gz` | The same for macOS on Intel |
| `synaptext-<version>-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl` | The pip wheel: `synaptext` and the bench's files, for x86-64 Linux with glibc 2.17 or newer |
| `synaptext-<version>.tar.gz` | The sdist, from which pip builds the wheel on other systems (needs Rust and a C compiler) |
| `SHA256SUMS` | The SHA-256 of each file above, in `sha256sum` format |

The Linux binaries are static, so they run on any Linux distribution whatever its glibc version. The macOS binaries
are built on a macOS runner and link only the system's own libraries; they are not signed, and `scripts/install.sh`
downloads them with curl, which macOS does not quarantine. Releases up to v0.1.0 have no macOS binaries: there, build
from a checkout (`cargo install --locked --path crates/bench-cli`). Asset names carry no version, so
`releases/latest/download/<asset>` always names the newest full release. Windows binaries are not built.

`synaptext` works on a checkout of this repository (it reads `pipeline/`, `results/` and the family
code), so installing the binary is one step and cloning the repository is the other. Clone the tag of the release you
installed (`v0.1.0` when `synaptext --version` prints `synaptext 0.1.0`):

```bash
git clone --branch <tag> https://github.com/OpenUploading/Synaptext
```

An older binary may not read the files of a later commit: v0.1.0 cannot read the `pipeline/` files of `main`. To work on
`main`, build the CLI from the clone (`cargo install --locked --path crates/bench-cli`).

## Installing

No token is needed:

```bash
curl -fsSL https://raw.githubusercontent.com/OpenUploading/Synaptext/main/scripts/install.sh | sh
```

This installs the latest release; clone the repository at that release's tag (above).

From a private copy of the repository (a fork, or a rehearsal of a release), both the script and the release need a
token that can read it: `GH_TOKEN`, `GITHUB_TOKEN`, or a logged-in `gh` (the installer asks `gh auth token` when
neither variable is set), and `--repo OWNER/NAME` names the copy:

```bash
gh api -H 'Accept: application/vnd.github.raw' \
  'repos/OpenUploading/Synaptext/contents/scripts/install.sh' | sh -s -- --version v0.1.0-rc.1
```

The installer:

- picks the archive for `uname -m` (x86_64 or aarch64; other systems get a message to build from source);
- downloads it and `SHA256SUMS`, through the GitHub API when it has a token and from the release URLs when it does
  not. It uses curl, or wget without a token. A token is sent to curl on stdin, never on the command line;
- refuses to install unless the archive's SHA-256 matches `SHA256SUMS`;
- installs `synaptext` to `~/.local/bin`, with `bench`, the CLI's older name, as a link to it only when no other
  `bench` is there (an existing one that is not such a link is kept, with a note);
- never needs root, changes nothing else, and says so if that directory is not on `PATH`.

Options, also available as environment variables: `--version TAG` (`SYNAPTEXT_VERSION`; default: the latest full
release, so a prerelease is installed only by name), `--dir DIR` (`SYNAPTEXT_INSTALL_DIR`), `--repo OWNER/NAME`
(`SYNAPTEXT_REPO_SLUG`, for a fork) and `--from DIR|URL` (`SYNAPTEXT_INSTALL_FROM`). `--from` takes the archive and
`SHA256SUMS` from a directory or an https mirror holding a release's files, for machines that cannot reach GitHub;
no token is used, and the checksum is checked as usual. It exits 0 only when the installed `synaptext --version` runs.

## Cutting a release

1. The version lives in `crates/bench-cli/Cargo.toml`, and `synaptext --version` prints it. If it changes, change it
   in a PR (with `Cargo.lock`) and merge that PR first.
2. Tag the merged commit on `main` and push the tag, in a clone whose `origin` is the repository that releases:

   ```bash
   git fetch origin && git tag -a v0.1.0 -m "synaptext v0.1.0" origin/main && git push origin v0.1.0
   ```

   A tag with a pre-release suffix (`v0.1.0-rc.1`) may point at any commit; use one to try the workflow first, on
   the commit you mean to release. Its release is a prerelease, published before the fresh-machine check so that
   the check downloads it from GitHub as a user would. A tag without a suffix publishes a full release, marked
   latest (which `--version latest` then finds), and only after the fresh-machine check has passed.
3. The `release` workflow then:
   - **meta**: checks that the tag is `vX.Y.Z` or `vX.Y.Z-<pre>` with `X.Y.Z` equal to the crate's version, and
     that a tag without a suffix is on `main`;
   - **build**: cross-compiles both targets on an x86_64 runner with `cargo zigbuild --locked --release`, checks
     that each binary is static, and runs `synaptext --version` and `synaptext check` with it (aarch64 under qemu);
   - **build-macos**: builds both macOS targets on an Apple silicon runner with `cargo build --locked --release`
     (`MACOSX_DEPLOYMENT_TARGET` 11.0), checks that each is a Mach-O executable of its architecture linked only to
     libraries under `/usr/lib` and `/System/Library`, and runs `synaptext --version` and `synaptext check` with it
     (x86_64 under Rosetta 2);
   - **wheel**: builds and checks the wheel and the sdist with
     [`scripts/wheel/release_dist.sh`](../scripts/wheel/release_dist.sh), the same script the test batch runs
     ([ci.md](ci.md#the-pip-wheel-on-azure-ml)). Its build tools are installed from a hashed requirements file, and
     it checks `twine check --strict`, `tests/wheel_metadata.py`, and the snapshot's commit against the tag's;
   - **dist**: puts the four archives, the wheel, the sdist, `SHA256SUMS` and the release notes into one workflow
     artifact, `release-files`, from which every later job takes them;
   - **prerelease** (a tag with a suffix): creates the GitHub prerelease with those files. A re-run replaces its
     files;
   - **fresh-machine**: for each architecture, in a clean `ubuntu:24.04` container (arm64 under qemu), as a
     non-root user with an empty home and no `SYNAPTEXT_*` variables, fetches `scripts/install.sh` at the tag, pipes
     it to `sh`, clones the repository at the tag and runs `synaptext check` and `synaptext doctor --json` there. For
     an rc, `install.sh` downloads from the prerelease. For a tag without a suffix no release exists yet, so it takes
     the same files from `release-files` (`--from`) and checks them against `SHA256SUMS` as it would a download. The
     job fails unless the container's architecture and the installed archive match, the checksum line was printed,
     `synaptext check` exits 0 with 0 errors, and `synaptext doctor --json` exits 0 with exactly one JSON document on
     stdout that has `"ok": true`, the expected `machine.arch`, and the experiments. The outputs are kept as
     workflow artifacts (`fresh-machine-x86_64`, `fresh-machine-aarch64`);
   - **fresh-machine-macos**: the same steps (the user part of `scripts/release/fresh_machine.sh`) on an Apple silicon
     macOS runner, with a new empty home and only the system's `PATH`; it expects the `aarch64-apple-darwin` archive
     and a `machine.os` of macOS. Its outputs are the artifact `fresh-machine-macos`;
   - **release** (a tag without a suffix, after fresh-machine has passed on both architectures and on macOS): creates the full
     GitHub release, marked latest. It is created once and never made by editing a prerelease, so an archive
     connected to the repository (Zenodo) acts on its `published` event. A failed check leaves no full release and
     no archive record. If the release already exists, the job fails and says so: a full release's files are never
     replaced, because PyPI and the `SHA256SUMS` in its notes must keep matching them;
   - **index-environment** (a tag without a suffix): checks that the `pypi` environment exists with a required
     reviewer. If it does not, the run fails, so nothing reaches PyPI without a reviewer;
   - **pypi** (a tag without a suffix, after `release`): uploads the wheel and the sdist to PyPI by trusted
     publishing. It runs in the `pypi` environment, so it waits until a reviewer approves it, and it is the only job
     with `id-token: write`. No PyPI token exists anywhere. An rc uploads nowhere but its GitHub prerelease;
   - **minutes**: prints the minutes the run used, in the log and the run summary.
4. Approve the `pypi` job, once the run's other jobs are green. First check that the run built a commit on `main`:
   the workflow runs from the tagged commit, so a tag on another commit could carry an edited `release.yml` and skip
   `meta`'s check. The approval is the gate that holds. The check asks whether the commit is on `main`, as `meta`
   does, not whether it is `main`'s tip, so a merge after the tag does not refuse a correct run. Run it in a clone
   of the repository that releases:

   ```bash
   id=$(gh run list --workflow release --branch v0.1.0 --event push --limit 1 --json databaseId -q '.[0].databaseId')
   head=$(gh run view "$id" --json headSha -q .headSha)
   git fetch -q origin main "refs/tags/v0.1.0:refs/tags/v0.1.0" &&
     [ "$head" = "$(git rev-parse 'v0.1.0^{commit}')" ] && git merge-base --is-ancestor "$head" origin/main &&
     echo "the run built v0.1.0, which is on main ($head)" || echo "NOT the tag's commit on main: reject"
   ```

   Then, on the run's page, **Review deployments → pypi → Approve and deploy**. GitHub keeps a waiting approval for
   up to 30 days. Rejecting it publishes nothing. Once a file is on PyPI it can never be uploaded again, even after a
   deletion, so a bad release is yanked on PyPI and followed by a new version.

To repeat the fresh-machine check for an existing release (for example after a change on the runner image), run
the workflow by hand: `gh workflow run release --field tag=v0.1.0`.

To remove a test release and its tag: `gh release delete v0.1.0-rc.1 --cleanup-tag --yes`.

If a run for a tag without a suffix fails before `release`, nothing was published: fix the cause, delete the tag
(`git push origin :refs/tags/v0.1.0`), and tag again. If it fails after `release` (in `pypi`), the GitHub release
stands; re-run the failed job (`gh run rerun <id> --failed`) or release the next version. A full release is never
deleted and created again.

## Publishing to PyPI: one-time setup

Done once, by a maintainer, before the first tag without a suffix. Trusted publishing means PyPI accepts an upload
from this repository's `release.yml` in the `pypi` environment, and from nothing else; no API token is made.

1. **PyPI.** With the project's account on pypi.org: **Account settings → Publishing → Add a new pending publisher**
   (GitHub), with project name `synaptext`, owner `OpenUploading`, repository `Synaptext`, workflow `release.yml` and
   environment `pypi`. The first upload creates the project. After that the publisher is listed under the project's
   own **Publishing** settings.
2. **The environment** `pypi`, in the repository's settings or with `gh` as below:
   - a maintainer as required reviewer;
   - deployments limited to tags `v*`.

   `prevent_self_review` stays off, so the maintainer who pushes the tag can approve its upload.

   ```bash
   R=OpenUploading/Synaptext
   me=$(gh api user --jq .id)   # the maintainer who will approve
   printf '{"reviewers":[{"type":"User","id":%s}],"deployment_branch_policy":{"protected_branches":false,"custom_branch_policies":true}}' "$me" |
     gh api -X PUT "repos/$R/environments/pypi" --input -
   gh api -X POST "repos/$R/environments/pypi/deployment-branch-policies" -f name='v*' -f type=tag
   gh api "repos/$R/environments/pypi" --jq '{rules: [.protection_rules[].type], policy: .deployment_branch_policy}'
   ```

   The last command shows `required_reviewers` among the rules. A job that names a missing environment would create
   it with no reviewer, which is why `index-environment` checks first.
3. **Optional: only admins create release tags.** A tag ruleset restricts who may create, move or delete `v*` tags,
   so no one else can start a release run:

   ```bash
   printf '%s' '{"name":"release tags","target":"tag","enforcement":"active",
     "conditions":{"ref_name":{"include":["refs/tags/v*"],"exclude":[]}},
     "rules":[{"type":"creation"},{"type":"update"},{"type":"deletion"}],
     "bypass_actors":[{"actor_id":5,"actor_type":"RepositoryRole","bypass_mode":"always"}]}' |
     gh api -X POST "repos/$R/rulesets" --input -
   gh api "repos/$R/rulesets" --jq '.[] | [.name, .target, .enforcement] | @tsv'
   ```

   `actor_id` 5 is the repository's admin role, which may still create the tags.

## Limits

- Building, publishing and the checks run on GitHub Actions. One release run is estimated at about 20 minutes,
  mostly the arm64 container under emulation (estimate, not measured).
- The fresh-machine check stops at `synaptext doctor`. Running an experiment end to end on a fresh machine with
  `synaptext measure` is a separate check (see the CLI guide); it downloads data and takes much longer.
- The PyPI upload carries PyPI's attestations, which the publish action makes with trusted publishing. The GitHub
  release's files have no signatures or build provenance yet. GitHub's artifact attestations are free for public
  repositories and can be added in a later release.
- The wheel is built for x86-64 Linux only. On other systems pip builds the sdist, which needs Rust and a C compiler.
- Known residuals of the publishing path:
  - The PyPI publish action is pinned by commit, but at run time it pulls its container image
    (`ghcr.io/pypa/gh-action-pypi-publish`) by tag, not by digest. That is how this action works; trust rests on
    pypa's registry.
  - For a tag without a suffix, the fresh-machine check installs from the run's own files (`--from`), because the
    release must not exist before the check passes. The download from a GitHub release is checked by the rc, with
    the same files, layout and `install.sh`.
  - `meta`'s check that a final tag is on `main` runs from the tagged commit, so it is not a security boundary. The
    reviewer's check of the run's commit before approving `pypi` is (step 4 above), and the optional tag ruleset
    narrows who can start a run.
