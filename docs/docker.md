# Container images

<!-- description: Build and run the CPU or GPU container image of synaptext, what each image holds, and how its install steps are tested. -->
<!-- nav: Container images -->

Two image specs install `synaptext` with this checkout and the core Python env, for people who would rather not
install Rust and uv themselves:

| File | Base | For |
|---|---|---|
| [`packaging/docker/Dockerfile.cpu`](../packaging/docker/Dockerfile.cpu) | `ubuntu:24.04` | the audit, the inner-speech runs and the dev layer's example card: everything that fits on CPU |
| [`packaging/docker/Dockerfile.gpu`](../packaging/docker/Dockerfile.gpu) | `nvidia/cuda:12.6.3-runtime-ubuntu24.04` | runs that fit on a GPU (`--gpu N`), started with `docker run --gpus all` |

**What is tested.** The project's test machines have no Docker daemon, so the tests run the steps of the images
instead: [`tests/docker_install_azure.sh`](../tests/docker_install_azure.sh) runs
`packaging/docker/install.sh build`, then `packaging/docker/install.sh runtime`, then the entrypoint on an empty workspace, which must
pass `synaptext audit --example honest`. It runs these on the node's Ubuntu, not inside the base images.
`docker build` itself, the base images and the Dockerfiles' own lines are not tested by the bench.

## Build and run

From the repository root:

```bash
docker build -f packaging/docker/Dockerfile.cpu -t synaptext:cpu .
mkdir -p work
docker run --rm -it -v "$PWD/work:/work" synaptext:cpu audit --example honest
docker run --rm -it -v "$PWD/work:/work" synaptext:cpu doctor
```

`work/` holds the workspace (datasets, envs, runs) on the host. `.dockerignore` keeps it, and the other local or large
directories a checkout may hold (`data/`, `datasets/`, `runs/`, `upstream/`, build output, data and weight files),
out of the build context, so a later `docker build` never copies them into the image.

For the GPU image, build `packaging/docker/Dockerfile.gpu` as `synaptext:gpu` and add `--gpus all` to `docker run`.

## What is inside

- **Two stages.** The build stage installs Rust and runs `cargo install --locked` of `crates/bench-cli`; only the
  binary, `/usr/local/bin/synaptext`, goes to the last stage. The toolchain stays behind.
- **The checkout** is at `/opt/synaptext` (`SYNAPTEXT_REPO`), with its `.git`, so records name the commit they ran on.
- **The core env** is built by `synaptext setup core` at image build time, under `/opt/synaptext-root/envs/core`.
- **The workspace** is `/work/.synaptext` (`SYNAPTEXT_ROOT`), on the `/work` volume: datasets, runs, records and
  audit records stay on the host. The entrypoint, [`packaging/docker/entrypoint.sh`](../packaging/docker/entrypoint.sh), links the image's
  `envs/` into a workspace that has none.
- **Method envs** that `synaptext measure` builds go into that `envs/`, so inside the image, not on the volume. They
  are built again in a new container. Give the workspace an `envs/` of its own to keep them.
- **Resource rules.** The default `local` profile applies, as on any machine of your own. A shared machine sets
  `SYNAPTEXT_PROFILE` (`docker run -e SYNAPTEXT_PROFILE=...`).

## `packaging/docker/install.sh` on its own

The script also installs `synaptext` on a plain Linux machine, without Docker:

```bash
sudo bash packaging/docker/install.sh build      # Rust when missing, then the CLI into /usr/local/bin (PREFIX)
bash packaging/docker/install.sh runtime         # uv when missing, then the core env in ~/.synaptext (SYNAPTEXT_ROOT)
```

Run `runtime` as the user who will use the workspace, without `sudo`: with it, the workspace would belong to root.
When that user cannot write to `/usr/local/bin`, uv goes to `~/.local/bin`; put that directory on your `PATH`, since
`synaptext measure` also calls uv.

The script calls `apt-get`, which needs root, only when a tool it needs is missing. uv comes from its installer at a
pinned version (`UV_VERSION`) and Rust from rustup (`RUST_TOOLCHAIN`, default `stable`); the CLI's crates are those of
`Cargo.lock`.
