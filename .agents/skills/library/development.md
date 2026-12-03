# Development

Use the [installation guide](../../../docs/source/get-started/install.md) for environment setup and the [contributor guide](../../../docs/source/develop/contributing.md) for the checks a pull request needs.
Releases follow `RELEASING.md` at the repository root.
This reference covers the checkout, container, test, documentation, and release conventions that affect agent work.

## Environment And Entry Points

`pyproject.toml` defines a Hatchling package named `particle-imaging-models` that is imported as `pimm`, its optional extras, dependency groups, uv settings, and pytest configuration.
Its `version` field is the source of truth for releases.
The training dependencies carry Linux x86-64 markers, so on other platforms only the launcher dependencies install.
`uv.lock` pins the environment; the `[tool.uv]` and `[tool.uv.sources]` tables pin PyTorch and route it and `torch-scatter` to prebuilt CUDA wheel indices.
Use the current metadata and installation guide when versions matter; there is no root `environment.yml`.

`install.sh` is the one-command installer: it installs uv if missing, clones the repository when not run from a checkout, runs `uv sync --locked`, and checks that pimm, PyTorch, and spconv import.
For an existing checkout with uv installed, the training environment is:

```bash
uv sync --locked
```

The contributor environment adds the test and documentation groups:

```bash
uv sync --locked --group dev --group docs
```

`uv sync` also installs the `flash-attn` group by default; `--no-group flash-attn` leaves it out.
`--group mamba` adds the prebuilt `mamba-ssm` and `causal-conv1d` wheels (FM4NPP's Mamba2 kernels). Their URLs target pimm's torch, so bump them with the flash-attn wheels; `[[tool.uv.dependency-metadata]]` cuts `mamba-ssm`'s declared dependencies to the ones it imports (tilelang and quack-kernels are only for Mamba3). The wheels need glibc >= 2.32, so on S3DF they load on compute nodes, not login nodes.
Other groups are `eval` for the parquet evaluation scripts and `launcher`, the subset that `pimm launch` and `pimm submit` import.
`./install.sh --launcher-only` syncs only the `launcher` group and installs pimm without dependencies, for hosts that render and submit jobs but do not train; run commands there with `uv run --no-sync pimm`, since a plain `uv run` would install the training environment.
Extras (`cluster`, `tensorboard`, `nvml`, `rich`, `matplotlib`, `termcolor`) are selected with `--extra`.

The console entry point is `pimm.cli.main:main`.
With the environment already synchronized, these run the same dispatcher without changing dependencies:

```bash
uv run --no-sync pimm --help
uv run --no-sync python -m pimm.cli --help
```

The launcher and `pimm ls` need a checkout: they locate it through `launch/defaults.yaml`, and recipes and site profiles are not in the wheel.

`pip install -e .` installs the project with the lower-bound dependencies from `pyproject.toml`; it ignores `uv.lock`, the uv indices and constraints, and the default `flash-attn` group.
Install PyTorch and `torch-scatter` for the target CUDA version first, as the installation guide describes, and use the locked setup for training and native-extension work.

## Containers And Source Selection

The container build files live under `.github/docker/`:

```bash
docker build -f .github/docker/Dockerfile -t pimm:dev .
```

The image installs the locked environment at `/opt/pimm/.venv` with `uv sync --locked --no-install-project`.
It contains no pimm source snapshot or editable project install; its working directory is `/opt/pimm/src`, the default mount point for a checkout.
`.github/docker/entrypoint.sh` puts the current directory on `PYTHONPATH` when it is a pimm checkout (set `PIMM_NO_CWD=1` to opt out), sets `PYTHONNOUSERSITE=1`, and turns conda and mamba shell hooks into no-ops so mounted home directories cannot change the interpreter.
`.github/docker/pimm` is the `pimm` command inside the image; it runs `python -m pimm.cli` and fails when no checkout is importable.
`.github/workflows/docker.yml` builds and publishes the images.

Keep the entrypoint and its `PYTHONNOUSERSITE=1` isolation when host home directories are mounted.
For launcher-managed containers, `container.runtime`, `container.image`, `container.repo_mount`, `paths.repo_root`, and `container.interpreter` determine the runtime, mounted source, and interpreter.
See [launching.md](launching.md) for the execution contract.

`scripts/train.sh` normally copies `scripts/` and `pimm/` into the experiment's `code/` directory and trains from that snapshot.
Use launcher `--train.no-code-copy` or direct script `-C` when live source edits should take effect.
This source choice is separate from the container's dependency environment.

## Paths And Local Environment

`example.env` lists the common settings; copy it to `.env` at the repository root, which `.gitignore` excludes.
`scripts/train.sh` and `scripts/test.sh` source `.env` with `set -a` before anything else, so its assignments override variables already set in the environment, including the `EXP_ROOT` that the launcher exports.
The Python entry points do not read `.env` themselves.
The Reference section of the built documentation lists every environment variable the code reads; see [Documentation](#documentation).

Training output paths depend on `EXP_ROOT` (default `exp`, or the launcher's `paths.exp_root`) and optionally `MODEL_DIR`, which moves checkpoints to another disk behind a `model/` symlink.
`pimm datasets list` and `pimm datasets download` manage the public datasets; downloads land under `PIMM_DATA_ROOT` when it is set.
For missing data, inspect the selected dataset's `data_root` resolution and the environment passed into the job.
See [config-system.md](config-system.md) for saved artifacts and checkpoint relocation.

## Verification

Choose checks that exercise the behavior being changed.
The contributor guide lists the standard commands:

```bash
uv run pytest -v tests/unit
uv run pytest -v tests/unit/test_launch_rendering.py
uv run black --check pimm tests
```

For small documentation or configuration edits, check the affected links, syntax, or rendered command (`pimm launch ... --dry-run`) instead of running unrelated model tests.
For shared behavior changes, use focused existing tests and add a test that fails without the change, as the contributor guide asks.
The pytest configuration in `pyproject.toml` sets `testpaths = ["tests/unit"]` and defines markers for GPU, external data, external models, cluster, and distributed requirements.
Tests under `tests/integration/` use those markers; select the ones the available hardware and data support.
`tests/test_launch_torchrun.py` sits outside the default test path, so name it explicitly when it is relevant.

`.github/workflows/test-gpu.yml` runs `.github/scripts/modal_ci.py` on Modal for pushes that touch the package, tests, or dependency files: the unit suite on CPU, the single-GPU integration tests on several GPU types, and the distributed tests on two GPUs.
It runs only in the canonical repository; commits from forks are tested by a maintainer dispatching the workflow with a reviewed ref.
Consult the workflow and script when reproducing a CI result rather than assuming the local default test selection matches CI.

## Documentation

The documentation is MyST Markdown under `docs/source/`, built with Sphinx and published from `.github/workflows/docs.yml`.
`docs/README.md` describes the layout.
Build it from the repository root:

```bash
uv sync --locked --group docs
uv run --no-sync make -C docs html
uv run --no-sync make -C docs serve
```

`make html` first runs `docs/tools/gen_reference.py`, which generates the Reference pages for the CLI, recipes, API, and environment variables from the parsers, configs, registries, and code, and then builds with warnings as errors.
The generated pages are not committed; change the code to change them.
`make linkcheck` checks external links and `make clean` removes the build and generated pages.
The docs workflow builds pull requests too, but deploys only from non-pull-request runs in the canonical repository.
When a change touches a command, config field, output key, or file format, update the recipes and docs in the same pull request.

## Releasing

`RELEASING.md` is the procedure.
Stable releases use `vMAJOR.MINOR.PATCH` tags that match the `pyproject.toml` version: MAJOR for incompatible changes, MINOR for backward-compatible features, PATCH for fixes.

1. Create a draft release with generated notes: `gh release create vX.Y.Z --draft --generate-notes --title "pimm vX.Y.Z" --target main`, then curate the notes.
2. Open a pull request that bumps the `pyproject.toml` version and refreshes the lock with `uv lock`.
3. Merge it to `main`.

A `pyproject.toml` change on `main` triggers `.github/workflows/release.yml`, which verifies the lock and build, tags the merged commit, builds the version-tagged containers, uploads the wheel and sdist to PyPI as `particle-imaging-models` through trusted publishing, and publishes the draft.
`.github/release.yml` groups the generated notes by pull-request label.
To retry, re-run the failed jobs or dispatch the Release workflow with `tag` and `ref`.
Never move a published tag; roll back with a new PATCH release.

## Troubleshooting

If the CLI or imports use the wrong checkout, check the interpreter and package location:

```bash
uv run --no-sync python -c "import pimm; print(pimm.__file__)"
uv run --no-sync python -m pimm.cli --help
```

Inspect `PYTHONPATH` and the experiment's `code/` snapshot before changing dependencies.
For native-extension import failures, compare the interpreter, PyTorch/CUDA build, wheel versions, and target GPU support against `pyproject.toml`, `uv.lock`, and the installation guide's troubleshooting section.
On GPUs without FlashAttention support, run with `attention_backend=torch`; on GPUs without bfloat16, use `amp_dtype=float16`.
The installation guide's GPU section covers the model-specific `enable_flash` switches.
