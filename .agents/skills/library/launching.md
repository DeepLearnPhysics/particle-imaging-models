# Launching

Use `pimm launch` to run on the current node and `pimm submit` for managed Slurm execution through submitit.
The user-facing guides are [Scale up](../../../docs/source/training/scale.md), `launch/README.md`, and `launch/SLURM_CHAIN.md`.
This reference explains the handoff to training, source selection, and recovery behavior.

Jump to [command and config syntax](#command-and-config-syntax), [local execution](#local-execution), [Slurm execution](#slurm-execution), [direct scripts](#direct-scripts), or [chaining and recovery](#chaining-and-recovery).

## Command And Config Syntax

The console command dispatches through `pimm/cli/main.py`.
`python -m pimm.cli` is the equivalent module entry point; use `uv run pimm`, or `uv run --no-sync pimm` when the environment is already synchronized.
The launcher locates the checkout by looking for `launch/defaults.yaml` in the working directory and above the package, so run it from a clone.
See [development.md](development.md) for setup.

| Command | Execution |
| --- | --- |
| `pimm ls [directory]` | List training configs under `configs/`, optionally below a subdirectory. |
| `pimm launch` | Run locally or on the current node of an existing allocation. |
| `pimm submit` | Submit a managed Slurm batch job through submitit; the site defaults to `slurm`. |
| `pimm submit --interactive` | Run a blocking `salloc` allocation, or install a watchdog for a chain. |
| `pimm watchdog ls`, `pimm watchdog rm <run>` | Inspect or remove interactive-chain supervisors. |

`pimm trace`, `pimm export`, and `pimm datasets` also dispatch from `pimm/cli/main.py`; they are not launch commands.
`--dry-run` is a boolean flag on `launch` and `submit`, not a subcommand.
`pimm launch` always uses the local executor, so it runs on the current node whatever scheduler the selected site profile names, and it ignores scheduler-only settings.
`pimm submit` uses the batch executor, or the interactive one when `interactive` is set, and requires a resolved `resources.scheduler` of `slurm`.

Launch settings are merged in this order:

1. `launch/defaults.yaml`.
2. `launch/sites/<site>.yaml`, including its `_base_` inheritance.
3. An optional recipe passed with `--recipe PATH`, including its inheritance.
4. Tyro CLI flags.
5. Training overrides after `--`, which land in `train.options`.

YAML describes execution: paths, resources, containers, environment setup, run names, weights, resume, and explicit training overrides.
Python files under `configs/` select models, datasets, hooks, and training behavior.
See `pimm/launch/config.py` for merging, `{placeholder}` resolution, path normalization, and launch-time validation.

The site profile is chosen by `--site` before the recipe is read, with `local` as the default for `pimm launch` and `slurm` for `pimm submit`.
A recipe's `site:` key does not select a profile; pass `--site`, or make the recipe inherit a profile with `_base_`.

Tyro generates flags from `pimm/launch/schema.py`:

| Setting | Flag |
| --- | --- |
| Training config | `--train.config` |
| GPUs per node (`auto` is local-only) | `--resources.nproc-per-node` |
| Nodes | `--resources.nnodes` |
| Walltime | `--resources.time` |
| Account, partition, QOS, constraint | `--resources.account`, `--resources.partition`, `--resources.qos`, `--resources.constraint` |
| Run name | `--run.name` |
| Preserve an exact run name | `--run.no-timestamp` |
| Warm-start weights | `--train.weight` |
| Resume | `--train.resume` |
| Live checkout source | `--train.no-code-copy` |
| Recipe | `--recipe PATH` |
| Number of chain attempts | `--chain.jobs N` |
| Resume the first attempt too | `--chain.resume-first` |
| Rendezvous endpoint | `--rdzv.endpoint HOST:PORT` |
| Submit from another login host | `--submit.host HOST` |
| Render without executing | `--dry-run` |
| Save rendered output | `--output PATH` |

Use the `resources` group.
`pimm/launch/compat.py` still translates the legacy `slurm:` YAML group and `--slurm.*` flags into `resources` and `container` settings, with a deprecation warning.

Pass training overrides as bare `KEY=VALUE` tokens after `--`:

```bash
pimm launch \
  --train.config tests/tiny_semseg \
  --resources.nproc-per-node 1 \
  --dry-run \
  -- epoch=2 data.train.max_len=8
```

The launcher parses those values with YAML and renders them as training `--options` entries.
`-- --options ...` belongs to direct `scripts/train.sh` usage; `pimm launch` and `pimm submit` reject tokens that start with `--` after the separator.
When building `pimm/train.py` arguments yourself, omit `--options` entirely if there are no overrides; its parser requires at least one value.
`hooks.HookType.param=value` overrides are passed the same way and applied to matching hook configs by the training parser.

Config paths are normalized relative to the checkout's `configs/` directory, with the `.py` suffix removed:

```text
tests/tiny_semseg
configs/tests/tiny_semseg.py
/path/to/this-checkout/configs/tests/tiny_semseg.py
```

These identify the same config when the absolute path belongs to the checkout running the launcher.
Keep configs under that `configs/` directory: `scripts/train.sh` only resolves paths there.
The shell wrapper resolves `tests/tiny_semseg` to `configs/tests/tiny_semseg.py` and uses `tests` as the experiment group.

Before rendering, both commands validate the launch settings and the training config.
The training check loads the config, merges the non-hook overrides, and requires `batch_size`, `batch_size_val`, and `batch_size_test` (when set) to be divisible by `nnodes * nproc_per_node`, counting `auto` as one GPU.
It does not build the model or read a training batch.

## Local Execution

The default site for `pimm launch` is `local`.
`launch/sites/local.yaml` has no container wrapper, uses the current checkout, sets `nproc_per_node: auto` so `scripts/train.sh` uses every visible GPU, and sets `cpus_per_proc: 8`, which becomes `OMP_NUM_THREADS`.
Pin the GPU count when the run should use a specific topology:

```bash
pimm launch \
  --train.config tests/tiny_semseg \
  --resources.nproc-per-node 1 \
  --run.name local-check
```

The experiment name is `run.name`, or the config's basename, followed by the launch timestamp while `run.timestamp` is true.
Use `--run.no-timestamp` to address an existing experiment, for example on resume.
A chain with `chain.jobs > 1` and an explicit `run.name` turns the timestamp off automatically.

The rendered local script sets `MASTER_ADDR` to `127.0.0.1` and `MASTER_PORT` to a port hashed from the run name, skipping ports that are unusable on loopback, unless those variables are already set.
See `rendezvous_setup_lines` and `local_master_port` in `pimm/launch/local.py`.

`pimm launch` can run inside an existing allocation, but it only starts processes on the node where it executes.
For several nodes, prefer `pimm submit`.
To use `pimm launch` across nodes, run one instance per node with the same `--resources.nnodes`, the same `--rdzv.endpoint HOST:PORT` on a routable first-node address, and the same `--run.name ... --run.no-timestamp`; otherwise each node falls back to `127.0.0.1` and its own timestamped name.

## Slurm Execution

Prefer `pimm submit` for multi-node runs so the launcher supplies task dispatch, rendezvous, environment setup, and recovery.
For example, render a two-node job with four GPUs per node on the generic Slurm profile:

```bash
pimm submit --site slurm \
  --resources.account <account> \
  --resources.partition <gpu-partition> \
  --train.config tests/tiny_semseg \
  --resources.nnodes 2 \
  --resources.nproc-per-node 4 \
  --resources.time 00:10:00 \
  --dry-run \
  -- batch_size=8 batch_size_val=8 batch_size_test=8
```

Review the resolved account, partition or QOS, GPU request, paths, and training overrides when changing a site, resource request, or recipe.
Remove `--dry-run` to submit the reviewed configuration when submission is within the user's task.
A real submission writes `manifest.yaml` to the submitit folder (`slurm_logs/submitit/<run>/` by default, or `submit.folder`), copies submitit's batch script to `<experiment>/launch.sbatch`, and prints the job id, config path, and Slurm log path.
With `submit.host` set, a batch submission instead runs `pimm submit ... --no-remote` on that host over `ssh`, after `cd` into `paths.repo_root` and the `setup` lines.

### Site Profiles And Containers

A site profile in `launch/sites/` holds everything machine-specific:

- `site` and `paths` (`repo_root`, and `exp_root`, which defaults to `{repo_root}/exp`).
- `resources`: `scheduler` (`local` or `slurm`), topology, CPUs per GPU, account, partition, QOS, constraint, walltime, memory, log paths, `gpu_directive` (`gres` or `gpus-per-node`), job name, signal delay, and pass-through `scheduler_options`.
- `container`: runtime, image, module, binds, `repo_mount`, `unset_env`, and `interpreter`.
- `submit`, `setup`, `env`, `rdzv`, and `watchdog`.

`local.yaml` runs on the current node with no container, and `slurm.yaml` holds generic Slurm defaults; the other files are example profiles for specific machines that inherit `slurm.yaml` with `_base_`.
For a new machine, copy `local.yaml` or `slurm.yaml`, or inherit `slurm.yaml` as the Scale up guide shows, then fill in the account, partition, paths, and environment and check a `--dry-run`.
Keep secrets out of site files; `env` values are written into the rendered script, so put credentials in `.env` (see [development.md](development.md)).

`container.runtime` is one of `none`, `singularity`, `apptainer`, `shifter`, or `docker`.
`build_container_command` in `pimm/launch/local.py` runs `setup` lines and `scripts/train.sh` inside the container with `bash --noprofile --norc`, so host shell startup files cannot replace the image's interpreter.
For a container runtime, the launcher binds the host `paths.repo_root` at `container.repo_mount` (default `/opt/pimm/src`) and runs the checkout from there.
The images built from `.github/docker/Dockerfile` provide dependencies at `/opt/pimm/.venv` and contain no pimm source, so they need that mounted checkout.
The interpreter is `train.python` when set, else `container.interpreter` for a container, else the launcher's own Python for a local run, else `python` on the node.
The training script then selects the experiment's source snapshot or the live checkout according to `train.code_copy`.

### Task Dispatch

Managed Slurm execution requests one task per node through `srun`.
Each task runs the rendered script, which calls `scripts/train.sh`, which starts one Python process per GPU through `pimm/launch/torchrun.sh` and `torch.distributed.run`.
`resources.cpus_per_proc` means CPUs per GPU; submitit requests `cpus_per_task = cpus_per_proc * nproc_per_node`, and the script sets `OMP_NUM_THREADS` to the per-GPU value.
The rendered Slurm script takes `MASTER_ADDR` from the first host in the job's nodelist and derives `MASTER_PORT` from the job id, unless they are already set.
`torchrun.sh` uses c10d rendezvous at that endpoint with the Slurm job id as rendezvous id; `--rdzv.id` and `--rdzv.backend` override both, and the `static` backend adds an explicit node rank.

Run `pimm submit` once from the submission host.
In a hand-written Slurm script, dispatch one training invocation per node with an `srun` step using one task per node.
That script must also export a shared, routable `MASTER_ADDR`, the same `MASTER_PORT` on every node, and a common experiment name.
`scripts/train.sh` derives its default name from `SLURM_JOB_START_TIME` so that nodes of one job agree, but an explicit `-n` is safer.
Neither `#SBATCH --nodes=2` nor `train.sh -m 2` dispatches the command to another node by itself.
Inspect `scripts/train.sh` and `build_interactive_argv` in `pimm/launch/submit.py` when integrating with a manual allocation.

### Rendered Output

The output depends on the executor:

| Invocation | `--dry-run` output |
| --- | --- |
| `pimm launch` | The local shell script. |
| Batch `pimm submit` | A YAML submitit manifest with Slurm parameters and one rendered script per attempt. |
| Single-slot `pimm submit --interactive` | The `salloc ... srun ... bash -lc <script>` command. |
| Chained `pimm submit --interactive` | The watchdog wrapper script and the proposed scrontab block. |

`--output PATH` saves the corresponding script, manifest, or `salloc` command; for an interactive chain it saves the wrapper script when the watchdog is installed.
The local script and the batch manifest redact values whose names look like secrets (API keys, tokens, passwords, credentials), so they are review artifacts rather than replacements for the executed script; the interactive renderings are not redacted.
The executed command is also recorded as `PIMM_LAUNCH_COMMAND`, with secret CLI values redacted, and ends up in the run's `run_metadata.json` and W&B notes.

## Direct Scripts

`scripts/train.sh` remains useful for a local shell workflow:

```bash
sh scripts/train.sh -g 1 -c tests/tiny_semseg -C \
  -- --options epoch=2 data.train.max_len=8
```

| Flag | Meaning |
| --- | --- |
| `-c CONFIG` | Config under `configs/`, with or without `.py`. |
| `-n NAME` | Exact experiment name; `<config>-<timestamp>` when omitted. |
| `-g GPUS` | GPUs per machine; defaults to the visible CUDA device count. |
| `-m MACHINES` | Number of participating machines; does not dispatch remote commands. |
| `-w WEIGHT` | Checkpoint to warm-start from. |
| `-r true` | Resume an existing experiment from its newest complete checkpoint. |
| `-a NAME` | W&B run name. |
| `-p PYTHON` | Interpreter. |
| `-C` | Run from the live checkout. |

The script changes to the checkout root and sources `.env` there when present.
The experiment directory is `<EXP_ROOT>/<config group>/<name>`, with `EXP_ROOT` defaulting to `exp`.
When `MODEL_DIR` is set, checkpoints go to `$MODEL_DIR/<experiment dir>/model` and `<experiment dir>/model` becomes a symlink to it.
Fresh runs copy `scripts/` and `pimm/` to `<experiment>/code/` (the first task writes the copy, other tasks wait for it) and run from that snapshot; resumed runs reuse the existing snapshot, and `-C` runs from the checkout.
With `-r true`, the script requires the experiment directory, loads its saved `config.py`, and takes the checkpoint from `python -m pimm.utils.path latest-checkpoint <experiment>/model`, the newest complete `last`, `last.prev`, or `model_last.pth`.
A missing experiment directory or complete checkpoint makes resume fail before training starts.
The script passes `save_path`, `resume`, `weight`, and `wandb_run_name` as training options ahead of the user's options, so a later user option with the same key wins.
See [config-system.md](config-system.md) for the saved artifacts.

The direct testing wrapper is:

```bash
sh scripts/test.sh -c tests/tiny_semseg -n existing-run -w model_best
```

`test.sh` always uses `exp/<group>/<name>`, ignoring `EXP_ROOT` and `MODEL_DIR`, and resolves `-w` as a filename stem to `<experiment>/model/<stem>.pth`, so it cannot point at the `last/` directory.
With `-c`, it loads the named config from `configs/`; without `-c`, it loads `<experiment>/config.py`, and the group must then be part of `-n`.
It runs `pimm/test.py` from the checkout as a single process; `-g` and `-m` are parsed but nothing wraps testing in `torchrun`.
It sets `PYTHONPATH` to the experiment's `code/` snapshot, but `pimm/test.py` puts the checkout root first on `sys.path`, so the checkout's `pimm` package is the one imported.
To evaluate with the snapshot, other checkpoint formats, or other output roots, follow the [evaluation guide](../../../docs/source/training/evaluate.md) and inspect the selected tester.

## Chaining And Recovery

`pimm submit --chain.jobs N` pre-renders up to N attempts with a shared experiment directory.
The first attempt is fresh unless `--train.resume` or `--chain.resume-first` is set, and later attempts resume the newest complete checkpoint.
Use the existing experiment name with `--chain.resume-first` when starting a replacement chain that should resume it immediately:

```bash
pimm submit --site slurm \
  --resources.account <account> \
  --resources.partition <gpu-partition> \
  --train.config tests/tiny_semseg \
  --resources.nproc-per-node 1 \
  --run.name existing-run \
  --chain.jobs 3 --chain.resume-first \
  --dry-run
```

Batch chaining is one submitit job, submitted with `--requeue`, that submitit requeues on timeout up to `N - 1` times (`slurm_max_num_timeout`).
It does not create a dependency chain of separate Slurm jobs, and a failed attempt is not requeued.
`resources.dependency` remains a single pass-through scheduler dependency.

All attempts use the same W&B run name (`run.wandb_name`, or the run name) and add the training options `wandb_group` (from `chain.wandb_group`, default the run name), `wandb_job_type` (from `chain.wandb_job_type`), `wandb_job_index`, and `chain_jobs`.
Whether a resumed attempt starts a new W&B run, appends, or forks follows the training config's `wandb_history` or `PIMM_WANDB_HISTORY`, defaulting to a new run; see [training-engine.md](training-engine.md).
A `PIMM_WANDB_HISTORY` set in the submitting shell is copied into the job environment and exported inside the container command.

Single-slot interactive submission runs `salloc` in the foreground and ends with the terminal session.
For `--interactive` with `chain.jobs > 1`, `pimm submit` installs a scron watchdog instead, which needs `scrontab` and a QOS for its driver (`--watchdog.qos`, `--watchdog.time`, `--watchdog.interval-min`).
The driver reruns `pimm submit --interactive` with `PIMM_WATCHDOG_CHILD=1`, which runs the attempts as sequential `salloc` slots.
An attempt that exits nonzero after writing a newer complete checkpoint counts as a walltime or preemption kill and the next slot resumes; one that exits without checkpoint progress ends that driver run.
The driver marks the chain `DONE` after a clean exit, retries on later scron ticks after a run without progress, and marks it `FAILED` after repeated runs without progress.
The wrapper, markers, and `driver.log` live in `slurm_logs/watchdog/<run>/` under `paths.repo_root`.
Use `pimm watchdog ls` to inspect installed supervisors and `pimm watchdog rm <run>` (with `--scancel` to also cancel the running driver and slot) when removing one is part of the task.
See `pimm/launch/watchdog.py` for the retry rules.

`PIMM_USE_EXEX=1` routes `pimm launch` and `pimm submit` through the experimental exex adapter in `pimm/launch/_exex.py`, which stages a frozen copy of the source and carries checkpoints between attempts; it supports no watchdog.
See the exex section of the Scale up guide and `pimm/engines/_execution.py`.

The launcher passes no checkpoint settings of its own.
Training writes the standard split checkpoint format unless the config or an override sets `checkpoint_format=legacy`; consult [hooks-and-checkpointing.md](hooks-and-checkpointing.md) before changing it.
Recovery depends on complete checkpoints being written during each allocation.
`CheckpointSaver` with the default `save_freq=None` saves only at evaluator steps and at the end of training, so set `save_freq` to fit the walltime before relying on a chain.
