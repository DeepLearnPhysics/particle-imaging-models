# Utilities

This page documents pimm's shared utility layer: registries, config parsing, distributed helpers, logging, tracing, optimizers, schedulers, checkpoint helpers, paths, cache helpers, timers, and small metric utilities.
These modules are mostly thin glue around PyTorch, filesystem conventions, and config-driven construction.
Their value is consistency: trainers, datasets, hooks, and model loaders all use the same small APIs.

Navigate to [registries](#registries), [config helpers](#configs-and-cli-overrides), [distributed helpers](#distributed-helpers), [logging](#logging-events-writers-and-timers), [optimization](#optimizers-and-schedulers), or [paths and cache](#paths-cache-environment-metrics-and-visualization).

## Source Map

- `pimm/utils/registry.py`: MMCV-style `Registry` and `build_from_cfg`.
- `pimm/utils/config.py`: Python config loading, base inheritance, CLI option parsing, `Config`/`ConfigDict`, and `resolve_arguments`.
- `pimm/utils/comm.py`: process-group setup and teardown, rank helpers, barriers, arbitrary object gather, shared seeds, and scalar reduction.
- `pimm/distributed/distributed.py`: trainer-facing helpers: `ParallelContext`, recursive device movement, DDP/FSDP2 wrapping, model unwrapping, and manual gradient averaging.
- `pimm/utils/logger.py`: process-aware Python logging.
- `pimm/utils/warnings.py`: package warning categories, one-shot warnings, and deprecation helpers and decorator.
- `pimm/utils/events.py`: event storage, TensorBoard- and W&B-compatible writers, exception logging, and history meters.
- `pimm/observability/structured_logger/`: per-rank JSONL phase tracing.
- `pimm/utils/timer.py`: pause/resume wall-clock timer.
- `pimm/utils/optimizer.py`: optimizer registry and config-driven construction.
- `pimm/utils/scheduler.py`: scheduler registry, warmup/poly/exp/cosine/one-cycle schedulers, a scalar `CosineScheduler`, and step-count helpers.
- `pimm/utils/checkpoints.py`: trainer checkpoint payloads, atomic and split saves, retention, `hf://` weight resolution, and `CheckpointManager`.
- `pimm/export/checkpoint.py`: state-dict loading, prefix filtering, key remapping, and pretrained weight loading.
- `pimm/export/api.py`: local export and loading and optional Hub upload.
- `pimm/models/utils/checkpoint_loader.py`: compatibility re-export of `pimm.export.checkpoint`.
- `pimm/models/utils/checkpoint.py`: activation checkpointing helper for model internals, unrelated to checkpoint files.
- `pimm/utils/path.py`: file-existence checks, directory scanning, VCS-root discovery, and checkpoint-path resolution.
- `pimm/utils/cache.py`: `/dev/shm`-backed shared arrays and dicts for dataset cache reuse.
- `pimm/utils/env.py`: random seed generation and deterministic setup.
- `pimm/utils/misc.py`: meters, segmentation intersection/union metrics, sequence-type checks, and import helpers.
- `pimm/utils/visualization.py`: Open3D point-cloud, line-set, and `.ply` export helpers.

Most utilities are imported from their submodules, for example `from pimm.utils.optimizer import build_optimizer`.
The warning API is re-exported from `pimm.utils`, the distributed helpers from `pimm.distributed`, and the export and checkpoint-loading API from `pimm.export`.

## Registries

`pimm/utils/registry.py` is the config-construction backbone used by models, datasets, transforms, losses, hooks, trainers, testers, optimizers, and schedulers.
The common pattern is:

```python
MY_REGISTRY = Registry("my_components")


@MY_REGISTRY.register_module()
class MyComponent:
    ...


obj = MY_REGISTRY.build(dict(type="MyComponent", arg=1))
```

Public-ish APIs:

- `Registry(name, build_func=None, parent=None, scope=None)`: mapping from string names to classes.
- `register_module(name=None, force=False, module=None)`: decorator or direct registration method.
  `name` may be a string or sequence of strings for aliases, as `PT-v3m8` does with `["PT-v3m4", "PT-v3m8"]`.
- `get(key)`: lookup by name, including scoped names such as `child_scope.ClassName` when parent/child registries are used.
- `build(cfg, **kwargs)`: delegates to `build_from_cfg`.
- `build_from_cfg(cfg, registry, default_args=None)`: copies the config, resolves `cfg["type"]`, merges defaults, and calls the target class constructor.

Gotchas:

- Registration is import driven.
  A class with a decorator is buildable only after the module containing the decorator has been imported.
- Duplicate registration raises `KeyError` unless `force=True`.
- `type` may be a string registry key or a class object.
  Other values raise.
- An unknown name raises a `KeyError` that lists close matches and the first registered names.
- Constructor errors are re-raised as the same exception type with the class name prefixed, which loses the original traceback chain in short logs.
- One error string says "mmcv.Registry", but this is pimm's local registry implementation.

## Warnings And Deprecations

`pimm.utils.warnings` provides `PimmWarning`, `PimmDeprecationWarning`, `warn()`, `warn_once()`, `warn_deprecated()`, and `deprecated()`.
Import them from `pimm.utils` for public code.
`PimmDeprecationWarning` subclasses `FutureWarning`, so migration warnings are visible by default and remain filterable by category.

```python
from pimm.utils import deprecated, warn_deprecated


warn_deprecated("old setting", "new setting", "0.7.0")


@deprecated(replacement="new_api", remove_in="0.7.0")
def old_api():
    ...
```

Use `warn_once(..., key=...)` when the same compatibility path can be reached repeatedly in one process.
Deprecation messages must name the replacement and removal release.

## Configs And CLI Overrides

`pimm/utils/config.py` provides an MMCV-style config object.
The main entrypoint is `Config.fromfile(path)`, called by `default_config_parser` in `pimm/engines/defaults.py` and by the launcher's pre-launch validation.
The module imports no torch at load time.

Public-ish APIs:

- `Config.fromfile(filename, use_predefined_variables=True, import_custom_modules=True)`: load a Python, JSON, or YAML config and optionally import modules declared in `custom_imports`.
- `Config.fromstring(cfg_str, file_format)`: parse a config from a string.
- `Config.merge_from_dict(options, allow_list_keys=True)`: merge dotted CLI keys into nested config dictionaries and lists.
- `Config.dump(file=None)`: write or return the pretty Python config text.
- `DictAction`: argparse action for `KEY=VALUE` options, including nested lists and tuples and int/float/bool parsing.
- `ConfigDict`: `addict.Dict` subclass that raises `AttributeError` for missing attributes instead of silently constructing nested dicts.
- `resolve_arguments(cls, config)`: the constructor arguments of `cls`, taking each from `config` when present and from the signature default otherwise.

Supported Python-config features:

- `_base_`: inherit one or more relative base config files.
- `_delete_=True`: replace an inherited nested dict instead of merging it.
- `{{ fileDirname }}`, `{{ fileBasename }}`, `{{ fileBasenameNoExtension }}`, and `{{ fileExtname }}` substitutions.
- `{{ _base_.some.key }}` substitution from base config values.
- `_deprecation_`: emit a warning when a config is loaded.

Training integration (these helpers live in `pimm/engines/defaults.py`, and the artifact writer in `pimm/engines/_train_utils.py`):

- `default_config_parser(file_path, options, *, save_artifacts=True)` loads the config, applies `hooks_override`, merges `--options`, applies `hooks.<Type>.*` overrides, resolves the W&B history mode when `use_wandb` is set, fills a random seed if needed, records `PIMM_LAUNCH_COMMAND` as `launch_command`, and creates `save_path/model`.
  With `save_artifacts=True` it also writes the artifacts on rank 0 of a fresh run; `pimm/train.py` passes `False` and calls `_save_config_artifacts()` itself after distributed setup.
- `default_setup(cfg)` sets the attention backend, divides batch-size and worker fields by world size, and seeds the process through `set_seed()`.

Gotchas:

- JSON and YAML configs load, but `Config.dump()` for them imports `mmcv`, which pimm does not depend on, so artifact writing fails.
  Repository training configs should be Python files.
- CLI overrides mutate the loaded `Config` object in place.
  Hooks can also mutate the config in `modify_config()`.
- `DictAction` splits each option on the first `=`, strips surrounding quotes, and removes every space from the value.
  `KEY=None` yields the string `"None"`.

## Distributed Helpers

There are two layers:

- `pimm.utils.comm`: low-level process-group and collective helpers.
- `pimm.distributed`: trainer-facing device and model helpers.

`pimm/train.py` and `pimm/test.py` call `comm.setup_distributed()` after config parsing.
If neither `SLURM_PROCID` nor `RANK` exists, it logs that no distributed environment was found and returns without initializing torch distributed.
Otherwise it selects a CUDA device from the local rank, fills `MASTER_ADDR` and `MASTER_PORT` when missing, resolves `MASTER_ADDR` to an IPv4 address, initializes NCCL, and creates a per-node process group.

Public-ish `comm` APIs:

- `get_slurm_env()`: parse Slurm task, node, rank, and nodelist variables.
- `setup_distributed()`: initialize NCCL from torchrun-style env vars or Slurm.
  Torchrun's `RANK` and `WORLD_SIZE` take precedence when both are present.
- `cleanup_distributed()`: barrier and destroy the process group, ignoring errors; `pimm/train.py` calls it after a successful run only.
- `get_world_size()`, `get_rank()`, `get_local_rank()`, `get_local_size()`, `is_main_process()`: rank/process helpers that default to single-process values when distributed is not initialized, except `get_local_rank()` asserts if a local group was not created.
- `synchronize()`: global barrier, with NCCL device IDs set from the current CUDA device.
- `all_gather(data, group=None)` and `gather(data, dst=0, group=None)`: object collectives for picklable Python data, using a cached global Gloo group when the main backend is NCCL.
- `shared_random_seed()`: all-gather a NumPy random int and return rank 0's value.
  All ranks must call it.
- `reduce_dict(input_dict, average=True)`: reduce scalar CUDA tensors by key.
  Rank 0 receives the reduced values; other ranks should not treat the returned values as globally reduced.
- `reduce_scalar_outputs_for_logging(return_dict, skip_keys=("loss",))`: all-reduce 0-dim outputs in place for logging, summing keys with a known count suffix and averaging the rest; the Panda detectors call it.

Public-ish `pimm.distributed` APIs:

- `ParallelContext`: frozen dataclass with `rank`, `world_size`, `local_rank`, `device`, process groups, `strategy`, and optional `device_mesh`.
- `create_parallel_context(cfg=None)`: read `cfg.parallel.strategy` (default `"ddp"`), infer rank and device, and return a `ParallelContext`.
- `move_batch_to_device(batch, device, non_blocking=True)`: recursively moves tensors in dictionaries, lists, and tuples; leaves strings and other objects untouched.
- `unwrap_model(model)`: returns `model.module` when present, otherwise the original module.
- `prepare_model(model, cfg, context)`: move to device and wrap according to the strategy, `"ddp"`, `"fsdp2"`, or `"none"`.
  It also applies SyncBatchNorm when `cfg.sync_bn` is true and the run is multi-process CUDA.
- `average_gradients(parameters, group=None)` in `pimm/distributed/distributed.py`: bucketed all-reduce of dense gradients, used by the trainer for models with `split_backward`.

Training integration:

- `Trainer` creates a `ParallelContext` before model construction.
- `Trainer.build_model()` builds the registry model and calls `prepare_model()`.
- `Trainer.run_step()` calls `move_batch_to_device()` on each micro-batch.
- Evaluator hooks, the tester, and the trainer call `unwrap_model()` when they need the underlying module.

Gotchas:

- `setup_distributed()` raises when a distributed env is present but no CUDA device is visible.
  It is not a CPU-distributed setup helper.
- DDP uses `broadcast_buffers=False`, forwards `find_unused_parameters` from config, and sets `static_graph=True` unless the model sets `split_backward`.
- FSDP2 requires `torch.distributed._composable.fsdp.fully_shard` and CUDA, builds a one-dimensional device mesh, shards modules whose class names appear in `parallel.wrap_classes`, then shards the root.
- `move_batch_to_device()` does not know about arbitrary custom containers; add support before introducing new batch container types.

## Logging, Events, Writers, And Timers

`pimm/utils/logger.py` is the process-aware logging layer.
`get_root_logger()` creates the `pimm` logger with a stream handler on every rank, adds a file handler only on rank 0, and raises the log level to `ERROR` on nonzero ranks.
`get_logger(..., color=True)` needs the optional `termcolor` package.
`print_log()` supports `None`, a `logging.Logger`, logger name strings, and `"silent"`.

`pimm/utils/events.py` provides two related concepts:

- `EventStorage`: a context-managed scalar store used by trainer hooks.
- Writer classes that consume the current storage or mimic TensorBoard writer APIs for W&B.

Public-ish APIs:

- `get_event_storage()`: returns the top active storage object; asserts outside `with EventStorage(...)`.
- `EventStorage(start_iter=0)`: tracks scalar histories, latest values, current iteration, and optional name scopes.
- `EventStorage.put_scalar(name, value, n=1, smoothing_hint=False)`: update the named meter at the current iteration.
- `EventStorage.history(name)`: returns the meter for a scalar.
- `EventStorage.reset_history(name)` and `reset_histories()`: clear meters.
- `JSONWriter`, `TensorboardXWriter`, `CommonMetricPrinter`, `WandbWriter`: storage-consuming event writers.
- `WandbSummaryWriter`: TensorBoard `SummaryWriter`-like facade over W&B through `exex.contrib.wandb`.
  It initializes the run lazily so checkpoint loading can pass restored run state through `configure_from_checkpoint()` first, reports it with `checkpoint_state()`, and buffers one history row per step.
  Its `history` mode is `new`, `append`, or `fork`, defaulting to `PIMM_WANDB_HISTORY`.
- `ExceptionWriter`: context manager that logs an uncaught exception's traceback and exits with status 1.
- `AverageMeter` and `HistoryBuffer`: scalar accumulation helpers.

Training integration:

- `Trainer.train()` wraps the whole loop in `EventStorage()` and `ExceptionWriter()`.
- `IterationTimer` uses `Timer` and writes `data_time`/`batch_time` into storage.
- `InformationWriter` filters scalar-like model outputs, stores batch values in `EventStorage`, logs one-line progress through the root logger, and writes train scalars through `trainer.writer`.
- `Trainer.build_writer()` selects `WandbSummaryWriter` when `use_wandb` is true, and otherwise a `tensorboardX` `SummaryWriter` when the `tensorboard` extra is installed.
  Non-main ranks get `writer=None`, and so does every rank when neither backend is available.

`pimm/observability/structured_logger/` provides per-rank JSONL phase tracing, enabled with `structured_logging.enabled` and written under the run's `structured_logs/`.
The calls are `log_trace_span()`, `log_trace_instant()`, `log_trace_scalar()`, `set_step()`, and the step-tag helpers; all return immediately until the training entrypoint enables the logger.
Use `pimm trace summarize <run-dir>` for last-progress and open-span diagnosis and `pimm trace export <run-dir>` for a Perfetto-compatible timeline.

Gotchas:

- `EventStorage` stores each history in the `AverageMeter` from `events.py`, whose public attributes are `val`, `avg`, `total`, and `count`.
  The `AverageMeter` in `pimm/utils/misc.py` names its sum `sum` instead.
- Nothing in pimm uses `JSONWriter`, `TensorboardXWriter`, `CommonMetricPrinter`, or `WandbWriter`.
  The first three call `HistoryBuffer` methods such as `median()` that `AverageMeter` lacks, so `CommonMetricPrinter` fails outright and the other two fail on scalars put with `smoothing_hint=True`.
- `TensorboardXWriter` imports `torch.utils.tensorboard.SummaryWriter`, while the trainer's default writer is `tensorboardX.SummaryWriter`.
- `WandbSummaryWriter.step_offset` changes only logged step numbers; schedules, checkpoints, and evaluation cadence still use trainer-local steps.

`pimm/utils/timer.py` provides `Timer.reset()`, `pause()`, `resume()`, `is_paused()`, `seconds()`, and `avg_seconds()`.
It excludes paused time and raises `ValueError` on double-pause or resume-while-running.
`IterationTimer` relies on this behavior for data and batch timing.

## Optimizers And Schedulers

`pimm/utils/optimizer.py` defines:

- `OPTIMIZERS = Registry("optimizers")`
- registered names `SGD`, `Adam`, and `AdamW`
- `build_optimizer(cfg, model, param_dicts=None)`

`build_optimizer()` mutates `cfg` by setting `cfg.params`.
Without `param_dicts`, it uses `model.parameters()`.
With `param_dicts`, it builds a default parameter group plus one group per keyword rule.
Each rule may specify `keyword`, `lr`, `momentum`, and `weight_decay`; other keys are ignored, and the first keyword contained in the parameter name wins.
The helper logs the first parameter name in each group through the root logger, then builds the optimizer from `OPTIMIZERS`.

Gotchas:

- The config object is mutated in place and contains live parameter references after construction.
  `build_optimizer` replaces `cfg.params` on the next build; copy config data when independent callers should not share mutations.
- Keyword grouping depends on substring matching and rule order.
- Empty parameter groups are allowed and logged.
- The runtime bases' comment shows `lr_scale` in a `param_dicts` entry, but `build_optimizer` does not read it; give an absolute `lr`.
- `OneCycleLR` with a list `max_lr` needs one entry per parameter group, the default group first.

`pimm/utils/scheduler.py` defines:

- `SCHEDULERS = Registry("schedulers")`
- registered wrappers: `MultiStepLR`, `MultiStepWithWarmupLR`, `PolyLR`, `ExpLR`, `CosineAnnealingLR`, and `OneCycleLR`
- scalar `CosineScheduler`
- `resolve_iters(value, total_steps)`: a value above 1 is a step count, otherwise a fraction of `total_steps`
- `reference_total_steps(cfg)`: `schedule_reference_steps` when set, otherwise `cfg.scheduler.total_steps`; used by `WeightDecayScheduler`
- `build_scheduler(cfg, optimizer)`

Trainer integration:

- `Trainer.build_scheduler()` sets `cfg.scheduler.total_steps` to `schedule_total_steps` when configured, otherwise to `trainer._iters_per_epoch() * cfg.epoch`, and raises when the run is longer than `schedule_total_steps`.
  Map-style loaders use `len(train_loader)`, which counts optimizer steps under gradient accumulation; iterable loaders use `cfg.iters_per_epoch` or `dataset.num_samples() // world_size // batch_size_per_gpu // gradient_accumulation_steps`.
  See [training-engine.md](training-engine.md) for rank and worker sharding requirements.
- `GRPOTrainer.build_scheduler()` sets total steps to `len(train_loader) * epoch * policy_updates_per_rollout`.
- With AMP, the trainer steps the scheduler only when the gradient scaler did not skip the optimizer step.
- `build_scheduler()` mutates `cfg` by attaching `cfg.optimizer = optimizer` before registry construction.

Scheduler semantics:

- `MultiStepLR` expects milestone rates, not absolute steps; each milestone is converted with `int(rate * total_steps)`.
- `MultiStepWithWarmupLR` also treats milestones and `warmup_rate` as fractions of `total_steps`.
- `PolyLR`, `ExpLR`, and `CosineAnnealingLR` are step-count schedulers over `total_steps`.
- `OneCycleLR` exposes PyTorch's one-cycle arguments; a `pct_start` above 1 is read as a warmup step count.
- `CosineScheduler` is not a PyTorch LR scheduler; it returns scalar values via `step()` or indexing, with optional warmup and freeze tails.

Gotchas:

- As with optimizers, scheduler config mutation means config objects should not be reused casually across independent builds.
- `CosineScheduler` computes a NumPy array of length `total_iters`; make sure `warmup_iters + freeze_iters <= total_iters`.

## Checkpoint Loading And Model Export

Use [models-and-loading.md](models-and-loading.md) for supported export arguments, on-disk filenames, config precedence, partial warm starts, and Hub caching.
`pimm/export/checkpoint.py` provides state-dict extraction, prefix filtering, key remapping, and loading into an existing model.
`pimm/export/api.py` constructs, exports, or lists models through `from_pretrained`, `save_pretrained`, `push_to_hub`, and `list_models`.
Import these APIs from `pimm.export`; `pimm.from_pretrained`, `pimm.save_pretrained`, `pimm.push_to_hub`, and `pimm.list_models` are also available and import the export stack lazily.

Checkpoint compatibility details:

- `load_state_dict_from_checkpoint` accepts raw state dicts, `state_dict` wrappers, `model` wrappers, nested `model["state_dict"]`, and safetensors files.
  It strips the leading `module.` and `_orig_mod.` prefixes with `clean_state_dict` before returning.
- `remap_state_dict_keys` tries exact matches first, then the first matching prefix in mapping order.
  `load_pretrained` keeps unmapped keys; `from_pretrained` drops them when `key_mapping` is provided unless `keep_unmapped_keys=True`.
- `load_pretrained(..., strict=False)` returns PyTorch's incompatible-key result and logs the first missing or unexpected entries.
  It does not remove shape mismatches automatically, and it returns `None` without loading when `prefix` matches no key.
- `load_checkpoint_metadata` returns an empty dictionary for safetensors.
- `from_pretrained(..., attention_backend="torch")` selects PyTorch attention before construction, for GPUs where FlashAttention cannot run.

`pimm/utils/checkpoints.py` owns the trainer side: payload construction, `atomic_torch_save` (temporary file, `fsync`, one `.prev` backup), split and DCP saves, retention pruning, and `CheckpointManager`.
It also resolves `hf://<repo_id>[@<revision>][/<file>]` weight references, downloading into the Hugging Face cache, which `configure_hf_cache()` points at `$MODEL_DIR/hub` unless `HF_HUB_CACHE` or `HF_HOME` is already set.
Trainer payloads, atomic saving, and resume state are documented in [hooks-and-checkpointing.md](hooks-and-checkpointing.md).

## Paths, Cache, Environment, Metrics, And Visualization

`pimm/utils/path.py` keeps filesystem helpers small and explicit:

- `check_file_exist(filename, msg_tmpl=...)`: raise `FileNotFoundError`.
- `scandir(dir_path, suffix=None, recursive=False, case_sensitive=True)`: generator of non-hidden relative file paths.
- `find_vcs_root(path, markers=(".git",))`: climb parents until a marker is found.
- Checkpoint-path helpers: `checkpoint_success_file()`, `is_complete_dcp_checkpoint()`, `split_checkpoint_weight_file()`, `split_checkpoint_trainer_dir()`, `is_complete_split_checkpoint()`, `resolve_model_weight_file()`, and `latest_complete_checkpoint()`.
- `python -m pimm.utils.path latest-checkpoint <model-dir>` prints the newest complete checkpoint; `scripts/train.sh` uses it to resume.

`pimm/utils/cache.py` exposes:

- `shared_array(name, var=None)`: create or attach to a `SharedArray` object under `shm://{name}` and `/dev/shm/{name}`.
- `shared_dict(name, var=None)`: store or read only NumPy-array values from a dict, with keys recorded in a `ShareableList`.

Gotchas:

- `SharedArray` is not a pimm dependency, and `shared_array()` uses it without checking that the import succeeded.
- `shared_dict()` asserts that cache names do not contain `.`, because `.` is used as a key separator.
- Only `np.ndarray` values are cached; other dictionary entries are dropped.
- Shared arrays are marked read-only when created and copied when read without `var`.
- These helpers assume `/dev/shm`-style shared memory and may not work in restricted containers without that mount.

`pimm/utils/env.py` exposes `get_random_seed()` and `set_seed(seed=None, deterministic=False)`.
`set_seed()` seeds Python, NumPy, Torch CPU/CUDA, disables cuDNN benchmark, enables deterministic cuDNN behavior, and sets `PYTHONHASHSEED`.
With `deterministic=True` it also sets `CUBLAS_WORKSPACE_CONFIG`, disables TF32, and enables `torch.use_deterministic_algorithms`.
`default_setup()` offsets the seed by `rank * num_worker_per_gpu`, while dataloader workers call the same helper through `worker_init_fn()` in `pimm/engines/_train_utils.py` with `num_workers * rank + worker_id + seed`.

`pimm/utils/misc.py` includes:

- `AverageMeter`: current value, sum, count, and average.
- `intersection_and_union(output, target, K, ignore_index=-1)`: NumPy segmentation intersection/union/target histograms.
- `intersection_and_union_gpu(output, target, k, ignore_index=-1)`: Torch version using `torch.histc`.
- `is_seq_of(seq, expected_type, seq_type=None)`: sequence-type predicate.
- `import_modules_from_strings(imports, allow_failed_imports=False)`.
- `DummyClass`: empty placeholder.

Gotchas:

- `intersection_and_union_gpu()` writes `ignore_index` into the caller's `output` tensor wherever the target is ignored.
  Clone first if the original tensor is still needed.

`pimm/utils/visualization.py` contains Open3D helpers:

- `to_numpy(x)`: detach/cpu-convert tensors and assert NumPy arrays.
- `get_point_cloud()`, `get_line_set()`: construct and optionally display Open3D geometries.
- `save_point_cloud()`, `save_bounding_boxes()`, `save_lines()`: write `.ply`-style geometry outputs.

Gotchas:

- `open3d` is not a pimm dependency, and the helper functions assume `o3d` imported.
- `save_point_cloud()` calls `os.makedirs(os.path.dirname(file_path), exist_ok=True)`, which fails for a bare filename with no directory component.

## Ergonomic Role In The Library

The utility layer lets most library code stay declarative:

- Config files name components by `type`; registries turn those into concrete trainers, testers, models, datasets, hooks, optimizers, and schedulers.
- Entry points parse configs once, save resolved artifacts, initialize distributed state, and let trainers use rank and device abstractions instead of raw environment variables.
- Trainers keep the hot loop compact by delegating device movement, DDP/FSDP2 wrapping, optimizer and scheduler construction, timing, scalar storage, and writer selection.
- Checkpoint load and export utilities make model reuse independent of the training checkpoint hooks, while still understanding trainer-style checkpoint shapes.
- Path, cache, seed, and metric helpers reduce repeated boilerplate in datasets, hooks, and evaluation scripts.

When adding new utility APIs, prefer this existing style: small functions, config-compatible constructor arguments, explicit optional dependency failures, rank-aware logging, and no hidden mutation unless the current builders already establish that convention.
