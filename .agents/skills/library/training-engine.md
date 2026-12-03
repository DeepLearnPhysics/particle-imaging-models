# Training Engine

This page describes the current pimm training engine as library code.
It is centered on `pimm/engines/train.py`, with setup helpers in `pimm/engines/defaults.py`, resume state in `pimm/engines/_train_utils.py`, stateful data helpers in `pimm/datasets/stateful.py`, distributed wrappers in `pimm/distributed/`, and rank/process helpers in `pimm/utils/comm.py`.

The checkpointable sampler and dataloader state helpers live in `pimm/datasets/stateful.py` and are exported through `pimm.datasets`.
`Trainer._build_stateful_train_loader()` in `pimm/engines/train.py` shares loader construction across the default, instance, and image trainers.
It supplies `StatefulRandomSampler` for map-style datasets and lets iterable datasets own their sharding.

Navigate to [lifecycle](#lifecycle), [step execution](#step-execution), [dataloaders](#dataloader-construction), [resume](#stateful-resume-semantics), or [distributed setup](#distributed-setup) for the relevant contract.

## Entry Points

The native training entry point is `pimm/train.py`, which `scripts/train.sh` starts under `torch.distributed.run` (see [launching.md](launching.md)).

1. Parse CLI arguments with `default_argument_parser()`.
2. Load the Python config with `default_config_parser(..., save_artifacts=False)`.
3. Call `configure_training(cfg)` from `pimm/engines/_execution.py`; it is a no-op unless the job runs under exex (`PIMM_USE_EXEX=1`).
4. Start the structured logger from `cfg.structured_logging`.
5. Initialize process groups with `comm.setup_distributed()`.
6. Adopt rank 0's `cfg.seed` on every rank, then let rank 0 write the config artifacts.
7. Normalize world-size-dependent config with `default_setup(cfg)`.
8. Build the trainer from `TRAINERS` using `cfg.train.type` and call `trainer.train()`.
9. Tear down the process group with `comm.cleanup_distributed()`.

`default_config_parser()` applies hook overrides as well as plain config overrides.
Configs may define a `hooks_override` mapping keyed by hook type, and CLI options of the form `hooks.HookType.param=value` update matching hook configs after the main config merge.
It also resolves `wandb_history_resolved` when `use_wandb` is set, draws a random seed when `seed` is `None`, records `PIMM_LAUNCH_COMMAND` as `cfg.launch_command`, and creates `<save_path>/model`.
The artifacts written in step 6 are `config.py`, `resolved_config.json`, `model_config.json`, and `run_metadata.json` in `cfg.save_path`.
They are not rewritten when `cfg.resume` is true, except in exex-managed jobs.

`default_setup()` is the last config normalization step before trainer construction.
It sets the process attention backend from `cfg.attention_backend` (`"flash"` by default, `"torch"` for PyTorch attention) and derives per-rank values from global config:

- `num_worker_per_gpu = num_worker // world_size`, with `num_worker` defaulting to the CPU count when it is `None`
- `batch_size_per_gpu = batch_size // world_size`
- `batch_size_val_per_gpu = batch_size_val // world_size`, or `1` when unset
- `batch_size_test_per_gpu = batch_size_test // world_size`, or `1` when unset

The configured global batch sizes must be divisible by the world size.
Validation and test batch sizes are checked only when they are not `None`.
The setup also seeds the process with `cfg.seed + rank * cfg.num_worker_per_gpu`, using `cfg.deterministic` when requested.

## Trainer Construction

`TRAINERS` is the registry in `pimm/engines/train.py`.
The default config uses `train = dict(type="DefaultTrainer")`, which resolves to the `Trainer` class.
Additional registered trainer classes in the same file are:

- `GRPOTrainer`, for rollout-based policy optimization.
- `MultiDatasetTrainer`, which builds its train loader with `pointcept.datasets.MultiDatasetDataloader`; `pointcept` is not a pimm dependency.
- `InsegTrainer`, which uses `inseg_collate_fn` for training and validation.
- `ImageClassTrainer`, which uses PyTorch's `default_collate` for dense image batches.

`TrainerBase` defines the common lifecycle state:

- `epoch`, `start_epoch`, and `start_iter` for epoch and mid-epoch resume.
- `max_epoch`, the absolute training horizon.
- `global_step` and `samples_seen` for logging and checkpoint accounting.
- `train_state`, a `TrainState` snapshot of checkpointable progress.
- `best_metric_value`, initialized to negative infinity.
- `comm_info`, a mutable per-step exchange area used by hooks, evaluators, and logging.
- `hooks`, each attached to the trainer through a weak reference.

`Trainer.__init__()` builds the runtime in this order:

1. Read the `trace_hooks` and `batch_stats_every` tracing options.
2. Create a `ParallelContext` with `create_parallel_context(cfg)`.
3. Set `max_epoch = cfg.epoch`; resume uses this as an absolute horizon, so raising `epoch` extends a finished run.
4. Open `train.log` in append mode for resume, write mode otherwise.
5. Build and wrap the model with `build_model()`.
6. Build the train dataloader and, when `gradient_accumulation_steps > 1`, wrap it in `GradientAccumulationLoader`.
7. Build validation and test dataloaders.
8. Build optimizer, scheduler, and AMP scaler.
9. Register hooks from `cfg.hooks`.
10. Let hooks run `modify_config(cfg)`.
11. Build the writer on the main process.

The writer is a `WandbSummaryWriter` when `use_wandb` is true, a `tensorboardX` `SummaryWriter` when the `tensorboard` extra is installed, and `None` otherwise.
W&B options come from `wandb_project`, `wandb_run_name`, `wandb_entity`, `wandb_group`, `wandb_job_type`, `wandb_tags`, `wandb_run_id`, `wandb_resume`, `wandb_resume_from`, and `wandb_fork_from`, and `cfg.launch_command` becomes the run notes.
`resolve_wandb_history()` in `pimm/engines/defaults.py` picks `new`, `append`, or `fork` from `wandb_history`, then `PIMM_WANDB_HISTORY`, then the legacy `wandb_fresh_run_on_resume`/`wandb_fork_run_on_resume` flags, defaulting to `new`.
W&B rewind is unsupported and raises.

## Lifecycle

`Trainer.train()` is the concrete training loop.
It wraps the whole run in `EventStorage`, `ExceptionWriter`, and optionally `torch.autograd.detect_anomaly()` when `cfg.detect_anomaly` is true.

The callback order is:

1. `before_train()`
2. Align `storage.iter` and the writer step with the restored global step.
3. If restored progress already reaches `max_epoch`, log, synchronize, close the writer, and return without running `after_train()`.
4. For each epoch from `start_epoch` to `max_epoch - 1`:
   - set the train dataloader epoch, keeping a restored position on a mid-epoch resume
   - set `comm_info["epoch"]` and `comm_info["iter_per_epoch"]`
   - call `model.train()`
   - build `data_iterator = iter(train_loader)`
   - set structured trace context to the first intended step
   - `before_epoch()`
   - for each iteration from `start_iter` to `iter_per_epoch - 1`:
     - set `comm_info["iter"]` and the trace step
     - time `next(data_iterator)` as `data_fetch`, ending the epoch early if the loader is exhausted
     - write `comm_info["input_dict"]` (the first micro-batch under gradient accumulation)
     - `before_step()`, which first commits the previous step's writer row
     - `run_step()`, including `after_backward()` before clipping and optimization
     - `_record_step_state()`
     - `after_step()`
     - return early if a pause was requested
   - clear `start_iter`
   - `after_epoch()`, then return early if a pause was requested
5. `after_train()`

`before_train()` sets `torch.set_float32_matmul_precision()` when `cfg.matmul_precision` is configured, then calls each hook's `before_train()`.
The default hook list in `configs/_base_/default_runtime.py` starts with `CheckpointLoader`, so checkpoint loading and resume bookkeeping happen before the epoch loop starts.

`_record_step_state()` runs after `run_step()` returns and before `after_step()` hooks.
It counts consumed batches even when AMP overflow skips an optimizer update.
This ordering matters: checkpoint hooks save the position after the just-completed batch, not the position before it.
The method updates:

- `global_step = epoch * iter_per_epoch + iter_in_epoch`
- `samples_seen += local_batch * world_size * accumulated_batches`
- `train_state = TrainState.from_trainer(self)`

For point-style batches, `local_batch` is inferred from `len(input_dict["offset"])`.
Otherwise it falls back to `cfg.batch_size_per_gpu`.

`after_epoch()` calls hooks, commits the writer row, resets event histories, and empties the CUDA cache when `cfg.empty_cache_per_epoch` is true.
`after_train()` synchronizes all ranks, calls hooks, and closes the writer on the main process.

The explicit iterator is resume-critical: `StatefulDataLoader` restores its own cursor, so the Python loop labels the remaining positions with `start_iter` but must not skip those batches a second time.
Reconstructing a mid-epoch iterator runs inside `torch.random.fork_rng(devices=[])` to preserve the restored CPU RNG, because DataLoader otherwise draws a second worker seed.
Fresh and new-epoch iterator construction keeps its normal RNG behavior.

### Cooperative Pause

`TrainerBase.request_pause()` asks the loop to return at the next step or epoch boundary; all ranks must request it together.
`Trainer.train()` checks `pause_requested` after `after_step()` and after `after_epoch()`, then synchronizes workers and closes the writer, skipping the remaining epoch and `after_train()` callbacks.
The requesting hook owns checkpointing; the pause itself saves nothing and does not change the horizon or scheduler.
`tests/unit/test_training_pause.py` covers this path.

For exex jobs, `configure_training()` points `save_path` at the attempt's output directory, resumes from the previous attempt's newest complete checkpoint, and appends an internal `_ExecutionCheckpoint` hook.
That hook saves complete state before it requests a pause, and it saves at the final epoch end.
The non-exex launch paths do not install it.

## Structured Tracing

`pimm/train.py` initializes the opt-in logger in `pimm/observability/structured_logger/` before distributed setup.
The `structured_logging` dict in `configs/_base_/default_runtime.py` holds `enabled`, `trace_hooks`, `batch_stats_every`, `max_file_size_mb`, and `backup_count`.
When enabled, each process writes rotating JSONL files under `<save_path>/structured_logs/`, which `pimm trace summarize` and `pimm trace export` read.
The trainer records build phases, data fetch, hook phases, forward, backward, optimizer work, checkpoint save and load, and GRPO phases.

`sl.set_step()` runs before the data fetch, so a worker stuck in the loader leaves an open `data_fetch` span for the intended absolute step.
Relative steps count from one in each process attempt; absolute step, epoch, and iteration follow checkpoint state.
`trace_hooks=True` adds per-hook spans, and `batch_stats_every=N` records rank-local sample and point counts every N steps.

Instrumentation belongs on the trainer's main-process `data_fetch` boundary, not inside dataset workers.
`docs/source/training/monitor.md` is the user guide.

## Step Execution

`Trainer.run_step()` expects each model forward pass to return an output dict with a `loss` entry.

The default step does the following:

1. Choose the autocast API based on the PyTorch version.
2. Take the micro-batches of this optimizer step: the `GradientAccumulationLoader` list, or the single batch.
3. Zero gradients.
4. For each micro-batch, move it to `parallel_context.device` with `move_batch_to_device()`, store it in `comm_info["input_dict"]`, run the forward under autocast when `cfg.enable_amp` is true, and backpropagate the loss divided by the number of micro-batches.
5. Under DDP, skip gradient synchronization with `no_sync()` for every micro-batch except the last.
6. Report the mean micro-batch loss as `output_dict["loss"]` and add `avg_pts` for point batches with `coord` and `offset`.
7. Unscale gradients when AMP is enabled.
8. Call `after_backward()` hooks with unscaled gradients, then clip to `cfg.clip_grad` (norm) and `cfg.clip_grad_value` (each element) when they are set.
9. Step the optimizer and scheduler, subject to AMP overflow handling.
10. Empty the CUDA cache when `cfg.empty_cache` is true.
11. Store the model output in `comm_info["model_output_dict"]` for hooks.

`gradient_accumulation_steps` must be a positive integer.
`GradientAccumulationLoader` in `pimm/engines/_train_utils.py` yields lists of consecutive batches, and its length counts optimizer steps, so the scheduler and checkpoint counters count optimizer steps.
The batches left over at the end of an epoch, too few for a full step, are dropped.
A trainer subclass that overrides `run_step()` raises if accumulation is requested.

AMP maps `cfg.amp_dtype` through `AMP_DTYPE`: `bfloat16` (the default), or `float16` on GPUs without bfloat16 support.
With AMP enabled, the engine uses a `GradScaler`, and the scheduler steps only when the scaler did not skip the optimizer step after an overflow.

Split backward lets a model whose loss is a sum of independent parts keep only one part's activations alive at a time.
The model sets the attribute `split_backward = True` and returns `output_dict["loss"]` as an iterator, normally a generator, of scalar part losses.
`run_step()` draws each part inside its own autocast region and backpropagates it before drawing the next; unscaling, `after_backward()`, clipping, and the optimizer step still run once, and `output_dict["loss"]` becomes the detached sum of the parts.
Under DDP, `run_step()` calls the unwrapped model under `no_sync()`, and `average_gradients()` in `pimm/distributed/distributed.py` all-reduces dense gradients once at the end, scaled by one over the world size.
`prepare_model()` wraps such a model with `static_graph=False`, and `average_gradients()` raises on sparse gradients.
The reduction runs after all part backwards, so its communication does not overlap computation.
`pimm/models/panda_v2/panda_ssl_v2m1.py` exposes this as a constructor option, and `tests/unit/test_training_split_backward.py` covers it.

`GRPOTrainer` keeps the same outer lifecycle but replaces `run_step()`.
It requires the unwrapped model to implement:

- `sample_grpo_batch(input_dict)`
- `grpo_loss_from_batch(rollout_batch, update_index=..., policy_updates_per_rollout=...)`

It samples a rollout batch once, then applies `cfg.train.policy_updates_per_rollout` optimizer updates against that cached batch.
`cfg.train.trajectory_microbatch_size` can split trajectory lists into weighted microbatches.
Scalar GRPO metrics are synchronized across ranks with mean, min, or max reductions depending on the metric name.

## Dataloader Construction

`build_train_loader()` builds `cfg.data.train` and delegates to `_build_stateful_train_loader()`.
The shared helper uses `torchdata.stateful_dataloader.StatefulDataLoader`, `worker_init_fn` seeding when `cfg.seed` is set, pinned memory, and persistent workers when `num_worker_per_gpu > 0`.
`cfg.dataloader_snapshot_every_n_steps` controls loader snapshots and defaults to `1`.
The default trainer supplies `collate_fn(mix_prob=cfg.mix_prob)`.

### Map-style datasets

Map-style datasets receive `StatefulRandomSampler` from `pimm/datasets/stateful.py`.
It shuffles with a local `torch.Generator` seeded by `seed + epoch`, pads by repeating indices or drops samples to align replicas, then gives each rank its strided slice.
Its state records type, seed, epoch, shuffle flag, position, dataset length, replica count, rank, `drop_last`, and sample counts.
Loading state rejects a different dataset length, and in strict mode a different replica count.

The sampler and loader both use `drop_last=len(train_data) > cfg.batch_size`.
Datasets at or below one global batch retain their tail; larger datasets drop incomplete batches.
`Trainer._iters_per_epoch()` returns `len(train_loader)` for this path.

### Iterable datasets

An `IterableDataset` receives no sampler and uses `drop_last=True`.
The dataset must implement shuffling and partition data across ranks and workers without unintended overlap; `set_dataloader_epoch()` calls its `set_epoch()` when it has one.
Each rank must produce enough full batches for the common epoch length.

`Trainer._iters_per_epoch()` caches the epoch length using:

1. A positive `cfg.iters_per_epoch` when supplied.
2. Otherwise, `dataset.num_samples() // world_size // batch_size_per_gpu // gradient_accumulation_steps`, where `num_samples()` reports the global sample count.

A dataset without `num_samples()` requires the explicit config value.
The trainer raises when the derived count is nonpositive and bounds its loop to the resulting count.
`Trainer.build_scheduler()` sets `cfg.scheduler.total_steps` to `cfg.schedule_total_steps` when given, otherwise to `_iters_per_epoch() * cfg.epoch`.
A fixed `schedule_total_steps` lets runs of different lengths share one LR schedule; it must be at least the run's step count or the build raises.
Exact cursor restoration also depends on the iterable dataset's state implementation; inspect it before promising exact replay for a new stream.

### Validation and specialized trainers

Validation loaders are built when `cfg.evaluate` is true; test loaders additionally require `cfg.data.test`.
In the default trainer both use `DistributedSampler` for multiple ranks, `batch_size_val_per_gpu`, zero workers, and `collate_fn`.

`InsegTrainer` supplies `inseg_collate_fn` (with `in_order=cfg.deterministic`) and `ImageClassTrainer` supplies `torch.utils.data.default_collate` through the shared stateful training helper.
Their validation loaders use the corresponding collation and `num_worker_per_gpu`.
`MultiDatasetTrainer` replaces the train loader entirely and does not use the stateful helper.

## Stateful Resume Semantics

Checkpoint semantics live in `pimm/utils/checkpoints.py`.
The hooks in `pimm/engines/hooks/checkpoint.py` (`CheckpointSaver` and `CheckpointLoader`) are a thin layer over `CheckpointManager`.
Structured checkpoints use a versioned payload (version 3) built by `build_checkpoint_payload()`.
Resume is implemented by `CheckpointManager.load_weight_and_resume()` and `resume_training_state()`.

When `cfg.resume` is false, `CheckpointLoader` loads only model weights from `cfg.weight`, which may be a file, a checkpoint directory, or an `hf://` reference.
A non-empty `weight` that does not resolve raises instead of silently training from random initialization.
When `cfg.resume` is true, it also restores training state:

- model state
- optimizer state
- scheduler state
- AMP scaler state
- trainer progress
- dataloader position
- RNG state
- best metric value

Resume requires a local checkpoint; `hf://` weights carry no trainer state and raise.
Structured trainer progress is normalized through `TrainState`.
Loading applies it with `apply_train_state_to_trainer()`, which sets `start_epoch`, `start_iter`, `global_step`, `samples_seen`, and `best_metric_value`.

If a checkpoint was saved mid-epoch and contains dataloader state, `load_dataloader_state_dict()` restores that position before training resumes.
The next epoch loop sees a mid-epoch resume and calls `set_dataloader_epoch(..., reset_position=False)`.
It labels iterations with `range(start_iter, iter_per_epoch)` while consuming the restored loader through `next(data_iterator)`.
For `StatefulDataLoader`, the loaded loader state is the source of truth for consumed samples; `start_iter` keeps logging and hook bookkeeping aligned with it.

If a checkpoint is mid-epoch but has no usable dataloader state, the manager warns, restarts the saved epoch from its first batch, and resets `start_iter` and `global_step` to that boundary.
`resume_preserve_step=True` keeps the saved step instead, with a fresh data order.
Legacy checkpoints without structured `trainer` state use older `epoch` and `iter` keys and cannot do exact mid-epoch data resume.

Strictness is controlled by `cfg.resume_strict_state`, defaulting to true.
The manager drops the saved dataloader cursor when the world size or `num_worker_per_gpu` changed, or when strict restoration is disabled, which leads to the epoch restart above.
RNG restoration still raises on a changed world size or a missing rank in strict mode.
See [hooks-and-checkpointing.md](hooks-and-checkpointing.md) for checkpoint-format and logger details.

`CheckpointManager` resolves the on-disk format from the top-level `checkpoint_format` key:

- `"standard"` (the default) writes a split checkpoint to `model/last/` on all ranks: `weights.pth` plus a `trainer.dcp/` distributed checkpoint of the remaining state.
- `"legacy"` writes a single `model_last.pth` from rank 0.
- `"dcp"` and `"torch"` are deprecated aliases for the two.

`CheckpointSaver` saves through the manager every `save_freq` steps, on evaluator steps every `evaluator_every_n_steps` steps when `cfg.evaluate` is true (`0` means once per epoch), and once in `after_train()`.
With both left at their `None` defaults it saves only in `after_train()`, so a run that must survive interruption needs `save_freq`.
On evaluator steps it reads `comm_info["current_metric_value"]` and writes `model_best.pth` (weights only in the standard format) when the metric improves; list the evaluator before the saver.
The save decision depends only on rank-consistent step counters because a standard save is collective.

### Retained Snapshots And Keep-Last-N

By default only the rolling `model/last/` is resumable; in the standard format the `iter_N.pth` files written at each `save_freq` save are weights only, while the legacy format copies the full `model_last.pth`.
`CheckpointSaver` takes these retention options, validated by `_validate_retention` in `pimm/engines/hooks/checkpoint.py`:

- `save_full_state_snapshots=True` publishes a resumable `model/step_N/` (`step_N.pth` for the legacy format) by hard-linking the just-written checkpoint with `publish_full_state_snapshot()`, falling back to a copy where hard links fail.
  Published checkpoints are replaced rather than modified in place, so the links stay valid after the next save rotates `last`.
- `snapshot_freq` is the snapshot cadence in global steps; it must be a multiple of `save_freq`, `None` snapshots at every save, and `0` disables the step cadence.
- `snapshot_on_epoch_end=True` also snapshots at each epoch's last step.
- `save_iter_checkpoints=False` skips the `iter_N.pth` family.
- `keep_last_n` makes `prune_retained_checkpoints()` delete all but the N newest entries of each family after every save, ordered by the step number in the name rather than by mtime.
  `step_*` snapshots and `iter_*.pth` files are pruned independently; `model/last/` and `model_best.pth` are never touched.

Resume from a snapshot by setting `weight` to `<exp>/model/step_N` with `resume=True`; `scripts/train.sh -r true` always picks `last`, `last.prev`, or `model_last.pth`.
Tests: `tests/unit/test_checkpoint_retention.py`.

Saves are published atomically.
For the legacy format, `atomic_torch_save()` writes `filename.tmp`, fsyncs, rotates an existing checkpoint to `filename.prev`, then replaces the target.
For the standard format, `save_split_checkpoint()` builds a `.tmp` directory, rotates the old directory to `.prev`, replaces the target, and removes `.prev`.

## TrainState And RNG State

`TrainState` is the resume schema in `pimm/engines/_train_utils.py`.
It records:

- `schema_version`
- `epoch`
- `iter_in_epoch`
- `global_step`
- `samples_seen`
- `world_size`
- `batch_size_per_rank`
- `grad_accum_step`
- `best_metric_value`
- `rng_state`
- `sampler_state`
- `dataloader_state`
- `extra_state`

The `iteration` property is a compatibility alias for `iter_in_epoch`, and `load_state_dict()` accepts older `iteration` or `iter` keys.

`TrainState.from_trainer()` records the next batch position, not the current batch index.
If the just-completed batch was the last batch in an epoch, it stores the next epoch and `iter_in_epoch = 0`.
This is what makes a checkpoint saved after a step resume after that step.

RNG helpers cover Python, NumPy, CPU Torch, and all CUDA RNG states:

- `capture_rng_state()`
- `restore_rng_state()`
- `capture_distributed_rng_state()`
- `restore_distributed_rng_state()`

Distributed capture gathers every rank's local RNG state into `{"world_size": ..., "states": [...]}`.
Distributed restore selects the current rank's saved state.
With strict restore enabled, a changed world size or missing rank state raises an error; without it, ranks that have no saved state keep their own streams.

## Distributed Setup

`pimm/utils/comm.py` owns process-group setup and small collective helpers.

`setup_distributed()` supports two launch environments:

- `torchrun`-style environment variables: `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `LOCAL_WORLD_SIZE`, and optionally `GROUP_RANK`; these take precedence.
- Slurm environment variables: `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NTASKS`, `SLURM_NNODES`, `SLURM_NODEID`, and the tasks-per-node variants.

If neither environment is present, setup logs that no distributed environment was found and returns without initializing a process group.

When distributed variables are present, setup requires a CUDA device and raises without one.
It selects the CUDA device from the local rank modulo the visible device count, fills `MASTER_ADDR` from the first host in the Slurm nodelist (or `127.0.0.1`) when unset, resolves it to IPv4, fills `MASTER_PORT` from the Slurm job id (or `29500`) when unset, and initializes an NCCL process group.

After global initialization, setup builds one process group per node and stores the current node's group in `_LOCAL_PROCESS_GROUP`.
`get_local_rank()` and `get_local_size()` depend on that local group.
Generic helpers such as `get_world_size()`, `get_rank()`, `is_main_process()`, and `synchronize()` fall back to single-process behavior when distributed is unavailable or uninitialized.

Object collectives use a cached Gloo group when the global backend is NCCL:

- `all_gather(data)` gathers arbitrary picklable objects from all ranks.
- `gather(data, dst=0)` gathers arbitrary picklable objects to one rank.
- `shared_random_seed()` samples one NumPy integer and shares rank 0's value.
- `reduce_dict(input_dict, average=True)` reduces scalar CUDA tensors to rank 0.

`reduce_scalar_outputs_for_logging()` all-reduces a model's scalar outputs for logging, summing count-like keys and averaging the rest while skipping `loss`.
`cleanup_distributed()` synchronizes and destroys the process group.

## DDP/FSDP-Facing Structure

`pimm/distributed/distributed.py` isolates the trainer from direct parallel wrapper details.

`ParallelContext` contains:

- `rank`
- `world_size`
- `local_rank`
- `device`
- `process_group`
- `local_group`
- `strategy`
- `device_mesh`

`create_parallel_context(cfg)` reads the `cfg.parallel` block and defaults the strategy to `"ddp"`.
It uses `comm` for rank, world size, and local rank, chooses a CUDA device (or CPU without CUDA), and sets `process_group` to the world group when distributed is initialized; `local_group` and `device_mesh` stay `None`.
The resulting context is stored on the trainer and reused by model wrapping, autocast, and batch movement.

`prepare_model(model, cfg, context)` handles the strategy:

- If `cfg.sync_bn` is true, world size is greater than one, and the device is CUDA, convert the model with `nn.SyncBatchNorm.convert_sync_batchnorm()`.
- If strategy is `"none"` or world size is one, move the model to `context.device` with no wrapper.
- If strategy is `"ddp"`, move the model to the device and wrap it with `DistributedDataParallel`.
- If strategy is `"fsdp2"`, apply composable PyTorch FSDP2 sharding.

DDP uses `broadcast_buffers=False` and `find_unused_parameters` from the top-level config.
On CUDA it also sets `device_ids` and `output_device` to the context device index.
It passes `static_graph=True` unless the model sets `split_backward`.
A static graph needs every rank to use the same parameters on every step, and `find_unused_parameters` does not relax that.
A loss that skips a head for some inputs (an event with no instances) fails DDP with "Expected to have finished reduction in the prior iteration" once a rank's whole per-GPU batch takes the skip.
Keep the head in the graph with a zero-weight term, as the losses in `pimm/models/losses/instance.py` do with `* 0.0` terms.
`TORCH_DISTRIBUTED_DEBUG=DETAIL` on a two-GPU run names the parameters that got no gradient.

FSDP2 uses `torch.distributed._composable.fsdp.fully_shard()` and `init_device_mesh("cuda", (world_size,), mesh_dim_names=("fsdp",))`.
If `cfg.parallel.wrap_classes` is set, submodules whose class names match are sharded first, then the root model is sharded.
This path requires CUDA and PyTorch FSDP2 support, and `docs/source/training/scale.md` calls it experimental.

`unwrap_model()` hides wrapper differences for trainer code that needs the underlying implementation.
`run_step()` and `GRPOTrainer` use it before reading model attributes or calling model-specific methods.

## AMP And Device Movement

Device movement is recursive and structural.
`move_batch_to_device()` moves tensors inside dicts, lists, and tuples to `parallel_context.device` with `non_blocking=True`; non-tensor objects are left unchanged.
This keeps datasets and collators CPU-side while making the trainer responsible for device transfer.

The default trainer uses autocast around the model forward and around drawing each split-backward part.
Backward, unscale, clipping, optimizer step, scaler update, and scheduler step happen outside the autocast context.
The configured `amp_dtype` must be a key of `AMP_DTYPE` (`bfloat16` or `float16`).

The scaler is built only when `cfg.enable_amp` is true.
For PyTorch 2.4 and newer, the engine uses `torch.amp.GradScaler(device="cuda")`; older versions use `torch.cuda.amp.GradScaler`.

## Extension Points

Use the existing registry and hook boundaries before adding new control flow.

Trainer extensions:

- Register a trainer in `TRAINERS` and select it with `cfg.train.type`.
- Override `build_train_loader()`, `build_val_loader()`, or `build_test_loader()` for modality-specific collation or sampling.
- Override `run_step()` for a different optimization algorithm while keeping the lifecycle, hooks, logging, checkpoint state, and distributed wrapper; such a trainer cannot use `gradient_accumulation_steps`.
- Override `build_scheduler()` if one dataloader batch implies multiple optimizer updates, as `GRPOTrainer` does.

Hook extensions:

- Register hooks with `HOOKS`.
- Use `modify_config(cfg)` for late config edits that must happen after all hooks are constructed but before the writer is built.
- Use `before_train()` for checkpoint loading or setup.
- Use `after_backward()` for inspecting or changing unscaled gradients before clipping and optimization.
- Use `before_step()` and `after_step()` for timers, logging, checkpointing, and periodic evaluation.
- Use `comm_info` to exchange per-step data.
  Common keys are `epoch`, `iter`, `iter_per_epoch`, `input_dict`, `model_output_dict`, `current_metric_value`, and `current_metric_name`.
- Every rank runs every hook; guard rank-0-only side effects with `comm.is_main_process()` and keep collectives identical across ranks.

Model extensions:

- Standard models should accept the moved batch dict and return an output dict with `loss`.
- A model must inherit `HookBase` for `ModelHook` to forward lifecycle callbacks, including `after_backward`.
  `PointModel` in `pimm/models/modules.py` already combines `PointModule` and `HookBase`.
  Defining matching method names without that inheritance produces a no-op bridge.
  `ModelHook` unwraps DDP when needed and does not forward `modify_config`.
- A model whose loss splits into independent parts can set `split_backward` as described in [step execution](#step-execution).
- GRPO-capable models must implement `sample_grpo_batch()` and `grpo_loss_from_batch()`.

Dataset extensions:

- Map-style and iterable datasets use the shared stateful loader helper.
- Iterable datasets own rank/worker sharding and must provide `num_samples()` or a config with `iters_per_epoch`.
- New stateful samplers should expose `state_dict()`, `load_state_dict()`, and preferably `set_epoch(epoch, reset_position=...)`.
- Collators should return nested tensor containers that `move_batch_to_device()` can traverse.

Distributed extensions:

- Add new wrapper strategies in `prepare_model()` and carry their shared metadata in `ParallelContext`.
- Preserve `unwrap_model()` behavior for trainer code that needs implementation methods.
- For any state that differs by rank, use a rank-indexed state container and enforce world-size compatibility unless there is an explicit remapping rule.
