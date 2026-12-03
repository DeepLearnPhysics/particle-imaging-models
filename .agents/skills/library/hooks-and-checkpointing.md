# Hooks And Checkpointing

This page documents the training hook stack in `pimm/engines/hooks` and the checkpoint payloads produced by the trainer.
The main sources are `pimm/utils/checkpoints.py`, the checkpoint and runtime hook modules, and the `eval/` evaluator subtree.

Navigate to [lifecycle](#hook-lifecycle), [payload](#checkpoint-payload-format), [saving](#saving-checkpoints), [resume](#loading-and-resume), [evaluators](#evaluator-hooks), or [adding a hook](#adding-a-hook).

## Source Map

- `pimm/engines/hooks/default.py`: `HookBase` lifecycle, `ModelHook`, and the helpers `unsharded_val_loader` and `get_writer_step`.
- `pimm/engines/hooks/builder.py`: `HOOKS` registry and `build_hooks`.
- `pimm/engines/hooks/checkpoint.py`: `CheckpointSaver` and `CheckpointLoader`, which delegate all save/load semantics to `CheckpointManager`.
  `EarlyStopping(patience, min_delta)` there ends training once the evaluator's selection metric stops improving; place it after the evaluator.
- `pimm/utils/checkpoints.py`: `CheckpointManager` plus the payload and IO primitives - `build_checkpoint_payload`, `atomic_torch_save`, `save_model_weights_file`, `save_dcp_checkpoint`, `save_split_checkpoint`, `publish_full_state_snapshot`, `prune_retained_checkpoints`, the `load_*` helpers, and the `hf://` resolvers.
- `pimm/utils/path.py`: checkpoint-completeness helpers and `latest_complete_checkpoint`, also runnable as `python -m pimm.utils.path latest-checkpoint <model_dir>`.
- `pimm/engines/hooks/logging.py`: `WandbNamer`, `IterationTimer`, and `InformationWriter`.
- `pimm/engines/hooks/diagnostics.py`: `GradientNormLogger`, `LogitEntropyLogger`, `PrototypeUsageLogger`, `FeatureStdMonitor`, `ParameterCounter`, `DtypeOverrider`, `AttentionMaskAnnealingHook`, and `SimulateCrash`.
- `pimm/engines/hooks/profiling.py`: `RuntimeProfiler`.
- `pimm/engines/hooks/resources.py`: `ResourceUtilizationLogger` and `GarbageHandler`.
- `pimm/engines/hooks/optimizer.py`: `WeightDecayExclusion` and `WeightDecayScheduler`.
- `pimm/engines/hooks/export.py`: `PushToHub`.
- `pimm/engines/hooks/eval/`: validation hooks.
  Top-level `final.py`, `semantic.py`, `instance.py`, `rings.py`, `events.py`, and `synthetic.py`; the `eval/probes/` subtree holds frozen-feature and pretraining evaluators (`points.py`, `events.py`, `wc.py`, `mae.py`).
- `pimm/engines/metrics/`: metric helpers shared by evaluators and testers (semantic segmentation, instance matching, FM4NPP ARI, panoptic rows).
- `pimm/engines/_execution.py`: the opt-in exex continuation hook.
- Tests: `tests/unit/test_checkpoint_retention.py`, `tests/unit/test_checkpoint_best_metric.py`, `tests/unit/test_training_pause.py`, `tests/unit/test_execution_checkpoint.py`, `tests/unit/test_rank_zero_evaluation.py`, `tests/unit/test_point_classification_metrics.py`, `tests/unit/test_instance_segmentation_joint_selection.py`, and `tests/unit/test_ring_panoptic_evaluator.py`.

## Hook Lifecycle

Hooks are configured as dictionaries in `cfg.hooks`:

```python
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator", every_n_steps=1000),
    dict(type="CheckpointSaver", save_freq=1000, evaluator_every_n_steps=1000),
    dict(type="FinalEvaluator", test_last=False),
]
```

`TrainerBase.register_hooks()` builds each dictionary through the `HOOKS` registry, asserts that it is a `HookBase`, and stores a weak proxy to the trainer on `hook.trainer`.
Hook order is the config order, and that order matters.
For example, evaluator hooks need to run before a saver hook when the saver should see `trainer.comm_info["current_metric_value"]`.

The lifecycle methods are:

- `modify_config(cfg)`: called after hook registration and before writer construction.
  `WandbNamer` uses this to derive `wandb_run_name`.
- `before_train()`: called before the first epoch.
  `CheckpointLoader` loads weights and resume state here.
- `before_epoch()` and `after_epoch()`: wrap each epoch.
- `before_step()` and `after_step()`: wrap each training step.
- `after_backward()`: runs after AMP unscaling and before gradient clipping or the optimizer update.
- `after_train()`: called after a distributed synchronization.
  The main process closes the writer after hooks finish.

The default trainer records checkpointable step state (`Trainer._record_step_state`) before `after_step()`.
That means a saver hook in `after_step()` sees the next resume position for the just-completed step.
Hooks with internal step counters should initialize from `trainer.global_step` in `before_train()` after `CheckpointLoader` has restored it.
Place `CheckpointLoader` before those hooks in the config.

`ModelHook` forwards callbacks only to models that inherit `HookBase`.
`PointModel` supplies that inheritance alongside `PointModule`.
Matching method names alone do not qualify: the bridge substitutes a no-op `HookBase` for other models.
It unwraps DDP when needed, assigns the trainer reference, and forwards `before_train`, `before_epoch`, `before_step`, `after_backward`, `after_step`, `after_epoch`, and `after_train`.
It does not forward `modify_config`.

## Checkpoint Payload Format

The current structured checkpoint schema is version 3:

```python
{
    "schema": "pimm.trainer_checkpoint",
    "version": 3,
    "checkpoint_version": 3,
    "model": {"state_dict": ...},
    "optimizer": {"state_dict": ..., "class": ..., "format": ...},
    "scheduler": {"state_dict": ..., "class": ..., "total_steps": ...},
    "scaler": {"enabled": ..., "state_dict": ...},
    "dataloader": {
        "backend": ...,
        "state": ...,
        "world_size": ...,
        "batch_size_per_rank": ...,
        "num_workers": ...,
        "drop_last": ...,
    },
    "rng": {"world_size": ..., "state": ...},
    "trainer": {
        "epoch": ...,
        "iter_in_epoch": ...,
        "global_step": ...,
        "samples_seen": ...,
        "best_metric_value": ...,
    },
    "logger": ...,
    "distributed": {"world_size": ..., "backend": ..., "rank_order": ...},
}
```

The v3 payload does not write legacy flat keys like `state_dict`, `epoch`, `iter`, `best_metric_value`, `train_state`, or `rng_state` at the top level.
`build_checkpoint_payload()` defines the current write schema; optimizer state is captured with `torch.distributed.checkpoint.state_dict.get_optimizer_state_dict`.

The helpers in `pimm/utils/checkpoints.py` are the compatibility boundary:

- `checkpoint_model_state_dict()` reads `checkpoint["model"]["state_dict"]` or legacy `checkpoint["state_dict"]`.
- `checkpoint_optimizer_state_dict()`, `checkpoint_scheduler_state_dict()`, and `checkpoint_scaler_state_dict()` read nested state dictionaries when present.
- `checkpoint_dataloader_state()` and `checkpoint_rng_state()` support both the v3 nested namespaces and older flat `dataloader` / `rng_state` keys.
- `checkpoint_train_state()` converts the v3 `trainer` block into a `TrainState`.
  It also supports older `train_state` payloads.

The trainer-side state is defined in `pimm/engines/_train_utils.py`.
`TrainState.from_trainer()` stores the resume point after the current step: `epoch` and `iter_in_epoch` represent where the next iterator should start, rolling to the next epoch after the last step.
A checkpoint after the first step has `iter_in_epoch == 1`; treat that as a valid saved cursor.

## Saving Checkpoints

`CheckpointSaver` delegates to `CheckpointManager.save_epoch_checkpoint()`, which builds the payload with `distributed_rng=True`, so RNG and dataloader object state are gathered per rank.
It must run on every rank, because the standard-format save is a collective DCP operation; rank-0-only side artifacts are guarded internally.
The save decision depends only on rank-consistent step counters, never on whether this rank received a metric, and `is_best` is broadcast from rank 0.

The on-disk layout is chosen by the top-level `checkpoint_format`, resolved by `CheckpointManager._checkpoint_format()` into `"standard"` (the default) or `"legacy"`.
The deprecated aliases `"dcp"` and `"torch"` map to `"standard"` and `"legacy"`.

`CheckpointSaver` arguments:

- `save_freq`: write the rolling checkpoint every this many steps; `None` disables periodic saves.
- `evaluator_every_n_steps`: treat every this many steps as an evaluation step that reads the metric and may write `model_best.pth` (requires `cfg.evaluate`); `0` consumes an epoch-end metric in `after_epoch()`.
  `None` is the default: with a step evaluator (`every_n_steps > 0`) and no `evaluator_every_n_steps`, the metric is logged but `model_best.pth` is never written.
- `save_iter_checkpoints` (default `True`): also write weights-only `iter_<step>.pth` at each `save_freq` save.
- `save_full_state_snapshots`, `snapshot_freq`, `snapshot_on_epoch_end`: retain resumable `step_<step>` snapshots; `snapshot_freq=None` inherits `save_freq`, `0` disables the step cadence, and the constructor rejects a `snapshot_freq` that is not a multiple of `save_freq`.
- `keep_last_n`: prune each retained family (`step_*`, `step_*.pth`, `iter_*.pth`) to its newest N entries by step; the rolling checkpoint and `model_best.pth` are never pruned, and a failed prune does not fail the save.

Saves on the last step of an epoch are deferred to `after_epoch()` so epoch metrics share the logger cursor, and `after_train()` writes a final checkpoint.

In the default `standard` format, a save writes the split checkpoint directory `model/last/`, holding `weights.pth` (`{"state_dict": ...}`), a `trainer.dcp/` directory with everything else as a DCP, and a `.complete` marker.
`model_best.pth` and `iter_<step>.pth` are written directly from the payload by `save_model_weights_file()`, as weights-only `{"state_dict": ...}` files.
A full-state snapshot is published from the new `model/last/` with `publish_full_state_snapshot()`, which hard-links the files (copying where links are unsupported) into `model/step_<step>/`.
In the `legacy` format, rank 0 writes the single file `model/model_last.pth`; `model_best.pth` and `iter_<step>.pth` are `shutil.copyfile()` copies of it, and snapshots are `model/step_<step>.pth`.

For torch `.pth` checkpoints, `atomic_torch_save()` writes through a temporary file:

1. Save to `<filename>.tmp`.
2. `fsync()` the temporary file.
3. Remove any existing `<filename>.prev`.
4. Move the previous stable file to `<filename>.prev`.
5. Atomically replace `<filename>` with the temporary file.

The `.prev` file is therefore the previous complete torch checkpoint.

For DCP directories, `save_dcp_checkpoint()` uses `torch.distributed.checkpoint.save()` into `<checkpoint_dir>.tmp`.
Rank 0 then writes a `.complete` marker, moves the previous stable directory to `<checkpoint_dir>.prev`, replaces the stable directory with the tmp directory, and removes the previous directory after a successful replacement.
All ranks synchronize before and after the directory rename.
A DCP checkpoint is complete only if the directory exists and contains `.complete` (`checkpoint_success_file` and `is_complete_dcp_checkpoint` in `pimm/utils/path.py`).
`save_split_checkpoint()` builds `model/last.tmp/` the same way, writing `weights.pth` on rank 0 and `trainer.dcp/` collectively, then publishes the whole directory with its own `.complete` marker; `is_complete_split_checkpoint` checks all three parts.

## Loading And Resume

`CheckpointLoader.before_train()` delegates to `CheckpointManager.load_weight_and_resume()`, which is both the pretrained-weight loader and the training resume hook.
`CheckpointLoader(source=...)` instead warm-starts from another checkpoint (for example an `hf://` decoder) and does nothing on resume, so recipes pair it with a plain `CheckpointLoader`.

An `hf://` weight is resolved through `resolve_remote_weight` for warm starts, accepting `hf://<repo>[@rev]` or `hf://<repo>[@rev]/<file>`; `resume=True` with an `hf://` weight raises `ValueError`, because the Hub holds weights only.
A non-empty `weight` that does not exist raises `FileNotFoundError` rather than training from initialization; an unset weight is a no-op unless resuming.
`CheckpointManager._load_checkpoint()` dispatches by path:

- A file loads through `load_weight_state()`, which reads safetensors or uses `torch.load(..., weights_only=False)`.
- A directory holding `model.safetensors` or `model.bin` (a `pimm export`) loads that file when not resuming.
- A complete split checkpoint (the default `standard` format) uses `load_split_checkpoint()` when resuming, and otherwise loads its `weights.pth`.
- A complete pure-DCP directory uses `load_dcp_checkpoint()`, which creates an empty v3 payload from the current trainer and fills it with `torch.distributed.checkpoint.load()`.
- Otherwise it raises on an incomplete directory when resuming, or resolves `weights.pth`, `last/weights.pth`, or `model/last/weights.pth` with `resolve_model_weight_file()`.

Model keys are normalized in `CheckpointManager._load_model_weights()`:

- Strip a leading `module.` from checkpoint keys and replacement rules.
- Apply the longest matching nonempty prefix from `CheckpointLoader.replacements`, or the scalar `keywords`/`replacement` compatibility form.
  Unmatched keys remain in the candidate state dictionary.
- Prepend `module.` when `world_size > 1`.
- With `strict=False` (the `CheckpointLoader` default), omit tensors whose shape differs from the target and report that they remain initialized.
  Then pass `strict` to `model.load_state_dict()`.
- Log loaded, missing, and unexpected keys as grouped summaries, and raise if no model entries load, so a remap cannot silently leave the whole model at initialization.

If `cfg.resume` is false, only model weights are loaded.
If `cfg.resume` is true, `resume_training_state()` also restores training state:

- Structured checkpoints use `checkpoint_train_state()`.
- The dataloader cursor is dropped when the world size or `num_worker_per_gpu` changed, or when `resume_strict_state=False`, and the saved epoch restarts from its first step.
  Otherwise `local_object_state()` extracts this rank's cursor and strict restoration requires it.
- `apply_train_state_to_trainer()` sets `start_epoch`, `start_iter`, `global_step`, `samples_seen`, and `best_metric_value`.
- A mid-epoch checkpoint without a usable cursor replays the saved epoch from its start and resets the step counters to that boundary, unless `resume_preserve_step=True` (set in `configs/panda/v2/_base_/default_runtime.py`), which keeps the saved step with a fresh data order.
- RNG is restored through `restore_distributed_rng_state()` with the same strictness.
  A changed world size still raises there under the default `resume_strict_state=True`, even when the loader cursor was dropped; set `resume_strict_state=False` to resume on a different number of GPUs.
- Optimizer, scheduler, and AMP scaler states are loaded when present; `load_optimizer_state()` raises if saved optimizer moments did not restore.

W&B history selection is independent of training restoration: explicit `wandb_history` config, then `PIMM_WANDB_HISTORY`, then the legacy `wandb_fresh_run_on_resume` / `wandb_fork_run_on_resume` flags, otherwise `new` (`resolve_wandb_history` in `pimm/engines/defaults.py`).
`append` continues the checkpointed run and `fork` forks it; W&B rewind is unsupported, with no fallback.
Set `wandb_history="new"` when the training state should resume exactly but logging should start in a new W&B run, and pair it with a new `wandb_run_name`.
`WandbSummaryWriter` in `pimm/utils/events.py` delegates tracking to `exex.contrib.wandb`.
New checkpoints store the entity, project, group, run ID, and `next_step` under `logger.wandb`; older `resume_step` state is translated on load, and `append` or `fork` from such a checkpoint needs `wandb_entity`/`wandb_project` or `WANDB_ENTITY`/`WANDB_PROJECT`.

Legacy checkpoints without structured train state fall back to `epoch` and `iter` fields.
Because they do not carry dataloader state, mid-epoch legacy resumes replay already-completed steps from the beginning of the saved epoch.

The Python hook loads `cfg.weight`.
When resume is requested without an explicit weight, `scripts/train.sh` selects the checkpoint with `python -m pimm.utils.path latest-checkpoint`; see [launching.md](launching.md).
`latest_complete_checkpoint()` considers `last`, `last.prev`, and `model_last.pth` and selects the complete candidate with the newest modification time.
The user guide is [Checkpoints and resume](../../../docs/source/training/checkpoints.md).

## Opt-In Exex Continuation

For jobs launched with `PIMM_USE_EXEX=1`, `configure_training` in `pimm/engines/_execution.py` redirects `save_path` into the attempt's output directory, resumes from the previous attempt's newest complete checkpoint, inserts a `CheckpointLoader` when the config has none, and appends the internal `_ExecutionCheckpoint` hook.
That hook saves full state when exex requests a safe pause (rank 0 reads the request and shares it with every rank), and the pause is acknowledged only after all ranks finish saving; the last step of an epoch pauses after the epoch callbacks, and completed training is not paused.
`chain.jobs` sets the total attempt budget, and each attempt has its own output directory.
See [Scale up](../../../docs/source/training/scale.md#exex) for the launch side.
Arbitrary hook-owned state is still not saved automatically.

## Evaluator Hooks

Evaluator hooks usually trigger in one of two modes:

- `every_n_steps > 0`: run from `after_step()` when the global step is divisible by that interval.
- `every_n_steps == 0`: run from `after_epoch()`.

They are gated by `cfg.evaluate`, and most use `trainer.val_loader`.
Evaluators that run on rank 0 alone use `unsharded_val_loader` (the whole validation set) or the `rank_zero_evaluation` wrapper in `eval/probes/events.py`.
A checkpoint saver can mark best checkpoints only after an evaluator writes `trainer.comm_info["current_metric_value"]` and `trainer.comm_info["current_metric_name"]`; higher is better.

Main evaluator hooks:

- `SemSegEvaluator` (`semantic.py`) scores the model's own `seg_logits` against the `segment` it returns.
  It computes loss, per-class intersection/union/target, mIoU, mAcc, allAcc, and macro precision, recall, and F1, optionally excluding `macro_ignore_class_ids`.
  Its checkpoint-selection metric is mIoU, or macro F1 with `selection_metric="mF1"`.
- `PointClassificationEvaluator` (`semantic.py`) scores each head of a multi-head `DefaultSegmentorV2` with FM4NPP's pooled per-hit metrics.
  Args: `heads` (head name to label key), `names` (label key to class names), `every_n_steps`, and optional `groups` (group to heads).
  It selects by `val/score`, the mean macro F1 over heads; with `groups`, each group is also selected on its own and its heads' weights at its best go to `model/best_<group>.pth`.
- `InstanceSegmentationEvaluator` (`instance.py`) requires validation batch size 1, calls the model with `return_point=True`, postprocesses with `model.postprocess`, and matches predicted to true instances by mask IoU.
  It reports detection and class statistics and ARI per label; the selection metric is the primary label's detection F1, a mean or harmonic mean over labels with `selection_reduction`, or, with `panoptic_selection=True`, `<prefix>/headline`, the harmonic mean of all-point FM4NPP ARI and macro PQ with a noise class.
  Panoptic scoring uses the stored hits: `origin_<key>` truth and GridSample's `inverse` from the batch (`scored_points` in `pimm/engines/metrics/panoptic.py`).
- `RingPanopticEvaluator` (`rings.py`) matches overlapping ring masks one to one by IoU for the water-Cherenkov detector and reports detection, PID, and kinematic residuals, including charge-weighted `q_det_f1` and `q_particle_f1`; `selection_metric` defaults to `det_f1`.
- `EventClassificationEvaluator` (`events.py`) scores a supervised event classifier's own `cls_logits` on rank 0 and selects by `mF1`, or by `auroc` or `eff_at_1pct` for two classes.
- `SpherePriorEvaluator` (`synthetic.py`) scores the decoder on held-out `SpherePriorDataset` scenes through `model.predict`, reports Hungarian-matched recall, precision, and F1 plus a cap-oracle reference, selects by `f1`, and by default tests the best checkpoint after training.
- `PretrainEvaluator` (`probes/points.py`) extracts frozen per-point features from a backbone, `encode()`, or `return_point=True` path, splits validation events into a probe train and test set, and fits a grid of linear classifiers with `LinearProbingTrainer`.
  It supports several labels and joint labels, and stores mF1 as the current metric.
- `EventLinearProbeEvaluator` (`probes/events.py`) is the event-identity probe for datasets such as `NEXTH5Dataset`.
  By default it mean-pools point features per event, splits the held-out events by `train_fraction`, trains `LinearProbingTrainer`, and selects by `<prefix>/mF1`.
  With `out_of_fold=True` it requires two classes and scores every held-out event with `logistic_oof` (nested cross-validation, averaged over `seeds`), logging under `<prefix>/oof/` and selecting by `<prefix>/oof/mf1`.
  With `require_heldout_data=True` (the default) it accepts only `holdout`, `val`, or `test` validation splits and verifies train/held-out disjointness through the datasets' `data_list` and `datasets`, refusing to run otherwise.
- `WANDProbeEvaluator` (`probes/wc.py`) scores every head of a `WANDEventProbes` model on its own task's validation events (PID AUC and mis-ID, vertex, direction, and momentum resolutions) and saves each head's best as `model/best_<head>.pth` with `model/best_heads.json`.
  It runs on one GPU only, and `selection_head` chooses the head behind `val/score` (the mean over heads when unset).
- `MAEEvaluator` (`probes/mae.py`) runs masked-autoencoder reconstruction validation on rank 0 and uses negative validation loss (`neg_val_loss`) as the current metric.
- `FinalEvaluator` (`final.py`) runs in `after_train()`.
  It builds a tester from `cfg.test.type` (`SemSegTester` or `InstanceSegTester` in `pimm/engines/test.py`); by default it loads `model_best.pth` with `strict=True`, while `test_last=True` evaluates the current model state.
  It skips entirely when `evaluate=False`.

Evaluators refit their probes at each invocation; probe heads that live on the hook are not saved in the trainer checkpoint.

## Logging And Diagnostic Hooks

The common logging path is `trainer.storage` for in-process scalar histories, `trainer.comm_info["iter_info"]` for one-line console messages, and `trainer.writer.add_scalar()` for TensorBoard or W&B.

Frequently used hooks:

- `WandbNamer` runs in `modify_config()` and constructs `wandb_run_name` from configured config keys or a template unless the CLI already set it.
- `IterationTimer` writes data and batch times and the estimated remaining time into storage and `iter_info`.
- `InformationWriter` filters `model_output_dict` to scalar-like entries, excludes `LARGE_MODEL_OUTPUT_KEYS` and keys containing `match_`, maps `total_loss` to the displayed `loss` when present, logs train step scalars, and writes epoch averages.
- `GradientNormLogger` measures unscaled gradients in `after_backward()`, before clipping or optimization.
  `LogitEntropyLogger`, `PrototypeUsageLogger`, and `FeatureStdMonitor` add output and feature diagnostics.
  The prototype and feature hooks remove their PyTorch forward hooks in `after_train()`.
- `ResourceUtilizationLogger` logs process or system CPU/RAM and GPU memory metrics.
  It uses `psutil` and `pynvml` when available and falls back otherwise.
- `ParameterCounter` logs model size and frozen/trainable parameter summaries at startup.

Some hooks mutate runtime state rather than only logging:

- `WeightDecayExclusion` rewrites optimizer parameter groups before training, flagging each group with `apply_wd`.
- `WeightDecayScheduler` applies a cosine weight-decay schedule to the `apply_wd=True` groups before each step.
- `DtypeOverrider` wraps selected module methods and optionally casts selected parameters.
- `AttentionMaskAnnealingHook` calls `model.update_anneal_step()` and logs mask annealing factors when the model exposes that interface, and disables itself otherwise.
- `GarbageHandler` (in `resources.py`) and `RuntimeProfiler` (in `profiling.py`) are operational hooks for memory and profiling workflows.
- `SimulateCrash` hard-exits after `PIMM_SIMULATE_CRASH_STEP` steps, for crash-recovery tests.
- `PushToHub` uploads checkpoints to the Hugging Face Hub on rank 0: by default the raw `model_best` once in `after_train()`, optionally on each new best (`on_best`), on an epoch or step cadence, or as a consolidated export (`weights_only=False`).
  Uploads never fail the run, periodic uploads run in a background thread, and `squash_history` reclaims storage from repeated uploads.
  Place it after the checkpoint saver so the files it reads exist.

## Adding A Hook

1. Subclass `HookBase`.
2. Register it with `@HOOKS.register_module()`.
3. Keep side effects in the narrowest lifecycle method that matches the job.
4. Import the module from `pimm/engines/hooks/__init__.py` (or `eval/__init__.py` for an evaluator) if it is a new file, so registry side effects run before config construction.
5. Add the hook dictionary to `cfg.hooks`.

Example:

```python
from pimm.engines.hooks.builder import HOOKS
from pimm.engines.hooks.default import HookBase
from pimm.utils.comm import is_main_process


@HOOKS.register_module()
class MyScalarHook(HookBase):
    def __init__(self, log_frequency=100):
        self.log_frequency = int(log_frequency)
        self.step_count = 0

    def before_train(self):
        self.step_count = int(getattr(self.trainer, "global_step", 0) or 0)

    def after_step(self):
        self.step_count += 1
        if self.step_count % self.log_frequency != 0:
            return
        if is_main_process() and self.trainer.writer is not None:
            self.trainer.writer.add_scalar("my/value", 1.0, self.step_count)
```

Config:

```python
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="MyScalarHook", log_frequency=100),
    dict(type="CheckpointSaver", save_freq=1000),
]
```

Guidelines:

- Respect hook order.
  If a saver needs a metric, put the evaluator before the saver.
- Use `is_main_process()` for single-writer side effects and `synchronize()` when other ranks must wait for rank 0.
- Store scalars in `trainer.storage` when `InformationWriter` or epoch averages should see them; write directly to `trainer.writer` for explicit TensorBoard or W&B keys.
- If a hook owns state that must resume exactly, add an explicit checkpoint contract.
  The generic payload saves model, optimizer, scheduler, scaler, dataloader, RNG, trainer, and logger state, but it does not automatically save arbitrary hook attributes.
- The user guide's version is [Add a component](../../../docs/source/develop/add-component.md#a-hook).
