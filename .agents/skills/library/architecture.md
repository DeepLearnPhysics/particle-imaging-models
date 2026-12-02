# pimm Architecture Guide

pimm builds particle-imaging experiments from registered components selected by Python configs.
This page maps the construction boundaries and execution path.
Use [models-and-loading.md](models-and-loading.md), [datasets.md](datasets.md), [training-engine.md](training-engine.md), or [launching.md](launching.md) for the behavior of a specific component.
The user-facing overview is `docs/source/develop/architecture.md`.

## Repository Map

| Path | Role |
| --- | --- |
| `pimm/` | Importable Python package; `pyproject.toml` declares the `pimm` console command. |
| `pimm/train.py`, `pimm/test.py` | Training and testing entrypoints executed by `torchrun`. |
| `pimm/cli/` | Command dispatch for `ls`, `launch`, `submit`, `watchdog`, `trace`, `export`, and `datasets`. |
| `pimm/launch/` | Launch YAML schema and composition, command rendering, Slurm submission, chained-run supervision, and the `torchrun.sh` bootstrap. |
| `pimm/engines/` | Trainers, testers, process setup, hooks, and task metrics. |
| `pimm/models/` | Model registry, wrappers, backbones, pretraining and detector systems, adapters, and losses. |
| `pimm/datasets/` | Dataset registry, detector datasets, readers, transforms, collation, stateful sampling, and the download catalog. |
| `pimm/ops/` | Shared kernels (attention, sparse convolution, k-NN, Hilbert encoding, Sinkhorn) with PyTorch fallbacks. |
| `pimm/distributed/` | Trainer-facing device, DDP, and FSDP2 helpers. |
| `pimm/observability/` | Per-rank structured trace logging. |
| `pimm/utils/` | Config loading, registries, trainer checkpoints, logging, optimization, paths, and communication. |
| `pimm/export/` | Local model export and loading, and optional Hub upload. |
| `configs/` | Model, data, optimizer, scheduler, hook, and trainer choices. |
| `configs/_base_/` | Shared Python configs, including `default_runtime.py`; `configs/panda/v2/_base_/default_runtime.py` is the Panda v2 variant. |
| `launch/` | Launch defaults, site profiles in `launch/sites/`, and recipes. |
| `scripts/` | `train.sh` and `test.sh` wrappers and the Panda evaluation scripts in `scripts/panda/eval/`. |
| `docs/` | User-facing Sphinx documentation. |
| `notebooks/` | An example Panda notebook. |
| `tests/unit/` and `tests/integration/` | Focused and environment-dependent validation. |

Bound repository searches to the relevant tree:

```bash
git ls-files pimm/models pimm/datasets pimm/engines
git grep -n 'register_module\|TRAINERS\|build_model\|build_dataset' -- pimm
```

## Registries And Builders

The generic registry is `pimm/utils/registry.py`.
`build_from_cfg` copies the config, resolves its `type` to a registered class, and passes the remaining keys to the constructor.
A `type` can also be a class object, although serializable config strings are the normal repository convention.

| Registry | Builder | Config key |
| --- | --- | --- |
| `MODELS` in `pimm/models/builder.py` | `build_model(cfg)` | `model`, nested `backbone` |
| `DATASETS` in `pimm/datasets/builder.py` | `build_dataset(cfg)` | `data.train`, `data.val`, `data.test` |
| `TRANSFORMS` in `pimm/datasets/transform/common.py` | `TRANSFORMS.build(cfg)` through `Compose` in `transform/base.py` | dataset `transform` list items |
| `HOOKS` in `pimm/engines/hooks/builder.py` | `build_hooks(cfg)` | `hooks` |
| `LOSSES` in `pimm/models/losses/builder.py` | `build_criteria(cfg)` | `criteria` |
| `TRAINERS` in `pimm/engines/train.py` | `TRAINERS.build(...)` | `train.type` |
| `TESTERS` in `pimm/engines/test.py` | `TESTERS.build(...)` | `test.type` |
| `OPTIMIZERS` in `pimm/utils/optimizer.py` | `build_optimizer(...)` | `optimizer.type` |
| `SCHEDULERS` in `pimm/utils/scheduler.py` | `build_scheduler(...)` | `scheduler.type` |

`pimm/models/builder.py` also defines a `MODULES` registry that nothing registers into.

Registration runs when a module is imported:

```python
import torch

from pimm.models.builder import MODELS


@MODELS.register_module("my-model")
class MyModel(torch.nn.Module):
    ...
```

Import new modules from their owning package's `__init__.py` so registry discovery works in training, resume, and export loading.
The relevant roots are `pimm/models/__init__.py`, `pimm/datasets/__init__.py`, `pimm/datasets/transform/__init__.py`, `pimm/models/losses/__init__.py`, and `pimm/engines/hooks/__init__.py`.
Saved configs refer to registered names, so give a changed architecture a new name instead of changing the class behind an existing one.
`Config.fromfile` also supports `custom_imports`; package registration is the durable convention for repository components.

## Config Construction

`pimm/utils/config.py` loads Python configs with relative `_base_` inheritance, recursive dictionary merging, and `_delete_=True` to replace an inherited dictionary.
Keep experiment configs declarative and select registered implementations by `type`.
See [config-system.md](config-system.md) for inheritance, hook overrides, and saved artifacts.

The construction path in `pimm/train.py` is:

```text
default_config_parser        -> Config.fromfile, hook overrides, --options
comm.setup_distributed
_save_config_artifacts       (rank 0, fresh run)
default_setup                -> attention backend, per-rank batch and workers, seed
TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
  create_parallel_context(cfg)
  build_model()              -> build_model(cfg.model), prepare_model
  build_train_loader()       -> build_dataset(cfg.data.train)
  build_val_loader(), build_test_loader()
  build_optimizer()          -> build_optimizer(cfg.optimizer, model, cfg.param_dicts)
  build_scheduler()          -> build_scheduler(cfg.scheduler, optimizer)
  build_scaler()
  register_hooks(cfg.hooks)  -> build_hooks
  modify_config on every hook
  build_writer()
trainer.train()
```

`configs/_base_/default_runtime.py` provides shared settings, `train = dict(type="DefaultTrainer")`, and `test = dict(type="SemSegTester", verbose=True)`.
Experiment configs override the model, data pipelines, optimization, and hooks.
For concrete examples, inspect `configs/tests/tiny_semseg.py`, `configs/panda/v1/semseg/semseg-pt-v3m2-pilarnet-ft-5cls-lin.py`, or `configs/panda/v2/pilarnet-m/semseg-panda-v2m1-0a-lora.py`.

## Trainers And Hooks

`DefaultTrainer` resolves to `class Trainer` in `pimm/engines/train.py`.
It constructs the parallel context, model, loaders, optimizer, scheduler, scaler, hooks, and writer.
`GRPOTrainer` replaces the optimization step with a rollout-based update.
`MultiDatasetTrainer`, `InsegTrainer`, and `ImageClassTrainer` change only loader construction and collation.

The default training lifecycle is:

```text
modify_config                   once, after hooks are built and before the writer
before_train
  before_epoch
    before_step
    run_step
      forward and backward, once per micro-batch under gradient accumulation
      unscale AMP gradients when enabled
      after_backward
      gradient clipping, optimizer step, scheduler step
    record next resume position
    after_step
  after_epoch
after_train
```

Hooks subclass `HookBase` from `pimm/engines/hooks/default.py`, are registered in `HOOKS`, and execute in config order.
The trainer attaches a weak reference as `hook.trainer`.
`ModelHook` forwards lifecycle calls only when the model actually inherits `HookBase`; `PointModel` in `pimm/models/modules.py` already combines that base with `PointModule`.
It forwards `after_backward` but not `modify_config`.
`FinalEvaluator` builds the tester named by `test.type` after training.
See [training-engine.md](training-engine.md) and [hooks-and-checkpointing.md](hooks-and-checkpointing.md) for timing, state, and collective requirements.

## Models And Data

A model trained by `DefaultTrainer` accepts a batch dictionary and returns a dictionary with its loss under `loss`.
The loss is normally a scalar tensor; the trainer also accepts a sequence of loss parts and backpropagates each separately, which `panda-ssl-v2m1` does when its `split_backward` flag is set.
Evaluation keys depend on the task, including `seg_logits`, `cls_logits`, and the detector outputs `pred_masks` and `pred_logits`.
Backbones can use tensors or `Point` (`pimm/models/utils/structure.py`) internally; wrappers build nested configs explicitly with `build_model`.

| Component | Source examples |
| --- | --- |
| Backbones | `pimm/models/point_transformer_v3/`, `pimm/models/litept/`, `pimm/models/sparse_unet/`, `pimm/models/panda_v2/panda_encoder_v2m1.py` |
| Self-supervised pretraining | `pimm/models/sonata/`, `pimm/models/polarmae/`, `pimm/models/panda_v2/panda_ssl_v2m1.py` |
| Instance detection | `pimm/models/panda_v1/`, `pimm/models/panda_v2/panda_detector_v2m1.py` |
| Event-level models | `pimm/models/classifier/`, `pimm/models/next/` |
| Wrappers, adapters, and losses | `pimm/models/default.py`, `pimm/models/lora.py`, `pimm/models/losses/` |
| Point structures and kernels | `pimm/models/modules.py`, `pimm/models/utils/`, `pimm/ops/` |
| Liquid-argon TPC input | `pimm/datasets/pilarnet/`, `pimm/datasets/jaxtpc_dataset.py` |
| Gas TPC input | `pimm/datasets/tpcpp10m.py` (sPHENIX), `pimm/datasets/next_h5.py` (NEXT) |
| Water-Cherenkov input | `pimm/datasets/wand.py`, `pimm/datasets/lucid_dataset.py` |
| Synthetic decoder data | `pimm/datasets/sphere_prior/` |
| Dataset composition | `pimm/datasets/defaults.py`, `pimm/datasets/dataloader.py` |
| Download catalog | `pimm/datasets/catalog.py`, used by `pimm datasets` |

Transforms live in `pimm/datasets/transform/` and are assembled from registry configs by `Compose`.
`pimm/datasets/utils.py` owns `collate_fn`, `point_collate_fn`, and `inseg_collate_fn`.
The trainer uses `StatefulDataLoader` from `torchdata` for training.
Map-style datasets receive `StatefulRandomSampler` from `pimm/datasets/stateful.py`.
Iterable datasets get no sampler, own their rank and worker sharding, and need `iters_per_epoch` in the config or a `num_samples()` method so every rank runs the same number of steps.
See [training-engine.md](training-engine.md) before changing sampling or streaming behavior.

## Training Entrypoints

`pimm launch` runs locally or inside an existing allocation, while `pimm submit` submits through Slurm and submitit.
Both render a `scripts/train.sh` command, which prepares the run directory and execs `pimm/launch/torchrun.sh`, which starts `torch.distributed.run` on `pimm/train.py`.
See [launching.md](launching.md) for wrapper flags, snapshots, and site profiles.

Within each training process:

1. `default_argument_parser` parses `--config-file` and `--options`.
2. `default_config_parser` loads the config, applies hook overrides and options, and draws a seed when `seed` is `None`.
3. The entrypoint initializes structured logging, calls `comm.setup_distributed`, and adopts rank 0's seed.
4. Rank 0 writes the config artifacts for a fresh run.
5. `default_setup` selects the attention backend, derives per-rank batch and worker counts, and seeds the process.
6. `TRAINERS` builds the selected trainer, which runs `train()`.
7. The entrypoint calls `comm.cleanup_distributed` and shuts down structured logging.

`pimm/test.py` follows the same steps but builds `TESTERS` from `cfg.test`; `scripts/test.sh` wraps it.

Training overrides for `pimm launch` and `pimm submit` are bare `KEY=VALUE` tokens after `--`.
Launch YAML describes resources, containers, paths, naming, and resume choices; Python training configs describe experiment behavior.
Use [launching.md](launching.md) for executable command examples instead of copying a command from an old experiment report.

## Extending Components

Choose the existing config or registry boundary that owns the behavior, add the implementation in that package, and register and import it through the package initializer.
`docs/source/develop/architecture.md` lists which boundary fits which kind of change.
Keep constructor arguments serializable when the component must survive saved configs or model export.
Select it with a nearby config and verify the behavior that changed using an existing focused test or bounded construction check.
For a training behavior change, use a short run only when construction alone cannot establish correctness.

When a config cannot find a class, the `KeyError` lists close registered names.
Check the exact `type`, its registration decorator, and the initializer that imports the registering module.
A decorator without a name registers the class name; a named decorator registers only the given names.
For example:

```bash
git grep -n '"PT-v3m2"\|class PILArNetH5Dataset' -- pimm
```
