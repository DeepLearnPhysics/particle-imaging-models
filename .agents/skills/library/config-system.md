# Config System

pimm separates training configuration from execution configuration.
Python files under `configs/` select model, dataset, optimizer, scheduler, hook, trainer, and tester behavior.
Launch YAML under `launch/` selects resources, site profiles, containers, run naming, and training overrides.
The user-facing [configs guide](../../../docs/source/training/configs.md) covers both layers.

Jump to [registration](#registration-and-executable-behavior), [inheritance](#inheritance), [CLI overrides](#cli-overrides), or [saved artifacts](#saved-configs-and-source-snapshots).

## Training Config Loading

The training loader is `Config` in `pimm/utils/config.py`.
For `.py` files, it executes a temporary module and collects every global name that does not start with `__`.
Local constants, arithmetic, comprehensions, and `assert` statements can express related configuration values:

```python
_base_ = ["../_base_/default_runtime.py"]

num_train_events = 1000
assert num_train_events >= 16

decoder_lr, lora_lr = (1e-4, 1e-4)
optimizer = dict(type="AdamW", lr=decoder_lr, weight_decay=0.01)
param_dicts = [dict(keyword="lora_", lr=lora_lr)]
```

The inheritance path above is the one used by configs in `configs/panda/v2/<dataset>/`, which inherit `configs/panda/v2/_base_/default_runtime.py`.
Adjust relative paths for the location of the child file.
Helper names such as `decoder_lr` become config keys too; `configs/panda/v1/semseg/semseg-pt-v3m2-pilarnet-ft-5cls-fft.py` uses `del` to drop helpers it does not want saved.
A module-level `import` would likewise store a module object as a config value, so configs do not import modules.
Reserved top-level names are `filename`, `text`, and `pretty_text`.

`Config.fromfile` also reads JSON with `json.load` and YAML with `yaml.safe_load`.
That parsing support does not make the launch path format-neutral: `scripts/train.sh` resolves training references to `.py` files, and `Config.dump` imports `mmcv`, which pimm does not depend on, for any non-Python config.
Use Python files for training and resume.
`pimm/utils/config.py` imports no torch, so the launcher uses it for cheap validation before a job starts.
Launch YAML is a separate loader used by both `pimm launch` and `pimm submit`.

## Registration And Executable Behavior

Keep experiment configs declarative and select registered components by name.
Put executable behavior in the corresponding model, hook, dataset, transform, or other implementation module.
Import a new registered component through its package's `__init__.py` so construction works in a fresh process and when loading a saved experiment config.

`Config.fromfile` imports the modules listed in a `custom_imports` mapping, which is retained as config data and therefore saved with the run.
A bare side-effect statement such as `__import__(...)` runs while the original file is read, but it is not an entry in the resolved config dictionary and is not preserved in the saved `config.py`.
Do not use that statement as the registration mechanism for a resumable experiment.

## Inheritance

Use `_base_` to inherit one file or a list of files, with paths relative to the child config:

```python
# configs/my_study/semseg.py
_base_ = ["../panda/v1/semseg/semseg-pt-v3m2-pilarnet-ft-5cls-fft.py"]

epoch = 10
data = dict(train=dict(max_len=100000), val=dict(max_len=1000))
optimizer = dict(weight_decay=0.2)
```

The loader executes child and base files separately, then merges their dictionaries.
Base variables are not ordinary Python globals available while executing the child.
Values a base derives from its own helpers are computed when the base executes: overriding `base_lr` in a child of the config above changes neither the inherited `param_dicts` learning rates nor the scheduler's `max_lr` list.
Redefine the derived values in the child when the inputs change.
Duplicate top-level keys across multiple bases are rejected before merging the child.
Child values take precedence over base values.

Nested dictionaries merge recursively:

```python
# Base value
data = dict(train=dict(max_len=1_000_000, loop=1))

# Child value
data = dict(train=dict(max_len=1000))

# Resolved value
data = dict(train=dict(max_len=1000, loop=1))
```

Use `_delete_=True` to replace a nested dictionary when inherited keys would no longer be valid:

```python
scheduler = dict(_delete_=True, type="ExpLR", gamma=1.0)
```

A child dictionary over a base value that is not a dictionary raises a `TypeError` that suggests `_delete_=True`.

Lists such as `hooks`, `transform`, `criteria`, and `param_dicts` are replaced as a whole during file inheritance.
For a change to an existing hook, the type-based `hooks_override` mapping avoids repeating the full list:

```python
hooks_override = {"WandbNamer": {"extra": "variant"}}
```

`default_config_parser` in `pimm/engines/defaults.py` applies this mapping before CLI options and removes it from the resolved config.
It updates every hook entry with a matching `type`, and dotted parameter names reach nested values.
A hook type that matches no entry is ignored without an error, and adding a new hook still requires an intended hook-list change.
The helper is `_apply_hook_overrides_from_dict` in `pimm/engines/_train_utils.py`.

### Template Variables

The loader supports file-local placeholders `{{ fileDirname }}`, `{{ fileBasename }}`, `{{ fileBasenameNoExtension }}`, and `{{ fileExtname }}`.
It also supports `{{ _base_.path.to.key }}` references, which are substituted after loading the base dictionaries.
Use these mechanisms when a child needs a base value without importing the base as Python.
A `_deprecation_` entry makes the loader emit a deprecation warning, naming its `expected` replacement when given.

## Runtime Fields

`configs/_base_/default_runtime.py` defines common runtime defaults, and `configs/panda/v2/_base_/default_runtime.py` is the Panda v2 variant with a few more fields.
Use those files for the current values instead of copying a remembered default block.
Common fields include:

| Area | Config fields |
| --- | --- |
| Checkpoint input | `weight`, `resume` |
| Output and reproducibility | `save_path`, `seed`, `deterministic` |
| Evaluation | `evaluate`, `test` |
| Loader sizes | `num_worker`, `batch_size`, `batch_size_val`, `batch_size_test` |
| Training schedule | `epoch`, `gradient_accumulation_steps`, `schedule_total_steps`, and iterable-loader `iters_per_epoch` when needed |
| Numerics | `enable_amp`, `amp_dtype`, `clip_grad`, `clip_grad_value`, `matmul_precision`, `attention_backend` |
| Parallelism | `parallel`, `sync_bn`, `find_unused_parameters` |
| Logging | `use_wandb` and the `wandb_*` keys, `structured_logging` |
| Checkpoints | `checkpoint_format` |
| Components | `model`, `optimizer`, `scheduler`, `param_dicts`, `data`, `hooks`, `train` |

The runtime bases also set `eval_epoch`, `test_only`, and `prefetch_factor`, but no pimm code reads them; `epoch` is the absolute training length, and evaluation cadence comes from the evaluator hooks.

Configured batch sizes and `num_worker` are global totals; `default_setup` divides them across ranks, asserts that each batch size divides evenly, and derives `batch_size_per_gpu`, `batch_size_val_per_gpu`, `batch_size_test_per_gpu`, and `num_worker_per_gpu`.
`default_setup` also passes `attention_backend` (default `"flash"`) to `pimm.ops.set_attention_backend`.
Each `param_dicts` entry is matched by `keyword` and may set `lr`, `momentum`, and `weight_decay`; other keys are ignored.
Dataset constructor options belong under `data.train`, `data.val`, or `data.test`.
For streaming training, `iters_per_epoch` belongs at the top level; see [datasets.md](datasets.md).

## CLI Overrides

Training entry points use `DictAction` for `--options`:

```bash
uv run python pimm/train.py \
  --config-file configs/tests/tiny_semseg.py \
  --options epoch=2 data.train.max_len=8
```

Values are parsed as integers, floats, `true`/`false`, comma-separated or bracketed lists, parenthesized tuples, or strings.
The parser strips surrounding quotes and removes every space from the value, and `KEY=None` sets the string `"None"`, not Python `None`.
Dotted keys create or update nested entries.
Unknown config keys are accepted by this layer, so a typo can remain unnoticed until component construction or be unused entirely.

```bash
--options enable_amp=true amp_dtype=bfloat16
--options optimizer.lr=3e-5
--options model.backbone.order='[hilbert,hilbert-trans,z,z-trans]'
```

Numeric dotted segments update an existing list element, such as `hooks.4.every_n_steps=500` for whichever hook is fifth in the list; an index past the end of the list raises a `KeyError`.
Hook-type overrides are usually easier to review than numeric indices:

```bash
--options hooks.SemSegEvaluator.every_n_steps=500
```

`default_config_parser` separates hook-type options with `_split_hook_type_options`, merges the remaining options, and then applies the hook-type changes with `_apply_hook_overrides`.
For a reusable experiment variant, put the override in a child config.

Multiple `--options` groups merge in command order.
`scripts/train.sh` passes `save_path=<experiment-dir>`, and when set `wandb_run_name`, `resume`, and `weight`, in the first `--options` group, then appends the arguments after its own `--`; later options override earlier ones.

### Launcher Overrides

Use nested Tyro flags for execution settings and bare training assignments after `--`:

```bash
pimm launch \
  --train.config tests/tiny_semseg \
  --resources.nproc-per-node 1 \
  --run.name config-check \
  --train.no-code-copy \
  --dry-run \
  -- epoch=2 data.train.max_len=8
```

`--run.name` selects the experiment name, and `--train.no-code-copy` selects live checkout source.
Training overrides are parsed with `yaml.safe_load` in the launch layer and rendered as `--options KEY=VALUE` for the training parser.
A token after `--` that starts with `--` or lacks `=` is rejected, and an override whose value parses to YAML `null` is dropped instead of passed on.
Quote shell-sensitive strings or list values so the intended token reaches both parsers.
See [launching.md](launching.md) for config paths, recipes, site profiles, resources, and executor selection.

## Saved Configs And Source Snapshots

`scripts/train.sh` defaults `EXP_ROOT` to `exp`, and the launcher exports `EXP_ROOT` from `paths.exp_root`.
A run is placed at:

```text
<EXP_ROOT>/<config-group>/<experiment-name>/
```

The group is the config's directory relative to `configs/`; configs directly under `configs/` have no group component.
Direct `train.sh` generates `<config-name>-<timestamp>` when `-n` is omitted.
The launcher names the run after `--run.name`, or the config's basename, and appends a timestamp unless the name already contains it.
Use `--run.no-timestamp` when the exact existing directory name is required.

For a fresh run, rank zero writes:

| Artifact | Contents |
| --- | --- |
| `config.py` | Resolved config after inheritance, hook overrides, CLI options, and seed selection. |
| `resolved_config.json` | JSON form of the resolved config. |
| `model_config.json` | JSON form of `cfg.model`, when present. |
| `run_metadata.json` | Creation time, launch command, argv, working directory, host, config path, CLI options, resume flag, and Git commit, branch, and tracked-file dirty state. |

Artifact serialization lives in `_save_config_artifacts` in `pimm/engines/_train_utils.py`, called from `pimm/train.py` after distributed setup so the saved seed is rank 0's.
Comments, `_base_` structure, and bare import statements are not retained in resolved `config.py`.
These artifacts are not rewritten during resume, so they record the starting configuration rather than every later override.

Fresh runs copy `scripts/` and `pimm/` into `<experiment>/code/` and put that snapshot on `PYTHONPATH`.
The config file itself is read from the checkout's `configs/`; the saved `config.py` is the record of what ran.
Resume uses the existing snapshot.
Direct script `-C` or launcher `--train.no-code-copy` selects the live checkout instead.
The source snapshot does not freeze installed packages, data, or environment variables.

`train.sh` sources `.env` from the repository root before it reads `EXP_ROOT` and `MODEL_DIR`, so an assignment in `.env` replaces the caller's value.
When `MODEL_DIR` is set, checkpoints are written to `<MODEL_DIR>/<experiment-dir>/model/`, with the experiment directory appended exactly as `EXP_ROOT` spells it, and `train.sh` links `<experiment-dir>/model` to that location.
The link is created only when that path is absent or already a symlink, so an existing plain checkpoint directory remains in place.
Config artifacts remain in the experiment directory.

### Resume

`train.sh -r true`, or launcher `--train.resume`, requires the experiment directory and loads its saved `config.py`.
The original file under `configs/` supplies the experiment group and does not replace that saved configuration.
Additional CLI options can still override loaded values.

Checkpoint selection runs `python -m pimm.utils.path latest-checkpoint`, which calls `latest_complete_checkpoint` in `pimm/utils/path.py` and considers:

```text
model/last
model/last.prev
model/model_last.pth
```

Directory checkpoints need a `.complete` sentinel; the legacy checkpoint is a single file.
The newest complete candidate by modification time is selected, and no complete candidate makes `train.sh` exit with an error.
See [hooks-and-checkpointing.md](hooks-and-checkpointing.md) for formats and restored training state.

## Experiment Variants

Use CLI overrides for temporary limits and small parameter probes.
Use a child Python config for a reusable model, dataset, or training variant, and use a launch recipe when the variation concerns execution or run recovery.
Preserve a baseline when creating a new experiment, replace inherited lists deliberately, and use `_delete_=True` when switching nested component types.
Keep scheduler, container, and filesystem settings in launch YAML or the run environment, not in training configs.

Before every launch, including a dry run, the launcher loads the training config with the non-hook overrides and checks that each batch size divides by `nnodes * nproc_per_node`.
That check does not apply hook-type overrides or prove model construction, dataset availability, or forward behavior.
Choose further validation according to the changed component and the task.
