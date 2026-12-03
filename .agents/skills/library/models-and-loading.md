# Models And Loading

This page documents the current pimm model construction, training-output, loss, checkpoint-loading, and export conventions.
The important distinction is that pimm keeps model internals flexible, but the trainer and evaluators consume a small set of dictionary keys at the outer model boundary.

Navigate to [model construction](#registry-and-construction), [model families](#model-families), [forward outputs](#forward-contract), [accelerated operations](#accelerated-operations-pimmops), [checkpoint helpers](#checkpoint-utilities), [local export](#save_pretrained), [loading](#from_pretrained), [listing Hub models](#list_models), or [Hub upload](#push_to_hub).

## Registry And Construction

Model construction starts in `pimm/models/builder.py`:

```python
MODELS = Registry("models")
MODULES = Registry("modules")

def build_model(cfg):
    return MODELS.build(cfg)
```

`build_model(cfg)` expects a dictionary with a `type` key.
The registry resolves that type to a registered class and passes all remaining keys to the class constructor:

```python
model = build_model(
    dict(
        type="DefaultSegmentorV2",
        num_classes=5,
        backbone_out_channels=1170,
        backbone=dict(type="panda-encoder-v2m1", in_channels=4),
        criteria=[dict(type="CrossEntropyLoss", ignore_index=-1)],
    )
)
```

Models register with `MODELS.register_module`:

```python
import torch

from pimm.models.builder import MODELS


@MODELS.register_module("my-model-v1")
class MyModel(torch.nn.Module):
    ...
```

If no explicit name is passed, the class name is the registry key.
A list of names registers aliases, as in `@MODELS.register_module(["PT-v3m4", "PT-v3m8"])`.
Duplicate names fail unless `force=True` is used.

Registry population is import driven.
`pimm/models/__init__.py` imports the default wrappers, `LoRAAdapter`, and each model family package; each family `__init__.py` must import the modules that contain registration decorators.
A class that is defined but not imported will not be buildable from config.
`pimm.from_pretrained` imports `pimm.models` before calling `build_model`, so exported models rely on the same import side effects.

`MODULES` exists as a second registry, but no class registers with it; reusable building blocks that are not constructed from config are plain PyTorch modules.

## Model Families

Registry names, by package under `pimm/models/`:

- `default.py`: `DefaultSegmentor`, `DefaultSegmentorV2`, `DefaultSegmentorV3`, `DefaultInsSegmentor`, `DINOEnhancedSegmentor`, `DefaultClassifier`.
- `lora.py`: `LoRAAdapter`, which builds an inner model config, freezes it, and injects `LoRALinear` adapters into matching linear layers (`target_modules`, `trainable_keywords`, `freeze_batchnorm`).
- `sparse_unet/`: `SpUNet-v1m1`, `SpUNet-v1m2`, `SpUNet-v1m3`, `SpUNetNoSkipBase`, and the `MinkUNet*` variants (MinkowskiEngine import is optional).
- `point_transformer_v3/`: `PT-v3m1`, `PT-v3m2`, and `PT-v3m4`/`PT-v3m8`.
- `litept/`: `LitePT`.
- `sonata/`: `Sonata-v1m1` and `Sonata-v1m2` self-distillation, used with PT-v3 backbones by the Panda V1 recipes.
- `polarmae/`: `PoLAr-MAE` pretraining and `PoLArMAE-SemSeg`.
- `panda_v1/`: `panda-detector-v1m1`; see `pimm/models/panda_v1/README.md`.
- `panda_v2/`: `panda-encoder-v2m1`, `panda-ssl-v2m1`, and `panda-detector-v2m1`, with decoder layers, matcher, and postprocessing in `detector_utils/`; see `pimm/models/panda_v2/README.md`.
- `fm4npp/`: `fm4npp-encoder-v1m1`, its pretraining `fm4npp-pretrain-v1m1` and `fm4npp-semseg-v1m1` (needs `uv sync --group mamba`); see `pimm/models/fm4npp/README.md`.
- `classifier/`: `EventClassifier`, `WANDEventProbes`, and `SparseEventClassifier`.
- `next/`: `KekicSparseResNet`, the NEXT sparse ResNet baseline; `blobs.py` holds NEXT's two-blob topological classifier, which is not a registered model.

## Model Base Types

`pimm/models/modules.py` defines the common point-model helpers:

- `PointModule`: a marker subclass of `torch.nn.Module` for modules that expect and return a `Point`.
- `PointSequential`: a sequential container that dispatches based on input and module type.
  It passes `PointModule` instances the full `Point`, routes spconv modules through `point.sparse_conv_feat`, and applies ordinary PyTorch modules to `point.feat`, keeping `sparse_conv_feat` in sync.
- `PointModel`: a `PointModule` plus `HookBase`.
  This inheritance lets `ModelHook` forward lifecycle callbacks, including `after_backward`, when that hook is configured.
  Models that only define matching callback names receive no forwarding.
  `PointModel` does not impose an abstract forward interface.

The `Point` structure in `pimm/models/utils/structure.py` is an `addict.Dict` for batched point-cloud state.
Common fields are `coord`, `feat`, `offset`, `batch`, `grid_coord`, `grid_size`, serialized orders, and sparse convolution state.
If one of `offset` or `batch` is present, `Point` derives the other.
`Point.serialization`, `Point.sparsify`, and `Point.upcast` build space-filling-curve orders, the spconv tensor, and per-input-point features from a pooled hierarchy.

Default wrappers such as `DefaultSegmentorV2`, `DefaultClassifier`, and the detector and pretraining systems show the two common patterns:

- Outer training models accept a batch dictionary from the dataloader.
- Backbones and internal modules may accept or return `Point`, tensors, tuples, or task-specific dictionaries.

## Forward Contract

The default trainer (`class Trainer(TrainerBase)` in `pimm/engines/train.py`, registered under the name `"DefaultTrainer"`) calls:

```python
output_dict = model(input_dict)
loss = output_dict["loss"]
```

For training with the `DefaultTrainer`, the outer model must return a dictionary whose `loss` is a scalar tensor.
When the unwrapped model sets `split_backward=True`, `loss` may instead be an iterable of scalar parts; the trainer backpropagates each part before computing the next, bypasses DDP's reducer, and averages gradients itself (`panda-ssl-v2m1` uses this).
pimm does not require every internal module or backbone forward method to return a dictionary.

Common output keys are conventions consumed by evaluators and hooks:

- `loss`: scalar tensor (or parts, above) used for backward and logging.
- `seg_logits`: semantic logits, or a dict of logits by head name for a multi-head `DefaultSegmentorV2`.
- `cls_logits`: event classification logits.
- `point`: output `Point`, usually when called with `return_point=True`.
- `pred_logits`, `pred_masks`, `pred_regression`: detector outputs, plus `<label>_pred_logits` and `<label>_pred_masks` for each label of a multi-label detector.
- `total_loss`: optional detached total that `InformationWriter` logs as `loss`.

`SemSegEvaluator` and `SemSegTester` score the model's own `seg_logits` against the `segment` key the model returns; the evaluator also reads `loss`.
In evaluation, `DefaultSegmentorV2` returns `seg_logits`, `offset`, and each label at the original points, which requires `inverse` and `origin_offset` in the batch (see [datasets.md](datasets.md#transforms-and-collation)).
`DefaultSegmentorV2(heads={name: dict(num_classes=..., criteria=[...], label=..., mlp=...)})` puts several heads on the same features, each predicting its own label key, and sums their losses; `PointClassificationEvaluator` scores each head.
`EventClassificationEvaluator` reads `cls_logits`.
`InstanceSegmentationEvaluator` and `InstanceSegTester` call the model with `return_point=True` and pass its outputs to `model.postprocess`.
`InformationWriter` skips large tensor outputs (`LARGE_MODEL_OUTPUT_KEYS` in `pimm/engines/hooks/logging.py`) and keys containing `match_`, and logs scalar-like entries.

Other wrappers select their own targets: `DefaultSegmentor`, `DefaultSegmentorV3`, and `DINOEnhancedSegmentor` use `input_dict["segment"]`, `DefaultClassifier` uses `input_dict["category"]`, `DefaultInsSegmentor` uses `input_dict["query_truth"]`, and `EventClassifier` and `SparseEventClassifier` use `label_key` (default `event_label`).

Some models expose optional methods that specific consumers duck-type: `postprocess` (detectors, called by the instance evaluators and tester), `postprocess_event` (looked for by `RingPanopticEvaluator`), `predict` (`panda-detector-v2m1`, called by `SpherePriorEvaluator`), `update_anneal_step` (`panda-detector-v1m1`, called by `AttentionMaskAnnealingHook`), `encode` (used by `PretrainEvaluator` when present), and `sample_grpo_batch` / `grpo_loss_from_batch` (required by `GRPOTrainer`).
They are not part of a global base class contract.

## Loss Handling

Losses are registered in the `LOSSES` registry in `pimm/models/losses/builder.py`.
Importing `pimm.models.losses` registers `CrossEntropyLoss`, `SmoothCELoss`, `CrossEntropyHeadLoss`, `FocalLoss`, `BinaryFocalLoss`, `DiceLoss`, `LovaszLoss`, `L1RegressionLoss`, `MSERegressionLoss`, `SmoothL1RegressionLoss`, `GeodesicDirectionLoss`, and `FastUnifiedInstanceLoss`.

`build_criteria(cfg)` returns a `Criteria` object.
`cfg` is expected to be a list of loss configs:

```python
criteria = [
    dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
    dict(type="LovaszLoss", mode="multiclass", loss_weight=0.05, ignore_index=-1),
]
```

Calling `Criteria(pred, target)` applies each registered loss and sums the results.
A loss may return either a scalar tensor or `(loss, info_dict)`.
When any loss returns extra info, `Criteria` returns `(total_loss, merged_info_dict)`.
If the criteria list is empty, `Criteria` returns `pred`; this supports models that compute their own loss and pass a scalar through the criteria hook.

Detector and pretraining models assemble task-specific losses in their own `forward` method.
The Panda detectors build one `Criteria` per label and pass it the structured prediction dictionary and a per-label task input built from `input_dict`; their recipes use `FastUnifiedInstanceLoss`, whose `query_heads`, `overlap`, and `panda_v2` options select the targets and matcher.
Self-distillation models construct component losses directly and return component scalars alongside `loss`.

## Accelerated Operations (`pimm.ops`)

User-facing summary: `pimm/ops/README.md` (each operation's usage, the `fused` flag, and its limits).
`pimm/ops/__init__.py` exports `varlen_attention`, `serialized_attention`, `set_attention_backend`, `sinkhorn_distillation_loss`, `SubMConv3d`, `nearest_neighbor`, and `hilbert_encode`.
The public wrappers live in `attention.py`, `sinkhorn.py`, `submconv3d.py`, `knn.py`, and `hilbert.py`; their Triton kernels live in `pimm/ops/triton/`; `rope.py` (`rope_tables`, `apply_rope`) is plain PyTorch; `_attention_turing.py` adapts the `flash_attn_turing` extension for sm_75 GPUs.
`fused=False` runs the original PyTorch or spconv code.
`fused=True` runs the fast path or raises a `RuntimeError` from `require_fused` in `pimm/ops/_fused.py`, naming the reason; there is no silent fallback.
Each operation checks only what its fast path would compute differently; inputs the kernels cannot run at all fail in the kernels themselves.

Attention backend: `varlen_attention` and `serialized_attention` take `fused=None` by default, which follows the process-wide backend from `set_attention_backend("flash" | "torch")`.
Training and test runs set it from the config key `attention_backend` (`pimm/engines/defaults.py`), and `pimm.from_pretrained(..., attention_backend=...)` sets it before building the model.
`"flash"` needs flash-attn on Ampere or newer GPUs or `flash_attn_turing` on Turing, and raises an error naming `attention_backend="torch"` otherwise; `"torch"` runs PyTorch attention on any GPU.
`panda-encoder-v2m1` and the `panda-detector-v2m1` decoder (`detector_utils/layers.py`) follow the backend.
`LitePT`, the PT-v3 backbones, and `panda-detector-v1m1` call flash-attn directly; the PT-v3 backbones and the V1 detector take an `enable_flash` constructor flag instead.

- `varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, *, softmax_scale, dropout_p, attn_mask, fused)` has `flash_attn_varlen_func`'s contract.
  `attn_mask` is additive and jagged (each sequence's `[len_q, len_k]` block, row-major, concatenated); with a mask, `fused=True` runs the masked Triton kernel, which raises for dropout, a mask that requires grad, unequal head counts, and blocks beyond 32-bit addressing.
  The PyTorch path pads the sequences into one `scaled_dot_product_attention` call.
- `serialized_attention(qkv, gather, scatter, cos, sin, query_offsets, offsets, max_seqlen, heads, fused)` is the windowed attention of `panda-encoder-v2m1`, with 3D rotary positions from `rope_tables`; on Ampere or newer the fused path gathers, rotates, and packs windows in one Triton pass before FlashAttention.
- `sinkhorn_distillation_loss` returns the per-row Sonata distillation loss from matched features and prototypes; `fused=True` uses bf16 operands with fp32 reductions, stores no `[N, K]` score table, and supports first derivatives only.
  `panda-ssl-v2m1` calls it with `fused=fused_sinkhorn` and `distributed=sync_sinkhorn`.
- `SubMConv3d(..., fused=...)` is spconv's `SubMConv3d` with the same arguments, parameters, and checkpoint keys.
  The fused path covers training calls only: implicit GEMM with at most 32 kernel offsets and an `indice_key` (fp32 without autocast), or a Triton fp16 Native kernel for four input channels and odd kernels (autocast or fp16 inputs).
  `panda-encoder-v2m1` and `KekicSparseResNet` build their convolutions with it.
- `nearest_neighbor(query, query_offset, points, point_offset, *, fused)` returns each query's nearest point within its event; `Sonata-v1m1` and `Sonata-v1m2` call it with `fused=True` to match views.
- `hilbert_encode(grid_coord, depth)` is the Triton Hilbert encoder, bit-identical to the PyTorch encoder; `pimm.models.utils.serialization.hilbert_encode` uses it for CUDA tensors and PyTorch on CPU.

`pimm/models/polarmae/ops.py` imports the Triton kernels `fps`, `ball_query`, `knn_points`, and `cnms` from `pimm/ops/triton/` directly for CUDA tensors and uses PyTorch otherwise.

To add an operation, write the reference and the fast path, one check returning why the fast path would compute something different on a call (or None), and a public function with `fused=` that runs the reference when False and otherwise calls `require_fused(op, reason)` before the fast path.
Check what is known when a module is built in its constructor, as `SubMConv3d` does, not per call.
Export it from `pimm/ops/__init__.py`, put Triton code in `pimm/ops/triton/`, and give the owning model a constructor flag.
Cover the supported space with tests against the reference's outputs and gradients in every dtype and autocast mode the fast path accepts, as in `tests/unit/test_ops_knn.py`, `tests/unit/test_panda_attention.py`, and `tests/unit/test_panda_sparse_conv.py`.

## Panda V2 Notes

`panda-encoder-v2m1` takes `feat`, `coord`, `grid_coord` (from `GridSample`), and `batch` or `offset`, and returns the coarsest stage as a `Point`; `Point.upcast()` joins the four stages' features at each input point (1170 channels with the default widths).
It shuffles its serialization orders only in training, so evaluation features are reproducible; `PT-v3m2` and `LitePT` shuffle whenever `shuffle_orders=True` (their default), including in evaluation.
`panda-detector-v2m1(average_placements=True)` averages encoder features over the eight voxel-grid placements (`grid_coord` shifted by each offset in {0, 1}^3) in evaluation, at eight times the encoder cost.
`panda-ssl-v2m1` trains only on batches prepared by `SonataPreparation` (see [datasets.md](datasets.md#prepared-self-distillation-views)).
Its `ema_power=k` raises the teacher momentum schedule's value to the power k, `split_backward` returns the loss as one part per student pass, `fused_sinkhorn` selects the Triton Sinkhorn kernel, and `sync_sinkhorn` balances over all ranks.
`pimm.models.utils.checkpoint.recompute_activation(act, hidden, *layers)` applies `layers` to `act(hidden)` without keeping `act(hidden)` alive until backward; the encoder's MLPs and the self-distillation heads use it.
Eager code swaps the saved activation through saved-tensor hooks, and compiled regions checkpoint it instead; outputs and gradients are unchanged.
`pimm.models.utils.checkpoint.checkpoint` is ordinary activation checkpointing; neither helper loads files.

## Checkpoint Utilities

The canonical checkpoint helpers live in `pimm/export/checkpoint.py` and are exported from `pimm.export`:

- `clean_state_dict(state_dict)`: strips `module.` and `_orig_mod.` prefixes.
- `load_state_dict_from_checkpoint(path, device="cpu", weights_only=False)`: loads `.safetensors` or `torch.load` checkpoints and extracts a cleaned state dict.
- `load_checkpoint_metadata(path, ...)`: returns non-weight metadata from a PyTorch checkpoint.
- `filter_state_dict_by_prefix(state_dict, prefix, remove_prefix=True)`: keeps only keys with a prefix, optionally removing that prefix.
- `remap_state_dict_keys(state_dict, key_mapping, *, keep_unmapped=True)`: remapping helper.
  Each key is first matched against `key_mapping` exactly; failing that, it falls back to a prefix match (`k.startswith(source)`) and rewrites the prefix.
  Unmatched keys are kept unless `keep_unmapped=False`.
- `load_pretrained(model, checkpoint_path, prefix=None, remove_prefix=True, key_mapping=None, strict=True, device="cpu", filter_fn=None)`: loads weights into an existing model with optional prefix filtering, key remapping, and custom filtering.

`load_state_dict_from_checkpoint` accepts these common checkpoint shapes:

- a raw state-dict mapping;
- a mapping with `state_dict`;
- a mapping with `model`;
- a mapping with `model["state_dict"]`;
- a `.safetensors` file.

For partial warm starts, prefer `load_pretrained` over `from_pretrained`: it works on an already constructed model and can filter or remap keys before calling `model.load_state_dict`.
For a training run, the same job is usually done by `CheckpointLoader` with `replacements`; see [hooks-and-checkpointing.md](hooks-and-checkpointing.md#loading-and-resume).

`pimm/models/utils/checkpoint_loader.py` is a compatibility shim that re-exports `pimm.export.checkpoint` (`from pimm.export.checkpoint import *`).
New code should import from `pimm.export.checkpoint` or `pimm.export`.

## `save_pretrained`

`pimm.export.save_pretrained` writes a Hugging Face-style local model directory:

```python
from pimm.export import save_pretrained

save_pretrained(
    model,
    "exports/my-model",
    training_config=cfg,
    safe_serialization=True,
)
```

The first argument may be:

- a `torch.nn.Module` (a DDP `module` is unwrapped);
- a raw state-dict mapping;
- a checkpoint mapping with `state_dict` or `model`;
- a checkpoint file or split checkpoint directory containing `weights.pth`.

A raw DCP trainer-state directory is rejected.
The exported directory contains:

- `model.safetensors` by default, or `model.bin` when `safe_serialization=False`.
- `config.json` when a config is discoverable.
  It stores the sanitized training config, with the architecture normally under `model`.
- `README.md` when `model_card` is supplied.

`EXPORT_WEIGHT_NAMES`, `EXPORT_CONFIG_NAME`, and `EXPORT_CONFIG_READ_NAMES` in `pimm/utils/checkpoints.py` define the filenames.
Some docstrings still name `training_config.json`, the legacy filename, which loading accepts; the file written is `config.json`.
Exports contain model weights and optional configuration, without optimizer, scheduler, dataloader, or RNG state.

`save_pretrained` accepts `cfg`, `config_path`, `training_config`, `safe_serialization`, `device`, and `model_card` as keyword arguments.
Supply architecture metadata through the saved config; `model_config` and `model_cls` are loading arguments, not export arguments.

Config discovery priority is explicit `training_config`, then `cfg`, then `config_path`, then the run around a checkpoint path.
Run discovery looks for a run root above a `model/` directory (using the logical, unresolved path so a `MODEL_DIR` symlink does not lose the run's config) and reads its `config.json`-family files or `config.py`.
The exporter nulls load-trigger keys such as `weight` and `pretrained` and redacts every other string that starts with `/` or `hf://`, so published configs carry no site paths.
A model instance alone does not supply its constructor config automatically.

`pimm export` (`pimm/cli/export.py`) wraps the same call for a run: `pimm export [checkpoint] output_dir --run-dir <run>` resolves a checkpoint name under `<run>/model` (default `last`), takes the config from `resolved_config.json` or `config.py`, and accepts `--model-card`, `--push-to-hub <repo>`, `--public`, `--no-safe-serialization`, and `--dry-run`.

## `from_pretrained`

`pimm.from_pretrained` (also `pimm.export.from_pretrained`) constructs a model and loads its weights:

```python
import pimm

model = pimm.from_pretrained("org-or-user/my-model", device="cuda")  # Hub repo
model = pimm.from_pretrained("exports/my-model")                     # local dir
model = pimm.from_pretrained("org-or-user/my-model@v2")              # repo + revision
model = pimm.from_pretrained("hf://org-or-user/my-model@v2")         # hf:// + revision
```

The input may be a local exported directory, a Hugging Face Hub repo id (with an optional `@revision`), an `hf://` URI (same scheme as a training `weight=`, including `hf://<repo>/<file>` for one file), a local checkpoint file, or a split checkpoint directory containing `weights.pth`.
A raw DCP trainer-state directory is rejected.

For an export, the loader selects a weight file from `EXPORT_WEIGHT_NAMES`, resolves its architecture, builds the model, loads weights, and returns it in eval mode.
Config precedence is explicit `model_config`, then explicit `config_path`, then the export's own config, then files in the run root or the checkpoint's directory.
Export config discovery tries `config.json`, `training_config.json`, `resolved_config.json`, and `model_config.json` in order.
It accepts a full config with a `model` dictionary or a bare model config containing `type`.

`model_type` selects a nested config of that type (or overrides the top-level type); `model_cls` constructs an explicit Python class.
The loader imports `pimm.models` to populate the registry.
If construction raises for an unexpected keyword, it drops the top-level constructor keys the class does not accept, warns, and retries once.
This compatibility path does not cover nested config or weight-shape changes.

`prefix`, `remove_prefix`, `key_mapping`, and `filter_fn` mirror `load_pretrained`, so a pretraining checkpoint can load into a different model shape, for example `key_mapping={"student.backbone.": "backbone."}`.
Unlike `remap_state_dict_keys`, `from_pretrained` drops keys that match no mapping unless `keep_unmapped_keys=True`.

For raw checkpoint files, pass `model_config` or `config_path` (or place the checkpoint in an experiment layout where config inference can find one):

```python
model = pimm.from_pretrained(
    "exp/my-run/model/model_best.pth",
    config_path="exp/my-run/config.py",
    strict=False,
    device="cuda",
)
```

Extra keyword args are merged into the model config before construction (`pimm.from_pretrained("exports/my-model", num_classes=7)`).
`return_metadata=True` returns `(model, metadata)`, including incompatible keys when `strict=False`; `strict` is passed to `model.load_state_dict`.
`attention_backend="torch"` selects PyTorch attention for the process before the model is built.

An explicit `cache_dir` controls Hub downloads and sets `HF_HUB_CACHE` for the process.
Otherwise `configure_hf_cache` respects an existing `HF_HUB_CACHE` or `HF_HOME`, then uses `MODEL_DIR/hub` when `MODEL_DIR` is set, then the Hugging Face default.
Hub loading requires `huggingface_hub`.

## `list_models`

`pimm.list_models(filter="*", author="DeepLearnPhysics", include_revisions=False)` lists Hub models tagged `pimm` (the `library_name: pimm` of their model card), sorted, as names for `from_pretrained`.
`filter` is a shell-style pattern on the name after the author; `author=None` searches every author; private repos appear only to accounts that can see them.
With `include_revisions=True`, each repo is followed by one `repo@tag` per tag (e.g. `DeepLearnPhysics/panda-v2.pilarnet-m@04-of-40`).

## `push_to_hub`

`pimm.export.push_to_hub` uploads an exported directory or exports and uploads a model or checkpoint:

```python
from pimm.export import push_to_hub

push_to_hub(
    model,
    "org-or-user/my-pimm-model",
    training_config=cfg,
    private=True,
)
```

It creates the repository if needed, and the branch when `revision` is given.
If `model_or_directory` is an existing export directory (contains a file in `EXPORT_WEIGHT_NAMES`), pimm uploads it.
Otherwise it calls `save_pretrained` into a temporary or supplied `save_directory`, then uploads the allowed files (`EXPORT_WEIGHT_NAMES`, `EXPORT_CONFIG_READ_NAMES`, `README.md`) through `huggingface_hub.HfApi`.
Pushing requires `huggingface_hub` and Hub authentication (`token=` or the ambient credential).
To upload during or after training, use the `PushToHub` hook instead; see [hooks-and-checkpointing.md](hooks-and-checkpointing.md#logging-and-diagnostic-hooks).

## Local Checkpoint Loading Patterns

Use the high-level loader when you want an instantiated model:

```python
import pimm

model = pimm.from_pretrained(
    "exp/run/model/last",
    config_path="exp/run/config.py",
    device="cuda",
)
```

Use low-level state-dict helpers when the model already exists or only part of a checkpoint should be loaded:

```python
from pimm.export import load_pretrained
from pimm.models import build_model

model = build_model(cfg.model)
load_pretrained(
    model.backbone,
    "exp/pretrain/model/model_best.pth",
    prefix="student.backbone.",
    remove_prefix=True,
    strict=False,
)
```

For model-owned teacher or reference warm starts, construct the submodule in `__init__` or a helper, load the state dict with `load_state_dict_from_checkpoint`, filter keys explicitly, and call `load_state_dict` on the target submodule.
Keep these checkpoint paths as constructor or config arguments so the run remains reproducible.

## Adding A Model

To add a buildable pimm model:

1. Create the implementation under an appropriate family directory in `pimm/models/`.
2. Register the outer model or backbone with `@MODELS.register_module(...)`.
3. Make the constructor arguments serializable in a config dictionary whenever the model should be exportable with `save_pretrained`.
4. If the model is trainable by `DefaultTrainer`, make `forward(input_dict)` return `{"loss": scalar_tensor, ...}` during training.
5. Return evaluator-facing keys where relevant, such as `seg_logits`, `cls_logits`, `point`, `pred_masks`, or `pred_logits`, and implement `postprocess` for the instance evaluators.
6. Use `build_criteria(criteria)` for standard loss lists, or document and implement task-specific loss computation in the model.
7. Import the new module in its family `__init__.py`, and ensure `pimm/models/__init__.py` imports that family.
8. Add a config or test that calls `build_model(dict(type=...))`; `tests/unit/test_panda_v2_models.py` checks the Panda registry names with `MODELS.get`.

Avoid relying on unregistered globals or non-serializable constructor defaults for models that need to round-trip through `save_pretrained` and `from_pretrained`.
The `model` section saved into `config.json` must reconstruct the architecture before weights are loaded.
The user guide's version of these steps is [Add a component](../../../docs/source/develop/add-component.md).

## Export Checklist

Before exporting a model:

- Verify that the model section of the saved config constructs the same architecture.
- Verify the state dict keys match that architecture under `strict=True`, or intentionally document why loading needs `strict=False`.
- Include `cfg`, `training_config`, or `config_path` when exporting from a checkpoint so training provenance is preserved.
- Prefer `safe_serialization=True` when `safetensors` is available.
- Run a local round trip with `pimm.from_pretrained(export_dir, return_metadata=True)`.
- For Hub export, confirm optional dependencies and authentication before calling `push_to_hub`.
- The user guide is [Export and publish](../../../docs/source/models/export.md).
