# Datasets

pimm's built-in datasets are map-style PyTorch datasets that emit flat point-cloud dictionaries; the trainer also accepts iterable datasets.
`build_dataset(cfg)` uses the `DATASETS` registry, the selected dataset decodes samples and applies transforms, and collation produces the model-facing batch.
Use the user guides [Bring your own data](../../../docs/source/data/your-data.md), [Transforms](../../../docs/source/data/transforms.md), and [Add a component](../../../docs/source/develop/add-component.md) for implementation examples.

Jump to [registry and config](#registry-and-config), [data roots](#data-roots-and-downloads), [PILArNet reader](#pilarnet-reader), [iterable training](#iterable-training-contract), [detector datasets](#detector-datasets), or [transforms and collation](#transforms-and-collation).

## Registry And Config

`pimm/datasets/builder.py` defines `DATASETS = Registry("datasets")`.
Dataset classes register with `@DATASETS.register_module()`, and the `type` in a config selects the registered class.
Import new dataset modules through `pimm/datasets/__init__.py` so their decorators run in fresh and resumed processes.
Config-side import statements are not a reliable registration mechanism for saved experiments; see [config-system.md](config-system.md).

The package imports `DefaultDataset`, `ConcatDataset`, `PILArNetH5Dataset`, `TPCpp10MDataset`, `JAXTPCDataset`, `LUCiDDataset`, `NEXTH5Dataset`, `WANDRingSitesDataset`, `WANDProbeDataset`, and `SpherePriorDataset`, then the transform package.
Use `pimm/datasets/__init__.py` as the current inventory.
A decorator in an otherwise unimported module does not populate the registry by itself.

Dataset constructor dictionaries live under `data`:

```python
data = dict(
    num_classes=5,
    ignore_index=-1,
    names=["shower", "track", "michel", "delta", "led"],
    train=dict(
        type="PILArNetH5Dataset",
        revision="v3_extra",
        split="train",
        transform=transform,
        min_points=1024,
    ),
    val=dict(
        type="PILArNetH5Dataset",
        revision="v3_extra",
        split="val",
        transform=val_transform,
        max_len=1000,
    ),
)
```

The transform variables in this example are ordered lists of registered transform configs, never a prebuilt `Compose`.
`data.num_classes`, `data.ignore_index`, and `data.names` are task metadata; they are not automatically forwarded to every dataset constructor.
Global batch sizes and worker counts belong at the top level of the training config, where runtime setup derives the per-rank values.
`split`, `loop`, `max_len`, `test_mode`, and `test_cfg` have dataset-specific semantics, so inspect the selected constructor before swapping dataset types.

`max_len` keeps the first `max_len` events of the index, so every training seed sees the same labeled subset.
`subset_seed` (`PILArNetH5Dataset`, `TPCpp10MDataset`, and `WANDRingSitesDataset`) keeps a seeded draw instead.
The PILArNet readers keep `default_rng(subset_seed).permutation(N)[:max_len]` of the index, and their overlay donors come from the same selected events.
`WANDRingSitesDataset` accepts `subset_seed` only for `split="train"`, where it shuffles the train order with that seed instead of seed 0.
`NEXTH5Dataset` has `subset=(seed, start, stop)` instead, which keeps positions `[start, stop)` of a seeded permutation of the selected events.

Fragmented test items (`test_mode=True` with a `test_cfg`) exist only in `DefaultDataset`, `JAXTPCDataset`, and `LUCiDDataset`, which assemble them with `build_test_fragments` in `pimm/datasets/test_fragments.py`.
`PILArNetH5Dataset` and `TPCpp10MDataset` assert `test_mode=False`, and `NEXTH5Dataset` and `WANDRingSitesDataset` raise `NotImplementedError`.

## Generic Wrappers

`DefaultDataset` in `pimm/datasets/defaults.py` reads per-event directories of `.npy` assets from a split subdirectory or a JSON split file under `data_root`.
Its recognized assets are `coord`, `color`, `normal`, `strength`, `segment`, `instance`, and `pose`.
It fills missing segmentation and instance labels with `-1`.

`ConcatDataset` builds child configs and flattens their samples into a shared map-style index of `(dataset_index, local_index)` pairs.
It requires the children's indexing contract; an iterable stream cannot be substituted just because it yields the same dictionary keys.

`MultiDatasetDataloader` in `pimm/datasets/dataloader.py` takes a `ConcatDataset`, builds one loader per child so each batch comes from one source, uses the first child to define the epoch, and interprets child `loop` values as sampling ratios.
`MultiDatasetTrainer` in `pimm/engines/train.py` is meant to build it, but its `build_train_loader` imports `MultiDatasetDataloader` from `pointcept.datasets`, which pimm does not depend on; fix or check that import before relying on the trainer.

## Data Roots And Downloads

`CATALOG` in `pimm/datasets/catalog.py` lists the datasets that `pimm datasets download` fetches from the Hugging Face Hub: `pilarnet-m`, `pilarnet-m-mini`, `tpcpp-10m`, `wand-sk-like`, and `next-aiss`.
`pimm datasets list` prints the catalog, and `pimm datasets download <name>` calls `huggingface_hub.snapshot_download`; `--split` restricts the splits and `--output-dir` chooses the destination.
The `pilarnet-m` entry downloads the `v3_extra` branch of `DeepLearnPhysics/PILArNet-M`.
After a download, the command offers to extract the `next-aiss` tar parts and, for the TPCpp-10M unlabeled split, to run `python -m pimm.datasets.preprocessing.tpcpp10m`.

`resolve_data_root(name, data_root)` returns the first existing directory among the configured `data_root`, `$PIMM_DATA_ROOT/<name>`, and pimm's dataset cache (`CACHE` in the same module).
Otherwise it raises `FileNotFoundError` naming the download command.
`PILArNetH5Dataset`, `TPCpp10MDataset`, `NEXTH5Dataset`, and the WAND datasets resolve their roots this way; `DefaultDataset`, `JAXTPCDataset`, and `LUCiDDataset` use `data_root` as given.
To add a downloadable dataset, add a `CATALOG` entry and call `resolve_data_root` once in its constructor.

## PILArNet Reader

`pimm/datasets/pilarnet/` is a package with shared decoding, the default transform, and overlay logic:

- `decode.py`: `decode_event`, `resolve_revision`, `map_instance_ids`, `V3_EXTRA_KEYS`, and `DEFAULT_LABEL_PRIORITY`.
- `default.py`: `default_transform`, the preset a reader uses when it is given no transform.
- `h5.py`: `PILArNetH5Dataset`, map-style HDF5 event indexing.
- `overlay.py`: `PILArNetOverlayMixin`, shared with `TPCpp10MDataset` and `WANDRingSitesDataset`.

`PILArNetH5Dataset` discovers `*<split>/*.h5` beneath its data root, filters the event index by `min_points` and `max_points`, and opens persistent HDF5 handles lazily in each worker.
Per-event point counts come from a `<shard>_points.npy` file next to each shard when present and are otherwise counted while the index is built.
`TPCpp10MDataset` subclasses it, replacing file discovery and `get_data` while keeping the index, `subset_seed`, and overlay behavior.

### Revisions

`resolve_revision` accepts `v2`, `v3`, and `v3_extra`; `PILArNetH5Dataset` defaults to `v3_extra`, and other values raise `ValueError`.
The layouts differ: v2 uses the historical width-five `cluster_extra` table, v3 uses the width-six truth layout, and v3_extra also reads the `cluster_extra_2` lineage/momentum and `interaction_extra` vertex tables.
Inspect `decode_event` for field meanings and units when changing physics targets.

### Raw And Transformed Samples

The reader uses `default_transform()` from `pilarnet/default.py` when `transform=None`.
Pass `transform=[]` when inspecting raw decoded arrays.
The default pipeline normalizes coordinates, log-scales energy, applies `GridSample`, converts to tensors, and collects `feat` from `coord` and `energy`.
It collects `coord`, `grid_coord`, `energy`, and the truth keys `segment_motif`, `segment_pid`, `segment_interaction`, `instance_particle`, and `instance_interaction`; `copy=` adds a `Copy` step and `extra_keys=` collects more keys.
An explicit transform list replaces that default pipeline.

Raw decoded keys include `coord`, `energy`, `segment_motif`, `segment_pid`, `instance_particle`, `instance_interaction`, `segment_interaction`, `momentum`, `vertex`, and `is_primary`, plus `name`, `split`, and `revision`.
For the v3 family, `V3_EXTRA_KEYS` adds point-aligned `mass`, `px`, `py`, `pz`, `momentum_vector`, `momentum_vec` (unit normalized), `true_energy`, `parent_pdg`, `parent_track_id`, `interaction_vertex`, and the derived `is_primary_4cls` (primary, Michel, delta, other secondary).
The decoder emits these keys for base v3 too, with `-1` sentinels where the tables are absent, but the default transform does not collect them; opt in with `default_transform(extra_keys=V3_EXTRA_KEYS)`.
Geometric transforms move a valid point-aligned `vertex` with the coordinates automatically.
For other targets, declare `momentum_vec` under `aux_direction_keys`, `momentum_vector` under `aux_vector_keys`, and `interaction_vertex` under `aux_position_keys` (set through the `Update` transform).

For motif segmentation, make the conventional model label explicit before collection, with `Copy` or `JointLabel`:

```python
dict(type="Copy", keys_dict={"segment_motif": "segment"})
```

Map-style PILArNet readers share optional event overlay through `PILArNetOverlayMixin`.
Overlay offsets instance IDs, can rotate additional events in 90-degree increments (`overlay_rotate_90`), and can deduplicate coincident voxels by motif priority (`overlay_dedup`): track, shower, Michel, delta, then low-energy deposit.
`overlay_max_instances` redraws donors that would exceed a per-key instance cap.

## Iterable Training Contract

`Trainer._build_stateful_train_loader` in `pimm/engines/train.py` handles both dataset kinds:

| Dataset kind | Training loader behavior |
| --- | --- |
| Map-style | `StatefulDataLoader` with the rank-aware `StatefulRandomSampler`. |
| `torch.utils.data.IterableDataset` | `StatefulDataLoader` without a sampler and with `drop_last=True`. |

No dataset in this tree is iterable; the contract below applies to a new streaming reader.
An iterable dataset owns its shuffling and partitioning across distributed ranks and DataLoader workers.
The trainer does not add map-style sampling to the stream.
`set_dataloader_epoch` in `pimm/datasets/stateful.py` calls the sampler's `set_epoch`, or the dataset's `set_epoch` when the loader has no sampler.

The trainer needs a common number of iterations per epoch on every rank.
Set a positive top-level `iters_per_epoch`, or provide a dataset `num_samples()` method from which `Trainer._iters_per_epoch` derives:

```text
num_samples // world_size // batch_size_per_gpu // gradient_accumulation_steps
```

The trainer caps iteration at that count, so each rank's stream must supply enough complete batches.
The stateful loader participates in checkpoint saving and restoration, but a new reader's exact stream-resume behavior also depends on its iterator and worker state.
Verify the resume contract when adding a streaming reader instead of assuming that the map-style sampler guarantee covers it.
Streaming support in the training loader does not imply support in the validation loader or testers; inspect those paths before using an iterable dataset for evaluation.

## Detector Datasets

Dataset classes choose the model-facing modality and labels; reader classes discover files and decode raw detector records.
Readers under `pimm/datasets/readers/` (`JAXTPCSegReader`, `JAXTPCRespReader`, `JAXTPCCorrReader`, `JAXTPCLablReader`, `LUCiDSegReader`, `LUCiDSensorReader`) expose `read_event`, `__len__`, and `close`, and open HDF5 handles lazily.
They are built by datasets rather than through the dataset registry and do not apply training transforms.
The user-facing reference for the Hub datasets is [Supported detectors](../../../docs/source/data/datasets.md).

### TPCpp-10M

`TPCpp10MDataset` (`pimm/datasets/tpcpp10m.py`) reads the release's `labeled/{train,validation,test}` and `unlabeled` `.npz` shards and emits the `PILArNetH5Dataset` item keys with `revision="v2"`.
Labeled splits are inflated into memory at construction; the unlabeled shards are memory-mapped from uncompressed `.data.npy` copies that `python -m pimm.datasets.preprocessing.tpcpp10m <data_root>` writes once.
`segment_pid` holds the particle class, `instance_particle` the track, `segment_motif` is 4 for noise points and 1 otherwise, and `momentum` and `vertex` are zeros.
A labeled event's points are sorted by track id.
Overlay rotation and deduplication default to off because they are meant for the LArTPC voxel grid.

### WAND

`WANDRingSitesDataset` (`pimm/datasets/wand.py`) builds water-Cherenkov hit sites: each PMT's charge is summed and its earliest time kept, and hit PMTs sharing a voxel of the PMT lattice (`grid_size` in `coord / coord_scale` units) merge into one site positioned at a PMT drawn with the event's seed.
Times are relative to first light, and ring truth (`inst_pe` per ring, `ring_pid`, `ring_valid`, `ring_momentum`, `ring_direction`, `ring_vertex`, `ring_anc_id`, `ring_anc_pdg`) is summed onto sites, so a site can belong to several rings.
It emits `grid_coord` itself, so its configs have no `GridSample`; features come from config transforms such as `LogTransform`, `FourierTime`, and `Collect` with the constant `hit` and `hidden` columns.
`split="train"` reads the pretraining pool listed in `metadata/subset_train_over1024.npy`, or every training event from `metadata/event_index.npz` with `all_train_events=True`; `val` and `test` read every event of the split in file order, with `config` choosing the event set.
When `<split>/<config>_packed/` exists, the reader opens its pack files instead of the per-shard files, and every HDF5 file is opened with a 1 MB metadata cache so loader workers do not grow without bound.
Training augmentation (`random_rotation`, `random_flip`) acts on the PMT-level event and rebuilds its sites, and mixing (`overlay_prob`) overlays a donor event at the PMT level up to `max_rings`.
`WANDProbeDataset` restricts the same reader to the single-particle events of a pools `.npz` and adds per-event `task_mask`, `probe_label`, `vertex`, `direction`, and `momentum` for `WANDEventProbes`.

### NEXT

`NEXTH5Dataset` (`pimm/datasets/next_h5.py`) reads the NEXT-AISS release: per-part directories of PyTables HDF5 files whose flat `MC/hits/table` stores events contiguously.
It parses the table with `h5py` directly and caches one event index per source in `index_cache_dir`, else `$PIMM_NEXT_INDEX_CACHE`, else pimm's default cache; the index invalidates itself when file sizes or modification times change.
`configs` entries (`name`, `label`, `pattern`, `data_root`, `max_events`) are ordered, and the random holdout is seeded by `holdout_seed` plus the list position, so a source shared between train and probe datasets must sit at the same position in both.
`split` is `train`, `holdout` or `val` (the holdout events), or `all`.
Samples carry `coord` (mm), `energy` (MeV), `event_label`, `config_id`, `name`, and `split`, and the dataset exposes `datasets`, `data_list`, and `split` for the event-probe evaluators.
Scales differ from PILArNet, so configs must re-derive `NormalizeCoord`, `GridSample`, and `LogTransform`; see `configs/panda/v2/next-aiss/`.
`event_filter` takes transform configs run on each raw event before `transform`; events they return `None` for are dropped at construction, and the verdicts are cached next to the event index.
`NEXTTopologyCut` (`pimm/datasets/transform/detector.py`) is NEXT's fiducial and single-track selection and belongs in `event_filter`, never in `transform`, because collation does not skip `None`.
`KekicVoxelize` builds the sparse input of the `KekicSparseResNet` baseline in `pimm/models/next/kekic_resnet.py`.

### JAXTPC

`JAXTPCDataset` combines `seg`, `resp`, `corr`, and `labl` readers from co-indexed modality shards; its length is the minimum event count across the active readers.
With `seg`, canonical `coord` is the 3D deposit position.
Without `seg`, labeled correspondence or wire response produces 2D coordinates with `plane_id` instead.
Secondary modalities retain namespaced keys such as `resp_*` and `corr_*`.
`labl` supplies a track-ID lookup table.
For 2D labels, correspondence from `corr` is needed to associate that lookup with response points; `resp` plus `labl` alone produces no `segment`.
`label_key` chooses the labl field used as the semantic target.
Inspect `pimm/datasets/jaxtpc_dataset.py` when changing modality precedence or label fusion.

### LUCiD

`LUCiDDataset` combines segment and sensor readers.
Sensor `output_mode="response"` emits one entry per PMT; `"labels"` emits sparse per-particle sensor hits with `segment` and `instance`; `"separate"` retains raw reader fields.
PMT coordinates are 3D when positions are available; otherwise the dataset emits a 1D sensor index.
Check the actual coordinate dimension before selecting spatial transforms.

### Sphere Prior

`SpherePriorDataset` (`pimm/datasets/sphere_prior/`) generates deterministic synthetic scenes for training the Panda V2 detector's decoder without an encoder.
Each item is a seeded function of `(seed, split, index)`: 2,048 unit-norm 256-channel `feat` rows with exclusive instance labels, zero `coord`, and overlap-loss targets (`inst_pe`, `ring_valid`, `inst_class`).
It takes `length`, `split` (`train`, `val`, or `test`), and `seed`, and applies no transforms.
`geometry.py` holds the cap-oracle statistics that `SpherePriorEvaluator` reports.

## Transforms And Collation

Transforms live under `pimm/datasets/transform/`.
`TRANSFORMS` is defined in `transform/common.py`, and `Compose` in `transform/base.py` builds an ordered list of transform configs.
`transform/__init__.py` imports every module, so importing `pimm.datasets` registers them:

- `base.py`: `Collect`, `Copy`, `Update`, `ToTensor`, `JointLabel`.
- `spatial.py`: coordinate normalization, augmentation, sampling, and cropping, including `NormalizeCoord`, `CenterShift`, `RandomRotate`, `RandomFlip`, `RandomScale`, `RandomJitter`, `RandomDropout`, `GridSample`, `SphereCrop`, and `ShufflePoint`.
- `color.py`: feature transforms, including `LogTransform`, `RelativeLogNormalize`, `MomentumTransform`, `EnergeticTranslation`, `EnergyJitter`, and RGB transforms such as `ChromaticJitter` and `NormalizeColor`.
- `multiview.py`: `ContrastiveViewsGenerator`, `MultiViewGenerator`, `MixedScaleGeometryMultiViewGenerator`.
- `instance.py`: `ComputeAnchors`, `InstanceParser`, `LocalCovarianceFeatures`.
- `detector.py`: `PDGToSemantic`, `FourierTime`, `BinaryLabel`, `NEXTTopologyCut`, `KekicVoxelize`, `RescaleTotal`.
- `preparation.py`: `SonataPreparation`.

A representative explicit PILArNet pipeline is:

```python
transform = [
    dict(type="NormalizeCoord", center=[384.0, 384.0, 384.0], scale=768.0 * 3**0.5 / 2),
    dict(type="GridSample", grid_size=0.001, hash_type="fnv", mode="train", return_grid_coord=True),
    dict(type="LogTransform", min_val=0.01, max_val=20.0, keys=("energy",)),
    dict(type="Copy", keys_dict={"segment_motif": "segment"}),
    dict(type="ToTensor"),
    dict(
        type="Collect",
        keys=("coord", "grid_coord", "segment"),
        feat_keys=("coord", "energy"),
    ),
]
```

Choose preprocessing values to match the target model or checkpoint; this example is a pipeline shape, not a substitute for the preset in `pilarnet/default.py` or a recipe under `configs/`.
Point-aligned arrays must follow the same selected indices.
Subsampling transforms use `index_operator` in `transform/common.py`, which only indexes `index_valid_keys`; include newly introduced point fields there (through `Update`) before subsampling.
Geometric transforms may also need to update auxiliary position or direction fields according to their meaning.

Keep NumPy-based geometry and filtering before `ToTensor`.
`Collect` selects output keys, builds feature tensors from `*_keys`, and creates offsets from `offset_keys_dict`, defaulting to `offset` from `coord`.
Copy or map task labels to the keys expected by the model before collection.

`DefaultSegmentorV2` predicts the original points in evaluation, and `InstanceSegmentationEvaluator(panoptic_selection=True)` scores the stored hits.
Their evaluation pipelines copy each label to `origin_<label>` before `GridSample(return_inverse=True)` and collect `inverse` with `offset_keys_dict=dict(offset="coord", origin_offset="inverse")`; see `configs/panda/v2/pilarnet-m/semseg-panda-v2m1-0b-frozen.py`.

`pimm/datasets/utils.py` defines the collators:

| Function | Behavior |
| --- | --- |
| `collate_fn` | Concatenates tensor leaves, keeps strings as lists, recursively collates mappings, and turns every key containing `offset` into cumulative offsets. |
| `point_collate_fn` | Calls `collate_fn` and, with probability `mix_prob`, merges pairs of clouds by adjusting instance IDs and offsets. |
| `inseg_collate_fn` | Flattens per-sample query lists before calling `collate_fn`. |

Mapping keys beginning with `_` are excluded from collation.
A value whose type has a callable `collate` attribute is collated by that function, `collate(samples, batch)`, after the other keys; `SamplePlan` in `preparation.py` uses this hook.
The default trainer passes `mix_prob` to `collate_fn`, which ignores it; pairwise mixing lives in `point_collate_fn`, which `MultiDatasetDataloader` uses.
`InsegTrainer` selects `inseg_collate_fn`.

Model-facing batches commonly contain packed tensors:

```python
{
    "coord": Tensor[total_points, D],
    "grid_coord": Tensor[total_points, 3],
    "feat": Tensor[total_points, C],
    "offset": Tensor[batch_size],
    "segment": Tensor[total_points],  # For a supervised point-label task.
}
```

`offset` is cumulative: events with 100, 150, and 80 points produce `[100, 250, 330]`.
Check event-level labels, point-level labels, and offset keys separately when introducing a new target, because they use different alignment conventions.
[Event format](../../../docs/source/data/event-format.md) shows one event and one batch.

## Prepared Self-Distillation Views

`SonataPreparation` in `pimm/datasets/transform/preparation.py` prepares batches for `panda-ssl-v2m1`, which raises on a training batch without its `sonata_plan`.
Append it to the training transforms after `Collect` and the multiview generator, and pass it the model's config (`SonataPreparation(model=...)`), which it reads through `self_distillation_settings` in `pimm/models/panda_v2/panda_ssl_v2m1.py`.
In the worker it draws a random priority for each cubic `mask_size` patch of each global view and stores a per-sample `SamplePlan`.
`SamplePlan.collate` then masks the lowest-priority `mask_ratio` of the batch's patches, keeps at least one patch of every view visible, merges each view's rows into voxel sites, pools them with the encoder's own `pool` up to the loss level, and finds nearest-neighbour matches with `scipy.spatial.cKDTree`.
The resulting plan carries the teacher, student, and local sites and the mask, roll-mask, and local matches.
`PandaV2SelfDistillation.check_plan` compares the plan's settings with the model's own and its backbones' strides and raises on any difference; collation raises when samples in one batch carry different settings or grid sizes.
Put any coordinate selection or mixing before preparation, because a plan belongs to that batch's unchanged geometry.
