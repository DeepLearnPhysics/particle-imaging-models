# Supported detectors

Each reader is a registered dataset class; you select one in a config with `type` under `data.train`, `data.val` and `data.test`.

| Dataset `type` | Detector | Source |
|---|---|---|
| `PILArNetH5Dataset` | LArTPC, PILArNet-M simulation | HDF5 shards |
| `TPCpp10MDataset` | sPHENIX TPC, TPCpp-10M simulation | the release's `.npz` files |
| `WANDRingSitesDataset` | water Cherenkov, WAND SK-like simulation | HDF5 shards of PMT hits and truth |
| `NEXTH5Dataset` | high-pressure xenon TPC, NEXT-AISS simulation | the release's HDF5 files |
| `DefaultDataset` | any | one directory of `.npy` files per event |
| `ConcatDataset` | — | several datasets as one |

## Download

`pimm datasets list` prints the datasets you can download, and `pimm datasets download <name>` fetches one from the Hugging Face Hub; `--split` restricts the download to some splits. The command asks how many download workers to use. Files go to `--output-dir`, else to `$PIMM_DATA_ROOT/<name>`, else to `~/.cache/pimm/datasets/<name>`; when you choose a folder of your own, the command offers to add `PIMM_DATA_ROOT` to your shell configuration.

| Name | Source | License | Size | Download | After the download |
|---|---|---|---|---|---|
| `pilarnet-m` | [DeepLearnPhysics/PILArNet-M](https://huggingface.co/datasets/DeepLearnPhysics/PILArNet-M) | Apache 2.0 | 168 GB, test split 7 GB | `pimm datasets download pilarnet-m` | — |
| `pilarnet-m-mini` | [DeepLearnPhysics/PILArNet-M-mini](https://huggingface.co/datasets/DeepLearnPhysics/PILArNet-M-mini), 120 events of PILArNet-M | Apache 2.0 | 16 MB | `pimm datasets download pilarnet-m-mini` | — |
| `tpcpp-10m` | [DeepLearnPhysics/tpcpp-10m](https://huggingface.co/datasets/DeepLearnPhysics/tpcpp-10m), mirror of [Zenodo 16970029](https://doi.org/10.5281/zenodo.16970029) | CC BY 4.0 | 119 GB, labeled splits 1 GB | `pimm datasets download tpcpp-10m` | for `unlabeled`, write the shards uncompressed (139 GB more); the command offers to run it |
| `wand-sk-like` | [DeepLearnPhysics/wand-sk-like](https://huggingface.co/datasets/DeepLearnPhysics/wand-sk-like) | CC BY 4.0 | 328 GB, train 306 GB | `pimm datasets download wand-sk-like` | — |
| `next-aiss` | [DeepLearnPhysics/next-aiss](https://huggingface.co/datasets/DeepLearnPhysics/next-aiss), mirror of [Zenodo 18927784](https://doi.org/10.5281/zenodo.18927784) | CC BY 4.0 | 16 GB in 20 tar parts | `pimm datasets download next-aiss` | extract the parts; the command offers to do it and keeps the `.tar` files |

A dataset class looks for its files in the config's `data_root` (the recipes use `data/<name>`), then in `$PIMM_DATA_ROOT/<name>`, then in `~/.cache/pimm/datasets/<name>`. To add a dataset, you add an entry to `CATALOG` in `pimm/datasets/catalog.py` and call `resolve_data_root` once in its class.

## PILArNet-M

pimm reads PILArNet-M at revision `v3_extra`, which adds momentum vectors, particle lineage and interaction-vertex tables to the earlier revisions. For an older local copy, you set `revision` to `v2` or `v3`; `v1` is rejected. `DeepLearnPhysics/PILArNet-M-mini` is a 120-event sample in the `v3` layout, so you read it with `revision="v3"`.

| Option | Default | Effect |
|---|---|---|
| `split` | `"train"` | split directory, or a list of them |
| `min_points` | `0` | events with fewer points are skipped; the pretraining recipes set `1024` |
| `max_len` | `-1` | cap on the number of events |
| `energy_threshold` | `0.13` | points at or below this energy are dropped |
| `remove_low_energy_scatters` | `False` | the low-energy-deposit cluster is dropped |
| `overlay_n_events` | `1` | number of events overlaid into one point cloud |

## TPCpp-10M

`TPCpp10MDataset` reads TPCpp-10M, simulated proton-proton collisions in an sPHENIX-like Time Projection Chamber ([Li et al., 2025](https://doi.org/10.5281/zenodo.16970029), CC BY 4.0), from the files of the original release. The labeled splits are read from their `.npz` files as they are. The unlabeled shards are compressed, so before pretraining you write their points uncompressed once, which lets the dataset memory-map them (`pimm datasets download` offers to run this):

```bash
uv run python -m pimm.datasets.preprocessing.tpcpp10m data/tpcpp-10m --workers 8   # about 139 GB more
```

This writes `unlabeled/spacepoints_NNN.data.npy` next to each `spacepoints_NNN.npz`; an interrupted run can be restarted. Reading the `unlabeled` split without these files raises an error naming the command.

The splits are the release's: `train`, `validation` and `test` hold 70,000, 13,000 and 7,000 labeled events, and `unlabeled` holds 10,000,000. Items have the keys of `PILArNetH5Dataset` with `revision="v2"`: `segment_pid` holds the particle class (0 other, 1 pion, 2 kaon, 3 proton, 4 electron; 5 for unlabeled events), `instance_particle` the track, and `segment_motif` is 4 for noise points and 1 otherwise. The options are `min_points`, `max_points`, `max_len`, `subset_seed`, `loop` and the event overlay, as in `PILArNetH5Dataset`.

## WAND SK-like

`WANDRingSitesDataset` reads WAND SK-like, simulated events in a Super-Kamiokande-like water Cherenkov detector, released with Panda V2 (CC BY 4.0). An event is the set of photomultiplier tubes (PMTs) that recorded light. The dataset sums each PMT's charge, keeps its earliest time, and merges the hit PMTs in each voxel of a lattice (`grid_size`, on coordinates divided by `coord_scale` metres) into one site. Each particle that lit at least `min_ring_hits` PMTs is a ring, an instance with its particle type, momentum, direction and vertex; rings overlap, so a site belongs to every ring that put charge on it.

`split` is `"train"`, `"val"` or `"test"`. The training events are read from the packed copy in `train/config_01_packed/`. By default, `"train"` holds the events with more than 1,024 hit PMTs, in the order the pretraining drew them, and `all_train_events=True` reads every training event, as the fine-tuning recipes do. For `"val"` and `"test"`, `config` picks one of two event sets: `"config_01"`, from the same simulation as the training events, or `"multi_primary"`, the fine-tuning validation and test sets.

| Option | Default | Effect |
|---|---|---|
| `config` | `"config_01"` | event set of `val` and `test` |
| `max_len` | `-1` | the first events are kept |
| `max_rings` | `32` | ring slots per event |
| `min_ring_hits` | `3` | PMTs a particle must light to be a ring |
| `coord_scale` | `18.1` | metres per coordinate unit |
| `grid_size` | `0.03` | site voxel, in coordinate units |
| `overlay_prob` | `0.0` | probability of mixing a second event in |
| `random_rotation`, `random_flip` | `None`, `0.0` | training augmentation, applied before the sites are built |

`WANDProbeDataset` reads the single-particle events in `probes/`, on which the kinematics recipe probes the vertex, direction and momentum of electrons and muons.

## NEXT-AISS

`NEXTH5Dataset` reads NEXT-AISS, simulated 0νββ signal and ²¹⁴Bi background events in high-pressure xenon gas ([Mistry and the NEXT Collaboration, 2026](https://doi.org/10.5281/zenodo.18927784), CC BY 4.0), from the HDF5 files of the extracted tar parts. Each event carries its hits, `coord` in millimetres and `energy` in MeV, and `event_label`. The total energy of every event lies in the Qββ window, so the two classes differ only in topology. `configs` names the sources and their labels:

```python
configs = [dict(name="Bi", label=0, pattern="Bi_part_*"), dict(name="0nubb", label=1, pattern="0nubb_part_*")]
```

The release has no splits. `holdout_events_per_config` reserves events of each source at random for `split="val"`, `split="train"` holds the rest, and `subset=(seed, start, stop)` keeps the slice `[start, stop)` of a seeded permutation of those. The Panda V2 recipes hold out 5,000 events of each source, keep the events with at least 512 hits (`min_points=512`), pretrain on `subset=(0, 0, 1000000)` and test on every other training event, `subset=(0, 1000000, None)`.

| Option | Default | Effect |
|---|---|---|
| `holdout_events_per_config` | `0` | events of each source reserved for `val` |
| `holdout_seed` | `0` | seed of the holdout draw |
| `min_points` | `0` | events with fewer hits are skipped |
| `subset` | `None` | slice of a seeded permutation |
| `event_filter` | `None` | transforms that drop events, e.g. `NEXTTopologyCut`, NEXT's fiducial and single-track selection |
| `max_per_source` | `-1` | the first events of each source are kept |
| `preload` | `False` | every selected event's hits are read into memory once, so loader workers open no files |
| `index_cache_dir` | `None` | folder of the event index, which the first build writes; else `$PIMM_NEXT_INDEX_CACHE`, else `~/.cache/pimm/next_event_index` |

## Your own format

For `DefaultDataset` and for writing a reader, see [Bring your own data](your-data.md).
