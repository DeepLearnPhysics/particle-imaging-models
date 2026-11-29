# PoLAr-MAE

PoLAr-MAE is a transformer pretrained on LArTPC point clouds by masked point modeling: groups of points are hidden, and the model is trained to reconstruct their positions and energies. Paper: [arXiv:2502.02558](https://arxiv.org/abs/2502.02558). Project page: [youngsm.com/polarmae](https://youngsm.com/polarmae).

## Released checkpoints

| Checkpoint | Model | Output |
|---|---|---|
| `PoLAr-MAE-Pretrain` | `PoLAr-MAE` | `loss`, `chamfer_loss`, `energy_loss`, `mean_points`, `mean_groups` |
| `PoLAr-MAE-Semantic` | `PoLArMAE-SemSeg` | `seg_logits`, shape (N, 4) |

Semantic classes, in output order: shower, track, Michel, delta. You can run both models on CPU as well as CUDA.

## Input pipeline

Coordinates are centered and scaled inside the semantic model. The semantic model's recipe has no grid sampling, and its energy log scale has a higher floor than Panda's:

```python
from pimm.datasets.transform import Compose

polarmae_semantic_transform = Compose([
    dict(type="LogTransform", min_val=0.13, max_val=20.0),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("coord",), feat_keys=("coord", "energy")),
])
```

The pretraining recipe has `NormalizeCoord(center=[384, 384, 384], scale=665.1076)` for coordinates and `LogTransform(min_val=0.01, max_val=20.0)` for energies.

## Recipes

| Recipe | Trained |
|---|---|
| `polarmae/pretrain-polarmae-pilarnet` | PoLAr-MAE, from scratch, with masked point modeling |
| `polarmae/semseg/semseg-polarmae-pilarnet-fft` | the whole semantic model |
| `polarmae/semseg/semseg-polarmae-pilarnet-peft` | the semantic head only (`freeze_encoder=True`) |
| `polarmae/semseg/semseg-polarmae-pilarnet-fft-reproduce` | one epoch, set up for the released semantic checkpoint |

## Cite

```bibtex
@misc{young2025particletrajectoryrepresentationlearning,
  title         = {Particle Trajectory Representation Learning with Masked Point Modeling},
  author        = {Sam Young and Yeon-jae Jwa and Kazuhiro Terao},
  year          = {2025},
  eprint        = {2502.02558},
  archivePrefix = {arXiv},
  primaryClass  = {hep-ex},
  doi           = {10.48550/arXiv.2502.02558}
}
```
