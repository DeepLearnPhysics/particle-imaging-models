"""Event classification and WAND event probes from point features."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pimm.models.losses import build_criteria
from pimm.models.utils import offset2batch
from pimm.models.utils.misc import scatter_mean
from pimm.models.utils.structure import Point

from pimm.models.builder import MODELS, build_model


@MODELS.register_module("EventClassifier")
class EventClassifier(nn.Module):
    """Classify events from a point backbone: the mean of each event's point features, then a linear head (an MLP
    with ``hidden_channels``), trained with ``criteria`` on the per-event label ``input_dict[label_key]``.
    ``pool`` is ``"mean"``, the only pooling. ``freeze_backbone`` trains only the head, the backbone in eval mode."""

    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone,
        criteria=None,
        label_key="event_label",
        hidden_channels=None,
        dropout=0.0,
        pool="mean",
        freeze_backbone=False,
    ):
        super().__init__()
        if pool != "mean":
            raise ValueError(f"EventClassifier pools by the mean only, got pool={pool!r}")
        self.backbone = build_model(backbone)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        if hidden_channels:
            self.cls_head = nn.Sequential(
                nn.Linear(backbone_out_channels, hidden_channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, num_classes),
            )
        else:
            self.cls_head = nn.Linear(backbone_out_channels, num_classes)
        self.criteria = build_criteria(criteria)
        self.label_key = label_key

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, input_dict, return_point=False):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            point = self.backbone(Point(input_dict)).upcast()  # features at the input points
        batch = point.batch if "batch" in point.keys() else offset2batch(point.offset)
        pooled = scatter_mean(point.feat.float(), batch, len(point.offset))
        logits = self.cls_head(pooled)
        result = dict(point=point) if return_point else dict()
        if self.label_key in input_dict.keys():
            result["loss"] = self.criteria(logits, input_dict[self.label_key].detach().long().view(-1))
            if not self.training:
                result["cls_logits"] = logits
        else:
            result["cls_logits"] = logits
        return result


class MomentReadout(nn.Module):
    """Whitened moment readout with learned weights: each site's scalar s = g(f), and the event's
    C^-1 [mean(q s) + c mean(q |q|^2)] (3,), q the sites' positions from their centroid, C = mean(q q^T).
    """

    def __init__(self, g):
        super().__init__()
        self.g, self.c = g, nn.Parameter(torch.zeros(1))

    def forward(self, feat, q, batch, n_events, cov, cubic):
        import torch_scatter

        m = torch_scatter.scatter(
            q * self.g(feat), batch, dim=0, dim_size=n_events, reduce="mean"
        )
        return torch.linalg.solve(cov, m + self.c * cubic)


@MODELS.register_module("WANDEventProbes")
class WANDEventProbes(nn.Module):
    """A frozen backbone with one linear and one MLP probe per WAND single-particle task,
    trained side by side on the same batches. Each head's loss is the mean over the batch's events of its task
    (``task_mask``; zero without any), and the losses are summed: the heads share no parameters and the backbone gets
    no gradient, so each trains as its own run would. Heads (``<probe>_<task>``, probe ``linear`` or ``mlp``; ``g`` an
    ``nn.Linear`` or DefaultSegmentorV2's MLP head, ``mlp_hidden_channels`` wide):

    - ``pid``: the signal's logit, g of the event's mean feature (binary cross-entropy);
    - ``momentum``: log(|p| / 1 GeV/c), g of the mean feature (squared error);
    - ``vertex`` / ``direction``: MomentReadout of g over the sites, positions in metres (vertex: plus the sites'
      centroid; squared error summed over the axes against the vertex in metres / the unit direction).

    Heads run in fp32. In evaluation the output holds ``probe_pred`` (head -> per-event prediction).
    """

    def __init__(
        self,
        backbone,
        backbone_out_channels,
        tasks,
        mlp_hidden_channels=256,
        coord_scale=18.1,
    ):
        super().__init__()
        self.backbone = build_model(backbone)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()
        self.tasks, self.coord_scale = [dict(t) for t in tasks], float(coord_scale)
        c = backbone_out_channels
        hidden = mlp_hidden_channels
        probes = dict(
            linear=lambda: nn.Linear(c, 1),
            mlp=lambda: nn.Sequential(
                nn.Linear(c, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.3),
                nn.Linear(hidden, 1),
            ),
        )
        self.heads = nn.ModuleDict(
            {
                f"{probe}_{task['name']}": (
                    MomentReadout(make())
                    if task["kind"] in ("vertex", "direction")
                    else make()
                )
                for probe, make in probes.items()
                for task in self.tasks
            }
        )
        self.head_task = {
            f"{probe}_{task['name']}": t
            for probe in probes
            for t, task in enumerate(self.tasks)
        }

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # frozen: fixed attention orders, no dropout
        return self

    def loss(self, kind, pred, input_dict, t, mask):
        if kind == "pid":
            return F.binary_cross_entropy_with_logits(
                pred[mask], input_dict["probe_label"][mask, t]
            )
        if kind == "momentum":
            return F.mse_loss(
                pred[mask], torch.log(input_dict["momentum"].view(-1)[mask] / 1000.0)
            )
        return ((pred[mask] - input_dict[kind][mask]) ** 2).sum(dim=1).mean()

    def forward(self, input_dict):
        import torch_scatter

        with torch.no_grad():
            point = self.backbone(Point(input_dict)).upcast()
        with torch.autocast(point.feat.device.type, enabled=False):
            feat = point.feat.float()
            batch = offset2batch(point.offset)
            n = len(point.offset)
            mean = scatter_mean(feat, batch, n)
            q = point.coord.float() * self.coord_scale
            centroid = torch_scatter.scatter(q, batch, dim=0, dim_size=n, reduce="mean")
            q = q - centroid[batch]
            cov = torch_scatter.scatter(
                (q[:, :, None] * q[:, None, :]).flatten(1),
                batch,
                dim=0,
                dim_size=n,
                reduce="mean",
            ).view(n, 3, 3)
            cov = cov + 1e-9 * cov.diagonal(dim1=1, dim2=2).sum(1)[
                :, None, None
            ] * torch.eye(3, device=cov.device)
            cubic = torch_scatter.scatter(
                q * (q * q).sum(1, keepdim=True),
                batch,
                dim=0,
                dim_size=n,
                reduce="mean",
            )
            pred, loss = {}, feat.new_zeros(())
            mask = input_dict["task_mask"].bool() if "task_mask" in input_dict else None
            for name, head in self.heads.items():
                t = self.head_task[name]
                task = self.tasks[t]
                if task["kind"] in ("vertex", "direction"):
                    pred[name] = head(feat, q, batch, n, cov, cubic) + (
                        centroid if task["kind"] == "vertex" else 0
                    )
                else:
                    pred[name] = head(mean)[:, 0]
                if mask is not None:
                    m = mask[:, t]
                    loss = loss + (
                        self.loss(task["kind"], pred[name], input_dict, t, m)
                        if m.any()
                        else 0.0 * pred[name].sum()
                    )
        out = dict() if self.training else dict(probe_pred=pred)
        if mask is not None:
            out["loss"] = loss
        return out
