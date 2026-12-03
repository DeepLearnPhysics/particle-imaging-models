"""FM4NPP's pretraining objective on its Mamba2 encoder."""

import torch
import torch.nn as nn

from pimm.models.builder import MODELS, build_model
from pimm.models.modules import PointModel
from pimm.models.utils.structure import Point

PAD = -100.0  # FM4NPP's marker for a missing neighbour


@MODELS.register_module("fm4npp-pretrain-v1m1")
class FM4NPPPretrain(PointModel):
    """From each hit, regress the normalized (eta, phi, r) of its ``k`` nearest neighbours among the hits after it in r.

    The loss is the MSE over the neighbours that exist. With ``event_weights``, each event's mean loss is weighted by
    the bin of ``event_weight_edges`` its hit count falls in, and the events are averaged; otherwise every neighbour
    in the batch counts once.
    """

    def __init__(self, backbone, k=30, event_weight_edges=None, event_weights=None):
        super().__init__()
        self.backbone = build_model(backbone)
        self.head = nn.Linear(self.backbone.embed_dim, 3 * k)
        self.k = k
        if (event_weight_edges is None) != (event_weights is None):
            raise ValueError("event_weight_edges and event_weights go together")
        if event_weights is not None and len(event_weight_edges) != len(event_weights) + 1:
            raise ValueError("event_weight_edges needs one more entry than event_weights")
        as_tensor = lambda v: None if v is None else torch.tensor(v, dtype=torch.float32)  # noqa: E731
        self.register_buffer("event_weight_edges", as_tensor(event_weight_edges), persistent=False)
        self.register_buffer("event_weights", as_tensor(event_weights), persistent=False)  # config, not weights

    @torch.no_grad()
    def neighbour_targets(self, pos, offset):
        """(N, 3k): for each hit, the positions of its k nearest later-in-r hits, nearest first; PAD where none."""
        target = pos.new_full((len(pos), self.k, 3), PAD)
        start = 0
        for end in offset.tolist():  # one event at a time: the distance matrix is (hits x hits)
            by_r = start + torch.argsort(pos[start:end, 2], stable=True)  # same r order as the encoder
            p = pos[by_r]
            n = len(p)
            dist = torch.cdist(p, p)
            # only hits later in r are candidates: blank out the diagonal and everything below it
            dist.masked_fill_(~torch.ones(n, n, dtype=torch.bool, device=p.device).triu(1), float("inf"))
            k = min(self.k, n - 1)
            if k > 0:
                d, j = dist.topk(k, dim=1, largest=False)  # infinite distance = fewer than k later hits
                target[by_r, :k] = torch.where(torch.isfinite(d)[..., None], p[j], target.new_tensor(PAD))
            start = end
        return target.flatten(1)

    def forward(self, data_dict):
        pos = data_dict["feat"][:, 1:4]  # normalized (eta, phi, r); the backbone replaces feat
        point = self.backbone(Point(data_dict))
        target = self.neighbour_targets(pos, point.offset)
        pred = self.head(point.feat)
        valid = target != PAD
        err = (pred - target).square() * valid  # (N, 3k), zero where the neighbour does not exist
        if self.event_weights is None:
            loss = err.sum() / valid.sum()
        else:  # mean over each event's valid entries, weighted by its hit-count bin, then the mean over events
            per_event = torch.zeros(len(point.offset), device=err.device).index_add_(0, point.batch, err.sum(1))
            counts = torch.zeros_like(per_event).index_add_(0, point.batch, valid.sum(1).float())
            hits = torch.diff(point.offset, prepend=point.offset.new_zeros(1)).float()
            weight = self.event_weights[torch.bucketize(hits, self.event_weight_edges, right=True) - 1]
            loss = (per_event / counts * weight).mean()
        return dict(loss=loss)
