"""FM4NPP's point-classification head (its AttentionHead) on a frozen FM4NPP encoder."""

import torch
import torch.nn as nn

from pimm.models.builder import MODELS, build_model
from pimm.models.modules import PointModel
from pimm.models.utils.structure import Point


class AttentionHead(nn.Module):
    """FM4NPP's AttentionHead with a frozen backbone (train/downstream/model.py, one self-attention block, no FFN).

    Mixes the encoder's layer outputs with learned softmax weights, projects them to ``embed_dim``, runs one pre-norm
    self-attention block over each event's hits and classifies every hit. Initialized as FM4NPP's trainer does.
    """

    def __init__(self, width, depth, num_classes, embed_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.ones(depth))
        self.input_proj = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, embed_dim))
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.RMSNorm(embed_dim, eps=1e-5)
        self.mlp = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(embed_dim, num_classes))
        # FM4NPP's trainer initializes by parameter name: every parameter of its self-attention block (named SA_layers)
        # matches its "A" rule, uniform in +-0.1/3; the remaining biases are zeroed
        with torch.no_grad():
            for p in (*self.attn_norm.parameters(), *self.attn.parameters()):
                p.uniform_(-0.1 / 3, 0.1 / 3)
            for linear in (self.input_proj[1], self.mlp[1], self.mlp[4]):
                linear.bias.zero_()

    def forward(self, layer_feats, offset):
        """``layer_feats``: (N, depth, width) for the hits of all events, event by event; returns (N, num_classes)."""
        x = self.input_proj(torch.einsum("nlc,l->nc", layer_feats, self.layer_weights.softmax(0)))
        # each event as one padded sequence, so attention stays within the event
        counts = torch.diff(offset, prepend=offset.new_zeros(1))
        event = torch.repeat_interleave(torch.arange(len(counts), device=x.device), counts)
        slot = torch.arange(len(x), device=x.device) - (offset - counts)[event]
        seq = x.new_zeros(len(counts), int(counts.max()), x.shape[1])
        seq[event, slot] = x
        pad = torch.ones(seq.shape[:2], dtype=torch.bool, device=x.device)
        pad[event, slot] = False
        h = self.attn_norm(seq)
        seq = seq + self.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        return self.mlp(self.norm(seq[event, slot]))


@MODELS.register_module("fm4npp-semseg-v1m1")
class FM4NPPSegmentor(PointModel):
    """Classify every hit with FM4NPP's AttentionHead on a frozen ``fm4npp-encoder-v1m1``; cross-entropy on
    ``segment``. In evaluation, also returns ``seg_logits`` and ``segment`` for the semantic-segmentation hooks."""

    def __init__(self, backbone, num_classes, embed_dim=256, num_heads=4, dropout=0.1):
        super().__init__()
        self.backbone = build_model(backbone).requires_grad_(False)
        self.seg_head = AttentionHead(self.backbone.embed_dim, len(self.backbone.layers), num_classes,
                                      embed_dim, num_heads, dropout)
        self.criteria = nn.CrossEntropyLoss()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()  # frozen
        return self

    def forward(self, data_dict):
        with torch.no_grad():
            point = self.backbone(Point(data_dict))
        logits = self.seg_head(torch.stack(point.layer_feats, 1), point.offset)
        segment = data_dict["segment"].view(-1).long()
        out = dict(loss=self.criteria(logits, segment))
        if not self.training:
            out.update(seg_logits=logits, segment=segment)
        return out
