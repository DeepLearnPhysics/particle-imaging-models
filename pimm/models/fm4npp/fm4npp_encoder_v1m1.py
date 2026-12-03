"""FM4NPP's Mamba2 encoder (Park et al., "Foundation Models for Particle Physics", github.com/FM4NPP/PP_collision).

Needs the Mamba2 kernels: ``uv sync --group mamba``.
"""

import torch
import torch.nn as nn

from pimm.models.builder import MODELS
from pimm.models.utils.structure import Point

# FM4NPP's cells: bucket edges on its normalized (eta, phi, r), from its stats/bin_edges_v3_nbins_8_8_6.pkl
CELL_EDGES = dict(
    eta=[0.0, 0.20782727003097534, 0.2907123267650604, 0.3892037533223629, 0.5027330815792084,
         0.6148302629590034, 0.7125230878591537, 0.7944008931517601, 1.0],
    phi=[0.0, 0.12631747126579285, 0.2486959956586361, 0.37368252873420715, 0.5007685124874115,
         0.6263175010681152, 0.7501091361045837, 0.8735105991363525, 1.0],
    r=[0.0, 0.09105146676301956, 0.21443703770637512, 0.39608556032180786, 0.6037946939468384,
       0.8002133369445801, 1.0],
)


@MODELS.register_module("fm4npp-encoder-v1m1")
class FM4NPPEncoder(nn.Module):
    """Per-point features from FM4NPP's Mamba2 stack, in the input's point order.

    ``feat`` is (energy, eta, phi, r), normalized as FM4NPP does (see the TPCpp-10M FM4NPP recipe). Each event is
    ordered by r, then stably by FM4NPP's (eta, phi, r) cell, and the batch's events run as one packed sequence that
    ``seq_idx`` keeps apart. Returns the Point with the final RMSNorm output in ``feat`` and each block's output
    (before its residual sum) in ``layer_feats``. ``mup_init`` draws the B and C rows of ``in_proj`` with FM4NPP's
    width-scaled standard deviations.
    """

    def __init__(self, embed_dim=256, depth=12, d_state=16, d_conv=4, expand=2, headdim=64, dropout=0.1,
                 num_freqs=10, mup_init=True):
        super().__init__()
        # imported here so that `import pimm` does not need mamba_ssm
        from mamba_ssm.modules.mamba2 import Mamba2

        self.embed_dim = embed_dim
        # NeRF position features (the input, then sin and cos at 2^0 ... 2^(num_freqs-1)) and FM4NPP's fixed random
        # projections of energy and position, which are summed
        self.register_buffer("freqs", 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs), persistent=False)
        self.register_buffer("energy_proj", torch.randn(1, embed_dim))
        self.register_buffer("pos_proj", torch.randn(3 * (1 + 2 * num_freqs), embed_dim))
        for name, edges in CELL_EDGES.items():
            self.register_buffer(f"{name}_edges", torch.tensor(edges), persistent=False)
        # each block adds RMSNorm -> Mamba2 -> dropout to its input (residual)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.RMSNorm(embed_dim, eps=1e-5),
                Mamba2(embed_dim, d_state=d_state, d_conv=d_conv, expand=expand, headdim=headdim),
                nn.Dropout(dropout),
            )
            for _ in range(depth)
        )
        self.norm = nn.RMSNorm(embed_dim, eps=1e-5)
        if mup_init:
            d_inner = expand * embed_dim  # in_proj rows: z, x (d_inner each), B, C (d_state each), dt
            with torch.no_grad():
                for _, mamba, _ in self.layers:
                    w = mamba.in_proj.weight
                    w[2 * d_inner:2 * d_inner + d_state].normal_(std=(d_state / embed_dim) ** 0.5)
                    w[2 * d_inner + d_state:2 * d_inner + 2 * d_state].normal_(std=(embed_dim * d_state) ** -0.5)

    def serialize(self, feat, batch):
        """FM4NPP's order as indices: events in turn; within one, by (eta, phi, r) cell (r outermost), ties by r."""
        # FM4NPP numbers its 6 x 8 x 8 cells with r outermost and eta fastest; feat columns are (energy, eta, phi, r)
        cell = torch.zeros_like(batch)
        for column, edges in ((3, self.r_edges), (2, self.phi_edges), (1, self.eta_edges)):
            bins = len(edges) - 1  # out-of-range values join the end bins, as FM4NPP's nearest-cell lookup does
            cell = cell * bins + torch.bucketize(feat[:, column].contiguous(), edges).clamp(1, bins) - 1
        # one stable sort per key, least significant first: r, then cell, then event
        order = torch.argsort(feat[:, 3], stable=True)
        for key in (cell, batch):
            order = order[torch.argsort(key[order], stable=True)]
        return order

    def embed(self, feat):
        """FM4NPP's input embedding: energy and the NeRF features of (eta, phi, r), each projected, then summed."""
        pos = feat[:, 1:4]
        waves = pos[:, None, :] * self.freqs[:, None]  # (N, F, 3)
        nerf = torch.cat([pos, torch.stack([waves.sin(), waves.cos()], dim=2).flatten(1)], dim=1)
        return feat[:, :1] @ self.energy_proj + nerf @ self.pos_proj

    def forward(self, data_dict):
        point = data_dict if isinstance(data_dict, Point) else Point(data_dict)
        order = self.serialize(point.feat, point.batch)
        # the whole batch is one sequence; seq_idx tells the scan and the conv where each event starts
        x = self.embed(point.feat[order])[None]  # (1, N, C)
        seq_idx = point.batch[order][None].int()
        layer_feats = []
        for norm, mamba, drop in self.layers:
            z = drop(mamba(norm(x), seq_idx=seq_idx))
            layer_feats.append(z)
            x = x + z
        # back to the input's point order
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(len(order), device=order.device)
        point.feat = self.norm(x)[0, inverse]
        point.layer_feats = [z[0, inverse] for z in layer_feats]
        return point
