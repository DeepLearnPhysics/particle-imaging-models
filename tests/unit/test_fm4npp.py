import importlib.util
import itertools
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pimm.datasets.transform import TRANSFORMS
from pimm.models.fm4npp.fm4npp_encoder_v1m1 import CELL_EDGES, FM4NPPEncoder
from pimm.models.fm4npp.fm4npp_pretrain_v1m1 import PAD, FM4NPPPretrain


def fm4npp_cells(feat):
    """FM4NPP's Voxelizer: bucketize (eta, phi, r), then the nearest of its cells listed r-outermost, eta-fastest."""
    bins = torch.stack([torch.bucketize(feat[:, c].contiguous(), torch.tensor(CELL_EDGES[k]))
                        for c, k in ((1, "eta"), (2, "phi"), (3, "r"))], 1).float()
    ref = torch.tensor([[e, p, r] for r, p, e in itertools.product(range(1, 7), range(1, 9), range(1, 9))]).float()
    return torch.cdist(bins, ref).argmin(1)


def test_serialize_orders_events_then_fm4npp_cells_then_r():
    torch.manual_seed(0)
    feat = torch.rand(500, 4) * 1.2 - 0.1  # includes values outside [0, 1]
    batch = torch.arange(3).repeat_interleave(torch.tensor([200, 100, 200]))
    edges = SimpleNamespace(**{f"{k}_edges": torch.tensor(v) for k, v in CELL_EDGES.items()})
    order = FM4NPPEncoder.serialize(edges, feat, batch)
    key = batch[order] * 10**6 + fm4npp_cells(feat[order]) * 10**3 + feat[order, 3]
    assert sorted(order.tolist()) == list(range(500)) and torch.all(key[1:] >= key[:-1])


def test_neighbour_targets_match_fm4npp():
    torch.manual_seed(0)
    pos, offset = torch.rand(40, 3), torch.tensor([25, 40])
    target = FM4NPPPretrain.neighbour_targets(SimpleNamespace(k=6), pos, offset)
    for start, end in ((0, 25), (25, 40)):
        p = pos[start:end]
        by_r = torch.argsort(p[:, 2])
        a = p[by_r]
        # FM4NPP's knn_later_indices_batch: the k nearest among the rows after each row, PAD-filled
        dist = torch.cdist(a, a) + torch.full((len(a), len(a)), float("inf")).tril()
        d, j = dist.topk(6, dim=1, largest=False)
        ref = torch.where(torch.isfinite(d)[..., None], a[j], torch.tensor(PAD)).flatten(1)
        assert torch.equal(target[start:end][by_r], ref)


def test_standardize_and_eta_phi_r():
    d = TRANSFORMS.build(dict(type="CartesianToEtaPhiR"))(dict(coord=np.array([[30.0, 40.0, 0.0]], np.float32)))
    np.testing.assert_allclose(d["eta_phi_r"], [[0.0, np.arctan2(40.0, 30.0), 50.0]], rtol=1e-6)
    d = TRANSFORMS.build(dict(type="Standardize", keys_dict=dict(eta_phi_r=([0.0, 0.0, 30.0], [1.0, 2.0, 40.0]))))(d)
    np.testing.assert_allclose(d["eta_phi_r"], [[0.0, np.arctan2(40.0, 30.0) / 2, 0.5]], rtol=1e-6)


def test_fm4npp2pimm_stacks_b_and_c_between_x_and_dt():
    path = pathlib.Path(__file__).parents[2] / "scripts/fm4npp/fm4npp2pimm.py"
    spec = importlib.util.spec_from_file_location("fm4npp2pimm", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    d_model, d_inner, nheads, d_state = 4, 8, 2, 3
    state = {"module.embedder.proj": torch.zeros(1, d_model), "module.embedder.embed.projection": torch.zeros(63, d_model),
             "module.norm.weight": torch.ones(d_model), "module.output_layer.weight": torch.zeros(6, d_model),
             "module.output_layer.bias": torch.zeros(6), "module.mamba_layers.0.0.weight": torch.ones(d_model)}
    layer = dict(in_proj=torch.arange(2 * d_inner + nheads)[:, None].float().expand(-1, d_model),
                 lin_B=torch.full((d_state, d_model), -1.0), lin_C=torch.full((d_state, d_model), -2.0))
    state.update({f"module.mamba_layers.0.1.{k}.weight": v for k, v in layer.items()})
    state.update({f"module.mamba_layers.0.1.{k}": torch.zeros(nheads) for k in ("dt_bias", "A_log", "D")})
    state.update({f"module.mamba_layers.0.1.{k}": torch.zeros(1) for k in
                  ("conv1d.weight", "conv1d.bias", "norm.weight", "out_proj.weight")})
    rows = script.convert(state)["backbone.layers.0.1.in_proj.weight"][:, 0].tolist()
    assert rows == list(range(2 * d_inner)) + [-1.0] * d_state + [-2.0] * d_state + [16.0, 17.0]


@pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("mamba_ssm") is None,
                    reason="needs a GPU and `uv sync --group mamba`")
def test_packed_events_match_one_at_a_time():
    from pimm.models.builder import build_model

    torch.manual_seed(0)
    model = build_model(dict(type="fm4npp-pretrain-v1m1", k=5, backbone=dict(
        type="fm4npp-encoder-v1m1", embed_dim=64, depth=2, d_state=8, headdim=16, dropout=0.0))).cuda().eval()
    feat, offset = torch.rand(300, 4, device="cuda"), torch.tensor([120, 300], device="cuda")
    with torch.no_grad():
        packed = model.backbone(dict(feat=feat, offset=offset)).feat
        alone = [model.backbone(dict(feat=feat[a:b], offset=torch.tensor([b - a], device="cuda"))).feat
                 for a, b in ((0, 120), (120, 300))]
    torch.testing.assert_close(packed, torch.cat(alone), rtol=1e-4, atol=1e-4)
    loss = model(dict(feat=feat, offset=offset))["loss"]
    assert torch.isfinite(loss)


def test_attention_head_keeps_events_apart():
    from pimm.models.fm4npp.fm4npp_semseg_v1m1 import AttentionHead

    torch.manual_seed(0)
    head = AttentionHead(width=32, depth=3, num_classes=5, embed_dim=16, num_heads=4).eval()
    feats = [torch.randn(n, 3, 32) for n in (7, 20, 12)]
    with torch.no_grad():
        packed = head(torch.cat(feats), torch.tensor([7, 27, 39]))
        alone = torch.cat([head(f, torch.tensor([len(f)])) for f in feats])
    torch.testing.assert_close(packed, alone)


def test_early_stopping_counts_epochs_without_improvement():
    from pimm.engines.hooks import EarlyStopping

    trainer = SimpleNamespace(comm_info={}, stop_requested=False, logger=SimpleNamespace(info=lambda msg: None))
    hook = EarlyStopping(patience=2, min_delta=0.01)
    hook.trainer = trainer
    for value, stop in ((0.5, False), (0.505, False), (0.6, False), (0.6, False), (0.59, True)):
        trainer.comm_info["current_metric_value"] = value
        hook.after_epoch()
        assert trainer.stop_requested == stop
    with pytest.raises(RuntimeError):
        trainer.comm_info.pop("current_metric_value")
        hook.after_epoch()
