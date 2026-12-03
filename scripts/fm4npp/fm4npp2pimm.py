"""Convert a released FM4NPP checkpoint (e.g. pp_nerf_m1_k30.ckpt) to fm4npp-pretrain-v1m1 weights.

    python scripts/fm4npp/fm4npp2pimm.py pp_nerf_m1_k30.ckpt fm4npp_m3.pth

FM4NPP's Mamba2 computes B and C with separate bias-free projections (lin_B, lin_C) and its fused kernel reads
[z, x, B, C, dt]; mamba_ssm's Mamba2 holds all five in in_proj, so they are stacked in that order. Load the output
with CheckpointLoader (``weight=...``), or export it with ``pimm export``.
"""

import argparse
import pickle

import torch


class _Scalar(float):  # FM4NPP pickles its learning rates as ruamel.yaml floats; only the weights are read
    def __setstate__(self, state):
        pass


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return _Scalar if module.startswith("ruamel") else super().find_class(module, name)


def convert(state):
    """FM4NPP MambaGPT names -> fm4npp-pretrain-v1m1 names; every FM4NPP weight must be used."""
    state = {k.removeprefix("module."): v for k, v in state.items()}  # saved from DDP
    out = {
        "backbone.energy_proj": state.pop("embedder.proj"),
        "backbone.pos_proj": state.pop("embedder.embed.projection"),
        "backbone.norm.weight": state.pop("norm.weight"),
        "head.weight": state.pop("output_layer.weight"),
        "head.bias": state.pop("output_layer.bias"),
    }
    depth = 1 + max(int(k.split(".")[1]) for k in state if k.startswith("mamba_layers."))
    for i in range(depth):
        src, dst = f"mamba_layers.{i}.", f"backbone.layers.{i}."
        out[dst + "0.weight"] = state.pop(src + "0.weight")
        in_proj, lin_b, lin_c = (state.pop(src + f"1.{n}.weight") for n in ("in_proj", "lin_B", "lin_C"))
        nheads = len(state[src + "1.A_log"])  # FM4NPP's in_proj rows are z, x (d_inner each), dt (nheads)
        d_inner = (len(in_proj) - nheads) // 2
        out[dst + "1.in_proj.weight"] = torch.cat(
            [in_proj[:2 * d_inner], lin_b, lin_c, in_proj[2 * d_inner:]])  # [z, x] + B + C + dt
        for name in ("dt_bias", "A_log", "D", "conv1d.weight", "conv1d.bias", "norm.weight", "out_proj.weight"):
            out[dst + "1." + name] = state.pop(src + "1." + name)
    if state:
        raise ValueError(f"unconverted FM4NPP weights: {sorted(state)}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("checkpoint", help="FM4NPP .ckpt")
    parser.add_argument("output", help="output .pth for fm4npp-pretrain-v1m1")
    args = parser.parse_args()
    pickle_module = type("pickle_module", (), {"Unpickler": _Unpickler, "load": pickle.load})
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False, pickle_module=pickle_module)
    state = convert(ckpt["model_state"])
    torch.save({"state_dict": state}, args.output)
    d_inner = state["backbone.layers.0.1.out_proj.weight"].shape[1]
    d_state = (len(state["backbone.layers.0.1.conv1d.bias"]) - d_inner) // 2
    print(f"{args.output}: embed_dim={d_inner // 2} depth={sum(k.endswith('.0.weight') for k in state)} "
          f"d_state={d_state} k={len(state['head.bias']) // 3}")  # the encoder's expand is 2


if __name__ == "__main__":
    main()
