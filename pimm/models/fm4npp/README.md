# FM4NPP

Here is a port of **_FM4NPP: A Scaling Foundation Model for Nuclear and Particle Physics_**. FM4NPP pretrains a Mamba2 encoder on the raw hits of TPCpp-10M, an sPHENIX-like TPC, by predicting for each hit its nearest neighbours further out in radius, and the frozen encoder then serves particle identification, noise tagging and track finding.

[ [Paper](https://arxiv.org/abs/2508.14087) ] [ [Original code](https://github.com/FM4NPP/PP_collision) ] [ [Weights](https://huggingface.co/FM4NPP/PP_collision) ] [ [Bib](#citation) ]

We register three models: the encoder `fm4npp-encoder-v1m1` (`fm4npp_encoder_v1m1.py`), its pretraining `fm4npp-pretrain-v1m1` (`fm4npp_pretrain_v1m1.py`) and `fm4npp-semseg-v1m1` (`fm4npp_semseg_v1m1.py`), FM4NPP's per-hit classification head on a frozen encoder. All are the same from the original codebase, with one exception: the original codebase uses padded sequences, i.e. each event is padded to some maximum number of points, whereas here we do not pad, instead using Mamba's kernels to perform forwards on packed variable length sequences; this ends up improving throughput and memory usage from 9.7 us and 513 KB / spacepoint to 4.4 us and 159 KB / spacepoint, at a batch size of 32. We additionally build the k-NN targets on the GPU, whereas the original codebase builds the targets in the data loader (the numbers stated from the original codebase does not include this k-NN target building).

## Quick start

#### 1. Installation
Follow [Install](../../../docs/source/get-started/install.md), installing pimm from a clone, then add the Mamba2 kernels:
```bash
uv sync --group mamba
```

#### 2. Dataset
We pretrain on TPCpp-10M from the Hugging Face Hub - [ [DeepLearnPhysics/tpcpp-10m](https://huggingface.co/datasets/DeepLearnPhysics/tpcpp-10m) ], in `data/tpcpp-10m`. For downloading it, and for the one-time preprocessing of its unlabelled events, see [Supported detectors](../../../docs/source/data/datasets.md).

#### 3. Pretraining
We provide a recipe for each of the paper's six sizes, `pretrain-fm4npp-v1m1-<size>`, all at batch 256:

| Size | Width | Parameters | Steps |
|---|---|---|---|
| `m1` | 64 | 0.3M | 50,000 |
| `m2` | 128 | 1.2M | 50,000 |
| `m3` | 256 | 4.9M | 100,000 |
| `m4` | 512 | 19.5M | 100,000 |
| `m5` | 1024 | 77.7M | 100,000 |
| `m6` | 1536 | 174.7M | 100,000 |

```bash
uv run pimm launch --train.config fm4npp/tpcpp-10m/pretrain-fm4npp-v1m1-m3 --resources.nproc-per-node 2
```

#### 4. Particle identification and noise tagging
We train FM4NPP's head on a frozen encoder with FM4NPP's settings, on the 70k labelled events, stopping early on the validation set. The recipes load the encoder from `weights/fm4npp-<size>.pth`, with `size` at the top of each recipe:
```bash
uv run pimm launch --train.config fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-pid
uv run pimm launch --train.config fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-noise
uv run sh scripts/test.sh -c fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-pid -n <run> -w model_best   # the test split
```

#### 5. FM4NPP's released weights
FM4NPP's checkpoints convert to pimm with `fm4npp2pimm.py`. Their file names are offset from the paper's: `pp_nerf_m1_k30.ckpt` is the paper's m3, and `pp_nerf_m3`, `m4` and `m5` are its m4, m5 and m6.
```bash
python scripts/fm4npp/fm4npp2pimm.py pp_nerf_m1_k30.ckpt fm4npp-m3.pth
```
You then load `fm4npp-m3.pth` into `fm4npp-pretrain-v1m1` with `--train.weight fm4npp-m3.pth`.

## Reproduction

<details>
<summary>m3: particle identification and noise tagging</summary>

<br>
<img src="../../../assets/fm4npp_reproduction.png" alt="test-set scores of the released and pimm-trained m3" width="640" />

We pretrain m3 with the recipe above on the full unlabelled set, then freeze it, train FM4NPP's head for particle identification and noise tagging on the 70k labelled events, and score the 7,000 test events. FM4NPP's released m3, converted with `fm4npp2pimm.py`, goes through the same steps; the dashed line is the paper's m3 accuracy (its Fig. 6). The main difference from FM4NPP's pretraining is the warmup, cosine here and linear in FM4NPP.

```bash
uv run pimm launch --train.config fm4npp/tpcpp-10m/pretrain-fm4npp-v1m1-m3 --resources.nproc-per-node 2
cp exp/fm4npp/tpcpp-10m/<run>/model/last/weights.pth weights/fm4npp-m3.pth
uv run pimm launch --train.config fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-pid
uv run pimm launch --train.config fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-noise
uv run sh scripts/test.sh -c fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-pid -n <pid run> -w model_best
uv run sh scripts/test.sh -c fm4npp/tpcpp-10m/semseg-fm4npp-v1m1-noise -n <noise run> -w model_best
```
</details>

## Citation
If you use FM4NPP, please cite the model and dataset papers:
```bib
@article{park2025fm4npp,
  title={FM4NPP: A Scaling Foundation Model for Nuclear and Particle Physics},
  author={Park, David and Li, Shuhang and Huang, Yi and Luo, Xihaier and Yu, Haiwang and Go, Yeonju and Pinkenburg, Christopher and Lin, Yuewei and Yoo, Shinjae and Osborn, Joseph and others},
  journal={arXiv preprint arXiv:2508.14087},
  year={2025}
}

@article{tpcpp10m2025,
  title={TPCpp-10M: Simulated proton-proton collisions in a Time Projection Chamber for AI Foundation Models},
  author={Li, Shuhang and Huang, Yi and Park, David and Luo, Xihaier and Yu, Haiwang and Go, Yeonju and Pinkenburg, Christopher and Lin, Yuewei and Yoo, Shinjae and Osborn, Joseph and Roland, Christof and Huang, Jin and Ren, Yihui},
  journal={arXiv preprint arXiv:2509.05792},
  year={2025}
}
```
