# FM4NPP particle identification on TPCpp-10M: FM4NPP's own head (its AttentionHead) on a frozen pretrained encoder,
# trained on the 70k labelled events with FM4NPP's settings. Needs `uv sync --group mamba`.
_base_ = ["../../_base_/default_runtime.py"]

size = "m3"  # the pretrained encoder, m1 ... m6
width, d_state = dict(m1=(64, 4), m2=(128, 8), m3=(256, 16), m4=(512, 32), m5=(1024, 64), m6=(1536, 96))[size]
weight = f"weights/fm4npp-{size}.pth"  # from pretrain-fm4npp-v1m1-<size>, or FM4NPP's release via fm4npp2pimm.py

seed = 42
batch_size = 32
batch_size_val = batch_size_test = 8
num_worker = 16
# FM4NPP's schedule: 1e-4 -> 1e-3 over 20 epochs, cosine back over 200; early stopping ends the run well before
epoch = eval_epoch = 200
enable_amp = False
matmul_precision = "highest"
clip_grad = 1.0
optimizer = dict(type="AdamW", lr=1e-3, weight_decay=1e-4)
scheduler = dict(type="OneCycleLR", max_lr=1e-3, pct_start=0.1, anneal_strategy="cos", div_factor=10.0,
                 final_div_factor=1.0, cycle_momentum=False)

model = dict(
    type="fm4npp-semseg-v1m1",
    backbone=dict(type="fm4npp-encoder-v1m1", embed_dim=width, depth=12, d_state=d_state, dropout=0.0),
    num_classes=5,
)

# FM4NPP's inputs, as in pretraining, and the per-hit PID label
R_MIN, R_MAX = 31.371997833251953, 75.38493347167969
transform = [
    dict(type="CartesianToEtaPhiR"),
    dict(type="Standardize", keys_dict=dict(
        energy=(253.0982, 268.7093),
        eta_phi_r=([-2.0, -3.141592653589793, R_MIN], [4.0, 6.283185307179586, R_MAX - R_MIN]),
    )),
    dict(type="Copy", keys_dict=dict(segment_pid="segment")),
    dict(type="ToTensor"),
    dict(type="Collect", keys=("segment",), feat_keys=("energy", "eta_phi_r")),
]
data = dict(
    num_classes=5,
    ignore_index=-1,
    names=["other", "pion", "kaon", "proton", "electron"],
    train=dict(type="TPCpp10MDataset", split="train", data_root="data/tpcpp-10m", transform=transform),
    val=dict(type="TPCpp10MDataset", split="validation", data_root="data/tpcpp-10m", transform=transform),
    test=dict(type="TPCpp10MDataset", split="test", data_root="data/tpcpp-10m", transform=transform),
)

hooks = [
    dict(type="CheckpointLoader"),  # the encoder from `weight`; its pretraining head is not used
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="SemSegEvaluator"),
    dict(type="EarlyStopping", patience=5, min_delta=1e-4),  # FM4NPP's patience
    dict(type="CheckpointSaver", save_freq=None, evaluator_every_n_steps=0),  # keep model_best by the epoch evaluations
]
test = dict(type="SemSegTester", verbose=True)
