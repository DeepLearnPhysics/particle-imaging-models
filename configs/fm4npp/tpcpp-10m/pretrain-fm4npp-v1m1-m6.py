# FM4NPP pretraining on TPCpp-10M, the paper's m6 (width 1536, 188M parameters): from each hit, regress its 30 nearest
# later-in-r hits. Needs `uv sync --group mamba`. Settings follow FM4NPP's released checkpoints and its repo.
_base_ = ["../../_base_/default_runtime.py"]

seed = 0
batch_size = 256
batch_size_val = None
num_worker = 32
# FM4NPP ran 100,000 steps at batch 256; pimm runs whole epochs, so 3 epochs of 8,533,333 events (99,999 steps)
epoch = eval_epoch = 3
schedule_total_steps = 100000
enable_amp = False  # FM4NPP trains in fp32
matmul_precision = "highest"
clip_grad_value = 0.1  # FM4NPP clips each gradient element, not the norm

model = dict(
    type="fm4npp-pretrain-v1m1",
    backbone=dict(type="fm4npp-encoder-v1m1", embed_dim=1536, depth=12, d_state=96, dropout=0.1, mup_init=True),
    k=30,
    # each event's loss is weighted by its hit count's bin (FM4NPP's stats/loss_bin_pp.pkl, loss_weight_pp.pkl)
    event_weight_edges=[0.0] + [49.0 + 62.94 * i for i in range(1, 50)] + [3500.0],
    event_weights=[
        1.166234, 1.0, 1.071115, 1.126074, 1.240761, 1.281144, 1.332729, 1.364585, 1.460211, 1.513218,
        1.529246, 1.602131, 1.656726, 1.674068, 1.756479, 1.797809, 1.818854, 1.879951, 1.900538, 1.954813,
        1.962244, 2.034697, 2.054155, 2.088032, 2.117174, 2.106653, 2.186160, 2.169462, 2.230208, 2.223453,
        2.264692, 2.332309, 2.389208, 2.433730, 2.406051, 2.498178, 2.511238, 2.522384, 2.670562, 2.486673,
        2.676491, 2.581806, 2.707808, 2.772788, 2.601268, 2.664955, 2.542505, 2.698332, 2.686482, 2.817344,
    ],
)

optimizer = dict(type="AdamW", lr=2e-4, betas=(0.9, 0.95), weight_decay=0.1)
# 2e-5 -> 2e-4 over the first 10% of steps, cosine back to 2e-5 (FM4NPP warms up linearly)
scheduler = dict(type="OneCycleLR", max_lr=2e-4, pct_start=0.1, anneal_strategy="cos", div_factor=10.0,
                 final_div_factor=1.0, cycle_momentum=False)

# FM4NPP's inputs: raw hits as (energy, eta, phi, r), energy z-scored and eta, phi, r scaled onto [0, 1]
R_MIN, R_MAX = 31.371997833251953, 75.38493347167969
fm4npp_inputs = [
    dict(type="CartesianToEtaPhiR"),
    dict(type="Standardize", keys_dict=dict(
        energy=(253.0982, 268.7093),
        eta_phi_r=([-2.0, -3.141592653589793, R_MIN], [4.0, 6.283185307179586, R_MAX - R_MIN]),
    )),
]
data = dict(
    train=dict(
        type="TPCpp10MDataset",
        split="unlabeled",
        data_root="data/tpcpp-10m",
        max_points=3200,  # FM4NPP drops larger events
        max_len=8533333,
        transform=fm4npp_inputs + [
            dict(type="ToTensor"),
            dict(type="Collect", keys=(), feat_keys=("energy", "eta_phi_r")),
        ],
    ),
    # labelled events for the PID and noise probes, as in the Panda V2 TPCpp-10M recipe
    val=dict(
        type="TPCpp10MDataset",
        split="validation",
        data_root="data/tpcpp-10m",
        max_points=3200,
        max_len=10000,
        transform=fm4npp_inputs + [
            dict(type="BinaryLabel", key="segment_motif", values=[4], out_key="segment_noise"),
            dict(type="ToTensor"),
            dict(type="Collect", keys=("segment_pid", "segment_noise"), feat_keys=("energy", "eta_phi_r")),
        ],
    ),
)

hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(  # linear probes on frozen per-point features, as for Panda V2
        type="PretrainEvaluator",
        label=["segment_pid", "segment_noise"],
        class_names=dict(segment_pid=["other", "pion", "kaon", "proton", "electron"], segment_noise=["signal", "noise"]),
        every_n_steps=5000,
        force_fp32_features=True,
        train_config=dict(held_out_selection=True, criteria=[dict(type="CrossEntropyLoss")]),
    ),
    dict(type="CheckpointSaver", save_freq=5000, evaluator_every_n_steps=5000),
]
