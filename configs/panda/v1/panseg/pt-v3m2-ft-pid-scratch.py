_base_ = ["./pt-v3m2-ft-pid-fft.py"]
hooks_override = {"WandbNamer": {"extra": "scratch"}}

base_lr = 0.0026
lr_decay = 0.97

enc_depths = (3, 3, 3, 9, 3)
dec_depth = 3
blocks = [
    f"enc{stage}.block{block}."
    for stage, depth in enumerate(enc_depths)
    for block in range(depth)
] + [f"decoder.blocks.{block}." for block in range(dec_depth)]
param_dicts = [
    dict(keyword=keyword, lr=base_lr * lr_decay ** (len(blocks) - i - 1))
    for i, keyword in enumerate(blocks)
]

optimizer = dict(lr=base_lr)
scheduler = dict(max_lr=[base_lr] + [group["lr"] for group in param_dicts])

del blocks
