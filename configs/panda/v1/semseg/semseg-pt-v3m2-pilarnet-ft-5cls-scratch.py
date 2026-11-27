_base_ = ["./semseg-pt-v3m2-pilarnet-ft-5cls-fft.py"]

hooks_override = {"WandbNamer": {"extra": "scratch"}}

base_lr = 0.0026
lr_decay = 0.97

enc_depths = (3, 3, 3, 9, 3)
dec_depths = (2, 2, 2, 2)
enc_blocks = [
    f"enc{stage}.block{block}."
    for stage, depth in enumerate(enc_depths)
    for block in range(depth)
]
dec_blocks = [
    f"dec{stage}.block{block}."
    for stage, depth in enumerate(dec_depths)
    for block in range(depth)
]

param_dicts = [
    dict(
        keyword=keyword,
        lr=base_lr * lr_decay ** (len(enc_blocks) + len(dec_blocks) - i - 1),
    )
    for i, keyword in enumerate(enc_blocks)
] + [
    dict(keyword=keyword, lr=base_lr * lr_decay ** (len(dec_blocks) - i - 1))
    for i, keyword in enumerate(dec_blocks)
]

optimizer = dict(lr=base_lr)
scheduler = dict(max_lr=[base_lr] + [group["lr"] for group in param_dicts])

del enc_depths, dec_depths, enc_blocks, dec_blocks