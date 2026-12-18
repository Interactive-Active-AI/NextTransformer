"""Per-token expert overlap between passes, on one fixed development row at CORE events."""
from contextlib import ExitStack

import torch


@torch.inference_mode()
def route_overlap(replica, ids):
    if replica.training:
        raise ValueError("Use the evaluation replica so probe tokens never affect router balance")
    blocks = replica.blocks[2:4] if replica.config.method == "loopmoe_full" else replica.blocks
    assignments = [[] for _ in blocks]

    def capture(choices):
        def hook(module, args, output):
            choices.append(output[0].detach())
        return hook

    with ExitStack() as hooks:
        for block, choices in zip(blocks, assignments):
            handle = block.ffn.router.register_forward_hook(capture(choices))
            hooks.callback(handle.remove)
        replica(ids)

    per_block = []
    for first, second in assignments:
        matches = (first[:, :, None] == second[:, None, :]).any(dim=-1).sum(dim=-1)
        per_block.append(torch.bincount(matches, minlength=first.shape[1] + 1).tolist())
    return dict(source="dev.bin", row=0, tokens=ids.numel(), counts_by_shared_experts=per_block)
