"""Opt-in eager fallbacks for NPU stacks missing SDPA or LpNormV2.

Set NANOCHAT_NPU_FALLBACK=1 before importing nanochat on an affected stack.
The application still owns torch_npu registration and device selection.
"""

import os
from functools import lru_cache

import torch

ENABLED = os.environ.get("NANOCHAT_NPU_FALLBACK") == "1"


@lru_cache(maxsize=1)
def _causal_mask(length, device):
    # A mask first created during inference must also be saveable for backward.
    with torch.inference_mode(False):
        positions = torch.arange(length, device=device)
        return positions.unsqueeze(0) > positions.unsqueeze(1)


def attention(q, k, v, *, is_causal=False, attn_mask=None, enable_gqa=False):
    """Explicit FP32 attention for the three layouts used by _sdpa_attention."""
    if enable_gqa:
        repeat = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1))
    scores.mul_(q.size(-1) ** -0.5)
    if is_causal:
        # Only equal-length, full causal attention enters here. Cached chunks
        # and sliding windows already carry their aligned mask from the caller.
        scores.masked_fill_(_causal_mask(q.size(2), q.device), float("-inf"))
    elif attn_mask is not None:
        scores.masked_fill_(~attn_mask, float("-inf"))
    return torch.matmul(scores.softmax(-1), v.float()).to(v.dtype)


def l2_norm(x, dim):
    """Accumulate in FP32 for Muon's row and matrix norms."""
    return x.float().square().sum(dim=dim, keepdim=True).sqrt()


def row_norms(x):
    squared = x.float().square()
    target = squared.sum(dim=(-2, -1), keepdim=True).sqrt() / (x.size(-2) ** 0.5)
    return target, squared.sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
