"""Opt-in eager fallbacks for NPU stacks missing SDPA or LpNormV2.

Set NANOCHAT_NPU_FALLBACK=1 before importing nanochat on an affected stack.
The application still owns torch_npu registration and device selection.
"""

import os

import torch

ENABLED = os.environ.get("NANOCHAT_NPU_FALLBACK") == "1"


def _causal_mask(length, device):
    row = torch.arange(length, device=device).unsqueeze(1)
    col = torch.arange(length, device=device).unsqueeze(0)
    return col > row


def attention(q, k, v, *, is_causal=False, attn_mask=None, enable_gqa=False):
    """Explicit FP32 attention for the three layouts used by _sdpa_attention."""
    if enable_gqa:
        repeat = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (q.size(-1) ** -0.5)
    if is_causal:
        # Only equal-length, full causal attention enters here. Cached chunks
        # and sliding windows already carry their aligned mask from the caller.
        scores = scores.masked_fill(_causal_mask(q.size(2), q.device), float("-inf"))
    elif attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, float("-inf"))
    return torch.matmul(scores.softmax(-1), v.float()).to(v.dtype)


def l2_norm(x, dim):
    """Accumulate in FP32 for Muon's row and matrix norms."""
    return x.float().square().sum(dim=dim, keepdim=True).sqrt()


def row_norms(x):
    target = l2_norm(x, (-2, -1)) / (x.size(-2) ** 0.5)
    return target, l2_norm(x, -1).clamp_min(1e-6)
