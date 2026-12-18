"""Pure-PyTorch reference implementation for Attention Residuals (Kimi, arXiv:2603.15031)."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import coefficient_precision


def depth_attention_ref(
    query: torch.Tensor,
    sources: list[torch.Tensor] | tuple[torch.Tensor, ...],
    keys: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Block/Full AttnRes read (Eqs. 2-4 and 6): softmax attention over depth sources."""
    q = query.to(keys[0].dtype)[:, None]
    logits = coefficient_precision(torch.stack([(key @ q).squeeze(-1) for key in keys]))
    weights = logits.softmax(0).to(sources[0].dtype)
    out = weights[0, ..., None] * sources[0]
    for weight, value in zip(weights[1:], sources[1:]):
        out = out + weight[..., None] * value
    return out
