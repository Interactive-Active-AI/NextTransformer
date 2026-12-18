"""Pure-PyTorch reference implementations for Multi-Stream Attention Residuals (MSAR, arXiv:2610.13630)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import coefficient_precision


def temporal_ref(raw: torch.Tensor, weights) -> torch.Tensor:
    """Causal K4/8/12 depthwise convolution branches stacked with the raw source: `[B, T, 4, D]`."""
    channels = raw.transpose(1, 2)
    branches = [raw]
    for weight in weights:
        padded = F.pad(channels, (weight.shape[-1] - 1, 0))
        branches.append(F.conv1d(padded, weight.to(raw.dtype), groups=raw.shape[-1]).transpose(1, 2))
    return torch.stack(branches, dim=2)


def source_key(source: torch.Tensor) -> torch.Tensor:
    """RMS-normalized key per stream in coefficient precision."""
    key = coefficient_precision(source)
    return key * torch.rsqrt(key.square().mean(-1, keepdim=True) + 1e-6)


def completed_values_ref(weights: torch.Tensor, sources) -> torch.Tensor:
    """Weighted sum over completed depth sources: `[Q, B, T, 4, D]`."""
    value = weights[:, 0].unsqueeze(-1) * sources[0]
    for index, source in enumerate(sources[1:], 1):
        value = value + weights[:, index].unsqueeze(-1) * source
    return value


def completed_read_ref(queries: torch.Tensor, sources, keys) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched multi-stream depth read returning `(retrieved [Q,B,T,4,D], lse [Q,B,T,4])`."""
    stacked_keys = torch.stack(keys)
    with torch.autocast(device_type=stacked_keys.device.type, enabled=False):
        logits = torch.einsum("qnk,cbtnk->qcbtn", queries.to(stacked_keys.dtype), stacked_keys)
    maximum = logits.amax(1, keepdim=True).detach()
    exponents = (logits - maximum).exp()
    denominator = exponents.sum(1, keepdim=True)
    weights = (exponents / denominator).to(sources[0].dtype)
    lse = (maximum + denominator.log()).squeeze(1)
    return completed_values_ref(weights, sources), lse


def merge_partial(
    completed: torch.Tensor,
    completed_lse: torch.Tensor,
    partial: torch.Tensor,
    partial_key: torch.Tensor,
    query: torch.Tensor,
) -> torch.Tensor:
    """Online softmax merge of the current partial block into completed block retrieval."""
    with torch.autocast(device_type=partial_key.device.type, enabled=False):
        logit = torch.einsum("nk,btnk->btn", query.to(partial_key.dtype), partial_key)
    weights = torch.stack((completed_lse, logit)).softmax(0).to(partial.dtype)
    return weights[0].unsqueeze(-1) * completed + weights[1].unsqueeze(-1) * partial
