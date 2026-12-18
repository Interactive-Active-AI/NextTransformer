"""Pure-PyTorch reference implementations for Manifold-Constrained Hyper-Connections (mHC)."""

from __future__ import annotations

import torch

from flash_residuals.ops.hc.naive import hc_write_ref
from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref


def sinkhorn_knopp_ref(logits: torch.Tensor, iterations: int) -> torch.Tensor:
    """Log-domain doubly stochastic Sinkhorn-Knopp projection (column then row per iteration)."""
    def normalize(log: torch.Tensor, dim: int) -> torch.Tensor:
        centered = log - log.amax(dim, keepdim=True).detach()
        return centered - centered.exp().sum(dim, keepdim=True).log()

    log = logits
    for _ in range(iterations):
        log = normalize(normalize(log, -2), -1)
    return log.exp()


def mhc_maps_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference `(H_pre [B,T,n], H_post [B,T,n], H_res [B,T,n,n])` in coefficient precision."""
    b, t, n, d = streams.shape
    flat = rms_norm_ref(streams.reshape(b, t, n * d))
    logits = coefficient_precision(flat @ projection.to(flat.dtype))
    pre, post, res = logits.split((n, n, n * n), -1)
    bias_pre, bias_post, bias_res = bias.split((n, n, n * n))
    pre = torch.sigmoid(gates[0] * pre + bias_pre)
    post = 2 * torch.sigmoid(gates[1] * post + bias_post)
    res = sinkhorn_knopp_ref((gates[2] * res + bias_res).unflatten(-1, (n, n)), iterations)
    return pre, post, res


def mhc_read_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference mHC read returning `(layer_input [B,T,D], mixed [B,T,n,D], post [B,T,n])`."""
    pre, post, res = mhc_maps_ref(streams, projection, bias, gates, iterations)
    layer_input = torch.einsum("btj,btjd->btd", pre.to(streams.dtype), streams)
    mixed = torch.einsum("btij,btjd->btid", res.to(streams.dtype), streams)
    return layer_input, mixed, post


mhc_write_ref = hc_write_ref
