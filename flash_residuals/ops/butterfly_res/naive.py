"""Pure-PyTorch reference implementations for ButterflyRes (SO(8) butterfly multi-stream residual)."""

from __future__ import annotations

import torch


def _group_rms_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


def butterfly_so8(x: torch.Tensor, theta: torch.Tensor, reverse: bool = False) -> torch.Tensor:
    """Exact 3-stage hypercube Butterfly-Givens SO(8) rotation on `x` `[B, T, G, 8, Dh]`."""
    c = torch.cos(theta).unsqueeze(-1)
    s = torch.sin(theta).unsqueeze(-1)
    stages = ((1, 0), (2, 4), (4, 8))
    if reverse:
        stages = stages[::-1]
    b, t, g, _, dh = x.shape
    for stride, offset in stages:
        xr = x.view(b, t, g, 8 // (2 * stride), 2, stride, dh)
        a, b_part = xr[:, :, :, :, 0], xr[:, :, :, :, 1]
        ck = c[:, :, :, offset : offset + 4].view(b, t, g, 8 // (2 * stride), stride, 1)
        sk = s[:, :, :, offset : offset + 4].view(b, t, g, 8 // (2 * stride), stride, 1)
        x = torch.stack((a * ck - b_part * sk, a * sk + b_part * ck), dim=4).reshape(b, t, g, 8, dh)
    return x


def butterfly_read_stats_ref(
    x: torch.Tensor,
    k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference group-RMS read statistics `(e_x, s_r, inv_x)` matching the Triton kernel outputs."""
    dh = x.shape[-1]
    xf = x.float()
    inv_x = torch.rsqrt(xf.square().mean(dim=(-2, -1)) + 1e-6)
    x_hat = xf * inv_x[..., None, None]
    e_x = (x_hat * x_hat.mean(dim=-2, keepdim=True)).mean(dim=-1)
    s_r = (x_hat * k.float()).sum(dim=-1) * (dh ** -0.5)
    return e_x, s_r, inv_x


def butterfly_read_reduce_ref(
    x: torch.Tensor,
    rc: torch.Tensor,
    dr: torch.Tensor,
) -> torch.Tensor:
    """Reference role-wise stream reduction returning `[R, B, T, G, Dh]` in `x.dtype`."""
    xf = x.float()
    roles = rc.shape[0]
    outs = [((rc[i].float() + dr[:, :, i].unsqueeze(-1)) * xf).sum(dim=-2).to(x.dtype) for i in range(roles)]
    return torch.stack(outs, dim=0)


def butterfly_write_stats_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    k: torch.Tensor,
    inv_x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference write statistics `(m, s_y)` matching the Triton kernel outputs."""
    dh = x.shape[-1]
    x_hat = x.float() * inv_x[..., None, None]
    y_hat = _group_rms_norm(y.float(), dim=-1, eps=1e-2)
    m = (x_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
    s_y = (y_hat.unsqueeze(-2) * k.float()).sum(dim=-1) * (dh ** -0.5)
    return m, s_y


def butterfly_write_ref(
    x: torch.Tensor,
    y: torch.Tensor,
    theta: torch.Tensor,
    wc: torch.Tensor,
    dw: torch.Tensor,
    ggate: torch.Tensor,
    next_k: torch.Tensor | None = None,
    reverse_bf: bool = False,
):
    """Reference SO(8) butterfly rotation, gated write, and optional fused next-layer read stats."""
    x_rot = butterfly_so8(x.float(), theta, reverse=reverse_bf)
    x_next = (x_rot * (1.0 + ggate).unsqueeze(-1) + (wc.float() + dw.unsqueeze(-1)) * y.float().unsqueeze(-2)).to(x.dtype)
    if next_k is None:
        return x_next
    e_next, sr_next, inv_next = butterfly_read_stats_ref(x_next, next_k)
    return x_next, e_next, sr_next, inv_next
