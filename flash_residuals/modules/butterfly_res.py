"""Standalone ButterflyRes modules backed by `flash_residuals.ops.butterfly_res`."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from flash_residuals.ops.butterfly_res import (
    butterfly_so8,
    can_use_butterfly_triton,
    triton_butterfly_bf_write_nextstats,
    triton_butterfly_read_reduce,
    triton_butterfly_read_stats,
    triton_butterfly_write_stats,
)


def _group_rms_norm(x: torch.Tensor, dim, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=dim, keepdim=True) + eps)


class ButterflySublayer(nn.Module):
    """SO(8) 3-stage hypercube Butterfly-Givens residual sublayer wrapper."""

    def __init__(
        self,
        width: int,
        groups: int = 24,
        streams: int = 8,
        n_roles: int = 1,
        rank: int = 32,
        reverse_bf: bool = False,
        *,
        fused: bool | None = None,
    ):
        super().__init__()
        self.width = width
        self.groups = groups
        self.dh = width // groups
        self.streams = streams
        self.n_roles = n_roles
        self.ng = groups * streams
        self.rank = rank
        self.reverse_bf = reverse_bf
        self.n_angles = 12
        self.fused = fused

        self.R_c = nn.Parameter(torch.empty(n_roles, groups, streams, self.dh))
        self.W_c = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.K = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.W_r1 = nn.Parameter(torch.empty(rank, 2 * self.ng))
        self.W_r2 = nn.Parameter(torch.empty(n_roles * self.ng, rank))
        self.W_p1 = nn.Parameter(torch.empty(rank, 4 * self.ng))
        self.W_p2 = nn.Parameter(torch.empty(groups * (self.n_angles + 2 * streams), rank))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.R_c.device.type == "meta":
            return
        eta_r = torch.randn_like(self.R_c) * 0.02
        self.R_c.copy_((1.0 / self.streams) + eta_r - eta_r.mean(dim=-2, keepdim=True))
        eta_w = torch.randn_like(self.W_c) * 0.02
        self.W_c.copy_(1.0 + eta_w - eta_w.mean(dim=-2, keepdim=True))
        nn.init.normal_(self.K, std=0.5)
        nn.init.normal_(self.W_r1, std=self.W_r1.shape[1] ** -0.5)
        nn.init.normal_(self.W_p1, std=self.W_p1.shape[1] ** -0.5)
        self.W_r2.zero_()
        self.W_p2.zero_()

    def _use_triton(self, x: torch.Tensor, fused: bool | None) -> bool:
        choice = self.fused if fused is None else fused
        if choice is False:
            return False
        ok = can_use_butterfly_triton(x)
        if choice is True and not ok:
            raise ValueError("fused ButterflySublayer requires CUDA, Triton, streams=8, and dh in (32, 64, 128)")
        return ok

    def read(self, x: torch.Tensor, pre_stats=None, *, fused: bool | None = None):
        b, t, g, n, dh = x.shape
        dt = x.dtype
        if self._use_triton(x, fused):
            e_x, s_r, inv_x = pre_stats if pre_stats is not None else triton_butterfly_read_stats(x, self.K)
            ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(b, t, 2 * self.ng).to(dt)
            h_r = _group_rms_norm(F.silu(F.linear(ctx_r, self.W_r1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
            dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(b, t, self.n_roles, g, n)
            u = triton_butterfly_read_reduce(x, self.R_c, dr)
            out = (
                u[0].reshape(b, t, g * dh)
                if self.n_roles == 1
                else tuple(u[i].reshape(b, t, g * dh) for i in range(self.n_roles))
            )
            dr_mean = dr[:, :, 0] if self.n_roles == 1 else dr.mean(dim=2)
            return out, (inv_x, e_x, dr_mean)

        xf = x.float()
        x_hat = _group_rms_norm(xf, dim=(-2, -1), eps=1e-6)
        e_x = (x_hat * x_hat.mean(dim=-2, keepdim=True)).mean(dim=-1)
        s_r = (x_hat * self.K.float()).sum(dim=-1) * (dh ** -0.5)
        ctx_r = torch.cat((e_x, s_r), dim=-1).reshape(b, t, 2 * self.ng).to(dt)
        h_r = _group_rms_norm(F.silu(F.linear(ctx_r, self.W_r1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        dr = (F.linear(h_r, self.W_r2.to(dt)).float() * (self.rank ** -0.5)).view(b, t, self.n_roles, g, n)
        if self.n_roles == 1:
            out = ((self.R_c[0].float() + dr[:, :, 0].unsqueeze(-1)) * xf).sum(dim=-2).to(dt).reshape(b, t, g * dh)
            dr_mean = dr[:, :, 0]
        else:
            out = tuple(
                ((self.R_c[i].float() + dr[:, :, i].unsqueeze(-1)) * xf).sum(dim=-2).to(dt).reshape(b, t, g * dh)
                for i in range(self.n_roles)
            )
            dr_mean = dr.mean(dim=2)
        return out, (x_hat, e_x, dr_mean)

    def write(self, x: torch.Tensor, y: torch.Tensor, fb, next_k=None, *, fused: bool | None = None):
        b, t, g, n, dh = x.shape
        dt = x.dtype
        yh = y.view(b, t, g, dh)
        if self._use_triton(x, fused):
            inv_x, e_x, dr_mean = fb
            m, s_y = triton_butterfly_write_stats(x, yh, self.K, inv_x)
            ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(b, t, 4 * self.ng).to(dt)
            h_w = _group_rms_norm(F.silu(F.linear(ctx_w, self.W_p1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
            post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(b, t, g, self.n_angles + 2 * n)
            theta, dw, ggate = post.split((self.n_angles, n, n), dim=-1)
            res = triton_butterfly_bf_write_nextstats(x, yh, theta, self.W_c, dw, ggate, next_k, self.reverse_bf)
            return (res[0], res[1:]) if next_k is not None else (res, None)

        x_hat, e_x, dr_mean = fb
        xf, yf = x.float(), yh.float()
        y_hat = _group_rms_norm(yf, dim=-1, eps=1e-2)
        m = (x_hat * y_hat.unsqueeze(-2)).mean(dim=-1)
        s_y = (y_hat.unsqueeze(-2) * self.K.float()).sum(dim=-1) * (dh ** -0.5)
        ctx_w = torch.cat((m, s_y, e_x, dr_mean), dim=-1).reshape(b, t, 4 * self.ng).to(dt)
        h_w = _group_rms_norm(F.silu(F.linear(ctx_w, self.W_p1.to(dt))).float(), dim=-1, eps=1e-6).to(dt)
        post = (F.linear(h_w, self.W_p2.to(dt)).float() * (self.rank ** -0.5)).view(b, t, g, self.n_angles + 2 * n)
        theta, dw, ggate = post.split((self.n_angles, n, n), dim=-1)
        x_rot = butterfly_so8(xf, theta, reverse=self.reverse_bf)
        return (x_rot * (1.0 + ggate).unsqueeze(-1) + (self.W_c.float() + dw.unsqueeze(-1)) * yf.unsqueeze(-2)).to(dt), None


class ButterflyReadout(nn.Module):
    """Stream readout collapsing `[B, T, G, N, Dh]` to `[B, T, G * Dh]`."""

    def __init__(self, width: int, groups: int = 24, streams: int = 8, *, fused: bool = False):
        self.fused = fused
        super().__init__()
        self.groups = groups
        self.streams = streams
        self.dh = width // groups
        self.readout_r = nn.Parameter(torch.empty(groups, streams, self.dh))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.readout_r.device.type == "meta":
            return
        eta = torch.randn_like(self.readout_r) * 0.02
        self.readout_r.copy_((1.0 / self.streams) + eta - eta.mean(dim=-2, keepdim=True))

    def forward(self, x: torch.Tensor, *, fused: bool | None = None) -> torch.Tensor:
        use_f = self.fused if fused is None else fused
        if use_f and can_use_butterfly_triton(x) and x.dtype == torch.bfloat16:
            from flash_residuals.ops.butterfly_res.fused import triton_butterfly_readout
            return triton_butterfly_readout(x, self.readout_r)
        b, t, g, _, dh = x.shape
        return (x.float() * self.readout_r.float()).sum(dim=-2).to(x.dtype).reshape(b, t, g * dh)
