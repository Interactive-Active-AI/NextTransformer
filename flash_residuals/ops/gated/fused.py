"""Fused Triton kernels for Gated Residual (Qwen3.8-Flash-Next / Qwen4 GR).

Supports independent fusion switches (`fuse_read`, `fuse_write`) and backward memory
strategy (`save_read_gate=True` vs `save_read_gate=False` recompute) so activation
footprint and latency trade-offs can be measured cleanly.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from flash_residuals.utils.precision import is_cuda_bf16


def can_use_gated_read_triton(
    streams: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    bias_read: torch.Tensor | None = None,
    w_write: torch.Tensor | None = None,
    bias_write: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    *,
    read_only: bool = False,
) -> bool:
    if not (is_cuda_bf16(streams) and streams.ndim == 4):
        return False
    b, t, n, d = streams.shape
    m = b * t
    if n not in (2, 4, 8) or d < 64 or d % 64 != 0 or d > 4096 or m == 0:
        return False
    if w_down.ndim != 2 or w_up.ndim != 2:
        return False
    r = w_down.shape[1]
    if w_down.shape != (n * d, r) or w_up.shape != (r, n * d) or r < 1 or r > 256:
        return False
    if streams.device.index != torch.cuda.current_device():
        return False
    tensors = [w_down, w_up]
    if bias_read is not None:
        if bias_read.shape != (n, d):
            return False
        tensors.append(bias_read)
    if norm_weight is not None:
        if norm_weight.shape != (n, d):
            return False
        tensors.append(norm_weight)
    if not read_only:
        if w_write is None or w_write.shape != (n * d, n):
            return False
        tensors.append(w_write)
        if bias_write is not None:
            if bias_write.shape != (n,):
                return False
            tensors.append(bias_write)
    return all(
        p.device == streams.device and p.dtype in (torch.float32, torch.bfloat16)
        for p in tensors
    )


def can_use_gated_write_triton(
    streams: torch.Tensor,
    update: torch.Tensor,
    g_write: torch.Tensor,
) -> bool:
    if not (is_cuda_bf16(streams) and is_cuda_bf16(update) and streams.ndim == 4 and update.ndim == 3):
        return False
    b, t, n, d = streams.shape
    return (
        n in (2, 4, 8)
        and d > 0
        and d % 4 == 0
        and b * t > 0
        and streams.device.index == torch.cuda.current_device()
        and update.device == g_write.device == streams.device
        and update.shape == (b, t, d)
        and g_write.shape == (b, t, n)
        and g_write.dtype in (torch.float32, torch.bfloat16)
    )


@triton.jit
def _per_stream_rmsnorm_fwd_kernel(
    X, NW, Y, RSTD,
    M, EPS,
    N: tl.constexpr, D: tl.constexpr,
    HAS_NW: tl.constexpr,
    BD: tl.constexpr,
):
    """One program per (token, stream) row: computes rstd and normalized stream."""
    pid = tl.program_id(0).to(tl.int64)
    total_rows = M * N
    if pid >= total_rows:
        return
    s = pid % N
    row_base = pid * D
    ss = 0.0
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = cols < D
        x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        ss += tl.sum(x * x, axis=0)
    rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
    tl.store(RSTD + pid, rstd)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = cols < D
        x = tl.load(X + row_base + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd
        if HAS_NW:
            nw = tl.load(NW + s * D + cols, mask=mask, other=1.0).to(tl.float32)
            y = y * nw
        tl.store(Y + row_base + cols, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _per_stream_rmsnorm_bwd_kernel(
    X, RSTD, NW, DY, DX, DNW,
    M,
    N: tl.constexpr, D: tl.constexpr,
    HAS_NW: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Per-stream RMSNorm backward across (M, N) rows; accumulates d_nw per stream."""
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    total_rows = M * N
    live = rows < total_rows
    stream_ids = rows % N

    rstd = tl.load(RSTD + rows, mask=live, other=0.0)
    dot = tl.zeros((ROWS,), dtype=tl.float32)
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        off = rows[:, None] * D + cols[None, :]
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_NW:
            nw = tl.load(NW + stream_ids[:, None] * D + cols[None, :], mask=mask, other=1.0).to(tl.float32)
            dot += tl.sum(dy * nw * x, axis=1)
        else:
            dot += tl.sum(dy * x, axis=1)

    coeff = dot * (rstd * rstd * (1.0 / D))
    for d0 in range(0, D, BD):
        cols = d0 + tl.arange(0, BD)
        mask = live[:, None] & (cols < D)[None, :]
        off = rows[:, None] * D + cols[None, :]
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_NW:
            nw = tl.load(NW + stream_ids[:, None] * D + cols[None, :], mask=mask, other=1.0).to(tl.float32)
            dx = rstd[:, None] * (dy * nw - x * coeff[:, None])
            # Accumulate d_nw per stream s
            dnw_row = dy * (x * rstd[:, None])
            for s in tl.static_range(N):
                s_mask = (stream_ids == s) & live
                dnw_s = tl.sum(tl.where(s_mask[:, None], dnw_row, 0.0), axis=0)
                tl.atomic_add(DNW + s * D + cols, dnw_s, mask=(cols < D))
        else:
            dx = rstd[:, None] * (dy - x * coeff[:, None])
        tl.store(DX + off, dx.to(tl.bfloat16), mask=mask)


@triton.jit
def _gated_read_fused_fwd_kernel(
    H_HAT, Z, W_UP, B_READ, OUT, G_SAVE,
    M, R, READ_SCALE,
    N: tl.constexpr, D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SAVE_GATE: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
):
    """Fused low-rank read gate (`z @ w_up + bias` -> `scale*sigmoid`) * H_hat -> mean over N.

    When `SAVE_GATE=False`, `g_read` is never materialized in HBM.
    """
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask_md = live[:, None] & (cols < D)[None, :]

    r_offs = tl.arange(0, BR)
    z_mask = live[:, None] & (r_offs < R)[None, :]
    z_tile = tl.load(Z + rows[:, None] * R + r_offs[None, :], mask=z_mask, other=0.0).to(tl.bfloat16)

    acc = tl.zeros((BM, BD), dtype=tl.float32)
    inv_n = 1.0 / N
    for s in tl.static_range(N):
        w_col = s * D + cols
        w_mask = (r_offs[:, None] < R) & (cols[None, :] < D)
        w_tile = tl.load(W_UP + r_offs[:, None] * (N * D) + w_col[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
        logits = tl.dot(z_tile, w_tile, out_dtype=tl.float32)
        if HAS_BIAS:
            b = tl.load(B_READ + s * D + cols, mask=(cols < D), other=0.0).to(tl.float32)
            logits = logits + b[None, :]
        g = (READ_SCALE * tl.sigmoid(logits)).to(tl.bfloat16)
        if SAVE_GATE:
            tl.store(G_SAVE + (rows[:, None] * N + s) * D + cols[None, :], g, mask=mask_md)
        h = tl.load(H_HAT + (rows[:, None] * N + s) * D + cols[None, :], mask=mask_md, other=0.0).to(tl.float32)
        acc += g.to(tl.float32) * h
    tl.store(OUT + rows[:, None] * D + cols[None, :], (acc * inv_n).to(tl.bfloat16), mask=mask_md)


@triton.jit
def _gated_read_recompute_bwd_kernel(
    STREAMS, RSTD, NW, Z, W_UP, B_READ, G_OUT,
    DH_HAT, DZ, DW_UP, DB_READ,
    M, R, READ_SCALE,
    N: tl.constexpr, D: tl.constexpr,
    HAS_NW: tl.constexpr, HAS_BIAS: tl.constexpr,
    BM: tl.constexpr, BD: tl.constexpr, BR: tl.constexpr,
):
    """Fused recompute backward: recomputes H_hat and g_read in registers without saving [M,N,D] gates."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask_md = live[:, None] & (cols < D)[None, :]
    r_offs = tl.arange(0, BR)
    z_mask = live[:, None] & (r_offs < R)[None, :]

    z_tile = tl.load(Z + rows[:, None] * R + r_offs[None, :], mask=z_mask, other=0.0).to(tl.bfloat16)
    gx = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask_md, other=0.0).to(tl.float32) * (1.0 / N)
    dz_acc = tl.zeros((BM, BR), dtype=tl.float32)

    for s in tl.static_range(N):
        w_col = s * D + cols
        w_mask = (r_offs[:, None] < R) & (cols[None, :] < D)
        w_tile = tl.load(W_UP + r_offs[:, None] * (N * D) + w_col[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
        logits = tl.dot(z_tile, w_tile, out_dtype=tl.float32)
        if HAS_BIAS:
            b = tl.load(B_READ + s * D + cols, mask=(cols < D), other=0.0).to(tl.float32)
            logits = logits + b[None, :]
        sig = tl.sigmoid(logits)
        g = (READ_SCALE * sig).to(tl.bfloat16).to(tl.float32)

        row_s = rows * N + s
        rstd_s = tl.load(RSTD + row_s, mask=live, other=0.0)[:, None]
        x_s = tl.load(STREAMS + row_s[:, None] * D + cols[None, :], mask=mask_md, other=0.0).to(tl.float32)
        h_hat = x_s * rstd_s
        if HAS_NW:
            nw = tl.load(NW + s * D + cols, mask=(cols < D), other=1.0).to(tl.float32)
            h_hat = h_hat * nw[None, :]
        h_hat = h_hat.to(tl.bfloat16).to(tl.float32)

        dh = gx * g
        tl.store(DH_HAT + row_s[:, None] * D + cols[None, :], dh.to(tl.bfloat16), mask=mask_md)

        # d(read_scale * sig)/d(logits) = read_scale * sig * (1 - sig)
        d_logits = (gx * h_hat) * (READ_SCALE * sig * (1.0 - sig))
        d_logits = tl.where(mask_md, d_logits, 0.0)
        if HAS_BIAS:
            db_s = tl.sum(d_logits, axis=0)
            tl.atomic_add(DB_READ + s * D + cols, db_s, mask=(cols < D))
        d_logits_bf = d_logits.to(tl.bfloat16)
        dz_acc += tl.dot(d_logits_bf, tl.trans(w_tile), out_dtype=tl.float32)
        dw_s = tl.dot(tl.trans(z_tile), d_logits_bf, out_dtype=tl.float32)
        tl.atomic_add(DW_UP + r_offs[:, None] * (N * D) + w_col[None, :], dw_s, mask=w_mask)

    tl.atomic_add(DZ + rows[:, None] * R + r_offs[None, :], dz_acc, mask=z_mask)


@triton.jit
def _gated_read_saved_bwd_kernel(
    H_HAT, G_SAVE, G_OUT, DH_HAT, D_LOGITS,
    M, READ_SCALE,
    N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Backward when g_read and H_hat are saved: produces d_H_hat_read and d_logits without recomputing z @ w_up."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask_md = live[:, None] & (cols < D)[None, :]
    gx = tl.load(G_OUT + rows[:, None] * D + cols[None, :], mask=mask_md, other=0.0).to(tl.float32) * (1.0 / N)
    inv_scale = 1.0 / tl.where(READ_SCALE == 0.0, 1.0, READ_SCALE)
    for s in tl.static_range(N):
        off = (rows[:, None] * N + s) * D + cols[None, :]
        g = tl.load(G_SAVE + off, mask=mask_md, other=0.0).to(tl.float32)
        h = tl.load(H_HAT + off, mask=mask_md, other=0.0).to(tl.float32)
        sig = g * inv_scale
        dh = gx * g
        dl = (gx * h) * (g * (1.0 - sig))
        tl.store(DH_HAT + off, dh.to(tl.bfloat16), mask=mask_md)
        tl.store(D_LOGITS + off, dl.to(tl.bfloat16), mask=mask_md)


class FastGatedRead(torch.autograd.Function):
    """Fused Qwen4 Gated Residual read with toggleable `save_read_gate` vs recompute backward."""

    @staticmethod
    def forward(
        ctx,
        streams: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        bias_read: torch.Tensor | None,
        w_write: torch.Tensor | None,
        bias_write: torch.Tensor | None,
        norm_weight: torch.Tensor | None,
        eps: float,
        read_scale: float,
        write_scale: float,
        read_only: bool,
        save_read_gate: bool,
    ):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        r = w_down.shape[1]
        has_nw = norm_weight is not None
        has_br = bias_read is not None
        has_bw = (not read_only) and (bias_write is not None)

        nw_c = (norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()) if has_nw else s_c
        br_c = (bias_read if bias_read.is_contiguous() else bias_read.contiguous()) if has_br else s_c

        # 1. Per-stream RMSNorm -> H_hat [M, N, D] and rstd [M, N]
        h_hat = torch.empty_like(s_c)
        rstd = torch.empty((m, n), device=s_c.device, dtype=torch.float32)
        bd_norm = 256 if d >= 256 else 128
        _per_stream_rmsnorm_fwd_kernel[(m * n,)](
            s_c, nw_c, h_hat, rstd, m, float(eps),
            N=n, D=d, HAS_NW=has_nw, BD=bd_norm, num_warps=4,
        )

        # 2. Low-rank projection z = flat(H_hat) @ w_down (+ write gate logits if not read_only)
        flat = h_hat.view(m, n * d)
        wd_bf = w_down if w_down.dtype == torch.bfloat16 else w_down.to(torch.bfloat16)
        z = torch.mm(flat, wd_bf)

        if read_only:
            g_write = None
        else:
            ww_bf = w_write if w_write.dtype == torch.bfloat16 else w_write.to(torch.bfloat16)
            w_logits = torch.mm(flat, ww_bf).float()
            if has_bw:
                w_logits = w_logits + bias_write.float()
            g_write = (write_scale * torch.sigmoid(w_logits)).view(b, t, n)

        # 3. Fused read gate + weighted average across N streams
        wu_bf = (w_up if w_up.dtype == torch.bfloat16 else w_up.to(torch.bfloat16)).contiguous()
        out = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        g_save = torch.empty_like(s_c) if save_read_gate else out
        br_pad = max(16, triton.next_power_of_2(r))
        bm, bd = 64, 64
        _gated_read_fused_fwd_kernel[(triton.cdiv(m, bm), triton.cdiv(d, bd))](
            h_hat, z, wu_bf, br_c, out, g_save, m, r, float(read_scale),
            N=n, D=d, HAS_BIAS=has_br, SAVE_GATE=save_read_gate,
            BM=bm, BD=bd, BR=br_pad, num_warps=4, num_stages=2,
        )

        ctx.eps = float(eps)
        ctx.read_scale = float(read_scale)
        ctx.write_scale = float(write_scale)
        ctx.read_only = read_only
        ctx.save_read_gate = save_read_gate
        ctx.has_nw = has_nw
        ctx.has_br = has_br
        ctx.has_bw = has_bw
        ctx.wd_dtype = w_down.dtype
        ctx.wu_dtype = w_up.dtype
        ctx.br_dtype = bias_read.dtype if has_br else None
        ctx.ww_dtype = w_write.dtype if not read_only else None
        ctx.bw_dtype = bias_write.dtype if has_bw else None
        ctx.nw_dtype = norm_weight.dtype if has_nw else None

        if save_read_gate:
            ctx.save_for_backward(
                s_c, rstd, h_hat, z, g_save, w_down, wu_bf,
                bias_read if has_br else torch.empty(0, device=s_c.device),
                w_write if not read_only else torch.empty(0, device=s_c.device),
                g_write if not read_only else torch.empty(0, device=s_c.device),
                norm_weight if has_nw else torch.empty(0, device=s_c.device),
            )
        else:
            # Recompute strategy: DO NOT save h_hat [M,N,D] or g_save [M,N,D]!
            ctx.save_for_backward(
                s_c, rstd, z, w_down, wu_bf,
                bias_read if has_br else torch.empty(0, device=s_c.device),
                w_write if not read_only else torch.empty(0, device=s_c.device),
                g_write if not read_only else torch.empty(0, device=s_c.device),
                norm_weight if has_nw else torch.empty(0, device=s_c.device),
            )
        return out, g_write

    @staticmethod
    def backward(ctx, g_out, g_write_grad):
        if ctx.save_read_gate:
            s_c, rstd, h_hat, z, g_save, w_down, wu_bf, br_t, ww_t, g_write, nw_t = ctx.saved_tensors
        else:
            s_c, rstd, z, w_down, wu_bf, br_t, ww_t, g_write, nw_t = ctx.saved_tensors
            h_hat = None
            g_save = None

        b, t, n, d = s_c.shape
        m = b * t
        r = w_down.shape[1]
        g_out_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        dh_hat = torch.empty_like(s_c)

        if ctx.save_read_gate:
            d_logits = torch.empty_like(s_c)
            rows_s, bd_s = 8, 128
            _gated_read_saved_bwd_kernel[(triton.cdiv(m, rows_s), triton.cdiv(d, bd_s))](
                h_hat, g_save, g_out_c, dh_hat, d_logits, m, ctx.read_scale,
                N=n, D=d, ROWS=rows_s, BD=bd_s, num_warps=4,
            )
            dl2d = d_logits.view(m, n * d)
            dz = torch.mm(dl2d, wu_bf.T)
            dw_up = torch.mm(z.T, dl2d)
            d_br = dl2d.float().sum(dim=0).view(n, d) if ctx.has_br else None
        else:
            dz_f32 = torch.zeros((m, r), device=s_c.device, dtype=torch.float32)
            dw_up_f32 = torch.zeros((r, n * d), device=s_c.device, dtype=torch.float32)
            d_br_f32 = torch.zeros((n, d), device=s_c.device, dtype=torch.float32) if ctx.has_br else dz_f32
            nw_ptr = (nw_t if nw_t.is_contiguous() else nw_t.contiguous()) if ctx.has_nw else s_c
            br_ptr = (br_t if br_t.is_contiguous() else br_t.contiguous()) if ctx.has_br else s_c
            br_pad = max(16, triton.next_power_of_2(r))
            bm, bd = 64, 64
            _gated_read_recompute_bwd_kernel[(triton.cdiv(m, bm), triton.cdiv(d, bd))](
                s_c, rstd, nw_ptr, z, wu_bf, br_ptr, g_out_c,
                dh_hat, dz_f32, dw_up_f32, d_br_f32, m, r, ctx.read_scale,
                N=n, D=d, HAS_NW=ctx.has_nw, HAS_BIAS=ctx.has_br,
                BM=bm, BD=bd, BR=br_pad, num_warps=4, num_stages=2,
            )
            dz = dz_f32.to(torch.bfloat16)
            dw_up = dw_up_f32
            d_br = d_br_f32 if ctx.has_br else None

            # Recompute h_hat transiently for d_w_down / d_w_write GEMMs (freed immediately after backward)
            h_hat = torch.empty_like(s_c)
            bd_norm = 256 if d >= 256 else 128
            rstd_tmp = torch.empty_like(rstd)
            _per_stream_rmsnorm_fwd_kernel[(m * n,)](
                s_c, nw_ptr, h_hat, rstd_tmp, m, ctx.eps,
                N=n, D=d, HAS_NW=ctx.has_nw, BD=bd_norm, num_warps=4,
            )

        flat_h = h_hat.view(m, n * d)
        wd_bf = w_down if w_down.dtype == torch.bfloat16 else w_down.to(torch.bfloat16)
        dw_down = torch.mm(flat_h.T, dz)
        dh_flat = dh_hat.view(m, n * d)
        dh_flat.addmm_(dz, wd_bf.T)

        d_ww = None
        d_bw = None
        if not ctx.read_only and g_write_grad is not None and ctx.write_scale != 0.0:
            sig_w = g_write.float() * (1.0 / ctx.write_scale)
            dw_log = (g_write_grad.float() * (g_write.float() * (1.0 - sig_w))).view(m, n)
            if ctx.has_bw:
                d_bw = dw_log.sum(dim=0).to(ctx.bw_dtype)
            dw_log_bf = dw_log.to(torch.bfloat16)
            d_ww = torch.mm(flat_h.T, dw_log_bf).to(ctx.ww_dtype)
            ww_bf = ww_t if ww_t.dtype == torch.bfloat16 else ww_t.to(torch.bfloat16)
            dh_flat.addmm_(dw_log_bf, ww_bf.T)
        elif not ctx.read_only:
            d_ww = torch.zeros_like(ww_t)
            if ctx.has_bw:
                d_bw = torch.zeros(n, device=s_c.device, dtype=ctx.bw_dtype)

        # Per-stream RMSNorm backward -> d_streams and d_norm_weight
        d_streams = torch.empty_like(s_c)
        d_nw_f32 = torch.zeros((n, d), device=s_c.device, dtype=torch.float32) if ctx.has_nw else d_streams
        nw_ptr = (nw_t if nw_t.is_contiguous() else nw_t.contiguous()) if ctx.has_nw else s_c
        rows_b, bd_b = 4, (256 if d >= 256 else 128)
        _per_stream_rmsnorm_bwd_kernel[(triton.cdiv(m * n, rows_b),)](
            s_c, rstd, nw_ptr, dh_hat, d_streams, d_nw_f32, m,
            N=n, D=d, HAS_NW=ctx.has_nw, ROWS=rows_b, BD=bd_b, num_warps=4,
        )

        return (
            d_streams,
            dw_down.to(ctx.wd_dtype),
            dw_up.to(ctx.wu_dtype),
            d_br.to(ctx.br_dtype) if ctx.has_br else None,
            d_ww,
            d_bw,
            d_nw_f32.to(ctx.nw_dtype) if ctx.has_nw else None,
            None, None, None, None, None,
        )


@triton.jit
def _gated_write_fwd_kernel(
    STREAMS, UPD, GW, OUT,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    cols = pid_d * BD + tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    for s in tl.static_range(N):
        w = tl.load(GW + rows * N + s, mask=live, other=0.0).to(tl.float32)[:, None]
        off = (rows[:, None] * N + s) * D + cols[None, :]
        st = tl.load(STREAMS + off, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + off, (st + w * u).to(tl.bfloat16), mask=mask)


@triton.jit
def _gated_write_bwd_kernel(
    G_OUT, UPD, GW, D_UPD, D_GW,
    M, N: tl.constexpr, D: tl.constexpr,
    ROWS: tl.constexpr, BD: tl.constexpr,
):
    """Fused write backward: d_update = sum_s gw_s * g_out_s, d_gw_s = sum_d g_out_s * u (d_streams = g_out zero-copy)."""
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * ROWS + tl.arange(0, ROWS)
    live = rows < M
    if N == 4:
        w0 = tl.load(GW + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)
        w1 = tl.load(GW + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)
        w2 = tl.load(GW + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)
        w3 = tl.load(GW + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)
        dg0 = tl.zeros((ROWS,), dtype=tl.float32)
        dg1 = tl.zeros((ROWS,), dtype=tl.float32)
        dg2 = tl.zeros((ROWS,), dtype=tl.float32)
        dg3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g0 = tl.load(G_OUT + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g1 = tl.load(G_OUT + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g2 = tl.load(G_OUT + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            g3 = tl.load(G_OUT + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            dg0 += tl.sum(g0 * u, axis=1)
            dg1 += tl.sum(g1 * u, axis=1)
            dg2 += tl.sum(g2 * u, axis=1)
            dg3 += tl.sum(g3 * u, axis=1)
            du = w0[:, None] * g0 + w1[:, None] * g1 + w2[:, None] * g2 + w3[:, None] * g3
            tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)
        tl.store(D_GW + rows * 4 + 0, dg0, mask=live)
        tl.store(D_GW + rows * 4 + 1, dg1, mask=live)
        tl.store(D_GW + rows * 4 + 2, dg2, mask=live)
        tl.store(D_GW + rows * 4 + 3, dg3, mask=live)
    else:
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            u = tl.load(UPD + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            du = tl.zeros((ROWS, BD), dtype=tl.float32)
            for s in tl.static_range(N):
                ws = tl.load(GW + rows * N + s, mask=live, other=0.0).to(tl.float32)
                gs = tl.load(G_OUT + (rows[:, None] * N + s) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                du += ws[:, None] * gs
                tl.atomic_add(D_GW + rows * N + s, tl.sum(gs * u, axis=1), mask=live)
            tl.store(D_UPD + rows[:, None] * D + cols[None, :], du.to(tl.bfloat16), mask=mask)


class FastGatedWrite(torch.autograd.Function):
    """Fused Qwen4 Gated Residual write kernel (`streams + g_write * update`)."""

    @staticmethod
    def forward(ctx, streams: torch.Tensor, update: torch.Tensor, g_write: torch.Tensor):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        u_c = update if update.is_contiguous() else update.contiguous()
        gw_c = g_write if g_write.is_contiguous() else g_write.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        out = torch.empty_like(s_c)
        rows, bd = 4, (256 if d >= 256 else 128)
        _gated_write_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
            s_c, u_c, gw_c, out, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.gw_dtype = g_write.dtype
        ctx.save_for_backward(u_c, gw_c)
        return out

    @staticmethod
    def backward(ctx, g_out):
        u_c, gw_c = ctx.saved_tensors
        g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
        b, t, n, d = g_c.shape
        m = b * t
        d_upd = torch.empty_like(u_c)
        d_gw = torch.empty((b, t, n), device=g_c.device, dtype=torch.float32) if n == 4 else torch.zeros((b, t, n), device=g_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _gated_write_bwd_kernel[(triton.cdiv(m, rows),)](
            g_c, u_c, gw_c, d_upd, d_gw, m, N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        # Zero-copy d_streams = g_out (streams + gw * update has identity Jacobian wrt streams)
        return g_out, d_upd, d_gw.to(ctx.gw_dtype)


def gated_read_fused(
    streams: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    bias_read: torch.Tensor | None = None,
    w_write: torch.Tensor | None = None,
    bias_write: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    read_scale: float = 2.0,
    write_scale: float = 2.0,
    read_only: bool = False,
    save_read_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return FastGatedRead.apply(
        streams, w_down, w_up, bias_read, w_write, bias_write, norm_weight,
        eps, read_scale, write_scale, read_only, save_read_gate,
    )


def gated_write_fused(
    streams: torch.Tensor,
    update: torch.Tensor,
    g_write: torch.Tensor,
) -> torch.Tensor:
    return FastGatedWrite.apply(streams, update, g_write)
