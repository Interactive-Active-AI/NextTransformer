"""DeepSeek V4.1 Single-Pass mHC (explicit cross-layer weight passing + 3 fusion modes).

In Single-Pass mHC (DeepSeek V4.1 Tech Report §2.4.1), sublayer `l` receives explicit
weights `W_l = (H_pre_l, H_post_l, H_res_l)` predicted from the previous state `S_{l-1}`
(or initialized at layer 0), allowing the residual update `S_{l+1} = H_res_l @ S_l + H_post_l * y_l`,
next input read `u_{l+1} = H_pre_{l+1} @ S_{l+1}`, and next-next weight projection
`W_{l+2} = maps_{l+2}(S_{l+1})` to fuse without data-dependency stalls on Sinkhorn.

For four streams on SM8x with widths divisible by 128 up to 2048, keep
the BF16 mix, write and read boundaries in one transition. The optional
read RMS and predictor projection use separate launches. The projected
mode also folds the state skip into the predictor RMS derivative.

Modes supported for A800 ablation:
- `mode="ref"`: step-by-step PyTorch reference baseline.
- `mode="fuse_update_read"`: fuses residual update + input read (+ optional pre-RMSNorm) in one pass.
- `mode="fuse_all"`: additionally fuses next-sublayer RMSNorm + weight projection into the same pass,
  with a split norm-projection fallback for wide four-stream inputs.
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON, MAX_ROW, is_cuda_bf16
from .naive import mhc_maps_ref

_F32_EPS = float(torch.finfo(torch.float32).eps)

if HAS_TRITON:
    from . import _single_pass_bf16 as _rounded
    from .fast import (
        _fast_mhc_gating_sk_bwd_l1,
        _fast_mhc_gating_sk_fwd,
        _fast_sk_iter_bwd,
        _fast_sk_iter_fwd,
        _get_sk_scratch,
        _mhc_bwd_k3_dx_add_dproj_kernel,
        _norm_proj_fwd_1pass_kernel,
        _rstd_only_kernel,
        can_use_mhc_fast_triton,
        mhc_mix_write_sum_fast,
    )


def can_use_single_pass_mhc_triton(
    streams: torch.Tensor,
    output: torch.Tensor,
    post: torch.Tensor,
    res: torch.Tensor,
    pre_next: torch.Tensor,
    proj_next2: torch.Tensor | None = None,
    bias_next2: torch.Tensor | None = None,
    gates_next2: torch.Tensor | None = None,
    iterations: int = 20,
) -> bool:
    if not (HAS_TRITON and is_cuda_bf16(streams) and is_cuda_bf16(output)):
        return False
    if streams.ndim != 4 or output.ndim != 3:
        return False
    b, t, n, d = streams.shape
    m = b * t
    if n not in (2, 4, 8) or d < 64 or d % 64 != 0 or d > MAX_ROW or m == 0:
        return False
    if streams.device.index != torch.cuda.current_device() or output.device != streams.device:
        return False
    if output.shape != (b, t, d) or post.shape != (b, t, n) or res.shape != (b, t, n, n) or pre_next.shape != (b, t, n):
        return False
    if not all(
        x.device == streams.device and x.dtype in (torch.float32, torch.bfloat16)
        for x in (post, res, pre_next)
    ):
        return False
    if proj_next2 is not None:
        c = 2 * n + n * n
        if bias_next2 is None or gates_next2 is None:
            return False
        if not (
            isinstance(iterations, int)
            and iterations >= 1
            and proj_next2.device == bias_next2.device == gates_next2.device == streams.device
            and proj_next2.shape == (n * d, c)
            and bias_next2.shape == (c,)
            and gates_next2.shape == (3,)
            and proj_next2.dtype in (torch.float32, torch.bfloat16)
            and bias_next2.dtype in (torch.float32, torch.bfloat16)
            and gates_next2.dtype in (torch.float32, torch.bfloat16)
        ):
            return False
    return True


def _mhc_maps_fast_helper(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _FastMhcMapsOnly.apply(streams, projection.contiguous(), bias.contiguous(), gates.contiguous(), iterations)


def _use_local_sk(n: int, iterations: int, m: int) -> bool:
    # Bound register usage and the final reduction to 16,384 partials.
    return n == 4 and 1 <= iterations <= 20 and m <= 131072


def _projection_backward(kernel, x, g, projection, coeff, *stream_grads, bk=128, chunk=24):
    """Each token group owns its FP32 panel when deterministic reductions are requested."""
    m = g.shape[0]
    k, c = projection.shape
    bm = 64
    chunk = chunk if m >= 4096 else 4
    groups = triton.cdiv(m, bm * chunk)
    partials = torch.are_deterministic_algorithms_enabled()
    if partials:
        dp = projection.new_empty((groups, k, c), dtype=torch.float32)
    else:
        dp = projection.new_zeros((k, c), dtype=torch.float32)
    kernel[(triton.cdiv(k, bk), groups)](
        x, g, projection, coeff, *stream_grads, dp, m,
        K=k, C=c, BM=bm, BK=bk, BC=max(16, triton.next_power_of_2(c)), CHUNK_M=chunk,
        PARTIALS=partials, num_warps=4, num_stages=3,
    )
    return dp.sum(0) if partials else dp


class _FastMhcMapsOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        ctx.rounded = _rounded.supported(streams)
        if ctx.rounded:
            s, p, b, g = _rounded.dense(streams, projection, bias, gates)
            out, params = _rounded.predict(ctx, s, p, b, g, iterations)
            ctx.save_for_backward(s, *params)
            return out
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        x2d = s_c.view(m, k_tot)
        rstd = torch.empty(m, device=s_c.device, dtype=torch.float32)
        if m >= 64 and n <= 4:
            raw = torch.empty((m, c), device=s_c.device, dtype=torch.float32)
            _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64), 1)](
                x2d, projection, raw, rstd, m, _F32_EPS,
                K=k_tot, C=c, BM=64, BK=128, BC=max(16, triton.next_power_of_2(c)),
                num_warps=8, num_stages=3,
            )
        else:
            bk = 2048 if k_tot >= 2048 else (1024 if k_tot >= 1024 else 256)
            _rstd_only_kernel[(triton.cdiv(m, 4),)](x2d, rstd, m, _F32_EPS, K=k_tot, ROWS=4, BK=bk)
            proj_bf = projection if projection.dtype == torch.bfloat16 else projection.to(torch.bfloat16)
            raw = torch.mm(x2d, proj_bf).float()

        bias_f = bias if bias.dtype == torch.float32 else bias.float()
        gates_f = gates if gates.dtype == torch.float32 else gates.float()
        pre, post, res = _FastMhcMapsOnly.gate_forward(s_c, bias_f, gates_f, raw, rstd, iterations)
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.bias_dtype = bias.dtype
        ctx.gates_dtype = gates.dtype
        ctx.save_for_backward(s_c, projection, bias_f, gates_f, raw, rstd, pre, post, res)
        return pre, post, res

    @staticmethod
    def gate_forward(s_c, bias_f, gates_f, raw, rstd, iterations):
        b, t, n, _ = s_c.shape
        m = b * t
        pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=s_c.device, dtype=torch.float32)
        if _use_local_sk(n, iterations, m):
            gating_fwd = _sp_mhc_gating_sk_fwd
            rows_sk, warps_sk = 16, 1
        else:
            gating_fwd = _fast_mhc_gating_sk_fwd
            rows_sk, warps_sk = (8, 2) if n <= 4 else (4, 4)
        gating_fwd[(triton.cdiv(m, rows_sk),)](
            raw, rstd, bias_f, gates_f, pre, post, res,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )
        return pre, post, res

    @staticmethod
    def gate_backward(s_c, bias_f, gates_f, raw, rstd, pre, post, res, iterations, d_pre, d_post, d_res,
                      *, g_scaled=None, extra_coeff=None, projection_grad=None, gate_parts=None):
        b, t, n, d = s_c.shape
        m, k_tot, c = b * t, n * d, raw.shape[1]
        has_pre = d_pre is not None
        has_post = d_post is not None
        has_res = d_res is not None
        dpre_c = d_pre.contiguous() if has_pre else pre
        dpost_c = d_post.contiguous() if has_post else post
        dres_c = d_res.contiguous() if has_res else res

        if g_scaled is None:
            g_scaled = torch.empty((m, c), device=s_c.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=s_c.device, dtype=torch.float32)
        if _use_local_sk(n, iterations, m):
            blocks = triton.cdiv(m, 8)
            # Reduce the C biases and three gate gradients in a second pass
            # to avoid serial atomic additions to the same parameters.
            parts = gate_parts
            if parts is None:
                parts = torch.empty((blocks, c + 3), device=raw.device, dtype=torch.float32)
            _sp_mhc_gating_sk_bwd[(blocks,)](
                raw, rstd, bias_f, gates_f, pre, post, res,
                dpre_c, dpost_c, dres_c, g_scaled, coeff, parts, extra_coeff,
                m, iterations, 1.0 / k_tot, N=n, ROWS=8, STRIDE=g_scaled.stride(0),
                HAS_PRE=has_pre, HAS_POST=has_post, HAS_RES=has_res,
                num_warps=1,
            )
            if gate_parts is not None:
                # Initialization reduces both banks after the paired VJP.
                return g_scaled, coeff, None, None
            d_bias_f32 = torch.empty_like(bias_f)
            d_gates_f32 = torch.empty_like(gates_f)
            if projection_grad is None:
                _sp_reduce_gating_grads[(c + 3,)](
                    parts, d_bias_f32, d_gates_f32, blocks, C=c, BLOCK=triton.next_power_of_2(blocks), num_warps=4,
                )
            else:
                _step_parameter_grads(s_c, g_scaled, parts, d_bias_f32, d_gates_f32, projection_grad)
        else:
            sk_scratch = _get_sk_scratch(raw.device, m * iterations * 2 * n * n) if has_res else res
            rows_l1 = 8 if n <= 4 else 4
            warps_l1 = 1 if n <= 4 else 4
            blocks = triton.cdiv(m, rows_l1)
            partials = torch.are_deterministic_algorithms_enabled()
            if partials:
                d_bias_f32 = bias_f.new_empty((blocks, c))
                d_gates_f32 = gates_f.new_empty((blocks, 3))
            else:
                d_bias_f32 = torch.zeros_like(bias_f)
                d_gates_f32 = torch.zeros_like(gates_f)
            _fast_mhc_gating_sk_bwd_l1[(blocks,)](
                raw, rstd, bias_f, gates_f, pre, post, res,
                dpre_c, dpost_c, dres_c,
                g_scaled, coeff, d_bias_f32, d_gates_f32, sk_scratch,
                m, iterations, 1.0 / k_tot, N=n, ROWS=rows_l1,
                HAS_PRE=has_pre, HAS_POST=has_post, HAS_RES=has_res,
                NEED_BIAS=True, NEED_GATES=True, NEED_COEFF=True,
                PARTIALS=partials, num_warps=warps_l1,
            )
            if partials:
                d_bias_f32, d_gates_f32 = d_bias_f32.sum(0), d_gates_f32.sum(0)
            if projection_grad is not None:
                _step_parameter_grads(s_c, g_scaled, None, None, None, projection_grad)
        return g_scaled, coeff, d_bias_f32, d_gates_f32

    @staticmethod
    def backward(ctx, d_pre, d_post, d_res):
        if ctx.rounded:
            (s, *params), grads = _rounded.unpack(ctx, d_pre, d_post, d_res)
            return (*_rounded.predict_grad(ctx, s, params, grads), None)
        s_c, projection, bias_f, gates_f, raw, rstd, pre, post, res = ctx.saved_tensors
        g_scaled, coeff, d_bias_f32, d_gates_f32 = _FastMhcMapsOnly.gate_backward(
            s_c, bias_f, gates_f, raw, rstd, pre, post, res, ctx.iterations, d_pre, d_post, d_res,
        )

        d_streams = torch.zeros_like(s_c)
        d_proj_f32 = _projection_backward(
            _mhc_bwd_k3_dx_add_dproj_kernel, s_c, g_scaled, projection, coeff, d_streams,
        )
        return (
            d_streams,
            d_proj_f32.to(ctx.proj_dtype),
            d_bias_f32.to(ctx.bias_dtype),
            d_gates_f32.to(ctx.gates_dtype),
            None,
        )


if HAS_TRITON:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit
    def _sp_sk_scale(matrix):
        # After the first log-domain iteration, rows sum to 1 and column
        # sums are in [1/N, N]. Each following half-step gives the same
        # bound for the other axis, so FP32 scaling is well-conditioned.
        pc = matrix / tl.sum(matrix, axis=1, keep_dims=True)
        pr = pc / tl.sum(pc, axis=2, keep_dims=True)
        return pc, pr


    @triton.jit
    def _sp_mhc_gating_sk_fwd(
        RAW, RSTD, BIAS, GATES, PRE, POST, RES,
        M, ITERS: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr,
    ):
        """Gate the projections and normalize small residual matrices in FP32."""
        C: tl.constexpr = 2 * N + N * N
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        live = rows < M
        r = tl.load(RSTD + rows, mask=live, other=0.0)
        g0 = tl.load(GATES + 0)
        g1 = tl.load(GATES + 1)
        g2 = tl.load(GATES + 2)
        idx = tl.arange(0, N)
        mask_n = live[:, None]

        lp = tl.load(RAW + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
        bp = tl.load(BIAS + idx)[None, :]
        pre = tl.sigmoid(g0 * lp + bp)
        tl.store(PRE + rows[:, None] * N + idx[None, :], pre, mask=mask_n)

        lpo = tl.load(RAW + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
        bpo = tl.load(BIAS + N + idx)[None, :]
        post = 2.0 * tl.sigmoid(g1 * lpo + bpo)
        tl.store(POST + rows[:, None] * N + idx[None, :], post, mask=mask_n)

        flat_ij = idx[:, None] * N + idx[None, :]
        mask_nn = live[:, None, None]
        lr = tl.load(RAW + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.0).to(tl.float32) * r[:, None, None]
        br = tl.load(BIAS + 2 * N + flat_ij)[None, :, :]
        a = (g2 * lr + br) * 1.4426950408889634
        _, _, prob = _fast_sk_iter_fwd(a)
        for _ in tl.static_range(1, ITERS):
            _, prob = _sp_sk_scale(prob)
        tl.store(RES + rows[:, None, None] * (N * N) + flat_ij[None, :, :], prob, mask=mask_nn)


    @triton.jit
    def _sp_reduce_gating_grads(
        PARTS, DBIAS, DGATES, BLOCKS, C: tl.constexpr, BLOCK: tl.constexpr,
        PANELS=None, DP=None, K: tl.constexpr = 0, GROUPS: tl.constexpr = 0, WIDTH: tl.constexpr = 0,
        BANKS: tl.constexpr = 1,
    ):
        col = tl.program_id(0)
        if PANELS is not None:
            # The first blocks reduce the bias and gate gradients for each
            # predictor. The remaining blocks sum contiguous slices of dW.
            if col >= BANKS * (C + 3):
                idx = (col - BANKS * (C + 3)) * WIDTH + tl.arange(0, WIDTH)
                dw = tl.load(PANELS + idx)
                for i in tl.static_range(1, GROUPS):
                    dw += tl.load(PANELS + i * K * C + idx)
                tl.store(DP + idx, dw)
                return
        if BANKS > 1:
            bank = col // (C + 3)
            col = col % (C + 3)
            PARTS += bank * BLOCKS * (C + 3)
            DBIAS += bank * C
            DGATES += bank * 3
        rows = tl.arange(0, BLOCK)
        val = tl.load(PARTS + rows * (C + 3) + col, rows < BLOCKS, 0.0)
        total = tl.sum(val, axis=0)
        if col < C:
            tl.store(DBIAS + col, total)
        else:
            tl.store(DGATES + (col - C), total)


    @triton.jit
    def _sp_mhc_gating_sk_bwd(
        RAW, RSTD, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
        G_SCALED, COEFF, PARTS, EXTRA_COEFF,
        M, ITERS: tl.constexpr, INV_K, N: tl.constexpr, ROWS: tl.constexpr, STRIDE: tl.constexpr,
        HAS_PRE: tl.constexpr, HAS_POST: tl.constexpr, HAS_RES: tl.constexpr,
    ):
        """Sinkhorn backward with a short per-thread history of FP32 normalization weights."""
        C: tl.constexpr = 2 * N + N * N
        rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        DBIAS = PARTS + tl.program_id(0).to(tl.int64) * (C + 3)
        DGATES = DBIAS + C
        live = rows < M
        r = tl.load(RSTD + rows, mask=live, other=0.0)
        g0 = tl.load(GATES + 0)
        g1 = tl.load(GATES + 1)
        g2 = tl.load(GATES + 2)
        idx = tl.arange(0, N)
        mask_n = live[:, None]
        off_n = rows[:, None] * N + idx[None, :]

        lp = tl.load(RAW + rows[:, None] * C + idx[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
        if HAS_PRE:
            pre = tl.load(PRE + off_n, mask=mask_n, other=0.0)
            gp = tl.load(GPRE + off_n, mask=mask_n, other=0.0)
            dup = tl.where(mask_n, gp * pre * (1.0 - pre), 0.0)
        else:
            dup = tl.zeros((ROWS, N), dtype=tl.float32)
        dl_p = dup * g0
        tl.store(G_SCALED + rows[:, None] * STRIDE + idx[None, :], (dl_p * r[:, None]).to(tl.bfloat16), mask=mask_n)
        dot_gy = tl.sum(dl_p * lp, axis=1)
        tl.store(DBIAS + idx, tl.sum(dup, axis=0))
        tl.store(DGATES + 0, tl.sum(dup * lp))

        lpo = tl.load(RAW + rows[:, None] * C + (N + idx)[None, :], mask=mask_n, other=0.0).to(tl.float32) * r[:, None]
        if HAS_POST:
            ypo = tl.load(POST + off_n, mask=mask_n, other=0.0) * 0.5
            gpo = tl.load(GPOST + off_n, mask=mask_n, other=0.0)
            dupo = tl.where(mask_n, (gpo * 2.0) * ypo * (1.0 - ypo), 0.0)
        else:
            dupo = tl.zeros((ROWS, N), dtype=tl.float32)
        dl_po = dupo * g1
        tl.store(G_SCALED + rows[:, None] * STRIDE + (N + idx)[None, :], (dl_po * r[:, None]).to(tl.bfloat16), mask=mask_n)
        dot_gy += tl.sum(dl_po * lpo, axis=1)
        tl.store(DBIAS + N + idx, tl.sum(dupo, axis=0))
        tl.store(DGATES + 1, tl.sum(dupo * lpo))

        flat_ij = idx[:, None] * N + idx[None, :]
        mask_nn = live[:, None, None]
        elem_nn = rows[:, None, None] * (N * N) + flat_ij[None, :, :]
        lr = tl.load(RAW + rows[:, None, None] * C + (2 * N + flat_ij)[None, :, :], mask=mask_nn, other=0.0).to(tl.float32) * r[:, None, None]
        if HAS_RES:
            a = (g2 * lr + tl.load(BIAS + 2 * N + flat_ij)[None, :, :]) * 1.4426950408889634
            gr = tl.load(GRES + elem_nn, mask=mask_nn, other=0.0)
            res = tl.load(RES + elem_nn, mask=mask_nn, other=0.0)
            da = gr * res
            # Preserve the stabilized log-domain step. Later row scalings
            # can be replayed from each column matrix to halve the history.
            _, first_col, first_row = _fast_sk_iter_fwd(a)
            pr = first_row
            history = ()
            for it in tl.static_range(1, ITERS):
                pc, pr = _sp_sk_scale(pr)
                history += (pc,)
            for rev in tl.static_range(1, ITERS):
                # Columns are nonnegative. abs prevents compiler CSE from
                # keeping all the forward row matrices live on SM90.
                pc = tl.abs(history[ITERS - rev - 1])
                pr = pc / tl.sum(pc, axis=2, keep_dims=True)
                da = _fast_sk_iter_bwd(da, pc, pr)
            da = _fast_sk_iter_bwd(da, first_col, first_row)
            da = tl.where(mask_nn, da, 0.0)
        else:
            da = tl.zeros((ROWS, N, N), dtype=tl.float32)

        dl_r = da * g2
        tl.store(G_SCALED + rows[:, None, None] * STRIDE + (2 * N + flat_ij)[None, :, :], (dl_r * r[:, None, None]).to(tl.bfloat16), mask=mask_nn)
        dot_gy += tl.sum(tl.sum(dl_r * lr, axis=2), axis=1)
        coefficient = libdevice.mul_rn(r * r * INV_K, dot_gy)
        if EXTRA_COEFF is not None:
            coefficient += tl.load(EXTRA_COEFF + rows, mask=live, other=0.0)
        tl.store(COEFF + rows, coefficient, mask=live)
        tl.store(DBIAS + 2 * N + flat_ij, tl.sum(da, axis=0))
        tl.store(DGATES + 2, tl.sum(da * lr))


    @triton.jit
    def _sp_read_tiles(S, Y, RES, POST, PRE, SN, U, RSTD, EPS,
                       D: tl.constexpr, BD: tl.constexpr):
        """Update a complete four-stream row and normalize the read before rounding."""
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BD)
        reads = ()
        squares = tl.full((BD,), 0.0, tl.float32)
        for tile in tl.static_range(D // BD):
            d = tile * BD + col
            y = tl.load(Y + row * D + d).to(tl.float32)
            src = ()
            for j in tl.static_range(4):
                src += (tl.load(S + (row * 4 + j) * D + d).to(tl.float32),)
            terms = ()
            for i in tl.static_range(4):
                base = row * 16 + i * 4
                sn = (tl.load(RES + base).to(tl.float32) * src[0]
                      + tl.load(RES + base + 1).to(tl.float32) * src[1]
                      + tl.load(RES + base + 2).to(tl.float32) * src[2]
                      + tl.load(RES + base + 3).to(tl.float32) * src[3]
                      + tl.load(POST + row * 4 + i).to(tl.float32) * y)
                tl.store(SN + (row * 4 + i) * D + d, sn)
                terms += (tl.load(PRE + row * 4 + i).to(tl.float32) * sn,)
            u = terms[0] + terms[1] + terms[2] + terms[3]
            squares += u * u
            reads += (u,)
        r = tl.rsqrt(tl.sum(squares, axis=0) * (1.0 / D) + EPS)
        tl.store(RSTD + row, r)
        for tile in tl.static_range(D // BD):
            tl.store(U + row * D + tile * BD + col, r * reads[tile])


    @triton.jit
    def _sp_mhc_update_read_fwd_kernel(
        STREAMS, Y, RES, POST, PRE_NEXT,
        S_NEXT, U_RAW, U_NEXT, RSTD_U,
        M, EPS,
        N: tl.constexpr, D: tl.constexpr,
        DO_PRENORM: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Single-pass fused residual update S_next = res @ S + post * y AND next read u_next = pre_next @ S_next.

        Optionally also fuses parameterless pre-RMSNorm on `u_next` (writes `nh_next` into `U_NEXT`).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M

        if N == 4:
            po0 = tl.load(POST + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            po1 = tl.load(POST + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            po2 = tl.load(POST + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            po3 = tl.load(POST + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            pr0 = tl.load(PRE_NEXT + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            pr1 = tl.load(PRE_NEXT + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            pr2 = tl.load(PRE_NEXT + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            pr3 = tl.load(PRE_NEXT + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]

            r00 = tl.load(RES + rows * 16 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            r01 = tl.load(RES + rows * 16 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            r02 = tl.load(RES + rows * 16 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            r03 = tl.load(RES + rows * 16 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            r10 = tl.load(RES + rows * 16 + 4, mask=live, other=0.0).to(tl.float32)[:, None]
            r11 = tl.load(RES + rows * 16 + 5, mask=live, other=0.0).to(tl.float32)[:, None]
            r12 = tl.load(RES + rows * 16 + 6, mask=live, other=0.0).to(tl.float32)[:, None]
            r13 = tl.load(RES + rows * 16 + 7, mask=live, other=0.0).to(tl.float32)[:, None]
            r20 = tl.load(RES + rows * 16 + 8, mask=live, other=0.0).to(tl.float32)[:, None]
            r21 = tl.load(RES + rows * 16 + 9, mask=live, other=0.0).to(tl.float32)[:, None]
            r22 = tl.load(RES + rows * 16 + 10, mask=live, other=0.0).to(tl.float32)[:, None]
            r23 = tl.load(RES + rows * 16 + 11, mask=live, other=0.0).to(tl.float32)[:, None]
            r30 = tl.load(RES + rows * 16 + 12, mask=live, other=0.0).to(tl.float32)[:, None]
            r31 = tl.load(RES + rows * 16 + 13, mask=live, other=0.0).to(tl.float32)[:, None]
            r32 = tl.load(RES + rows * 16 + 14, mask=live, other=0.0).to(tl.float32)[:, None]
            r33 = tl.load(RES + rows * 16 + 15, mask=live, other=0.0).to(tl.float32)[:, None]

            ss_u = tl.zeros((ROWS,), dtype=tl.float32)
            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

                sn0 = (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + po0 * y)
                sn1 = (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + po1 * y)
                sn2 = (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + po2 * y)
                sn3 = (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + po3 * y)

                tl.store(S_NEXT + (rows[:, None] * 4 + 0) * D + cols[None, :], sn0, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 1) * D + cols[None, :], sn1, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 2) * D + cols[None, :], sn2, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 3) * D + cols[None, :], sn3, mask=mask)

                u = (pr0 * sn0 + pr1 * sn1 + pr2 * sn2 + pr3 * sn3).to(U_RAW.dtype.element_ty)
                tl.store(U_RAW + rows[:, None] * D + cols[None, :], u, mask=mask)
                if DO_PRENORM:
                    uf = u.to(tl.float32)
                    ss_u += tl.sum(uf * uf, axis=1)

            if DO_PRENORM:
                rstd = tl.rsqrt(ss_u * (1.0 / D) + EPS)
                tl.store(RSTD_U + rows, rstd, mask=live)
                for d0 in range(0, D, BD):
                    cols = d0 + tl.arange(0, BD)
                    mask = live[:, None] & (cols < D)[None, :]
                    u = tl.load(U_RAW + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    tl.store(U_NEXT + rows[:, None] * D + cols[None, :], (u * rstd[:, None]).to(tl.bfloat16), mask=mask)
        else:
            ss_u = tl.zeros((ROWS,), dtype=tl.float32)
            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                u_acc = tl.zeros((ROWS, BD), dtype=tl.float32)
                for i in tl.static_range(N):
                    acc = tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None] * y
                    for j in tl.static_range(N):
                        rij = tl.load(RES + rows * (N * N) + i * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                        acc += rij * sj
                    sni = acc.to(tl.bfloat16)
                    tl.store(S_NEXT + (rows[:, None] * N + i) * D + cols[None, :], sni, mask=mask)
                    pri = tl.load(PRE_NEXT + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None]
                    u_acc += pri * sni.to(tl.float32)
                u = u_acc.to(tl.bfloat16)
                tl.store(U_RAW + rows[:, None] * D + cols[None, :], u, mask=mask)
                if DO_PRENORM:
                    uf = u.to(tl.float32)
                    ss_u += tl.sum(uf * uf, axis=1)
            if DO_PRENORM:
                rstd = tl.rsqrt(ss_u * (1.0 / D) + EPS)
                tl.store(RSTD_U + rows, rstd, mask=live)
                for d0 in range(0, D, BD):
                    cols = d0 + tl.arange(0, BD)
                    mask = live[:, None] & (cols < D)[None, :]
                    u = tl.load(U_RAW + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    tl.store(U_NEXT + rows[:, None] * D + cols[None, :], (u * rstd[:, None]).to(tl.bfloat16), mask=mask)


    @triton.jit
    def _sp_mhc_update_read_proj_fwd_kernel(
        STREAMS, Y, RES, POST, PRE_NEXT, PROJ_NEXT2,
        S_NEXT, U_RAW, U_NEXT, RSTD_U, RAW_NEXT2, RSTD_S,
        M, EPS,
        N: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
        DO_PRENORM: tl.constexpr,
        BM: tl.constexpr, BD: tl.constexpr, BC: tl.constexpr,
    ):
        """Fully fused Single-Pass mHC (Variant 3): residual update + next input read + next-next weight projection!

        Computes `S_next`, `u_next` (or pre-normed `nh_next`), `rstd(flat(S_next))`, and
        `raw_next2 = flat(S_next) @ PROJ_NEXT2` in ONE pass without ever re-reading `S_next` from HBM!
        """
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * BM + tl.arange(0, BM)
        live = rows < M
        c_offs = tl.arange(0, BC)
        c_mask = c_offs < C

        raw_acc = tl.zeros((BM, BC), dtype=tl.float32)
        ss_s = tl.zeros((BM,), dtype=tl.float32)
        ss_u = tl.zeros((BM,), dtype=tl.float32)

        if N == 4:
            po0 = tl.load(POST + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            po1 = tl.load(POST + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            po2 = tl.load(POST + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            po3 = tl.load(POST + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            pr0 = tl.load(PRE_NEXT + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            pr1 = tl.load(PRE_NEXT + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            pr2 = tl.load(PRE_NEXT + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            pr3 = tl.load(PRE_NEXT + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]

            r00 = tl.load(RES + rows * 16 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            r01 = tl.load(RES + rows * 16 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            r02 = tl.load(RES + rows * 16 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            r03 = tl.load(RES + rows * 16 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            r10 = tl.load(RES + rows * 16 + 4, mask=live, other=0.0).to(tl.float32)[:, None]
            r11 = tl.load(RES + rows * 16 + 5, mask=live, other=0.0).to(tl.float32)[:, None]
            r12 = tl.load(RES + rows * 16 + 6, mask=live, other=0.0).to(tl.float32)[:, None]
            r13 = tl.load(RES + rows * 16 + 7, mask=live, other=0.0).to(tl.float32)[:, None]
            r20 = tl.load(RES + rows * 16 + 8, mask=live, other=0.0).to(tl.float32)[:, None]
            r21 = tl.load(RES + rows * 16 + 9, mask=live, other=0.0).to(tl.float32)[:, None]
            r22 = tl.load(RES + rows * 16 + 10, mask=live, other=0.0).to(tl.float32)[:, None]
            r23 = tl.load(RES + rows * 16 + 11, mask=live, other=0.0).to(tl.float32)[:, None]
            r30 = tl.load(RES + rows * 16 + 12, mask=live, other=0.0).to(tl.float32)[:, None]
            r31 = tl.load(RES + rows * 16 + 13, mask=live, other=0.0).to(tl.float32)[:, None]
            r32 = tl.load(RES + rows * 16 + 14, mask=live, other=0.0).to(tl.float32)[:, None]
            r33 = tl.load(RES + rows * 16 + 15, mask=live, other=0.0).to(tl.float32)[:, None]

            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

                read0 = (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + po0 * y)
                sn0 = read0.to(tl.bfloat16)
                read1 = (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + po1 * y)
                sn1 = read1.to(tl.bfloat16)
                read2 = (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + po2 * y)
                sn2 = read2.to(tl.bfloat16)
                read3 = (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + po3 * y)
                sn3 = read3.to(tl.bfloat16)

                tl.store(S_NEXT + (rows[:, None] * 4 + 0) * D + cols[None, :], sn0, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 1) * D + cols[None, :], sn1, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 2) * D + cols[None, :], sn2, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 3) * D + cols[None, :], sn3, mask=mask)

                sn0f = sn0.to(tl.float32); sn1f = sn1.to(tl.float32)
                sn2f = sn2.to(tl.float32); sn3f = sn3.to(tl.float32)
                ss_s += tl.sum(sn0f * sn0f + sn1f * sn1f + sn2f * sn2f + sn3f * sn3f, axis=1)

                # Accumulate next-next projection while sn0..sn3 are hot in registers!
                w_mask = (cols[:, None] < D) & c_mask[None, :]
                w0 = tl.load(PROJ_NEXT2 + (0 * D + cols[:, None]) * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
                raw_acc = tl.dot(sn0, w0, raw_acc, out_dtype=tl.float32)
                w1 = tl.load(PROJ_NEXT2 + (1 * D + cols[:, None]) * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
                raw_acc = tl.dot(sn1, w1, raw_acc, out_dtype=tl.float32)
                w2 = tl.load(PROJ_NEXT2 + (2 * D + cols[:, None]) * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
                raw_acc = tl.dot(sn2, w2, raw_acc, out_dtype=tl.float32)
                w3 = tl.load(PROJ_NEXT2 + (3 * D + cols[:, None]) * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
                raw_acc = tl.dot(sn3, w3, raw_acc, out_dtype=tl.float32)

                u = (pr0 * read0 + pr1 * read1 + pr2 * read2 + pr3 * read3).to(U_RAW.dtype.element_ty)
                tl.store(U_RAW + rows[:, None] * D + cols[None, :], u, mask=mask)
                if DO_PRENORM:
                    uf = u.to(tl.float32)
                    ss_u += tl.sum(uf * uf, axis=1)
        else:
            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                u_acc = tl.zeros((BM, BD), dtype=tl.float32)
                w_mask = (cols[:, None] < D) & c_mask[None, :]
                for i in tl.static_range(N):
                    acc = tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None] * y
                    for j in tl.static_range(N):
                        rij = tl.load(RES + rows * (N * N) + i * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                        acc += rij * sj
                    sni = acc.to(tl.bfloat16)
                    tl.store(S_NEXT + (rows[:, None] * N + i) * D + cols[None, :], sni, mask=mask)
                    snif = sni.to(tl.float32)
                    ss_s += tl.sum(snif * snif, axis=1)
                    wi = tl.load(PROJ_NEXT2 + (i * D + cols[:, None]) * C + c_offs[None, :], mask=w_mask, other=0.0).to(tl.bfloat16)
                    raw_acc = tl.dot(sni, wi, raw_acc, out_dtype=tl.float32)
                    pri = tl.load(PRE_NEXT + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None]
                    u_acc += pri * snif
                u = u_acc.to(tl.bfloat16)
                tl.store(U_RAW + rows[:, None] * D + cols[None, :], u, mask=mask)
                if DO_PRENORM:
                    uf = u.to(tl.float32)
                    ss_u += tl.sum(uf * uf, axis=1)

        rstd_s = tl.rsqrt(ss_s * (1.0 / (N * D)) + EPS)
        tl.store(RSTD_S + rows, rstd_s, mask=live)
        tl.store(RAW_NEXT2 + rows[:, None] * C + c_offs[None, :], raw_acc, mask=live[:, None] & c_mask[None, :])

        if DO_PRENORM:
            rstd_u = tl.rsqrt(ss_u * (1.0 / D) + EPS)
            tl.store(RSTD_U + rows, rstd_u, mask=live)
            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                u = tl.load(U_RAW + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                tl.store(U_NEXT + rows[:, None] * D + cols[None, :], (u * rstd_u[:, None]).to(tl.bfloat16), mask=mask)


    @triton.jit
    def _sp_mhc_lane_sum(x):
        """Reduce consecutive columns locally before the final warp shuffle."""
        return tl.sum(tl.reshape(x, (x.shape[0], 32, x.shape[1] // 32)), axis=2)


    @triton.jit
    def _sp_mhc_update_read_bwd_kernel(
        STREAMS, Y, RES, POST, PRE_NEXT,
        G_SNEXT, G_U,
        D_STREAMS, D_Y, D_RES, D_POST, D_PRE_NEXT,
        M, N: tl.constexpr, D: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
        U_RAW=None, RSTD_U=None, WIDTH: tl.constexpr = 0, NORMALIZED: tl.constexpr = False,
    ):
        """Single-pass fused backward for update+read (recomputes S_next in registers for d_pre_next)."""
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M

        if N == 4:
            po0 = tl.load(POST + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            po1 = tl.load(POST + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            po2 = tl.load(POST + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            po3 = tl.load(POST + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            pr0 = tl.load(PRE_NEXT + rows * 4 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            pr1 = tl.load(PRE_NEXT + rows * 4 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            pr2 = tl.load(PRE_NEXT + rows * 4 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            pr3 = tl.load(PRE_NEXT + rows * 4 + 3, mask=live, other=0.0).to(tl.float32)[:, None]

            r00 = tl.load(RES + rows * 16 + 0, mask=live, other=0.0).to(tl.float32)[:, None]
            r01 = tl.load(RES + rows * 16 + 1, mask=live, other=0.0).to(tl.float32)[:, None]
            r02 = tl.load(RES + rows * 16 + 2, mask=live, other=0.0).to(tl.float32)[:, None]
            r03 = tl.load(RES + rows * 16 + 3, mask=live, other=0.0).to(tl.float32)[:, None]
            r10 = tl.load(RES + rows * 16 + 4, mask=live, other=0.0).to(tl.float32)[:, None]
            r11 = tl.load(RES + rows * 16 + 5, mask=live, other=0.0).to(tl.float32)[:, None]
            r12 = tl.load(RES + rows * 16 + 6, mask=live, other=0.0).to(tl.float32)[:, None]
            r13 = tl.load(RES + rows * 16 + 7, mask=live, other=0.0).to(tl.float32)[:, None]
            r20 = tl.load(RES + rows * 16 + 8, mask=live, other=0.0).to(tl.float32)[:, None]
            r21 = tl.load(RES + rows * 16 + 9, mask=live, other=0.0).to(tl.float32)[:, None]
            r22 = tl.load(RES + rows * 16 + 10, mask=live, other=0.0).to(tl.float32)[:, None]
            r23 = tl.load(RES + rows * 16 + 11, mask=live, other=0.0).to(tl.float32)[:, None]
            r30 = tl.load(RES + rows * 16 + 12, mask=live, other=0.0).to(tl.float32)[:, None]
            r31 = tl.load(RES + rows * 16 + 13, mask=live, other=0.0).to(tl.float32)[:, None]
            r32 = tl.load(RES + rows * 16 + 14, mask=live, other=0.0).to(tl.float32)[:, None]
            r33 = tl.load(RES + rows * 16 + 15, mask=live, other=0.0).to(tl.float32)[:, None]

            # The warp first reduces the RMSNorm dot over the full row.
            # Rebuild g_u tile by tile, rounding nh * dot before subtracting
            # to match the FP32 operations in the separate backward kernel.
            if U_RAW is not None:
                all_cols = tl.arange(0, WIDTH)
                off = rows[:, None] * D + all_cols[None, :]
                keep = live[:, None] & (all_cols < D)[None, :]
                rstd = tl.load(RSTD_U + rows, mask=live, other=0.0)[:, None]
                grad = tl.load(G_U + off, mask=keep, other=0.0).to(tl.float32)
                nh = tl.load(U_RAW + off, mask=keep, other=0.0).to(tl.float32)
                if not NORMALIZED:
                    nh *= rstd
                dot = tl.sum(grad * nh, axis=1)[:, None] * (1.0 / D)

            # Keep the 24 inner products lane-local across width tiles.
            # Each warp reduces its partials only once at the end of the row.
            dpo0 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpo1 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpo2 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpo3 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpr0 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpr1 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpr2 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dpr3 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr00 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr01 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr02 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr03 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr10 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr11 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr12 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr13 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr20 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr21 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr22 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr23 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr30 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr31 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr32 = tl.zeros((ROWS, 32), dtype=tl.float32)
            dr33 = tl.zeros((ROWS, 32), dtype=tl.float32)

            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                if U_RAW is not None and BD == WIDTH:
                    gu = rstd * (grad - libdevice.mul_rn(nh, dot))
                else:
                    gu = tl.load(G_U + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                    if U_RAW is not None:
                        u = tl.load(U_RAW + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                        if not NORMALIZED:
                            u *= rstd
                        gu = rstd * (gu - libdevice.mul_rn(u, dot))
                s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

                sn0 = (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + po0 * y)
                sn1 = (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + po1 * y)
                sn2 = (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + po2 * y)
                sn3 = (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + po3 * y)

                dpr0 += _sp_mhc_lane_sum(gu * sn0)
                dpr1 += _sp_mhc_lane_sum(gu * sn1)
                dpr2 += _sp_mhc_lane_sum(gu * sn2)
                dpr3 += _sp_mhc_lane_sum(gu * sn3)

                e0 = tl.load(G_SNEXT + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr0 * gu
                e1 = tl.load(G_SNEXT + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr1 * gu
                e2 = tl.load(G_SNEXT + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr2 * gu
                e3 = tl.load(G_SNEXT + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr3 * gu

                dpo0 += _sp_mhc_lane_sum(e0 * y)
                dpo1 += _sp_mhc_lane_sum(e1 * y)
                dpo2 += _sp_mhc_lane_sum(e2 * y)
                dpo3 += _sp_mhc_lane_sum(e3 * y)

                dr00 += _sp_mhc_lane_sum(e0 * s0)
                dr01 += _sp_mhc_lane_sum(e0 * s1)
                dr02 += _sp_mhc_lane_sum(e0 * s2)
                dr03 += _sp_mhc_lane_sum(e0 * s3)
                dr10 += _sp_mhc_lane_sum(e1 * s0)
                dr11 += _sp_mhc_lane_sum(e1 * s1)
                dr12 += _sp_mhc_lane_sum(e1 * s2)
                dr13 += _sp_mhc_lane_sum(e1 * s3)
                dr20 += _sp_mhc_lane_sum(e2 * s0)
                dr21 += _sp_mhc_lane_sum(e2 * s1)
                dr22 += _sp_mhc_lane_sum(e2 * s2)
                dr23 += _sp_mhc_lane_sum(e2 * s3)
                dr30 += _sp_mhc_lane_sum(e3 * s0)
                dr31 += _sp_mhc_lane_sum(e3 * s1)
                dr32 += _sp_mhc_lane_sum(e3 * s2)
                dr33 += _sp_mhc_lane_sum(e3 * s3)

                dy = po0 * e0 + po1 * e1 + po2 * e2 + po3 * e3
                tl.store(D_Y + rows[:, None] * D + cols[None, :], dy.to(tl.bfloat16), mask=mask)

                ds0 = r00 * e0 + r10 * e1 + r20 * e2 + r30 * e3
                ds1 = r01 * e0 + r11 * e1 + r21 * e2 + r31 * e3
                ds2 = r02 * e0 + r12 * e1 + r22 * e2 + r32 * e3
                ds3 = r03 * e0 + r13 * e1 + r23 * e2 + r33 * e3
                tl.store(D_STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], ds0.to(tl.bfloat16), mask=mask)
                tl.store(D_STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], ds1.to(tl.bfloat16), mask=mask)
                tl.store(D_STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], ds2.to(tl.bfloat16), mask=mask)
                tl.store(D_STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], ds3.to(tl.bfloat16), mask=mask)

            tl.store(D_POST + rows * 4 + 0, tl.sum(dpo0, axis=1), mask=live)
            tl.store(D_POST + rows * 4 + 1, tl.sum(dpo1, axis=1), mask=live)
            tl.store(D_POST + rows * 4 + 2, tl.sum(dpo2, axis=1), mask=live)
            tl.store(D_POST + rows * 4 + 3, tl.sum(dpo3, axis=1), mask=live)
            tl.store(D_PRE_NEXT + rows * 4 + 0, tl.sum(dpr0, axis=1), mask=live)
            tl.store(D_PRE_NEXT + rows * 4 + 1, tl.sum(dpr1, axis=1), mask=live)
            tl.store(D_PRE_NEXT + rows * 4 + 2, tl.sum(dpr2, axis=1), mask=live)
            tl.store(D_PRE_NEXT + rows * 4 + 3, tl.sum(dpr3, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 0, tl.sum(dr00, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 1, tl.sum(dr01, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 2, tl.sum(dr02, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 3, tl.sum(dr03, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 4, tl.sum(dr10, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 5, tl.sum(dr11, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 6, tl.sum(dr12, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 7, tl.sum(dr13, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 8, tl.sum(dr20, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 9, tl.sum(dr21, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 10, tl.sum(dr22, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 11, tl.sum(dr23, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 12, tl.sum(dr30, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 13, tl.sum(dr31, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 14, tl.sum(dr32, axis=1), mask=live)
            tl.store(D_RES + rows * 16 + 15, tl.sum(dr33, axis=1), mask=live)
        else:
            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                gu = tl.load(G_U + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                dy_acc = tl.zeros((ROWS, BD), dtype=tl.float32)
                for i in tl.static_range(N):
                    poi = tl.load(POST + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None]
                    pri = tl.load(PRE_NEXT + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None]
                    sn_acc = poi * y
                    for j in tl.static_range(N):
                        rij = tl.load(RES + rows * (N * N) + i * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                        sn_acc += rij * sj
                    sni = sn_acc.to(tl.bfloat16).to(tl.float32)
                    tl.atomic_add(D_PRE_NEXT + rows * N + i, tl.sum(gu * sni, axis=1), mask=live)
                    ei = tl.load(G_SNEXT + (rows[:, None] * N + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pri * gu
                    tl.atomic_add(D_POST + rows * N + i, tl.sum(ei * y, axis=1), mask=live)
                    dy_acc += poi * ei
                    for j in tl.static_range(N):
                        sj = tl.load(STREAMS + (rows[:, None] * N + j) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                        tl.atomic_add(D_RES + rows * (N * N) + i * N + j, tl.sum(ei * sj, axis=1), mask=live)
                tl.store(D_Y + rows[:, None] * D + cols[None, :], dy_acc.to(tl.bfloat16), mask=mask)
                for j in tl.static_range(N):
                    dsj = tl.zeros((ROWS, BD), dtype=tl.float32)
                    for i in tl.static_range(N):
                        rij = tl.load(RES + rows * (N * N) + i * N + j, mask=live, other=0.0).to(tl.float32)[:, None]
                        pri = tl.load(PRE_NEXT + rows * N + i, mask=live, other=0.0).to(tl.float32)[:, None]
                        ei = tl.load(G_SNEXT + (rows[:, None] * N + i) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pri * gu
                        dsj += rij * ei
                    tl.store(D_STREAMS + (rows[:, None] * N + j) * D + cols[None, :], dsj.to(tl.bfloat16), mask=mask)


    @triton.jit
    def _sp_mhc_rms_bwd_kernel(G_NH, U, RSTD, G_U, D: tl.constexpr, BD: tl.constexpr):
        """Recover the normalized row in FP32 and keep the dot product in registers."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BD)
        off = row * D + cols
        g = tl.load(G_NH + off, mask=cols < D, other=0.0).to(tl.float32)
        u = tl.load(U + off, mask=cols < D, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        nh = u * rstd
        dot = tl.sum(g * nh, axis=0) * (1.0 / D)
        tl.store(G_U + off, rstd * (g - nh * dot), mask=cols < D)


    @triton.jit
    def _sp_mhc_proj_bwd_kernel(
        X, G_SCALED, PROJ, COEFF, G_SNEXT, G_TOTAL, D_PROJ,
        M, K: tl.constexpr, C: tl.constexpr,
        BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr, CHUNK_M: tl.constexpr,
        PARTIALS: tl.constexpr = False,
    ):
        """Accumulate the projection gradient while adding its input VJP out of place."""
        cols = tl.program_id(0).to(tl.int64) * BK + tl.arange(0, BK)
        c = tl.arange(0, BC)
        p_off = cols[:, None] * C + c[None, :]
        p_mask = (cols < K)[:, None] & (c < C)[None, :]
        proj = tl.load(PROJ + p_off, mask=p_mask, other=0.0).to(tl.bfloat16)
        dp = tl.zeros((BK, BC), dtype=tl.float32)

        start = tl.program_id(1).to(tl.int64) * CHUNK_M * BM
        for i in range(CHUNK_M):
            rows = start + i * BM + tl.arange(0, BM)
            live = rows < M
            off = rows[:, None] * K + cols[None, :]
            mask = live[:, None] & (cols < K)[None, :]
            g = tl.load(G_SCALED + rows[:, None] * C + c[None, :],
                        mask=live[:, None] & (c < C)[None, :], other=0.0)
            x = tl.load(X + off, mask=mask, other=0.0, eviction_policy="evict_first")
            dp += tl.dot(tl.trans(x), g, out_dtype=tl.float32)
            dx = tl.dot(g, tl.trans(proj), out_dtype=tl.float32)
            coeff = tl.load(COEFF + rows, mask=live, other=0.0)
            if G_SNEXT is not None:
                dx += tl.load(G_SNEXT + off, mask=mask, other=0.0,
                              eviction_policy="evict_first").to(tl.float32)
            total = dx - coeff[:, None] * x.to(tl.float32)
            tl.store(G_TOTAL + off, total.to(tl.bfloat16), mask=mask)

        if PARTIALS:
            panel = tl.program_id(1).to(tl.int64) * K * C
            tl.store(D_PROJ + panel + p_off, dp, mask=p_mask)
        else:
            tl.atomic_add(D_PROJ + p_off, dp, mask=p_mask, sem="relaxed")


    @triton.jit
    def _sp_init_full_bwd(X, G, P, COEFF, DX, DP,
                          K: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr, STEPS: tl.constexpr):
        """Dual-predictor VJP for complete token groups and stream tiles."""
        cols = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        group = tl.program_id(1).to(tl.int64)
        c = tl.arange(0, 64)
        p = tl.load(P + cols[:, None] * C + c[None, :], c[None, :] < C, 0.0).to(tl.bfloat16)
        dp = tl.zeros((BLOCK, 64), tl.float32)
        for i in range(STEPS):
            rows = (group * STEPS + i) * BLOCK + tl.arange(0, BLOCK)
            off = rows[:, None] * K + cols[None, :]
            g = tl.load(G + rows[:, None] * C + c[None, :], c[None, :] < C, 0.0)
            x = tl.load(X + off)
            # Round between token tiles instead of extending one MMA accumulator
            # through thousands of inputs.
            dp = libdevice.add_rn(dp, tl.dot(tl.trans(x), g, out_dtype=tl.float32))
            dx = tl.dot(g, tl.trans(p), out_dtype=tl.float32)
            coeff = tl.load(COEFF + rows)
            dx += tl.load(DX + off).to(tl.float32)
            tl.store(DX + off, (dx - coeff[:, None] * x.to(tl.float32)).to(tl.bfloat16))

        # Split the panels here so the final reduction yields contiguous gradients.
        width: tl.constexpr = C // 2
        dst = ((group * 2 + c[None, :] // width) * K + cols[:, None]) * width + c[None, :] % width
        tl.store(DP + dst, dp, c[None, :] < C)


    @triton.jit
    def _sp_projection_panels(S, G, PANELS, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
                              STEPS: tl.constexpr):
        """One FP32 projection gradient panel per group of token tiles."""
        k = tl.program_id(0) * BK + tl.arange(0, BK)
        group = tl.program_id(1)
        c = tl.arange(0, 32)
        dp = tl.full((BK, 32), 0., tl.float32)
        for i in range(STEPS):
            r = (group * STEPS + i) * BM + tl.arange(0, BM)
            s = tl.load(S + r[:, None] * K + k[None, :], eviction_policy="evict_first")
            g = tl.load(G + r[:, None] * 24 + c[None, :], mask=c[None, :] < 24, other=0.)
            # Round every token tile before adding it to the panel.
            dp = libdevice.add_rn(dp, tl.dot(tl.trans(s), g, out_dtype=tl.float32))
        addr = (group * K + k[:, None]) * 24 + c[None, :]
        tl.store(PANELS + addr, dp, mask=c[None, :] < 24)


def _step_parameter_grads(s, g, parts, db, dg, dw):
    """Share a single final reduction across bias, gates and projection."""
    m, c = g.shape
    k = dw.shape[0]
    # The SM90 path uses complete 512-row groups. Aim for 2048 rows
    # per panel and cap the temporary at eight FP32 projection matrices.
    groups = min(m // 2048, 8) if m % 2048 == 0 else 8
    panels = s.new_empty((groups, k, c), dtype=torch.float32)
    _sp_projection_panels[(k // 128, groups)](
        s, g, panels, K=k, BM=64, BK=128, STEPS=m // (groups * 64), num_warps=4, num_stages=3,
    )
    if parts is None:
        dw.copy_(panels.sum(dim=0))
        return
    _reduce_parameter_panels(parts, db, dg, panels, dw)


def _reduce_parameter_panels(parts, db, dg, panels, dw):
    """Each panel stores all predictor banks contiguously, with 24 channels per row."""
    blocks, cols = parts.shape[-2:]
    c = cols - 3
    banks = db.numel() // c
    # Four streams and D divisible by 64 ensure the flattened 24-column
    # projection is a multiple of 512 elements for each bank.
    width = 512
    _sp_reduce_gating_grads[(banks * cols + dw.numel() // width,)](
        parts, db, dg, blocks, C=c, BLOCK=triton.next_power_of_2(blocks),
        PANELS=panels, DP=dw, K=dw.numel() // c, GROUPS=panels.shape[0], WIDTH=width, BANKS=banks, num_warps=4,
    )


_BF16_PAIRS = r"""
typedef unsigned int u32;
__device__ __forceinline__ u32 bf2(float a, float b) {
    u32 result;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(result) : "f"(a), "f"(b));
    return result;
}
__device__ __forceinline__ float lo(u32 b) {return __uint_as_float(b << 16);}
__device__ __forceinline__ float hi(u32 b) {return __uint_as_float(b & 0xffff0000u);}
"""


_ROW_REDUCTIONS = _BF16_PAIRS + r"""
struct alignas(16) Vec {
    u32 words[4];
    // Split a 32-bit pair directly into FP32 bit patterns. In particular,
    // the upper BF16 needs just a mask.
    __device__ __forceinline__ float get(int i) const {
        u32 bits = words[i / 2];
        return i & 1 ? hi(bits) : lo(bits);
    }
};

__device__ __forceinline__ Vec pack(const float *x) {
    Vec v;
    #pragma unroll
    for (int i=0; i<4; i++) v.words[i] = bf2(x[2*i], x[2*i + 1]);
    return v;
}

template<int Width = 32>
__device__ __forceinline__ float row_sum(float x) {
    #pragma unroll
    for (int d = Width / 2; d > 0; d /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

// Reduce four FP32 dots at once. Each exchange sends the half needed
// by the partner lane, leaving one dot per group of Width/4 lanes after two rounds.
// The order of additions is the same as in row_sum.
template<int Width = 32>
__device__ __forceinline__ float sum_four(const float *v, int lane) {
    float pair[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float keep = lane & (Width / 2) ? v[i+2] : v[i];
        float send = lane & (Width / 2) ? v[i] : v[i+2];
        pair[i] = keep + __shfl_xor_sync(0xffffffffu, send, Width / 2);
    }
    float x = (lane & (Width / 4) ? pair[1] : pair[0])
            + __shfl_xor_sync(0xffffffffu, lane & (Width / 4) ? pair[0] : pair[1], Width / 4);
    #pragma unroll
    for (int d = Width / 8; d; d /= 2)
        x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}
"""


_UNPROJECTED_UPDATE = _ROW_REDUCTIONS + r"""
// Target 24 resident warps. More would spill the live state and gradients.
extern "C" __global__ __launch_bounds__(D / 8, 768 / (D / 8))
void row_backward(
    const Vec* __restrict__ S, const Vec* __restrict__ Y,
    const float* __restrict__ Res, const float* __restrict__ Post, const float* __restrict__ Pre,
    const Vec* __restrict__ GS, const Vec* __restrict__ GU,
    const float* __restrict__ Rstd, Vec* __restrict__ DS, Vec* __restrict__ DY,
    float* __restrict__ DRes, float* __restrict__ DPost, float* __restrict__ DPre) {
    constexpr int C = D / 8, NW = C / 32;
    const int row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int idx = row*C + threadIdx.x, sbase = row*4*C + threadIdx.x;
    // One 16-byte load per lane for each input.
    Vec g = GU[idx], y = Y[idx], s[4], gs[4];
    float rstd = Rstd[row], r[4][4], post[4], pre[4];
    #pragma unroll
    for (int i=0; i<4; i++) {
        s[i] = S[sbase + i*C];
        gs[i] = GS[sbase + i*C];
        post[i] = Post[4*row+i];
        pre[i] = Pre[4*row+i];
        #pragma unroll
        for (int j=0; j<4; j++) r[i][j] = Res[16*row+4*i+j];
    }
    // Reconstruct the read from the original FP32 update before applying
    // the saved inverse RMS. Reusing the BF16 output here loses precision
    // in dPre when its positive and negative contributions nearly cancel.
    float u[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float h = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float sn = r[i][0]*s[0].get(k) + r[i][1]*s[1].get(k)
                     + r[i][2]*s[2].get(k) + r[i][3]*s[3].get(k) + post[i]*y.get(k);
            h += pre[i]*sn;
        }
        u[k] = h*rstd;
    }
    float dot = 0;
    #pragma unroll
    for (int k=0; k<8; k++) dot += g.get(k)*u[k];
    __shared__ float partial[NW], grad[NW][24];
    dot = row_sum(dot);
    if (lane == 0) partial[warp] = dot;
    __syncthreads();
    dot = 0;
    #pragma unroll
    for (int i=0; i<NW; ++i) dot += partial[i];
    dot *= (1.f/D);
    // Keep the packed inputs across the two uses. Otherwise NVCC can
    // reuse the expanded FP32 stream values or partial dot products
    // across the reduction, spilling registers at 24 resident warps.
    #pragma unroll
    for (int j=0; j<4; j++) {
        #pragma unroll
        for (int i=0; i<4; i++)
            asm volatile("mov.b32 %0, %0;" : "+r"(s[j].words[i]));
    }
    #pragma unroll
    for (int i=0; i<4; i++)
        asm volatile("mov.b32 %0, %0;" : "+r"(y.words[i]));
    float dr[4][4] = {}, dp[4] = {}, da[4] = {};
    float ds[4][8], dy[8];
    #pragma unroll
    for (int k=0; k<8; k++) {
        float gu = rstd * (g.get(k) - __fmul_rn(u[k], dot));
        float src[4], e[4], yy = y.get(k);
        #pragma unroll
        for (int j=0; j<4; j++) src[j] = s[j].get(k);
        #pragma unroll
        for (int i=0; i<4; i++) {
            float sn = r[i][0]*src[0] + r[i][1]*src[1] + r[i][2]*src[2] + r[i][3]*src[3] + post[i]*yy;
            da[i] += gu*sn;
            e[i] = gs[i].get(k) + gu*pre[i];
            dp[i] += e[i]*yy;
            #pragma unroll
            for (int j=0; j<4; j++) dr[i][j] += e[i]*src[j];
        }
        dy[k] = post[0]*e[0] + post[1]*e[1] + post[2]*e[2] + post[3]*e[3];
        #pragma unroll
        for (int j=0; j<4; j++)
            ds[j][k] = r[0][j]*e[0] + r[1][j]*e[1] + r[2][j]*e[2] + r[3][j]*e[3];
    }
    #pragma unroll
    for (int i=0; i<4; i++) DS[sbase + i*C] = pack(ds[i]);
    DY[idx] = pack(dy);
    // Lanes 0, 8, 16 and 24 publish one group of four sums at a time.
    #pragma unroll
    for (int i=0; i<4; i++) {
        float v = sum_four(dr[i], lane);
        if (lane % 8 == 0) grad[warp][4*i + lane/8] = v;
    }
    float p = sum_four(dp, lane), a = sum_four(da, lane);
    if (lane % 8 == 0) {
        grad[warp][16 + lane/8] = p;
        grad[warp][20 + lane/8] = a;
    }
    __syncthreads();
    if (threadIdx.x < 24) {
        float v = 0;
        #pragma unroll
        for (int i=0; i<NW; ++i) v += grad[i][lane];
        if (lane < 16) DRes[16*row+lane] = v;
        else if (lane < 20) DPost[4*row+lane-16] = v;
        else DPre[4*row+lane-20] = v;
    }
}
"""


def _compile_update(source, name, threads, device, shared_mem=0):
    if hasattr(torch.cuda, "_compile_kernel"):
        with torch.cuda.device(device):
            native = torch.cuda._compile_kernel(source, name)
            if shared_mem:
                native.set_shared_memory_config(shared_mem)

        def launch(blocks, args):
            native(grid=(blocks, 1, 1), block=(threads, 1, 1), args=list(args), shared_mem=shared_mem)

        return launch

    try:
        import cupy as cp
        import numpy as np
    except ImportError:
        return None
    raw = cp.RawKernel(source, name, options=("--std=c++17",))
    if shared_mem:
        raw.max_dynamic_shared_size_bytes = shared_mem

    def launch_raw(blocks, args):
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream)
        raw((blocks,), (threads,), tuple(np.uint64(arg.data_ptr()) for arg in args), stream=stream, shared_mem=shared_mem)

    return launch_raw


@lru_cache(maxsize=8)
def _row_backward_kernel(d, device):
    return _compile_update(f"#define D {d}\n" + _UNPROJECTED_UPDATE, "row_backward", d // 8, device)


# Keep the projection's input gradient in shared memory between the tensor
# cores and update/read backward. The saved state is needed only for dW.
_PROJECTED_UPDATE = _ROW_REDUCTIONS + r"""
__device__ __forceinline__ void mma(float4 &x, u32 a, u32 b, u32 c, u32 d, u32 e, u32 f) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(x.x),"+f"(x.y),"+f"(x.z),"+f"(x.w)
        : "r"(a),"r"(b),"r"(c),"r"(d),"r"(e),"r"(f));
}

__device__ __forceinline__ void mma8(float4 &x, u32 a, u32 b, u32 c) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(x.x),"+f"(x.y),"+f"(x.z),"+f"(x.w)
        : "r"(a),"r"(b),"r"(c));
}

// Both rows are consumed a second time in the update loop.
__device__ __forceinline__ Vec load_rms_row(const Vec* p) {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    uint4 v;
    asm("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(policy));
    return __builtin_bit_cast(Vec, v);
}

extern "C" __global__ __launch_bounds__(128, 4)
void projected_update(
    const Vec* __restrict__ S, const Vec* __restrict__ Y,
    const float* __restrict__ Res, const float* __restrict__ Post, const float* __restrict__ Pre,
    const Vec* __restrict__ GS, const Vec* __restrict__ GU, const Vec* __restrict__ URead,
    const float* __restrict__ Rstd, const u32* __restrict__ G, const u32* __restrict__ W,
    const float* __restrict__ Coeff, Vec* __restrict__ DS, Vec* __restrict__ DY,
    float* __restrict__ DRes, float* __restrict__ DPost, float* __restrict__ DPre) {
    // Four warps share eight tokens. Each warp projects 32 channels
    // per token, then each half warp reads 128 channels of its own
    // token. Alternate buffers so writes cannot race the current reads.
    __shared__ float buf[2][4][8][140];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int first = 8 * blockIdx.x, row = first + threadIdx.x / 16;
    const int col = lane % 16;
    const int sbase = row * (D/2) + col;
    const int ybase = row * (D/8) + col;
    const int gbase = (first + lane / 4) * 12 + (lane % 4);
    u32 g0 = G[gbase], g1 = G[gbase+4], g2 = G[gbase+8];
    const float coeff = Coeff[row], rstd = Rstd[row];
    // The fused SM90 forward already saved the normalized read.
    const float scale = FUSED_FORWARD ? 1.f : rstd;
    float dot = 0.f;
    // With more than twelve tiles, unroll the complete dot to reduce
    // register spills in the following projection loop on SM90.
#if D / 128 > 12
    #pragma unroll
#else
    #pragma unroll 4
#endif
    for (int c = 0; c < D/8; c += 16) {
        Vec u = load_rms_row(URead + ybase + c), gu = load_rms_row(GU + ybase + c);
        #pragma unroll
        for (int j = 0; j < 8; ++j) dot += gu.get(j) * (u.get(j) * scale);
    }
    dot = row_sum<16>(dot) * (1.f / D);
    float r[4][4], post[4], pre[4], dres[4][4] = {}, dpost[4] = {}, dpre[4] = {};
    #pragma unroll
    for (int i=0; i<4; i++) {
        post[i] = Post[4*row+i];
        pre[i] = Pre[4*row+i];
        #pragma unroll
        for (int j=0; j<4; j++) r[i][j] = Res[16*row+4*i+j];
    }
    #pragma unroll 1
    for (int tile = 0; tile < D / 128; tile++) {
        const int off = tile * 16;
        // Both panels for this warp cover a single 32-feature span.
        const int wr = warp * 32 + lane/4, wc = (lane % 4)*2;
        Vec s[4], gs[4], y = Y[ybase+off], di = GU[ybase+off], u = URead[ybase+off];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[i] = S[sbase + off + i*(D/8)];
            gs[i] = GS[sbase + off + i*(D/8)];
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            // Project all 24 channels with one K16 and one K8 MMA.
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 acc = {0,0,0,0};
#if FUSED_FORWARD
                // The forward pack already paired the high and low rows of
                // each MMA fragment. The first two panels share a uint4.
                const int idx = ((i*D + tile*128) / 16 + warp * 2 + q) * 192;
                const uint4 ab = reinterpret_cast<const uint4*>(W + idx)[lane];
                const uint2 c = reinterpret_cast<const uint2*>(W + idx + 128)[lane];
                mma(acc, ab.x, ab.y, ab.z, ab.w, g0, g1);
                mma8(acc, c.x, c.y, g2);
#else
                const int idx = ((i*D + tile*128 + wr + 16*q) * 12) + (lane%4);
                mma(acc, W[idx], W[idx + 96], W[idx + 4], W[idx + 100], g0, g1);
                mma8(acc, W[idx + 8], W[idx + 104], g2);
#endif
                buf[tile%2][i][wc][wr + 16*q] = acc.x;
                buf[tile%2][i][wc+1][wr + 16*q] = acc.y;
                buf[tile%2][i][wc][wr+8 + 16*q] = acc.z;
                buf[tile%2][i][wc+1][wr+8 + 16*q] = acc.w;
            }
        }
        __syncthreads();
        alignas(16) float dx[4][8];
        #pragma unroll
        for (int i=0; i<4; i++) {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                *reinterpret_cast<float4*>(&dx[i][j*4]) =
                    *reinterpret_cast<float4*>(&buf[tile%2][i][threadIdx.x / 16][col*8 + j*4]);
        }
        float ds[4][8], dy[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float gu = rstd * (di.get(k) - __fmul_rn(scale * u.get(k), dot));
            float src[4], e[4], yy = y.get(k);
            #pragma unroll
            for (int i=0; i<4; i++) src[i] = s[i].get(k);
            #pragma unroll
            for (int a=0; a<4; a+=2) {
                // The pre-read derivative uses the full FP32 update.
                float sn[2];
                #pragma unroll
                for (int t=0; t<2; t++) {
                    int i = a + t;
                    sn[t] = r[i][0]*src[0] + r[i][1]*src[1] + r[i][2]*src[2] + r[i][3]*src[3] + post[i]*yy;
                    dpre[i] += sn[t] * gu;
                }
                // Match the BF16 state used in the projection with one
                // round-to-nearest conversion per pair of streams.
                u32 rounded = bf2(sn[0], sn[1]);
                #pragma unroll
                for (int t=0; t<2; t++) {
                    int i = a + t;
                    float st = t ? hi(rounded) : lo(rounded);
                    e[i] = (dx[i][k] + gs[i].get(k) - coeff * st) + gu*pre[i];
                    dpost[i] += yy * e[i];
                    #pragma unroll
                    for (int j=0; j<4; j++) dres[i][j] += e[i]*src[j];
                }
            }
            dy[k] = post[0]*e[0] + post[1]*e[1] + post[2]*e[2] + post[3]*e[3];
            #pragma unroll
            for (int i=0; i<4; i++)
                ds[i][k] = r[0][i]*e[0] + r[1][i]*e[1] + r[2][i]*e[2] + r[3][i]*e[3];
        }
        #pragma unroll
        for (int i=0; i<4; i++) DS[sbase + off + i*(D/8)] = pack(ds[i]);
        DY[ybase+off] = pack(dy);
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        float pr = row_sum<16>(dpre[i]), po = row_sum<16>(dpost[i]);
        if (col == 0) {
            DPre[4*row+i] = pr;
            DPost[4*row+i] = po;
        }
        float v = sum_four<16>(dres[i], lane);
        if (col % 4 == 0) DRes[16*row + 4*i + col/4] = v;
    }
}
"""


@lru_cache(maxsize=16)
def _projected_update_kernel(d, fused_forward, device):
    defines = f"#define D {d}\n#define FUSED_FORWARD {int(fused_forward)}\n"
    return _compile_update(defines + _PROJECTED_UPDATE, "projected_update", 128, device)


def _select_projected_update(s, y, res, post, pre, g_s, g_u, u, w, packed_w):
    """SM90 fast path for full tiles. Use the split kernels for other layouts."""
    b, t, n, d = s.shape
    m = b * t
    if (n != 4 or d % 128 or d > 2048 or m % 512 or m * n * d >= 2**31
            or g_s is None or g_u is None or not u.numel() or u.dtype != torch.bfloat16
            or res.dtype != torch.float32 or post.dtype != torch.float32 or pre.dtype != torch.float32
            or torch.cuda.get_device_capability(s.device) != (9, 0)):
        return None
    if any(x.data_ptr() % 16 for x in (s, y, g_s, g_u, u)) or w.data_ptr() % 4:
        return None
    if packed_w is not None and packed_w.data_ptr() % 16:
        return None
    return _projected_update_kernel(d, packed_w is not None, s.device)


def _projected_update_bwd(kernel, s, y, res, post, pre, g_s, g_u, u, rstd, g, w, coeff, packed_w):
    m = s.shape[0] * s.shape[1]
    ds, dy = torch.empty_like(s), torch.empty_like(y)
    dr, dp, dpre = torch.empty_like(res), torch.empty_like(post), torch.empty_like(pre)
    wb = packed_w if packed_w is not None else w.to(torch.bfloat16)
    args = (s, y, res, post, pre, g_s, g_u, u, rstd, g, wb, coeff, ds, dy, dr, dp, dpre)
    kernel(m // 8, args)
    return ds, dy, dp, dr, dpre


def _rms_norm_bwd_from_u(g_nh: torch.Tensor, u_raw: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """Compute the pre-RMSNorm gradient in FP32 from the unnormalized BF16 input."""
    d = u_raw.shape[-1]
    g_u = torch.empty_like(u_raw, dtype=torch.float32)
    _sp_mhc_rms_bwd_kernel[(rstd.numel(),)](
        g_nh.contiguous(), u_raw, rstd, g_u, D=d, BD=triton.next_power_of_2(d),
        num_warps=4 if d <= 4096 else 8, enable_fp_fusion=False,
    )
    return g_u


def _sp_mhc_update_read_backward(s, y, post, res, pre, g_s, g_u, u_raw, rstd, normalized=False):
    """Apply the shared update/read VJP after any projection gradient has been added."""
    b, t, n, d = s.shape
    m = b * t
    # Avoid a [B,T,D] FP32 intermediate when one warp can hold the RMSNorm dot.
    fuse_rms = u_raw is not None and g_u is not None and n == 4 and d <= 2048
    if g_u is None:
        g_u = torch.zeros_like(y)
    elif u_raw is not None and not fuse_rms:
        g_u = _rms_norm_bwd_from_u(g_u, u_raw, rstd)
    else:
        g_u = g_u.contiguous()

    d_s = torch.empty_like(s)
    d_y = torch.empty_like(y)
    # The generic stream loop uses atomic adds. N=4 writes complete rows.
    alloc = torch.empty_like if n == 4 else torch.zeros_like
    d_res = alloc(res, dtype=torch.float32)
    d_post = alloc(post, dtype=torch.float32)
    d_pre = alloc(pre, dtype=torch.float32)
    # An aligned, normalized BF16 row fits in one SM90 block. Each
    # thread owns eight features throughout the read and update adjoints.
    if (normalized and fuse_rms and d >= 512 and d % 256 == 0 and m * n * d < 2**31
            and all(x.dtype == torch.float32 for x in (res, post, pre))
            and all(x.dtype == torch.bfloat16 and x.data_ptr() % 16 == 0 for x in (s, y, g_s, g_u))
            and torch.cuda.get_device_capability(s.device) == (9, 0)):
        kernel = _row_backward_kernel(d, s.device)
        if kernel is not None:
            args = (s, y, res, post, pre, g_s, g_u, rstd, d_s, d_y, d_res, d_post, d_pre)
            kernel(m, args)
            return d_s, d_y, d_post, d_res, d_pre

    rows, bd = (1 if n == 4 else 4), (256 if d >= 256 else 128)
    _sp_mhc_update_read_bwd_kernel[(triton.cdiv(m, rows),)](
        s, y, res, post, pre, g_s, g_u, d_s, d_y, d_res, d_post, d_pre, m,
        N=n, D=d, ROWS=rows, BD=bd,
        U_RAW=u_raw if fuse_rms else None, RSTD_U=rstd if fuse_rms else None,
        WIDTH=triton.next_power_of_2(d) if fuse_rms else 0, NORMALIZED=normalized, num_warps=rows,
    )
    return d_s, d_y, d_post.to(post.dtype), d_res.to(res.dtype), d_pre.to(pre.dtype)


class FastSinglePassUpdateRead(torch.autograd.Function):
    """Variant 2: fused residual update + next input read (+ optional pre-RMSNorm)."""

    @staticmethod
    def forward(ctx, streams, y, post, res, pre_next, pre_norm: bool):
        ctx.rounded = _rounded.supported(streams)
        if ctx.rounded:
            values = _rounded.dense(streams, y, post, res, pre_next)
            return _rounded.step(ctx, *values, pre_norm)
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        y_c = y if y.is_contiguous() else y.contiguous()
        po_c = post if post.is_contiguous() else post.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        pr_c = pre_next if pre_next.is_contiguous() else pre_next.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        s_next = torch.empty_like(s_c)
        u_next = torch.empty_like(y_c)
        rstd_u = torch.empty(m if pre_norm else 1, device=s_c.device, dtype=torch.float32)
        wide = n == 4 and m >= 64 and d >= 512
        ctx.normalized = wide and pre_norm and d <= 2048 and d % 256 == 0
        if ctx.normalized:
            # A complete row fits in registers. Save the normalized output
            # and its inverse RMS just as in the projected CUDA step.
            _sp_read_tiles[(m,)](
                s_c, y_c, res_c, po_c, pr_c, s_next, u_next, rstd_u, _F32_EPS,
                D=d, BD=512 if d % 512 == 0 else 256, num_warps=4,
            )
            u_saved = u_next
        else:
            read_dtype = torch.float32 if n == 4 and d < 512 else torch.bfloat16
            u_saved = torch.empty_like(y_c, dtype=read_dtype) if pre_norm else u_next
            rows, bd, warps = (1, 512, 2) if wide else (4, 256 if d >= 256 else 128, 4)
            _sp_mhc_update_read_fwd_kernel[(triton.cdiv(m, rows),)](
                s_c, y_c, res_c, po_c, pr_c, s_next, u_saved, u_next, rstd_u, m, _F32_EPS,
                N=n, D=d, DO_PRENORM=pre_norm, ROWS=rows, BD=bd, num_warps=warps,
            )
        ctx.save_for_backward(
            s_c, y_c, po_c, res_c, pr_c, u_saved if pre_norm else None, rstd_u if pre_norm else None,
        )
        return s_next, u_next

    @staticmethod
    def backward(ctx, g_snext, g_unext):
        if ctx.rounded:
            return _rounded.step_grad(ctx, g_snext, g_unext)
        s_c, y_c, po_c, res_c, pr_c, u_saved, rstd_u = ctx.saved_tensors
        g_s = g_snext.contiguous() if g_snext is not None else torch.zeros_like(s_c)
        grads = _sp_mhc_update_read_backward(
            s_c, y_c, po_c, res_c, pr_c, g_s, g_unext, u_saved, rstd_u, normalized=ctx.normalized,
        )
        return (*grads, None)


# Each SM90 block updates eight tokens and projects the rounded streams
# directly from registers. Keep the read in FP32 through normalization
# and reuse its BF16 output in the RMSNorm backward pass.
_STEP_MMA = _BF16_PAIRS + r"""
__device__ __forceinline__ void mma(float *c, uint2 x, uint2 y, uint2 w) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(x.x), "r"(y.x), "r"(x.y), "r"(y.y), "r"(w.x), "r"(w.y));
}

// Load pairs of neighboring output columns, then transpose each 8x8
// fragment within the warp to match the forward MMA. Keep the same BF16
// values paired by rows 8 apart for the projection input gradient.
extern "C" __global__ void pack_projection(
    const float *p, uint2 *w, u32 *wb) {
    int lane = threadIdx.x % 32;
    int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = (tile / 2) * 32 + (tile % 2) * 4 + (lane / 8) * 8 + (lane / 4) % 2;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int off = row * 24 + i * 8 + (lane % 4) * 2;
        float2 first = *reinterpret_cast<const float2 *>(p + off);
        float2 second = *reinterpret_cast<const float2 *>(p + off + 48);
        u32 a = bf2(first.x, first.y);
        u32 b = bf2(second.x, second.y);
        // Store the first 16 columns in one vector per lane.
        int base = row / 16 * 192 + (row / 8) % 2;
        int pair = row % 8 * 4 + lane % 4;
        int out = base + (i < 2 ? pair * 4 + 2 * i : 128 + 2 * pair);
        wb[out] = a;
        wb[out + (i < 2 ? 32 : 16)] = b;
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(a) : "r"(a));
        asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b) : "r"(b));
        w[(tile * 3 + i) * 32 + lane] = make_uint2(a, b);
    }
}

// The next sublayer immediately consumes this normalized row. Give
// it higher L2 retention priority than the four new residual streams.
__device__ __forceinline__ void store_read(uint4 *p, uint4 v) {
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
        :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy) : "memory");
}

__device__ __forceinline__ uint4 normalize_read(float4 a, float4 b, float f) {
    return make_uint4(
        bf2(a.x * f, a.y * f), bf2(a.z * f, a.w * f),
        bf2(b.x * f, b.y * f), bf2(b.z * f, b.w * f));
}

extern "C" __global__ __launch_bounds__(192, 2)
void _sp_mhc_step_mma(const uint4 *__restrict__ s, const uint4 *__restrict__ y,
    const float *__restrict__ res, const float *__restrict__ post, const float *__restrict__ pre,
    const uint2 *__restrict__ w, uint4 *__restrict__ sn,
    uint4 *__restrict__ un, float *__restrict__ ru, float *__restrict__ raw, float *__restrict__ rs) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane >> 2, h = lane & 3;
    // Start from the most recently produced rows of the sublayer.
    const int first = 8 * (gridDim.x - 1 - blockIdx.x);
    const int row = first + g;
    const int L = D / 8, NW = 6;
    float R[4][4], P[4], A[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        P[n] = post[row * 4 + n];
        A[n] = pre[row * 4 + n];
        #pragma unroll
        for (int j = 0; j < 4; ++j) R[n][j] = res[row * 16 + n * 4 + j];
    }

    float cc[8] = {}, su = 0;
    extern __shared__ float4 ubuf[];
    // Prefetch the four stream rows and the sublayer output together.
    uint4 next[5];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int col = warp * 4 + h;
        next[j] = s[(row * 4 + j) * L + col];
    }
    next[4] = y[row * L + warp * 4 + h];
    #pragma unroll 1
    for (int k = warp; k < D / 32; k += NW) {
        int col = k * 4 + h;
        uint4 cur[5];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            cur[j] = next[j];
            if (k + NW < D / 32) {
                next[j] = s[(row * 4 + j) * L + col + NW * 4];
            }
        }
        cur[4] = next[4];
        if (k + NW < D / 32) next[4] = y[row * L + col + NW * 4];

        // Four lanes read 32 consecutive columns of one token. Process
        // each vector in halves, with the same permutation of the weights.
        uint2 tile[2][4];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            float x[5][4], u[4] = {};
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                uint2 z = t == 0 ? make_uint2(cur[j].x, cur[j].y) : make_uint2(cur[j].z, cur[j].w);
                x[j][0] = lo(z.x); x[j][1] = hi(z.x);
                x[j][2] = lo(z.y); x[j][3] = hi(z.y);
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float b[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float a = __fmaf_rn(R[n][0], x[0][j], R[n][1] * x[1][j]);
                    a += R[n][2] * x[2][j];
                    a += R[n][3] * x[3][j];
                    b[j] = a + P[n] * x[4][j];
                }
                uint2 z = make_uint2(bf2(b[0], b[1]), bf2(b[2], b[3]));
                tile[t][n] = z;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    u[j] += A[n] * b[j];
                }
                // The projection occupies 24 of 32 MMA rows. Use the
                // other eight for S_next @ S_next^T, whose diagonal
                // gives the squared norm of each rounded token.
                int off = ((n * (D / 16) + k * 2 + t) * 3) * 32 + lane;
                // Accumulate each K=16 product separately in FP32 to
                // avoid carrying a long tensor-core accumulator.
                float f[4] = {};
                mma(f, w[off], w[off + 32], z);
                #pragma unroll
                for (int r = 0; r < 4; ++r) cc[r] += f[r];
                float q[4] = {};
                mma(q, w[off + 64], z, z);
                #pragma unroll
                for (int r = 0; r < 4; ++r) cc[4 + r] += q[r];
            }
            ubuf[(k * 2 + t) * 32 + lane] = make_float4(u[0], u[1], u[2], u[3]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) su += u[j] * u[j];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 a = tile[0][j], b = tile[1][j];
            sn[(row * 4 + j) * L + col] = make_uint4(a.x, a.y, b.x, b.y);
        }
    }

    // Each warp wrote its own read tiles. Start loading the first
    // two before reducing the projection. D >= 512 supplies at least
    // two complete rounds of six 32-feature tiles.
    float4 early[4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        early[2*i] = ubuf[(warp + i*NW)*64 + lane];
        early[2*i+1] = ubuf[(warp + i*NW)*64 + lane + 32];
    }

    // One warp per projection fragment. Each lane owns two adjacent
    // tokens in the Gram product. Select just the diagonal for RMS.
    __shared__ float part[NW][8][32];
    #pragma unroll
    for (int j = 0; j < 6; ++j) part[warp][j][lane] = cc[j];
    part[warp][6][lane] = (g & 1) ? cc[7] : cc[6];
    part[warp][7][lane] = su;
    __syncthreads();
    float v = 0;
    #pragma unroll
    for (int l = 0; l < NW; ++l) v += part[l][warp][lane];
    raw[(first + h * 2 + warp % 2) * 24 + (warp / 2) * 8 + g] = v;
    if (warp == 2 && h == g / 2) {
        float squares = 0;
        #pragma unroll
        for (int l = 0; l < NW; ++l) squares += part[l][6][lane];
        rs[row] = rsqrtf(squares * (1.f / (D * 4)) + 0x1p-23f);
    }
    // Every warp already owns the same eight rows. Reducing the read
    // norm independently avoids publishing it via a second CTA barrier.
    float total = 0;
    #pragma unroll
    for (int l = 0; l < NW; ++l) total += part[l][7][lane];
    total += __shfl_xor_sync(0xffffffff, total, 2);
    total += __shfl_xor_sync(0xffffffff, total, 1);
    float f = rsqrtf(total * (1.f / D) + 0x1p-23f);
    if (warp == 0 && h == 0) ru[row] = f;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        store_read(un + row * L + (warp + i*NW) * 4 + h, normalize_read(early[2*i], early[2*i+1], f));
    #pragma unroll
    for (int k = warp + 2*NW; k < D / 32; k += NW) {
        float4 a = ubuf[k * 64 + lane];
        float4 b = ubuf[k * 64 + 32 + lane];
        store_read(un + row * L + k * 4 + h, normalize_read(a, b, f));
    }
}
"""


@lru_cache(maxsize=16)
def _step_mma_kernels(d, device):
    source = f"#define D {d}\n" + _STEP_MMA
    pack = _compile_update(source, "pack_projection", 64, device)
    if pack is None:
        return None
    return pack, _compile_update(source, "_sp_mhc_step_mma", 192, device, shared_mem=32 * d)


def _projected_update_fwd(s, y, res, post, pre, w, sn, u_next, rstd_u, raw, rstd_s):
    """Return packed BF16 weights for the SM90 backward, or None for Triton."""
    b, t, n, d = s.shape
    m = b * t
    if (n != 4 or m % 8 or not 512 <= d <= 2048 or d % 256 or m * n * d >= 2**31
            or res.dtype != torch.float32 or post.dtype != torch.float32 or pre.dtype != torch.float32
            or w.dtype != torch.float32 or w.data_ptr() % 8 or s.data_ptr() % 16 or y.data_ptr() % 16
            or torch.cuda.get_device_capability(s.device) != (9, 0)):
        return None
    kernels = _step_mma_kernels(d, s.device.index)
    if kernels is None:
        return None

    pack, update = kernels
    packed = torch.empty_like(w, dtype=torch.bfloat16)
    wb = torch.empty_like(packed)
    pack(d // 8, (w, packed, wb))
    args = (s, y, res, post, pre, packed, sn, u_next, rstd_u, raw, rstd_s)
    update(m // 8, args)
    return wb


class FastSinglePassUpdateReadProj(torch.autograd.Function):
    """Variant 3: fused residual update + next input read + next-next weight projection & Sinkhorn."""

    @staticmethod
    def forward(ctx, streams, y, post, res, pre_next, proj_next2, bias_next2, gates_next2, iterations: int, pre_norm: bool):
        ctx.rounded = _rounded.supported(streams)
        if ctx.rounded:
            predictor = (*_rounded.dense(proj_next2, bias_next2, gates_next2), iterations)
            values = _rounded.dense(streams, y, post, res, pre_next)
            return _rounded.step(ctx, *values, pre_norm, predictor)
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        y_c = y if y.is_contiguous() else y.contiguous()
        po_c = post if post.is_contiguous() else post.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        pr_c = pre_next if pre_next.is_contiguous() else pre_next.contiguous()
        p2_c = proj_next2 if proj_next2.is_contiguous() else proj_next2.contiguous()
        b2_f = bias_next2.float().contiguous()
        g2_f = gates_next2.float().contiguous()

        b, t, n, d = s_c.shape
        m = b * t
        c = p2_c.shape[1]
        s_next = torch.empty_like(s_c)
        u_next = torch.empty_like(y_c)
        rstd_u = torch.empty(m, device=s_c.device, dtype=torch.float32) if pre_norm else torch.empty(1, device=s_c.device, dtype=torch.float32)
        raw_next2 = torch.empty((m, c), device=s_c.device, dtype=torch.float32)
        rstd_s = torch.empty(m, device=s_c.device, dtype=torch.float32)

        bm, bd = 64, 64
        bc = max(16, triton.next_power_of_2(c))
        wide = n == 4 and m >= 64 and d >= 512
        packed_w = None
        if wide and pre_norm:
            packed_w = _projected_update_fwd(
                s_c, y_c, res_c, po_c, pr_c, p2_c, s_next, u_next, rstd_u, raw_next2, rstd_s,
            )
        # The split kernels save the input of RMSNorm for backward. For
        # short rows preserve the original full-precision read.
        u_saved = u_next
        if pre_norm and packed_w is None:
            read_dtype = torch.float32 if n == 4 and d < 512 else torch.bfloat16
            u_saved = torch.empty_like(u_next, dtype=read_dtype)
        if wide:
            if packed_w is None:
                # A full 64-row projection tile keeps four stream updates and 24
                # coefficients live, spilling on SM90. Stream one row per CTA,
                # then reuse the tensor-core norm + projection on the saved state.
                _sp_mhc_update_read_fwd_kernel[(m,)](
                    s_c, y_c, res_c, po_c, pr_c, s_next, u_saved, u_next, rstd_u, m, _F32_EPS,
                    N=n, D=d, DO_PRENORM=pre_norm, ROWS=1, BD=512, num_warps=2,
                )
                _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, bm),)](
                    s_next, p2_c, raw_next2, rstd_s, m, _F32_EPS,
                    K=n * d, C=c, BM=bm, BK=128, BC=bc, num_warps=8, num_stages=3,
                )
        else:
            # The unrolled eight-stream tile otherwise exceeds SM90 shared memory.
            if n == 8:
                bm, bd = 16, 32
            _sp_mhc_update_read_proj_fwd_kernel[(triton.cdiv(m, bm),)](
                s_c, y_c, res_c, po_c, pr_c, p2_c,
                s_next, u_saved, u_next, rstd_u, raw_next2, rstd_s,
                m, _F32_EPS, N=n, D=d, C=c, DO_PRENORM=pre_norm,
                BM=bm, BD=bd, BC=bc, num_warps=4, num_stages=1 if n == 8 else 2,
            )

        pre2, post2, res2 = _FastMhcMapsOnly.gate_forward(
            s_next, b2_f, g2_f, raw_next2, rstd_s, iterations,
        )

        ctx.iterations = iterations
        ctx.pre_norm = pre_norm
        ctx.p2_dtype = proj_next2.dtype
        ctx.b2_dtype = bias_next2.dtype
        ctx.g2_dtype = gates_next2.dtype
        ctx.save_for_backward(
            s_c, y_c, po_c, res_c, pr_c, s_next,
            u_saved if pre_norm else torch.empty(0, device=s_c.device),
            rstd_u, p2_c, packed_w, b2_f, g2_f, raw_next2, rstd_s, pre2, post2, res2,
        )
        return s_next, u_next, pre2, post2, res2

    @staticmethod
    def backward(ctx, g_snext, g_unext, d_pre2, d_post2, d_res2):
        if ctx.rounded:
            return _rounded.step_grad(ctx, g_snext, g_unext, d_pre2, d_post2, d_res2)
        (
            s_c, y_c, po_c, res_c, pr_c, s_next,
            u_saved, rstd_u, p2_c, packed_w, b2_f, g2_f, raw_next2, rstd_s, pre2, post2, res2,
        ) = ctx.saved_tensors
        g_s = g_snext.contiguous() if g_snext is not None else None
        g_u = g_unext.contiguous() if g_unext is not None else None
        kernel = _select_projected_update(s_c, y_c, res_c, po_c, pr_c, g_s, g_u, u_saved, p2_c, packed_w)
        # When the projected VJP computes dS directly, compute dW along
        # with the gate parameter gradients. The split path computes its
        # own dW alongside the projection input gradient below.
        dw = torch.empty_like(p2_c) if kernel is not None else None
        g_scaled, coeff, d_b2, d_g2 = _FastMhcMapsOnly.gate_backward(
            s_next, b2_f, g2_f, raw_next2, rstd_s, pre2, post2, res2,
            ctx.iterations, d_pre2, d_post2, d_res2, projection_grad=dw,
        )
        if kernel is not None:
            fused = _projected_update_bwd(
                kernel, s_c, y_c, res_c, po_c, pr_c, g_s, g_u, u_saved, rstd_u, g_scaled, p2_c, coeff, packed_w,
            )
            return (*fused, dw, d_b2.to(ctx.b2_dtype), d_g2.to(ctx.g2_dtype), None, None)

        g_s_total = torch.empty_like(s_c)
        d_p2 = _projection_backward(
            _sp_mhc_proj_bwd_kernel, s_next, g_scaled, p2_c, coeff, g_s, g_s_total,
        )

        grads = _sp_mhc_update_read_backward(
            s_c, y_c, po_c, res_c, pr_c, g_s_total, g_u,
            u_saved if ctx.pre_norm else None, rstd_u, normalized=packed_w is not None,
        )
        return (
            *grads,
            d_p2.to(ctx.p2_dtype),
            d_b2.to(ctx.b2_dtype),
            d_g2.to(ctx.g2_dtype),
            None,
            None,
        )


if HAS_TRITON:
    @triton.jit
    def _sp_init_pair_proj(
        X, W, RAW, RSTD, M, EPS,
        K: tl.constexpr, C: tl.constexpr,
        BM: tl.constexpr, BK: tl.constexpr, BC: tl.constexpr,
    ):
        """Project the initial state into two contiguous predictor banks."""
        tile = tl.program_id(0).to(tl.int64)
        rows = tile * BM + tl.arange(0, BM)
        cols = tl.arange(0, BC)
        valid = rows < M
        acc = tl.zeros((BM, BC), dtype=tl.float32)
        # Accumulate groups of eight locally to limit register use and defer
        # the cross-thread sum until after the tensor-core loop.
        squares = tl.zeros((BM, BK // 8), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            x = tl.load(X + rows[:, None] * K + k[None, :],
                        mask=valid[:, None] & (k < K)[None, :], other=0.0,
                        eviction_policy="evict_first")
            w = tl.load(W + k[:, None] * C + cols[None, :],
                        mask=(k < K)[:, None] & (cols < C)[None, :], other=0.0)
            xf = x.to(tl.float32)
            squares += tl.sum(tl.reshape(xf * xf, (BM, BK // 8, 8)), axis=2)
            acc = tl.dot(x, w.to(tl.bfloat16), acc=acc, out_dtype=tl.float32)

        rstd = tl.rsqrt(tl.sum(squares, axis=1) * (1.0 / K) + EPS)
        tl.store(RSTD + rows, rstd, mask=valid)
        # Map the two 24-column panels directly into [2, M, 24].
        bank_width: tl.constexpr = C // 2
        offset = (cols // bank_width) * (M * bank_width) + cols % bank_width
        tl.store(RAW + rows[:, None] * bank_width + offset[None, :], acc,
                 mask=valid[:, None] & (cols < C)[None, :])


    @triton.jit
    def _init_read_fwd(S, PRE, U, RSTD, EPS, D: tl.constexpr, BD: tl.constexpr, NORM: tl.constexpr):
        # Visit the most recently projected rows first.
        row = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
        d = tl.arange(0, BD)
        h = tl.zeros((BD,), tl.float32)
        for i in tl.static_range(4):
            p = tl.load(PRE + row * 4 + i)
            x = tl.load(S + (row * 4 + i) * D + d, d < D, 0.0)
            h += p * x.to(tl.float32)
        out = row * D + d
        if NORM:
            r = tl.rsqrt(tl.sum(h * h, 0) * (1.0 / D) + EPS)
            tl.store(RSTD + row, r)
            h = h * r
        tl.store(U + out, h, d < D)

    @triton.jit
    def _init_read_bwd(S, PRE, RSTD, DU, DS, DX, DPRE, DPRE_IN,
                       D: tl.constexpr, BD: tl.constexpr, NORM: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BD)
        off = row * D + d
        # The projection VJP reuses the streams, but not the upstream gradients.
        dh = tl.load(DU + off, d < D, 0.0, eviction_policy="evict_first").to(tl.float32)
        if NORM:
            r = tl.load(RSTD + row)
            # Reconstruct the FP32 pre-read from the same streams as dpre.
            # This avoids saving a full FP32 tensor or rounding before RMSNorm.
            h = tl.zeros((BD,), tl.float32)
            for j in tl.static_range(4):
                x = tl.load(S + (row * 4 + j) * D + d, d < D, 0.0, eviction_policy="evict_last")
                h += tl.load(PRE + row * 4 + j) * x.to(tl.float32)
            nh = h * r
            dot = tl.sum(nh * dh, 0) * (1.0 / D)
            dh = r * (dh - nh * dot)

        for i in tl.static_range(4):
            idx = row * 4 + i
            addr = idx * D + d
            x = tl.load(S + addr, d < D, 0.0, eviction_policy="evict_last").to(tl.float32)
            ds = tl.load(DS + addr, d < D, 0.0, eviction_policy="evict_first").to(tl.float32)
            p = tl.load(PRE + idx)
            tl.store(DX + addr, ds + p * dh, d < D)
            tl.store(DPRE + idx, tl.sum(x * dh, 0) + tl.load(DPRE_IN + idx))


class _FastMhcInit(torch.autograd.Function):
    """Project both predictors with one RMS statistic and accumulate the state gradient once."""

    @staticmethod
    def forward(ctx, s, p0, b0, g0, p1, b1, g1, iterations, pre_norm):
        ctx.rounded = _rounded.supported(s)
        if ctx.rounded:
            values = _rounded.dense(s, p0, b0, g0, p1, b1, g1)
            return _rounded.init(ctx, *values, iterations, pre_norm)
        b, t, n, d = s.shape
        m, k, c = b * t, n * d, p0.shape[1]
        # Stage the paired projection in FP32 for stable pipelined loads.
        p = torch.cat((p0, p1), dim=1).float()
        raw = torch.empty((2, m, c), device=s.device, dtype=torch.float32)
        rstd = torch.empty(m, device=s.device, dtype=torch.float32)
        large = m >= 8192 and torch.cuda.get_device_capability(s.device) == (9, 0)
        bm = 128 if large else 64
        _sp_init_pair_proj[(triton.cdiv(m, bm),)](
            s, p, raw, rstd, m, _F32_EPS, K=k, C=2 * c, BM=bm, BK=128, BC=64,
            num_warps=8 if large else 4, num_stages=3 if large else 2,
        )
        raw0, raw1 = raw.unbind(0)
        w0 = _FastMhcMapsOnly.gate_forward(s, b0, g0, raw0, rstd, iterations)
        w1 = _FastMhcMapsOnly.gate_forward(s, b1, g1, raw1, rstd, iterations)

        u = s.new_empty((b, t, d))
        rstd_h = torch.empty_like(rstd) if pre_norm else rstd
        _init_read_fwd[(m,)](
            s, w0[0], u, rstd_h, _F32_EPS,
            D=d, BD=triton.next_power_of_2(d), NORM=pre_norm, num_warps=4,
        )
        ctx.save_for_backward(s, p, rstd, rstd_h, b0, g0, raw0, *w0, b1, g1, raw1, *w1)
        ctx.iterations = iterations
        ctx.pre_norm = pre_norm
        ctx.dtypes = p0.dtype, p1.dtype
        return u, s, *w0, *w1

    @staticmethod
    def backward(ctx, du, ds, dpre0, dpost0, dres0, dpre1, dpost1, dres1):
        if ctx.rounded:
            return _rounded.init_grad(ctx, du, ds, dpre0, dpost0, dres0, dpre1, dpost1, dres1)
        (s, p, rstd, rstd_h, b0, g0, raw0, pre0, post0, res0,
         b1, g1, raw1, pre1, post1, res1) = ctx.saved_tensors
        b, t, n, d = s.shape
        m, k = b * t, n * d
        dx = torch.empty_like(s)
        dpre = torch.empty_like(pre0)
        _init_read_bwd[(m,)](
            s, pre0, rstd_h, du.contiguous(), ds.contiguous(), dx, dpre, dpre0.contiguous(),
            D=d, BD=triton.next_power_of_2(d), NORM=ctx.pre_norm, num_warps=4,
        )
        # Fill both panels of the projection operand directly and add the
        # shared RMS derivative when the second set of gates is ready.
        block, steps = 64, 64
        groups, rem = divmod(m, block * steps)
        full = rem == 0 and groups * (k // block) >= 384 and torch.cuda.get_device_capability(s.device) == (9, 0)
        grad = s.new_empty((m, p.shape[1])) if _use_local_sk(n, ctx.iterations, m) else None
        # Both predictors share the token partition. Defer their gate
        # reductions until the projection panels are available.
        gate_parts = None
        if full and grad is not None and groups <= 8:
            gate_parts = p.new_empty((2, m // 8, p.shape[1] // 2 + 3))
        panels = grad.chunk(2, dim=1) if grad is not None else (None, None)
        grad0, coeff0, db0, dg0 = _FastMhcMapsOnly.gate_backward(
            s, b0, g0, raw0, rstd, pre0, post0, res0, ctx.iterations, dpre, dpost0, dres0,
            g_scaled=panels[0], gate_parts=gate_parts[0] if gate_parts is not None else None,
        )
        grad1, coeff, db1, dg1 = _FastMhcMapsOnly.gate_backward(
            s, b1, g1, raw1, rstd, pre1, post1, res1, ctx.iterations, dpre1, dpost1, dres1,
            g_scaled=panels[1], extra_coeff=coeff0 if grad is not None else None,
            gate_parts=gate_parts[1] if gate_parts is not None else None,
        )
        if grad is None:
            grad = torch.cat((grad0, grad1), dim=1)
            coeff = coeff0 + coeff
        # Use long reductions only when complete 4096-token groups supply
        # roughly three blocks per SM on H200. K is divisible by 64 here.
        if full:
            parts = p.new_empty((groups, 2, k, p.shape[1] // 2))
            _sp_init_full_bwd[(k // block, groups)](
                s, grad, p, coeff, dx, parts,
                K=k, C=p.shape[1], BLOCK=block, STEPS=steps, num_warps=4, num_stages=3,
            )
            if gate_parts is None:
                dp0, dp1 = parts.sum(0).unbind(0)
            else:
                db = p.new_empty((2, p.shape[1] // 2))
                dg = p.new_empty((2, 3))
                dp = p.new_empty(parts.shape[1:])
                _reduce_parameter_panels(gate_parts, db, dg, parts, dp)
                db0, db1 = db.unbind(0)
                dg0, dg1 = dg.unbind(0)
                dp0, dp1 = dp.unbind(0)
        else:
            dp = _projection_backward(
                _mhc_bwd_k3_dx_add_dproj_kernel, s, grad, p, coeff, dx, bk=64, chunk=16,
            )
            dp0, dp1 = dp.chunk(2, dim=1)
        return dx, dp0.to(ctx.dtypes[0]), db0, dg0, dp1.to(ctx.dtypes[1]), db1, dg1, None, None


def single_pass_mhc_init(
    streams_0: torch.Tensor,
    proj_0: torch.Tensor,
    bias_0: torch.Tensor,
    gates_0: torch.Tensor,
    iterations: int = 20,
    *,
    proj_1: torch.Tensor | None = None,
    bias_1: torch.Tensor | None = None,
    gates_1: torch.Tensor | None = None,
    pre_norm: bool = False,
    mode: str = "fuse_all",
):
    """Initialize Single-Pass mHC at sublayer 0, producing `(u_0, streams_0, weights_0, weights_1)`.

    Weights are returned explicitly so activation checkpointing preserves identical weights across recomputation.
    """
    if (mode != "ref" and HAS_TRITON and is_cuda_bf16(streams_0)
            and streams_0.ndim == 4 and streams_0.shape[2] == 4 and streams_0.is_contiguous()
            and streams_0.shape[3] <= 4096 and streams_0.shape[3] % 64 == 0
            and streams_0.shape[0] * streams_0.shape[1] >= 64
            and bias_0 is not None and gates_0 is not None
            and proj_1 is not None and bias_1 is not None and gates_1 is not None):
        # Strided predictors must use the same read and normalization as contiguous ones.
        p0, b0, g0 = proj_0.contiguous(), bias_0.contiguous(), gates_0.contiguous()
        p1, b1, g1 = proj_1.contiguous(), bias_1.contiguous(), gates_1.contiguous()
        if (can_use_mhc_fast_triton(streams_0, p0, b0, g0, iterations)
                and can_use_mhc_fast_triton(streams_0, p1, b1, g1, iterations)):
            u, s, *weights = _FastMhcInit.apply(
                streams_0, p0, b0, g0, p1, b1, g1, iterations, pre_norm,
            )
            return u, s if streams_0.requires_grad else streams_0, tuple(weights[:3]), tuple(weights[3:])

    def maps(projection, bias, gates):
        if bias is None or gates is None:
            raise ValueError("each Single-Pass mHC projection requires bias and gates")
        if (mode != "ref" and HAS_TRITON and is_cuda_bf16(streams_0)
                and bias.dtype in (torch.float32, torch.bfloat16)
                and gates.dtype in (torch.float32, torch.bfloat16)):
            p = projection.contiguous()
            b, g = bias.float().contiguous(), gates.float().contiguous()
            if can_use_mhc_fast_triton(streams_0, p, b, g, iterations):
                return _mhc_maps_fast_helper(streams_0, p, b, g, iterations)
        return mhc_maps_ref(streams_0, projection, bias, gates, iterations)

    w0 = maps(proj_0, bias_0, gates_0)
    w1 = maps(proj_1, bias_1, gates_1) if proj_1 is not None else None
    u0 = torch.einsum("btj,btjd->btd", w0[0].to(streams_0.dtype), streams_0)
    if pre_norm:
        u0 = F.rms_norm(u0, (u0.shape[-1],))
    return u0, streams_0, w0, w1


def single_pass_mhc_step(
    streams: torch.Tensor,
    output: torch.Tensor,
    weights_curr: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    weights_next: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    proj_next2: torch.Tensor | None = None,
    bias_next2: torch.Tensor | None = None,
    gates_next2: torch.Tensor | None = None,
    iterations: int = 20,
    pre_norm: bool = False,
    mode: str = "fuse_all",
):
    """Single-Pass mHC cross-layer boundary step `l -> l+1`.

    Takes explicit `(weights_curr, weights_next)` and returns `(streams_next, u_next, weights_next2)`.
    """
    if mode not in ("ref", "fuse_update_read", "fuse_all"):
        raise ValueError(f"unknown Single-Pass mHC mode {mode!r}; expected 'ref', 'fuse_update_read', or 'fuse_all'")

    _pre_curr, post_curr, res_curr = weights_curr
    pre_next, _post_next, _res_next = weights_next
    ok = mode != "ref" and can_use_single_pass_mhc_triton(
        streams, output, post_curr, res_curr, pre_next, proj_next2, bias_next2, gates_next2, iterations
    )

    if mode == "fuse_all" and ok and proj_next2 is not None:
        s_next, u_next, pre2, post2, res2 = FastSinglePassUpdateReadProj.apply(
            streams, output, post_curr, res_curr, pre_next,
            proj_next2, bias_next2, gates_next2, iterations, pre_norm,
        )
        return s_next, u_next, (pre2, post2, res2)

    if ok:
        s_next, u_next = FastSinglePassUpdateRead.apply(
            streams, output, post_curr, res_curr, pre_next, pre_norm,
        )
        if proj_next2 is not None:
            w_next2 = _mhc_maps_fast_helper(s_next, proj_next2, bias_next2, gates_next2, iterations)
        else:
            w_next2 = None
        return s_next, u_next, w_next2

    # Reference step-by-step path
    mixed = torch.einsum("btij,btjd->btid", res_curr.to(streams.dtype), streams)
    s_next = mixed + post_curr.to(output.dtype)[..., None] * output[:, :, None, :]
    u_next = torch.einsum("btj,btjd->btd", pre_next.to(s_next.dtype), s_next)
    if pre_norm:
        u_next = F.rms_norm(u_next, (u_next.shape[-1],))
    if proj_next2 is not None:
        w_next2 = mhc_maps_ref(s_next, proj_next2, bias_next2, gates_next2, iterations)
    else:
        w_next2 = None
    return s_next, u_next, w_next2


if HAS_TRITON:
    @triton.jit
    def _sp_mhc_column_sum(X, off, N: tl.constexpr, STRIDE: tl.constexpr):
        acc = tl.load(X + off).to(tl.float32)
        for i in tl.static_range(1, N):
            acc += tl.load(X + off + i * STRIDE).to(tl.float32)
        return acc

    @triton.jit
    def _sp_mhc_final_fwd(
        STREAMS, Y, POST, RES, OUT, N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    ):
        # Adjacent CTAs consume adjacent tiles of Y, starting with the
        # latest rows. Flatten the grid to allow more than 65535 rows.
        pid = tl.program_id(0)
        tiles: tl.constexpr = tl.cdiv(D, BD)
        row = ((tl.num_programs(0) - 1 - pid) // tiles).to(tl.int64)
        cols = (pid % tiles) * BD + tl.arange(0, BD)
        live = cols < D
        y = tl.load(Y + row * D + cols, live, 0.0).to(tl.float32)
        # Sum the coefficients in FP32 before broadcasting over D. Use the
        # actual column sums, including residuals from finite Sinkhorn iteration.
        total = _sp_mhc_column_sum(POST, row * N, N, 1) * y
        for j in tl.static_range(N):
            s = tl.load(STREAMS + (row * N + j) * D + cols, live, 0.0)
            r = _sp_mhc_column_sum(RES, row * N * N + j, N, N)
            total += r * s.to(tl.float32)
        tl.store(OUT + row * D + cols, total.to(tl.bfloat16), live)


    @triton.jit
    def _sp_mhc_final_bwd(
        STREAMS, Y, POST, RES, G, DS, DY, DPOST, DRES,
        N: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
        NEED_S: tl.constexpr, NEED_Y: tl.constexpr, NEED_POST: tl.constexpr, NEED_RES: tl.constexpr,
    ):
        # Read the most recently produced output gradients first.
        row = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
        cols = tl.arange(0, BD)
        live = cols < D
        g = tl.load(G + row * D + cols, live, 0.0).to(tl.float32)
        # The stream sum broadcasts the same adjoint to all N rows.
        # Each column of dRES needs only one dot product, as does dPOST.
        if NEED_POST:
            y = tl.load(Y + row * D + cols, live, 0.0).to(tl.float32)
            dp = tl.sum(g * y, axis=0)
            tl.store(DPOST + row * N + tl.arange(0, N), dp)
        if NEED_Y:
            dy = g * _sp_mhc_column_sum(POST, row * N, N, 1)
            tl.store(DY + row * D + cols, dy.to(tl.bfloat16), live)

        for j in tl.static_range(N):
            off = (row * N + j) * D + cols
            if NEED_RES:
                s = tl.load(STREAMS + off, live, 0.0).to(tl.float32)
                dr = tl.sum(g * s, axis=0)
                tl.store(DRES + (row * N + tl.arange(0, N)) * N + j, dr)
            if NEED_S:
                ds = g * _sp_mhc_column_sum(RES, row * N * N + j, N, N)
                tl.store(DS + off, ds.to(tl.bfloat16), live)


class _SinglePassFinal(torch.autograd.Function):
    """Fuse the final write and sum, including the gradient of the mixing matrix."""

    @staticmethod
    def forward(ctx, streams, output, post, res):
        ctx.rounded = _rounded.supported(streams)
        if ctx.rounded:
            s, y, p, r = _rounded.dense(streams, output, post.bfloat16(), res.bfloat16())
            ctx.save_for_backward(s, y, p, r)
            return _rounded.mix_write(s, y, p, r, reduce=True)[1]
        s, y, p, r = (x.contiguous() for x in (streams, output, post, res))
        b, t, n, d = s.shape
        out = torch.empty_like(y)
        bd = min(256, triton.next_power_of_2(d))
        _sp_mhc_final_fwd[(b * t * triton.cdiv(d, bd),)](
            s, y, p, r, out, N=n, D=d, BD=bd, num_warps=1,
        )
        ctx.save_for_backward(s, y, p, r)
        return out

    @staticmethod
    def backward(ctx, grad):
        if ctx.rounded:
            inputs, (grad,) = _rounded.unpack(ctx, grad)
            return _rounded.update_grad(*inputs, grad.contiguous(), reduce=True)
        s, y, p, r = ctx.saved_tensors
        b, t, n, d = s.shape
        need_s, need_y, need_p, need_r = ctx.needs_input_grad
        ds = torch.empty_like(s) if need_s else None
        dy = torch.empty_like(y) if need_y else None
        dp = torch.empty_like(p) if need_p else None
        dr = torch.empty_like(r) if need_r else None
        _sp_mhc_final_bwd[(b * t,)](
            s, y, p, r, grad.contiguous(), ds, dy, dp, dr,
            N=n, D=d, BD=triton.next_power_of_2(d), num_warps=4 if d > 2048 else 2,
            NEED_S=need_s, NEED_Y=need_y, NEED_POST=need_p, NEED_RES=need_r,
        )
        return ds, dy, dp, dr


def single_pass_mhc_final(
    streams: torch.Tensor,
    output: torch.Tensor,
    weights_last: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    mode: str = "fuse_all",
) -> torch.Tensor:
    """Final sublayer residual update + stream sum readout `[B, T, D]`."""
    _pre_last, post_last, res_last = weights_last
    if mode != "ref" and HAS_TRITON and is_cuda_bf16(streams) and is_cuda_bf16(output):
        from .fast import can_use_mhc_write_fast_triton
        if can_use_mhc_write_fast_triton(streams, output, post_last, res_last):
            if streams.shape[-1] <= 4096:
                return _SinglePassFinal.apply(streams, output, post_last, res_last)
            return mhc_mix_write_sum_fast((streams, res_last), output, post_last)
    mixed = torch.einsum("btij,btjd->btid", res_last.to(streams.dtype), streams)
    return (mixed + post_last.to(output.dtype)[..., None] * output[:, :, None, :]).sum(dim=2).to(streams.dtype)


__all__ = [
    "FastSinglePassUpdateRead",
    "FastSinglePassUpdateReadProj",
    "can_use_single_pass_mhc_triton",
    "single_pass_mhc_final",
    "single_pass_mhc_init",
    "single_pass_mhc_step",
]
