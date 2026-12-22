"""DeepSeek V4.1 Single-Pass mHC (explicit cross-layer weight passing + 3 fusion modes).

In Single-Pass mHC (DeepSeek V4.1 Tech Report §2.4.1), sublayer `l` receives explicit
weights `W_l = (H_pre_l, H_post_l, H_res_l)` predicted from the previous state `S_{l-1}`
(or initialized at layer 0), allowing the residual update `S_{l+1} = H_res_l @ S_l + H_post_l * y_l`,
next input read `u_{l+1} = H_pre_{l+1} @ S_{l+1}`, and next-next weight projection
`W_{l+2} = maps_{l+2}(S_{l+1})` to fuse without data-dependency stalls on Sinkhorn.

Modes supported for A800 ablation:
- `mode="ref"`: step-by-step PyTorch reference baseline.
- `mode="fuse_update_read"`: fuses residual update + input read (+ optional pre-RMSNorm) in one pass.
- `mode="fuse_all"`: additionally fuses next-sublayer RMSNorm + weight projection into the same pass,
  eliminating both HBM re-reads of `S_{l+1}`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON, MAX_ROW, is_cuda_bf16
from .naive import mhc_maps_ref

_F32_EPS = float(torch.finfo(torch.float32).eps)

if HAS_TRITON:
    from .fast import (
        _fast_mhc_gating_sk_bwd_l1,
        _fast_mhc_gating_sk_fwd,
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
    # Reuse FastMhcMaps via simple autograd wrapper around _norm_proj_fwd_1pass + _fast_mhc_gating_sk_fwd
    return _FastMhcMapsOnly.apply(streams, projection.contiguous(), bias.contiguous(), gates.contiguous(), iterations)


class _FastMhcMapsOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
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
        pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        post = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        res = torch.empty((b, t, n, n), device=s_c.device, dtype=torch.float32)
        rows_sk = 8 if n <= 4 else 4
        warps_sk = 2 if n <= 4 else 4
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk),)](
            raw, rstd, bias_f, gates_f, pre, post, res,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )
        ctx.iterations = iterations
        ctx.proj_dtype = projection.dtype
        ctx.bias_dtype = bias.dtype
        ctx.gates_dtype = gates.dtype
        ctx.save_for_backward(s_c, projection, bias_f, gates_f, raw, rstd, pre, post, res)
        return pre, post, res

    @staticmethod
    def backward(ctx, d_pre, d_post, d_res):
        s_c, projection, bias_f, gates_f, raw, rstd, pre, post, res = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        c = projection.shape[1]
        has_pre = d_pre is not None
        has_post = d_post is not None
        has_res = d_res is not None
        dpre_c = d_pre.contiguous() if has_pre else pre
        dpost_c = d_post.contiguous() if has_post else post
        dres_c = d_res.contiguous() if has_res else res

        g_scaled = torch.empty((m, c), device=s_c.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=s_c.device, dtype=torch.float32)
        d_bias_f32 = torch.zeros_like(bias_f)
        d_gates_f32 = torch.zeros_like(gates_f)
        sk_scratch = _get_sk_scratch(s_c.device, m * ctx.iterations * 2 * n * n) if has_res else res
        rows_l1 = 8 if n <= 4 else 4
        warps_l1 = 1 if n <= 4 else 4
        _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1),)](
            raw, rstd, bias_f, gates_f, pre, post, res,
            dpre_c, dpost_c, dres_c,
            g_scaled, coeff, d_bias_f32, d_gates_f32, sk_scratch,
            m, ctx.iterations, 1.0 / k_tot, N=n, ROWS=rows_l1,
            HAS_PRE=has_pre, HAS_POST=has_post, HAS_RES=has_res,
            NEED_BIAS=True, NEED_GATES=True, NEED_COEFF=True,
            num_warps=warps_l1,
        )

        d_streams = torch.zeros_like(s_c)
        d_proj_f32 = torch.zeros((k_tot, c), device=s_c.device, dtype=torch.float32)
        bc = max(16, triton.next_power_of_2(c))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            s_c.view(m, k_tot), g_scaled, projection, coeff, d_streams.view(m, k_tot), d_proj_f32, m,
            K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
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

                sn0 = (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + po0 * y).to(tl.bfloat16)
                sn1 = (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + po1 * y).to(tl.bfloat16)
                sn2 = (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + po2 * y).to(tl.bfloat16)
                sn3 = (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + po3 * y).to(tl.bfloat16)

                tl.store(S_NEXT + (rows[:, None] * 4 + 0) * D + cols[None, :], sn0, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 1) * D + cols[None, :], sn1, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 2) * D + cols[None, :], sn2, mask=mask)
                tl.store(S_NEXT + (rows[:, None] * 4 + 3) * D + cols[None, :], sn3, mask=mask)

                u = (pr0 * sn0.to(tl.float32) + pr1 * sn1.to(tl.float32) + pr2 * sn2.to(tl.float32) + pr3 * sn3.to(tl.float32)).to(tl.bfloat16)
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

                sn0 = (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + po0 * y).to(tl.bfloat16)
                sn1 = (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + po1 * y).to(tl.bfloat16)
                sn2 = (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + po2 * y).to(tl.bfloat16)
                sn3 = (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + po3 * y).to(tl.bfloat16)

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

                u = (pr0 * sn0f + pr1 * sn1f + pr2 * sn2f + pr3 * sn3f).to(tl.bfloat16)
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
    def _sp_mhc_update_read_bwd_kernel(
        STREAMS, Y, RES, POST, PRE_NEXT,
        G_SNEXT, G_U,
        D_STREAMS, D_Y, D_RES, D_POST, D_PRE_NEXT,
        M, N: tl.constexpr, D: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr,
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

            dpo0 = tl.zeros((ROWS,), dtype=tl.float32); dpo1 = tl.zeros((ROWS,), dtype=tl.float32)
            dpo2 = tl.zeros((ROWS,), dtype=tl.float32); dpo3 = tl.zeros((ROWS,), dtype=tl.float32)
            dpr0 = tl.zeros((ROWS,), dtype=tl.float32); dpr1 = tl.zeros((ROWS,), dtype=tl.float32)
            dpr2 = tl.zeros((ROWS,), dtype=tl.float32); dpr3 = tl.zeros((ROWS,), dtype=tl.float32)
            dr00 = tl.zeros((ROWS,), dtype=tl.float32); dr01 = tl.zeros((ROWS,), dtype=tl.float32)
            dr02 = tl.zeros((ROWS,), dtype=tl.float32); dr03 = tl.zeros((ROWS,), dtype=tl.float32)
            dr10 = tl.zeros((ROWS,), dtype=tl.float32); dr11 = tl.zeros((ROWS,), dtype=tl.float32)
            dr12 = tl.zeros((ROWS,), dtype=tl.float32); dr13 = tl.zeros((ROWS,), dtype=tl.float32)
            dr20 = tl.zeros((ROWS,), dtype=tl.float32); dr21 = tl.zeros((ROWS,), dtype=tl.float32)
            dr22 = tl.zeros((ROWS,), dtype=tl.float32); dr23 = tl.zeros((ROWS,), dtype=tl.float32)
            dr30 = tl.zeros((ROWS,), dtype=tl.float32); dr31 = tl.zeros((ROWS,), dtype=tl.float32)
            dr32 = tl.zeros((ROWS,), dtype=tl.float32); dr33 = tl.zeros((ROWS,), dtype=tl.float32)

            for d0 in range(0, D, BD):
                cols = d0 + tl.arange(0, BD)
                mask = live[:, None] & (cols < D)[None, :]
                y = tl.load(Y + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                gu = tl.load(G_U + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s0 = tl.load(STREAMS + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s1 = tl.load(STREAMS + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s2 = tl.load(STREAMS + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
                s3 = tl.load(STREAMS + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)

                sn0 = (r00 * s0 + r01 * s1 + r02 * s2 + r03 * s3 + po0 * y).to(tl.bfloat16).to(tl.float32)
                sn1 = (r10 * s0 + r11 * s1 + r12 * s2 + r13 * s3 + po1 * y).to(tl.bfloat16).to(tl.float32)
                sn2 = (r20 * s0 + r21 * s1 + r22 * s2 + r23 * s3 + po2 * y).to(tl.bfloat16).to(tl.float32)
                sn3 = (r30 * s0 + r31 * s1 + r32 * s2 + r33 * s3 + po3 * y).to(tl.bfloat16).to(tl.float32)

                dpr0 += tl.sum(gu * sn0, axis=1); dpr1 += tl.sum(gu * sn1, axis=1)
                dpr2 += tl.sum(gu * sn2, axis=1); dpr3 += tl.sum(gu * sn3, axis=1)

                e0 = tl.load(G_SNEXT + (rows[:, None] * 4 + 0) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr0 * gu
                e1 = tl.load(G_SNEXT + (rows[:, None] * 4 + 1) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr1 * gu
                e2 = tl.load(G_SNEXT + (rows[:, None] * 4 + 2) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr2 * gu
                e3 = tl.load(G_SNEXT + (rows[:, None] * 4 + 3) * D + cols[None, :], mask=mask, other=0.0).to(tl.float32) + pr3 * gu

                dpo0 += tl.sum(e0 * y, axis=1); dpo1 += tl.sum(e1 * y, axis=1)
                dpo2 += tl.sum(e2 * y, axis=1); dpo3 += tl.sum(e3 * y, axis=1)

                dr00 += tl.sum(e0 * s0, axis=1); dr01 += tl.sum(e0 * s1, axis=1); dr02 += tl.sum(e0 * s2, axis=1); dr03 += tl.sum(e0 * s3, axis=1)
                dr10 += tl.sum(e1 * s0, axis=1); dr11 += tl.sum(e1 * s1, axis=1); dr12 += tl.sum(e1 * s2, axis=1); dr13 += tl.sum(e1 * s3, axis=1)
                dr20 += tl.sum(e2 * s0, axis=1); dr21 += tl.sum(e2 * s1, axis=1); dr22 += tl.sum(e2 * s2, axis=1); dr23 += tl.sum(e2 * s3, axis=1)
                dr30 += tl.sum(e3 * s0, axis=1); dr31 += tl.sum(e3 * s1, axis=1); dr32 += tl.sum(e3 * s2, axis=1); dr33 += tl.sum(e3 * s3, axis=1)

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

            tl.store(D_POST + rows * 4 + 0, dpo0, mask=live); tl.store(D_POST + rows * 4 + 1, dpo1, mask=live)
            tl.store(D_POST + rows * 4 + 2, dpo2, mask=live); tl.store(D_POST + rows * 4 + 3, dpo3, mask=live)
            tl.store(D_PRE_NEXT + rows * 4 + 0, dpr0, mask=live); tl.store(D_PRE_NEXT + rows * 4 + 1, dpr1, mask=live)
            tl.store(D_PRE_NEXT + rows * 4 + 2, dpr2, mask=live); tl.store(D_PRE_NEXT + rows * 4 + 3, dpr3, mask=live)
            tl.store(D_RES + rows * 16 + 0, dr00, mask=live); tl.store(D_RES + rows * 16 + 1, dr01, mask=live)
            tl.store(D_RES + rows * 16 + 2, dr02, mask=live); tl.store(D_RES + rows * 16 + 3, dr03, mask=live)
            tl.store(D_RES + rows * 16 + 4, dr10, mask=live); tl.store(D_RES + rows * 16 + 5, dr11, mask=live)
            tl.store(D_RES + rows * 16 + 6, dr12, mask=live); tl.store(D_RES + rows * 16 + 7, dr13, mask=live)
            tl.store(D_RES + rows * 16 + 8, dr20, mask=live); tl.store(D_RES + rows * 16 + 9, dr21, mask=live)
            tl.store(D_RES + rows * 16 + 10, dr22, mask=live); tl.store(D_RES + rows * 16 + 11, dr23, mask=live)
            tl.store(D_RES + rows * 16 + 12, dr30, mask=live); tl.store(D_RES + rows * 16 + 13, dr31, mask=live)
            tl.store(D_RES + rows * 16 + 14, dr32, mask=live); tl.store(D_RES + rows * 16 + 15, dr33, mask=live)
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


def _rms_norm_bwd_from_u(g_nh: torch.Tensor, u_raw: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    """Exact FP32 RMSNorm backward preserving <g_u, u_raw> == 0 orthogonality."""
    g_f = g_nh.float()
    rstd_v = rstd.view(*u_raw.shape[:-1], 1)
    nh_f = u_raw.float() * rstd_v
    dot = (g_f * nh_f).mean(dim=-1, keepdim=True)
    return rstd_v * (g_f - nh_f * dot)


class FastSinglePassUpdateRead(torch.autograd.Function):
    """Variant 2: fused residual update + next input read (+ optional pre-RMSNorm)."""

    @staticmethod
    def forward(ctx, streams, y, post, res, pre_next, pre_norm: bool):
        s_c = streams if streams.is_contiguous() else streams.contiguous()
        y_c = y if y.is_contiguous() else y.contiguous()
        po_c = post if post.is_contiguous() else post.contiguous()
        res_c = res if res.is_contiguous() else res.contiguous()
        pr_c = pre_next if pre_next.is_contiguous() else pre_next.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        s_next = torch.empty_like(s_c)
        u_raw = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        u_next = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16) if pre_norm else u_raw
        rstd_u = torch.empty(m, device=s_c.device, dtype=torch.float32) if pre_norm else torch.empty(1, device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _sp_mhc_update_read_fwd_kernel[(triton.cdiv(m, rows),)](
            s_c, y_c, res_c, po_c, pr_c, s_next, u_raw, u_next, rstd_u, m, _F32_EPS,
            N=n, D=d, DO_PRENORM=pre_norm, ROWS=rows, BD=bd, num_warps=4,
        )
        ctx.pre_norm = pre_norm
        ctx.post_dtype = post.dtype
        ctx.res_dtype = res.dtype
        ctx.pre_dtype = pre_next.dtype
        if pre_norm:
            ctx.save_for_backward(s_c, y_c, po_c, res_c, pr_c, u_raw, rstd_u)
        else:
            ctx.save_for_backward(s_c, y_c, po_c, res_c, pr_c)
        return s_next, u_next

    @staticmethod
    def backward(ctx, g_snext, g_unext):
        if ctx.pre_norm:
            s_c, y_c, po_c, res_c, pr_c, nh_next, rstd_u = ctx.saved_tensors
            g_u = _rms_norm_bwd_from_u(g_unext, nh_next, rstd_u) if g_unext is not None else torch.zeros_like(y_c, dtype=torch.float32)
        else:
            s_c, y_c, po_c, res_c, pr_c = ctx.saved_tensors
            g_u = g_unext.float() if g_unext is not None else torch.zeros_like(y_c, dtype=torch.float32)
        g_s = g_snext if g_snext is not None else torch.zeros_like(s_c)
        g_s = g_s if g_s.is_contiguous() else g_s.contiguous()
        g_u = g_u if g_u.is_contiguous() else g_u.contiguous()
        b, t, n, d = s_c.shape
        m = b * t
        d_streams = torch.empty_like(s_c)
        d_y = torch.empty_like(y_c)
        if n == 4:
            d_res = torch.empty((b, t, n, n), device=s_c.device, dtype=torch.float32)
            d_post = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
            d_pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        else:
            d_res = torch.zeros((b, t, n, n), device=s_c.device, dtype=torch.float32)
            d_post = torch.zeros((b, t, n), device=s_c.device, dtype=torch.float32)
            d_pre = torch.zeros((b, t, n), device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _sp_mhc_update_read_bwd_kernel[(triton.cdiv(m, rows),)](
            s_c, y_c, res_c, po_c, pr_c, g_s, g_u,
            d_streams, d_y, d_res, d_post, d_pre, m,
            N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return d_streams, d_y, d_post.to(ctx.post_dtype), d_res.to(ctx.res_dtype), d_pre.to(ctx.pre_dtype), None


class FastSinglePassUpdateReadProj(torch.autograd.Function):
    """Variant 3: fused residual update + next input read + next-next weight projection & Sinkhorn."""

    @staticmethod
    def forward(ctx, streams, y, post, res, pre_next, proj_next2, bias_next2, gates_next2, iterations: int, pre_norm: bool):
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
        u_raw = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16)
        u_next = torch.empty((b, t, d), device=s_c.device, dtype=torch.bfloat16) if pre_norm else u_raw
        rstd_u = torch.empty(m, device=s_c.device, dtype=torch.float32) if pre_norm else torch.empty(1, device=s_c.device, dtype=torch.float32)
        raw_next2 = torch.empty((m, c), device=s_c.device, dtype=torch.float32)
        rstd_s = torch.empty(m, device=s_c.device, dtype=torch.float32)

        bm, bd = 64, 64
        bc = max(16, triton.next_power_of_2(c))
        _sp_mhc_update_read_proj_fwd_kernel[(triton.cdiv(m, bm),)](
            s_c, y_c, res_c, po_c, pr_c, p2_c,
            s_next, u_raw, u_next, rstd_u, raw_next2, rstd_s,
            m, _F32_EPS, N=n, D=d, C=c, DO_PRENORM=pre_norm,
            BM=bm, BD=bd, BC=bc, num_warps=4, num_stages=2,
        )

        pre2 = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        post2 = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        res2 = torch.empty((b, t, n, n), device=s_c.device, dtype=torch.float32)
        rows_sk = 8 if n <= 4 else 4
        warps_sk = 2 if n <= 4 else 4
        _fast_mhc_gating_sk_fwd[(triton.cdiv(m, rows_sk),)](
            raw_next2, rstd_s, b2_f, g2_f, pre2, post2, res2,
            m, iterations, N=n, ROWS=rows_sk, num_warps=warps_sk,
        )

        ctx.iterations = iterations
        ctx.pre_norm = pre_norm
        ctx.post_dtype = post.dtype
        ctx.res_dtype = res.dtype
        ctx.pre_dtype = pre_next.dtype
        ctx.p2_dtype = proj_next2.dtype
        ctx.b2_dtype = bias_next2.dtype
        ctx.g2_dtype = gates_next2.dtype
        ctx.save_for_backward(
            s_c, y_c, po_c, res_c, pr_c, s_next,
            u_raw if pre_norm else torch.empty(0, device=s_c.device),
            rstd_u, p2_c, b2_f, g2_f, raw_next2, rstd_s, pre2, post2, res2,
        )
        return s_next, u_next, pre2, post2, res2

    @staticmethod
    def backward(ctx, g_snext, g_unext, d_pre2, d_post2, d_res2):
        (
            s_c, y_c, po_c, res_c, pr_c, s_next,
            nh_next, rstd_u, p2_c, b2_f, g2_f, raw_next2, rstd_s, pre2, post2, res2,
        ) = ctx.saved_tensors
        b, t, n, d = s_c.shape
        m = b * t
        k_tot = n * d
        c = p2_c.shape[1]

        # 1. Backward through Sinkhorn + gating + norm-proj on S_next -> accumulates d_S_next_from_proj
        has_pre2 = d_pre2 is not None
        has_post2 = d_post2 is not None
        has_res2 = d_res2 is not None
        dpre2_c = d_pre2.contiguous() if has_pre2 else pre2
        dpost2_c = d_post2.contiguous() if has_post2 else post2
        dres2_c = d_res2.contiguous() if has_res2 else res2

        g_scaled = torch.empty((m, c), device=s_c.device, dtype=torch.bfloat16)
        coeff = torch.empty(m, device=s_c.device, dtype=torch.float32)
        d_b2 = torch.zeros_like(b2_f)
        d_g2 = torch.zeros_like(g2_f)
        sk_scratch = _get_sk_scratch(s_c.device, m * ctx.iterations * 2 * n * n) if has_res2 else res2
        rows_l1 = 8 if n <= 4 else 4
        warps_l1 = 1 if n <= 4 else 4
        _fast_mhc_gating_sk_bwd_l1[(triton.cdiv(m, rows_l1),)](
            raw_next2, rstd_s, b2_f, g2_f, pre2, post2, res2,
            dpre2_c, dpost2_c, dres2_c,
            g_scaled, coeff, d_b2, d_g2, sk_scratch,
            m, ctx.iterations, 1.0 / k_tot, N=n, ROWS=rows_l1,
            HAS_PRE=has_pre2, HAS_POST=has_post2, HAS_RES=has_res2,
            NEED_BIAS=True, NEED_GATES=True, NEED_COEFF=True,
            num_warps=warps_l1,
        )

        g_s_total = g_snext.clone() if g_snext is not None else torch.zeros_like(s_c)
        if not g_s_total.is_contiguous():
            g_s_total = g_s_total.contiguous()
        d_p2 = torch.zeros((k_tot, c), device=s_c.device, dtype=torch.float32)
        bc = max(16, triton.next_power_of_2(c))
        bm, bk, chunk_m = 64, 128, (24 if m >= 4096 else 4)
        _mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k_tot, bk), triton.cdiv(m, bm * chunk_m))](
            s_next.view(m, k_tot), g_scaled, p2_c, coeff, g_s_total.view(m, k_tot), d_p2, m,
            K=k_tot, C=c, BM=bm, BK=bk, BC=bc, CHUNK_M=chunk_m, num_warps=4, num_stages=3,
        )

        # 2. Backward through pre-RMSNorm (if enabled) and fused update+read
        if ctx.pre_norm:
            g_u = _rms_norm_bwd_from_u(g_unext, nh_next, rstd_u) if g_unext is not None else torch.zeros_like(y_c, dtype=torch.float32)
        else:
            g_u = g_unext.float() if g_unext is not None else torch.zeros_like(y_c, dtype=torch.float32)
        g_u = g_u if g_u.is_contiguous() else g_u.contiguous()

        d_streams = torch.empty_like(s_c)
        d_y = torch.empty_like(y_c)
        if n == 4:
            d_res = torch.empty((b, t, n, n), device=s_c.device, dtype=torch.float32)
            d_post = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
            d_pre = torch.empty((b, t, n), device=s_c.device, dtype=torch.float32)
        else:
            d_res = torch.zeros((b, t, n, n), device=s_c.device, dtype=torch.float32)
            d_post = torch.zeros((b, t, n), device=s_c.device, dtype=torch.float32)
            d_pre = torch.zeros((b, t, n), device=s_c.device, dtype=torch.float32)
        rows, bd = 4, (256 if d >= 256 else 128)
        _sp_mhc_update_read_bwd_kernel[(triton.cdiv(m, rows),)](
            s_c, y_c, res_c, po_c, pr_c, g_s_total, g_u,
            d_streams, d_y, d_res, d_post, d_pre, m,
            N=n, D=d, ROWS=rows, BD=bd, num_warps=4,
        )
        return (
            d_streams,
            d_y,
            d_post.to(ctx.post_dtype),
            d_res.to(ctx.res_dtype),
            d_pre.to(ctx.pre_dtype),
            d_p2.to(ctx.p2_dtype),
            d_b2.to(ctx.b2_dtype),
            d_g2.to(ctx.g2_dtype),
            None,
            None,
        )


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
