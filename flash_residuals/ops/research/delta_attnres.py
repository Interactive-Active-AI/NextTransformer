"""Delta AttnRes (arXiv:2605.18855): fused adjacent state-delta + depth aggregation.

Avoids materializing `[S, B, T, D]` delta tensors (`d_0 = b_0, d_s = b_s - b_{s-1}`) in HBM by
computing adjacent differences on the fly in registers during both forward and backward passes.
"""

from __future__ import annotations

from collections.abc import Sequence
import torch
import torch.nn.functional as F

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16


def delta_attnres_ref(
    query: torch.Tensor,
    states: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference Delta AttnRes: explicit adjacent deltas `d_0 = b_0, d_s = b_s - b_{s-1}` + depth attention."""
    if len(states) == 0:
        raise ValueError("states must be non-empty")
    deltas = [states[0]] + [states[i] - states[i - 1] for i in range(1, len(states))]
    v_stack = torch.stack(deltas, dim=0)  # [S, B, T, D]
    vf = v_stack.float()
    k_stack = (vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(states[0].dtype)
    logits = torch.einsum("d,sbtd->sbt", query.float(), k_stack.float())
    w = F.softmax(logits, dim=0)
    return torch.einsum("sbt,sbtd->btd", w.to(v_stack.dtype), v_stack)


def can_use_delta_attnres_triton(query: torch.Tensor, states: Sequence[torch.Tensor]) -> bool:
    if not (HAS_TRITON and len(states) >= 1 and is_cuda_bf16(states[0]) and states[0].ndim == 3):
        return False
    b, t, d = states[0].shape
    dev = states[0].device
    if d < 16 or d % 4 != 0 or b * t == 0 or dev.index != torch.cuda.current_device():
        return False
    return (
        query.device == dev
        and query.shape == (d,)
        and query.dtype in (torch.float32, torch.bfloat16)
        and all(is_cuda_bf16(s) and s.device == dev and s.shape == (b, t, d) for s in states)
    )


if HAS_TRITON:
    import triton
    import triton.language as tl

    from flash_residuals.ops.common._primitives import _ptr_tensor

    @triton.jit
    def _delta_logits_fwd_kernel(
        ST_PTRS, Q_PTR, LOGITS, RSTD,
        M, EPS, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        cur_ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        prev_ptr = tl.load(ST_PTRS + tl.maximum(s - 1, 0)).to(tl.pointer_type(tl.bfloat16))
        ss = tl.zeros((ROWS,), dtype=tl.float32)
        dot = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + cols[None, :]
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            q = tl.load(Q_PTR + cols, mask=cmask, other=0.0).to(tl.float32)
            ss += tl.sum(delta * delta, axis=1)
            dot += tl.sum(delta * q[None, :], axis=1)
        rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
        tl.store(RSTD + s * M + rows, rstd, mask=live)
        tl.store(LOGITS + s * M + rows, dot * rstd, mask=live)

    @triton.jit
    def _delta_mix_fwd_kernel(
        ST_PTRS, W_PTR, OUT,
        M, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        """Fused telescoping mix: sum_s w_s * (b_s - b_{s-1}) = sum_{s=0}^{S-2} (w_s - w_{s+1}) * b_s + w_{S-1} * b_{S-1}!"""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols < D)[None, :]
        off = rows[:, None] * D + cols[None, :]
        acc = tl.zeros((ROWS, BD), dtype=tl.float32)
        for s in range(S):
            ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
            bs = tl.load(ptr + off, mask=mask, other=0.0).to(tl.float32)
            ws = tl.load(W_PTR + s * M + rows, mask=live, other=0.0)
            w_next = tl.load(W_PTR + (s + 1) * M + rows, mask=live & (s + 1 < S), other=0.0)
            acc += (ws - w_next)[:, None] * bs
        tl.store(OUT + off, acc.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _delta_bwd_dw_kernel(
        ST_PTRS, G_OUT, DW,
        M, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        cur_ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        prev_ptr = tl.load(ST_PTRS + tl.maximum(s - 1, 0)).to(tl.pointer_type(tl.bfloat16))
        acc = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            off = rows[:, None] * D + cols[None, :]
            g = tl.load(G_OUT + off, mask=mask, other=0.0).to(tl.float32)
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            acc += tl.sum(g * delta, axis=1)
        tl.store(DW + s * M + rows, acc, mask=live)

    @triton.jit
    def _delta_bwd_ddelta_kernel(
        ST_PTRS, G_OUT, Q_PTR, W_PTR, DLOGITS, RSTD, DDELTA_PTRS, DQ_PTR,
        M, S: tl.constexpr, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        cur_ptr = tl.load(ST_PTRS + s).to(tl.pointer_type(tl.bfloat16))
        prev_ptr = tl.load(ST_PTRS + tl.maximum(s - 1, 0)).to(tl.pointer_type(tl.bfloat16))
        dd_ptr = tl.load(DDELTA_PTRS + s).to(tl.pointer_type(tl.float32))
        rstd = tl.load(RSTD + s * M + rows, mask=live, other=0.0)[:, None]
        dl = tl.load(DLOGITS + s * M + rows, mask=live, other=0.0)[:, None]
        ws = tl.load(W_PTR + s * M + rows, mask=live, other=0.0)[:, None]

        dot_dk_k = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + cols[None, :]
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            k = delta * rstd
            q = tl.load(Q_PTR + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + cols, tl.sum(dl * k, axis=0), mask=cmask)
            dot_dk_k += tl.sum((dl * q) * k, axis=1)
        mean_dk_k = (dot_dk_k * (1.0 / D))[:, None]

        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            off = rows[:, None] * D + cols[None, :]
            cur = tl.load(cur_ptr + off, mask=mask, other=0.0).to(tl.float32)
            if s > 0:
                prev = tl.load(prev_ptr + off, mask=mask, other=0.0).to(tl.float32)
                delta = (cur - prev).to(tl.bfloat16).to(tl.float32)
            else:
                delta = cur
            k = delta * rstd
            q = tl.load(Q_PTR + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            g = tl.load(G_OUT + off, mask=mask, other=0.0).to(tl.float32)
            dd = rstd * (dl * q - k * mean_dk_k) + ws * g
            tl.store(dd_ptr + off, dd, mask=mask)

    class FastDeltaAttnRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, eps: float, *states):
            q_c = query.float().contiguous()
            sts = tuple(s if s.is_contiguous() else s.contiguous() for s in states)
            s_cnt = len(sts)
            b, t, d = sts[0].shape
            m = b * t
            st_ptrs = _ptr_tensor(sts, sts[0].device)
            logits = torch.empty((s_cnt, m), device=sts[0].device, dtype=torch.float32)
            rstd = torch.empty((s_cnt, m), device=sts[0].device, dtype=torch.float32)
            rows, bd = 4, (256 if d >= 256 else 128)
            _delta_logits_fwd_kernel[(triton.cdiv(m, rows), s_cnt)](
                st_ptrs, q_c, logits, rstd, m, float(eps), S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            w = F.softmax(logits, dim=0).contiguous()
            out = torch.empty((b, t, d), device=sts[0].device, dtype=torch.bfloat16)
            _delta_mix_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
                st_ptrs, w, out, m, S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            ctx.q_dtype = query.dtype
            ctx.save_for_backward(q_c, w, rstd, *sts)
            return out

        @staticmethod
        def backward(ctx, g_out):
            q_c, w, rstd, *sts = ctx.saved_tensors
            s_cnt = len(sts)
            b, t, d = sts[0].shape
            m = b * t
            g_c = g_out if g_out.is_contiguous() else g_out.contiguous()
            st_ptrs = _ptr_tensor(sts, sts[0].device)
            dw = torch.empty_like(w)
            rows, bd = 4, (256 if d >= 256 else 128)
            _delta_bwd_dw_kernel[(triton.cdiv(m, rows), s_cnt)](
                st_ptrs, g_c, dw, m, S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            d_logits = (w * (dw - (w * dw).sum(dim=0, keepdim=True))).contiguous()
            d_deltas = tuple(torch.empty((b, t, d), device=sts[0].device, dtype=torch.float32) for _ in range(s_cnt))
            dd_ptrs = _ptr_tensor(d_deltas, sts[0].device)
            d_q = torch.zeros_like(q_c)
            _delta_bwd_ddelta_kernel[(triton.cdiv(m, rows), s_cnt)](
                st_ptrs, g_c, q_c, w, d_logits, rstd, dd_ptrs, d_q, m,
                S=s_cnt, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            # Adjoint of adjacent difference: d_b[s] = d_delta[s] - d_delta[s+1] (last: d_delta[S-1])
            d_states = []
            for s in range(s_cnt):
                if s + 1 < s_cnt:
                    d_states.append((d_deltas[s] - d_deltas[s + 1]).to(sts[s].dtype))
                else:
                    d_states.append(d_deltas[s].to(sts[s].dtype))
            return (d_q.to(ctx.q_dtype), None, *d_states)


def delta_attnres(
    query: torch.Tensor,
    states: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> torch.Tensor:
    ok = can_use_delta_attnres_triton(query, states)
    if fused is True:
        if not ok:
            raise ValueError("fused delta_attnres preconditions not met")
        return FastDeltaAttnRes.apply(query, eps, *states)
    if fused is None and ok:
        return FastDeltaAttnRes.apply(query, eps, *states)
    return delta_attnres_ref(query, states, eps=eps)


__all__ = ["can_use_delta_attnres_triton", "delta_attnres", "delta_attnres_ref"]
