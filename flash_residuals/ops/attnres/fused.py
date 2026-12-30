"""Bit-exact fused Triton kernels for Attention Residuals (`depth_attention`).

Extracted from `nexttransformer/runtime/speedups/kernels.py` (PR #103, commits 616a659 and fd11e4b):
- `DepthWeights`: fused depth logits, softmax weights, reverse-order `dq`, and outer-product `dk`
- `DepthMix`: fused depth weighted sum and exact ATen vec4 `dv`/`dw` backward
"""
import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf, _mul_rz, _ptr_tensor, _quad
from flash_residuals.utils.precision import MAX_DEPTH_ROW, is_cuda_bf16


_DKEY_CANON0 = {}



def _dkey_canon0(m, d, device):
    """Probe once per (M, D, device) whether cuBLAS K=1 outer product canonicalizes FP32 -0.0 to +0.0.

    TensorCore mma.sync kernels accumulate against +0.0 with round-toward-zero subnormal truncation
    (turning (-0.0) and |dl*q| < 2^-149 into +0.0), while SIMT kernels preserve IEEE -0.0.
    """
    key = (m, d, device)
    res = _DKEY_CANON0.get(key)
    if res is None:
        a = torch.zeros((m, 1), device=device, dtype=torch.bfloat16)
        b = torch.full((d, 1), -1., device=device, dtype=torch.bfloat16)
        res = int((a @ b.T)[0, 0].view(torch.int16).item()) == 0
        _DKEY_CANON0[key] = res
    return res




@triton.jit
def _depth_wsum_fwd(V_PTRS, W, OUT, M, S, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr):
    """Weighted sum of S BF16 sources in exact eager multiply-add order, reading each source once."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m*ROWS+tl.arange(0, ROWS)
    cols = pid_d*BD+tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    off = rows[:, None]*D+cols[None, :]

    if isinstance(V_PTRS, tl.tuple):
        p0 = V_PTRS[0]
    else:
        p0 = tl.load(V_PTRS).to(tl.pointer_type(tl.bfloat16))
    w0 = tl.load(W+rows, mask=live, other=0.).to(tl.float32)
    v0 = tl.load(p0+off, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
    acc = _bf(w0[:, None]*v0)
    if isinstance(V_PTRS, tl.tuple):
        for i in tl.static_range(1, len(V_PTRS)):
            w = tl.load(W+i*M+rows, mask=live, other=0.).to(tl.float32)
            v = tl.load(V_PTRS[i]+off, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
            acc = _bf(acc + _bf(w[:, None]*v))
    else:
        for s in range(1, S):
            ps = tl.load(V_PTRS+s).to(tl.pointer_type(tl.bfloat16))
            ws = tl.load(W+s*M+rows, mask=live, other=0.).to(tl.float32)
            vs = tl.load(ps+off, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
            acc = _bf(acc+_bf(ws[:, None]*vs))
    tl.store(OUT+off, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _depth_wsum_bwd(G, V_PTRS, W, DV_PTRS, DW, M, S, D: tl.constexpr, ROWS: tl.constexpr):
    """Fused dv and dw backward over (row_block, s), swizzled so all S sources share G in L2.

    dw reproduces ATen's vectorized BF16 sum(-1) order (Reduce.cuh, 128 < D <= 8160, D % 4 == 0,
    M >= 16): 32 lanes with 4 consecutive BF16 elements per round into 4 separate FP32 accumulators,
    combined ((a0+a1)+a2)+a3, then ascending warp shuffle-down offsets 1, 2, 4, 8, 16.
    """
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid//S
    s = pid % S
    rows = pid_m*ROWS+tl.arange(0, ROWS)
    live = rows < M
    ROUNDS: tl.constexpr = (D+127)//128

    # A grouped read needs only dw. Its value adjoints are reduced together.
    if isinstance(V_PTRS, tl.tuple):
        vs_ptr = V_PTRS[0]
        for i in tl.static_range(1, len(V_PTRS)):
            vs_ptr = tl.where(s == i, V_PTRS[i], vs_ptr)
        vs_ptr = tl.multiple_of(vs_ptr, 8)
    else:
        vs_ptr = tl.load(V_PTRS+s).to(tl.pointer_type(tl.bfloat16))
    if DV_PTRS is not None:
        dvs_ptr = tl.load(DV_PTRS+s).to(tl.pointer_type(tl.bfloat16))
        ws = tl.load(W+s*M+rows, mask=live, other=0.).to(tl.float32)

    acc0 = tl.zeros((ROWS, 32), tl.float32)
    acc1 = tl.zeros((ROWS, 32), tl.float32)
    acc2 = tl.zeros((ROWS, 32), tl.float32)
    acc3 = tl.zeros((ROWS, 32), tl.float32)
    for c in tl.static_range(ROUNDS):
        cols = c*128+tl.arange(0, 128)
        mask = live[:, None] & (cols < D)[None, :]
        off = rows[:, None]*D+cols[None, :]
        g = tl.load(G+off, mask=mask, other=0., eviction_policy="evict_last").to(tl.float32)
        v = tl.load(vs_ptr+off, mask=mask, other=0., eviction_policy="evict_first").to(tl.float32)
        if DV_PTRS is not None:
            tl.store(dvs_ptr+off, (g*ws[:, None]).to(tl.bfloat16), mask=mask)
        k0, k1, k2, k3 = _quad(_bf(g*v), 32)
        acc0 += k0; acc1 += k1; acc2 += k2; acc3 += k3
    t = ((acc0+acc1)+acc2)+acc3
    t = tl.sum(tl.reshape(t, (ROWS, 16, 2)), axis=2)
    t = tl.sum(tl.reshape(t, (ROWS, 8, 2)), axis=2)
    t = tl.sum(tl.reshape(t, (ROWS, 4, 2)), axis=2)
    t = tl.sum(tl.reshape(t, (ROWS, 2, 2)), axis=2)
    tl.store(DW+s*M+rows, tl.sum(t, axis=1).to(tl.bfloat16), mask=live)


@triton.jit
def _depth_dkey_single(DL, Q, DK_OUT, M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, CANON0: tl.constexpr):
    """Outer product dkey[m, d] = dl[m] * q[d] for one key, matching cuBLAS K=1 GEMM bit for bit."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m*ROWS+tl.arange(0, ROWS)
    cols = pid_d*BD+tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    off = rows[:, None]*D+cols[None, :]
    q = tl.load(Q+cols, mask=cols < D, other=0.).to(tl.float32)
    dl = tl.load(DL+rows, mask=live, other=0.).to(tl.float32)
    if CANON0:
        p = _mul_rz(tl.broadcast_to(dl[:, None], (ROWS, BD)), tl.broadcast_to(q[None, :], (ROWS, BD)))
        p = tl.where(p == 0., 0., p)
    else:
        p = dl[:, None]*q[None, :]
    tl.store(DK_OUT+off, p.to(tl.bfloat16), mask=mask)


@triton.jit
def _depth_dkey_bwd(DL, Q, DK_PTRS, M, S, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, CANON0: tl.constexpr):
    """Outer product dkey[s][m, d] = dl[s, m] * q[d] across S keys, reusing Q in registers."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_d = tl.program_id(1).to(tl.int64)
    rows = pid_m*ROWS+tl.arange(0, ROWS)
    cols = pid_d*BD+tl.arange(0, BD)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    off = rows[:, None]*D+cols[None, :]
    q = tl.load(Q+cols, mask=cols < D, other=0.).to(tl.float32)
    for s in range(S):
        dk_ptr = tl.load(DK_PTRS+s).to(tl.pointer_type(tl.bfloat16))
        dl = tl.load(DL+s*M+rows, mask=live, other=0.).to(tl.float32)
        if CANON0:
            p = _mul_rz(tl.broadcast_to(dl[:, None], (ROWS, BD)), tl.broadcast_to(q[None, :], (ROWS, BD)))
            p = tl.where(p == 0., 0., p)
        else:
            p = dl[:, None]*q[None, :]
        tl.store(dk_ptr+off, p.to(tl.bfloat16), mask=mask)


class DepthWeights(torch.autograd.Function):
    """Logits and softmax weights of `depth_attention`: `softmax(stack(key @ q).float(), 0).to(bf16)`.

    Separated from `DepthMix` so backward releases the S source gradients before allocating key gradients.
    """
    @staticmethod
    def forward(ctx, query, *keys):
        s = len(keys); d = keys[0].shape[-1]; m = keys[0].numel()//d; device = keys[0].device
        q_bf = query.to(torch.bfloat16)
        q_col = q_bf[:, None]
        logits_bf = torch.empty((s, m), device=device, dtype=torch.bfloat16)
        for i, k in enumerate(keys): torch.mm(k.view(m, d), q_col, out=logits_bf[i].view(m, 1))
        w_fp32 = logits_bf.float().softmax(0)
        w_bf = w_fp32.to(torch.bfloat16)
        ctx.q_dtype = query.dtype
        ctx.save_for_backward(q_bf, w_fp32, *keys)
        return w_bf

    @staticmethod
    def backward(ctx, dw_bf):
        q_bf, w_fp32, *keys = ctx.saved_tensors
        q_bf = q_bf.contiguous()
        keys = [key.contiguous() for key in keys]
        s = len(keys); d = keys[0].shape[-1]; m = keys[0].numel()//d; device = q_bf.device
        dlogits_bf = torch._softmax_backward_data(dw_bf.contiguous().float(), w_fp32, 0, torch.float32).to(torch.bfloat16)

        # Autograd sums dq across sources in reverse order (S-1 down to 0) in BF16 before casting to query.dtype.
        if ctx.needs_input_grad[0]:
            dq_bf = (keys[s-1].view(m, d).T @ dlogits_bf[s-1].view(m, 1)).squeeze(-1)
            for i in range(s-2, -1, -1):
                dq_bf = dq_bf+(keys[i].view(m, d).T @ dlogits_bf[i].view(m, 1)).squeeze(-1)
            dq = dq_bf.to(ctx.q_dtype)
        else:
            dq = None

        # Autograd owns accumulation across uses, including partial and retained backward passes.
        active = [i for i, needs_grad in enumerate(ctx.needs_input_grad[1:]) if needs_grad]
        dk = [None] * s
        if active:
            buffers = [torch.empty_like(keys[i]) for i in active]
            for i, buffer in zip(active, buffers):
                dk[i] = buffer
            bd = 512 if d >= 512 else 256
            rows = 4
            grid = (triton.cdiv(m, rows), triton.cdiv(d, bd))
            canon0 = _dkey_canon0(m, d, device)
            if len(active) == 1:
                _depth_dkey_single[grid](dlogits_bf[active[0]], q_bf, buffers[0], m, D=d, ROWS=rows,
                                         BD=bd, CANON0=canon0, num_warps=8)
            else:
                dl = dlogits_bf if len(active) == s else dlogits_bf[active].contiguous()
                _depth_dkey_bwd[grid](dl, q_bf, _ptr_tensor(buffers, device), m, len(active), D=d, ROWS=rows,
                                      BD=bd, CANON0=canon0, num_warps=8)
        return (dq, *dk)


class DepthMix(torch.autograd.Function):
    """Weighted sum of BF16 depth sources, fusing forward sum and backward dv + exact ATen vec4 dw."""
    @staticmethod
    def forward(ctx, w_bf, *sources):
        s = len(sources); d = sources[0].shape[-1]; m = sources[0].numel()//d; device = sources[0].device
        out = torch.empty_like(sources[0])
        v_ptrs = _ptr_tensor(sources, device)
        bd = 512 if d >= 512 else 256
        _depth_wsum_fwd[(triton.cdiv(m, 4), triton.cdiv(d, bd))](v_ptrs, w_bf, out, m, s, D=d, ROWS=4, BD=bd,
                                                                 num_warps=4)
        ctx.save_for_backward(w_bf, *sources)
        return out

    @staticmethod
    def backward(ctx, g):
        w_bf, *sources = ctx.saved_tensors
        w_bf = w_bf.contiguous()
        sources = [source.contiguous() for source in sources]
        s = len(sources); d = sources[0].shape[-1]; m = sources[0].numel()//d; device = g.device
        g = g.contiguous()
        # Saved-tensor hooks can restore sources into different storage from forward.
        v_ptrs = _ptr_tensor(sources, device)
        dv = [torch.empty_like(source) for source in sources]
        dw = torch.empty((s, m), device=device, dtype=torch.bfloat16)
        _depth_wsum_bwd[(triton.cdiv(m, 4) * s,)](g, v_ptrs, w_bf, _ptr_tensor(dv, device), dw, m, s,
                                                  D=d, ROWS=4, num_warps=2)
        return (dw if ctx.needs_input_grad[0] else None,
                *(value if needed else None for value, needed in zip(dv, ctx.needs_input_grad[1:])))



def _depth_row_ok(x: torch.Tensor) -> bool:
    if x.ndim < 2:
        return False
    n = x.shape[-1]
    return (
        is_cuda_bf16(x)
        and n % 4 == 0
        and 128 < n <= MAX_DEPTH_ROW
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def can_use_depth_attention_triton(query: torch.Tensor, sources, keys) -> bool:
    s = len(sources)
    if not (
        s > 0
        and len(keys) == s
        and torch.is_grad_enabled()
        and query.is_cuda
        and query.ndim == 1
        and query.dtype in (torch.float32, torch.bfloat16)
        and query.is_contiguous()
        and _depth_row_ok(sources[0])
    ):
        return False
    first = sources[0]
    shape = first.shape
    d = shape[-1]
    m = first.numel() // d
    return (
        d == query.shape[0]
        and m >= 16
        and m * d < (1 << 30)
        and first.device == query.device
        and all(t.device == query.device and t.shape == shape and _depth_row_ok(t) for t in sources[1:])
        and all(t.device == query.device and t.shape == shape and _depth_row_ok(t) for t in keys)
        and len({id(t) for t in sources}) == s
        and len({id(t) for t in keys}) == s
    )


def depth_attention_fused(query: torch.Tensor, sources, keys) -> torch.Tensor:
    """Bit-exact fused `depth_attention` forward/backward."""
    return DepthMix.apply(DepthWeights.apply(query, *keys), *sources)
