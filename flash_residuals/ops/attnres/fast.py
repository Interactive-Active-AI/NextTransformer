"""First-order CUDA kernels for raw-value Block AttnRes on a linear sublayer stack.

Each group shares projections of the completed keys. Reads consume these
scores and an optional live partial. Only the final read skips prenorm at
the target width. The exact single-read operator lives in fused.py.
"""
import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flash_residuals.ops.base import add_norm
from flash_residuals.ops.base.fused import _add_rms_fwd
from flash_residuals.ops.common import rms_norm
from flash_residuals.ops.common._primitives import _bf, _block_tree, _dot_lanes, _rms_bwd, _rms_fwd, _shape, _sq_lanes

from .fused import _depth_row_ok, _depth_wsum_bwd, _depth_wsum_fwd


@triton.jit
def _reduce_history(G, W, DL, Q, VB, KB, DV, DK, M, D: tl.constexpr, C: tl.constexpr,
                    N: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr, CARRY: tl.constexpr):
    s = tl.program_id(0) % C
    rows = (tl.program_id(0) // C) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    off = rows[:, None] * D + cols[None, :]
    live = (rows[:, None] < M) & (cols[None, :] < D)
    pv = DV[0]
    pk = DK[0]
    for i in tl.static_range(1, C):
        pv = tl.where(s == i, DV[i], pv)
        pk = tl.where(s == i, DK[i], pk)
    if CARRY:
        a = VB[0]
        b = KB[0]
        for i in tl.static_range(1, C):
            a = tl.where(s == i, VB[i], a)
            b = tl.where(s == i, KB[i], b)
        dv = tl.load(tl.multiple_of(a, 8) + off, live, 0.).to(tl.float32)
        dk = tl.load(tl.multiple_of(b, 8) + off, live, 0.).to(tl.float32)
    else:
        dv = tl.zeros((ROWS, BD), tl.float32)
        dk = tl.zeros((ROWS, BD), tl.float32)
    for i in tl.static_range(N - 1, -1, -1):
        g = tl.load(G[i] + off, live, 0.).to(tl.float32)
        w = tl.load(W[i] + s * M + rows, rows < M, 0.).to(tl.float32)
        dl = tl.load(DL[i] + s * M + rows, rows < M, 0.).to(tl.float32)
        q = tl.load(Q[i] + cols, cols < D, 0.).to(tl.float32)
        dv = _bf(dv + _bf(w[:, None] * g))
        dk = _bf(dk + _bf(dl[:, None] * q[None, :]))
    tl.store(tl.multiple_of(pv, 8) + off, dv, live)
    tl.store(tl.multiple_of(pk, 8) + off, dk, live)


class _History(torch.autograd.Function):
    """Paired with _Read to reduce all consumer gradients together.

    Return aliases for the following group, plus four tensors per consumer.
    The query and scores carry ordinary gradients. The other two expanded
    views carry the factors of dV (dy and weights) without allocating a
    [queries, sources, tokens, width] buffer. Each pair has one private
    consumer. Preserve reverse sublayer order, including the next group.
    """
    @staticmethod
    def forward(ctx, queries, *history):
        x = history[0]
        c = len(history) // 2
        n, d = queries.shape
        m = x.numel() // d
        keys = history[c:]
        ctx.save_for_backward(queries, *keys)
        ctx.set_materialize_grads(False)
        # On SM80 cuBLAS reduces a single column in a different order from
        # the padded GEMM. Match the single-read BF16 scores and dQ while
        # retaining grouped history gradients and fused sublayer reads.
        ctx.single_column = torch.cuda.get_device_capability(x.device) == (8, 0)
        if ctx.single_column:
            scores = x.new_empty((n, c, m))
            columns = queries.unsqueeze(-1).unbind()
            for k, result in zip(keys, scores.transpose(0, 1).unsqueeze(-1).unbind()):
                matrix = k.view(m, d)
                for q, out in zip(columns, result.unbind()):
                    torch.mm(matrix, q, out=out)
        else:
            # Pad the small GEMM dimension to use the aligned BF16 path.
            q = torch.nn.functional.pad(queries.T.contiguous(), (0, 8 - n))
            scores = torch.stack([k.view(m, d) @ q for k in keys])
            scores = scores.permute(2, 0, 1)[:n].contiguous()
        buf = x.new_empty(())
        return (*history, *(v for j in range(n) for v in
                            (queries[j], scores[j], buf.expand_as(x), buf.expand(c, m))))

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        queries, *keys = ctx.saved_tensors
        c = len(keys)
        n, d = queries.shape
        m = keys[0].numel() // d
        dq0, dl, gs, ws = (grads[2*c+i::4] for i in range(4))
        dq = torch.stack([v if v is not None else torch.zeros_like(queries[0]) for v in dq0])
        if any(v is None for v in gs):
            gs = tuple(g if g is not None else torch.zeros_like(keys[0]) for g in gs)
            ws = tuple(w if w is not None else queries.new_zeros((c, m)) for w in ws)
            dl = tuple(t if t is not None else queries.new_zeros((c, m)) for t in dl)
        if ctx.single_column:
            partial = torch.empty_like(dq)
            columns = partial.unsqueeze(-1).unbind()
            ds = [grad.unsqueeze(-1).unbind() for grad in dl]
            for i in reversed(range(c)):
                matrix = keys[i].view(m, d).T
                for grad, out in zip(ds, columns):
                    torch.mm(matrix, grad[i], out=out)
                dq.add_(partial)
        else:
            ds = torch.nn.functional.pad(torch.stack(dl, dim=-1), (0, 8 - n))
            for i in reversed(range(c)):
                dq = dq + (keys[i].view(m, d).T @ ds[i]).T[:n]
        out = tuple(torch.empty_like(keys[0]) for _ in range(2*c))
        _reduce_history[(triton.cdiv(m, 4) * c, triton.cdiv(d, 512))](
            gs, ws, dl, queries.unbind(0), grads[:c], grads[c:2*c], out[:c], out[c:], m, d, c,
            n, 4, 512, grads[0] is not None, num_warps=4)
        return dq, *out


@triton.jit
def _partial_bwd(G, CARRY, X, Q, DL, W, R, DX, KEY, M, D: tl.constexpr, L: tl.constexpr,
                 ROUNDS: tl.constexpr, ROWS: tl.constexpr):
    """Reconstruct both rank-one gradients, then combine in reverse consumer order."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = rows < M
    r = tl.load(R + rows, live, 0.)
    ds = tl.load(DL + rows, live, 0.).to(tl.float32)
    w = tl.load(W + rows, live, 0.).to(tl.float32)
    stats = tl.zeros((ROWS, L), tl.float32)
    for i in tl.static_range(ROUNDS):
        cols = i * 4 * L + tl.arange(0, 4 * L)
        mask = live[:, None] & (cols[None, :] < D)
        off = rows[:, None] * D + cols[None, :]
        k = tl.load(X + off, mask, 0.).to(tl.float32)
        q = tl.load(Q + cols, cols < D, 0.).to(tl.float32)
        dk = _bf(ds[:, None] * q[None, :])
        stats = _dot_lanes(dk, k, tl.broadcast_to(r[:, None], (ROWS, L)), stats, L)
    dot = _block_tree(stats, L)
    scale = tl.div_rn(1., D * 1.) * r
    for i in tl.static_range(ROUNDS):
        cols = i * 4 * L + tl.arange(0, 4 * L)
        mask = live[:, None] & (cols[None, :] < D)
        off = rows[:, None] * D + cols[None, :]
        k = tl.load(X + off, mask, 0.).to(tl.float32)
        q = tl.load(Q + cols, cols < D, 0.).to(tl.float32)
        dk = _bf(ds[:, None] * q[None, :])
        tl.store(KEY + off, k * r[:, None], mask)
        f = D * dk - libdevice.mul_rn(k * r[:, None], tl.broadcast_to(dot[:, None], (ROWS, 4 * L)))
        g = tl.load(G + off, mask, 0.).to(tl.float32)
        dv = _bf(w[:, None] * g)
        if CARRY is not None:
            dv = _bf(dv + tl.load(CARRY + off, mask, 0.).to(tl.float32))
        tl.store(DX + off, dv + _bf(f * scale[:, None]), mask)


@triton.jit
def _mix_norm(V, W, H, R, Y, M, D: tl.constexpr, L: tl.constexpr, ROUNDS: tl.constexpr, ROWS: tl.constexpr, EPS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    values = ()
    stats = tl.zeros((ROWS, L), tl.float32)
    for i in tl.static_range(ROUNDS):
        cols = i * 4 * L + tl.arange(0, 4 * L)
        mask = (rows[:, None] < M) & (cols[None, :] < D)
        offset = rows[:, None] * D + cols[None, :]
        h = tl.zeros((ROWS, 4 * L), tl.float32)
        for j in tl.static_range(len(V)):
            w = tl.load(W + j * M + rows, rows < M, 0.).to(tl.float32)
            x = tl.load(V[j] + offset, mask, 0., eviction_policy="evict_first").to(tl.float32)
            h = _bf(h + _bf(w[:, None] * x))
        tl.store(H + offset, h, mask)
        stats = _sq_lanes(h, stats, L)
        values += (h,)
    r = libdevice.rsqrt(tl.div_rn(_block_tree(stats, L), D * 1.) + EPS)
    tl.store(R + rows, r, rows < M)
    for i in tl.static_range(ROUNDS):
        cols = i * 4 * L + tl.arange(0, 4 * L)
        mask = (rows[:, None] < M) & (cols[None, :] < D)
        tl.store(Y + rows[:, None] * D + cols[None, :], values[i] * r[:, None], mask)


class _Read(torch.autograd.Function):
    @staticmethod
    def forward(ctx, prev, delta, query, scores, grad_y, grad_w, prenorm, *values):
        m = scores.size(1)
        d = query.numel()
        partial = r = None
        ctx.set_materialize_grads(False)
        ctx.has_prev = prev is not None
        if delta is not None:
            lanes, rounds = _shape(d)
            key = torch.empty_like(delta)
            r = query.new_empty(m, dtype=torch.float32)
            opts = dict(N=d, L=lanes, ROUNDS=rounds, ROWS=2, num_warps=4)
            grid = (triton.cdiv(m, 2),)
            if prev is None:
                partial = delta
                _rms_fwd[grid](delta, key, r, m, torch.finfo(torch.float32).eps, **opts)
            else:
                partial = torch.empty_like(delta)
                _add_rms_fwd[grid](prev, delta, partial, key, r, m, torch.finfo(torch.float32).eps, **opts)
            partial_score = key.view(m, d) @ query[:, None]
            scores = torch.cat((scores, partial_score.T))
            values = (*values, partial)
        p = scores.float().softmax(0)
        w = p.bfloat16()
        out = torch.empty_like(values[0])
        raw = inv = None
        if prenorm:
            raw = torch.empty_like(out)
            inv = query.new_empty(m, dtype=torch.float32)
            lanes, rounds = _shape(d)
            _mix_norm[(m,)](values, w, raw, inv, out, m, d, lanes, rounds, 1,
                            torch.finfo(torch.float32).eps, num_warps=4)
        else:
            _depth_wsum_fwd[(triton.cdiv(m, 2), triton.cdiv(d, 512))](
                values, w, out, m, len(values), d, 2, 512, num_warps=4)
        ctx.save_for_backward(query, r, p, w, raw, inv, *values)
        return out, partial

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, carry):
        query, r, p, w, raw, inv, *values = ctx.saved_tensors
        s, m = w.shape
        d = query.numel()
        c = s - int(r is not None)
        if dy is None:
            return carry if ctx.has_prev else None, carry, *([None] * (c + 5))
        dy = dy.contiguous()
        if raw is not None:
            grad = torch.empty_like(dy)
            lanes, rounds = _shape(d)
            _rms_bwd[(triton.cdiv(m, 2),)](dy, raw, inv, grad, m, d, lanes, rounds, 2, num_warps=4)
            dy = grad
        dw = torch.empty_like(w)
        _depth_wsum_bwd[(m * s,)](
            dy, tuple(values), w, None, dw, m, s, d, 1, num_warps=1)
        dl = torch._softmax_backward_data(dw.float(), p, 0, torch.float32).bfloat16()
        dv = dq = None
        if r is not None:
            # Reconstruct the normalized key while loading the partial for its RMS gradient.
            key = torch.empty_like(dy)
            dv = torch.empty_like(dy)
            lanes, rounds = _shape(d)
            _partial_bwd[(m,)](
                dy, carry.contiguous() if carry is not None else None, values[-1], query,
                dl[c], w[c], r, dv, key, m, d, lanes, rounds, 1, num_warps=4)
            dq = (key.view(m, d).T @ dl[c].view(m, 1)).view(d)
        return dv if ctx.has_prev else None, dv, dq, dl[:c], dy, w[:c], None, *([None] * c)


def apply_groups(x, layers, reads, sublayer):
    """Run classic raw-value Block AttnRes, with three layers per group.

    The first attention sees the embedding. The last read consumes the last
    group sum as its live partial. Use only with linear stacks of sublayers
    returning contiguous BF16 deltas matching x. The callback must apply
    prenorm only if the prenormed flag is false. The public single-read
    operator remains available for graphs exposing intermediate reads.
    """
    if (not _depth_row_ok(x) or not x.numel() or x.numel() >= (1 << 30)
            or x.device.index != torch.cuda.current_device() or layers < 1 or len(reads) != 2 * layers + 1):
        raise ValueError("expected contiguous CUDA BF16 inputs and one query per sublayer plus readout")
    if any(r.query.shape != (x.size(-1),) or r.query.device != x.device for r in reads):
        raise ValueError("all queries must have shape [D] on the input device")
    history = (x, rms_norm(x, fused=True))
    for start in range(0, 2 * layers, 6):
        stop = min(start + 6, 2 * layers)
        final = stop == 2 * layers
        count = stop - start + int(final)
        qs = torch.stack([reads[i].query for i in range(start, start + count)]).bfloat16()
        c = len(history) // 2
        group = _History.apply(qs, *history)
        history = group[:2*c]
        partial = y = None
        for j in range(count):
            i = 2*c + 4*j
            # Bound unrolling of the combined value and RMS kernel.
            prenorm = start + j < 2 * layers and x.size(-1) <= 2048 and c <= 8
            h, partial = _Read.apply(partial, y, *group[i:i+4], prenorm, *history[:c])
            if start + j == 2 * layers:
                return h
            y = sublayer(h, start + j, prenormed=prenorm)
            if y.shape != x.shape or y.device != x.device or not _depth_row_ok(y):
                raise ValueError("expected contiguous BF16 sublayer output matching the input")
        partial, key = add_norm(partial, y, fused=True)
        history = (*history[:c], partial, *history[c:], key)
