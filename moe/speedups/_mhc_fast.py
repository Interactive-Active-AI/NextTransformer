"""Four-stream sm_90 training kernels for Manifold Hyper-Connections (mHC) and stream projections."""

import torch
import triton
import triton.language as tl

from flash_residuals.ops.common._primitives import _bf
from flash_residuals.ops.mhc.fast import _fast_sk_iter_bwd, _fast_sk_iter_fwd, _sk_accumulate


@triton.jit
def _sk_mul(a, b):
    # Preserve the FP32 boundary before unrolling, including subnormals.
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b],
                                     dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mhc_sk_reg_bwd(RAW, RSTD, BIAS, GATES, PRE, POST, RES, GPRE, GPOST, GRES,
                    SCALED, COEFF, DB, DG, SCRATCH, M, INV_K, ROWS: tl.constexpr,
                    ITERS: tl.constexpr, KEEP: tl.constexpr, PARTIALS: tl.constexpr):
    """Four-stream Sinkhorn VJP with one 16-token tile per warp."""
    pid = tl.program_id(0).to(tl.int64)
    local = tl.arange(0, ROWS)
    rows = pid * ROWS + local
    live = rows < M
    r = tl.load(RSTD + rows, live, 0.)
    c = tl.arange(0, 4)
    ij = c[:, None] * 4 + c[None, :]
    mask = live[:, None, None]
    matrix = rows[:, None, None] * 16 + ij[None, :, :]
    logits = rows[:, None, None] * 24 + 8 + ij[None, :, :]
    lr = tl.load(RAW + logits, mask, 0.) * r[:, None, None]
    g2 = tl.load(GATES + 2)
    log2e = tl.full((ROWS, 4, 4), 1.4426950408889634, tl.float32)
    a = _sk_mul(g2 * lr + tl.load(BIAS + 8 + ij)[None, :, :], log2e)

    # Scratch layout [tile, step, column/row, i, token, j]. Adjacent
    # lanes write adjacent FP32 vectors instead of striding by all steps.
    lane = local[:, None, None] * 4 + (c[:, None] * ROWS * 4 + c[None, :])[None, :, :]
    off = pid * ((ITERS - KEEP) * 32 * ROWS) + lane
    for i in range(ITERS - KEEP):
        a, pc, pr = _fast_sk_iter_fwd(a)
        tl.store(SCRATCH + off + (2 * i) * ROWS * 16, pc)
        tl.store(SCRATCH + off + (2 * i + 1) * ROWS * 16, pr)

    # The last two iterations are consumed first. Keep their probabilities
    # in registers while preserving the reduction layout of earlier steps.
    probs = ()
    for step in tl.static_range(KEEP):
        a, pc, pr = _fast_sk_iter_fwd(a)
        probs += ((pc, pr),)
    da = _sk_mul(tl.load(GRES + matrix, mask, 0.), tl.load(RES + matrix, mask, 0.))
    for rev in tl.static_range(KEEP):
        da = _fast_sk_iter_bwd(da, probs[KEEP - 1 - rev][0], probs[KEEP - 1 - rev][1])
    for j in range(ITERS - KEEP):
        i = ITERS - KEEP - 1 - j
        pc = tl.load(SCRATCH + off + (2 * i) * ROWS * 16)
        pr = tl.load(SCRATCH + off + (2 * i + 1) * ROWS * 16)
        da = _fast_sk_iter_bwd(da, pc, pr)
    da = tl.where(mask, da, 0.)
    dlr = da * g2
    tl.store(SCALED + logits, (dlr * r[:, None, None]).to(tl.bfloat16), mask)
    _sk_accumulate(DB, 8 + ij, tl.sum(da, 0), 24, PARTIALS)
    _sk_accumulate(DG, 2, tl.sum(da * lr), 3, PARTIALS)

    # Accumulate the pre, post and residual terms in the original order.
    dots = tl.zeros((ROWS,), tl.float32)
    off = rows[:, None] * 4 + c[None, :]
    for p in tl.static_range(2):
        pos = rows[:, None] * 24 + p * 4 + c[None, :]
        lp = tl.load(RAW + pos, live[:, None], 0.) * r[:, None]
        if p == 0:
            y = tl.load(PRE + off, live[:, None], 0.)
            grad = tl.load(GPRE + off, live[:, None], 0.)
        else:
            y = tl.load(POST + off, live[:, None], 0.) * 0.5
            grad = tl.load(GPOST + off, live[:, None], 0.) * 2.
        du = tl.where(live[:, None], grad * y * (1. - y), 0.)
        dl = du * tl.load(GATES + p)
        tl.store(SCALED + pos, (dl * r[:, None]).to(tl.bfloat16), live[:, None])
        dots += tl.sum(dl * lp, 1)
        _sk_accumulate(DB, p * 4 + c, tl.sum(du, 0), 24, PARTIALS)
        _sk_accumulate(DG, p, tl.sum(du * lp), 3, PARTIALS)
    dots += tl.sum(tl.sum(dlr * lr, 2), 1)
    tl.store(COEFF + rows, (r * r * INV_K) * dots, live)


@triton.jit
def _mhc_gate_dots(X, DH, DM, DP, DR, D: tl.constexpr):
    # One warp owns a whole token, reusing the same four streams for
    # dPre and all four rows of dRes. Keep the 256-column reduction tree.
    row = tl.program_id(0)
    acc = ()
    for i in tl.static_range(20):
        acc += (tl.full((), 0., tl.float32),)
    for k in range(0, D, 256):
        col = k + tl.arange(0, 256)
        x = ()
        for j in tl.static_range(4):
            off = (row * 4 + j) * D + col
            x += (tl.load(X + off, eviction_policy="evict_first").to(tl.float32),)
        part = ()
        for i in tl.static_range(5):
            if i == 0:
                g = tl.load(DH + row * D + col).to(tl.float32)
            else:
                g = tl.load(DM + (row * 4 + i - 1) * D + col).to(tl.float32)
            for j in tl.static_range(4):
                part += (acc[i * 4 + j] + tl.sum(g * x[j], 0),)
        acc = part
    for j in tl.static_range(4):
        tl.store(DP + row * 4 + j, acc[j])
    for i in tl.static_range(16):
        tl.store(DR + row * 16 + i, acc[4 + i])


@triton.jit
def _mhc_pair_bwd(X, DH, DM, Pre, Res, Grad, W, Coeff, DX, DW, M,
                  D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr, EARLY: tl.constexpr):
    # Two input streams share the four output gradients of the deferred
    # write. Keeping just two weight tiles live reduces register pressure.
    tile = tl.program_id(0)
    s = (tile % 2) * 2
    cols = (tile // 2) * BD + tl.arange(0, BD)
    channels = tl.arange(0, 32)
    start = tl.program_id(1) * BM
    params = (s * D + cols[:, None]) * 24 + channels[None, :]
    valid = (cols < D)[:, None] & (channels < 24)[None, :]
    w0 = tl.load(W + params, valid, 0.)
    w1 = tl.load(W + params + D * 24, valid, 0.)
    rows = start + tl.arange(0, BM)
    live = rows < M
    mask = live[:, None] & (cols < D)[None, :]
    off = rows[:, None] * (4 * D) + cols[None, :]
    dh = tl.load(DH + rows[:, None] * D + cols[None, :], mask, 0.).to(tl.float32)
    g = tl.load(Grad + rows[:, None] * 24 + channels[None, :],
                live[:, None] & (channels < 24)[None, :], 0.)
    coeff = tl.load(Coeff + rows, live, 0.)[:, None]
    x0 = tl.load(X + off + s * D, mask, 0.)
    x1 = tl.load(X + off + (s + 1) * D, mask, 0.)
    # Issue independent FP32 reductions before mixing the four streams.
    # The global atomics can overlap the rest of the input gradient.
    dw0 = tl.dot(tl.trans(x0), g)
    if EARLY:
        tl.atomic_add(DW + params, dw0, valid, sem="relaxed")
    dw1 = tl.dot(tl.trans(x1), g)
    if EARLY:
        tl.atomic_add(DW + params + D * 24, dw1, valid, sem="relaxed")
    v0 = -coeff * x0.to(tl.float32)
    v1 = -coeff * x1.to(tl.float32)
    v0 += tl.load(Pre + rows * 4 + s, live, 0.)[:, None] * dh
    v1 += tl.load(Pre + rows * 4 + s + 1, live, 0.)[:, None] * dh
    for i in tl.static_range(4):
        gm = tl.load(DM + off + i * D, mask, 0.).to(tl.float32)
        v0 += tl.load(Res + rows * 16 + i * 4 + s, live, 0.)[:, None] * gm
        v1 += tl.load(Res + rows * 16 + i * 4 + s + 1, live, 0.)[:, None] * gm
    tl.store(DX + off + s * D, tl.dot(g, tl.trans(w0)) + v0, mask)
    tl.store(DX + off + (s + 1) * D, tl.dot(g, tl.trans(w1)) + v1, mask)
    if not EARLY:
        tl.atomic_add(DW + params, dw0, valid, sem="relaxed")
        tl.atomic_add(DW + params + D * 24, dw1, valid, sem="relaxed")


@triton.jit
def _mhc_write_tiles(X, RES, OUT, POST, Y, D: tl.constexpr, BD: tl.constexpr):
    # Keep adjacent tiles of the same token together so they reuse its
    # small residual matrix and post weights. All channel tiles are full.
    pid = tl.program_id(0)
    m = pid // (D // BD)
    col = pid % (D // BD) * BD + tl.arange(0, BD)
    off = m * 4 * D + col
    o = tl.load(OUT + m * D + col).to(tl.float32)
    x0 = tl.load(X + off).to(tl.float32)
    x1 = tl.load(X + off + D).to(tl.float32)
    x2 = tl.load(X + off + 2 * D).to(tl.float32)
    x3 = tl.load(X + off + 3 * D).to(tl.float32)
    for i in tl.static_range(4):
        r = RES + m * 16 + i * 4
        r0 = _bf(tl.load(r))
        r1 = _bf(tl.load(r + 1))
        r2 = _bf(tl.load(r + 2))
        r3 = _bf(tl.load(r + 3))
        w = _bf(tl.load(POST + m * 4 + i))
        # Round the two branches separately before the BF16 output store.
        mixed = r0 * x0 + r1 * x1 + r2 * x2 + r3 * x3
        tl.store(Y + off + i * D, _bf(mixed) + _bf(w * o))


@triton.jit
def _mhc_post_grad(G, O, W, DO, DW, D: tl.constexpr):
    # One warp owns a token. Round both write products to BF16 before
    # accumulating the four streams and the post-weight gradients in FP32.
    row = tl.program_id(0) + tl.arange(0, 1)
    weights = ()
    for i in tl.static_range(4):
        weights += (tl.load(W + row * 4 + i).to(tl.bfloat16)[:, None],)
    dots = ()
    for j in tl.static_range(D // 256):
        col = j * 256 + tl.arange(0, 256)
        off = row[:, None] * D + col[None, :]
        o = tl.load(O + off)
        terms = ()
        for i in tl.static_range(4):
            g = tl.load(G + (row[:, None] * 4 + i) * D + col[None, :])
            terms += ((g * weights[i]).to(tl.float32),)
            dots += (tl.sum((g * o).to(tl.float32), axis=1),)
        tl.store(DO + off, terms[0] + terms[1] + terms[2] + terms[3])

    # Recreate each two-warp sum before moving to the next 512 channels.
    # An unpaired final warp was previously added to a zero-padded warp.
    for i in tl.static_range(4):
        total = tl.full((1,), 0., tl.float32)
        for j in tl.static_range(0, D // 256, 2):
            if j + 1 < D // 256:
                total += dots[4 * j + i] + dots[4 * (j + 1) + i]
            else:
                total += dots[4 * j + i] + 0.
        tl.store(DW + row * 4 + i, _bf(total))


class _FourStreamWrite(torch.autograd.Function):
    """Pair a deferred stream write with the ordered post-weight reduction."""

    @staticmethod
    def forward(ctx, alias, res, out, post):
        from flash_residuals.ops.mhc import fast

        b, t, _, d = alias.shape
        m = b * t
        y = torch.empty_like(alias)
        out = out.contiguous()
        if (d % 256 == 0 and alias.numel() < 2**31 and res.dtype == torch.float32
                and alias.is_contiguous() and torch.cuda.get_device_capability(alias.device) == (9, 0)):
            _mhc_write_tiles[(m * (d // 256),)](alias, res, out, post, y, d, 256, num_warps=2)
        else:
            fast._mhc_mix_write_fwd_kernel[(triton.cdiv(m, 4), triton.cdiv(d, 256))](
                alias, res, out, post, y, m, N=4, D=d, ROWS=4, BD=256, num_warps=4,
            )
        ctx.save_for_backward(out, post)
        return y

    @staticmethod
    def backward(ctx, dy):
        from flash_residuals.ops.mhc import fast

        out, post = ctx.saved_tensors
        b, t, _, d = dy.shape
        dy = dy.contiguous()
        dout, dpost = torch.empty_like(out), torch.empty_like(post)
        # Keep the masked kernel for partial tiles, unaligned inputs and
        # widths where unrolling a whole token would raise register pressure.
        if (d % 256 == 0 and d <= 1536 and dy.numel() < 2**31
                and dy.data_ptr() % 16 == out.data_ptr() % 16 == 0
                and torch.cuda.get_device_capability(dy.device) == (9, 0)):
            from moe.speedups._state import _count
            _count("mhc.post_grad")
            _mhc_post_grad[(b * t,)](dy, out, post, dout, dpost, d, num_warps=1, maxnreg=64)
        else:
            fast._fast_hc_write_bwd_kernel[(b * t,)](
                dy, out, post, dout, dpost, b * t, N=4, D=d, ROWS=1, BD=512,
                NEED_OUT=True, NEED_W=True, num_warps=2,
            )
        # Only the private alias passes the output gradient untransformed.
        # Its paired read differentiates the stream mixing and residual map.
        return dy, None, dout, dpost


def mhc_training_write(state, output, post):
    from flash_residuals.ops.mhc import fast, mhc_mix_write

    x, res = state
    if (isinstance(state, fast._DeferredState) and x.shape[2] == 4
            and x.shape[0] * x.shape[1] >= 4096 and x.shape[3] >= 512
            and post.dtype == torch.float32 and post.is_contiguous() and res.is_contiguous()
            and fast.can_use_mhc_write_fast_triton(x, output, post, res)):
        return _FourStreamWrite.apply(state._alias, res, output, post)
    return mhc_mix_write(state, output, post)


# These specializations are only for the research mHC path. Keep both
# forward implementations, including their separate learned/parameterless
# normalization boundaries and the private deferred-write autograd edge.
class _FourStreamRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        from flash_residuals.ops.mhc import fast

        ctx.reader = fast.FastMhcReadPre
        return ctx.reader.forward(ctx, streams, projection, bias, gates, iterations)

    @staticmethod
    def backward(ctx, dh, dm, dr, dp):
        # Partial gradients or an ordinary (non-deferred) consumer of H_res
        # need the general backward, which also handles frozen parameters.
        if dh is None or dm is None or dp is None or dr is not None or not all(ctx.needs_input_grad[:4]):
            return ctx.reader.backward(ctx, dh, dm, dr, dp)

        return _FourStreamRead.deferred_backward(ctx, dh, dm, dp, ctx.saved_tensors)

    @staticmethod
    def deferred_backward(ctx, dh, dm, dp, state):
        """Common VJP after the paired write passed its gradient through the private alias."""
        from flash_residuals.ops.mhc import fast

        x, w, bias, gates, rstd, raw, pre, post, res, *norm = state
        b, t, _, d = x.shape
        m, k = b * t, 4 * d
        dh, dm = dh.contiguous(), dm.contiguous()
        dx = torch.empty_like(x)
        dpre, dres = torch.empty_like(pre), torch.empty_like(res)
        if norm:
            # One warp owns a token. Keep the 256-wide reductions and the
            # two independent BF16 roundings of the normalized read.
            fast._mhc_bwd_k1_rmsnorm_dpre_dres_dstreams_mix[(m,)](
                x, dh, *norm, dm, pre, res, dx, dpre, dres, m,
                D=d, ROWS=1, BD=256, HAS_H=True, HAS_M=True, num_warps=1,
            )
        elif (d % 256 == 0 and x.numel() < 2**31 and x.is_contiguous()
              and torch.cuda.get_device_capability(x.device) == (9, 0)):
            _mhc_gate_dots[(m,)](x, dh, dm, dpre, dres, d, num_warps=1)
        else:
            fast._mhc_read_mix_bwd_dpre_dres_kernel[(triton.cdiv(m, 4),)](
                x, dh, dm, dpre, dres, m, N=4, D=d, ROWS=4, BD=256,
                HAS_H=True, HAS_M=True, num_warps=4,
            )

        # FP32 Sinkhorn intermediates are local to this backward. Larger
        # per-warp batches reduce the number of independent gate partials.
        blocks = triton.cdiv(m, 16)
        if norm:
            db = bias.new_empty((blocks, 24))
            dg = gates.new_empty((blocks, 3))
        else:
            # The unnormalized reader already accumulates via FP32 atomics.
            # Clear all three gradient buffers with a single launch.
            buf = bias.new_zeros(k * 24 + 27)
            dw, db, dg = buf[:k * 24].view(k, 24), buf[-27:-3], buf[-3:]
        scaled = x.new_empty((m, 24))
        coeff = torch.empty_like(rstd)
        # Round scratch up to complete tiles. Padding is private to a warp.
        keep = 2
        if ctx.iterations > keep:
            scratch = fast._get_sk_scratch(x.device, blocks * 16 * (ctx.iterations - keep) * 32)
            _mhc_sk_reg_bwd[(blocks,)](
                raw, rstd, bias, gates, pre, post, res, dpre, dp.contiguous(), dres,
                scaled, coeff, db, dg, scratch, m, 1.0 / k, 16, ctx.iterations, keep,
                PARTIALS=bool(norm), num_warps=1,
            )
        else:
            scratch = fast._get_sk_scratch(x.device, m * ctx.iterations * 32)
            fast._fast_mhc_gating_sk_bwd_l1[(blocks,)](
                raw, rstd, bias, gates, pre, post, res, dpre, dp.contiguous(), dres,
                scaled, coeff, db, dg, scratch, m, ctx.iterations, 1.0 / k,
                N=4, ROWS=16, HAS_PRE=True, HAS_POST=True, HAS_RES=True, NEED_BIAS=True,
                NEED_GATES=True, NEED_COEFF=True, PARTIALS=bool(norm), num_warps=1,
            )
        if norm:
            chunks = triton.cdiv(m, 64 * 8)
            dw = w.new_empty((chunks, k, 24), dtype=torch.float32)
            fast._mhc_bwd_k3_dx_add_dproj_kernel[(triton.cdiv(k, 128), chunks)](
                x, scaled, w, coeff, dx, dw, m, K=k, C=24, BM=64, BK=128,
                BC=32, CHUNK_M=8, PARTIALS=True, num_warps=4, num_stages=3,
            )
            dw, db, dg = dw.sum(0), db.sum(0), dg.sum(0)
        elif x.numel() < 2**31:
            _mhc_pair_bwd[(2 * triton.cdiv(d, 64), triton.cdiv(m, 64))](
                x, dh, dm, pre, res, scaled, w, coeff, dx, dw, m,
                D=d, BM=64, BD=64, EARLY=torch.cuda.get_device_capability(x.device) == (9, 0),
                num_warps=4, num_stages=1,
            )
        else:
            chunks = triton.cdiv(m, 64 * 8)
            fast._mhc_bwd_dstreams_dproj_fused_kernel[(triton.cdiv(d, 64), chunks)](
                x, dh, dm, pre, res, scaled, w, coeff, dx, dw, m,
                D=d, C=24, BM=64, BD=64, BC=32, CHUNK_M=8, HAS_H=True,
                HAS_M=True, NEED_PROJ=True, num_warps=4, num_stages=2,
            )
        return dx, dw.to(ctx.proj_dtype), db, dg, None


@triton.jit
def _full_stream_projection(X, W, Raw, Rstd, eps, K: tl.constexpr, SCALE: tl.constexpr):
    # Complete rows let the pipeline prefetch X with no predicates.
    # Keep the 128-element RMS reductions in the original K order.
    rows = tl.program_id(0) * 64 + tl.arange(0, 64)
    cols = tl.arange(0, 32)
    acc = tl.zeros((64, 32), tl.float32)
    ssq = tl.zeros((64,), tl.float32)
    for start in range(0, K, 128):
        k = start + tl.arange(0, 128)
        x = tl.load(X + rows[:, None] * K + k[None, :], eviction_policy="evict_first")
        w = tl.load(W + k[:, None] * 24 + cols[None, :], cols[None, :] < 24, 0.)
        xf = x.to(tl.float32)
        ssq += tl.sum(xf * xf, 1)
        acc = tl.dot(x, w.to(tl.bfloat16), acc)
    inv = tl.rsqrt(ssq * (1. / K) + eps)
    tl.store(Rstd + rows, inv)
    if SCALE:
        # MoRE consumes only the normalized FP32 projection.
        acc *= inv[:, None]
    tl.store(Raw + rows[:, None] * 24 + cols[None, :], acc, cols[None, :] < 24)


def _can_pipeline_streams(x):
    m = x.size(0) * x.size(1)
    if (m < 4096 or m % 64 or x.size(2) != 4 or x.size(-1) % 128
            or not 512 <= x.size(-1) <= 2048 or not x.is_contiguous()):
        return False
    props = torch.cuda.get_device_properties(x.device)
    return (props.major, props.minor) == (9, 0) and m // 64 <= props.multi_processor_count


def stream_projection(x, weight, eps, *, scale=False):
    from flash_residuals.ops.mhc.fast import _norm_proj_fwd_1pass_kernel

    k, c = weight.shape
    m = x.numel() // k
    raw = x.new_empty((m, c), dtype=torch.float32)
    rstd = raw.new_empty(m)
    # The four-stream graph has just one 64-token block per SM at 8K.
    # Use the extra shared memory to keep more loads in flight on sm_90.
    pipeline = c in (8, 16, 24) and k == 4 * x.size(-1) and _can_pipeline_streams(x)
    if pipeline and c == 24:
        _full_stream_projection[(m // 64,)](
            x, weight, raw, rstd, eps, k, scale, num_warps=8, num_stages=6,
        )
    else:
        _norm_proj_fwd_1pass_kernel[(triton.cdiv(m, 64),)](
            x, weight, raw, rstd, m, eps, k, c, 64, 128, max(16, triton.next_power_of_2(c)),
            num_warps=8, num_stages=6 if pipeline else 3,
        )
        if scale:
            raw = raw * rstd[:, None]
    return raw, rstd


@triton.jit
def _mhc_gates_fwd(RAW, RSTD, BIAS, GATES, PRE, POST, RES, M, ITERS, B: tl.constexpr):
    """One warp per tile, retaining the two-warp FP32 Sinkhorn sums."""
    rows = tl.program_id(0) * B + tl.arange(0, B)
    r = tl.load(RSTD + rows, rows < M, 0.)
    c = tl.arange(0, 4)
    for p in tl.static_range(2):
        off = rows[:, None] * 24 + p * 4 + c[None, :]
        base = tl.load(RAW + off, rows[:, None] < M, 0.) * r[:, None]
        sig = tl.sigmoid(tl.load(GATES + p) * base + tl.load(BIAS + p * 4 + c)[None, :])
        out = PRE if p == 0 else POST
        tl.store(out + rows[:, None] * 4 + c[None, :], sig * (p + 1), rows[:, None] < M)

    ij = c[:, None] * 4 + c[None, :]
    live = rows[:, None, None] < M
    raw = tl.load(RAW + rows[:, None, None] * 24 + 8 + ij[None, :, :], live, 0.)
    logits = tl.load(GATES + 2) * (raw * r[:, None, None]) + tl.load(BIAS + 8 + ij)[None, :, :]
    a = logits * 1.4426950408889634
    # The original 8-token tile pairs adjacent values before combining
    # the two halves, on both axes. Make that order explicit here since
    # the larger warp-local tile would otherwise pair rows 0 and 2.
    for _ in tl.range(ITERS, loop_unroll_factor=4):
        x = a - tl.max(a, 1, keep_dims=True)
        cols = tl.sum(tl.reshape(tl.math.exp2(x), (B, 2, 2, 4)), 2)
        y = x - tl.math.log2(tl.sum(cols, 1, keep_dims=True))
        z = y - tl.max(y, 2, keep_dims=True)
        pairs = tl.sum(tl.reshape(tl.math.exp2(z), (B, 4, 2, 2)), 3)
        a = z - tl.math.log2(tl.sum(pairs, 2, keep_dims=True))
    tl.store(RES + rows[:, None, None] * 16 + ij[None, :, :], tl.math.exp2(a), live)


def four_stream_maps(streams, weight, bias, gates, iterations):
    from flash_residuals.ops.mhc import fast

    b, t, n, _ = streams.shape
    raw, rstd = stream_projection(streams, weight, fast._F32_EPS)
    pre = raw.new_empty((b, t, n))
    post = torch.empty_like(pre)
    res = raw.new_empty((b, t, n, n))
    m = b * t
    if n == 4 and 4096 <= m < 2**26 and torch.cuda.get_device_capability(streams.device) == (9, 0):
        from moe.speedups._state import _count
        _count("mhc.warp_gates")
        _mhc_gates_fwd[(triton.cdiv(m, 16),)](
            raw, rstd, bias, gates, pre, post, res, m, iterations, 16, num_warps=1,
        )
    else:
        fast._fast_mhc_gating_sk_fwd[(triton.cdiv(m, 8),)](
            raw, rstd, bias, gates, pre, post, res, m, iterations, n, 8, num_warps=2,
        )
    return raw, rstd, pre, post, res


class _FourStreamReadNorm(_FourStreamRead):
    @staticmethod
    def forward(ctx, streams, projection, bias, gates, iterations):
        from flash_residuals.ops.mhc import fast

        ctx.reader = fast.FastMhcReadPreNorm
        if not _can_pipeline_streams(streams):
            return ctx.reader.forward(ctx, streams, projection, bias, gates, iterations)

        b, t, n, d = streams.shape
        raw, rstd, pre, post, res = four_stream_maps(streams, projection, bias, gates, iterations)
        h = streams.new_empty(b, t, d)
        r = torch.empty_like(rstd)
        bd = triton.next_power_of_2(d)
        rows = 1 if bd >= 1024 else 4
        fast._mhc_read_pre_norm_fwd_kernel[(triton.cdiv(b * t, rows), 1)](
            streams, pre, h, r, b * t, fast._F32_EPS, n, d, rows, bd, num_warps=8 if bd >= 1024 else 4,
        )
        ctx.n, ctx.iterations, ctx.proj_dtype = n, iterations, projection.dtype
        ctx.save_for_backward(streams, projection, bias, gates, rstd, raw, pre, post, res, h, r)
        ctx.set_materialize_grads(False)
        return h, streams.view_as(streams), res, post


def mhc_training_read(streams, projection, bias, gates, iterations, *, normalize):
    """Four-stream path after can_use_mhc_fast_triton has accepted the inputs."""
    from flash_residuals.ops.mhc import fast

    args = streams, projection, bias, gates, iterations
    b, t, n, d = streams.shape
    if n != 4 or b * t < 4096 or d < 256 or not torch.is_grad_enabled():
        read = fast.mhc_read_pre_norm_fast if normalize else fast.mhc_read_pre_fast
        return read(*args)
    reader = _FourStreamReadNorm if normalize else _FourStreamRead
    h, alias, res, post = reader.apply(*args)
    return h, fast._DeferredState(streams, res, alias), post
