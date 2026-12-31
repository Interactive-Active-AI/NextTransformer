"""MSAR depth read and partial merge without stacking FP32 keys."""

from __future__ import annotations

import weakref
from collections.abc import Sequence

import torch
from torch.autograd.function import once_differentiable

from flash_residuals.utils.precision import HAS_TRITON, is_cuda_bf16

if HAS_TRITON:
    import triton
    import triton.language as tl


def _flat_input(x):
    # Flat-pointer kernels cannot observe lazy sign bits or strides.
    return x.contiguous().resolve_neg()


def _flat_saved(x):
    # Unpack hooks can change strides or alignment. Even a contiguous
    # offset view can change Triton's vectorization and reduction order.
    if x.is_contiguous() and not x.is_neg() and x.data_ptr() % 16 == 0:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def can_use_msar_fast_read_triton(queries: torch.Tensor, sources: Sequence[torch.Tensor]) -> bool:
    """Return whether `queries` and `sources` satisfy the fused MSAR fast-read constraints."""
    if not (HAS_TRITON and len(sources) >= 1 and is_cuda_bf16(sources[0]) and sources[0].ndim == 4):
        return False
    b, t, n, d = sources[0].shape
    if n != 4 or d < 64 or d % 4 != 0 or b * t == 0 or queries.ndim != 3:
        return False
    q, qn, qd = queries.shape
    if q < 1 or q > 8 or qn != 4 or qd != d or queries.dtype not in (torch.float32, torch.bfloat16):
        return False
    dev = sources[0].device
    if dev.index != torch.cuda.current_device() or queries.device != dev:
        return False
    return all(is_cuda_bf16(s) and s.device == dev and s.shape == (b, t, 4, d) for s in sources)


class _QueryGradSlots:
    """Allocate a batch only if every query has a participating consumer.

    Disjoint rows belong to one backward pass on one stream. Keep a weak
    reference so an unused branch or retained graph cannot pin the buffer.
    """

    def __init__(self, count):
        self.count = count
        self.registered = set()
        self.active = None

    def allocate(self, index, like):
        if len(self.registered) != self.count:
            # A partial batch can contain very large broadcast ranges.
            # Allocate only this dense row and retain its ownership marker.
            row = like.new_empty((1, *like.shape))
            row._msar_grad_batch = True
            return row[0]
        key = (torch._C._current_graph_task_id(), torch.cuda.current_stream(like.device))
        active = self.active
        if active is not None and active[0][0] == key[0]:
            # A different stream must not share this allocation. Fall back
            # to a single row to keep temporary storage bounded.
            if active[0][1] != key[1]:
                return torch.empty_like(like)
            _, ref, used = active
            batch = ref()
            if batch is not None:
                if index in used or batch.shape[1:] != like.shape or batch.dtype != like.dtype:
                    return torch.empty_like(like)
                used.add(index)
                return batch[index]

        batch = like.new_empty((self.count, *like.shape))
        batch._msar_grad_batch = True
        self.active = (key, weakref.ref(batch), {index})
        return batch[index]


def _reserve_query_grad(tensor):
    slot = getattr(tensor, "_msar_slot", None)
    if slot is not None:
        slots, index = slot
        slots.registered.add(index)
    return slot


def _query_grad(slot, like):
    if slot is None:
        return torch.empty_like(like)
    slots, index = slot
    return slots.allocate(index, like)


_row_launchers = {}


def _launch_rows(kernel, grid, *args, **options):
    """Reuse the compiled launcher across layers of a depth group.

    Arguments are positional, including constexpr values and any defaults.
    Keep only static metadata in the key. The runner takes the current
    stream and the actual pointers anew on every invocation.
    """
    if (torch.version.cuda is None or torch.compiler.is_compiling()
            or len(args) != len(getattr(kernel, "arg_names", ()))
            or getattr(kernel, "pre_run_hooks", ())):
        return kernel[grid](*args, **options)
    device = torch.cuda.current_device()
    signature = []
    for arg in args:
        if type(arg) is torch.Tensor or type(arg) is torch.nn.Parameter:
            if arg.get_device() != device or arg.data_ptr() % 16:
                return kernel[grid](*args, **options)
            signature.append(arg.dtype)
        elif type(arg) is tuple:
            # History, gradient and carry tuples specialize on each
            # element's dtype and alignment, just like individual inputs.
            dtypes = []
            for tensor in arg:
                if (type(tensor) is not torch.Tensor or tensor.get_device() != device
                        or tensor.data_ptr() % 16):
                    return kernel[grid](*args, **options)
                dtypes.append(tensor.dtype)
            signature.append(tuple(dtypes))
        elif arg is None or type(arg) in (int, float, bool):
            signature.append((type(arg), arg))
        else:
            return kernel[grid](*args, **options)
    key = kernel, device, grid, tuple(signature), tuple(options.items())
    launch = _row_launchers.get(key)
    if launch is None:
        compiled = kernel[grid](*args, **options)
        if compiled is not None and len(_row_launchers) < 256:
            _row_launchers[key] = compiled[grid + (1,) * (3 - len(grid))]
    else:
        launch(*args)


def _read_values(value):
    if not HAS_TRITON:
        return value
    from ._queries import _ValueRow
    return value._read() if type(value) is _ValueRow else value


def _history_prefix(sources):
    """Reuse only identity edges of an earlier read in this depth chain."""
    if len(sources) == 1:
        return sources
    prev = sources[-2].grad_fn._msar_read
    lse = prev() if prev is not None else None
    if lse is None or lse.grad_fn is None:
        return sources
    prefix = lse.grad_fn.metadata.get("_msar_prefix")
    if prefix is None:
        return sources
    aliases, versions = prefix
    if len(aliases) != len(sources) - 1 or not all(
        alias._base is src and src._version == version
        for alias, src, version in zip(aliases, sources, versions)
    ):
        return sources
    # Only chain the reads if the new temporal source already depends on
    # the previous read. Don't couple independent forward/backward calls.
    # Bound the search cost for deep graphs. Missing a link simply leaves
    # accumulation to autograd as for any other set of sources.
    target = aliases[0].grad_fn
    nodes = [sources[-1].grad_fn]
    seen = set(nodes)
    for node in nodes:
        for parent, _ in node.next_functions:
            if parent is target:
                return (*aliases, sources[-1])
            if parent is not None and parent not in seen:
                nodes.append(parent)
                seen.add(parent)
        if len(nodes) > 256:
            break
    return sources


if HAS_TRITON:
    @triton.jit
    def _msar_normalize(LOGITS, WEIGHTS, COEFFS, LSE, N, C: tl.constexpr,
                        BC: tl.constexpr, BLOCK: tl.constexpr):
        q = tl.program_id(1)
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        c = tl.arange(0, BC)
        idx = (q * C + c[:, None]) * N + row[None, :]
        mask = (c[:, None] < C) & (row[None, :] < N)
        z = tl.load(LOGITS + idx, mask, -float("inf"))
        maximum = tl.max(z, 0)
        exp = tl.exp(z - maximum[None, :])
        denom = tl.sum(exp, 0)
        w = exp / denom[None, :]
        tl.store(WEIGHTS + idx, w, mask)
        # Store each token's blend coefficients together so that all source
        # loads for a query can share a cache line in the value kernel.
        blend_idx = (q * N + row[None, :]) * C + c[:, None]
        tl.store(COEFFS + blend_idx, w.to(tl.bfloat16), mask)
        tl.store(LSE + q * N + row, maximum + tl.log(denom), row < N)


    def _normalize_logits(logits, b, t):
        q, c = logits.shape[:2]
        if c > 8:
            maximum = logits.amax(1, keepdim=True)
            exps = (logits - maximum).exp()
            denom = exps.sum(1, keepdim=True)
            weights = (exps / denom).view(q, c, b, t, 4)
            lse = (maximum + denom.log()).squeeze(1).view(q, b, t, 4)
            return weights, weights.bfloat16(), lse

        # Keep FP32 probabilities for the softmax backward and emit rounded
        # coefficients for the BF16 weighted sum from the same registers.
        weights = logits.new_empty((q, c, b, t, 4))
        coeffs = logits.new_empty((q, b, t, 4, c), dtype=torch.bfloat16).movedim(-1, 1)
        lse = logits.new_empty((q, b, t, 4))
        n = b * t * 4
        # With aligned rows, half as many columns keeps the FP32 source
        # reduction split across the same two lanes after the layout change.
        block = 64 if n % 8 == 0 else 128
        _launch_rows(
            _msar_normalize, (triton.cdiv(n, block), q),
            logits, weights, coeffs, lse, n, c, triton.next_power_of_2(c), block, num_warps=1)
        return weights, coeffs, lse


    @triton.jit
    def _score_lanes(x, R: tl.constexpr, L: tl.constexpr):
        even, odd = tl.split(tl.reshape(x, (R, L, 2, 2)))
        x0, x2 = tl.split(even)
        x1, x3 = tl.split(odd)
        return x0, x1, x2, x3


    @triton.jit
    def _msar_logits_fwd_kernel(
        SRC_PTRS, Q_PTR, LOGITS, RSTD,
        M, EPS,
        C: tl.constexpr, Q: tl.constexpr, D: tl.constexpr,
        ROWS: tl.constexpr, BD: tl.constexpr, ALIGNED: tl.constexpr, FULL: tl.constexpr,
        UNROLL: tl.constexpr,
    ):
        """Reuse a float4 of each query across multiple tokens within a warp."""
        tile = tl.program_id(0)
        c = tl.program_id(1)
        n = tile % 4
        rows = tile // 4 * ROWS + tl.arange(0, ROWS)
        live = rows < M
        src_ptr = tl.load(SRC_PTRS + c).to(tl.pointer_type(tl.bfloat16))
        if ALIGNED:
            src_ptr = tl.multiple_of(src_ptr, 8)
        base = (rows * 4 + n).to(tl.int64) * D
        # Four FMAs per lane keep one partial sum per token and query.
        # A warp owns 128 consecutive channels, so no shared reduction is needed.
        L: tl.constexpr = BD // 4
        ss = tl.full((ROWS, L), 0, tl.float32)
        dots = ()
        for i in tl.static_range(Q):
            dots += (tl.full((ROWS, L), 0, tl.float32),)

        # Keep queries in cache over the much larger stream of source activations.
        for start in tl.range(0, D, BD, loop_unroll_factor=UNROLL):
            cols = start + tl.arange(0, BD)
            if FULL:
                raw = tl.load(src_ptr + base[:, None] + cols[None, :], eviction_policy="evict_first")
            else:
                mask = live[:, None] & (cols < D)[None, :]
                raw = tl.load(src_ptr + base[:, None] + cols[None, :], mask, 0.)
            v = _score_lanes(raw.to(tl.float32), ROWS, L)
            for j in tl.static_range(4):
                ss += v[j] * v[j]
            updated = ()
            for i in tl.static_range(Q):
                q_ptr = Q_PTR + (i * 4 + n) * D + cols
                if FULL:
                    query = tl.load(q_ptr)
                else:
                    query = tl.load(q_ptr, cols < D, 0.)
                xs = _score_lanes(query, 1, L)
                dot = dots[i]
                for j in tl.static_range(4):
                    dot += v[j] * xs[j]
                updated += (dot,)
            dots = updated

        rstd = tl.rsqrt(tl.sum(ss, 1) * (1.0 / D) + EPS)
        idx = (c * M + rows) * 4 + n
        tl.store(RSTD + idx, rstd, live)
        for i in tl.static_range(Q):
            tl.store(LOGITS + i * C * M * 4 + idx, tl.sum(dots[i], 1) * rstd, live)


    @triton.jit
    def _bf16_pair_product(x, y):
        # Round the two products directly to BF16 on sm_90 and widen for
        # accumulation, matching the value-path rounding in both gradients.
        # A BF16 lane occupies the high 16 bits of an FP32 word. Expand
        # the pair here to avoid a redundant byte permutation per product.
        return tl.inline_asm_elementwise(
            """{
                .reg .b32 pair;
                mul.rn.bf16x2 pair, $2, $3;
                shl.b32 $0, pair, 16;
                and.b32 $1, pair, 0xffff0000;
            }""",
            constraints="=r,=r,r,r", dtype=tl.int32, is_pure=True, pack=2,
            args=[x, y],
        ).to(tl.float32, bitcast=True)


    @triton.jit
    def _query_grads(Grad, off, col, M: tl.constexpr, D: tl.constexpr, Q: tl.constexpr,
                     BD: tl.constexpr, SCALARS: tl.constexpr):
        gs = ()
        for q in tl.static_range(Q):
            if (SCALARS >> (4 * q)) & 15:
                # Use the same scalar for every slice expanded from it.
                value = tl.load(Grad[((SCALARS >> (4 * q)) & 15) - 1])
                g = tl.full((BD,), value, tl.bfloat16)
                if D % BD:
                    g = tl.where(col < D, g, 0.).to(tl.bfloat16)
                gs += (g,)
            elif SCALARS:
                gs += (tl.load(Grad[q] + off, col < D, 0.),)
            else:
                gs += (tl.load(Grad + q * M * D + off, col < D, 0.),)
        return gs


    @triton.jit
    def _msar_dw_kernel(
        Sources, Grad, DW, M: tl.constexpr, D: tl.constexpr,
        C: tl.constexpr, Q: tl.constexpr, BD: tl.constexpr, PACKED: tl.constexpr, SCALARS: tl.constexpr,
    ):
        # Split wide rows into warp-local partial sums. Keeping all gradients in
        # registers avoids reloading them after each store to DW.
        row = tl.program_id(0)
        part = tl.program_id(1)
        col = part * BD + tl.arange(0, BD)
        off = row * D + col
        gs = _query_grads(Grad, off, col, M, D, Q, BD, SCALARS)
        # Issue a few independent source loads before writing any partials.
        # This hides latency without keeping the entire history in registers.
        # Three works well for ragged groups and avoids a 4+2 split at C=6.
        GROUP: tl.constexpr = 4 if C % 4 == 0 else 3
        for base in tl.static_range(0, C, GROUP):
            xs = ()
            for j in tl.static_range(GROUP):
                if base + j < C:
                    xs += (tl.load(Sources[base + j] + off, col < D, 0.),)
            for j in tl.static_range(GROUP):
                if base + j < C:
                    x = xs[j]
                    for q in tl.static_range(Q):
                        # Repeated expansions of the same scalar have identical
                        # dot products. Write only their representative row.
                        row_id = (SCALARS >> (4 * q)) & 15
                        if row_id == 0 or row_id == q + 1:
                            if PACKED:
                                prod = _bf16_pair_product(x, gs[q])
                            else:
                                prod = (x.to(tl.float32) * gs[q].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                            out = ((part * Q + q) * C + base + j) * M + row
                            tl.store(DW + out, tl.sum(prod, 0))


    @triton.jit
    def _msar_softmax_bwd_kernel(
        DW, DLSE, W, Logits, Rstd, DL, Mean, Grad, M, D: tl.constexpr,
        C: tl.constexpr, Q: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr, PARTS: tl.constexpr,
        PACKED: tl.constexpr, FULL_ROWS: tl.constexpr, SCALARS: tl.constexpr,
    ):
        row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        c = tl.arange(0, BC)
        off = c[:, None] * M + row[None, :]
        active = tl.full((BLOCK,), True, tl.int1) if FULL_ROWS else row < M
        live = (c[:, None] < C) & active[None, :]
        rstd = tl.load(Rstd + off, live, 0.)
        proj = tl.full((BC, BLOCK), 0, tl.float32)
        for q in tl.static_range(Q):
            i = q * C * M + off
            w = tl.load(W + i, live, 0.)
            dlse = tl.load(DLSE + q * M + row, active, 0.)
            dl = w * dlse[None, :]
            if C > 1:
                if (SCALARS >> (4 * q)) & 15:
                    rep = ((SCALARS >> (4 * q)) & 15) - 1
                    dw_idx = rep * C * M + off
                else:
                    dw_idx = i
                partial = tl.full((BC, BLOCK), 0, tl.float32)
                for part in tl.static_range(PARTS):
                    partial += tl.load(DW + part * Q * C * M + dw_idx, live, 0.)
                dw = partial.to(tl.bfloat16).to(tl.float32)
                dl += w * (dw - tl.sum(w * dw, 0)[None, :])
            # Fold the common RMS scale into both sets of coefficients
            # before the channel-wise key and query gradient calculations.
            if PACKED:
                # Interleave the two coefficients of each query in row-major
                # order. The key path keeps FP32 and the value path uses the
                # same rounded BF16 weight as in the forward pass.
                if (SCALARS >> (4 * q)) & 15:
                    # The BF16 product is uniform across the whole channel
                    # tile. Compute it here once, preserving accumulation order.
                    scalar = tl.load(Grad[q])
                    g = tl.full((BC, BLOCK), scalar, tl.bfloat16)
                    coeff = _bf16_pair_product(w.to(tl.bfloat16), g)
                else:
                    coeff = w.to(tl.bfloat16).to(tl.float32)
                pair = tl.join(coeff, dl * rstd)
                pair = tl.reshape(tl.trans(pair, 1, 0, 2), (BLOCK, 2 * BC))
                k = tl.arange(0, 2 * BC)
                offset = (row * Q + q)[:, None] * (2 * C) + k[None, :]
                tl.store(DL + offset, pair, active[:, None] & (k[None, :] < 2 * C))
            else:
                tl.store(DL + i, dl * rstd, live)
            # <dk, k> = sum_q dlogit_q * <query_q, k>. Reusing the
            # forward scores avoids a second D-wide reduction in RMSNorm.
            proj += tl.load(Logits + i, live, 0.) * dl
        tl.store(Mean + off, (proj * (1.0 / D)) * rstd * rstd, live)


    @triton.jit
    def _warp_coeff(vecs, idx: tl.constexpr):
        # Gather one lane by shuffle. The one-element reduction converts the
        # result to a scalar without redistributing the channel tile.
        return tl.max(tl.gather(vecs[idx // 32], tl.full((1,), idx % 32, tl.int32), axis=0), 0)


    @triton.jit
    def _load_query_tile(DL, Grad, row, col, M: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
                         Q: tl.constexpr, BD: tl.constexpr, PACKED: tl.constexpr, SCALARS: tl.constexpr):
        vecs = ()
        if PACKED:
            # One warp loads all coefficients, then broadcasts them from registers.
            for j in tl.static_range((C * Q * 2 + 31) // 32):
                ids = j * 32 + tl.arange(0, 32)
                vecs += (tl.load(DL + row * C * Q * 2 + ids, ids < C * Q * 2, 0.),)
        gs = _query_grads(Grad, row * D + col, col, M, D, Q, BD, SCALARS)
        return vecs, gs


    @triton.jit
    def _load_source_means(Mean, row, M: tl.constexpr, C: tl.constexpr):
        means = ()
        for c in tl.static_range(C):
            means += (tl.load(Mean + c * M + row),)
        return means


    @triton.jit
    def _msar_dsrc_dq_kernel(
        Sources, Grad, Queries, W, DL, Mean, DSources, DQ, Carry,
        M: tl.constexpr, D: tl.constexpr, C: tl.constexpr, Q: tl.constexpr,
        BD: tl.constexpr, ROWS: tl.constexpr, PACKED: tl.constexpr, SCALARS: tl.constexpr,
        STAGE_MEAN: tl.constexpr = False, GROUP: tl.constexpr = 1,
    ):
        # Neighboring programs process distinct columns of the same token
        # block so that the small arrays of coefficients are hot in cache.
        tile = tl.program_id(1)
        n = tile % 4
        col = tl.program_id(0) * BD + tl.arange(0, BD)
        queries = ()
        acc = ()
        for q in tl.static_range(Q):
            queries += (tl.load(Queries + (q * 4 + n) * D + col, col < D, 0.),)
            acc += (tl.full((BD,), 0, tl.float32),)
        # Iterate tokens within a stream to keep both the queries and their
        # FP32 gradients local until the entire tile is complete.
        if (M // 4) % ROWS == 0:
            count = ROWS
        else:
            count = tl.minimum(ROWS, M // 4 - tile // 4 * ROWS)
        # Prefetch dense gradients only for long, even source groups. Other
        # layouts do better with the shorter live ranges of in-loop loads.
        STAGE: tl.constexpr = ((PACKED and SCALARS == 0) and (C >= 6 and Q >= 6)) and C % 2 == 0
        # On long histories without a pending dense tile, overlap the store
        # with the next source's FMAs. Keep just one BF16 vector live.
        DELAY: tl.constexpr = (PACKED and (C >= 6 and Q >= 6)) and (
            STAGE_MEAN or (Carry is not None and (SCALARS == 0 and not STAGE)))
        first = tile // 4 * ROWS * 4 + n
        # With an early dense gradient the second group has room to stage
        # the next token's first source while finishing this token. Late
        # dense operands have longer live ranges and can cause spills.
        EARLY: tl.constexpr = (SCALARS & 15) == 0 or ((SCALARS >> 4) & 15) == 0
        LOOKAHEAD: tl.constexpr = (GROUP > 1 and C > GROUP) and EARLY
        if LOOKAHEAD:
            next_x = tl.load(Sources[0] + first * D + col, col < D, 0.)
        if STAGE_MEAN:
            next_means = _load_source_means(Mean, first, M, C)
        if STAGE:
            pending = _load_query_tile(DL, Grad, first, col, M, D, C, Q, BD, PACKED, SCALARS)
        for r in tl.range(0, count, num_stages=1):
            row = (tile // 4 * ROWS + r) * 4 + n
            off = row * D + col
            if STAGE_MEAN:
                means = next_means
                next_means = _load_source_means(Mean, tl.minimum(row + 4, M - 1), M, C)
            if STAGE:
                vecs, gs = pending
                # Fetch the next read in this stream while processing this token.
                # Keep the speculative load after the final token in bounds.
                nxt = tl.minimum(row + 4, M - 1)
                pending = _load_query_tile(DL, Grad, nxt, col, M, D, C, Q, BD, PACKED, SCALARS)
            else:
                vecs, gs = _load_query_tile(DL, Grad, row, col, M, D, C, Q, BD, PACKED, SCALARS)
            if PACKED:
                # Prefetch the later depth group's gradients with the matching
                # sources. Their BF16 sum still follows the rounded key/value sum.
                xs = ()
                prior = ()
                for c in tl.static_range(C):
                    if LOOKAHEAD and c == 0:
                        xs += (next_x,)
                    else:
                        xs += (tl.load(Sources[c] + off, col < D, 0.),)
                    if Carry is not None:
                        prior += (tl.load(Carry[c] + off, col < D, 0.),)
            # Interleave independent source paths. Preserve each query's
            # accumulation order across adjacent sources, and vice versa.
            for base in tl.static_range(0, C, GROUP):
                if LOOKAHEAD and base == GROUP:
                    next_off = tl.minimum(row + 4, M - 1) * D + col
                    next_x = tl.load(Sources[0] + next_off, col < D, 0.)
                tile_x = ()
                tile_means = ()
                dvs = ()
                dks = ()
                for j in tl.static_range(GROUP):
                    if PACKED:
                        x = xs[base + j].to(tl.float32)
                    else:
                        x = tl.load(Sources[base + j] + off, col < D, 0.).to(tl.float32)
                    tile_x += (x,)
                    tile_means += (means[base + j] if STAGE_MEAN else tl.load(Mean + (base + j) * M + row),)
                    dvs += (tl.full((BD,), 0, tl.float32),)
                    dks += (tl.full((BD,), 0, tl.float32),)
                updated = ()
                for q in tl.static_range(Q):
                    dq = acc[q]
                    new_dvs = ()
                    new_dks = ()
                    for j in tl.static_range(GROUP):
                        dv = dvs[j]
                        if PACKED:
                            w = _warp_coeff(vecs, 2 * (q * C + base + j))
                            dl = _warp_coeff(vecs, 2 * (q * C + base + j) + 1)
                            if (SCALARS >> (4 * q)) & 15:
                                dv += w
                            else:
                                dv += _bf16_pair_product(gs[q], tl.full((BD,), w, tl.bfloat16))
                        else:
                            i = (q * C + base + j) * M + row
                            w = tl.load(W + i).to(tl.bfloat16).to(tl.float32)
                            dl = tl.load(DL + i)
                            dv += (gs[q].to(tl.float32) * w).to(tl.bfloat16).to(tl.float32)
                        new_dvs += (dv,)
                        new_dks += (dks[j] + queries[q] * dl,)
                        dq += tile_x[j] * dl
                    updated += (dq,)
                    dvs, dks = new_dvs, new_dks
                acc = updated
                for j in tl.static_range(GROUP):
                    dx_key = (dks[j] - tile_x[j] * tile_means[j]).to(tl.bfloat16)
                    dx = dvs[j].to(tl.bfloat16) + dx_key
                    if Carry is not None:
                        if PACKED:
                            dx += prior[base + j]
                        else:
                            dx += tl.load(Carry[base + j] + off, col < D, 0.)
                    if DELAY:
                        if base + j > 0:
                            tl.store(DSources[base + j - 1] + off, previous_dx, col < D)
                        previous_dx = dx
                    else:
                        tl.store(DSources[base + j] + off, dx, col < D)
            if DELAY:
                tl.store(DSources[C - 1] + off, previous_dx, col < D)
        # Store a single FP32 partial for each (token block, query, stream).
        for q in tl.static_range(Q):
            tl.store(DQ + ((tile // 4 * Q + q) * 4 + n) * D + col, acc[q], col < D)


    @triton.jit
    def _msar_pack_ptrs(Sources, Pointers, C: tl.constexpr):
        for i in tl.static_range(C):
            tl.store(Pointers + i, Sources[i].to(tl.int64))


    _ptr_launchers = {}


    def _source_table(sources, aligned):
        # Keep the indirect score loads without allocating pinned memory or
        # enqueueing a host copy. The addresses belong to this graph replay.
        count = len(sources)
        pointers = sources[0].new_empty((count,), dtype=torch.int64)
        if count <= 8 and aligned and torch.version.cuda is not None:
            # Aligned BF16 inputs and a fresh int64 table have one signature
            # per device and source count. Reuse only the compiled launcher.
            key = (pointers.device, count)
            launch = _ptr_launchers.get(key)
            if launch is None:
                kernel = _msar_pack_ptrs[(1,)](sources, pointers, count, num_warps=1)
                if kernel is not None and len(_ptr_launchers) < 64:
                    _ptr_launchers[key] = kernel[(1, 1, 1)]
            else:
                launch(sources, pointers, count)
        else:
            for base in range(0, count, 8):
                group = sources[base:base + 8]
                _msar_pack_ptrs[(1,)](group, pointers[base:], len(group), num_warps=1)
        return pointers


    class _FastMsarScores(torch.autograd.Function):
        """MSAR completed read with joint score and value gradients."""

        @staticmethod
        def forward(ctx, queries, eps: float, chain, *sources):
            q_c = _flat_input(queries.float())
            srcs = sources
            c_cnt = len(srcs)
            b, t, _, d = srcs[0].shape
            m = b * t
            q_cnt = q_c.shape[0]

            logits = torch.empty((q_cnt, c_cnt, m, 4), device=srcs[0].device, dtype=torch.float32)
            rstd = torch.empty((c_cnt, m, 4), device=srcs[0].device, dtype=torch.float32)
            rows, bd = 8, 128
            aligned = all(s.data_ptr() % 16 == 0 for s in srcs)
            src_ptrs = _source_table(srcs, aligned)
            full = m % rows == 0 and d % bd == 0
            # Two channel tiles can overlap for up to six queries on sm_90.
            # Cap the larger accumulator sets at 128 registers to keep sixteen
            # warps resident per SM. Tails use the single-tile loop.
            paired = (full and aligned and d % (2 * bd) == 0 and 5 <= q_cnt <= 6
                      and torch.version.cuda is not None and torch.cuda.get_device_capability(q_c.device)[0] == 9)
            unroll = 2 if paired or (full and q_cnt <= 4) else 1
            options = {"maxnreg": 128} if paired else {}
            _launch_rows(
                _msar_logits_fwd_kernel, (triton.cdiv(m, rows) * 4, c_cnt),
                src_ptrs, q_c, logits, rstd, m, float(eps), c_cnt, q_cnt, d, rows, bd, aligned,
                full, unroll, num_warps=1, num_stages=1, **options,
            )
            ctx.q_dtype = queries.dtype
            if c_cnt == 1:
                # A singleton softmax has unit weight. All query values can
                # share the history storage and the raw scores are the LSE.
                weights = torch.ones_like(logits).view(q_cnt, 1, b, t, 4)
                # This Function owns the backward. Detach the output view so
                # graph replay may refill the source after a completed backward.
                # Saving srcs below still checks mutations before backward.
                values = srcs[0].expand(q_cnt, b, t, 4, d).detach()
                lse = logits.view(q_cnt, b, t, 4)
            else:
                from ._standalone_fused import _values_forward

                weights, coeffs, lse = _normalize_logits(logits, b, t)
                values = _values_forward(coeffs, srcs)

            ctx.save_for_backward(q_c, weights, rstd, logits, *srcs)
            if chain:
                ctx.set_materialize_grads(False)
                return values, lse, *srcs
            return values, lse

        @staticmethod
        @once_differentiable
        def backward(ctx, g_values, g_lse, *carry):
            if g_values is None and g_lse is None:
                return None, None, None, *carry
            q_c, weights, rstd, logits, *srcs = map(_flat_saved, ctx.saved_tensors)
            srcs = tuple(srcs)
            c = len(srcs)
            q, _, d = q_c.shape
            m = srcs[0].numel() // d
            if g_values is None:
                g_values = srcs[0].new_zeros((q, *srcs[0].shape))
            if g_lse is None:
                g_lse = weights.new_zeros((q, *srcs[0].shape[:-1]))
            # Dense rows and scalar copies may be passed directly as a tuple.
            # Hooks and other consumers may already have materialized the stack.
            mixed = getattr(g_values, "_msar_rows", None)
            if mixed is not None and g_values._version == 0:
                scalars, grad = mixed
            else:
                scalars = 0
                grad = g_values.resolve_neg().contiguous()
            bd = min(512, triton.next_power_of_2(d))
            parts = triton.cdiv(d, bd)
            # A one-element softmax is constant, so only LSE contributes to DL.
            dw = None
            packed = False
            if c > 1:
                dw = weights.new_empty((parts, q, c, m))
                packed = torch.version.cuda is not None and torch.cuda.get_device_capability(g_values.device)[0] >= 9
                _launch_rows(
                    _msar_dw_kernel, (m, parts),
                    srcs, grad, dw, m, d, c, q, bd, packed, scalars,
                    num_warps=1, enable_fp_fusion=False,
                )
            # Bound the live source tiles. Use the warp path for whole
            # channel tiles with native sm_90 BF16 pair products.
            warp_coeffs = packed and 3 <= c <= 8 and d % 128 == 0
            dl = weights.new_empty((m, q, 2 * c)) if warp_coeffs else torch.empty_like(weights)
            mean = torch.empty_like(rstd)
            # Keep the coefficient transpose within one warp on full tiles.
            # Eight source lanes (including masked zeros) preserve the order
            # of the FP32 reduction for shorter histories.
            warp_softmax = warp_coeffs and m % 32 == 0
            block, bc = (32, 8) if warp_softmax else (128, triton.next_power_of_2(c))
            _launch_rows(
                _msar_softmax_bwd_kernel, (triton.cdiv(m, block),),
                dw, _flat_input(g_lse), weights, logits, rstd, dl, mean, grad,
                m, d, c, q, bc, block, parts, warp_coeffs, warp_softmax, scalars, num_warps=block // 32,
            )
            del dw
            d_srcs = tuple(torch.empty_like(s) for s in srcs)
            rows, bd = 32, 128 if warp_coeffs else 256
            tiles = triton.cdiv(m // 4, rows)
            partials = q_c.new_empty((tiles, q, 4, d))
            accum = None
            if carry and all(g is not None for g in carry):
                accum = tuple(map(_flat_input, carry))
            # The extra BF16 input can push the unrolled loop above 200
            # registers per thread. Keep room for twelve warps per SM on sm_90.
            options = {}
            stage_mean, group = False, 1
            # With a single dense gradient and the rest broadcast, most BF16
            # products are already in the coefficients. Use the freed registers
            # to stage the next row's FP32 RMS corrections.
            if warp_coeffs and scalars:
                dense = sum(((scalars >> (4 * i)) & 15) == 0 for i in range(q))
                stage_mean = dense == 1
                # Four independent source derivatives fit in 96 registers on
                # sm_90 for a full eight-source history with one dense query
                # gradient. With fewer queries the shorter loop avoids spills.
                if (dense == 1 and accum is None and c == 8 and q == 6 and m % (4 * rows) == 0
                        and torch.cuda.get_device_capability(g_values.device)[0] == 9):
                    group = 4
                    options["maxnreg"] = 96
            if (accum is not None and not warp_coeffs and torch.version.cuda is not None
                    and torch.cuda.get_device_capability(g_values.device)[0] == 9):
                options["maxnreg"] = 168
            _launch_rows(
                _msar_dsrc_dq_kernel, (triton.cdiv(d, bd), 4 * tiles),
                srcs, grad, q_c, weights, dl, mean, d_srcs, partials, accum,
                m, d, c, q, bd, rows, warp_coeffs, scalars, stage_mean, group, num_warps=1, **options,
            )
            if 128 <= tiles <= 512:
                # One warp spans 32 adjacent channels, with four warps
                # sharing the reduction over token blocks in FP32.
                d_q = torch.empty_like(q_c, dtype=ctx.q_dtype)
                _launch_rows(
                    _msar_merge_sum, (triton.cdiv(q_c.numel(), 32),),
                    partials, d_q, tiles, q_c.numel(), triton.next_power_of_2(tiles), 32, num_warps=4,
                )
            else:
                d_q = partials.sum(dim=0)
            if accum is None and carry:
                for dst, src in zip(d_srcs, carry):
                    if src is not None:
                        dst.add_(src)
            return (d_q.to(ctx.q_dtype), None, None, *d_srcs)


    @triton.jit
    def _msar_merge_fwd(Ret, P, Q, Lse, Wp, Rstd, Out, eps,
                        D: tl.constexpr, BD: tl.constexpr):
        # One program owns a token. Keep the partial in registers across all
        # streams, including both its score and its contribution to the blend.
        # Finish with the rows that DepthRead consumes first. Each program
        # owns one token, so reversing the grid preserves both reductions.
        row = (tl.num_programs(0) - 1 - tl.program_id(0)).to(tl.int64)
        d = tl.arange(0, BD)
        mask = d < D
        p = tl.load(P + row * D + d, mask, 0.).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(p * p, 0) * (1. / D) + eps)
        tl.store(Rstd + row, rstd)
        for n in tl.static_range(4):
            idx = row * 4 + n
            q = tl.load(Q + n * D + d, mask, 0.)
            ret = tl.load(Ret + idx * D + d, mask, 0.).to(tl.float32)
            w = tl.sigmoid(tl.sum(p * q, 0) * rstd - tl.load(Lse + idx))
            tl.store(Wp + idx, w)
            tl.store(Out + idx * D + d, (1. - w) * ret + w * p, mask)


    @triton.jit
    def _merge_add(a0, a1, a2, a3, b0, b1, b2, b3):
        return a0 + b0, a1 + b1, a2 + b2, a3 + b3


    @triton.jit
    def _msar_merge_bwd(G, Ret, P, Q, Wp, Rstd, DRet, DP, DLse,
                        D: tl.constexpr, BD: tl.constexpr, Carry=None):
        row = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BD)
        mask = d < D
        p = tl.load(P + row * D + d, mask, 0.).to(tl.float32)
        rstd = tl.load(Rstd + row)
        dp = tl.zeros((BD,), tl.float32)
        # On aligned rows that fit without excessive register pressure,
        # overlap the input loads and reduce the four streams together.
        if D % 512 == 0 and D <= 1536:
            gs = ()
            rs = ()
            ws = ()
            for n in tl.static_range(4):
                idx = row * 4 + n
                ws += (tl.load(Wp + idx),)
                gs += (tl.load(G + idx * D + d, mask, 0.),)
                rs += (tl.load(Ret + idx * D + d, mask, 0.),)
            # Compute all four logit derivatives with one cross-warp reduction.
            terms = ()
            for n in tl.static_range(4):
                g = gs[n].to(tl.float32)
                ret = rs[n].to(tl.float32)
                w = ws[n]
                tl.store(DRet + (row * 4 + n) * D + d, (1. - w) * g, mask)
                dp += w * g
                terms += (g * (p - ret),)
            queries = ()
            for n in tl.static_range(4):
                queries += (tl.load(Q + n * D + d, mask, 0.),)
            dots = tl.reduce(terms, 0, _merge_add)
            dlogits = ()
            for n in tl.static_range(4):
                idx = row * 4 + n
                # Reload the scalar here to keep it out of the reduction.
                w = tl.load(Wp + idx)
                dl = dots[n] * w * (1. - w)
                tl.store(DLse + idx, -dl)
                dlogits += (dl,)

            dk = tl.zeros((BD,), tl.float32)
            for n in tl.static_range(4):
                dk += dlogits[n] * queries[n]
        else:
            dlogits = ()
            for n in tl.static_range(4):
                idx = row * 4 + n
                w = tl.load(Wp + idx)
                g = tl.load(G + idx * D + d, mask, 0.).to(tl.float32)
                ret = tl.load(Ret + idx * D + d, mask, 0.).to(tl.float32)
                tl.store(DRet + idx * D + d, (1. - w) * g, mask)
                dp += w * g
                dlogit = tl.sum(g * (p - ret), 0) * w * (1. - w)
                tl.store(DLse + idx, -dlogit)
                dlogits += (dlogit,)

            # Collect the four scalar score derivatives before loading queries.
            # This shortens the live range of the D-wide key gradient.
            dk = tl.zeros((BD,), tl.float32)
            for n in tl.static_range(4):
                q = tl.load(Q + n * D + d, mask, 0.)
                dk += dlogits[n] * q

        k = p * rstd
        mean = tl.sum(dk * k, 0) * (1. / D)
        grad = dp + rstd * (dk - k * mean)
        if Carry is not None:
            # Match the BF16 store before the ordinary residual gradient add.
            carry = tl.load(Carry + row * D + d, mask, 0.)
            grad = carry + grad.to(tl.bfloat16)
        tl.store(DP + row * D + d, grad, mask)


    @triton.jit
    def _msar_merge_dq(P, Rstd, DLse, Partials, M, D: tl.constexpr,
                       ROWS: tl.constexpr, BD: tl.constexpr):
        # dlogit == -dlse. Reduce a tile of tokens before the final sum over
        # tiles, sharing each normalized partial across all four query gradients.
        pid = tl.program_id(0)
        tile = (pid // tl.cdiv(D, BD)).to(tl.int64)
        rows = tile * ROWS + tl.arange(0, ROWS)
        d = (pid % tl.cdiv(D, BD)) * BD + tl.arange(0, BD)
        live = rows < M
        p = tl.load(P + rows[:, None] * D + d[None, :],
                    live[:, None] & (d[None, :] < D), 0.).to(tl.float32)
        # Load the four adjacent FP32 log-sum-exp gradients of each token as a vector.
        dlse = tl.load(DLse + rows[:, None] * 4 + tl.arange(0, 4)[None, :], live[:, None], 0.)
        even, odd = tl.split(tl.reshape(dlse, (ROWS, 2, 2)))
        d0, d2 = tl.split(even)
        d1, d3 = tl.split(odd)
        scores = (d0, d1, d2, d3)
        k = p * tl.load(Rstd + rows, live, 0.)[:, None]
        for n in tl.static_range(4):
            dl = -scores[n]
            dq = tl.sum(dl[:, None] * k, 0)
            tl.store(Partials + (tile * 4 + n) * D + d, dq, d < D)


    @triton.jit
    def _msar_merge_sum(Partials, DQ, TILES, N: tl.constexpr, BT: tl.constexpr, BN: tl.constexpr):
        # Reduce the partial query gradients in FP32. Narrow column tiles keep
        # enough programs in flight for the four short query vectors.
        col = tl.program_id(0) * BN + tl.arange(0, BN)
        tiles = tl.arange(0, BT)
        mask = (tiles[:, None] < TILES) & (col[None, :] < N)
        values = tl.load(Partials + tiles[:, None] * N + col[None, :], mask, 0.)
        tl.store(DQ + col, tl.sum(values, axis=0), col < N)


    class _RowMergePartial(torch.autograd.Function):
        @staticmethod
        def forward(ctx, retrieved, completed_lse, query, partial, eps, residual):
            ctx.slot = _reserve_query_grad(retrieved)
            saved = retrieved.contiguous()
            ret = _read_values(saved).resolve_neg()
            p = _flat_input(partial)
            q = _flat_input(query.float())
            lse = _flat_input(completed_lse.float())
            b, t, _, d = ret.shape
            m = b * t
            wp = lse.new_empty((m, 4))
            rstd = lse.new_empty(m)
            out = torch.empty_like(ret)
            bd = triton.next_power_of_2(d)
            warps = 2 if bd <= 2048 else 4
            _launch_rows(_msar_merge_fwd, (m,), ret, p, q, lse, wp, rstd, out, eps, d, bd, num_warps=warps)
            ctx.q_dtype = query.dtype
            ctx.lse_dtype = completed_lse.dtype
            ctx.save_for_backward(saved, p, q, wp, rstd)
            if residual:
                # Expose an identity edge for a downstream residual add. The
                # untouched input and any other consumers retain their own edges.
                ctx.set_materialize_grads(False)
                return out, partial
            return out

        @staticmethod
        def backward(ctx, g_out, carry=None):
            if g_out is None:
                return None, None, None, carry, None, None
            saved, p, q, wp, rstd = ctx.saved_tensors
            ret = _flat_saved(_read_values(saved))
            p, q, wp, rstd = map(_flat_saved, (p, q, wp, rstd))
            b, t, _, d = ret.shape
            m = b * t
            dlse = torch.empty_like(wp)
            dret = _query_grad(ctx.slot, ret)
            dp = torch.empty_like(p)
            bd = triton.next_power_of_2(d)
            warps = 2 if bd <= 2048 else 4
            fuse = (type(carry) is torch.Tensor and carry.is_contiguous() and not carry.is_neg()
                    and carry.dtype == p.dtype and not torch.is_grad_enabled())
            _launch_rows(_msar_merge_bwd, (m,), _flat_input(g_out), ret, p, q, wp, rstd,
                         dret, dp, dlse, d, bd, carry if fuse else None, num_warps=warps)
            if carry is not None and not fuse:
                dp = carry + dp
            dq = None
            if ctx.needs_input_grad[2]:
                rows, cols = 32, 64
                tiles = triton.cdiv(m, rows)
                parts = q.new_empty((tiles, 4, d))
                _launch_rows(_msar_merge_dq, (triton.cdiv(d, cols) * tiles,),
                             p, rstd, dlse, parts, m, d, rows, cols, num_warps=1)
                if tiles <= 1024:
                    bt = triton.next_power_of_2(tiles)
                    dq = torch.empty_like(q, dtype=ctx.q_dtype)
                    _launch_rows(_msar_merge_sum, (triton.cdiv(4 * d, 16),),
                                 parts, dq, tiles, 4 * d, bt, 16, num_warps=min(8, max(1, bt // 64)))
                else:
                    dq = parts.sum(0).to(ctx.q_dtype)
            return dret, dlse.view(b, t, 4).to(ctx.lse_dtype), dq, dp, None, None


    @triton.jit
    def _msar_merge_score_fwd_kernel(
        P_PTR, Q_PTR, LSE_PTR, WP_PTR, RSTD_PTR,
        M, EPS, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        ss = tl.zeros((ROWS,), dtype=tl.float32)
        dot0 = tl.zeros((ROWS,), dtype=tl.float32)
        dot1 = tl.zeros((ROWS,), dtype=tl.float32)
        dot2 = tl.zeros((ROWS,), dtype=tl.float32)
        dot3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(p * p, axis=1)
            q0 = tl.load(Q_PTR + 0 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q1 = tl.load(Q_PTR + 1 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q2 = tl.load(Q_PTR + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            q3 = tl.load(Q_PTR + 3 * D + cols, mask=cmask, other=0.0).to(tl.float32)
            dot0 += tl.sum(p * q0[None, :], axis=1)
            dot1 += tl.sum(p * q1[None, :], axis=1)
            dot2 += tl.sum(p * q2[None, :], axis=1)
            dot3 += tl.sum(p * q3[None, :], axis=1)
        rstd = tl.rsqrt(ss * (1.0 / D) + EPS)
        tl.store(RSTD_PTR + rows, rstd, mask=live)
        lse0 = tl.load(LSE_PTR + rows * 4 + 0, mask=live, other=0.0)
        lse1 = tl.load(LSE_PTR + rows * 4 + 1, mask=live, other=0.0)
        lse2 = tl.load(LSE_PTR + rows * 4 + 2, mask=live, other=0.0)
        lse3 = tl.load(LSE_PTR + rows * 4 + 3, mask=live, other=0.0)
        tl.store(WP_PTR + rows * 4 + 0, tl.sigmoid(dot0 * rstd - lse0), mask=live)
        tl.store(WP_PTR + rows * 4 + 1, tl.sigmoid(dot1 * rstd - lse1), mask=live)
        tl.store(WP_PTR + rows * 4 + 2, tl.sigmoid(dot2 * rstd - lse2), mask=live)
        tl.store(WP_PTR + rows * 4 + 3, tl.sigmoid(dot3 * rstd - lse3), mask=live)


    @triton.jit
    def _msar_merge_blend_fwd_kernel(
        RET_PTR, P_PTR, WP_PTR, OUT_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        mask = live[:, None] & (cols < D)[None, :]
        p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for n in tl.static_range(4):
            wp = tl.load(WP_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            off = (rows[:, None] * 4 + n) * D + cols[None, :]
            ret = tl.load(RET_PTR + off, mask=mask, other=0.0).to(tl.float32)
            out = (1.0 - wp) * ret + wp * p
            tl.store(OUT_PTR + off, out.to(tl.bfloat16), mask=mask)


    @triton.jit
    def _msar_merge_bwd_reduce_kernel(
        GO_PTR, RET_PTR, P_PTR, Q_PTR, WP_PTR, RSTD_PTR,
        DPL_PTR, DLSE_PTR, DQ_PTR, MEAN_DKK_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        live = rows < M
        rstd = tl.load(RSTD_PTR + rows, mask=live, other=0.0)
        wp0 = tl.load(WP_PTR + rows * 4 + 0, mask=live, other=0.0)
        wp1 = tl.load(WP_PTR + rows * 4 + 1, mask=live, other=0.0)
        wp2 = tl.load(WP_PTR + rows * 4 + 2, mask=live, other=0.0)
        wp3 = tl.load(WP_PTR + rows * 4 + 3, mask=live, other=0.0)

        dwp0 = tl.zeros((ROWS,), dtype=tl.float32)
        dwp1 = tl.zeros((ROWS,), dtype=tl.float32)
        dwp2 = tl.zeros((ROWS,), dtype=tl.float32)
        dwp3 = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            mask = live[:, None] & (cols < D)[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            off0 = (rows[:, None] * 4 + 0) * D + cols[None, :]
            off1 = (rows[:, None] * 4 + 1) * D + cols[None, :]
            off2 = (rows[:, None] * 4 + 2) * D + cols[None, :]
            off3 = (rows[:, None] * 4 + 3) * D + cols[None, :]
            dwp0 += tl.sum(tl.load(GO_PTR + off0, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off0, mask=mask, other=0.0).to(tl.float32)), axis=1)
            dwp1 += tl.sum(tl.load(GO_PTR + off1, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off1, mask=mask, other=0.0).to(tl.float32)), axis=1)
            dwp2 += tl.sum(tl.load(GO_PTR + off2, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off2, mask=mask, other=0.0).to(tl.float32)), axis=1)
            dwp3 += tl.sum(tl.load(GO_PTR + off3, mask=mask, other=0.0).to(tl.float32) * (p - tl.load(RET_PTR + off3, mask=mask, other=0.0).to(tl.float32)), axis=1)

        dpl0 = dwp0 * wp0 * (1.0 - wp0)
        dpl1 = dwp1 * wp1 * (1.0 - wp1)
        dpl2 = dwp2 * wp2 * (1.0 - wp2)
        dpl3 = dwp3 * wp3 * (1.0 - wp3)
        tl.store(DPL_PTR + rows * 4 + 0, dpl0, mask=live)
        tl.store(DPL_PTR + rows * 4 + 1, dpl1, mask=live)
        tl.store(DPL_PTR + rows * 4 + 2, dpl2, mask=live)
        tl.store(DPL_PTR + rows * 4 + 3, dpl3, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 0, -dpl0, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 1, -dpl1, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 2, -dpl2, mask=live)
        tl.store(DLSE_PTR + rows * 4 + 3, -dpl3, mask=live)

        dot_dkk = tl.zeros((ROWS,), dtype=tl.float32)
        for d0 in range(0, D, BD):
            cols = d0 + tl.arange(0, BD)
            cmask = cols < D
            mask = live[:, None] & cmask[None, :]
            p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            k = p * rstd[:, None]
            q0 = tl.load(Q_PTR + 0 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            q1 = tl.load(Q_PTR + 1 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            q2 = tl.load(Q_PTR + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            q3 = tl.load(Q_PTR + 3 * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            tl.atomic_add(DQ_PTR + 0 * D + cols, tl.sum(dpl0[:, None] * k, axis=0), mask=cmask)
            tl.atomic_add(DQ_PTR + 1 * D + cols, tl.sum(dpl1[:, None] * k, axis=0), mask=cmask)
            tl.atomic_add(DQ_PTR + 2 * D + cols, tl.sum(dpl2[:, None] * k, axis=0), mask=cmask)
            tl.atomic_add(DQ_PTR + 3 * D + cols, tl.sum(dpl3[:, None] * k, axis=0), mask=cmask)
            dk = dpl0[:, None] * q0 + dpl1[:, None] * q1 + dpl2[:, None] * q2 + dpl3[:, None] * q3
            dot_dkk += tl.sum(dk * k, axis=1)
        tl.store(MEAN_DKK_PTR + rows, dot_dkk * (1.0 / D), mask=live)


    @triton.jit
    def _msar_merge_bwd_scatter_kernel(
        GO_PTR, P_PTR, Q_PTR, WP_PTR, RSTD_PTR, DPL_PTR, MEAN_DKK_PTR,
        DRET_PTR, DP_PTR,
        M, D: tl.constexpr, ROWS: tl.constexpr, BD: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)
        rows = pid_m * ROWS + tl.arange(0, ROWS)
        cols = pid_d * BD + tl.arange(0, BD)
        live = rows < M
        cmask = cols < D
        mask = live[:, None] & cmask[None, :]

        p = tl.load(P_PTR + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_PTR + rows, mask=live, other=0.0)[:, None]
        mean_dkk = tl.load(MEAN_DKK_PTR + rows, mask=live, other=0.0)[:, None]
        k = p * rstd

        dk = tl.zeros((ROWS, BD), dtype=tl.float32)
        dp_val = tl.zeros((ROWS, BD), dtype=tl.float32)
        for n in tl.static_range(4):
            wp = tl.load(WP_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            dpl = tl.load(DPL_PTR + rows * 4 + n, mask=live, other=0.0)[:, None]
            qn = tl.load(Q_PTR + n * D + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
            off = (rows[:, None] * 4 + n) * D + cols[None, :]
            g = tl.load(GO_PTR + off, mask=mask, other=0.0).to(tl.float32)
            tl.store(DRET_PTR + off, ((1.0 - wp) * g).to(tl.bfloat16), mask=mask)
            dp_val += wp * g
            dk += dpl * qn
        dp = rstd * (dk - k * mean_dkk) + dp_val
        tl.store(DP_PTR + rows[:, None] * D + cols[None, :], dp.to(tl.bfloat16), mask=mask)


    class _FastMsarMergePartial(torch.autograd.Function):
        """Zero-FP32-copy fused Triton merge_partial: saves only BF16 (ret, partial) + tiny [B,T,4] weights."""

        @staticmethod
        def forward(ctx, retrieved, completed_lse, query, partial, eps: float):
            ret_c = _flat_input(retrieved)
            p_c = _flat_input(partial)
            lse_c = _flat_input(completed_lse.float())
            q_c = _flat_input(query.float())
            b, t, _, d = ret_c.shape
            m = b * t

            wp = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
            rstd = torch.empty(m, device=p_c.device, dtype=torch.float32)
            out = torch.empty_like(ret_c)
            rows, bd = 4, (256 if d >= 256 else 128)
            _msar_merge_score_fwd_kernel[(triton.cdiv(m, rows),)](
                p_c, q_c, lse_c, wp, rstd, m, float(eps),
                D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            _msar_merge_blend_fwd_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
                ret_c, p_c, wp, out, m, D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            ctx.q_dtype = query.dtype
            ctx.lse_dtype = completed_lse.dtype
            ctx.save_for_backward(ret_c, p_c, q_c, wp, rstd)
            return out

        @staticmethod
        def backward(ctx, g_out):
            ret_c, p_c, q_c, wp, rstd = map(_flat_saved, ctx.saved_tensors)
            go_c = _flat_input(g_out)
            b, t, _, d = ret_c.shape
            m = b * t

            dpl = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
            dlse = torch.empty((m, 4), device=p_c.device, dtype=torch.float32)
            dq = torch.zeros_like(q_c)
            mean_dkk = torch.empty(m, device=p_c.device, dtype=torch.float32)
            dret = torch.empty_like(ret_c)
            dp = torch.empty_like(p_c)

            rows, bd = 4, (256 if d >= 256 else 128)
            _msar_merge_bwd_reduce_kernel[(triton.cdiv(m, rows),)](
                go_c, ret_c, p_c, q_c, wp, rstd, dpl, dlse, dq, mean_dkk, m,
                D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            _msar_merge_bwd_scatter_kernel[(triton.cdiv(m, rows), triton.cdiv(d, bd))](
                go_c, p_c, q_c, wp, rstd, dpl, mean_dkk, dret, dp, m,
                D=d, ROWS=rows, BD=bd, num_warps=4,
            )
            return dret, dlse.view(b, t, 4).to(ctx.lse_dtype), dq.to(ctx.q_dtype), dp, None


def completed_read_fused(
    queries: torch.Tensor,
    sources: Sequence[torch.Tensor],
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-saving MSAR completed_read without FP32 history-key stack (`keys` recomputed on-the-fly)."""
    if not can_use_msar_fast_read_triton(queries, sources):
        raise ValueError("fused MSAR completed read requires matching CUDA BF16 [B, T, 4, D] sources and Q=1..8")
    # Both scores and values use flat pointers, including when sources are expanded views.
    sources = tuple(map(_flat_input, sources))
    if (torch.is_grad_enabled() and not torch.compiler.is_compiling()
            and all(hasattr(s.grad_fn, "_msar_read") for s in sources)):
        # Each read forwards zero-copy views of its inputs. With a growing
        # temporal history the gradients of these views are just the source
        # gradients from the next depth group, ready to add in the epilogue.
        inputs = _history_prefix(sources)
        values, lse, *aliases = _FastMsarScores.apply(queries, eps, True, *inputs)
        # Keep aliases on a downstream view node, so serializing the small
        # LSE tensor never serializes the history or creates an autograd cycle.
        lse = lse.view_as(lse)
        lse.grad_fn.metadata["_msar_prefix"] = aliases, tuple(s._version for s in sources)
        # A strong link here would retain the read through its own inputs.
        sources[-1].grad_fn._msar_read = weakref.ref(lse)
        return values, lse
    return _FastMsarScores.apply(queries, eps, False, *sources)


def merge_partial_fused(
    retrieved: torch.Tensor,
    completed_lse: torch.Tensor,
    query: torch.Tensor,
    partial: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused incremental merge of completed MSAR read + live partial sum (zero FP32 [B,T,4,D] copies)."""
    if (
        HAS_TRITON
        and is_cuda_bf16(_read_values(retrieved))
        and is_cuda_bf16(partial)
        and retrieved.ndim == 4
        and retrieved.shape[2] == 4
        and retrieved.numel() > 0
        and retrieved.device.index == torch.cuda.current_device()
        and retrieved.device == partial.device == query.device == completed_lse.device
        and completed_lse.shape == retrieved.shape[:-1]
        and partial.shape == (retrieved.shape[0], retrieved.shape[1], retrieved.shape[3])
        and query.shape == (4, retrieved.shape[3])
    ):
        # Use the tiled implementation for rows too wide to hold in registers.
        args = (retrieved, completed_lse, query, partial, float(eps))
        if retrieved.shape[-1] > 4096:
            return _FastMsarMergePartial.apply(*args)
        if (torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
                and not torch.compiler.is_compiling() and partial.grad_fn is not None
                and partial.is_contiguous() and not partial.is_neg()):
            out, identity = _RowMergePartial.apply(*args, True)
            out._msar_residual = (partial, partial._version, identity)
            return out
        return _RowMergePartial.apply(*args, False)
    pf = partial.float()
    rstd = torch.rsqrt(pf.pow(2).mean(dim=-1, keepdim=True) + eps)
    p_logit = torch.einsum("nd,btd->btn", query.float(), pf * rstd)
    w_p = torch.sigmoid(p_logit - completed_lse.float())
    w_c = 1.0 - w_p
    return (w_c.unsqueeze(-1) * retrieved.float() + w_p.unsqueeze(-1) * pf.unsqueeze(-2)).to(partial.dtype)


__all__ = [
    "can_use_msar_fast_read_triton",
    "completed_read_fused",
    "merge_partial_fused",
]
