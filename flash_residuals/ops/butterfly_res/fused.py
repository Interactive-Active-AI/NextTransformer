"""Fused Single-Warp Triton Backend for ChronosRes (2D Spacetime Butterfly-Givens SO(8)).

Exact numerical match to the reference PyTorch path, disabled automatically under CPU,
FakeTensor, or TorchDispatchMode FLOP accounting.
"""
from __future__ import annotations

import os
from functools import lru_cache
import torch
from torch.utils._python_dispatch import _len_torch_dispatch_stack

try:
    from torch._subclasses.fake_tensor import FakeTensor
except Exception:
    FakeTensor = ()

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


def can_use_butterfly_triton(x: torch.Tensor) -> bool:
    return (
        HAS_TRITON
        and os.environ.get("BUTTERFLY_TRITON", "1") != "0"
        and x.is_cuda
        and not isinstance(x, FakeTensor)
        and x.ndim == 5
        and _len_torch_dispatch_stack() == 0
        and x.shape[-2] == 8
        and x.shape[-1] in (32, 64, 128)
    )


if HAS_TRITON:
    _CUDA_PTX = tl.constexpr(torch.version.cuda is not None)

    @triton.jit
    def _bf_sum_partials(X, Y, X2, Y2, STRIDE: tl.constexpr, COUNT: tl.constexpr,
                         COLS: tl.constexpr):
        pid = tl.program_id(0)
        if X2 is not None:
            # The two SO8 parameter gradients have identical tile shapes.
            # Select one contiguous partial buffer per warp.
            second = pid >= STRIDE // COLS
            X = tl.where(second, X2, X)
            Y = tl.where(second, Y2, Y)
            pid = tl.where(second, pid - STRIDE // COLS, pid)
        col = pid * COLS + tl.arange(0, COLS)
        # Four accumulators per lane group, four groups per column. Finish
        # in the same order as the FP32 strided sum reduction in ATen.
        offs = tl.arange(0, 4)[:, None] * STRIDE + col[None, :]
        a = tl.full((4, COLS), 0., tl.float32)
        b = tl.full((4, COLS), 0., tl.float32)
        c = tl.full((4, COLS), 0., tl.float32)
        d = tl.full((4, COLS), 0., tl.float32)
        for i in tl.static_range(0, COUNT, 16):
            a += tl.load(X + offs + i * STRIDE)
            b += tl.load(X + offs + (i + 4) * STRIDE)
            c += tl.load(X + offs + (i + 8) * STRIDE)
            d += tl.load(X + offs + (i + 12) * STRIDE)
        pairs = tl.sum(tl.reshape(a + b + c + d, (2, 2, COLS)), axis=0)
        tl.store(Y + col, tl.sum(pairs, axis=0))


# Cache only executable launchers and static arguments. The input and output
# tensors, and the CUDA stream, are supplied afresh on every call.
_launchers = {}


def _launch_1d(kernel, blocks, /, *args, **meta):
    # Triton 3.3's compiled launch API expects all arguments, including
    # constexprs, in declaration order. Other ABIs use standard JIT dispatch.
    if (not triton.__version__.startswith("3.3.") or getattr(kernel, "pre_run_hooks", True)
            or os.environ.get("TRITON_DEBUG", "0") == "1"
            or triton.compiler.CompiledKernel.launch_enter_hook is not None
            or triton.compiler.CompiledKernel.launch_exit_hook is not None):
        return kernel[(blocks, 1, 1)](*args, **meta)

    # These kernels take only tensors, None and scalar values. Match (or
    # refine) CUDA's specialization by device, dtype, pointer alignment, and
    # every scalar and launch option. No tensor storage is kept by the cache.
    device = torch.cuda.current_device()
    signature = []
    launch_args = []
    for a in args:
        if isinstance(a, torch.Tensor):
            # Triton 3.3 accepts device addresses. Reuse the live pointer
            # checked for alignment, keeping args alive through the launch.
            # Leave other devices to Triton's usual pointer validation.
            ptr = a.data_ptr()
            signature.append((a.dtype, ptr % 16))
            launch_args.append(ptr if a.is_cuda and a.get_device() == device else a)
        else:
            signature.append((type(a), a))
            launch_args.append(a)
    key = (kernel, device, blocks, tuple(signature), tuple(meta.items()))
    entry = _launchers.get(key)
    if entry is None:
        compiled = kernel[(blocks, 1, 1)](*args, **meta)
        if compiled is not None:
            suffix = tuple(meta[name] for name in kernel.arg_names[len(args):])
            if len(_launchers) >= 256:
                _launchers.clear()
            # Match CompiledKernel[grid] while retaining the initialized
            # launcher, including its scratch handling. Never cache a stream.
            _launchers[key] = (
                compiled, compiled.run, compiled.function, compiled.packed_metadata,
                triton.runtime.driver.active.get_current_stream, suffix,
            )
        return
    _, run, function, metadata, current_stream, suffix = entry
    run(blocks, 1, 1, current_stream(device), function, metadata, None, None, None, *launch_args, *suffix)


def _sum_partials(x, other=None):
    count, cols = x.shape[0], x.stride(0)
    if count not in (64, 128, 256) or cols % 16 or not x.is_contiguous() or x.numel() >= 2**31:
        return x.sum(dim=0) if other is None else (x.sum(dim=0), other.sum(dim=0))
    y = x.new_empty(x.shape[1:])
    y2 = torch.empty_like(y) if other is not None else None
    blocks = (cols // 16) * (1 if other is None else 2)
    _launch_1d(_bf_sum_partials, blocks, x, y, other, y2, cols, count, 16, num_warps=1)
    return y if other is None else (y, y2)


def _pick_bwd_chunk(bt: int) -> tuple[int, int]:
    chunk_t = 64 if bt >= 256 else max(1, bt)
    return chunk_t, (bt + chunk_t - 1) // chunk_t


if HAS_TRITON:
    # ------------------------------------------------------------------
    # 2. Group-RMS ReadStats (e_x, s_r, inv_x)
    # ------------------------------------------------------------------
    @triton.jit
    def _bf_read_stats_fwd(
        X, K, EX_OUT, SR_OUT, INVX_OUT,
        G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_N: tl.constexpr,
        TOKENS: tl.constexpr, FOLD: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
        nd = N * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]

        # Reuse the FP32 key tile while keeping the reduction order within a
        # token independent of the number of tokens assigned to a warp.
        k = tl.load(K + g * nd + tile_offs).to(tl.float32)
        # Issue the tile loads together, then convert one row at a time.
        tiles = ()
        for j in tl.static_range(TOKENS):
            row = (pid // G * TOKENS + j) * G + g
            tiles += (tl.load(X + row * nd + tile_offs),)
        for j in tl.static_range(TOKENS):
            row = (pid // G * TOKENS + j) * G + g
            s_base = row * N + n_offs
            x = tiles[j].to(tl.float32)
            inv_x = tl.rsqrt(tl.sum(x * x) * INV_NDH + 1e-6)
            x_hat = x * inv_x
            x_bar = tl.sum(x_hat, axis=0) * INV_N
            if FOLD:
                # Sum eight adjacent columns locally. The last two
                # exchanges select EX or SR, then finish the row sum.
                ex = _bf_row_pairs(x_hat * x_bar[None, :], True)
                sr = _bf_row_pairs(x_hat * k, True)
                pair = _bf_fold_rows(ex, sr, 2)
                value = pair + _bf_exchange(pair, 1)
                lane = tl.arange(0, 32)
                dst = row * N + lane // 8 + (lane & 4)
                tl.store(EX_OUT + dst, value * INV_DH, lane % 4 == 0)
                tl.store(SR_OUT + dst, value * INV_SQRT_DH, lane % 4 == 2)
            else:
                tl.store(EX_OUT + s_base, tl.sum(x_hat * x_bar[None, :], axis=1) * INV_DH)
                tl.store(SR_OUT + s_base, tl.sum(x_hat * k, axis=1) * INV_SQRT_DH)
            tl.store(INVX_OUT + row, inv_x)

    @triton.jit
    def _bf_read_stats_bwd(
        X, K, INVX, GEX, GSR, RESIDUAL, GX, GK_PART, BT,
        RC, DR, GU0, GU1, GU2, GM, Y, INVY, SCALE: tl.constexpr, STAGES: tl.constexpr,
        G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr, INV_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64 = g.to(tl.int64)
        n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
        nd = N * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]

        if RC is not None:
            gradient_ptrs = _bf_gradient_tile(GU0, GU1, GU2, Y)
            # dMean has already been consumed. Use the first 16 lanes
            # for the two read-statistics gradients and load dM separately.
            meta_ptr, meta_stride = _bf_read_metadata(DR, GEX, GSR, INVX, INVY, g64, G, 3)
            rc0 = tl.load(RC + g64 * nd + tile_offs).to(tl.float32)
            rc1 = tl.load(RC + (G + g64) * nd + tile_offs).to(tl.float32)
            rc2 = tl.load(RC + (2 * G + g64) * nd + tile_offs).to(tl.float32)
        k = tl.load(K + g64 * nd + tile_offs).to(tl.float32)
        gk_acc = tl.zeros([N, DH], dtype=tl.float32)
        bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)

        for bt in tl.range(bt_start, bt_end, num_stages=STAGES):
            bg = bt.to(tl.int64) * G + g64
            x_base, s_base = bg * nd, bg * N + n_offs
            paired: tl.constexpr = _CUDA_PTX and ((RC is not None) and X.dtype.element_ty == tl.bfloat16)
            x = _bf_widen_write(tl.load(X + x_base + tile_offs), paired)
            if RC is not None:
                meta = tl.load(meta_ptr + bt.to(tl.int64) * meta_stride)
                inv_x = tl.gather(meta, tl.full((1,), 16, tl.int32), axis=0)
                gex = tl.gather(meta, n_offs, axis=0)
                gsr = tl.gather(meta, 8 + n_offs, axis=0)
            else:
                inv_x = tl.load(INVX + bg).to(tl.float32)
                gex = tl.load(GEX + s_base).to(tl.float32)
                gsr = tl.load(GSR + s_base).to(tl.float32)

            if RC is not None:
                # Reconstruct the read and write branches before the statistics
                # adjoint, rounding each intervening addition to the input dtype.
                tile = tl.load(gradient_ptrs + bg * DH)
                gu0, gu1, gu2, y_row = _bf_gradient_rows(tile)
                dqkv = (rc0 + _bf_qkv_weight(meta, 0, SCALE)) * gu0[None, :]
                dqkv += (rc1 + _bf_qkv_weight(meta, 1, SCALE)) * gu1[None, :]
                dqkv += (rc2 + _bf_qkv_weight(meta, 2, SCALE)) * gu2[None, :]
                residual = tl.load(RESIDUAL + x_base + tile_offs)
                residual = _bf_write_stats_residual(
                    x, residual, GM, Y, INVX, INVY, bg, n_offs, d_offs, N, DH, GX.dtype.element_ty, meta, y_row, META_DM=False,
                )
                residual = (dqkv.to(GX.dtype.element_ty).to(tl.float32) + residual).to(GX.dtype.element_ty)

            x_hat = x * inv_x
            x_bar = tl.sum(x_hat, axis=0) * INV_N
            sc_sr = gsr * INV_SQRT_DH
            sc_ex = gex * INV_DH

            gk_acc += sc_sr[:, None] * x_hat
            g_xbar = tl.sum(sc_ex[:, None] * x_hat, axis=0) * INV_N
            g_xhat = sc_sr[:, None] * k + sc_ex[:, None] * x_bar[None, :] + g_xbar[None, :]
            dot_x = tl.sum(g_xhat * x_hat) * INV_NDH
            dx = inv_x * (g_xhat - dot_x * x_hat)
            if RESIDUAL is not None:
                # Round the statistic branch before the residual addition.
                if RC is None:
                    residual = tl.load(RESIDUAL + x_base + tile_offs)
                dx = dx.to(GX.dtype.element_ty).to(tl.float32) + residual.to(tl.float32)
            tl.store(GX + x_base + tile_offs, dx)

        tl.store(GK_PART + pid.to(tl.int64) * nd + tile_offs, gk_acc)

    # ------------------------------------------------------------------
    # 3. ReadReduce ((R_c + dr) * X)
    # ------------------------------------------------------------------
    @triton.jit
    def _bf_projection_value(DR, row, stream, N: tl.constexpr):
        # Each aligned word contains two BF16 streams. Select the requested
        # half in the high bits of an FP32 word, preserving every input bit.
        bits = tl.load(DR + row * (N // 2) + stream // 2)
        shift = (1 - stream % 2) * 16
        return ((bits << shift) & -65536).to(tl.float32, bitcast=True)

    @triton.jit
    def _bf_token_fold(a, b, bit: tl.constexpr):
        first = (tl.arange(0, 32)[:, None] & bit) == 0
        local = tl.where(first, a, b)
        other = tl.where(first, b, a)
        partner = tl.broadcast_to((tl.arange(0, 32) ^ bit)[:, None], a.shape)
        return local + tl.gather(other, partner, axis=0)

    @triton.jit
    def _bf_permuted_fold(a, b, bit: tl.constexpr):
        partner = tl.broadcast_to((tl.arange(0, 32) ^ bit)[:, None], a.shape)
        return a + tl.gather(b, partner, axis=0)

    @triton.jit
    def _bf_read_four_tokens(terms):
        # Reduce stream pairs 0+4 through 3+7 locally. Split the four
        # tokens so each exchange can halve the number of partial sums.
        pairs = tl.sum(tl.reshape(terms, (2, 4, 4, 64)), axis=0)
        ac, bd = tl.split(tl.permute(tl.reshape(pairs, (4, 2, 2, 64)), (0, 1, 3, 2)))
        a, c = tl.split(tl.permute(ac, (0, 2, 1)))
        b, d = tl.split(tl.permute(bd, (0, 2, 1)))
        # Each lane holds eight columns. The token order was XORed with
        # the two stream bits at load time, so every lane can keep the
        # same register and shuffle the other to its partner.
        even = _bf_permuted_fold(tl.reshape(a, (32, 8)), tl.reshape(c, (32, 8)), 16)
        odd = _bf_permuted_fold(tl.reshape(b, (32, 8)), tl.reshape(d, (32, 8)), 16)
        return tl.reshape(_bf_permuted_fold(even, odd, 8), (4, 64))

    @triton.jit
    def _bf_read_reduce_fwd(
        X, Rc, DR, U, MEAN, BT_GDH, SCALE: tl.constexpr,
        G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, R: tl.constexpr,
        BLOCK_T: tl.constexpr, STEPS: tl.constexpr, STAGES: tl.constexpr, USE_I32: tl.constexpr,
        PAIRED: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid % G
        index_ty: tl.constexpr = tl.int32 if USE_I32 else tl.int64
        g = g.to(index_ty)
        role_stride = BT_GDH.to(index_ty)
        start = (pid // G).to(index_ty) * (STEPS * BLOCK_T)
        n, d = tl.arange(0, N), tl.arange(0, DH)
        tile = n[:, None] * DH + d[None, :]
        # Keep role weights in registers while streaming token tiles.
        weights = ()
        for r in tl.static_range(R):
            rc = Rc + (r * G + g) * (N * DH)
            if PAIRED:
                # Match each stream's eight BF16 columns with two
                # adjacent FP32 vectors in the same lane.
                c = tl.arange(0, DH // 2)
                src = n[:, None] * DH + ((c // 4) * 8 + c % 4)[None, :]
                lo = tl.reshape(tl.load(rc + src).to(tl.float32), (N, 8, 4))
                hi = tl.reshape(tl.load(rc + src + 4).to(tl.float32), (N, 8, 4))
                w = tl.reshape(tl.permute(tl.join(lo, hi), (0, 1, 3, 2)), (N, DH))
            else:
                w = tl.load(rc + tile).to(tl.float32)
            weights += (w,)
        for it in tl.range(STEPS, num_stages=STAGES):
            t = start + it * BLOCK_T + tl.arange(0, BLOCK_T)
            bg = t * G + g
            if PAIRED:
                divisor: tl.constexpr = 2 if BLOCK_T == 2 else 1
                local = tl.arange(0, BLOCK_T)[None, :] ^ (n[:, None] // divisor % BLOCK_T)
                row_bg = (start + it * BLOCK_T + local) * G + g
            else:
                row_bg = bg[None, :]
            x = tl.load(X + row_bg[:, :, None] * (N * DH) + tile[:, None, :]).to(tl.float32)
            off = (t * R * G + g)[None, :] * N + n[:, None]
            total = tl.full((N, BLOCK_T), 0., tl.float32)
            for r in tl.static_range(R):
                if PAIRED:
                    # Map lanes directly to (stream, token) order. Each pair
                    # of streams shares a 32-bit load address, so the pipeline
                    # can stage the projection without transposing its tile.
                    lane = tl.arange(0, N * BLOCK_T)
                    stream = lane // BLOCK_T
                    token = start + it * BLOCK_T + ((lane % BLOCK_T) ^ (stream // divisor % BLOCK_T))
                    row = (token * R + r) * G + g
                    value = _bf_projection_value(DR, row, stream, N)
                    dr = tl.reshape(value, (N, BLOCK_T))
                else:
                    dr = tl.load(DR + off + r * G * N).to(tl.float32)
                if MEAN is not None:
                    dr = libdevice.mul_rn(dr, SCALE)
                    total += dr
                terms = (weights[r][:, None, :] + dr[:, :, None]) * x
                if PAIRED and BLOCK_T == 2:
                    pairs = tl.sum(tl.reshape(terms, (2, 4, 2, 64)), axis=0)
                    first, second = tl.split(tl.permute(pairs, (0, 2, 1)))
                    halves = _bf_permuted_fold(tl.reshape(first, (32, 8)), tl.reshape(second, (32, 8)), 16)
                    u = tl.sum(tl.reshape(halves, (2, 2, 64)), axis=1)
                elif PAIRED:
                    u = _bf_read_four_tokens(terms)
                else:
                    u = tl.sum(terms, axis=0)
                tl.store(U + r * role_stride + bg[:, None] * DH + d[None, :], u)
            if MEAN is not None:
                tl.store(MEAN + row_bg * N + n[:, None], total * (1. / R))

    @triton.jit
    def _bf_load_inverses(INVX, INVY, bg):
        # Treat the two FP32 scalars as one tile so Triton can prefetch
        # them alongside X and Y. Split back to scalars without arithmetic.
        ptrs = tl.where(tl.arange(0, 2) == 0, INVX + bg, INVY + bg)
        return tl.split(tl.load(ptrs))

    @triton.jit
    def _bf_load_dm(DATA, bg, n, N: tl.constexpr):
        # Deferred dX uses only the low half of a packed pair.
        if DATA.dtype.element_ty == tl.bfloat16:
            pair = tl.load(DATA.to(tl.pointer_type(tl.uint32)) + bg * N + n)
            return (pair << 16).to(tl.float32, bitcast=True)
        else:
            return tl.load(DATA + bg * N + n).to(tl.float32)

    @triton.jit
    def _bf_write_stats_residual(x, residual, GM, Y, INVX, INVY, bg, n, d,
                                 N: tl.constexpr, DH: tl.constexpr, DTYPE: tl.constexpr,
                                 META=None, Y_ROW=None, META_DM: tl.constexpr = True):
        if GM is not None:
            if META is not None:
                inv_x = tl.gather(META, tl.full((1,), 16, tl.int32), axis=0)
                inv_y = tl.gather(META, tl.full((1,), 17, tl.int32), axis=0)
            else:
                inv_x, inv_y = _bf_load_inverses(INVX, INVY, bg)
            if (META is not None) and META_DM:
                bits = tl.gather(META, n, axis=0).to(tl.uint32, bitcast=True)
                sc_m = (bits << 16).to(tl.float32, bitcast=True) * (1.0 / DH)
            else:
                sc_m = _bf_load_dm(GM, bg, n, N) * (1.0 / DH)
            if Y_ROW is None:
                y_hat = tl.load(Y + bg * DH + d).to(tl.float32) * inv_y
            else:
                y_hat = Y_ROW * inv_y
            x_hat = x * inv_x
            g_xhat = sc_m[:, None] * y_hat[None, :]
            dot_x = tl.sum(g_xhat * x_hat) * (1.0 / (N * DH))
            dx = inv_x * (g_xhat - dot_x * x_hat)
            residual = (residual + dx.to(DTYPE)).to(DTYPE)
        return residual.to(tl.float32)

    @triton.jit
    def _bf_read_role(DR, row, N: tl.constexpr, SCALE: tl.constexpr, PAIRED: tl.constexpr):
        if PAIRED:
            dr = _bf_projection_value(DR, row, tl.arange(0, N), N)
        else:
            dr = tl.load(DR + row * N + tl.arange(0, N)).to(tl.float32)
        return libdevice.mul_rn(dr, SCALE)

    @triton.jit
    def _bf_row_pairs(xg, FOLD: tl.constexpr):
        if FOLD:
            # Only the aligned DH64 branch uses eight columns per lane.
            parts = tl.sum(tl.reshape(xg, (64, 8)), axis=1)
            lo, hi = tl.split(tl.trans(tl.reshape(parts, (2, 32))))
            return _bf_fold_rows(lo, hi, 4)
        else:
            return tl.sum(xg, axis=1)

    @triton.jit
    def _bf_read_metadata(DR, GM, GMEAN, INVX, INVY, g, G: tl.constexpr, R: tl.constexpr):
        # The first 16 lanes read dM/dSY words and mean adjoints, or
        # dEX and dSR on the initial read. The remaining lanes stage
        # both inverse RMS scalars and 4 or 12 projection words.
        lane = tl.arange(0, 32)
        gm = GM.to(tl.pointer_type(tl.float32))
        ptr = tl.where(lane < 8, gm + g * 8 + lane, GMEAN + g * 8 + lane - 8)
        inv = tl.where(lane == 16, INVX + g, INVY + g)
        ptr = tl.where(lane < 16, ptr, inv)
        # For a single role, all three lane groups read the same four words.
        role = (lane - 20) // 4 if R == 3 else 0
        words = DR.to(tl.pointer_type(tl.float32)) + (role * G + g) * 4 + lane % 4
        ptr = tl.where(lane < 20, ptr, words)
        stride = tl.where(lane < 16, G * 8, tl.where(lane < 20, G, G * (4 * R)))
        return ptr, stride

    @triton.jit
    def _bf_metadata_role(meta, r: tl.constexpr, SCALE: tl.constexpr):
        stream = tl.arange(0, 8)
        words = tl.gather(meta, 20 + 4 * r + stream // 2, axis=0)
        bits = words.to(tl.uint32, bitcast=True) << ((1 - stream % 2) * 16)
        return libdevice.mul_rn((bits & 0xffff0000).to(tl.float32, bitcast=True), SCALE)

    @triton.jit
    def _bf_qkv_weight(meta, r: tl.constexpr, SCALE: tl.constexpr):
        # Each lane handles eight adjacent columns in two streams four
        # rows apart. Fetch both coefficients directly from their source
        # lanes so the broadcast needs no shared-memory layout change.
        stream = tl.arange(0, 32) // 8
        idx = 20 + 4 * r + stream // 2
        lo = tl.gather(meta, idx, axis=0).to(tl.uint32, bitcast=True)
        hi = tl.gather(meta, idx + 2, axis=0).to(tl.uint32, bitcast=True)
        shift = (1 - stream % 2) * 16
        a = ((lo << shift) & 0xffff0000).to(tl.float32, bitcast=True)
        b = ((hi << shift) & 0xffff0000).to(tl.float32, bitcast=True)
        rows = tl.trans(tl.join(libdevice.mul_rn(a, SCALE), libdevice.mul_rn(b, SCALE)))
        return tl.reshape(tl.broadcast_to(rows[:, :, None], (2, 32, 8)), (8, 64))

    @triton.jit
    def _bf_gradient_tile(GU0, GU1, GU2, WY):
        # All rows have the same token and head stride. Choose a base
        # pointer for each row once, outside the loop over tokens.
        if GU1 is None:
            ptr = tl.where(tl.arange(0, 2) == 0, GU0, WY)
        else:
            r = tl.arange(0, 4)
            ptr = tl.where(r == 0, GU0, GU1)
            ptr = tl.where(r == 2, GU2, ptr)
            ptr = tl.where(r == 3, WY, ptr)
        return ptr[:, None] + tl.arange(0, 64)[None, :]

    @triton.jit
    def _bf_gradient_rows(tile):
        if tile.shape[0] == 2:
            # Shared incoming gradient. The three dX terms still use
            # separate weights and their original accumulation order.
            u, y = tl.split(tl.trans(tile))
            grad = u.to(tl.float32)
            return grad, grad, grad, y.to(tl.float32)
        else:
            # Eight lanes per head, eight adjacent BF16 columns per lane.
            qk, vy = tl.split(tl.trans(tl.reshape(tile, (2, 128))))
            q, k = tl.split(tl.trans(tl.reshape(qk, (2, 64))))
            v, y = tl.split(tl.trans(tl.reshape(vy, (2, 64))))
            return q.to(tl.float32), k.to(tl.float32), v.to(tl.float32), y.to(tl.float32)

    @triton.jit
    def _bf_read_words(P, bg, offsets, WIDEN: tl.constexpr = True):
        # Stage 8 rows with 16-byte transfers, then widen adjacent
        # BF16 columns in their original order for both reductions.
        w = tl.load(P.to(tl.pointer_type(tl.uint32)) + bg * 256 + offsets)
        if WIDEN:
            lo = (w << 16).to(tl.float32, bitcast=True)
            hi = (w & 0xffff0000).to(tl.float32, bitcast=True)
        else:
            lo = w.to(tl.uint16).to(tl.bfloat16, bitcast=True)
            hi = (w >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        return tl.reshape(tl.join(lo, hi), (8, 64))

    @triton.jit
    def _bf_read_reduce_bwd(
        X, Rc, DR, GU0, GU1, GU2, GRES, GX, GDR, GRC_PART, GMEAN, BT, SCALE: tl.constexpr, WM, WY, WINVX, WINVY,
        G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr,
        R: tl.constexpr, CHUNK_T: tl.constexpr, FULL: tl.constexpr,
        USE_I32: tl.constexpr, STAGES: tl.constexpr, PAIRED: tl.constexpr, META: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        index_ty: tl.constexpr = tl.int32 if USE_I32 else tl.int64
        g = g.to(index_ty)
        part = chunk.to(index_ty)
        n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
        nd, gnd = N * DH, G * N * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        bt_start = chunk * CHUNK_T
        bt_end = bt_start + CHUNK_T if FULL else tl.minimum(bt_start + CHUNK_T, BT)

        if META:
            meta_ptr, meta_stride = _bf_read_metadata(DR, WM, GMEAN, WINVX, WINVY, g, G, R)
        if R == 1:
            rc0 = tl.load(Rc + g * nd + tile_offs).to(tl.float32)
            grc0 = tl.zeros([N, DH], dtype=tl.float32)
            if META:
                words = n_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
            for bt in tl.range(bt_start, bt_end, num_stages=STAGES if WM is not None else 1):
                bg = bt.to(index_ty) * G + g
                x_ptr = bg * nd + tile_offs
                if META:
                    meta = tl.load(meta_ptr + bt.to(index_ty) * meta_stride)
                    x = _bf_read_words(X, bg, words)
                else:
                    meta = None
                    x = tl.load(X + x_ptr).to(tl.float32)
                if GRES is not None:
                    if META:
                        residual = _bf_read_words(GRES, bg, words).to(tl.bfloat16)
                    else:
                        residual = tl.load(GRES + x_ptr)
                    residual = _bf_write_stats_residual(
                        x, residual, WM, WY, WINVX, WINVY, bg, n_offs, d_offs, N, DH, GX.dtype.element_ty, meta,
                    )
                gu0 = tl.load(GU0 + bg * DH + d_offs).to(tl.float32)
                if META:
                    dr0 = _bf_metadata_role(meta, 0, SCALE)
                    dm = tl.gather(meta, 8 + n_offs, axis=0)
                else:
                    dr0 = libdevice.mul_rn(tl.load(DR + bg * N + n_offs).to(tl.float32), SCALE)
                    dm = tl.full((N,), 0., tl.float32)
                    if GMEAN is not None:
                        dm = libdevice.mul_rn(tl.load(GMEAN + bg * N + n_offs), 1. / R)
                gx = (rc0 + dr0[:, None]) * gu0[None, :]
                if GRES is not None:
                    # Round the branch as it would be stored before the autograd add.
                    gx = gx.to(GX.dtype.element_ty).to(tl.float32) + residual
                tl.store(GX + x_ptr, gx)
                xg0 = x * gu0[None, :]
                tl.store(GDR + bg * N + n_offs, (tl.sum(xg0, axis=1) + dm) * SCALE)
                grc0 += xg0
            tl.store(GRC_PART + (part * G + g) * nd + tile_offs, grc0)
        else:
            if GX is not None:
                rc0 = tl.load(Rc + 0 * gnd + g * nd + tile_offs).to(tl.float32)
                rc1 = tl.load(Rc + 1 * gnd + g * nd + tile_offs).to(tl.float32)
                rc2 = tl.load(Rc + 2 * gnd + g * nd + tile_offs).to(tl.float32)
            grc0 = tl.zeros([N, DH], dtype=tl.float32)
            grc1 = tl.zeros([N, DH], dtype=tl.float32)
            grc2 = tl.zeros([N, DH], dtype=tl.float32)
            grouped: tl.constexpr = META and (GU1 is not None)
            if grouped:
                gradient_ptrs = _bf_gradient_tile(GU0, GU1, GU2, WY)
                words = n_offs[:, None] * 32 + tl.arange(0, 32)[None, :]
            # Prefetch the next tokens while reducing the three roles in a single warp.
            for bt in tl.range(bt_start, bt_end, num_stages=STAGES):
                token = bt.to(index_ty)
                bg = token * G + g
                x_ptr = bg * nd + tile_offs
                x = tl.load(X + x_ptr).to(tl.float32)
                u_off = bg * DH + d_offs
                dr_base = token * (3 * G * N) + g * N + n_offs

                if META:
                    meta = tl.load(meta_ptr + token * meta_stride)
                else:
                    meta = None
                if grouped:
                    rows = tl.load(gradient_ptrs + bg * DH)
                    gu0, gu1, gu2, y_row = _bf_gradient_rows(rows)
                else:
                    gu0 = tl.load(GU0 + u_off).to(tl.float32)
                    gu1 = gu0 if GU1 is None else tl.load(GU1 + u_off).to(tl.float32)
                    gu2 = gu0 if GU2 is None else tl.load(GU2 + u_off).to(tl.float32)
                    y_row = None
                if grouped:
                    dr0 = _bf_qkv_weight(meta, 0, SCALE)
                    dr1 = _bf_qkv_weight(meta, 1, SCALE)
                    dr2 = _bf_qkv_weight(meta, 2, SCALE)
                elif META:
                    dr0 = _bf_metadata_role(meta, 0, SCALE)[:, None]
                    dr1 = _bf_metadata_role(meta, 1, SCALE)[:, None]
                    dr2 = _bf_metadata_role(meta, 2, SCALE)[:, None]
                elif GX is not None:
                    dr0 = _bf_read_role(DR, (token * 3 + 0) * G + g, N, SCALE, PAIRED)[:, None]
                    dr1 = _bf_read_role(DR, (token * 3 + 1) * G + g, N, SCALE, PAIRED)[:, None]
                    dr2 = _bf_read_role(DR, (token * 3 + 2) * G + g, N, SCALE, PAIRED)[:, None]
                if PAIRED:
                    lane = tl.arange(0, 32)
                    stream = lane // 8 + (lane & 4)
                    dm = tl.full((32,), 0., tl.float32)
                    if META:
                        dm = libdevice.mul_rn(tl.gather(meta, 8 + stream, axis=0), 1. / R)
                    elif GMEAN is not None:
                        dm = libdevice.mul_rn(tl.load(GMEAN + bg * N + stream), 1. / R)
                else:
                    dm = tl.full((N,), 0., tl.float32)
                    if GMEAN is not None:
                        dm = libdevice.mul_rn(tl.load(GMEAN + bg * N + n_offs), 1. / R)
                if GX is not None:
                    gx = (rc0 + dr0) * gu0[None, :]
                xg0 = x * gu0[None, :]
                dg0 = _bf_row_pairs(xg0, PAIRED)
                grc0 += xg0

                if GX is not None:
                    gx += (rc1 + dr1) * gu1[None, :]
                if GU1 is None:
                    dg1 = dg0
                else:
                    xg1 = x * gu1[None, :]
                    dg1 = _bf_row_pairs(xg1, PAIRED)
                    grc1 += xg1

                if GX is not None:
                    gx += (rc2 + dr2) * gu2[None, :]
                if GU2 is None:
                    dg2 = dg0
                else:
                    xg2 = x * gu2[None, :]
                    dg2 = _bf_row_pairs(xg2, PAIRED)
                    grc2 += xg2

                if PAIRED:
                    # The last two shuffles select one role per lane from
                    # Q, K, V. Lanes 3 mod 4 have no role to write.
                    role = lane % 4
                    qv = _bf_fold_rows(dg0, dg2, 2)
                    k = dg1 + _bf_exchange(dg1, 2)
                    dg = _bf_fold_rows(qv, k, 1)
                    dest = (token * 3 + role) * (G * N) + g * N + stream
                    tl.store(GDR + dest, (dg + dm) * SCALE, role < 3)
                else:
                    # Convert from the reduction layout once for all three roles.
                    # Pad to four columns for tl.join and mask off the last one.
                    roles = tl.arange(0, 4)
                    dg = tl.reshape(tl.join(tl.join(dg0, dg2), tl.join(dg1, dg2)), (N, 4))
                    tl.store(GDR + dr_base[:, None] + roles[None, :] * (G * N),
                             (dg + dm[:, None]) * SCALE, roles[None, :] < 3)
                if GRES is not None:
                    # Round the branch as it would be stored before the autograd add.
                    if grouped:
                        residual = _bf_read_words(GRES, bg, words, False)
                    else:
                        residual = tl.load(GRES + x_ptr)
                    residual = _bf_write_stats_residual(
                        x, residual, WM, WY, WINVX, WINVY, bg, n_offs, d_offs, N, DH, GX.dtype.element_ty, meta, y_row,
                    )
                    gx = gx.to(GX.dtype.element_ty).to(tl.float32) + residual
                if GX is not None:
                    tl.store(GX + x_ptr, gx)

            if GU1 is None:
                tl.store(GRC_PART + part * gnd + g * nd + tile_offs, grc0)
            else:
                p_base = part * (3 * gnd) + g * nd + tile_offs
                tl.store(GRC_PART + p_base, grc0)
                tl.store(GRC_PART + p_base + gnd, grc1)
                tl.store(GRC_PART + p_base + 2 * gnd, grc2)

    # ------------------------------------------------------------------
    # 4. WriteStats (m, s_y) using Group-RMS X and shared K [G, N, Dh]
    # ------------------------------------------------------------------
    @triton.jit
    def _bf_write_stats_fwd(
        X, Y, K, INVX, M_OUT, SY_OUT, INVY_OUT,
        G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr,
        INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr, ROWS: tl.constexpr, FOLD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid % G
        n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
        nd = N * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]
        k = tl.load(K + g.to(tl.int64) * nd + tile_offs).to(tl.float32)
        # Reuse each FP32 key tile over consecutive tokens in the same group.
        first = (pid // G).to(tl.int64) * ROWS * G + g
        # Issue independent activation loads before the row reductions.
        # Keep them in their native dtype until the corresponding row is used.
        ys, invs, xs = (), (), ()
        for i in tl.static_range(ROWS):
            bg = first + i * G
            ys += (tl.load(Y + bg * DH + d_offs),)
            invs += (tl.load(INVX + bg),)
            xs += (tl.load(X + bg * nd + tile_offs),)

        ms, sy_terms = (), ()
        for i in tl.static_range(ROWS):
            bg = first + i * G
            s_ptrs = bg * N + n_offs
            x = xs[i].to(tl.float32)
            y = ys[i].to(tl.float32)
            inv_x = invs[i].to(tl.float32)
            inv_y = tl.rsqrt(tl.sum(y * y, axis=0) * INV_DH + 0.01)
            x_hat = x * inv_x
            y_hat = y * inv_y
            if FOLD:
                # Eight contiguous columns per lane. Fold the two stream
                # groups first, in the same order as the scalar reduction.
                ms += (_bf_row_pairs(x_hat * y_hat[None, :], True),)
                sy_terms += (_bf_row_pairs(k * y_hat[None, :], True),)
            else:
                m = tl.sum(x_hat * y_hat[None, :], axis=1) * INV_DH
                sy = tl.sum(k * y_hat[None, :], axis=1) * INV_SQRT_DH
                if SY_OUT is None:
                    # Private controller input. Convert directly at the usual
                    # BF16 pack boundary and leave space for e_x and dr_mean.
                    pair = tl.trans(tl.join(m.to(tl.bfloat16), sy.to(tl.bfloat16)))
                    tl.store(M_OUT + bg * 32 + tl.arange(0, 16), tl.reshape(pair, (16,)))
                else:
                    tl.store(M_OUT + s_ptrs, m)
                    tl.store(SY_OUT + s_ptrs, sy)
            tl.store(INVY_OUT + bg, inv_y)
        if FOLD:
            # One lane per (stream, token, statistic) for two tokens.
            # Each store fills two 32-byte sectors of the controller input.
            lane = tl.arange(0, 32)
            stream = lane // 8 + (lane & 4)
            for j in tl.static_range(2):
                m = _bf_fold_rows(ms[2 * j], ms[2 * j + 1], 2)
                sy = _bf_fold_rows(sy_terms[2 * j], sy_terms[2 * j + 1], 2)
                pair = _bf_fold_rows(m, sy, 1)
                scale = tl.where(lane % 2 == 0, INV_DH, INV_SQRT_DH)
                dest = (first + (2 * j + (lane // 2) % 2) * G) * 32 + stream + (lane % 2) * 8
                tl.store(M_OUT + dest, pair * scale)

    @triton.jit
    def _bf_write_grad_y(terms):
        # Keep one pair of columns per lane after adding stream
        # pairs 0+4, 1+5, 2+6 and 3+7, then folding strides 2, 1.
        rows = tl.sum(tl.reshape(terms, (2, 32, 8)), axis=0)
        ab, cd = tl.split(tl.permute(tl.reshape(rows, (32, 2, 4)), (0, 2, 1)))
        a, b = tl.split(tl.permute(tl.reshape(ab, (32, 2, 2)), (0, 2, 1)))
        c, d = tl.split(tl.permute(tl.reshape(cd, (32, 2, 2)), (0, 2, 1)))
        even = _bf_token_fold(a, c, 16)
        odd = _bf_token_fold(b, d, 16)
        pair = _bf_token_fold(even, odd, 8)
        lane = tl.arange(0, 32)
        src = tl.broadcast_to(((lane % 4) * 8 + lane // 4)[:, None], (32, 2))
        return tl.reshape(tl.gather(pair, src, axis=0), (64,))

    @triton.jit
    def _bf_write_stats_bwd(
        X, Y, K, INVX, INVY, GM, GSY, GX, GY, GK_PART, BT, GX_WRITE, GY_WRITE,
        G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        FULL_I32: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        # With deferred dX the key and Y adjoints can both use the same
        # narrow index arithmetic on full chunks that fit in 31 bits.
        index_ty: tl.constexpr = tl.int32 if FULL_I32 else tl.int64
        group = g.to(index_ty)
        n_offs, d_offs = tl.arange(0, N), tl.arange(0, DH)
        nd = N * DH
        tile_offs = n_offs[:, None] * DH + d_offs[None, :]

        k = tl.load(K + group * nd + tile_offs).to(tl.float32)
        gk_acc = tl.zeros([N, DH], dtype=tl.float32)
        bt_start = chunk * CHUNK_T
        bt_end = (chunk + 1) * CHUNK_T if FULL_I32 else tl.minimum((chunk + 1) * CHUNK_T, BT)

        # Use the same BF16 pair expansion as the rotation. The
        # unfused statistics path also accepts other activation types.
        paired: tl.constexpr = _CUDA_PTX and (FULL_I32 and DH == 64)
        grouped: tl.constexpr = paired and (GSY is None and GY_WRITE is not None)
        if grouped:
            # Each packed write has eight dM/dSY words and two FP32
            # inverse RMS values. Choose the ten addresses once per chunk
            # and stage them with one transfer per token.
            lane = tl.arange(0, 16)
            start = bt_start * G + group
            grad = GM.to(tl.pointer_type(tl.float32)) + start * N + lane
            inv = tl.where(lane == 8, INVX, INVY) + start
            base = tl.where(lane < N, grad, inv)
            step = tl.where(lane < N, G * N, G)
            # Y and the incoming write gradient have the same row stride.
            ybase = tl.where(tl.arange(0, 2) == 0, Y, GY_WRITE)[:, None] + d_offs[None, :]

        # Stage upcoming token loads while this warp is reducing the current
        # token. Keep consecutive tokens together for the FP32 key gradient.
        unroll: tl.constexpr = 4 if grouped and CHUNK_T % 4 == 0 else 1
        for bt in tl.range(bt_start, bt_end, num_stages=3, loop_unroll_factor=unroll):
            bg = bt.to(index_ty) * G + group
            x_ptrs, y_ptrs, s_ptrs = bg * nd + tile_offs, bg * DH + d_offs, bg * N + n_offs
            x = _bf_widen_write(tl.load(X + x_ptrs), paired and X.dtype.element_ty == tl.bfloat16)
            if grouped:
                cols = tl.load(ybase + bg * DH)
                y_raw, gy_write = tl.split(tl.trans(cols))
                y = _bf_widen_write(y_raw, Y.dtype.element_ty == tl.bfloat16)
                meta = tl.load(base, lane < 10, 0.)
                base += step
                inv_x = tl.gather(meta, tl.full((1,), 8, tl.int32), axis=0)
                inv_y = tl.gather(meta, tl.full((1,), 9, tl.int32), axis=0)
                # Each lane holds eight columns in two streams four rows
                # apart. Gather both packed coefficients into that layout.
                idx = tl.arange(0, 32) // 8
                lo = tl.gather(meta, idx, axis=0)
                hi = tl.gather(meta, idx + 4, axis=0)
                pair = tl.trans(tl.join(lo, hi)).to(tl.uint32, bitcast=True)
            else:
                y = _bf_widen_write(tl.load(Y + y_ptrs), paired and Y.dtype.element_ty == tl.bfloat16)
                if FULL_I32:
                    inv_x, inv_y = _bf_load_inverses(INVX, INVY, bg)
                else:
                    inv_x = tl.load(INVX + bg).to(tl.float32)
                    inv_y = tl.load(INVY + bg).to(tl.float32)
                if GSY is None:
                    pair = tl.load(GM.to(tl.pointer_type(tl.uint32)) + s_ptrs)
                if GY_WRITE is not None:
                    gy_write = tl.load(GY_WRITE + y_ptrs)
            if GSY is None:
                # Widen both halves exactly before FP32 scaling.
                gm = (pair << 16).to(tl.float32, bitcast=True)
                gsy = (pair & 0xffff0000).to(tl.float32, bitcast=True)
            else:
                gm = tl.load(GM + s_ptrs).to(tl.float32)
                gsy = tl.load(GSY + s_ptrs).to(tl.float32)

            if GX_WRITE is not None:
                gx_write = tl.load(GX_WRITE + x_ptrs)

            x_hat = x * inv_x
            y_hat = y * inv_y
            if grouped:
                wm = tl.broadcast_to((gm * INV_DH)[:, :, None], (2, 32, 8))
                ws = tl.broadcast_to((gsy * INV_SQRT_DH)[:, :, None], (2, 32, 8))
                m_tile = tl.reshape(wm, (8, 64))
                sy_tile = tl.reshape(ws, (8, 64))
            else:
                m_tile = (gm * INV_DH)[:, None]
                sy_tile = (gsy * INV_SQRT_DH)[:, None]

            if GX is not None:
                g_xhat = m_tile * y_hat[None, :]
                dot_x = tl.sum(g_xhat * x_hat) * INV_NDH
                dx = inv_x * (g_xhat - dot_x * x_hat)

            if _CUDA_PTX and (FULL_I32 and DH == 64):
                # Use the X tile as the layout anchor (operand $1). Otherwise
                # Triton stages GSY twice and broadcasts Y in two different
                # layouts for the outer product and the dY reduction.
                gk_acc = tl.inline_asm_elementwise(
                    "fma.rn.f32 $0, $2, $3, $4;",
                    constraints="=f,f,f,f,f",
                    args=[x_hat, sy_tile, y_hat[None, :], gk_acc],
                    dtype=tl.float32, is_pure=True, pack=1,
                )
            else:
                gk_acc += sy_tile * y_hat[None, :]
            terms = m_tile * x_hat + sy_tile * k
            if DH == 64 and X.dtype.element_ty == tl.bfloat16:
                # Produce contiguous column pairs for the RMS dot product.
                g_yhat = _bf_write_grad_y(terms)
                dot_y = tl.sum(g_yhat * y_hat, axis=0) * INV_DH
            else:
                g_yhat = tl.sum(terms, axis=0)
                # Keep the native one-warp reduction order regardless of
                # how the pipelined loads distributed X over the lanes.
                dots = tl.sum(tl.reshape(g_yhat * y_hat, (32, DH // 32)), axis=1)
                for i in tl.static_range(4):
                    dots = tl.sum(tl.reshape(dots, (2, 16 >> i)), axis=0)
                dot_y = tl.sum(dots, axis=0) * INV_DH
            dy = inv_y * (g_yhat - dot_y * y_hat)

            # Round each branch to its activation dtype before accumulating.
            if GX is not None:
                if GX_WRITE is not None:
                    dx = gx_write + dx.to(gx_write.dtype)
                tl.store(GX + x_ptrs, dx)
            if GY_WRITE is not None:
                dy = gy_write + dy.to(gy_write.dtype)
            tl.store(GY + y_ptrs, dy)

        tl.store(GK_PART + pid.to(index_ty) * nd + tile_offs, gk_acc)

    # ------------------------------------------------------------------
    # 5. Single-Warp Butterfly-Givens SO(8) Write + Optional NextReadStats
    # ------------------------------------------------------------------
    @triton.jit
    def _bf_trig_table(TABLE, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        # Enumerate every BF16 bit pattern. Evaluate the same scaled FP32
        # angle and libdevice functions as the direct path, without binning.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        x = i.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32) * SCALE
        pairs = tl.join(tl.cos(x), tl.sin(x))
        tl.store(TABLE + tl.program_id(0) * (BLOCK * 2) + tl.arange(0, BLOCK * 2),
                 tl.reshape(pairs, (BLOCK * 2,)))

    @triton.jit
    def _bf_lookup_write(POST, tb, TABLE, SCALE: tl.constexpr):
        lane = tl.arange(0, 32)
        raw = tl.load(POST + tb + lane, lane < 28, 0.)
        bits = raw.to(tl.uint16, bitcast=True).to(tl.uint32)
        idx = bits[:, None] * 2 + tl.arange(0, 2)[None, :]
        co, si = tl.split(tl.load(TABLE + idx, lane[:, None] < 12, 0.))
        return co, si, raw.to(tl.float32) * SCALE

    @triton.jit
    def _bf_adjoint_addresses(THETA, G_NEXT_EX, G_NEXT_SR, NEXT_INVX, ST: tl.constexpr):
        # Lanes 0:16 read the statistic gradients, 16:18 the inverse RMS
        # and 18:32 the paired BF16 projection. Select the base pointer
        # and group stride once per chunk before the asynchronous loop.
        lane = tl.arange(0, 32)
        ptr = tl.where(lane < 8, G_NEXT_EX + lane, G_NEXT_SR + (lane - 8))
        ptr = tl.where(lane < 16, ptr, NEXT_INVX)
        ptr = tl.where(lane < 18, ptr, THETA + (lane - 18))
        stride = tl.where(lane < 16, 8, tl.where(lane < 18, 1, ST))
        return ptr, stride

    @triton.jit
    def _bf_load_write_adjoint(stats, TABLE, SCALE: tl.constexpr):
        lane = tl.arange(0, 32)
        word = tl.gather(stats, (18 + lane // 2) % 32, axis=0)
        bits = (word.to(tl.uint32, bitcast=True) >> (lane % 2 * 16)) & 65535
        # Keep the dependent table fetch in registers. Staging it via
        # shared memory shortens the pipeline for the much larger X and GO.
        addr = (TABLE + bits * 2).to(tl.int64)
        co, si = tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.lt.u32 p, $3, 12; mov.f32 $0, 0f00000000; mov.f32 $1, 0f00000000; "
            "@p ld.global.ca.v2.f32 {$0, $1}, [$2]; }",
            constraints="=f,=f,l,r", args=[addr, lane], dtype=(tl.float32, tl.float32),
            is_pure=True, pack=1,
        )
        proj = (bits << 16).to(tl.float32, bitcast=True) * SCALE
        # Coefficients already occupy their forward lanes in proj.
        return co, si, proj, stats

    @triton.jit
    def _bf_save_write(POST, tb, SAVED, row, SCALE: tl.constexpr):
        # One warp reads the entire projection. Keep the 12 FP32 (cos, sin)
        # pairs and pack each stream's BF16 delta and gate together in
        # the last eight words. Backward loads the group in one 128B read.
        lane = tl.arange(0, 32)
        raw = tl.load(POST + tb + lane, lane < 28, 0.)
        proj = raw.to(tl.float32) * SCALE
        cosines, sines = tl.cos(proj), tl.sin(proj)
        a = tl.gather(cosines, lane // 2, axis=0)
        b = tl.gather(sines, lane // 2, axis=0)
        pair = tl.where(lane % 2 == 0, a, b)
        bitvec = raw.to(tl.uint16, bitcast=True).to(tl.uint32)
        idx = 12 + lane % 8
        lo = tl.gather(bitvec, idx, axis=0)
        hi = tl.gather(bitvec, idx + 8, axis=0)
        words = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        tl.store(SAVED + row * 32 + lane, tl.where(lane < 24, pair, words))
        return cosines, sines, proj

    @triton.jit
    def _bf_unpack_write(THETA, tb, SCALE: tl.constexpr):
        # Words 0:24 are interleaved FP32 trig pairs. Words 24:32
        # hold one BF16 delta (low) and gate (high) per stream.
        v = tl.load(THETA + tb + tl.arange(0, 32))
        words = v.to(tl.uint32, bitcast=True)
        # BF16 is exactly the high half of an FP32 word.
        delta = (words << 16).to(tl.float32, bitcast=True) * SCALE
        gate = (words & 0xffff0000).to(tl.float32, bitcast=True) * SCALE
        return v, delta, gate

    @triton.jit
    def _bf_angles(THETA, tb, SCALE: tl.constexpr):
        # One lane per angle on the direct path.
        lane = tl.arange(0, 32)
        th = tl.load(THETA + tb + lane, lane < 12, 0.).to(tl.float32) * SCALE
        return tl.cos(th), tl.sin(th)

    @triton.jit
    def _bf_broadcast(vec, idx: tl.constexpr, DH: tl.constexpr, PAIR: tl.constexpr = False):
        val = tl.gather(vec, tl.full((32,), idx, tl.int32), axis=0)
        if PAIR:
            # Saved trigonometric pairs must follow the two-column
            # layout of packed activation rows in the reverse pass.
            return tl.reshape(tl.join(val, val), (DH,))
        else:
            return tl.reshape(tl.broadcast_to(val[:, None], (32, DH // 32)), (DH,))

    if torch.version.cuda is not None:
        @triton.jit
        def _bf_exchange(value, bit: tl.constexpr):
            # Each one-warp fold has one FP32 value per lane. Use the XOR
            # butterfly instruction to exchange with a compile-time partner.
            return tl.inline_asm_elementwise(
                f"shfl.sync.bfly.b32 $0, $1, {bit}, 31, 0xffffffff;",
                constraints="=f,f", args=[value], dtype=tl.float32, is_pure=True, pack=1,
            )
    else:
        @triton.jit
        def _bf_exchange(value, bit: tl.constexpr):
            return tl.gather(value, tl.arange(0, 32) ^ bit, axis=0)

    @triton.jit
    def _bf_fold_rows(a, b, bit: tl.constexpr):
        # At each step keep one row per lane and exchange the other row
        # with the lane that needs it. This halves the remaining row count.
        lane = tl.arange(0, 32)
        first = (lane & bit) == 0
        local = tl.where(first, a, b)
        other = tl.where(first, b, a)
        return local + _bf_exchange(other, bit)

    @triton.jit
    def _bf_lane_sum(x):
        return tl.sum(tl.reshape(x, (32, x.shape[0] // 32)), axis=1)

    @triton.jit
    def _bf_fold_four(a, b, c, d):
        ab = _bf_fold_rows(_bf_lane_sum(a), _bf_lane_sum(b), 1)
        cd = _bf_fold_rows(_bf_lane_sum(c), _bf_lane_sum(d), 1)
        return _bf_fold_rows(ab, cd, 2)

    @triton.jit
    def _bf_fold_eight(a, b, c, d, e, f, g, h):
        return _bf_fold_rows(_bf_fold_four(a, b, c, d), _bf_fold_four(e, f, g, h), 4)

    @triton.jit
    def _bf_store_eight(dst, a, b, c, d, e, f, g, h, scale: tl.constexpr):
        # Finish 8 independent DH reductions with a single coalesced store.
        lane = tl.arange(0, 32)
        x = _bf_fold_eight(a, b, c, d, e, f, g, h)
        x = x + _bf_exchange(x, 8)
        x = x + _bf_exchange(x, 16)
        tl.store(dst + lane, x * scale, lane < 8)

    @triton.jit
    def _bf_store_four(dst, a, b, c, d, scale: tl.constexpr):
        lane = tl.arange(0, 32)
        x = _bf_fold_four(a, b, c, d)
        x = x + _bf_exchange(x, 4)
        x = x + _bf_exchange(x, 8)
        x = x + _bf_exchange(x, 16)
        tl.store(dst + lane, x * scale, lane < 4)

    @triton.jit
    def _bf_broadcast_angle(cosines, sines, idx: tl.constexpr, DH: tl.constexpr):
        if sines is None:
            # Saved pairs share one warp register. Broadcast directly
            # from the two source lanes without reshuffling the row.
            return _bf_broadcast(cosines, 2 * idx, DH, True), _bf_broadcast(cosines, 2 * idx + 1, DH, True)
        else:
            return _bf_broadcast(cosines, idx, DH), _bf_broadcast(sines, idx, DH)

    @triton.jit
    def _bf_rot_pair(a, b, cosines, sines, idx: tl.constexpr):
        c, s = _bf_broadcast_angle(cosines, sines, idx, a.shape[0])
        return a * c - b * s, a * s + b * c

    @triton.jit
    def _bf_bwd_pair(a_out, b_out, ga_out, gb_out, cosines, sines, idx: tl.constexpr):
        c, s = _bf_broadcast_angle(cosines, sines, idx, a_out.shape[0])
        # d/dtheta R(theta) (a,b) = (-b_out, a_out).
        gth = gb_out * a_out - ga_out * b_out
        ga_in = ga_out * c + gb_out * s
        gb_in = -ga_out * s + gb_out * c
        return ga_in, gb_in, gth

    @triton.jit
    def _bf_round_write(x, DTYPE: tl.constexpr, PAIRED: tl.constexpr):
        if PAIRED:
            # Pack two adjacent FP32 columns in a single round-to-nearest
            # conversion. The same BF16 bits feed the store and next RMS.
            return tl.inline_asm_elementwise(
                "cvt.rn.bf16x2.f32 $0, $2, $1;",
                constraints="=r,f,f", args=[x], dtype=tl.bfloat16, is_pure=True, pack=2,
            )
        else:
            return x.to(DTYPE)

    @triton.jit
    def _bf_widen_write(x, PAIRED: tl.constexpr):
        if PAIRED:
            # Each BF16 contributes the upper half of its FP32 value.
            # Read both directly from one word without a lane exchange.
            return tl.inline_asm_elementwise(
                "shl.b32 $0, $2, 16; and.b32 $1, $2, 0xffff0000;",
                constraints="=f,=f,r", args=[x], dtype=tl.float32, is_pure=True, pack=2,
            )
        else:
            return x.to(tl.float32)

    @triton.jit
    def _bf_gain(gate, index: tl.constexpr, DH: tl.constexpr, OFFSET_APPLIED: tl.constexpr):
        value = _bf_broadcast(gate, index, DH)
        if OFFSET_APPLIED:
            return value
        else:
            return 1.0 + value

    @triton.jit
    def _bf_bf_write_nextstats_fwd(
        X, Y, THETA, Wc, DW, GGATE, NEXT_K, SAVED,
        XO, NEXT_EX, NEXT_SR, NEXT_INVX, TABLE,
        G: tl.constexpr, DH: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
        ST: tl.constexpr, SW: tl.constexpr, SG: tl.constexpr, SCALE: tl.constexpr, PREPARED: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        d = tl.arange(0, DH)
        nd = 8 * DH
        xb = pid * nd
        wb = g * nd
        tb = pid * ST
        sb = pid * 8

        delta_start: tl.constexpr = 12 if PREPARED else 0
        gate_start: tl.constexpr = 20 if PREPARED else 0
        # The lookup path processes two head columns per lane. Keep
        # both in one word at the BF16 boundaries.
        paired: tl.constexpr = (TABLE is not None) and (X.dtype.element_ty == tl.bfloat16)
        # Load 8 streams into registers
        x0 = _bf_widen_write(tl.load(X + xb + 0 * DH + d), paired)
        x1 = _bf_widen_write(tl.load(X + xb + 1 * DH + d), paired)
        x2 = _bf_widen_write(tl.load(X + xb + 2 * DH + d), paired)
        x3 = _bf_widen_write(tl.load(X + xb + 3 * DH + d), paired)
        x4 = _bf_widen_write(tl.load(X + xb + 4 * DH + d), paired)
        x5 = _bf_widen_write(tl.load(X + xb + 5 * DH + d), paired)
        x6 = _bf_widen_write(tl.load(X + xb + 6 * DH + d), paired)
        x7 = _bf_widen_write(tl.load(X + xb + 7 * DH + d), paired)

        if PREPARED:
            # Broadcast directly from the packed deltas in lanes 12 through
            # 19 and the gates in lanes 20 through 27.
            if TABLE is not None:
                cosines, sines, proj = _bf_lookup_write(THETA, tb, TABLE, SCALE)
            else:
                cosines, sines, proj = _bf_save_write(THETA, tb, SAVED, pid, SCALE)
            delta, gate = proj, proj
        else:
            cosines, sines = _bf_angles(THETA, tb, SCALE)

        preadd: tl.constexpr = REVERSE_BF and (TABLE is not None)
        if preadd:
            # All lanes see the same eight gains. Add the offset once
            # in their source lanes, after rounding the scaled projection.
            gate = libdevice.add_rn(gate, 1.0)

        if not REVERSE_BF:
            # Stage 1 (stride 1): offsets 0..3
            x0, x1 = _bf_rot_pair(x0, x1, cosines, sines, 0)
            x2, x3 = _bf_rot_pair(x2, x3, cosines, sines, 1)
            x4, x5 = _bf_rot_pair(x4, x5, cosines, sines, 2)
            x6, x7 = _bf_rot_pair(x6, x7, cosines, sines, 3)
            # Stage 2 (stride 2): offsets 4..7
            x0, x2 = _bf_rot_pair(x0, x2, cosines, sines, 4)
            x1, x3 = _bf_rot_pair(x1, x3, cosines, sines, 5)
            x4, x6 = _bf_rot_pair(x4, x6, cosines, sines, 6)
            x5, x7 = _bf_rot_pair(x5, x7, cosines, sines, 7)
            # Stage 3 (stride 4): offsets 8..11
            x0, x4 = _bf_rot_pair(x0, x4, cosines, sines, 8)
            x1, x5 = _bf_rot_pair(x1, x5, cosines, sines, 9)
            x2, x6 = _bf_rot_pair(x2, x6, cosines, sines, 10)
            x3, x7 = _bf_rot_pair(x3, x7, cosines, sines, 11)
        else:
            # Reversed stages: stride 4 (offsets 8..11), stride 2 (4..7), stride 1 (0..3)
            x0, x4 = _bf_rot_pair(x0, x4, cosines, sines, 8)
            x1, x5 = _bf_rot_pair(x1, x5, cosines, sines, 9)
            x2, x6 = _bf_rot_pair(x2, x6, cosines, sines, 10)
            x3, x7 = _bf_rot_pair(x3, x7, cosines, sines, 11)
            x0, x2 = _bf_rot_pair(x0, x2, cosines, sines, 4)
            x1, x3 = _bf_rot_pair(x1, x3, cosines, sines, 5)
            x4, x6 = _bf_rot_pair(x4, x6, cosines, sines, 6)
            x5, x7 = _bf_rot_pair(x5, x7, cosines, sines, 7)
            x0, x1 = _bf_rot_pair(x0, x1, cosines, sines, 0)
            x2, x3 = _bf_rot_pair(x2, x3, cosines, sines, 1)
            x4, x5 = _bf_rot_pair(x4, x5, cosines, sines, 2)
            x6, x7 = _bf_rot_pair(x6, x7, cosines, sines, 3)

        y = _bf_widen_write(tl.load(Y + pid * DH + d), paired and Y.dtype.element_ty == tl.bfloat16)
        if not PREPARED:
            lane = tl.arange(0, 32)
            delta = tl.load(DW + pid * SW + lane, lane < 8, 0.).to(tl.float32) * SCALE
            gate = tl.load(GGATE + pid * SG + lane, lane < 8, 0.).to(tl.float32) * SCALE

        x0 = x0 * _bf_gain(gate, gate_start + 0, DH, preadd) + (tl.load(Wc + wb + 0 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 0, DH)) * y
        x1 = x1 * _bf_gain(gate, gate_start + 1, DH, preadd) + (tl.load(Wc + wb + 1 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 1, DH)) * y
        x2 = x2 * _bf_gain(gate, gate_start + 2, DH, preadd) + (tl.load(Wc + wb + 2 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 2, DH)) * y
        x3 = x3 * _bf_gain(gate, gate_start + 3, DH, preadd) + (tl.load(Wc + wb + 3 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 3, DH)) * y
        x4 = x4 * _bf_gain(gate, gate_start + 4, DH, preadd) + (tl.load(Wc + wb + 4 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 4, DH)) * y
        x5 = x5 * _bf_gain(gate, gate_start + 5, DH, preadd) + (tl.load(Wc + wb + 5 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 5, DH)) * y
        x6 = x6 * _bf_gain(gate, gate_start + 6, DH, preadd) + (tl.load(Wc + wb + 6 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 6, DH)) * y
        x7 = x7 * _bf_gain(gate, gate_start + 7, DH, preadd) + (tl.load(Wc + wb + 7 * DH + d).to(tl.float32) + _bf_broadcast(delta, delta_start + 7, DH)) * y

        # Overlap the first half of the key reads with the output stores.
        if HAS_NEXT:
            nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)
            nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)
            nk2 = tl.load(NEXT_K + wb + 2 * DH + d).to(tl.float32)
            nk3 = tl.load(NEXT_K + wb + 3 * DH + d).to(tl.float32)

        o0 = _bf_round_write(x0, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 0 * DH + d, o0)
        o1 = _bf_round_write(x1, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 1 * DH + d, o1)
        o2 = _bf_round_write(x2, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 2 * DH + d, o2)
        o3 = _bf_round_write(x3, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 3 * DH + d, o3)
        o4 = _bf_round_write(x4, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 4 * DH + d, o4)
        o5 = _bf_round_write(x5, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 5 * DH + d, o5)
        o6 = _bf_round_write(x6, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 6 * DH + d, o6)
        o7 = _bf_round_write(x7, XO.dtype.element_ty, paired)
        tl.store(XO + xb + 7 * DH + d, o7)

        if HAS_NEXT:
            # Round to the stored activation dtype before computing the next statistics.
            o0 = _bf_widen_write(o0, paired)
            o1 = _bf_widen_write(o1, paired)
            o2 = _bf_widen_write(o2, paired)
            o3 = _bf_widen_write(o3, paired)
            o4 = _bf_widen_write(o4, paired)
            o5 = _bf_widen_write(o5, paired)
            o6 = _bf_widen_write(o6, paired)
            o7 = _bf_widen_write(o7, paired)
            ss = tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3
                        + o4 * o4 + o5 * o5 + o6 * o6 + o7 * o7)
            inv_o = tl.rsqrt(ss * INV_NDH + 1e-6)
            tl.store(NEXT_INVX + pid, inv_o)
            o0 *= inv_o; o1 *= inv_o; o2 *= inv_o; o3 *= inv_o
            o4 *= inv_o; o5 *= inv_o; o6 *= inv_o; o7 *= inv_o
            obar = (o0 + o1 + o2 + o3 + o4 + o5 + o6 + o7) * 0.125
            ex = _bf_fold_eight(o0 * obar, o1 * obar, o2 * obar, o3 * obar,
                                o4 * obar, o5 * obar, o6 * obar, o7 * obar)
            nk4 = tl.load(NEXT_K + wb + 4 * DH + d).to(tl.float32)
            nk5 = tl.load(NEXT_K + wb + 5 * DH + d).to(tl.float32)
            nk6 = tl.load(NEXT_K + wb + 6 * DH + d).to(tl.float32)
            nk7 = tl.load(NEXT_K + wb + 7 * DH + d).to(tl.float32)
            sr = _bf_fold_eight(o0 * nk0, o1 * nk1, o2 * nk2, o3 * nk3,
                                o4 * nk4, o5 * nk5, o6 * nk6, o7 * nk7)
            # Finish both reductions together. The lower eight lanes hold
            # e_x and the next eight hold s_r, in the original summation order.
            lane = tl.arange(0, 32)
            stats = _bf_fold_rows(ex, sr, 8)
            stats = stats + _bf_exchange(stats, 16)
            tl.store(NEXT_EX + sb + lane, stats * INV_DH, lane < 8)
            tl.store(NEXT_SR + sb + lane - 8, stats * INV_SQRT_DH, (lane >= 8) & (lane < 16))

    @triton.jit
    def _bf_unpack_row(word):
        lo = (word << 16).to(tl.float32, bitcast=True)
        hi = (word & 0xffff0000).to(tl.float32, bitcast=True)
        return tl.reshape(tl.join(lo, hi), (64,))

    @triton.jit
    def _bf_load_rows(ptr, DH: tl.constexpr, PAIRED: tl.constexpr, WORDS: tl.constexpr):
        if WORDS:
            # Stage the eight BF16 rows with 16-byte async transfers.
            # Split the stream axis before widening so a lane consumes
            # the same pair of head columns from every stream.
            i = tl.arange(0, 8)[:, None] * 32 + tl.arange(0, 32)[None, :]
            tile = tl.load(ptr.to(tl.pointer_type(tl.uint32)) + i)
            a, b = tl.split(tl.trans(tl.reshape(tile, (2, 128))))
            a0, a1 = tl.split(tl.trans(tl.reshape(a, (2, 64))))
            b0, b1 = tl.split(tl.trans(tl.reshape(b, (2, 64))))
            w0, w1 = tl.split(tl.trans(tl.reshape(a0, (2, 32))))
            w2, w3 = tl.split(tl.trans(tl.reshape(a1, (2, 32))))
            w4, w5 = tl.split(tl.trans(tl.reshape(b0, (2, 32))))
            w6, w7 = tl.split(tl.trans(tl.reshape(b1, (2, 32))))
            return (_bf_unpack_row(w0), _bf_unpack_row(w1), _bf_unpack_row(w2), _bf_unpack_row(w3),
                    _bf_unpack_row(w4), _bf_unpack_row(w5), _bf_unpack_row(w6), _bf_unpack_row(w7))
        else:
            rows = ()
            d = tl.arange(0, DH)
            for i in tl.static_range(8):
                rows += (_bf_widen_write(tl.load(ptr + i * DH + d), PAIRED),)
            return rows

    @triton.jit
    def _bf_bf_write_nextstats_bwd(
        X, Y, THETA, Wc, DW, GGATE, NEXT_K, XO, NEXT_INVX,
        GO, G_NEXT_EX, G_NEXT_SR,
        GX, GY, GTHETA, GDW, GGGATE, GWC_PART, GNK_PART, BT, TABLE,
        G: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr,
        INV_NDH: tl.constexpr, INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
        REVERSE_BF: tl.constexpr, HAS_NEXT: tl.constexpr,
        ST: tl.constexpr, SW: tl.constexpr, SG: tl.constexpr, SCALE: tl.constexpr, PREPARED: tl.constexpr,
        PACKED: tl.constexpr, WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        chunk, g = pid // G, pid % G
        g64, chunk64 = g.to(tl.int64), chunk.to(tl.int64)
        d = tl.arange(0, DH)
        nd = 8 * DH
        wb = g64 * nd
        # As in forward, expand the two BF16 head columns together.
        paired: tl.constexpr = (TABLE is not None) and (X.dtype.element_ty == tl.bfloat16)
        # The lookup path broadcasts straight from the BF16 projection
        # layout. The saved-trig path packs both vectors in lanes 24:32.
        delta_start: tl.constexpr = 12 if TABLE is not None else (24 if PREPARED else 0)
        gate_start: tl.constexpr = 20 if TABLE is not None else (24 if PREPARED else 0)

        wc0 = tl.load(Wc + wb + 0 * DH + d).to(tl.float32)
        wc1 = tl.load(Wc + wb + 1 * DH + d).to(tl.float32)
        wc2 = tl.load(Wc + wb + 2 * DH + d).to(tl.float32)
        wc3 = tl.load(Wc + wb + 3 * DH + d).to(tl.float32)
        wc4 = tl.load(Wc + wb + 4 * DH + d).to(tl.float32)
        wc5 = tl.load(Wc + wb + 5 * DH + d).to(tl.float32)
        wc6 = tl.load(Wc + wb + 6 * DH + d).to(tl.float32)
        wc7 = tl.load(Wc + wb + 7 * DH + d).to(tl.float32)

        gwc0 = tl.zeros([DH], dtype=tl.float32); gwc1 = tl.zeros([DH], dtype=tl.float32)
        gwc2 = tl.zeros([DH], dtype=tl.float32); gwc3 = tl.zeros([DH], dtype=tl.float32)
        gwc4 = tl.zeros([DH], dtype=tl.float32); gwc5 = tl.zeros([DH], dtype=tl.float32)
        gwc6 = tl.zeros([DH], dtype=tl.float32); gwc7 = tl.zeros([DH], dtype=tl.float32)

        if HAS_NEXT:
            nk0 = tl.load(NEXT_K + wb + 0 * DH + d).to(tl.float32)
            nk1 = tl.load(NEXT_K + wb + 1 * DH + d).to(tl.float32)
            nk2 = tl.load(NEXT_K + wb + 2 * DH + d).to(tl.float32)
            nk3 = tl.load(NEXT_K + wb + 3 * DH + d).to(tl.float32)
            nk4 = tl.load(NEXT_K + wb + 4 * DH + d).to(tl.float32)
            nk5 = tl.load(NEXT_K + wb + 5 * DH + d).to(tl.float32)
            nk6 = tl.load(NEXT_K + wb + 6 * DH + d).to(tl.float32)
            nk7 = tl.load(NEXT_K + wb + 7 * DH + d).to(tl.float32)
            gnk0 = tl.zeros([DH], dtype=tl.float32); gnk1 = tl.zeros([DH], dtype=tl.float32)
            gnk2 = tl.zeros([DH], dtype=tl.float32); gnk3 = tl.zeros([DH], dtype=tl.float32)
            gnk4 = tl.zeros([DH], dtype=tl.float32); gnk5 = tl.zeros([DH], dtype=tl.float32)
            gnk6 = tl.zeros([DH], dtype=tl.float32); gnk7 = tl.zeros([DH], dtype=tl.float32)

        bt_start, bt_end = chunk * CHUNK_T, tl.minimum((chunk + 1) * CHUNK_T, BT)
        if TABLE is not None:
            meta_ptr, meta_stride = _bf_adjoint_addresses(
                THETA, G_NEXT_EX, G_NEXT_SR, NEXT_INVX, ST,
            )
            meta_ptr += (bt_start.to(tl.int64) * G + g64) * meta_stride
            meta_stride *= G
        # Saved trig needs one coalesced load per warp and one fewer
        # prefetch stage than evaluating the angles inside the loop.
        for bt in tl.range(bt_start, bt_end, num_stages=3 if PREPARED else (4 if DH == 64 else 1)):
            bg = bt.to(tl.int64) * G + g64
            xb, sb = bg * nd, bg * 8
            tb = bg * (28 if PACKED else 12)
            gb = bg * (28 if PACKED else 8)

            lane = tl.arange(0, 32)
            if TABLE is not None:
                # Each lane follows the same field across tokens. Advance
                # the mixed pointers by one token after issuing the load.
                stats = tl.load(meta_ptr)
                meta_ptr += meta_stride
                cosines, sines, proj, stats = _bf_load_write_adjoint(stats, TABLE, SCALE)
                delta, gate = proj, proj
            elif PREPARED:
                cosines, delta, gate = _bf_unpack_write(THETA, bg * ST, SCALE)
                sines = None
            else:
                delta = tl.load(DW + bg * SW + lane, lane < 8, 0.).to(tl.float32) * SCALE
                gate = tl.load(GGATE + bg * SG + lane, lane < 8, 0.).to(tl.float32) * SCALE
            go0, go1, go2, go3, go4, go5, go6, go7 = _bf_load_rows(GO + xb, DH, paired, WORDS)

            if HAS_NEXT:
                # Stage both 8-element statistic gradients and the scalar
                # inverse RMS together. The upper half warp reads the same
                # address so the scalar joins the asynchronous load pipeline.
                if WORDS:
                    # Match the column pairs from _bf_unpack_row.
                    inv = tl.gather(stats, tl.full((32,), 16, tl.int32), axis=0)
                    inv_o = tl.reshape(tl.join(inv, inv), (DH,))
                elif TABLE is not None:
                    inv_o = _bf_broadcast(stats, 16, DH)
                elif PREPARED:
                    ex_ptr = G_NEXT_EX + sb + lane
                    sr_ptr = G_NEXT_SR + sb + (lane - 8)
                    ptr = tl.where(lane < 8, ex_ptr, sr_ptr)
                    stats = tl.load(tl.where(lane < 16, ptr, NEXT_INVX + bg))
                    inv_o = _bf_broadcast(stats, 16, DH)
                else:
                    inv_o = tl.load(NEXT_INVX + bg).to(tl.float32)
                o0, o1, o2, o3, o4, o5, o6, o7 = _bf_load_rows(XO + xb, DH, paired, WORDS)
                o0 *= inv_o
                o1 *= inv_o
                o2 *= inv_o
                o3 *= inv_o
                o4 *= inv_o
                o5 *= inv_o
                o6 *= inv_o
                o7 *= inv_o
                obar = (o0 + o1 + o2 + o3 + o4 + o5 + o6 + o7) * 0.125

                sr_base: tl.constexpr = 8 if PREPARED else 0
                ex_scale: tl.constexpr = 1.0 if PREPARED else INV_DH
                sr_scale: tl.constexpr = 1.0 if PREPARED else INV_SQRT_DH
                if PREPARED:
                    # Scale the packed statistic gradients once per lane.
                    scaled = stats * tl.where(lane < 8, INV_DH, INV_SQRT_DH)
                    d_ex, d_sr = scaled, scaled
                else:
                    d_ex = tl.load(G_NEXT_EX + sb + lane, lane < 8, 0.).to(tl.float32)
                    d_sr = tl.load(G_NEXT_SR + sb + lane, lane < 8, 0.).to(tl.float32)
                se0 = _bf_broadcast(d_ex, 0, DH) * ex_scale
                se1 = _bf_broadcast(d_ex, 1, DH) * ex_scale
                se2 = _bf_broadcast(d_ex, 2, DH) * ex_scale
                se3 = _bf_broadcast(d_ex, 3, DH) * ex_scale
                se4 = _bf_broadcast(d_ex, 4, DH) * ex_scale
                se5 = _bf_broadcast(d_ex, 5, DH) * ex_scale
                se6 = _bf_broadcast(d_ex, 6, DH) * ex_scale
                se7 = _bf_broadcast(d_ex, 7, DH) * ex_scale

                sr0 = _bf_broadcast(d_sr, sr_base + 0, DH) * sr_scale
                sr1 = _bf_broadcast(d_sr, sr_base + 1, DH) * sr_scale
                sr2 = _bf_broadcast(d_sr, sr_base + 2, DH) * sr_scale
                sr3 = _bf_broadcast(d_sr, sr_base + 3, DH) * sr_scale
                sr4 = _bf_broadcast(d_sr, sr_base + 4, DH) * sr_scale
                sr5 = _bf_broadcast(d_sr, sr_base + 5, DH) * sr_scale
                sr6 = _bf_broadcast(d_sr, sr_base + 6, DH) * sr_scale
                sr7 = _bf_broadcast(d_sr, sr_base + 7, DH) * sr_scale

                gnk0 += sr0 * o0; gnk1 += sr1 * o1; gnk2 += sr2 * o2; gnk3 += sr3 * o3
                gnk4 += sr4 * o4; gnk5 += sr5 * o5; gnk6 += sr6 * o6; gnk7 += sr7 * o7

                g_obar = (se0 * o0 + se1 * o1 + se2 * o2 + se3 * o3 + se4 * o4 + se5 * o5 + se6 * o6 + se7 * o7) * 0.125
                gh0 = sr0 * nk0 + se0 * obar + g_obar
                gh1 = sr1 * nk1 + se1 * obar + g_obar
                gh2 = sr2 * nk2 + se2 * obar + g_obar
                gh3 = sr3 * nk3 + se3 * obar + g_obar
                gh4 = sr4 * nk4 + se4 * obar + g_obar
                gh5 = sr5 * nk5 + se5 * obar + g_obar
                gh6 = sr6 * nk6 + se6 * obar + g_obar
                gh7 = sr7 * nk7 + se7 * obar + g_obar

                dot_o = tl.sum(gh0 * o0 + gh1 * o1 + gh2 * o2 + gh3 * o3
                               + gh4 * o4 + gh5 * o5 + gh6 * o6 + gh7 * o7) * INV_NDH
                go0 += inv_o * (gh0 - dot_o * o0); go1 += inv_o * (gh1 - dot_o * o1)
                go2 += inv_o * (gh2 - dot_o * o2); go3 += inv_o * (gh3 - dot_o * o3)
                go4 += inv_o * (gh4 - dot_o * o4); go5 += inv_o * (gh5 - dot_o * o5)
                go6 += inv_o * (gh6 - dot_o * o6); go7 += inv_o * (gh7 - dot_o * o7)

            # Write-branch grads (y, W_c, dw)
            y = tl.load(Y + bg * DH + d).to(tl.float32)
            gwc0 += go0 * y; gwc1 += go1 * y; gwc2 += go2 * y; gwc3 += go3 * y
            gwc4 += go4 * y; gwc5 += go5 * y; gwc6 += go6 * y; gwc7 += go7 * y
            _bf_store_eight(GDW + gb,
                            go0 * y, go1 * y, go2 * y, go3 * y,
                            go4 * y, go5 * y, go6 * y, go7 * y, SCALE)

            gy = (go0 * (wc0 + _bf_broadcast(delta, delta_start + 0, DH))
                  + go1 * (wc1 + _bf_broadcast(delta, delta_start + 1, DH))
                  + go2 * (wc2 + _bf_broadcast(delta, delta_start + 2, DH))
                  + go3 * (wc3 + _bf_broadcast(delta, delta_start + 3, DH))
                  + go4 * (wc4 + _bf_broadcast(delta, delta_start + 4, DH))
                  + go5 * (wc5 + _bf_broadcast(delta, delta_start + 5, DH))
                  + go6 * (wc6 + _bf_broadcast(delta, delta_start + 6, DH))
                  + go7 * (wc7 + _bf_broadcast(delta, delta_start + 7, DH)))
            tl.store(GY + bg * DH + d, gy)

            # Recompute butterfly forward stages in registers
            a0, a1, a2, a3, a4, a5, a6, a7 = _bf_load_rows(X + xb, DH, paired, WORDS)

            if not PREPARED:
                cosines, sines = _bf_angles(THETA, bg * ST, SCALE)

            if not REVERSE_BF:
                b0, b1 = _bf_rot_pair(a0, a1, cosines, sines, 0); b2, b3 = _bf_rot_pair(a2, a3, cosines, sines, 1)
                b4, b5 = _bf_rot_pair(a4, a5, cosines, sines, 2); b6, b7 = _bf_rot_pair(a6, a7, cosines, sines, 3)
                c0, c2 = _bf_rot_pair(b0, b2, cosines, sines, 4); c1, c3 = _bf_rot_pair(b1, b3, cosines, sines, 5)
                c4, c6 = _bf_rot_pair(b4, b6, cosines, sines, 6); c5, c7 = _bf_rot_pair(b5, b7, cosines, sines, 7)
                r0, r4 = _bf_rot_pair(c0, c4, cosines, sines, 8); r1, r5 = _bf_rot_pair(c1, c5, cosines, sines, 9)
                r2, r6 = _bf_rot_pair(c2, c6, cosines, sines, 10); r3, r7 = _bf_rot_pair(c3, c7, cosines, sines, 11)
            else:
                b0, b4 = _bf_rot_pair(a0, a4, cosines, sines, 8); b1, b5 = _bf_rot_pair(a1, a5, cosines, sines, 9)
                b2, b6 = _bf_rot_pair(a2, a6, cosines, sines, 10); b3, b7 = _bf_rot_pair(a3, a7, cosines, sines, 11)
                c0, c2 = _bf_rot_pair(b0, b2, cosines, sines, 4); c1, c3 = _bf_rot_pair(b1, b3, cosines, sines, 5)
                c4, c6 = _bf_rot_pair(b4, b6, cosines, sines, 6); c5, c7 = _bf_rot_pair(b5, b7, cosines, sines, 7)
                r0, r1 = _bf_rot_pair(c0, c1, cosines, sines, 0); r2, r3 = _bf_rot_pair(c2, c3, cosines, sines, 1)
                r4, r5 = _bf_rot_pair(c4, c5, cosines, sines, 2); r6, r7 = _bf_rot_pair(c6, c7, cosines, sines, 3)

            # Gate grads + push through (1 + g)
            _bf_store_eight(GGGATE + gb,
                            go0 * r0, go1 * r1, go2 * r2, go3 * r3,
                            go4 * r4, go5 * r5, go6 * r6, go7 * r7, SCALE)

            g0 = go0 * (1.0 + _bf_broadcast(gate, gate_start + 0, DH))
            g1 = go1 * (1.0 + _bf_broadcast(gate, gate_start + 1, DH))
            g2 = go2 * (1.0 + _bf_broadcast(gate, gate_start + 2, DH))
            g3 = go3 * (1.0 + _bf_broadcast(gate, gate_start + 3, DH))
            g4 = go4 * (1.0 + _bf_broadcast(gate, gate_start + 4, DH))
            g5 = go5 * (1.0 + _bf_broadcast(gate, gate_start + 5, DH))
            g6 = go6 * (1.0 + _bf_broadcast(gate, gate_start + 6, DH))
            g7 = go7 * (1.0 + _bf_broadcast(gate, gate_start + 7, DH))

            # Exact reverse Butterfly-Givens backward in registers
            if not REVERSE_BF:
                g0, g4, gt8 = _bf_bwd_pair(r0, r4, g0, g4, cosines, sines, 8)
                g1, g5, gt9 = _bf_bwd_pair(r1, r5, g1, g5, cosines, sines, 9)
                g2, g6, gt10 = _bf_bwd_pair(r2, r6, g2, g6, cosines, sines, 10)
                g3, g7, gt11 = _bf_bwd_pair(r3, r7, g3, g7, cosines, sines, 11)
                g0, g2, gt4 = _bf_bwd_pair(c0, c2, g0, g2, cosines, sines, 4)
                g1, g3, gt5 = _bf_bwd_pair(c1, c3, g1, g3, cosines, sines, 5)
                g4, g6, gt6 = _bf_bwd_pair(c4, c6, g4, g6, cosines, sines, 6)
                g5, g7, gt7 = _bf_bwd_pair(c5, c7, g5, g7, cosines, sines, 7)
                g0, g1, gt0 = _bf_bwd_pair(b0, b1, g0, g1, cosines, sines, 0)
                g2, g3, gt1 = _bf_bwd_pair(b2, b3, g2, g3, cosines, sines, 1)
                g4, g5, gt2 = _bf_bwd_pair(b4, b5, g4, g5, cosines, sines, 2)
                g6, g7, gt3 = _bf_bwd_pair(b6, b7, g6, g7, cosines, sines, 3)
            else:
                g0, g1, gt0 = _bf_bwd_pair(r0, r1, g0, g1, cosines, sines, 0)
                g2, g3, gt1 = _bf_bwd_pair(r2, r3, g2, g3, cosines, sines, 1)
                g4, g5, gt2 = _bf_bwd_pair(r4, r5, g4, g5, cosines, sines, 2)
                g6, g7, gt3 = _bf_bwd_pair(r6, r7, g6, g7, cosines, sines, 3)
                g0, g2, gt4 = _bf_bwd_pair(c0, c2, g0, g2, cosines, sines, 4)
                g1, g3, gt5 = _bf_bwd_pair(c1, c3, g1, g3, cosines, sines, 5)
                g4, g6, gt6 = _bf_bwd_pair(c4, c6, g4, g6, cosines, sines, 6)
                g5, g7, gt7 = _bf_bwd_pair(c5, c7, g5, g7, cosines, sines, 7)
                g0, g4, gt8 = _bf_bwd_pair(b0, b4, g0, g4, cosines, sines, 8)
                g1, g5, gt9 = _bf_bwd_pair(b1, b5, g1, g5, cosines, sines, 9)
                g2, g6, gt10 = _bf_bwd_pair(b2, b6, g2, g6, cosines, sines, 10)
                g3, g7, gt11 = _bf_bwd_pair(b3, b7, g3, g7, cosines, sines, 11)

            _bf_store_eight(GTHETA + tb, gt0, gt1, gt2, gt3, gt4, gt5, gt6, gt7, SCALE)
            _bf_store_four(GTHETA + tb + 8, gt8, gt9, gt10, gt11, SCALE)

            tl.store(GX + xb + 0 * DH + d, g0); tl.store(GX + xb + 1 * DH + d, g1)
            tl.store(GX + xb + 2 * DH + d, g2); tl.store(GX + xb + 3 * DH + d, g3)
            tl.store(GX + xb + 4 * DH + d, g4); tl.store(GX + xb + 5 * DH + d, g5)
            tl.store(GX + xb + 6 * DH + d, g6); tl.store(GX + xb + 7 * DH + d, g7)

        pb = (chunk64 * G + g64) * nd
        tl.store(GWC_PART + pb + 0 * DH + d, gwc0); tl.store(GWC_PART + pb + 1 * DH + d, gwc1)
        tl.store(GWC_PART + pb + 2 * DH + d, gwc2); tl.store(GWC_PART + pb + 3 * DH + d, gwc3)
        tl.store(GWC_PART + pb + 4 * DH + d, gwc4); tl.store(GWC_PART + pb + 5 * DH + d, gwc5)
        tl.store(GWC_PART + pb + 6 * DH + d, gwc6); tl.store(GWC_PART + pb + 7 * DH + d, gwc7)
        if HAS_NEXT:
            tl.store(GNK_PART + pb + 0 * DH + d, gnk0); tl.store(GNK_PART + pb + 1 * DH + d, gnk1)
            tl.store(GNK_PART + pb + 2 * DH + d, gnk2); tl.store(GNK_PART + pb + 3 * DH + d, gnk3)
            tl.store(GNK_PART + pb + 4 * DH + d, gnk4); tl.store(GNK_PART + pb + 5 * DH + d, gnk5)
            tl.store(GNK_PART + pb + 6 * DH + d, gnk6); tl.store(GNK_PART + pb + 7 * DH + d, gnk7)


if HAS_TRITON:
    @triton.jit
    def _bf_ctrl_pack(A, B, C, D, Packed, Feedback, SIZE, WRITE: tl.constexpr, BWD: tl.constexpr,
                      BLOCK: tl.constexpr):
        # Each group contributes two (read) or four (write) vectors of 8 streams.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = i < SIZE
        p = (i // 8) * (32 if WRITE else 16) + i % 8
        if BWD:
            da = tl.load(Packed + p, valid).to(tl.float32)
            if Feedback is not None:
                da += tl.load(Feedback + i, valid)
            tl.store(A + i, da, valid)
            tl.store(B + i, tl.load(Packed + p + 8, valid), valid)
            if WRITE:
                tl.store(C + i, tl.load(Packed + p + 16, valid), valid)
                tl.store(D + i, tl.load(Packed + p + 24, valid), valid)
        else:
            tl.store(Packed + p, tl.load(A + i, valid), valid)
            tl.store(Packed + p + 8, tl.load(B + i, valid), valid)
            if WRITE:
                tl.store(Packed + p + 16, tl.load(C + i, valid), valid)
                tl.store(Packed + p + 24, tl.load(D + i, valid), valid)

    @triton.jit
    def _bf_cast_w2(W2, OUT2, i, N2, PAD_RANK: tl.constexpr):
        if PAD_RANK:
            # Zero-extend the controller's inner dimension to a full MMA tile.
            col = i % 64
            src = (i // 64) * PAD_RANK + col
            value = tl.load(W2 + src, (i < N2) & (col < PAD_RANK), 0.)
            tl.store(OUT2 + i, value, i < N2)
        else:
            tl.store(OUT2 + i, tl.load(W2 + i, i < N2), i < N2)

    @triton.jit
    def _bf_ctrl_pack_cast(A, B, C, D, Packed, Feedback, SIZE, WRITE: tl.constexpr, BWD: tl.constexpr,
                           W1, W2, OUT1, OUT2, N1, N2, BLOCK: tl.constexpr,
                           FULL: tl.constexpr, PAD_RANK: tl.constexpr):
        # The last programs cast the two controller matrices to BF16 in
        # forward, or widen the rounded BF16 gradients to FP32 in backward.
        pid = tl.program_id(0)
        feature_blocks = tl.cdiv(SIZE, BLOCK)
        if pid < feature_blocks:
            if FULL:
                _bf_ctrl_pack_rows(A, B, C, D, Packed, WRITE, BLOCK)
            else:
                _bf_ctrl_pack(A, B, C, D, Packed, Feedback, SIZE, WRITE, BWD, BLOCK)
        else:
            i = (pid - feature_blocks) * BLOCK + tl.arange(0, BLOCK)
            tl.store(OUT1 + i, tl.load(W1 + i, i < N1), i < N1)
            _bf_cast_w2(W2, OUT2, i, N2, PAD_RANK)

    @triton.jit
    def _bf_ctrl_dfeatures(DZ, W, A, B, C, D, Feedback,
                           DW1, DW2, OUT1, OUT2, N1, N2,
                           G: tl.constexpr, RANK: tl.constexpr, WRITE: tl.constexpr,
                           ROWS: tl.constexpr, COLS: tl.constexpr, WIDTH: tl.constexpr,
                           NUM_TILES: tl.constexpr, H_STRIDE: tl.constexpr, DW_STRIDE: tl.constexpr):
        pid = tl.program_id(0)
        if pid < NUM_TILES:
            NF: tl.constexpr = 32 if WRITE else 16
            PER_ROW: tl.constexpr = G * NF
            tiles: tl.constexpr = PER_ROW // COLS
            r = (pid // tiles) * ROWS + tl.arange(0, ROWS)
            k = tl.arange(0, WIDTH)
            c = (pid % tiles) * COLS + tl.arange(0, COLS)
            dz = tl.load(DZ + r[:, None] * H_STRIDE + k[None, :], k[None, :] < RANK, 0.)
            w = tl.load(W + k[:, None] * PER_ROW + c[None, :], k[:, None] < RANK, 0.)
            dx = tl.dot(dz, w).to(tl.bfloat16).to(tl.float32)
            # Undo interleaving of the controller features, retaining the
            # BF16 boundary of the GEMM before accumulating the feedback.
            idx = tl.arange(0, COLS // NF * 8)
            dst = r[:, None] * (G * 8) + (pid % tiles) * (COLS // NF * 8) + idx[None, :]
            if WRITE:
                ab, cd = tl.split(tl.permute(tl.reshape(dx, (ROWS, COLS // 32, 2, 16)), (0, 1, 3, 2)))
                a, b = tl.split(tl.permute(tl.reshape(ab, (ROWS, COLS // 32, 2, 8)), (0, 1, 3, 2)))
                d0, d1 = tl.split(tl.permute(tl.reshape(cd, (ROWS, COLS // 32, 2, 8)), (0, 1, 3, 2)))
                tl.store(C + dst, tl.reshape(d0, (ROWS, COLS // 4)))
                tl.store(D + dst, tl.reshape(d1, (ROWS, COLS // 4)))
            else:
                a, b = tl.split(tl.permute(tl.reshape(dx, (ROWS, COLS // 16, 2, 8)), (0, 1, 3, 2)))
            da = tl.reshape(a, (ROWS, COLS // NF * 8))
            if Feedback is not None:
                da += tl.load(Feedback + dst)
            db = tl.reshape(b, (ROWS, COLS // NF * 8))
            if B is None:
                # Both values have already been rounded by the GEMM.
                # Pack dM low and dSY high for a single 32-bit load.
                lo = da.to(tl.uint32, bitcast=True) >> 16
                hi = db.to(tl.uint32, bitcast=True) & 0xffff0000
                tl.store(A.to(tl.pointer_type(tl.uint32)) + dst, lo | hi)
            else:
                tl.store(A + dst, da)
                tl.store(B + dst, db)
        else:
            i = (pid - NUM_TILES) * 512 + tl.arange(0, 512)
            tl.store(OUT1 + i, tl.load(DW1 + i, i < N1), i < N1)
            if DW_STRIDE != RANK:
                j = (i // RANK) * DW_STRIDE + i % RANK
            else:
                j = i
            tl.store(OUT2 + i, tl.load(DW2 + j, i < N2), i < N2)

    @triton.jit
    def _bf_ctrl_store_pair(A, B, Packed, i, dest, BLOCK: tl.constexpr):
        # Pair the two 8-stream rows before storing. Each 32-byte sector
        # receives both of its BF16 halves in a single warp instruction.
        a = tl.reshape(tl.load(A + i).to(tl.bfloat16), (BLOCK // 8, 8))
        b = tl.reshape(tl.load(B + i).to(tl.bfloat16), (BLOCK // 8, 8))
        pair = tl.permute(tl.join(a, b), (0, 2, 1))
        tl.store(Packed + dest, tl.reshape(pair, (2 * BLOCK,)))

    @triton.jit
    def _bf_write_pack_fwd(X, Y, K, INVX, Packed, INVY, EX, MEAN,
                           W1, W2, OUT1, OUT2, N1, N2,
                           G: tl.constexpr, DH: tl.constexpr,
                           INV_DH: tl.constexpr, INV_SQRT_DH: tl.constexpr,
                           STATS: tl.constexpr, FEEDBACK: tl.constexpr, BLOCK: tl.constexpr, FOLD: tl.constexpr,
                           PAD_RANK: tl.constexpr):
        pid = tl.program_id(0)
        if pid < STATS:
            _bf_write_stats_fwd(X, Y, K, INVX, Packed, None, INVY, G, 8, DH, INV_DH, INV_SQRT_DH, 4, FOLD)
        elif pid < STATS + FEEDBACK:
            # Independent warps pack the other two features in each row.
            tile = pid - STATS
            i = tile * BLOCK + tl.arange(0, BLOCK)
            j = tl.arange(0, 2 * BLOCK)
            dest = tile * (4 * BLOCK) + (j // 16) * 32 + j % 16
            _bf_ctrl_store_pair(EX, MEAN, Packed, i, dest + 16, BLOCK)
        else:
            i = (pid - STATS - FEEDBACK) * BLOCK + tl.arange(0, BLOCK)
            tl.store(OUT1 + i, tl.load(W1 + i, i < N1), i < N1)
            _bf_cast_w2(W2, OUT2, i, N2, PAD_RANK)

    @triton.jit
    def _bf_ctrl_pack_rows(A, B, C, D, Packed, WRITE: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        j = tl.arange(0, 2 * BLOCK)
        if WRITE:
            dest = pid * (4 * BLOCK) + (j // 16) * 32 + j % 16
            _bf_ctrl_store_pair(A, B, Packed, i, dest, BLOCK)
            _bf_ctrl_store_pair(C, D, Packed, i, dest + 16, BLOCK)
        else:
            _bf_ctrl_store_pair(A, B, Packed, i, pid * (2 * BLOCK) + j, BLOCK)

    @triton.jit
    def _bf_ctrl_warpsum(x, ROWS: tl.constexpr):
        lanes = tl.arange(0, 32)
        v = tl.sum(tl.reshape(x, (ROWS, 2, 32)), axis=1)
        for k in tl.static_range(5):
            other = tl.broadcast_to((lanes ^ (1 << k))[None, :], (ROWS, 32))
            v = v + tl.gather(v, other, axis=1)
        return tl.reshape(tl.broadcast_to(v[:, None, :], (ROWS, 2, 32)), (ROWS, 64))

    @triton.jit
    def _bf_ctrl_sum(x, ROWS: tl.constexpr, WIDTH: tl.constexpr):
        # Mirror the strided per-lane accumulation and adjacent-pair warp
        # reduction of a contiguous PyTorch mean over the rank dimension.
        if WIDTH >= 16 and WIDTH <= 64:
            if WIDTH == 16:
                x16 = x
            else:
                if WIDTH == 64:
                    x32 = tl.sum(tl.reshape(x, (ROWS, 2, 32)), axis=1)
                else:
                    x32 = x
                x16 = tl.sum(tl.reshape(x32, (ROWS, 16, 2)), axis=2)
            x8 = tl.sum(tl.reshape(x16, (ROWS, 8, 2)), axis=2)
            x4 = tl.sum(tl.reshape(x8, (ROWS, 4, 2)), axis=2)
            x2 = tl.sum(tl.reshape(x4, (ROWS, 2, 2)), axis=2)
            return tl.sum(x2, axis=1)
        else:
            return tl.sum(x, axis=1)

    @triton.jit
    def _bf_ctrl_silu_warp(Z, H, RANK: tl.constexpr, BWD: tl.constexpr, H_STRIDE: tl.constexpr):
        # One warp per controller row. Load both halves in the same lane
        # so the first step of the ordered RMS reduction stays in registers.
        rows = tl.program_id(0) * 4 + tl.arange(0, 4)
        lane = tl.arange(0, 32)
        i = rows[:, None] * RANK + lane[None, :]
        upper = lane[None, :] < RANK - 32
        z0 = tl.load(Z + i).to(tl.float32)
        z1 = tl.load(Z + i + 32, upper, 0.).to(tl.float32)
        den0 = 1. + libdevice.exp(-z0)
        den1 = 1. + libdevice.exp(-z1)
        a0 = tl.div_rn(z0, den0).to(tl.bfloat16).to(tl.float32)
        a1 = tl.div_rn(z1, den1).to(tl.bfloat16).to(tl.float32)
        norm = a0 * a0 + a1 * a1
        i = rows[:, None] * H_STRIDE + lane[None, :]
        if BWD:
            g0 = tl.load(H + i).to(tl.float32)
            g1 = tl.load(H + i + 32, upper, 0.).to(tl.float32)
            dot = g0 * a0 + g1 * a1
        for k in tl.static_range(5):
            other = tl.broadcast_to((lane ^ (1 << k))[None, :], (4, 32))
            norm += tl.gather(norm, other, axis=1)
            if BWD:
                dot += tl.gather(dot, other, axis=1)
        inv = tl.rsqrt(norm * (1. / RANK) + 1.e-6)
        if BWD:
            one = tl.full((4, 32), 1., tl.float32)
            sig0 = tl.div_rn(one, den0)
            sig1 = tl.div_rn(one, den1)
            coeff = dot * (-0.5 * inv * inv * inv) * (1. / RANK)
            da0 = (g0 * inv + (2. * a0) * coeff).to(tl.bfloat16).to(tl.float32)
            da1 = (g1 * inv + (2. * a1) * coeff).to(tl.bfloat16).to(tl.float32)
            out0 = da0 * sig0 * tl.fma(z0, 1. - sig0, one)
            out1 = da1 * sig1 * tl.fma(z1, 1. - sig1, one)
        else:
            out0 = a0 * inv
            out1 = a1 * inv
        tl.store(H + i, out0)
        if H_STRIDE == RANK:
            tl.store(H + i + 32, out1, upper)
        else:
            tl.store(H + i + 32, tl.where(upper, out1, 0.))

    @triton.jit
    def _bf_ctrl_silu_norm(Z, H, BT, RANK: tl.constexpr, BWD: tl.constexpr,
                           ROWS: tl.constexpr, WIDTH: tl.constexpr):
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        cols = tl.arange(0, WIDTH)
        i = rows[:, None] * RANK + cols[None, :]
        valid = (rows[:, None] < BT) & (cols[None, :] < RANK)
        z = tl.load(Z + i, valid, 0.).to(tl.float32)
        denom = 1. + libdevice.exp(-z)
        # Keep the BF16 SiLU boundary in both directions. Recompute in the
        # adjoint so the FP32 norm input never needs to be materialized.
        a = tl.div_rn(z, denom).to(tl.bfloat16).to(tl.float32)
        if BWD and WIDTH == 64:
            # All lanes need both reductions for the SiLU derivative.
            norm = _bf_ctrl_warpsum(a * a, ROWS)
        else:
            norm = _bf_ctrl_sum(a * a, ROWS, WIDTH)[:, None]
        inv = tl.rsqrt(norm * (1. / RANK) + 1.e-6)
        if BWD:
            dy = tl.load(H + i, valid, 0.).to(tl.float32)
            if WIDTH == 64:
                dot = _bf_ctrl_warpsum(dy * a, ROWS)
            else:
                dot = _bf_ctrl_sum(dy * a, ROWS, WIDTH)[:, None]
            coeff = dot * (-0.5 * inv * inv * inv) * (1. / RANK)
            da = dy * inv + (2. * a) * coeff
            one = tl.full((ROWS, WIDTH), 1., tl.float32)
            sig = tl.div_rn(one, denom)
            result = da.to(tl.bfloat16).to(tl.float32) * sig * tl.fma(z, 1. - sig, one)
        else:
            result = a * inv
        tl.store(H + i, result, valid)

    @triton.jit
    def _bf_ctrl_write_post(Packed, THETA, DW, GATE, SIZE, SCALE: tl.constexpr,
                            BWD: tl.constexpr, BLOCK: tl.constexpr):
        # Traverse each destination contiguously, gathering 12, 8 and 8
        # elements respectively out of each 28-wide row.
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        t = (i // 12) * 28 + i % 12
        p = (i // 8) * 28 + i % 8
        angles = i < SIZE * 12
        streams = i < SIZE * 8
        if BWD:
            tl.store(Packed + t, tl.load(THETA + i, angles) * SCALE, angles)
            tl.store(Packed + p + 12, tl.load(DW + i, streams) * SCALE, streams)
            tl.store(Packed + p + 20, tl.load(GATE + i, streams) * SCALE, streams)
        else:
            tl.store(THETA + i, tl.load(Packed + t, angles).to(tl.float32) * SCALE, angles)
            tl.store(DW + i, tl.load(Packed + p + 12, streams).to(tl.float32) * SCALE, streams)
            tl.store(GATE + i, tl.load(Packed + p + 20, streams).to(tl.float32) * SCALE, streams)


def _controller_w2_buffer(w2, bt, groups):
    # For complete 64-column feature tiles, align the last partial MMA
    # tile during the existing weight cast. Keep the true rank for RMS.
    if (w2.ndim == 2 and w2.shape[1] == 56 and bt % 64 == 0 and groups % 8 == 0
            and max(bt, w2.shape[0]) * 64 < 2**31):
        return w2.new_empty((w2.shape[0], 64), dtype=torch.bfloat16), w2.shape[1]
    return torch.empty_like(w2, dtype=torch.bfloat16), 0


def _controller_pack(a, b, c, d, packed, feedback, w1, w2, write, backward, cast):
    size = a.numel()
    if cast and w1.is_contiguous() and w2.is_contiguous():
        n1, n2 = w1.numel(), w2.numel()
        dtype = torch.float32 if backward else torch.bfloat16
        out1 = torch.empty_like(w1, dtype=dtype)
        if backward:
            out2, pad_rank = torch.empty_like(w2, dtype=dtype), 0
        else:
            out2, pad_rank = _controller_w2_buffer(w2, a.shape[0] * a.shape[1], a.shape[2])
            n2 = out2.numel()
        block = 256 if write else 1024
        full = not backward and size % block == 0
        if not full:
            block = 512
        _launch_1d(
            _bf_ctrl_pack_cast, triton.cdiv(size, block) + triton.cdiv(max(n1, n2), block),
            a, b, c, d, packed, feedback, size, write, backward, w1, w2, out1, out2, n1, n2, block, full, pad_rank,
            num_warps=2 if full and not write else 4,
        )
        return out1, out2
    _launch_1d(
        _bf_ctrl_pack, triton.cdiv(size, 512), a, b, c, d, packed, feedback, size, write, backward, 512)
    return (w1, w2) if backward else (w1.bfloat16(), w2.bfloat16())


def _controller_post(proj, parts, scale, backward):
    size = parts[1].numel() // 8
    _launch_1d(
        _bf_ctrl_write_post, triton.cdiv(size * 12, 512),
        proj, *parts, size, scale, backward, 512,
    )


class _ControllerFn(torch.autograd.Function):
    """BF16 controller. Zero roles denotes the write projection."""

    @staticmethod
    def _project(ctx, w1, w2, roles, a, b, c, d, packed_write, prepared=None):
        ctx.shape = a.shape if prepared is None else c.shape
        batch, time, groups, streams = ctx.shape
        rank, width = w1.shape
        if (streams != 8 or width != groups * (16 if roles else 32)
                or w2.shape != (groups * (roles * 8 if roles else 28), rank)):
            raise ValueError("controller weights do not match the input groups and roles")
        bt = batch * time
        ctx.fp32_weights = w1.dtype == w2.dtype == torch.float32
        if prepared is None:
            packed = torch.empty((bt, width), dtype=torch.bfloat16, device=a.device)
            w1, w2 = _controller_pack(a, b, c, d, packed, None, w1, w2, not roles, False, ctx.fp32_weights)
        else:
            packed, w1, w2 = prepared
        z = torch.mm(packed, w1.t())
        h = z.new_empty((bt, w2.shape[1]))
        if 32 < rank <= 64 and bt % 4 == 0:
            _launch_1d(_bf_ctrl_silu_warp, bt // 4, z, h, rank, False, h.shape[1], enable_fp_fusion=False)
        else:
            _launch_1d(
                _bf_ctrl_silu_norm, triton.cdiv(bt, 16),
                z, h, bt, rank, False, 16, triton.next_power_of_2(rank), enable_fp_fusion=False,
            )
        proj = torch.mm(h, w2.t())
        ctx.roles = roles
        ctx.packed_write = packed_write
        return proj, (packed, z, h, w1, w2)

    @staticmethod
    def forward(ctx, w1, w2, roles, a, b, c, d, packed_write):
        proj, saved = _ControllerFn._project(ctx, w1, w2, roles, a, b, c, d, packed_write)
        ctx.save_for_backward(*saved)
        batch, time, groups, streams = ctx.shape
        rank = w1.shape[0]
        if packed_write:
            # The rotation scales the projection in FP32 at the point of use.
            return proj.view(batch, time, groups, 28)
        if roles:
            # The reducer consumes the original BF16 projection and produces
            # both the role reads and the FP32 feedback mean. Pass e_x back
            # to write so its two gradients can be added during unpack.
            ctx.set_materialize_grads(False)
            if not a.requires_grad:
                ctx.mark_non_differentiable(a)
            return proj.view(batch, time, roles, groups, streams), a
        parts = (a.new_empty((batch, time, groups, 12)), torch.empty_like(a), torch.empty_like(a))
        _controller_post(proj, parts, rank ** -0.5, False)
        return parts

    @staticmethod
    def backward(ctx, *grads):
        return _ControllerFn._backprop(ctx, ctx.saved_tensors, grads)

    @staticmethod
    def _backprop(ctx, saved, grads, *, private_stats=False):
        packed, z, h, w1, w2 = saved
        bt, rank = z.shape
        h_stride = h.shape[1]
        feedback = None
        if ctx.roles:
            feedback = grads[1]
            if grads[0] is None:
                return None, None, None, feedback, None, None, None, None
            if feedback is not None:
                feedback = feedback.contiguous()
        if ctx.packed_write or ctx.roles:
            dproj = grads[0].reshape(bt, w2.shape[0])
        else:
            dproj = h.new_empty((bt, w2.shape[0]))
            _controller_post(dproj, tuple(g.contiguous() for g in grads), rank ** -0.5, True)
        # Aligning dW2 permits a full tile in the read projections.
        # Incomplete output tiles may choose a different split-K reduction
        # with padding. Preserve the logical width for those weight sums.
        weight_h = h[:, :rank] if h_stride != rank and w2.shape[0] % 64 else h
        dw2 = torch.mm(dproj.t(), weight_h)
        dz = torch.mm(dproj, w2)
        width = triton.next_power_of_2(rank)
        if width == 64 and bt % 4 == 0:
            _launch_1d(_bf_ctrl_silu_warp, bt // 4, z, dz, rank, True, h_stride, enable_fp_fusion=False)
        else:
            rows = 4 if width == 64 else 16
            _launch_1d(
                _bf_ctrl_silu_norm, triton.cdiv(bt, rows),
                z, dz, bt, rank, True, rows, width, enable_fp_fusion=False,
            )
        dw1 = torch.mm(dz.t(), packed)
        # On complete 64-token tiles, consume the BF16 projection adjoint
        # in the same program that separates the per-group feature gradients.
        fused = (ctx.fp32_weights and bt % 64 == 0 and ctx.shape[2] % 4 == 0 and 16 <= rank <= 64
                and max(packed.numel(), w1.numel(), dw2.numel()) < 2**31
                and w1.is_contiguous() and dw1.is_contiguous()
                and dw2.is_contiguous() and dz.is_contiguous() and dz.numel() < 2**31)
        if fused and private_stats:
            da = torch.empty((*ctx.shape, 2), device=h.device, dtype=torch.bfloat16)
            db = None
        else:
            da = torch.empty(ctx.shape, device=h.device, dtype=torch.float32)
            db = torch.empty_like(da)
        dc = dd = None
        if not ctx.roles:
            dc = torch.empty(ctx.shape, device=h.device, dtype=torch.float32)
            dd = torch.empty_like(dc)
        if fused:
            groups = ctx.shape[2]
            tiles = (bt // 64) * (groups // 4)
            n1, n2 = w1.numel(), w2.shape[0] * rank
            fw1 = torch.empty_like(w1, dtype=torch.float32)
            fw2 = dw2.new_empty((w2.shape[0], rank), dtype=torch.float32)
            _launch_1d(
                _bf_ctrl_dfeatures, tiles + triton.cdiv(max(n1, n2), 512),
                dz, w1, da, db, dc, dd, feedback, dw1, dw2, fw1, fw2, n1, n2,
                groups, rank, not ctx.roles, 64, 64 if ctx.roles else 128, width, tiles, h_stride, dw2.shape[1],
            )
            return fw1, fw2, None, da, db, dc, dd, None
        if h_stride != rank:
            dz, dw1, dw2 = dz[:, :rank], dw1[:rank], dw2[:, :rank]
        dpacked = torch.mm(dz, w1)
        dw1, dw2 = _controller_pack(
            da, db, dc, dd, dpacked, feedback, dw1, dw2, not ctx.roles, True, ctx.fp32_weights,
        )
        return dw1, dw2, None, da, db, dc, dd, None


@torch.compiler.disable
def triton_butterfly_controller(w1, w2, roles, a, b, c=None, d=None, *, packed_write=False):
    return _ControllerFn.apply(w1, w2, roles, a, b, c, d, packed_write)


class _ReadStatsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, k: torch.Tensor, pass_input: bool):
        ex, sr, invx, xc, kc = _ReadStatsFn._stats(x, k)
        ctx.save_for_backward(xc, kc, invx)
        if pass_input:
            ctx.set_materialize_grads(False)
            if not x.requires_grad:
                ctx.mark_non_differentiable(x)
            return ex, sr, invx, x
        return ex, sr, invx

    @staticmethod
    def _stats(x, k):
        B, T, G, N, Dh = x.shape
        xc, kc = x.contiguous(), k.contiguous()
        ex = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        sr = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        invx = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
        tokens = 4 if B * T % 4 == 0 else (2 if B * T % 2 == 0 else 1)
        # Preserve the native reduction layout for short or unaligned rows.
        fold = tokens == 4 and Dh == 64 and xc.dtype == torch.bfloat16 and xc.data_ptr() % 16 == 0
        _launch_1d(
            _bf_read_stats_fwd, B * T // tokens * G,
            xc, kc, ex, sr, invx,
            G=G, N=N, DH=Dh, INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh,
            INV_SQRT_DH=Dh ** -0.5, INV_N=1.0 / N, TOKENS=tokens, FOLD=fold, num_warps=1,
        )
        return ex, sr, invx, xc, kc

    @staticmethod
    def backward(ctx, gex, gsr, _ginvx, residual=None):
        return _ReadStatsFn._backprop(ctx.saved_tensors, gex, gsr, _ginvx, residual)

    @staticmethod
    def _backprop(saved, gex, gsr, _ginvx, residual, qkv=None):
        xc, kc, invx = saved
        B, T, G, N, Dh = xc.shape
        if gex is None and gsr is None and _ginvx is None:
            return residual, None, None
        if gex is None:
            gex = invx.new_zeros((B, T, G, N))
        if gsr is None:
            gsr = invx.new_zeros((B, T, G, N))
        if residual is not None:
            residual = residual.contiguous()
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        gx = torch.empty_like(xc)
        gk_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32)
        stages = 3 if Dh == 64 and residual is not None else 2
        registers = 168 if qkv else (112 if Dh == 64 and residual is not None else None)
        inputs = qkv or ((None,) * 8 + (1.0,))
        _launch_1d(
            _bf_read_stats_bwd, n_chunks * G,
            xc, kc, invx, gex.contiguous(), gsr.contiguous(), residual, gx, gk_part, BT, *inputs, stages,
            G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, INV_N=1.0 / N,
            num_warps=1, maxnreg=registers,
        )
        return gx, _sum_partials(gk_part).to(kc.dtype), None


def _shared_role_grad(g0, g1, g2):
    # A sum over read outputs gives every role the same incoming gradient.
    # Compare the actual start addresses after making equal-shaped gradients
    # contiguous. Different offsets in a shared allocation stay independent.
    return (g0.dtype == g1.dtype == g2.dtype and g0.data_ptr() == g1.data_ptr() == g2.data_ptr()
            and not (g0.is_neg() or g1.is_neg() or g2.is_neg()))


class _ReadReduceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, rc: torch.Tensor, dr: torch.Tensor, for_sublayer: bool, projection_rank: int, write_invx):
        return _ReadReduceFn._reduce(ctx, x, rc, dr, for_sublayer, projection_rank, write_invx)

    @staticmethod
    def _reduce(ctx, x, rc, dr, for_sublayer, projection_rank, write_invx, extra=()):
        B, T, G, N, Dh = x.shape
        R = rc.shape[0]
        xc, rcc, drc = x.contiguous(), rc.contiguous(), dr.contiguous()
        u = torch.empty((R, B, T, G, Dh), device=x.device, dtype=x.dtype)
        mean = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32) if projection_rank else None
        ctx.scale = projection_rank ** -0.5 if projection_rank else 1.
        ctx.projected = bool(projection_rank)
        block_t = 4 if Dh <= 64 and B * T % 4 == 0 else 1
        # Amortize Q/K/V weight loads, keeping at least 1024 programs for latency hiding.
        tiles = B * T // block_t
        stream = R == 3 and Dh == 64 and tiles % 32 == 0 and tiles * G >= 32 * 1024
        paired = (stream and bool(projection_rank) and drc.dtype == torch.bfloat16
                  and drc.storage_offset() % 2 == 0 and xc.dtype == torch.bfloat16
                  and xc.data_ptr() % 16 == 0)
        if paired and N == 8:
            block_t = 2
            tiles = B * T // block_t
        steps = 32 if stream else 1
        read_dr = drc.view(torch.int32) if paired else drc
        _launch_1d(
            _bf_read_reduce_fwd, tiles // steps * G,
            xc, rcc, read_dr, u, mean, B * T * G * Dh, ctx.scale, G=G, N=N, DH=Dh, R=R, BLOCK_T=block_t,
            STEPS=steps, STAGES=3 if stream else 1, PAIRED=paired,
            USE_I32=max(xc.numel(), u.numel(), rcc.numel()) < (1 << 31), num_warps=1,
        )
        ctx.save_for_backward(xc, rcc, drc, write_invx, *extra)
        ctx.for_sublayer = for_sublayer
        # Splitting here lets backward consume the Q/K/V gradients directly,
        # avoiding three full-sized select_backward buffers and two additions.
        if for_sublayer:
            ctx.set_materialize_grads(False)
            outputs = (*u.unbind(0), x)
            if write_invx is not None:
                # The single-use write returns y and inv_y with either
                # a standalone FP32 dM or a BF16 (dM, dSY) pair. Separate
                # views let autograd carry both formats without a cast.
                outputs += (write_invx[..., None].expand(B, T, G, N), x.select(-2, 0), write_invx, x[..., :2])
            return (*outputs, mean) if mean is not None else outputs
        return u

    @staticmethod
    def backward(ctx, *grads):
        return _ReadReduceFn._backprop(ctx, ctx.saved_tensors, grads)

    @staticmethod
    def _backprop(ctx, saved, grads, *, params_only=False):
        xc, rcc, drc, invx = saved
        B, T, G, N, Dh = xc.shape
        R, BT = rcc.shape[0], B * T
        dmean = None
        if ctx.projected:
            grads, dmean = grads[:-1], grads[-1]
            if dmean is not None:
                dmean = dmean.contiguous()
        gm = y = invy = None
        unused = False
        if ctx.for_sublayer:
            gu, residual = grads[:R], grads[R]
            if invx is not None:
                gm, y, invy, gm_packed = grads[R + 1:]
                if gm_packed is not None:
                    gm = gm_packed
            unused = all(g is None for g in gu)
            if unused and gm is None:
                gdr = None
                if dmean is not None:
                    # Only the mean output participated in the loss.
                    gdr = ((dmean / R) * ctx.scale).to(drc.dtype).unsqueeze(2).expand_as(drc)
                return residual, None, gdr, None, None, None
            if any(g is None for g in gu):
                gu = tuple(g if g is not None else xc.new_zeros((B, T, G, Dh)) for g in gu)
            if residual is not None:
                residual = residual.contiguous()
        else:
            gu, residual = grads[0].unbind(0), None
        gu0 = gu[0].contiguous()
        gu1 = gu[1].contiguous() if R == 3 else None
        gu2 = gu[2].contiguous() if R == 3 else None
        shared = R == 3 and _shared_role_grad(gu0, gu1, gu2)
        if shared:
            # X * dU and its sums over columns and tokens are identical
            # across roles. Keep all three projections for dX.
            gu1 = gu2 = None
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        gx = None if params_only else torch.empty_like(xc)
        gdr = torch.empty_like(drc)
        grc_part = torch.empty((n_chunks, 1 if shared else R, G, N, Dh), device=xc.device, dtype=torch.float32)
        # The paired path folds the eight-column BF16 vectors directly
        # in registers. Unaligned activations keep the generic reduction.
        aligned = (Dh == 64 and ctx.projected and drc.dtype == torch.bfloat16
                   and drc.storage_offset() % 2 == 0 and xc.dtype == torch.bfloat16
                   and xc.data_ptr() % 16 == 0)
        paired = R == 3 and aligned
        read_dr = drc.view(torch.int32) if paired else drc
        metadata = (aligned and not params_only and gm is not None and gm.dtype == torch.bfloat16
                    and dmean is not None)
        if metadata:
            metadata = (residual is not None and residual.dtype == torch.bfloat16
                        and residual.data_ptr() % 16 == 0)
        # Four stages suffice with the grouped Q/K/V and Y transfer.
        # The shared role gradient uses the two independent row loads.
        stages = 4 if params_only else (3 if Dh == 64 else 1)
        if metadata and R == 3:
            stages = 5 if shared else 4
        _launch_1d(
            _bf_read_reduce_bwd, n_chunks * G,
            xc, rcc, read_dr, gu0, gu1, gu2, residual, gx, gdr, grc_part, dmean, BT, ctx.scale,
            gm, y, invx, invy,
            G=G, N=N, DH=Dh, R=R, CHUNK_T=chunk_t, FULL=BT % chunk_t == 0,
            USE_I32=max(xc.numel(), grc_part.numel()) < (1 << 31),
            STAGES=stages, PAIRED=paired, META=metadata, num_warps=1,
            maxnreg=168 if gm is not None and R == 3 and not metadata else None,
        )
        if unused:
            return gx, None, gdr if dmean is not None else None, None, None, None
        grc = _sum_partials(grc_part).to(rcc.dtype)
        if shared:
            grc = grc.expand_as(rcc).contiguous()
        return gx, grc, gdr, None, None, None


class _InitialQkvFn(torch.autograd.Function):
    """Combine the first QKV read and its own input statistics."""

    @staticmethod
    def forward(ctx, x, k, rc, w1, w2):
        ex, sr, invx, xc, kc = _ReadStatsFn._stats(x, k)
        proj, controller = _ControllerFn._project(ctx, w1, w2, 3, ex, sr, None, None, False)
        dr = proj.view(*x.shape[:2], 3, *x.shape[2:4])
        outputs = _ReadReduceFn._reduce(ctx, xc, rc, dr, True, w1.shape[0], invx, (kc, *controller))
        # Keep the public inverse RMS separate from the private inv_y edge.
        return (*outputs, invx.view_as(invx), ex)

    @staticmethod
    def backward(ctx, *grads):
        xc, rc, dr, invx, k, *controller = ctx.saved_tensors
        reads, dinv, feedback = grads[:-2], grads[-2], grads[-1]
        qkv = None
        # The delayed dX needs all three upstream gradients and the
        # single-use write factors. Partial reads keep the ordinary path.
        gu0, gu1, gu2, residual, gm, y, invy, gm_packed, dmean = reads
        if gm_packed is not None:
            gm = gm_packed
        if (all(t is not None for t in (gu0, gu1, gu2, residual, gm, y, invy))
                and dr.storage_offset() % 2 == 0):
            gu = (gu0.contiguous(), gu1.contiguous(), gu2.contiguous())
            factors = (gu[0], None, None) if _shared_role_grad(*gu) else gu
            qkv = (rc, dr.view(torch.int32), *factors, gm.contiguous(), y.contiguous(), invy.contiguous(), ctx.scale)
            # Only dR and the projection gradient are needed before the
            # controller. Keep the residual and factors for the statistics.
            reads = (*gu, None, None, None, None, None, dmean)
        dx, drc, dproj, _, _, _ = _ReadReduceFn._backprop(
            ctx, (xc, rc, dr, invx), reads, params_only=qkv is not None,
        )
        dw1, dw2, _, dex, dsr, _, _, _ = _ControllerFn._backprop(ctx, controller, (dproj, feedback))
        dx, dk, _ = _ReadStatsFn._backprop(
            (xc, k, invx), dex, dsr, dinv, residual if qkv else dx, qkv,
        )
        return dx, dk, drc, dw1, dw2


@torch.compiler.disable
def triton_butterfly_initial_qkv(x, k, rc, w1, w2):
    outputs = _InitialQkvFn.apply(x, k, rc, w1, w2)
    return outputs[:3], outputs[3:8], outputs[8], outputs[9], outputs[10]


class _WriteStatsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, y: torch.Tensor, k: torch.Tensor, invx: torch.Tensor, pass_inputs: bool, *factors):
        ctx.defer_dx = bool(factors)
        m, sy, saved = _WriteStatsFn._stats(x, y, k, invx)
        ctx.save_for_backward(*saved)
        # Route the downstream write through the same node so the two
        # gradients can be combined in registers, without mutating either.
        return (m, sy, saved[0], saved[1]) if pass_inputs else (m, sy)

    @staticmethod
    def _stats(x, y, k, invx):
        B, T, G, N, Dh = x.shape
        xc, yc, kc, invxc = x.contiguous(), y.contiguous(), k.contiguous(), invx.contiguous()
        m = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        sy = torch.empty((B, T, G, N), device=x.device, dtype=torch.float32)
        invy = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
        rows = 2 if (B * T) % 2 == 0 else 1
        if Dh == 64 and xc.dtype == yc.dtype == torch.bfloat16 and (B * T) % 4 == 0:
            rows = 4
        _launch_1d(
            _bf_write_stats_fwd, B * T // rows * G,
            xc, yc, kc, invxc, m, sy, invy,
            G=G, N=N, DH=Dh, INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, ROWS=rows, FOLD=False, num_warps=1,
        )
        return m, sy, (xc, yc, kc, invxc, invy)

    @staticmethod
    def _pack(x, y, k, invx, ex, mean, w1, w2):
        # Only the packed write owns both the statistics and the projection.
        # Pack directly at the BF16 boundary, preserving FP32 public stats.
        b, t, g, n, dh = x.shape
        bt = b * t
        block = 512
        size = bt * g * n
        n1, n2 = w1.numel(), w2.numel()
        if (dh != 64 or bt % 4 or size % block or max(size * 4, n1, n2) >= 2**31
                or w1.dtype != torch.float32 or w2.dtype != torch.float32
                or not w1.is_contiguous() or not w2.is_contiguous()):
            m, sy, saved = _WriteStatsFn._stats(x, y, k, invx)
            return m, sy, saved, None

        xc, yc, kc, invxc = x.contiguous(), y.contiguous(), k.contiguous(), invx.contiguous()
        invy = torch.empty((b, t, g), device=x.device, dtype=torch.float32)
        packed = x.new_empty((bt, g * n * 4), dtype=torch.bfloat16)
        out1 = torch.empty_like(w1, dtype=torch.bfloat16)
        out2, pad_rank = _controller_w2_buffer(w2, bt, g)
        n2 = out2.numel()
        stats, feedback = bt // 4 * g, size // block
        # A misaligned activation changes the native FP32 reduction order.
        fold = xc.dtype == torch.bfloat16 and xc.data_ptr() % 16 == 0
        _launch_1d(
            _bf_write_pack_fwd, stats + feedback + triton.cdiv(max(n1, n2), block),
            xc, yc, kc, invxc, packed, invy, ex, mean, w1, w2, out1, out2, n1, n2,
            g, dh, 1.0 / dh, dh ** -0.5, stats, feedback, block, fold, pad_rank, num_warps=1,
        )
        return None, None, (xc, yc, kc, invxc, invy), (packed, out1, out2)

    @staticmethod
    def backward(ctx, gm, gsy, gx_write=None, gy_write=None):
        return _WriteStatsFn._backprop(ctx, ctx.saved_tensors, gm, gsy, gx_write, gy_write)

    @staticmethod
    def _backprop(ctx, saved, gm, gsy, gx_write, gy_write):
        xc, yc, kc, invxc, invy = saved
        B, T, G, N, Dh = xc.shape
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        gx = None if ctx.defer_dx else torch.empty_like(xc)
        gy = torch.empty_like(yc)
        gm = gm.contiguous()
        gk_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32)
        _launch_1d(
            _bf_write_stats_bwd, n_chunks * G,
            xc, yc, kc, invxc, invy, gm, None if gsy is None else gsy.contiguous(), gx, gy, gk_part, BT,
            gx_write.contiguous() if gx_write is not None and not ctx.defer_dx else None,
            gy_write.contiguous() if gy_write is not None else None,
            G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
            FULL_I32=ctx.defer_dx and BT % chunk_t == 0 and xc.numel() < (1 << 31),
            INV_NDH=1.0 / (N * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5, num_warps=1,
        )
        gk = _sum_partials(gk_part).to(kc.dtype)
        if ctx.defer_dx:
            # The SO(8) gradient passes through unchanged. ReadReduce
            # reconstructs the WriteStats contribution before adding its own.
            return gx_write, gy, gk, None, None, gm, yc, invy
        return gx, gy, gk, None, None


def _bf_controller_rows(t):
    # Keep the row stride of post.split() views. Other layouts may require a copy.
    if (t.ndim == 4 and t.stride(-1) == 1 and t.stride(1) == t.size(2) * t.stride(2)
            and t.stride(0) == t.size(1) * t.stride(1)):
        return t
    return t.clone(memory_format=torch.contiguous_format)


def _make_trig_table(device, scale):
    table = torch.empty((65536, 2), device=device, dtype=torch.float32)
    _launch_1d(_bf_trig_table, 256, table, scale, 256)
    return table


@lru_cache(maxsize=8)
def _stream_trig_table(device, stream, scale):
    # Stream ordering makes the initialization visible without a host
    # synchronization. Only immutable FP32 function values are cached.
    return _make_trig_table(device, scale)


class _BfWriteNextStatsFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, theta, wc, dw, ggate, next_k, reverse_bf: bool, projection_scale):
        result, saved = _BfWriteNextStatsFn._write(
            ctx, x, y, theta, wc, dw, ggate, next_k, reverse_bf, projection_scale, theta.requires_grad,
        )
        ctx.save_for_backward(*saved)
        return result

    @staticmethod
    def _write(ctx, x, y, theta, wc, dw, ggate, next_k, reverse_bf, projection_scale, save_angles):
        B, T, G, N, Dh = x.shape
        assert N == 8
        has_next = next_k is not None
        xc, yc = x.contiguous(), y.contiguous()
        ctx.packed_write = projection_scale is not None
        ctx.scale = projection_scale if ctx.packed_write else 1.0
        # Prepare trig values once for the register-heavy DH64 backward.
        ctx.prepared = (
            ctx.packed_write and Dh == 64 and save_angles
            and theta.dtype == torch.bfloat16 and theta.is_contiguous()
        )
        # With next statistics the backward warp has room for the entire
        # BF16 projection alongside the stats. Retaining 56 instead of 128
        # bytes per group pays for a stream-local 512 KiB table.
        saved = table = None
        if (ctx.prepared and has_next and B * T * G >= 8192
                and torch.version.cuda is not None and theta.data_ptr() % 4 == 0):
            # Keep allocations made during graph capture or inference local.
            if torch.cuda.is_current_stream_capturing() or torch.is_inference_mode_enabled():
                table = _make_trig_table(x.device, ctx.scale)
            else:
                table = _stream_trig_table(x.device, torch.cuda.current_stream(x.device), ctx.scale)
            thc, dwc, gc = theta, None, None
        elif ctx.prepared:
            saved = torch.empty((B, T, G, 32), device=x.device, dtype=torch.float32)
            thc, dwc, gc = theta, None, None
        elif ctx.packed_write:
            thc, dwc, gc = theta.split((12, 8, 8), dim=-1)
        else:
            thc, dwc, gc = map(_bf_controller_rows, (theta, dw, ggate))
        wcc = wc.contiguous()
        nkc = next_k.contiguous() if has_next else wcc
        xo = torch.empty_like(xc)
        if has_next:
            nex = torch.empty((B, T, G, 8), device=x.device, dtype=torch.float32)
            nsr = torch.empty((B, T, G, 8), device=x.device, dtype=torch.float32)
            ninv = torch.empty((B, T, G), device=x.device, dtype=torch.float32)
        else:
            nex = nsr = ninv = xo
        _launch_1d(
            _bf_bf_write_nextstats_fwd, B * T * G,
            xc, yc, thc, wcc, dwc, gc, nkc, saved, xo, nex, nsr, ninv, table,
            G=G, DH=Dh, INV_NDH=1.0 / (8 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
            ST=thc.stride(-2), SW=0 if ctx.prepared else dwc.stride(-2),
            SG=0 if ctx.prepared else gc.stride(-2), SCALE=ctx.scale, PREPARED=ctx.prepared,
        )
        if saved is not None:
            thc = saved
        ctx.has_next = has_next
        ctx.reverse_bf = reverse_bf
        if has_next:
            return (xo, nex, nsr, ninv), (xc, yc, thc, wcc, dwc, gc, nkc, xo, ninv, table)
        return xo, (xc, yc, thc, wcc, dwc, gc)

    @staticmethod
    def backward(ctx, *grads):
        return _BfWriteNextStatsFn._backprop(ctx, ctx.saved_tensors, grads)

    @staticmethod
    def _backprop(ctx, saved, grads):
        has_next, reverse_bf = ctx.has_next, ctx.reverse_bf
        if has_next:
            xc, yc, thc, wcc, dwc, gc, nkc, xo, ninv, table = saved
            go, gnex, gnsr = grads[0].contiguous(), grads[1].contiguous(), grads[2].contiguous()
        else:
            xc, yc, thc, wcc, dwc, gc = saved
            table = None
            nkc = xo = ninv = wcc
            go = grads[0].contiguous()
            gnex = gnsr = go
        B, T, G, N, Dh = xc.shape
        BT = B * T
        chunk_t, n_chunks = _pick_bwd_chunk(BT)
        # At 160 or 168 registers/thread, SM90 can hold 12 single-warp CTAs per SM.
        # Split short grids to keep roughly two waves of work in flight.
        if Dh == 64 and chunk_t == 64 and n_chunks * G < 4096:
            chunk_t = 32
            n_chunks = triton.cdiv(BT, chunk_t)
        gx = torch.empty_like(xc)
        gy = torch.empty_like(yc)
        if ctx.packed_write:
            # Store the scaled gradients directly in the controller GEMM layout.
            dproj = thc.new_empty((B, T, G, 28), dtype=torch.bfloat16 if ctx.prepared else thc.dtype)
            gth, gdw, gg = dproj.split((12, 8, 8), dim=-1)
        else:
            gth = torch.empty_like(thc, memory_format=torch.contiguous_format)
            gdw = torch.empty_like(dwc, memory_format=torch.contiguous_format)
            gg = torch.empty_like(gc, memory_format=torch.contiguous_format)
        gwc_part = torch.empty((n_chunks, G, 8, Dh), device=xc.device, dtype=torch.float32)
        gnk_part = torch.empty((n_chunks, G, 8, Dh), device=xc.device, dtype=torch.float32) if has_next else gwc_part
        if table is not None:
            # Reinterpret pairs as words to match the statistics pointers.
            thc = thc.view(-1, 28).view(torch.float32)
        _launch_1d(
            _bf_bf_write_nextstats_bwd, n_chunks * G,
            xc, yc, thc, wcc, dwc, gc, nkc, xo, ninv,
            go, gnex, gnsr,
            gx, gy, gth, gdw, gg, gwc_part, gnk_part, BT, table,
            G=G, DH=Dh, CHUNK_T=chunk_t,
            INV_NDH=1.0 / (8 * Dh), INV_DH=1.0 / Dh, INV_SQRT_DH=Dh ** -0.5,
            REVERSE_BF=reverse_bf, HAS_NEXT=has_next, num_warps=1,
            ST=thc.stride(-2), SW=0 if ctx.prepared else dwc.stride(-2),
            SG=0 if ctx.prepared else gc.stride(-2), SCALE=ctx.scale, PREPARED=ctx.prepared,
            PACKED=ctx.packed_write,
            # The terminal rotation stages only X and GO. With a following
            # layer, the saved output must also start on a 16-byte boundary.
            WORDS=(ctx.prepared and torch.version.cuda is not None
                   and xc.dtype == go.dtype == torch.bfloat16
                   and (xc.data_ptr() | go.data_ptr()) % 16 == 0
                   and (not has_next or (table is not None and xo.data_ptr() % 16 == 0))),
            # The last sublayer has no next-statistics adjoints to keep live.
            maxnreg=168 if table is not None else ((160 if has_next else 128) if Dh == 64 else None),
        )
        if has_next:
            gwc, gnk = _sum_partials(gwc_part, gnk_part)
            gwc, gnk = gwc.to(wcc.dtype), gnk.to(nkc.dtype)
        else:
            gwc, gnk = _sum_partials(gwc_part).to(wcc.dtype), None
        if ctx.packed_write:
            return gx, gy, dproj, gwc, None, None, gnk, None, None
        return gx, gy, gth, gwc, gdw, gg, gnk, None, None


class _PackedWriteFn(torch.autograd.Function):
    """Single-use write feedback with one set of saved activation tensors."""

    @staticmethod
    def forward(ctx, x, y, k, invx, ex, mean, w1, w2, wc, next_k, reverse_bf, *factors):
        # The intermediate stats and projection are private to this call.
        # Only the final activation and next read stats need autograd edges.
        ctx.defer_dx = True
        m, sy, stats, prepared = _WriteStatsFn._pack(x, y, k, invx, ex, mean, w1, w2)
        post, controller = _ControllerFn._project(ctx, w1, w2, 0, m, sy, ex, mean, True, prepared)
        result, rotation = _BfWriteNextStatsFn._write(
            ctx, stats[0], stats[1], post.view(*x.shape[:3], 28), wc, None, None,
            next_k, reverse_bf, w1.shape[0] ** -0.5, True,
        )
        # The rotation consumes exactly the contiguous x and y in stats.
        if ctx.has_next:
            # The public inverse RMS has no adjoint. Avoid allocating its
            # zero gradient on every write in a chain.
            ctx.set_materialize_grads(False)
        ctx.save_for_backward(*stats, *controller, *rotation[2:])
        return result

    @staticmethod
    def backward(ctx, *grads):
        saved = ctx.saved_tensors
        stats, controller = saved[:5], saved[5:10]
        rotation = stats[:2] + saved[10:]
        if ctx.has_next and any(g is None for g in grads[:3]):
            # Partial consumers can omit the residual or either statistic.
            x, invx = rotation[7:9]
            go, de, ds = grads[:3]
            shape = x.shape[:-1]
            grads = (torch.zeros_like(x) if go is None else go,
                     invx.new_zeros(shape) if de is None else de,
                     invx.new_zeros(shape) if ds is None else ds)
        dx, dy, dpost, dwc, _, _, dnext, _, _ = _BfWriteNextStatsFn._backprop(ctx, rotation, grads)
        dw1, dw2, _, dm, dsy, dex, dmean, _ = _ControllerFn._backprop(ctx, controller, (dpost,), private_stats=True)
        dx, dy, dk, _, _, gm, y, invy = _WriteStatsFn._backprop(ctx, stats, dm, dsy, dx, dy)
        factors = (None, y, invy, gm) if dsy is None else (gm, y, invy, None)
        return dx, dy, dk, None, dex, dmean, dw1, dw2, dwc, dnext, None, *factors


@torch.compiler.disable
def triton_butterfly_packed_write(x, y, k, invx, ex, mean, w1, w2, wc, next_k, reverse_bf, factors):
    return _PackedWriteFn.apply(x, y, k, invx, ex, mean, w1, w2, wc, next_k, reverse_bf, *factors)


@torch.compiler.disable
def triton_butterfly_read_stats(x: torch.Tensor, k: torch.Tensor, *, pass_input: bool = False):
    return _ReadStatsFn.apply(x, k, pass_input)

@torch.compiler.disable
def triton_butterfly_read_reduce(
    x: torch.Tensor, rc: torch.Tensor, dr: torch.Tensor, *, for_sublayer: bool = False, projection_rank: int = 0,
    write_invx=None,
):
    """Optionally consume an unscaled projection and return the FP32 mean for write feedback."""
    if projection_rank and (not for_sublayer or rc.shape[0] not in (1, 3)):
        raise ValueError("packed projections require a sublayer with one or three roles")
    if rc.shape[0] not in (1, 3):
        # The optimized adjoint takes exactly one or three upstream gradients.
        from .naive import butterfly_read_reduce_ref
        u = butterfly_read_reduce_ref(x, rc, dr)
        return (*u.unbind(0), x) if for_sublayer else u
    outputs = _ReadReduceFn.apply(x, rc, dr, for_sublayer, projection_rank, write_invx)
    if for_sublayer and write_invx is not None:
        roles = rc.shape[0]
        return (*outputs[:roles], outputs[roles:roles + 5], *outputs[roles + 5:])
    return outputs

@torch.compiler.disable
def triton_butterfly_write_stats(
    x: torch.Tensor, y: torch.Tensor, k: torch.Tensor, invx: torch.Tensor, *, pass_inputs: bool = False, factors=(),
):
    """Optionally return x and y alongside the statistics to fuse the downstream write gradients."""
    return _WriteStatsFn.apply(x, y, k, invx, pass_inputs, *factors[:3])

@torch.compiler.disable
def triton_butterfly_bf_write_nextstats(x, y, theta, wc, dw, ggate, next_k, reverse_bf: bool):
    return _BfWriteNextStatsFn.apply(x, y, theta, wc, dw, ggate, next_k, reverse_bf, None)


@torch.compiler.disable
def triton_butterfly_projected_write(x, y, post, wc, next_k, reverse_bf: bool, rank: int):
    return _BfWriteNextStatsFn.apply(x, y, post, wc, None, None, next_k, reverse_bf, rank ** -0.5)


if HAS_TRITON:
    @triton.jit
    def _bf_readout_fwd(X, R, OUT, G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, ROWS: tl.constexpr):
        """Fused ButterflyReadout: collapses [BT, G, N, DH] -> [BT, G*DH] without FP32 8-stream materialization."""
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        n_offs = tl.arange(0, N)
        if DH == 64:
            # Match the two-warp reduction tree: fold stream pairs at
            # distances 2, 1, 4 using a register sum and two shuffles.
            n_offs = (n_offs // 4) * 2 + (n_offs % 4) // 2 + (n_offs % 2) * 4
        d_offs = tl.arange(0, DH)
        tile = n_offs[:, None] * DH + d_offs[None, :]
        r = tl.load(R + g * (N * DH) + tile).to(tl.float32)
        # Consecutive tokens share the same per-group readout weights.
        first = (pid // G) * ROWS * G + g
        for i in range(ROWS):
            row = first + i * G
            x = tl.load(X + row * (N * DH) + tile).to(tl.float32)
            out = tl.sum(x * r, axis=0)
            tl.store(OUT + row * DH + d_offs, out.to(tl.bfloat16))

    @triton.jit
    def _bf_readout_bwd(X, R, GO, GX, GR_PART, BT, G: tl.constexpr, N: tl.constexpr, DH: tl.constexpr, CHUNK_T: tl.constexpr, UNROLL: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        g = pid % G
        cid = pid // G
        t0 = cid * CHUNK_T
        t1 = tl.minimum(t0 + CHUNK_T, BT)
        n_offs = tl.arange(0, N)
        d_offs = tl.arange(0, DH)
        tile = n_offs[:, None] * DH + d_offs[None, :]
        r = tl.load(R + g * (N * DH) + tile).to(tl.float32)
        gr_acc = tl.zeros((N, DH), dtype=tl.float32)
        for ti in range(t0, t1, UNROLL):
            for offset in tl.static_range(UNROLL):
                row = (ti + offset) * G + g
                x = tl.load(X + row * (N * DH) + tile).to(tl.float32)
                go = tl.load(GO + row * DH + d_offs).to(tl.float32)
                gr_acc += x * go[None, :]
                tl.store(GX + row * (N * DH) + tile, (r * go[None, :]).to(tl.bfloat16))
        tl.store(GR_PART + (cid * G + g) * (N * DH) + tile, gr_acc)

    class _ButterflyReadoutFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, r: torch.Tensor):
            B, T, G, N, Dh = x.shape
            xc, rc = x.contiguous(), r.contiguous()
            out = torch.empty((B, T, G * Dh), device=x.device, dtype=x.dtype)
            rows = 4 if Dh == 64 and (B * T) % 4 == 0 else 1
            _launch_1d(
                _bf_readout_fwd, B * T // rows * G,
                xc, rc, out, G=G, N=N, DH=Dh, ROWS=rows, num_warps=1 if Dh == 64 else 2,
            )
            ctx.r_dtype = r.dtype
            ctx.save_for_backward(xc, rc)
            return out

        @staticmethod
        def backward(ctx, go: torch.Tensor):
            xc, rc = ctx.saved_tensors
            B, T, G, N, Dh = xc.shape
            BT = B * T
            chunk_t, n_chunks = _pick_bwd_chunk(BT)
            gx = torch.empty_like(xc)
            gr_part = torch.empty((n_chunks, G, N, Dh), device=xc.device, dtype=torch.float32)
            full_tiles = N == 8 and Dh == 64 and BT % chunk_t == 0 and chunk_t % 4 == 0
            _launch_1d(
                _bf_readout_bwd, n_chunks * G,
                xc, rc, go.contiguous(), gx, gr_part, BT, G=G, N=N, DH=Dh, CHUNK_T=chunk_t,
                UNROLL=4 if full_tiles else 1, num_warps=4 if full_tiles else 2,
            )
            return gx, _sum_partials(gr_part).to(ctx.r_dtype)

    def triton_butterfly_readout(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5 or x.shape[2:] != r.shape or x.device != r.device:
            raise ValueError("Butterfly readout weights must match [groups, streams, head_dim] on the input device")
        if (not can_use_butterfly_triton(x) or x.dtype != torch.bfloat16 or not x.numel()
                or x.device.index != torch.cuda.current_device()):
            return (x.float() * r.float()).sum(dim=-2).to(x.dtype).flatten(-2)
        return _ButterflyReadoutFn.apply(x, r)
else:
    def triton_butterfly_readout(x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        b, t, g, _, dh = x.shape
        return (x.float() * r.float()).sum(dim=-2).to(x.dtype).reshape(b, t, g * dh)
