"""Internal BF16 matrix products for residuals with small coefficient banks."""

import torch
import triton
import triton.language as tl

from flash_residuals.utils.precision import should_use_blas


@triton.jit
def _product(A, B, C, M, N, K, AB, AM, AK, BB, BK, BN,
             TM: tl.constexpr, TN: tl.constexpr, TK: tl.constexpr, SLICED: tl.constexpr):
    # One CTA owns each output tile, including the complete K reduction.
    pid = tl.program_id(0)
    tiles = tl.cdiv(M, TM) * tl.cdiv(N, TN)
    batch = (pid // tiles).to(tl.int64)
    tile = pid % tiles
    i = (tile // tl.cdiv(N, TN)) * TM + tl.arange(0, TM).to(tl.int64)
    j = (tile % tl.cdiv(N, TN)) * TN + tl.arange(0, TN).to(tl.int64)
    acc = tl.zeros((TM, TN), tl.float32)
    other = tl.zeros((TM, TN), tl.float32)
    for start in range(0, K, 2 * TK if SLICED else TK):
        k = start + tl.arange(0, TK).to(tl.int64)
        a = tl.load(A + batch * AB + i[:, None] * AM + k[None, :] * AK,
                    (i[:, None] < M) & (k[None, :] < K), 0.)
        b = tl.load(B + batch * BB + k[:, None] * BK + j[None, :] * BN,
                    (k[:, None] < K) & (j[None, :] < N), 0.)
        acc = tl.dot(a, b, acc=acc)
        if SLICED:
            # Ampere's sliced 64x64 GEMM interleaves two 32-wide reductions.
            k2 = k + TK
            a2 = tl.load(A + batch * AB + i[:, None] * AM + k2[None, :] * AK,
                         (i[:, None] < M) & (k2[None, :] < K), 0.)
            b2 = tl.load(B + batch * BB + k2[:, None] * BK + j[None, :] * BN,
                         (k2[:, None] < K) & (j[None, :] < N), 0.)
            other = tl.dot(a2, b2, acc=other)
    if SLICED:
        acc += other
    tl.store(C + (batch * M + i[:, None]) * N + j[None, :], acc, (i[:, None] < M) & (j[None, :] < N))


def thin_mm(a, b, *, sliced=False):
    """Internal mm/bmm. Determinism may be requested only after forward."""
    if should_use_blas(require_determinism=sliced):
        product = torch.mm if a.ndim == 2 else torch.bmm
        # A surrounding FP16 autocast must not change the BF16 saved operand.
        if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != a.dtype:
            with torch.autocast("cuda", enabled=False):
                return product(a, b)
        return product(a, b)
    batch = a.shape[0] if a.ndim == 3 else 1
    m, k, n = a.size(-2), a.size(-1), b.size(-1)
    c = a.new_empty((*a.shape[:-1], n))
    tm, tn, tk = (min(64, max(16, triton.next_power_of_2(v))) for v in (m, n, k))
    if sliced:
        tk = 32
    grid = (batch * triton.cdiv(m, tm) * triton.cdiv(n, tn),)
    _product[grid](a, b, c, m, n, k, a.stride(0) if a.ndim == 3 else 0, *a.stride()[-2:],
                   b.stride(0) if b.ndim == 3 else 0, *b.stride()[-2:], tm, tn, tk, sliced)
    return c
