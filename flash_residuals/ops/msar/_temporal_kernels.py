"""Causal K4/8/12 training kernels, adapted from the xHC implementation.

Use the native [B, T, C] input and [B, T, 4, C] output layouts throughout.
A lane owns a channel across consecutive tokens, so overlapping windows use
the same registers. Taps are packed in [24, C] order across the three widths.
"""

# Copyright (c) 2019-2025, NVIDIA CORPORATION. All rights reserved.
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Source SHA256: dcb2f90d9e90b64e760659206113098be8b81dcf4fe020f7f4fd2269b9bbf79d
from __future__ import annotations

from flash_residuals.utils.precision import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _temporal_pack(W0, W1, W2, Taps, C: tl.constexpr, BC: tl.constexpr):
        # Transpose and round all three master parameters in one launch.
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        tap = tl.program_id(1)
        if tap < 4:
            w = tl.load(W0 + 4 * c + tap, c < C, 0.).to(tl.bfloat16)
        elif tap < 12:
            w = tl.load(W1 + 8 * c + tap - 4, c < C, 0.).to(tl.bfloat16)
        else:
            w = tl.load(W2 + 12 * c + tap - 12, c < C, 0.).to(tl.bfloat16)
        tl.store(Taps + tap * C + c, w, c < C)

    @triton.jit
    def _temporal_fwd(X, W, Out, T: tl.constexpr, C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        start = tl.program_id(1) * BT
        row = tl.program_id(2) * T + start
        full: tl.constexpr = BT >= 11 and (T % BT == 0 and C % BC == 0)
        live = c < C
        taps = ()
        for r in tl.static_range(24):
            taps += (tl.load(W + r * C + c, None if full else live),)
        # Keep the shared window in BF16 until it enters a dot product.
        # On full tiles all eleven halo samples have the same predicate.
        window = ()
        for i in tl.static_range(-11, BT):
            src = X + (row + i) * C + c
            if not full:
                valid = live & (start + i >= 0) & (start + i < T)
                window += (tl.load(src, valid, 0.),)
            elif i < 0:
                window += (tl.load(src, start > 0, 0.),)
            else:
                window += (tl.load(src),)

        for i in tl.static_range(BT):
            valid = None if full else live & (start + i < T)
            out = Out + (row + i) * 4 * C + c
            tl.store(out, window[i + 11], valid)
            a = tl.full((BC,), 0., tl.float32)
            b = tl.full((BC,), 0., tl.float32)
            d = tl.full((BC,), 0., tl.float32)
            for r in tl.static_range(12):
                v = window[i + r].to(tl.float32)
                if r >= 8:
                    a += v * taps[r - 8].to(tl.float32)
                if r >= 4:
                    b += v * taps[r].to(tl.float32)
                d += v * taps[12 + r].to(tl.float32)
            tl.store(out + C, a, valid)
            tl.store(out + 2 * C, b, valid)
            tl.store(out + 3 * C, d, valid)

    @triton.jit
    def _temporal_dx(Grad, W, DX, T: tl.constexpr, C: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        start = tl.program_id(1) * BT
        row = tl.program_id(2) * T + start
        live = c < C
        acc = ()
        for i in tl.static_range(BT):
            acc += (tl.full((BC,), 0., tl.float32),)
        for branch in tl.static_range(3):
            # Reverse convolution uses a right halo for the output gradients.
            taps = ()
            for r in tl.static_range(4 * (branch + 1)):
                tap = 2 * branch * (branch + 1) + r
                taps += (tl.load(W + tap * C + c, live, 0.).to(tl.float32),)
            window = ()
            for i in tl.static_range(BT + 4 * (branch + 1) - 1):
                ptr = Grad + ((row + i) * 4 + branch + 1) * C + c
                window += (tl.load(ptr, live & (start + i < T), 0.).to(tl.float32),)
            updated = ()
            for i in tl.static_range(BT):
                a = acc[i]
                for r in tl.static_range(4 * (branch + 1)):
                    a += window[i + 4 * (branch + 1) - 1 - r] * taps[r]
                updated += (a,)
            acc = updated
        for i in tl.static_range(BT):
            valid = live & (start + i < T)
            direct = tl.load(Grad + (row + i) * 4 * C + c, valid, 0.)
            # Match the BF16 rounding before the raw-stream residual add.
            tl.store(DX + (row + i) * C + c, acc[i].to(tl.bfloat16) + direct, valid)

    @triton.jit
    def _temporal_dw_partial(X, Grad, Partial, T: tl.constexpr, C: tl.constexpr,
                             BT: tl.constexpr, BC: tl.constexpr, STEP: tl.constexpr):
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        tile = tl.program_id(1)
        start = tile * BT
        row = tl.program_id(2) * T + start
        live = c < C
        acc = ()
        for r in tl.static_range(24):
            acc += (tl.full((BC,), 0., tl.float32),)
        # Carry the eleven preceding samples across iterations for all branches.
        window = ()
        for i in tl.static_range(-11, 0):
            window += (tl.load(X + (row + i) * C + c, live & (start + i >= 0), 0.).to(tl.float32),)
        for t in range(0, BT, STEP):
            for i in tl.static_range(STEP):
                valid = live & (start + t + i < T)
                sample = tl.load(X + (row + t + i) * C + c, valid, 0.).to(tl.float32)
                window += (sample,)
                ptr = Grad + (row + t + i) * 4 * C + c
                g0 = tl.load(ptr + C, valid, 0.).to(tl.float32)
                g1 = tl.load(ptr + 2 * C, valid, 0.).to(tl.float32)
                g2 = tl.load(ptr + 3 * C, valid, 0.).to(tl.float32)
                updated = ()
                for r in tl.static_range(4):
                    updated += (acc[r] + window[8 + r] * g0,)
                for r in tl.static_range(8):
                    updated += (acc[4 + r] + window[4 + r] * g1,)
                for r in tl.static_range(12):
                    updated += (acc[12 + r] + window[r] * g2,)
                acc = updated
                window = window[1:]
        p = tl.program_id(2) * tl.num_programs(1) + tile
        for r in tl.static_range(24):
            tl.store(Partial + (p * 24 + r) * C + c, acc[r], live)

    @triton.jit
    def _temporal_dw_reduce(Partial, DW0, DW1, DW2, N: tl.constexpr, C: tl.constexpr,
                            BN: tl.constexpr, BC: tl.constexpr):
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        tap = tl.program_id(1)
        p = tl.arange(0, BN)
        mask = (p[:, None] < N) & (c[None, :] < C)
        vals = tl.load(Partial + (p[:, None] * 24 + tap) * C + c[None, :], mask, 0.)
        dw = tl.sum(vals, axis=0).to(tl.bfloat16)
        if tap < 4:
            tl.store(DW0 + 4 * c + tap, dw, c < C)
        elif tap < 12:
            tl.store(DW1 + 8 * c + tap - 4, dw, c < C)
        else:
            tl.store(DW2 + 12 * c + tap - 12, dw, c < C)

    @triton.jit
    def _tap_fetch(X, Grad, c, row, start, t, T: tl.constexpr, C: tl.constexpr,
                   STEP: tl.constexpr, BT: tl.constexpr):
        active = t < BT
        samples = ()
        direct = ()
        g4 = ()
        g8 = ()
        g12 = ()
        for i in tl.static_range(STEP):
            pos = start + t + i
            ptr = Grad + (row + t + i) * 4 * C + c
            samples += (tl.load(X + (row + t + i) * C + c, active, 0.),)
            direct += (tl.load(ptr, active, 0.),)
            g4 += (tl.load(ptr + (3 * 4 + 1) * C, active & (pos + 3 < T), 0.),)
            g8 += (tl.load(ptr + (7 * 4 + 2) * C, active & (pos + 7 < T), 0.),)
            g12 += (tl.load(ptr + (11 * 4 + 3) * C, active & (pos + 11 < T), 0.),)
        return samples, direct, g4, g8, g12

    @triton.jit
    def _tap_pair(x):
        # Each thread owns two adjacent BF16 channels. Widen both halves
        # of the loaded word to FP32, preserving the original bit patterns.
        return tl.inline_asm_elementwise(
            """
            shl.b32 $0, $2, 16;
            and.b32 $1, $2, 0xffff0000;
            """,
            constraints="=r,=r,r", dtype=tl.int32, is_pure=True, pack=2, args=[x],
        ).to(tl.float32, bitcast=True)

    @triton.jit
    def _temporal_pipeline(X, Grad, W, DX, Partial, T: tl.constexpr, C: tl.constexpr,
                           BT: tl.constexpr, BC: tl.constexpr, STEP: tl.constexpr,
                           PAIRED: tl.constexpr = False):
        # Whole time and channel tiles. Only the right halo of the last
        # tile needs masking to keep the batches independent.
        tl.static_assert(T % BT == 0 and C % BC == 0)
        tl.static_assert(BT >= 12 and BT % STEP == 0)
        tl.static_assert(not PAIRED or STEP % 2 == 0)
        c = tl.program_id(0) * BC + tl.arange(0, BC)
        tile = tl.program_id(1)
        start = tile * BT
        row = tl.program_id(2) * T + start
        taps = ()
        acc = ()
        for r in tl.static_range(24):
            taps += (tl.load(W + r * C + c),)
            acc += (tl.full((BC,), 0., tl.float32),)
        # Each sample at t contributes to outputs t..t+K-1. The first
        # K-1 gradients are carried over from the preceding group.
        g4 = ()
        g8 = ()
        g12 = ()
        for i in tl.static_range(11):
            ptr = Grad + (row + i) * 4 * C + c
            if i < 3:
                g4 += (tl.load(ptr + C),)
            if i < 7:
                g8 += (tl.load(ptr + 2 * C),)
            g12 += (tl.load(ptr + 3 * C),)
        # Hold one group ahead in BF16. On large grids two channels share
        # a lane. Tap and input gradient accumulation stays in FP32.
        pending = _tap_fetch(X, Grad, c, row, start, 0, T, C, STEP, BT)
        for t in tl.range(0, BT, STEP, num_stages=1):
            samples, direct, next4, next8, next12 = pending
            # Predicate off the last prefetch instead of rereading a full group.
            pending = _tap_fetch(X, Grad, c, row, start, t + STEP, T, C, STEP, BT)
            g4 += next4
            g8 += next8
            g12 += next12
            # Share each widened tap between adjacent samples. The two dx
            # chains are independent. Both visit taps in order, and each tap
            # gradient still accumulates samples in chronological order.
            GROUP: tl.constexpr = 2 if PAIRED else 1
            for base in tl.static_range(0, STEP, GROUP):
                dxs = ()
                for j in tl.static_range(GROUP):
                    dxs += (tl.full((BC,), 0., tl.float32),)
                updated = ()
                for r in tl.static_range(24):
                    w = _tap_pair(taps[r]) if PAIRED else taps[r].to(tl.float32)
                    a = acc[r]
                    partials = ()
                    for j in tl.static_range(GROUP):
                        if r < 4:
                            g = g4[base + j + 3 - r]
                        elif r < 12:
                            g = g8[base + j + 11 - r]
                        else:
                            g = g12[base + j + 23 - r]
                        g = g.to(tl.float32)
                        a += samples[base + j].to(tl.float32) * g
                        partials += (dxs[j] + g * w,)
                    updated += (a,)
                    dxs = partials
                acc = updated
                for j in tl.static_range(GROUP):
                    tl.store(DX + (row + t + base + j) * C + c, dxs[j].to(tl.bfloat16) + direct[base + j])
            g4 = g4[STEP:]
            g8 = g8[STEP:]
            g12 = g12[STEP:]
        p = tl.program_id(2) * tl.num_programs(1) + tile
        for r in tl.static_range(24):
            tl.store(Partial + (p * 24 + r) * C + c, acc[r])
