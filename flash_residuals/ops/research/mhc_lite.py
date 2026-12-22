"""mHC-lite (arXiv:2601.05732): Birkhoff convex combination of all 24 4x4 permutation matrices.

Reuses `flash_residuals.ops.mhc` fused mix-write kernels (`mhc_mix_write`, `mhc_mix_write_sum`)
while replacing iterative Sinkhorn-Knopp with an exact convex combination over S_4 (|S_4| = 24).
"""

from __future__ import annotations

import itertools
import torch
import torch.nn.functional as F

from flash_residuals.ops.mhc import mhc_mix_write, mhc_mix_write_sum
from flash_residuals.utils.precision import coefficient_precision, rms_norm_ref

_PERM_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


@torch.inference_mode(False)
def permutation_matrices_4(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return all 24 4x4 permutation matrices `[24, 4, 4]` on `(device, dtype)`."""
    key = (device, dtype)
    mat = _PERM_CACHE.get(key)
    if mat is None:
        perms = list(itertools.permutations(range(4)))
        t = torch.zeros((24, 4, 4), dtype=dtype)
        for p_idx, perm in enumerate(perms):
            for row, col in enumerate(perm):
                t[p_idx, row, col] = 1.0
        mat = t.to(device)
        _PERM_CACHE[key] = mat
    return mat


def mhc_lite_maps_ref(
    streams: torch.Tensor,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(H_pre [B,T,4], H_post [B,T,4], H_res [B,T,4,4])` via convex combo of 24 permutation matrices."""
    b, t, n, d = streams.shape
    if n != 4:
        raise ValueError(f"mHC-lite uses 4 streams (24 permutations in S_4), got n={n}")
    flat = rms_norm_ref(streams.reshape(b, t, n * d))
    logits = coefficient_precision(flat @ projection.to(flat.dtype))
    pre_l, post_l, perm_l = logits.split((4, 4, 24), dim=-1)
    b_pre, b_post, b_perm = bias.float().split((4, 4, 24), dim=-1)
    g = gates.float()
    h_pre = torch.sigmoid(g[0] * pre_l + b_pre)
    h_post = 2.0 * torch.sigmoid(g[1] * post_l + b_post)
    perm_w = F.softmax(g[2] * perm_l + b_perm, dim=-1)  # [B, T, 24]
    perms = permutation_matrices_4(streams.device, perm_w.dtype)  # [24, 4, 4]
    h_res = torch.einsum("btp,pij->btij", perm_w, perms)
    return h_pre, h_post, h_res


def mhc_lite_step(
    streams: torch.Tensor,
    sublayer_fn,
    projection: torch.Tensor,
    bias: torch.Tensor,
    gates: torch.Tensor,
    *,
    final_sum: bool = False,
    fused: bool | None = None,
) -> torch.Tensor:
    """One mHC-lite sublayer step reusing `mhc_mix_write` / `mhc_mix_write_sum`."""
    h_pre, h_post, h_res = mhc_lite_maps_ref(streams, projection, bias, gates)
    u = torch.einsum("btj,btjd->btd", h_pre.to(streams.dtype), streams)
    y = sublayer_fn(u)
    if final_sum:
        return mhc_mix_write_sum((streams, h_res), y, h_post, fused=fused)
    return mhc_mix_write((streams, h_res), y, h_post, fused=fused)


__all__ = ["mhc_lite_maps_ref", "mhc_lite_step", "permutation_matrices_4"]
