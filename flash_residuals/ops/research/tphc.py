"""TPHC (arXiv:2611.23026): Tensor-Parallel Hyper-Connections.

Shards the hidden dimension `D` across `tp_size` ranks (`D_local = D // tp_size`). Each rank:
1. Computes local squared-norm and local logit partial sums `flat_local @ proj_local` (`[B, T, 1 + C]`),
2. All-reduces ONLY the tiny `[B, T, 1 + C]` summary across TP ranks (instead of `[B, T, N, D]` streams!),
3. Locally combines its sharded sublayer input `u_shard = H_pre @ S_shard`,
4. Keeps sublayer output sharded `y_shard` and locally mixes+writes `S_shard_next = H_res @ S_shard + H_post * y_shard`
   reusing `flash_residuals.ops.mhc.mhc_mix_write`!
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from flash_residuals.ops.mhc import mhc_mix_write, sinkhorn_knopp


def tphc_sharded_step(
    streams_shards: list[torch.Tensor],
    sublayer_shard_fns,
    proj_shards: list[torch.Tensor],
    bias: torch.Tensor,
    gates: torch.Tensor,
    *,
    iterations: int = 20,
    eps: float = 1e-6,
    fused: bool | None = None,
) -> tuple[list[torch.Tensor], dict[str, int | float]]:
    """Simulate TP-sharded Hyper-Connection step across `tp_size = len(streams_shards)` shards.

    The byte counts compare collective payload sizes, excluding transport
    overhead and the number of transfers required by the collective algorithm.
    """
    tp_size = len(streams_shards)
    if not tp_size or len(proj_shards) != tp_size or len(sublayer_shard_fns) != tp_size:
        raise ValueError("expected one projection and sublayer per non-empty stream shard")
    b, t, n, d_local = streams_shards[0].shape
    if not d_local or any(s.shape != streams_shards[0].shape or s.dtype != streams_shards[0].dtype
                          for s in streams_shards):
        raise ValueError("TPHC requires equal-sized stream shards of the same dtype")
    d_full = tp_size * d_local
    c = 2 * n + n * n

    # 1. Per-shard local sum-of-squares and local projection partial sums (no full-stream all-gather!)
    local_ss = [s.float().pow(2).sum(dim=(-2, -1)) for s in streams_shards]  # each [B, T]
    local_raw = [
        (s.reshape(b, t, n * d_local) @ p.to(s.dtype)).float()
        for s, p in zip(streams_shards, proj_shards)
    ]  # each [B, T, C]

    # 2. Tiny all-reduce across TP shards on [B, T, 1 + C] FP32
    total_ss = sum(local_ss)
    total_raw = sum(local_raw)
    rstd = torch.rsqrt(total_ss / (n * d_full) + eps)  # [B, T]
    logits = total_raw * rstd.unsqueeze(-1)  # [B, T, C]

    pre_l, post_l, res_l = logits.split((n, n, n * n), dim=-1)
    b_pre, b_post, b_res = bias.float().split((n, n, n * n), dim=-1)
    g = gates.float()
    h_pre = torch.sigmoid(g[0] * pre_l + b_pre)
    h_post = 2.0 * torch.sigmoid(g[1] * post_l + b_post)
    h_res = sinkhorn_knopp((g[2] * res_l + b_res).unflatten(-1, (n, n)), iterations, fused=fused)

    # 3. Local per-shard combine -> sharded sublayer -> local fused mix+write (reusing mhc_mix_write!)
    next_shards = []
    for s_shard, fn in zip(streams_shards, sublayer_shard_fns):
        u_shard = torch.einsum("btj,btjd->btd", h_pre.to(s_shard.dtype), s_shard)
        y_shard = fn(u_shard)
        next_shards.append(mhc_mix_write((s_shard, h_res), y_shard, h_post, fused=fused))

    # Compare FP32 summary and full-stream collective payloads.
    tphc_reduce_bytes = b * t * (1 + c) * 4
    naive_allgather_bytes = b * t * n * d_full * streams_shards[0].element_size()
    comm_stats = {
        "tp_size": tp_size,
        "tphc_allreduce_bytes": tphc_reduce_bytes,
        "naive_allgather_bytes": naive_allgather_bytes,
        "comm_reduction_ratio": round(naive_allgather_bytes / max(tphc_reduce_bytes, 1), 2),
    }
    return next_shards, comm_stats


__all__ = ["tphc_sharded_step"]
