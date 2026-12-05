"""InfLLM-v2 (arXiv:2509.24663) reference mathematics: memory-unit block selection + sparse attention.

InfLLM-v2 reuses the dense attention parameters (no added weights) and, for long inputs, restricts
each query token to a union of three block sets (paper Eq. 2-3):

    I(i) = I_init U I_local(i) U I_topk(i)

where ``I_init`` are the first few "memory unit" blocks every token attends to, ``I_local(i)`` are
the most recent blocks ending at the query's own block, and ``I_topk(i)`` are the highest-scoring
remaining blocks. The scores come from a parameter-free compression of the keys (Eq. 4-7): the keys
are mean-pooled into compressed blocks, scored against the query with a causal softmax, and reduced
to one score per block.

This reference implements a single-stage, non-overlapping compression (``window == stride ==
block_size``): the paper's three-stage coarse-to-fine compression (``l_C1 = B/2``, ``s_C1 = B/4``,
then a ``5 x 4`` max-pool) is a hardware-oriented fine-granularity refinement; the block-selection
structure (init + local + top-k over compressed-key scores) is identical. The sparse attention over
the selected blocks is ordinary causal softmax attention on the gathered tokens.

Two independent forms are provided for tests:

- :func:`infllm_v2_attention_naive` builds the selection and the attention with per-token Python
  loops, straight from the equations; it is the correctness oracle.
- :func:`infllm_v2_attention` is the vectorized form the model runs.

Both consume ``[B, T, H, D]`` tensors and return ``[B, T, H, D]``. Q/K are already projected, RoPE'd
and QK-normalized by the caller; ``scale`` is the attention score scale (``1/sqrt(head_dim)``).
"""
import torch
from torch.nn import functional as F


def compress_keys(k, block_size):
    """Mean-pool K into non-overlapping blocks of ``block_size`` tokens (Eq. 4, window == stride)."""
    b, h, t, d = k.shape
    n = (t + block_size - 1) // block_size
    pad = n * block_size - t
    if pad:
        k = F.pad(k, (0, 0, 0, pad))
    return k.reshape(b, h, n, block_size, d).mean(-2)


def block_scores(q, k_comp, block_size, scale):
    """Per-token causal block scores ``q @ k_comp^T * scale`` (Eq. 5), future blocks masked to -inf.

    q is ``[B, H, T, D]``, k_comp ``[B, H, N, D]``; returns ``[B, H, T, N]``.
    """
    b, h, t, d = q.shape
    n = k_comp.shape[2]
    scores = q @ k_comp.transpose(-1, -2) * scale                        # [B, H, T, N]
    block_of = torch.arange(t, device=q.device) // block_size            # [T]
    causal = torch.arange(n, device=q.device)[None, :] <= block_of[:, None]  # [T, N]
    return scores.masked_fill(~causal[None, None], float("-inf"))


def select_blocks(q, k_comp, block_size, n_init, n_local, n_topk, scale):
    """Selected blocks per token as ``(indices, valid)`` of shape ``[B, H, T, K]``.

    ``K = (n_init + n_local + n_topk) * block_size``: each selected block is flattened to its token
    range, in the fixed order init, then local, then top-k. ``valid`` marks slots whose block does
    not exist (fewer blocks are available near the start of the sequence).
    """
    b, h, t, d = q.shape
    n = k_comp.shape[2]
    p = block_scores(q, k_comp, block_size, scale).softmax(-1)           # [B, H, T, N]
    block_of = torch.arange(t, device=q.device) // block_size            # [T]
    blocks = torch.arange(n, device=q.device)
    causal = blocks[None, :] <= block_of[:, None]                        # [T, N]
    init_mask = blocks[None, :] < n_init                                 # [1, N]
    # Local blocks are the most recent blocks, excluding the always-present init blocks (the union
    # I_init U I_local deduplicates, so this partition is identical without double-counting).
    local_start = (block_of[:, None] - n_local + 1).clamp_min(n_init)    # [T, 1]
    local_mask = (blocks[None, :] >= local_start) & (blocks[None, :] <= block_of[:, None])  # [T, N]
    eligible = causal & ~init_mask & ~local_mask                         # [T, N]
    topk_scores = p.masked_fill(~eligible[None, None], float("-inf"))
    # top-k may request more blocks than exist (short probe sequences, block_size > T): clamp and pad.
    k_top = min(n_topk, n)
    topk_blocks = topk_scores.topk(k_top, dim=-1).indices               # [B, H, T, k_top]
    topk_valid = topk_scores.gather(-1, topk_blocks) != float("-inf")   # [B, H, T, k_top]
    if k_top < n_topk:
        topk_blocks = F.pad(topk_blocks, (0, n_topk - k_top), value=0)
        topk_valid = F.pad(topk_valid, (0, n_topk - k_top), value=False)

    # init: fixed block ids 0..n_init-1, valid when causal (id <= block_of(i)); clamp n_init to n.
    ni = min(n_init, n)
    init_ids = blocks[:ni].expand(b, h, t, ni).clone()
    init_valid = init_ids <= block_of[None, None, :, None]               # [B, H, T, ni]
    if ni < n_init:
        init_ids = F.pad(init_ids, (0, n_init - ni), value=0)
        init_valid = F.pad(init_valid, (0, n_init - ni), value=False)

    # local: the n_local blocks ending at block_of(i), excluding init blocks; valid when raw id >= n_init.
    j = torch.arange(n_local, device=q.device)
    local_raw = block_of[:, None] - n_local + 1 + j[None, :]             # [T, n_local]
    local_ids = local_raw.clamp_min(0).expand(b, h, t, n_local)
    local_valid = (local_raw >= n_init).expand(b, h, t, n_local)

    block_ids = torch.cat((init_ids, local_ids, topk_blocks), -1)        # [B, H, T, Kb]
    valid_blocks = torch.cat((init_valid, local_valid, topk_valid), -1)  # [B, H, T, Kb]
    block_ids = block_ids.clamp_max(n - 1)
    offsets = torch.arange(block_size, device=q.device)
    indices = (block_ids[..., None] * block_size + offsets).flatten(-2)  # [B, H, T, Kb*B]
    valid = valid_blocks[..., None].expand(-1, -1, -1, -1, block_size).flatten(-2)
    # The final block may be partial: clamp token indices and drop the padded tail.
    valid = valid & (indices < t)
    indices = indices.clamp_max(t - 1)
    return indices, valid


def gathered_attention(q, k, v, indices, valid, scale):
    """Causal softmax attention over gathered keys/values. q/k/v ``[B, H, T, D]``, indices/valid ``[B, H, T, K]``.

    ``valid`` marks block-level slots; token-level causality (index <= query position) is applied on
    top, so a query never attends to a future token in its own block.
    """
    b, h, t, d = q.shape
    k_len = indices.shape[-1]
    # Expand [B,H,T,D] -> [B,H,T(queries),T(keys),D] and gather along the key axis (dim 3).
    kk = k[:, :, None].expand(b, h, t, -1, -1).gather(3, indices[..., None].expand(b, h, t, k_len, d))
    vv = v[:, :, None].expand(b, h, t, -1, -1).gather(3, indices[..., None].expand(b, h, t, k_len, d))
    pos = torch.arange(t, device=q.device)
    valid = valid & (indices <= pos[None, None, :, None])                   # token-level causal
    scores = (q.unsqueeze(-2) * kk).sum(-1) * scale                         # [B, H, T, K]
    scores = scores.masked_fill(~valid, float("-inf"))
    p = scores.softmax(-1)
    return (p.unsqueeze(-1) * vv).sum(-2)                                # [B, H, T, D]


def infllm_v2_attention(q, k, v, block_size, n_init, n_local, n_topk, scale):
    """Vectorized InfLLM-v2: compress, select init+local+top-k blocks, gathered softmax attention."""
    k_comp = compress_keys(k, block_size)
    indices, valid = select_blocks(q, k_comp, block_size, n_init, n_local, n_topk, scale)
    return gathered_attention(q, k, v, indices, valid, scale)


def infllm_v2_attention_naive(q, k, v, block_size, n_init, n_local, n_topk, scale):
    """Per-token loop form of the same selection and attention (correctness oracle)."""
    b, h, t, d = q.shape
    n = (t + block_size - 1) // block_size
    k_comp = compress_keys(k, block_size)                              # [B, H, N, D]
    out = q.new_zeros(b, h, t, d)
    for bi in range(b):
        for hi in range(h):
            for i in range(t):
                block_of = i // block_size
                scores = (q[bi, hi, i] @ k_comp[bi, hi].T) * scale    # [N]
                causal = torch.arange(n, device=q.device) <= block_of
                scores = scores.masked_fill(~causal, float("-inf"))
                p = scores.softmax(-1)
                chosen = set(range(min(n_init, block_of + 1)))           # init blocks (causal only)
                for blk in range(max(n_init, block_of - n_local + 1), block_of + 1):
                    chosen.add(blk)                                       # local blocks (excl. init)
                eligible = [blk for blk in range(n) if blk <= block_of and blk not in chosen]
                if eligible and n_topk > 0:
                    topk = p[eligible].topk(min(n_topk, len(eligible))).indices
                    for blk in topk.tolist():
                        chosen.add(eligible[blk])
                chosen = sorted(blk for blk in chosen if blk <= block_of)
                idx = []
                for blk in chosen:
                    start = blk * block_size
                    idx.extend(range(start, min(start + block_size, t)))
                idx = torch.tensor(idx, device=q.device)
                kk = k[bi, hi, idx]                                   # [|idx|, D]
                vv = v[bi, hi, idx]
                sc = (q[bi, hi, i] @ kk.T) * scale                    # [|idx|]
                sc = sc.masked_fill((idx > i), float("-inf"))           # token-level causal
                prob = sc.softmax(-1)
                out[bi, hi, i] = prob @ vv
    return out


def dense_oracle(q, k, v, scale):
    """Full causal softmax attention, the limit of InfLLM-v2 when every block is selected."""
    b, h, t, d = q.shape
    scores = (q @ k.transpose(-1, -2)) * scale
    causal = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float("-inf"))
    return scores.softmax(-1) @ v
