"""Lightning Attention (MiniMax-01, arXiv:2501.08313) reference mathematics.

Two independent formulations of the same softmax-free linear attention, kept in one file so the
cost audit and the tests run the identical arithmetic:

- :func:`lightning_attention_naive` is Eq. (4) of the paper, the full causal left product
  ``O = [(Q K^T) ⊙ M] V``. It materializes the ``n x n`` score matrix and is the correctness
  oracle only (quadratic, never used in training).
- :func:`lightning_attention` is Algorithm 1, the I/O-aware tiling that divides the attention
  into an intra-block left product and an inter-block right product over a running ``KV`` state,
  ``O_intra = [(Q_t K_t^T) ⊙ M] V_t``, ``O_inter = Q_t (KV)``, ``KV <- KV + K_t^T V_t``. It is
  ``O(n d^2 + n B d)`` and is the path the model trains and the cost ledger bills.

Both functions consume ``[B, T, H, D]`` tensors and return ``[B, T, H, D]``. Q/K are assumed
already normalized and scaled by the caller (the shell's NormAttention); this module is only the
attention itself. State is local to a packed row: the running ``KV`` starts at zero for every row.
"""
import torch
from torch.nn import functional as F


def lightning_attention_naive(q, k, v):
    """Eq. (4): ``O = [(Q K^T) ⊙ M] V`` over the whole sequence.

    q/k/v are ``[B, T, H, D]``. The causal mask ``M`` keeps ``t >= s``; masked entries are set to
    zero (not -inf) because there is no softmax in linear attention.
    """
    b, t, h, d = q.shape
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))          # [B, H, T, D]
    scores = q @ k.transpose(-1, -2)                          # [B, H, T, T]
    mask = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~mask, 0.0)
    out = scores @ v                                          # [B, H, T, D]
    return out.transpose(1, 2)                                # [B, T, H, D]


def lightning_attention(q, k, v, block_size):
    """Algorithm 1: intra-block left product plus inter-block right product over a KV state.

    ``q/k/v`` are ``[B, T, H, D]``. The sequence is zero-padded to a multiple of ``block_size``;
    zero padding is causal (padding tokens never affect earlier real tokens) and the padded tail is
    sliced off the result. The running ``KV`` state accumulates ``K_t^T V_t`` one block at a time.
    """
    b, t, h, d = q.shape
    if block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))          # [B, H, T, D]
    pad = (-t) % block_size
    if pad:
        q = F.pad(q, (0, 0, 0, pad))
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
    n = q.shape[2] // block_size
    causal = torch.ones(block_size, block_size, dtype=torch.bool, device=q.device).tril()
    kv = q.new_zeros(b, h, d, d)
    outputs = []
    for i in range(n):
        start = i * block_size
        qb = q[:, :, start:start + block_size]
        kb = k[:, :, start:start + block_size]
        vb = v[:, :, start:start + block_size]
        intra = (qb @ kb.transpose(-1, -2)).masked_fill(~causal, 0.0) @ vb
        inter = qb @ kv
        kv = kv + kb.transpose(-1, -2) @ vb
        outputs.append(intra + inter)
    out = torch.cat(outputs, dim=2)[:, :, :t]
    return out.transpose(1, 2)                                 # [B, T, H, D]
