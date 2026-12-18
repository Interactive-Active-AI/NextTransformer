"""Lightning Attention (MiniMax-01, arXiv:2501.08313) reference mathematics.

Two independent formulations of the same softmax-free linear attention, kept in one file so the
cost audit and the tests run the identical arithmetic:

- :func:`lightning_attention_naive` is Eq. (4) of the paper with the released model's per-head
  decay, the full causal left product ``O = [(Q K^T) ⊙ M ⊙ D] V`` with
  ``D[t, s] = exp(-slope_rate (t - s))``. It materializes the ``n x n`` score matrix and is the
  correctness oracle only (quadratic, never used in training).
- :func:`lightning_attention` is Algorithm 1, the I/O-aware tiling that divides the attention
  into an intra-block left product and an inter-block right product over a running ``KV`` state,
  with the MiniMax-01 decay factors: ``O_intra = [(Q_t K_t^T) ⊙ D_intra] V_t``,
  ``O_inter = (Q_t ⊙ d_q) (KV)``, ``KV <- exp(-slope B) KV + (K_t ⊙ d_k)^T V_t``. It is
  ``O(n d^2 + n B d)`` and is the path the model trains and the cost ledger bills.

Both functions consume ``[B, T, H, D]`` tensors and return ``[B, T, H, D]``. Q/K are assumed
already normalized and scaled by the caller (the shell's NormAttention); this module is only the
attention itself. State is local to a packed row: the running ``KV`` starts at zero for every row.
Following the released MiniMax-01 code, the ``KV`` state and the decayed products accumulate in
FP32 (or the input dtype when it is wider), and the output is cast back to the input dtype.
"""
import math

import torch
from torch.nn import functional as F


def _slopes(n):
    def power_of_2(k):
        start = 2 ** (-(2 ** -(math.log2(k) - 3)))
        return [start * start ** i for i in range(k)]

    if math.log2(n).is_integer():
        return power_of_2(n)
    closest = 2 ** math.floor(math.log2(n))
    return power_of_2(closest) + _slopes(2 * closest)[0::2][:n - closest]


def decay_slopes(heads):
    """Per-head decay rates of the released MiniMax-01 code (its ALiBi-style slope schedule)."""
    if heads <= 0:
        raise ValueError("heads must be a positive integer")
    return torch.tensor(_slopes(heads), dtype=torch.float32)


def lightning_attention_naive(q, k, v, slope_rate):
    """Eq. (4) with decay: ``O = [(Q K^T) ⊙ M ⊙ D] V`` over the whole sequence.

    q/k/v are ``[B, T, H, D]``; ``slope_rate`` is one decay rate per head. The causal mask keeps
    ``t >= s`` and the decay weight there is ``exp(-slope_rate (t - s))``; masked entries are set
    to zero (not -inf) because there is no softmax in linear attention.
    """
    b, t, h, d = q.shape
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))          # [B, H, T, D]
    scores = q @ k.transpose(-1, -2)                          # [B, H, T, T]
    pos = torch.arange(t, device=q.device)
    index = pos[:, None] - pos[None, :]
    slope = slope_rate.to(device=q.device, dtype=q.dtype).reshape(h, 1, 1)
    decay = torch.exp(-slope * index.clamp(min=0)).masked_fill(index < 0, 0.0)
    out = (scores * decay) @ v                                # [B, H, T, D]
    return out.transpose(1, 2)                                # [B, T, H, D]


def lightning_attention(q, k, v, block_size, slope_rate):
    """Algorithm 1 with per-head decay: intra-block left product plus a decayed KV state.

    ``q/k/v`` are ``[B, T, H, D]``; ``slope_rate`` is one decay rate per head. The sequence is
    zero-padded to a multiple of ``block_size``; zero padding is causal (padding tokens never
    affect earlier real tokens) and the padded tail is sliced off the result. With local
    positions ``p = 1..B`` inside a block, the MiniMax-01 decay factors are
    ``d_q = exp(-slope p)``, ``d_k = exp(-slope (B - p))`` and
    ``D_intra[i, j] = exp(-slope (i - j))`` for ``i >= j``; the state decays by
    ``exp(-slope B)`` per block, so a pair ``(t, s)`` across blocks carries exactly
    ``exp(-slope (t - s))``. The ``KV`` state accumulates in FP32 (or the wider input dtype).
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
    acc = torch.promote_types(q.dtype, torch.float32)
    slope = slope_rate.to(device=q.device, dtype=acc).reshape(h, 1, 1)
    pos = torch.arange(1, block_size + 1, device=q.device, dtype=acc)
    q_decay = torch.exp(-slope * pos[:, None])                # [H, B, 1]
    k_decay = torch.exp(-slope * (block_size - pos[:, None]))
    index = pos[:, None] - pos[None, :]
    diag_decay = torch.exp(-slope * index.clamp(min=0)).masked_fill(index < 0, 0.0)
    block_decay = torch.exp(-slope * block_size)
    kv = torch.zeros(b, h, d, d, dtype=acc, device=q.device)
    outputs = []
    for i in range(n):
        start = i * block_size
        qb = q[:, :, start:start + block_size]
        kb = k[:, :, start:start + block_size]
        vb = v[:, :, start:start + block_size]
        intra = ((qb.to(acc) @ kb.transpose(-1, -2).to(acc)) * diag_decay) @ vb.to(acc)
        inter = (qb * q_decay) @ kv
        kv = block_decay * kv + (kb * k_decay).transpose(-1, -2).to(acc) @ vb.to(acc)
        outputs.append((intra + inter).to(q.dtype))
    out = torch.cat(outputs, dim=2)[:, :, :t]
    return out.transpose(1, 2)                                 # [B, T, H, D]