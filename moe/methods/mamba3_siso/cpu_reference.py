"""PyTorch CPU reference for differentiating and counting the packed SISO recurrence."""
import math

import torch
import torch.nn.functional as F


def rotate(x, angle):
    width = angle.shape[-1] * 2
    pair = x[..., :width].unflatten(-1, (-1, 2))
    a, b = pair.unbind(-1)
    c, s = angle.cos(), angle.sin()
    rotated = torch.stack((a*c-b*s, b*c+a*s), -1).flatten(-2)
    return torch.cat((rotated, x[..., width:]), -1)


def chunk_siso(Q, K, V, ADT, DT, Trap, Q_bias, K_bias, Angles, D, Z, cu_seqlens, chunk_size=64):
    """Mirror the pinned SISO forward's four chunk GEMMs, using PyTorch autograd on CPU.

    The kernel's diagonal reduction is kept elementwise. Full-width chunks have the
    native GEMM dimensions. Partial tail tiles are unpadded in this reference.
    """
    docs = []
    offsets = cu_seqlens.tolist()
    for lo, hi in zip(offsets, offsets[1:]):
        dt = DT[0, :, lo:hi]
        trap = Trap[0, :, lo:hi].sigmoid()
        decay = ADT[0, :, lo:hi]
        gamma = dt * trap
        shifted = F.pad((dt*(1-trap))[:, 1:], (0, 1))
        angles = (Angles[0, lo:hi].transpose(0, 1).tanh() * math.pi * dt.unsqueeze(-1)).cumsum(1)
        q = Q[0,lo:hi].transpose(0,1) + Q_bias[:,None,:]
        k = K[0,lo:hi].transpose(0,1) + K_bias[:,None,:]
        diagonal = (q*k).sum(-1)*gamma
        q = rotate(q, angles)
        k = rotate(k, angles)*(gamma+shifted).unsqueeze(-1)
        v = V[0,lo:hi].transpose(0,1)
        state = v.new_zeros((v.size(0), k.size(-1), v.size(-1)))
        tiles = []
        for i in range(0, hi-lo, chunk_size):
            s = slice(i, i+chunk_size)
            prefix = decay[:,s].cumsum(1)
            a = prefix.exp().unsqueeze(-1)
            weights = (prefix.unsqueeze(2)-prefix.unsqueeze(1)).clamp_max(0).exp()
            local_scores = ((q[:,s] @ k[:,s].transpose(1,2))*weights).tril(-1)
            y = (q[:,s] @ state)*a + local_scores @ v[:,s]
            y = y + (diagonal[:,s]+D[:,None]).unsqueeze(-1)*v[:,s]
            tiles.append(y*F.silu(Z[0,lo+i:min(hi,lo+i+chunk_size)].transpose(0,1)))
            end = prefix[:,-1:]
            weighted_v = v[:,s]*(end-prefix).exp().unsqueeze(-1)
            state = state*end.exp().unsqueeze(-1) + k[:,s].transpose(1,2) @ weighted_v
        docs.append(torch.cat(tiles,dim=1).transpose(0,1))
    return torch.cat(docs).unsqueeze(0)

