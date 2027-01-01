"""BF16 predictors shared by the four-stream mHC kernels."""

import torch

from flash_residuals.ops.common._thin_mm import thin_mm
from flash_residuals.ops.hc import _hyper
from .fused import _gating_backward, _gating_forward, _rms_bwd_add_kernel


def supported(s):
    return (s.shape[2] == 4 and 128 <= s.shape[-1] <= 2048 and s.shape[-1] % 128 == 0
            and torch.cuda.get_device_capability(s.device)[0] == 8)


def _norm(x):
    if hasattr(torch.ops.aten, "_fused_rms_norm"):
        return _hyper._rms_forward(x)
    return _hyper._hc_composite_rms(x)


def _norm_grad(x, g, rstd, skip=None):
    if hasattr(torch.ops.aten, "_fused_rms_norm"):
        if skip is None:
            return _hyper._rms_backward(g, x, rstd)
        k = x.shape[-1]
        if k % 512:
            return _hyper._rms_backward(g, x, rstd) + skip.view_as(x)
        dx = torch.empty_like(x)
        _rms_bwd_add_kernel[(x.numel() // k,)](
            g, x, rstd, skip.contiguous(), dx, N=k, ROUNDS=k // 512, num_warps=4,
        )
        return dx
    return _hyper._hc_composite_rms(x, g, rstd, skip)[0]


def predict(ctx, state, p, b, gates, iterations, normalized=None):
    # Both initialization banks can reuse the same normalized BF16 operand.
    flat, rstd = normalized if normalized is not None else _norm(state.flatten(2))
    weight = p.bfloat16().resolve_neg()
    logits = thin_mm(flat.flatten(0, 1), weight).view(*flat.shape[:2], -1)
    bias = b.float().contiguous().resolve_neg()
    gates = gates.float().contiguous().resolve_neg()
    maps, saved = _gating_forward(ctx, logits, bias, gates, 4, iterations, False)
    return maps, (rstd, weight, *saved)


def predict_grad(ctx, state, saved, grads, skip=None, *, stable_projection=True):
    rstd, weight, *gate_state = saved
    dl, db, dg = _gating_backward(ctx, gate_state, *grads, True, True)
    g = dl.flatten(0, 1)
    x = state.flatten(2)
    dflat = thin_mm(g, weight.T).view_as(x)
    if hasattr(torch.ops.aten, "_fused_rms_norm"):
        dx = _norm_grad(x, dflat, rstd, skip)
        normalized = _hyper._rms_recompute(x, rstd)
    else:
        normalized = torch.empty_like(x)
        dx = _hyper._hc_composite_rms(x, dflat, rstd, skip, normalized)[0]
    # Single-Pass keeps its weight reduction fixed even when determinism is enabled
    # between forward and backward without a cuBLAS workspace.
    dp = thin_mm(normalized.flatten(0, 1).T, g, sliced=stable_projection or torch.are_deterministic_algorithms_enabled())
    return dx.view_as(state), dp, db, dg
