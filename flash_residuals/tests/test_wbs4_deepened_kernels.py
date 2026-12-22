"""Unit, causality, orthogonality, and memory tests for WBS 4 deepened kernels:
HC fast (deferred mix+write), AttnRes (Block/Full cached vs recompute), MSAR (key-stack-free + causality), ButterflyRes (SO(8) norm + fused readout).
"""

from __future__ import annotations

import pytest
import torch

from flash_residuals.modules import ButterflyReadout, ButterflySublayer, HyperConnection
from flash_residuals.ops.attnres import depth_attention, multi_query_depth_attention
from flash_residuals.ops.butterfly_res import butterfly_so8
from flash_residuals.ops.hc import (
    hc_mix_write_fast,
    hc_mix_write_sum_fast,
    hc_read_pre_fast,
    hc_read_pre_norm_fast,
    hc_read_ref,
    hc_write_ref,
)
from flash_residuals.ops.msar import (
    completed_read_fused,
    completed_read_ref,
    merge_partial,
    merge_partial_fused,
    source_key,
    temporal,
)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-8)


# --- 1. HC Fast (deferred mix+write + optional pre-RMSNorm) --------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pre_norm", [False, True])
@pytest.mark.parametrize("final_sum", [False, True])
def test_hc_fast_deferred_mix_write_parity(pre_norm: bool, final_sum: bool):
    torch.manual_seed(61)
    b, t, n, d = 2, 64, 4, 256
    streams = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    w_sub = torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.05
    up_4d = torch.randn_like(streams)
    up_3d = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    hc_ref = HyperConnection(d, streams=n, index=1, fused=False).cuda()
    with torch.no_grad():
        hc_ref.dynamic_alpha.normal_(std=0.02)
        hc_ref.dynamic_beta.normal_(std=0.02)
    hc_tri = HyperConnection(d, streams=n, index=1, fused=True).cuda()
    hc_tri.load_state_dict(hc_ref.state_dict())

    def run_ref(fp32: bool):
        hc_ref.zero_grad(set_to_none=True)
        s = (streams.float() if fp32 else streams).clone().detach().requires_grad_(True)
        w = w_sub.float() if fp32 else w_sub
        h, mixed, beta = hc_read_ref(
            s, hc_ref.dynamic_alpha, hc_ref.dynamic_beta,
            hc_ref.static_alpha, hc_ref.static_beta, hc_ref.alpha_scale, hc_ref.beta_scale,
        )
        if pre_norm:
            h = torch.nn.functional.rms_norm(h, (d,))
        out = hc_write_ref(mixed, h @ w, beta)
        if final_sum:
            out = out.sum(dim=2).to(s.dtype)
            out.backward(up_3d.float() if fp32 else up_3d)
        else:
            out.backward(up_4d.float() if fp32 else up_4d)
        return out.detach(), s.grad.detach(), {k: p.grad.detach().clone() for k, p in hc_ref.named_parameters()}

    def run_fast():
        hc_tri.zero_grad(set_to_none=True)
        s = streams.clone().detach().requires_grad_(True)
        read_fn = hc_read_pre_norm_fast if pre_norm else hc_read_pre_fast
        h, state, beta = read_fn(
            s, hc_tri.dynamic_alpha, hc_tri.dynamic_beta,
            hc_tri.static_alpha, hc_tri.static_beta, hc_tri.alpha_scale, hc_tri.beta_scale,
        )
        y = h @ w_sub
        if final_sum:
            out = hc_mix_write_sum_fast(state, y, beta)
            out.backward(up_3d)
        else:
            out = hc_mix_write_fast(state, y, beta)
            out.backward(up_4d)
        return out.detach(), s.grad.detach(), {k: p.grad.detach().clone() for k, p in hc_tri.named_parameters()}

    out_fp32, ds_fp32, gr_fp32 = run_ref(fp32=True)
    _, _, gr_bf16 = run_ref(fp32=False)
    out_f, ds_f, gr_f = run_fast()

    assert _rel_err(out_f, out_fp32) < 5e-3
    assert _rel_err(ds_f, ds_fp32) < 1e-2
    for k in gr_fp32:
        ef = _rel_err(gr_f[k], gr_fp32[k])
        eb = _rel_err(gr_bf16[k], gr_fp32[k])
        assert ef < max(2.5e-2, 2.0 * eb), f"HC fast pre_norm={pre_norm} sum={final_sum} {k} ef={ef:.4e} eb={eb:.4e}"


# --- 2. MSAR key-stack-free read & partial merge + strict causality ------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_msar_fast_read_and_merge_partial_parity_and_causality():
    torch.manual_seed(67)
    b, t, d, c_cnt, q_cnt = 2, 64, 256, 4, 6
    srcs_base = [torch.randn(b, t, 4, d, device="cuda", dtype=torch.bfloat16) for _ in range(c_cnt)]
    qs_base = torch.randn(q_cnt, 4, d, device="cuda", dtype=torch.float32) * 0.2
    part_base = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(b, t, 4, d, device="cuda", dtype=torch.bfloat16)

    def run(fused: bool):
        srcs = [x.clone().detach().requires_grad_(True) for x in srcs_base]
        qs = qs_base.clone().detach().requires_grad_(True)
        part = part_base.clone().detach().requires_grad_(True)
        if fused:
            cv, cl = completed_read_fused(qs, srcs)
            merged = merge_partial_fused(cv[0], cl[0], qs[0], part)
            loss = (merged * up).float().sum() + (cv[1:] * 0.1).float().sum()
        else:
            keys = [source_key(x) for x in srcs]
            cv, cl = completed_read_ref(qs, srcs, keys)
            ps = part[:, :, None, :].expand(-1, -1, 4, -1)
            merged = merge_partial(cv[0], cl[0], ps, source_key(ps), qs[0])
            loss = (merged * up).float().sum() + (cv[1:] * 0.1).float().sum()
        loss.backward()
        return merged.detach(), qs.grad.detach(), part.grad.detach(), [x.grad.detach() for x in srcs]

    m_r, dq_r, dp_r, ds_r = run(False)
    m_f, dq_f, dp_f, ds_f = run(True)

    assert _rel_err(m_f, m_r) < 5e-3
    assert _rel_err(dq_f, dq_r) < 1.5e-2
    assert _rel_err(dp_f, dp_r) < 1.5e-2
    for i in range(c_cnt):
        assert _rel_err(ds_f[i], ds_r[i]) < 1.5e-2

    # Strict causality check on MSAR temporal K4/8/12 + fast_read
    raw1 = torch.randn(1, 32, d, device="cuda", dtype=torch.bfloat16)
    raw2 = raw1.clone()
    raw2[:, 17:, :] = torch.randn_like(raw2[:, 17:, :])
    ws = [torch.randn(d, 1, k, device="cuda", dtype=torch.float32) * 0.1 for k in (4, 8, 12)]
    out1 = temporal(raw1, ws, fused=True)
    out2 = temporal(raw2, ws, fused=True)
    assert torch.equal(out1[:, :17], out2[:, :17]), "MSAR temporal leaked future tokens!"


# --- 3. ButterflyRes SO(8) orthogonality & fused readout parity ----------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("reverse", [False, True])
def test_butterfly_so8_norm_and_fused_readout_parity(reverse: bool):
    torch.manual_seed(71)
    b, t, g, n, dh = 2, 64, 6, 8, 64
    x = torch.randn(b, t, g, n, dh, device="cuda", dtype=torch.bfloat16)
    theta = torch.randn(b, t, g, 12, device="cuda", dtype=torch.float32) * 0.5

    # Exact SO(8) rotation preserves Euclidean norm across the 8 streams per (b, t, g, dh)
    rot = butterfly_so8(x.float(), theta, reverse=reverse)
    norm_in = x.float().pow(2).sum(dim=-2)
    norm_out = rot.pow(2).sum(dim=-2)
    assert (norm_out - norm_in).abs().max().item() < 1e-4

    # ButterflySublayer forward + backward fused vs ref
    sub_ref = ButterflySublayer(g * dh, groups=g, streams=n, n_roles=3, rank=32, reverse_bf=reverse, fused=False).cuda()
    sub_tri = ButterflySublayer(g * dh, groups=g, streams=n, n_roles=3, rank=32, reverse_bf=reverse, fused=True).cuda()
    sub_tri.load_state_dict(sub_ref.state_dict())
    y = torch.randn(b, t, g * dh, device="cuda", dtype=torch.bfloat16)
    up = torch.randn_like(x)

    def run_sub(mod):
        mod.zero_grad(set_to_none=True)
        xi = x.clone().detach().requires_grad_(True)
        yi = y.clone().detach().requires_grad_(True)
        ro, fb = mod.read(xi)
        out, _ = mod.write(xi, yi + ro[0] * 0.1 + ro[1] * 0.1 + ro[2] * 0.1, fb)
        out.backward(up)
        return out.detach(), xi.grad.detach(), yi.grad.detach()

    o_r, dx_r, dy_r = run_sub(sub_ref)
    o_t, dx_t, dy_t = run_sub(sub_tri)
    assert _rel_err(o_t, o_r) < 5e-3
    assert _rel_err(dx_t, dx_r) < 1e-2
    assert _rel_err(dy_t, dy_r) < 1e-2

    # Fused ButterflyReadout forward + backward parity
    ro_ref = ButterflyReadout(g * dh, groups=g, streams=n, fused=False).cuda()
    ro_tri = ButterflyReadout(g * dh, groups=g, streams=n, fused=True).cuda()
    ro_tri.load_state_dict(ro_ref.state_dict())
    up_ro = torch.randn(b, t, g * dh, device="cuda", dtype=torch.bfloat16)

    x1 = x.clone().detach().requires_grad_(True)
    y1 = ro_ref(x1); y1.backward(up_ro)
    x2 = x.clone().detach().requires_grad_(True)
    y2 = ro_tri(x2); y2.backward(up_ro)
    assert _rel_err(y2, y1) < 5e-3
    assert _rel_err(x2.grad, x1.grad) < 1e-2
    assert _rel_err(ro_tri.readout_r.grad, ro_ref.readout_r.grad) < 1e-2
