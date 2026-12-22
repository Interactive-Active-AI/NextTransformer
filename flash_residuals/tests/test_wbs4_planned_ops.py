"""Unit, gradient, invariance, and CPU-fallback tests for WBS 4 planned ops:
iHC (Hy4), MoRE (G=64 / G=16 / G=1==iHC), xHC (16->4 sparse write + MSAR temporal conv), ReZero, LayerScale.
"""

from __future__ import annotations

import pytest
import torch

from flash_residuals.modules import (
    IdentityHyperConnection,
    LayerScale,
    MultiChannelResidualMapping,
    ReZero,
    XHyperConnection,
)
from flash_residuals.ops.ihc import ihc_read, ihc_write
from flash_residuals.ops.more import more_group_read, more_group_write
from flash_residuals.ops.scaled import scaled_residual_add, scaled_residual_add_norm
from flash_residuals.ops.xhc import xhc_read, xhc_sparse_write


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-8)


# --- iHC (Hy4) -----------------------------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [768, 1024])
@pytest.mark.parametrize("read_only", [False, True])
def test_ihc_fused_parity(width: int, read_only: bool):
    torch.manual_seed(41)
    b, t, n = 2, 64, 4
    streams = torch.randn(b, t, n, width, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(b, t, width, device="cuda", dtype=torch.bfloat16)
    up_s = torch.randn_like(streams)
    up_x = torch.randn(b, t, width, device="cuda", dtype=torch.bfloat16)

    mod_ref = IdentityHyperConnection(width, streams=n, read_only=read_only).cuda()
    mod_tri = IdentityHyperConnection(width, streams=n, read_only=read_only).cuda()
    mod_tri.load_state_dict(mod_ref.state_dict())

    def run(mod, fused: bool):
        mod.zero_grad(set_to_none=True)
        s = streams.clone().detach().requires_grad_(True)
        x, post = ihc_read(s, mod.projection, mod.scales, mod.bias, gate_eps=mod.gate_eps, norm_eps=mod.norm_eps, read_only=read_only, fused=fused)
        if read_only:
            assert post is None
            x.backward(up_x)
            out = x
        else:
            out = ihc_write(s, x + upd, post, fused=fused)
            out.backward(up_s)
        grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}
        return out.detach(), s.grad.detach(), grads

    out_r, ds_r, gr_r = run(mod_ref, False)
    out_t, ds_t, gr_t = run(mod_tri, True)
    assert _rel_err(out_t, out_r) < 5e-3
    assert _rel_err(ds_t, ds_r) < 1e-2
    for k in gr_r:
        assert _rel_err(gr_t[k], gr_r[k]) < 2.5e-2, f"iHC width={width} ro={read_only} {k}"


# --- MoRE (d768 G=64, d1024 G=16, and G=1 == iHC) ------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width,groups,rank", [
    (768, 64, 8),
    (1024, 16, 8),
    (768, 1, 8),
])
@pytest.mark.parametrize("read_only", [False, True])
def test_more_fused_parity_and_g1_degeneration(width: int, groups: int, rank: int, read_only: bool):
    torch.manual_seed(43)
    b, t, n = 2, 64, 4
    streams = torch.randn(b, t, n, width, device="cuda", dtype=torch.bfloat16)
    upd = torch.randn(b, t, width, device="cuda", dtype=torch.bfloat16)
    up_s = torch.randn_like(streams)
    up_x = torch.randn(b, t, width, device="cuda", dtype=torch.bfloat16)

    mod_ref = MultiChannelResidualMapping(width, streams=n, groups=groups, rank=rank, read_only=read_only).cuda()
    with torch.no_grad():
        mod_ref.v_read.normal_(std=0.05)
        if not read_only:
            mod_ref.v_write.normal_(std=0.05)
        mod_ref.bias_g.normal_(std=0.05)
    mod_tri = MultiChannelResidualMapping(width, streams=n, groups=groups, rank=rank, read_only=read_only).cuda()
    mod_tri.load_state_dict(mod_ref.state_dict())

    def run(mod, fused: bool):
        mod.zero_grad(set_to_none=True)
        s = streams.clone().detach().requires_grad_(True)
        x, post = more_group_read(
            s, mod.projection, mod.scales, mod.bias,
            mod.u, mod.v_read, mod.alpha, mod.bias_g,
            groups, rank,
            v_write=None if read_only else mod.v_write,
            gate_eps=mod.gate_eps, norm_eps=mod.norm_eps, norm_z=mod.norm_z,
            read_only=read_only, fused=fused,
        )
        if read_only:
            assert post is None
            x.backward(up_x)
            out = x
        else:
            out = more_group_write(s, x + upd, post, fused=fused)
            out.backward(up_s)
        grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters() if p.grad is not None}
        return out.detach(), s.grad.detach(), grads

    out_r, ds_r, gr_r = run(mod_ref, False)
    out_t, ds_t, gr_t = run(mod_tri, True)
    assert _rel_err(out_t, out_r) < 5e-3
    assert _rel_err(ds_t, ds_r) < 1e-2
    for k in gr_r:
        if gr_r[k].float().norm().item() > 1e-6:
            assert _rel_err(gr_t[k], gr_r[k]) < 3e-2, f"MoRE width={width} G={groups} ro={read_only} {k}"

    # Verify G=1 degenerates to iHC (since centered v and centered bias_g are identically 0 for G=1!)
    if groups == 1:
        x_ihc, post_ihc = ihc_read(
            streams, mod_ref.projection, mod_ref.scales, mod_ref.bias,
            gate_eps=mod_ref.gate_eps, norm_eps=mod_ref.norm_eps, read_only=read_only, fused=False,
        )
        x_more, post_more = more_group_read(
            streams, mod_ref.projection, mod_ref.scales, mod_ref.bias,
            mod_ref.u, mod_ref.v_read, mod_ref.alpha, mod_ref.bias_g,
            1, rank, v_write=None if read_only else mod_ref.v_write,
            gate_eps=mod_ref.gate_eps, norm_eps=mod_ref.norm_eps, norm_z=mod_ref.norm_z,
            read_only=read_only, fused=False,
        )
        assert _rel_err(x_more, x_ihc) < 1e-4
        if not read_only:
            assert _rel_err(post_more.squeeze(-1), post_ihc) < 1e-4


# --- xHC (16-stream read, 4-stream active sparse write + MSAR causal temporal conv) --------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_temporal_conv", [False, True])
def test_xhc_16_read_4_sparse_write_and_unselected_invariance(use_temporal_conv: bool):
    torch.manual_seed(47)
    b, t, n, k_act, d = 2, 64, 16, 4, 256
    streams = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    w_sub = torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.05
    up = torch.randn_like(streams)

    mod_ref = XHyperConnection(d, streams=n, active_streams=k_act, index=1, use_temporal_conv=use_temporal_conv, fused=False).cuda()
    mod_tri = XHyperConnection(d, streams=n, active_streams=k_act, index=1, use_temporal_conv=use_temporal_conv, fused=True).cuda()
    mod_tri.load_state_dict(mod_ref.state_dict())

    def run(mod):
        mod.zero_grad(set_to_none=True)
        s = streams.clone().detach().requires_grad_(True)
        h, h_loc, h_post = mod.read(s)
        out = mod.write(s, h @ w_sub, h_loc, h_post)
        out.backward(up)
        return out.detach(), s.grad.detach(), {k: p.grad.detach().clone() for k, p in mod.named_parameters()}

    out_r, ds_r, gr_r = run(mod_ref)
    out_t, ds_t, gr_t = run(mod_tri)

    assert _rel_err(out_t, out_r) < 5e-3
    assert _rel_err(ds_t, ds_r) < 1.5e-2
    for k in gr_r:
        tol = 5e-2 if k == "conv_gate" else 3e-2
        assert _rel_err(gr_t[k], gr_r[k]) < tol, f"xHC conv={use_temporal_conv} {k}"

    # Verify unselected 12 streams preserve BIT-EXACT values and receive ZERO sparse-write grad contamination!
    active_set = set(mod_tri.active_idx.tolist())
    unselected = [i for i in range(n) if i not in active_set]
    assert len(unselected) == n - k_act
    for s_idx in unselected:
        assert torch.equal(out_t[:, :, s_idx, :], streams[:, :, s_idx, :]), f"unselected stream {s_idx} modified!"

    # Test isolated xhc_sparse_write: unselected streams must get bit-exact pass-through grad == up[:, :, s_idx, :]
    s_iso = streams.clone().detach().requires_grad_(True)
    y_iso = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hl = torch.eye(k_act, device="cuda", dtype=torch.float32).view(1, 1, k_act, k_act).expand(b, t, -1, -1).contiguous().requires_grad_(True)
    hp = torch.ones(b, t, k_act, device="cuda", dtype=torch.float32, requires_grad=True)
    out_iso = xhc_sparse_write(s_iso, y_iso, mod_tri.active_idx, hl, hp, fused=True)
    # Upstream grad ONLY on unselected streams -> d_y, d_hl, d_hp MUST BE IDENTICALLY ZERO!
    up_unsel = torch.zeros_like(streams)
    for s_idx in unselected:
        up_unsel[:, :, s_idx, :] = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    out_iso.backward(up_unsel)
    assert y_iso.grad.float().abs().max().item() == 0.0
    assert hl.grad.float().abs().max().item() == 0.0
    assert hp.grad.float().abs().max().item() == 0.0
    for s_idx in unselected:
        assert torch.equal(s_iso.grad[:, :, s_idx, :], up_unsel[:, :, s_idx, :])


# --- ReZero & LayerScale -------------------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("with_norm", [False, True])
@pytest.mark.parametrize("init_val", [0.0, 0.15])
def test_rezero_and_layerscale_parity_and_zero_init(with_norm: bool, init_val: float):
    torch.manual_seed(53)
    b, t, d = 2, 128, 768
    x = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    up_s = torch.randn_like(x)
    up_n = torch.randn_like(x)

    for cls, args in [(ReZero, (init_val,)), (LayerScale, (d, init_val))]:
        m_ref = cls(*args, fused=False).cuda()
        m_tri = cls(*args, fused=True).cuda()

        def run(mod, fp32: bool = False):
            mod.zero_grad(set_to_none=True)
            xi = (x.float() if fp32 else x).clone().detach().requires_grad_(True)
            yi = (y.float() if fp32 else y).clone().detach().requires_grad_(True)
            if with_norm:
                s, n_out = mod(xi, yi, with_norm=True)
                (s.float() * up_s.float() + n_out.float() * up_n.float()).sum().backward()
                out = (s.detach(), n_out.detach())
            else:
                s = mod(xi, yi, with_norm=False)
                s.backward(up_s.float() if fp32 else up_s)
                out = (s.detach(),)
            sc = next(mod.parameters())
            return out, xi.grad.detach(), yi.grad.detach(), sc.grad.detach().clone()

        out_r, dx_r, dy_r, ds_r = run(m_ref, fp32=True)
        out_t, dx_t, dy_t, ds_t = run(m_tri, fp32=False)
        for a, b_t in zip(out_t, out_r):
            assert _rel_err(a, b_t) < 5e-3
        assert _rel_err(dx_t, dx_r) < 1e-2
        if init_val == 0.0:
            # At zero init: output == x (for add), d_y == 0, AND scale grad MUST STILL BE NON-ZERO!
            if not with_norm:
                assert torch.equal(out_t[0], x)
            assert dy_t.float().abs().max().item() == 0.0
            assert ds_t.float().norm().item() > 0.0
        else:
            assert _rel_err(dy_t, dy_r) < 1e-2
        assert _rel_err(ds_t, ds_r) < 1.5e-2
