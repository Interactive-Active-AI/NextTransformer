"""Unit tests for WBS 4c: 6 Research Residual Operators
(mHC-lite, MHAR, Delta AttnRes, Dual AttnRes / DAR, M3Former, TPHC).
"""

from __future__ import annotations

import itertools
import pytest
import torch
import torch.nn as nn

from flash_residuals.ops.attnres import depth_attention, depth_attention_ref
from flash_residuals.ops.mhc import mhc_read, mhc_mix_write, sinkhorn_knopp
from flash_residuals.ops.research import (
    can_use_delta_attnres_triton,
    delta_attnres,
    delta_attnres_ref,
    dual_attnres_read,
    dual_attnres_read_ref,
    dual_attnres_write,
    m3former_read,
    m3former_read_ref,
    mhc_lite_maps_ref,
    mhc_lite_step,
    mhar_read,
    mhar_read_ref,
    permutation_matrices_4,
    tphc_sharded_step,
)
from flash_residuals.modules.research import (
    DeltaAttentionResidual,
    DualAttentionResidual,
    M3FormerResidual,
    MHCLite,
    MultiHeadAttentionResidual,
    TensorParallelHyperConnection,
)

CUDA = torch.cuda.is_available()
pytestmark = pytest.mark.skipif(not CUDA, reason="CUDA required")


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return (af - bf).norm().item() / max(bf.norm().item(), 1e-6)


# ---- 1. mHC-lite ----
def test_mhc_lite_birkhoff_and_parity():
    torch.manual_seed(11)
    B, T, N, D = 2, 16, 4, 128
    mod = MHCLite(D).cuda()
    s_ref = torch.randn(B, T, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    s_fus = s_ref.detach().clone().requires_grad_(True)

    # Verify exact doubly-stochastic Birkhoff properties
    h_pre, h_post, h_res = mhc_lite_maps_ref(s_ref, mod.projection, mod.bias, mod.gates)
    assert (h_res >= -1e-7).all()
    assert torch.allclose(h_res.sum(dim=-1), torch.ones_like(h_res.sum(dim=-1)), atol=1e-5)
    assert torch.allclose(h_res.sum(dim=-2), torch.ones_like(h_res.sum(dim=-2)), atol=1e-5)
    perms = permutation_matrices_4(s_ref.device, torch.float32)
    assert perms.shape == (24, 4, 4)
    assert len(set(tuple(p.flatten().tolist()) for p in perms)) == 24

    # Forward + backward parity (ref vs fused mhc_mix_write)
    w_sub = torch.randn(D, D, device="cuda", dtype=torch.bfloat16) * 0.05
    def sub_fn(u):
        return (u @ w_sub).to(u.dtype)

    out_ref = mhc_lite_step(s_ref, sub_fn, mod.projection, mod.bias, mod.gates, fused=False)
    out_fus = mhc_lite_step(s_fus, sub_fn, mod.projection, mod.bias, mod.gates, fused=True)
    assert _rel_err(out_fus, out_ref) < 5e-3

    go = torch.randn_like(out_ref)
    grads_ref = torch.autograd.grad(out_ref, (s_ref, mod.projection, mod.bias, mod.gates), go)
    grads_fus = torch.autograd.grad(out_fus, (s_fus, mod.projection, mod.bias, mod.gates), go)
    for name, gf, gr in zip(("streams", "proj", "bias", "gates"), grads_fus, grads_ref):
        assert _rel_err(gf, gr) < 1e-2, f"mHC-lite {name} grad mismatch: {_rel_err(gf, gr)}"


# ---- 2. MHAR ----
@pytest.mark.parametrize("heads", [1, 4, 8])
def test_mhar_parity_and_heads1_equiv(heads):
    torch.manual_seed(22 + heads)
    B, T, S, D = 2, 32, 8, 256
    srcs_ref = [torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(S)]
    srcs_fus = [x.detach().clone().requires_grad_(True) for x in srcs_ref]
    q_ref = (torch.randn(heads, D // heads, device="cuda", dtype=torch.float32) * 0.1).requires_grad_(True)
    q_fus = q_ref.detach().clone().requires_grad_(True)

    out_ref = mhar_read_ref(q_ref, srcs_ref, heads=heads)
    out_fus = mhar_read(q_fus, srcs_fus, heads=heads, fused=True)
    assert _rel_err(out_fus, out_ref) < 5e-3

    go = torch.randn_like(out_ref)
    g_ref = torch.autograd.grad(out_ref, [q_ref, *srcs_ref], go)
    g_fus = torch.autograd.grad(out_fus, [q_fus, *srcs_fus], go)
    for idx, (gf, gr) in enumerate(zip(g_fus, g_ref)):
        assert _rel_err(gf, gr) < (2e-2 if idx == 0 else 1e-2), f"MHAR heads={heads} idx={idx} err={_rel_err(gf, gr)}"

    assert out_ref.shape == (B, T, D) and out_fus.shape == (B, T, D)
    # heads=1 MUST recover standard AttnRes identically!
    if heads == 1:
        srcs_f32 = [x.float() for x in srcs_ref]
        keys_f32 = [torch.nn.functional.rms_norm(x, (D,), eps=1e-6) for x in srcs_f32]
        attnres_f32 = depth_attention_ref(q_ref.squeeze(0), srcs_f32, keys_f32)
        mhar_f32 = mhar_read_ref(q_ref, srcs_f32, heads=1)
        assert _rel_err(mhar_f32, attnres_f32) < 1e-5
        assert _rel_err(out_fus, attnres_f32) < 6e-3


# ---- 3. Delta AttnRes ----
@pytest.mark.parametrize("S", [2, 6, 12])
def test_delta_attnres_parity_and_adjacent_grads(S):
    torch.manual_seed(33 + S)
    B, T, D = 2, 32, 256
    # Cumulative states b_0, b_1, ..., b_{S-1}
    states_ref = [torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(S)]
    states_fus = [x.detach().clone().requires_grad_(True) for x in states_ref]
    q_ref = (torch.randn(D, device="cuda", dtype=torch.float32) * 0.1).requires_grad_(True)
    q_fus = q_ref.detach().clone().requires_grad_(True)

    assert can_use_delta_attnres_triton(q_fus, states_fus)
    out_ref = delta_attnres_ref(q_ref, states_ref)
    out_fus = delta_attnres(q_fus, states_fus, fused=True)
    assert _rel_err(out_fus, out_ref) < 5e-3

    go = torch.randn_like(out_ref)
    g_ref = torch.autograd.grad(out_ref, [q_ref, *states_ref], go)
    g_fus = torch.autograd.grad(out_fus, [q_fus, *states_fus], go)
    for idx, (gf, gr) in enumerate(zip(g_fus, g_ref)):
        assert _rel_err(gf, gr) < 2e-2, f"DeltaAttnRes S={S} idx={idx} err={_rel_err(gf, gr)}"


# ---- 4. Dual AttnRes (DAR) ----
def test_dual_attnres_symmetry_and_parity():
    torch.manual_seed(44)
    B, T, S, D = 2, 32, 6, 256
    ha_ref = [torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(S)]
    hb_ref = [torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(S)]
    ha_fus = [x.detach().clone().requires_grad_(True) for x in ha_ref]
    hb_fus = [x.detach().clone().requires_grad_(True) for x in hb_ref]
    qa_ref = torch.randn(D, device="cuda", dtype=torch.float32, requires_grad=True)
    qb_ref = torch.randn(D, device="cuda", dtype=torch.float32, requires_grad=True)
    qa_fus = qa_ref.detach().clone().requires_grad_(True)
    qb_fus = qb_ref.detach().clone().requires_grad_(True)

    oa_ref, ob_ref = dual_attnres_read_ref(qa_ref, qb_ref, ha_ref, hb_ref)
    oa_fus, ob_fus = dual_attnres_read(qa_fus, qb_fus, ha_fus, hb_fus, fused=True)
    assert _rel_err(oa_fus, oa_ref) < 5e-3
    assert _rel_err(ob_fus, ob_ref) < 5e-3

    # Symmetry check: swapping (ha, hb) and (qa, qb) swaps (oa, ob)
    oa_swap, ob_swap = dual_attnres_read(qb_fus, qa_fus, hb_fus, ha_fus, fused=True)
    assert torch.allclose(oa_swap, ob_fus, atol=1e-4, rtol=1e-4)
    assert torch.allclose(ob_swap, oa_fus, atol=1e-4, rtol=1e-4)

    # Cross-stream gradients must be non-zero (oa depends on hb keys; ob depends on ha keys)
    go_a = torch.randn_like(oa_ref)
    go_b = torch.randn_like(ob_ref)
    ga_on_hb = torch.autograd.grad(oa_fus, hb_fus, go_a, retain_graph=True)
    assert all(g.abs().max().item() > 0 for g in ga_on_hb), "Cross-stream grad d(out_a)/d(history_b) must be non-zero!"

    g_ref = torch.autograd.grad((oa_ref, ob_ref), [qa_ref, qb_ref, *ha_ref, *hb_ref], (go_a, go_b))
    g_fus = torch.autograd.grad((oa_fus, ob_fus), [qa_fus, qb_fus, *ha_fus, *hb_fus], (go_a, go_b))
    for idx, (gf, gr) in enumerate(zip(g_fus, g_ref)):
        assert _rel_err(gf, gr) < 1e-2, f"DAR read idx={idx} err={_rel_err(gf, gr)}"

    # Write parity
    ga = torch.tensor(0.7, device="cuda", dtype=torch.float32, requires_grad=True)
    gb = torch.tensor(1.2, device="cuda", dtype=torch.float32, requires_grad=True)
    upd = torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    na_ref, nb_ref = dual_attnres_write(ha_ref[-1], hb_ref[-1], upd, ga, gb, fused=False)
    na_fus, nb_fus = dual_attnres_write(ha_ref[-1], hb_ref[-1], upd, ga, gb, fused=True)
    assert _rel_err(na_fus, na_ref) < 5e-3
    assert _rel_err(nb_fus, nb_ref) < 5e-3


# ---- 5. M3Former ----
def test_m3former_4branch_and_zero_init_recovery():
    torch.manual_seed(55)
    B, T, S, D, G = 2, 32, 8, 256, 4
    mod = M3FormerResidual(D, num_groups=G).cuda()
    srcs = [torch.randn(B, T, D, device="cuda", dtype=torch.bfloat16) for _ in range(S)]

    # Zero-init gate MUST recover sources[-1] identically across all 4 branches
    out_init = mod(srcs, use_init_gate=True, fused=True)
    assert out_init.shape == (4, B, T, D)
    for b_idx in range(4):
        assert torch.equal(out_init[b_idx], srcs[-1]), f"branch {b_idx} did not recover sources[-1] at init!"

    # Non-zero queries & gate: verify fused vs ref parity + grads
    with torch.no_grad():
        mod.queries.normal_(std=0.2)
        mod.residual_init_gate.copy_(torch.tensor([0.3, 0.5, 0.7, 0.9], device="cuda"))
    srcs_ref = [x.detach().clone().requires_grad_(True) for x in srcs]
    srcs_fus = [x.detach().clone().requires_grad_(True) for x in srcs]
    q_ref = mod.queries.detach().clone().requires_grad_(True)
    q_fus = mod.queries.detach().clone().requires_grad_(True)
    g_init_ref = mod.residual_init_gate.detach().clone().requires_grad_(True)
    g_init_fus = mod.residual_init_gate.detach().clone().requires_grad_(True)

    out_ref = m3former_read_ref(q_ref, srcs_ref, num_groups=G, residual_init_gate=g_init_ref)
    out_fus = m3former_read(q_fus, srcs_fus, num_groups=G, residual_init_gate=g_init_fus, fused=True)
    assert _rel_err(out_fus, out_ref) < 5e-3

    go = torch.randn_like(out_ref)
    gr = torch.autograd.grad(out_ref, [q_ref, g_init_ref, *srcs_ref], go)
    gf = torch.autograd.grad(out_fus, [q_fus, g_init_fus, *srcs_fus], go)
    for idx, (a, b) in enumerate(zip(gf, gr)):
        assert _rel_err(a, b) < 1e-2, f"M3Former idx={idx} err={_rel_err(a, b)}"


# ---- 6. TPHC ----
@pytest.mark.parametrize("tp_size", [2, 4])
def test_tphc_sharded_equals_unsharded(tp_size):
    torch.manual_seed(66 + tp_size)
    B, T, N, D = 2, 16, 4, 256
    d_local = D // tp_size
    c = 2 * N + N * N

    # Build sharded TPHC module
    mod = TensorParallelHyperConnection(D, streams=N, tp_size=tp_size).cuda()
    s_full = torch.randn(B, T, N, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    # Full projection concatenated across TP shards in the exact order [n, tp, d_local] -> [n, d]
    # Note: each shard reshapes [B,T,N,d_local] -> [B,T,N*d_local] @ proj_shards[r]
    # Reconstruct equivalent full projection [N*D, C] by scattering shard columns per stream!
    proj_full = torch.empty(N, D, c, device="cuda", dtype=torch.float32)
    for r, p in enumerate(mod.proj_shards):
        proj_full[:, r * d_local : (r + 1) * d_local, :] = p.detach().view(N, d_local, c)
    proj_full = proj_full.reshape(N * D, c).requires_grad_(True)

    # Elementwise sublayer so sharded & unsharded sublayers are mathematically identical
    scale = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.5
    def full_sub(u):
        return (torch.nn.functional.silu(u.float()) * scale.float()).to(u.dtype)

    shard_scales = scale.chunk(tp_size, dim=-1)
    shard_fns = [
        (lambda sc: (lambda u: (torch.nn.functional.silu(u.float()) * sc.float()).to(u.dtype)))(sc)
        for sc in shard_scales
    ]

    # Reference unsharded mHC step
    bias_full = mod.bias.detach().clone().requires_grad_(True)
    gates_full = mod.gates.detach().clone().requires_grad_(True)
    flat = torch.nn.functional.rms_norm(s_full.reshape(B, T, N * D).float(), (N * D,), eps=1e-6).to(s_full.dtype)
    logits = (flat @ proj_full.to(flat.dtype)).float()
    pre_l, post_l, res_l = logits.split((N, N, N * N), dim=-1)
    b_pre, b_post, b_res = bias_full.split((N, N, N * N), dim=-1)
    h_pre = torch.sigmoid(gates_full[0] * pre_l + b_pre)
    h_post = 2.0 * torch.sigmoid(gates_full[1] * post_l + b_post)
    h_res = sinkhorn_knopp((gates_full[2] * res_l + b_res).unflatten(-1, (N, N)), 20, fused=False)
    u_full = torch.einsum("btn,btnd->btd", h_pre.to(s_full.dtype), s_full)
    y_full = full_sub(u_full)
    out_full = mhc_mix_write((s_full, h_res), y_full, h_post, fused=False)

    # Sharded TPHC step
    s_shards = [x.detach().clone().requires_grad_(True) for x in s_full.chunk(tp_size, dim=-1)]
    out_shards, stats = tphc_sharded_step(
        s_shards, shard_fns, list(mod.proj_shards), mod.bias, mod.gates, iterations=20, fused=True,
    )
    out_sharded = torch.cat(out_shards, dim=-1)
    assert _rel_err(out_sharded, out_full) < 5e-3
    assert stats["comm_reduction_ratio"] > 15.0, f"Expected large comm reduction, got {stats}"

    # Backward parity
    go = torch.randn_like(out_full)
    g_full = torch.autograd.grad(out_full, (s_full, bias_full, gates_full), go)
    g_sharded = torch.autograd.grad(out_sharded, (*s_shards, mod.bias, mod.gates), go)
    ds_sharded = torch.cat(g_sharded[:tp_size], dim=-1)
    assert _rel_err(ds_sharded, g_full[0]) < 1e-2
    assert _rel_err(g_sharded[tp_size], g_full[1]) < 1e-2
    assert _rel_err(g_sharded[tp_size + 1], g_full[2]) < 1e-2
