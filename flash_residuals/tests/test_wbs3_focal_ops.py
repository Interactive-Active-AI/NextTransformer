"""Unit, gradient, memory, and checkpointing tests for WBS 3 focal experiments:
1. Gated Residual (Qwen3.8-Flash-Next / Qwen4 GR)
2. DeepSeek V4.1 Single-Pass mHC
3. Inkling 2 Multi-Query Block AttnRes
"""

from __future__ import annotations

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from flash_residuals.modules.attnres import MultiQueryAttentionResidualRead
from flash_residuals.modules.gated import GatedResidual
from flash_residuals.modules.mhc import SinglePassMHC
from flash_residuals.ops.attnres import depth_attention, multi_query_depth_attention
from flash_residuals.ops.gated import gated_read, gated_write


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-8)


def _measure_saved_bytes(fn):
    seen = set()
    total = [0]

    def pack(t):
        if isinstance(t, torch.Tensor):
            key = (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
            if key not in seen:
                seen.add(key)
                total[0] += t.numel() * t.element_size()
        return t

    def unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = fn()
    return out, total[0]


# --- 1. Gated Residual (Qwen4 GR) ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("fuse_read,fuse_write,save_read_gate", [
    (True, False, True),
    (True, False, False),
    (False, True, False),
    (True, True, True),
    (True, True, False),
])
@pytest.mark.parametrize("use_norm_weight", [True, False])
def test_gated_residual_ablations_parity(fuse_read: bool, fuse_write: bool, save_read_gate: bool, use_norm_weight: bool):
    torch.manual_seed(11)
    b, t, n, d, r = 2, 64, 4, 256, 32
    streams = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    w_sub = torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.05
    up = torch.randn_like(streams)

    mod_ref = GatedResidual(
        d, streams=n, rank=r, use_norm_weight=use_norm_weight, fuse_read=False, fuse_write=False
    ).cuda()
    mod_tri = GatedResidual(
        d, streams=n, rank=r, use_norm_weight=use_norm_weight,
        fuse_read=fuse_read, fuse_write=fuse_write, save_read_gate=save_read_gate,
    ).cuda()
    mod_tri.load_state_dict(mod_ref.state_dict())

    def run(mod):
        mod.zero_grad(set_to_none=True)
        s = streams.clone().detach().requires_grad_(True)
        x, gw = mod.read(s)
        y = x @ w_sub
        out = mod.write(s, y, gw)
        out.backward(up)
        grads = {k: p.grad.detach().clone() for k, p in mod.named_parameters()}
        return out.detach(), x.detach(), gw.detach(), s.grad.detach(), grads

    out_r, x_r, gw_r, ds_r, gr_r = run(mod_ref)
    out_t, x_t, gw_t, ds_t, gr_t = run(mod_tri)

    assert _rel_err(out_t, out_r) < 5e-3
    assert _rel_err(x_t, x_r) < 5e-3
    assert _rel_err(gw_t, gw_r) < 5e-3
    assert _rel_err(ds_t, ds_r) < 1e-2
    for name in gr_r:
        err = _rel_err(gr_t[name], gr_r[name])
        assert err < 2.5e-2, f"{name} err={err:.4e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_gated_residual_final_read_only_and_saved_bytes():
    torch.manual_seed(17)
    b, t, n, d, r = 2, 128, 4, 512, 64
    streams = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)

    # Read-only final aggregation parity
    mod_ref = GatedResidual(d, streams=n, rank=r, read_only=True, fuse_read=False).cuda()
    mod_tri = GatedResidual(d, streams=n, rank=r, read_only=True, fuse_read=True, save_read_gate=False).cuda()
    mod_tri.load_state_dict(mod_ref.state_dict())
    up = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    s_r = streams.clone().detach().requires_grad_(True)
    x_r, gw_r = mod_ref.read(s_r)
    assert gw_r is None
    x_r.backward(up)

    s_t = streams.clone().detach().requires_grad_(True)
    x_t, gw_t = mod_tri.read(s_t)
    assert gw_t is None
    x_t.backward(up)
    assert _rel_err(x_t, x_r) < 5e-3
    assert _rel_err(s_t.grad, s_r.grad) < 1e-2

    # Verify save_read_gate=False (recompute) saves far fewer activation bytes than save_read_gate=True
    mod_save = GatedResidual(d, streams=n, rank=r, fuse_read=True, fuse_write=True, save_read_gate=True).cuda()
    mod_recomp = GatedResidual(d, streams=n, rank=r, fuse_read=True, fuse_write=True, save_read_gate=False).cuda()
    mod_recomp.load_state_dict(mod_save.state_dict())

    s1 = streams.clone().detach().requires_grad_(True)
    _, bytes_save = _measure_saved_bytes(lambda: mod_save.read(s1)[0])
    s2 = streams.clone().detach().requires_grad_(True)
    _, bytes_recomp = _measure_saved_bytes(lambda: mod_recomp.read(s2)[0])
    # Recompute avoids saving both H_hat [B,T,N,D] and g_read [B,T,N,D] (~2x stream size saved)
    assert bytes_recomp < bytes_save * 0.6, f"recomp={bytes_recomp} vs save={bytes_save}"


# --- 2. DeepSeek V4.1 Single-Pass mHC -----------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["fuse_update_read", "fuse_all"])
@pytest.mark.parametrize("pre_norm", [False, True])
def test_single_pass_mhc_modes_and_cross_layer_grad_flow(mode: str, pre_norm: bool):
    torch.manual_seed(23)
    b, t, n, d = 2, 64, 4, 256
    num_sublayers = 4
    x0 = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    sub_w = [torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(num_sublayers)]
    up = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    sp_ref = SinglePassMHC(d, num_sublayers, streams=n, iterations=20, pre_norm=pre_norm, mode="ref").cuda()
    for p in sp_ref.predictors:
        with torch.no_grad():
            p.projection.normal_(std=0.02)
    sp_fast = SinglePassMHC(d, num_sublayers, streams=n, iterations=20, pre_norm=pre_norm, mode=mode).cuda()
    sp_fast.load_state_dict(sp_ref.state_dict())

    def run(sp, fp32: bool = False):
        sp.zero_grad(set_to_none=True)
        s = (x0.float() if fp32 else x0).clone().detach().requires_grad_(True)
        ws = [w.float() if fp32 else w for w in sub_w]
        u, st, w_curr, w_next = sp.init_sublayer(s)
        for k in range(num_sublayers - 1):
            y = u @ ws[k]
            st, u, w_next2 = sp.step_sublayer(k, st, y, w_curr, w_next)
            w_curr, w_next = w_next, w_next2
        y_last = u @ ws[-1]
        out = sp.final_readout(st, y_last, w_curr)
        out.backward(up.float() if fp32 else up)
        grads = {k: p.grad.detach().clone() for k, p in sp.named_parameters()}
        return out.detach(), s.grad.detach(), grads

    out_fp32, ds_fp32, gr_fp32 = run(sp_ref, fp32=True)
    _, _, gr_bf16 = run(sp_ref, fp32=False)
    out_f, ds_f, gr_f = run(sp_fast, fp32=False)

    assert _rel_err(out_f, out_fp32) < 1e-2
    assert _rel_err(ds_f, ds_fp32) < 1.5e-2
    # Every predictor including cross-layer predictors (0, 1, 2, 3) must receive non-zero matching grads!
    for k in range(num_sublayers):
        for suffix in ("projection", "bias", "gates"):
            name = f"predictors.{k}.{suffix}"
            assert gr_f[name].float().norm().item() > 0.0, f"{name} received zero grad!"
            err_fast = _rel_err(gr_f[name], gr_fp32[name])
            err_bf16 = _rel_err(gr_bf16[name], gr_fp32[name])
            tol = max(2.5e-2, 2.0 * err_bf16)
            assert err_fast < tol, f"{mode} pre_norm={pre_norm} {name} fast={err_fast:.4e} bf16_ref={err_bf16:.4e}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["fuse_update_read", "fuse_all"])
@pytest.mark.parametrize("iterations", [20, 21])
@pytest.mark.parametrize("d", [192, 256])
def test_single_pass_mhc_deterministic_projection_grads(mode, iterations, d):
    # An uneven row count exercises several projection panels and a partial
    # tail in both the paired initialization and the next predictor.
    torch.manual_seed(1701)
    sp = SinglePassMHC(d, 3, streams=4, iterations=iterations, pre_norm=True, mode=mode).cuda()
    with torch.no_grad():
        for predictor in sp.predictors:
            predictor.projection.normal_(std=0.02)
    s = torch.randn(1, 1027, 4, d, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    y = torch.randn(1, 1027, d, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        u, state, current, nxt = sp.init_sublayer(s)
        state, read, predicted = sp.step_sublayer(0, state, y, current, nxt)
        outputs = (u, state, read, *predicted)
        inputs = (s, y, *sp.parameters())
        upstream = tuple(torch.randn_like(t) for t in outputs)

        def gradients():
            return torch.autograd.grad(outputs, inputs, upstream, retain_graph=True)

        ordinary = gradients()
        # The backward pass must honor a switch made after forward.
        torch.use_deterministic_algorithms(True)
        initial = gradients()
        gate_ids = {id(predictor.gates) for predictor in sp.predictors}
        for param, actual, expected in zip(inputs, initial, ordinary):
            if id(param) in gate_ids:
                # Atomic FP32 gate sums can nearly cancel on the long Sinkhorn
                # path. Only this cross-mode check needs an absolute tolerance.
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
            else:
                assert _rel_err(actual, expected) < 2e-5
        for _ in range(3):
            torch.testing.assert_close(gradients(), initial, rtol=0, atol=0)
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_single_pass_mhc_activation_checkpointing():
    torch.manual_seed(29)
    b, t, n, d = 2, 64, 4, 256
    num_sublayers = 4
    x0 = torch.randn(b, t, n, d, device="cuda", dtype=torch.bfloat16)
    sub_w = [torch.randn(d, d, device="cuda", dtype=torch.bfloat16) * 0.05 for _ in range(num_sublayers)]
    up = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)

    sp1 = SinglePassMHC(d, num_sublayers, streams=n, iterations=20, pre_norm=True, mode="fuse_all").cuda()
    for p in sp1.predictors:
        with torch.no_grad():
            p.projection.normal_(std=0.02)
    sp2 = SinglePassMHC(d, num_sublayers, streams=n, iterations=20, pre_norm=True, mode="fuse_all").cuda()
    sp2.load_state_dict(sp1.state_dict())

    def run(sp, use_ckpt: bool):
        sp.zero_grad(set_to_none=True)
        s = x0.clone().detach().requires_grad_(True)
        u, st, w_curr, w_next = sp.init_sublayer(s)
        for k in range(num_sublayers - 1):
            def _body(st_in, u_in, pre_c, post_c, res_c, pre_n, post_n, res_n, _k=k):
                y = u_in @ sub_w[_k]
                st_o, u_o, w2 = sp.step_sublayer(_k, st_in, y, (pre_c, post_c, res_c), (pre_n, post_n, res_n))
                if w2 is None:
                    return st_o, u_o
                return st_o, u_o, w2[0], w2[1], w2[2]

            args = (st, u, *w_curr, *w_next)
            res = checkpoint(_body, *args, use_reentrant=False) if use_ckpt else _body(*args)
            if len(res) == 2:
                st, u = res
                w_next2 = None
            else:
                st, u, p2, po2, r2 = res
                w_next2 = (p2, po2, r2)
            w_curr, w_next = w_next, w_next2
        out = sp.final_readout(st, u @ sub_w[-1], w_curr)
        out.backward(up)
        return out.detach(), s.grad.detach(), {k: p.grad.detach().clone() for k, p in sp.named_parameters()}

    o1, ds1, g1 = run(sp1, False)
    o2, ds2, g2 = run(sp2, True)
    assert _rel_err(o1, o2) < 1e-4
    assert _rel_err(ds1, ds2) < 1e-3
    for k in g1:
        assert _rel_err(g1[k], g2[k]) < 1e-3, f"ckpt mismatch on {k}"


# --- 3. Inkling 2 Multi-Query Block AttnRes -----------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_queries", [1, 3, 4, 8])
@pytest.mark.parametrize("num_groups", [1, 4])
@pytest.mark.parametrize("normalize_values", [False, True])
def test_multi_query_attnres_parity(num_queries: int, num_groups: int, normalize_values: bool):
    torch.manual_seed(31)
    b, t, s_cnt, d = 2, 64, 6, 256
    srcs = [torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16) for _ in range(s_cnt)]
    q = torch.randn(num_queries, num_groups, d // num_groups, device="cuda", dtype=torch.float32) * 0.2
    up = torch.randn(num_queries, b, t, d, device="cuda", dtype=torch.bfloat16)

    def run(fused: bool):
        q_in = q.clone().detach().requires_grad_(True)
        s_in = [x.clone().detach().requires_grad_(True) for x in srcs]
        out = multi_query_depth_attention(
            q_in, s_in, num_groups=num_groups, normalize_values=normalize_values, fused=fused
        )
        out.backward(up)
        return out.detach(), q_in.grad.detach(), [x.grad.detach() for x in s_in]

    out_r, dq_r, ds_r = run(False)
    out_t, dq_t, ds_t = run(True)

    assert _rel_err(out_t, out_r) < 5e-3
    assert _rel_err(dq_t, dq_r) < 2e-2
    for i in range(s_cnt):
        assert _rel_err(ds_t[i], ds_r[i]) < 1.5e-2, f"source[{i}] grad err"

    # Q=1, G=1, normalize_values=False must match standard depth_attention
    if num_queries == 1 and num_groups == 1 and not normalize_values:
        keys = [torch.nn.functional.rms_norm(x, (d,), eps=1e-6) for x in srcs]
        out_std = depth_attention(q.view(d), srcs, keys, fused=False)
        assert _rel_err(out_t[0], out_std) < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("normalized,rows,width", [(True, 1024, 1024), (True, 129, 256), (False, 1024, 1024)])
@pytest.mark.parametrize("forward_mode,backward_mode", [(True, True), (True, False), (False, True)])
def test_multi_query_attnres_deterministic(normalized, rows, width, forward_mode, backward_mode):
    torch.manual_seed(37)
    # Pair reads of the same history. Distinct upstreams exercise grouped
    # row-wise backward even on GPUs with a persistent shared-gradient path.
    specs = [(3, 1), (1, 1)] if normalized else [(4, 4), (8, 8)]
    srcs = [torch.randn(1, rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2)]
    queries = [(0.02 * torch.randn(q, g, width // g, device="cuda")).requires_grad_() for q, g in specs]
    grads = [torch.randn(q, *srcs[0].shape, device="cuda", dtype=torch.bfloat16) for q, _ in specs]

    def read(fused):
        return tuple(
            multi_query_depth_attention(q, srcs, num_groups=q.shape[1], normalize_values=normalized, fused=fused)
            for q in queries
        )

    inputs = (*queries, *srcs)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(False)
        reference = torch.autograd.grad(read(False), inputs, grads)
        torch.use_deterministic_algorithms(forward_mode)
        out = read(True)
        torch.use_deterministic_algorithms(backward_mode)
        initial = torch.autograd.grad(out, inputs, grads, retain_graph=True)
        for actual, expected in zip(initial, reference):
            assert _rel_err(actual, expected) < 2e-2
        for _ in range(3):
            repeated = torch.autograd.grad(out, inputs, grads, retain_graph=True)
            for actual, expected in zip(repeated, initial):
                assert torch.equal(actual, expected)
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_multi_query_attnres_many_groups():
    groups = 65536
    x = torch.ones(1, 1, groups * 16, device="cuda", dtype=torch.bfloat16)
    q = torch.zeros(1, groups, 16, device="cuda", requires_grad=True)
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        y = multi_query_depth_attention(q, [x, -x], num_groups=groups, fused=True)
        dq, = torch.autograd.grad(y, q, torch.ones_like(y))
        torch.testing.assert_close(dq, torch.full_like(q, 16.0))
    finally:
        torch.set_deterministic_debug_mode(previous)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_multi_query_attnres_cpu_fallback():
    torch.manual_seed(0)
    mod = MultiQueryAttentionResidualRead(64, num_queries=3, num_groups=1, normalize_values=True)
    srcs = [torch.randn(2, 8, 64, requires_grad=True) for _ in range(4)]
    out = mod(srcs)
    assert out.shape == (3, 2, 8, 64)
    out.sum().backward()
    assert mod.queries.grad is not None
    assert all(s.grad is not None for s in srcs)
