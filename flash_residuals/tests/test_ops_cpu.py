"""CPU tests covering all 9 residual families' reference operators and standalone modules."""

from __future__ import annotations

import torch

from flash_residuals import (
    AttentionResidualRead,
    ButterflyReadout,
    ButterflySublayer,
    DepthRead,
    HyperConnection,
    IdentityHyperConnection,
    ManifoldHyperConnection,
    MultiChannelResidualMapping,
    SimpleHCGroupGates,
    TemporalAugmentation,
)
from flash_residuals.ops import (
    add_mix_norm,
    add_norm,
    butterfly_so8,
    completed_read,
    depth_attention,
    hc_read,
    hc_write,
    ihc_read,
    ihc_write,
    merge_partial,
    mhc_maps,
    mhc_read,
    mhc_write,
    mix_norm,
    more_group_read,
    more_group_write,
    residual_mix,
    rms_norm,
    simplehc_group_sizes,
    sinkhorn_knopp,
    source_key,
    temporal,
    value_residual,
)


def _check_finite_grads(loss: torch.Tensor, tensors) -> None:
    loss.backward()
    for t in tensors:
        assert t.grad is not None and torch.isfinite(t.grad).all()


def test_common_and_base_ops_cpu():
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, requires_grad=True)
    x0 = torch.randn(2, 8, 64, requires_grad=True)
    d = torch.randn(2, 8, 64, requires_grad=True)
    a = torch.tensor(0.8, requires_grad=True)
    b = torch.tensor(0.2, requires_grad=True)

    y_norm = rms_norm(x, fused=False)
    y_mix = residual_mix(a, x, b, x0, fused=False)
    s1, y1 = add_norm(x, d, fused=False)
    s2, y2 = mix_norm(a, x, b, x0, fused=False)
    s3, y3 = add_mix_norm(a, x, d, b, x0, fused=False)

    v = torch.randn(2, 8, 4, 16, requires_grad=True)
    e = torch.randn(2, 8, 4, 16, requires_grad=True)
    gate = torch.rand(2, 8, 4, requires_grad=True)
    yv = value_residual(v, gate, e, fused=False)

    loss = (y_norm + y_mix + s1 + y1 + s2 + y2 + s3 + y3).sum() + yv.sum()
    _check_finite_grads(loss, [x, x0, d, a, b, v, e, gate])


def test_hc_module_and_ops_cpu():
    torch.manual_seed(1)
    mod = HyperConnection(width=64, streams=4, index=1, gate_init=0.05)
    streams = torch.randn(2, 8, 4, 64, requires_grad=True)
    layer_in, mixed, beta = mod.read(streams, fused=False)
    assert layer_in.shape == (2, 8, 64)
    assert mixed.shape == (2, 8, 4, 64)
    assert beta.shape == (2, 8, 4)
    # At init with zero dynamic projections, read selects stream `index % streams`.
    torch.testing.assert_close(layer_in, streams[:, :, 1])
    out = mod.write(mixed, layer_in * 0.5, beta, fused=False)
    _check_finite_grads(out.sum(), [streams, *mod.parameters()])

    # Functional API also supports flattened 1-D static_alpha (MoE convention).
    li2, mx2, b2 = hc_read(
        streams.detach(),
        mod.dynamic_alpha,
        mod.dynamic_beta,
        mod.static_alpha.flatten(),
        mod.static_beta,
        mod.alpha_scale,
        mod.beta_scale,
        fused=False,
    )
    torch.testing.assert_close(li2, layer_in.detach())
    torch.testing.assert_close(mx2, mixed.detach())
    torch.testing.assert_close(b2, beta.detach())
    torch.testing.assert_close(hc_write(mx2, li2 * 0.5, b2, fused=False), out.detach())


def test_mhc_sinkhorn_module_and_ops_cpu():
    torch.manual_seed(2)
    logits = torch.randn(2, 8, 4, 4, requires_grad=True)
    ds = sinkhorn_knopp(logits, iterations=20, fused=False)
    torch.testing.assert_close(ds.sum(-1), torch.ones(2, 8, 4), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ds.sum(-2), torch.ones(2, 8, 4), atol=1e-3, rtol=1e-3)
    _check_finite_grads(ds.square().sum(), [logits])

    mod = ManifoldHyperConnection(width=64, streams=4, index=2, iterations=10)
    with torch.no_grad():
        mod.projection.normal_(std=0.02)
    streams = torch.randn(2, 8, 4, 64, requires_grad=True)
    pre, post, res = mod.maps(streams, fused=False)
    assert pre.shape == (2, 8, 4) and post.shape == (2, 8, 4) and res.shape == (2, 8, 4, 4)
    layer_in, mixed, post2 = mod.read(streams, fused=False)
    torch.testing.assert_close(post2, post)
    out = mod.write(mixed, layer_in * 0.25, post2, fused=False)
    _check_finite_grads(out.sum(), [streams, *mod.parameters()])

    # Functional API matches module.
    li_f, mx_f, p_f = mhc_read(streams.detach(), mod.projection, mod.bias, mod.gates, mod.iterations, fused=False)
    torch.testing.assert_close(li_f, layer_in.detach())
    torch.testing.assert_close(mhc_write(mx_f, li_f * 0.25, p_f, fused=False), out.detach())
    pre_f, post_f, res_f = mhc_maps(streams.detach(), mod.projection, mod.bias, mod.gates, mod.iterations, fused=False)
    torch.testing.assert_close(res_f, res.detach())


def test_attnres_module_and_ops_cpu():
    torch.manual_seed(3)
    mod = AttentionResidualRead(width=64)
    sources = [torch.randn(2, 8, 64, requires_grad=True) for _ in range(4)]
    out = mod(sources, fused=False)
    # Zero-initialized query yields uniform average across sources.
    torch.testing.assert_close(out, sum(sources) / 4.0)
    keys = [rms_norm(s, fused=False) for s in sources]
    out_fn = depth_attention(mod.query, sources, keys, fused=False)
    torch.testing.assert_close(out_fn, out)
    _check_finite_grads(out.sum(), [mod.query, *sources])


def test_msar_modules_and_ops_cpu():
    torch.manual_seed(4)
    aug = TemporalAugmentation(width=32)
    with torch.no_grad():
        for w in aug.taps:
            w.normal_(std=0.05)
    raw = torch.randn(2, 16, 32, requires_grad=True)
    aug_out = aug(raw, fused=False)
    assert aug_out.shape == (2, 16, 4, 32)

    # Causality check: perturbing the last token must not affect earlier positions.
    raw_perturbed = raw.detach().clone()
    raw_perturbed[:, -1] += 10.0
    aug_perturbed = temporal(raw_perturbed, aug.taps, fused=False)
    torch.testing.assert_close(aug_out[:, :-1].detach(), aug_perturbed[:, :-1])

    read_mod = DepthRead(width=32)
    keys = [source_key(aug_out)]
    queries = read_mod.query.unsqueeze(0)
    retrieved, lse = completed_read(queries, [aug_out], keys, fused=False)
    merged = merge_partial(retrieved[0], lse[0], aug_out, keys[0], read_mod.query)
    hidden = read_mod(merged)
    assert hidden.shape == (2, 16, 32)
    _check_finite_grads(hidden.sum(), [raw, *aug.parameters(), *read_mod.parameters()])


def test_butterfly_res_modules_and_ops_cpu():
    torch.manual_seed(5)
    x = torch.randn(2, 6, 2, 8, 32, requires_grad=True)
    theta = torch.randn(2, 6, 2, 12)
    # Orthogonal SO(8): reverse rotation with -theta inverts forward rotation.
    rot = butterfly_so8(x, theta, reverse=False)
    inv = butterfly_so8(rot, -theta, reverse=True)
    torch.testing.assert_close(inv, x, atol=1e-5, rtol=1e-5)

    sub_qkv = ButterflySublayer(width=64, groups=2, streams=8, n_roles=3, rank=16, reverse_bf=False)
    readout = ButterflyReadout(width=64, groups=2, streams=8)
    (uq, uk, uv), fb = sub_qkv.read(x, fused=False)
    y = (uq + uk + uv) / 3.0
    x_next, _ = sub_qkv.write(x, y, fb, fused=False)
    out = readout(x_next)
    assert out.shape == (2, 6, 64)
    _check_finite_grads(out.sum(), [x, *sub_qkv.parameters(), *readout.parameters()])


def test_simplehc_ihc_more_reference_cpu():
    torch.manual_seed(6)
    assert simplehc_group_sizes(10, 4) == (4, 4, 2)
    streams = torch.randn(2, 8, 4, 64, requires_grad=True)

    # SimpleHC
    shc = SimpleHCGroupGates(width=64, streams=4, size=2)
    out_shc = shc.apply_group(streams, [lambda h: h * 0.5, lambda h: h * 0.25])
    assert out_shc.shape == streams.shape
    _check_finite_grads(out_shc.sum(), [streams, *shc.parameters()])

    # iHC
    streams2 = torch.randn(2, 8, 4, 64, requires_grad=True)
    ihc = IdentityHyperConnection(width=64, streams=4)
    u, post = ihc.read(streams2)
    out_ihc = ihc.write(streams2, u * 0.3, post)
    assert out_ihc.shape == streams2.shape
    u_fn, post_fn = ihc_read(streams2.detach(), ihc.projection, ihc.scales, ihc.bias)
    torch.testing.assert_close(ihc_write(streams2.detach(), u_fn * 0.3, post_fn), out_ihc.detach())
    _check_finite_grads(out_ihc.sum(), [streams2, *ihc.parameters()])

    # MoRE (groups=1 matches iHC initialization behavior; groups=8 runs grouped routing)
    streams3 = torch.randn(2, 8, 4, 64, requires_grad=True)
    more = MultiChannelResidualMapping(width=64, streams=4, groups=8, rank=4)
    with torch.no_grad():
        more.v_read.normal_(std=0.05)
        more.v_write.normal_(std=0.05)
    u_m, post_m = more.read(streams3)
    out_more = more.write(streams3, u_m * 0.3, post_m)
    assert out_more.shape == streams3.shape
    u_mf, post_mf = more_group_read(
        streams3.detach(),
        more.projection,
        more.scales,
        more.bias,
        more.u,
        more.v_read,
        more.alpha,
        more.bias_g,
        more.groups,
        more.rank,
        v_write=more.v_write,
    )
    torch.testing.assert_close(more_group_write(streams3.detach(), u_mf * 0.3, post_mf), out_more.detach())
    _check_finite_grads(out_more.sum(), [streams3, *more.parameters()])


def test_mhc_fast_cpu_fallback():
    from flash_residuals.ops.mhc import mhc_read, mhc_write

    torch.manual_seed(91)
    b, t, n, d = 2, 8, 4, 64
    mhc = ManifoldHyperConnection(width=d, streams=n, iterations=10, exact=False)
    with torch.no_grad():
        mhc.projection.normal_(std=0.02)
        mhc.bias.normal_(std=0.1)
    s = torch.randn(b, t, n, d, requires_grad=True)
    sub = torch.randn(b, t, d, requires_grad=True)
    li_f, mx_f, po_f = mhc.read(s)
    out_f = mhc.write(mx_f, sub + 0.1 * li_f, po_f)
    li_r, mx_r, po_r = mhc_read(s, mhc.projection, mhc.bias, mhc.gates, mhc.iterations, fused=False)
    out_r = mhc_write(mx_r, sub + 0.1 * li_r, po_r, fused=False)
    torch.testing.assert_close(out_f, out_r)
    _check_finite_grads(out_f.sum(), [s, sub, *mhc.parameters()])


def test_mhc_phase2_cpu_fallback():
    torch.manual_seed(77)
    b, t, n, d = 2, 8, 4, 32
    mhc = ManifoldHyperConnection(width=d, streams=n, iterations=10)
    with torch.no_grad():
        mhc.projection.normal_(std=0.05)
        mhc.bias.normal_(std=0.1)
        mhc.gates.fill_(0.05)
    s = torch.randn(b, t, n, d, requires_grad=True)
    sub = torch.randn(b, t, d, requires_grad=True)

    li, mx, po = mhc.read(s, fused=False)
    ref_out = mhc.write(mx, sub + 0.1 * li, po, fused=False)
    li2, st2, po2 = mhc.read_pre(s, fused=False)
    out2 = mhc.mix_write(st2, sub + 0.1 * li2, po2, fused=False)
    torch.testing.assert_close(out2, ref_out, atol=1e-5, rtol=1e-5)

    nh, st3, po3 = mhc.read_pre_norm(s, fused=False)
    ys = mhc.mix_write_sum(st3, sub + 0.1 * nh, po3, fused=False)
    ref_nh = torch.nn.functional.rms_norm(li, (d,))
    ref_ys = mhc.write(mx, sub + 0.1 * ref_nh, po, fused=False).sum(dim=2)
    torch.testing.assert_close(ys, ref_ys, atol=1e-5, rtol=1e-5)


def test_simplehc_fused_api_cpu_fallback():
    torch.manual_seed(88)
    b, t, n, d, k = 2, 8, 4, 32, 4
    shc = SimpleHCGroupGates(width=d, streams=n, size=k, init_std=0.05, alpha_init=0.05)
    with torch.no_grad():
        shc.bias.normal_(std=0.1)
    s = torch.randn(b, t, n, d, requires_grad=True)
    subs = [torch.randn(b, t, d, requires_grad=True) for _ in range(k)]

    ref_out = shc.apply_group(
        s, [lambda h, u=u: u + 0.1 * torch.nn.functional.rms_norm(h, (d,)) for u in subs]
    )
    fast_out = shc.apply_group_prenormed(
        s, [lambda nh, u=u: u + 0.1 * nh for u in subs], sum_streams=False
    )
    torch.testing.assert_close(fast_out, ref_out, atol=1e-5, rtol=1e-5)

    # 3D Group-0 broadcast + sum_streams CPU fallback
    x0 = torch.randn(b, t, d, requires_grad=True)
    ref_sum = shc.apply_group(
        x0[:, :, None, :].expand(b, t, n, d),
        [lambda h, u=u: u + 0.1 * torch.nn.functional.rms_norm(h, (d,)) for u in subs],
    ).sum(dim=2)
    fast_sum = shc.apply_group_prenormed(
        x0, [lambda nh, u=u: u + 0.1 * nh for u in subs], sum_streams=True
    )
    torch.testing.assert_close(fast_sum, ref_sum, atol=1e-5, rtol=1e-5)
    _check_finite_grads(fast_sum.sum(), [x0, *subs, *shc.parameters()])
