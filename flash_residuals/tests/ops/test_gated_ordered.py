"""Four-stream Gated Residual must round the same operations as the BF16 reference."""

import pytest
import torch

from flash_residuals.modules.gated import GatedResidual


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.cuda is None
    or torch.cuda.get_device_capability() < (8, 0) or torch.cuda.get_device_capability() == (9, 0),
    reason="requires a CUDA BF16 GPU using the four-stream Triton path",
)


@pytest.mark.parametrize("save", [True, False])
@pytest.mark.parametrize("width,weight_dtype", [(1536, torch.float32), (768, torch.bfloat16)])
def test_gated_projection_and_write_rounding(width, weight_dtype, save):
    """Keep separate projection reductions and both BF16 products in a paired read/write."""
    torch.manual_seed(42)
    m = GatedResidual(width, streams=4, rank=64, save_read_gate=save).to(device="cuda", dtype=weight_dtype)
    with torch.no_grad():
        m.bias_read.normal_(std=0.02)
        m.bias_write.normal_(std=0.02)
        m.norm_weight.normal_(mean=1.0, std=0.03)
    x = torch.randn(2, 128, 4, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    update = torch.randn(2, 128, width, device="cuda", dtype=x.dtype, requires_grad=True)
    dy, du = torch.randn_like(update), torch.randn_like(x)

    def evaluate(fused):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=weight_dtype == torch.bfloat16):
            y, gate = m.read(x, fused=fused)
            out = m.write(x, update, gate, fused=fused)
        grads = torch.autograd.grad((y, out), (x, update, gate, *m.parameters()), (dy, du))
        return (y, gate, out, *grads)

    torch.testing.assert_close(evaluate(True), evaluate(False), rtol=0, atol=0)


@pytest.mark.parametrize("output", ["read", "write_gate"])
def test_gated_unused_output_and_strided_grad(output):
    """An unused output must contribute no gradient, including in recompute mode."""
    torch.manual_seed(42)
    m = GatedResidual(256, streams=4, rank=32, use_norm_weight=False, read_scale=1.25, write_scale=0.75).cuda()
    x = torch.randn(2, 37, 4, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    width, dtype = (256, torch.bfloat16) if output == "read" else (4, torch.float32)
    grad = torch.randn(2, width, 37, device="cuda", dtype=dtype).transpose(1, 2)

    def evaluate(fused):
        y, gate = m.read(x, fused=fused)
        chosen = y if output == "read" else gate
        return torch.autograd.grad(chosen, (x, *m.parameters()), grad, allow_unused=True)

    torch.testing.assert_close(evaluate(True), evaluate(False), rtol=0, atol=0)


def test_gated_recompute_strict_determinism_without_cublas_workspace(monkeypatch):
    """Strict deterministic mode must retain the existing all-Triton forward."""
    from flash_residuals.ops.gated import _ordered

    torch.manual_seed(42)
    m = GatedResidual(512, streams=4, rank=64, save_read_gate=False).cuda()
    x = torch.randn(1, 128, 4, 512, device="cuda", dtype=torch.bfloat16)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert not _ordered.supports(x)
        with torch.no_grad():
            y, gate = m.read(x, fused=True)
            out = m.write(x, y, gate, fused=True)
        assert torch.isfinite(out).all()
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
