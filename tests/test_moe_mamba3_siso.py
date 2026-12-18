import importlib.util
import os
from pathlib import Path

import pytest
import torch

from moe.model import Masks, build_model
from moe.plugins import config_for


def test_layout_and_initial_values():
    config = config_for("mamba3_siso", "d768-240tpp", debug=True)
    model = build_model(config)
    for i, block in enumerate(model.blocks):
        if i not in config.long_layers:
            mixer = block.attn
            assert (mixer.B_bias == 1).all() and (mixer.C_bias == 1).all()
            dt = torch.nn.functional.softplus(mixer.dt_bias)
            assert (dt >= 0.00099).all() and (dt <= 0.101).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA parity with pinned upstream reference")
def test_packed_output_and_gradients():
    upstream = Path(os.environ["MAMBA3_SOURCE"])
    spec = importlib.util.spec_from_file_location("upstream_ref", upstream/"tests/ops/triton/test_mamba3_siso.py")
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    torch.manual_seed(42)
    config = config_for("mamba3_siso", "d768-240tpp", debug=True)
    m = build_model(config).blocks[0].attn.cuda()
    x = torch.randn(2, 69, config.width, device="cuda", requires_grad=True)
    seg = torch.zeros(2, 69, device="cuda", dtype=torch.long)
    seg[0, 1:] = 1
    seg[1, 9:] = 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        actual = m(x, None, Masks(seg, config)).float()
    # Independent document runs follow the upstream FP32 token-by-token recurrence.
    # Construct the reference projection in FP32, independently of the packed kernel.
    outputs = []
    for doc in (x[0:1,:1], x[0:1,1:], x[1:2,:9], x[1:2,9:]):
        args = m.operands(doc)
        y, _ = reference.mamba3_siso_step_ref(**args)
        outputs.append(m.out_proj(y.flatten(-2)))
    expected = torch.cat(outputs, dim=1).reshape_as(x)
    weight = torch.randn_like(x)
    inputs = (x, *m.parameters())
    grads = torch.autograd.grad((actual*weight).sum(), inputs)
    refs = torch.autograd.grad((expected*weight).sum(), inputs)
    for name, a, b in zip(["output","input",*dict(m.named_parameters())], [actual,*grads],[expected,*refs]):
        error = (a-b).float().norm()
        assert torch.isfinite(error) and error <= 0.06*b.float().norm()+1e-5, (name, error.item(), b.norm().item())
