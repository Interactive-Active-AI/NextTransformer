"""Import and exercise public CPU paths even when the test environment has Triton."""

import subprocess
import sys


def test_reference_ops_without_triton():
    subprocess.run([sys.executable, "-c", """
import sys
import torch

sys.modules["triton"] = None
from flash_residuals.ops.attnres import multi_query_depth_attention
from flash_residuals.ops.mhc import single_pass_mhc_init, single_pass_mhc_final
from flash_residuals.ops.research import delta_attnres
from flash_residuals.utils.precision import HAS_TRITON

assert not HAS_TRITON
x = torch.randn(2, 3, 16, requires_grad=True)
q = torch.randn(16)
a = multi_query_depth_attention(q, [x, x.square()])
b = delta_attnres(q, [x, x.square()])
u, s, w, _ = single_pass_mhc_init(
    x.unsqueeze(2).expand(-1, -1, 2, -1), torch.randn(32, 8), torch.zeros(8), torch.ones(3)
)
out = single_pass_mhc_final(s, u, w)
(a + b + out).sum().backward()
assert torch.isfinite(x.grad).all()
"""], check=True)
