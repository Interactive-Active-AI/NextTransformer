"""Exact score and query-gradient checks for Block AttnRes on SM80."""

import pytest
import torch

from flash_residuals.utils.precision import HAS_TRITON


@pytest.mark.skipif(
    not HAS_TRITON or not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0),
    reason="requires SM80 and Triton",
)
@pytest.mark.parametrize("tokens", [2048, 4096])
def test_grouped_attention_matches_single_column_reductions(tokens):
    from flash_residuals.ops.attnres.fast import _History

    torch.manual_seed(42)
    n, c, d = 6, 3, 1536

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    queries = rand(n, d).requires_grad_()
    values = [rand(tokens, d) for _ in range(c)]
    keys = [rand(tokens, d) for _ in range(c)]
    expected = torch.stack([
        torch.stack([(key @ q[:, None]).squeeze(-1) for key in keys])
        for q in queries.unbind()
    ])
    group = _History.apply(queries, *values, *keys)
    scores = torch.stack(group[2 * c + 1::4])
    upstream = rand(n, c, tokens)
    ref_grad = torch.autograd.grad(expected, queries, upstream)[0]
    grad = torch.autograd.grad(scores, queries, upstream)[0]
    torch.testing.assert_close(scores, expected, rtol=0, atol=0)
    torch.testing.assert_close(grad, ref_grad, rtol=0, atol=0)
