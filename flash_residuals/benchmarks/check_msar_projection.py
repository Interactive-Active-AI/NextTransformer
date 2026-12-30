"""Isolate the four-term HPre input adjoint from all upstream training effects."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from flash_residuals.ops.msar.fused import _project, _projection_rhs, _projection_weights


@triton.jit
def _check_projection(W, G, O, D: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    b0, b1 = _projection_rhs(G, row)
    pro = _project(W, block * 256, b0, b1)
    tl.store(O + row * D + block * 128 + tl.arange(0, 128)[None, :], pro)


@torch.no_grad()
def projection(x, w):
    # Reuse the exact packed weights and warp routines from the live kernel.
    _, packed = _projection_weights(w)
    d = w.size(0)
    out = x.new_empty((len(x), d))
    _check_projection[(len(x), d // 128)](packed, x.view(torch.int32), out, d, num_warps=1)
    return out


def errors(actual, expected):
    diff = actual.float() - expected.float()
    return dict(
        changed=int((actual != expected).sum()),
        max_abs=float(diff.abs().max()),
        relative_l2=float(diff.norm() / expected.float().norm()),
    )


@torch.no_grad()
def run(tokens):
    x = torch.randn(tokens, 4, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(6144, 4, device="cuda", dtype=torch.bfloat16)
    expected = x @ w.T
    actual = projection(x, w)
    # The product of two BF16 values is exactly representable in FP32
    # for this input range. Compare the serial and pairwise additions.
    p = [x[:, i : i + 1].float() * w[:, i].float() for i in range(4)]
    seq = (((p[0] + p[1]) + p[2]) + p[3]).bfloat16()
    tree = ((p[0] + p[2]) + (p[1] + p[3])).bfloat16()
    return dict(
        tokens=tokens,
        elements=expected.numel(),
        serial=errors(seq, expected),
        pairwise=errors(tree, expected),
        tensor_core=errors(actual, expected),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(794)
    rows = [run(tokens) for tokens in (16384, 2048, 4096, 12288, 8192)]
    data = dict(seed=794, torch=torch.__version__, device=torch.cuda.get_device_name(), rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
    if any(row["tensor_core"]["changed"] for row in rows):
        raise SystemExit("The Tensor Core output differs from the local BF16 GEMM")
