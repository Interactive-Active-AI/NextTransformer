"""Reusable 50-step short-run end-to-end training parity gate for flash_residuals.

Compares pure-PyTorch reference vs fused Triton implementations under identical seed,
data, and AdamW optimizer updates, exiting non-zero if loss or grad_norm drift exceeds
tolerance.

Example:
    python -m flash_residuals.benchmarks.verify_parity --methods mhc,simplehc --steps 50
"""

from __future__ import annotations

import argparse
import sys

import torch

from .model import BenchmarkTransformerLM

PARITY_PAIRS = {
    "mhc": ("mhc_torch", "mhc_fast"),
    "simplehc": ("simplehc_torch", "simplehc_fast"),
}


def run_training(method: str, batches: list[tuple[torch.Tensor, torch.Tensor]], *, width: int, layers: int, lr: float):
    torch.manual_seed(42)
    model = BenchmarkTransformerLM(method=method, width=width, layers=layers).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, fused=True)
    losses, gnorms = [], []
    for x, y in batches:
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        loss.backward()
        gn = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in model.parameters() if p.grad is not None)).item()
        opt.step()
        losses.append(loss.detach().item())
        gnorms.append(gn)
    del model, opt
    torch.cuda.empty_cache()
    return losses, gnorms


def main() -> None:
    ap = argparse.ArgumentParser(description="Short-run E2E training parity verification for flash_residuals.")
    ap.add_argument("--methods", default="mhc,simplehc")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--layers", type=int, default=23)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tol-loss-rel", type=float, default=1e-3)
    ap.add_argument("--tol-gnorm-rel", type=float, default=1e-2)
    args = ap.parse_args()

    gen = torch.Generator("cuda").manual_seed(2026)
    pool = []
    for _ in range(8):
        seq = torch.randint(0, 512, (args.batch_size, args.seq_len + 1), device="cuda", generator=gen)
        pool.append((seq[:, :-1].contiguous(), seq[:, 1:].contiguous()))
    batches = [pool[i % len(pool)] for i in range(args.steps)]

    failed = False
    for name in [m.strip() for m in args.methods.split(",") if m.strip()]:
        if name not in PARITY_PAIRS:
            raise ValueError(f"Unknown parity pair {name!r}; available: {list(PARITY_PAIRS)}")
        ref_m, fast_m = PARITY_PAIRS[name]
        ln, gn = run_training(ref_m, batches, width=args.width, layers=args.layers, lr=args.lr)
        lf, gf = run_training(fast_m, batches, width=args.width, layers=args.layers, lr=args.lr)

        max_rl = max(abs(a - b) / (abs(a) + 1e-8) for a, b in zip(ln, lf))
        max_rg = max(abs(a - b) / (abs(a) + 1e-8) for a, b in zip(gn, gf))
        ok = (max_rl <= args.tol_loss_rel) and (max_rg <= args.tol_gnorm_rel)
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {name:8s} ({args.steps} steps, D={args.width}, L={args.layers}): "
            f"step1 |dloss|={abs(lf[0]-ln[0]):.2e} | step{args.steps} loss={ln[-1]:.5f}/{lf[-1]:.5f} "
            f"| max_loss_rel={max_rl:.2e} | max_gnorm_rel={max_rg:.2e}",
            flush=True,
        )
        if not ok:
            failed = True

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
