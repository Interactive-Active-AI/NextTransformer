"""Reusable 50-step short-run end-to-end training parity gate for flash_residuals.

Compares pure-PyTorch reference vs fused Triton implementations under identical seed,
data, and AdamW optimizer updates, exiting non-zero if loss or grad_norm drift exceeds
tolerance.

Example:
    python -m flash_residuals.benchmarks.verify_parity --methods mhc,simplehc --steps 50
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import torch

from .model import BenchmarkTransformerLM

PARITY_PAIRS = {
    "attnres": ("attnres_torch", "attnres_fast"),
    "msar": ("msar_torch", "msar_fast"),
    "msar_recompute": ("msar_torch", "msar_recompute_fast"),
    "mhc": ("mhc_torch", "mhc_fast"),
    "simplehc": ("simplehc_torch", "simplehc_fast"),
    "ihc": ("ihc_torch", "ihc_fast"),
}


def max_relative_error(reference: list[float], actual: list[float]) -> float:
    """A non-finite value at any step must fail, even if earlier errors are zero."""
    if not reference or len(reference) != len(actual):
        raise ValueError("Expected matching nonempty metric histories")
    worst = 0.0
    for a, b in zip(reference, actual):
        if not math.isfinite(a) or not math.isfinite(b):
            return math.inf
        worst = max(worst, abs(a - b) / (abs(a) + 1e-8))
    return worst


def step_metrics(model, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, y)
    loss.backward()
    norm = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in model.parameters() if p.grad is not None))
    return loss.detach().item(), norm.item()


def run_training(
    method: str, batches: list[tuple[torch.Tensor, torch.Tensor]], *,
    width: int, layers: int, lr: float, seed: int = 42,
):
    torch.manual_seed(seed)
    model = BenchmarkTransformerLM(method=method, width=width, layers=layers).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1, fused=True)
    losses, gnorms = [], []
    for x, y in batches:
        loss, gn = step_metrics(model, x, y)
        opt.step()
        losses.append(loss)
        gnorms.append(gn)
    del model, opt
    torch.cuda.empty_cache()
    return losses, gnorms


def compare_shared_weights(ref_method, fast_method, batches, *, width, layers, lr, seed=42):
    """Measure local differences at each reference iterate, without accumulating optimizer drift."""
    torch.manual_seed(seed)
    ref = BenchmarkTransformerLM(method=ref_method, width=width, layers=layers).cuda()
    fast = BenchmarkTransformerLM(method=fast_method, width=width, layers=layers).cuda()
    opt = torch.optim.AdamW(ref.parameters(), lr=lr, weight_decay=0.1, fused=True)
    ref_losses, ref_norms, fast_losses, fast_norms = [], [], [], []
    for x, y in batches:
        fast.load_state_dict(ref.state_dict())
        ref_loss, ref_norm = step_metrics(ref, x, y)
        fast_loss, fast_norm = step_metrics(fast, x, y)
        opt.step()
        ref_losses.append(ref_loss)
        ref_norms.append(ref_norm)
        fast_losses.append(fast_loss)
        fast_norms.append(fast_norm)
    return ref_losses, ref_norms, fast_losses, fast_norms


def main() -> None:
    ap = argparse.ArgumentParser(description="Short-run E2E training parity verification for flash_residuals.")
    ap.add_argument("--methods", default="mhc,simplehc")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42, help="Model seed. The data seed stays fixed at 2026.")
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--layers", type=int, default=23)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tol-loss-rel", type=float, default=1e-3)
    ap.add_argument("--tol-gnorm-rel", type=float, default=1e-2)
    ap.add_argument("--shared-weights", action="store_true",
                    help="Diagnostic only. Copy the current reference weights to the fast model before every step.")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or any(m not in PARITY_PAIRS for m in methods):
        ap.error(f"Choose one or more methods from {list(PARITY_PAIRS)}")
    if min(args.steps, args.layers, args.batch_size, args.seq_len) < 1:
        ap.error("Steps, layers, batch size and sequence length must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        ap.error("Learning rate must be finite and positive")
    if not all(math.isfinite(t) and t >= 0 for t in (args.tol_loss_rel, args.tol_gnorm_rel)):
        ap.error("Tolerances must be finite and nonnegative")

    # With unconstrained reduction order even two PyTorch reference runs
    # can exceed the loss threshold. Configure cuBLAS before creating CUDA tensors.
    # Custom kernels may still use atomic additions, so compare with tolerances.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator("cuda").manual_seed(2026)
    pool = []
    for _ in range(8):
        seq = torch.randint(0, 512, (args.batch_size, args.seq_len + 1), device="cuda", generator=gen)
        pool.append((seq[:, :-1].contiguous(), seq[:, 1:].contiguous()))
    batches = [pool[i % len(pool)] for i in range(args.steps)]

    print("Shared-weight diagnostic (only the reference updates)" if args.shared_weights
          else "Independent training runs (both optimizers update)", flush=True)
    failed = False
    for name in methods:
        ref_m, fast_m = PARITY_PAIRS[name]
        settings = dict(width=args.width, layers=args.layers, lr=args.lr, seed=args.seed)
        if args.shared_weights:
            ln, gn, lf, gf = compare_shared_weights(ref_m, fast_m, batches, **settings)
        else:
            ln, gn = run_training(ref_m, batches, **settings)
            lf, gf = run_training(fast_m, batches, **settings)

        max_rl = max_relative_error(ln, lf)
        max_rg = max_relative_error(gn, gf)
        ok = (max_rl <= args.tol_loss_rel) and (max_rg <= args.tol_gnorm_rel)
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {name:8s} ({args.steps} steps, D={args.width}, L={args.layers}, seed={args.seed}): "
            f"step1 |dloss|={abs(lf[0]-ln[0]):.2e} | step{args.steps} loss={ln[-1]:.5f}/{lf[-1]:.5f} "
            f"| final |dloss|={abs(lf[-1]-ln[-1]):.2e} | max_loss_rel={max_rl:.2e} | max_gnorm_rel={max_rg:.2e}",
            flush=True,
        )
        if not ok:
            failed = True

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
