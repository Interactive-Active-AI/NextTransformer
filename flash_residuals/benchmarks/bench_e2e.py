"""Reusable end-to-end training-step benchmark for flash_residuals.

Examples:
    python -m flash_residuals.benchmarks.bench_e2e --sweep hidden --methods dense,simplehc_fast,mhc_fast
    python -m flash_residuals.benchmarks.bench_e2e --sweep depth --methods dense,simplehc_fast,mhc_fast
    python -m flash_residuals.benchmarks.bench_e2e --sweep batch --methods dense,attnres_fast,msar_fast
    python -m flash_residuals.benchmarks.bench_e2e --width 1536 --layers 23 --batch-size 4 --methods dense,simplehc_torch,simplehc_fast
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from .model import BenchmarkTransformerLM


def env_metadata(*, with_adamw: bool = True) -> dict:
    meta = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "capability": (
            f"sm_{torch.cuda.get_device_capability(0)[0]}{torch.cuda.get_device_capability(0)[1]}"
            if torch.cuda.is_available()
            else "cpu"
        ),
        "device_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "model": "BenchmarkTransformerLM",
        "activation_checkpointing": False,
        "cudagraph": False,
        "torch_compile": False,
        "dtype": "bfloat16_autocast",
        "optimizer": "AdamW(fused=True)" if with_adamw else None,
        "lr": 1e-4 if with_adamw else None,
    }
    try:
        import triton
        meta["triton"] = triton.__version__
    except Exception:
        meta["triton"] = None
    return meta


def bench_one(
    *,
    method: str,
    width: int,
    layers: int,
    batch_size: int,
    seq_len: int,
    streams: int,
    group_size: int,
    warmup: int,
    steps: int,
    with_adamw: bool,
) -> dict:
    try:
        torch.manual_seed(42)
        model = BenchmarkTransformerLM(
            method=method,
            width=width,
            layers=layers,
            streams=streams,
            group_size=group_size,
        ).cuda()
        params_b = sum(p.numel() for p in model.parameters()) / 1e9
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True) if with_adamw else None
        x = torch.randint(0, 32768, (batch_size, seq_len), device="cuda")
        y = torch.randint(0, 32768, (batch_size, seq_len), device="cuda")

        losses = []

        def step() -> None:
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            else:
                model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            if opt is not None:
                opt.step()
            losses.append(loss.detach())

        torch.cuda.reset_peak_memory_stats()
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()

        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(steps):
            step()
        e.record()
        torch.cuda.synchronize()

        ms = s.elapsed_time(e) / steps
        mem_gib = torch.cuda.max_memory_allocated() / (1024**3)
        # Check after timing to avoid synchronizing each step.
        if not torch.isfinite(torch.stack(losses)).all().item():
            raise FloatingPointError(f"Non-finite training loss for {method} at D={width}, L={layers}")
        return {"ms": round(ms, 2), "mem_gib": round(mem_gib, 2), "params_b": round(params_b, 2), "oom": False}
    except torch.OutOfMemoryError:
        return {"ms": None, "mem_gib": None, "params_b": None, "oom": True}


def main() -> None:
    ap = argparse.ArgumentParser(description="End-to-end training step benchmark for flash_residuals.")
    ap.add_argument("--sweep", choices=("none", "hidden", "depth", "batch"), default="none")
    ap.add_argument("--methods", default="dense,simplehc_fast,mhc_fast")
    ap.add_argument("--width", type=int, default=1536)
    ap.add_argument("--layers", type=int, default=23)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--no-adamw", action="store_true")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if not methods or any(m not in BenchmarkTransformerLM.SUPPORTED_METHODS for m in methods):
        ap.error(f"Choose one or more methods from {BenchmarkTransformerLM.SUPPORTED_METHODS}")
    if min(args.steps, args.batch_size, args.seq_len) < 1 or args.warmup < 0:
        ap.error("Steps, batch size and sequence length must be positive and warmup nonnegative")
    if args.sweep == "hidden":
        points = [(1024, 23, 8), (1536, 23, 8), (2048, 23, 6), (3072, 23, 4), (4096, 16, 2)]
    elif args.sweep == "batch":
        points = [(args.width, args.layers, b) for b in (1, 2, 4, 6, 8)]
    elif args.sweep == "depth":
        points = [(args.width, L, args.batch_size) for L in (8, 16, 24, 32, 40, 48)]
    else:
        points = [(args.width, args.layers, args.batch_size)]

    meta = env_metadata(with_adamw=not args.no_adamw)
    meta.update(streams=args.streams, group_size=args.group_size, warmup=args.warmup, steps=args.steps)
    print(f"# flash_residuals E2E Benchmark | {meta['capability']} | torch={meta['torch']} triton={meta['triton']}")
    rows = []
    for D, L, B in points:
        rec = {"width": D, "layers": L, "batch_size": B, "seq_len": args.seq_len, "results": {}}
        for m in methods:
            rec["results"][m] = bench_one(
                method=m,
                width=D,
                layers=L,
                batch_size=B,
                seq_len=args.seq_len,
                streams=args.streams,
                group_size=args.group_size,
                warmup=args.warmup,
                steps=args.steps,
                with_adamw=not args.no_adamw,
            )
            # Release cyclic autograd state and cached allocations after unwinding an OOM.
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(rec)
        dense_ms = rec["results"].get("dense", {}).get("ms")
        parts = [f"D={D:4d} L={L:2d} B={B}"]
        for m in methods:
            r = rec["results"][m]
            if r["oom"]:
                parts.append(f"{m}=OOM")
            else:
                ovh = f" ({(r['ms']/dense_ms - 1)*100:+.2f}%)" if dense_ms and m != "dense" else ""
                parts.append(f"{m}={r['ms']:.2f}ms{ovh} [{r['mem_gib']:.1f}G]")
        print(" | ".join(parts), flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"meta": meta, "sweep": args.sweep, "rows": rows}, indent=2))
        print(f"Saved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
