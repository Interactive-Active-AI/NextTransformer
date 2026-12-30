"""Attribute live CUDA allocations at the loss, then measure peak allocated bytes.

Run one method per process. Weak storage handles distinguish live tensors from
later allocations using the same pointer. Aliased groups get one label per
storage. This is a partial inventory of residual state, not a peak breakdown.
"""

import argparse
import json
from collections import Counter
from functools import wraps
from pathlib import Path

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flash_residuals.benchmarks.model import BenchmarkTransformerLM
from flash_residuals.ops.attnres import fast
from flash_residuals.ops.msar import fast_read, fused


class Inventory:
    def __init__(self):
        self.labels = {}
        self.originals = []

    def mark(self, tensor, label):
        if isinstance(tensor, torch.Tensor):
            storage = tensor.untyped_storage()
            self.labels[storage.data_ptr()] = (label, StorageWeakRef(storage))

    def wrap(self, obj, name, callback):
        original = getattr(obj, name)

        @wraps(original)
        def tagged(*args, **kwargs):
            result = original(*args, **kwargs)
            callback(result, *args, **kwargs)
            return result

        # Autograd function forwards are static methods.
        self.originals.append((obj, name, vars(obj)[name]))
        setattr(obj, name, staticmethod(tagged) if isinstance(obj, type) else tagged)

    def __enter__(self):
        def read(result, q, sources, keys, **kwargs):
            for v in result[0]:
                self.mark(v, "MSAR retrieved")
            for v in sources:
                self.mark(v, "MSAR completed")
            if hasattr(keys, "storage"):
                self.mark(keys.storage, "MSAR key bank")

        def expand(result, raw, taps, **kwargs):
            self.mark(raw, "MSAR raw")
            self.mark(result[0] if isinstance(result, tuple) else result, "MSAR partial")

        def reader(result, *args, **kwargs):
            label = "MSAR normalized backbone input" if kwargs.get("prenorm") else "MSAR reader output"
            self.mark(result, label)

        def attn(result, ctx, prev, delta, query, scores, gy, gw, prenorm, *values):
            self.mark(result[1], "AttnRes partial")
            if prenorm:
                # The fifth saved tensor is the BF16 sum before RMSNorm.
                self.mark(ctx.to_save[4], "AttnRes pre-norm sum")
                self.mark(result[0], "AttnRes normalized backbone input")
            for v in values:
                self.mark(v, "AttnRes completed")

        def history(result, ctx, q, *values):
            for v in values[len(values) // 2 :]:
                self.mark(v, "AttnRes keys")

        self.wrap(fast_read, "temporal_ordered", expand)
        self.wrap(fast_read, "ordered_read", read)
        self.wrap(fused, "live", reader)
        self.wrap(fast._Read, "forward", attn)
        self.wrap(fast._History, "forward", history)
        return self

    def __exit__(self, *args):
        for obj, name, original in reversed(self.originals):
            setattr(obj, name, original)

    def sizes(self):
        by = Counter()
        for segment in torch.cuda.memory_snapshot():
            if segment["device"] != torch.cuda.current_device():
                continue
            for block in segment["blocks"]:
                ptr = block["address"]
                if block["state"] == "active_allocated" and ptr in self.labels:
                    label, ref = self.labels[ptr]
                    if not ref.expired():
                        by[label] += block["size"]
        return dict(by)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["attnres_fast", "msar_fast", "msar_recompute_fast"])
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(42)
    model = BenchmarkTransformerLM(method=args.method).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    x, y = (torch.randint(0, 32768, (args.batch, 2048), device="cuda") for _ in range(2))

    def forward():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(x, y)

    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        forward().backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stats = dict(method=args.method, batch=args.batch, base=torch.cuda.memory_allocated())
    with Inventory() as inventory:
        loss = forward()
        torch.cuda.synchronize()
        stats.update(
            current=torch.cuda.memory_allocated(),
            peak=torch.cuda.max_memory_allocated(),
            tagged=inventory.sizes(),
        )
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    stats["step_peak"] = torch.cuda.max_memory_allocated()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
