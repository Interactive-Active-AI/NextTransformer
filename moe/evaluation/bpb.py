"""Validation loss and bits per byte on the six reserved Dolma 3 validation sources (macro average)."""
import math

import numpy as np
import torch
import torch.distributed as dist

from moe.data import Rows
from moe.spec import PROTOCOL, VALIDATION_SOURCES


def sample_indices(total, rows_per_source):
    """Uniformly strided row indices across [0, total) so periodic validation covers the full file."""
    if rows_per_source is None or rows_per_source >= total:
        return None
    return [(i * total) // rows_per_source for i in range(rows_per_source)]


@torch.no_grad()
def evaluate(model, val_dir, token_bytes, device, *, rows_per_source=PROTOCOL.val_rows_per_source, batch=4):
    """rows_per_source=None scores every complete row (the final validation)."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    token_bytes = token_bytes.to(device)
    was_training = model.training
    model.eval()
    visits = getattr(model, "eval_visits", None)
    if visits is not None:
        visits.zero_()
    per_source = {}
    try:
        for source in VALIDATION_SOURCES:
            rows = Rows(f"{val_dir}/{source}.bin", model.config.sequence_len)
            indices = sample_indices(len(rows), rows_per_source)
            count = len(rows) if indices is None else len(indices)
            sums = torch.zeros(3, dtype=torch.float64, device=device)  # nats, scored tokens, bytes
            for start in range(rank * batch, count, world * batch):
                stop = min(start + batch, count)
                if indices is None:
                    arr = rows.get(start, stop)
                else:
                    arr = np.stack([rows.get(indices[k], indices[k] + 1)[0] for k in range(start, stop)], axis=0)
                block = torch.from_numpy(arr).to(device)
                x, y = block[:, :-1], block[:, 1:]
                loss = model(x, y, reduction="none").view(-1).double()
                nbytes = token_bytes[y.reshape(-1)].double()
                sums += torch.stack((loss.sum(), torch.tensor(float(loss.numel()), device=device, dtype=torch.float64),
                                     nbytes.sum()))
                # bits per byte: nats of byte-carrying tokens only (special tokens have zero bytes)
                sums[0] -= (loss * (nbytes == 0)).sum()
            if world > 1:
                dist.all_reduce(sums)
            per_source[source] = dict(rows=count, bpb=(sums[0] / (math.log(2) * sums[2])).item())
            if indices is not None:
                per_source[source]["indices"] = indices
    finally:
        model.train(was_training)
    result = dict(sources=per_source, macro_bpb=sum(v["bpb"] for v in per_source.values()) / len(per_source))
    if visits is not None:
        if world > 1:
            dist.all_reduce(visits)
        result["recursion_token_counts"] = visits.tolist()
    return result
