"""Optional replacement of the token and value embeddings at given positions.

    model(idx, targets, embed_override=(mask, values))

`mask` is a (B, T) bool tensor that is True where an id of `idx` stands for something other than a token, for
example an image patch, and `values` is an (N, width) tensor with one row per True position, in row-major order
(the order `masked_scatter` takes). For that call the token embedding `transformer.wte` returns the rows of
`values` at the masked positions, and every table of `value_embeds` returns zeros there, since the id selects no
learned value. The embedding is replaced where the methods read it, before the shell's normalization and smear.

Locality. The override is scoped to the invocation that asked for it, on the model it was given to. Each model
owns a context variable that stores `(mask, values)` for the duration of one call, and the forward hooks
installed on its embedding modules read only that variable. A plain or overridden call on the same model in
another thread or task reads its own context, and a call on another model reads that model's variable, so
overlapping calls never see each other's mask or values; no per-call hooks are registered. The hooks are
installed at build time, or on the first overridden call of a directly constructed model, and a copied model
(`copy.deepcopy`) gets its own context.

Host synchronization and CUDA graphs. The check that `values` has one row per True position reads the mask on the
host (`int(mask.sum())`), so a call with an override synchronizes the device once, before the embeddings are read.
Because of that host read, an overridden call cannot be captured in a CUDA graph.

The replacement is applied with forward hooks on the embedding modules, because every method reads its embeddings
only through them: the shared shell, the pinned backbone of `dense` and plugins that read the tables themselves.
Only operators the cost ledger covers are used; `masked_scatter` is not one of them.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch._subclasses.fake_tensor import FakeTensor

# The override active in the calling context of one model: `(mask, values)` or None. It is a context variable
# owned by the model, not process state, so concurrent calls in different threads or tasks each see only their
# own override, and a call on another model never sees this one's. The forward hooks installed by
# `install_hooks` read it through the module they are attached to and do nothing while no override is set.
class _ModelOverride:
    def __init__(self):
        self.current = ContextVar("embed_override", default=None)

    def __reduce__(self):
        # A copied or unpickled model is a new instance: it gets a fresh context, never the original's.
        return _ModelOverride, ()


def scatter_rows(lookup, mask, values):
    """`lookup` (B, T, W) with the rows of `values` where `mask` is True; `values` is empty for no True position.

    A True position reads the row equal to the number of True positions before it; the others read row 0 and are
    then not selected.
    """
    if values.shape[0] == 0:
        return lookup
    b, t, width = lookup.shape
    rank = (mask.reshape(-1).cumsum(0) - 1).clamp(0, values.shape[0] - 1)
    rows = values.gather(0, rank[:, None].expand(-1, width)).view(b, t, width)
    return torch.where(mask[..., None], rows, lookup)


def _wte_hook(module, args, out):
    override = module._embed_override.current.get()
    if override is None:
        return None
    mask, values = override
    return scatter_rows(out, mask, values)


def _value_hook(module, args, out):
    override = module._embed_override.current.get()
    if override is None:
        return None
    mask, _ = override
    return out.masked_fill(mask[..., None], 0)


def install_hooks(model):
    """Install the forward hooks that apply an `embed_override`, once per model.

    `build_model` calls this at build time; `embedding_override` calls it again on the first overridden call of a
    directly constructed model, so `ReferenceLM(config)` takes the argument too. The hooks live for the model's
    lifetime and do nothing while no override is set in the calling context. A call that requests an override
    therefore never registers or removes a temporary hook on the shared instance.
    """
    wte = model.transformer.wte
    if getattr(wte, "_embed_override", None) is not None:
        return
    state = _ModelOverride()
    wte._embed_override = state
    wte.register_forward_hook(_wte_hook)
    for table in model.value_embeds.values():
        table._embed_override = state
        table.register_forward_hook(_value_hook)


@contextmanager
def embedding_override(model, idx, override):
    """Check an `embed_override` for `idx` and make the embeddings of `model` read it for the calls inside."""
    wte = model.transformer.wte
    if not (isinstance(override, (tuple, list)) and len(override) == 2 and all(torch.is_tensor(part) for part in override)):
        raise ValueError("embed_override must be a (mask, values) pair of tensors")
    mask, values = override
    if mask.dtype != torch.bool or mask.ndim != 2:
        raise ValueError(f"embed_override: mask must be a (B, T) bool tensor, got a tensor of dtype {mask.dtype}")
    if mask.shape != idx.shape:
        raise ValueError(f"embed_override: mask must have the shape of idx {tuple(idx.shape)}, got {tuple(mask.shape)}")
    if values.ndim != 2 or values.shape[1] != wte.embedding_dim:
        raise ValueError(f"embed_override: values must be (N, width) with the model width {wte.embedding_dim}, got {tuple(values.shape)}")
    if values.dtype != wte.weight.dtype:
        raise ValueError(f"embed_override: values must have the embedding dtype {wte.weight.dtype}, got {values.dtype}")
    if mask.device != idx.device or values.device != idx.device:
        raise ValueError("embed_override: mask and values must be on the device of idx")
    # One host read of the mask per call, so a wrong count is a ValueError on every device. The shape-only cost
    # audit passes fake tensors, which carry no values to count.
    if not (mask.is_meta or isinstance(mask, FakeTensor)) and int(mask.sum()) != values.shape[0]:
        raise ValueError("embed_override: values needs one row per True position of mask")
    install_hooks(model)
    token = wte._embed_override.current.set((mask, values))
    try:
        yield
    finally:
        wte._embed_override.current.reset(token)
