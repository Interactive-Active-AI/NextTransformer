"""Optional replacement of the token and value embeddings at given positions.

    model(idx, targets, embed_override=(mask, values))

`mask` is a (B, T) bool tensor that is True where an id of `idx` stands for something other than a token, for
example an image patch, and `values` is an (N, width) tensor with one row per True position, in row-major order
(the order `masked_scatter` takes). For that call the token embedding `transformer.wte` returns the rows of
`values` at the masked positions, and every table of `value_embeds` returns zeros there, since the id selects no
learned value. The embedding is replaced where the methods read it, before the shell's normalization and smear.
Without the argument no hook is registered and nothing changes. The check of the row count reads the mask on
the host, so a call with an override cannot be captured in a CUDA graph.

The replacement is applied with forward hooks on the embedding modules, because every method reads its embeddings
only through them: the shared shell, the pinned backbone of `dense` and plugins that read the tables themselves.
Only operators the cost ledger covers are used; `masked_scatter` is not one of them.
"""
from contextlib import ExitStack, contextmanager

import torch
from torch._subclasses.fake_tensor import FakeTensor


def scatter_rows(lookup, mask, values):
    """`lookup` (B, T, W) with the rows of `values` where `mask` is True; `values` is empty for no True position.

    A True position reads the row equal to the number of True positions before it; the others read row 0 and are
    then not selected.
    """
    if values.shape[0]==0:return lookup
    b,t,width=lookup.shape
    rank=(mask.reshape(-1).cumsum(0)-1).clamp(0,values.shape[0]-1)
    rows=values.gather(0,rank[:,None].expand(-1,width)).view(b,t,width)
    return torch.where(mask[...,None],rows,lookup)


@contextmanager
def embedding_override(model,idx,override):
    """Check an `embed_override` for `idx` and replace the embeddings of `model` at its positions for the calls inside."""
    wte=model.transformer.wte
    if not (isinstance(override,(tuple,list)) and len(override)==2 and all(torch.is_tensor(part) for part in override)):
        raise ValueError("embed_override must be a (mask, values) pair of tensors")
    mask,values=override
    if mask.dtype!=torch.bool or mask.ndim!=2:
        raise ValueError(f"embed_override: mask must be a (B, T) bool tensor, got a tensor of dtype {mask.dtype}")
    if mask.shape!=idx.shape:
        raise ValueError(f"embed_override: mask must have the shape of idx {tuple(idx.shape)}, got {tuple(mask.shape)}")
    if values.ndim!=2 or values.shape[1]!=wte.embedding_dim:
        raise ValueError(f"embed_override: values must be (N, width) with the model width {wte.embedding_dim}, got {tuple(values.shape)}")
    if values.dtype!=wte.weight.dtype:
        raise ValueError(f"embed_override: values must have the embedding dtype {wte.weight.dtype}, got {values.dtype}")
    if mask.device!=idx.device or values.device!=idx.device:
        raise ValueError("embed_override: mask and values must be on the device of idx")
    # One host read of the mask per call, so a wrong count is a ValueError on every device. The shape-only cost
    # audit passes fake tensors, which carry no values to count.
    if not (mask.is_meta or isinstance(mask,FakeTensor)) and int(mask.sum())!=values.shape[0]:
        raise ValueError("embed_override: values needs one row per True position of mask")
    with ExitStack() as stack:
        stack.callback(wte.register_forward_hook(lambda module,args,out:scatter_rows(out,mask,values)).remove)
        for table in model.value_embeds.values():
            stack.callback(table.register_forward_hook(lambda module,args,out:out.masked_fill(mask[...,None],0)).remove)
        yield
