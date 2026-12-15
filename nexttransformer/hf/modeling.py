"""Local, full-sequence Transformers interfaces over the unmodified native builders."""

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput, CausalLMOutput

from nexttransformer import library as nt

from .configuration import NextTransformerConfig


def _spans(input_ids, attention_mask, labels, config):
    """Validate first, before a forward can update a router or other native state."""
    if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.long):
        raise ValueError("input_ids must be a 2D integer tensor")
    batch, length = input_ids.shape
    if not batch or not 0 < length <= config.max_position_embeddings:
        raise ValueError("empty batch or input outside the configured context")
    if labels is not None:
        if labels.shape != input_ids.shape or labels.dtype != torch.long or labels.device != input_ids.device:
            raise ValueError("labels must be int64 with the same shape and device as input_ids")
        if ((labels != -100) & ((labels < 0) | (labels >= config.vocab_size))).any():
            raise ValueError("use token IDs or -100 for labels")
    minimum = 2 if config.method == "dense/dense" else 1
    if length < minimum:
        raise ValueError("dense/dense needs at least two real tokens")
    if attention_mask is None:
        return None
    if attention_mask.shape != input_ids.shape or not ((attention_mask == 0) | (attention_mask == 1)).all():
        raise ValueError("attention_mask must be a binary matrix matching input_ids")
    if attention_mask.all():
        return None
    # Never let padded tokens enter convolutions, depth routing or expert statistics.
    mask = attention_mask.bool().long()
    starts = mask.argmax(-1)
    ends = length - mask.flip(-1).argmax(-1)
    if ((ends - starts != mask.sum(-1)) | (ends - starts < minimum)).any():
        raise ValueError("each attention_mask row must have one contiguous span of real tokens")
    return list(zip(starts.tolist(), ends.tolist()))


def _targets(labels):
    # The caller supplies unshifted labels. The native models predict pre-shifted targets.
    targets = F.pad(labels[:, 1:], (0, 1), value=-1)
    return targets.masked_fill(targets == -100, -1)


def _objective(model, ids, labels):
    if labels is None:
        return model(ids), None
    targets = _targets(labels)
    method = model.library_config.name
    if method == "dense/ouro" and model.training:
        # Its objective is a mixture over exits. The last logits cannot recover it.
        model.last_trace, model.last_stats = [], {}
        logits, model.last_aux_loss, special = model._loop_hidden(ids, targets)
        return logits, special[1]

    logits = model(ids)
    if not (targets != -1).any():
        return logits, logits.sum() * 0
    if method.startswith("moe/") or method == "dense/dense":
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1)
        aux = getattr(model, "last_aux", None)
    else:
        valid = targets != -1
        loss = (model._token_loss(logits, targets) * valid).sum() / valid.sum()
        aux = model.last_aux_loss
    if model.training and aux is not None:
        loss = loss + aux
    return logits, loss


class _NextTransformerBase(PreTrainedModel):
    config_class = NextTransformerConfig
    base_model_prefix = "native"
    # Match native accumulation: one mean objective per microbatch, including auxiliary terms.
    accepts_loss_kwargs = False

    def __init__(self, config, *, device=None):
        super().__init__(config)
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("initialize with float32 parameters and use native activation precision")
        self.native = nt.create_model(
            config.to_library_config(), device=device if device is not None else torch.get_default_device()
        )
        self.post_init()

    def _init_weights(self, module):
        # The native builder already initialized all parameters, including plugin-specific ones.
        pass

    def get_input_embeddings(self):
        if self.config.method.startswith("moe/"):
            return self.native.embed
        return self.native.transformer.wte

    def _head(self):
        if self.config.method.startswith("moe/"):
            return self.native.head
        return self.native.lm_head

    def _batch(self, input_ids, attention_mask, labels, run):
        spans = _spans(input_ids, attention_mask, labels, self.config)
        # In the tiny rotary MLA preset V starts ten elements into each KV row.
        # CUDA fused SDPA can fault on this unaligned view. Scope the math kernel
        # to just this forward, preserving every native dimension and weight.
        if (
            input_ids.is_cuda
            and self.config.method == "dense/mla_qknorm"
            and self.native.config.option("qk_nope_dim") % 8
        ):
            with sdpa_kernel(SDPBackend.MATH):
                return self._run_spans(input_ids, labels, run, spans)
        return self._run_spans(input_ids, labels, run, spans)

    def _run_spans(self, input_ids, labels, run, spans):
        if spans is None:
            return run(input_ids, labels)
        if self.training and getattr(self.native.config, "qb_group_rows", 1) != 1:
            raise ValueError("padded MoE training requires qb_group_rows=1")
        outputs, losses, counts = [], [], []
        offset = getattr(self.native, "row_offset", 0)
        try:
            for row, (start, end) in enumerate(spans):
                if self.config.method == "dense/huginn":
                    self.native.set_row_offset(offset + row)
                part = (slice(row, row + 1), slice(start, end))
                target = None if labels is None else labels[part]
                output, loss = run(input_ids[part], target)
                outputs.append(F.pad(output, (0, 0, start, input_ids.size(1) - end)))
                if loss is not None:
                    counts.append((target[:, 1:] != -100).sum())
                    losses.append(loss * counts[-1])
        finally:
            if self.config.method == "dense/huginn":
                self.native.set_row_offset(offset)
        loss = sum(losses) / sum(counts).clamp_min(1) if losses else None
        return torch.cat(outputs, dim=0), loss

    def _format(self, result, return_dict):
        if return_dict is None:
            return_dict = self.config.return_dict
        return result if return_dict else result.to_tuple()


class NextTransformerForCausalLM(_NextTransformerBase):
    """Full logits and the method's training objective from a single native pass."""

    def get_output_embeddings(self):
        return self._head()

    def forward(self, input_ids, attention_mask=None, labels=None, return_dict=None, use_cache=False):
        if use_cache:
            raise ValueError("KV caching is unavailable. Pass the entire sequence.")
        logits, loss = self._batch(
            input_ids, attention_mask, labels, lambda ids, target: _objective(self.native, ids, target)
        )
        return self._format(CausalLMOutput(loss=loss, logits=logits), return_dict)


class NextTransformerModel(_NextTransformerBase):
    """Return final normalized features immediately before the native vocabulary projection."""

    def _features(self, ids, labels):
        # Hook this instance for exactly one pass. Native plugins own the complete trunk.
        states = []
        with self._head().register_forward_pre_hook(lambda module, inputs: states.append(inputs[0])):
            self.native(ids)
        if self.config.method == "dense/ouro" and not self.training:
            # The native evaluation path selects a separate exit for each token.
            distribution = self.native.last_stats["exit_distribution"]
            index = (distribution.cumsum(-1) < self.native.config.ouro_exit_quantile).sum(-1)
            index = index.clamp_max(len(states) - 1)[..., None, None].expand(-1, -1, 1, states[0].size(-1))
            return torch.stack(states, dim=2).gather(2, index).squeeze(2), None
        if self.config.method == "moe/mor" and not self.training:
            # MoR evaluates variable-depth routing one row at a time.
            return torch.cat(states), None
        return states[-1], None

    def forward(self, input_ids, attention_mask=None, return_dict=None):
        hidden, _ = self._batch(input_ids, attention_mask, None, self._features)
        return self._format(BaseModelOutput(last_hidden_state=hidden), return_dict)
