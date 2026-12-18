"""Batched greedy decoding with an evaluation-time KV cache for generative tasks (short QA, RULER, FDA, SWDE).

Prompts are left-padded with the document separator. Under the track's document mask every padding token is
its own document, and attention scores depend only on relative positions (RoPE on half the channels, PKO on
long layers), so a padded prompt produces the exact logits of the unpadded one. Attaching a temporary KV cache
to `moe.model.Attention` keeps `moe/model.py` and all cost-record source digests untouched while replacing
O(K * T^2) re-prefills with one prefill plus single-token decode steps.
"""
from contextlib import contextmanager
import types

import torch
import torch.nn.functional as F

from moe.model import Attention, attention, half_rope, segments
from moe.tokenizer import EOT


@torch.no_grad()
def _uncached_greedy(model, prompts, device, *, max_new_tokens, done=None, batch_size=8, pad=EOT, vocab=100_278):
    outputs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        width = max(len(prompts[i]) for i in rows)
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for r, i in enumerate(rows):
            ids[r, width - len(prompts[i]):] = torch.tensor(prompts[i], dtype=torch.long)
        ids = ids.to(device)
        generated = [[] for _ in rows]
        active = [True] * len(rows)
        for _ in range(max_new_tokens):
            nxt = model(ids)[:, -1, :vocab].argmax(-1)
            ids = torch.cat((ids, nxt[:, None]), dim=1)
            for r, token in enumerate(nxt.tolist()):
                if active[r]:
                    generated[r].append(token)
                    if token == EOT or (done is not None and done(rows[r], generated[r])):
                        active[r] = False
            if not any(active):
                break
        for r, i in enumerate(rows):
            outputs[i] = generated[r]
    return outputs


@contextmanager
def _kv_cache_context(model, state):
    attns = [m for m in model.modules() if isinstance(m, Attention)]
    saved = [(m, m.__dict__.get("forward")) for m in attns]
    head_mod = getattr(model, "head", None)
    hook = None
    if head_mod is not None:
        def _slice_last(_mod, inputs):
            x = inputs[0]
            return (x[:, -1:, :],) if (state["prefill"] and x.dim() == 3 and x.size(1) > 1) else inputs
        hook = head_mod.register_forward_pre_hook(_slice_last)

    for slot, attn in enumerate(attns):
        def _make_forward(layer_slot):
            def _cached_forward(self, x, cos_sin, masks):
                B, T, _ = x.shape
                c = self.config
                q = self.q(x).view(B, T, c.heads, c.head_dim)
                k_raw = self.k(x).view(B, T, c.kv_heads, c.head_dim)
                v = self.v(x).view(B, T, c.kv_heads, c.head_dim)
                r = c.rope_dims
                if state["prefill"]:
                    if self.long:
                        prev_tail = k_raw[:, -1:, :, r:].clone()
                        shifted = torch.cat((torch.zeros_like(k_raw[:, :1, :, r:]), k_raw[:, :-1, :, r:]), dim=1)
                        shifted = shifted.masked_fill(masks.starts[:, :, None, None], 0)
                        k = torch.cat((k_raw[..., :r], shifted), dim=-1)
                    else:
                        prev_tail = None
                        k = k_raw
                    q = half_rope(F.rms_norm(q, (c.head_dim,), eps=c.qk_norm_eps), cos_sin, r) * c.qk_mult
                    k = half_rope(F.rms_norm(k, (c.head_dim,), eps=c.qk_norm_eps), cos_sin, r)
                    max_len = state["max_len"]
                    k_buf = torch.empty((B, max_len, c.kv_heads, c.head_dim), dtype=k.dtype, device=k.device)
                    v_buf = torch.empty((B, max_len, c.kv_heads, c.head_dim), dtype=v.dtype, device=v.device)
                    k_buf[:, :T] = k
                    v_buf[:, :T] = v
                    state["layers"][layer_slot] = (k_buf, v_buf, prev_tail)
                    y = attention(q, k, v, masks.get(c.window(self.layer)))
                else:
                    pos = state["pos"]
                    k_buf, v_buf, prev_tail = state["layers"][layer_slot]
                    if self.long:
                        shifted = prev_tail.masked_fill(state["starts_step"][:, :, None, None], 0)
                        prev_tail = k_raw[..., r:].clone()
                        k = torch.cat((k_raw[..., :r], shifted), dim=-1)
                    else:
                        k = k_raw
                    cs_step = (model.cos[:, pos:pos + 1], model.sin[:, pos:pos + 1])
                    q = half_rope(F.rms_norm(q, (c.head_dim,), eps=c.qk_norm_eps), cs_step, r) * c.qk_mult
                    k = half_rope(F.rms_norm(k, (c.head_dim,), eps=c.qk_norm_eps), cs_step, r)
                    k_buf[:, pos:pos + 1] = k
                    v_buf[:, pos:pos + 1] = v
                    state["layers"][layer_slot] = (k_buf, v_buf, prev_tail)
                    win = c.window(self.layer)
                    mask_step = state["win_masks"][win]
                    y = attention(q, k_buf[:, :pos + 1], v_buf[:, :pos + 1], mask_step)
                own = v.repeat_interleave(c.heads // c.kv_heads, dim=2)
                y = y - ((y * own).sum(-1, keepdim=True) / ((own * own).sum(-1, keepdim=True) + 1e-6)) * own
                y = y * (2 * torch.sigmoid(self.head_gate(x))).unsqueeze(-1).to(y.dtype)
                return self.o(y.reshape(B, T, -1))
            return _cached_forward

        attn.forward = types.MethodType(_make_forward(slot), attn)

    try:
        yield
    finally:
        if hook is not None:
            hook.remove()
        for m, prev in saved:
            if prev is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = prev


@torch.no_grad()
def greedy(model, prompts, device, *, max_new_tokens, done=None, batch_size=8, pad=EOT, vocab=100_278):
    """Generated token ids for each prompt; `done(prompt_index, generated_ids) -> bool` may stop a row early."""
    if not prompts or max_new_tokens <= 0:
        return [[] for _ in prompts]
    attns = [m for m in model.modules() if isinstance(m, Attention)]
    if len(attns) != model.config.layers:
        return _uncached_greedy(model, prompts, device, max_new_tokens=max_new_tokens,
                                done=done, batch_size=batch_size, pad=pad, vocab=vocab)

    doc_tok = model.config.document_token
    windows = sorted({model.config.window(i) for i in range(model.config.layers)})
    outputs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        width = max(len(prompts[i]) for i in rows)
        steps = min(max_new_tokens, model.cos.size(1) - width)
        if steps <= 0:
            for i in rows:
                outputs[i] = []
            continue
        max_len = width + steps
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        for r, i in enumerate(rows):
            ids[r, width - len(prompts[i]):] = torch.tensor(prompts[i], dtype=torch.long)
        ids = ids.to(device)

        seg_buf = torch.empty((len(rows), max_len), dtype=torch.int32, device=device)
        seg_init = segments(ids, doc_tok)
        seg_buf[:, :width] = seg_init
        cur_seg = seg_init[:, -1:].clone()

        state = {
            "prefill": True,
            "max_len": max_len,
            "pos": width,
            "layers": [None] * len(attns),
            "starts_step": None,
            "win_masks": {},
        }
        generated = [[] for _ in rows]
        active = [True] * len(rows)

        with _kv_cache_context(model, state):
            nxt = model(ids)[:, -1, :vocab].argmax(-1)
            for r, token in enumerate(nxt.tolist()):
                generated[r].append(token)
                if token == EOT or (done is not None and done(rows[r], generated[r])):
                    active[r] = False

            state["prefill"] = False
            for step in range(1, steps):
                if not any(active):
                    break
                pos = width + step - 1
                state["pos"] = pos
                step_ids = nxt[:, None]
                is_doc = step_ids == doc_tok
                cur_seg = cur_seg + is_doc.int()
                seg_buf[:, pos:pos + 1] = cur_seg
                state["starts_step"] = is_doc
                base_valid = seg_buf[:, :pos + 1] == cur_seg
                win_masks = {}
                for w in windows:
                    if w >= 0 and pos > w:
                        v_mask = base_valid.clone()
                        v_mask[:, :pos - w] = False
                        win_masks[w] = v_mask[:, None, None, :]
                    else:
                        win_masks[w] = base_valid[:, None, None, :]
                state["win_masks"] = win_masks

                nxt = model(step_ids)[:, -1, :vocab].argmax(-1)
                for r, token in enumerate(nxt.tolist()):
                    if active[r]:
                        generated[r].append(token)
                        if token == EOT or (done is not None and done(rows[r], generated[r])):
                            active[r] = False

        for r, i in enumerate(rows):
            outputs[i] = generated[r]
    return outputs
