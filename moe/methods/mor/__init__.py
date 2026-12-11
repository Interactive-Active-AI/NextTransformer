"""Middle-cycle MoR: expert-choice depth routing outside the native QB expert router."""
import torch
from torch import nn
from torch.nn import functional as F

from moe import model as base
from .cost import capacities, layout, measure, variable_edges


class ActiveMasks(base.Masks):
    """Window distances and document boundaries refer to positions before token selection."""

    def __init__(self, docs, positions, config):
        super().__init__(docs.gather(1, positions), config)
        self.positions = positions
        # Marin's previous-token key cannot borrow from a nonadjacent token.
        self.starts[:, 1:] |= positions[:, 1:] != positions[:, :-1] + 1

    def get(self, window):
        if window in self._cache:
            return self._cache[window]
        pos, seg = self.positions, self.seg
        if pos.is_cuda and base.FLEX:
            from torch.nn.attention.flex_attention import create_block_mask
            length = pos.size(1)

            def allowed(b, h, q, k):
                # FlexAttention may evaluate padded indices in the last tile.
                qi, ki = q.clamp(max=length-1), k.clamp(max=length-1)
                return ((q < length) & (k < length) & (k <= q) & (seg[b, qi] == seg[b, ki])
                        & ((window < 0) | (pos[b, qi] - pos[b, ki] <= window)))

            mask = create_block_mask(allowed, pos.size(0), None, length, length, device=pos.device, _compile=True)
        else:
            distance = pos[:, :, None] - pos[:, None, :]
            mask = ((distance >= 0) & ((window < 0) | (distance <= window)) & (seg[:, :, None] == seg[:, None, :]))[:, None]
        self._cache[window] = mask
        return mask


class DepthGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.router = nn.Linear(width, 1, bias=False)


class RecursiveMoE(base.MoELM):
    measure_cost = staticmethod(measure)

    def __init__(self, config):
        # The stock fixed-depth ledger installs its attention stand-in before
        # building the LM. It cannot charge the edges between surviving tokens.
        if base.attention.__qualname__.startswith("charged_attention.<locals>."):
            raise ValueError("Use python -m moe.methods.mor.calibrate for selective-attention cost")
        super().__init__(config)
        front, core, back = layout(config)
        self.n_front, self.n_core = len(front), len(core)
        self.blocks = nn.ModuleList(self.blocks[i] for i in (*front, *core, *back))
        self.depth_gates = nn.ModuleList(DepthGate(config.width) for _ in range(3))
        self.register_buffer("eval_visits", torch.zeros(3, dtype=torch.int64), persistent=False)
        self.register_buffer("training_edges", torch.zeros((), dtype=torch.int64))
        self.register_buffer("pending_edges", torch.zeros((), dtype=torch.int64), persistent=False)

    def reset_buffers(self):
        super().reset_buffers()
        self.eval_visits.zero_()
        self.training_edges.zero_()
        self.pending_edges.zero_()
        return self

    def _row_batch(self, idx):
        batch, length = idx.shape
        docs = base.segments(idx, self.config.document_token)
        masks = base.Masks(docs, self.config)
        angles = self.cos[:, :length], self.sin[:, :length]
        state = self.embed_gated(self.embed_norm(self.embed(idx)))
        for block in self.blocks[:self.n_front]:
            state = block(state, angles, masks)

        positions = torch.arange(length, device=idx.device).expand(batch, length)
        aux = []
        core = self.blocks[self.n_front:self.n_front+self.n_core]
        for iteration, (gate, capacity) in enumerate(zip(self.depth_gates, capacities(length))):
            candidate = state.gather(1, positions.unsqueeze(-1).expand(-1, -1, state.size(-1)))
            logits = gate.router(candidate).squeeze(-1).float()
            if self.training:
                selected = logits.detach().topk(capacity, dim=1).indices.sort(dim=1).values
                labels = torch.zeros_like(logits).scatter_(1, selected, 1)
                aux.append(F.binary_cross_entropy_with_logits(logits, labels))
            elif iteration:
                # Evaluation rows are independent. A zero-survivor row exits immediately.
                selected = (logits[0] >= 0).nonzero().view(1, -1)
                if not selected.size(1):
                    break
            else:
                selected = torch.arange(length, device=idx.device).view(1, -1).expand(batch, -1)
            if not self.training:
                self.eval_visits[iteration].add_(selected.numel())
            positions = positions.gather(1, selected)
            weight = logits.gather(1, selected).sigmoid() * self.config.option("gate_scale")
            active = candidate.gather(1, selected.unsqueeze(-1).expand(-1, -1, state.size(-1)))
            active_angles = (self.cos[0, positions], self.sin[0, positions]) if iteration else angles
            active_masks = ActiveMasks(docs, positions, self.config) if iteration else masks
            for block in core:
                active = block(active, active_angles, active_masks)
            state = state.scatter_add(1, positions.unsqueeze(-1).expand_as(active),
                                      active * weight.to(active.dtype).unsqueeze(-1))
            if self.training and iteration:
                # Only compacted short windows have placement-dependent edge counts.
                self.pending_edges.add_(variable_edges(self.config, positions))

        for block in self.blocks[self.n_front+self.n_core:]:
            state = block(state, angles, masks)
        self.last_aux = self.config.option("aux_coeff") * sum(aux) if aux else None
        return self.head(self.final_gated(self.final_norm(state))).float()

    def forward(self, idx, targets=None, reduction="mean"):
        if not 0 < idx.size(1) <= self.cos.size(1):
            raise ValueError("Input length outside the rotary table")
        logits = (self._row_batch(idx) if self.training or idx.size(0) == 1
                  else torch.cat([self._row_batch(row) for row in idx.split(1)]))
        if targets is None:
            return logits
        return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=-1, reduction=reduction)

    @torch.no_grad()
    def finish_compute_update(self, world):
        if world > 1:
            torch.distributed.all_reduce(self.pending_edges)
        self.training_edges.add_(self.pending_edges)
        self.pending_edges.zero_()

    def cumulative_flops(self, consumed, record):
        return (consumed * record["fixed_flops_per_token"]
                + self.training_edges.item() * 12 * self.config.heads * self.config.head_dim)


model = RecursiveMoE
