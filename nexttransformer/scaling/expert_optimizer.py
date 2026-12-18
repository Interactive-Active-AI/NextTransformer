"""Muon/AdamW groups and gradient ownership for the T3 expert-family models.

Groups follow the published Dense T3 recipe and add the expert families' own parameters:

- head, token embedding, residual and x0 scalars, smear and backout: the native groups;
- routers: AdamW at the AdamW learning rate without weight decay, as in the Megatron-Core adapter;
- KDA and DSA auxiliary parameters (beta, low-rank and output gates, decay, dt bias, indexer): AdamW
  without weight decay, the rule the 49B trainer applies to these mixers;
- other non-matrix parameters (convolution filters, gains, norms): AdamW without weight decay;
- 2D matrices (attention and mixer projections, the dense FFN, shared experts): Muon, grouped by shape;
- routed expert banks: Muon on every expert matrix separately, on the rank that owns the expert.

Muon weight decay follows the scaling rule wd * sqrt(B/B0) * D12 / N, with N the logical stored block and
head parameters whatever the expert sharding (Looped counts its core once).

Gradient ownership: an expert's owner in each expert group receives, through the reverse all-to-all,
the sum of every group member's contribution. `synchronize_gradients` therefore sums expert gradients over
the replicas of the same experts (one per expert group) and divides by the number of ranks, and averages
every replicated gradient over all ranks; both then equal the gradient of the mean loss. The optimizer
shards the replicated states as the Dense trainer does and updates expert banks locally.
"""
from collections import defaultdict
import math

import torch
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

from nanochat.optim import muon_step_fused
from nexttransformer.native.optimizer import D12_SCALING_PARAMS
from nexttransformer.scaling.config import REFERENCE_BATCH_TOKENS
from nexttransformer.scaling.expert_model import parameter_counts
from nexttransformer.training.sharded import ExperimentOptimizer

# Mixer parameters the 49B trainer optimizes with AdamW (nexttransformer/training/optimizer.py).
AUXILIARY = (".index_", ".beta_proj.", ".gate_down.", ".gate_up.", ".output_gate.", ".log_decay", ".dt_bias")
EXPERT_BANKS = (".expert_fc", ".expert_proj")


def logical_parameters(model):
    """Block and head parameters of the whole model, the N of the weight-decay rule."""
    return parameter_counts(model)["blocks"] + model.lm_head.weight.numel()


def muon_weight_decay(model, config):
    return config.weight_decay * math.sqrt(config.global_batch_tokens / REFERENCE_BATCH_TOKENS) * \
        D12_SCALING_PARAMS / logical_parameters(model)


def parameter_groups(model, config):
    bscale = math.sqrt(config.global_batch_tokens / REFERENCE_BATCH_TOKENS)
    dscale = (model.arch.width / 768) ** -.5
    decay = muon_weight_decay(model, config)
    groups = []

    def adam(params, lr, betas, wd):
        params = [p for p in params if p.requires_grad]
        if params:
            groups.append(dict(kind="adamw", params=params, lr=lr, initial_lr=lr, betas=betas, eps=1e-10,
                               weight_decay=wd))

    adam(model.lm_head.parameters(), config.unembedding_lr * bscale * dscale, (.8, .96), .01)
    adam(model.transformer.wte.parameters(), config.embedding_lr * bscale * dscale, (.8, .995), .001)
    adam([model.resid_lambdas], config.scalar_lr * bscale * .01, (.8, .95), .05)
    adam([model.x0_lambdas], config.scalar_lr * bscale, (.96, .95), 0.)
    adam([model.smear_gate.weight, model.smear_lambda, model.backout_lambda], .2, (.8, .95), 0.)
    named = list(model.named_parameters())
    adam([p for n, p in named if ".router." in n], config.adamw_lr * bscale, (.9, .95), 0.)
    adam([p for n, p in named if any(key in n for key in AUXILIARY)], config.adamw_lr * bscale, (.9, .95), 0.)
    allocated = {id(p) for g in groups for p in g["params"]}
    matrices, banks, other = defaultdict(list), defaultdict(list), []
    for name, p in named:
        if not p.requires_grad or id(p) in allocated:
            continue
        if name.endswith(EXPERT_BANKS):
            banks[tuple(p.shape)].append(p)
        elif p.ndim == 2:
            matrices[tuple(p.shape)].append(p)
        else:
            other.append(p)
    adam(other, config.adamw_lr * bscale, (.9, .95), 0.)
    for (shape, params), expert in [*((item, False) for item in sorted(matrices.items())),
                                    *((item, True) for item in sorted(banks.items()))]:
        groups.append(dict(kind="muon", expert=expert, params=params, lr=config.muon_lr * bscale,
                           initial_lr=config.muon_lr * bscale, momentum=.95, ns_steps=5, beta2=.9,
                           weight_decay=decay, initial_weight_decay=decay))
    names = {id(p): n for n, p in named}
    ids = [id(p) for g in groups for p in g["params"]]
    if len(ids) != len(set(ids)) or set(ids) != {id(p) for _, p in named if p.requires_grad}:
        raise RuntimeError("optimizer must cover each trainable parameter exactly once")
    for g in groups:
        g["parameter_names"] = [names[id(p)] for p in g["params"]]
    return groups


@torch.no_grad()
def synchronize_gradients(model, data_group=None, expert_group=None, replica_group=None):
    """Average replicated gradients over all ranks; sum expert gradients over replicas, divided by all ranks."""
    replicated, experts = [], []
    for name, p in model.named_parameters():
        if p.grad is None:
            raise RuntimeError(f"missing gradient in the fixed training graph: {name}")
        (experts if name.endswith(EXPERT_BANKS) else replicated).append(p.grad)
    if dist.is_initialized() and dist.get_world_size(data_group) > 1:
        size = dist.get_world_size(data_group)
        for dtype in sorted({g.dtype for g in replicated}, key=str):
            grads = [g for g in replicated if g.dtype == dtype]
            flat = _flatten_dense_tensors(grads)
            dist.all_reduce(flat, group=data_group)
            flat.div_(size)
            for grad, value in zip(grads, _unflatten_dense_tensors(flat, grads)):
                grad.copy_(value)
    parallel = dist.get_world_size(expert_group) if expert_group is not None else 1
    replicas = dist.get_world_size(replica_group) if replica_group is not None else 1
    if replicas > 1:
        flat = _flatten_dense_tensors(experts)
        dist.all_reduce(flat, group=replica_group)
        for grad, value in zip(experts, _unflatten_dense_tensors(flat, experts)):
            grad.copy_(value)
    if parallel*replicas > 1:
        torch._foreach_div_(experts, float(parallel*replicas))


class ExpertOptimizer(ExperimentOptimizer):
    """The Dense trainer's sharded Muon/AdamW for replicated groups; Muon for expert banks.

    Expert gradients are identical on every replica of an expert shard after `synchronize_gradients`.
    The replicas split the shard's expert matrices between them: each updates its share, keeping
    Muon state for that share only, and the updated matrices are gathered back. Without replicas the
    rank updates its whole shard.
    """

    def __init__(self, groups, replica_group=None):
        self.replica_group = replica_group
        super().__init__(groups)

    def _sharding_layout(self, world_size=None):
        layout = super()._sharding_layout(world_size)
        if self.replica_group is not None:
            layout = dict(
                layout,
                expert_replicas=dist.get_world_size(self.replica_group),
                expert_owner=dist.get_rank(self.replica_group),
            )
        return layout

    def _expected_muon_shapes(self, group, layout):
        if not group.get("expert"):
            return super()._expected_muon_shapes(group, layout)
        params = group["params"]
        local, m, n = params[0].shape
        total = local * len(params)
        replicas = dist.get_world_size(self.replica_group) if self.replica_group is not None else 1
        chunk = -(-total // replicas)
        return (chunk, m, n), ((chunk, m, 1) if m >= n else (chunk, 1, n))

    @torch.no_grad()
    def step(self):
        rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        with torch._dynamo.config.patch(recompile_limit=64), torch._inductor.config.patch(
                {"triton.autotune_pointwise": False, "triton.coalesce_tiling_analysis": False,
                 "dynamic_scale_rblock": False}):
            infos = []
            for group in self.param_groups:
                if group.get("expert"):
                    infos.append(None)
                elif group["kind"] == "adamw":
                    infos.append(self._reduce_adamw(group, world))
                else:
                    infos.append(self._reduce_muon(group, world))
            gathers = []
            for group, info in zip(self.param_groups, infos):
                if group.get("expert"):
                    continue
                elif group["kind"] == "adamw":
                    self._compute_adamw(group, info, gathers, rank, world)
                else:
                    self._compute_muon(group, info, gathers, rank)
            self._finish_gathers(gathers)
            for group in self.param_groups:
                if group.get("expert"):
                    self._expert_muon(group)

    def _expert_muon(self, group):
        """Every expert matrix of every bank in the group is its own Muon matrix."""
        params = group["params"]
        local, m, n = params[0].shape
        total = local*len(params)
        replicas = dist.get_world_size(self.replica_group) if self.replica_group is not None else 1
        owner = dist.get_rank(self.replica_group) if self.replica_group is not None else 0
        chunk = -(-total//replicas)
        start, stop = min(total, owner*chunk), min(total, (owner+1)*chunk)

        def owned(tensors):
            """Matrices [start, stop) of the concatenated banks, without concatenating the others."""
            pieces = []
            for b, tensor in enumerate(tensors):
                lo, hi = max(start, b*local), min(stop, (b+1)*local)
                if lo < hi:
                    pieces.append(tensor[lo-b*local:hi-b*local])
            return pieces
        state = self.state[params[0]]
        reference = params[0]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = reference.new_zeros(chunk, m, n)
        if "second_momentum_buffer" not in state:
            state["second_momentum_buffer"] = reference.new_zeros((chunk, m, 1) if m >= n else (chunk, 1, n))
        count = stop-start
        stacked = reference.new_zeros(chunk, m, n)
        if count:
            grads = torch.cat(owned([p.grad for p in params]))
            stacked[:count].copy_(torch.cat(owned(params)))
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"]*max(1., m/n)**.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(grads, stacked[:count], state["momentum_buffer"][:count],
                            state["second_momentum_buffer"][:count], self._muon_momentum_t, self._muon_lr_t,
                            self._muon_wd_t, self._muon_beta2_t, group["ns_steps"], -1 if m >= n else -2)
        if replicas > 1:
            gathered = reference.new_empty(chunk*replicas, m, n)
            dist.all_gather_into_tensor(gathered, stacked, group=self.replica_group)
            stacked = gathered
        torch._foreach_copy_(params, list(stacked[:total].split(local)))


def build_optimizer(model, config, replica_group=None):
    return ExpertOptimizer(parameter_groups(model, config), replica_group)
