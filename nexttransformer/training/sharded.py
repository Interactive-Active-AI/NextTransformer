"""Muon/AdamW state sharding for gradients already averaged by DDP."""
import math
import os
import torch
import torch._inductor.config
import torch.distributed as dist
from nanochat.optim import MuonAdamW, adamw_step_fused, muon_step_fused

_LOCAL_GROUP_CACHE = None
# On multi-node NCCL, replicate AdamW states up to 256 MiB/param instead of all-gathering
# them across the NVLink group, and defer their compute to overlap in-flight Muon all-gathers.
_REPLICATED_ADAMW_MAX_BYTES = 256 * 1024 * 1024


def _intra_node_shard_info(world_size):
    """Return `(group, shard_rank, shard_world)` for intra-node NVLink sharding on multi-node NCCL.

    After DDP all-reduce, every rank holds identical gradients, so sharding optimizer states and
    all-gathering updated parameters within each node's local NVLink domain produces the same
    updates with faster intra-node all-gathers and less Muon group padding. Single-node, CPU/Gloo,
    and non-uniform process layouts fall back to the default world group.
    """
    global _LOCAL_GROUP_CACHE
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return None, 0, 1
    rank = dist.get_rank()
    try:
        backend = dist.get_backend()
    except Exception:
        return None, rank, world_size
    if backend != "nccl":
        return None, rank, world_size
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    if (local_world <= 1 or local_world >= world_size or world_size % local_world != 0
            or local_rank != rank % local_world):
        return None, rank, world_size
    world_pg = dist.group.WORLD
    if (_LOCAL_GROUP_CACHE is not None and _LOCAL_GROUP_CACHE[0] is world_pg
            and _LOCAL_GROUP_CACHE[1] == world_size and _LOCAL_GROUP_CACHE[2] == local_world):
        return _LOCAL_GROUP_CACHE[3], _LOCAL_GROUP_CACHE[4], _LOCAL_GROUP_CACHE[2]
    my_node = rank // local_world
    my_group = None
    for node in range(world_size // local_world):
        pg = dist.new_group(ranks=list(range(node * local_world, (node + 1) * local_world)))
        if node == my_node:
            my_group = pg
    _LOCAL_GROUP_CACHE = (world_pg, world_size, local_world, my_group, local_rank)
    return my_group, local_rank, local_world


class ExperimentOptimizer(MuonAdamW):
    def step(self):
        # The extra conditioner/halter AdamW tensors add a finite set of shapes
        # to upstream's shape-specialized fused kernel. Its default limit of 8
        # is too small for LoopFormer. Scope the higher cap to optimizer.step;
        # keep upstream kernels and the rest of the process configuration intact.
        #
        # Every Inductor kernel of the fused steps keeps its single heuristic
        # launch configuration. By default each process benchmarks candidates
        # for some reductions, and near-equal timings pick different ones: after
        # a four-node resume one Muon reduction ran with R0_BLOCK 1024 instead
        # of 2048. The candidates come from pointwise
        # autotuning, from the persistent alternative that coalescing analysis
        # adds to looped reductions, and from scaling R0_BLOCK down at run time
        # by register use; all three are off. The compiled math is unchanged.
        with torch._dynamo.config.patch(recompile_limit=64), torch._inductor.config.patch(
                {"triton.autotune_pointwise": False, "triton.coalesce_tiling_analysis": False,
                 "dynamic_scale_rblock": False}):
            return super().step()

    def _shard_info(self, world_size):
        return _intra_node_shard_info(world_size)

    # DDP performs reduction before clipping. Preserve nanochat's state sharding
    # and parameter gathers, without a second gradient reduction.
    def _reduce_adamw(self, group, world_size):
        shard_group, shard_rank, shard_world = self._shard_info(world_size)
        replicate_intra_node = shard_group is not None
        infos = {}
        for p in group['params']:
            if p.grad is None:
                raise RuntimeError('missing gradient in the fixed training graph')
            replicated = (shard_world == 1 or p.numel() < 1024 or p.shape[0] % shard_world != 0
                          or (replicate_intra_node and p.numel() * p.element_size() <= _REPLICATED_ADAMW_MAX_BYTES))
            size = p.shape[0] // shard_world if not replicated else 0
            grad = p.grad if replicated else p.grad[shard_rank*size:(shard_rank+1)*size].contiguous()
            infos[p] = dict(future=None, grad_slice=grad, is_small=replicated)
        return dict(param_infos=infos, shard_group=shard_group, shard_rank=shard_rank, shard_world=shard_world)

    def _run_adamw_param(self, group, p, pinfo, shard_rank, shard_world):
        if pinfo['future'] is not None:
            pinfo['future'].wait()
        grad_slice = pinfo['grad_slice']
        state = self.state[p]
        if pinfo['is_small']:
            p_slice = p
        else:
            rank_size = p.shape[0] // shard_world
            p_slice = p[shard_rank * rank_size:(shard_rank + 1) * rank_size]
        if not state:
            state['step'] = 0
            state['exp_avg'] = torch.zeros_like(p_slice)
            state['exp_avg_sq'] = torch.zeros_like(p_slice)
        state['step'] += 1
        self._adamw_step_t.fill_(state['step'])
        self._adamw_lr_t.fill_(group['lr'])
        self._adamw_beta1_t.fill_(group['betas'][0])
        self._adamw_beta2_t.fill_(group['betas'][1])
        self._adamw_eps_t.fill_(group['eps'])
        self._adamw_wd_t.fill_(group['weight_decay'])
        adamw_step_fused(
            p_slice, grad_slice, state['exp_avg'], state['exp_avg_sq'],
            self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
            self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t,
        )
        return p_slice

    def _compute_adamw(self, group, info, gather_list, rank, world_size):
        shard_group = info.get('shard_group')
        shard_rank = info.get('shard_rank', rank)
        shard_world = info.get('shard_world', world_size)
        if shard_group is None:
            return super()._compute_adamw(group, info, gather_list, shard_rank, shard_world)
        param_infos = info['param_infos']
        deferred = []
        for p in group['params']:
            pinfo = param_infos[p]
            if pinfo['is_small']:
                deferred.append((p, pinfo))
                continue
            p_slice = self._run_adamw_param(group, p, pinfo, shard_rank, shard_world)
            future = dist.all_gather_into_tensor(p, p_slice, group=shard_group, async_op=True).get_future()
            gather_list.append(dict(future=future, params=None))
        if deferred:
            gather_list.append(dict(future=None, params=None,
                                    deferred_adamw=(group, deferred, shard_rank, shard_world)))

    def _finish_gathers(self, gather_list):
        """Run deferred replicated AdamW updates while Muon all-gathers are in flight, then finalize gathers."""
        for info in gather_list:
            deferred = info.get("deferred_adamw")
            if deferred is not None:
                group, items, shard_rank, shard_world = deferred
                for p, pinfo in items:
                    self._run_adamw_param(group, p, pinfo, shard_rank, shard_world)
        for info in gather_list:
            if info.get("deferred_adamw") is not None:
                continue
            if info["future"] is not None:
                info["future"].wait()
            if info["params"] is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))

    def _reduce_muon(self, group, world_size):
        if world_size == 1:
            return super()._reduce_muon(group, world_size)
        shard_group, shard_rank, shard_world = self._shard_info(world_size)
        params = group['params']
        chunk_size = math.ceil(len(params) / shard_world)
        start_idx = shard_rank * chunk_size
        owned = params[start_idx:start_idx + chunk_size]
        for param in owned:
            if param.grad is None:
                raise RuntimeError('missing gradient in the fixed training graph')
        grad_chunk = torch.stack([param.grad for param in owned]) if owned else None
        return dict(
            future=None,
            grad_chunk=grad_chunk,
            stacked_grads=None,
            chunk_size=chunk_size,
            shard_group=shard_group,
            shard_rank=shard_rank,
            shard_world=shard_world,
        )

    def _compute_muon(self, group, info, gather_list, rank):
        shard_world = info.get('shard_world', 1)
        if shard_world == 1:
            return super()._compute_muon(group, info, gather_list, rank)
        if info['future'] is not None:
            info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        grad_chunk = info['grad_chunk']
        shard_group = info.get('shard_group')
        shard_rank = info.get('shard_rank', rank)
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype

        start_idx = shard_rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))

        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2

        stacked_owned = None
        if num_owned > 0:
            owned_params = params[start_idx:start_idx + num_owned]
            stacked_owned = torch.stack(owned_params)
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(
                grad_chunk, stacked_owned,
                state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                group["ns_steps"], red_dim,
            )

        if num_owned == chunk_size:
            updated_params = stacked_owned
        else:
            updated_params = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
            if num_owned > 0:
                updated_params[:num_owned].copy_(stacked_owned)
            updated_params[num_owned:].zero_()

        stacked_params = torch.empty(chunk_size * shard_world, *shape, dtype=dtype, device=device)
        future = dist.all_gather_into_tensor(stacked_params, updated_params, group=shard_group, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params, send=updated_params))
