"""Muon/AdamW state sharding for gradients already averaged by DDP."""
import math
import os
import torch
import torch._inductor.config
import torch.distributed as dist
from nanochat.optim import MuonAdamW, adamw_step_fused, muon_step_fused

_LOCAL_GROUP_CACHE = None
# On multi-node NCCL, replicate AdamW states up to 256 MiB/param instead of all-gathering
# them across the NVLink group; run them before Muon so 49K-block AdamW kernels do not
# contend with Muon's concurrent 906 MB NVLink all-gathers.
_REPLICATED_ADAMW_MAX_BYTES = 256 * 1024 * 1024


def _intra_node_shard_info(world_size):
    """Return `(group, shard_rank, shard_world)` for intra-node NVLink sharding on multi-node NCCL.

    After DDP all-reduce, every rank holds identical gradients, so sharding optimizer states and
    all-gathering updated parameters within each node's local NVLink domain produces the same
    updates with faster intra-node all-gathers and less Muon group padding. Single-node, CPU/Gloo,
    and non-uniform process layouts fall back to the default world group.

    The layout check is performed collectively once per process group and cached so every rank
    either creates the exact same subgroups in the same order or takes the same fallback.
    """
    global _LOCAL_GROUP_CACHE
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return None, 0, 1
    world_pg = dist.group.WORLD
    if (_LOCAL_GROUP_CACHE is not None and _LOCAL_GROUP_CACHE[0] is world_pg
            and _LOCAL_GROUP_CACHE[1] == world_size):
        return _LOCAL_GROUP_CACHE[2]
    rank = dist.get_rank()
    backend = dist.get_backend()
    if backend != "nccl":
        decision = (None, rank, world_size)
        _LOCAL_GROUP_CACHE = (world_pg, world_size, decision)
        return decision
    try:
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "0"))
        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    except ValueError:
        local_world, local_rank = 0, -1
    gathered = [None] * world_size
    dist.all_gather_object(gathered, (local_world, local_rank))
    first_lw = gathered[0][0] if gathered and gathered[0] is not None else 0
    valid = (
        len(gathered) == world_size
        and first_lw > 1
        and first_lw < world_size
        and world_size % first_lw == 0
        and all(
            entry is not None and entry[0] == first_lw and entry[1] == r % first_lw
            for r, entry in enumerate(gathered)
        )
    )
    if not valid:
        decision = (None, rank, world_size)
        _LOCAL_GROUP_CACHE = (world_pg, world_size, decision)
        return decision
    my_node = rank // first_lw
    my_group = None
    for node in range(world_size // first_lw):
        pg = dist.new_group(ranks=list(range(node * first_lw, (node + 1) * first_lw)))
        if node == my_node:
            my_group = pg
    decision = (my_group, rank % first_lw, first_lw)
    _LOCAL_GROUP_CACHE = (world_pg, world_size, decision)
    return decision


def _muon_chunk_sizes(num_params, world_size, shard_world):
    """Return `(chunk_size, world_chunk)` for a Muon parameter group.

    When intra-node sharding is active (`shard_world < world_size`), round `chunk_size` up to a
    multiple of `world_chunk = ceil(num_params / world_size)` so every rank's ownership splits
    into the exact same `(B, M, N)` sub-batches that upstream `1 x world_size` sharding passes
    to `muon_step_fused` (preserving bitwise-identical Polar Express / Inductor kernels).
    """
    world_chunk = math.ceil(num_params / world_size)
    if shard_world == world_size:
        return world_chunk, world_chunk
    raw_chunk = math.ceil(num_params / shard_world)
    chunk_size = math.ceil(raw_chunk / world_chunk) * world_chunk
    return chunk_size, world_chunk


class ExperimentOptimizer(MuonAdamW):
    def __init__(self, param_groups):
        super().__init__(param_groups)
        # Resolve and cache the intra-node subgroup layout collectively during initialization
        # so later `state_dict()` / `load_state_dict()` calls stay strictly local.
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            self._shard_info(dist.get_world_size())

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

    def _current_world_size(self):
        return dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    def _sharding_layout(self, world_size=None):
        if world_size is None:
            world_size = self._current_world_size()
        shard_group, shard_rank, shard_world = self._shard_info(world_size)
        intra_node = shard_group is not None
        return dict(
            intra_node=intra_node,
            world_size=world_size,
            shard_world=shard_world,
            shard_rank=shard_rank,
            replicated_adamw_max_bytes=_REPLICATED_ADAMW_MAX_BYTES if intra_node else 0,
        )

    def _adamw_replicated(self, p, shard_world, intra_node, max_bytes):
        return (
            shard_world == 1
            or p.numel() < 1024
            or p.shape[0] % shard_world != 0
            or (intra_node and p.numel() * p.element_size() <= max_bytes)
        )

    def _expected_muon_shapes(self, group, layout):
        p0 = group["params"][0]
        shape = p0.shape
        chunk_size, _ = _muon_chunk_sizes(len(group["params"]), layout["world_size"], layout["shard_world"])
        expected_m = (chunk_size, *shape)
        expected_v = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
        return expected_m, expected_v

    def _validate_state_shapes(self, state_dict, layout):
        saved_state = state_dict.get("state")
        saved_groups = state_dict.get("param_groups")
        if not isinstance(saved_state, dict) or not isinstance(saved_groups, list):
            raise ValueError("optimizer checkpoint must contain dict 'state' and list 'param_groups'")
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"optimizer checkpoint has {len(saved_groups)} param groups; expected {len(self.param_groups)}"
            )
        shard_world = layout["shard_world"]
        intra_node = layout["intra_node"]
        max_bytes = layout["replicated_adamw_max_bytes"]
        all_saved_pids = []
        expected_state_pids = set()
        for gi, (group, saved_group) in enumerate(zip(self.param_groups, saved_groups)):
            params = group["params"]
            saved_pids = saved_group.get("params") if isinstance(saved_group, dict) else None
            if not isinstance(saved_pids, (list, tuple)) or len(params) != len(saved_pids):
                raise ValueError(
                    f"optimizer checkpoint param group {gi} size differs from current model"
                )
            if saved_group.get("kind") != group.get("kind"):
                raise ValueError(
                    f"optimizer checkpoint param group {gi} kind {saved_group.get('kind')!r} "
                    f"differs from expected {group.get('kind')!r}"
                )
            if bool(saved_group.get("expert", False)) != bool(group.get("expert", False)):
                raise ValueError(
                    f"optimizer checkpoint param group {gi} expert flag {saved_group.get('expert')!r} "
                    f"differs from expected {group.get('expert')!r}"
                )
            if "parameter_names" in group:
                if ("parameter_names" not in saved_group
                        or list(saved_group["parameter_names"]) != list(group["parameter_names"])):
                    raise ValueError(
                        f"optimizer checkpoint param group {gi} parameter_names differ from current model"
                    )
            all_saved_pids.extend(saved_pids)
            kind = group.get("kind")
            if kind == "adamw":
                expected_state_pids.update(saved_pids)
            elif kind == "muon" and saved_pids:
                expected_state_pids.add(saved_pids[0])
        if len(all_saved_pids) != len(set(all_saved_pids)):
            raise ValueError("optimizer checkpoint contains duplicate parameter IDs across param groups")
        if not saved_state:
            return
        actual_state_pids = set(saved_state.keys())
        if actual_state_pids != expected_state_pids:
            missing = sorted(expected_state_pids - actual_state_pids, key=str)
            extra = sorted(actual_state_pids - expected_state_pids, key=str)
            raise ValueError(
                f"optimizer checkpoint state PIDs do not match current parameter groups "
                f"(missing={missing[:5]}, extra={extra[:5]})"
            )
        for group, saved_group in zip(self.param_groups, saved_groups):
            params = group["params"]
            saved_pids = saved_group["params"]
            kind = group.get("kind")
            if kind == "adamw":
                for p, pid in zip(params, saved_pids):
                    st = saved_state[pid]
                    if not isinstance(st, dict):
                        raise ValueError(f"optimizer checkpoint AdamW state for param {pid} must be a dict")
                    step_val = st.get("step")
                    if not isinstance(step_val, int) or isinstance(step_val, bool) or step_val < 0:
                        raise ValueError(
                            f"optimizer checkpoint AdamW step for param {pid} must be a non-negative int, "
                            f"got {step_val!r}"
                        )
                    replicated = self._adamw_replicated(p, shard_world, intra_node, max_bytes)
                    expected = tuple(p.shape) if replicated else (p.shape[0] // shard_world, *p.shape[1:])
                    for key in ("exp_avg", "exp_avg_sq"):
                        tensor = st.get(key)
                        if not torch.is_tensor(tensor) or tuple(tensor.shape) != expected:
                            actual = tuple(tensor.shape) if torch.is_tensor(tensor) else type(tensor).__name__
                            raise ValueError(
                                f"optimizer checkpoint AdamW {key} shape {actual} differs from "
                                f"expected {expected} for current sharding layout {layout}"
                            )
            elif kind == "muon" and params:
                pid0 = saved_pids[0]
                st = saved_state[pid0]
                if not isinstance(st, dict):
                    raise ValueError(f"optimizer checkpoint Muon state for param {pid0} must be a dict")
                expected_m, expected_v = self._expected_muon_shapes(group, layout)
                for key, expected in (("momentum_buffer", expected_m), ("second_momentum_buffer", expected_v)):
                    tensor = st.get(key)
                    if not torch.is_tensor(tensor) or tuple(tensor.shape) != expected:
                        actual = tuple(tensor.shape) if torch.is_tensor(tensor) else type(tensor).__name__
                        raise ValueError(
                            f"optimizer checkpoint Muon {key} shape {actual} differs from "
                            f"expected {expected} for current sharding layout {layout}"
                        )

    def state_dict(self):
        sd = super().state_dict()
        layout = self._sharding_layout()
        # Keep default world-sharded (single-GPU / single-node) checkpoints schema-identical
        # to upstream MuonAdamW, and record layout metadata whenever intra-node sharding is active.
        if layout["intra_node"]:
            sd["sharding_layout"] = layout
        return sd

    def load_state_dict(self, state_dict):
        current = self._sharding_layout()
        saved_layout = state_dict.get("sharding_layout")
        if saved_layout is not None:
            if saved_layout != current:
                raise ValueError(
                    f"optimizer checkpoint sharding layout {saved_layout} differs from current layout {current}"
                )
        elif current["intra_node"]:
            raise ValueError(
                f"optimizer checkpoint uses default world sharding, which differs from current "
                f"intra-node sharding layout {current}"
            )
        self._validate_state_shapes(state_dict, current)
        clean = {k: v for k, v in state_dict.items() if k != "sharding_layout"} if "sharding_layout" in state_dict else state_dict
        return super().load_state_dict(clean)

    # DDP performs reduction before clipping. Preserve nanochat's state sharding
    # and parameter gathers, without a second gradient reduction.
    def _reduce_adamw(self, group, world_size):
        shard_group, shard_rank, shard_world = self._shard_info(world_size)
        replicate_intra_node = shard_group is not None
        infos = {}
        for p in group['params']:
            if p.grad is None:
                raise RuntimeError('missing gradient in the fixed training graph')
            replicated = self._adamw_replicated(p, shard_world, replicate_intra_node, _REPLICATED_ADAMW_MAX_BYTES)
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
        for p in group['params']:
            pinfo = param_infos[p]
            p_slice = self._run_adamw_param(group, p, pinfo, shard_rank, shard_world)
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, group=shard_group, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _reduce_muon(self, group, world_size):
        if world_size == 1:
            return super()._reduce_muon(group, world_size)
        shard_group, shard_rank, shard_world = self._shard_info(world_size)
        params = group['params']
        chunk_size, world_chunk = _muon_chunk_sizes(len(params), world_size, shard_world)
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
            world_chunk=world_chunk,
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
            sub_chunk = info.get("world_chunk", num_owned) if shard_group is not None else num_owned
            for off in range(0, num_owned, sub_chunk):
                end = min(off + sub_chunk, num_owned)
                muon_step_fused(
                    grad_chunk[off:end], stacked_owned[off:end],
                    state["momentum_buffer"][off:end], state["second_momentum_buffer"][off:end],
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
