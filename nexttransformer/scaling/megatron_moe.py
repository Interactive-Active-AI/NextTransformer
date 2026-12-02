"""Megatron FFNs inside the unchanged NextT full-MHA/no-VE backbone.

CPU math uses real MCore routers/MLPs with a local gather/scatter dispatcher.
CUDA uses the MCore MoELayer all-to-all dispatcher. CPU results do not validate
CUDA communication, performance, or long-training stability. TP/PP/CP are 1 in
this first adapter; expert parallelism and expert-data replicas are explicit.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from functools import partial
import json
import math
import tempfile

import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist

from nexttransformer.models.backbone import norm
from nexttransformer.models.config import ModelConfig
from nexttransformer.scaling.moe_recipe import MoERecipe, load_t3_recipe


@dataclass(frozen=True)
class _NoVEModelConfig(ModelConfig):
    """2K scaling config shell: disables Value Embeddings and ve_gates for all families."""

    @property
    def value_embeddings(self):
        return False


def relu_squared(x):
    return F.relu(x).square()


def _input_init(weight):
    bound = 0.4 * math.sqrt(3 / weight.shape[-1])
    return nn.init.uniform_(weight, -bound, bound)


def transformer_config(recipe, *, cpu=False, expert_parallel_size=1):
    from megatron.core.transformer.transformer_config import TransformerConfig
    if recipe.routed_experts % expert_parallel_size:
        raise ValueError("experts must divide evenly across the expert group")
    return TransformerConfig(
        num_layers=recipe.layers, hidden_size=recipe.width, num_attention_heads=recipe.heads,
        num_query_groups=recipe.heads, kv_channels=recipe.width // recipe.heads,
        ffn_hidden_size=4 * recipe.width, num_moe_experts=recipe.routed_experts,
        moe_router_topk=recipe.top_k, moe_ffn_hidden_size=recipe.expert_width,
        moe_shared_expert_intermediate_size=recipe.expert_width, moe_shared_expert_gate=False,
        moe_shared_expert_overlap=False, moe_router_dtype="fp32",
        moe_router_score_function="softmax", moe_router_pre_softmax=False,
        moe_router_load_balancing_type="aux_loss", moe_aux_loss_coeff=recipe.aux_loss_coeff,
        moe_z_loss_coeff=recipe.z_loss_coeff, moe_router_force_load_balancing=False,
        moe_expert_capacity_factor=None, moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False, moe_permute_fusion=False, moe_router_fusion=False,
        expert_model_parallel_size=expert_parallel_size, expert_tensor_parallel_size=1,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=1,
        params_dtype=torch.float32, use_cpu_initialization=cpu,
        activation_func=relu_squared, gated_linear_unit=False, add_bias_linear=False,
        bias_activation_fusion=False, gradient_accumulation_fusion=False,
        init_method=_input_init, output_layer_init_method=nn.init.zeros_,
        hidden_dropout=0., attention_dropout=0., sequence_parallel=False,
    )


class MasterLinear(nn.Module):
    """TP=1 MCore linear spec with NextT's FP32 master / activation-dtype matmul."""
    def __init__(self, input_size, output_size, *, config, init_method, bias=False,
                 is_expert=False, tp_group=None, **kwargs):
        super().__init__()
        if bias or config.tensor_model_parallel_size != 1 or config.expert_tensor_parallel_size != 1:
            raise ValueError("this adapter requires bias-free linears and TP=expert-TP=1")
        device = "cpu" if config.use_cpu_initialization else torch.cuda.current_device()
        self.weight = nn.Parameter(torch.empty(output_size, input_size, device=device, dtype=torch.float32))
        self.bias = None
        if config.perform_initialization:
            init_method(self.weight)
        self.weight.allreduce = not (is_expert and config.expert_model_parallel_size > 1)
        self.weight.tensor_model_parallel = False
        self.weight.sequence_parallel = False

    def forward(self, x, **kwargs):
        return F.linear(x, self.weight.to(x.dtype)), None

    def backward_dw(self):
        return None


def _submodules():
    from megatron.core.transformer.mlp import MLPSubmodules
    return MLPSubmodules(MasterLinear, MasterLinear)


class _CutlassGroupedMM(torch.autograd.Function):
    """Differentiable grouped GEMM via PyTorch 2.9 native CUTLASS `torch._grouped_mm`."""

    @staticmethod
    def forward(ctx, x, w, offs):
        x_c = x.contiguous()
        w_c = w.contiguous()
        ctx.save_for_backward(x_c, w_c, offs)
        if x_c.shape[0] == 0:
            return x_c.new_empty((0, w_c.shape[-1]))
        return torch._grouped_mm(x_c, w_c, offs=offs)

    @staticmethod
    def backward(ctx, grad_out):
        x_c, w_c, offs = ctx.saved_tensors
        if x_c.shape[0] == 0:
            return torch.zeros_like(x_c), torch.zeros_like(w_c), None
        dy = grad_out.contiguous()
        dx = torch._grouped_mm(dy, w_c.transpose(-1, -2).contiguous(), offs=offs)
        dw = torch._grouped_mm(x_c.t(), dy, offs=offs)
        return dx, dw, None


class _ExpertWeightView(torch.autograd.Function):
    """Attach a fresh autograd edge to the step-local BF16 pack for each expert use."""

    @staticmethod
    def forward(ctx, packed, *masters):
        ctx.master_dtype = masters[0].dtype
        return packed

    @staticmethod
    def backward(ctx, gradient):
        # The pack stores [expert, input, output]. Muon owns separate [output, input] matrices.
        return (None, *gradient.transpose(1, 2).to(ctx.master_dtype).unbind(0))


def expert_weight_pack(experts, projection, dtype, cache):
    masters = [getattr(expert, projection).weight for expert in experts]
    if cache is None:
        return torch.stack([p.t() for p in masters]).to(dtype)
    key = (projection, dtype)
    if key not in cache:
        with torch.no_grad():
            cache[key] = torch.stack([p.t() for p in masters]).to(dtype)
    return _ExpertWeightView.apply(cache[key], *masters)


@contextmanager
def cached_expert_weights(expert_modules):
    """Reuse BF16 packs within one optimizer update, including activation rematerialization."""
    for module in expert_modules:
        module.step_weight_cache = {}
    try:
        yield
    finally:
        for module in expert_modules:
            module.step_weight_cache = None


def make_grouped_experts_class():
    from megatron.core.transformer.moe.experts import SequentialMLP

    class GroupedReLU2MLP(SequentialMLP):
        """SequentialMLP drop-in using CUDA CUTLASS grouped_mm in BF16 with identical weights."""

        step_weight_cache = None

        def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs):
            if (not permuted_local_hidden_states.is_cuda
                    or permuted_local_hidden_states.dtype != torch.bfloat16
                    or self.config.moe_apply_probs_on_input):
                return super().forward(permuted_local_hidden_states, tokens_per_expert, permuted_probs)
            if permuted_local_hidden_states.shape[0] == 0:
                zero = sum(
                    (e.linear_fc1.weight.sum() + e.linear_fc2.weight.sum() for e in self.local_experts),
                    permuted_probs.sum(),
                ) * 0.0
                return permuted_local_hidden_states + zero.to(permuted_local_hidden_states.dtype), None
            offs = tokens_per_expert.to(
                device=permuted_local_hidden_states.device, dtype=torch.int32
            ).cumsum(0, dtype=torch.int32)
            dtype = permuted_local_hidden_states.dtype
            w1 = expert_weight_pack(self.local_experts, "linear_fc1", dtype, self.step_weight_cache)
            w2 = expert_weight_pack(self.local_experts, "linear_fc2", dtype, self.step_weight_cache)
            fc1_out = _CutlassGroupedMM.apply(permuted_local_hidden_states, w1, offs)
            act = (F.relu(fc1_out).square() * permuted_probs[:, None]).to(fc1_out.dtype)
            out = _CutlassGroupedMM.apply(act, w2, offs)
            return out, None

    return GroupedReLU2MLP


def _router_class(recipe, *, cpu):
    from megatron.core.transformer.moe.router import TopKRouter

    class NativeRouter(TopKRouter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.track_load = False
            self.last_load = None

        def reset_parameters(self):
            super().reset_parameters()
            if self.config.perform_initialization:
                nn.init.normal_(self.weight, std=recipe.router_init_std)

        def gating(self, x):
            if x.device.type == "cpu":
                if not cpu:
                    raise RuntimeError("CPU router is restricted to the explicit CPU math path")
                return F.linear(x.float(), self.weight.float())
            with torch.amp.autocast("cuda", enabled=False):
                return F.linear(x.float(), self.weight.float())

        def forward(self, input, *args, **kwargs):
            probs, routing_map = super().forward(input, *args, **kwargs)
            if self.track_load:
                self.last_load = routing_map.detach().sum(dim=0)
            return probs, routing_map

    return NativeRouter


def _initialize_ffn(module, recipe, layer_number, ep_rank):
    # Expert IDs, not local rank IDs, define initialization. Shared/router weights
    # are identical on all expert ranks. fork_rng preserves the caller's data RNG.
    devices = [] if next(module.parameters()).device.type == "cpu" else [torch.cuda.current_device()]
    def initialize(expert, seed):
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(seed)
            _input_init(expert.linear_fc1.weight)
            nn.init.zeros_(expert.linear_fc2.weight)
    local = module.experts.local_experts
    for i, expert in enumerate(local):
        initialize(expert, recipe.seed + 100003 * layer_number + ep_rank * len(local) + i)
    initialize(module.shared_experts, recipe.seed + 100003 * layer_number + recipe.routed_experts)
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        torch.manual_seed(recipe.seed + 100003 * layer_number + recipe.routed_experts + 1)
        nn.init.normal_(module.router.weight, std=recipe.router_init_std)


class CPUMathMoE(nn.Module):
    """Real MCore router/expert math; local dispatch only, no CUDA emulation."""
    def __init__(self, recipe, layer_number, pg_collection):
        super().__init__()
        from megatron.core.transformer.moe.experts import SequentialMLP
        from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
        self.config = transformer_config(recipe, cpu=True)
        self.router = _router_class(recipe, cpu=True)(config=self.config, pg_collection=pg_collection)
        self.router.set_layer_number(layer_number)
        self.experts = SequentialMLP(recipe.routed_experts, self.config, _submodules(), pg_collection)
        self.shared_experts = SharedExpertMLP(self.config, _submodules(), False, pg_collection)
        self.last_load = None
        _initialize_ffn(self, recipe, layer_number, 0)

    def forward(self, hidden):
        probs, mapping = self.router(hidden)
        rows = hidden.flatten(0, 1)
        # Expert-major permutation, matching the MCore experts interface. Includes
        # empty experts and keeps all expert weights in the backward graph.
        ids = mapping.T.nonzero(as_tuple=False)[:, 1]
        counts = mapping.sum(0)
        selected_probs = probs.T[mapping.T]
        output, bias = self.experts(rows[ids], counts, selected_probs)
        if bias is not None:
            raise RuntimeError("unexpected expert bias")
        result = torch.zeros_like(rows).index_add(0, ids, output).reshape_as(hidden)
        self.last_load = counts.detach()
        return result + self.shared_experts(hidden), None


class MegatronFFN(nn.Module):
    def __init__(self, recipe, layer_number, *, pg_collection, cpu_math=False, grouped_gemm=False):
        super().__init__()
        if cpu_math:
            if dist.get_world_size() != 1:
                raise ValueError("CPU math adapter requires a singleton Gloo group")
            self.engine = CPUMathMoE(recipe, layer_number, pg_collection)
        else:
            from megatron.core.transformer.moe.experts import SequentialMLP
            from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
            from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
            ep = pg_collection.ep.size()
            config = transformer_config(recipe, expert_parallel_size=ep)
            experts_cls = make_grouped_experts_class() if grouped_gemm else SequentialMLP
            self.engine = MoELayer(
                config=config, layer_number=layer_number, pg_collection=pg_collection,
                submodules=MoESubmodules(
                    experts=partial(experts_cls, submodules=_submodules()),
                    shared_experts=partial(SharedExpertMLP, submodules=_submodules()),
                    router=_router_class(recipe, cpu=False)),
            )
            self.engine.to(device=torch.cuda.current_device())
            _initialize_ffn(self.engine, recipe, layer_number, pg_collection.ep.rank())

    def forward(self, hidden):
        # NextT uses B,S,D; MCore uses S,B,D. Contiguous conversion preserves
        # per-sequence aux-loss semantics and restores the native block interface.
        output, bias = self.engine(hidden.transpose(0, 1).contiguous())
        if bias is not None:
            raise RuntimeError("unexpected MoE bias")
        return output.transpose(0, 1).contiguous()


class ScaledResidualBlock(nn.Module):
    """Apply a fixed residual multiplier inside a Looped model's shared core."""

    def __init__(self, block, scale):
        super().__init__()
        self.attn = block.attn
        self.mlp = block.mlp
        self.scale = float(scale)

    def forward(self, x, ve, cos_sin, window_size, kv_cache):
        x = x + self.scale * self.attn(norm(x), ve, cos_sin, window_size, kv_cache)
        x = x + self.scale * self.mlp(norm(x))
        return x


def _prelude_hidden(model, idx):
    """Use the prelude output as the learned input skip at each R4 core entrance."""
    c = model.config
    embedding = model._embed_reference(idx)
    hidden = prelude = embedding
    midpoint = None
    core_end = c.pre_layers + c.core_layers
    core = list(range(c.pre_layers, core_end))
    layers = [*range(c.pre_layers), *(core * c.loops), *range(core_end, c.n_layer)]
    for virtual, physical in enumerate(layers):
        anchor = prelude if physical == c.pre_layers else embedding
        hidden = model._block(hidden, anchor, idx, physical, virtual, len(layers))
        if virtual + 1 == c.pre_layers:
            prelude = hidden
        if virtual == len(layers) // 2:
            midpoint = hidden
    return hidden, midpoint


def build_model(recipe, *, pg_collection, cpu_math=False, grouped_gemm=False):
    """The family's native backbone with Megatron FFNs everywhere but the dense first layer.

    Looped stores its shared core once, so replacing that block's FFN gives one set of
    experts executed on every pass, which is what the family's weight sharing means.
    """
    from nexttransformer.models.config import debug_config
    from nexttransformer.models.lm import build_model as native_model
    if recipe.family not in ("moe", "looped"):
        raise ValueError(f"{recipe.family} has no native backbone here; see scaling.reference_blocks")
    method = "fixed_recursive" if recipe.family == "looped" else "mha_no_ve"
    device = "cpu" if cpu_math else f"cuda:{torch.cuda.current_device()}"
    base = debug_config(method, width=recipe.width, sequence_len=recipe.sequence_len)
    extra = (dict(pre_layers=recipe.pre_layers, core_layers=recipe.core_layers,
                  post_layers=recipe.post_layers, loops=recipe.loops)
             if recipe.family == "looped" else {})
    config = replace(_NoVEModelConfig(**asdict(base)),
                     layers=recipe.unique_layers, heads=recipe.heads, mlp_width=4 * recipe.width,
                     vocab_size=recipe.vocab_size, window_pattern="L", **extra)
    if config.n_layer != recipe.unique_layers or config.maximum_depth != recipe.layers:
        raise ValueError("the backbone's stored and executed depths must match the recipe")
    model = native_model(config, device=device, seed=recipe.seed)
    if recipe.core_input == "prelude":
        model._ordinary_hidden = partial(_prelude_hidden, model)
    for index, block in enumerate(model.transformer.h):
        if index > 0:
            block.mlp = MegatronFFN(recipe, index + 1, pg_collection=pg_collection,
                                    cpu_math=cpu_math, grouped_gemm=grouped_gemm)
        if (recipe.family == "looped" and recipe.core_residual_scale != 1.0
                and recipe.pre_layers <= index < recipe.pre_layers + recipe.core_layers):
            model.transformer.h[index] = ScaledResidualBlock(block, recipe.core_residual_scale)
    model.moe_recipe = recipe
    model.moe_cpu_math = cpu_math
    return model


@contextmanager
def cpu_process_groups():
    """One Gloo rank for CPU math tests; never initialize a CUDA device."""
    from megatron.core.process_groups_config import ProcessGroupCollection
    owns = not dist.is_initialized()
    if not owns and (dist.get_world_size() != 1 or dist.get_backend() != "gloo"):
        raise RuntimeError("CPU checks require an isolated singleton Gloo process")
    with tempfile.TemporaryDirectory() as tmp:
        if owns:
            dist.init_process_group("gloo", init_method="file://" + tmp + "/init", rank=0, world_size=1)
        pg = ProcessGroupCollection()
        # The CPU test has no distinct parallel axes. MCore's collection fields
        # are init=False and the tested router/MLPs access several of them.
        for field in fields(pg):
            setattr(pg, field.name, dist.group.WORLD)
        try:
            yield pg
        finally:
            if owns:
                dist.destroy_process_group()


def set_aux_loss_scale(scale, *, device="cpu"):
    """Call before backward: auxiliary gradients must use the same 1/accum scale."""
    from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
    MoEAuxLossAutoScaler.set_loss_scale(torch.tensor(float(scale), dtype=torch.float32, device=device))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", default="moe-T3-L20")
    args = parser.parse_args()
    print(json.dumps(load_t3_recipe(args.cell).manifest(), indent=2))


if __name__ == "__main__":
    main()
