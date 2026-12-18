"""Graph-traced lookup parameter accounting, 3D Roofline audit, and control-flow parity check.

Reuses `nexttransformer.protocol.compute` and `nexttransformer.training.optimizer` without modifying
any fingerprinted CORE source files, keeping all published cost proofs valid.

CLI usage:
    python -m nexttransformer.protocol.roofline --methods dense_full deltanet hydra
    python -m nexttransformer.protocol.roofline --all --budget-only --check
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
import weakref

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._python_dispatch import TorchDispatchMode

from nanochat import flash_attention
from nexttransformer.models import sparse
from nexttransformer.models.config import CHUNK_BACKENDS, HYBRID, LINEAR
from nexttransformer.models.lm import build_model
from nexttransformer.models.plugins import stage_start
from nexttransformer.models.registry import METHODS, PLUGIN_METHODS
from nexttransformer.protocol.compute import (
    Ledger,
    attention_rules,
    count_optimizer,
    tensors,
)
from nexttransformer.protocol.policy import (
    DYNAMIC_CONTROL_FLOW_METHODS,
    REFERENCE_MICRO_BATCH,
    ROOFLINE_RIDGE_FLOP_PER_BYTE,
    ROOFLINE_VERSION,
    DenseCapPolicy,
    evaluate_cap_policy,
    policy_status,
)
from nexttransformer.protocol.spec import Protocol, config_path, load_config
from nexttransformer.training.optimizer import parameter_groups

# Operators that index into a weight/table tensor using integer indices.
LOOKUP_OPS = frozenset({
    "embedding",
    "embedding_bag",
    "_embedding_bag",
    "index_select",
    "index",
    "gather",
    "take",
})

# View/metadata operators that move zero HBM bytes.
VIEW_ONLY_OPS = frozenset({
    "_unsafe_view",
    "alias",
    "as_strided",
    "as_strided_",
    "detach",
    "detach_",
    "expand",
    "permute",
    "reshape",
    "select",
    "slice",
    "split",
    "split_with_sizes",
    "squeeze",
    "t",
    "transpose",
    "unbind",
    "unsqueeze",
    "view",
    "view_as",
})

# Operators that propagate parameter storage provenance to their outputs without doing a matmul/conv.
PROVENANCE_PROPAGATE_OPS = VIEW_ONLY_OPS | frozenset({
    "_to_copy",
    "cat",
    "chunk",
    "clone",
    "contiguous",
    "copy_",
    "narrow",
    "stack",
})

# Single-table elementwise transforms (e.g. `(raw_table * scale)[idx]`) that still preserve table identity.
SCALAR_PROVENANCE_OPS = frozenset({
    "abs",
    "add",
    "add_",
    "clamp",
    "clamp_max",
    "clamp_min",
    "div",
    "div_",
    "elu",
    "mul",
    "mul_",
    "neg",
    "pow",
    "relu",
    "rsqrt",
    "rsub",
    "sigmoid",
    "sign",
    "silu",
    "softplus",
    "sqrt",
    "sub",
    "sub_",
    "tanh",
})

# Operators representing irreducible HBM boundaries under ideal kernel fusion.
HBM_BOUNDARY_OPS = frozenset({
    "mm",
    "addmm",
    "bmm",
    "baddbmm",
    "_scaled_mm",
    "convolution",
    "convolution_backward",
    "embedding",
    "embedding_bag",
    "_embedding_bag",
    "embedding_dense_backward",
    "index_select",
    "index",
    "gather",
    "take",
    "scatter_add",
    "scatter_add_",
    "native_attention",
    "indexed_attention",
})


def _canonical_bytes(t: torch.Tensor) -> int:
    """Algorithmic HBM bytes for `t` under the protocol's canonical BF16 fwd/bwd dtype."""
    if t.is_floating_point():
        return 2 * t.numel()
    return t.numel() * t.element_size()


def _uses_python_scan(config) -> bool:
    """Whether `config` executes an unchunked Python token-by-token recurrence loop."""
    if config.backend in CHUNK_BACKENDS:
        return False
    if config.method in LINEAR:
        return True
    if config.method in HYBRID:
        return any(m in LINEAR for m in config.layer_mixers)
    return False


def _budget_probe_len(config) -> int:
    """Shortest valid sequence length that exercises every layer, chunk, sparse block, and lookup."""
    if _uses_python_scan(config):
        return min(config.sequence_len, 16)
    if config.backend in CHUNK_BACKENDS:
        return min(config.sequence_len, CHUNK_BACKENDS[config.backend])
    if getattr(config, "has_sparse", False):
        return min(config.sequence_len, max(config.block_size, config.reference_chunk, 128))
    return min(config.sequence_len, 32)


def _stage_step(config, stage: str) -> int:
    if config.method in PLUGIN_METHODS:
        return stage_start(config, stage)
    if stage == "burnin":
        return 0
    if stage == "gate_only":
        return Protocol().steps - config.ouro_gate_steps
    return config.burnin_steps + 1


class _AttentionBytesHook(torch.autograd.Function):
    """Records FlashAttention-style HBM traffic for forward and backward without altering FLOPs."""

    @staticmethod
    def forward(ctx, out, q_numel, k_numel, v_numel, ledger):
        o_numel = out.numel()
        ctx.meta = (q_numel, k_numel, v_numel, o_numel, ledger)
        fwd_bytes = 2 * (q_numel + k_numel + v_numel + o_numel)
        ledger.record_attention_bytes("forward", fwd_bytes)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad_out):
        q_numel, k_numel, v_numel, o_numel, ledger = ctx.meta
        bwd_bytes = 2 * (2 * q_numel + 2 * k_numel + 2 * v_numel + 2 * o_numel)
        ledger.record_attention_bytes("backward", bwd_bytes)
        return grad_out, None, None, None, None


@contextmanager
def roofline_attention_rules(model, ledger, stage):
    """Wraps `compute.attention_rules` to also capture FlashAttention HBM traffic."""
    with attention_rules(model, ledger, stage):
        orig_fa = flash_attention.flash_attn.flash_attn_func
        orig_idx = sparse.indexed_attention

        def wrapped_fa(q, k, v, causal=False, window_size=(-1, -1)):
            out = orig_fa(q, k, v, causal=causal, window_size=window_size)
            return _AttentionBytesHook.apply(out, q.numel(), k.numel(), v.numel(), ledger)

        def wrapped_idx(q, k, v, indices, valid):
            out = orig_idx(q, k, v, indices, valid)
            return _AttentionBytesHook.apply(out, q.numel(), k.numel(), v.numel(), ledger)

        flash_attention.flash_attn.flash_attn_func = wrapped_fa
        sparse.indexed_attention = wrapped_idx
        try:
            yield
        finally:
            flash_attention.flash_attn.flash_attn_func = orig_fa
            sparse.indexed_attention = orig_idx


class RooflineLedger(Ledger):
    """Extends `compute.Ledger` with graph-level lookup tracking and HBM byte accounting."""

    def __init__(self, model, pair_block=None, *, ridge=ROOFLINE_RIDGE_FLOP_PER_BYTE):
        super().__init__(pair_block=pair_block)
        self.ridge = float(ridge)
        # Keep model parameter references alive so untyped_storage ids never recycle.
        self._alive = list(model.parameters()) + list(model.buffers())
        self._param_numel = {}
        self._storage_prov = {}
        for name, param in model.named_parameters():
            self._param_numel[name] = param.numel()
            try:
                sid = id(param.untyped_storage())
                prev = self._storage_prov.get(sid, frozenset())
                self._storage_prov[sid] = prev | frozenset((name,))
            except RuntimeError:
                pass
        self._derived_prov = {}
        self.lookup_param_names = set()

        # Per-phase Roofline accumulators (eager vs fused-boundary) and per-operator (flops, bytes)
        # sums so affine scan extrapolation applies max(F, I*B) AFTER extrapolating F and B to T.
        self.bytes_eager = {"forward": 0, "backward": 0, "optimizer": 0}
        self.bytes_fused = {"forward": 0, "backward": 0, "optimizer": 0}
        self.roofline_eager = {"forward": 0.0, "backward": 0.0, "optimizer": 0.0}
        self.roofline_fused = {"forward": 0.0, "backward": 0.0, "optimizer": 0.0}
        self.op_fb = defaultdict(lambda: [0, 0])  # (phase, op_name, is_boundary) -> [flops, bytes]
        self._pending_op_flops = 0
        self._attn_flops = {"forward": [], "backward": []}
        self._attn_bytes = {"forward": [], "backward": []}

    def _get_prov(self, t: torch.Tensor):
        entry = self._derived_prov.get(id(t))
        if entry is not None:
            ref, names = entry
            if ref() is t:
                return names
        try:
            return self._storage_prov.get(id(t.untyped_storage()), frozenset())
        except RuntimeError:
            return frozenset()

    def _set_prov(self, t: torch.Tensor, names):
        if names:
            try:
                self._derived_prov[id(t)] = (weakref.ref(t), names)
            except TypeError:
                pass

    def add(self, name, count, matrix=0, padded=None):
        super().add(name, count, matrix, padded)
        if name in ("native_attention", "indexed_attention"):
            self._attn_flops[self.phase].append(int(count))
        else:
            self._pending_op_flops += int(count)

    def record_attention_bytes(self, phase: str, nbytes: int):
        self._attn_bytes[phase].append(int(nbytes))

    def _is_integer_lookup(self, name: str, args) -> bool:
        if name not in LOOKUP_OPS or not args:
            return False
        if not isinstance(args[0], torch.Tensor) or not args[0].is_floating_point():
            return False
        if name == "index":
            return len(args) >= 2 and isinstance(args[1], (list, tuple)) and any(
                isinstance(ix, torch.Tensor) for ix in args[1]
            )
        return True

    def _op_bytes(self, name: str, args, ins, outs) -> int:
        if name in VIEW_ONLY_OPS:
            return 0
        if name in LOOKUP_OPS and self.phase == "forward":
            fetched = sum(t.numel() for t in outs if t.is_floating_point())
            idx_bytes = sum(_canonical_bytes(t) for t in ins[1:] if not t.is_floating_point())
            return 4 * fetched + idx_bytes
        if name in ("embedding_dense_backward", "scatter_add", "scatter_add_"):
            return 6 * args[0].numel()
        return sum(_canonical_bytes(t) for t in ins) + sum(_canonical_bytes(t) for t in outs)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name.split("::")[-1]
        self._pending_op_flops = 0
        result = super().__torch_dispatch__(func, types, args, kwargs)
        if name == "_local_scalar_dense":
            return result

        ins = list(tensors(args))
        outs = list(tensors(result))

        if self.phase == "forward":
            if name in PROVENANCE_PROPAGATE_OPS:
                union = frozenset().union(*(self._get_prov(t) for t in ins if t.is_floating_point()))
                if union:
                    for out in outs:
                        if out.is_floating_point():
                            self._set_prov(out, union)
            elif name in SCALAR_PROVENANCE_OPS:
                float_ins = [t for t in ins if t.is_floating_point()]
                non_scalar = [t for t in float_ins if t.ndim >= 2]
                if len(non_scalar) == 1:
                    prov = self._get_prov(non_scalar[0])
                    if prov:
                        for out in outs:
                            if out.is_floating_point() and out.numel() == non_scalar[0].numel():
                                self._set_prov(out, prov)
            if self._is_integer_lookup(name, args):
                prov = self._get_prov(args[0])
                if prov:
                    self.lookup_param_names.update(prov)

        if self.phase in ("forward", "backward"):
            flops = self._pending_op_flops
            nbytes = self._op_bytes(name, args, ins, outs)
            is_boundary = name in HBM_BOUNDARY_OPS
            bucket = self.op_fb[(self.phase, name, is_boundary)]
            bucket[0] += flops
            bucket[1] += nbytes
            self.bytes_eager[self.phase] += nbytes
            self.roofline_eager[self.phase] += max(float(flops), self.ridge * nbytes)
            if is_boundary:
                self.bytes_fused[self.phase] += nbytes
                self.roofline_fused[self.phase] += max(float(flops), self.ridge * nbytes)
            else:
                self.roofline_fused[self.phase] += float(flops)
        return result

    def finalize_attention_roofline(self):
        """Fold recorded FlashAttention calls into eager, fused, and per-op Roofline totals."""
        for phase in ("forward", "backward"):
            for flops, nbytes in zip(self._attn_flops[phase], self._attn_bytes[phase]):
                bucket = self.op_fb[(phase, "attention", True)]
                bucket[0] += flops
                bucket[1] += nbytes
                self.bytes_eager[phase] += nbytes
                self.bytes_fused[phase] += nbytes
                cost = max(float(flops), self.ridge * nbytes)
                self.roofline_eager[phase] += cost
                self.roofline_fused[phase] += cost


def _collect_parameter_budget(model, lookup_names, policy: DenseCapPolicy):
    groups = parameter_groups(model)
    adamw_params = sum(p.numel() for g in groups if g["kind"] == "adamw" for p in g["params"])
    muon_params = sum(p.numel() for g in groups if g["kind"] == "muon" for p in g["params"])
    total_params = sum(p.numel() for p in model.parameters())
    frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    frozen_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if not p.requires_grad)
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    name_to_numel = {n: p.numel() for n, p in model.named_parameters()}
    sorted_lookup = sorted(lookup_names)
    lookup_params = sum(name_to_numel[n] for n in sorted_lookup if n in name_to_numel)
    state_bytes = (
        policy.adamw_state_bytes_per_param * adamw_params
        + policy.muon_state_bytes_per_param * muon_params
        + frozen_bytes
        + buffer_bytes
    )
    compute_params = int(total_params - lookup_params)
    return dict(
        total_params=int(total_params),
        lookup_params=int(lookup_params),
        compute_params=compute_params,
        lookup_param_names=sorted_lookup,
        adamw_params=int(adamw_params),
        muon_params=int(muon_params),
        frozen_params=int(frozen_params),
        buffer_bytes=int(buffer_bytes),
        state_bytes=int(state_bytes),
    )


def proof_matrix_flops_per_token(proof):
    """Stage-weighted forward+backward matrix FLOPs per token from an audited Dense cost proof."""
    if not proof or not proof.get("stages"):
        return None
    p = Protocol()
    total_matrix = 0
    total_steps = 0
    for stage in proof["stages"]:
        steps = int(stage.get("optimizer_steps", 0))
        cost = stage.get("cost") or {}
        ops = cost.get("operators")
        if ops:
            mat = sum(int(v.get("matrix", 0)) for k, v in ops.items() if not k.startswith("optimizer/"))
        elif "matrix_total" in cost:
            mat = int(cost["matrix_total"])
        else:
            return None
        total_matrix += steps * mat
        total_steps += steps
    if total_steps <= 0:
        return None
    return total_matrix / (total_steps * p.global_batch_tokens)


class _LookupOnlyTracker(TorchDispatchMode):
    """Minimal storage-provenance tracker for fast (<2s) preflight lookup-cap checks."""

    def __init__(self, model):
        super().__init__()
        self._alive = list(model.parameters()) + list(model.buffers())
        self._storage_prov = {}
        for name, param in model.named_parameters():
            try:
                sid = id(param.untyped_storage())
                self._storage_prov[sid] = self._storage_prov.get(sid, frozenset()) | frozenset((name,))
            except RuntimeError:
                pass
        self._derived_prov = {}
        self.lookup_param_names = set()

    def add(self, name, count, matrix=0, padded=None):
        pass

    def record_attention_bytes(self, phase: str, nbytes: int):
        pass

    def _get_prov(self, t: torch.Tensor):
        entry = self._derived_prov.get(id(t))
        if entry is not None:
            ref, names = entry
            if ref() is t:
                return names
        try:
            return self._storage_prov.get(id(t.untyped_storage()), frozenset())
        except RuntimeError:
            return frozenset()

    def _set_prov(self, t: torch.Tensor, names):
        if names:
            try:
                self._derived_prov[id(t)] = (weakref.ref(t), names)
            except TypeError:
                pass

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name.split("::")[-1]
        if name == "_local_scalar_dense":
            return 0
        result = func(*args, **kwargs)
        if name in PROVENANCE_PROPAGATE_OPS:
            ins = [t for t in tensors(args) if t.is_floating_point()]
            union = frozenset().union(*(self._get_prov(t) for t in ins))
            if union:
                for out in tensors(result):
                    if out.is_floating_point():
                        self._set_prov(out, union)
        elif name in SCALAR_PROVENANCE_OPS:
            non_scalar = [t for t in tensors(args) if t.is_floating_point() and t.ndim >= 2]
            if len(non_scalar) == 1:
                prov = self._get_prov(non_scalar[0])
                if prov:
                    for out in tensors(result):
                        if out.is_floating_point() and out.numel() == non_scalar[0].numel():
                            self._set_prov(out, prov)
        if name in LOOKUP_OPS and args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
            if name != "index" or (len(args) >= 2 and isinstance(args[1], (list, tuple)) and any(
                isinstance(ix, torch.Tensor) for ix in args[1]
            )):
                prov = self._get_prov(args[0])
                if prov:
                    self.lookup_param_names.update(prov)
        return result


def audit_parameter_budget(config, *, stage="joint", policy=DenseCapPolicy()):
    """Fast CPU-only FakeTensor forward audit of total, lookup, buffer, and persistent state caps."""
    t = _budget_probe_len(config)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(config, "cpu")
        model.set_training_stage(_stage_step(config, stage))
        if config.method == "huginn":
            model.accounting_depth = 1
        tracker = _LookupOnlyTracker(model)
        x = torch.zeros((1, t), dtype=torch.long)
        with attention_rules(model, tracker, stage), tracker:
            model(x, x)
        return _collect_parameter_budget(model, tracker.lookup_param_names, policy)


def _run_roofline_pass(config, *, batch, sequence_len, stage, depth, policy, run_optimizer=True):
    pair = CHUNK_BACKENDS.get(config.backend)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = build_model(config, "cpu")
        model.set_training_stage(_stage_step(config, stage))
        if config.method == "huginn":
            model.accounting_depth = depth if depth is not None else int(round(config.huginn_mean))
        ledger = RooflineLedger(model, pair_block=pair)
        x = torch.zeros((batch, sequence_len), dtype=torch.long)
        with roofline_attention_rules(model, ledger, stage), ledger:
            loss = model(x, x)
            ledger.phase = "backward"
            loss.backward()
        ledger.finalize_attention_roofline()
        if run_optimizer:
            count_optimizer(model, ledger)
        budget = _collect_parameter_budget(model, ledger.lookup_param_names, policy)
        report = ledger.report()
        mat_fwd_bwd = sum(int(v.get("matrix", 0)) for k, v in report["operators"].items() if not k.startswith("optimizer/"))
        return dict(
            budget=budget,
            phases=report["phases"],
            matrix_fwd_bwd=mat_fwd_bwd,
            bytes_eager=dict(ledger.bytes_eager),
            bytes_fused=dict(ledger.bytes_fused),
            roofline_eager=dict(ledger.roofline_eager),
            roofline_fused=dict(ledger.roofline_fused),
            op_fb={k: tuple(v) for k, v in ledger.op_fb.items()},
        )


def audit_roofline(
    config,
    *,
    batch=REFERENCE_MICRO_BATCH,
    sequence_len=None,
    stage="joint",
    depth=None,
    policy=DenseCapPolicy(),
):
    """Full 3D Roofline (Compute + HBM Bandwidth + HBM Capacity) audit scaled to 1 logical update."""
    p = Protocol()
    target_t = sequence_len or config.sequence_len
    ridge = ROOFLINE_RIDGE_FLOP_PER_BYTE
    if _uses_python_scan(config) and sequence_len is None:
        # Extrapolate affine (FLOPs, Bytes) per operator to target_t FIRST, then apply max(F, I*B)
        # so the convex Roofline bound always satisfies roofline_eager >= roofline_fused >= flops.
        r16 = _run_roofline_pass(config, batch=batch, sequence_len=16, stage=stage, depth=depth, policy=policy, run_optimizer=False)
        r32 = _run_roofline_pass(config, batch=batch, sequence_len=32, stage=stage, depth=depth, policy=policy, run_optimizer=True)
        budget = r32["budget"]
        scale_t = (target_t - 16) / 16.0
        all_keys = set(r16["op_fb"]) | set(r32["op_fb"])
        fwd_bwd_flops = 0.0
        bytes_eager_mb = 0.0
        bytes_fused_mb = 0.0
        roof_eager_mb = 0.0
        roof_fused_mb = 0.0
        for key in all_keys:
            _, _, is_boundary = key
            f16, b16 = r16["op_fb"].get(key, (0, 0))
            f32, b32 = r32["op_fb"].get(key, (0, 0))
            f_t = max(0.0, f16 + (f32 - f16) * scale_t)
            b_t = max(0.0, b16 + (b32 - b16) * scale_t)
            fwd_bwd_flops += f_t
            bytes_eager_mb += b_t
            roof_eager_mb += max(f_t, ridge * b_t)
            if is_boundary:
                bytes_fused_mb += b_t
                roof_fused_mb += max(f_t, ridge * b_t)
            else:
                roof_fused_mb += f_t
        mat_fwd_bwd_mb = max(0.0, r16["matrix_fwd_bwd"] + (r32["matrix_fwd_bwd"] - r16["matrix_fwd_bwd"]) * scale_t)
        opt_flops = float(r32["phases"]["optimizer"])
    else:
        r = _run_roofline_pass(config, batch=batch, sequence_len=target_t, stage=stage, depth=depth, policy=policy, run_optimizer=True)
        budget = r["budget"]
        fwd_bwd_flops = float(r["phases"]["forward"] + r["phases"]["backward"])
        mat_fwd_bwd_mb = float(r["matrix_fwd_bwd"])
        bytes_eager_mb = float(r["bytes_eager"]["forward"] + r["bytes_eager"]["backward"])
        bytes_fused_mb = float(r["bytes_fused"]["forward"] + r["bytes_fused"]["backward"])
        roof_eager_mb = float(r["roofline_eager"]["forward"] + r["roofline_eager"]["backward"])
        roof_fused_mb = float(r["roofline_fused"]["forward"] + r["roofline_fused"]["backward"])
        opt_flops = float(r["phases"]["optimizer"])

    micro_tokens = batch * target_t
    step_scale = p.global_batch_tokens / micro_tokens

    # Full-table optimizer scan bytes (explicitly no sparse-update billing exemption).
    opt_bytes = (
        policy.adamw_step_traffic_bytes_per_param * budget["adamw_params"]
        + policy.muon_step_traffic_bytes_per_param * budget["muon_params"]
    )
    opt_roofline = max(opt_flops, ridge * opt_bytes)

    step_flops = fwd_bwd_flops * step_scale + opt_flops
    step_bytes_eager = bytes_eager_mb * step_scale + opt_bytes
    step_bytes_fused = bytes_fused_mb * step_scale + opt_bytes
    step_roof_eager = roof_eager_mb * step_scale + opt_roofline
    step_roof_fused = roof_fused_mb * step_scale + opt_roofline

    cap_mult = max(1.0, budget["state_bytes"] / policy.max_state_bytes)
    roof_eager_tok = step_roof_eager / p.global_batch_tokens
    roof_fused_tok = step_roof_fused / p.global_batch_tokens
    eff_3d_tok = cap_mult * roof_fused_tok

    mat_flops_tok = (mat_fwd_bwd_mb * step_scale) / p.global_batch_tokens
    rho_compute = mat_flops_tok / max(budget["compute_params"], 1)
    findings = evaluate_cap_policy(config.method, budget, policy, matrix_flops_per_token=mat_flops_tok)
    return dict(
        method=config.method,
        admission_policy=policy.version,
        policy_status=policy_status(config.method, policy=policy),
        policy_passed=not findings,
        policy_findings=findings,
        parameter_budget=budget,
        compute_density=rho_compute,
        roofline=dict(
            version=ROOFLINE_VERSION,
            reference_micro_batch=batch,
            ridge_flop_per_byte=ridge,
            flops_per_token=step_flops / p.global_batch_tokens,
            matrix_flops_per_token=mat_flops_tok,
            bytes_moved_per_step_eager=int(round(step_bytes_eager)),
            bytes_moved_per_step_fused=int(round(step_bytes_fused)),
            roofline_eager_flops_per_token=roof_eager_tok,
            roofline_fused_flops_per_token=roof_fused_tok,
            capacity_multiplier=cap_mult,
            effective_3d_roofline_flops_per_token=eff_3d_tok,
        ),
    )


class ControlFlowAuditMode(TorchDispatchMode):
    """Lightweight runtime dispatch counter to detect data-dependent compute branches."""

    def __init__(self):
        super().__init__()
        self.matrix_flops = 0
        self.conv_flops = 0
        self.lookup_calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name.split("::")[-1]
        result = func(*args, **kwargs)
        if name in ("mm", "bmm", "addmm", "baddbmm", "_scaled_mm"):
            a, b = args[-2:] if name in ("mm", "bmm") else args[1:3] if name in ("addmm", "baddbmm") else args[:2]
            if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.ndim >= 2 and b.ndim >= 2:
                self.matrix_flops += 2 * math.prod(a.shape[:-2]) * a.shape[-2] * a.shape[-1] * b.shape[-1]
        elif name == "convolution":
            weight = args[1]
            if isinstance(result, torch.Tensor) and isinstance(weight, torch.Tensor):
                self.conv_flops += 2 * result.numel() * math.prod(weight.shape[1:])
        elif name in LOOKUP_OPS and args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point():
            if name != "index" or (len(args) >= 2 and isinstance(args[1], (list, tuple)) and any(
                isinstance(ix, torch.Tensor) for ix in args[1]
            )):
                self.lookup_calls += 1
        return result


def verify_control_flow_parity(model, x, y, config, *, policy=DenseCapPolicy()):
    """Verify real-token forward compute matches zero-token static-audit compute within tolerance."""
    if config.method in DYNAMIC_CONTROL_FLOW_METHODS:
        return dict(skipped=True, reason="dynamic_control_flow_method")

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
    routing_rng = model.routing_rng_state() if hasattr(model, "routing_rng_state") else None
    was_training = model.training
    saved_lm = getattr(model, "last_lm_loss", None)
    saved_aux = getattr(model, "last_aux_loss", None)

    def restore():
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, x.device)
        if routing_rng is not None:
            model.restore_routing_rng(routing_rng)
        model.train(was_training)
        if hasattr(model, "last_lm_loss"):
            model.last_lm_loss = saved_lm
        if hasattr(model, "last_aux_loss"):
            model.last_aux_loss = saved_aux

    try:
        with torch.no_grad():
            zero_mode = ControlFlowAuditMode()
            with zero_mode:
                model(torch.zeros_like(x), torch.zeros_like(y))
            restore()
            real_mode = ControlFlowAuditMode()
            with real_mode:
                model(x, y)
    finally:
        restore()

    zero_total = zero_mode.matrix_flops + zero_mode.conv_flops
    real_total = real_mode.matrix_flops + real_mode.conv_flops
    rel_diff = abs(real_total - zero_total) / max(zero_total, 1)
    if rel_diff > policy.control_flow_tolerance:
        raise RuntimeError(
            f"data-dependent control-flow mismatch for {config.method}: real batch executed "
            f"{real_total:,} forward matrix+conv FLOPs vs {zero_total:,} on zero tokens "
            f"({rel_diff:+.2%} > {policy.control_flow_tolerance:.0%} tolerance)"
        )
    if real_mode.lookup_calls != zero_mode.lookup_calls:
        raise RuntimeError(
            f"data-dependent lookup count mismatch for {config.method}: real batch executed "
            f"{real_mode.lookup_calls} lookup ops vs {zero_mode.lookup_calls} on zero tokens"
        )
    return dict(
        skipped=False,
        zero_flops=zero_total,
        real_flops=real_total,
        relative_diff=rel_diff,
        lookup_calls=real_mode.lookup_calls,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["dense", "dense_full"])
    parser.add_argument("--all", action="store_true", help="audit all registered Dense methods")
    parser.add_argument("--budget-only", action="store_true", help="run fast parameter/lookup cap audit only")
    parser.add_argument("--check", action="store_true", help="exit non-zero if any non-legacy method fails caps")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)
    targets = list(METHODS) if args.all else args.methods
    policy = DenseCapPolicy()
    rows, failed = [], []
    for method in targets:
        cfg = load_config(config_path(method))
        if args.budget_only:
            budget = audit_parameter_budget(cfg, policy=policy)
            cal = json.loads(config_path(method).read_text()).get("calibration", {})
            proof_rel = cal.get("cost_record")
            proof_doc = json.loads((config_path(method).parent / proof_rel).read_text()) if proof_rel else None
            mat_tok = proof_matrix_flops_per_token(proof_doc)
            findings = evaluate_cap_policy(method, budget, policy, matrix_flops_per_token=mat_tok)
            row = dict(
                method=method,
                policy_status=policy_status(method, policy=policy),
                policy_passed=not findings,
                policy_findings=findings,
                parameter_budget=budget,
            )
        else:
            row = audit_roofline(cfg, policy=policy)
        rows.append(row)
        if not row["policy_passed"]:
            failed.append(method)
        if not args.json:
            b = row["parameter_budget"]
            status = "PASS" if row["policy_passed"] else "FAIL"
            tag = row["policy_status"]
            extra = ""
            if "roofline" in row:
                rf = row["roofline"]
                extra = (
                    f" | flops={rf['flops_per_token']/1e9:5.3f}G"
                    f" | roof_fused={rf['roofline_fused_flops_per_token']/1e9:6.3f}G"
                    f" | eff3D={rf['effective_3d_roofline_flops_per_token']/1e9:6.3f}G"
                    f" (K={rf['capacity_multiplier']:.2f}x)"
                )
            print(
                f"{method:24s} | {status:4s} ({tag:14s}) | "
                f"tot={b['total_params']/1e6:7.1f}M | lookup={b['lookup_params']/1e6:6.1f}M | "
                f"state={b['state_bytes']/1024**3:5.2f}G{extra}",
                flush=True,
            )
    if args.json:
        print(json.dumps(rows, indent=2), flush=True)
    if args.check and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
