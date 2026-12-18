"""Parameter-compute conservation policy and VE/lookup ban for MoE tracks.

Kept outside `moe/{model,optim,plugins,compute,spec}.py` so every existing MoE cost proof
SHA-256 remains valid with zero re-auditing required.

Rules enforced by `moe-conservation-v1`:
    1. Strictly forbid Value Embeddings and any extra lookup tables beyond the single shared
       token embedding `embed.weight` (verified by both static module inspection and FakeTensor
       execution-graph storage provenance tracking).
    2. Cap non-parameter static buffers at 64 MiB (prevents hiding read-only tables in buffers).
    3. Enforce compute-parameter density conservation relative to the track baseline:
           rho_compute = flops_per_token / (total_params - lookup_params) >= rho_base / gamma
       with a relaxed initial expansion factor `gamma = 1.50` (~2.96B on d768, ~7.01B on d1024),
       allowing moderate sparsity exploration and rewarding looped weight reuse (e.g. loopmoe_full)
       while blocking 2x-50x expert-count stuffing and PEER exploits.
    4. Track persistent mixed-precision state bytes (16 B/Adam+AdamH, 12 B/MuonH) and 3D Roofline
       capacity multiplier, plus step-0 real-vs-zero control-flow parity.

CLI usage:
    python -m moe.policy --all --check
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import weakref

import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily
from torch.utils._python_dispatch import TorchDispatchMode

from moe import model as model_lib
from moe.optim import group_of
from moe.spec import CONFIGS, REPO, TRACKS, load_config
from nexttransformer.protocol.policy import (
    ROOFLINE_RIDGE_FLOP_PER_BYTE,
    ROOFLINE_VERSION,
)
from nexttransformer.protocol.roofline import (
    ControlFlowAuditMode,
    LOOKUP_OPS,
    PROVENANCE_PROPAGATE_OPS,
    SCALAR_PROVENANCE_OPS,
    tensors,
)

MOE_POLICY_VERSION = "moe-conservation-v1"
ALLOWED_MOE_LOOKUP_PARAMS = frozenset({"embed.weight"})
ALLOWED_MOE_EMBED_MODULES = frozenset({"embed"})
EVIDENCE = Path(__file__).resolve().parent / "evidence" / "costs"


@dataclass(frozen=True)
class MoEConservationPolicy:
    version: str = MOE_POLICY_VERSION
    max_extra_lookup_params: int = 0             # strictly only `embed.weight` (zero VE, zero Engram)
    max_buffer_bytes: int = 64 * 1024 * 1024     # 64 MiB static buffers
    max_capacity_expansion: float = 1.50         # rho_compute >= rho_base / 1.50 (relaxed MoE exploration)
    max_state_expansion: float = 1.60            # persistent state OOM guardrail vs track baseline
    adam_state_bytes_per_param: int = 16         # embed, head (AdamH), routers, gates, gains
    muonh_state_bytes_per_param: int = 12        # 2-D/3-D attention, shared & routed expert matrices
    adam_step_traffic_bytes_per_param: int = 30  # full-table optimizer scan (no sparse exemption)
    muonh_step_traffic_bytes_per_param: int = 22
    control_flow_tolerance: float = 0.02

    def serialized(self):
        return asdict(self)


class _MoELookupTracker(TorchDispatchMode):
    """Graph-level storage provenance tracker detecting any integer-indexed parameter in MoE forward."""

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

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = func._schema.name.split("::")[-1]
        in_tensors = list(tensors(args))
        is_fake_arg = any(getattr(t, "fake_mode", None) is not None for t in in_tensors)
        if not is_fake_arg and in_tensors:
            # Tiny real CPU metadata tensors (e.g. document start masks/offsets) stay real.
            with unset_fake_temporarily():
                return func(*args, **kwargs)
        if is_fake_arg:
            if name == "_local_scalar_dense":
                return 0
            if name == "bincount":
                minlen = kwargs.get("minlength", args[2] if len(args) > 2 else 1)
                return args[0].new_zeros(max(int(minlen), 1), dtype=torch.long)
            if name == "nonzero":
                src = args[0]
                rows = max(1, min(src.numel(), max(1, src.shape[0] // 2)))
                return src.new_zeros((rows, src.ndim), dtype=torch.long)
        result = func(*args, **kwargs)
        ins = list(tensors(args))
        outs = list(tensors(result))

        if name in PROVENANCE_PROPAGATE_OPS:
            union = frozenset().union(*(self._get_prov(t) for t in ins if t.is_floating_point()))
            if union:
                for out in outs:
                    if out.is_floating_point():
                        self._set_prov(out, union)
        elif name in SCALAR_PROVENANCE_OPS:
            non_scalar = [t for t in ins if t.is_floating_point() and t.ndim >= 2]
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
        return result


@contextmanager
def _moe_fake_forward_rules():
    """Shape-preserving CPU stubs for core MoE routing/attention under FakeTensorMode.

    Replaces only `moe.model.attention`, `moe.model.Experts.forward`, and `moe.model.segments`
    so plugin-defined blocks, mixers, models, and any unauthorized VE/lookup tables execute
    live through `_MoELookupTracker` with zero RAM allocation.
    """
    orig_attn = model_lib.attention
    orig_experts = model_lib.Experts.forward
    orig_segments = model_lib.segments
    orig_masks_init = model_lib.Masks.__init__

    def stub_attn(q, k, v, mask=None):
        return torch.empty_like(q)

    def stub_experts(self, x, index, gates):
        return torch.empty_like(x)

    def stub_segments(idx, sep):
        with unset_fake_temporarily():
            return torch.zeros(tuple(idx.shape), dtype=torch.long)

    def real_masks_init(self, seg, cfg):
        with unset_fake_temporarily():
            orig_masks_init(self, seg, cfg)

    model_lib.attention = stub_attn
    model_lib.Experts.forward = stub_experts
    model_lib.segments = stub_segments
    model_lib.Masks.__init__ = real_masks_init
    try:
        yield
    finally:
        model_lib.attention = orig_attn
        model_lib.Experts.forward = orig_experts
        model_lib.segments = orig_segments
        model_lib.Masks.__init__ = orig_masks_init


def _static_extra_embeddings(model):
    """Any nn.Embedding / nn.EmbeddingBag module other than the shared top-level `embed`."""
    extra = []
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.Embedding, nn.EmbeddingBag)) and name not in ALLOWED_MOE_EMBED_MODULES:
            extra.append(name)
    return sorted(extra)


def _collect_moe_budget(model, lookup_names, extra_embed_modules, policy: MoEConservationPolicy):
    adam_params = 0
    muonh_params = 0
    frozen_params = 0
    frozen_bytes = 0
    name_to_numel = {}
    for name, p in model.named_parameters():
        n = p.numel()
        name_to_numel[name] = n
        if not p.requires_grad:
            frozen_params += n
            frozen_bytes += n * p.element_size()
        elif group_of(name, p) in ("adam", "adamh"):
            adam_params += n
        else:
            muonh_params += n
    total_params = sum(name_to_numel.values())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    # Include both dynamically indexed params and any statically declared extra embedding modules.
    all_lookup = set(lookup_names)
    for mod_name in extra_embed_modules:
        w_name = f"{mod_name}.weight"
        if w_name in name_to_numel:
            all_lookup.add(w_name)
    sorted_lookup = sorted(all_lookup)
    lookup_params = sum(name_to_numel[n] for n in sorted_lookup if n in name_to_numel)
    unexpected_lookup = sorted(n for n in sorted_lookup if n not in ALLOWED_MOE_LOOKUP_PARAMS)
    compute_params = total_params - lookup_params
    state_bytes = (
        policy.adam_state_bytes_per_param * adam_params
        + policy.muonh_state_bytes_per_param * muonh_params
        + frozen_bytes
        + buffer_bytes
    )
    opt_traffic_bytes = (
        policy.adam_step_traffic_bytes_per_param * adam_params
        + policy.muonh_step_traffic_bytes_per_param * muonh_params
    )
    return dict(
        total_params=int(total_params),
        lookup_params=int(lookup_params),
        compute_params=int(compute_params),
        lookup_param_names=sorted_lookup,
        unexpected_lookup_params=unexpected_lookup,
        extra_embed_modules=extra_embed_modules,
        adam_params=int(adam_params),
        muonh_params=int(muonh_params),
        frozen_params=int(frozen_params),
        buffer_bytes=int(buffer_bytes),
        state_bytes=int(state_bytes),
        opt_traffic_bytes=int(opt_traffic_bytes),
    )


def audit_moe_budget(config, *, policy=MoEConservationPolicy(), probe_len=16):
    """Zero-RAM FakeTensor audit of MoE lookup tables, buffers, and persistent state."""
    t = min(config.sequence_len, probe_len)
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = model_lib.build_model(config, "cpu")
        model.eval()
        extra_embeds = _static_extra_embeddings(model)
        tracker = _MoELookupTracker(model)
        b = 1
        x = torch.zeros((b, t), dtype=torch.long)
        with _moe_fake_forward_rules(), tracker:
            try:
                model(x)
            except Exception:
                # Some specialized mixers (e.g. chunk/conv kernels) may need a slightly longer probe.
                if t < min(config.sequence_len, 256):
                    x2 = torch.zeros((b, min(config.sequence_len, 256)), dtype=torch.long)
                    model(x2)
                else:
                    raise
        return _collect_moe_budget(model, tracker.lookup_param_names, extra_embeds, policy)


@lru_cache(maxsize=None)
def baseline_reference(track_name, *, policy=MoEConservationPolicy()):
    """Load the track baseline's frozen FLOPs, compute params, density, and persistent state."""
    base_path = EVIDENCE / track_name / "baseline.json"
    if not base_path.exists():
        raise FileNotFoundError(f"missing MoE baseline cost record: {base_path}")
    doc = json.loads(base_path.read_text())
    p = doc["parameters"]
    embed_p = int(p["embedding"])
    head_p = int(p["head"])
    total_p = int(p["total"])
    compute_p = total_p - embed_p
    flops = float(doc["flops_per_token"])
    # Fast analytic baseline persistent state from the frozen cost record (0ms vs building a second model):
    # embed + head in Adam/AdamH (16B/param), non-embedding matrices in MuonH (12B/param), plus ~4 MiB rotary buffers.
    adam_est = embed_p + head_p
    muonh_est = max(0, total_p - adam_est)
    state_est = (
        policy.adam_state_bytes_per_param * adam_est
        + policy.muonh_state_bytes_per_param * muonh_est
    )
    return dict(
        track=track_name,
        flops_per_token=flops,
        embedding_params=embed_p,
        head_params=head_p,
        total_params=total_p,
        compute_params=compute_p,
        rho_base=flops / max(compute_p, 1),
        state_bytes=int(state_est),
    )


def evaluate_moe_policy(config, budget, *, flops_per_token, baseline_ref, policy=MoEConservationPolicy()):
    """Return MoE conservation findings (empty list means pass)."""
    findings = []
    allowed_lookup = config.vocab_size * config.width + policy.max_extra_lookup_params
    unexpected = budget.get("unexpected_lookup_params", [])
    extra_mods = budget.get("extra_embed_modules", [])
    if unexpected or extra_mods or int(budget["lookup_params"]) > allowed_lookup:
        details = unexpected or extra_mods or [f"lookup_params={budget['lookup_params']:,}"]
        findings.append(
            f"MoE track forbids Value Embeddings and extra lookup tables ({policy.version}); "
            f"allowed lookup <= {allowed_lookup:,} (embed.weight only), found {budget['lookup_params']:,} "
            f"(unexpected: {details})"
        )
    buffer_bytes = int(budget["buffer_bytes"])
    if buffer_bytes > policy.max_buffer_bytes:
        findings.append(
            f"static buffer footprint {buffer_bytes:,} bytes exceeds {policy.version} cap "
            f"{policy.max_buffer_bytes:,} bytes"
        )
    compute_params = int(budget["compute_params"])
    rho = float(flops_per_token) / max(compute_params, 1)
    rho_floor = baseline_ref["rho_base"] / policy.max_capacity_expansion
    if rho < rho_floor:
        max_compute_implied = int(float(flops_per_token) / rho_floor)
        findings.append(
            f"MoE compute-parameter density {rho:.4f} FLOPs/param/token is below {policy.version} floor "
            f"{rho_floor:.4f} (rho_base={baseline_ref['rho_base']:.4f} / {policy.max_capacity_expansion:.2f}x; "
            f"compute_params={compute_params:,} exceeds implied cap ~{max_compute_implied:,})"
        )
    max_state = int(policy.max_state_expansion * baseline_ref["state_bytes"])
    if int(budget["state_bytes"]) > max_state:
        findings.append(
            f"persistent training state {budget['state_bytes'] / 1024**3:.2f} GiB exceeds {policy.version} "
            f"cap {max_state / 1024**3:.2f} GiB ({policy.max_state_expansion:.2f}x track baseline)"
        )
    return findings


def review_moe_policy(config, cost_record, *, policy=MoEConservationPolicy()):
    """Run full MoE conservation + 3D Roofline review for a configured method and cost record."""
    budget = audit_moe_budget(config, policy=policy)
    base_ref = baseline_reference(config.track, policy=policy)
    flops = float(cost_record["flops_per_token"])
    findings = evaluate_moe_policy(config, budget, flops_per_token=flops, baseline_ref=base_ref, policy=policy)
    rho = flops / max(budget["compute_params"], 1)
    cap_budget_bytes = policy.max_capacity_expansion * base_ref["state_bytes"]
    cap_mult = max(1.0, budget["state_bytes"] / cap_budget_bytes)
    track = TRACKS[config.track]
    opt_bw_flops_tok = (ROOFLINE_RIDGE_FLOP_PER_BYTE * budget["opt_traffic_bytes"]) / track.tokens_per_update
    return dict(
        method=config.method,
        track=config.track,
        policy=policy.version,
        passed=not findings,
        findings=findings,
        parameter_budget=budget,
        compute_density=rho,
        baseline_density=base_ref["rho_base"],
        density_ratio=rho / max(base_ref["rho_base"], 1e-12),
        roofline=dict(
            version=ROOFLINE_VERSION,
            ridge_flop_per_byte=ROOFLINE_RIDGE_FLOP_PER_BYTE,
            optimizer_bw_equiv_flops_per_token=opt_bw_flops_tok,
            capacity_multiplier=cap_mult,
        ),
    )


def admit_moe_policy(config, cost_record, *, policy=MoEConservationPolicy()):
    """Fail-closed MoE conservation gate for formal runs and published audits."""
    report = review_moe_policy(config, cost_record, policy=policy)
    if report["findings"]:
        raise ValueError(report["findings"][0])
    return report


def verify_moe_control_flow_parity(model, x, y, config, *, policy=MoEConservationPolicy()):
    """Verify real-token forward compute matches zero-token compute within tolerance (FSDP2-safe)."""
    if hasattr(model, "cumulative_flops"):
        return dict(skipped=True, reason="dynamic_selective_depth_model")

    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(x.device) if x.is_cuda else None
    was_training = model.training
    saved_routers = []
    for m in model.modules():
        if isinstance(m, model_lib.Router):
            saved_routers.append((
                m,
                m.bias.detach().clone(),
                m.beta_sum.detach().clone(),
                m.beta_count.detach().clone(),
                m.load.detach().clone(),
            ))

    def restore():
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, x.device)
        model.train(was_training)
        with torch.no_grad():
            for r, bias, bsum, bcnt, load in saved_routers:
                r.bias.copy_(bias)
                r.beta_sum.copy_(bsum)
                r.beta_count.copy_(bcnt)
                r.load.copy_(load)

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
            f"MoE data-dependent control-flow mismatch for {config.method}: real batch executed "
            f"{real_total:,} forward matrix+conv FLOPs vs {zero_total:,} on zero tokens "
            f"({rel_diff:+.2%} > {policy.control_flow_tolerance:.0%} tolerance)"
        )
    if real_mode.lookup_calls != zero_mode.lookup_calls:
        raise RuntimeError(
            f"MoE data-dependent lookup count mismatch for {config.method}: real batch executed "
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
    parser.add_argument("--track", choices=sorted(TRACKS), help="audit one MoE track")
    parser.add_argument("--all", action="store_true", help="audit all admitted MoE configs across all tracks")
    parser.add_argument("--check", action="store_true", help="exit non-zero on any conservation failure")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args(argv)

    tracks = sorted(TRACKS) if (args.all or not args.track) else [args.track]
    policy = MoEConservationPolicy()
    rows, failed = [], []
    for tr in tracks:
        tdir = CONFIGS / tr
        if not tdir.exists():
            continue
        for cfg_p in sorted(tdir.glob("*.json")):
            cfg, cal = load_config(cfg_p)
            cost_doc = json.loads((REPO / cal["cost_record"]).read_text())
            rep = review_moe_policy(cfg, cost_doc, policy=policy)
            rows.append(rep)
            if not rep["passed"]:
                failed.append(f"{tr}/{cfg.method}")
            if not args.json:
                b = rep["parameter_budget"]
                st = "PASS" if rep["passed"] else "FAIL"
                print(
                    f"{tr:14s} | {cfg.method:16s} | {st:4s} | "
                    f"tot={b['total_params']/1e9:5.3f}B | lkp={b['lookup_params']/1e6:5.1f}M | "
                    f"rho={rep['compute_density']:.4f} ({rep['density_ratio']:.3f}x base) | "
                    f"state={b['state_bytes']/1024**3:5.2f}G",
                    flush=True,
                )
    if args.json:
        print(json.dumps(rows, indent=2), flush=True)
    if args.check and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
