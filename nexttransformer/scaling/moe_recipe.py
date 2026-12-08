"""Architecture and native-cost estimates for the 2K scaling expert families.

Three T3 families share one feed-forward recipe and differ in attention and weight
sharing: Vanilla MoE, Hybrid (KDA-DSA) and Looped. Routing coefficients are pilot
settings, not a registered long-training recipe. This module does not import Megatron
and can describe every T3 cell on CPU.
"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path

TESTED_MCORE_COMMIT = "b6d7b650df555987a618ec440654306b9c8539a8"
# The feed-forward keys the three expert families hold in common. Each family carries its
# own attention and structure keys alongside these, which the guard below ignores.
SHARED_FFN_RECIPE = dict(firstLayerDense=True, ffn="ReLU²", routedExperts=256,
                         selectedExperts=8, sharedExperts=1, expertWidthDivisor=4)
# Families whose attention is the native full causal MHA this adapter builds.
FULL_ATTENTION = ("moe", "looped")
EXPERT_FAMILIES = (*FULL_ATTENTION, "kda-dsa")
ATTENTION_NOTE = {"moe": "native full causal MHA; no VE",
                  "looped": "native full causal MHA, tied recurrent blocks; no VE",
                  "kda-dsa": "three KDA mixers then one DSA mixer; no VE"}


@dataclass(frozen=True)
class MoERecipe:
    layers: int
    width: int
    heads: int
    vocab_size: int = 32768
    sequence_len: int = 2048
    routed_experts: int = 256
    top_k: int = 8
    expert_width: int | None = None
    seed: int = 42
    global_batch_tokens: int = 1048576
    training_flops: int = 10**20
    cell_id: str = ""
    aux_loss_coeff: float = 0.01
    z_loss_coeff: float = 0.001
    router_init_std: float = 0.02
    family: str = "moe"
    # Layers holding their own weights. Looped stores its core once and executes it on each pass,
    # so it has fewer unique layers than the executed depth that sets its cost.
    unique_layers: int | None = None
    loops: int = 1
    pre_layers: int | None = None
    core_layers: int | None = None
    post_layers: int | None = None
    core_residual_scale: float = 1.0
    core_input: str = "embedding"
    decay_reference_parameters: int | None = None

    def __post_init__(self):
        if self.expert_width is None:
            object.__setattr__(self, "expert_width", self.width // 4)
        if self.unique_layers is None:
            object.__setattr__(self, "unique_layers", self.layers)
        if self.family not in EXPERT_FAMILIES:
            raise ValueError(f"not a T3 expert family: {self.family}")
        if not 2 <= self.unique_layers <= self.layers or self.loops < 1:
            raise ValueError("unique layers must be between two and the executed depth")
        if min(self.layers, self.width, self.heads, self.vocab_size, self.sequence_len,
               self.routed_experts, self.expert_width, self.global_batch_tokens, self.training_flops) <= 0:
            raise ValueError("model dimensions and budgets must be positive")
        if self.layers < 2 or self.width < 24 or self.width % self.heads or self.width % 4:
            raise ValueError("MoE needs >=2 layers, width>=24 divisible by heads and four")
        if (self.width // self.heads) % 2 or self.expert_width != self.width // 4:
            raise ValueError("even head dimension and two-matrix d/4 experts are required")
        if not 1 <= self.top_k <= self.routed_experts:
            raise ValueError("top-k must fit the expert count")
        if self.global_batch_tokens % self.sequence_len:
            raise ValueError("batch must contain whole sequences")
        if not all(math.isfinite(x) and x >= 0 for x in (self.aux_loss_coeff, self.z_loss_coeff)):
            raise ValueError("routing loss coefficients must be finite and nonnegative")
        if not math.isfinite(self.router_init_std) or self.router_init_std <= 0:
            raise ValueError("router initialization standard deviation must be positive")
        if not math.isfinite(self.core_residual_scale) or not 0.0 < self.core_residual_scale <= 1.0:
            raise ValueError("core_residual_scale must lie in (0, 1]")
        if self.decay_reference_parameters is not None and (
                self.family != "looped" or self.decay_reference_parameters <= 0):
            raise ValueError("a Looped decay reference must be a positive parameter count")
        if self.core_input not in ("embedding", "prelude"):
            raise ValueError("unknown recurrent input source")
        if self.core_input == "prelude" and (self.family != "looped" or self.loops < 2):
            raise ValueError("prelude writes require a recurrent core")
        if self.loops > 1:
            parts = (self.pre_layers, self.core_layers, self.post_layers)
            if any(p is None or p <= 0 for p in parts):
                raise ValueError("Looped recipes require positive pre_layers, core_layers and post_layers")
            if self.pre_layers + self.core_layers + self.post_layers != self.unique_layers:
                raise ValueError("pre_layers + core_layers + post_layers must equal unique_layers")
            if self.pre_layers + self.loops * self.core_layers + self.post_layers != self.layers:
                raise ValueError("pre_layers + loops * core_layers + post_layers must equal executed layers")

    @property
    def architecture(self):
        return self.family

    def block_active(self):
        """Parameters a token activates across the executed depth, for the cost estimate.

        Looped charges its core on every pass, so this counts executed layers for all
        full-attention families. Hybrid's mixers are not MHA and need their own proof.
        """
        if self.family not in FULL_ATTENTION:
            raise ValueError(f"{self.family} attention needs its own cost proof; see the T3 manifest")
        d, e = self.width, self.routed_experts
        expert = 2 * d * self.expert_width
        return (4 * self.layers * d * d + 8 * d * d + (self.layers - 1) * (self.top_k + 1) * expert
                + (self.layers - 1) * d * e)

    def describes_capacity(self):
        """Whether these parameter counts describe the family: a flat stack of MHA layers."""
        return self.family in FULL_ATTENTION and self.unique_layers == self.layers

    def weight_counts(self):
        """Stored parameter counts for any full-attention expert family (MoE or Looped)."""
        if self.family not in FULL_ATTENTION:
            raise ValueError(f"{self.family} capacity needs its own accounting; see the T3 manifest")
        u, d, e, h = self.unique_layers, self.width, self.routed_experts, self.expert_width
        attention = 4 * u * d * d
        first_ffn = 8 * d * d
        expert = 2 * d * h
        routers = (u - 1) * d * e
        total = attention + first_ffn + (u - 1) * (e + 1) * expert + routers
        active_unique = attention + first_ffn + (u - 1) * (self.top_k + 1) * expert + routers
        small = 2 * u + 26
        io = 2 * d * math.ceil(self.vocab_size / 64) * 64
        return dict(block_total=total, block_active=self.block_active(),
                    block_active_unique=active_unique, block_active_executed=self.block_active(),
                    embedding_and_head=io, native_small_parameters=small, model_total=total + io + small)

    def counts(self):
        if not self.describes_capacity():
            raise ValueError(f"{self.family} capacity needs its own accounting; see the T3 manifest")
        wc = self.weight_counts()
        return dict(block_total=wc["block_total"], block_active=wc["block_active"],
                    embedding_and_head=wc["embedding_and_head"],
                    native_small_parameters=wc["native_small_parameters"], model_total=wc["model_total"])

    def estimate(self):
        # Native main-term convention; elementwise/auxiliary and engineering costs still
        # need the same operator-level cost proof as the other scaling families.
        if self.family not in FULL_ATTENTION:
            return dict(flops_per_token_main_term=None, estimated_updates=None,
                        estimated_tokens=None, cost_proof_complete=False)
        d, s = self.width, self.sequence_len
        flops = 6 * self.block_active() + 12 * s * d * self.layers + 6 * d * self.vocab_size
        updates = round(self.training_flops / (flops * self.global_batch_tokens))
        return dict(flops_per_token_main_term=flops, estimated_updates=updates,
                    estimated_tokens=updates * self.global_batch_tokens, cost_proof_complete=False)

    def manifest(self):
        counts = self.counts() if self.describes_capacity() else None
        return dict(protocol="nextt-scale-2k-v1", recipe=asdict(self), counts=counts,
                    estimate=self.estimate(), attention=(f"native full causal MHA, shared core executed {self.loops} times; no VE"
                              if self.family == "looped" else ATTENTION_NOTE[self.family]),
                    ffn="first dense 4d; then routed top-k plus one shared d/4; ReLU squared",
                    optimizer="native Muon + AdamW; AdamW router; unsharded states in initial adapter",
                    routing_status="pilot coefficients; not frozen for formal training",
                    tested_megatron_commit=TESTED_MCORE_COMMIT, gpu_validated=False,
                    formal_training_ready=False)

    def debug(self, *, routed_experts=8, top_k=2):
        # One block per role, so Looped debugs as a prelude, one recurrent layer for the configured number of passes and a coda.
        if self.loops > 1:
            shape = dict(layers=2 + self.loops, unique_layers=3, pre_layers=1, core_layers=1, post_layers=1)
        else:
            shape = dict(layers=3, unique_layers=3, pre_layers=None, core_layers=None, post_layers=None)
        return replace(self, **shape, width=32, heads=2, vocab_size=64, sequence_len=8,
                       routed_experts=routed_experts, top_k=top_k, expert_width=8,
                       global_batch_tokens=32, cell_id=self.cell_id + "-cpu-debug")


T3_MANIFEST = Path(__file__).resolve().parents[2] / "configs/scaling/t3.json"
T4_MANIFEST = Path(__file__).resolve().parents[2] / "configs/scaling/t4.json"


def manifest_for_cell(cell_id):
    return T4_MANIFEST if "-T4-" in str(cell_id) else T3_MANIFEST


def load_t3_recipe(cell_id="moe-T3-L20", path=None):
    path = Path(path) if path else manifest_for_cell(cell_id)
    data = json.loads(path.read_text())
    cell = next((c for c in data["cells"] if c["id"] == cell_id and c["family"] in EXPERT_FAMILIES), None)
    if cell is None:
        raise ValueError(f"unknown T3/T4 expert cell: {cell_id}")
    rule = next(f["recipe"] for f in data["families"] if f["id"] == cell["family"])
    # Only the shared feed-forward keys are checked. A family may change its attention or
    # structure without review here; changing what the three hold in common may not.
    if ({k: v for k, v in rule.items() if k in SHARED_FFN_RECIPE} != SHARED_FFN_RECIPE
            or data["valueEmbeddings"] or data["protocol"] != "nextt-scale-2k-v1"):
        raise ValueError("the shared scaling expert recipe changed; review the adapter before using it")
    loops = rule.get("loops", 1)
    unique = cell["preLayers"] + cell["coreLayers"] + cell["postLayers"] if loops > 1 else cell["layers"]
    return MoERecipe(layers=cell["layers"], width=cell["width"], heads=cell["heads"],
                     vocab_size=data["vocabSize"], sequence_len=data["sequenceLength"],
                     seed=data["seed"], global_batch_tokens=data["globalBatchTokens"],
                     training_flops=data["trainingFlops"], expert_width=cell["expertWidth"], cell_id=cell_id,
                     family=cell["family"], unique_layers=unique, loops=loops,
                     pre_layers=cell.get("preLayers"), core_layers=cell.get("coreLayers"),
                     post_layers=cell.get("postLayers"),
                     core_residual_scale=float(rule.get("coreResidualScale", 1.0)),
                     core_input=rule.get("coreInput", "embedding"))


def load_moe_config(path):
    from nexttransformer.scaling.config import ScalingTrainConfig
    raw = json.loads(Path(path).read_text())
    if set(raw) != {"model", "train"}:
        raise ValueError("configuration requires model and train sections")
    m = dict(raw["model"])
    if m.pop("value_embeddings", False) is not False:
        raise ValueError("2K scaling expert families require value_embeddings=false")
    if m.pop("window_pattern", "L") != "L":
        raise ValueError("2K scaling expert families require window_pattern=L")
    if m.pop("shared_experts", 1) != 1 or m.pop("first_layer_dense", True) is not True:
        raise ValueError("2K scaling expert families require 1 shared expert and dense layer 0")
    mc = MoERecipe(**m)
    tc = ScalingTrainConfig(**raw["train"])
    if tc.seed != mc.seed or tc.global_batch_tokens != mc.global_batch_tokens:
        raise ValueError("model and train seed/global_batch_tokens must match")
    for name in ("global_batch_tokens", "val_tokens", "final_bpb_tokens"):
        if getattr(tc, name) % mc.sequence_len:
            raise ValueError(f"{name} must contain whole sequences")
    return mc, tc


def model_record(mc):
    """Keep legacy embedding-input checkpoint identities and config hashes byte-compatible."""
    record = asdict(mc)
    if mc.decay_reference_parameters is None:
        record.pop("decay_reference_parameters")
    if mc.core_input == "embedding":
        record.pop("core_input")
    return record


def moe_config_hash(mc, tc):
    return hashlib.sha256(json.dumps({"model": model_record(mc), "train": asdict(tc)}, sort_keys=True).encode()).hexdigest()
