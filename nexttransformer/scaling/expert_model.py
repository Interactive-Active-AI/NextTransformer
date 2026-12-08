"""T3 language models of the three expert families: Vanilla MoE, Hybrid (KDA-DSA) and Looped.

One implementation serves the families that share the T3 feed-forward recipe, so a difference
between them comes from attention or weight sharing and never from two MoE implementations:

- The shell is the one the published Dense T3 cells trained: native token embedding and smear,
  per-layer residual and x0 scalars, backout at half the executed depth, softcapped untied head,
  full causal attention and no value embeddings or VE gates.
- Layer zero keeps the dense 4d ReLU-squared FFN. Every other physical layer uses `RoutedExperts`:
  an FP32 router, top-k followed by softmax over the selected logits, dropless dispatch and one
  ungated shared expert, each expert a two-matrix ReLU-squared FFN of width d/4.
- Hybrid repeats KDA, KDA, KDA, DSA with the project's audited `LinearMixer` and `SparseMixer`.
  DSA trains densely with its indexer loss for the first `burnin_steps` updates, then attends to
  the top-k selected keys.
- Looped stores p prelude, c core and p coda blocks and executes the core twice. The core's
  experts are one set of weights used by both passes; backpropagation runs through both.

Routing loss formulas and expert initialization follow the Megatron-Core adapter in
`megatron_moe.py`, so the three families can share one routing recipe and one initialization.
The coefficients are pilot settings, not a frozen recipe.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

from nanochat.common import COMPUTE_DTYPE
from nexttransformer.models.backbone import GPT, GPTConfig, MLP, Linear, norm
from nexttransformer.models.config import CHUNK_BACKENDS
from nexttransformer.models.linear import CausalDepthwise, LinearMixer
from nexttransformer.models.lm import FlexibleMLP
from nexttransformer.models.sparse import BACKENDS as SPARSE_BACKENDS, SparseMixer
from nexttransformer.scaling.moe_recipe import EXPERT_FAMILIES, load_t3_recipe, manifest_for_cell

MANIFEST = Path(__file__).resolve().parents[2] / "configs/scaling/t3.json"
MIXERS = {"KDA": "kda", "DSA": "dsa"}
# Seed stride between layers in the Megatron-Core adapter's expert initialization.
LAYER_SEED_STRIDE = 100003


@dataclass(frozen=True)
class ExpertArchitecture:
    """Architecture of one T3 expert-family cell; also the configuration KDA/DSA mixers read."""
    family: str
    layers: int                 # executed depth, which sets cost
    width: int
    heads: int
    vocab_size: int = 32768
    sequence_len: int = 2048
    routed_experts: int = 256
    top_k: int = 8
    expert_width: int = 0       # 0 means width // 4
    # Looped shell: p prelude, c core executed `loops` times, p coda.
    pre_layers: int = 0
    core_layers: int = 0
    post_layers: int = 0
    loops: int = 1
    # Hybrid: repeating mixer cycle and its KDA/DSA settings.
    pattern: tuple = ()
    sparse_topk: int = 256
    index_heads: int = 4
    index_dim: int = 128
    index_rope_dim: int = 64
    index_loss_weight: float = 1.
    burnin_steps: int = 512
    gate_rank: int = 16
    conv_size: int = 4
    backend: str = "fla_chunk64"   # KDA training algorithm
    reference_chunk: int = 128     # DSA query chunk of the CPU reference path
    # Pilot routing settings shared with the Megatron-Core adapter.
    aux_loss_coeff: float = .01
    z_loss_coeff: float = .001
    router_init_std: float = .02
    seed: int = 42
    cell_id: str = ""

    def __post_init__(self):
        object.__setattr__(self, "pattern", tuple(self.pattern))
        if not self.expert_width:
            object.__setattr__(self, "expert_width", self.width // 4)
        if self.family not in EXPERT_FAMILIES:
            raise ValueError(f"not a T3 expert family: {self.family}")
        if min(self.layers, self.width, self.heads, self.vocab_size, self.sequence_len, self.routed_experts,
               self.top_k, self.expert_width) <= 0 or self.width % self.heads or self.head_dim % 2:
            raise ValueError("dimensions must be positive with an even head dimension")
        if self.top_k > self.routed_experts:
            raise ValueError("top-k must fit the expert count")
        if self.family == "looped":
            if self.loops < 2 or min(self.pre_layers, self.core_layers, self.post_layers) <= 0 or \
                    self.pre_layers + self.loops * self.core_layers + self.post_layers != self.layers:
                raise ValueError("Looped needs p + loops * c + p executed layers with loops >= 2")
        elif self.loops != 1 or self.pre_layers or self.core_layers or self.post_layers:
            raise ValueError("only Looped reuses layers")
        if self.family == "kda-dsa":
            if not self.pattern or set(self.pattern) - set(MIXERS) or self.layers % len(self.pattern):
                raise ValueError("Hybrid repeats a KDA/DSA pattern a whole number of times")
            if self.backend not in ("reference", *CHUNK_BACKENDS):
                raise ValueError("unknown KDA backend")
        elif self.pattern:
            raise ValueError("only Hybrid has a mixer pattern")
        if self.n_layer < 2:
            raise ValueError("a dense first layer and at least one routed layer are required")
        if not all(math.isfinite(x) and x >= 0 for x in (self.aux_loss_coeff, self.z_loss_coeff, self.index_loss_weight)):
            raise ValueError("loss coefficients must be finite and nonnegative")

    # Attributes the native attention, KDA and DSA modules read from their configuration.
    @property
    def head_dim(self): return self.width // self.heads
    @property
    def n_embd(self): return self.width
    @property
    def n_head(self): return self.heads
    @property
    def n_kv_head(self): return self.heads
    @property
    def method(self): return self.family
    # Read by the native evaluation and tracking code: one routing step, no Circle exits.
    @property
    def architecture(self): return self.family
    @property
    def routing_steps(self): return 1

    @property
    def n_layer(self):
        """Physical layers, each holding its own weights."""
        return self.pre_layers + self.core_layers + self.post_layers if self.family == "looped" else self.layers

    @property
    def execution_order(self):
        """Physical layer executed at each virtual depth."""
        if self.family != "looped":
            return tuple(range(self.layers))
        p, c = self.pre_layers, self.core_layers
        return (*range(p), *list(range(p, p + c)) * self.loops, *range(p + c, self.n_layer))

    @property
    def layout(self):
        """Mixer kind of each physical layer: attention, kda or dsa."""
        if self.family != "kda-dsa":
            return ("attention",) * self.n_layer
        return tuple(MIXERS[self.pattern[i % len(self.pattern)]] for i in range(self.n_layer))

    def debug(self, **changes):
        """A small CPU version with the same structure: one Hybrid group, or one block per Looped role."""
        shape = dict(width=48, heads=2, vocab_size=96, sequence_len=12, routed_experts=8, top_k=2, expert_width=0,
                     sparse_topk=4, index_heads=2, index_dim=8, index_rope_dim=4, gate_rank=4, reference_chunk=4,
                     cell_id=self.cell_id + "-cpu-debug")
        if self.family == "looped":
            shape.update(pre_layers=1, core_layers=1, post_layers=1, layers=2 + self.loops)
        elif self.family == "kda-dsa":
            shape.update(layers=len(self.pattern))
        else:
            shape.update(layers=3)
        return replace(self, **{**shape, **changes})


def load_architecture(cell_id, path=None):
    """The architecture of a T3 cell of the three expert families, read from the manifest."""
    path = Path(path) if path else manifest_for_cell(cell_id)
    recipe = load_t3_recipe(cell_id, path)   # refuses a drifted shared feed-forward recipe
    data = json.loads(path.read_text())
    cell = next(c for c in data["cells"] if c["id"] == cell_id)
    rule = next(f["recipe"] for f in data["families"] if f["id"] == cell["family"])
    common = dict(family=cell["family"], layers=cell["layers"], width=cell["width"], heads=cell["heads"],
                  vocab_size=recipe.vocab_size, sequence_len=recipe.sequence_len, routed_experts=recipe.routed_experts,
                  top_k=recipe.top_k, expert_width=recipe.expert_width, aux_loss_coeff=recipe.aux_loss_coeff,
                  z_loss_coeff=recipe.z_loss_coeff, router_init_std=recipe.router_init_std, seed=recipe.seed,
                  cell_id=cell_id)
    if cell["headDim"] != cell["width"] // cell["heads"]:
        raise ValueError("manifest head dimension disagrees with width and heads")
    if cell["family"] == "looped":
        if rule["backpropagation"] != "full" or not rule["expertsSharedAcrossLoops"]:
            raise ValueError("this implementation runs full backpropagation through one shared set of experts")
        common.update(pre_layers=cell["preLayers"], core_layers=cell["coreLayers"], post_layers=cell["postLayers"],
                      loops=rule["loops"])
    elif cell["family"] == "kda-dsa":
        common.update(pattern=tuple(rule["pattern"]), sparse_topk=rule["sparseTopK"], index_heads=rule["indexHeads"],
                      index_dim=rule["indexDim"], index_rope_dim=rule["indexRotaryDim"],
                      burnin_steps=rule["burnInUpdates"], gate_rank=rule["kdaGateRank"],
                      conv_size=rule["kdaConvWidth"], backend=f"fla_chunk{rule['kdaChunk']}")
    arch = ExpertArchitecture(**common)
    if arch.family == "kda-dsa" and (arch.layout.count("kda"), arch.layout.count("dsa")) != \
            (cell["kdaLayers"], cell["dsaLayers"]):
        raise ValueError("manifest KDA/DSA layer counts disagree with the pattern")
    if arch.family == "looped" and arch.n_layer != cell["uniqueLayers"]:
        raise ValueError("manifest unique layers disagree with the Looped shell")
    return arch


def _input_init(weight):
    # The native c_fc initialization, as in the Megatron-Core adapter: uniform, std 0.4 / sqrt(fan_in).
    bound = .4 * math.sqrt(3 / weight.shape[-1])
    return nn.init.uniform_(weight, -bound, bound)


@contextmanager
def _ieee_fp32():
    """Exact FP32 matmuls on CUDA, whatever the process-wide TF32 setting."""
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


class _RouterLogits(torch.autograd.Function):
    """x @ w.T in IEEE FP32, forward and backward; the trainer enables TF32 for everything else."""

    @staticmethod
    def forward(ctx, rows, weight):
        ctx.save_for_backward(rows, weight)
        with _ieee_fp32():
            return rows @ weight.T

    @staticmethod
    def backward(ctx, grad):
        rows, weight = ctx.saved_tensors
        with _ieee_fp32():
            return grad @ weight, grad.T @ rows


class _Permute(torch.autograd.Function):
    """rows[order] for a permutation; the gradient is the inverse gather, deterministic and atomic-free."""

    @staticmethod
    def forward(ctx, rows, order, inverse):
        ctx.save_for_backward(inverse)
        return rows.index_select(0, order)

    @staticmethod
    def backward(ctx, grad):
        inverse, = ctx.saved_tensors
        return grad.index_select(0, inverse), None, None


class _Replicate(torch.autograd.Function):
    """The k slots of every token in `order`: rows[order // k]. The gradient sums each token's k slots."""

    @staticmethod
    def forward(ctx, rows, order, inverse, k):
        ctx.save_for_backward(inverse)
        ctx.shape = (rows.shape[0], k)
        return rows.index_select(0, torch.div(order, k, rounding_mode="floor"))

    @staticmethod
    def backward(ctx, grad):
        inverse, = ctx.saved_tensors
        n, k = ctx.shape
        return grad.index_select(0, inverse).view(n, k, -1).sum(1), None, None, None


class _AllToAll(torch.autograd.Function):
    """Variable-size all-to-all of rows; its backward is the same exchange in reverse."""

    @staticmethod
    def forward(ctx, rows, output_sizes, input_sizes, group):
        ctx.sizes, ctx.group = (output_sizes, input_sizes), group
        out = rows.new_empty(sum(output_sizes), *rows.shape[1:])
        dist.all_to_all_single(out, rows.contiguous(), output_sizes, input_sizes, group=group)
        return out

    @staticmethod
    def backward(ctx, grad):
        output_sizes, input_sizes = ctx.sizes
        out = grad.new_empty(sum(input_sizes), *grad.shape[1:])
        dist.all_to_all_single(out, grad.contiguous(), input_sizes, output_sizes, group=ctx.group)
        return out, None, None, None


class RoutedExperts(nn.Module):
    """One shared ReLU-squared expert plus a dropless top-k mixture of routed ReLU-squared experts.

    The router runs in FP32 on FP32 master weights. Top-k selects on the logits; the selected
    logits are normalized by a softmax. Routed expert weights are stored as banks
    `expert_fc[e]` (width x d) and `expert_proj[e]` (d x width) and executed by one grouped GEMM
    per matrix; the optimizer still treats every expert matrix as its own 2D matrix.

    With an expert group of size P, this rank stores experts [r E/P, (r+1) E/P). Slots are sent
    to the rank owning their expert and their outputs returned by two all-to-all exchanges; the
    router, the shared expert and the routing losses stay local. An expert's gradient then sums
    the contributions of every rank's tokens; the trainer divides it by P, as it averages the
    replicated parameters.

    Dispatch is deterministic: slots are ordered by stable sorts, every gather or scatter is a
    permutation, and the k expert outputs of a token are summed by one reduction. The routing
    regularizers are the Megatron-Core micro-batch auxiliary load-balancing loss and the router
    z-loss over this rank's tokens; they are added to the returned loss, never to the reported CE.
    """
    # Set by the cost ledger: dispatch with the shape-determined balanced counts, so fake tensors
    # need no data-dependent sizes. Dropless top-k cost does not depend on the assignment.
    accounting = False

    def __init__(self, arch, layer, expert_group=None):
        super().__init__()
        d, h, e = arch.width, arch.expert_width, arch.routed_experts
        self.layer, self.top_k, self.num_experts = layer, arch.top_k, e
        self.aux_loss_coeff, self.z_loss_coeff = arch.aux_loss_coeff, arch.z_loss_coeff
        self.router_init_std, self.seed = arch.router_init_std, arch.seed
        self.group = expert_group
        self.parallel = dist.get_world_size(expert_group) if expert_group is not None else 1
        rank = dist.get_rank(expert_group) if expert_group is not None else 0
        if e % self.parallel:
            raise ValueError("routed experts must divide evenly across the expert group")
        self.local = e // self.parallel
        self.first = rank * self.local
        self.router = Linear(d, e, bias=False)
        self.shared = FlexibleMLP(SimpleNamespace(width=d, mlp_width=h))
        self.expert_fc = nn.Parameter(torch.empty(self.local, h, d))
        self.expert_proj = nn.Parameter(torch.empty(self.local, d, h))
        self.last_terms = None
        self.last_load = None

    @torch.no_grad()
    def reset_experts(self):
        """Seeds keyed by layer and global expert id, identical to the Megatron-Core adapter."""
        device = self.expert_fc.device
        devices = [device] if device.type == "cuda" else []
        base = self.seed + LAYER_SEED_STRIDE * (self.layer + 1)

        def draw(seed, fc, proj):
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(seed)
                _input_init(fc)
                nn.init.zeros_(proj)
        for i in range(self.local):
            draw(base + self.first + i, self.expert_fc[i], self.expert_proj[i])
        draw(base + self.num_experts, self.shared.c_fc.weight, self.shared.c_proj.weight)
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(base + self.num_experts + 1)
            nn.init.normal_(self.router.weight, std=self.router_init_std)

    def route(self, rows):
        # IEEE FP32 even under BF16 autocast or TF32 matmuls, either of which would round the scores.
        with torch.autocast(rows.device.type, enabled=False):
            logits = _RouterLogits.apply(rows.float(), self.router.weight.float())
            selected, index = logits.topk(self.top_k, dim=-1)
            return logits, selected.softmax(-1), index

    def _counts(self, index):
        if self.accounting:
            base, extra = divmod(index.numel(), self.num_experts)
            return torch.tensor([base + (e < extra) for e in range(self.num_experts)], device=index.device)
        return torch.bincount(index.flatten(), minlength=self.num_experts)

    def _experts(self, x, weights, counts):
        """Expert-major rows through this rank's experts: one grouped GEMM per matrix.

        Routing weights scale the activation before the second matrix, in FP32 as in Megatron-Core,
        on d/4 columns rather than on the d-column output.
        """
        offsets = counts.cumsum(0).to(torch.int32)
        # The fake-tensor kernel of the grouped GEMM accepts BF16 only; the ledger counts every
        # floating dtype alike and casts as zero, so the audit runs the same operator in BF16.
        dtype = torch.bfloat16 if self.accounting else x.dtype
        fc = self.expert_fc.to(dtype).transpose(-2, -1)
        proj = self.expert_proj.to(dtype).transpose(-2, -1)
        if x.is_cuda and dtype != torch.bfloat16:
            # The CUDA grouped GEMM takes BF16 only; other dtypes (FP32 checks) run one matmul pair per expert.
            sizes = counts.tolist()
            outputs = [(F.relu(part @ fc[e]).square().float() * w.unsqueeze(-1)).to(dtype) @ proj[e]
                       for e, (part, w) in enumerate(zip(x.split(sizes), weights.split(sizes)))]
            return torch.cat(outputs)
        hidden = F.relu(torch._grouped_mm(x.to(dtype), fc, offs=offsets)).square()
        hidden = (hidden.float() * weights.unsqueeze(-1)).to(dtype)
        return torch._grouped_mm(hidden, proj, offs=offsets).to(x.dtype)

    def _exchange(self, slots, weights, counts):
        """Send expert-sorted slots and their weights to the experts' owners; return outputs in the same order."""
        p, local = self.parallel, self.local
        received = torch.empty_like(counts)
        dist.all_to_all_single(received, counts, group=self.group)
        received = received.view(p, local)          # [source rank, local expert]
        send = counts.view(p, local).sum(1).tolist()
        back = received.sum(1).tolist()
        rows = _AllToAll.apply(slots, back, send, self.group)
        weights = _AllToAll.apply(weights, back, send, self.group)
        # Arrivals are source-major; a stable sort on the local expert makes them expert-major.
        label = torch.arange(local, device=counts.device).repeat(p).repeat_interleave(received.flatten())
        order = label.argsort(stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        out = self._experts(_Permute.apply(rows, order, inverse), _Permute.apply(weights, order, inverse),
                            received.sum(0))
        return _AllToAll.apply(_Permute.apply(out, inverse, order), send, back, self.group)

    def forward(self, hidden):
        rows = hidden.flatten(0, -2)
        n, k = rows.shape[0], self.top_k
        logits, gates, index = self.route(rows)
        counts = self._counts(index)
        order = index.flatten().argsort(stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.numel(), device=order.device)
        slots = _Replicate.apply(rows, order, inverse, k)
        weights = _Permute.apply(gates.flatten(), order, inverse)
        routed = (self._experts(slots, weights, counts) if self.parallel == 1
                  else self._exchange(slots, weights, counts))
        routed = _Permute.apply(routed, inverse, order).view(n, k, -1).sum(1)
        output = self.shared(rows) + routed
        # Megatron-Core switch loss over this micro-batch's tokens, and the router z-loss.
        probs = logits.softmax(-1)
        balance = (probs.sum(0) * counts.to(probs.dtype)).sum() * (
            self.num_experts * self.aux_loss_coeff / (k * n * n))
        z = torch.logsumexp(logits, -1).square().mean() * self.z_loss_coeff
        self.last_terms = (balance, z)
        self.last_load = counts.detach()
        return output.reshape_as(hidden)


class ExpertLM(GPT):
    """The T3 shell over one expert family's stack."""

    def __init__(self, arch: ExpertArchitecture, expert_group=None):
        super().__init__(GPTConfig(sequence_len=arch.sequence_len, vocab_size=arch.vocab_size, n_layer=arch.n_layer,
                                   n_embd=arch.width, n_head=arch.heads, n_kv_head=arch.heads, window_pattern="L"))
        self.arch = arch
        self.config = arch                     # the native evaluation reads sequence length and routing steps
        self.max_seq_len = arch.sequence_len
        self.forward_flops_per_token = 0.      # set by the trainer from the cost proof; evaluation reports it
        self.last_stats = {}
        self.last_loads = []
        self.value_embeds = nn.ModuleDict()
        for i, (block, kind) in enumerate(zip(self.transformer.h, arch.layout)):
            if kind == "kda":
                block.attn = LinearMixer(arch, i, kind="kda")
            elif kind == "dsa":
                block.attn = SparseMixer(arch, i, kind="dsa")
            block.attn.ve_gate = None
            if i:
                block.mlp = RoutedExperts(arch, i, expert_group)
        self.optimizer_step = 0
        self.last_terms = {}
        self.set_step(0)

    def set_step(self, step):
        """DSA trains densely before `burnin_steps` updates and sparsely from then on."""
        if step < 0:
            raise ValueError("negative optimizer step")
        self.optimizer_step = int(step)
        for block in self.transformer.h:
            if isinstance(block.attn, SparseMixer):
                block.attn.in_burnin = self.optimizer_step < self.arch.burnin_steps

    def set_sparse_backend(self, backend):
        """DSA execution path: "reference" (CPU and the cost audit) or "kernel" (CUDA); the same function."""
        if backend not in SPARSE_BACKENDS:
            raise ValueError(f"unknown sparse backend {backend!r}")
        for block in self.transformer.h:
            if isinstance(block.attn, SparseMixer):
                block.attn.backend = backend

    @property
    def routed_layers(self):
        return [block.mlp for block in self.transformer.h if isinstance(block.mlp, RoutedExperts)]

    def expert_parameters(self):
        """Names of the routed expert banks; with expert parallelism each rank holds different ones."""
        return [name for name, _ in self.named_parameters() if name.endswith((".expert_fc", ".expert_proj"))]

    @torch.no_grad()
    def init_weights(self):
        """The native GPT initialization for the shell, then each family module's own rule."""
        d = self.arch.width
        s = 3 ** .5 * d ** -.5
        nn.init.normal_(self.transformer.wte.weight, mean=0., std=.8)
        nn.init.normal_(self.lm_head.weight, mean=0., std=.001)
        for block in self.transformer.h:
            for proj in (block.attn.c_q, block.attn.c_k, block.attn.c_v):
                nn.init.uniform_(proj.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            if isinstance(block.mlp, MLP):
                nn.init.uniform_(block.mlp.c_fc.weight, -s * .4, s * .4)
                nn.init.zeros_(block.mlp.c_proj.weight)
        n = self.arch.n_layer
        for i in range(n):
            self.resid_lambdas.data[i] = 1.15 - .10 * i / max(n - 1, 1)
            self.x0_lambdas.data[i] = .20 - .15 * i / max(n - 1, 1)
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, .2)
        nn.init.uniform_(self.smear_gate.weight, 0., .02)
        self.cos, self.sin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.arch.head_dim)
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
        for module in self.routed_layers:
            module.reset_experts()

    def forward(self, idx, targets=None, loss_reduction="mean"):
        a = self.arch
        # Training rows are at most the training context. Evaluation may run longer prompts (full CORE
        # reaches 5,835 tokens), as the native shell's inference view allows: up to the rotary cache.
        limit = a.sequence_len if self.training else self.cos.size(1)
        if idx.ndim != 2 or not 0 < idx.shape[1] <= limit:
            raise ValueError("expects packed rows with 0 < T <= context")
        t = idx.shape[1]
        cos_sin = (self.cos[:, :t], self.sin[:, :t])
        x = norm(self.transformer.wte(idx).to(COMPUTE_DTYPE))
        if t > 1:
            gate = self.smear_lambda.to(x.dtype) * self.smear_gate(x[:, 1:, :24]).sigmoid()
            x = torch.cat((x[:, :1], x[:, 1:] + gate * x[:, :-1]), 1)
        x0, backout = x, None
        zero = x.new_zeros((), dtype=torch.float32)
        balance, z, index = zero, zero, zero
        self.last_loads = []
        order = a.execution_order
        for virtual, physical in enumerate(order):
            block = self.transformer.h[physical]
            x = self.resid_lambdas[physical] * x + self.x0_lambdas[physical] * x0
            x = block(x, None, cos_sin, self.window_sizes[physical], None)
            if isinstance(block.mlp, RoutedExperts):
                balance, z = balance + block.mlp.last_terms[0], z + block.mlp.last_terms[1]
                self.last_loads.append(block.mlp.last_load)
            if isinstance(block.attn, SparseMixer):
                index = index + block.attn.last_aux
            if virtual == len(order) // 2:
                backout = x
        x = norm(x - self.backout_lambda.to(x.dtype) * backout)
        logits = self.lm_head(x)[..., :a.vocab_size].float()
        logits = 15 * torch.tanh(logits / 15)
        self.last_stats = dict(input_tokens=idx.numel(), forward_flops=self.forward_flops_per_token * idx.numel(),
                               active_depth_sum=idx.numel() * len(order), active_tokens=[idx.numel()])
        if targets is None:
            return logits
        losses = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-1,
                                 reduction="none").view_as(targets)
        if loss_reduction == "none":
            return losses.flatten()
        if loss_reduction == "sum":
            return losses.sum()
        if loss_reduction != "mean":
            raise ValueError("invalid loss reduction")
        mask = (targets != -1).to(losses.dtype)
        lm = (losses * mask).sum() / mask.sum().clamp_min(1)
        auxiliary = balance + z + index
        self.last_terms = dict(lm_loss=lm.detach(), router_balance=balance.detach(), router_z=z.detach(),
                               index_loss=index.detach())
        return lm + auxiliary if self.training else lm


def parameter_counts(model):
    """Logical stored and per-token active parameters, whatever this rank's expert shard.

    Looped stores its core once and executes it twice.
    """
    a = model.arch

    def logical(module):
        count = 0
        for p in module.parameters(recurse=False):
            count += p.numel()
        if isinstance(module, RoutedExperts):
            count += (module.parallel - 1) * (module.expert_fc.numel() + module.expert_proj.numel())
        return count + sum(logical(child) for child in module.children())
    stored = logical(model)
    blocks = [logical(block) for block in model.transformer.h]
    routed = a.routed_experts * 2 * a.width * a.expert_width
    active = 0
    for physical in a.execution_order:
        block = model.transformer.h[physical]
        active += blocks[physical] - (routed - a.top_k * 2 * a.width * a.expert_width
                                      if isinstance(block.mlp, RoutedExperts) else 0)
    return dict(total=stored, blocks=sum(blocks), executed_block_active=active,
                embedding_and_head=model.transformer.wte.weight.numel() + model.lm_head.weight.numel())


def build_expert_model(arch, device="cpu", expert_group=None):
    """Meta construction, then the same initialization order as the reference models.

    Every rank draws the same replicated weights; expert weights are keyed by global expert id.
    """
    torch.manual_seed(arch.seed)
    with torch.device("meta"):
        model = ExpertLM(arch, expert_group)
    if str(device) == "meta":
        return model
    model.to_empty(device=device)
    for module in model.modules():
        if isinstance(module, (nn.Linear, nn.LayerNorm)):
            module.reset_parameters()
        elif isinstance(module, CausalDepthwise):
            nn.init.normal_(module.weight, std=module.size ** -.5)
        if isinstance(module, LinearMixer):
            nn.init.ones_(module.output_gain)
            nn.init.zeros_(module.log_decay)
            nn.init.constant_(module.dt_bias, -3.)
    model.init_weights()
    return model


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cell", default="kda-dsa-T3-L20")
    args = parser.parse_args()
    arch = load_architecture(args.cell)
    model = build_expert_model(arch, "meta")
    print(json.dumps(dict(architecture=asdict(arch), layout=arch.layout, execution_order=arch.execution_order,
                          parameters=parameter_counts(model)), indent=2))


if __name__ == "__main__":
    main()
