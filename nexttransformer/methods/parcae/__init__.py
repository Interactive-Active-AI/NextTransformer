"""Parcae: spectral-constrained diagonal injection for stable looped transformers
(Prairie, Novack, Berg-Kirkpatrick, Fu, arXiv 2604.12946).

A prelude stack runs once on the embedding; its (optionally normed) output ``e`` is injected into a
recurrent state ``h`` at every loop through a *diagonal injection*, then a shared core stack recurs
``loops`` times; a readout projection ``C`` maps the final state back to the residual width and a coda
stack runs once. The injection is the discretization of a negative-diagonal linear system (paper Eq. 3):

    A     = -exp(A_log)                       (negative diagonal => eigenvalues < 0)
    dt    = softplus(dt_bias)                 (positive step size)
    decay = exp(-dt * exp(A_log))             (ZOH bar-A; rho(bar-A) < 1 by construction)
    h'    = decay * h + dt * (e @ B.T)        (Euler bar-B = dt * B)

Because ``decay`` is a product of exponentials of negative reals it lies in (0, 1) per channel for any
parameter values, so the recurrent map is contractive without any spectral penalty or projection. The
core blocks are ordinary pre-norm residual transformers (the paper's R̄(h, e) term); the contraction
comes solely from the injection. ``B`` is identity-initialized, ``C`` orthogonal with gain sqrt(2/5),
``A_log`` zero (A = 1), and ``dt_bias`` set so the initial decay equals ``decay_init`` (default
sqrt(1/5) ~= 0.4472, the official "scaled" ssm_decay). The state ``h0`` is a row-keyed truncated normal
with std sqrt(2/(5d)) (the paper's "like-init").

Truncated backpropagation (paper Eq. 6, Algorithms 2/4). With mean recurrence ``loops`` (mu_rec) and
``backprop_loops`` (mu_bwd, default ceil(mu_rec/2)), each sequence draws a total depth
T_i ~ clamp(Poisson(mu_rec), 1, mu_rec); k_i = min(T_i, mu_bwd) loops carry gradient and
n_i = T_i - k_i run under no_grad. The first n_i loops are the no-grad prefix, the last k_i the with-grad
suffix. Per-sequence depth (rather than one depth per microbatch) is the paper's loss-spike remedy.

Fixed-grid execution (a compute adaptation forced by the fixed-FLOP contract). The cost ledger audits a
single fake step and cannot infer a data-dependent loop count, so the trunk always executes exactly
(mu_rec - mu_bwd) no-grad iterations followed by mu_bwd with-grad iterations -- the upper bounds of n_i
and k_i when T_i <= mu_rec. Each row is gated by ``torch.where(step < n_i, ...)`` / ``torch.where(step <
k_i, ...)`` so a row only updates for its own n_i + k_i = T_i effective loops; the function per row is
identical to the official per-sequence sampler. Inactive rows still execute (and are charged) but are
masked out, giving constant, exactly auditable per-step compute. The official code instead runs
max(n_i)/max(k_i) iterations, saving the masked tail; that saving is data-dependent and cannot be
certified under the protocol, so this plugin charges the full grid honestly.

Optimizer routing without shared edits. The official recipe trains A, dt, B and C with AdamW and no
weight decay. The shell's ``training/optimizer.py`` already owns a sanctioned auxiliary AdamW namespace
(the rwkv7_adamw / gated_attention precedent): 1D parameters fall to the non-matrix AdamW rule, and any
parameter whose name contains ``.gate_up.`` / ``.gate_down.`` / ``.dt_bias`` joins the auxiliary AdamW
group (adamw_lr, betas (0.9, 0.95), zero decay). The plugin therefore names B as ``adapter.gate_up`` (the
input up-projection e -> state) and C as ``readout.gate_down`` (the state -> output down-projection);
``A_log`` and ``dt_bias`` are 1D. No shared file is edited.

Adaptations to the shared shell (see docs/methods/sources):
* The native learned residual/x0 scalars are frozen to identity (resid_lambdas = 1, x0_lambdas = 0) so the
  loop trunk is plain pre-norm residual; leaving them at their >1 init would multiply the state each
  block and break the by-construction rho < 1 guarantee (DeepLoop precedent of disabling native mixing).
  ``backout_lambda`` is frozen and unused (Parcae has no backout); the readout returns no cache.
* The shell's parameter-free RMSNorm replaces the paper's learned RMSNorm; ``prelude_norm`` uses it on e.
* The shell's value embeddings, smear gate, ReLU^2 MLP, untied head, RoPE base 100000 and 15*tanh logit
  softcap are retained as documented shell features (the official model ties embeddings, uses RoPE 50k
  and no softcap).
* The loop count is small (mu_rec ~ 3) rather than the paper's 8: the fixed 49.152B-token / ~24-layer
  FLOP anchor cannot afford 8 traversals of a third-of-the-stack core. Calibration selects the depth/FFN.
* Per-row depths are drawn with a row-keyed Python RNG (Knuth Poisson), identical in distribution to
  torch.poisson but kept out of the counted graph; h0 uses a row-keyed torch.randn (the Huginn precedent).
  Both are keyed by routing_seed + global row so resume and microbatch splitting are unchanged.
"""
import math
import random
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from nexttransformer.models.backbone import Linear, norm
from nexttransformer.models.lm import ReferenceLM

READOUT_GAIN = math.sqrt(2.0 / 5.0)  # official C singular values ~= sqrt(2/5)


def _poisson(rng, lam):
    """Knuth Poisson sampler; identical distribution to torch.poisson, no torch ops in the graph."""
    limit = math.exp(-lam)
    k, p = 0, 1.0
    while True:
        k += 1
        p *= rng.random()
        if p <= limit:
            return k - 1


class DiagonalInjection(nn.Module):
    """Parcae diagonal injection: h' = exp(-dt*exp(A_log)) * h + dt * (e @ B.T).

    B is the ``gate_up`` linear (named into the sanctioned auxiliary AdamW namespace); A_log and dt_bias
    are 1D and train under the non-matrix / ``.dt_bias`` AdamW rules. rho(decay) < 1 for any parameters.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        d = config.width
        self.A_log = nn.Parameter(torch.empty(d))
        self.dt_bias = nn.Parameter(torch.empty(d))
        self.gate_up = Linear(d, d, bias=False)  # B: input up-projection e -> state

    @torch.no_grad()
    def reset_parameters(self):
        nn.init.zeros_(self.A_log)  # A = exp(0) = 1
        decay = float(self.config.option("decay_init"))
        dt = -math.log(decay)
        inv_dt = dt + math.log(-math.expm1(-dt))  # inverse softplus, so softplus(dt_bias) = dt
        nn.init.constant_(self.dt_bias, inv_dt)
        nn.init.zeros_(self.gate_up.weight)
        self.gate_up.weight.fill_diagonal_(1.0)  # B identity

    def decay(self):
        dt = F.softplus(self.dt_bias)
        return torch.exp(-dt * torch.exp(self.A_log))

    def forward(self, h, e):
        dt = F.softplus(self.dt_bias)
        decay = torch.exp(-dt * torch.exp(self.A_log))
        return h * decay + dt * self.gate_up(e)


class ReadoutProjection(nn.Module):
    """C: the state -> residual-width readout, named ``gate_down`` into the auxiliary AdamW namespace."""

    def __init__(self, config):
        super().__init__()
        self.gate_down = Linear(config.width, config.width, bias=False)

    @torch.no_grad()
    def reset_parameters(self):
        nn.init.orthogonal_(self.gate_down.weight, gain=READOUT_GAIN)

    def forward(self, h):
        return self.gate_down(h)


class ParcaeLM(ReferenceLM):
    """Prelude once, diagonal-injected shared core ``loops`` times, readout C, coda once."""

    def __init__(self, config):
        super().__init__(config)
        self.transformer.adapter = DiagonalInjection(config)
        self.transformer.readout = ReadoutProjection(config)

    def _initialize_state(self, e):
        c = self.config
        std = math.sqrt(2.0 / (5.0 * c.width))
        rows = []
        for row in range(e.shape[0]):
            generator = torch.Generator(device=e.device).manual_seed(c.routing_seed + self.row_offset + row)
            rows.append(torch.randn(e.shape[1:], device=e.device, dtype=e.dtype, generator=generator))
        h = torch.stack(rows, 0) * std
        return h.clamp(-3 * std, 3 * std)  # truncated normal (clamp approximation of resampling)

    def _depths(self, batch, device):
        c = self.config
        loops, bwd = c.option("loops"), c.option("backprop_loops")
        if not self.training or c.option("sampling") == "fixed":
            totals = [loops] * batch
        else:
            totals = []
            for row in range(batch):
                rng = random.Random(c.routing_seed + self.row_offset + row)
                totals.append(max(1, min(loops, _poisson(rng, float(loops)))))
        n_per = torch.zeros(batch, dtype=torch.long, device=device)
        k_per = torch.zeros(batch, dtype=torch.long, device=device)
        for row, total in enumerate(totals):
            k = min(total, bwd)
            n_per[row] = total - k
            k_per[row] = k
        return n_per, k_per

    def _core_pass(self, h, e, idx, begin, core, virtual_base, total):
        h = self.transformer.adapter(h, e)
        self._record("injection", tokens=idx.numel())
        for j in range(core):
            h = self._block(h, e, idx, begin + j, virtual_base + j, total)
        return h

    def _ordinary_hidden(self, idx):
        c = self.config
        begin, end = c.option("begin_layers"), c.option("end_layers")
        loops, bwd = c.option("loops"), c.option("backprop_loops")
        core = c.n_layer - begin - end
        total = begin + loops * core + end
        x = self._embed_reference(idx)
        x0 = x
        virtual = 0
        for i in range(begin):
            x = self._block(x, x0, idx, i, virtual, total)
            virtual += 1
        e = norm(x) if c.option("prelude_norm") else x
        h = self._initialize_state(e)
        n_per, k_per = self._depths(idx.shape[0], idx.device)
        no_grad_steps = loops - bwd
        with torch.no_grad():
            for step in range(no_grad_steps):
                h_new = self._core_pass(h, e, idx, begin, core, begin + step * core, total)
                h = torch.where((step < n_per)[:, None, None], h_new, h)
        for step in range(bwd):
            r = no_grad_steps + step
            h_new = self._core_pass(h, e, idx, begin, core, begin + r * core, total)
            h = torch.where((step < k_per)[:, None, None], h_new, h)
        x = self.transformer.readout(h)
        for j in range(end):
            x = self._block(x, x0, idx, begin + core + j, begin + loops * core + j, total)
        return x, None


model = ParcaeLM

# Native mixing replaced by identity (plain residual); Parcae has no backout. Set in init().
frozen = ("resid_lambdas", "x0_lambdas", "backout_lambda")


@torch.no_grad()
def init(model):
    # Identity residual mixing: the spectral contraction must come only from the diagonal injection.
    model.resid_lambdas.fill_(1.0)
    model.x0_lambdas.zero_()


def check(config):
    for name in ("begin_layers", "end_layers"):
        value = config.option(name)
        if not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
            raise ValueError(f"{name} must be a non-negative integer")
    loops = config.option("loops")
    if not (isinstance(loops, int) and not isinstance(loops, bool) and loops >= 1):
        raise ValueError("loops must be a positive integer")
    bwd = config.option("backprop_loops")
    if not (isinstance(bwd, int) and not isinstance(bwd, bool) and 1 <= bwd <= loops):
        raise ValueError("backprop_loops must be an integer in [1, loops]")
    begin, end = config.option("begin_layers"), config.option("end_layers")
    if begin + end >= config.layers:
        raise ValueError(f"begin_layers ({begin}) + end_layers ({end}) must leave at least one middle "
                         f"(core) layer below layers ({config.layers})")
    decay = config.option("decay_init")
    if not (isinstance(decay, (int, float)) and not isinstance(decay, bool) and 0 < decay < 1):
        raise ValueError("decay_init must be a number in (0, 1)")
    if config.option("sampling") not in ("poisson-truncated-full", "fixed"):
        raise ValueError("sampling must be 'poisson-truncated-full' or 'fixed'")
    if not isinstance(config.option("prelude_norm"), bool):
        raise ValueError("prelude_norm must be a boolean")
    middle, period = config.layers - begin - end, len(config.window_pattern)
    if config.scale != "debug" and middle % period:
        warnings.warn(f"parcae: middle depth ({middle}) is not a multiple of the window_pattern length "
                      f"({period}); a physical core layer sees different window types on different loops",
                      stacklevel=2)