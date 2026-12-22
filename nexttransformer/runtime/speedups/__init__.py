"""Opt-in execution speedups for components every architecture shares.

Patches in `exact` target bitwise agreement with the corresponding reference operations.
End-to-end replay also depends on deterministic execution elsewhere in the model.
The optional BF16 residual paths use different rounding and are research-only.
The shared model files stay untouched and the cost audit does not import this package.

    python -m nexttransformer.train ... --speedups all      # exact, plus cudnn and merge
    python -m nexttransformer.train ... --speedups exact    # bit for bit
    python -m nexttransformer.train ... --speedups norm,mlp,attention,residual,readout,embedding

`install` refuses to run when a patched function no longer has the source it was written against.
Speedups are off unless requested. Formal runs accept only selections inside `exact`; the trainer records
the selection, and the audit and the exported result carry it.
"""
import hashlib
import inspect
import sys
import textwrap

EXACT = ("norm", "attention", "mlp", "residual", "depth_attention", "hyper_connection", "readout", "embedding", "data", "weights", "addnorm")
# Same function, other rounding: not bit-identical, so outside `exact`. See README.md.
ALL = EXACT+("cudnn", "merge")
# Fast Flash Residuals research paths (different BF16 rounding; refused under --formal).
FAST_RESIDUALS = ("simplehc_fast", "mhc_fast", "hc_fast")
KNOWN = ALL + FAST_RESIDUALS
# Sources the patches were written against, by hash of the dedented function source.
REVIEWED = {
    "backbone.norm": "0a5b8f1719fa1e2bec21364e40102e2f1a9526a39975dce292d14085505ea976",
    "backbone.apply_rotary_emb": "c11c9baedaea4c6705ca8d0ffa817744a19dfcd2ca5f247d8c1ea5566498f762",
    "backbone.CausalSelfAttention.forward": "312cff3f00f7f8abaf6066858ec132eaa71b5609d1cadb6db2eb533004f1fa52",
    "backbone.MLP.forward": "1623a312ffb0836d43aaaf411e5117c6799a7a11a46f935e47f450244c7cc1a3",
    "backbone.GPT.forward": "493b8f80494b960f30ccfbd16c7aaf89eb9aeff769105be9a516ff3039edff17",
    "backbone.Block.forward": "6d600bf665842b773ac42c52ef493c47995020a31dafb17b24d837bf7b65ef82",
    "backbone.Linear.forward": "df0785e531d0742af7637b979957e46d87f48d4550fd97a725eb0a457d54a30f",
    "lm.ReferenceLM.set_step": "73062e356751e0ae956b0e22a1bfa3185c8677351b9a9904bbc6eba9f8024df9",
    "lm.FlexibleMLP.forward": "e94e1bf3ff2d97917184e1bc6e6b24bee0f45296fcd8270d8bc872fa66b9695d",
    "lm.ReferenceLM._block": "f92bf86582e18803fab8613a2e57098d4adca0439d3ac4ffa961798f4e5f26af",
    "lm.ReferenceLM._ordinary_hidden": "23c0d8206e4751b63d420dcd7601810fe2c6b5c36cd258ddf050bcbd73180b79",
    "lm.ReferenceLM._readout": "c1031e09bcd2d804bc669de3f1edb3d80f996e3cfb294768587197f59be1ca21",
    "lm.ReferenceLM._token_loss": "eb6e6b3e82a59821ed0660679cd0d64f335ae8c78013c02fc99cc0315c93874a",
    "residual.depth_attention": "643fe95a8f30c61335a7f4bd109f466aaa89ad96554d245dbd549158648d2a2c",
    "residual.sinkhorn_knopp": "aca75c1c9240193b12e50648e844d7e205f8274ca15275fa321f690f33cabb83",
    "residual.HyperConnection.read": "64b00aca9005290cc9bcb292efbaf1032e386a770acdb76c7a1dd0f0ff695a50",
    "residual.HyperConnection.write": "d89c83c131c60d91b7286b5a3b0f7e8f2a608dc89810f8491c63fa692374cb22",
    "residual.ManifoldHyperConnection.maps": "981b9974d41515a6b13b28eec17452e923c2e265338bc6dbfc244dc7ba2e5b20",
    "residual.ManifoldHyperConnection.read": "406e97afd04882d98987ccc3bae1f599d7956ddef388d825c68020218e6d3610",
    "sparse.SparseMixer._projections": "771071dfe8f55c5c0fa5a9d267362231fb3b64cb256ad6fe6f315611e9c8f502",
    "lm.ReferenceLM._attention_branch": "4d533be7560e6f2660225c78d8dcba51b006233d5f5a856c672ed4731ee0fbf7",
    "simplehc.SimpleHC._sublayer": "5465eecd4600e564e6629e44acc38f4db07f0dd65d700cedd63c4018bd798daa",
    "simplehc.GroupGates.forward": "30cfbd17fcf90817226b19e7d8740d7fe43f43585bcb914243813bb82ad461f8",
    "lm.ReferenceLM._residual_hidden": "c23687b53d5d73415028e237f9d5b6494f1b3857e6e2c2410aa8e54fe342a176",
    "simplehc.SimpleHC._ordinary_hidden": "579091e8ea9e473b31ef39f6b7a783df1865bc1ed0495b3c09eef1ccbf55ae65",
}
_installed = None
COUNTS = {}


def active(name):
    return _installed is not None and name in _installed


def _count(name):
    COUNTS[name] = COUNTS.get(name, 0)+1


def source_hash(function):
    return hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest()


def reviewed_functions(names=()):
    from nexttransformer.models import backbone, lm, residual, sparse
    fns = {"backbone.norm": backbone.norm, "backbone.apply_rotary_emb": backbone.apply_rotary_emb,
            "backbone.CausalSelfAttention.forward": backbone.CausalSelfAttention.forward,
            "backbone.MLP.forward": backbone.MLP.forward, "backbone.GPT.forward": backbone.GPT.forward,
            "backbone.Block.forward": backbone.Block.forward, "backbone.Linear.forward": backbone.Linear.forward,
            "lm.ReferenceLM.set_step": lm.ReferenceLM.set_step,
            "lm.FlexibleMLP.forward": lm.FlexibleMLP.forward, "lm.ReferenceLM._block": lm.ReferenceLM._block,
            "lm.ReferenceLM._ordinary_hidden": lm.ReferenceLM._ordinary_hidden,
            "lm.ReferenceLM._readout": lm.ReferenceLM._readout, "lm.ReferenceLM._token_loss": lm.ReferenceLM._token_loss,
            "residual.depth_attention": residual.depth_attention,
            "residual.sinkhorn_knopp": residual.sinkhorn_knopp,
            "residual.HyperConnection.read": residual.HyperConnection.read,
            "residual.HyperConnection.write": residual.HyperConnection.write,
            "residual.ManifoldHyperConnection.maps": residual.ManifoldHyperConnection.maps,
            "residual.ManifoldHyperConnection.read": residual.ManifoldHyperConnection.read,
            "sparse.SparseMixer._projections": sparse.SparseMixer._projections}
    # Fast residuals inline the attention branch and the plugin's sublayer logic.
    # Check those sources only when installing the corresponding replacements.
    if any(name in names for name in FAST_RESIDUALS):
        fns["lm.ReferenceLM._attention_branch"] = lm.ReferenceLM._attention_branch
    if "hc_fast" in names or "mhc_fast" in names:
        fns["lm.ReferenceLM._residual_hidden"] = lm.ReferenceLM._residual_hidden
    if "simplehc_fast" in names:
        from nexttransformer.models import plugins
        cls = plugins.load("simplehc").model
        fns["simplehc.SimpleHC._ordinary_hidden"] = cls._ordinary_hidden
        fns["simplehc.SimpleHC._sublayer"] = cls._sublayer
        fns["simplehc.GroupGates.forward"] = sys.modules[cls.__module__].GroupGates.forward
    return fns


def selection(spec):
    """The patch names a comma list selects, with `all`, `exact`, and `fast_residuals` expanded."""
    names = {name for name in spec.split(",") if name}
    if "all" in names: names = (names-{"all"}) | set(ALL)
    if "exact" in names: names = (names-{"exact"}) | set(EXACT)
    if "fast_residuals" in names: names = (names-{"fast_residuals"}) | set(FAST_RESIDUALS)
    if "merge" in names: names.add("weights")  # its weight gradients leave through the update's cast
    if names-set(KNOWN): raise ValueError(f"unknown speedups: {sorted(names-set(KNOWN))}")
    return names


def formal(spec):
    """Whether a formal run accepts the selection: only patches that reproduce the default path bit for bit."""
    try: return selection(spec) <= set(EXACT)
    except ValueError: return False


def install(spec="all"):
    """Activate the named patches once per process; returns the sorted active names."""
    global _installed
    names = selection(spec)
    if _installed is not None:
        if _installed != names: raise RuntimeError("speedups are already installed with another selection")
        return sorted(names)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("speedups need CUDA")
    if torch.__version__.split("+")[0] != "2.9.1": raise RuntimeError("speedups were verified against torch 2.9.1")
    fns = reviewed_functions(names)
    changed = [name for name, function in fns.items() if source_hash(function) != REVIEWED[name]]
    if changed: raise RuntimeError(f"patched sources changed: {changed}; review the speedups before enabling them")
    from nexttransformer.runtime.speedups import patches
    patches.apply(names)
    _installed = names
    return sorted(names)
