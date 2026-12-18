"""Additive parameter-compute conservation policy and 3D Roofline constants for Dense v1.

Kept separate from `spec.Protocol` and `fingerprint.CORE` so the frozen protocol
fingerprint and all historical published cost proofs remain intact.

Conservation decomposition:
    P_total = P_lookup + P_compute
    rho_compute = (F_matrix_fwd_bwd / G) / P_compute   (approx. 6 * average activations/param/token)

For any genuinely dense model (p >= 1) under the 4.6724 GFLOPs/token anchor (+1% = 4.719 GFLOPs/token),
physics gives rho_compute >= 6.0 (P_compute <= 786.5M). Enforcing:
    1. Graph-traced lookup lock (P_lookup <= 14 * V * d, M_buffers <= 64 MiB)
    2. Compute-parameter density floor (rho_compute >= 3.0, relaxed tier)
    3. Persistent mixed-precision state ceiling (M_state <= 32 GiB)
admits every legitimate dense/linear/sparse/hybrid/looped architecture (including zero-attention dense
mixers and iso-capacity Engram-for-VE swaps) while blocking giant lookup tables, hidden MoE/PEER, and
extreme token-skipping exploits.
"""
from dataclasses import asdict, dataclass

ADMISSION_POLICY_VERSION = "dense-conservation-v1"
ROOFLINE_VERSION = "roofline-aten-v1"

# Pinned reference dense BF16 device (aligned with moe/PROTOCOL.md 989.4 TFLOP/s).
REFERENCE_PEAK_FLOPS_S = 989.4e12
REFERENCE_HBM_BYTES_S = 3.35e12
ROOFLINE_RIDGE_FLOP_PER_BYTE = REFERENCE_PEAK_FLOPS_S / REFERENCE_HBM_BYTES_S
REFERENCE_MICRO_BATCH = 16

# Historical Arena entries published before dense-conservation-v1 took effect.
# Their frozen configs/proofs stay intact as legacy-pre-cap, and their published runs
# are preserved in the Arena only (off the main Dense leaderboard and model showcase).
LEGACY_PRE_CAP_METHODS = frozenset({"hydra", "ngram_canon_attnres"})

# Methods whose forward execution depth legitimately depends on input activations.
DYNAMIC_CONTROL_FLOW_METHODS = frozenset({"ut_act", "ouro"})


@dataclass(frozen=True)
class DenseCapPolicy:
    version: str = ADMISSION_POLICY_VERSION
    max_lookup_params: int = 704_643_072         # 14 * 32768 * 1536 (1 wte + <= 13 shell VE)
    max_buffer_bytes: int = 64 * 1024 * 1024     # 64 MiB non-parameter static buffers
    min_compute_density: float = 3.0             # Relaxed Dense tier: allows up to 2x Hourglass downsampling, blocks >=4x MoE/PEER/MoD
    max_state_bytes: int = 32 * 1024**3          # 32.0 GiB persistent mixed-precision OOM safety ceiling
    adamw_state_bytes_per_param: int = 16        # bf16 w(2) + g(2) + fp32 master(4) + m(4) + v(4)
    muon_state_bytes_per_param: int = 12         # bf16 w(2) + g(2) + fp32 master(4) + momentum(4)
    adamw_step_traffic_bytes_per_param: int = 30 # full-table read+write scan per step (no sparse exemption)
    muon_step_traffic_bytes_per_param: int = 22  # momentum + weight + grad read+write per step
    control_flow_tolerance: float = 0.02         # 2% step-0 real-vs-zero forward compute parity

    def serialized(self):
        return asdict(self)


DenseConservationPolicy = DenseCapPolicy


def policy_status(method, *, policy=DenseCapPolicy()):
    """Display tag describing how `policy` applies to `method`."""
    if method in LEGACY_PRE_CAP_METHODS:
        return "legacy-pre-cap"
    return policy.version


def evaluate_cap_policy(
    method,
    budget,
    policy=DenseCapPolicy(),
    *,
    matrix_flops_per_token=None,
    enforce_legacy=False,
):
    """Return admission findings under `dense-conservation-v1` (empty list means pass)."""
    if method in LEGACY_PRE_CAP_METHODS and not enforce_legacy:
        return []
    findings = []
    lookup_params = int(budget["lookup_params"])
    total_params = int(budget["total_params"])
    compute_params = int(budget.get("compute_params", total_params - lookup_params))

    if lookup_params > policy.max_lookup_params:
        findings.append(
            f"lookup parameters {lookup_params:,} exceed {policy.version} cap {policy.max_lookup_params:,} "
            "(to add Engram or hashed n-gram tables, reduce shell value_embeds to stay within budget)"
        )
    buffer_bytes = int(budget["buffer_bytes"])
    if buffer_bytes > policy.max_buffer_bytes:
        findings.append(
            f"static buffer footprint {buffer_bytes:,} bytes exceeds {policy.version} cap {policy.max_buffer_bytes:,} bytes"
        )
    if matrix_flops_per_token is not None:
        rho = float(matrix_flops_per_token) / max(compute_params, 1)
        if rho < policy.min_compute_density:
            max_compute_implied = int(float(matrix_flops_per_token) / policy.min_compute_density)
            findings.append(
                f"compute-parameter density {rho:.2f} FLOPs/param/token is below {policy.version} floor "
                f"{policy.min_compute_density:.2f} (compute_params={compute_params:,} exceeds implied dense ceiling "
                f"~{max_compute_implied:,}; sparse expert / PEER / extreme token-skipping capacity belongs outside Dense)"
            )
    state_bytes = int(budget["state_bytes"])
    if state_bytes > policy.max_state_bytes:
        findings.append(
            f"persistent training state {state_bytes / 1024**3:.2f} GiB exceeds {policy.version} cap "
            f"{policy.max_state_bytes / 1024**3:.2f} GiB"
        )
    return findings
