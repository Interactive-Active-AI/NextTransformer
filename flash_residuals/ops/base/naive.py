"""Pure-PyTorch reference implementations for base residual operations."""

from __future__ import annotations

import torch

from flash_residuals.utils.precision import rms_norm_ref


def residual_mix_ref(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
) -> torch.Tensor:
    """Reference `a * x + b * x0` learned scalar residual mix."""
    return a * x + b * x0


def add_norm_ref(x: torch.Tensor, d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference `(x + d, rms_norm(x + d))`."""
    s = x + d
    return s, rms_norm_ref(s)


def mix_norm_ref(
    a: torch.Tensor,
    x: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference `(a * x + b * x0, rms_norm(a * x + b * x0))`."""
    s = a * x + b * x0
    return s, rms_norm_ref(s)


def add_mix_norm_ref(
    a: torch.Tensor,
    u: torch.Tensor,
    d: torch.Tensor,
    b: torch.Tensor,
    x0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference `(a * (u + d) + b * x0, rms_norm(a * (u + d) + b * x0))`."""
    s = a * (u + d) + b * x0
    return s, rms_norm_ref(s)


def value_residual_ref(v: torch.Tensor, gate: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Reference `v + gate.unsqueeze(-1) * e` value-embedding residual."""
    return v + gate.unsqueeze(-1) * e
