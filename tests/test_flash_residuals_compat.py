"""Verify Flash Residuals standalone independence and NextTransformer kernel migration."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from flash_residuals.utils.precision import HAS_TRITON

REPO = Path(__file__).resolve().parents[1]


def test_flash_residuals_has_no_nexttransformer_or_nanochat_dependency():
    """`flash_residuals/` must remain independently installable with zero repo-internal imports.

    Optional integration plugins under `flash_residuals/examples/` are excluded from the
    standalone wheel (`flash_residuals/pyproject.toml`) and therefore allowed to reference
    the host repository tracks.
    """
    examples_dir = REPO / "flash_residuals" / "examples"
    pyproject_text = (REPO / "flash_residuals" / "pyproject.toml").read_text()
    assert '"examples"' not in pyproject_text
    for path in sorted((REPO / "flash_residuals").rglob("*.py")):
        if examples_dir in path.parents:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in {"nexttransformer", "nanochat", "moe"}, f"{path}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                root = node.module.split(".")[0]
                assert root not in {"nexttransformer", "nanochat", "moe"}, f"{path}: imports {node.module}"


def test_migrated_plugin_kernel_files_removed():
    """Duplicate kernel files are removed from methods/ now that flash_residuals owns them."""
    assert not (REPO / "nexttransformer/methods/msar/kernels.py").exists()
    assert not (REPO / "nexttransformer/methods/msar/_temporal_kernels.py").exists()
    assert not (REPO / "nexttransformer/methods/butterfly_res/kernels.py").exists()


@pytest.mark.skipif(not HAS_TRITON, reason="speedups kernel modules require Triton")
def test_speedups_delegates_residual_kernels_to_flash_residuals():
    from flash_residuals.ops.attnres import fused as attnres_fused
    from flash_residuals.ops.base import fused as base_fused
    from flash_residuals.ops.common import RMSNorm as FlashRMSNorm
    from flash_residuals.ops.hc import _hyper
    from nexttransformer.runtime.speedups import hyper, kernels

    assert hyper is _hyper
    assert kernels.RMSNorm is FlashRMSNorm
    assert kernels.ResidualMix is base_fused.ResidualMix
    assert kernels.AddNorm is base_fused.AddNorm
    assert kernels.MixNorm is base_fused.MixNorm
    assert kernels.AddMixNorm is base_fused.AddMixNorm
    assert kernels.GradSum is base_fused.GradSum
    assert kernels.ValueResidual is base_fused.ValueResidual
    assert kernels.DepthWeights is attnres_fused.DepthWeights
    assert kernels.DepthMix is attnres_fused.DepthMix
