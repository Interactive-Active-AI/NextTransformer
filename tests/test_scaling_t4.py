"""Validation tests for the T4 (2.30e20 FLOPs) manifest, configs, cost proofs and launcher."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from nexttransformer.models.native.model import theoretical_training_flops
from nexttransformer.scaling.config import load_config
from nexttransformer.scaling.expert_cost import ROWS, main_term_formula, plan
from nexttransformer.scaling.expert_model import load_architecture
from nexttransformer.scaling.expert_train import check_cell, is_manifest_cell, load_expert_config
from nexttransformer.scaling.moe_recipe import load_moe_config, load_t3_recipe

REPO = Path(__file__).resolve().parents[1]
T4_FLOPS = 230_000_000_000_000_000_000
MANIFEST = json.loads((REPO / "configs/scaling/t4.json").read_text())
T4_PROOF_DIR = REPO / "evidence/costs/scaling-t4-experts-20261208"
SMEAR = 6 * 24 * ROWS * 2047


def test_t4_manifest_structure_and_gating():
    assert MANIFEST["protocol"] == "nextt-scale-2k-v1"
    assert MANIFEST["tier"] == "T4"
    assert MANIFEST["trainingFlops"] == T4_FLOPS
    assert MANIFEST["depths"] == [20, 28, 36]
    assert len(MANIFEST["cells"]) == 12

    families = {f["id"]: f for f in MANIFEST["families"]}
    assert set(families) == {"dense", "moe", "kda-dsa", "looped"}
    assert all("claimBlockedBy" not in family for family in families.values())
    assert families["looped"]["recipe"]["loops"] == 4
    assert families["looped"]["recipe"]["coreInput"] == "prelude"
    assert families["looped"]["recipe"]["shellRule"] == "4 + core x 4 + 4"


@pytest.mark.parametrize("depth", [20, 28, 36])
def test_t4_dense_configs_match_manifest_and_flops(depth):
    cell_id = f"dense-T4-L{depth}"
    row = next(c for c in MANIFEST["cells"] if c["id"] == cell_id)
    mc, tc = load_config(REPO / f"configs/scaling/t4_dense_l{depth}.json")
    assert mc.n_layer == depth
    assert mc.n_embd == row["width"] == 64 * depth
    assert mc.n_head == row["heads"] == depth // 2
    assert tc.steps == row["estimatedUpdates"]
    assert tc.total_tokens == row["estimatedTokens"]
    per_token = theoretical_training_flops(mc)
    assert round(T4_FLOPS / (per_token * tc.global_batch_tokens)) == tc.steps
    assert abs(per_token * tc.total_tokens - T4_FLOPS) / T4_FLOPS < 1e-4


@pytest.mark.parametrize("depth", [20, 28, 36])
def test_t4_moe_configs_match_manifest_proof_and_t3_training_recipe(depth):
    cell_id = f"moe-T4-L{depth}"
    config_dir = REPO / "configs/scaling"
    model, train = load_moe_config(config_dir / f"t4_moe_l{depth}.json")
    _, t3_train = load_moe_config(config_dir / "t3_moe_l20.json")
    proof = json.loads((T4_PROOF_DIR / f"{cell_id}.json").read_text())

    assert model == load_t3_recipe(cell_id)
    assert train == replace(t3_train, total_tokens=proof["plan"]["tokens"])
    assert train.steps == proof["plan"]["updates"]


@pytest.mark.parametrize("depth", [20, 28, 36])
def test_t4_kda_dsa_configs_and_proofs_are_fresh(depth):
    cell_id = f"kda-dsa-T4-L{depth}"
    row = next(c for c in MANIFEST["cells"] if c["id"] == cell_id)
    cfg_path = REPO / f"configs/scaling/t4_kda_dsa_l{depth}.json"
    arch, train_cfg, proof_path = load_expert_config(cfg_path)
    assert arch.cell_id == cell_id
    assert arch.layers == depth
    assert arch.width == row["width"]
    assert is_manifest_cell(cell_id)
    assert train_cfg.steps == row["estimatedUpdates"]
    assert train_cfg.total_tokens == row["estimatedTokens"]
    assert proof_path is not None and (REPO / proof_path).exists()

    proof, stale = check_cell(arch, train_cfg, proof_path)
    assert stale == []
    assert proof["plan"]["updates"] == row["estimatedUpdates"]
    assert proof["plan"]["tokens"] == row["estimatedTokens"]
    assert abs(proof["plan"]["relative_error"]) < 1e-4


@pytest.mark.parametrize("cell_id", [
    "moe-T4-L20", "moe-T4-L28", "moe-T4-L36",
    "looped-T4-L20", "looped-T4-L28", "looped-T4-L36",
])
def test_t4_moe_and_looped_main_term_and_proofs(cell_id):
    row = next(c for c in MANIFEST["cells"] if c["id"] == cell_id)
    arch = load_architecture(cell_id)
    recipe = load_t3_recipe(cell_id)
    est = recipe.estimate()
    per_update = main_term_formula(arch, "joint")
    assert per_update == est["flops_per_token_main_term"] * ROWS * 2048 + SMEAR
    budget = plan(arch, {"joint": per_update}, training_flops=T4_FLOPS)
    assert budget["updates"] == row["estimatedUpdates"]
    assert budget["tokens"] == row["estimatedTokens"]
    assert abs(budget["relative_error"]) < 1e-4

    proof = json.loads((T4_PROOF_DIR / f"{cell_id}.json").read_text())
    assert proof["plan"]["updates"] == row["estimatedUpdates"]
    assert proof["plan"]["tokens"] == row["estimatedTokens"]


def test_t4_cost_proof_summary_covers_all_nine_expert_cells():
    summary = json.loads((T4_PROOF_DIR / "summary.json").read_text())
    assert summary["training_flops"] == T4_FLOPS
    expected = {c["id"] for c in MANIFEST["cells"] if c["family"] != "dense"}
    assert set(summary["cells"]) == expected
    for cell_id, entry in summary["cells"].items():
        row = next(c for c in MANIFEST["cells"] if c["id"] == cell_id)
        assert entry["updates"] == row["estimatedUpdates"]
        assert entry["tokens"] == row["estimatedTokens"]
        assert entry["manifest_estimated_updates"] == row["estimatedUpdates"]


@pytest.mark.parametrize("depth,slug", [(20, "l20-shell"), (28, "l28"), (36, "l36")])
def test_t4_looped_primary_cells_align_with_r4_configs_and_launcher(depth, slug):
    row = next(c for c in MANIFEST["cells"] if c["id"] == f"looped-T4-L{depth}")
    model_cfg, train_cfg = load_moe_config(REPO / f"configs/scaling/looped_r4_t4/{slug}.json")
    assert model_cfg.layers == depth
    assert model_cfg.pre_layers == row["preLayers"] == 4
    assert model_cfg.core_layers == row["coreLayers"] == (depth - 8) // 4
    assert model_cfg.post_layers == row["postLayers"] == 4
    assert model_cfg.loops == 4
    assert model_cfg.core_input == "prelude"
    assert train_cfg.steps == row["estimatedUpdates"]
    assert train_cfg.total_tokens == row["estimatedTokens"]

    env = dict(os.environ)
    env["R4_PYTHON"] = sys.executable
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.check_output(
        ["bash", str(REPO / "launch/scaling/looped_r4_t4.sh"), slug, "--plan"],
        cwd=str(REPO),
        env=env,
        text=True,
    )
    planned = json.loads(out)
    assert planned["model"]["layers"] == depth
    assert planned["model"]["loops"] == 4
    assert planned["model"]["core_input"] == "prelude"
    assert planned["steps"] == row["estimatedUpdates"]
    assert planned["train"]["total_tokens"] == row["estimatedTokens"]
