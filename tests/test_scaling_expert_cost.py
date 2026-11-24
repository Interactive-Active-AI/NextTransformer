"""The T3 expert-family cost audit: the main term reproduces the published conventions exactly."""
import json
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from nexttransformer.models.native.model import build_model as native_model, theoretical_training_flops
from nexttransformer.protocol.compute import attention_rules
from nexttransformer.scaling.config import load_config
from nexttransformer.scaling.expert_cost import (ROWS, ScalingLedger, audit, kda_chunk_main_term, main_term_formula,
                                                 plan, stages)
from nexttransformer.scaling.expert_model import load_architecture
from nexttransformer.scaling.moe_recipe import load_t3_recipe

REPO = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((REPO / "configs/scaling/t3.json").read_text())
FULL_ATTENTION_CELLS = [c["id"] for c in MANIFEST["cells"] if c["family"] in ("moe", "looped")]
SMEAR = 6 * 24 * ROWS * 2047   # the smear gate runs on T - 1 positions; the manifest estimates omit it


@pytest.mark.parametrize("cell", ["moe-T3-L20", "looped-T3-L20", "kda-dsa-T3-L20"])
def test_audited_graph_equals_the_hand_derived_main_term(cell):
    """Debug widths over three 64-token chunks plus a partial one: first, middle and last chunk all occur.

    Width 96 keeps the expert rows 16-byte aligned, which the grouped GEMM's fake-tensor kernel requires.
    """
    arch = load_architecture(cell).debug(sequence_len=200, width=96)
    for stage in stages(arch):
        report = audit(arch, stage, rows=2)
        assert not report["unknown"]
        assert report["main_term"]["total"] == main_term_formula(arch, stage, rows=2)
        # Causal pairs and required edges never exceed the rectangular shapes.
        assert report["matrix_total"] < report["main_term"]["total"]


@pytest.mark.parametrize("cell", FULL_ATTENTION_CELLS)
def test_main_term_reproduces_the_manifest_budget(cell):
    """Vanilla MoE and Looped: the formula the audit is checked against is the manifest's estimate."""
    arch = load_architecture(cell)
    recipe = load_t3_recipe(cell).estimate()
    per_update = main_term_formula(arch, "joint")
    assert per_update == recipe["flops_per_token_main_term"] * ROWS * 2048 + SMEAR
    row = next(c for c in MANIFEST["cells"] if c["id"] == cell)
    budget = plan(arch, {"joint": per_update})
    assert budget["updates"] == row["estimatedUpdates"] and budget["tokens"] == row["estimatedTokens"]
    assert abs(budget["relative_error"]) < 1e-4


def test_main_term_reproduces_the_published_dense_record():
    """The counter, run on the native Dense T3-L20 graph, gives the record's theoretical cost."""
    mc, tc = load_config(REPO / "configs/scaling/t3_dense_l20.json")
    ledger = ScalingLedger()
    with FakeTensorMode(allow_non_fake_inputs=True):
        model = native_model(mc, torch.device("cpu"))
        model.train()
        x = torch.zeros((ROWS, mc.sequence_len), dtype=torch.long)
        with attention_rules(model, ledger, "joint"), ledger:
            loss = model(x, x)["loss"]
            ledger.phase = "backward"
            loss.backward()
    record = json.loads((REPO / "results/scaling/runs/dense-T3-L20.json").read_text())["training"]
    per_token = ledger.scaling_report()["main_term"]["total"] / (ROWS * mc.sequence_len)
    # The native estimate charges the smear gate on all T positions, the graph on T - 1.
    assert abs(per_token - theoretical_training_flops(mc)) < 1
    assert abs(per_token / 1e9 - record["theoreticalGflopsPerToken"]) < 1e-9
    assert round(1e20 / (per_token * tc.global_batch_tokens)) == record["steps"]


def test_kda_chunk_term_counts_whole_chunks():
    one = kda_chunk_main_term(64, 64, 128)
    assert kda_chunk_main_term(65, 64, 128) == kda_chunk_main_term(128, 64, 128) > one


def test_hybrid_budget_fixes_burn_in_then_sparse_updates():
    arch = load_architecture("kda-dsa-T3-L20")
    budget = plan(arch, {"burnin": 3 * 10**15, "sparse": 2 * 10**15})
    assert budget["stage_updates"]["burnin"] == 512
    assert budget["stage_updates"]["sparse"] == round((1e20 - 512 * 3e15) / 2e15)
    assert budget["updates"] == sum(budget["stage_updates"].values())
    assert abs(budget["relative_error"]) < 1e-4
