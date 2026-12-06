"""InfLLM-v2 and SALA are research-only: research admission is unchanged and the cards say so.

Their gathered sparse attention is billed by the cost ledger's generic matrix operators rather than
the edge-exact rule it applies to the built-in sparse kinds, so no formal 49B-token run is claimed
for either method. This branch declares that status on the model cards and in the source notes, and
leaves research admission (`admit_config`), tests, pilots and ordinary training scripts unchanged.
"""
import json
from pathlib import Path

import pytest
import torch

from nexttransformer.protocol.admission import admit_config
from nexttransformer.protocol.spec import config_path

ROOT = Path(__file__).resolve().parents[1]
AUDITED_TORCH = json.loads(config_path("dense").read_text())["calibration"]["torch"]


@pytest.mark.skipif(torch.__version__ != AUDITED_TORCH, reason=f"cost proofs were audited with PyTorch {AUDITED_TORCH}")
@pytest.mark.parametrize("method", ["infllm_v2", "sala"])
def test_research_admission_accepts_research_only_methods(method):
    # Research use (tests, pilots, ordinary training scripts) keeps working: the fail-closed
    # theory-evidence check `admit_config` accepts both configurations.
    admit_config(config_path(method))


@pytest.mark.parametrize("method", ["infllm_v2", "sala"])
def test_model_cards_declare_the_research_only_status(method):
    card = json.loads((ROOT / "results" / "methods" / f"{method}.json").read_text())
    # No formal result is claimed: the card stays pending and its limitations field states the
    # research-only (not admitted for a formal run) status.
    assert card.get("status") == "pending"
    assert "not admitted for a formal run" in card.get("limitations", "")
