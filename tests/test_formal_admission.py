"""The formal entry point refuses research-only methods; research use keeps working.

InfLLM-v2 and SALA gather sparse attention that the cost ledger bills through its generic matrix
operators rather than the edge-exact rule it applies to the built-in sparse kinds. Until an
accounting rule is agreed with the maintainers (issue #107), they are research-only: a formal run
must not start, but research admission, tests and pilots keep working.
"""
import json

import pytest
import torch

from nexttransformer.protocol.admission import RESEARCH_ONLY_METHODS, admit_config, formal_admission
from nexttransformer.protocol.spec import config_path

AUDITED_TORCH = json.loads(config_path("dense").read_text())["calibration"]["torch"]


@pytest.mark.parametrize("method", ["infllm_v2", "sala"])
def test_formal_admission_refuses_research_only_methods(method):
    with pytest.raises(ValueError) as exc:
        formal_admission(config_path(method))
    message = str(exc.value)
    assert method in message
    assert "research-only" in message
    assert "accounting rule" in message


def test_only_infllm_v2_and_sala_are_research_only():
    assert RESEARCH_ONLY_METHODS == frozenset(("infllm_v2", "sala"))


@pytest.mark.skipif(torch.__version__ != AUDITED_TORCH, reason=f"cost proofs were audited with PyTorch {AUDITED_TORCH}")
@pytest.mark.parametrize("method", ["infllm_v2", "sala"])
def test_research_admission_still_accepts_research_only_methods(method):
    # Research use (tests, pilots, ordinary training scripts) keeps working: the fail-closed
    # theory-evidence check `admit_config` is unchanged and does not refuse these methods.
    admit_config(config_path(method))


@pytest.mark.skipif(torch.__version__ != AUDITED_TORCH, reason=f"cost proofs were audited with PyTorch {AUDITED_TORCH}")
@pytest.mark.parametrize("method", ["dense_full", "gdn"])
def test_formal_admission_accepts_admitted_methods(method):
    formal_admission(config_path(method))
