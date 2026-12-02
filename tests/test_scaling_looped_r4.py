"""Compute-matched Looped T3 research cells and their execution-only expert cache."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from nexttransformer.scaling.megatron_moe import build_model, cached_expert_weights, expert_weight_pack
from nexttransformer.scaling.moe_recipe import load_moe_config, model_record, moe_config_hash

CONFIGS = Path(__file__).resolve().parents[1] / "configs/scaling"


class LoopedR4Tests(unittest.TestCase):
    def test_budget_shapes_and_legacy_identity(self):
        hashes = set()
        for path in sorted((CONFIGS / "looped_r4").glob("*.json")):
            m, t = load_moe_config(path)
            old, old_train = load_moe_config(CONFIGS / f"t3_looped_l{m.layers}.json")
            self.assertEqual(m.pre_layers + 4 * m.core_layers + m.post_layers, m.layers)
            self.assertEqual(m.loops, 4)
            self.assertLess(m.weight_counts()["model_total"], old.weight_counts()["model_total"])
            self.assertEqual(m.estimate(), old.estimate())
            old_count = old.weight_counts()
            self.assertEqual(m.decay_reference_parameters,
                             old_count["block_total"] + old_count["embedding_and_head"] // 2)
            self.assertEqual(t, old_train)
            self.assertEqual(t.steps, m.estimate()["estimated_updates"])
            hashes.add(moe_config_hash(m, t))
        self.assertEqual(len(hashes), 6)
        legacy, tc = load_moe_config(CONFIGS / "t3_looped_l32.json")
        self.assertEqual(moe_config_hash(legacy, tc), "541e1749acaace34b845392aef4d78dd3232206d26c1bf0f027a216a45db1374")
        self.assertNotIn("core_input", model_record(legacy))
        main, _ = load_moe_config(CONFIGS / "looped_r4/l32.json")
        control, _ = load_moe_config(CONFIGS / "looped_r4/l32-embed.json")
        self.assertEqual(main.weight_counts(), control.weight_counts())
        self.assertEqual(main.estimate(), control.estimate())

    def test_context_only_at_core_entry_and_connected_to_prelude(self):
        gate = torch.tensor(2., requires_grad=True)
        idx = torch.tensor([[0]])
        def run(mode):
            base = torch.tensor(3., requires_grad=True)
            trace = []
            recipe, _ = load_moe_config(CONFIGS / "looped_r4/l32.json")
            recipe = replace(recipe.debug(), layers=10, unique_layers=4, core_layers=2,
                             core_input=mode)
            # Exercise the actual model factory while tracing the skips independently of MCore.
            with patch("nexttransformer.scaling.megatron_moe.MegatronFFN",
                       side_effect=lambda *args, **kwargs: nn.Identity()):
                m = build_model(recipe, pg_collection=None, cpu_math=True)
            m._embed_reference = lambda _: base
            def block(x, anchor, ids, physical, virtual, total):
                trace.append((physical, anchor))
                if physical == 0:
                    return x * gate
                return x + anchor
            m._block = block
            out, midpoint = m._ordinary_hidden(idx)
            self.assertEqual(midpoint.item(), 30. if mode == "prelude" else 21.)
            self.assertEqual([p for p, _ in trace], [0, 1, 2, 1, 2, 1, 2, 1, 2, 3])
            self.assertEqual([a.item() for p, a in trace if p == 1], [6. if mode == "prelude" else 3.] * 4)
            self.assertTrue(all(a is base for p, a in trace if p != 1))
            return torch.autograd.grad(out, gate)[0].item()
        self.assertEqual(run("embedding"), 3.)
        self.assertEqual(run("prelude"), 15.)

    def test_cached_bf16_packs_preserve_accumulated_master_gradients_and_expire(self):
        torch.manual_seed(12)
        experts = nn.ModuleList([nn.ModuleDict({"fc": nn.Linear(8, 4, bias=False)}) for _ in range(3)])
        owner = SimpleNamespace(step_weight_cache=None)
        examples = [torch.randn(3, 2, 8, dtype=torch.bfloat16) for _ in range(3)]
        def run(cached):
            experts.zero_grad()
            outputs = []
            def forward(x):
                w = expert_weight_pack(experts, "fc", x.dtype, owner.step_weight_cache)
                return x.bmm(w).tanh()
            with cached_expert_weights([owner] if cached else []):
                for example in examples:
                    x = example.clone().requires_grad_()
                    out = checkpoint(forward, x, use_reentrant=False)
                    out.float().sum().backward()
                    outputs.extend((out.detach(), x.grad.clone()))
                if cached:
                    self.assertEqual(len(owner.step_weight_cache), 1)
            self.assertIsNone(owner.step_weight_cache)
            return outputs + [p.grad.clone() for p in experts.parameters()]
        with patch("torch.stack", wraps=torch.stack) as stack:
            accelerated = run(True)
            self.assertEqual(stack.call_count, 1)
        for ref, actual in zip(run(False), accelerated):
            torch.testing.assert_close(ref, actual, rtol=0, atol=0)
        with torch.no_grad():
            experts[0].fc.weight.add_(1)
        changed = run(True)
        self.assertFalse(torch.equal(changed[0], accelerated[0]))
        for ref, actual in zip(run(False), changed):
            torch.testing.assert_close(ref, actual, rtol=0, atol=0)


@unittest.skipUnless(torch.cuda.is_available(), "requires the CUDA grouped GEMM backend")
class CUDAExpertCacheTests(unittest.TestCase):
    def test_grouped_gradients_with_empty_experts_and_two_backwards(self):
        from nexttransformer.scaling.megatron_moe import _CutlassGroupedMM

        torch.manual_seed(29)
        experts = nn.ModuleList([nn.ModuleDict({"fc": nn.Linear(32, 32, bias=False)})
                                 for _ in range(4)]).cuda()
        # The second expert receives no tokens in either microbatch.
        offsets = torch.tensor([8, 8, 16, 32], dtype=torch.int32, device="cuda")
        rows = torch.randn(32, 32, device="cuda", dtype=torch.bfloat16)
        owner = SimpleNamespace(step_weight_cache=None)
        def values(cached):
            experts.zero_grad()
            results = []
            with cached_expert_weights([owner] if cached else []):
                for scale in (1., .25):
                    x = (rows * scale).requires_grad_()
                    w = expert_weight_pack(experts, "fc", x.dtype, owner.step_weight_cache)
                    y = _CutlassGroupedMM.apply(x, w, offsets)
                    y.float().square().sum().backward()
                    results.extend((y.detach(), x.grad.detach().clone()))
            grads = [p.grad.clone() for p in experts.parameters()]
            self.assertEqual(torch.count_nonzero(grads[1]).item(), 0)
            return results + grads
        for ref, got in zip(values(False), values(True)):
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
