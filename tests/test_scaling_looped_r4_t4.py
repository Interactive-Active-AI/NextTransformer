"""Validation tests for T4 (2.30e20 FLOPs) four-pass Looped R4 configurations."""
import math
from pathlib import Path
import unittest

from nexttransformer.scaling.moe_recipe import MoERecipe, load_moe_config, moe_config_hash

CONFIGS = Path(__file__).resolve().parents[1] / "configs/scaling"
T4_FLOPS = 230_000_000_000_000_000_000


class LoopedR4T4Tests(unittest.TestCase):
    def test_t4_budget_shapes_and_t3_continuity(self):
        paths = sorted((CONFIGS / "looped_r4_t4").glob("*.json"))
        self.assertEqual(len(paths), 7)
        hashes = set()
        for path in paths:
            m, t = load_moe_config(path)
            self.assertEqual(m.family, "looped")
            self.assertEqual(m.loops, 4)
            self.assertEqual(m.core_input, "prelude")
            self.assertEqual(m.core_residual_scale, 0.5)
            self.assertEqual(m.training_flops, T4_FLOPS)
            self.assertEqual(m.width, 64 * m.layers)
            self.assertEqual(m.heads, m.layers // 2)
            self.assertEqual(m.expert_width, m.width // 4)
            self.assertEqual(m.pre_layers + 4 * m.core_layers + m.post_layers, m.layers)
            self.assertEqual(m.unique_layers, m.pre_layers + m.core_layers + m.post_layers)
            est = m.estimate()
            self.assertEqual(t.steps, est["estimated_updates"])
            self.assertEqual(t.total_tokens, est["estimated_tokens"])
            rel_err = abs(est["flops_per_token_main_term"] * t.total_tokens - T4_FLOPS) / T4_FLOPS
            self.assertLess(rel_err, 0.001)
            # Verify decay_reference_parameters matches R2 unique denominator at depth L
            p = math.floor(m.layers / 8 + 0.5)
            c = m.layers // 2 - p
            r2 = MoERecipe(
                layers=m.layers, width=m.width, heads=m.heads, vocab_size=m.vocab_size,
                sequence_len=m.sequence_len, routed_experts=m.routed_experts, top_k=m.top_k,
                expert_width=m.expert_width, seed=m.seed, global_batch_tokens=m.global_batch_tokens,
                training_flops=T4_FLOPS, cell_id=f"r2-L{m.layers}", family="looped",
                unique_layers=2 * p + c, loops=2, pre_layers=p, core_layers=c, post_layers=p,
                core_residual_scale=0.5,
            )
            wc = r2.weight_counts()
            self.assertEqual(m.decay_reference_parameters, wc["block_total"] + wc["embedding_and_head"] // 2)
            # Verify exact cross-tier continuity with matching T3 cells
            t3_match = CONFIGS / "looped_r4" / path.name
            if t3_match.exists():
                m3, t3 = load_moe_config(t3_match)
                self.assertEqual(m.weight_counts(), m3.weight_counts())
                self.assertEqual(m.decay_reference_parameters, m3.decay_reference_parameters)
                self.assertEqual(m.pre_layers, m3.pre_layers)
                self.assertEqual(m.core_layers, m3.core_layers)
                self.assertEqual(m.post_layers, m3.post_layers)
                self.assertAlmostEqual(t.total_tokens / t3.total_tokens, 2.3, places=3)
            hashes.add(moe_config_hash(m, t))
        self.assertEqual(len(hashes), 7)
