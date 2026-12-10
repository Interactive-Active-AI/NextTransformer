"""CPU coverage for lossless MoE weight release and streaming reload."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from nexttransformer.scaling import moe_release as release


HAVE_MCORE = find_spec("megatron") is not None
HAVE_SAFETENSORS = find_spec("safetensors") is not None


class TinyMoE(nn.Module):
    def __init__(self, local_n=4, *, ep_size=1):
        super().__init__()
        self.moe_recipe = SimpleNamespace(routed_experts=4)
        self.transformer = nn.ModuleDict({"wte": nn.Embedding(2, 2)})
        self.local_experts = nn.ModuleList(nn.Linear(2, 2, bias=False) for _ in range(local_n))
        for expert in self.local_experts:
            expert.weight.allreduce = ep_size == 1


class ReleaseUnitTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = {name: torch.full_like(param, i)
                       for i, (name, param) in enumerate(TinyMoE().named_parameters())}
        self.index = {"metadata": {"total_size": 16 * len(self.source)},
                      "weight_map": dict.fromkeys(self.source, "model-00001-of-00001.safetensors")}
        self.write_index()

    def write_index(self):
        (self.root / release.INDEX_NAME).write_text(json.dumps(self.index))

    def test_greedy_plan_and_invalid_inputs(self):
        source = {"c": torch.zeros(2), "b": torch.zeros(1), "a": torch.zeros(2)}
        self.assertEqual(release._plan_shards(source, 12), ([["a", "b"], ["c"]], 20))
        with self.assertRaisesRegex(ValueError, "exceeding the shard limit"):
            release._plan_shards(source, 4)
        with self.assertRaisesRegex(ValueError, "dense FP32 tensor"):
            release._plan_shards({"a": torch.ones(1, dtype=torch.float64)}, 12)
        with patch.object(release, "MAX_SHARD_BYTES", 160):
            self.assertEqual(release._plan_shards(source, 160), ([["a"], ["b"], ["c"]], 20))

    def test_ep_projection_and_in_place_copy(self):
        model = TinyMoE(2, ep_size=2)
        model.transformer.wte.bfloat16()
        original = dict(model.named_parameters())
        wanted = {"transformer.wte.weight", "local_experts.2.weight", "local_experts.3.weight"}

        def read_tensors(root, by_shard, selected):
            self.assertEqual(set(selected), wanted)
            yield from ((key, self.source[key]) for key in selected)

        with patch.object(release, "_read_tensors", read_tensors):
            release.load_sharded_weights(model, self.root, ep_rank=1, ep_size=2)
        for name, param in model.named_parameters():
            self.assertIs(param, original[name])
            self.assertEqual(param.device, torch.device("cpu"))
            self.assertEqual(param.dtype, torch.float32)
        for local_id, expert in enumerate(model.local_experts):
            self.assertTrue(torch.equal(expert.weight, self.source[f"local_experts.{local_id + 2}.weight"]))
            self.assertIs(expert.weight.allreduce, False)
        self.assertTrue(torch.equal(model.transformer.wte.weight, self.source["transformer.wte.weight"]))

    def test_rejects_invalid_ep_topology(self):
        for rank, size, count, reason in [(2, 2, 2, "ep_rank"), (0, 3, 1, "divide evenly"),
                                          (0, 2, 3, "contain 2 local experts")]:
            with self.subTest(rank=rank, size=size, count=count), self.assertRaisesRegex(ValueError, reason):
                release.load_sharded_weights(TinyMoE(count, ep_size=size), self.root, ep_rank=rank, ep_size=size)
        model = TinyMoE(2)
        with self.assertRaisesRegex(ValueError, "allreduce=False"):
            release.load_sharded_weights(model, self.root, ep_size=2)

    def test_rejects_invalid_index_and_tensor(self):
        key = "local_experts.0.weight"
        shard = self.index["weight_map"].pop(key)
        self.index["weight_map"]["unexpected"] = shard
        self.write_index()
        with self.assertRaisesRegex(ValueError, "missing=.*local_experts.0.weight.*extra=.*unexpected"):
            release.load_sharded_weights(TinyMoE(), self.root)
        del self.index["weight_map"]["unexpected"]
        self.index["weight_map"][key] = "../" + shard
        self.write_index()
        with self.assertRaisesRegex(ValueError, "invalid shard name"):
            release.load_sharded_weights(TinyMoE(), self.root)
        self.index["weight_map"][key] = shard
        self.write_index()

        for tensor, reason in [(torch.zeros(2, 2, dtype=torch.float64), "FP32"),
                               (torch.zeros(4), "shape mismatch")]:
            with self.subTest(reason=reason), patch.object(release, "_read_tensors", return_value=[(key, tensor)]):
                with self.assertRaisesRegex(ValueError, reason):
                    release.load_sharded_weights(TinyMoE(), self.root)
        with patch.object(release, "_read_tensors", return_value=[(key, self.source[key])] * 2):
            with self.assertRaisesRegex(ValueError, "duplicate weight"):
                release.load_sharded_weights(TinyMoE(), self.root)
        with patch.object(release, "_read_tensors", return_value=[]):
            with self.assertRaisesRegex(ValueError, "loaded parameters key mismatch"):
                release.load_sharded_weights(TinyMoE(), self.root)

    def test_verifier_checks_bits_and_total_size(self):
        key = "local_experts.0.weight"
        reloaded = {name: tensor.clone() for name, tensor in self.source.items()}
        self.source[key][0, 0] = -0.0
        reloaded[key][0, 0] = 0.0
        with patch.object(release, "_read_tensors", side_effect=lambda *args: iter(reloaded.items())):
            with self.assertRaisesRegex(ValueError, "bitwise mismatch"):
                release.verify_sharded_weights(self.source, self.root)
            reloaded[key][0, 0] = -0.0
            release.verify_sharded_weights(self.source, self.root)
            self.index["metadata"]["total_size"] += 1
            self.write_index()
            with self.assertRaisesRegex(ValueError, "reports .* bytes, verified"):
                release.verify_sharded_weights(self.source, self.root)


@unittest.skipUnless(HAVE_SAFETENSORS, "optional safetensors package is not installed")
class SafetensorsTests(unittest.TestCase):
    def test_deterministic_shards_and_bitwise_roundtrip(self):
        from safetensors import safe_open

        signed_zero_and_nan = torch.tensor([-2147483648, 2143289345], dtype=torch.int32).view(torch.float32)
        source = {"c": torch.tensor(1.0), "b": torch.arange(6.0)[::2], "a": signed_zero_and_nan}
        with TemporaryDirectory() as tmp:
            root, second = Path(tmp) / "first", Path(tmp) / "second"
            index = release.write_sharded_weights(source, root, max_shard_bytes=16)
            release.write_sharded_weights(dict(reversed(list(source.items()))), second, max_shard_bytes=16)
            first_shard, last_shard = (f"model-{i:05d}-of-00002.safetensors" for i in (1, 2))
            self.assertEqual(index, {"metadata": {"total_size": 24},
                                     "weight_map": {"a": first_shard, "b": last_shard, "c": last_shard}})
            for path in root.iterdir():
                self.assertEqual(path.read_bytes(), (second / path.name).read_bytes())
                if path.suffix == ".safetensors":
                    with safe_open(path, framework="pt", device="cpu") as shard:
                        self.assertEqual(shard.metadata(), {"format": "pt"})
            release.verify_sharded_weights(source, root)
            source["a"][0] = 0.0
            with self.assertRaisesRegex(ValueError, "bitwise mismatch at a"):
                release.verify_sharded_weights(source, root)


@unittest.skipUnless(HAVE_MCORE and HAVE_SAFETENSORS, "requires Megatron-Core and safetensors")
class MegatronReleaseTests(unittest.TestCase):
    def test_build_model_fp32_logits_and_expert_projection(self):
        from nexttransformer.scaling.megatron_moe import MasterLinear, build_model, cpu_process_groups, transformer_config
        from nexttransformer.scaling.moe_recipe import load_t3_recipe

        recipe = load_t3_recipe().debug(routed_experts=4)
        with TemporaryDirectory() as tmp, cpu_process_groups() as groups, torch.no_grad():
            reference = build_model(recipe, pg_collection=groups, cpu_math=True).eval()
            reference.transformer.wte.float()
            torch.manual_seed(17)
            for param in reference.parameters():
                param.normal_(std=0.05)
            source = reference.state_dict()
            release.write_sharded_weights(source, tmp, max_shard_bytes=16_384)
            release.verify_sharded_weights(source, tmp)

            restored = build_model(recipe, pg_collection=groups, cpu_math=True).eval()
            restored.transformer.wte.bfloat16()
            release.load_sharded_weights(restored, tmp)
            self.assertEqual(restored.transformer.wte.weight.dtype, torch.float32)
            for name, param in restored.named_parameters():
                self.assertEqual(param.device, torch.device("cpu"))
                self.assertTrue(torch.equal(param.reshape(-1).view(torch.uint8), source[name].reshape(-1).view(torch.uint8)))
            tokens = torch.arange(recipe.sequence_len).unsqueeze(0)
            expected = reference(tokens)
            self.assertTrue(torch.isfinite(expected).all())
            self.assertTrue(torch.equal(restored(tokens).reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8)))

            # Exercise the real MCore layer layout with the adapter's EP expert linears on CPU.
            config = transformer_config(recipe, cpu=True, expert_parallel_size=2)
            for block in restored.transformer.h[1:]:
                experts = block.mlp.engine.experts
                experts.local_experts = experts.local_experts[:2]
                for expert in experts.local_experts:
                    for name in ("linear_fc1", "linear_fc2"):
                        out_features, in_features = getattr(expert, name).weight.shape
                        setattr(expert, name, MasterLinear(in_features, out_features, config=config,
                                                           init_method=nn.init.zeros_, is_expert=True))
            release.load_sharded_weights(restored, tmp, ep_rank=1, ep_size=2)
            for name, param in restored.named_parameters():
                if ".local_experts." in name:
                    prefix, rest = name.split(".local_experts.")
                    index, suffix = rest.split(".", 1)
                    source_name = f"{prefix}.local_experts.{int(index) + 2}.{suffix}"
                    self.assertTrue(torch.equal(param, source[source_name]))
                    self.assertEqual(param.device, torch.device("cpu"))
                    self.assertIs(param.allreduce, False)
