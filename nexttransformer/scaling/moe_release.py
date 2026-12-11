"""Write, verify, and stream lossless FP32 MoE release weights."""
import gc
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import torch


MAX_SHARD_BYTES = 4_800_000_000
INDEX_NAME = "model.safetensors.index.json"
_SHARD_NAME = re.compile(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors")
_EXPERT_KEY = re.compile(r"((?:.*\.)?local_experts\.)([0-9]+)(\..+)")
_HEADER_OVERHEAD = 64  # Length prefix, format metadata, and alignment padding.


def _plan_shards(state_dict, max_shard_bytes):
    if type(max_shard_bytes) is not int or not 0 < max_shard_bytes <= MAX_SHARD_BYTES:
        raise ValueError(f"max_shard_bytes must be between 1 and {MAX_SHARD_BYTES}")
    if not state_dict:
        raise ValueError("expected a nonempty FP32 state dict")
    if any(not isinstance(key, str) or not key or key == "__metadata__" for key in state_dict):
        raise ValueError("invalid safetensors tensor name")

    shards = [[]]
    shard_size = total_size = 0
    header_size = _HEADER_OVERHEAD
    for key in sorted(state_dict):
        tensor = state_dict[key]
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32
                or tensor.layout != torch.strided or tensor.is_meta):
            raise ValueError(f"expected a dense FP32 tensor at {key}")
        size = tensor.numel() * tensor.element_size()
        # Bound the header using the longest possible offsets and JSON escapes.
        entry = {key: {"dtype": "F32", "shape": list(tensor.shape),
                       "data_offsets": [MAX_SHARD_BYTES, MAX_SHARD_BYTES]}}
        entry_size = len(json.dumps(entry, separators=(",", ":")))
        if size > max_shard_bytes or size + entry_size + _HEADER_OVERHEAD > MAX_SHARD_BYTES:
            raise ValueError(f"tensor {key} requires {size} bytes, exceeding the shard limit")
        if (shard_size + size > max_shard_bytes
                or shard_size + size + header_size + entry_size > MAX_SHARD_BYTES):
            shards.append([])
            shard_size = 0
            header_size = _HEADER_OVERHEAD
        shards[-1].append(key)
        shard_size += size
        header_size += entry_size
        total_size += size
    if len(shards) > 99_999:
        raise ValueError("shard count exceeds the five-digit filename format")
    return shards, total_size


def write_sharded_weights(state_dict, repo_dir, *, max_shard_bytes=MAX_SHARD_BYTES):
    """Write FP32 shards in a new or empty directory and return their index.

    The optional limit counts tensor data. Every file, including its header,
    also stays within MAX_SHARD_BYTES.
    """
    from safetensors.torch import save_file

    shards, total_size = _plan_shards(state_dict, max_shard_bytes)
    root = Path(repo_dir)
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"weight destination must be empty: {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    index = {"metadata": {"total_size": total_size}, "weight_map": {}}
    with TemporaryDirectory(dir=root.parent) as tmp:
        staged = Path(tmp) / "weights"
        staged.mkdir()
        for number, keys in enumerate(shards, 1):
            filename = f"model-{number:05d}-of-{len(shards):05d}.safetensors"
            path = staged / filename
            shard = {key: state_dict[key].detach().cpu().contiguous() for key in keys}
            save_file(shard, path, metadata={"format": "pt"})
            del shard
            gc.collect()
            if path.stat().st_size > MAX_SHARD_BYTES:
                raise ValueError(f"serialized shard exceeds the size limit: {filename}")
            index["weight_map"].update(dict.fromkeys(keys, filename))
        (staged / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        staged.rename(root)
    return index


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate index key: {key}")
        obj[key] = value
    return obj


def _read_index(root):
    index = json.loads((root / INDEX_NAME).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(index, dict) or index.keys() != {"metadata", "weight_map"}:
        raise ValueError("invalid sharded weights index")
    metadata = index["metadata"]
    if (not isinstance(metadata, dict) or metadata.keys() != {"total_size"}
            or type(metadata["total_size"]) is not int or metadata["total_size"] < 0):
        raise ValueError("invalid sharded weights total_size")
    weight_map = index["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("invalid sharded weights weight_map")
    by_shard = {}
    for key, filename in weight_map.items():
        if not isinstance(filename, str) or not _SHARD_NAME.fullmatch(filename):
            raise ValueError(f"invalid shard name for {key}: {filename!r}")
        by_shard.setdefault(filename, set()).add(key)
    return weight_map.keys(), by_shard, metadata["total_size"]


def _check_keys(actual, expected, label):
    if actual != expected:
        missing = sorted(expected - actual)[:3]
        extra = sorted(actual - expected)[:3]
        raise ValueError(f"{label} key mismatch: missing={missing}, extra={extra}")


def _read_tensors(root, by_shard, selected):
    from safetensors import safe_open

    for filename, keys in sorted(by_shard.items()):
        with safe_open(root / filename, framework="pt", device="cpu") as shard:
            _check_keys(set(shard.keys()), keys, filename)
            if shard.metadata() != {"format": "pt"}:
                raise ValueError(f"invalid safetensors metadata in {filename}")
            for key in sorted(keys & selected):
                yield key, shard.get_tensor(key)


def _check_tensor(key, tensor, destination):
    if tensor.dtype != torch.float32 or destination.dtype != torch.float32:
        raise ValueError(f"expected FP32 source and destination at {key}")
    if tensor.shape != destination.shape:
        raise ValueError(f"shape mismatch at {key}: {tensor.shape} vs {destination.shape}")


def verify_sharded_weights(state_dict, repo_dir):
    """Raise on any discrepancy between the release weights and the original FP32 tensors."""
    root = Path(repo_dir)
    keys, by_shard, total_size = _read_index(root)
    _check_keys(keys, state_dict.keys(), "index")
    verified_size = 0
    for key, tensor in _read_tensors(root, by_shard, keys):
        original = state_dict[key]
        _check_tensor(key, tensor, original)
        if not torch.equal(tensor.reshape(-1).view(torch.uint8),
                           original.detach().cpu().reshape(-1).contiguous().view(torch.uint8)):
            raise ValueError(f"bitwise mismatch at {key}")
        verified_size += tensor.numel() * tensor.element_size()
        del tensor
    if verified_size != total_size:
        raise ValueError(f"index reports {total_size} bytes, verified {verified_size}")


def _project_parameters(model, params, ep_rank, ep_size):
    if type(ep_rank) is not int or type(ep_size) is not int or not 0 <= ep_rank < ep_size:
        raise ValueError("expected 0 <= ep_rank < ep_size")
    routed = model.moe_recipe.routed_experts
    if routed % ep_size:
        raise ValueError("routed experts must divide evenly across expert ranks")
    local_n = routed // ep_size
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] == "local_experts" and len(module) != local_n:
            raise ValueError(f"{name} must contain {local_n} local experts")

    selected, expected = {}, set()
    total_size = 0
    for name, param in params.items():
        expert = _EXPERT_KEY.fullmatch(name)
        global_keys = [name]
        if expert:
            prefix, index, suffix = expert.groups()
            local_id = int(index)
            if local_id >= local_n or str(local_id) != index:
                raise ValueError(f"invalid local expert ID at {name}")
            if ep_size > 1 and getattr(param, "allreduce", None) is not False:
                raise ValueError(f"expected allreduce=False at {name}")
            global_keys = [f"{prefix}{rank * local_n + local_id}{suffix}" for rank in range(ep_size)]
        expected.update(global_keys)
        selected[global_keys[ep_rank] if expert else name] = param
        total_size += 4 * param.numel() * len(global_keys)
    return selected, expected, total_size


def load_sharded_weights(model, repo_dir, *, ep_rank=0, ep_size=1):
    """Copy the release weights in place, loading only experts owned by this rank."""
    root = Path(repo_dir)
    keys, by_shard, index_size = _read_index(root)
    devices = {name: param.device for name, param in model.named_parameters()}
    model.transformer.wte.float()
    params = dict(model.named_parameters())
    selected, expected, total_size = _project_parameters(model, params, ep_rank, ep_size)
    _check_keys(keys, expected, "index")
    if total_size != index_size:
        raise ValueError(f"index reports {index_size} bytes, expected {total_size}")
    if any(param.is_meta for param in params.values()):
        raise ValueError("materialize the model parameters before loading weights")

    loaded = set()
    with torch.no_grad():
        for key, tensor in _read_tensors(root, by_shard, selected.keys()):
            if key in loaded:
                raise ValueError(f"duplicate weight for {key}")
            param = selected[key]
            _check_tensor(key, tensor, param)
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))
            loaded.add(key)
            del tensor
    _check_keys(loaded, selected.keys(), "loaded parameters")
    for name, param in model.named_parameters():
        if param.device != devices[name]:
            raise ValueError(f"device changed while loading {name}")
        if ep_size > 1 and _EXPERT_KEY.fullmatch(name) and getattr(param, "allreduce", None) is not False:
            raise ValueError(f"allreduce changed while loading {name}")
