"""Compare the source registry and installed models in separate, isolated processes."""

import argparse
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def snapshot(model, torch):
    """Digest initial state and one deterministic CPU step, including gradients."""
    digest = hashlib.sha256()

    def add(key, tensor):
        value = tensor.detach().cpu().contiguous()
        if not value.isfinite().all():
            raise ValueError(f"non-finite tensor: {key}")
        digest.update(str((key, value.dtype, value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())

    for key, tensor in model.state_dict().items():
        add(key, tensor)
    torch.manual_seed(501)
    tokens = torch.arange(1, min(model.config.sequence_len, 16) + 2).unsqueeze(0)
    x, targets = tokens[:, :-1], tokens[:, 1:]
    with torch.no_grad():
        add("logits", model(x))
    loss = model(x, targets=targets)
    add("loss", loss)
    loss.backward()
    for key, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                raise ValueError(f"missing gradient: {key}")
            add(key, param.grad)
    return digest.hexdigest()


def inventory(source):
    if source:
        sys.path.insert(0, str(ROOT))
    else:
        for dep in ("pyarrow", "rustbpe", "tiktoken", "datasets", "transformers", "wandb",
                    "huggingface_hub", "kernels", "fla", "moe", "nanochat"):
            if util.find_spec(dep) is not None:
                raise RuntimeError(f"expected a clean environment without {dep}")

    import nexttransformer
    from nexttransformer import library as nt

    names = nt.list_models()
    if "torch" in sys.modules or not names or len(names) != len(set(names)):
        raise RuntimeError("invalid or non-lazy registry")
    if not source:
        package = metadata.distribution("nexttransformer")
        entry = package.locate_file("nexttransformer/__init__.py")
        if not entry.samefile(nexttransformer.__file__) or package.version != nexttransformer.__version__:
            raise RuntimeError("module and distribution do not match")

    import torch
    torch.set_num_threads(1)
    methods = {}
    for name in names:
        dense = name.startswith("dense/")
        cfg = nt.create_config(name)
        if dense and cfg.model.value_embeddings:
            raise ValueError(f"standard VE enabled by default for {name}")
        record = {"tiny": cfg.fingerprint, "step": snapshot(nt.create_model(cfg), torch)}
        if dense:
            record["native_step"] = snapshot(nt.create_model(name, value_embeddings="native"), torch)
        tracks = [None] if dense else nt.reference_tracks(name)
        if not tracks:
            raise ValueError(f"missing reference for {name}")
        record["references"] = {}
        for track in tracks:
            ref = nt.reference_config(name, track=track)
            model = nt.create_model(ref, device="meta")
            if not all(p.is_meta for p in model.parameters()):
                raise ValueError(f"materialized reference for {name}")
            record["references"][track or "default"] = {
                "config": ref.fingerprint, "parameters": sum(p.numel() for p in model.parameters())
            }
        methods[name] = record
    return {"version": nexttransformer.__version__, "torch": torch.__version__, "methods": methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", action="store_true")
    args = parser.parse_args()
    for key in ("NEXTTRANSFORMER_METHOD_PATHS", "NEXTT_MOE_METHOD_PATHS"):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES="", NANOCHAT_DTYPE="float32", HF_HUB_OFFLINE="1",
                      TORCH_COMPILE_DISABLE="1")
    catalog = inventory(args.source)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    catalog.update(revision=revision, schema=1, validation="CPU FP32 tiny forward/backward and meta reference")
    methods = catalog["methods"]
    print(f"{len(methods)} methods, {sum(len(m['references']) for m in methods.values())} references")
    args.output.write_text(json.dumps(catalog, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
