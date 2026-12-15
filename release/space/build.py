"""Produce an offline catalog from the tested wheel, without loading any checkpoints."""

import argparse
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent


def build(release, output):
    for key in ("NEXTTRANSFORMER_METHOD_PATHS", "NEXTT_MOE_METHOD_PATHS"):
        os.environ.pop(key, None)
    os.environ.update(CUDA_VISIBLE_DEVICES="", NANOCHAT_DTYPE="float32", HF_HUB_OFFLINE="1",
                      TORCH_COMPILE_DISABLE="1")
    sys.path.insert(0, str(HERE.parent))
    from catalog import inventory

    verified = inventory(source=False)
    if verified["version"] != release["version"]:
        raise ValueError("the installed version does not match the release")

    from nexttransformer import library as nt
    from nexttransformer.models.registry import FAMILY
    import torch

    methods = {}
    for name, result in verified["methods"].items():
        kind, method = name.split("/")
        configs = {}
        for mode in (["tiny", "native"] if kind == "dense" else ["tiny"]):
            options = {"value_embeddings": "native"} if mode == "native" else {}
            model = nt.create_model(name, **options)
            tokens = torch.arange(1, 10).unsqueeze(0)
            with torch.no_grad():
                logits = model(tokens[:, :-1])
            if not logits.isfinite().all():
                raise ValueError(f"non-finite logits for {name}")
            configs[mode] = {
                "fingerprint": model.library_config.fingerprint,
                "parameters": sum(p.numel() for p in model.parameters()),
                "logits": list(logits.shape),
                "width": model.config.width,
                "layers": model.config.layers,
            }
        if configs["tiny"]["fingerprint"] != result["tiny"]:
            raise ValueError(f"preset changed for {name}")
        methods[name] = {"family": FAMILY[method] if kind == "dense" else "moe",
                         "references": result["references"], **configs}

    data = {**release, "schema": 1, "torch": verified["torch"], "methods": methods,
            "validation": "CPU FP32 forward, loss and gradients on tiny models. Meta shapes for references."}
    if find_spec("nexttransformer.hf") is not None:
        data["interfaces"] = ["native", "transformers"]
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    (output / "versions").mkdir(parents=True, exist_ok=False)
    (output / "versions" / f"{data['version']}.json").write_text(payload)
    (output / "methods.json").write_text(payload)
    for name in ("index.html", "README.md"):
        shutil.copyfile(HERE / name, output / name)
    shutil.copyfile(HERE.parents[1] / "LICENSE", output / "LICENSE")
    print(f"v{data['version']}: {len(methods)} methods, {sum(len(v['references']) for v in methods.values())} references")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(json.loads(args.release.read_text()), args.output)
