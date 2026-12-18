"""Explicit, data-only access to the public catalog. No Hub imports during local builds."""

import json
import re
from pathlib import Path


def hub_catalog(*, version: str | None = None, local_files_only: bool = False) -> dict:
    """Fetch verified metadata for the latest release or for a specific stable version."""
    if version is not None and not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("expected a release version such as 0.2.0")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError("install nexttransformer[hf] for the online catalog") from exc

    filename = "methods.json" if version is None else f"versions/{version}.json"
    file = hf_hub_download(
        repo_id="NextTransformer/Methods",
        repo_type="space",
        filename=filename,
        token=False,
        local_files_only=local_files_only,
    )
    data = json.loads(Path(file).read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("schema") != 1
        or not isinstance(data.get("methods"), dict)
        or not data["methods"]
        or not all(re.fullmatch(r"(dense|moe)/[a-z][a-z0-9_]*", name) for name in data["methods"])
        or not isinstance(data.get("version"), str)
        or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", data["version"])
        or (version is not None and data["version"] != version)
    ):
        raise ValueError("unexpected NextTransformer catalog or release version")
    return data
