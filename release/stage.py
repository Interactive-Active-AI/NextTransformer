"""Stage tracked model sources and presets for the standalone Python distribution."""

import argparse
import ast
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
# Only these paths can enter a release. Exclude data tools, experiments and evidence.
SOURCES = [
    "nexttransformer/__init__.py", "nexttransformer/library", "nexttransformer/methods",
    "nexttransformer/hf", "nexttransformer/layers",
    "nexttransformer/models", "nexttransformer/protocol/__init__.py", "nexttransformer/protocol/spec.py",
    "nexttransformer/runtime/__init__.py", "nexttransformer/runtime/checkpoint.py",
    "nexttransformer/runtime/files.py", "nexttransformer/runtime/process.py",
    "nanochat/__init__.py", "nanochat/common.py", "nanochat/flash_attention.py", "nanochat/optim.py",
    "moe/__init__.py", "moe/budgets.py", "moe/compute.py", "moe/model.py", "moe/optim.py",
    "moe/plugins.py", "moe/spec.py", "moe/methods", "moe/configs",
    "flash_residuals/__init__.py", "flash_residuals/ops", "flash_residuals/modules", "flash_residuals/utils",
    "configs",
    ":(exclude)configs/native", ":(exclude)configs/scaling",
]
PRIVATE = {"moe": "nexttransformer._moe", "nanochat": "nexttransformer._nanochat", "flash_residuals": "nexttransformer._flash_residuals"}


def relocate(source):
    """Change only absolute imports of the two internal packages, preserving source lines."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in PRIVATE for alias in node.names):
                raise ValueError("use a from-import for private release dependencies")
        if not isinstance(node, ast.ImportFrom) or node.level:
            continue
        root, _, tail = node.module.partition(".")
        if root in PRIVATE:
            module = PRIVATE[root] + ("." + tail if tail else "")
            lines[node.lineno - 1] = lines[node.lineno - 1].replace("from " + node.module, "from " + module, 1)
            node.module = module
    result = "".join(lines)
    if ast.dump(ast.parse(result)) != ast.dump(tree):
        raise ValueError("unexpected change outside import paths")
    return result


def stage(directory):
    directory.mkdir(parents=True, exist_ok=False)
    # Hatchling otherwise includes the first .gitignore it finds in a parent directory.
    (directory / ".gitignore").write_text("__pycache__/\n*.pyc\n", encoding="utf-8")
    for path in ("release/pyproject.toml", "release/README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copyfile(ROOT / path, directory / Path(path).name)
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *SOURCES], cwd=ROOT)
    # Keep the licenses shipped alongside adapted method implementations.
    paths = {name for name in files.decode().split("\0")
             if Path(name).suffix in {".py", ".json"} or Path(name).name == "LICENSE"}
    for name in sorted(paths):
        src = ROOT / name
        # Some MoE variants share a tracked implementation through a relative symlink.
        target = src.resolve()
        if not target.is_relative_to(ROOT) or target.relative_to(ROOT).as_posix() not in paths:
            raise ValueError(f"source outside release tree: {name}")
        root, path = name.split("/", 1)
        prefix = "nexttransformer/library/configs" if root == "configs" else PRIVATE.get(root, root).replace(".", "/")
        dest = directory / prefix / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".py":
            dest.write_text(relocate(src.read_text(encoding="utf-8")), encoding="utf-8")
        else:
            shutil.copyfile(src, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="new, empty staging path")
    stage(parser.parse_args().directory)
