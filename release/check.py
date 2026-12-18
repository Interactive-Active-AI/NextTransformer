"""Verify the distribution against the staged file list before uploading anything."""

import argparse
from email.parser import BytesParser
import hashlib
from pathlib import Path
import re
import tarfile
import zipfile


def check(src, dist, tag=None):
    wheel, = dist.glob("*.whl")
    archive, = dist.glob("*.tar.gz")
    files = {p.relative_to(src).as_posix(): p.read_bytes() for p in src.rglob("*") if p.is_file()}
    code = {name: content for name, content in files.items() if name.startswith("nexttransformer/")}
    with zipfile.ZipFile(wheel) as z:
        metadata, = (n for n in z.namelist() if n.endswith(".dist-info/METADATA"))
        info = BytesParser().parsebytes(z.read(metadata))
        version = info["Version"]
        if info["Name"] != "nexttransformer" or not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise ValueError("unexpected project or version")
        if tag is not None and tag != f"v{version}":
            raise ValueError(f"tag {tag} does not match version {version}")
        prefix = f"nexttransformer-{version}"
        if wheel.name != f"{prefix}-py3-none-any.whl" or archive.name != f"{prefix}.tar.gz":
            raise ValueError("unexpected distribution filenames")
        extra = {f"{prefix}.dist-info/{n}" for n in (
            "METADATA", "WHEEL", "RECORD", "licenses/LICENSE", "licenses/THIRD_PARTY_NOTICES.md"
        )}
        if sorted(z.namelist()) != sorted(set(code) | extra):
            raise ValueError("wheel contents differ from staged package")
        for name, content in code.items():
            if z.read(name) != content:
                raise ValueError(f"unexpected wheel contents in {name}")
        for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            if z.read(f"{prefix}.dist-info/licenses/{name}") != files[name]:
                raise ValueError(f"missing or changed license: {name}")
    with tarfile.open(archive) as tar:
        wanted = {f"{prefix}/{name}" for name in files} | {f"{prefix}/PKG-INFO"}
        if sorted(tar.getnames()) != sorted(wanted) or not all(m.isfile() for m in tar):
            raise ValueError("sdist contents differ from staging directory")
        for name, content in files.items():
            if tar.extractfile(f"{prefix}/{name}").read() != content:
                raise ValueError(f"unexpected sdist contents in {name}")
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dist", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    version = check(args.src, args.dist, args.tag)
    for path in sorted(args.dist.iterdir()):
        if path.suffix in {".whl", ".gz"}:
            print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name, sep="  ")
