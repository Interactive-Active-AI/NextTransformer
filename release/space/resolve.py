"""Select the latest public wheel only after its tag passed the PyPI round-trip job."""

import json
from pathlib import Path
import re
import subprocess
from urllib.request import urlopen


def github(endpoint):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{{owner}}/{{repo}}/actions/{endpoint}"]))


def verified_run(revision):
    runs = github(f"workflows/publish.yml/runs?event=push&head_sha={revision}&status=success")
    for run in runs["workflow_runs"]:
        if run["head_sha"] != revision:
            continue
        jobs = github(f"runs/{run['id']}/jobs")["jobs"]
        passed = {j["name"] for j in jobs if j["conclusion"] == "success"}
        if {"publish", "verify-index"} <= passed:
            return run["id"]
    raise RuntimeError("no verified PyPI release for this commit")


if __name__ == "__main__":
    with urlopen("https://pypi.org/pypi/nexttransformer/json", timeout=30) as response:
        info = json.load(response)
    version = info["info"]["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("expected a stable version")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}"], text=True
    ).strip()
    run_id = verified_run(revision)
    name = f"nexttransformer-{version}-py3-none-any.whl"
    wheel, = (f for f in info["urls"] if f["filename"] == name and not f["yanked"])
    digest = wheel["digests"]["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("expected the published wheel digest")
    release = {"version": version, "revision": revision, "wheel_sha256": digest, "run_id": run_id}
    Path("release.json").write_text(json.dumps(release))
    Path("wheel.txt").write_text(f"nexttransformer=={version} --hash=sha256:{digest}\n")
    print(f"Verified v{version} at {revision} with release run {run_id}")
