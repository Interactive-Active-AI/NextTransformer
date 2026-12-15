"""Select the latest public wheel only after its tag passed the PyPI round-trip job."""

import json
import re
import subprocess
from pathlib import Path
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


def latest_version(tags):
    """Compare stable tags numerically. An unverified tag must never promote an older wheel."""
    versions = [tag[1:] for tag in tags if re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag)]
    if not versions:
        raise ValueError("no stable release tags")
    return max(versions, key=lambda value: tuple(map(int, value.split("."))))


def verified_wheel(version, info):
    if info["info"]["version"] != version:
        raise ValueError("PyPI version differs from the release tag")
    name = f"nexttransformer-{version}-py3-none-any.whl"
    wheel, = (f for f in info["urls"] if f["filename"] == name and not f["yanked"])
    digest = wheel["digests"]["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("expected the published wheel digest")
    url = wheel["url"]
    if not re.fullmatch(r"https://files\.pythonhosted\.org/packages/[a-f0-9/]+/" + re.escape(name), url):
        raise ValueError("unexpected PyPI wheel URL")
    return url, digest


if __name__ == "__main__":
    # During propagation both the project JSON and the simple index can still show the last release.
    version = latest_version(subprocess.check_output(["git", "tag", "--list", "v*"], text=True).splitlines())
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"refs/tags/v{version}^{{commit}}"], text=True
    ).strip()
    run_id = verified_run(revision)
    with urlopen(f"https://pypi.org/pypi/nexttransformer/{version}/json", timeout=30) as response:
        url, digest = verified_wheel(version, json.load(response))
    release = {"version": version, "revision": revision, "wheel_sha256": digest, "run_id": run_id}
    Path("release.json").write_text(json.dumps(release))
    Path("wheel.txt").write_text(f"{url} --hash=sha256:{digest}\n")
    print(f"Verified v{version} at {revision} with release run {run_id}")
