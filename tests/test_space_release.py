"""The Space must publish the precise wheel that passed release verification."""

import pytest

from release.space.resolve import latest_version, verified_run, verified_wheel


def test_latest_stable_tag_uses_numeric_order():
    assert latest_version(["v0.9.4", "v0.10.0", "v0.10.1rc1", "other"]) == "0.10.0"
    with pytest.raises(ValueError, match="no stable"):
        latest_version(["v1.0.0.dev1"])


def test_catalog_requires_a_successful_index_check(monkeypatch):
    jobs = [{"name": "publish", "conclusion": "success"}, {"name": "verify-index", "conclusion": "skipped"}]
    runs = [{"id": 123, "head_sha": "abc"}]

    def github(endpoint):
        return {"jobs": jobs} if endpoint.endswith("/jobs") else {"workflow_runs": runs}

    monkeypatch.setattr("release.space.resolve.github", github)
    with pytest.raises(RuntimeError, match="no verified"):
        verified_run("abc")
    jobs[1]["conclusion"] = "success"
    assert verified_run("abc") == 123
    with pytest.raises(RuntimeError, match="no verified"):
        verified_run("def")


def test_exact_release_download_rejects_stale_or_altered_metadata():
    name = "nexttransformer-0.2.0-py3-none-any.whl"
    url = f"https://files.pythonhosted.org/packages/ab/cd/ef/{name}"
    digest = "1" * 64
    wheel = {"filename": name, "url": url, "yanked": False, "digests": {"sha256": digest}}
    info = {"info": {"version": "0.2.0"}, "urls": [wheel]}
    assert verified_wheel("0.2.0", info) == (url, digest)
    with pytest.raises(ValueError, match="version differs"):
        verified_wheel("0.3.0", info)
    for invalid in ({"url": "file:///tmp/" + name}, {"digests": {"sha256": "0"}}, {"yanked": True}):
        with pytest.raises(ValueError):
            verified_wheel("0.2.0", {**info, "urls": [{**wheel, **invalid}]})
