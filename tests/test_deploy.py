import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts import deploy

HOOK = "https://api.render.com/deploy/srv-example?key=test-only"
IMAGE = "docker.io/captainlevi441/customer-churn-api@sha256:" + "a" * 64
REV = "b" * 40
MODEL = "c" * 64


def reply(status, **fields):
    if "revision" in fields:
        fields["status"] = "healthy"
    stream = io.BytesIO(json.dumps(fields).encode())
    stream.status = status
    return stream


def test_queued_release_waits_for_correct_identity(monkeypatch):
    replies = iter([
        reply(202), OSError(), reply(200, revision="old", model_version=MODEL),
        reply(200, revision=REV, model_version="old"),
        reply(200, revision=REV, model_version=MODEL),
    ])
    calls = []

    def request(url, timeout):
        calls.append(url)
        item = next(replies)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(deploy, "urlopen", request)
    monkeypatch.setattr(deploy.time, "sleep", lambda _: None)
    deploy.deploy(HOOK, IMAGE, REV, MODEL, attempts=4)
    assert calls[0].method == "POST"
    assert parse_qs(urlsplit(calls[0].full_url).query)["imgURL"] == [IMAGE]
    assert calls[1:] == [deploy.HEALTH] * 4


def test_stale_release_fails(monkeypatch):
    responses = iter([reply(200), reply(200, revision="old", model_version=MODEL)])
    monkeypatch.setattr(deploy, "urlopen", lambda *a, **kw: next(responses))
    with pytest.raises(SystemExit, match="in time"):
        deploy.deploy(HOOK, IMAGE, REV, MODEL, attempts=1)


def test_hook_failure_hides_url(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(HOOK)

    monkeypatch.setattr(deploy, "urlopen", fail)
    with pytest.raises(SystemExit) as exc:
        deploy.deploy(HOOK, IMAGE, REV, MODEL)
    assert "test-only" not in str(exc.value)


def test_reject_mutable_tag():
    with pytest.raises(SystemExit, match="digest"):
        deploy.deploy(HOOK, "docker.io/captainlevi441/customer-churn-api:latest", REV, MODEL)
