"""probe_llm requests enough max_tokens for reasoning models."""
import requests

from weftctx import services


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload


def test_probe_llm_sends_512_max_tokens_and_accepts_reasoning_reply(monkeypatch):
    sent = []

    def post(url, json=None, headers=None, timeout=None):
        sent.append({"url": url, "json": json})
        return _FakeResponse({"choices": [{
            "message": {"content": "ok", "reasoning_content": "thinking..."},
        }]})

    monkeypatch.setattr(requests, "post", post)
    result = services.probe_llm("http://llm.test:8000", "reasoning-model", None)
    assert result.ok is True
    assert len(sent) == 1
    assert sent[0]["json"]["max_tokens"] == 512


def test_probe_llm_handles_truncated_reasoning_reply(monkeypatch):
    def post(url, json=None, headers=None, timeout=None):
        return _FakeResponse({"choices": [{
            "message": {"content": None, "reasoning_content": "thinking..."},
            "finish_reason": "length",
        }]})

    monkeypatch.setattr(requests, "post", post)
    result = services.probe_llm("http://llm.test:8000", "reasoning-model", None)
    assert result.ok is False
    assert result.detail == "ответ не в том формате"
