"""Universal memory, step 8a: services, the shared breaker and LIMITED mode.

The engine is designed to run with
embeddings, a reranker and an internal LLM. Without them it keeps working —
keyword search, briefs without decisions — but never slows the agent down and
says plainly that the quality is reduced. This module proves the switches, the
one breaker shared through `service_health.json`, the fast-fail timeouts and
the two signals the agent sees (the startup warning, the search note).

Every HTTP call is mocked; every database lives under `tmp_path`.
"""
import json
import logging
import os
import sqlite3

import pytest
import requests

from weftctx import core as core_module
from weftctx import health, inbox
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.enrichment import LLMEnricher
from weftctx.index import EmbeddingIndex
from weftctx import strings
from weftctx.mcp_server import MemoryServer

NOTE_KEYWORD_ONLY = strings.t("mcp.note_keyword_only", "en")
from weftctx.router import ContextRouter
from weftctx.store import ContextStore

SESSION = "claude_code:sess-u8"
ENDPOINT = "http://embed.test:8100/v1/embeddings"


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


def _config(**overrides):
    values = {"embedding_dim": 2, "embedding_model": "test-model",
              "embedding_endpoint": "http://embed.test:8100",
              "embedding_api_key": "sk-embed-secret",
              "reranker_enabled": False, "llm_enrichment_enabled": False,
              "pass_through_overhead_initial": 0}
    values.update(overrides)
    return PluginConfig(values)


class _EmbeddingResponse:
    def __init__(self, count, dim=2):
        self._count = count
        self._dim = dim

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": [{"index": index, "embedding": [1.0] + [0.0] * (self._dim - 1)}
                         for index in range(self._count)]}


def _embedding_post(sent):
    """Fake requests.post that answers any /v1/embeddings call and records it."""
    def post(url, json=None, headers=None, timeout=None):
        inputs = (json or {}).get("input") or []
        if isinstance(inputs, str):
            inputs = [inputs]
        sent.append({"url": url, "timeout": timeout, "headers": headers, "count": len(inputs)})
        return _EmbeddingResponse(len(inputs))
    return post


def _refuse_all(sent):
    def post(url, **kwargs):
        sent.append(url)
        raise AssertionError("no HTTP call expected")
    return post


def _store(tmp_path, name="plugin.db"):
    db_path = str(tmp_path / name)
    ContextStore(db_path)
    return db_path


def _ingest_keyword_turn(db_path, config):
    """One user turn through the engine, then a keyword search on the FTS path."""
    core = WeftCore(db_path, config, agent="claude_code")
    core.on_session_start(SESSION, agent="claude_code")
    core.ingest_turn([{"role": "user", "content": "the parser listens on port 54329"}])
    indexer = EmbeddingIndex(db_path, config)
    results = indexer.search_hybrid("parser port", session_ids=[SESSION], top_k=5)
    return core, indexer, results


def _embedding_rows(db_path):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM embedding_index").fetchone()[0]
    finally:
        conn.close()


# --------------------------------------------------------------- embeddings off


def test_disabled_embeddings_make_no_call_and_search_stays_lexical(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    sent = []
    monkeypatch.setattr(requests, "post", _refuse_all(sent))
    config = _config(embedding_enabled=False)

    indexer = EmbeddingIndex(db_path, config)
    assert indexer.embedding_enabled is False
    assert indexer.get_embeddings_batch(["hello world"]) == [None]

    core, indexer, results = _ingest_keyword_turn(db_path, config)
    try:
        assert sent == []
        assert _embedding_rows(db_path) == 0
        assert [row["content"] for row in results] == ["the parser listens on port 54329"]
        assert indexer.last_query_semantic is False
    finally:
        core._embed_executor.shutdown(wait=True)


def test_empty_embedding_endpoint_is_also_disabled(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    sent = []
    monkeypatch.setattr(requests, "post", _refuse_all(sent))
    config = _config(embedding_endpoint="", embedding_api_key="")

    indexer = EmbeddingIndex(db_path, config)
    assert indexer.embedding_enabled is False
    assert indexer.get_embeddings_batch(["hello world"]) == [None]

    core, indexer, results = _ingest_keyword_turn(db_path, config)
    try:
        assert sent == []
        assert results and "54329" in results[0]["content"]
    finally:
        core._embed_executor.shutdown(wait=True)


# --------------------------------------------------------------- shared breaker


@pytest.fixture
def clock(monkeypatch):
    """Controllable clock for the cooldown: only this module's `_now` moves."""
    now = {"value": 1_000_000.0}
    monkeypatch.setattr(health, "_now", lambda: now["value"])
    return now


def _fail(service, endpoint, state, times=health.FAILURE_THRESHOLD):
    for _ in range(times):
        state.failure(service, endpoint, RuntimeError("connection refused"))


def test_breaker_state_is_shared_between_instances(tmp_path, clock):
    path = str(tmp_path / "service_health.json")
    first, second = health.ServiceHealth(path), health.ServiceHealth(path)

    assert first.allow("embedding", ENDPOINT) is True
    assert second.allow("embedding", ENDPOINT) is True
    _fail("embedding", ENDPOINT, first)

    # The second process sees the verdict through the file, not through memory.
    assert second.allow("embedding", ENDPOINT) is False

    clock["value"] += health.COOLDOWN_SECONDS + 1
    assert second.allow("embedding", ENDPOINT) is True    # exactly one half-open trial
    assert second.allow("embedding", ENDPOINT) is False   # a concurrent caller waits

    second.success("embedding", ENDPOINT)
    assert first.snapshot()["embedding|" + ENDPOINT]["failures"] == 0
    assert first.allow("embedding", ENDPOINT) is True
    assert second.allow("embedding", ENDPOINT) is True


def test_success_on_a_healthy_service_does_not_rewrite_the_file_each_time(tmp_path, clock, monkeypatch):
    state = health.ServiceHealth(str(tmp_path / "service_health.json"))
    writes = []
    real_write = health.ServiceHealth._write_disk_state
    monkeypatch.setattr(health.ServiceHealth, "_write_disk_state",
                        lambda self, *a: (writes.append(1), real_write(self, *a)))

    for _ in range(50):  # every search and embedding batch reports a success
        state.success("embedding", ENDPOINT)
    assert len(writes) == 1

    clock["value"] += health.OK_REFRESH_SECONDS + 1
    state.success("embedding", ENDPOINT)
    assert len(writes) == 2

    state.failure("embedding", ENDPOINT, RuntimeError("blip"))
    state.success("embedding", ENDPOINT)  # a failure on file must be cleared at once
    assert len(writes) == 4
    assert state.snapshot()["embedding|" + ENDPOINT]["failures"] == 0


def test_failed_half_open_trial_reopens_the_breaker(tmp_path, clock):
    path = str(tmp_path / "service_health.json")
    state = health.ServiceHealth(path)
    _fail("reranker", ENDPOINT, state)

    clock["value"] += health.COOLDOWN_SECONDS + 1
    assert state.allow("reranker", ENDPOINT) is True
    state.failure("reranker", ENDPOINT, RuntimeError("still down"))

    assert state.allow("reranker", ENDPOINT) is False
    assert state.snapshot()["reranker|" + ENDPOINT]["failures"] == health.FAILURE_THRESHOLD + 1

    clock["value"] += health.COOLDOWN_SECONDS + 1
    assert state.allow("reranker", ENDPOINT) is True


def test_corrupt_state_file_falls_back_to_memory(tmp_path, caplog):
    path = tmp_path / "service_health.json"
    path.write_text("{not json", encoding="utf-8")

    state = health.ServiceHealth(str(path))
    with caplog.at_level(logging.WARNING, logger="weftctx.health"):
        _fail("embedding", ENDPOINT, state)

    assert state.allow("embedding", ENDPOINT) is False
    assert state.snapshot()["embedding|" + ENDPOINT]["failures"] == health.FAILURE_THRESHOLD
    assert json.loads(path.read_text(encoding="utf-8"))["embedding|" + ENDPOINT]["failures"] == \
        health.FAILURE_THRESHOLD


def test_unwritable_folder_falls_back_to_memory(tmp_path, caplog):
    folder = tmp_path / "locked"
    folder.mkdir()
    path = folder / "service_health.json"
    os.chmod(folder, 0o500)
    try:
        state = health.ServiceHealth(str(path))
        with caplog.at_level(logging.WARNING, logger="weftctx.health"):
            assert state.allow("embedding", ENDPOINT) is True
            _fail("embedding", ENDPOINT, state)
        assert state.allow("embedding", ENDPOINT) is False
        assert state.snapshot()["embedding|" + ENDPOINT]["failures"] == health.FAILURE_THRESHOLD
        assert not path.exists()
    finally:
        os.chmod(folder, 0o700)


def test_last_error_keeps_the_text_but_never_the_api_key(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    config = _config(embedding_api_key="sk-embed-secret")
    indexer = EmbeddingIndex(db_path, config)
    seen = {}

    def refused(url, json=None, headers=None, timeout=None):
        seen["authorization"] = headers["Authorization"]
        raise requests.ConnectionError(f"connection refused for {url}")

    monkeypatch.setattr(requests, "post", refused)
    indexer.get_embeddings_batch(["hello"])

    entry = health.for_db(db_path).snapshot()["embedding|" + ENDPOINT]
    assert seen["authorization"] == "Bearer sk-embed-secret"
    assert entry["last_error"].startswith("ConnectionError: ")
    assert "connection refused" in entry["last_error"]
    assert "sk-embed-secret" not in json.dumps(entry)


def test_embedding_request_uses_a_fast_connect_timeout(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    sent = []
    monkeypatch.setattr(requests, "post", _embedding_post(sent))
    indexer = EmbeddingIndex(db_path, _config())

    assert indexer.get_embeddings_batch(["hello"])[0] is not None
    assert sent[0]["timeout"] == (health.CONNECT_TIMEOUT, 60)
    assert health.CONNECT_TIMEOUT == 3.0
    # One query text (search) waits at most 10 s for a hung service.
    assert indexer.get_embedding("a query") is not None
    assert sent[1]["timeout"] == (health.CONNECT_TIMEOUT, 10)


# --------------------------------------------------------------- reranker / LLM


def test_reranker_opens_after_three_failures_and_keeps_the_fused_order(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    config = _config(reranker_enabled=True,
                     reranker_endpoint="http://rerank.test:4000/v1/rerank")
    router = ContextRouter(ContextStore(db_path), EmbeddingIndex(db_path, config), config=config)
    rows = [{"event_id": "a", "content": "alpha"}, {"event_id": "b", "content": "beta"}]
    calls = []

    def down(url, **kwargs):
        calls.append(url)
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "post", down)
    for _ in range(health.FAILURE_THRESHOLD):
        assert router.rerank_search("query", rows) is rows
    assert len(calls) == health.FAILURE_THRESHOLD

    assert router.rerank_search("query", rows) is rows
    assert len(calls) == health.FAILURE_THRESHOLD  # the breaker answered, not the network
    assert [row["event_id"] for row in rows] == ["a", "b"]


def test_enricher_opens_after_three_failures(tmp_path, monkeypatch):
    enricher = LLMEnricher(_config(), health=health.ServiceHealth(None))
    cfg = {"endpoint": "http://llm.test:4000", "model": "m", "api_key": "k"}
    messages = [{"role": "user", "content": "hi"}]
    calls = []
    timeouts = []

    def down(url, **kwargs):
        calls.append(url)
        timeouts.append(kwargs.get("timeout"))
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(requests, "post", down)
    for _ in range(health.FAILURE_THRESHOLD):
        assert enricher._call_direct(cfg, messages, 5) is None
    assert timeouts == [(health.CONNECT_TIMEOUT, 5)] * health.FAILURE_THRESHOLD

    assert enricher._call_direct(cfg, messages, 5) is None
    assert len(calls) == health.FAILURE_THRESHOLD


# --------------------------------------------------------------- what is missing


def test_missing_services_lists_only_what_is_switched_off():
    everything = dict(embedding_enabled=True, reranker_enabled=True, llm_enrichment_enabled=True,
                      enricher_endpoint="http://llm.test:4000", enricher_model="m")
    full = _config(**everything)
    assert health.missing_services(full, memory_only=False) == []
    assert health.missing_services(full, memory_only=True) == []

    assert health.missing_services(_config(**dict(everything, embedding_enabled=False)),
                                   memory_only=False) == ["embedding"]
    assert health.missing_services(_config(**dict(everything, embedding_endpoint="")),
                                   memory_only=False) == ["embedding"]
    assert health.missing_services(_config(**dict(everything, reranker_enabled=False)),
                                   memory_only=False) == ["reranker"]
    assert health.missing_services(_config(**dict(everything, llm_enrichment_enabled=False)),
                                   memory_only=False) == ["enrichment"]

    everything_off = _config(embedding_enabled=False, reranker_enabled=False,
                             llm_enrichment_enabled=False)
    assert health.missing_services(everything_off, memory_only=True) == \
        ["embedding", "reranker", "enrichment"]

    # Hermes has its own model: an empty endpoint is not a missing service there.
    no_endpoint = _config(**dict(everything, enricher_endpoint="", enricher_model=""))
    assert health.missing_services(no_endpoint, memory_only=False) == []
    assert health.missing_services(no_endpoint, memory_only=True) == ["enrichment"]


def test_limited_mode_warning_is_logged_once_per_process(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(core_module, "LIMITED_MODE_WARNED", False)
    config = _config(embedding_enabled=False, reranker_enabled=False,
                     llm_enrichment_enabled=False)

    with caplog.at_level(logging.WARNING, logger="weftctx.core"):
        WeftCore(str(tmp_path / "a.db"), config)
        WeftCore(str(tmp_path / "b.db"), config)

    warnings = [record.getMessage() for record in caplog.records
                if record.name == "weftctx.core" and "LIMITED mode" in record.getMessage()]
    assert len(warnings) == 1
    assert "embedding (keyword search only)" in warnings[0]
    assert "reranker (coarse ranking)" in warnings[0]
    assert "enrichment (no decisions in briefs)" in warnings[0]


# --------------------------------------------------------------- MCP answer note


def _search_server(tmp_path, monkeypatch, embedding_enabled):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    config = _config(adapter_capabilities=["memory"], embedding_enabled=embedding_enabled)
    sent = []
    monkeypatch.setattr(requests, "post", _embedding_post(sent))

    core = WeftCore(db_path, config, agent="claude_code")
    core.on_session_start(SESSION, agent="claude_code")
    core.ingest_turn([{"role": "user", "content": "the parser listens on port 54329"}])
    core._embed_executor.shutdown(wait=True)

    server = MemoryServer("claude_code", home, config=config,
                          core_factory=lambda agent: core, start_worker=False)
    return server, sent


def _search(server, query="parser port"):
    return server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "context_search",
                                     "arguments": {"query": query},
                                     "_meta": {"sessionId": "sess-u8"}}})


def _blocks(response):
    return [item["text"] for item in response["result"]["content"]]


def test_search_answer_says_it_was_keyword_only(tmp_path, monkeypatch):
    server, sent = _search_server(tmp_path, monkeypatch, embedding_enabled=False)

    blocks = _blocks(_search(server))

    assert blocks.count(NOTE_KEYWORD_ONLY) == 1
    assert NOTE_KEYWORD_ONLY in blocks
    assert "54329" in blocks[0]  # the keyword hit is still an answer
    assert sent == []


def test_search_answer_has_no_keyword_note_when_embeddings_work(tmp_path, monkeypatch):
    server, sent = _search_server(tmp_path, monkeypatch, embedding_enabled=True)

    blocks = _blocks(_search(server))

    assert NOTE_KEYWORD_ONLY not in blocks
    assert sent and sent[0]["url"] == ENDPOINT


class _Rejected:
    """A 422 like NVIDIA's content-safety filter: the service is up, this input is not."""

    status_code = 422
    text = '{"detail": "input rejected by content safety screening"}'

    def raise_for_status(self):
        raise requests.HTTPError("422 Client Error", response=self)

    def json(self):
        return {"detail": "input rejected by content safety screening"}


def test_a_rejected_input_never_opens_the_reranker_breaker(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    config = _config(reranker_enabled=True,
                     reranker_endpoint="http://rerank.test:4000/v1/rerank")
    router = ContextRouter(ContextStore(db_path), EmbeddingIndex(db_path, config), config=config)
    calls = []
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: calls.append(url) or _Rejected())

    for index in range(health.FAILURE_THRESHOLD + 2):
        # §22 remembers rejected texts, so every search brings fresh content.
        rows = [{"event_id": "a", "content": f"alpha {index}"},
                {"event_id": "b", "content": f"beta {index}"}]
        assert router.rerank_search("query", rows) is rows   # our own order, no exception
    # Every search still asks the service: the part, then its two halves (§22).
    assert len(calls) == 3 * (health.FAILURE_THRESHOLD + 2)
    assert not router._service_health().is_open("reranker", "http://rerank.test:4000/v1/rerank")


def test_a_rejected_text_is_an_answer_for_the_embedding_backfill(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    indexer = EmbeddingIndex(db_path, _config())
    monkeypatch.setattr(requests, "post", lambda url, **kwargs: _Rejected())

    for _ in range(health.FAILURE_THRESHOLD + 1):
        assert indexer.get_embeddings_batch(["bad text"]) == [None]
        assert indexer.last_batch_answered is True   # the backfill will skip this text
    assert not indexer.health.is_open("embedding", indexer.embedding_endpoint)


def test_a_real_outage_still_opens_the_breaker_after_rejections(tmp_path):
    state = health.ServiceHealth(str(tmp_path / "service_health.json"))
    state.failure("reranker", ENDPOINT, requests.HTTPError("422", response=_Rejected()))
    _fail("reranker", ENDPOINT, state)
    assert state.is_open("reranker", ENDPOINT)
