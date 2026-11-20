"""Universal memory, step 8b: embedding backfill, `weftctx reindex`, queue cleanup.

Search runs over
the vectors of the configured embedding model only, so an event stored while
the embedding service was down (or while the model was being changed) stays
invisible until someone computes its vector. `Backfill` does that a bounded
window at a time; this module proves the pass, the command, the worker hook and
the queue cleanup that the new backfill makes safe.

Every HTTP call is mocked; every database and queue lives under `tmp_path`.
"""
import fcntl
import json
import os
import re
import sqlite3
import struct
import time

import pytest
import requests

from weftctx import backfill as backfill_module
from weftctx import cli, config as config_module, health, inbox
from weftctx import worker as worker_module
from weftctx.backfill import Backfill, counts, drop_other_models
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.index import EmbeddingIndex, sqlite_vec
from weftctx.store import SQLITE_VEC_AVAILABLE, ContextStore
from weftctx.worker import Worker

ENDPOINT = "http://embed.test:8100/v1/embeddings"
OLD = time.time() - 31 * 86400


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


# ------------------------------------------------------------------ helpers


def _config(**overrides):
    values = {"embedding_dim": 2, "embedding_model": "test-model",
              "embedding_endpoint": "http://embed.test:8100",
              "embedding_api_key": "k", "embedding_batch_size": 16,
              "reranker_enabled": False, "llm_enrichment_enabled": False,
              "pass_through_overhead_initial": 0, "adapter_capabilities": ["memory"]}
    values.update(overrides)
    return PluginConfig(values)


def _store(tmp_path, name="plugin.db"):
    db_path = str(tmp_path / name)
    ContextStore(db_path)
    return db_path


def _event(store, text, session="claude_code:s1", segment="seg1", event_type="user_message"):
    event_id, _inserted = store.add_event(
        session_id=session, segment_id=segment, event_type=event_type,
        role="user" if event_type == "user_message" else "tool",
        content=text, token_estimate=10)
    return event_id


class _Response:
    def __init__(self, items):
        self._items = items

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": self._items}


def _vector(text):
    return [1.0, float(len(text) % 89)]


def _fake_post(sent, bad=(), down=False):
    """A fake /v1/embeddings endpoint; `bad` texts come back with a wrong size."""
    def post(url, json=None, headers=None, timeout=None):
        inputs = list((json or {}).get("input") or [])
        sent.append({"url": url, "inputs": inputs})
        if down:
            raise requests.ConnectionError("connection refused")
        items = [{"index": index, "embedding": [1.0] if text in bad else _vector(text)}
                 for index, text in enumerate(inputs)]
        return _Response(items)
    return post


def _embedded_ids(db_path, model_id):
    conn = sqlite3.connect(db_path)
    try:
        return {row[0] for row in conn.execute(
            "SELECT event_id FROM embedding_index WHERE embedding_model_id=?", (model_id,))}
    finally:
        conn.close()


def _connect(db_path):
    """A plain connection that can touch the vec0 table when it exists."""
    conn = sqlite3.connect(db_path)
    if SQLITE_VEC_AVAILABLE:
        try:
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except Exception:
            pass
    return conn


def _vec_dim(conn):
    row = conn.execute("SELECT sql FROM sqlite_master WHERE name='vec_items'").fetchone()
    if not row or not row[0]:
        return None
    match = re.search(r"float\[(\d+)\]", row[0])
    return int(match.group(1)) if match else None


def _mark_embedded(db_path, event_ids, model_id, segment="seg1"):
    """Give events a vector of `model_id` (index row and, when possible, vec0 row)."""
    conn = _connect(db_path)
    try:
        blob = struct.pack("2f", 1.0, 0.0)
        dim = _vec_dim(conn) if SQLITE_VEC_AVAILABLE else None
        vec_blob = (struct.pack(f"{dim}f", *([1.0] + [0.0] * (dim - 1))) if dim else None)
        for event_id in event_ids:
            conn.execute(
                "INSERT OR REPLACE INTO embedding_index "
                "(event_id, segment_id, embedding, token_count, type, embedding_model_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (event_id, segment, blob, 1, "user_message", model_id))
            if not vec_blob:
                continue
            row = conn.execute("SELECT rowid FROM vec_items_meta WHERE event_id=? "
                               "AND embedding_model_id=?", (event_id, model_id)).fetchone()
            if row:
                vec_rowid = row[0]
            else:
                vec_rowid = conn.execute("INSERT INTO vec_items (embedding) VALUES (?)",
                                         (vec_blob,)).lastrowid
                conn.execute("INSERT INTO vec_items_meta (rowid, event_id, embedding_model_id, segment_id) "
                             "VALUES (?, ?, ?, ?)", (vec_rowid, event_id, model_id, segment))
            conn.execute("UPDATE vec_items SET embedding=? WHERE rowid=?", (vec_blob, vec_rowid))
        conn.commit()
    finally:
        conn.close()


def _body():
    return {"session_id": "s", "text": "hello"}


def _queue(home, session, texts, agent="dummy"):
    inbox.append_event(home, agent, "session_start",
                       {"session_id": session, "source": "startup"}, session)
    for text in texts:
        inbox.append_event(home, agent, "user_message",
                           {"session_id": session, "text": text}, session)


def _engine_factory(db_path, cfg):
    def make(agent):
        core = WeftCore(db_path, cfg, agent=agent)
        core.indexer.get_embedding = lambda text: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
        return core
    return make


class _OneIteration:
    """A stop_event that lets `run_forever` run exactly one loop body."""

    def __init__(self):
        self.waits = 0

    def is_set(self):
        return self.waits >= 1

    def wait(self, timeout=None):
        self.waits += 1

    def set(self):
        self.waits = 1


def _home(tmp_path, monkeypatch, yaml_text):
    home = tmp_path / "home"
    (home / "db").mkdir(parents=True)
    (home / "config.yaml").write_text(yaml_text, encoding="utf-8")
    monkeypatch.setenv("WEFTCTX_HOME", str(home))
    monkeypatch.setattr(config_module, "PLUGIN_DIR", str(home))
    return str(home), os.path.join(str(home), "db", "plugin.db")


CONFIG_YAML = """\
retrieval:
  embedding:
    enabled: true
    endpoint: http://embed.test:8100
    model: test-model
    dim: 2
    batch_size: 16
  reranker:
    enabled: false
enrichment:
  enabled: false
"""

LIMITED_YAML = """\
retrieval:
  embedding:
    enabled: false
    endpoint: http://embed.test:8100
    model: test-model
    dim: 2
"""


# ------------------------------------------------------------------ backfill


def test_events_stored_without_embeddings_are_filled_newest_first(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    for i in range(1, 6):
        _event(store, f"event number {i}")
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))

    disabled = _config(embedding_enabled=False)
    assert Backfill(EmbeddingIndex(db_path, disabled), disabled).step() == 0
    assert sent == []
    assert counts(db_path, "test-model") == {"eligible": 5, "with_vector": 0,
                                             "missing": 5, "other_models": {}}

    config = _config()
    runner = Backfill(EmbeddingIndex(db_path, config), config)
    assert runner.step() == 5
    assert [text for call in sent for text in call["inputs"]] == [
        f"event number {i}" for i in (5, 4, 3, 2, 1)]
    assert runner.finished
    after = counts(db_path, "test-model")
    assert after["with_vector"] == 5 and after["missing"] == 0

    # A finished pass does not start again on its own: nothing to re-send.
    sent.clear()
    assert runner.step() == 0
    assert sent == []


def test_events_of_an_outage_are_filled_after_the_breaker_closes(tmp_path, monkeypatch):
    now = {"value": 1_000_000.0}
    monkeypatch.setattr(health, "_now", lambda: now["value"])
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    for i in range(3):
        _event(store, f"stored during the outage {i}")

    config = _config()
    indexer = EmbeddingIndex(db_path, config)
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent, down=True))
    runner = Backfill(indexer, config)
    for _ in range(health.FAILURE_THRESHOLD):
        assert runner.step() == 0
    assert len(sent) == health.FAILURE_THRESHOLD
    assert indexer.health.is_open("embedding", indexer.embedding_endpoint)
    # The pass paused where it was: nothing was stepped over.
    assert not runner.finished
    assert counts(db_path, "test-model")["missing"] == 3

    assert runner.step() == 0
    assert len(sent) == health.FAILURE_THRESHOLD  # the breaker answered, not the network

    monkeypatch.setattr(requests, "post", _fake_post(sent))
    now["value"] += health.COOLDOWN_SECONDS + 1
    while not runner.finished:
        runner.step()
    assert counts(db_path, "test-model")["missing"] == 0
    finished_at = runner._finished_at

    # An event written while the service was down again: the worker sees the
    # new failure and starts a fresh pass from the top.
    _event(store, "stored after the finished pass")
    now["value"] += 5
    indexer.health.failure("embedding", indexer.embedding_endpoint, RuntimeError("blip"))
    assert now["value"] > finished_at
    assert runner.step() == 1
    assert counts(db_path, "test-model")["missing"] == 0


def test_a_finished_pass_rescans_after_an_hour_even_while_idle(tmp_path, monkeypatch):
    now = {"value": 2_000_000.0}
    monkeypatch.setattr(health, "_now", lambda: now["value"])
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    _event(store, "the first event")
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))
    config = _config()
    runner = Backfill(EmbeddingIndex(db_path, config), config)
    while not runner.finished:
        runner.step()
    finished_at = runner._finished_at

    # Idle steps every few seconds must not push the end of the pass forward.
    for _ in range(10):
        now["value"] += 2
        assert runner.step() == 0
    assert runner._finished_at == finished_at

    # Written by a host whose failure never reached the shared state.
    _event(store, "an event nobody embedded")
    now["value"] = finished_at + backfill_module.RESCAN_SECONDS + 1
    assert runner.step() == 1
    assert counts(db_path, "test-model")["missing"] == 0


def test_a_text_the_service_rejects_is_skipped_and_the_pass_finishes(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    good = _event(store, "a perfectly normal event")
    bad = _event(store, "the text the service keeps rejecting")
    config = _config()
    sent = []
    monkeypatch.setattr(requests, "post",
                        _fake_post(sent, bad={"the text the service keeps rejecting"}))
    runner = Backfill(EmbeddingIndex(db_path, config), config)

    assert runner.step() == 1
    assert runner.finished
    assert bad in runner._skipped
    assert _embedded_ids(db_path, "test-model") == {good}
    assert counts(db_path, "test-model")["missing"] == 1

    sent.clear()
    assert runner.step() == 0
    assert sent == []  # the rejected text is never sent again in this process


def test_only_one_backfill_works_at_a_time(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    for i in range(40):
        _event(store, f"lock test event {i}")
    config = _config()
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))
    first = Backfill(EmbeddingIndex(db_path, config), config)
    second = Backfill(EmbeddingIndex(db_path, config), config)

    seen = {}
    original = first._embed

    def embed(records):
        seen["second"] = second.step()
        return original(records)

    monkeypatch.setattr(first, "_embed", embed)
    assert first.step() == 32
    assert seen["second"] == 0                       # the lock was held
    assert second.step() == 8                        # released afterwards
    assert len(_embedded_ids(db_path, "test-model")) == 40


def test_step_makes_no_call_when_disabled_or_the_breaker_is_open(tmp_path, monkeypatch):
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    _event(store, "some event to embed later")
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))

    disabled = _config(embedding_enabled=False)
    assert Backfill(EmbeddingIndex(db_path, disabled), disabled).step() == 0
    assert sent == []

    config = _config()
    indexer = EmbeddingIndex(db_path, config)
    for _ in range(health.FAILURE_THRESHOLD):
        indexer.health.failure("embedding", indexer.embedding_endpoint, RuntimeError("refused"))
    assert indexer.health.is_open("embedding", indexer.embedding_endpoint)
    assert Backfill(indexer, config).step() == 0
    assert sent == []


def test_window_scan_reaches_the_oldest_events_without_scanning_the_table(tmp_path, monkeypatch):
    monkeypatch.setattr(backfill_module, "WINDOW", 50)
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    event_ids = [_event(store, f"window event {i}") for i in range(200)]
    _mark_embedded(db_path, event_ids[100:], "test-model")   # the newest 100 are done

    config = _config()
    monkeypatch.setattr(requests, "post", _fake_post([]))
    runner = Backfill(EmbeddingIndex(db_path, config), config)
    positions = [201]
    stored = 0
    while not runner.finished and len(positions) < 40:
        stored += runner.step()
        positions.append(runner._cursor)

    assert stored == 100
    assert positions[0] - positions[1] <= 50
    assert all(earlier - later <= 50 for earlier, later in zip(positions, positions[1:]))
    assert positions[:3] == [201, 151, 101]   # two empty windows before the oldest events


def test_drop_other_models_removes_only_the_other_models_rows(tmp_path):
    db_path = _store(tmp_path)
    store = ContextStore(db_path)
    kept = [_event(store, "kept event one"), _event(store, "kept event two")]
    shared = _event(store, "event of both models")
    _mark_embedded(db_path, kept + [shared], "test-model")
    _mark_embedded(db_path, [shared], "old-model")

    removing = shared
    conn = _connect(db_path)
    try:
        old_vec_rowids = [row[0] for row in conn.execute(
            "SELECT rowid FROM vec_items_meta WHERE event_id=? AND embedding_model_id='old-model'",
            (removing,))]
    finally:
        conn.close()

    assert drop_other_models(db_path, "test-model") == 1

    assert counts(db_path, "test-model")["other_models"] == {}
    assert _embedded_ids(db_path, "test-model") == set(kept + [shared])
    conn = _connect(db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM vec_items_meta "
                            "WHERE embedding_model_id='old-model'").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM vec_items_meta "
                            "WHERE embedding_model_id='test-model'").fetchone()[0] == 3
        if SQLITE_VEC_AVAILABLE and old_vec_rowids:
            placeholders = ",".join("?" for _ in old_vec_rowids)
            assert conn.execute(f"SELECT COUNT(*) FROM vec_items WHERE rowid IN ({placeholders})",
                                old_vec_rowids).fetchone()[0] == 0
    finally:
        conn.close()


# ------------------------------------------------------------------ command


def test_reindex_status_counts_the_vectors_of_the_configured_model(tmp_path, monkeypatch, capsys):
    home, db_path = _home(tmp_path, monkeypatch, CONFIG_YAML)
    store = ContextStore(db_path)
    ids = [_event(store, f"status event {i}") for i in range(3)]
    _mark_embedded(db_path, ids[:2], "test-model")
    _mark_embedded(db_path, ids[2:], "old-model")

    assert cli.main(["reindex", "--status"]) == 0
    out = capsys.readouterr().out
    assert "Модель: test-model" in out
    assert "Событий для поиска по смыслу: 3, с вектором: 2, без вектора: 1" in out
    assert "Векторы другой модели (old-model): 1" in out
    assert "weftctx reindex --drop-old" in out


def test_reindex_fills_every_missing_vector(tmp_path, monkeypatch, capsys):
    home, db_path = _home(tmp_path, monkeypatch, CONFIG_YAML)
    store = ContextStore(db_path)
    for i in range(5):
        _event(store, f"cli event {i}")
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))

    assert cli.main(["reindex"]) == 0
    out = capsys.readouterr().out
    assert "Готово" in out
    assert counts(db_path, "test-model")["missing"] == 0
    assert len(_embedded_ids(db_path, "test-model")) == 5


def test_reindex_stops_with_exit_1_when_the_service_dies(tmp_path, monkeypatch, capsys):
    home, db_path = _home(tmp_path, monkeypatch, CONFIG_YAML)
    store = ContextStore(db_path)
    for i in range(3):
        _event(store, f"service down event {i}")
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent, down=True))

    assert cli.main(["reindex"]) == 1
    out = capsys.readouterr().out
    assert "перестал отвечать" in out
    assert counts(db_path, "test-model")["missing"] == 3


def test_drop_old_refuses_while_events_are_missing_then_removes_them(tmp_path, monkeypatch, capsys):
    home, db_path = _home(tmp_path, monkeypatch, CONFIG_YAML)
    store = ContextStore(db_path)
    ids = [_event(store, f"drop event {i}") for i in range(2)]
    _mark_embedded(db_path, ids[:1], "test-model")
    _mark_embedded(db_path, ids, "old-model")

    assert cli.main(["reindex", "--drop-old"]) == 1
    assert "сначала выполните" in capsys.readouterr().out
    assert counts(db_path, "test-model")["other_models"] == {"old-model": 2}

    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))
    assert cli.main(["reindex"]) == 0
    capsys.readouterr()

    assert cli.main(["reindex", "--drop-old"]) == 0
    out = capsys.readouterr().out
    assert "Удалено векторов другой модели: 2" in out
    assert counts(db_path, "test-model")["other_models"] == {}


def test_reindex_says_there_is_nothing_to_do_without_embeddings(tmp_path, monkeypatch, capsys):
    home, db_path = _home(tmp_path, monkeypatch, LIMITED_YAML)
    ContextStore(db_path)

    assert cli.main(["reindex"]) == 1
    out = capsys.readouterr().out
    assert "ограниченном режиме" in out
    assert "эмбеддинги выключены" in out


# ------------------------------------------------------------------ worker


def _fake_backfill(calls):
    class _FakeBackfill:
        def __init__(self, indexer, config):
            calls.append(("created", config))

        def step(self, max_events=32, blocking=False):
            calls.append(("step", max_events))
            return 0

    return _FakeBackfill


def test_an_idle_worker_iteration_calls_backfill_once(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    os.makedirs(os.path.dirname(db_path))
    calls = []
    monkeypatch.setattr(worker_module, "Backfill", _fake_backfill(calls))
    cfg = _config(embedding_enabled=False)
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg))
    try:
        worker.run_forever(_OneIteration(), 0.01)
        assert [kind for kind, _ in calls] == ["created", "step"]
    finally:
        worker.close()


def test_a_worker_iteration_that_processed_lines_does_not_backfill(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    os.makedirs(os.path.dirname(db_path))
    _queue(home, "s", ["hello"])
    calls = []
    monkeypatch.setattr(worker_module, "Backfill", _fake_backfill(calls))
    cfg = _config(embedding_enabled=False)
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg))
    try:
        worker.run_forever(_OneIteration(), 0.01)
        assert calls == []
        assert worker.store.count_events("dummy:s") == 1
    finally:
        worker.close()


# ------------------------------------------------------------------ cleanup


def _aged_queue_file(home, session, text):
    path = inbox.append_event(home, "dummy", "user_message",
                              {"session_id": session, "text": text}, session)
    os.utime(path, (OLD, OLD))
    return path


def test_cleanup_removes_only_old_fully_processed_uncached_files(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    os.makedirs(os.path.join(home, "logs"))
    (tmp_path / "home" / "logs" / "worker.log").write_text("", encoding="utf-8")
    cfg = _config(embedding_enabled=False)
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg))
    try:
        worker._held_locks["dummy"] = worker._try_lock("dummy")
        done = _aged_queue_file(home, "done", "fully processed and old")
        recent = _aged_queue_file(home, "recent", "fully processed but new")
        os.utime(recent, None)
        partial = _aged_queue_file(home, "partial", "half processed and old")
        cached = _aged_queue_file(home, "cached", "fully processed, still cached")

        for key, path in (("dummy/done.jsonl", done), ("dummy/recent.jsonl", recent),
                          ("dummy/cached.jsonl", cached)):
            worker.store.set_inbox_progress(key, os.path.getsize(path), 1)
        worker.store.set_inbox_progress("dummy/partial.jsonl",
                                        os.path.getsize(partial) - 5, 0)
        worker._states["dummy/cached.jsonl"] = {"core": None}

        assert worker._cleanup_inbox() == ["dummy/done.jsonl"]
        assert not os.path.exists(done)
        assert worker.store.get_inbox_progress("dummy/done.jsonl") == {"byte_offset": 0,
                                                                       "lines_done": 0}
        assert os.path.exists(recent)
        assert os.path.exists(partial)
        assert os.path.exists(cached)
        assert worker.store.get_inbox_progress("dummy/partial.jsonl")["lines_done"] == 0
        assert (tmp_path / "home" / "logs" / "worker.log").exists()
        assert os.path.exists(inbox.worker_lock_path(home, "dummy"))
    finally:
        worker.close()


def test_a_cleaned_session_is_not_duplicated_when_new_events_arrive(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    cfg = _config(embedding_enabled=False)
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg),
                    max_sessions=1)
    try:
        _queue(home, "s", ["first message"])
        worker.run_once()
        assert worker.store.count_events("dummy:s") == 1

        path = inbox.inbox_path(home, "dummy", "s")
        worker._drop_state("dummy/s.jsonl")
        os.utime(path, (OLD, OLD))
        assert worker._cleanup_inbox() == ["dummy/s.jsonl"]
        assert not os.path.exists(path)

        inbox.append_event(home, "dummy", "user_message",
                           {"session_id": "s", "text": "second message"}, "s")
        assert worker.run_once()["lines"] == 1
        assert worker.store.count_events("dummy:s") == 2
        assert worker.run_once()["lines"] == 0
        assert worker.store.count_events("dummy:s") == 2
    finally:
        worker.close()


def test_append_event_reopens_a_file_the_cleaner_removed(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    path = inbox.append_event(home, "dummy", "user_message", {"session_id": "s", "text": "before"}, "s")
    real_flock = fcntl.flock
    state = {"removed": False}

    def racing_flock(fd, operation):
        if operation == fcntl.LOCK_EX and not state["removed"]:
            state["removed"] = True
            os.unlink(path)
        return real_flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", racing_flock)
    returned = inbox.append_event(home, "dummy", "user_message",
                                  {"session_id": "s", "text": "after"}, "s")
    assert returned == path
    with open(path, encoding="utf-8") as handle:
        lines = [json.loads(line) for line in handle.read().splitlines()]
    assert [line["payload"]["text"] for line in lines] == ["after"]
