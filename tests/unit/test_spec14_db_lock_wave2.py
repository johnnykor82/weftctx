"""SPEC-WEFTCTX-14 wave 2: truthful write confirmation (B, REQ-14-06..10)
and reduced contention (D, REQ-14-16).

Incident mechanism (recon T5): a writer stuck at commit() holds PENDING and
starves every new connection. Wave 1 added the deadline/retry helpers
(``weftctx.dbretry``); this suite proves the write paths USE them without
lying to their callers:

* ``index.add_embeddings_batch`` counts ``stored`` only after a committed
  transaction, repeats the persistence of the ALREADY RECEIVED vectors
  without a second HTTP call, and raises once the budget is gone -- a BUSY
  commit is never a confirmation;
* ``backfill`` tells a DB failure from a service rejection: the batch stays
  for the next step, and the ordinary pass really catches up (REQ-14-10);
* the turn outcome survives a DB failure as an idempotent retry keyed by the
  admission ordinal, reconciled with the durable ``admission_records`` --
  the committed head never advances twice;
* the queue worker does not rewrite an unchanged inbox progress row.
"""
import copy
import json
import os
import sqlite3
import time

import pytest
import requests

from weftctx_plugin import store as S
from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx import admission, backfill as BF
from weftctx_plugin.weftctx import core as core_module
from weftctx_plugin.weftctx import dbretry, index as I
from weftctx_plugin.weftctx import inbox, worker as W
from weftctx_plugin.weftctx.core import WeftCore

DIM = 2
ENDPOINT = "http://embed.test:8100"


def _config(**overrides):
    values = {"embedding_dim": DIM, "embedding_model": "test-model",
              "embedding_endpoint": ENDPOINT, "embedding_api_key": "k",
              "embedding_batch_size": 16,
              "reranker_enabled": False, "llm_enrichment_enabled": False,
              "pass_through_overhead_initial": 0}
    values.update(overrides)
    return PluginConfig(values)


# ------------------------------------------------------------------ HTTP fakes

class _Response:
    def __init__(self, items):
        self._items = items

    def raise_for_status(self):
        return None

    def json(self):
        return {"data": self._items}


def _vector(text):
    return [1.0, float(len(text) % 89)]


def _fake_post(sent):
    """A fake /v1/embeddings endpoint that records every call."""
    def post(url, json=None, headers=None, timeout=None):
        inputs = list((json or {}).get("input") or [])
        sent.append({"url": url, "inputs": inputs})
        items = [{"index": index, "embedding": _vector(text)}
                 for index, text in enumerate(inputs)]
        return _Response(items)
    return post


def _embedded_ids(db_path, model_id="test-model"):
    conn = sqlite3.connect(db_path)
    try:
        return {row[0] for row in conn.execute(
            "SELECT event_id FROM embedding_index WHERE embedding_model_id=?",
            (model_id,))}
    finally:
        conn.close()


# ------------------------------------------------------- connection proxies

class _CommitFailProxy:
    """sqlite3.Connection attributes are read-only; a thin proxy lets the
    tests make COMMIT fail with chosen sqlite codes (wave-1 pattern)."""

    def __init__(self, conn, fail_codes, attempts):
        self._conn = conn
        self._fail_codes = fail_codes
        self._attempts = attempts

    def commit(self):
        self._attempts["commit"] += 1
        if self._fail_codes:
            code = self._fail_codes.pop(0)
            exc = sqlite3.OperationalError("database is locked")
            exc.sqlite_errorcode = code
            raise exc
        self._conn.commit()

    def __getattr__(self, name):
        return getattr(self._conn, name)


class _BeginFailProxy:
    """The first BEGIN IMMEDIATE fails with SQLITE_BUSY; everything else
    delegates to the real connection."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql, *args):
        if sql.strip().upper().startswith("BEGIN"):
            exc = sqlite3.OperationalError("database is locked")
            exc.sqlite_errorcode = 5
            raise exc
        return self._conn.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._conn, name)


# --- REQ-14-06/07: add_embeddings_batch never gives a false confirmation ----

def test_batch_busy_commit_is_not_a_confirmation(tmp_path, monkeypatch):
    db_path = str(tmp_path / "batch.db")
    S.ContextStore(db_path)
    indexer = I.EmbeddingIndex(db_path, _config())
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))
    monkeypatch.setattr(dbretry, "BACKGROUND_DEADLINE_SECONDS", 0.05)
    real_get = indexer._get_connection
    attempts = {"commit": 0}
    monkeypatch.setattr(
        indexer, "_get_connection",
        lambda **kw: _CommitFailProxy(real_get(**kw), [5] * 100000, attempts))

    # The COMMIT stays BUSY past the budget: an explicit failure -- never a
    # positive count for rows that were rolled back (REQ-14-06).
    with pytest.raises(dbretry.DbBudgetExhausted):
        indexer.add_embeddings_batch(
            [("ev1", "seg1", "text", "test-model", 1, "user_message")])
    assert attempts["commit"] > 1            # the COMMIT was repeated ...
    assert len(sent) == 1                    # ... the HTTP was NOT repeated
    assert _embedded_ids(db_path) == set()   # ... and nothing is "stored"


def test_batch_busy_begin_retries_without_repeat_http(tmp_path, monkeypatch):
    db_path = str(tmp_path / "begin.db")
    S.ContextStore(db_path)
    indexer = I.EmbeddingIndex(db_path, _config())
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    real_get = indexer._get_connection
    state = {"first": True}

    def flaky_get(**kw):
        conn = real_get(**kw)
        if state["first"]:
            state["first"] = False
            return _BeginFailProxy(conn)
        return conn

    monkeypatch.setattr(indexer, "_get_connection", flaky_get)
    # BUSY at BEGIN: the ALREADY RECEIVED vectors are persisted again on a
    # fresh connection -- one HTTP call, one committed transaction (REQ-14-07).
    stored = indexer.add_embeddings_batch(
        [("ev1", "seg1", "text", "test-model", 1, "user_message")])
    assert stored == 1
    assert len(sent) == 1
    assert _embedded_ids(db_path) == {"ev1"}


# --- REQ-14-08/10: the ordinary backfill catches up after a DB failure ------

def test_backfill_catches_up_after_a_transient_db_failure(tmp_path, monkeypatch):
    db_path = str(tmp_path / "plugin.db")
    store = S.ContextStore(db_path)
    event_ids = []
    for i in range(3):
        event_id, _inserted = store.add_event(
            session_id="claude_code:s1", segment_id="seg1",
            event_type="user_message", role="user",
            content=f"event stored during the lock {i}", token_estimate=10)
        event_ids.append(event_id)
    config = _config()
    indexer = I.EmbeddingIndex(db_path, config)
    sent = []
    monkeypatch.setattr(requests, "post", _fake_post(sent))
    # A budget shorter than the hold: the failure is explicit, not silent.
    monkeypatch.setattr(dbretry, "BACKGROUND_DEADLINE_SECONDS", 0.05)
    # A short connection timeout so the busy wait does not eat 5 s per attempt.
    real_connect = sqlite3.connect

    def fast_connect(path, *args, **kwargs):
        kwargs["timeout"] = 0.2
        return real_connect(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", fast_connect)

    # T5 shape: a writer holds RESERVED and does not let go.
    holder = real_connect(db_path)
    holder.execute("CREATE TABLE IF NOT EXISTS _hold (x)")
    holder.execute("BEGIN IMMEDIATE")
    holder.execute("INSERT INTO _hold VALUES (1)")

    runner = BF.Backfill(indexer, config)
    try:
        assert runner.step() == 0
        # REQ-14-08: the DB failed -- this is NOT the service rejecting the
        # text. Nothing is skipped, the pass did not step over the batch.
        assert runner._skipped == set()
        assert not runner.finished
        assert BF.counts(db_path, "test-model")["missing"] == 3
        assert _embedded_ids(db_path) == set()
        assert len(sent) == 1                # HTTP ran once, no retry storm
        cursor_held = runner._cursor

        # The hold lifts: the ordinary pass really catches up (REQ-14-10).
        holder.rollback()
        holder.close()
        assert runner.step() == 3
        assert runner.finished
        assert runner._cursor < cursor_held
        assert BF.counts(db_path, "test-model")["missing"] == 0
        assert _embedded_ids(db_path) == set(event_ids)
        assert runner._skipped == set()      # nothing was "rejected"
    finally:
        holder.close()


# --- REQ-14-09: turn outcome -- idempotent retry, no double advance ---------

WINDOW = 20_000
WM = {"assembly_high_watermark_tokens": 800, "assembly_low_watermark_tokens": 600,
      "assembly_hard_max_tokens": 1800}


def _engine(db):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False,
              "protected_tail_turns": 2,
              "context_prepare_mode_text": "prefetch",
              "embedding_dim": DIM, **WM}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.observability.trace_path = str(db) + ".trace.jsonl"
    vec = [1.0] + [0.0] * (eng.indexer.embedding_dim - 1)
    eng.indexer.get_embedding = lambda text, **kw: list(vec)
    eng.indexer.get_embeddings_batch = lambda texts, **kw: [list(vec) for _ in texts]
    return eng


def _host(db):
    host = DummyHost(_engine(db), context_window=WINDOW,
                     system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start("c10")
    return host


def _shutdown(*hosts):
    for host in hosts:
        for attr in ("_embed_executor", "_enrichment_executor", "_prepare_executor"):
            ex = getattr(host.engine, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


def _user(i, words=30, uid=None):
    msg = {"role": "user", "content": f"question {i} " + "lorem " * words}
    if uid is not None:
        msg["message_uid"] = uid
    return msg


def _select(host, history, incoming, turn_id="t1"):
    request = [host.system] + copy.deepcopy(history)
    return host.engine.select_context(
        request, conversation_messages=copy.deepcopy(history),
        incoming_message=copy.deepcopy(incoming), budget_tokens=host.context_window,
        trusted_admission={"source_mode": "explicit_text", "turn_id": turn_id},
        chat_voice_mode=None)


def _complete(host, history, status, saved):
    messages = copy.deepcopy(history) + [{"role": "assistant", "content": "answer"}]
    host.engine.on_turn_complete(messages, turn_status=status, turn_saved=saved)


def _admission_rows(store, session="c10"):
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute(
            "SELECT ordinal, uid, outcome FROM admission_records "
            "WHERE session_id=? ORDER BY ordinal", (session,)).fetchall()
    finally:
        conn.close()


def _head(store, session="c10"):
    conn = sqlite3.connect(store.db_path)
    try:
        return tuple(conn.execute(
            "SELECT committed_ordinal, committed_uid FROM admission_meta "
            "WHERE session_id=?", (session,)).fetchone())
    finally:
        conn.close()


def _busy_error():
    exc = sqlite3.OperationalError("database is locked")
    exc.sqlite_errorcode = 5
    return exc


def test_turn_outcome_retry_is_idempotent(cleanup, tmp_path, monkeypatch):
    host = _host(tmp_path / "outcome.db")
    cleanup(host)
    eng = host.engine
    u = _user(0, uid="u1")
    _select(host, [u], u)
    ordinal = _admission_rows(eng.store)[0][0]

    # The first recording attempt meets a transient DB failure.
    real_complete = S.ContextStore.complete_turn
    calls = {"n": 0}

    def flaky_complete(self, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _busy_error()
        return real_complete(self, **kwargs)

    monkeypatch.setattr(S.ContextStore, "complete_turn", flaky_complete)
    _complete(host, [u], status="completed", saved=True)

    # REQ-14-09: the outcome is NOT lost -- it waits for an idempotent retry
    # keyed by the turn's admission ordinal; the head has not advanced.
    assert len(eng._pending_turn_outcomes) == 1
    assert _admission_rows(eng.store)[0][-1] is None
    assert _head(eng.store) == (-1, None)

    # The next outcome touch retries: the durable CAS records the outcome
    # exactly once.
    eng._record_turn_outcome(None, False)
    assert _admission_rows(eng.store)[0][-1] == "committed"
    assert eng._pending_turn_outcomes == []
    head = _head(eng.store)
    assert head == (ordinal, "u1")

    # Repeating the SAME outcome is idempotent: the head never advances twice.
    again = eng.store.complete_turn(
        profile_id=eng.agent, host_scope=core_module._C10_HOST_SCOPE,
        session_id=eng.session_id, ordinal=ordinal, outcome="committed")
    assert again is True
    assert _head(eng.store) == head


def test_turn_outcome_reconciles_when_the_commit_landed(cleanup, tmp_path, monkeypatch):
    host = _host(tmp_path / "recon.db")
    cleanup(host)
    eng = host.engine
    u = _user(0, uid="u1")
    _select(host, [u], u)
    ordinal = _admission_rows(eng.store)[0][0]

    # The transaction COMMITS, but the client sees an error (the reconciliation
    # case: the durable source and the caller's view diverge).
    real_complete = S.ContextStore.complete_turn
    calls = {"n": 0}

    def landed_then_error(self, **kwargs):
        result = real_complete(self, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            raise _busy_error()
        return result

    monkeypatch.setattr(S.ContextStore, "complete_turn", landed_then_error)
    _complete(host, [u], status="completed", saved=True)

    # The outcome IS durable despite the error the caller saw; the retry is
    # remembered.
    assert _admission_rows(eng.store)[0][-1] == "committed"
    assert len(eng._pending_turn_outcomes) == 1
    head_after_landed = _head(eng.store)
    assert head_after_landed == (ordinal, "u1")

    # The retry reconciles with the durable source: the same outcome is the
    # idempotent True and the committed head does NOT advance twice.
    eng._record_turn_outcome(None, False)
    assert eng._pending_turn_outcomes == []
    assert _head(eng.store) == head_after_landed


# --- REQ-14-16: the worker does not rewrite unchanged inbox progress --------

def _engine_factory(db_path, cfg):
    def make(agent):
        core = WeftCore(db_path, cfg, agent=agent)
        core.indexer.get_embedding = lambda text: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
        return core
    return make


def _progress_row(store, key):
    conn = sqlite3.connect(store.db_path)
    try:
        return tuple(conn.execute(
            "SELECT byte_offset, lines_done, updated_at FROM inbox_progress "
            "WHERE inbox_file=?", (key,)).fetchone())
    finally:
        conn.close()


def test_worker_does_not_rewrite_unchanged_inbox_progress(tmp_path, monkeypatch):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    os.makedirs(os.path.dirname(db_path))
    cfg = _config(embedding_enabled=False)
    writes = []
    real_set = S.ContextStore.set_inbox_progress

    def spy(self, key, offset, lines):
        writes.append((key, offset, lines))
        return real_set(self, key, offset, lines)

    monkeypatch.setattr(S.ContextStore, "set_inbox_progress", spy)
    worker = W.Worker(home=home, config=cfg,
                      engine_factory=_engine_factory(db_path, cfg))
    try:
        path = inbox.append_event(home, "dummy", "user_message",
                                  {"session_id": "s", "text": "hello"}, "s")
        assert worker.run_once()["lines"] == 1
        assert len(writes) == 1                       # progress changed -> written
        before = _progress_row(worker.store, "dummy/s.jsonl")

        # An idle poll (no new complete line): NO write at all -- no commit,
        # no fresh updated_at (REQ-14-16).
        assert worker.run_once()["lines"] == 0
        assert len(writes) == 1
        assert _progress_row(worker.store, "dummy/s.jsonl") == before

        # A new line: written as before.
        inbox.append_event(home, "dummy", "user_message",
                           {"session_id": "s", "text": "again"}, "s")
        assert worker.run_once()["lines"] == 1
        assert len(writes) == 2
        assert writes[1][1] > writes[0][1]
        assert os.path.getsize(path) == writes[1][1]  # offset semantics kept
    finally:
        worker.close()