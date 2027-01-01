"""SPEC-WEFTCTX-14 wave 1: schema preparation outside agent cloning (A,
REQ-14-01..05) and the operation-deadline/retry helpers (C, REQ-14-11..15).

Mechanism under test (recon T5): a writer stuck in commit() holds PENDING
and starves every new connection; the engine clone used to run uncaught DDL
(`ContextStore._init_db`) and died with "database is locked", dropping the
agent to the built-in compressor.
"""
import copy
import json
import logging
import os
import sqlite3
import threading
import time

import pytest
from weftctx_plugin import store as S
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx import dbretry
from weftctx_plugin.weftctx.core import WeftCore

DIM = 8


def _engine_config():
    return PluginConfig({
        "active_window_tokens": 100000,
        "llm_enrichment_enabled": False, "reranker_enabled": False,
        "cross_session_bootstrap_enabled": False, "reindex_on_model_change": False,
        "pass_through_overhead_initial": 0, "embedding_dim": DIM,
    })


def _engine(db):
    eng = WeftCore(str(db), _engine_config(), agent="claude_code")
    return eng


def _shut(eng):
    eng._embed_executor.shutdown(wait=True)
    eng._enrichment_executor.shutdown(wait=True)


class _CommitProxy:
    """sqlite3.Connection attributes are read-only; a thin proxy lets the
    tests make COMMIT fail with chosen sqlite codes while every other call
    delegates to the real connection."""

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


# --- A: cloning without schema preparation ---------------------------------

def test_clone_does_not_touch_sqlite(tmp_path, monkeypatch):
    db = tmp_path / "plugin.db"
    eng = _engine(db)
    clone = None
    try:
        prepared = eng.store.prepared_schema
        assert prepared is not None
        assert prepared.schema_version == S.SCHEMA_VERSION

        # DDL, COUNT(*) and the vec-schema probe all need a SQLite
        # connection: none may be opened while the clone is built.
        def forbidden(*args, **kwargs):
            raise AssertionError("clone must not open a SQLite connection")

        monkeypatch.setattr(sqlite3, "connect", forbidden)
        clone = copy.deepcopy(eng)
        monkeypatch.undo()

        # REQ-14-02: the verified (immutable) config is shared; connections
        # and mutable state stay per-clone.
        assert clone.store.prepared_schema is prepared
        assert clone.store is not eng.store
        assert clone._pending_tool_calls is not eng._pending_tool_calls
        assert clone.config is not eng.config

        # The clone works on its own lazily opened connection.
        clone.store.create_session("clone-sess", "cli")
        conn = sqlite3.connect(str(db))
        assert conn.execute(
            "SELECT COUNT(*) FROM sessions WHERE session_id='clone-sess'"
        ).fetchone()[0] == 1
        conn.close()
    finally:
        _shut(eng)
        if clone is not None:
            _shut(clone)


def test_clone_skips_startup_maintenance(tmp_path, monkeypatch):
    db = tmp_path / "plugin.db"
    calls = []
    monkeypatch.setattr(S.ContextStore, "delete_empty_sessions",
                        lambda self, **kwargs: calls.append(1) or 0)
    eng = _engine(db)
    try:
        assert len(calls) == 1          # first engine of the process
        clone = copy.deepcopy(eng)
        assert len(calls) == 1          # the clone must not wait on SQLite
        _shut(clone)
    finally:
        _shut(eng)


def test_clone_rejects_unverified_storage(tmp_path):
    db = tmp_path / "plugin.db"
    eng = _engine(db)
    try:
        prepared = eng.store.prepared_schema
        # Another dimension is not the verified configuration (REQ-14-04).
        with pytest.raises(ValueError, match="embedding_dim"):
            S.ContextStore(str(db), embedding_dim=DIM + 8,
                           prepared_schema=prepared)
        # A swapped database file is not success either.
        os.remove(str(db))
        conn = sqlite3.connect(str(db))
        conn.execute("CREATE TABLE x (a)")
        conn.commit()
        conn.close()
        with pytest.raises(ValueError, match="identity"):
            S.ContextStore(str(db), embedding_dim=DIM,
                           prepared_schema=prepared)
    finally:
        _shut(eng)


# --- A: cross-process coordination ------------------------------------------

def test_prepared_marker_is_reused_without_ddl(tmp_path, monkeypatch):
    db = str(tmp_path / "reuse.db")
    first = S.ensure_schema(db, DIM)
    # Simulate a fresh process: no in-memory cache, only the marker.
    S._PREPARED_SCHEMAS.clear()

    def forbidden(*args, **kwargs):
        raise AssertionError("marker reuse must not touch SQLite")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    second = S.ensure_schema(db, DIM)
    assert second.schema_version == first.schema_version
    assert second.db_inode == first.db_inode


def test_prepare_waits_for_other_process_then_budget_exhausts(tmp_path):
    db = str(tmp_path / "waiting.db")
    # A live 'preparing' marker from OUR pid stands in for another process
    # that is preparing: this process must wait with budget C, then fail
    # explicitly -- never silently, never by repeating the DDL.
    with open(db + ".init.json", "w", encoding="utf-8") as handle:
        json.dump({"status": "preparing", "pid": os.getpid(),
                   "ts": time.time()}, handle)
    with pytest.raises(dbretry.DbBudgetExhausted):
        S.ensure_schema(db, DIM, budget_seconds=0.5)
    # The marker of the "other process" was not taken over.
    with open(db + ".init.json", encoding="utf-8") as handle:
        assert json.load(handle)["status"] == "preparing"


def test_stale_preparing_marker_is_taken_over(tmp_path):
    db = str(tmp_path / "stale.db")
    # A dead preparer: the lock is stale and must be taken over, not waited on.
    with open(db + ".init.json", "w", encoding="utf-8") as handle:
        json.dump({"status": "preparing", "pid": os.getpid(),
                   "ts": time.time() - S.STALE_INIT_LOCK_SECONDS - 1}, handle)
    prepared = S.ensure_schema(db, DIM, budget_seconds=5.0)
    assert prepared.schema_version == S.SCHEMA_VERSION


def test_prepare_survives_pending_lock_within_budget(tmp_path):
    db = str(tmp_path / "contention.db")
    # Raw database WITHOUT a WeftCtx marker: ensure_schema must do the real
    # preparation. T5 shape: a writer holds RESERVED and blocks in commit()
    # behind a SHARED reader -- it holds PENDING and starves every new
    # connection until the reader lets go.
    raw = sqlite3.connect(db)
    raw.execute("""CREATE TABLE events (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL, segment_id TEXT NOT NULL,
        timestamp TEXT NOT NULL, type TEXT NOT NULL, role TEXT NOT NULL,
        content TEXT, tool_name TEXT NULL, tool_input TEXT NULL,
        token_estimate INTEGER DEFAULT 0)""")
    raw.execute("""CREATE TABLE sessions (
        session_id TEXT PRIMARY KEY, parent_id TEXT NULL,
        interface TEXT NOT NULL, label TEXT NULL,
        created_at TEXT NOT NULL, last_active TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'active')""")
    raw.commit()
    raw.close()

    # check_same_thread=False: the unstick thread releases these connections.
    writer = sqlite3.connect(db, timeout=30.0, check_same_thread=False)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("INSERT INTO events (id, session_id, segment_id, timestamp,"
                   " type, role) VALUES ('held', 's', 'seg', '2027-01-01',"
                   " 'user_message', 'user')")
    reader = sqlite3.connect(db, timeout=5.0, check_same_thread=False)
    reader.execute("BEGIN")
    reader.execute("SELECT COUNT(*) FROM events").fetchone()   # holds SHARED

    released = threading.Event()

    def unstick():
        time.sleep(0.5)
        reader.rollback()
        writer.commit()          # was waiting for EXCLUSIVE; completes now
        writer.close()
        reader.close()
        released.set()

    thread = threading.Thread(target=unstick)
    thread.start()
    try:
        time.sleep(0.2)          # the writer is now blocked in commit()
        prepared = S.ensure_schema(db, DIM, budget_seconds=8.0)
        assert released.wait(10)
        assert prepared.schema_version == S.SCHEMA_VERSION
        conn = sqlite3.connect(db)
        names = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        # The real schema was prepared once the contention lifted.
        assert {"embedding_index", "vec_items_meta", "admission_records"} <= names
    finally:
        thread.join(15)


# --- C: deadlines, retries, distinct outcomes --------------------------------

@pytest.mark.parametrize("code,outcome", [
    (5, dbretry.OUTCOME_BUSY),
    (261, dbretry.OUTCOME_BUSY),          # SQLITE_BUSY_RECOVERY: still BUSY
    (517, dbretry.OUTCOME_BUSY_SNAPSHOT),
    (6, dbretry.OUTCOME_LOCKED),
    (262, dbretry.OUTCOME_LOCKED),        # SQLITE_LOCKED_SHAREDCACHE
    (13, dbretry.OUTCOME_FULL),
    (10, dbretry.OUTCOME_IOERR),
    (266, dbretry.OUTCOME_IOERR),
    (11, dbretry.OUTCOME_CORRUPT),
    (26, dbretry.OUTCOME_CORRUPT),
    (1, dbretry.OUTCOME_OTHER),
])
def test_classify_error_codes(code, outcome):
    exc = sqlite3.OperationalError("x")
    exc.sqlite_errorcode = code
    assert dbretry.classify_error(exc) == outcome


def test_classify_error_message_fallback():
    assert dbretry.classify_error(
        sqlite3.OperationalError("database is locked")) == dbretry.OUTCOME_BUSY
    assert dbretry.classify_error(
        sqlite3.OperationalError("database table is locked")) == dbretry.OUTCOME_LOCKED
    assert dbretry.classify_error(
        sqlite3.OperationalError("database is corrupt")) == dbretry.OUTCOME_CORRUPT


def test_commit_busy_retries_commit_not_inserts(tmp_path, monkeypatch):
    db = str(tmp_path / "commit.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    conn.commit()
    sleeps = []
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: sleeps.append(seconds))
    attempts = {"commit": 0}
    proxied = _CommitProxy(conn, [5, 5], attempts)

    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO t VALUES ('a')")     # the insert runs ONCE
    deadline = dbretry.OperationDeadline(10.0, "test")
    dbretry.commit_with_retry(proxied, deadline, "commit")

    assert attempts["commit"] == 3                 # only the COMMIT repeated
    assert len(sleeps) == 2
    assert all(0.0 < seconds <= dbretry.RETRY_PAUSE_MAX_SECONDS for seconds in sleeps)
    check = sqlite3.connect(db)
    assert check.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
    check.close()
    conn.close()


@pytest.mark.parametrize("code,outcome", [
    (6, dbretry.OUTCOME_LOCKED),
    (262, dbretry.OUTCOME_LOCKED),
    (13, dbretry.OUTCOME_FULL),
    (10, dbretry.OUTCOME_IOERR),
    (266, dbretry.OUTCOME_IOERR),
    (11, dbretry.OUTCOME_CORRUPT),
    (26, dbretry.OUTCOME_CORRUPT),
])
def test_non_busy_codes_fail_fast_without_retry(tmp_path, monkeypatch, code, outcome):
    db = str(tmp_path / "failfast.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    conn.commit()
    sleeps = []
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: sleeps.append(seconds))
    attempts = {"commit": 0}
    proxied = _CommitProxy(conn, [code], attempts)

    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO t VALUES ('a')")
    deadline = dbretry.OperationDeadline(10.0, "test")
    with pytest.raises(sqlite3.OperationalError):
        dbretry.commit_with_retry(proxied, deadline, "commit")

    assert attempts["commit"] == 1                 # no retry loop under "locked"
    assert sleeps == []
    conn.close()


def test_snapshot_busy_rolls_back_and_retries_whole_transaction(tmp_path, monkeypatch):
    db = str(tmp_path / "snapshot.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    conn.commit()
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    attempts = {"commit": 0, "body": 0}

    # Each attempt gets a FRESH connection (run_transaction closes each one);
    # the first COMMIT fails with SQLITE_BUSY_SNAPSHOT, the second lands.
    def connect():
        return _CommitProxy(sqlite3.connect(db), [517] if attempts["commit"] == 0
                            else [], attempts)

    def body(active):
        attempts["body"] += 1
        active.execute("INSERT OR REPLACE INTO t VALUES ('a')")

    deadline = dbretry.OperationDeadline(10.0, "test")
    dbretry.run_transaction(connect, body, deadline)

    assert attempts["body"] == 2                   # whole transaction re-run
    assert attempts["commit"] == 2
    check = sqlite3.connect(db)
    assert check.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
    check.close()
    conn.close()


def test_retry_logs_carry_no_event_text(tmp_path, monkeypatch, caplog):
    db = str(tmp_path / "logs.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (body TEXT)")
    conn.commit()
    secret = "SUPER-SECRET-EVENT-TEXT-9f3a"
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO t VALUES (?)", (secret,))
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    attempts = {"commit": 0}
    proxied = _CommitProxy(conn, [5], attempts)

    caplog.set_level(logging.WARNING)
    deadline = dbretry.OperationDeadline(10.0, "worker-test")
    dbretry.commit_with_retry(proxied, deadline, "commit")

    text = caplog.text
    assert "role=worker-test" in text              # REQ-14-15 fields ...
    assert "stage=commit" in text
    assert "outcome=busy" in text
    assert "code=5" in text
    assert "waited=" in text
    assert secret not in text                      # ... and no event text.
    conn.close()


def test_budget_exhaustion_is_explicit(tmp_path, monkeypatch):
    db = str(tmp_path / "exhaust.db")
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    conn.commit()
    # Every commit stays BUSY: the deadline must end in an explicit failure
    # carrying role/stage/outcome -- never a silent give-up (REQ-14-14).
    attempts = {"commit": 0}
    proxied = _CommitProxy(conn, [5] * 100000, attempts)
    monkeypatch.setattr(dbretry.time, "sleep", lambda seconds: None)
    conn.execute("BEGIN IMMEDIATE")
    deadline = dbretry.OperationDeadline(0.05, "interactive-test")
    with pytest.raises(dbretry.DbBudgetExhausted) as excinfo:
        dbretry.commit_with_retry(proxied, deadline, "commit")
    assert excinfo.value.role == "interactive-test"
    assert excinfo.value.outcome == dbretry.OUTCOME_BUSY
    assert attempts["commit"] > 1
    conn.close()