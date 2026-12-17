"""Multi-agent session metadata: additive schema, WAL policy, session sources."""
import json
import sqlite3

import pytest

from weftctx_plugin import migrations
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.store import ContextStore
from weftctx_plugin.weftctx.core import WeftCore

OLD_SCHEMA = """
CREATE TABLE sessions (
    session_id TEXT PRIMARY KEY,
    parent_id TEXT NULL,
    interface TEXT NOT NULL,
    label TEXT NULL,
    created_at TEXT NOT NULL,
    last_active TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE events (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    type TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT,
    tool_name TEXT NULL,
    tool_input TEXT NULL,
    token_estimate INTEGER DEFAULT 0,
    tool_call_id TEXT
);
"""


def _old_db(path, events=2):
    conn = sqlite3.connect(path)
    conn.executescript(OLD_SCHEMA)
    conn.execute(
        "INSERT INTO sessions (session_id, parent_id, interface, created_at, last_active, status) "
        "VALUES ('old-session', NULL, 'cli', '2026-01-01', '2026-01-02', 'active')")
    for i in range(events):
        conn.execute(
            "INSERT INTO events (id, session_id, segment_id, timestamp, type, role, content) "
            "VALUES (?, 'old-session', 'seg_1', ?, 'user_message', 'user', ?)",
            (f"e{i}", f"2026-01-0{i + 1}", f"hello {i}"))
    conn.commit()
    conn.close()
    return path


def _journal_mode(path):
    conn = sqlite3.connect(path)
    try:
        return conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()


def _columns(path, table):
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    finally:
        conn.close()


def _table_names(path):
    conn = sqlite3.connect(path)
    try:
        return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        conn.close()


def _index_names(path, table):
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute(f"PRAGMA index_list({table})")}
    finally:
        conn.close()


def test_old_database_gets_additive_schema(tmp_path):
    db = _old_db(tmp_path / "old.db")
    before = sqlite3.connect(db)
    old_row = dict(zip([d[0] for d in before.execute("SELECT * FROM sessions").description],
                       before.execute("SELECT * FROM sessions").fetchone()))
    before.close()

    ContextStore(str(db))
    assert _columns(db, "sessions") == {
        "session_id", "parent_id", "interface", "label", "created_at", "last_active",
        "status", "agent", "cwd", "host_meta"}
    assert {"host_markers", "inbox_progress"} <= _table_names(db)
    assert {"idx_sessions_agent", "idx_sessions_cwd_active"} <= _index_names(db, "sessions")
    assert "idx_host_markers_session" in _index_names(db, "host_markers")

    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM sessions WHERE session_id='old-session'").fetchone()
    assert {k: row[k] for k in old_row} == old_row
    assert row["agent"] is None and row["cwd"] is None and row["host_meta"] is None
    assert [r[0] for r in conn.execute("SELECT id FROM events ORDER BY id")] == ["e0", "e1"]
    conn.close()

    ContextStore(str(db))
    assert _columns(db, "sessions") == {
        "session_id", "parent_id", "interface", "label", "created_at", "last_active",
        "status", "agent", "cwd", "host_meta"}
    assert {"idx_sessions_agent", "idx_sessions_cwd_active"} <= _index_names(db, "sessions")
    conn = sqlite3.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
    conn.close()


def test_fresh_database_is_wal(tmp_path):
    db = tmp_path / "fresh.db"
    ContextStore(str(db))
    assert _journal_mode(db) == "wal"


def test_populated_database_keeps_its_journal_mode(tmp_path):
    db = _old_db(tmp_path / "populated.db")
    assert _journal_mode(db) == "delete"
    ContextStore(str(db))
    assert _journal_mode(db) == "delete"
    assert _columns(db, "sessions") >= {"agent", "cwd", "host_meta"}


def test_enable_wal_switches_and_backs_up(tmp_path):
    db = _old_db(tmp_path / "legacy.db")
    backup = tmp_path / "backup.db"

    report = migrations.enable_wal(db, backup)

    assert report == {"changed": True, "journal_mode": "wal",
                      "backup_path": str(backup.resolve())}
    assert _journal_mode(db) == "wal"
    assert backup.exists()
    assert _journal_mode(backup) != "wal"
    conn = sqlite3.connect(backup)
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
    conn.close()


def test_enable_wal_refuses_existing_backup_and_same_path(tmp_path):
    db = _old_db(tmp_path / "legacy.db")
    existing = tmp_path / "existing.db"
    existing.write_text("preserve")
    with pytest.raises(FileExistsError):
        migrations.enable_wal(db, existing)
    assert existing.read_text() == "preserve"
    assert _journal_mode(db) == "delete"

    with pytest.raises(ValueError, match="database path"):
        migrations.enable_wal(db, db)
    assert _journal_mode(db) == "delete"


def test_enable_wal_is_noop_when_already_wal(tmp_path):
    db = tmp_path / "fresh.db"
    ContextStore(str(db))
    backup = tmp_path / "never.db"

    report = migrations.enable_wal(db, backup)

    assert report == {"changed": False, "journal_mode": "wal", "backup_path": None}
    assert not backup.exists()


def test_add_event_writes_session_meta_once(tmp_path):
    store = ContextStore(str(tmp_path / "meta.db"))
    store.add_event(
        "s1", "seg_1", "user_message", "user", "hello",
        session_meta={"interface": "cli", "agent": "codex", "cwd": "/tmp/x",
                      "host_meta": {"model": "m"}})
    conn = store._get_connection()
    row = conn.execute("SELECT * FROM sessions WHERE session_id='s1'").fetchone()
    assert row["interface"] == "cli"
    assert row["agent"] == "codex"
    assert row["cwd"] == "/tmp/x"
    assert json.loads(row["host_meta"]) == {"model": "m"}

    store.add_event(
        "s1", "seg_1", "user_message", "user", "again",
        session_meta={"interface": "tui", "agent": "claude", "cwd": "/elsewhere",
                      "host_meta": {"model": "other"}})
    row = conn.execute("SELECT * FROM sessions WHERE session_id='s1'").fetchone()
    assert (row["interface"], row["agent"], row["cwd"]) == ("cli", "codex", "/tmp/x")
    assert json.loads(row["host_meta"]) == {"model": "m"}

    store.add_event("s2", "seg_1", "user_message", "user", "plain")
    row = conn.execute("SELECT * FROM sessions WHERE session_id='s2'").fetchone()
    conn.close()
    assert row["interface"] == "unknown"
    assert row["agent"] is None and row["cwd"] is None and row["host_meta"] is None


def test_create_session_writes_agent_columns(tmp_path):
    store = ContextStore(str(tmp_path / "create.db"))
    store.create_session("s1", "cli", agent="claude", cwd="/work",
                         host_meta={"model": "opus"})
    store.create_session("s2", "tui")
    conn = store._get_connection()
    row = conn.execute("SELECT * FROM sessions WHERE session_id='s1'").fetchone()
    plain = conn.execute("SELECT * FROM sessions WHERE session_id='s2'").fetchone()
    conn.close()
    assert (row["agent"], row["cwd"]) == ("claude", "/work")
    assert json.loads(row["host_meta"]) == {"model": "opus"}
    assert plain["agent"] is None and plain["cwd"] is None and plain["host_meta"] is None


def test_reassign_session_inherits_agent_columns(tmp_path):
    store = ContextStore(str(tmp_path / "reassign.db"))
    store.create_session("old", "cli", agent="codex", cwd="/repo",
                         host_meta={"model": "m"})
    store.add_event("old", "seg_1", "user_message", "user", "hello")

    assert store.reassign_session("old", "new") > 0

    conn = store._get_connection()
    row = conn.execute("SELECT * FROM sessions WHERE session_id='new'").fetchone()
    assert (row["agent"], row["cwd"]) == ("codex", "/repo")
    assert json.loads(row["host_meta"]) == {"model": "m"}

    store.reassign_session("ghost", "ghost-new")
    ghost = conn.execute("SELECT * FROM sessions WHERE session_id='ghost-new'").fetchone()
    conn.close()
    assert ghost is not None
    assert ghost["agent"] is None and ghost["cwd"] is None and ghost["host_meta"] is None


def test_get_session_sources(tmp_path):
    store = ContextStore(str(tmp_path / "sources.db"))
    store.create_session("a", "tui")
    store.create_session("b", "cli", agent="codex", cwd="/w")

    assert store.get_session_sources([]) == {}
    assert store.get_session_sources(["a", "b", "missing"]) == {
        "a": {"agent": "hermes", "cwd": None, "interface": "tui"},
        "b": {"agent": "codex", "cwd": "/w", "interface": "cli"},
    }

    conn = store._get_connection()
    conn.executemany(
        "INSERT OR IGNORE INTO sessions (session_id, interface, created_at, last_active, status) "
        "VALUES (?, 'cli', 't', 't', 'active')",
        [(f"s{i}",) for i in range(600)])
    conn.commit()
    conn.close()
    sources = store.get_session_sources([f"s{i}" for i in range(1200)] + ["absent"])
    assert len(sources) == 600
    assert sources["s0"] == {"agent": "hermes", "cwd": None, "interface": "cli"}
    assert "s600" not in sources and "absent" not in sources


def _engine(tmp_path, name="core.db", **kwargs):
    values = {"pass_through_overhead_initial": 0, "llm_enrichment_enabled": False,
              "reranker_enabled": False}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / name), config=cfg, **kwargs)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    return eng


def _shutdown(engine):
    for attr in ("_embed_executor", "_enrichment_executor"):
        executor = getattr(engine, attr, None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


def _session_row(engine, session_id):
    conn = engine.store._get_connection()
    try:
        return conn.execute("SELECT * FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    finally:
        conn.close()


def test_core_writes_agent_metadata_for_non_hermes(tmp_path):
    eng = _engine(tmp_path, "codex.db", agent="codex")
    try:
        eng.on_session_start("sid", cwd="/tmp/x", host_meta={"model": "m"})
        eng.on_turn_complete([{"role": "user", "content": "hello from codex"}], usage=None)
        row = _session_row(eng, "sid")
    finally:
        _shutdown(eng)
    assert eng.store.count_events("sid") == 1
    assert row["agent"] == "codex"
    assert row["cwd"] == "/tmp/x"
    assert json.loads(row["host_meta"]) == {"model": "m"}


def test_core_default_agent_leaves_sessions_unlabeled(tmp_path):
    eng = _engine(tmp_path, "hermes.db")
    try:
        eng.on_session_start("sid", platform="cli")
        eng.on_turn_complete([{"role": "user", "content": "hello from hermes"}], usage=None)
        row = _session_row(eng, "sid")
    finally:
        _shutdown(eng)
    assert eng.store.count_events("sid") == 1
    assert row["agent"] is None
    assert row["interface"] == "cli"
