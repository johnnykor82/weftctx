"""Universal memory, step 4: worker internals, queue progress and the command.
"""
import json
import os
import pathlib
import subprocess
import sys
from datetime import datetime, timezone

import pytest

from weftctx import inbox
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.store import ContextStore
from weftctx.worker import Worker, truncate

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _config(**overrides):
    values = {"adapter_capabilities": ["memory"], "llm_enrichment_enabled": False,
              "reranker_enabled": False, "pass_through_overhead_initial": 0,
              "embedding_dim": 2, **overrides}
    return PluginConfig(values)


def _engine_factory(db_path, cfg, created):
    def make(agent):
        core = WeftCore(db_path, cfg, agent=agent)
        core.indexer.get_embedding = lambda text: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts: [[1.0, 0.0] for _ in texts]
        created.append(core)
        return core

    return make


def _queue(home, session, texts):
    inbox.append_event(home, "dummy", "session_start",
                       {"session_id": session, "source": "startup"}, session)
    for text in texts:
        inbox.append_event(home, "dummy", "user_message",
                           {"session_id": session, "text": text}, session)


def _run_cli(args, home):
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(home), WEFTCTX_HOME=str(home))
    return subprocess.run([sys.executable, "-m", "weftctx.cli", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


# ------------------------------------------------------------------ truncate


def test_truncate_keeps_head_and_tail():
    assert truncate("short", 100) == "short"
    assert truncate("short", 0) == "short"
    assert truncate("short", None) == "short"
    assert truncate(None, 10) == ""

    text = "a" * 10 + "b" * 10 + "c" * 10
    assert truncate(text, 10) == "aaaaa\n…[20 chars cut]…\nccccc"
    assert truncate(text, 30) == text


# ------------------------------------------------------------------ store


def test_host_markers_are_deduplicated_and_ordered(tmp_path):
    store = ContextStore(str(tmp_path / "memory.db"))
    store.create_session("s", "cli")

    store.add_host_marker("s", "session_start", "2026-01-01T00:00:02+00:00",
                          {"source": "startup"})
    store.add_host_marker("s", "session_start", "2026-01-01T00:00:02+00:00",
                          {"source": "startup"})
    store.add_host_marker("s", "session_end", "2026-01-01T00:00:01+00:00",
                          {"reason": "exit"})

    markers = store.list_host_markers("s")
    assert [(marker["kind"], marker["ts"]) for marker in markers] == [
        ("session_end", "2026-01-01T00:00:01+00:00"),
        ("session_start", "2026-01-01T00:00:02+00:00"),
    ]
    assert markers[0]["payload"] == {"reason": "exit"}
    assert markers[1]["payload"] == {"source": "startup"}
    assert store.list_host_markers("other") == []


def test_inbox_progress_is_upserted(tmp_path):
    store = ContextStore(str(tmp_path / "memory.db"))
    assert store.get_inbox_progress("dummy/a.jsonl") == {"byte_offset": 0, "lines_done": 0}

    store.set_inbox_progress("dummy/a.jsonl", 10, 1)
    store.set_inbox_progress("dummy/a.jsonl", 25, 3)
    assert store.get_inbox_progress("dummy/a.jsonl") == {"byte_offset": 25, "lines_done": 3}

    conn = store._get_connection()
    try:
        row = conn.execute("SELECT updated_at FROM inbox_progress "
                           "WHERE inbox_file='dummy/a.jsonl'").fetchone()
    finally:
        conn.close()
    assert row["updated_at"]


def test_set_session_status_only_touches_existing_rows(tmp_path):
    store = ContextStore(str(tmp_path / "memory.db"))
    store.create_session("s", "cli")

    store.set_session_status("s", "paused")
    assert store.session_exists("s") == "paused"

    store.set_session_status("missing", "paused")
    assert store.session_exists("missing") is None


# ------------------------------------------------------------------ worker


def test_lru_eviction_records_both_files_and_stops_evicted_cores(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    created = []
    cfg = _config()
    _queue(home, "a", ["first"])
    _queue(home, "b", ["second"])

    worker = Worker(home=home, config=cfg, max_sessions=1,
                    engine_factory=_engine_factory(db_path, cfg, created))
    try:
        stats = worker.run_once()
        assert stats == {"files": 2, "lines": 4, "skipped_agents": [], "errors": 0}
        assert worker.store.count_events("dummy:a") == 1
        assert worker.store.count_events("dummy:b") == 1
        assert list(worker._states) == ["dummy/b.jsonl"]

        evicted = created[0]
        with pytest.raises(RuntimeError):
            evicted._embed_executor.submit(lambda: None)
        with pytest.raises(RuntimeError):
            evicted._enrichment_executor.submit(lambda: None)
    finally:
        worker.close()

    for core in created:
        for attr in ("_embed_executor", "_enrichment_executor"):
            with pytest.raises(RuntimeError):
                getattr(core, attr).submit(lambda: None)


def test_sequence_gap_in_progress_drops_the_cached_state(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    created = []
    cfg = _config()
    _queue(home, "s", ["hello"])

    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, created))
    try:
        worker.run_once()
        assert worker.store.count_events("dummy:s") == 1
        # Another process moved the cursor forward: the cached transcript is stale.
        worker.store.set_inbox_progress("dummy/s.jsonl", 0, 0)
        stats = worker.run_once()
        assert stats["lines"] == 2
        assert worker.store.count_events("dummy:s") == 1
    finally:
        worker.close()


# --------------------------------------------------- hook times on events


def _queue_lines(home, session, lines):
    """Queue envelopes with our own timestamps (the hook stamps them itself)."""
    path = os.path.join(home, "inbox", "dummy", f"{session}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for ts, event, payload in lines:
            handle.write(json.dumps({"v": 1, "ts": ts, "agent": "dummy", "event": event,
                                     "payload": payload}, ensure_ascii=False) + "\n")
    return path


def test_worker_events_keep_the_time_of_their_hook(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    ts = ["2026-02-01T10:00:00+00:00", "2026-02-01T10:01:00+00:00",
          "2026-02-01T10:02:00+00:00", "2026-02-01T10:05:00+00:00",
          "2026-02-01T10:06:00+00:00", "2026-02-01T10:09:00+00:00"]
    _queue_lines(home, "s", [
        (ts[0], "session_start", {"session_id": "s", "source": "startup"}),
        (ts[1], "user_message", {"session_id": "s", "text": "first"}),
        (ts[2], "tool", {"session_id": "s", "name": "Bash", "tool_use_id": "call-1",
                         "input": {"command": "ls"}, "output": "a.txt"}),
        (ts[3], "stop", {"session_id": "s", "text": "first answer"}),
        (ts[4], "user_message", {"session_id": "s", "text": "second"}),
        (ts[5], "stop", {"session_id": "s", "text": "second answer"}),
    ])
    cfg = _config()
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, []))
    try:
        worker.run_once()
        conn = worker.store._get_connection()
        try:
            rows = conn.execute(
                "SELECT type, content, timestamp FROM events WHERE session_id='dummy:s'").fetchall()
        finally:
            conn.close()
    finally:
        worker.close()

    by_text = {r["content"]: r["timestamp"] for r in rows
               if r["type"] in ("user_message", "assistant_message")}
    assert by_text == {"first": ts[1], "first answer": ts[3],
                       "second": ts[4], "second answer": ts[5]}
    # The call and its result came from the same hook event: same time.
    tool_rows = [r for r in rows if r["type"] in ("tool_call", "tool_output")]
    assert {r["timestamp"] for r in tool_rows} == {ts[2]}
    assert all("_weftctx_ts" not in (r["content"] or "") for r in rows)


def test_replaying_the_same_queue_file_keeps_the_same_events_and_times(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    _queue_lines(home, "s", [
        ("2026-02-01T10:00:00+00:00", "session_start", {"session_id": "s"}),
        ("2026-02-01T10:01:00+00:00", "user_message", {"session_id": "s", "text": "once"}),
        ("2026-02-01T10:02:00+00:00", "stop", {"session_id": "s", "text": "answered"}),
    ])
    cfg = _config()
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, []))
    try:
        worker.run_once()
        count = worker.store.count_events("dummy:s")
        # Another process rewound the cursor; the same file is replayed.
        worker.store.set_inbox_progress("dummy/s.jsonl", 0, 0)
        worker.run_once()
        assert worker.store.count_events("dummy:s") == count == 2
        conn = worker.store._get_connection()
        try:
            rows = conn.execute("SELECT content, timestamp FROM events "
                                "WHERE session_id='dummy:s' ORDER BY timestamp").fetchall()
        finally:
            conn.close()
        assert [(r["content"], r["timestamp"]) for r in rows] == [
            ("once", "2026-02-01T10:01:00+00:00"),
            ("answered", "2026-02-01T10:02:00+00:00"),
        ]
    finally:
        worker.close()


def test_ingest_without_the_private_key_still_uses_now(tmp_path):
    core = WeftCore(str(tmp_path / "memory.db"), _config(), agent="hermes")
    core.on_session_start("hermes-session", agent="hermes")
    before = datetime.now(timezone.utc).isoformat()
    core.ingest_turn([{"role": "user", "content": "plain hermes turn"}])
    after = datetime.now(timezone.utc).isoformat()
    conn = core.store._get_connection()
    try:
        row = conn.execute("SELECT timestamp FROM events "
                           "WHERE session_id=? AND type='user_message'",
                           (core.session_id,)).fetchone()
    finally:
        conn.close()
    assert before <= row["timestamp"] <= after


def test_an_unreadable_time_is_ignored(tmp_path):
    core = WeftCore(str(tmp_path / "memory.db"), _config(), agent="hermes")
    core.on_session_start("hermes-session", agent="hermes")
    before = datetime.now(timezone.utc).isoformat()
    core.ingest_turn([{"role": "user", "content": "bad stamp", "_weftctx_ts": "yesterday"}])
    after = datetime.now(timezone.utc).isoformat()
    conn = core.store._get_connection()
    try:
        row = conn.execute("SELECT content, timestamp FROM events WHERE type='user_message'"
                           ).fetchone()
    finally:
        conn.close()
    assert row["content"] == "bad stamp"
    assert before <= row["timestamp"] <= after


# ------------------------------------------------------------------ command


def test_cli_worker_once_creates_the_database(tmp_path):
    home = tmp_path / "home"
    result = _run_cli(["worker", "--once"], home)
    assert result.returncode == 0, result.stderr
    assert (home / "db" / "plugin.db").exists()


def test_queue_of_unknown_agent_is_left_untouched(tmp_path):
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    path = inbox.append_event(home, "future_host", "user_message", {"session_id": "s"}, "s")
    cfg = _config()
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, []))
    try:
        worker.run_once()
        assert worker.store.get_inbox_progress("future_host/s.jsonl")["byte_offset"] == 0
    finally:
        worker.close()
    assert os.path.getsize(path) > 0


def test_unreadable_payload_is_skipped_and_the_rest_recorded(tmp_path, monkeypatch):
    from weftctx.hosts import dummy
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    _queue(home, "s", ["before"])
    inbox.append_event(home, "dummy", "poison", {"session_id": "s"}, "s")
    inbox.append_event(home, "dummy", "user_message", {"session_id": "s", "text": "after"}, "s")
    original = dummy.to_events

    def to_events(event, payload):
        if event == "poison":
            raise ValueError("unreadable")
        return original(event, payload)

    monkeypatch.setattr(dummy, "to_events", to_events)
    cfg = _config()
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, []))
    try:
        stats = worker.run_once()
        assert stats["errors"] == 0
        assert worker.store.count_events("dummy:s") == 2
    finally:
        worker.close()
    assert "unreadable" in (tmp_path / "home" / "logs" / "worker.log").read_text()


def test_run_forever_records_held_agents_while_another_lock_is_busy(tmp_path):
    import fcntl
    import threading
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    _queue(home, "s", ["hello"])
    os.makedirs(os.path.dirname(inbox.worker_lock_path(home, "busy")), exist_ok=True)
    blocker = open(inbox.worker_lock_path(home, "busy"), "a")
    fcntl.flock(blocker, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = _config()
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, []))
    stop = threading.Event()
    thread = threading.Thread(target=worker.run_forever, args=(stop, 0.05))
    thread.start()
    try:
        for _ in range(100):
            if worker.store.count_events("dummy:s") == 1:
                break
            stop.wait(0.05)
        assert worker.store.count_events("dummy:s") == 1
        assert "busy" not in worker._held_locks
    finally:
        stop.set()
        thread.join(10)
        worker.close()
        blocker.close()


@pytest.mark.parametrize("tool_input", [
    {"content": "x" * 50_000, "file_path": "/tmp/big.txt"},   # longer than the capture limit
    "*** Begin Patch\n*** Add File: a.txt\n+hi\n*** End Patch",   # a raw, non-JSON string
])
def test_a_long_or_raw_tool_input_does_not_stop_the_session(tmp_path, tool_input):
    """Cutting the JSON text of long arguments made the parser fail and the
    whole queue file stuck: nothing after that call was ever recorded."""
    home = str(tmp_path / "home")
    db_path = os.path.join(home, "db", "plugin.db")
    _queue_lines(home, "s", [
        ("2026-02-01T10:00:00+00:00", "session_start", {"session_id": "s", "source": "startup"}),
        ("2026-02-01T10:01:00+00:00", "user_message", {"session_id": "s", "text": "write it"}),
        ("2026-02-01T10:02:00+00:00", "tool", {"session_id": "s", "name": "Write",
                                                "tool_use_id": "call-big", "input": tool_input,
                                                "output": "ok"}),
        ("2026-02-01T10:03:00+00:00", "stop", {"session_id": "s", "text": "done"}),
    ])
    cfg = _config(capture_max_tool_output_chars=20000)
    worker = Worker(home=home, config=cfg, engine_factory=_engine_factory(db_path, cfg, []))
    try:
        stats = worker.run_once()
        conn = worker.store._get_connection()
        try:
            rows = conn.execute("SELECT type, content, tool_input FROM events "
                                "WHERE session_id='dummy:s' ORDER BY timestamp, rowid").fetchall()
        finally:
            conn.close()
    finally:
        worker.close()

    assert stats["errors"] == 0
    assert [r["type"] for r in rows][-1] == "assistant_message"  # the line after the call landed
    call = next(r for r in rows if r["type"] == "tool_call")
    assert len(call["content"]) < 25_000
    json.loads(call["tool_input"])  # stored as readable JSON


def test_the_parser_keeps_unreadable_arguments_as_text():
    from weftctx import parser

    events = parser.parse_message_to_event(
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": '{"command": "ls'}}]},
        "s", "seg")
    assert events[0]["tool_input"] == {"raw": '{"command": "ls'}
