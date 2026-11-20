"""Импорт старой памяти mneme (адаптер Codex) в очередь WeftCtx.

Старая база здесь синтетическая: две нормальные сессии и один старый
smoke-тест. Проверяем, что события получают исходные даты, tool-вызовы —
разобранный input и текст ответа, а повторный запуск ничего не добавляет.
"""
import importlib.util
import json
import pathlib
import sqlite3

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load_importer():
    spec = importlib.util.spec_from_file_location(
        "weftctx_import_mneme_codex", ROOT / "scripts" / "import_mneme_codex.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


importer = _load_importer()

S1 = "11111111-1111-4111-8111-111111111111"
S2 = "22222222-2222-4222-8222-222222222222"
SMOKE = "smoke-session-1"
CWD1 = "/work/proj-one"
PROMPT = "перепиши модуль\nи добавь тесты"
RESPONSE = "file-one.txt\nfile-two.txt"
T1 = "2026-01-02T10:00:00+00:00"
T2 = "2026-01-02T10:01:00+00:00"
T3 = "2026-01-02T10:02:00+00:00"
T4 = "2026-01-02T10:03:00+00:00"
T5 = "2026-01-02T10:04:00+00:00"
T6 = "2026-01-02T10:05:00+00:00"
T7 = "2026-01-02T10:06:00+00:00"
T8 = "2026-01-02T10:07:00+00:00"
T9 = "2026-01-02T10:08:00+00:00"


def _hook(event, **metadata):
    return json.dumps({"metadata": dict(codex_hook_event=event, **metadata)})


def _old_db(tmp_path):
    path = tmp_path / "old" / "mneme.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE events (
            event_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            turn_id TEXT,
            type TEXT NOT NULL,
            role TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            content_text TEXT,
            event_json TEXT,
            created_at_ms INTEGER
        );
        CREATE TABLE sessions (
            session_id TEXT PRIMARY KEY,
            data TEXT,
            project_isolation_key TEXT,
            created_at_ms INTEGER
        );
    """)
    conn.executemany(
        "INSERT INTO sessions (session_id, data, project_isolation_key, created_at_ms) "
        "VALUES (?, ?, ?, ?)",
        [
            (S1, json.dumps({"metadata": {"cwd": "/work/from-data"}}), "/project/key", 1),
            (S2, json.dumps({"metadata": {"cwd": "/work/two"}}), "project-two", 2),
        ])
    rows = [
        ("e1", S1, None, "CODEX_HOOK", "SYSTEM", T1,
         "Codex hook SessionStart\nSession source: startup\nModel: gpt-6-luna\n"
         f"CWD: {CWD1}\nPermission mode: default",
         _hook("SessionStart", codex_hook_source="startup", permission_mode="default",
               transcript_path="/old/rollout.jsonl"), 1000),
        ("e2", S1, "turn-1", "CODEX_HOOK", "USER", T2,
         f"Codex hook UserPromptSubmit\nPrompt: {PROMPT}", _hook("UserPromptSubmit"), 2000),
        ("e3", S1, "turn-1", "MEMORY_READ", "TOOL", T3,
         "MEMORY_READ context_search query", '{"metadata": {"tool_name": "context_search"}}', 3000),
        ("e4", S1, "turn-1", "CODEX_HOOK", "ASSISTANT", T4,
         "Codex hook PostToolUse\nTool: Bash\nTool input: {\"command\": \"ls -la\"}\n"
         f"Tool response: {RESPONSE}",
         _hook("PostToolUse", tool_name="Bash", tool_use_id="exec-1"), 4000),
        ("e5", S1, "turn-1", "CODEX_HOOK", "ASSISTANT", T5,
         "Codex hook Stop\nAssistant message: готово\nвторая строка", _hook("Stop"), 5000),
        ("e6", S1, "turn-1", "USER_MESSAGE", "USER", T6, "ещё вопрос",
         '{"metadata": {"source": "codex_transcript"}}', 6000),
        ("e7", S1, "turn-1", "CODEX_HOOK", "SYSTEM", T7,
         "Codex hook PreCompact\nPayload keys: session_id, trigger", _hook("PreCompact"), 7000),
        ("e8", S1, "turn-1", "ASSISTANT_MESSAGE", "ASSISTANT", T8, "ответ из транскрипта",
         '{"metadata": {"source": "codex_transcript"}}', 8000),
        ("e9", S1, "turn-1", "CODEX_HOOK", "SYSTEM", T9,
         "Codex hook PostCompact\nPayload keys: session_id, trigger", _hook("PostCompact"), 9000),
        ("s2a", S2, "turn-9", "USER_MESSAGE", "USER", "2026-01-03T09:00:00Z", "привет два",
         '{"metadata": {"source": "codex_transcript"}}', 10000),
        ("s2b", S2, "turn-9", "CODEX_HOOK", "ASSISTANT", "2026-01-03T09:01:00Z",
         "Codex hook Stop\nAssistant message: ответ два", _hook("Stop"), 11000),
        ("sm1", SMOKE, None, "CODEX_HOOK", "USER", "2026-01-04T00:00:00Z",
         "Codex hook UserPromptSubmit\nPrompt: smoke", _hook("UserPromptSubmit"), 12000),
    ]
    conn.executemany(
        "INSERT INTO events (event_id, session_id, turn_id, type, role, timestamp, "
        "content_text, event_json, created_at_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()
    return path


def _query(db_path, sql, params=()):
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _run(tmp_path, monkeypatch, capsys, *extra):
    old = _old_db(tmp_path)
    home = tmp_path / "home"
    monkeypatch.setenv("WEFTCTX_HOME", str(home))
    code = importer.main([str(old), "--home", str(home), *extra])
    return code, home, capsys.readouterr().out


# ------------------------------------------------------------------ dry run


def test_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    code, home, out = _run(tmp_path, monkeypatch, capsys, "--dry-run")

    assert code == 0
    assert "Пробный запуск" in out
    assert "к импорту: 2" in out
    assert SMOKE in out and "smoke" in out
    assert not (home / "inbox").exists()
    assert not (home / "db").exists()


# ------------------------------------------------------------------ real run


def test_real_run_imports_both_capture_modes_with_original_times(tmp_path, monkeypatch, capsys):
    code, home, out = _run(tmp_path, monkeypatch, capsys)
    assert code == 0, out

    db_path = home / "db" / "plugin.db"
    sessions = {row["session_id"]: row for row in _query(db_path, "SELECT * FROM sessions")}
    assert set(sessions) == {f"codex:{S1}", f"codex:{S2}"}
    # The smoke session is not a UUID and is reported, not imported.
    assert SMOKE not in {key.split(":", 1)[1] for key in sessions}

    first = sessions[f"codex:{S1}"]
    assert first["agent"] == "codex"
    assert first["cwd"] == CWD1  # SessionStart beats sessions.data.metadata.cwd
    assert first["created_at"] == T2  # the first event is the prompt at 10:01
    assert first["last_active"] == T8
    host_meta = json.loads(first["host_meta"])
    assert host_meta == {"host": "codex", "model": "gpt-6-luna"}
    assert "transcript_path" not in host_meta

    seconds = sessions[f"codex:{S2}"]
    assert seconds["cwd"] == "/work/two"  # no SessionStart: sessions.data.metadata.cwd
    assert seconds["created_at"] == "2026-01-03T09:00:00+00:00"
    assert seconds["last_active"] == "2026-01-03T09:01:00+00:00"

    rows = _query(db_path, "SELECT type, role, content, tool_name, tool_input, timestamp "
                           "FROM events WHERE session_id=? ORDER BY timestamp",
                  (f"codex:{S1}",))
    assert len(rows) == 6
    by_content = {row["content"]: row for row in rows}
    assert by_content[PROMPT]["timestamp"] == T2
    assert by_content["ещё вопрос"]["timestamp"] == T6
    assert by_content["готово\nвторая строка"]["timestamp"] == T5
    assert by_content["ответ из транскрипта"]["timestamp"] == T8

    calls = [row for row in rows if row["type"] == "tool_call"]
    outputs = [row for row in rows if row["type"] == "tool_output"]
    assert len(calls) == 1 and len(outputs) == 1
    assert calls[0]["tool_name"] == "Bash"
    assert json.loads(calls[0]["tool_input"]) == {"command": "ls -la"}
    assert calls[0]["timestamp"] == T4
    assert outputs[0]["content"] == RESPONSE
    assert outputs[0]["timestamp"] == T4

    everything = " ".join((row["content"] or "") for row in rows)
    assert "MEMORY_READ" not in everything

    markers = _query(db_path, "SELECT kind, ts FROM host_markers WHERE session_id=? "
                              "ORDER BY ts", (f"codex:{S1}",))
    assert [(row["kind"], row["ts"]) for row in markers] == [
        ("session_start", T1), ("compaction", T7), ("compaction", T9)]

    second_rows = _query(db_path, "SELECT type, content, timestamp FROM events "
                                  "WHERE session_id=? ORDER BY timestamp", (f"codex:{S2}",))
    assert [(row["type"], row["content"], row["timestamp"]) for row in second_rows] == [
        ("user_message", "привет два", "2026-01-03T09:00:00+00:00"),
        ("assistant_message", "ответ два", "2026-01-03T09:01:00+00:00"),
    ]

    queue = home / "inbox" / "codex" / f"import-mneme-{S1}.jsonl"
    envelopes = [json.loads(line) for line in queue.read_text(encoding="utf-8").splitlines()]
    assert [item["event"] for item in envelopes][:2] == ["SessionStart", "UserPromptSubmit"]
    start = envelopes[0]
    assert start["agent"] == "codex" and start["ts"] == T1
    assert start["payload"]["cwd"] == CWD1
    assert start["payload"]["transcript_path"] is None
    tool = next(item for item in envelopes if item["event"] == "PostToolUse")
    assert tool["payload"]["tool_input"] == {"command": "ls -la"}
    assert tool["payload"]["tool_use_id"] == "exec-1"
    assert not (home / "inbox" / "codex" / f"import-mneme-{SMOKE}.jsonl").exists()
    assert "События по видам" in out and "weftctx reindex" in out


def test_second_run_imports_nothing(tmp_path, monkeypatch, capsys):
    code, home, _out = _run(tmp_path, monkeypatch, capsys)
    assert code == 0
    db_path = home / "db" / "plugin.db"
    before = _query(db_path, "SELECT COUNT(*) AS n FROM events")[0]["n"]

    old = tmp_path / "old" / "mneme.db"
    monkeypatch.setenv("WEFTCTX_HOME", str(home))
    code = importer.main([str(old), "--home", str(home)])
    out = capsys.readouterr().out

    assert code == 0
    assert "Новых сессий нет" in out
    assert "уже есть в базе" in out
    assert _query(db_path, "SELECT COUNT(*) AS n FROM events")[0]["n"] == before
