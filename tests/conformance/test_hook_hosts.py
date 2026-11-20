"""Universal memory, step 4: hook events replayed through the worker.

Scenario code is host-neutral: a per-host event builder writes the same calls in
each host's own payload format, plays them through the real hook entry point and
reads the resulting memory back.
"""
import fcntl
import json
import os
import pathlib
import sqlite3
from datetime import datetime, timezone

import pytest

from adapters.dummy import DummyHookHost
from weftctx import config as weftctx_config
from weftctx import inbox
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.store import ContextStore
from weftctx.worker import Worker

KINDS = ["dummy-hooks", "claude_code", "codex"]
SESSION = "sess-hook"
CWD = "/work/proj"
HOST_META = {"model": "m1"}
REPLAY = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "hosts" / "claude_code"
CODEX_REPLAY = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "hosts" / "codex"


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    """The hook entry point must never start a background process in tests."""
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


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


# --------------------------------------------------------------- host events


class _DummyEvents:
    """Dummy host: its payloads are already close to canonical events."""

    def __init__(self, session, host_meta):
        self.session, self.host_meta = session, host_meta

    def start(self, source="startup", cwd=CWD):
        return "session_start", {"session_id": self.session, "source": source, "cwd": cwd,
                                 "host_meta": self.host_meta}

    def user(self, text):
        return "user_message", {"session_id": self.session, "text": text, "cwd": CWD}

    def tool(self, name, tool_input, output, tool_use_id, error=False, subagent=False):
        payload = {"session_id": self.session, "tool_use_id": tool_use_id, "name": name,
                   "input": tool_input, "output": output, "error": error, "cwd": CWD}
        if subagent:
            payload["subagent"] = True
        return "tool", payload

    def stop(self, text):
        return "stop", {"session_id": self.session, "text": text, "cwd": CWD}

    def plan(self, items):
        return "plan_update", {"session_id": self.session, "cwd": CWD,
                               "plan": {"op": "replace", "title": None,
                                        "items": [{"id": None, "text": text, "status": status}
                                                  for text, status in items]}}

    def compact(self, phase, trigger=None):
        return ("pre_compact" if phase == "pre" else "post_compact",
                {"session_id": self.session, "trigger": trigger, "cwd": CWD})

    def end(self, reason=None):
        return "session_end", {"session_id": self.session, "reason": reason, "cwd": CWD}


class _ClaudeEvents:
    """Claude Code 2.1.150: its own event names and payload fields.

    ``tool_response`` is the string the hook reads, which is what the real
    ``PostToolUse`` carries for the plain tools; the shapes of Bash, Read, Edit
    and MCP answers are covered by the unit tests and the fixture replay.
    """

    def __init__(self, session, host_meta):
        self.session, self.host_meta = session, host_meta

    def _payload(self, event_name, **fields):
        payload = {"session_id": self.session, "cwd": CWD, "hook_event_name": event_name,
                   "permission_mode": "default", **fields}
        return payload

    def start(self, source="startup", cwd=CWD):
        payload = self._payload("SessionStart", source=source, cwd=cwd)
        if self.host_meta.get("model"):
            payload["model"] = self.host_meta["model"]
        return "SessionStart", payload

    def user(self, text):
        return "UserPromptSubmit", self._payload("UserPromptSubmit", prompt=text)

    def tool(self, name, tool_input, output, tool_use_id, error=False, subagent=False):
        if error:
            event = "PostToolUseFailure"
            payload = self._payload(event, tool_name=name, tool_input=tool_input,
                                    tool_use_id=tool_use_id, error=output, is_interrupt=False,
                                    duration_ms=5)
        else:
            event = "PostToolUse"
            payload = self._payload(event, tool_name=name, tool_input=tool_input,
                                    tool_response=output, tool_use_id=tool_use_id,
                                    duration_ms=5)
        if subagent:
            payload.update(agent_id="agent-syn-01", agent_type="Explore")
        return event, payload

    def stop(self, text):
        return "Stop", self._payload("Stop", stop_hook_active=False, last_assistant_message=text)

    def plan(self, items):
        todos = [{"content": text, "status": status, "activeForm": text}
                 for text, status in items]
        return self.tool("TodoWrite", {"todos": todos},
                         {"oldTodos": [], "newTodos": todos}, "plan-1")

    def compact(self, phase, trigger=None):
        if phase == "pre":
            return "PreCompact", self._payload("PreCompact", trigger=trigger,
                                               custom_instructions=None)
        return "PostCompact", self._payload("PostCompact", trigger=trigger, compact_summary=None)

    def end(self, reason=None):
        return "SessionEnd", self._payload("SessionEnd", reason=reason or "other")


class _CodexEvents:
    """Codex 0.167: Claude Code's event names, its own payload fields.

    Shell tools answer with a plain string, MCP tools with ``{"content": [...]}``;
    ``turn_id`` names the turn whose rollout items carry the assistant's
    commentary, and no event carries a transcript path here (the fixture replay
    covers the transcript the hook reads).
    """

    def __init__(self, session, host_meta):
        self.session, self.host_meta = session, host_meta

    def _payload(self, event_name, **fields):
        payload = {"session_id": self.session, "cwd": CWD, "hook_event_name": event_name,
                   "permission_mode": "bypassPermissions", **fields}
        return payload

    def start(self, source="startup", cwd=CWD):
        payload = self._payload("SessionStart", source=source, cwd=cwd)
        if self.host_meta.get("model"):
            payload["model"] = self.host_meta["model"]
        return "SessionStart", payload

    def user(self, text):
        return "UserPromptSubmit", self._payload("UserPromptSubmit", prompt=text,
                                                 turn_id="turn-1")

    def tool(self, name, tool_input, output, tool_use_id, error=False, subagent=False):
        if error:
            event = "PostToolUseFailure"
            payload = self._payload(event, tool_name=name, tool_input=tool_input,
                                    tool_use_id=tool_use_id, error=output, is_interrupt=False)
        else:
            event = "PostToolUse"
            payload = self._payload(event, tool_name=name, tool_input=tool_input,
                                    tool_response=output, tool_use_id=tool_use_id)
        payload["turn_id"] = "turn-1"
        if subagent:
            payload["agent_id"] = "agent-syn-01"
        return event, payload

    def stop(self, text):
        return "Stop", self._payload("Stop", stop_hook_active=False,
                                     last_assistant_message=text, turn_id="turn-1")

    def plan(self, items):
        steps = [{"step": text, "status": status} for text, status in items]
        return self.tool("update_plan", {"plan": steps}, "Plan updated", "plan-1")

    def compact(self, phase, trigger=None):
        if phase == "pre":
            return "PreCompact", self._payload("PreCompact", trigger=trigger,
                                               turn_id="turn-1")
        return "PostCompact", self._payload("PostCompact", trigger=trigger,
                                            turn_id="turn-1")

    def end(self, reason=None):
        return "SessionEnd", self._payload("SessionEnd", reason=reason or "other")


HOST_SPECS = {
    "dummy-hooks": {"agent": "dummy", "events": _DummyEvents, "host_meta": HOST_META},
    "claude_code": {"agent": "claude_code", "events": _ClaudeEvents,
                    "host_meta": {"host": "claude_code", "model": HOST_META["model"]}},
    "codex": {"agent": "codex", "events": _CodexEvents,
              "host_meta": {"host": "codex", "model": HOST_META["model"]}},
}


class _ClaudeHookHost(DummyHookHost):
    """The same driver as the dummy host, queueing under ``claude_code``."""

    def send(self, event, payload):
        return inbox.hook_main("claude_code", event, json.dumps(payload), self.home)


class _CodexHookHost(DummyHookHost):
    """The same driver as the dummy host, queueing under ``codex``."""

    def send(self, event, payload):
        return inbox.hook_main("codex", event, json.dumps(payload), self.home)


DRIVERS = {"dummy-hooks": DummyHookHost, "claude_code": _ClaudeHookHost,
           "codex": _CodexHookHost}


class _Case:
    """One recorded session: host events in, memory rows out."""

    def __init__(self, kind, home, config=None, created=None,
                 default_config=False, **worker_options):
        self.kind = kind
        self.agent = HOST_SPECS[kind]["agent"]
        self.home = str(home)
        self.db_path = os.path.join(self.home, "db", "plugin.db")
        self.created = created if created is not None else []
        self.created.append(self)
        self.default_config = default_config
        self.config = None if default_config else (config or _config())
        self.cores = []
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.store = ContextStore(self.db_path, embedding_dim=2)
        options = {"home": self.home, "agents": [self.agent], **worker_options}
        if default_config:
            self.worker = Worker(**options)
        else:
            self.worker = Worker(
                config=self.config,
                engine_factory=_engine_factory(self.db_path, self.config, self.cores),
                **options)
        self.host = DRIVERS[kind](self.home, self.worker)

    def key(self, session_id):
        return f"{self.agent}:{session_id}"

    def host_events(self, session_id):
        return HOST_SPECS[self.kind]["events"](session_id, HOST_SPECS[self.kind]["host_meta"])

    def attach(self, worker):
        self.worker.close()
        self.worker = worker
        self.host = DRIVERS[self.kind](self.home, worker)

    def play(self, events):
        return self.host.play(events)

    def restart(self, **options):
        return _Case(self.kind, self.home, config=self.config, created=self.created,
                     default_config=self.default_config, **options)

    def events(self, session_id):
        conn = self.store._get_connection()
        try:
            rows = conn.execute(
                "SELECT type, role, content, tool_name, tool_input, tool_call_id FROM events "
                "WHERE session_id=? ORDER BY timestamp, rowid", (self.key(session_id),)).fetchall()
        finally:
            conn.close()
        return [dict(row) for row in rows]

    def session_row(self, session_id):
        conn = self.store._get_connection()
        try:
            row = conn.execute("SELECT * FROM sessions WHERE session_id=?",
                               (self.key(session_id),)).fetchone()
        finally:
            conn.close()
        return dict(row) if row else None

    def markers(self, session_id):
        return self.store.list_host_markers(self.key(session_id))

    def close(self):
        self.worker.close()


class _Factory:
    """Makes cases of one host kind; ``kind`` is readable for host-specific keys."""

    def __init__(self, kind, tmp_path):
        self.kind = kind
        self.agent = HOST_SPECS[kind]["agent"]
        self.tmp_path = tmp_path
        self.cases = []

    def __call__(self, home=None, **options):
        return _Case(self.kind, home or str(self.tmp_path / f"home{len(self.cases)}"),
                     created=self.cases, **options)

    def close(self):
        for case in self.cases:
            case.close()


@pytest.fixture(params=KINDS)
def hook_case(request, tmp_path):
    factory = _Factory(request.param, tmp_path)
    yield factory
    factory.close()


# --------------------------------------------------------------- scenario 1

def _recorded_session(events):
    return [
        events.start(),
        events.user("open the file"),
        events.tool("Read", {"file_path": "a.py"}, "print(1)", "t1"),
        events.tool("Edit", {"file_path": "a.py", "old_string": "print(1)",
                             "new_string": "print(2)"}, "edited", "t2"),
        events.stop("file updated"),
        events.user("now run the tests"),
        events.tool("Bash", {"command": "pytest"}, "1 passed", "t3"),
        events.stop("tests pass"),
        events.compact("pre", "manual"),
        events.compact("post"),
        events.start("compact"),
        events.user("where were we?"),
        events.stop("we were testing"),
        events.end("other"),
        events.start("resume"),
        events.user("continue"),
        events.stop("continuing"),
    ]


EXPECTED_TYPES = ["user_message", "tool_call", "tool_output", "tool_call", "tool_output",
                  "assistant_message", "user_message", "tool_call", "tool_output",
                  "assistant_message", "user_message", "assistant_message",
                  "user_message", "assistant_message"]
EXPECTED_MARKERS = ["session_start", "compaction", "compaction", "session_start",
                    "session_end", "session_start"]


def test_replay_records_the_whole_session_once(hook_case):
    case = hook_case()
    events = case.host_events(SESSION)
    stats = case.play(_recorded_session(events))

    assert stats["errors"] == 0 and stats["skipped_agents"] == []
    assert [event["type"] for event in case.events(SESSION)] == EXPECTED_TYPES

    row = case.session_row(SESSION)
    assert row["agent"] == case.agent
    assert row["cwd"] == CWD
    assert json.loads(row["host_meta"]) == HOST_SPECS[case.kind]["host_meta"]
    assert row["status"] == "active"
    assert [event["type"] for event in case.events(SESSION)][0] == "user_message"
    assert case.events(SESSION)[0]["content"] == "open the file"

    markers = case.markers(SESSION)
    assert [marker["kind"] for marker in markers] == EXPECTED_MARKERS
    assert markers[0]["payload"] == {"source": "startup"}
    assert markers[1]["payload"] == {"phase": "pre", "trigger": "manual"}
    assert markers[2]["payload"] == {"phase": "post", "trigger": None}
    assert markers[3]["payload"] == {"source": "compact"}
    assert markers[4]["payload"] == {"reason": "other"}
    assert markers[5]["payload"] == {"source": "resume"}

    # Same worker again: the cached state sits at EOF, nothing is re-read.
    again = case.play([])
    assert again["lines"] == 0
    assert len(case.events(SESSION)) == len(EXPECTED_TYPES)
    assert [marker["kind"] for marker in case.markers(SESSION)] == EXPECTED_MARKERS

    # Restart over the same queue: progress says "done", no duplicate markers.
    restarted = case.restart()
    assert restarted.play([])["lines"] == 0
    assert len(case.events(SESSION)) == len(EXPECTED_TYPES)
    assert [marker["kind"] for marker in case.markers(SESSION)] == EXPECTED_MARKERS

    # Two new events are the only ones that land.
    restarted.play([events.user("one more"), events.stop("ok")])
    types = [event["type"] for event in case.events(SESSION)]
    assert len(types) == len(EXPECTED_TYPES) + 2
    assert types[-2:] == ["user_message", "assistant_message"]
    assert [marker["kind"] for marker in case.markers(SESSION)] == EXPECTED_MARKERS


# --------------------------------------------------------------- scenario 2

def test_tool_text_is_cut_in_the_middle(hook_case):
    case = hook_case(config=_config(capture_max_tool_output_chars=100))
    events = case.host_events("s2")
    head, tail = "A" * 80, "B" * 80
    edit = {"file_path": "/work/a.py", "old_string": "x = 1", "new_string": "x = 2"}
    case.play([
        events.start(),
        events.user("edit and run"),
        events.tool("Bash", {"command": "cat big.log"}, head + tail, "big"),
        events.tool("Edit", edit, "ok", "edit"),
        events.stop("done"),
    ])

    rows = case.events("s2")
    output = next(event for event in rows if event["type"] == "tool_output")
    assert output["content"].startswith("A" * 50)
    assert output["content"].endswith("B" * 50)
    assert "…[60 chars cut]…" in output["content"]
    assert len(output["content"]) == 100 + len("\n…[60 chars cut]…\n")

    call = next(event for event in rows if event["type"] == "tool_call"
                and event["tool_name"] == "Edit")
    assert json.loads(call["tool_input"]) == edit


# --------------------------------------------------------------- scenario 3

def test_worker_session_isolated_from_hermes(hook_case, monkeypatch):
    # The read switch of the dummy agent is not part of the registry; register it
    # so both hosts can be switched between shared and isolated reads.
    read_key = f"agent_{hook_case.agent}_read"
    monkeypatch.setitem(weftctx_config.DEFAULT_CONFIG, read_key, "shared")

    case = hook_case(config=_config(**{read_key: "isolated"}))
    session = f"{hook_case.agent}-iso"
    events = case.host_events(session)
    case.play([events.start(), events.user("quasarprime from the host"),
               events.stop("noted")])

    hermes = WeftCore(case.db_path, _config(), agent="hermes")
    hermes.indexer.get_embedding = lambda text: None
    hermes.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    try:
        hermes.on_session_start("hermes-iso")
        hermes.ingest_turn([{"role": "user", "content": "quasarprime from hermes"}])
    finally:
        for attr in ("_embed_executor", "_enrichment_executor"):
            getattr(hermes, attr).shutdown(wait=False, cancel_futures=True)

    def search(mode):
        reader = WeftCore(case.db_path, _config(**{read_key: mode}), agent=case.agent)
        reader.indexer.get_embedding = lambda text: None
        reader.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
        try:
            raw = reader.handle_tool_call(
                "context_search",
                {"query": "quasarprime", "session": "all", "segment": "all", "k": 10})
        finally:
            for attr in ("_embed_executor", "_enrichment_executor"):
                getattr(reader, attr).shutdown(wait=False, cancel_futures=True)
        return json.loads(raw)

    isolated = {item["source_session_id"] for item in search("isolated")}
    assert isolated == {case.key(session)}
    shared = {item["source_session_id"] for item in search("shared")}
    assert shared == {case.key(session), "hermes-iso"}


# --------------------------------------------------------------- scenario 4a

def test_add_event_failure_keeps_progress_for_the_next_pass(hook_case):
    case = hook_case()

    def failing(agent):
        core = _engine_factory(case.db_path, case.config, case.cores)(agent)

        def locked(*args, **kwargs):
            raise sqlite3.OperationalError("database is locked")

        core.store.add_event = locked
        return core

    case.attach(Worker(home=case.home, agents=[case.agent], config=case.config,
                       engine_factory=failing))

    events = case.host_events("s4a")
    stats = case.play([events.start(), events.user("hello"), events.stop("hi")])
    assert stats["errors"] == 1
    assert case.store.get_inbox_progress(f"{case.agent}/s4a.jsonl") == {
        "byte_offset": 0, "lines_done": 0}
    assert case.events("s4a") == []

    retry = case.restart()
    retry.play([])
    assert [event["type"] for event in case.events("s4a")] == [
        "user_message", "assistant_message"]
    assert case.store.get_inbox_progress(f"{case.agent}/s4a.jsonl")["byte_offset"] == \
        os.path.getsize(inbox.inbox_path(case.home, case.agent, "s4a"))


# --------------------------------------------------------------- scenario 4b

def test_broken_config_yaml_still_queues_and_records(hook_case, monkeypatch, tmp_path):
    home = tmp_path / "broken-home"
    home.mkdir()
    (home / "config.yaml").write_text("::: not yaml [\n\t- broken\n", encoding="utf-8")
    monkeypatch.setattr(weftctx_config, "PLUGIN_DIR", str(home))

    case = hook_case(home=str(home), default_config=True)
    events = case.host_events("s4b")
    case.play([events.start(), events.user("queued"), events.stop("recorded")])
    assert [event["type"] for event in case.events("s4b")] == [
        "user_message", "assistant_message"]


# --------------------------------------------------------------- scenario 4c

def test_embedding_failure_still_records_events(hook_case):
    case = hook_case()

    def failing(agent):
        core = WeftCore(case.db_path, case.config, agent=agent)

        def broken(text):
            raise RuntimeError("embedding endpoint down")

        core.indexer.get_embedding = broken
        core.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
        case.cores.append(core)
        return core

    case.attach(Worker(home=case.home, agents=[case.agent], config=case.config,
                       engine_factory=failing))

    events = case.host_events("s4c")
    stats = case.play([events.start(), events.user("hello"), events.stop("hi")])
    assert stats["errors"] == 0
    assert [event["type"] for event in case.events("s4c")] == [
        "user_message", "assistant_message"]


# --------------------------------------------------------------- scenario 4d

def test_bad_json_line_is_skipped_and_logged(hook_case):
    case = hook_case()
    events = case.host_events("s4d")
    case.host.send(*events.start())
    path = inbox.inbox_path(case.home, case.agent, "s4d")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    case.host.send(*events.user("still here"))
    case.host.send(*events.stop("yes"))

    stats = case.host.process()
    assert stats["errors"] == 0
    assert [event["type"] for event in case.events("s4d")] == [
        "user_message", "assistant_message"]
    logged = (pathlib.Path(case.home) / "logs" / "worker.log").read_text(encoding="utf-8")
    assert "bad queue line" in logged


# --------------------------------------------------------------- scenario 4e

def test_incomplete_last_line_waits_for_its_newline(hook_case):
    case = hook_case()
    events = case.host_events("s4e")
    case.host.send(*events.start())
    path = inbox.inbox_path(case.home, case.agent, "s4e")
    pending = json.dumps({"v": 1, "ts": "2026-11-17T09:00:00+00:00", "agent": case.agent,
                          "event": events.user("half a line")[0],
                          "payload": events.user("half a line")[1]})
    with open(path, "ab") as handle:
        handle.write(pending.encode("utf-8"))

    assert case.host.process()["lines"] == 1
    assert case.events("s4e") == []

    with open(path, "ab") as handle:
        handle.write(b"\n")
    case.host.process()
    assert [event["type"] for event in case.events("s4e")] == ["user_message"]
    assert case.events("s4e")[0]["content"] == "half a line"


# --------------------------------------------------------------- scenario 4f

def _other_agent_marker(case, marker):
    """A session of another agent in the same database and folder."""
    other = "claude_code" if case.agent != "claude_code" else "codex"
    key = f"{other}:elsewhere"
    now = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(case.db_path)
    try:
        conn.execute("INSERT OR REPLACE INTO sessions (session_id, interface, created_at, "
                     "last_active, status, agent, cwd) VALUES (?,?,?,?,?,?,?)",
                     (key, "unknown", now, now, "active", other, CWD))
        conn.execute("INSERT INTO events (id, session_id, segment_id, timestamp, type, role, "
                     "content) VALUES (?,?,?,?,?,?,?)",
                     (f"other-{other}", key, "seg", now, "user_message", "user", marker))
        conn.commit()
    finally:
        conn.close()


def test_compact_brief_after_a_plan_and_unprocessed_calls(hook_case, capsys):
    case = hook_case()
    session = "s4f"
    events = case.host_events(session)
    case.play([
        events.start(),
        events.user("build the parser"),
        events.plan([("write the parser", "in_progress"), ("write the tests", "pending")]),
        events.tool("Edit", {"file_path": f"{CWD}/parser.py"}, "ok", "e1"),
        events.tool("Read", {"file_path": f"{CWD}/parser.py"}, "text", "r1"),
        events.stop("the parser is written"),
    ])
    capsys.readouterr()  # the startup brief of this session
    # Two calls the worker has not seen yet; the brief still has them.
    case.host.send(*events.tool("Bash", {"command": "pytest -q"}, "3 failed, 700 passed", "u1"))
    case.host.send(*events.tool("Edit", {"file_path": f"{CWD}/parser.py", "old_string": "a",
                                         "new_string": "b"}, "ok", "u2"))
    _other_agent_marker(case, "MARKERWORD")

    case.host.send(*events.start("compact"))
    data = json.loads(capsys.readouterr().out)

    text = data["hookSpecificOutput"]["additionalContext"]
    assert data["hookSpecificOutput"]["hookEventName"] == events.start()[0]
    assert "Цель сессии: write the parser" in text
    assert "Последний запрос пользователя: build the parser" in text
    assert "- Edit parser.py" in text
    assert "- Bash pytest -q → 3 failed, 700 passed" in text
    assert f"{CWD}/parser.py" not in text
    assert "MARKERWORD" not in text
    assert len(text) <= 6000

    # A new session of the same agent in the same folder sees the first one.
    case.host.send(*case.host_events("s4f-next").start())
    startup = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert f"Прошлые сессии {case.agent} в этой папке:" in startup
    assert "write the parser" in startup
    assert "остановились на: «the parser is written»" in startup
    assert "MARKERWORD" not in startup


# --------------------------------------------------------------- scenario 5

def test_own_memory_tools_are_not_recorded(hook_case):
    case = hook_case()
    events = case.host_events("s5")
    case.play([
        events.start(),
        events.user("search memory"),
        events.tool("mcp__weftctx__context_search", {"query": "x"}, "[]", "m1"),
        events.tool("Bash", {"command": "ls"}, "a.py", "t1"),
        events.stop("found it"),
    ])
    rows = case.events("s5")
    assert [event["type"] for event in rows] == [
        "user_message", "tool_call", "tool_output", "assistant_message"]
    assert rows[1]["tool_name"] == "Bash"


# --------------------------------------------------------------- scenario 6

@pytest.mark.parametrize("mode, expected", [
    ("summary", ["user_message", "assistant_message"]),
    ("full", ["user_message", "tool_call", "tool_output", "assistant_message"]),
])
def test_subagent_events_follow_capture_mode(hook_case, mode, expected):
    case = hook_case(config=_config(capture_subagents=mode))
    events = case.host_events("s6")
    case.play([
        events.start(),
        events.user("delegate this"),
        events.tool("Agent", {"description": "look around", "prompt": "look around",
                              "subagent_type": "Explore"}, "subagent result", "sub1",
                    subagent=True),
        events.stop("done"),
    ])
    assert [event["type"] for event in case.events("s6")] == expected


# --------------------------------------------------------------- scenario 7

def test_run_once_skips_an_agent_whose_lock_is_held(hook_case):
    case = hook_case()
    events = case.host_events("s7")
    case.host.send(*events.start())
    case.host.send(*events.user("hello"))

    lock_path = inbox.worker_lock_path(case.home, case.agent)
    handle = open(lock_path, "a", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        stats = case.host.process()
        assert stats["skipped_agents"] == [case.agent]
        assert case.events("s7") == []
    finally:
        handle.close()

    stats = case.host.process()
    assert stats["skipped_agents"] == []
    assert [event["type"] for event in case.events("s7")] == ["user_message"]


# --------------------------------------------------------------- fixture replay

def _synthetic_events():
    """The synthetic session with the transcript placeholder resolved."""
    transcript = str(REPLAY / "synthetic_transcript.jsonl")
    events = []
    for line in (REPLAY / "synthetic_session.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        payload = json.loads(json.dumps(item["payload"]).replace("{TRANSCRIPT}", transcript))
        events.append((item["event"], payload))
    return events


def _session_id():
    return json.loads((REPLAY / "synthetic_session.jsonl").read_text(
        encoding="utf-8").splitlines()[0])["payload"]["session_id"]


SYNTHETIC_TYPES = [
    "user_message",
    "assistant_message", "tool_call", "tool_output",              # Bash
    "assistant_message", "tool_call", "tool_output",              # Read
    "assistant_message", "tool_call", "tool_output",              # Edit
    "tool_call", "tool_output",                                   # mcp__docs__lookup
    "tool_call", "tool_output",                                   # failed Bash
    "tool_call", "tool_output",                                   # Agent
    "assistant_message",                                          # Stop
    "user_message",
    "user_message", "assistant_message",
    "user_message", "assistant_message",
]


@pytest.fixture
def replay(tmp_path):
    factory = _Factory("claude_code", tmp_path)
    yield factory
    factory.close()


def test_synthetic_session_replay(replay):
    case = replay()
    session = _session_id()
    stats = case.play(_synthetic_events())
    assert stats["errors"] == 0

    rows = case.events(session)
    assert [event["type"] for event in rows] == SYNTHETIC_TYPES

    # The assistant's own words sit right before the call they introduced.
    assert rows[1]["content"] == "I will list the project files first."
    assert rows[2]["tool_name"] == "Bash"
    assert rows[4]["content"] == "Let me read the entry point and search memory in parallel."
    assert rows[5]["tool_name"] == "Read"
    assert rows[7]["content"] == "The greeting is stale; I will update it."
    assert rows[8]["tool_name"] == "Edit"
    # Our own memory tool is never memory; the subagent's steps are not either.
    assert all(event["tool_name"] != "mcp__weftctx__context_search" for event in rows)
    assert all(event["tool_name"] != "Bash"
               or not json.loads(event["tool_input"] or "{}").get("command", "").startswith("grep")
               for event in rows if event["type"] == "tool_call")

    # A whole file before an edit is not memory, the edit is.
    edit_output = next(event["content"] for event in rows
                       if event["type"] == "tool_output" and event["tool_name"] == "Edit")
    assert "ORIGINAL-FILE-SENTINEL" not in edit_output
    assert "structuredPatch" not in edit_output

    failure = next(event["content"] for event in rows
                   if event["type"] == "tool_output" and event["content"].startswith("[error]"))
    assert failure.startswith("[error] ModuleNotFoundError")

    assert rows[-1]["content"] == "Continuing from the fixed state."

    row = case.session_row(session)
    assert row["agent"] == "claude_code"
    assert row["cwd"] == "/tmp/weftctx-spike/project"
    meta = json.loads(row["host_meta"])
    assert meta["host"] == "claude_code" and meta["model"] == "claude-sonnet-4-5"

    markers = case.markers(session)
    assert [marker["kind"] for marker in markers] == [
        "session_start", "compaction", "compaction", "session_start", "session_end",
        "session_start"]
    assert markers[1]["payload"] == {"phase": "pre", "trigger": "auto"}
    assert markers[2]["payload"] == {"phase": "post", "trigger": "auto",
                                     "summary": "We listed the project, fixed a typo in app.py "
                                                "and ran it."}
    assert markers[4]["payload"] == {"reason": "prompt_input_exit"}

    restarted = case.restart()
    assert restarted.play([])["lines"] == 0
    assert [event["type"] for event in case.events(session)] == SYNTHETIC_TYPES
    assert len(case.markers(session)) == 6


def test_synthetic_session_replay_with_full_subagents(replay):
    case = replay(config=_config(capture_subagents="full"))
    session = _session_id()
    case.play(_synthetic_events())
    rows = case.events(session)

    # Between the failed Bash and the Agent tool: the subagent's own call and
    # the summary SubagentStop ends it with.
    assert [event["type"] for event in rows] == (
        SYNTHETIC_TYPES[:14] + ["tool_call", "tool_output", "assistant_message"]
        + SYNTHETIC_TYPES[14:])

    subagent_call = next(event for event in rows
                         if event["type"] == "tool_call" and event["tool_name"] == "Bash"
                         and json.loads(event["tool_input"])["command"].startswith("grep"))
    assert subagent_call["tool_call_id"] == "toolu_syn07_sub"
    assert any(event["type"] == "assistant_message"
               and event["content"] == "The greeting is printed once, in app.py."
               for event in rows)


def test_synthetic_session_without_transcript_text(replay):
    case = replay(config=_config(capture_transcript_text=False))
    session = _session_id()
    case.play(_synthetic_events())
    contents = [event["content"] for event in case.events(session)]

    assert "I will list the project files first." not in contents
    assert "Let me read the entry point and search memory in parallel." not in contents
    assert "The greeting is stale; I will update it." not in contents
    # The host's own end-of-turn text still lands.
    assert "Fixed the greeting in app.py; the project has one file." in contents


def test_real_recording_replay(replay):
    case = replay()
    events = []
    for line in (REPLAY / "startup_prompt_end_no_model.jsonl").read_text(
            encoding="utf-8").splitlines():
        item = json.loads(line)
        events.append((item["event"], item["payload"]))
    case.play(events)

    session = "f458faf0-5160-46b0-9be6-842f9148b2bd"
    assert [event["type"] for event in case.events(session)] == ["user_message"]
    assert [marker["kind"] for marker in case.markers(session)] == [
        "session_start", "session_end"]


# --------------------------------------------------------------- codex replay

CODEX_SESSION = "01a1e512-50de-7941-ad6b-c3e3cdfe7b11"
CODEX_CWD = "/tmp/weftctx-spike/work-codex"
CODEX_ROLLOUT = CODEX_REPLAY / "rollout_spike.jsonl"
CODEX_TYPES = [
    "user_message",
    "assistant_message", "tool_call", "tool_output",                    # ls -la
    "tool_call", "tool_output",                                         # printf > notes.txt
    "assistant_message",                                                # Stop
    "user_message",
    "assistant_message", "tool_call", "tool_output",                    # cat big.log
    "assistant_message",                                                # Stop
]
CODEX_FIRST_TEXT = ("Сначала проверю доступные инструменты WeftCtx и плана, затем выполню "
                    "перечисленные шаги в указанном порядке.")
CODEX_CAT_TEXT = ("Выполню `cat big.log` в текущей папке и проверю вывод для двух "
                  "запрошенных сведений.")


@pytest.fixture
def codex_replay(tmp_path):
    factory = _Factory("codex", tmp_path)
    yield factory
    factory.close()


def _codex_recordings():
    """``startup_tools_mcp`` then ``resume_autocompact``: one thread, two runs."""
    events = []
    for name in ("startup_tools_mcp.jsonl", "resume_autocompact.jsonl"):
        for line in (CODEX_REPLAY / name).read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            events.append((item["event"],
                           dict(item["payload"], transcript_path=str(CODEX_ROLLOUT))))
    return events


def test_codex_recording_replay(codex_replay):
    case = codex_replay()
    stats = case.play(_codex_recordings())
    assert stats["errors"] == 0 and stats["skipped_agents"] == []

    rows = case.events(CODEX_SESSION)
    assert [event["type"] for event in rows] == CODEX_TYPES

    # The hook copied the commentary out of the rollout; it sits before its call.
    assert rows[1]["content"] == CODEX_FIRST_TEXT
    assert json.loads(rows[2]["tool_input"]) == {"command": "ls -la"}
    assert rows[3]["content"].startswith("total 0\n")
    assert json.loads(rows[4]["tool_input"]) == {"command": "printf 'порт 54329' > notes.txt"}
    assert rows[6]["content"].startswith("1. Кодовое слово брифа: `PELICAN-startup`")
    # Our own memory tool is not memory.
    assert all(event["tool_name"] != "mcp__weftctx__context_search"
               for event in rows if event["type"] == "tool_call")

    assert rows[8]["content"] == CODEX_CAT_TEXT
    assert json.loads(rows[9]["tool_input"]) == {"command": "cat big.log"}
    assert rows[10]["content"].startswith("Warning: truncated output")
    assert "число повторов = 7" in rows[10]["content"]
    assert rows[11]["content"].startswith("а) 7 повторов.")

    markers = case.markers(CODEX_SESSION)
    assert [marker["kind"] for marker in markers] == [
        "session_start", "session_end", "session_start", "compaction", "compaction",
        "session_start", "session_end"]
    assert markers[0]["payload"] == {"source": "startup"}
    assert markers[1]["payload"] == {"reason": "other"}
    assert markers[2]["payload"] == {"source": "resume"}
    assert markers[3]["payload"] == {"phase": "pre", "trigger": "auto"}
    assert markers[4]["payload"] == {"phase": "post", "trigger": "auto"}
    assert markers[5]["payload"] == {"source": "compact"}
    assert markers[6]["payload"] == {"reason": "other"}

    row = case.session_row(CODEX_SESSION)
    assert row["agent"] == "codex"
    assert row["cwd"] == CODEX_CWD
    meta = json.loads(row["host_meta"])
    assert meta["host"] == "codex" and meta["model"] == "gpt-6-luna"
    assert meta["transcript_path"] == str(CODEX_ROLLOUT)
    assert row["status"] == "paused"

    restarted = case.restart()
    assert restarted.play([])["lines"] == 0
    assert [event["type"] for event in case.events(CODEX_SESSION)] == CODEX_TYPES
    assert len(case.markers(CODEX_SESSION)) == 7


def test_codex_recording_without_transcript_text(codex_replay):
    case = codex_replay(config=_config(capture_transcript_text=False))
    case.play(_codex_recordings())

    rows = case.events(CODEX_SESSION)
    assert [event["type"] for event in rows] == [
        "user_message", "tool_call", "tool_output", "tool_call", "tool_output",
        "assistant_message",
        "user_message", "tool_call", "tool_output", "assistant_message"]
    assert all(event["content"] != CODEX_FIRST_TEXT for event in rows)
    assert all(event["content"] != CODEX_CAT_TEXT for event in rows)
    # The host's own end-of-turn text still lands.
    assert rows[-1]["content"].startswith("а) 7 повторов.")
