"""Universal memory, step 7: the MCP server over stdio.

The database is built by the real worker from queued host events; only rows the
worker never writes (an enrichment label, a decision stack, a long Hermes-style
record) are inserted directly. Every server under test runs in-process with a
``core_factory`` that stubs embeddings, and the two subprocess tests point every
service endpoint at a closed port.
"""
import io
import json
import os
import pathlib
import sqlite3
import subprocess
import sys
import time
from typing import Any

import pytest

from weftctx import inbox, mcp_server, strings
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.mcp_server import MemoryServer
from weftctx.worker import Worker

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "hosts"
AGENT = "claude_code"
CODEX = "codex"
SESSION = "sess-mcp"
KEY = f"{AGENT}:{SESSION}"
CWD = "/work/proj"
OTHER_CWD = "/workspace-elsewhere"
HEADER_FIRST = "WeftCtx memory connected."


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


def _config(**overrides):
    # remote_machine pinned empty: these tests are about read rules and source
    # labels without a machine suffix; the 0.9.0 default is the production name "main"
    values = {"adapter_capabilities": ["memory"], "llm_enrichment_enabled": False,
              "reranker_enabled": False, "pass_through_overhead_initial": 0,
              "embedding_dim": 2, "remote_machine": "", **overrides}
    return PluginConfig(values)


def _engine_factory(db_path, cfg, created):
    def make(agent):
        core = WeftCore(db_path, cfg, agent=agent)
        # **kw: the weighted-anchor path calls get_embedding(text, read_timeout=...)
        core.indexer.get_embedding = lambda text, **kw: [1.0, 0.0]
        core.indexer.get_embeddings_batch = lambda texts, **kw: [[1.0, 0.0] for _ in texts]
        created.append(core)
        return core

    return make


# --------------------------------------------------------------- host events


def _event(name, session_id=SESSION, cwd=CWD, **fields):
    return name, {"session_id": session_id, "cwd": cwd, "hook_event_name": name, **fields}


def _tool(name, tool_input, output: Any = "", tool_use_id="t1", session_id=SESSION, cwd=CWD):
    return _event("PostToolUse", session_id, cwd, tool_name=name, tool_input=tool_input,
                  tool_response=output, tool_use_id=tool_use_id)


def _failed(name, tool_input, error, tool_use_id="t1", session_id=SESSION, cwd=CWD):
    return _event("PostToolUseFailure", session_id, cwd, tool_name=name, tool_input=tool_input,
                  tool_use_id=tool_use_id, error=error, is_interrupt=False)


class _Home:
    """One temp data folder: host events through the real hook and worker."""

    def __init__(self, tmp_path, name="home", **overrides):
        self.home = str(tmp_path / name)
        self.db_path = os.path.join(self.home, "db", "plugin.db")
        self.config = _config(**overrides)
        self.cores = []
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.factory = _engine_factory(self.db_path, self.config, self.cores)
        self.worker = Worker(home=self.home, agents=[AGENT, CODEX], config=self.config,
                             engine_factory=self.factory)

    def send(self, events, agent=AGENT):
        for event, payload in events:
            assert inbox.hook_main(agent, event, json.dumps(payload), self.home) == 0

    def play(self, events, agent=AGENT):
        self.send(events, agent)
        return self.worker.run_once()

    def server(self, agent=AGENT, core_factory=None, **kwargs):
        kwargs.setdefault("start_worker", False)
        return MemoryServer(agent, self.home, config=self.config,
                            core_factory=core_factory or self.factory, **kwargs)

    def worker_factory(self, home, agent):
        return Worker(home=home, agents=[agent], config=self.config,
                      engine_factory=self.factory)

    def sql(self, statement, params=()):
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute(statement, params).fetchall()
            conn.commit()
            return rows
        finally:
            conn.close()

    def close(self):
        self.worker.close()


@pytest.fixture
def make_home(tmp_path):
    homes = []

    def make(name="home", **overrides):
        home = _Home(tmp_path, name, **overrides)
        homes.append(home)
        return home

    yield make
    for home in homes:
        home.close()


def _session(home, session_id=SESSION, cwd=CWD, user="work", plan_items=(), tools=(),
             stop=None, agent=AGENT):
    events = [_event("SessionStart", session_id, cwd, source="startup"),
              _event("UserPromptSubmit", session_id, cwd, prompt=user)]
    if plan_items:
        events.append(_tool("TodoWrite", {"todos": [{"content": text, "status": status,
                                                     "activeForm": text}
                                                    for text, status in plan_items]},
                            "ok", "plan-1", session_id=session_id, cwd=cwd))
    events.extend(_tool(name, tool_input, output, f"t{index}", session_id=session_id, cwd=cwd)
                  for index, (name, tool_input, output) in enumerate(tools))
    if stop:
        events.append(_event("Stop", session_id, cwd, last_assistant_message=stop))
    home.play(events, agent)


def _set_state(home, key, goal=None, intent_label=None, decisions=(), history=()):
    """execution_state and state_history rows the worker never writes itself."""
    from datetime import datetime, timezone

    state = {"goal": goal or "",
             "decision_stack": [{"decision": text, "rationale": ""} for text in decisions],
             "enrichment": {"intent_label": intent_label, "topic_tags": []}}
    now = datetime.now(timezone.utc).isoformat()
    home.sql("INSERT OR REPLACE INTO execution_state (session_id, state_json, updated_at) "
             "VALUES (?,?,?)", (key, json.dumps(state), now))
    for old_goal in history:
        home.sql("INSERT INTO state_history (session_id, timestamp, goal, current_step, "
                 "intent_label, decisions_added_json) VALUES (?,?,?,?,?,?)",
                 (key, now, old_goal, None, None, None))


def _call(server, name, args=None, **params_extra):
    params = {"name": name, "arguments": dict(args or {})}
    params.update(params_extra)
    return server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params})


def _texts(response):
    return [item["text"] for item in response["result"]["content"]]


def _main(response):
    return response["result"]["content"][0]["text"]


# --------------------------------------------------------------- fixtures


def _claude_initialize():
    return json.loads((FIXTURES / "claude_code" / "mcp_requests.json")
                      .read_text(encoding="utf-8"))["requests"][0]


def _codex_initialize():
    return json.loads((FIXTURES / "codex" / "mcp_requests.json")
                      .read_text(encoding="utf-8"))[0]


def _codex_pre_tool_payload():
    for line in (FIXTURES / "codex" / "startup_tools_mcp.jsonl").read_text(
            encoding="utf-8").splitlines():
        envelope = json.loads(line)
        if (envelope.get("event") == "PreToolUse"
                and str(envelope["payload"].get("tool_name", "")).startswith("mcp__weftctx__")):
            return envelope["payload"]
    raise AssertionError("the recorded Codex queue has no PreToolUse of our tools")


# --------------------------------------------------------------- initialize


def test_initialize_echoes_a_supported_protocol_version(make_home):
    server = make_home().server()

    for request, expected in ((_claude_initialize(), "2025-11-25"),
                              (_codex_initialize(), "2025-06-18")):
        result = server.handle(request)["result"]
        assert result["protocolVersion"] == expected
        assert result["serverInfo"]["name"] == "weftctx"
        assert isinstance(result["serverInfo"]["version"], str) and result["serverInfo"]["version"]
        assert result["capabilities"] == {"tools": {"listChanged": False}}
        assert result["instructions"] == strings.t("mcp.instructions", "en")

    unknown = {"jsonrpc": "2.0", "id": 3, "method": "initialize",
               "params": {"protocolVersion": "1999-01-01"}}
    assert server.handle(unknown)["result"]["protocolVersion"] == "2025-11-25"


def test_instructions_are_self_contained_in_their_first_line():
    first = strings.t("mcp.instructions", "en").splitlines()[0]

    assert len(first) <= 512
    assert "context_search" in first and "memory_brief" in first


# --------------------------------------------------------------- tools/list


def test_tools_list_carries_the_host_metadata(make_home):
    tools = make_home().server().handle(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    by_name = {tool["name"]: tool for tool in tools}

    assert set(by_name) == {"context_search", "fetch_event", "expand_context",
                            "get_execution_state", "list_segments", "get_goal_history",
                            "recall_recent", "memory_brief"}
    for tool in tools:
        assert tool["title"]
        # context_search carries the scope-split block (REQ-081-04); the rest stay lean.
        assert len(tool["description"]) <= (3072 if tool["name"] == "context_search" else 2048)
        assert tool["inputSchema"]["type"] == "object"
        assert tool["annotations"] == {"readOnlyHint": True}
        assert tool["_meta"]["anthropic/searchHint"]
    loaded = {name for name, tool in by_name.items() if tool["_meta"].get("anthropic/alwaysLoad")}
    assert loaded == {"context_search", "fetch_event", "expand_context", "memory_brief"}

    search = by_name["context_search"]["inputSchema"]["properties"]
    assert search["session"]["default"] == "all"
    assert search["segment"]["default"] == "all"
    assert search["agent"]["default"] == "all"
    brief = by_name["memory_brief"]["inputSchema"]["properties"]["kind"]
    assert brief["enum"] == ["current", "start"] and brief["default"] == "current"


# --------------------------------------------------------------- JSON-RPC


def test_json_rpc_dispatch_and_errors(make_home):
    server = make_home().server()

    assert server.handle({"jsonrpc": "2.0", "id": 7, "method": "ping"}) == {
        "jsonrpc": "2.0", "id": 7, "result": {}}
    assert server.handle({"jsonrpc": "2.0", "id": 8, "method": "nope"})["error"]["code"] == -32601
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle({"jsonrpc": "2.0", "id": 9, "method": "resources/list"})["result"] == {
        "resources": []}
    assert server.handle({"jsonrpc": "2.0", "id": 10,
                          "method": "resources/templates/list"})["result"] == {"resourceTemplates": []}
    assert server.handle({"jsonrpc": "2.0", "id": 11, "method": "prompts/list"})["result"] == {
        "prompts": []}

    bad_args = _call(server, "context_search", None, arguments="query")
    assert bad_args["error"]["code"] == -32602
    unknown = _call(server, "no_such_tool", {})
    assert unknown["error"] == {"code": -32602, "message": "Unknown tool: no_such_tool"}


def test_serve_reports_bad_frames_and_skips_blank_lines(make_home):
    server = make_home().server()
    stdin = io.BytesIO(b"\n{not json\n[{\"jsonrpc\": \"2.0\", \"id\": 1}]\n"
                       b"{\"jsonrpc\": \"2.0\", \"id\": 5, \"method\": \"ping\"}\n\n")
    stdout = io.BytesIO()

    server.serve(stdin, stdout)

    lines = stdout.getvalue().decode("utf-8").splitlines()
    assert len(lines) == 3
    frames = [json.loads(line) for line in lines]
    assert all(isinstance(frame, dict) and frame["jsonrpc"] == "2.0" for frame in frames)
    assert frames[0]["error"]["code"] == -32700 and frames[0]["id"] is None
    assert frames[1]["error"]["code"] == -32600 and frames[1]["id"] is None
    assert frames[2] == {"jsonrpc": "2.0", "id": 5, "result": {}}


# --------------------------------------------------------------- session


class _SpyCore:
    """Records what reaches ContextTools; the server must not pass hidden args."""

    def __init__(self):
        self.calls = []
        outer = self

        class _Tools:
            def handle_tool_call(self, name, args, session_id):
                outer.calls.append((name, dict(args), session_id))
                return json.dumps({"ok": True})

        self.tools = _Tools()


def _spy_server(home):
    spy = _SpyCore()
    return home.server(core_factory=lambda agent: spy), spy


def test_the_host_meta_session_wins_over_the_hook(make_home):
    server, spy = _spy_server(make_home())

    _call(server, "get_execution_state", {"_session": "hook-id"},
          _meta={"sessionId": "host-id"})
    assert spy.calls[-1][2] == "claude_code:host-id"

    _call(server, "get_execution_state", {"_session": "hook-id"},
          _meta={"x-codex-turn-metadata": {"session_id": "turn-id"}})
    assert spy.calls[-1][2] == "claude_code:turn-id"


def test_the_hook_session_is_normalized_to_this_agents_key(make_home):
    server, spy = _spy_server(make_home())

    _call(server, "get_execution_state", {"_session": "abc"})
    assert spy.calls[-1][2] == "claude_code:abc"

    _call(server, "get_execution_state", {"_session": "claude_code:abc"})
    assert spy.calls[-1][2] == "claude_code:abc"

    _call(server, "get_execution_state", {"_session": "codex:abc"})
    assert spy.calls[-1][2] == "claude_code:codex:abc"


def test_hidden_arguments_never_reach_the_core(make_home):
    server, spy = _spy_server(make_home())

    _call(server, "get_execution_state", {"_session": SESSION, "_cwd": CWD, "limit": 3})
    assert spy.calls[-1][1] == {"limit": 3}


def test_the_session_is_guessed_from_the_folder(make_home, monkeypatch):
    home = make_home()
    _session(home, user="guess me")
    server, spy = _spy_server(home)

    _call(server, "get_execution_state", {"_cwd": CWD})
    assert spy.calls[-1][2] == KEY
    texts = _texts(_call(server, "get_execution_state", {"_cwd": CWD}))
    assert texts[1].startswith("Note: the current session was guessed")
    assert KEY in texts[1] and CWD in texts[1]

    monkeypatch.setenv("CLAUDE_PROJECT_DIR", CWD)
    _call(server, "get_execution_state", {})
    assert spy.calls[-1][2] == KEY


def test_an_unknown_session_broadens_the_search(make_home):
    server, spy = _spy_server(make_home())

    response = _call(server, "context_search", {"query": "anything", "session": "current",
                                                "_cwd": OTHER_CWD})
    assert spy.calls[-1][2] == ""
    assert spy.calls[-1][1]["session"] == "all" and spy.calls[-1][1]["segment"] == "all"
    assert spy.calls[-1][1]["agent"] == "me"
    assert _texts(response)[1].startswith(
        "Note: the current session could not be determined, so data for "
        "all claude_code sessions is shown.")


# --------------------------------------------------------------- search scope


def _shared_home(make_home, name="home", **overrides):
    home = make_home(name, **overrides)
    _session(home, user="claude fixed the parser bug")
    _session(home, session_id="sess-codex", user="codex found port 54329 in the parser",
             stop="codex is done", agent=CODEX)
    return home


def test_the_default_search_reads_other_agents_with_a_source_label(make_home):
    home = _shared_home(make_home)
    server = home.server()

    results = json.loads(_main(_call(server, "context_search",
                                     {"query": "port 54329 parser", "k": 10, "_session": SESSION})))
    sources = [item["source"] for item in results]
    assert any(source.startswith("codex · ") for source in sources)
    assert any(source.startswith("claude_code · ") for source in sources)

    own = json.loads(_main(_call(server, "context_search",
                                 {"query": "port 54329 parser", "k": 10, "_session": SESSION,
                                  "agent": "me"})))
    assert own and all(item["source"].startswith("claude_code · ") for item in own)


def test_an_isolated_agent_does_not_see_the_other_agents_records(make_home):
    home = _shared_home(make_home, "home-isolated", agent_claude_code_read="isolated")
    server = home.server()

    results = json.loads(_main(_call(server, "context_search",
                                     {"query": "port 54329 parser", "k": 20, "_session": SESSION})))

    assert results and all(item["source"].startswith("claude_code · ") for item in results)
    assert not any("54329" in item["snippet"] for item in results)


def test_an_unknown_session_searches_only_own_sessions(make_home):
    home = _shared_home(make_home)
    server = home.server()

    response = _call(server, "context_search", {"query": "port 54329 parser", "k": 20,
                                                "session": "current", "_cwd": OTHER_CWD})

    results = json.loads(_main(response))
    assert results and all(item["source"].startswith("claude_code · ") for item in results)
    assert "Note: the current session could not be determined" in _texts(response)[1]


@pytest.mark.parametrize("name", sorted(mcp_server.SESSION_TOOLS))
def test_session_scoped_tools_say_the_session_is_unknown(make_home, name):
    response = _call(make_home().server(), name, {"_cwd": OTHER_CWD})

    assert response["result"]["isError"] is True
    assert _main(response) == (f"The current session is not determined, so {name} is unavailable. "
                               f"Use context_search(query, agent=\"me\").")


# --------------------------------------------------------------- answer limit


def test_a_long_result_list_is_trimmed_with_a_note(make_home):
    home = make_home()
    events = [_event("SessionStart", source="startup")]
    for index in range(40):
        events.append(_event("UserPromptSubmit", prompt=f"needle {index:02d} " + "x" * 2000))
    home.play(events)
    server = home.server()

    response = _call(server, "context_search", {"query": "needle", "k": 100, "_session": SESSION})

    main, *notes = _texts(response)
    results = json.loads(main)
    assert isinstance(results, list) and 0 < len(results) < 40
    assert len(main) <= mcp_server.ANSWER_MAX_CHARS
    assert notes == [f"The answer was shortened to {len(results)} of 40 results to fit the "
                     f"response limit (~8,000 tokens). Reduce k or view records one at a "
                     f"time via fetch_event(event_id)."]


def test_a_long_record_is_shortened_instead_of_cut(make_home):
    home = make_home()
    _session(home, user="short")
    home.sql("INSERT INTO events (id, session_id, segment_id, timestamp, type, role, content) "
             "VALUES (?,?,?,?,?,?,?)",
             ("long-event", KEY, "seg", "2026-11-10T10:00:00+00:00", "user_message", "user",
              "z" * 60000))
    server = home.server()

    response = _call(server, "fetch_event", {"event_id": "long-event", "full": True},
                     _session=SESSION)

    main, *notes = _texts(response)
    payload = json.loads(main)
    assert len(main) <= mcp_server.ANSWER_MAX_CHARS
    assert payload["truncated"] is True
    assert payload["original_chars"] == 60000
    assert payload["content"] == "z" * len(payload["content"])
    assert len(payload["content"]) < 60000
    assert payload["_estimated_tokens"] == len(payload["content"]) // 4
    assert notes == [f"The record's content was shortened to {len(payload['content'])} of 60000 "
                     f"characters to fit the response limit."]


def test_recent_turns_keep_the_newest_end_when_too_long(make_home):
    home = make_home()
    _session(home, user="first turn", stop="done one")
    reads = [_tool("Read", {"file_path": f"{CWD}/mod{index}.py"}, "y" * 3000, f"r{index}")
             for index in range(60)]
    home.play([_event("UserPromptSubmit", prompt="second turn")] + reads
              + [_event("Stop", last_assistant_message="read them all")])
    server = home.server()

    main, *notes = _texts(_call(server, "recall_recent", {"turns": 2, "_session": SESSION}))

    turns = json.loads(main)
    assert len(main) <= mcp_server.ANSWER_MAX_CHARS
    assert len(turns) == 1
    events = turns[0]["events"]
    assert events[0]["type"] == "user_message" and events[0]["content"] == "second turn"
    assert events[-1]["content"] == "read them all"
    omitted = turns[0]["omitted_events"]
    assert omitted > 0
    assert notes[0].startswith("The answer was shortened to the last 1 of 2 records")
    assert f"the earliest of them omits {omitted} events after the user message" in notes[0]


# --------------------------------------------------------------- checkpoint


def _memory_call(index):
    return _tool("mcp__weftctx__context_search", {"query": f"q{index}"}, "[]", f"m{index}")


def _checkpoint_home(make_home):
    home = make_home()
    _session(home, user="work on the parser", stop="listed")
    _set_state(home, KEY, goal="write the parser", history=["sort the backlog"])
    return home


def test_the_checkpoint_rides_on_the_last_block(make_home):
    home = _checkpoint_home(make_home)
    home.send([_memory_call(index) for index in range(4)])
    server = home.server()

    texts = _texts(_call(server, "context_search", {"query": "parser", "_session": SESSION}))

    assert texts[-1].startswith("[CHECKPOINT] This is memory call #5 in a row")
    assert 'Current goal: "write the parser".' in texts[-1]


def test_a_user_message_stops_the_checkpoint(make_home):
    home = _checkpoint_home(make_home)
    home.send([_memory_call(index) for index in range(4)]
              + [_event("UserPromptSubmit", prompt="next task")])
    server = home.server()

    texts = _texts(_call(server, "context_search", {"query": "parser", "_session": SESSION}))

    assert not any(text.startswith("[CHECKPOINT]") for text in texts)


def test_an_unknown_session_has_no_checkpoint(make_home):
    home = _checkpoint_home(make_home)
    home.send([_memory_call(index) for index in range(4)])
    server = home.server()

    texts = _texts(_call(server, "context_search", {"query": "parser", "session": "current",
                                                    "_cwd": OTHER_CWD}))

    assert not any(text.startswith("[CHECKPOINT]") for text in texts)


# --------------------------------------------------------------- brief


def test_the_brief_shows_the_current_session(make_home):
    home = make_home()
    _session(home, user="please refactor the store",
             plan_items=[("read the store", "completed"),
                         ("refactor the store", "in_progress"),
                         ("run the tests", "pending")])
    server = home.server()

    main = _main(_call(server, "memory_brief", {"_session": SESSION}))

    assert main.startswith(HEADER_FIRST)
    assert "Brief on the current session." in main
    assert "Session goal: refactor the store" in main
    assert "Brief after context compaction." not in main


def test_the_start_brief_lists_a_previous_session(make_home):
    home = make_home()
    _session(home, session_id="old-one", user="older work", stop="older work is done")
    _session(home, user="current work")
    server = home.server()

    main = _main(_call(server, "memory_brief", {"kind": "start", "_session": SESSION,
                                                "_cwd": CWD}))

    assert "Past sessions of claude_code in this folder:" in main
    assert 'stopped at: "older work is done"' in main


def test_the_brief_works_when_automatic_briefs_are_off(make_home):
    home = make_home(agent_claude_code_session_brief=False)
    _session(home, user="refactor the store",
             plan_items=[("refactor the store", "in_progress")])
    server = home.server()

    main = _main(_call(server, "memory_brief", {"_session": SESSION}))

    assert "Brief on the current session." in main
    assert "Session goal: refactor the store" in main


def test_the_brief_of_an_unknown_session_is_the_start_brief(make_home):
    home = make_home()
    _session(home, session_id="old-one", user="older work", stop="older work is done")
    server = home.server()

    response = _call(server, "memory_brief", {"kind": "current", "_cwd": OTHER_CWD})

    main, *notes = _texts(response)
    assert "Brief on the current session." not in main
    assert 'stopped at: "older work is done"' in main
    assert notes == ["Note: the current session could not be determined, so data for "
                     "all claude_code sessions is shown."]


# --------------------------------------------------------------- state


def test_the_state_of_a_session_without_one_is_an_error(make_home):
    home = make_home()
    _session(home, user="no state here")
    home.sql("DELETE FROM execution_state WHERE session_id = ?", (KEY,))
    server = home.server()

    response = _call(server, "get_execution_state", {"_session": SESSION})

    payload = json.loads(_main(response))
    assert payload["error"] == "No state found"
    assert payload["session_id"] == KEY
    assert response["result"]["isError"] is True


def test_the_state_of_a_stored_session_is_its_goal(make_home):
    home = make_home()
    _session(home, user="keep the goal")
    _set_state(home, KEY, goal="ship the MCP server")
    server = home.server()

    payload = json.loads(_main(_call(server, "get_execution_state", {"_session": SESSION})))

    assert payload["goal"] == "ship the MCP server"


# --------------------------------------------------------------- PreToolUse


def _pre_tool(agent, payload, home):
    return inbox.hook_main(agent, "PreToolUse", json.dumps(payload), home)


def test_pre_tool_use_injects_the_session_and_queues_nothing(make_home, capsys):
    home = make_home()
    capsys.readouterr()  # the harness opened the database and said so on stdout
    payload = {"session_id": SESSION, "cwd": CWD, "tool_name": "mcp__weftctx__context_search",
               "tool_input": {"query": "port"}}

    assert _pre_tool(AGENT, payload, home.home) == 0

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    answer = json.loads(lines[0])["hookSpecificOutput"]
    assert answer["hookEventName"] == "PreToolUse"
    assert answer["permissionDecision"] == "allow"
    assert answer["updatedInput"] == {"query": "port", "_session": SESSION, "_cwd": CWD}
    assert not os.path.exists(inbox.inbox_path(home.home, AGENT, SESSION))


def test_pre_tool_use_matches_the_recorded_codex_answer(make_home, capsys):
    home = make_home()
    capsys.readouterr()  # the harness opened the database and said so on stdout
    payload = _codex_pre_tool_payload()

    assert _pre_tool(CODEX, payload, home.home) == 0

    answer = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert answer["permissionDecision"] == "allow"
    assert answer["updatedInput"] == {**payload["tool_input"], "_session": payload["session_id"],
                                      "_cwd": payload["cwd"]}
    assert not os.path.exists(inbox.inbox_path(home.home, CODEX, payload["session_id"]))


def test_pre_tool_use_of_another_tool_prints_nothing(make_home, capsys):
    home = make_home()
    capsys.readouterr()  # the harness opened the database and said so on stdout
    payload = {"session_id": SESSION, "cwd": CWD, "tool_name": "Bash",
               "tool_input": {"command": "ls"}}

    assert _pre_tool(AGENT, payload, home.home) == 0

    assert capsys.readouterr().out == ""
    assert os.path.exists(inbox.inbox_path(home.home, AGENT, SESSION))


# --------------------------------------------------------------- worker


class _IdleReader:
    """No protocol input: blocked until the test has seen the record, then EOF."""

    def __init__(self, ready, timeout=8.0):
        self.ready = ready
        self.timeout = timeout

    def readline(self):
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            if self.ready():
                break
            time.sleep(0.05)
        return b""


def test_the_background_worker_records_a_queued_session(make_home):
    home = make_home()
    _session(home, user="drain me")

    def recorded():
        try:
            rows = home.sql("SELECT COUNT(*) FROM events WHERE session_id = ?", (KEY,))
        except sqlite3.Error:
            return False
        return bool(rows and rows[0][0])

    server = home.server(start_worker=True, worker_factory=home.worker_factory)
    started = time.monotonic()
    server.serve(_IdleReader(recorded), io.BytesIO())
    assert recorded()
    assert time.monotonic() - started < 10

    started = time.monotonic()
    server.close()
    assert time.monotonic() - started < 6


# --------------------------------------------------------------- command


CONFIG_YAML = """\
agents:
  claude_code:
    read: shared
    session_brief: on
retrieval:
  embedding:
    enabled: false
    endpoint: "http://127.0.0.1:9"
    model: "none"
    api_key: ""
    dim: 2
  reranker:
    enabled: false
    endpoint: "http://127.0.0.1:9"
    model: "none"
    api_key: ""
enrichment:
  enabled: false
  endpoint: "http://127.0.0.1:9"
  model: "none"
  api_key: ""
"""


def _mcp_process(home, extra=()):
    env = {key: value for key, value in os.environ.items() if key not in ("PYTHONPATH",)}
    env.update(WEFTCTX_HOME=str(home), PYTHONPATH="")
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                    "clientInfo": {"name": "test", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "memory_brief", "arguments": {"_session": "s1"}}},
    ]
    payload = "".join(json.dumps(line) + "\n" for line in lines)
    return subprocess.run([sys.executable, "-m", "weftctx.cli", "mcp", "--agent", AGENT, *extra],
                          cwd=ROOT, env=env, input=payload, capture_output=True, text=True,
                          timeout=15)


def test_the_command_serves_the_protocol_and_keeps_stdout_clean(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(CONFIG_YAML, encoding="utf-8")

    result = _mcp_process(home, ("--no-worker",))

    assert result.returncode == 0, result.stderr
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert [frame["id"] for frame in frames] == [1, 2, 3]
    assert frames[0]["result"]["instructions"] == strings.t("mcp.instructions", "en")
    assert len(frames[1]["result"]["tools"]) == 8
    brief = frames[2]["result"]["content"][0]["text"]
    assert brief.splitlines()[0].startswith(HEADER_FIRST)


def test_the_command_with_the_worker_exits_after_stdin_closes(tmp_path):
    home = tmp_path / "home-worker"
    home.mkdir()
    (home / "config.yaml").write_text(CONFIG_YAML, encoding="utf-8")

    result = _mcp_process(home)

    assert result.returncode == 0, result.stderr
    assert [json.loads(line)["id"] for line in result.stdout.splitlines()] == [1, 2, 3]
