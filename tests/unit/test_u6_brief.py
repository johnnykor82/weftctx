"""Universal memory, step 6: the session brief and the checkpoint block.

The rows come from the real worker wherever it can make them; only what the
worker never writes (an enrichment label, a decision stack, a Hermes session
with a NULL agent) is inserted directly.
"""
import json
import os
import pathlib
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from weftctx import brief, inbox, strings
from weftctx import config as weftctx_config
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.worker import Worker

ROOT = pathlib.Path(__file__).resolve().parents[2]
AGENT = "claude_code"
SESSION = "sess-brief"
KEY = f"{AGENT}:{SESSION}"
CWD = "/work/proj"
OTHER_CWD = "/work/other"
HEADER_FIRST = "WeftCtx memory connected."


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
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


def _event(name, session_id=SESSION, cwd=CWD, **fields):
    return name, {"session_id": session_id, "cwd": cwd, "hook_event_name": name, **fields}


def _tool(name, tool_input, output: Any = "", tool_use_id="t1", session_id=SESSION, cwd=CWD):
    return _event("PostToolUse", session_id, cwd, tool_name=name, tool_input=tool_input,
                  tool_response=output, tool_use_id=tool_use_id)


def _failed(name, tool_input, error, tool_use_id="t1", session_id=SESSION, cwd=CWD):
    return _event("PostToolUseFailure", session_id, cwd, tool_name=name, tool_input=tool_input,
                  tool_use_id=tool_use_id, error=error, is_interrupt=False)


# --------------------------------------------------------------- harness


class _Case:
    """Claude Code events through the real hook and the real worker."""

    def __init__(self, tmp_path, name="home", **overrides):
        self.home = str(tmp_path / name)
        self.db_path = os.path.join(self.home, "db", "plugin.db")
        self.config = _config(**overrides)
        self.cores = []
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.worker = Worker(home=self.home, agents=[AGENT], config=self.config,
                             engine_factory=_engine_factory(self.db_path, self.config, self.cores))

    def send(self, events):
        for event, payload in events:
            assert inbox.hook_main(AGENT, event, json.dumps(payload), self.home) == 0

    def play(self, events):
        self.send(events)
        return self.worker.run_once()

    def build(self, source="startup", session_id=SESSION, cwd=CWD):
        return brief.build(self.home, AGENT, session_id, source, cwd, self.config)

    def checkpoint(self, session_id=SESSION, config=None):
        return brief.checkpoint(self.home, AGENT, session_id, config or self.config)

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
def make_case(tmp_path):
    cases = []

    def make(name="home", **overrides):
        case = _Case(tmp_path, name, **overrides)
        cases.append(case)
        return case

    yield make
    for case in cases:
        case.close()


def _set_state(case, key, goal=None, intent_label=None, decisions=(), history=()):
    """execution_state and state_history rows the worker never writes itself."""
    state = {"goal": goal or "",
             "decision_stack": [{"decision": text, "rationale": ""} for text in decisions],
             "enrichment": {"intent_label": intent_label, "topic_tags": []}}
    now = datetime.now(timezone.utc).isoformat()
    case.sql("INSERT OR REPLACE INTO execution_state (session_id, state_json, updated_at) "
             "VALUES (?,?,?)", (key, json.dumps(state), now))
    for old_goal in history:
        case.sql("INSERT INTO state_history (session_id, timestamp, goal, current_step, "
                 "intent_label, decisions_added_json) VALUES (?,?,?,?,?,?)",
                 (key, now, old_goal, None, None, None))


def _age(case, key, minutes):
    stamp = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).isoformat()
    case.sql("UPDATE sessions SET last_active=? WHERE session_id=?", (stamp, key))


def _foreign_session(case, agent, marker, cwd=CWD, session_id=None):
    """A session of another agent in the same database and folder."""
    key = f"{agent}:{session_id or 'foreign'}" if agent else f"hermes-{session_id or 'foreign'}"
    now = datetime.now(timezone.utc).isoformat()
    case.sql("INSERT OR REPLACE INTO sessions (session_id, interface, created_at, last_active, "
             "status, agent, cwd) VALUES (?,?,?,?,?,?,?)",
             (key, "unknown", now, now, "active", agent, cwd))
    case.sql("INSERT INTO events (id, session_id, segment_id, timestamp, type, role, content) "
             "VALUES (?,?,?,?,?,?,?)",
             (f"event-{key}", key, "seg", now, "user_message", "user", marker))
    return key


def _session(case, session_id, cwd=CWD, *, user="work", stop=None, plan_items=(), tools=()):
    events = [_event("SessionStart", session_id, cwd, source="startup"),
              _event("UserPromptSubmit", session_id, cwd, prompt=user)]
    if plan_items:
        events.append(_tool("TodoWrite", {"todos": [{"content": text, "status": status,
                                                     "activeForm": text}
                                                    for text, status in plan_items]},
                            "ok", "plan-1", session_id=session_id, cwd=cwd))
    for index, (name, tool_input, output) in enumerate(tools):
        events.append(_tool(name, tool_input, output, f"t{index}", session_id=session_id, cwd=cwd))
    if stop:
        events.append(_event("Stop", session_id, cwd, last_assistant_message=stop))
    case.play(events)


def _actions(text):
    start = text.splitlines().index("Recent actions (newest at the bottom):")
    lines = []
    for line in text.splitlines()[start + 1:]:
        if not line.startswith("- "):
            break
        lines.append(line)
    return lines


# --------------------------------------------------------------- startup


def test_startup_without_history_shows_the_header_only(tmp_path):
    home = str(tmp_path / "empty")
    text = brief.build(home, AGENT, SESSION, "startup", CWD, _config())

    lines = text.splitlines()
    assert lines[0] == (f"WeftCtx memory connected. Agent: claude_code; folder: /work/proj; "
                        f"read: shared — records of all agents are visible.")
    assert lines[1] == f"This session in memory: {KEY}."
    assert lines[2].startswith("Search: context_search(query)")
    assert "No past sessions of claude_code in memory yet." in text
    # The search-policy note rides at the end of every brief (REQ-081-06).
    assert text.endswith(strings.t("brief.search_policy_note", "en"))
    assert not os.path.exists(os.path.join(home, "db", "plugin.db"))


def test_startup_lists_only_the_agents_own_sessions_same_folder_first(make_case):
    case = make_case()
    _session(case, "s-own-new", user="build the parser",
             plan_items=[("write the parser", "in_progress"), ("write the tests", "pending")],
             tools=[("Edit", {"file_path": f"{CWD}/parser.py"}, "ok")],
             stop="the parser is written")
    _set_state(case, f"{AGENT}:s-own-new", decisions=["keep sqlite", "no new dependencies"])
    _session(case, "s-own-old", user="old work", stop="old work is done")
    _set_state(case, f"{AGENT}:s-own-old", intent_label="sort the backlog")
    _session(case, "s-away", cwd=OTHER_CWD, user="elsewhere", stop="moved on")
    _set_state(case, f"{AGENT}:s-away", goal="review the diff")
    _foreign_session(case, "codex", "codex-marker")
    _foreign_session(case, None, "hermes-marker")
    _age(case, f"{AGENT}:s-own-new", 5)
    _age(case, f"{AGENT}:s-own-old", 60)
    _age(case, f"{AGENT}:s-away", 10)

    text = case.build()
    rows = [line for line in text.splitlines() if line.startswith("- ")]

    assert "Past sessions of claude_code in this folder:" in text
    assert "Past sessions of claude_code in other folders:" in text
    assert len(rows) == 3
    assert "goal: write the parser" in rows[0]
    assert 'stopped at: "the parser is written"' in rows[0]
    assert "decisions: keep sqlite; no new dependencies" in rows[0]
    assert "goal: sort the backlog" in rows[1]
    assert 'stopped at: "old work is done"' in rows[1]
    assert "/work/other" in rows[2] and "goal: review the diff" in rows[2]
    assert re.search(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", rows[0])
    assert "codex-marker" not in text and "hermes-marker" not in text


def test_startup_respects_the_recent_sessions_setting(make_case):
    case = make_case(brief_recent_sessions=2)
    for index in range(4):
        _session(case, f"s{index}", user=f"work {index}", stop=f"done {index}")
        _age(case, f"{AGENT}:s{index}", 10 * (index + 1))

    rows = [line for line in case.build().splitlines() if line.startswith("- ")]

    assert len(rows) == 2
    assert "done 0" in rows[0] and "done 1" in rows[1]


def test_isolated_read_mode_is_stated_in_the_header(make_case):
    case = make_case(agent_claude_code_read="isolated")
    _session(case, "s-own", user="only mine", stop="done")

    text = case.build()

    assert "read: own records only" in text
    assert "records of all agents" not in text


def test_the_home_folder_is_shown_as_a_tilde(make_case):
    home_dir = os.path.expanduser("~")
    case = make_case()
    _session(case, "s-home", cwd=home_dir, user="at home", stop="home work is done")

    text = case.build(cwd=home_dir)

    assert "folder: ~;" in text
    assert 'stopped at: "home work is done"' in text


# --------------------------------------------------------------- resume


def test_resume_after_a_short_pause_shows_only_the_header(make_case):
    case = make_case()
    _session(case, "s-old", user="older work", stop="older work is done")
    _session(case, SESSION, user="keep going", stop="paused here")

    text = case.build("resume") or ""

    # The header (5 lines) plus the search-policy note paragraph (REQ-081-06).
    assert text.count("\n") == 6
    assert text.startswith(HEADER_FIRST)
    assert "Past sessions" not in text and "paused here" not in text


def test_resume_after_an_hour_shows_the_startup_brief(make_case):
    case = make_case()
    _session(case, "s-old", user="older work", stop="older work is done")
    _session(case, SESSION, user="keep going", stop="paused here")
    _backdate_queue(case)

    text = case.build("resume") or ""

    assert len(text.splitlines()) > 3
    assert 'stopped at: "older work is done"' in text

    # No queue at all: the pause comes from the session row.
    case2 = make_case("home2")
    _session(case2, "s-old", user="older work", stop="older work is done")
    _session(case2, SESSION, user="keep going", stop="paused here")
    os.remove(inbox.inbox_path(case2.home, AGENT, SESSION))
    _age(case2, KEY, 120)

    assert "older work is done" in (case2.build("resume") or "")


def _backdate_queue(case, hours=2):
    path = inbox.inbox_path(case.home, AGENT, SESSION)
    old = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
    lines = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        envelope = json.loads(line)
        envelope["ts"] = old
        lines.append(json.dumps(envelope, ensure_ascii=False))
    pathlib.Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------- compact


def _compact_session(case):
    case.play([
        _event("SessionStart", source="startup"),
        _event("UserPromptSubmit", prompt="please refactor the store"),
        _tool("TodoWrite", {"todos": [
            {"content": "read the store", "status": "completed", "activeForm": "reading"},
            {"content": "refactor the store", "status": "in_progress", "activeForm": "refactoring"},
            {"content": "run the tests", "status": "pending", "activeForm": "running"},
        ]}, "ok", "plan-1"),
        _tool("Edit", {"file_path": f"{CWD}/weftctx/store.py"}, "ok", "t1"),
        _tool("Bash", {"command": "pytest -q"}, "collected 703 items\n3 failed, 700 passed", "t2"),
        _failed("Bash", {"command": "make"}, "make: *** No rule to make target 'x'. Stop.", "t3"),
        _tool("Write", {"file_path": f"{CWD}/tests/test_x.py"}, "ok", "t4"),
        _tool("apply_patch", {"input": "*** Begin Patch\n*** Update File: weftctx/brief.py\n@@\n"
                                       "*** End Patch"}, "ok", "t5"),
        _event("Stop", last_assistant_message="the store is refactored"),
    ])
    _set_state(case, KEY, decisions=["keep sqlite", "no new dependencies"])


def test_compact_brief_carries_the_work_in_progress(make_case):
    case = make_case()
    _compact_session(case)

    text = case.build("compact") or ""

    assert text.startswith(HEADER_FIRST)
    assert "Brief after context compaction." in text
    assert "Session goal: refactor the store" in text
    assert "Last user request: please refactor the store" in text
    assert "[x] read the store" in text
    assert "[>] refactor the store" in text
    assert "[ ] run the tests" in text
    assert "Decisions: keep sqlite; no new dependencies" in text
    actions = _actions(text)
    # The plan tool shows up as the plan, a patch as the files it touches.
    assert actions == [
        "- Edit weftctx/store.py",
        "- Bash pytest -q → 3 failed, 700 passed",
        "- Bash make → error: make: *** No rule to make target 'x'. Stop.",
        "- Write tests/test_x.py",
        "- apply_patch weftctx/brief.py",
    ]
    assert "Files touched: weftctx/store.py, tests/test_x.py, weftctx/brief.py" in text
    assert "Recent errors:" in text
    assert "- Bash make: make: *** No rule to make target 'x'. Stop." in text
    assert f'Details of this session: context_search(query, session="{KEY}").' in text


def test_compact_brief_shows_calls_the_worker_has_not_stored_yet(make_case):
    case = make_case()
    _compact_session(case)
    case.send([_tool("Read", {"file_path": f"{CWD}/notes.md"}, "notes", "tail-1"),
               _tool("Bash", {"command": "git status"}, "clean tree", "tail-2")])

    actions = _actions(case.build("compact"))

    assert actions[-2] == "- Read notes.md"
    assert actions[-1] == "- Bash git status → clean tree"


def test_a_replayed_queue_tail_lists_nothing_twice(make_case):
    case = make_case()
    _compact_session(case)
    case.sql("UPDATE inbox_progress SET byte_offset=0")

    text = case.build("compact")

    assert text.count("- Edit weftctx/store.py") == 1
    assert text.count("- Bash pytest -q") == 1


def test_a_stale_tail_plan_update_is_not_applied_twice(make_case):
    case = make_case()
    case.play([
        _event("SessionStart", source="startup"),
        _event("UserPromptSubmit", prompt="plan it"),
        _tool("TaskCreate", {"subject": "write the parser", "description": ""},
              {"task": {"id": "1", "subject": "write the parser"}}, "c1"),
        _tool("TaskUpdate", {"taskId": "1", "status": "in_progress"},
              {"success": True, "taskId": "1"}, "c2"),
        _tool("TaskCreate", {"subject": "write the tests", "description": ""},
              {"task": {}, "subject": "write the tests"}, "c3"),
    ])
    case.sql("UPDATE inbox_progress SET byte_offset=0")

    text = case.build("compact")

    assert text.count("[ ] write the tests") == 1
    assert "[>] write the parser" in text


def test_compact_brief_keeps_the_last_fifteen_actions(make_case):
    case = make_case()
    events = [_event("SessionStart", source="startup"),
              _event("UserPromptSubmit", prompt="many steps")]
    for index in range(20):
        events.append(_tool("Bash", {"command": f"step {index}"}, f"out {index}", f"b{index}"))
    case.play(events)

    actions = _actions(case.build("compact"))

    assert len(actions) == 15
    assert actions[0] == "- Bash step 5 → out 5"
    assert actions[-1] == "- Bash step 19 → out 19"


@pytest.mark.parametrize("limit", [800, 2000, 6000])
def test_the_brief_never_exceeds_its_limit(make_case, limit):
    case = make_case(brief_max_chars=limit)
    events = [_event("SessionStart", source="startup"),
              _event("UserPromptSubmit", prompt="long work " + "x" * 500),
              _tool("TodoWrite", {"todos": [
                  {"content": f"step {index} " + "s" * 80,
                   "status": "in_progress" if index == 0 else "pending", "activeForm": "x"}
                  for index in range(40)]}, "ok", "plan-1")]
    for index in range(300):
        events.append(_tool("Bash", {"command": f"echo {index} " + "y" * 200},
                            "line\n" * 5, f"b{index}"))
    case.play(events)

    for source in ("compact", "startup"):
        text = case.build(source)
        assert len(text) <= limit
        assert text.startswith(HEADER_FIRST)
        assert f"This session in memory: {KEY}." in text
        # The policy note is mandatory and never clipped (REQ-081-06).
        assert strings.t("brief.search_policy_note", "en") in text
    if limit >= 2000:
        # Below the note's own size the body yields room to it.
        assert "Session goal:" in case.build("compact")


# --------------------------------------------------------------- switches


def test_session_brief_off_prints_nothing(tmp_path, monkeypatch, capsys):
    plugin_dir = tmp_path / "plugin"
    plugin_dir.mkdir()
    (plugin_dir / "config.yaml").write_text(
        "agents:\n  claude_code:\n    session_brief: false\n", encoding="utf-8")
    monkeypatch.setattr(weftctx_config, "PLUGIN_DIR", str(plugin_dir))
    home = str(tmp_path / "data")

    assert brief.build(home, AGENT, SESSION, "startup", CWD,
                       _config(agent_claude_code_session_brief=False)) is None
    payload = {"session_id": SESSION, "cwd": CWD, "source": "startup"}
    assert inbox.hook_main(AGENT, "SessionStart", json.dumps(payload), home) == 0
    assert capsys.readouterr().out == ""


def test_a_garbage_database_keeps_the_hook_alive(tmp_path, capsys):
    home = tmp_path / "home"
    (home / "db").mkdir(parents=True)
    (home / "db" / "plugin.db").write_bytes(b"not a database at all\n" * 50)
    payload = {"session_id": SESSION, "cwd": CWD, "source": "startup"}

    assert inbox.hook_main(AGENT, "SessionStart", json.dumps(payload), str(home)) == 0

    text = json.loads(capsys.readouterr().out)["hookSpecificOutput"]["additionalContext"]
    assert text.startswith(HEADER_FIRST)
    assert "Past sessions" not in text
    log = (home / "logs" / "hooks.log").read_text(encoding="utf-8")
    assert "brief" in log and "plugin.db" in log


def test_a_slow_brief_never_blocks_the_hook(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(inbox, "BRIEF_TIMEOUT", 0.2)
    monkeypatch.setattr(brief, "build", lambda *args, **kwargs: time.sleep(2.0) or "late")
    payload = {"session_id": SESSION, "cwd": CWD, "source": "startup"}

    started = time.monotonic()
    assert inbox.hook_main(AGENT, "SessionStart", json.dumps(payload), str(tmp_path)) == 0
    elapsed = time.monotonic() - started

    assert elapsed < 1.5
    assert capsys.readouterr().out == ""
    log = (tmp_path / "logs" / "hooks.log").read_text(encoding="utf-8")
    assert "brief" in log


# --------------------------------------------------------------- command


def _run_cli(args, home, payload):
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(home), WEFTCTX_HOME=str(home))
    return subprocess.run([sys.executable, "-m", "weftctx.cli", *args], cwd=ROOT, env=env,
                          input=payload, capture_output=True, text=True, timeout=120)


def test_cli_prints_one_json_object_on_a_session_start(tmp_path):
    home = tmp_path / "home"
    payload = json.dumps({"session_id": "s1", "cwd": CWD, "source": "startup"})

    result = _run_cli(["hook", AGENT, "SessionStart"], home, payload)

    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("\n") and result.stdout.count("\n") == 1
    data = json.loads(result.stdout)
    assert set(data) == {"hookSpecificOutput"}
    assert data["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert data["hookSpecificOutput"]["additionalContext"].startswith(HEADER_FIRST)
    assert len(pathlib.Path(home / "inbox" / AGENT / "s1.jsonl")
               .read_text(encoding="utf-8").splitlines()) == 1


def test_cli_write_hook_prints_nothing_and_imports_no_yaml(tmp_path):
    home = tmp_path / "home"
    payload = json.dumps({"session_id": "s1", "cwd": CWD, "tool_name": "Bash",
                          "tool_use_id": "t1", "tool_input": {"command": "ls"},
                          "tool_response": "a.py"})

    result = _run_cli(["hook", AGENT, "PostToolUse"], home, payload)

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    code = (
        "import json, sys\n"
        "from weftctx import inbox\n"
        "payload = json.dumps({'session_id': 's2', 'cwd': '/work/proj', 'tool_name': 'Bash',\n"
        "                      'tool_use_id': 't2', 'tool_input': {'command': 'ls'},\n"
        "                      'tool_response': 'a.py'})\n"
        "assert inbox.hook_main('claude_code', 'PostToolUse', payload, sys.argv[1]) == 0\n"
        "print(int('yaml' in sys.modules))\n"
    )
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(tmp_path), WEFTCTX_HOME=str(home))
    check = subprocess.run([sys.executable, "-c", code, str(home)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=120)

    assert check.returncode == 0, check.stderr
    assert check.stdout.strip().splitlines()[-1] == "0"


# --------------------------------------------------------------- checkpoint


def _memory_call(query, tool_use_id):
    return _tool("mcp__weftctx__context_search", {"query": query}, "[]", tool_use_id)


def _checkpoint_case(case):
    case.play([_event("SessionStart", source="startup"),
               _event("UserPromptSubmit", prompt="work on the parser"),
               _tool("Bash", {"command": "ls"}, "a.py", "b1"),
               _event("Stop", last_assistant_message="listed")])
    _set_state(case, KEY, goal="write the parser",
               history=["sort the backlog", "write the parser"])
    return case


def test_checkpoint_after_five_memory_calls(make_case):
    case = _checkpoint_case(make_case())
    case.send([_memory_call(f"q{index}", f"m{index}") for index in range(4)])

    text = case.checkpoint()

    assert text.splitlines()[0] == ("[CHECKPOINT] This is memory call #5 in a row, "
                                    "with no other work in between.")
    assert 'Current goal: "write the parser".' in text
    assert 'Previous goal: "sort the backlog".' in text
    assert "get_goal_history(20)" in text


def test_a_real_tool_call_resets_the_count(make_case):
    case = _checkpoint_case(make_case())
    case.send([_memory_call("a", "m0"), _tool("Bash", {"command": "ls"}, "a.py", "r1"),
               _memory_call("b", "m1"), _memory_call("c", "m2")])

    assert case.checkpoint() is None


def test_a_user_message_resets_the_count(make_case):
    case = _checkpoint_case(make_case())
    case.send([_memory_call("a", "m0"), _memory_call("b", "m1"),
               _event("UserPromptSubmit", prompt="next task"),
               _memory_call("c", "m2"), _memory_call("d", "m3"), _memory_call("e", "m4")])

    assert case.checkpoint() is None


def test_checkpoint_switch_off_and_no_queue(make_case, tmp_path):
    case = _checkpoint_case(make_case())
    case.send([_memory_call(f"q{index}", f"m{index}") for index in range(5)])

    assert case.checkpoint(config=_config(checkpoint_after_n_memory_calls=0)) is None
    assert brief.checkpoint(str(tmp_path / "nothing"), AGENT, SESSION,
                            _config()) is None


def test_a_run_of_quiet_calls_is_one_action_line(make_case):
    case = make_case()
    case.play([_event("SessionStart", source="startup"),
               _event("UserPromptSubmit", prompt="look around"),
               _tool("Read", {"file_path": f"{CWD}/a.py"}, "a", "r1"),
               _tool("Read", {"file_path": f"{CWD}/b.py"}, "b", "r2"),
               _tool("Read", {"file_path": f"{CWD}/c.py"}, "c", "r3"),
               _tool("Bash", {"command": "ls"}, "a.py\nb.py", "s1"),
               _tool("Bash", {"command": "pwd"}, "/work/proj", "s2"),
               _tool("Grep", {"pattern": "todo"}, "a.py:1", "g1")])

    assert _actions(case.build("compact")) == [
        "- Read ×3: a.py … c.py",
        "- Bash ls → b.py",
        "- Bash pwd → /work/proj",
        "- Grep todo",
    ]
