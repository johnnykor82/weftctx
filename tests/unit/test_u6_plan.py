"""Universal memory, step 6: the agent's own plan becomes the session goal.

A memory-only host (Claude Code, Codex) shows its work as tool calls, so the
plan its task tools keep is the best goal the memory can have: first the plan,
then the enrichment model, then the first user message.
"""
import json

import pytest

from weftctx import inbox, plan
from weftctx.config import PluginConfig
from weftctx.core import WeftCore
from weftctx.hosts import claude_code, codex
from weftctx.worker import Worker

SESSION = "sess-plan"
CWD = "/work/plan"
KEY = f"claude_code:{SESSION}"


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


# ------------------------------------------------------------------ apply


def _item(text, status="pending", item_id=None):
    return {"id": item_id, "text": text, "status": status}


def test_replace_takes_the_whole_plan():
    base = {"title": "old", "items": [_item("a")]}
    updated = plan.apply(base, {"op": "replace", "title": "new",
                                "items": [_item("x", "completed"), _item("y", "in_progress")]})
    assert updated == {"title": "new", "items": [_item("x", "completed"), _item("y", "in_progress")]}
    assert base == {"title": "old", "items": [_item("a")]}


def test_replace_without_title_clears_it():
    assert plan.apply({"title": "t", "items": []},
                      {"op": "replace", "items": [_item("only")]}) == \
        {"title": None, "items": [_item("only")]}


def test_add_appends_and_replaces_by_id():
    base = {"title": None, "items": [_item("one", item_id="1")]}
    added = plan.apply(base, {"op": "add", "items": [_item("two", item_id="2")]})
    assert [entry["text"] for entry in added["items"]] == ["one", "two"]

    same_id = plan.apply(added, {"op": "add",
                                 "items": [_item("one and a half", "completed", "1")]})
    assert [entry["text"] for entry in same_id["items"]] == ["one and a half", "two"]
    assert same_id["items"][0]["status"] == "completed"


def test_add_skips_items_without_text():
    base = {"title": None, "items": []}
    assert plan.apply(base, {"op": "add", "items": [{"id": "1"}, {"text": "  "}, 7]}) == base


def test_update_changes_text_and_status_by_id():
    base = {"title": None, "items": [_item("one", item_id="1"), _item("two", item_id="2")]}
    updated = plan.apply(base, {"op": "update", "items": [
        {"id": "1", "text": "one!", "status": "in_progress"},
        {"id": "2", "text": None, "status": "completed"},
    ]})
    assert updated["items"] == [_item("one!", "in_progress", "1"),
                                _item("two", "completed", "2")]
    assert base["items"] == [_item("one", item_id="1"), _item("two", item_id="2")]


def test_update_with_nothing_to_change_keeps_the_plan():
    base = {"title": None, "items": [_item("one", item_id="1")]}
    assert plan.apply(base, {"op": "update", "items": [{"id": "1"}]}) == base


def test_deleted_status_removes_the_item():
    base = {"title": None, "items": [_item("one", item_id="1"), _item("two", item_id="2")]}
    assert plan.apply(base, {"op": "update", "items": [{"id": "2", "status": "deleted"}]}) == \
        {"title": None, "items": [_item("one", item_id="1")]}
    # Deleting an id the plan does not have changes nothing at all.
    assert plan.apply(base, {"op": "update", "items": [{"id": "9", "status": "deleted"}]}) == base


def test_update_of_an_unknown_id_appends_only_with_text():
    base = {"title": None, "items": [_item("one", item_id="1")]}
    assert plan.apply(base, {"op": "update", "items": [{"id": "2", "status": "in_progress"}]}) == base
    assert plan.apply(base, {"op": "update",
                             "items": [{"id": "2", "text": "two", "status": "completed"}]}) == \
        {"title": None, "items": [_item("one", item_id="1"), _item("two", "completed", "2")]}


@pytest.mark.parametrize("update", [
    None,
    [],
    "replace",
    {"items": [_item("x")]},
    {"op": "unknown", "items": [_item("x")]},
    {"op": "replace"},
    {"op": "replace", "items": "not a list"},
    {"op": "add", "items": {"text": "x"}},
    {"op": "update", "items": [{"status": "completed"}]},
])
def test_malformed_updates_change_nothing(update):
    base = {"title": "t", "items": [_item("one", item_id="1")]}
    assert plan.apply(base, update) == base


def test_statuses_are_stripped_and_unknown_ones_become_pending():
    assert plan.apply(None, {"op": "replace", "items": [
        {"text": "  spaced  ", "status": "started"},
        {"text": "done", "status": "completed"},
    ]}) == {"title": None, "items": [_item("spaced"), _item("done", "completed")]}

    updated = plan.apply({"items": [_item("one", "in_progress", "1")]},
                         {"op": "update", "items": [{"id": "1", "status": "cancelled"}]})
    assert updated["items"] == [_item("one", "pending", "1")]


def test_apply_from_nothing_starts_an_empty_plan():
    assert plan.apply(None, None) == {"title": None, "items": []}
    assert plan.apply("garbage", {"op": "replace", "items": []}) == {"title": None, "items": []}


# ------------------------------------------------------------------ goal / lines


def test_goal_prefers_the_item_in_progress():
    items = [_item("first"), _item("second", "in_progress")]
    assert plan.goal({"title": None, "items": items}) == "second"
    assert plan.goal({"title": "Title", "items": items}) == "Title — second"


def test_goal_falls_back_to_the_first_pending_item():
    items = [_item("done", "completed"), _item("next"), _item("later")]
    assert plan.goal({"title": None, "items": items}) == "next"
    assert plan.goal({"title": "Title", "items": [_item("done", "completed")]}) == "Title"


def test_goal_of_an_empty_plan_is_none():
    assert plan.goal(None) is None
    assert plan.goal({"title": None, "items": []}) is None
    assert plan.goal({"title": "  ", "items": []}) is None
    assert plan.goal({"title": "", "items": [_item("x", "completed")]}) is None


def test_goal_is_capped_at_500_chars():
    long_item = "x" * 800
    assert len(plan.goal({"title": None, "items": [_item(long_item)]})) == 500
    with_title = plan.goal({"title": "T" * 400, "items": [_item(long_item)]})
    assert len(with_title) == 500 and with_title.startswith("T" * 400)


def test_lines_mark_the_status():
    assert plan.lines({"title": None, "items": [
        _item("one"), _item("two", "in_progress"), _item("three", "completed")]}) == \
        ["[ ] one", "[>] two", "[x] three"]
    assert plan.lines(None) == []


# ------------------------------------------------------------ claude_code events


def _tool_payload(name, tool_input, tool_response=None, event="PostToolUse", **fields):
    payload = {"session_id": SESSION, "cwd": CWD, "tool_name": name, "tool_use_id": "t1",
               "tool_input": tool_input, **fields}
    if tool_response is not None:
        payload["tool_response"] = tool_response
    return event, payload


def test_todowrite_replaces_the_plan():
    event, payload = _tool_payload("TodoWrite", {"todos": [
        {"content": "write it", "status": "in_progress", "activeForm": "writing"},
        {"content": "test it", "status": "pending", "activeForm": "testing"},
    ]})
    events = claude_code.to_events(event, payload)
    assert [item["kind"] for item in events] == ["tool", "plan_update"]
    assert events[1]["plan"] == {"op": "replace", "title": None, "items": [
        {"id": None, "text": "write it", "status": "in_progress"},
        {"id": None, "text": "test it", "status": "pending"},
    ]}
    assert events[1]["cwd"] == CWD


def test_task_create_adds_the_task_with_its_id():
    event, payload = _tool_payload(
        "TaskCreate", {"subject": "parse the input", "description": "d",
                       "activeForm": "parsing"},
        {"task": {"id": "42", "subject": "parse the input"}})
    events = claude_code.to_events(event, payload)
    assert [item["kind"] for item in events] == ["tool", "plan_update"]
    assert events[1]["plan"] == {"op": "add", "items": [
        {"id": "42", "text": "parse the input", "status": "pending"}]}

    event, payload = _tool_payload("TaskCreate", {"subject": "no id yet"}, {"task": {}})
    assert claude_code.to_events(event, payload)[1]["plan"] == {
        "op": "add", "items": [{"id": None, "text": "no id yet", "status": "pending"}]}


def test_task_update_changes_by_id():
    event, payload = _tool_payload(
        "TaskUpdate", {"taskId": "42", "status": "in_progress"},
        {"success": True, "taskId": "42"})
    events = claude_code.to_events(event, payload)
    assert [item["kind"] for item in events] == ["tool", "plan_update"]
    assert events[1]["plan"] == {"op": "update", "items": [
        {"id": "42", "text": None, "status": "in_progress"}]}

    event, payload = _tool_payload(
        "TaskUpdate", {"taskId": "42", "subject": "renamed", "status": "deleted"},
        {"success": True, "taskId": "42"})
    assert claude_code.to_events(event, payload)[1]["plan"] == {
        "op": "update", "items": [{"id": "42", "text": "renamed", "status": "deleted"}]}


@pytest.mark.parametrize("tool_input, tool_response", [
    ({"taskId": "42", "status": "completed"}, {"success": False, "taskId": "42"}),
    ({"taskId": "42"}, {"success": True, "taskId": "42"}),
    ({"taskId": None, "status": "completed"}, {"success": True}),
    ({"status": "completed"}, {"success": True}),
])
def test_task_update_with_nothing_to_change_adds_no_plan_event(tool_input, tool_response):
    event, payload = _tool_payload("TaskUpdate", tool_input, tool_response)
    assert [item["kind"] for item in claude_code.to_events(event, payload)] == ["tool"]


def test_a_failed_task_tool_is_only_a_tool_call():
    event, payload = _tool_payload("TodoWrite", {"todos": [{"content": "x", "status": "pending"}]},
                                   event="PostToolUseFailure", error="boom")
    events = claude_code.to_events(event, payload)
    assert [item["kind"] for item in events] == ["tool"]
    assert events[0]["error"] is True


@pytest.mark.parametrize("tool_input", [None, "not an object", 5, ["a"], {"todos": "nope"}])
def test_garbage_todo_input_adds_no_plan_event(tool_input):
    event, payload = _tool_payload("TodoWrite", tool_input)
    events = claude_code.to_events(event, payload)
    assert [item["kind"] for item in events] == ["tool"]


def test_other_tools_carry_no_plan():
    event, payload = _tool_payload("Bash", {"command": "ls"}, "a.py")
    assert [item["kind"] for item in claude_code.to_events(event, payload)] == ["tool"]


# ---------------------------------------------------------------- codex events


def test_codex_update_plan_replaces_the_plan():
    event, payload = _tool_payload("update_plan", {
        "explanation": "  first the parser  ",
        "plan": [{"step": "write the parser", "status": "in_progress"},
                 {"step": "write the tests", "status": "pending"}]})
    events = codex.to_events(event, payload)
    assert [item["kind"] for item in events] == ["tool", "plan_update"]
    assert events[1]["plan"] == {"op": "replace", "title": "first the parser", "items": [
        {"id": None, "text": "write the parser", "status": "in_progress"},
        {"id": None, "text": "write the tests", "status": "pending"},
    ]}
    assert events[1]["cwd"] == CWD


def test_codex_update_plan_accepts_a_json_string():
    raw = json.dumps({"plan": [{"step": "only step", "status": "completed"}]})
    event, payload = _tool_payload("update_plan", raw)
    assert codex.to_events(event, payload)[1]["plan"] == {
        "op": "replace", "title": None,
        "items": [{"id": None, "text": "only step", "status": "completed"}]}


@pytest.mark.parametrize("tool_input", [None, "{broken", "[]", {}, {"plan": "nope"}, 7])
def test_codex_garbage_input_adds_no_plan_event(tool_input):
    event, payload = _tool_payload("update_plan", tool_input)
    assert [item["kind"] for item in codex.to_events(event, payload)] == ["tool"]


# ------------------------------------------------------------------ worker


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


class _ClaudeHookHost:
    """Queues Claude Code payloads through the real hook entry point."""

    def __init__(self, home, worker):
        self.home, self.worker = str(home), worker

    def send(self, event, **fields):
        payload = {"session_id": SESSION, "cwd": CWD, "hook_event_name": event, **fields}
        return inbox.hook_main("claude_code", event, json.dumps(payload), self.home)

    def process(self):
        return self.worker.run_once()


def _worker(home, cfg, created):
    return Worker(home=home, agents=["claude_code"], config=cfg,
                  engine_factory=_engine_factory(home + "/db/plugin.db", cfg, created))


def _play_plan(host):
    host.send("SessionStart", source="startup")
    host.send("UserPromptSubmit", prompt="build the thing")
    host.send("PostToolUse", tool_name="TaskCreate", tool_use_id="t1",
              tool_input={"subject": "write the parser", "description": ""},
              tool_response={"task": {"id": "1", "subject": "write the parser"}})
    host.send("PostToolUse", tool_name="TaskCreate", tool_use_id="t2",
              tool_input={"subject": "write the tests", "description": ""},
              tool_response={"task": {"id": "2", "subject": "write the tests"}})
    host.send("PostToolUse", tool_name="TaskUpdate", tool_use_id="t3",
              tool_input={"taskId": "1", "status": "in_progress"},
              tool_response={"success": True, "taskId": "1"})
    return host.process()


EXPECTED_PLAN = {"title": None, "items": [
    {"id": "1", "text": "write the parser", "status": "in_progress"},
    {"id": "2", "text": "write the tests", "status": "pending"},
]}


def test_worker_turns_the_plan_into_the_session_goal(tmp_path):
    home = str(tmp_path / "home")
    cfg, created = _config(), []
    worker = _worker(home, cfg, created)
    try:
        stats = _play_plan(_ClaudeHookHost(home, worker))
        assert stats["errors"] == 0

        markers = worker.store.list_host_markers(KEY)
        assert [marker["kind"] for marker in markers] == ["session_start", "plan_update",
                                                          "plan_update", "plan_update"]
        assert markers[1]["payload"]["plan"] == {
            "op": "add", "items": [{"id": "1", "text": "write the parser", "status": "pending"}]}
        assert markers[3]["payload"]["plan"] == {
            "op": "update", "items": [{"id": "1", "text": None, "status": "in_progress"}]}

        state = worker.store.load_state(KEY)
        assert state["plan"] == EXPECTED_PLAN
        assert state["goal"] == "write the parser"  # replaced the first user message
        goals = [goal["goal"] for goal in worker.store.get_recent_unique_goals(KEY, limit=5)]
        assert "write the parser" in goals
    finally:
        worker.close()


def test_a_restarted_worker_replays_the_plan_without_new_markers(tmp_path):
    home = str(tmp_path / "home")
    cfg, created = _config(), []
    worker = _worker(home, cfg, created)
    try:
        _play_plan(_ClaudeHookHost(home, worker))
    finally:
        worker.close()

    restarted = _worker(home, cfg, created)
    try:
        assert restarted.run_once()["lines"] == 0
        assert restarted.store.load_state(KEY)["goal"] == "write the parser"
        assert len(restarted.store.list_host_markers(KEY)) == 4

        # The same file from byte 0: the plan is rebuilt from its updates.
        restarted.store.set_inbox_progress(f"claude_code/{SESSION}.jsonl", 0, 0)
        assert restarted.run_once()["lines"] == 5
        assert len(restarted.store.list_host_markers(KEY)) == 4
        state = restarted.store.load_state(KEY)
        assert state["plan"] == EXPECTED_PLAN
        assert state["goal"] == "write the parser"
    finally:
        restarted.close()


def test_a_new_core_resumes_the_plan_and_its_goal(tmp_path):
    home = str(tmp_path / "home")
    cfg, created = _config(), []
    worker = _worker(home, cfg, created)
    try:
        _play_plan(_ClaudeHookHost(home, worker))
    finally:
        worker.close()

    reader = WeftCore(home + "/db/plugin.db", cfg, agent="claude_code")
    try:
        reader.on_session_start(KEY)
        assert reader._current_state["plan"] == EXPECTED_PLAN
        assert reader._current_state["goal"] == "write the parser"
    finally:
        reader._embed_executor.shutdown(wait=False, cancel_futures=True)
        reader._enrichment_executor.shutdown(wait=False, cancel_futures=True)

