"""Universal memory, step 5: the Codex host module.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

from weftctx import inbox
from weftctx.hosts import codex

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "hosts" / "codex"
ROLLOUT = FIXTURES / "rollout_spike.jsonl"
SESSION = "01a1e512-50de-7941-ad6b-c3e3cdfe7b11"
TURN1 = "01a1e512-5af6-7490-8149-4f063e400842"
TURN2 = "01a1e513-7080-7f22-ba1c-5cef7e776b19"
CWD = "/tmp/weftctx-spike/work-codex"
BASH_LS = "exec-231d407b-3689-4de0-9c40-cf4d1b220328"
BASH_PRINTF = "exec-1b3811a8-8888-4935-b9e9-3b568f330d73"
MCP_SEARCH = "exec-287e8528-f6a4-4892-bb67-cb8df4b36e47"
BASH_CAT = "exec-7e3572d5-0045-4aa9-9d0d-bad9dffaeb1d"
FIRST_TEXT = ("Сначала проверю доступные инструменты WeftCtx и плана, затем выполню "
              "перечисленные шаги в указанном порядке.")
CAT_TEXT = ("Выполню `cat big.log` в текущей папке и проверю вывод для двух "
            "запрошенных сведений.")


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


def _payload(tool_use_id, turn_id=TURN1, path=str(ROLLOUT)):
    payload = {"session_id": SESSION, "cwd": CWD, "hook_event_name": "PostToolUse",
               "tool_name": "Bash", "tool_input": {"command": "ls -la"},
               "tool_response": "", "tool_use_id": tool_use_id}
    if turn_id:
        payload["turn_id"] = turn_id
    if path:
        payload["transcript_path"] = path
    return payload


def _message(item_id, text, phase="commentary"):
    return {"type": "AgentMessage", "id": item_id, "phase": phase,
            "content": [{"type": "Text", "text": text}]}


def _tool_item(item_id):
    return {"type": "CommandExecution", "id": item_id, "command": ["ls"], "status": "completed"}


def _rollout(tmp_path, items, turn_id=TURN1):
    path = tmp_path / "rollout.jsonl"
    lines = [{"timestamp": "2026-11-16T15:55:47.834Z", "ordinal": index, "type": "event_msg",
              "payload": {"type": "item_completed", "thread_id": SESSION, "turn_id": turn_id,
                          "item": item}}
             for index, item in enumerate(items)]
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
                    encoding="utf-8")
    return str(path)


def _run_cli(args, home, payload):
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(home), WEFTCTX_HOME=str(home))
    return subprocess.run([sys.executable, "-m", "weftctx.cli", *args], cwd=ROOT, env=env,
                          input=payload, capture_output=True, text=True, timeout=60)


# ------------------------------------------------------------------ enrich


def test_enrich_adds_the_commentary_before_the_first_call():
    payload = _payload(BASH_LS)
    enriched = codex.enrich("PostToolUse", payload)

    assert enriched is not payload and "_weftctx" not in payload
    assert enriched["_weftctx"] == {"assistant_text": FIRST_TEXT}
    assert enriched["tool_use_id"] == BASH_LS


def test_enrich_gives_a_call_without_its_own_commentary_nothing():
    for tool_use_id in (BASH_PRINTF, MCP_SEARCH):
        payload = _payload(tool_use_id)
        assert codex.enrich("PostToolUse", payload) is payload


@pytest.mark.parametrize("tool_use_id", [BASH_LS, BASH_PRINTF, MCP_SEARCH, BASH_CAT])
def test_enrich_never_returns_the_final_answer(tool_use_id):
    enriched = codex.enrich("PostToolUse", _payload(tool_use_id, turn_id=None))
    text = enriched.get("_weftctx", {}).get("assistant_text", "")
    assert "PELICAN" not in text  # the answer text names the spent brief words


def test_enrich_reads_the_second_turn_from_its_own_items_only():
    payload = _payload(BASH_CAT, turn_id=TURN2)
    assert codex.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == CAT_TEXT

    # A turn-1 id is not in turn 2, and turn 2 has nothing after its tool call.
    mixed = _payload(BASH_LS, turn_id=TURN2)
    assert codex.enrich("PostToolUse", mixed) is mixed
    # Without a turn id every item counts: turn 2's commentary still stands alone.
    assert "_weftctx" not in codex.enrich("PostToolUse", _payload(MCP_SEARCH, turn_id=None))


def test_enrich_reads_the_commentary_after_the_last_tool_item(tmp_path):
    path = _rollout(tmp_path, [
        _message("m1", "before the first call"),
        _tool_item("exec-a"),
        _message("m2", "a second thought"),
        _message("m3", "after the last call"),
    ])
    payload = _payload("exec-pending", path=path)
    assert codex.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == \
        "a second thought\n\nafter the last call"


def test_enrich_treats_a_compaction_marker_as_no_tool_item(tmp_path):
    path = _rollout(tmp_path, [
        _tool_item("exec-a"),
        _message("m1", "after the call, before the compaction"),
        {"type": "ContextCompaction", "id": "cc1"},
    ])
    payload = _payload("exec-pending", path=path)
    assert codex.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == \
        "after the call, before the compaction"


def test_enrich_keeps_the_user_message_and_reasoning_text_out(tmp_path):
    path = _rollout(tmp_path, [
        {"type": "UserMessage", "id": "u1",
         "content": [{"type": "text", "text": "the prompt itself"}]},
        {"type": "Reasoning", "id": "r1"},
        {"type": "AgentMessage", "id": "m1", "phase": "commentary", "content": [
            {"type": "Text", "text": "one"}, {"type": "Text", "text": "two"}]},
        _message("m2", "the answer", phase="final_answer"),
    ])
    payload = _payload("exec-pending", path=path)
    assert codex.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == "one\ntwo"


@pytest.mark.parametrize("fields", [
    {"tool_use_id": BASH_LS, "transcript_path": "/tmp/weftctx-missing.jsonl"},
    {"tool_use_id": BASH_LS, "transcript_path": "/tmp"},
    {"transcript_path": str(ROLLOUT)},  # no tool_use_id
    {"tool_use_id": BASH_LS},  # no transcript_path
])
def test_enrich_leaves_payloads_it_cannot_improve(fields):
    payload = dict({"turn_id": TURN1}, **fields)
    assert codex.enrich("PostToolUse", payload) is payload


def test_enrich_ignores_events_that_carry_no_answer():
    payload = _payload(BASH_LS)
    for event in ("Stop", "PreToolUse", "UserPromptSubmit", "SessionStart"):
        assert codex.enrich(event, payload) is payload


def test_enrich_skips_garbage_lines(tmp_path):
    path = tmp_path / "rollout.jsonl"
    payload = _payload("exec-a", path=str(path))
    path.write_bytes(b"\x00\x00 not json\n[1, 2]\n{\"broken\"\n")
    assert codex.enrich("PostToolUse", payload) is payload

    path.write_bytes(path.read_bytes() + json.dumps(
        {"timestamp": "t", "ordinal": 1, "type": "event_msg",
         "payload": {"type": "item_completed", "turn_id": TURN1,
                     "item": _message("m1", "still found")}}).encode("utf-8") + b"\n{broken")
    assert codex.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == "still found"


def test_enrich_reads_only_the_tail_of_a_big_rollout(tmp_path):
    filler = json.dumps({"timestamp": "t", "ordinal": 1, "type": "response_item",
                         "payload": {"type": "message", "padding": "x" * 400}})
    big = tmp_path / "big.jsonl"
    with open(big, "w", encoding="utf-8") as handle:
        for _ in range(48_000):
            handle.write(filler + "\n")
        handle.write(json.dumps(
            {"timestamp": "t", "ordinal": 2, "type": "event_msg",
             "payload": {"type": "item_completed", "turn_id": TURN1,
                         "item": _message("m1", "right before the call")}}) + "\n")
        handle.write(json.dumps(
            {"timestamp": "t", "ordinal": 3, "type": "event_msg",
             "payload": {"type": "item_completed", "turn_id": TURN1,
                         "item": _tool_item("exec-a")}}) + "\n")

    payload = _payload("exec-a", path=str(big))
    started = time.perf_counter()
    enriched = codex.enrich("PostToolUse", payload)
    elapsed = time.perf_counter() - started
    assert enriched["_weftctx"]["assistant_text"] == "right before the call"
    assert elapsed < 0.5


# ------------------------------------------------------------------ to_events


def test_to_events_session_start_carries_cwd_and_host_meta():
    events = codex.to_events("SessionStart", {
        "session_id": SESSION, "source": "resume", "cwd": CWD, "model": "gpt-6-luna",
        "transcript_path": "/tmp/rollout.jsonl"})
    assert events == [{"kind": "session_start", "source": "resume", "cwd": CWD, "host_meta": {
        "host": "codex", "model": "gpt-6-luna", "transcript_path": "/tmp/rollout.jsonl"}}]

    assert codex.to_events("SessionStart", {"cwd": ""}) == [
        {"kind": "session_start", "source": "startup", "host_meta": {"host": "codex"}}]


def test_to_events_prompt_tool_and_error():
    assert codex.to_events("UserPromptSubmit", {"prompt": "hi", "cwd": CWD}) == [
        {"kind": "user_message", "text": "hi", "cwd": CWD}]
    assert codex.to_events("UserPromptSubmit", {}) == [{"kind": "user_message", "text": ""}]

    payload = {"tool_name": "Bash", "tool_use_id": BASH_LS,
               "tool_input": {"command": "ls -la"}, "tool_response": "total 0\n",
               "_weftctx": {"assistant_text": "looking"}}
    assert codex.to_events("PostToolUse", payload) == [
        {"kind": "assistant_message", "text": "looking", "from_transcript": True},
        {"kind": "tool", "tool_use_id": BASH_LS, "name": "Bash", "input": {"command": "ls -la"},
         "output": "total 0\n", "error": False}]

    failure = {"tool_name": "Bash", "tool_use_id": "exec-2", "tool_input": {"command": "x"},
               "error": "boom", "is_interrupt": True}
    assert codex.to_events("PostToolUseFailure", failure) == [
        {"kind": "tool", "tool_use_id": "exec-2", "name": "Bash", "input": {"command": "x"},
         "output": "boom [interrupted]", "error": True}]


def test_to_events_reads_an_mcp_tool_response():
    payload = {"tool_name": "mcp__weftctx__context_search", "tool_use_id": MCP_SEARCH,
               "tool_input": {"query": "порт"},
               "tool_response": {"content": [{"type": "text", "text": "found"}],
                                 "isError": False}}
    events = codex.to_events("PostToolUse", payload)
    assert [event["kind"] for event in events] == ["tool"]
    assert events[0]["output"] == "found" and events[0]["error"] is False


def test_to_events_stop_compaction_and_end():
    assert codex.to_events("Stop", {"last_assistant_message": "done"}) == [
        {"kind": "assistant_message", "text": "done"}]
    assert codex.to_events("Stop", {"last_assistant_message": ""}) == []
    assert codex.to_events("Stop", {}) == []

    assert codex.to_events("PreCompact", {"trigger": "auto"}) == [
        {"kind": "compaction", "phase": "pre", "trigger": "auto"}]
    assert codex.to_events("PostCompact", {"trigger": "auto", "compact_summary": "we did things"}) \
        == [{"kind": "compaction", "phase": "post", "trigger": "auto", "summary": "we did things"}]
    assert codex.to_events("PostCompact", {"trigger": "auto"}) == [
        {"kind": "compaction", "phase": "post", "trigger": "auto"}]

    assert codex.to_events("SessionEnd", {"reason": "other"}) == [
        {"kind": "session_end", "reason": "other"}]
    assert codex.to_events("SessionEnd", {}) == [{"kind": "session_end", "reason": None}]


def test_to_events_pretool_use_and_unknown_events_record_nothing():
    assert codex.to_events("PreToolUse", {"tool_name": "Bash", "tool_use_id": BASH_LS,
                                          "tool_input": {"command": "ls"}}) == []
    assert codex.to_events("Notification", {"cwd": CWD}) == []


def test_subagent_events_are_flagged_by_agent_id():
    payload = {"agent_id": "agent-1", "cwd": CWD, "tool_name": "Bash",
               "tool_use_id": "exec-1", "tool_input": {"command": "ls"}, "tool_response": ""}
    events = codex.to_events("PostToolUse", payload)
    assert [event["kind"] for event in events] == ["tool"]
    assert events[0]["subagent"] is True and events[0]["cwd"] == CWD

    assert codex.to_events("Stop", {"agent_id": "", "last_assistant_message": "x"}) == [
        {"kind": "assistant_message", "text": "x"}]


def test_session_id_and_flush_events():
    assert codex.session_id({"session_id": SESSION}) == SESSION
    assert codex.session_id({"session_id": ""}) is None
    assert codex.session_id({"session_id": 5}) is None
    assert codex.session_id({}) is None
    assert codex.FLUSH_EVENTS == {"Stop", "PreCompact", "SessionEnd"}


# ------------------------------------------------------------------ hook command


def test_cli_hook_subprocess_enriches_the_queued_payload(tmp_path):
    home = tmp_path / "home"
    result = _run_cli(["hook", "codex", "PostToolUse"], home, json.dumps(_payload(BASH_LS)))
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    lines = (home / "inbox" / "codex" / f"{SESSION}.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(lines) == 1
    envelope = json.loads(lines[0])
    assert envelope["agent"] == "codex" and envelope["event"] == "PostToolUse"
    assert envelope["payload"]["_weftctx"] == {"assistant_text": FIRST_TEXT}
    assert not (home / "logs").exists()
