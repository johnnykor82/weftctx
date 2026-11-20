"""Universal memory, step 4: the Claude Code host module.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

from weftctx import inbox
from weftctx.hosts import claude_code

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "hosts" / "claude_code"
TRANSCRIPT = FIXTURES / "synthetic_transcript.jsonl"
SESSION = "5f0f6a1e-3b7c-4a2e-9d51-2c8b7f4e9a03"
CWD = "/tmp/weftctx-spike/project"


@pytest.fixture(autouse=True)
def _no_real_worker(monkeypatch):
    monkeypatch.setattr(inbox, "spawn_worker", lambda home_dir, agent: None)


def _session_lines():
    return [json.loads(line) for line in
            (FIXTURES / "synthetic_session.jsonl").read_text(encoding="utf-8").splitlines()]


def _payload(event, **fields):
    """One hook payload of the synthetic session, pointed at the real transcript."""
    for item in _session_lines():
        if item["event"] == event and all(item["payload"].get(k) == v for k, v in fields.items()):
            return dict(item["payload"], transcript_path=str(TRANSCRIPT))
    raise AssertionError(f"no {event} {fields} in the fixture")


def _write(tmp_path, entries):
    path = tmp_path / "transcript.jsonl"
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")
    return str(path)


def _entry(message_id, *blocks):
    return {"type": "assistant", "uuid": "u", "sessionId": SESSION, "isSidechain": False,
            "message": {"id": message_id, "role": "assistant", "content": list(blocks)}}


def _text(text):
    return {"type": "text", "text": text}


def _tool_use(tool_use_id):
    return {"type": "tool_use", "id": tool_use_id, "name": "Bash", "input": {"command": "ls"}}


def _run_cli(args, home, payload):
    env = {k: v for k, v in os.environ.items() if k not in ("WEFTCTX_HOME", "PYTHONPATH")}
    env.update(HOME=str(home), WEFTCTX_HOME=str(home))
    return subprocess.run([sys.executable, "-m", "weftctx.cli", *args], cwd=ROOT, env=env,
                          input=payload, capture_output=True, text=True, timeout=60)


# ------------------------------------------------------------------ response_text


def test_response_text_reads_every_real_shape():
    assert claude_code.response_text("Bash", None) == ""
    assert claude_code.response_text("Bash", "plain") == "plain"
    assert claude_code.response_text("mcp__docs__lookup", [
        {"type": "text", "text": "one"}, {"type": "image", "source": {}},
        {"type": "text", "text": "two"}]) == "one\n[image]\ntwo"
    assert claude_code.response_text("Agent", {"content": [_text("done")], "totalTokens": 3}) \
        == "done"


def test_response_text_bash_keeps_stderr_and_interrupts():
    assert claude_code.response_text("Bash", {"stdout": "a", "stderr": "", "interrupted": False}) \
        == "a"
    assert claude_code.response_text("Bash", {"stdout": "a", "stderr": "bad\n"}) == \
        "a\n[stderr]\nbad\n"
    assert claude_code.response_text("Bash", {"stdout": "", "stderr": "", "interrupted": True}) \
        == "\n[interrupted]"


def test_response_text_read_returns_the_file_content():
    response = {"type": "text", "file": {"filePath": "/a.py", "content": "print(1)\n",
                                         "numLines": 1, "startLine": 1, "totalLines": 1}}
    assert claude_code.response_text("Read", response) == "print(1)\n"


def test_response_text_drops_the_whole_file_from_edit_and_write():
    original = "ORIGINAL-FILE-SENTINEL\n" * 50
    patch = [{"oldStart": 1, "oldLines": 1, "newStart": 1, "newLines": 1, "lines": ["@@"]}]
    edit = {"filePath": "/a.py", "oldString": "x", "newString": "y", "originalFile": original,
            "replaceAll": False, "structuredPatch": patch, "userModified": False}
    text = claude_code.response_text("Edit", edit)
    assert json.loads(text) == {"filePath": "/a.py", "replaceAll": False, "userModified": False}
    assert "ORIGINAL-FILE-SENTINEL" not in text and "structuredPatch" not in text

    assert json.loads(claude_code.response_text("Write", {
        "filePath": "/a.py", "content": "body", "originalFile": original,
        "structuredPatch": patch, "userModified": True})) == {
        "filePath": "/a.py", "userModified": True}

    # Other tools keep their string fields: only Edit/Write repeats itself.
    assert json.loads(claude_code.response_text(
        "TodoWrite", {"newString": "y", "oldString": "x"})) == {"newString": "y", "oldString": "x"}


# ------------------------------------------------------------------ enrich


def test_enrich_adds_the_text_before_the_tool_call():
    payload = _payload("PostToolUse", tool_use_id="toolu_syn01_bash")
    enriched = claude_code.enrich("PostToolUse", payload)

    assert enriched is not payload and "_weftctx" not in payload
    assert enriched["_weftctx"] == {"assistant_text": "I will list the project files first."}
    assert enriched["tool_use_id"] == payload["tool_use_id"]


def test_enrich_gives_parallel_calls_only_the_text_before_the_first():
    first = _payload("PostToolUse", tool_use_id="toolu_syn02_read")
    second = _payload("PostToolUse", tool_use_id="toolu_syn03_search")

    assert claude_code.enrich("PostToolUse", first)["_weftctx"]["assistant_text"] == \
        "Let me read the entry point and search memory in parallel."
    assert claude_code.enrich("PostToolUse", second) is second


def test_enrich_finds_the_text_right_before_an_edit(tmp_path):
    path = _write(tmp_path, [
        _entry("m1", _text("first response"), _tool_use("t1")),
        _entry("m2", {"type": "thinking", "thinking": "hmm"}, _text("before the edit")),
        _entry("m2", _tool_use("t2")),
    ])
    payload = {"tool_name": "Edit", "tool_use_id": "t2", "transcript_path": path}
    assert claude_code.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == \
        "before the edit"


def test_enrich_joins_the_text_blocks_of_one_response(tmp_path):
    path = _write(tmp_path, [_entry("m1", _text("one"), _text("two"), _tool_use("t1"))])
    payload = {"tool_use_id": "t1", "transcript_path": path}
    assert claude_code.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == "one\n\ntwo"


@pytest.mark.parametrize("fields", [
    {"tool_use_id": "toolu_syn01_bash", "agent_id": "agent-syn-01"},  # a subagent event
    {"tool_use_id": "toolu_syn01_bash", "transcript_path": "/tmp/weftctx-missing.jsonl"},
    {"tool_use_id": "toolu_syn01_bash", "transcript_path": "/tmp"},
    {"transcript_path": str(TRANSCRIPT)},  # no tool_use_id
])
def test_enrich_leaves_payloads_it_cannot_improve(fields):
    payload = dict({"tool_name": "Bash"}, **fields)
    assert claude_code.enrich("PostToolUse", payload) is payload


def test_enrich_ignores_other_events_and_unknown_tool_uses():
    payload = _payload("Stop")
    assert claude_code.enrich("Stop", payload) is payload
    assert claude_code.enrich("PostToolUseFailure", payload) is payload

    missing = _payload("PostToolUseFailure", tool_use_id="toolu_syn06_fail")
    assert claude_code.enrich("PostToolUseFailure", missing) is missing


def test_enrich_skips_garbage_lines(tmp_path):
    path = tmp_path / "transcript.jsonl"
    path.write_bytes(b"\x00\x00 not json\n[1, 2]\n" + json.dumps(
        _entry("m1", _text("still found"), _tool_use("t1"))).encode("utf-8") + b"\n{broken")
    payload = {"tool_use_id": "t1", "transcript_path": str(path)}
    assert claude_code.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == "still found"


def test_enrich_reads_only_the_tail_of_a_big_transcript(tmp_path):
    filler = json.dumps({"type": "system", "padding": "x" * 400})
    big = tmp_path / "big.jsonl"
    with open(big, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(_entry("m1", _text("at the start"), _tool_use("t1"))) + "\n")
        for _ in range(48_000):  # ~20 MB after the tool_use: outside the window
            handle.write(filler + "\n")

    payload = {"tool_use_id": "t1", "transcript_path": str(big)}
    started = time.perf_counter()
    enriched = claude_code.enrich("PostToolUse", payload)
    elapsed = time.perf_counter() - started
    assert enriched is payload
    assert elapsed < 0.5


def test_enrich_is_fast_when_the_tool_use_is_in_the_tail(tmp_path):
    filler = json.dumps({"type": "system", "padding": "x" * 400})
    big = tmp_path / "big.jsonl"
    with open(big, "w", encoding="utf-8") as handle:
        for _ in range(48_000):
            handle.write(filler + "\n")
        handle.write(json.dumps(
            _entry("m1", _text("right before the call"), _tool_use("t1"))) + "\n")

    payload = {"tool_use_id": "t1", "transcript_path": str(big)}
    started = time.perf_counter()
    enriched = claude_code.enrich("PostToolUse", payload)
    elapsed = time.perf_counter() - started
    assert enriched["_weftctx"]["assistant_text"] == "right before the call"
    assert elapsed < 0.5


def test_enrich_skips_the_partial_first_line_of_the_window(tmp_path, monkeypatch):
    path = _write(tmp_path, [_entry("m0", _text("x" * 200)),
                             _entry("m1", _text("wanted"), _tool_use("t1"))])
    monkeypatch.setattr(claude_code, "TAIL_BYTES", os.path.getsize(path) // 2)

    payload = {"tool_use_id": "t1", "transcript_path": path}
    assert claude_code.enrich("PostToolUse", payload)["_weftctx"]["assistant_text"] == "wanted"


# ------------------------------------------------------------------ to_events


def test_to_events_session_start_carries_cwd_and_host_meta():
    events = claude_code.to_events("SessionStart", {
        "session_id": SESSION, "source": "resume", "cwd": CWD, "model": "m1",
        "agent_type": "Explore", "transcript_path": "/tmp/t.jsonl"})
    assert events == [{"kind": "session_start", "source": "resume", "cwd": CWD, "host_meta": {
        "host": "claude_code", "model": "m1", "agent_type": "Explore",
        "transcript_path": "/tmp/t.jsonl"}}]

    assert claude_code.to_events("SessionStart", {"cwd": ""}) == [
        {"kind": "session_start", "source": "startup", "host_meta": {"host": "claude_code"}}]


def test_to_events_prompt_tool_and_error():
    assert claude_code.to_events("UserPromptSubmit", {"prompt": "hi", "cwd": CWD}) == [
        {"kind": "user_message", "text": "hi", "cwd": CWD}]
    assert claude_code.to_events("UserPromptSubmit", {}) == [{"kind": "user_message", "text": ""}]

    payload = {"tool_name": "Bash", "tool_use_id": "t1", "tool_input": {"command": "ls"},
               "tool_response": {"stdout": "a", "stderr": "b"},
               "_weftctx": {"assistant_text": "looking"}}
    assert claude_code.to_events("PostToolUse", payload) == [
        {"kind": "assistant_message", "text": "looking", "from_transcript": True},
        {"kind": "tool", "tool_use_id": "t1", "name": "Bash", "input": {"command": "ls"},
         "output": "a\n[stderr]\nb", "error": False}]

    failure = {"tool_name": "Bash", "tool_use_id": "t2", "tool_input": {"command": "x"},
               "error": "boom", "is_interrupt": True}
    assert claude_code.to_events("PostToolUseFailure", failure) == [
        {"kind": "tool", "tool_use_id": "t2", "name": "Bash", "input": {"command": "x"},
         "output": "boom [interrupted]", "error": True}]


def test_to_events_stop_compaction_and_end():
    assert claude_code.to_events("Stop", {"last_assistant_message": "done"}) == [
        {"kind": "assistant_message", "text": "done"}]
    assert claude_code.to_events("Stop", {"last_assistant_message": ""}) == []
    assert claude_code.to_events("Stop", {}) == []
    assert claude_code.to_events("SubagentStop", {
        "last_assistant_message": "found it", "agent_id": "a1", "cwd": CWD}) == [
        {"kind": "assistant_message", "text": "found it", "cwd": CWD, "subagent": True}]

    assert claude_code.to_events("PreCompact", {"trigger": "auto"}) == [
        {"kind": "compaction", "phase": "pre", "trigger": "auto"}]
    assert claude_code.to_events("PostCompact", {
        "trigger": "auto", "compact_summary": "we did things"}) == [
        {"kind": "compaction", "phase": "post", "trigger": "auto", "summary": "we did things"}]
    assert claude_code.to_events("PostCompact", {"trigger": "manual"}) == [
        {"kind": "compaction", "phase": "post", "trigger": "manual"}]

    assert claude_code.to_events("SessionEnd", {"reason": "prompt_input_exit"}) == [
        {"kind": "session_end", "reason": "prompt_input_exit"}]
    assert claude_code.to_events("SessionEnd", {}) == [{"kind": "session_end", "reason": None}]
    assert claude_code.to_events("PostToolUse2", {"cwd": CWD}) == []


def test_subagent_events_are_flagged_by_agent_id():
    payload = _payload("PostToolUse", tool_use_id="toolu_syn07_sub")
    events = claude_code.to_events("PostToolUse", payload)
    assert [event["kind"] for event in events] == ["tool"]
    assert events[0]["subagent"] is True and events[0]["cwd"] == CWD

    assert claude_code.to_events("PostToolUse", {"agent_id": "", "cwd": CWD}) == [
        {"kind": "tool", "tool_use_id": None, "name": None, "input": None, "output": "",
         "error": False, "cwd": CWD}]


def test_session_id_and_flush_events():
    assert claude_code.session_id({"session_id": SESSION}) == SESSION
    assert claude_code.session_id({"session_id": ""}) is None
    assert claude_code.session_id({"session_id": 5}) is None
    assert claude_code.session_id({}) is None
    assert claude_code.FLUSH_EVENTS == {"Stop", "PreCompact", "SessionEnd"}


# ------------------------------------------------------------------ hook command


def test_cli_hook_subprocess_enriches_the_queued_payload(tmp_path):
    home = tmp_path / "home"
    payload = _payload("PostToolUse", tool_use_id="toolu_syn01_bash")
    result = _run_cli(["hook", "claude_code", "PostToolUse"], home, json.dumps(payload))
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""

    lines = (home / "inbox" / "claude_code" / f"{SESSION}.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert len(lines) == 1
    envelope = json.loads(lines[0])
    assert envelope["agent"] == "claude_code" and envelope["event"] == "PostToolUse"
    assert envelope["payload"]["_weftctx"] == {
        "assistant_text": "I will list the project files first."}
    assert not (home / "logs").exists()


def test_hook_main_keeps_the_payload_when_enrich_fails(tmp_path, monkeypatch):
    def broken(event, payload):
        raise RuntimeError("transcript on fire")

    monkeypatch.setattr(claude_code, "enrich", broken)
    payload = {"session_id": SESSION, "tool_use_id": "t1", "transcript_path": "/tmp/x.jsonl"}
    assert inbox.hook_main("claude_code", "PostToolUse", json.dumps(payload), str(tmp_path)) == 0

    lines = (tmp_path / "inbox" / "claude_code" / f"{SESSION}.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert json.loads(lines[0])["payload"] == payload
    logged = (tmp_path / "logs" / "hooks.log").read_text(encoding="utf-8")
    assert "enrich failed" in logged and "transcript on fire" in logged
