"""Claude Code host: its hook payloads as canonical events.

The hook events are Claude Code's own names (``SessionStart``,
``UserPromptSubmit``, ``PostToolUse``, ...; configured with
``weftctx hook claude_code <HookEventName>``), checked against Claude Code
2.1.150. Two things only this host needs:

  * ``response_text`` flattens the shapes ``tool_response`` really takes
    (Bash, Read, Edit/Write, MCP content blocks, the Agent launcher);
  * ``enrich`` runs INSIDE the hook and copies the assistant text that
    precedes a tool call out of the transcript file. The file is written
    asynchronously, so the text is frozen into the queue here: a later worker
    (or a restarted one) rebuilds the same conversation from the queue alone.

A subagent event is recognized by ``agent_id``: Claude Code sets it only when
the hook fires inside a subagent.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

FLUSH_EVENTS = {"Stop", "PreCompact", "SessionEnd"}

# The transcript is scanned by the hook, so only its tail is read: the text
# before a tool call is always near the moment the tool was called.
TAIL_BYTES = 2 * 1024 * 1024

_DROPPED_KEYS = {"originalFile", "structuredPatch"}
# The edit itself is already in tool_input; these repeat it or the whole file.
_EDIT_KEYS = {"oldString", "newString", "content"}
_EDIT_TOOLS = {"Edit", "MultiEdit", "Write"}


def session_id(payload: Dict[str, Any]) -> Optional[str]:
    value = payload.get("session_id")
    return value if isinstance(value, str) and value else None


def brief_request(event: str, payload: Dict[str, Any]) -> Optional[str]:
    """The brief source for ``SessionStart``; None for every other event."""
    if event != "SessionStart":
        return None
    return payload.get("source") or "startup"


def brief_output(event: str, text: str) -> str:
    """The hook's stdout line: the same shape Codex reads."""
    return json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}},
                      ensure_ascii=False)


def pre_tool_output(event: str, payload: Dict[str, Any]) -> Optional[str]:
    """Let a call of our own tools carry the session and folder to the server.

    ``PreToolUse`` may replace the tool arguments; the server strips the two
    hidden fields before anything else sees them (§10.3). Nothing is queued
    for these events (§7.1).
    """
    if event != "PreToolUse":
        return None
    name = payload.get("tool_name")
    tool_input = payload.get("tool_input")
    if not isinstance(name, str) or not name.startswith("mcp__weftctx__"):
        return None
    if not isinstance(tool_input, dict):
        return None
    updated = dict(tool_input)
    session = session_id(payload)
    if session:
        updated["_session"] = session
    cwd = payload.get("cwd")
    if isinstance(cwd, str) and cwd:
        updated["_cwd"] = cwd
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                             "permissionDecision": "allow",
                                             "updatedInput": updated}}, ensure_ascii=False)


# ------------------------------------------------------------------ tool output


def _compact(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    except Exception:
        return str(value)


def _blocks_text(blocks: List[Any]) -> str:
    parts = []
    for block in blocks:
        if isinstance(block, dict):
            kind = block.get("type")
            parts.append(str(block.get("text") or "") if kind == "text" else f"[{kind}]")
        else:
            parts.append(str(block))
    return "\n".join(parts)


def _dict_text(tool_name: Any, response: Dict[str, Any]) -> str:
    content = response.get("content")
    if isinstance(content, list):
        return _blocks_text(content)
    if "stdout" in response or "stderr" in response:
        out = str(response.get("stdout") or "")
        stderr = response.get("stderr")
        if stderr:
            out += "\n[stderr]\n" + str(stderr)
        if response.get("interrupted"):
            out += "\n[interrupted]"
        return out
    file = response.get("file")
    if isinstance(file, dict) and "content" in file:
        return str(file.get("content") or "")
    dropped = _DROPPED_KEYS | (_EDIT_KEYS if tool_name in _EDIT_TOOLS else set())
    return _compact({key: value for key, value in response.items() if key not in dropped})


def response_text(tool_name: Any, response: Any) -> str:
    """The part of ``tool_response`` a human (or a search) would want to read."""
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    if isinstance(response, list):
        return _blocks_text(response)
    if isinstance(response, dict):
        return _dict_text(tool_name, response)
    return _compact(response)


# ------------------------------------------------------------------ enrich


def _entry(raw: bytes) -> Optional[Dict[str, Any]]:
    try:
        value = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        return None
    return value if isinstance(value, dict) else None


def _tail_lines(path: str) -> List[bytes]:
    with open(path, "rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        start = max(0, size - TAIL_BYTES)
        handle.seek(start)
        data = handle.read()
    lines = data.split(b"\n")
    return lines[1:] if start > 0 else lines  # the first line is cut by the window


def _response(entry: Optional[Dict[str, Any]]):
    """``(message, content blocks)`` of an assistant entry; None for anything else."""
    if not entry or entry.get("type") != "assistant":
        return None
    message = entry.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), list):
        return None
    return message, message["content"]


def _tool_use_at(blocks: List[Any], tool_use_id: str) -> Optional[int]:
    for position, block in enumerate(blocks):
        if isinstance(block, dict) and block.get("type") == "tool_use" \
                and block.get("id") == tool_use_id:
            return position
    return None


def _texts_before(lines: List[bytes], index: int, tool_use_id: str) -> Optional[str]:
    """Text of the model response ending in this tool_use, before the previous one."""
    entry = _entry(lines[index])
    response = _response(entry)
    if response is None:
        return None
    message, blocks = response
    position = _tool_use_at(blocks, tool_use_id)
    if position is None:
        return None
    texts: List[str] = []

    def take(candidates: List[Any]) -> bool:
        for block in reversed(candidates):
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                return True  # a parallel call: its own text stops here
            if block.get("type") == "text":
                texts.append(str(block.get("text") or ""))
        return False

    def joined() -> Optional[str]:
        return "\n\n".join(t for t in reversed(texts) if t) or None

    if take(blocks[:position]):
        return joined()
    message_id = message.get("id")
    if not isinstance(message_id, str) or not message_id:
        return joined()
    for earlier in range(index - 1, -1, -1):
        other = _response(_entry(lines[earlier]))
        if other is None:
            continue  # other entry types sit between the model's own lines
        other_message, other_blocks = other
        if other_message.get("id") != message_id:
            break  # an earlier model response, not this one
        if take(other_blocks):
            break
    return joined()


def _assistant_text(path: str, tool_use_id: str) -> Optional[str]:
    needle = tool_use_id.encode("utf-8", errors="replace")
    lines = _tail_lines(path)
    for index in range(len(lines) - 1, -1, -1):
        if needle in lines[index]:
            found = _texts_before(lines, index, tool_use_id)
            if found:
                return found
    return None


def enrich(event: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add the assistant text before this tool call; never raises, bounded in time."""
    try:
        if event not in ("PostToolUse", "PostToolUseFailure"):
            return payload
        if payload.get("agent_id"):
            return payload  # a subagent's transcript is another file
        tool_use_id = payload.get("tool_use_id")
        path = payload.get("transcript_path")
        if not isinstance(tool_use_id, str) or not tool_use_id:
            return payload
        if not isinstance(path, str) or not path:
            return payload
        text = _assistant_text(path, tool_use_id)
        if not text:
            return payload
        enriched = dict(payload)
        enriched["_weftctx"] = {"assistant_text": text}
        return enriched
    except Exception:
        return payload


# ------------------------------------------------------------------ plan


def _plan_id(value: Any) -> Optional[str]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    return value.strip() if isinstance(value, str) and value.strip() else None


def _todo_update(tool_input: Any) -> Optional[Dict[str, Any]]:
    """``TodoWrite`` keeps the whole plan in one call."""
    todos = tool_input.get("todos") if isinstance(tool_input, dict) else None
    if not isinstance(todos, list):
        return None
    items = []
    for todo in todos:
        text = todo.get("content") if isinstance(todo, dict) else None
        if isinstance(text, str) and text.strip():
            items.append({"id": None, "text": text.strip(), "status": todo.get("status")})
    return {"op": "replace", "title": None, "items": items}


def _task_created(tool_input: Any, tool_response: Any) -> Optional[Dict[str, Any]]:
    """``TaskCreate`` adds one task; its id comes back in the response."""
    subject = tool_input.get("subject") if isinstance(tool_input, dict) else None
    if not isinstance(subject, str) or not subject.strip():
        return None
    task = tool_response.get("task") if isinstance(tool_response, dict) else None
    task_id = _plan_id(task.get("id")) if isinstance(task, dict) else None
    return {"op": "add", "items": [{"id": task_id, "text": subject.strip(),
                                    "status": "pending"}]}


def _task_updated(tool_input: Any, tool_response: Any) -> Optional[Dict[str, Any]]:
    """``TaskUpdate`` changes one task by id; a failed call changes nothing."""
    if not isinstance(tool_input, dict) or not isinstance(tool_response, dict):
        return None
    if tool_response.get("success") is False:
        return None
    task_id = _plan_id(tool_input.get("taskId"))
    if task_id is None:
        return None
    subject = tool_input.get("subject")
    text = subject.strip() if isinstance(subject, str) and subject.strip() else None
    status = tool_input.get("status")
    status = status.strip() if isinstance(status, str) and status.strip() else None
    if text is None and status is None:
        return None
    return {"op": "update", "items": [{"id": task_id, "text": text, "status": status}]}


def _plan_event(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The plan update a task-tool call implies, if any."""
    name = payload.get("tool_name")
    if name == "TodoWrite":
        update = _todo_update(payload.get("tool_input"))
    elif name == "TaskCreate":
        update = _task_created(payload.get("tool_input"), payload.get("tool_response"))
    elif name == "TaskUpdate":
        update = _task_updated(payload.get("tool_input"), payload.get("tool_response"))
    else:
        return None
    return {"kind": "plan_update", "plan": update} if update is not None else None


# ------------------------------------------------------------------ events


def _host_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"host": "claude_code"}
    for key in ("model", "agent_type", "transcript_path"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            meta[key] = value
    return meta


def _message(text: Any) -> List[Dict[str, Any]]:
    return [{"kind": "assistant_message", "text": text}] if text else []


def _tool_events(event: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    extra = payload.get("_weftctx")
    text = extra.get("assistant_text") if isinstance(extra, dict) else None
    if isinstance(text, str) and text:
        out.append({"kind": "assistant_message", "text": text, "from_transcript": True})
    if event == "PostToolUse":
        output = response_text(payload.get("tool_name"), payload.get("tool_response"))
        error = False
    else:
        output = str(payload.get("error") or "")
        if payload.get("is_interrupt"):
            output += " [interrupted]"
        error = True
    out.append({"kind": "tool", "tool_use_id": payload.get("tool_use_id"),
                "name": payload.get("tool_name"), "input": payload.get("tool_input"),
                "output": output, "error": error})
    if event == "PostToolUse":
        plan_event = _plan_event(payload)
        if plan_event is not None:
            out.append(plan_event)
    return out


def to_events(event: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if event == "SessionStart":
        out = [{"kind": "session_start", "source": payload.get("source") or "startup",
                "host_meta": _host_meta(payload)}]
    elif event == "UserPromptSubmit":
        out = [{"kind": "user_message", "text": payload.get("prompt") or ""}]
    elif event in ("PostToolUse", "PostToolUseFailure"):
        out = _tool_events(event, payload)
    elif event in ("Stop", "SubagentStop"):
        out = _message(payload.get("last_assistant_message"))
    elif event == "PreCompact":
        out = [{"kind": "compaction", "phase": "pre", "trigger": payload.get("trigger")}]
    elif event == "PostCompact":
        marker = {"kind": "compaction", "phase": "post", "trigger": payload.get("trigger")}
        summary = payload.get("compact_summary")
        if isinstance(summary, str) and summary:
            marker["summary"] = summary
        out = [marker]
    elif event == "SessionEnd":
        out = [{"kind": "session_end", "reason": payload.get("reason")}]
    else:
        return []

    cwd = payload.get("cwd")
    subagent = payload.get("agent_id")
    for item in out:
        if isinstance(cwd, str) and cwd:
            item["cwd"] = cwd
        if isinstance(subagent, str) and subagent:
            item["subagent"] = True
    return out
