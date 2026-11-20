"""Codex host: its hook payloads as canonical events.

Codex 0.167 fires the same hook event names as Claude Code (``weftctx hook
codex <HookEventName>``), so the mapping is nearly the same. Three things only
this host needs:

  * ``SessionEnd`` fires at the end of every ``codex exec`` run while
    ``codex exec resume`` continues the same thread: ``session_end`` means
    "paused", and the next ``SessionStart`` says ``source: "resume"``;
  * the assistant's intermediate text ("commentary") never reaches the hook,
    so ``enrich`` copies it out of the rollout file: the turn's
    ``item_completed`` items name the tool item whose ``id`` equals the hook's
    ``tool_use_id``, and the commentary written before it is the text that
    introduced the call;
  * ``tool_response`` is a string for shell commands and ``{"content": [...]}``
    for MCP tools, both of which Claude Code's ``response_text`` already reads.

A subagent event is recognized by ``agent_id``, the same field as Claude Code
(Codex does not send it today).
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from .claude_code import pre_tool_output, response_text

FLUSH_EVENTS = {"Stop", "PreCompact", "SessionEnd"}

# The rollout is scanned by the hook, so only its tail is read: the text
# before a tool call is always near the moment the tool was called.
TAIL_BYTES = 2 * 1024 * 1024

# Items that say nothing about the calls around them: a message is the text
# itself, a compaction marker is not a tool the model called.
_NOT_TOOL_ITEMS = {"AgentMessage", "UserMessage", "Reasoning", "ContextCompaction"}
_TEXT_BLOCKS = {"Text", "text"}


def session_id(payload: Dict[str, Any]) -> Optional[str]:
    value = payload.get("session_id")
    return value if isinstance(value, str) and value else None


def brief_request(event: str, payload: Dict[str, Any]) -> Optional[str]:
    """The brief source for ``SessionStart``; None for every other event."""
    if event != "SessionStart":
        return None
    return payload.get("source") or "startup"


def brief_output(event: str, text: str) -> str:
    """The hook's stdout line: the same shape Claude Code reads."""
    return json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}},
                      ensure_ascii=False)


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


def _turn_items(path: str, turn_id: Optional[str]) -> List[Dict[str, Any]]:
    """The completed items of this turn, in the order the rollout wrote them."""
    items: List[Dict[str, Any]] = []
    for raw in _tail_lines(path):
        if b"item_completed" not in raw:
            continue  # most rollout lines are other records; skip them unparsed
        entry = _entry(raw)
        if not entry or entry.get("type") != "event_msg":
            continue
        payload = entry.get("payload")
        if not isinstance(payload, dict) or payload.get("type") != "item_completed":
            continue
        if turn_id and payload.get("turn_id") != turn_id:
            continue
        item = payload.get("item")
        if isinstance(item, dict):
            items.append(item)
    return items


def _message_text(item: Dict[str, Any]) -> str:
    content = item.get("content")
    if not isinstance(content, list):
        return ""
    return "\n".join(str(block.get("text") or "") for block in content
                     if isinstance(block, dict) and block.get("type") in _TEXT_BLOCKS)


def _is_tool(item: Dict[str, Any]) -> bool:
    return item.get("type") not in _NOT_TOOL_ITEMS


def _commentary(items: List[Dict[str, Any]], tool_use_id: str) -> Optional[str]:
    """The commentary between the tool call and the previous tool item of the turn.

    A call the rollout has not recorded yet gets the commentary after the
    last tool item instead: that text is what introduced the pending call.
    """
    target = next((position for position, item in enumerate(items)
                   if item.get("id") == tool_use_id), None)
    stop = len(items) if target is None else target
    previous = next((position for position in range(stop - 1, -1, -1)
                     if _is_tool(items[position])), -1)
    selected = items[previous + 1:stop]
    texts = [_message_text(item) for item in selected
             if item.get("type") == "AgentMessage" and item.get("phase") == "commentary"]
    return "\n\n".join(text for text in texts if text) or None


def _assistant_text(path: str, turn_id: Optional[str], tool_use_id: str) -> Optional[str]:
    return _commentary(_turn_items(path, turn_id), tool_use_id)


def enrich(event: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Add the commentary before this tool call; never raises, bounded in time."""
    try:
        if event not in ("PostToolUse", "PostToolUseFailure"):
            return payload
        tool_use_id = payload.get("tool_use_id")
        path = payload.get("transcript_path")
        if not isinstance(tool_use_id, str) or not tool_use_id:
            return payload
        if not isinstance(path, str) or not path:
            return payload
        turn_id = payload.get("turn_id")
        text = _assistant_text(path, turn_id if isinstance(turn_id, str) else None,
                               tool_use_id)
        if not text:
            return payload
        enriched = dict(payload)
        enriched["_weftctx"] = {"assistant_text": text}
        return enriched
    except Exception:
        return payload


# ------------------------------------------------------------------ plan


def _plan_update(tool_input: Any) -> Optional[Dict[str, Any]]:
    """``update_plan`` keeps the whole plan in one call; ``tool_input`` may be a
    JSON string rather than an object."""
    data = tool_input
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            return None
    if not isinstance(data, dict):
        return None
    steps = data.get("plan")
    if not isinstance(steps, list):
        return None
    items = []
    for step in steps:
        text = step.get("step") if isinstance(step, dict) else None
        if isinstance(text, str) and text.strip():
            items.append({"id": None, "text": text.strip(), "status": step.get("status")})
    explanation = data.get("explanation")
    title = explanation.strip() if isinstance(explanation, str) and explanation.strip() else None
    return {"op": "replace", "title": title, "items": items}


def _plan_event(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The plan update an ``update_plan`` call implies, if any."""
    if payload.get("tool_name") != "update_plan":
        return None
    update = _plan_update(payload.get("tool_input"))
    return {"kind": "plan_update", "plan": update} if update is not None else None


# ------------------------------------------------------------------ events


def _host_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"host": "codex"}
    for key in ("model", "transcript_path"):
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
    elif event == "Stop":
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
