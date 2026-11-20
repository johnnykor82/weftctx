"""Dummy host: its hook payloads are already close to canonical events.

Used by the tests and by `weftctx hook dummy <event>`; the real hosts
(claude_code, codex) arrive with their own payload formats.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

FLUSH_EVENTS = {"stop", "pre_compact", "session_end"}


def session_id(payload: Dict[str, Any]) -> Optional[str]:
    value = payload.get("session_id")
    return value if isinstance(value, str) and value else None


def brief_request(event: str, payload: Dict[str, Any]) -> Optional[str]:
    """The brief source for a ``session_start`` event; None for anything else."""
    if event != "session_start":
        return None
    return payload.get("source") or "startup"


def brief_output(event: str, text: str) -> str:
    """The hook's stdout line: the same shape both real hosts read."""
    return json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}},
                      ensure_ascii=False)


def to_events(event: str, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    if event == "session_start":
        out = [{"kind": "session_start",
                "source": payload.get("source") or "startup",
                "host_meta": payload.get("host_meta")}]
    elif event == "user_message":
        out = [{"kind": "user_message", "text": payload.get("text") or ""}]
    elif event == "tool":
        output = payload.get("output")
        out = [{"kind": "tool",
                "tool_use_id": payload.get("tool_use_id"),
                "name": payload.get("name"),
                "input": payload.get("input"),
                "output": "" if output is None else str(output),
                "error": bool(payload.get("error"))}]
    elif event == "stop":
        out = [{"kind": "assistant_message", "text": payload["text"]}] if payload.get("text") else []
    elif event in ("pre_compact", "post_compact"):
        out = [{"kind": "compaction",
                "phase": "pre" if event == "pre_compact" else "post",
                "trigger": payload.get("trigger")}]
    elif event == "session_end":
        out = [{"kind": "session_end", "reason": payload.get("reason")}]
    elif event == "plan_update":
        out = [{"kind": "plan_update", "plan": payload.get("plan")}]
    else:
        return []

    cwd = payload.get("cwd")
    for item in out:
        if isinstance(cwd, str) and cwd:
            item["cwd"] = cwd
        if payload.get("subagent"):
            item["subagent"] = True
    return out
