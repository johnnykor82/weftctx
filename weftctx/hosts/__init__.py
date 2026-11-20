"""What each agent's hook payloads look like.

A hook appends the host's payload to the inbox as it came (``weftctx.inbox``);
the worker later turns each envelope into canonical events with the module of
the agent that produced it. Each module registered in ``HOSTS`` provides:

  FLUSH_EVENTS: set of host event names after which the worker should run
      (end of turn, before compaction, session end);
  session_id(payload) -> Optional[str]: the host's session id;
  to_events(event, payload) -> list[dict]: canonical events for one envelope.

A host module MAY also provide:

  enrich(event, payload) -> payload: called by the hook (``weftctx.inbox``)
      before the envelope is queued, for the payloads that carry answers the
      transcript file holds better. It runs inside the agent's hook, so it must
      be stdlib-only, work within a bounded time and never raise: any error and
      the original payload is queued as it came.
  brief_request(event, payload) -> Optional[str]: the ``SessionStart`` source
      when this event should print a session brief (``weftctx.brief``), else
      None. The event name is the host's own: ``SessionStart`` for
      claude_code/codex, ``session_start`` for dummy.
  brief_output(event, text) -> str: what the hook writes to stdout for that
      event. Both Claude Code and Codex read ``hookSpecificOutput``.
  pre_tool_output(event, payload) -> Optional[str]: the ``PreToolUse`` answer
      for our own MCP tools (``mcp__weftctx__*``): ``permissionDecision:
      "allow"`` plus ``updatedInput`` carrying the hidden ``_session`` and
      ``_cwd`` the server needs. When it returns text, the hook prints it and
      queues nothing.

Canonical events (every one may also carry ``"cwd"`` and ``"subagent": True``):

  {"kind": "session_start", "source": "startup"|"resume"|"clear"|"compact",
   "host_meta": dict|None}
  {"kind": "user_message", "text": str}
  {"kind": "tool", "tool_use_id": str, "name": str, "input": <JSON value>,
   "output": str, "error": bool}
  {"kind": "assistant_message", "text": str, "from_transcript": True?}
  {"kind": "compaction", "phase": "pre"|"post", "trigger": str|None,
   "summary": str?}
  {"kind": "session_end", "reason": str|None}
  {"kind": "plan_update", "plan": <JSON value>}

``plan`` is the update an agent's own task tool implies — ``{"op": "replace" |
"add" | "update", ...}``; ``weftctx.plan`` reduces the updates of one session
into the plan it keeps and takes the session goal from that plan.

Optional fields: ``"from_transcript": True`` marks text the hook copied out of
the host's transcript file rather than the event itself (dropped when
``capture_transcript_text`` is false); ``"summary"`` carries the summary the
host produced while compacting.
"""
from __future__ import annotations

import importlib
from types import ModuleType
from typing import Optional

HOSTS = {"dummy": "weftctx.hosts.dummy",
         "claude_code": "weftctx.hosts.claude_code",
         "codex": "weftctx.hosts.codex"}


def get(agent: str) -> Optional[ModuleType]:
    """The host module for ``agent``, imported on first use; None when unknown."""
    module = HOSTS.get(agent)
    return importlib.import_module(module) if module else None
