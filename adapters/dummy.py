"""Dummy host adapter: drives the WeftCtx core with recorded chats, no Hermes involved.

It is the second adapter that proves the core is host-independent (ТЗ §5.3):
the conformance suite (tests/conformance/) runs the same scenarios through
this host and through the Hermes adapter.

A host's duties, as WeftCore expects them:
  * on_session_start(session_id) once per conversation;
  * before every model call: select_context(request, conversation_messages=…,
    incoming_message=…, budget_tokens=…) and send the returned list, or its own
    request when the result is None;
  * after the turn: on_turn_complete(transcript) (or ingest_turn);
  * after every model call: update_from_response(usage).
"""
from __future__ import annotations

import copy
import json
from typing import Any, Callable, Dict, List, Optional


def api_call_boundaries(messages: List[Dict[str, Any]]) -> List[int]:
    """Prefix lengths at which a host calls the model: after a user message or a tool
    result that is followed by an assistant reply (or ends the transcript)."""
    cuts = []
    for i, msg in enumerate(messages):
        if msg.get("role") in ("user", "tool"):
            nxt = messages[i + 1]["role"] if i + 1 < len(messages) else None
            if nxt in (None, "assistant"):
                cuts.append(i + 1)
    return cuts


class DummyHost:
    """Replays a transcript through an engine the way a chat host would."""

    def __init__(self, engine: Any, *, system_prompt: str = "You are a helpful assistant.",
                 context_window: int = 40_000,
                 usage_for: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None):
        self.engine = engine
        self.system = {"role": "system", "content": system_prompt}
        self.context_window = context_window
        self.usage_for = usage_for
        self.sent: List[List[Dict[str, Any]]] = []
        engine.update_model("dummy", context_window)

    def start(self, session_id: str) -> None:
        self.engine.on_session_start(session_id)

    def call(self, history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """One model call with ``history`` (no system message); returns what would be sent."""
        request = [self.system] + copy.deepcopy(history)
        incoming = history[-1] if history and history[-1].get("role") == "user" else None
        selected = self.engine.select_context(
            request, conversation_messages=copy.deepcopy(history),
            incoming_message=copy.deepcopy(incoming), budget_tokens=self.context_window)
        sent = selected if selected is not None else request
        self.sent.append(sent)
        if self.usage_for is not None:
            self.engine.update_from_response(self.usage_for(sent))
        return sent

    def replay(self, transcript: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Feed a whole transcript: a model call at every boundary, turn completion before
        every new user message and at the end."""
        sent, last = [], None
        for cut in api_call_boundaries(transcript):
            history = transcript[:cut]
            if last is not None and history[-1].get("role") == "user":
                self.engine.on_turn_complete(copy.deepcopy(history[:-1]), usage=None)
            sent.append(self.call(history))
            last = cut
        self.engine.on_turn_complete(copy.deepcopy(transcript), usage=None)
        return sent

    def ask(self, transcript: List[Dict[str, Any]], question: str) -> List[Dict[str, Any]]:
        """Send a new user question after ``transcript``; returns the prompt the model gets."""
        return self.call(list(transcript) + [{"role": "user", "content": question}])


class DummyHookHost:
    """Plays host events through the real hook entry point, then lets a worker record them."""

    def __init__(self, home: Any, worker: Any):
        self.home = str(home)
        self.worker = worker

    def send(self, event: str, payload: Dict[str, Any]) -> int:
        from weftctx import inbox

        return inbox.hook_main("dummy", event, json.dumps(payload), self.home)

    def process(self) -> Dict[str, Any]:
        return self.worker.run_once()

    def play(self, events: List[tuple]) -> Dict[str, Any]:
        for event, payload in events:
            self.send(event, payload)
        return self.process()
