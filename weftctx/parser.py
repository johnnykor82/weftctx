import json
import uuid
from typing import List, Dict, Any

def _arguments(raw):
    """Parsed tool arguments; unreadable JSON is kept as text, never raised.

    One bad line must not stop a whole session from being recorded.
    """
    try:
        return json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {"raw": str(raw)[:2000]}


def parse_message_to_event(msg: Dict[str, Any], session_id: str, segment_id: str) -> List[Dict[str, Any]]:
    """
    Converts a single message dict (OpenAI format) into one or more events for the store.
    Returns a list because one message (e.g. assistant with tool_calls) can generate multiple events.
    """
    events = []
    role = msg.get("role")
    content = msg.get("content", "")
    
    # Calculate a rough token estimate (chars / 4)
    token_estimate = len(str(content)) // 4 if content else 0

    if role == "user":
        events.append({
            "id": str(uuid.uuid4()),
            "session_id": session_id,
            "segment_id": segment_id,
            "type": "user_message",
            "role": "user",
            "content": content,
            "tool_name": None,
            "tool_input": None,
            "token_estimate": token_estimate
        })
    
    elif role == "assistant":
        # Check for tool calls
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            for tc in tool_calls:
                # Event for the tool call itself
                events.append({
                    "id": str(uuid.uuid4()),
                    "session_id": session_id,
                    "segment_id": segment_id,
                    "type": "tool_call",
                    "role": "assistant",
                    "content": json.dumps(tc.get("function", {})), # Store function details
                    "tool_name": tc.get("function", {}).get("name"),
                    "tool_input": _arguments(tc.get("function", {}).get("arguments", "{}")),
                    "tool_call_id": tc.get("id"),
                    # Estimate from the stored call itself: the assistant
                    # content is usually empty for tool calls (was 0 for ~36%
                    # of tool_call events, #18).
                    "token_estimate": len(json.dumps(tc.get("function", {}))) // 4,
                })
        # Keep existing tool-call subindices stable for deterministic replay IDs.
        # Mixed assistant responses also carry independently useful text.
        if not tool_calls or content:
            # Regular assistant message
            events.append({
                "id": str(uuid.uuid4()),
                "session_id": session_id,
                "segment_id": segment_id,
                "type": "assistant_message",
                "role": "assistant",
                "content": content,
                "tool_name": None,
                "tool_input": None,
                "token_estimate": token_estimate
            })
            
    elif role == "tool":
        # Tool output
        events.append({
            "id": str(uuid.uuid4()),
            "session_id": session_id,
            "segment_id": segment_id,
            "type": "tool_output",
            "role": "tool",
            "content": content,
            "tool_name": msg.get("name"), # Tool name might be in 'name' or derived from context
            "tool_input": None,
            "tool_call_id": msg.get("tool_call_id"),
            "token_estimate": token_estimate
        })

    return events
