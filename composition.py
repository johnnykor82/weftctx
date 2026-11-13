"""Prompt composition and cache-usage accounting (host-agnostic, pure functions).

Answers three questions from a single trace record: what went into the prompt
(per zone, from the *final* messages), which part changed between calls
(per-zone sha256), and how much the provider served from cache (usage fields).
"""
import hashlib
import json
from typing import Any, Callable, Dict, List, Optional

# Blocks mneme appends to the system message; order-independent detection.
SYSTEM_BLOCK_HEADERS = (
    "[MEMORY ACCESS]",
    "[MEMORY STATS]",
    "[GOAL TRAIL]",
    "[EXECUTION STATE]",
    "[CHECKPOINT]",
    "[CROSS-SESSION CANDIDATES]",
)
MEMORY_BLOCK_HEADERS = ("[RETRIEVED CONTEXT]",)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def canonical_message(message: Dict[str, Any]) -> str:
    """Stable serialization used for hashing and divergence (sorted keys, no ASCII escaping)."""
    return json.dumps(message, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def split_system_blocks(content: str) -> Dict[str, str]:
    """Split a system message into the host part and mneme blocks.

    Blocks are separated by blank lines and start with a known header; the host
    part is everything before the first mneme block.
    """
    parts = content.split("\n\n")
    blocks: Dict[str, str] = {"host": ""}
    current = "host"
    for part in parts:
        header = next((h for h in SYSTEM_BLOCK_HEADERS if part.startswith(h)), None)
        if header:
            current = header.strip("[]").lower().replace(" ", "_").replace("-", "_")
            blocks[current] = part
        else:
            blocks[current] = (blocks[current] + "\n\n" + part) if blocks[current] else part
    return blocks


def _content_text(message: Dict[str, Any]) -> str:
    content = message.get("content", "")
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def compose(messages: List[Dict[str, Any]], count_tokens: Callable[[Dict[str, Any]], int],
            text_tokens: Callable[[str], int]) -> Dict[str, Any]:
    """Per-zone token counts and hashes of the messages actually sent.

    Zones: system (split into host + mneme blocks), memory (synthetic
    [RETRIEVED CONTEXT] messages), tail (all other history), current (last
    message). Hashes let two adjacent calls be compared without storing bytes.
    """
    zones = {"system": 0, "memory": 0, "tail": 0, "current": 0}
    system_blocks: Dict[str, int] = {}
    hashes: Dict[str, str] = {}
    if not messages:
        return {"zones": zones, "system_blocks": system_blocks, "hashes": hashes, "messages": 0}

    body = list(messages)
    if body[0].get("role") == "system":
        system = body.pop(0)
        zones["system"] = count_tokens(system)
        text = _content_text(system)
        hashes["system"] = _sha(text)
        for name, block in split_system_blocks(text).items():
            system_blocks[name] = text_tokens(block)
            hashes[f"system.{name}"] = _sha(block)

    current = body.pop() if body else None
    first_tail_hashed = False
    for message in body:
        text = _content_text(message)
        if message.get("role") == "user" and text.startswith(MEMORY_BLOCK_HEADERS):
            zones["memory"] += count_tokens(message)
            hashes.setdefault("memory", _sha(text))
            continue
        zones["tail"] += count_tokens(message)
        if not first_tail_hashed:
            hashes["tail.first"] = _sha(canonical_message(message))
            first_tail_hashed = True
    if current is not None:
        zones["current"] = count_tokens(current)
        hashes["current"] = _sha(canonical_message(current))
    zones["total"] = sum(zones.values())
    return {"zones": zones, "system_blocks": system_blocks, "hashes": hashes, "messages": len(messages)}


# --- provider usage -----------------------------------------------------------

def _dig(usage: Dict[str, Any], *path: str) -> Optional[int]:
    node: Any = usage
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return int(node) if isinstance(node, (int, float)) and not isinstance(node, bool) else None


# First match wins. Hermes passes canonical keys (cache_read_tokens/...); raw
# provider shapes are kept so other hosts can hand usage through unchanged.
_CACHE_READ_PATHS = (
    ("cache_read_tokens",),
    ("cache_read_input_tokens",),          # Anthropic
    ("prompt_tokens_details", "cached_tokens"),  # OpenAI / OpenRouter
    ("prompt_cache_hit_tokens",),          # DeepSeek native
    ("input_tokens_details", "cached_tokens"),   # OpenAI Responses
    ("cached_tokens",),
)
_CACHE_WRITE_PATHS = (
    ("cache_write_tokens",),
    ("cache_creation_input_tokens",),      # Anthropic
    ("prompt_tokens_details", "cache_write_tokens"),  # OpenRouter
)


def extract_cache_metrics(usage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize provider usage into prompt/cache_read/cache_write/hit_rate.

    hit_rate = cache_read / prompt_tokens (prompt_tokens already includes the
    cached part for every provider shape above). `available` is False when the
    usage carries no cache field at all — absence is not reported as a miss.
    """
    usage = usage or {}
    prompt = _dig(usage, "prompt_tokens") or _dig(usage, "input_tokens") or 0
    read = next((v for p in _CACHE_READ_PATHS if (v := _dig(usage, *p)) is not None), None)
    write = next((v for p in _CACHE_WRITE_PATHS if (v := _dig(usage, *p)) is not None), None)
    available = read is not None or write is not None
    read, write = read or 0, write or 0
    # Anthropic reports input_tokens *excluding* cache reads/writes.
    if "cache_read_input_tokens" in usage and "prompt_tokens" not in usage:
        prompt = prompt + read + write
    return {
        "available": available,
        "prompt_tokens": prompt,
        "cache_read_tokens": read,
        "cache_write_tokens": write,
        "uncached_tokens": max(0, prompt - read - write),
        "hit_rate": round(read / prompt, 4) if prompt and available else None,
    }
