#!/usr/bin/env python3
"""Find where two prompts (message lists) start to differ.

Usage: python scripts/prompt_divergence.py A B [--json]
A/B: a JSON file holding a list of messages (or {"messages": [...]}),
     or `file.jsonl:N` (0-based line N, object with "messages").
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weftctx"))
import composition  # noqa: E402

BEFORE, AFTER = 80, 120


def _text(message):
    content = message.get("content", "")
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)


def _common_len(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _system_block(a_msg, b_msg):
    ba = composition.split_system_blocks(_text(a_msg))
    bb = composition.split_system_blocks(_text(b_msg))
    for name in list(ba) + [k for k in bb if k not in ba]:
        if ba.get(name) != bb.get(name):
            return name
    return None


def _zone(idx, a, b):
    present = [m for m in (a[idx] if idx < len(a) else None, b[idx] if idx < len(b) else None) if m]
    if idx == 0 and present and all(m.get("role") == "system" for m in present):
        block = _system_block(a[0], b[0]) if len(present) == 2 else None
        return "system", block
    if any(m.get("role") == "user" and _text(m).startswith(composition.MEMORY_BLOCK_HEADERS)
           for m in present):
        return "memory", None
    if all(idx == len(x) - 1 for x in (a, b) if idx < len(x)):
        return "current", None
    return "tail", None


def diverge(a_messages, b_messages):
    ca = [composition.canonical_message(m) for m in a_messages]
    cb = [composition.canonical_message(m) for m in b_messages]
    idx = next((i for i in range(min(len(ca), len(cb))) if ca[i] != cb[i]), None)
    if idx is None:
        if len(ca) == len(cb):
            return {"identical": True, "status": "identical", "messages": len(ca)}
        idx = min(len(ca), len(cb))
    sa = ca[idx] if idx < len(ca) else ""
    sb = cb[idx] if idx < len(cb) else ""
    off = _common_len(sa, sb)
    zone, block = _zone(idx, a_messages, b_messages)
    common_text = "".join(ca[:idx]) + sa[:off]
    try:
        import tiktoken
        common_tokens = len(tiktoken.get_encoding("cl100k_base").encode_ordinary(common_text))
    except ImportError:
        common_tokens = None
    return {
        "identical": False, "status": "diverges",
        "message_index": idx, "char_offset": off,
        "zone": zone, "system_block": block,
        "a_messages": len(ca), "b_messages": len(cb),
        "common_prefix_chars": len(common_text), "common_prefix_tokens": common_tokens,
        "context_before": sa[max(0, off - BEFORE):off],
        "a_after": sa[off:off + AFTER], "b_after": sb[off:off + AFTER],
    }


def load_prompt(spec):
    m = re.search(r":(\d+)$", spec)
    if m and not os.path.exists(spec):
        path, n = spec[:m.start()], int(m.group(1))
        with open(path, encoding="utf-8") as f:
            lines = [ln for ln in f if ln.strip()]
        return json.loads(lines[n])["messages"]
    with open(spec, encoding="utf-8") as f:
        data = json.load(f)
    return data["messages"] if isinstance(data, dict) else data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    r = diverge(load_prompt(args.a), load_prompt(args.b))
    if args.json:
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return 0
    if r["identical"]:
        print("identical")
        return 0
    zone = r["zone"] + (f" (block: {r['system_block']})" if r["system_block"] else "")
    print(f"first differing message: {r['message_index']}  (a has {r['a_messages']}, b has {r['b_messages']})")
    print(f"zone: {zone}")
    print(f"char offset in message: {r['char_offset']}")
    print(f"common prefix: {r['common_prefix_chars']} chars, {r['common_prefix_tokens']} tokens")
    print(f"before: ...{r['context_before']!r}")
    print(f"A after: {r['a_after']!r}")
    print(f"B after: {r['b_after']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
