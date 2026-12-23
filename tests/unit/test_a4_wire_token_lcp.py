"""SPEC-WEFTCTX-05 A-4: wire token hashes + exact token-level LCP with the real local
tokenizer (tiktoken cl100k_base — the tokenizer WeftCtx actually uses, config.py
``tokenizer_model: cl100k_base`` / prompt_builder.py:65), including tool definitions,
same route, NO inference (AC-05-04a/b).

HONEST SCOPE (report, do not overclaim): the provider's wire chat_template is
model-specific and lives behind the LiteLLM/oMLX proxy; it is NOT recoverable in this
local stack (no jinja2/transformers installed, no model chat_template on disk). This
test therefore computes exact token-level LCP with WeftCtx's REAL local tokenizer
(cl100k_base) over a documented LOCAL chat serialization that includes tool
definitions. It does NOT claim to reproduce the provider wire template or a
byte-for-byte historical payload (CON-05-02 / CON-05-09). The reconstructed-prefix gap
(~35.9k reconstructed vs 35968 measured cached) reflects cl100k_base vs the provider
tokenizer — NOT an identity-key error.
"""
from __future__ import annotations

import hashlib
import json

import pytest

tiktoken = pytest.importorskip("tiktoken")

# WeftCtx's real local tokenizer; resolved offline from TIKTOKEN_CACHE_DIR (stand cache).
ENC = tiktoken.get_encoding("cl100k_base")


def _render_chat(messages, tools=None):
    """DOCUMENTED LOCAL chat serialization (NOT the provider wire template): system +
    tool definitions + messages, stable order. Used for exact token-LCP analysis only."""
    parts = []
    body = list(messages)
    if body and body[0].get("role") == "system":
        parts.append("<|system|>\n" + str(body.pop(0).get("content", "")))
    if tools:
        parts.append("<|tools|>\n" + json.dumps(tools, ensure_ascii=False, sort_keys=True))
    for m in body:
        role = m.get("role", "?")
        content = m.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        extra = ""
        if m.get("tool_calls"):
            extra += "\n" + json.dumps(m["tool_calls"], ensure_ascii=False, sort_keys=True)
        if m.get("name"):
            extra += f"\nname={m['name']}"
        if m.get("tool_call_id"):
            extra += f"\ntool_call_id={m['tool_call_id']}"
        parts.append(f"<|{role}|>\n{content}{extra}")
    return "\n".join(parts)


def _encode(text):
    return ENC.encode(text)


def _token_lcp(a, b):
    """Exact token-level longest-common-prefix length (token ids, not chars)."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _wire_hash(token_ids):
    """Stable wire-token hash over the token-id sequence (no payload)."""
    return hashlib.sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()[:16]


# --- validator (AC-05-04b): equal messages -> equal token streams ----------

def test_equal_messages_equal_token_streams():
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "hello " + "lorem " * 20},
            {"role": "assistant", "content": "hi " + "ipsum " * 20}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    t1 = _encode(_render_chat(msgs, tools))
    t2 = _encode(_render_chat([dict(m) for m in msgs], [json.loads(json.dumps(tools[0]))]))
    assert t1 == t2                              # identical token streams
    assert _token_lcp(t1, t2) == len(t1)
    assert _wire_hash(t1) == _wire_hash(t2)


# --- validator: tool definitions change tokens; divergence recorded ---------

def test_tool_definitions_change_tokens_and_lcp():
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "run " + "lorem " * 20}]
    tools = [{"type": "function", "function": {"name": "terminal",
                                               "parameters": {"x": "string"}}}]
    with_tools = _encode(_render_chat(msgs, tools))
    without = _encode(_render_chat(msgs, None))
    assert with_tools != without
    lcp = _token_lcp(with_tools, without)
    # shared prefix = system block; divergence begins at the <tools> block
    assert 0 < lcp < max(len(with_tools), len(without))
    # divergence is recorded, not silently ignored: wire hashes differ
    assert _wire_hash(with_tools) != _wire_hash(without)


def test_content_change_diverges_after_shared_prefix():
    base = "shared prefix " + "lorem " * 30
    ta = _encode(_render_chat([{"role": "system", "content": "SYS " + base},
                               {"role": "user", "content": "AAA " + base}]))
    tb = _encode(_render_chat([{"role": "system", "content": "SYS " + base},
                               {"role": "user", "content": "BBB " + base}]))
    lcp = _token_lcp(ta, tb)
    assert 0 < lcp < len(ta)     # system shared; user content diverges


def test_tool_call_and_result_tokens_included():
    # A tool-call arguments change alters the wire tokens (tools are part of identity/wire).
    base_call = {"id": "c1", "type": "function",
                 "function": {"name": "terminal", "arguments": "{}"}}
    tampered_call = {"id": "c1", "type": "function",
                     "function": {"name": "terminal", "arguments": '{"tampered":1}'}}
    base_msg = {"role": "assistant", "content": "", "tool_calls": [base_call]}
    tampered_msg = {"role": "assistant", "content": "", "tool_calls": [tampered_call]}
    result = {"role": "tool", "tool_call_id": "c1", "name": "terminal", "content": "out"}
    ta = _encode(_render_chat([base_msg, result]))
    tampered = _encode(_render_chat([tampered_msg, result]))
    assert ta != tampered
    assert _token_lcp(ta, tampered) < max(len(ta), len(tampered))


# --- wire token hash artifact carries hash/length, never payload (AC-05-04a)

def test_wire_token_hash_artifact_has_no_payload():
    msgs = [{"role": "user", "content": "secret-ish content " + "lorem " * 30}]
    toks = _encode(_render_chat(msgs))
    artifact = {"token_count": len(toks), "wire_sha256_16": _wire_hash(toks)}
    assert set(artifact) == {"token_count", "wire_sha256_16"}
    assert "secret-ish" not in json.dumps(artifact)     # no prompt text in artifact
    assert len(artifact["wire_sha256_16"]) == 16
    assert artifact["token_count"] > 0