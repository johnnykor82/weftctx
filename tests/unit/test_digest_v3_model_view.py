"""SPEC-WEFTCTX-09 REQ-09-02 / AC-09-02: digest v3 — model-visible allowlist.

Under ``IdentityFormat.HERMES_NATIVE_MODEL = 3`` the identity digest is the canonical
hash of the model-visible projection defined by the Hermes host contract (host-repr1
Q4.2/Q4.3; host HEAD 4645cfe9):

- positive (model-visible): role; content (after non-empty str `api_content`
  substitution for user/assistant, wire `.strip()` for strings, list media parts);
  canonical tool_calls (id + function.name + function.arguments); tool_call_id;
  name for role user/assistant; reasoning carriers reasoning_content/reasoning/
  reasoning_details when present and non-empty;
- negative (bookkeeping/transport, never model input): api_content as a separate
  field, observed, _db_persisted, tool_name, name for role=tool, effect_disposition,
  data_use, message_id/platform_message_id, _tool_output_risk, _compressed_summary,
  timestamp, display_*, message_uid, _row_*/merge/_absorbed_*/_tool_call_uid*,
  finish_reason, every other unknown/_ field, Codex/extra tool_calls fields.

Scheme 2 (HERMES_NATIVE) and scheme 1 (LEGACY) keep their old projection/keys.
Migration 2 -> 3 is one legitimate key_scheme_migration rebuild, then no repeats.
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib

import pytest

from weftctx import composition
from weftctx import sawtooth as sawtooth_mod
from weftctx.sawtooth import IdentityFormat, message_key
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.observability import Observability
from weftctx_plugin.weftctx.core import WeftCore

V1 = IdentityFormat.LEGACY
V2 = IdentityFormat.HERMES_NATIVE
V3 = IdentityFormat.HERMES_NATIVE_MODEL

USER = {"role": "user", "content": "hello world", "message_uid": "U1"}
ASSISTANT = {
    "role": "assistant",
    "content": "done",
    "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "terminal", "arguments": "{\"cmd\": \"ls\"}"}}],
}
TOOL = {"role": "tool", "tool_call_id": "c1", "name": "terminal",
        "content": "file1\nfile2"}


# --- enum / source guard ------------------------------------------------------

def test_hermes_native_model_enum_member():
    assert int(V1) == 1 and int(V2) == 2 and int(V3) == 3
    assert len({V1, V2, V3}) == 3
    src_path = pathlib.Path(sawtooth_mod.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    members = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "IdentityFormat":
            for stmt in node.body:
                if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, int)):
                    members[stmt.targets[0].id] = stmt.value.value
    assert members.get("HERMES_NATIVE_MODEL") == 3, \
        f"HERMES_NATIVE_MODEL literal corrupted: {members.get('HERMES_NATIVE_MODEL')!r}"
    assert members["LEGACY"] != members["HERMES_NATIVE"] != members["HERMES_NATIVE_MODEL"]
    assert members["LEGACY"] != members["HERMES_NATIVE_MODEL"]


# --- determinism / key shape --------------------------------------------------

def test_deterministic_and_key_order_independent():
    m1 = {"role": "user", "content": "hi", "tool_call_id": "x",
          "reasoning_content": "r", "message_uid": "U1"}
    m2 = {"message_uid": "U1", "reasoning_content": "r",
          "tool_call_id": "x", "content": "hi", "role": "user"}
    assert message_key(m1, "U1", V3) == message_key(m2, "U1", V3)
    assert message_key(m1, "U1", V3) == message_key(m1, "U1", V3)


def test_key_prefix_and_uid_scoping():
    k1 = message_key(USER, "U1", V3)
    assert k1.startswith("U1:") and len(k1.split(":", 1)[1]) == 20
    assert message_key(USER, "U2", V3) != k1
    assert message_key(USER, None, V3).startswith(":")
    # v3 applies to uid-less messages too (tool rows / live->restored drift class)
    assert message_key(TOOL, None, V3) == message_key(dict(TOOL, observed=True), None, V3)


# --- negative: every excluded bookkeeping field is invisible to digest v3 -----

EXCLUDED_FIELDS = [
    ("observed", True),
    ("_db_persisted", True),
    ("tool_name", "terminal"),
    ("effect_disposition", "applied"),
    ("data_use", "internal"),
    ("message_id", "m-1"),
    ("platform_message_id", "pm-1"),
    ("_tool_output_risk", "high"),
    ("_compressed_summary", {"text": "summary"}),
    ("timestamp", "2026-12-28T00:00:00Z"),
    ("display_kind", "tool"),
    ("display_metadata", {"k": "v"}),
    ("message_uid", "U9"),
    ("_row_id", 42),
    ("_row_submit_session_id", "row-session"),
    ("_row_extra", 7),
    ("_merged_turn_prefix", "p"),
    ("_merged_turn_spans", [[0, 1]]),
    ("_absorbed_message_uids", ["A1"]),
    ("_tool_call_uid", "tcu"),
    ("_tool_call_uids", {"c1": "tcu"}),
    ("finish_reason", "stop"),
    ("provider", "hermes-native"),
    ("_projected_orphan", True),
    ("_db_row_snapshot", {"a": 1}),
    ("_canonical_row", {"a": 1}),
    ("_restored_from_store", True),
    ("_tool_write_retry", 1),
    ("_absorbed_row_ids", [1]),
    ("token_count", 12),
    ("content_truncated", True),
    ("content_bytes", 10),
    ("content_chars", 10),
    ("unknown_field", "value"),
    ("_unknown_internal", {"x": 1}),
]


@pytest.mark.parametrize("field,value", EXCLUDED_FIELDS)
@pytest.mark.parametrize("base", [USER, ASSISTANT, TOOL], ids=["user", "assistant", "tool"])
def test_bookkeeping_field_added_changed_removed_no_digest_change(base, field, value):
    uid = base.get("message_uid")
    k0 = message_key(base, uid, V3)
    # added
    assert message_key(dict(base, **{field: value}), uid, V3) == k0
    # changed (present in both forms)
    with_field = dict(base, **{field: value})
    assert message_key(dict(with_field, **{field: "OTHER"}), uid, V3) == \
           message_key(with_field, uid, V3)
    # removed
    assert message_key({k: v for k, v in with_field.items() if k != field}, uid, V3) == k0


def test_tool_name_field_for_tool_role_is_excluded():
    named = dict(TOOL, name="terminal")
    renamed = dict(TOOL, name="different_tool")
    unnamed = {k: v for k, v in TOOL.items() if k != "name"}
    assert message_key(named, None, V3) == message_key(renamed, None, V3) == \
           message_key(unnamed, None, V3)


@pytest.mark.parametrize("value", ["", None, [], {}])
def test_api_content_sidecar_alone_is_excluded_when_effective_content_same(value):
    # api_content as a SEPARATE field never enters the digest; only its effect on
    # content (for user/assistant) does.
    assert message_key(dict(USER, api_content=value), "U1", V3) == message_key(USER, "U1", V3)
    # tool rows never substitute api_content (host strips it on transport)
    assert message_key(dict(TOOL, api_content="ignored"), None, V3) == message_key(TOOL, None, V3)


def test_tool_calls_extra_fields_excluded():
    base = ASSISTANT
    k0 = message_key(base, None, V3)
    tc_extra = [{"id": "c1", "type": "function",
                 "call_id": "call-9", "response_item_id": "resp-1",
                 "_codex_output_index": 3, "extra_content": {"thought_signature": "sig"},
                 "function": {"name": "terminal", "arguments": "{\"cmd\": \"ls\"}"}}]
    assert message_key(dict(base, tool_calls=tc_extra), None, V3) == k0
    no_type = [{"id": "c1", "function": {"name": "terminal",
                                         "arguments": "{\"cmd\": \"ls\"}"}}]
    assert message_key(dict(base, tool_calls=no_type), None, V3) == k0
    other_type = [{"id": "c1", "type": "custom",
                   "function": {"name": "terminal", "arguments": "{\"cmd\": \"ls\"}"}}]
    assert message_key(dict(base, tool_calls=other_type), None, V3) == k0


def test_empty_tool_calls_equivalent_to_absent():
    base = {"role": "assistant", "content": "x"}
    for empty in ([], None):
        assert message_key(dict(base, tool_calls=empty), None, V3) == \
               message_key(base, None, V3)
    # bare tool message with empty list is also equivalent
    assert message_key(dict(TOOL, tool_calls=[]), None, V3) == message_key(TOOL, None, V3)


# --- positive: model-visible fields DO change the digest ----------------------

@pytest.mark.parametrize("before,after", [
    ({"role": "user", "content": "hello"}, {"role": "assistant", "content": "hello"}),
    ({"role": "user", "content": "hello"}, {"role": "user", "content": "hello!"}),
    ({"role": "user", "content": "  hello  "}, {"role": "user", "content": "hello world"}),
    ({"role": "user", "content": "hi"}, {"role": "user", "content": "hi", "name": "alice"}),
    ({"role": "assistant", "content": "hi"}, {"role": "assistant", "content": "hi", "name": "bot"}),
    ({"role": "tool", "content": "out", "tool_call_id": "c1"},
     {"role": "tool", "content": "out", "tool_call_id": "c2"}),
    ({"role": "tool", "content": "out"}, {"role": "tool", "content": "other"}),
    ({"role": "assistant", "content": "", "reasoning_content": "a"},
     {"role": "assistant", "content": "", "reasoning_content": "b"}),
    ({"role": "assistant", "content": "", "reasoning": "a"},
     {"role": "assistant", "content": ""}),
    ({"role": "assistant", "content": "", "reasoning_details": [{"type": "x", "text": "a"}]},
     {"role": "assistant", "content": "", "reasoning_details": [{"type": "x", "text": "b"}]}),
])
def test_model_visible_field_change_changes_digest(before, after):
    assert message_key(before, None, V3) != message_key(after, None, V3)


def test_tool_calls_semantic_fields_drift():
    k0 = message_key(ASSISTANT, None, V3)
    changed_id = [{"id": "c2", "type": "function",
                   "function": {"name": "terminal", "arguments": "{\"cmd\": \"ls\"}"}}]
    changed_name = [{"id": "c1", "type": "function",
                     "function": {"name": "other", "arguments": "{\"cmd\": \"ls\"}"}}]
    changed_args = [{"id": "c1", "type": "function",
                     "function": {"name": "terminal", "arguments": "{\"cmd\": \"pwd\"}"}}]
    for tcs in (changed_id, changed_name, changed_args):
        assert message_key(dict(ASSISTANT, tool_calls=tcs), None, V3) != k0


def test_tool_call_arguments_canonical_json_order_equivalent():
    a = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{\"a\": 1, \"b\": [2, 3]}"}}]}
    b = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{\"b\":[2,3],\"a\":1}"}}]}
    assert message_key(a, None, V3) == message_key(b, None, V3)
    # malformed arguments keep raw text and changing them still drifts
    bad1 = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{broken"}}]}
    bad2 = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "function": {"name": "f", "arguments": "{broken2"}}]}
    assert message_key(bad1, None, V3) != message_key(bad2, None, V3)


def test_media_url_change_drifts_text_and_bookkeeping_around_them():
    media = {"role": "user", "message_uid": "um", "content": [
        {"type": "text", "text": "look at this"},
        {"type": "image_url", "image_url": {"url": "https://x/img1.png"}},
    ]}
    k0 = message_key(media, "um", V3)
    changed_url = dict(media, content=[
        {"type": "text", "text": "look at this"},
        {"type": "image_url", "image_url": {"url": "https://x/img2.png"}},
    ])
    changed_text = dict(media, content=[
        {"type": "text", "text": "look at that"},
        {"type": "image_url", "image_url": {"url": "https://x/img1.png"}},
    ])
    assert message_key(changed_url, "um", V3) != k0
    assert message_key(changed_text, "um", V3) != k0
    # media parts are kept verbatim (hash is order-preserving inside content)
    reordered = dict(media, content=list(reversed(media["content"])))
    assert message_key(reordered, "um", V3) != k0
    # bookkeeping around media does not drift
    assert message_key(dict(media, message_id="m-1", _db_persisted=True), "um", V3) == k0


def test_reasoning_empty_and_absent_are_equivalent():
    base = {"role": "assistant", "content": "x"}
    k0 = message_key(base, None, V3)
    for field in ("reasoning_content", "reasoning", "reasoning_details"):
        for empty in ("", None, [], {}):
            assert message_key(dict(base, **{field: empty}), None, V3) == k0
        assert message_key(dict(base, **{field: "non-empty"}), None, V3) != k0


# --- api_content equivalence (host build_api_messages substitution) -----------

def test_api_content_sidecar_equivalence_user_and_assistant():
    raw = "оставляем как есть"
    api = raw + "\n\n<memory-context>\nrecall block\n</memory-context>"
    user_sidecar = {"role": "user", "content": raw, "api_content": api, "message_uid": "U1"}
    user_wire = {"role": "user", "content": api, "message_uid": "U1"}
    assert message_key(user_sidecar, "U1", V3) == message_key(user_wire, "U1", V3)
    asst_sidecar = {"role": "assistant", "content": raw, "api_content": api}
    asst_wire = {"role": "assistant", "content": api}
    assert message_key(asst_sidecar, None, V3) == message_key(asst_wire, None, V3)
    # trailing/leading whitespace is stripped as on the wire
    assert message_key({"role": "user", "content": "  " + api + "\n"},
                       "U1", V3) == message_key(user_wire, "U1", V3)


def test_memory_context_content_change_drifts():
    raw = "оставляем как есть"
    api1 = raw + "\n\n<memory-context>\nrecall block 1\n</memory-context>"
    api2 = raw + "\n\n<memory-context>\nrecall block 2\n</memory-context>"
    m1 = {"role": "user", "content": raw, "api_content": api1, "message_uid": "U1"}
    m2 = {"role": "user", "content": raw, "api_content": api2, "message_uid": "U1"}
    assert message_key(m1, "U1", V3) != message_key(m2, "U1", V3)
    # direct content change (no sidecar) drifts too
    w1 = {"role": "user", "content": api1}
    w2 = {"role": "user", "content": api2}
    assert message_key(w1, "U1", V3) != message_key(w2, "U1", V3)


# --- schemes 1/2 unchanged ----------------------------------------------------

def test_scheme_2_unchanged_transport_only_projection():
    base = {"role": "user", "content": "hello", "_db_persisted": True}
    k0 = message_key(base, "uid1", V2)
    # v2 still excludes only platform_message_id/message_id (with trusted uid)
    assert message_key(dict(base, platform_message_id="pm-9"), "uid1", V2) == k0
    assert message_key(dict(base, message_id="pm-9"), "uid1", V2) == k0
    # v2 keeps every other field in the hash
    assert message_key(dict(base, tool_name="x"), "uid1", V2) != k0
    assert message_key(dict(base, observed=True), "uid1", V2) != k0
    assert message_key(dict(base, _db_persisted=False), "uid1", V1) != \
           message_key(base, "uid1", V1)


def test_legacy_scheme_hashes_full_message():
    m = dict(USER, observed=True)
    expected = "U1:" + hashlib.sha256(
        composition.canonical_message(m).encode("utf-8")).hexdigest()[:20]
    assert message_key(m, "U1", V1) == expected
    assert message_key(m, "U1", V1) != message_key(USER, "U1", V1)
    assert message_key(m, "U1", 99) == message_key(m, "U1", V1)


# --- E2E select(): migration 2 -> 3 once, then stable; bookkeeping no drift ---

SID = "digest-v3-session"
WM = {"assembly_context_window_tokens": 6000, "assembly_high_watermark_tokens": 3000,
      "assembly_low_watermark_tokens": 2000, "assembly_hard_max_tokens": 5000}


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock, scheme):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **WM}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng._identity_key_scheme = lambda: int(scheme)
    eng.sawtooth.clock = clock
    eng.on_session_start(SID)
    eng.observability = Observability(trace_path=str(db) + ".trace.jsonl")
    return eng


def _shutdown(eng):
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(eng, attr, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def _msg(i, words=60, uid=None, pmid=None):
    m = {"role": "user", "content": f"question {i} " + "lorem " * words}
    if uid is not None:
        m["message_uid"] = uid
    if pmid is not None:
        m["platform_message_id"] = pmid
    return m


def _reply(i, words=60):
    return {"role": "assistant", "content": f"answer {i} " + "ipsum " * words}


def _call(eng, chat, native=True):
    current = next((m["content"] for m in reversed(chat)
                    if m["role"] == "user" and str(m.get("content", "")).strip()), "")
    return eng.sawtooth.select(host_messages=chat, conversation=chat, request_prefix=[],
                               system_prompt="SYSTEM PROMPT", current_user_message=current,
                               native_request_path=native)


def _last(eng):
    with open(eng.observability.trace_path, encoding="utf-8") as f:
        calls = [json.loads(l) for l in f if l.strip()]
    calls = [r for r in calls if r.get("kind") == "call"]
    return calls[-1] if calls else {}


def _grow_until_cycle(eng, chat, clock, scheme, max_turns=80):
    i = len(chat) // 2
    while eng.sawtooth.cycle is None and i < max_turns:
        chat.append(_msg(i, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat)
        chat.append(_reply(i))
        clock.t += 1
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed"
    return i


def _marker(eng):
    return eng.sawtooth.cycle["snapshot"].get("key_scheme")


def test_migration_2_to_3_once_then_stable(tmp_path):
    db = tmp_path / "m.db"
    clock = Clock()
    eng = _engine(db, clock, V2)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, V2)
    assert _marker(eng) == int(V2)
    cid2 = eng.sawtooth.cycle["cycle_id"]
    _shutdown(eng)

    # Upgrade: trusted native adapter (scheme 3) meets a scheme-2 cycle ->
    # exactly one key_scheme_migration rebuild 2 -> 3.
    eng3 = _engine(db, clock, V3)
    chat.append(_msg(i, uid=f"u{i}", pmid=f"pm-{i}"))
    clock.t += 30
    _call(eng3, chat)
    rec = _last(eng3)
    assert rec.get("reason") == "key_scheme_migration"
    assert rec.get("call_mode") == "sawtooth_rebuild"
    assert rec.get("detail") == {"from": int(V2), "to": int(V3)}
    assert _marker(eng3) == int(V3)
    assert eng3.sawtooth.cycle["cycle_id"] == cid2 + 1
    chat.append(_reply(i))
    clock.t += 1
    _shutdown(eng3)

    # Restart with scheme 3: no migration, cycle continues.
    cid3 = None
    eng3b = _engine(db, clock, V3)
    chat.append(_msg(i + 1, uid=f"u{i + 1}", pmid=f"pm-{i + 1}"))
    clock.t += 30
    _call(eng3b, chat)
    assert _last(eng3b).get("reason") != "key_scheme_migration"
    assert _marker(eng3b) == int(V3)
    assert eng3b.sawtooth.cycle["cycle_id"] == cid2 + 1
    _shutdown(eng3b)


def test_e2e_scheme3_bookkeeping_no_drift_model_change_drifts(tmp_path):
    db = tmp_path / "s3.db"
    clock = Clock()
    eng = _engine(db, clock, V3)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock, V3)
        cid = eng.sawtooth.cycle["cycle_id"]
        # Bookkeeping-only reshape of the frozen window (live -> restored): observed,
        # tool_name, message_id, _db_persisted appear; platform_message_id disappears.
        edited = [dict(m) for m in chat]
        idx = max(k for k, m in enumerate(edited) if m["role"] == "user")
        edited[idx].pop("platform_message_id", None)
        edited[idx].update({"observed": True, "_db_persisted": True,
                            "message_id": "m-live", "tool_name": "x",
                            "effect_disposition": "applied", "data_use": "internal"})
        edited.append(_msg(i, uid="un", pmid="pm-un", words=20))
        clock.t += 30
        _call(eng, edited)
        rec = _last(eng)
        assert rec.get("reason") != "host_drift", \
            f"bookkeeping reshape must not drift under scheme 3, got {rec.get('reason')!r}"
        assert eng.sawtooth.cycle["cycle_id"] == cid

        # Real model-visible change on the same frozen message -> host_drift.
        edited2 = [dict(m) for m in chat]
        idx2 = max(k for k, m in enumerate(edited2) if m["role"] == "user")
        edited2[idx2]["content"] = "REWRITTEN " + edited2[idx2]["content"]
        edited2.append(_msg(i + 1, uid="un2", pmid="pm-un2", words=20))
        clock.t += 30
        _call(eng, edited2)
        rec2 = _last(eng)
        assert rec2.get("reason") == "host_drift"
        assert rec2.get("call_mode") == "sawtooth_rebuild"
        assert eng.sawtooth.cycle["cycle_id"] == cid + 1
    finally:
        _shutdown(eng)
