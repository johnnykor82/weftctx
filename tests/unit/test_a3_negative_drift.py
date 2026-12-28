"""SPEC-WEFTCTX-05 A-3: real select()-level negative drift controls (AC-05-02b/c).

Proves the A-1/A-7 transport-only projection does NOT hide real semantic drift. For
each semantic field category — content / role / tool-call id / tool function name /
tool arguments / tool result content / media — mutating a frozen-window message
still triggers a ``host_drift`` rebuild, under both HERMES_NATIVE_MODEL (digest v3,
SPEC-WEFTCTX-09) and LEGACY. Real host bookkeeping fields (observed, tool_name,
message_id, _db_persisted, effect_disposition, data_use) and tool-row `name` are
excluded from digest v3 (negative controls). Plus the positive control (AC-05-02c):
the fix does not disable detection (bookkeeping variance alone does NOT drift; a
semantic change DOES).

Drives ``SawtoothAssembler.select()`` directly (WeftCore + real SQLite store), the same
harness as the A-7 scoping tests. Synthetic lorem/tool content only — no real data, no
UIDs from production. Grounding: allowlist is exactly {platform_message_id,
message_id} (sawtooth._IDENTITY_TRANSPORT_ONLY_FIELDS); every other field is semantic
identity. Tool/message structure mirrors tests/unit/test_f3_sawtooth.py (tool groups).
Digest v3 allowlist/exclude-list grounding: host-repr1 Q4.2/Q4.3 (host HEAD 4645cfe9).
"""
from __future__ import annotations

import json

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.sawtooth import IdentityFormat, message_key
from weftctx_plugin.observability import Observability

SID = "a3-negative-session"
WM = {"assembly_context_window_tokens": 6000, "assembly_high_watermark_tokens": 3000,
      "assembly_low_watermark_tokens": 2000, "assembly_hard_max_tokens": 5000}


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock=None, native=False, **overrides):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **WM, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    if native:
        eng._identity_key_scheme = lambda: int(IdentityFormat.HERMES_NATIVE_MODEL)
    if clock is not None:
        eng.sawtooth.clock = clock
    eng.on_session_start(SID)
    eng.observability = Observability(trace_path=str(db) + ".trace.jsonl")
    return eng


def _shutdown(eng):
    for attr in ("_embed_executor", "_enrichment_executor"):
        ex = getattr(eng, attr, None)
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


def _user(i, words=60, uid=None, pmid=None, content=None):
    m = {"role": "user",
         "content": content if content is not None else f"question {i} " + "lorem " * words}
    if uid is not None:
        m["message_uid"] = uid
    if pmid is not None:
        m["platform_message_id"] = pmid
    return m


def _assistant_text(i, words=60):
    return {"role": "assistant", "content": f"answer {i} " + "ipsum " * words}


def _assistant_tool_call(i, name="terminal", arguments=None, call_id=None):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id if call_id is not None else f"c{i}", "type": "function",
         "function": {"name": name,
                      "arguments": arguments if arguments is not None else json.dumps({"i": i})}}]}


def _tool_result(i, name="terminal", content=None, call_id=None):
    return {"role": "tool", "tool_call_id": call_id if call_id is not None else f"c{i}",
            "name": name, "content": content if content is not None else "out " * 40}


def _call(eng, chat, native):
    current = next((m["content"] for m in reversed(chat)
                    if m["role"] == "user" and isinstance(m.get("content"), str)
                    and str(m["content"]).strip()), "")
    return eng.sawtooth.select(host_messages=chat, conversation=chat, request_prefix=[],
                               system_prompt="SYSTEM PROMPT", current_user_message=current,
                               native_request_path=native)


def _last(eng):
    with open(eng.observability.trace_path, encoding="utf-8") as f:
        calls = [json.loads(l) for l in f if l.strip()]
    calls = [r for r in calls if r.get("kind") == "call"]
    return calls[-1] if calls else {}


def _grow_plain(eng, chat, clock, native, max_turns=80):
    i = len(chat) // 2
    while eng.sawtooth.cycle is None and i < max_turns:
        chat.append(_user(i, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat, native)
        chat.append(_assistant_text(i))
        clock.t += 1
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed (plain)"
    return i


def _grow_with_tools(eng, chat, clock, native, max_turns=80):
    """user -> assistant(tool_calls) -> tool(result) -> assistant(done), select per call."""
    i = len(chat) // 2
    while eng.sawtooth.cycle is None and i < max_turns:
        chat.append(_user(i, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat, native)
        chat.append(_assistant_tool_call(i))
        chat.append(_tool_result(i))
        clock.t += 5
        _call(eng, chat, native)
        chat.append({"role": "assistant", "content": f"done {i} " + "ipsum " * 20})
        clock.t += 1
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed (tools)"
    return i


def _frozen_keys(eng):
    sent = (eng.sawtooth.cycle.get("progress") or {}).get("sent_keys") or []
    seed = (eng.sawtooth.cycle.get("snapshot") or {}).get("seed_keys") or []
    return set(sent) | set(seed)


def _sent_keys_list(eng):
    """The drift-comparison window: prog['sent_keys'] (sawtooth.select compares
    keys[start:start+len(sent)] against exactly this list)."""
    return (eng.sawtooth.cycle.get("progress") or {}).get("sent_keys") or []


def _frozen_tool_idx(edited, eng, native, role_pred):
    """Index (searched from the end) of a tool-related message whose identity key is
    in the CURRENT frozen sent_keys — the drift-comparison window. Mutating such a
    message is real semantic drift that select() must catch. Tool messages carry no
    message_uid, so their key uses the conservative (uid=None) hash."""
    scheme = IdentityFormat.HERMES_NATIVE_MODEL if native else IdentityFormat.LEGACY
    sent_set = set(_sent_keys_list(eng))
    for k in range(len(edited) - 1, -1, -1):
        m = edited[k]
        if role_pred(m):
            uid = m.get("message_uid")
            uid = uid if isinstance(uid, str) else None
            if message_key(m, uid, scheme) in sent_set:
                return k
    return None


def _last_user_idx(chat):
    return max(k for k, m in enumerate(chat) if m["role"] == "user")


def _first_tool_idx(chat):
    return min(k for k, m in enumerate(chat) if m["role"] == "tool")


def _drift(eng, edited, native):
    """Append a fresh user turn on top of the (already mutated) conversation; select."""
    edited.append(_user(9999, uid="un", pmid="pm-un", content="next " + "lorem " * 20))
    _call(eng, edited, native)
    return _last(eng)


def _assert_drift(eng, edited, native):
    res = _drift(eng, edited, native)
    assert res.get("reason") == "host_drift", f"expected host_drift, got {res.get('reason')!r}"
    assert res.get("call_mode") == "sawtooth_rebuild", f"got call_mode {res.get('call_mode')!r}"


# --- user-message semantic fields (native) ---------------------------------

def test_native_content_drift_rebuilds(tmp_path):
    db = tmp_path / "c.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_plain(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    edited[_last_user_idx(edited)]["content"] = "REWRITTEN BY HOST " + edited[_last_user_idx(chat)]["content"]
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_role_drift_rebuilds(tmp_path):
    db = tmp_path / "r.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_plain(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    edited[_last_user_idx(edited)]["role"] = "assistant"   # role change is semantic
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_media_drift_rebuilds(tmp_path):
    # A frozen user message carrying media (image_url); changing the media URL is drift.
    db = tmp_path / "m.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_plain(eng, chat, clock, native=True)
    media = {"role": "user",
             "content": [{"type": "text", "text": "look at this"},
                         {"type": "image_url", "image_url": {"url": "https://x/img1.png"}}],
             "message_uid": "um", "platform_message_id": "pmm"}
    chat.append(media); clock.t += 30
    _call(eng, chat, native=True)
    assert message_key(media, "um", IdentityFormat.HERMES_NATIVE_MODEL) in _frozen_keys(eng), \
        "media message not frozen before mutation"
    edited = [dict(m) for m in chat]
    edited[-1]["content"] = [{"type": "text", "text": "look at this"},
                             {"type": "image_url", "image_url": {"url": "https://x/img2.png"}}]
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_bookkeeping_fields_no_drift(tmp_path):
    # SPEC-WEFTCTX-09 REQ-09-02: real host bookkeeping fields (host-repr1 Q4.2/Q4.3)
    # are NOT model-visible and must not cause drift under digest v3. The former
    # synthetic `provider` test (no such host message field) is re-hung on real fields:
    # observed, tool_name, name(tool), message_id, _db_persisted, effect_disposition,
    # data_use (plus platform_message_id variance on the same frozen message).
    db = tmp_path / "p.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_plain(eng, chat, clock, native=True)
    prov = _user(500, uid="up", pmid="pmp", content="host-tagged " + "lorem " * 30)
    prov.update({"tool_name": "terminal", "observed": True, "message_id": "m-500",
                 "_db_persisted": True, "effect_disposition": "applied",
                 "data_use": "internal"})
    chat.append(prov); clock.t += 30
    _call(eng, chat, native=True)
    prov_idx = len(chat) - 1
    assert message_key(prov, "up", IdentityFormat.HERMES_NATIVE_MODEL) in _frozen_keys(eng), \
        "host-tagged message not frozen before mutation"
    # Mutate every bookkeeping field (and drop platform_message_id) one by one on the
    # frozen message: each reshape is bookkeeping -> NO host_drift.
    mutations = [
        ("observed", False), ("tool_name", "other_tool"), ("message_id", "m-999"),
        ("_db_persisted", False), ("effect_disposition", "pending"),
        ("data_use", "external"),
    ]
    for k, (field, value) in enumerate(mutations):
        chat[prov_idx] = dict(chat[prov_idx], **{field: value})
        chat.append(_user(600 + k, uid=f"chk{k}", pmid=f"pm-chk{k}",
                          content=f"check {k} " + "lorem " * 20))
        clock.t += 30
        _call(eng, chat, native=True)
        res = _last(eng)
        assert res.get("reason") != "host_drift", \
            f"bookkeeping field {field} must not drift under scheme 3, got {res.get('reason')!r}"
    # platform_message_id removed on the frozen message -> still no drift.
    chat[prov_idx] = {kk: vv for kk, vv in chat[prov_idx].items()
                      if kk != "platform_message_id"}
    chat.append(_user(700, uid="chk-pm", pmid="pm-chk-pm", content="check pm " + "lorem " * 20))
    clock.t += 30
    _call(eng, chat, native=True)
    assert _last(eng).get("reason") != "host_drift"
    _shutdown(eng)


# --- tool-message semantic fields (native) ---------------------------------
# Drift comparison window = prog['sent_keys']; a tool message must be INSIDE that
# window (key present in sent_keys) for its mutation to be caught. We locate such a
# message via _frozen_tool_idx rather than assuming the first/last turn.

def test_native_tool_call_id_drift_rebuilds(tmp_path):
    db = tmp_path / "ti.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_with_tools(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_tool_idx(edited, eng, True,
                           lambda m: m["role"] == "assistant" and m.get("tool_calls"))
    assert idx is not None, "no frozen assistant tool_call in sent_keys window"
    edited[idx]["tool_calls"][0]["id"] = "CHANGED_ID"
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_tool_function_name_drift_rebuilds(tmp_path):
    db = tmp_path / "tn.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_with_tools(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_tool_idx(edited, eng, True,
                           lambda m: m["role"] == "assistant" and m.get("tool_calls"))
    assert idx is not None, "no frozen assistant tool_call in sent_keys window"
    edited[idx]["tool_calls"][0]["function"]["name"] = "different_tool"
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_tool_arguments_drift_rebuilds(tmp_path):
    db = tmp_path / "ta.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_with_tools(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_tool_idx(edited, eng, True,
                           lambda m: m["role"] == "assistant" and m.get("tool_calls"))
    assert idx is not None, "no frozen assistant tool_call in sent_keys window"
    edited[idx]["tool_calls"][0]["function"]["arguments"] = json.dumps({"i": "TAMPERED"})
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_tool_result_content_drift_rebuilds(tmp_path):
    db = tmp_path / "tr.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_with_tools(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_tool_idx(edited, eng, True, lambda m: m["role"] == "tool")
    assert idx is not None, "no frozen tool result in sent_keys window"
    edited[idx]["content"] = "TAMPERED TOOL RESULT " + edited[idx]["content"]
    _assert_drift(eng, edited, native=True)
    _shutdown(eng)


def test_native_tool_result_name_bookkeeping_no_drift(tmp_path):
    # SPEC-WEFTCTX-09 REQ-09-02: `name` on role=tool is stripped by the chat-completions
    # transport (host-repr1 Q4.2; live tool dict has name+tool_name, restored only
    # tool_name -> request-form changes every gateway turn). Under digest v3 it is
    # bookkeeping: mutating it on a frozen tool row must NOT drift.
    db = tmp_path / "trn.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_with_tools(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_tool_idx(edited, eng, True, lambda m: m["role"] == "tool")
    assert idx is not None, "no frozen tool result in sent_keys window"
    edited[idx]["name"] = "different_tool_name"
    res = _drift(eng, edited, native=True)
    assert res.get("reason") != "host_drift", \
        f"tool-row name is bookkeeping under scheme 3, got {res.get('reason')!r}"
    _shutdown(eng)


# --- legacy scheme keeps detection -----------------------------------------

def test_legacy_content_drift_rebuilds(tmp_path):
    db = tmp_path / "l.db"; clock = Clock()
    eng = _engine(db, clock, native=False); chat = []
    _grow_plain(eng, chat, clock, native=False)
    edited = [dict(m) for m in chat]
    edited[_last_user_idx(edited)]["content"] = "LEGACY REWRITE " + edited[_last_user_idx(chat)]["content"]
    _assert_drift(eng, edited, native=False)
    _shutdown(eng)


# --- positive control (AC-05-02c): the fix does NOT disable detection -------

def test_positive_control_transport_only_no_drift_semantic_drift(tmp_path):
    db = tmp_path / "pc.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_plain(eng, chat, clock, native=True)

    # (a) transport-only variance (strip platform_message_id) -> NO drift (the fix works)
    edited_a = [dict(m) for m in chat]
    edited_a[_last_user_idx(edited_a)].pop("platform_message_id", None)
    res_a = _drift(eng, edited_a, native=True)
    assert res_a.get("reason") != "host_drift", \
        f"transport-only variance must NOT drift, got {res_a.get('reason')!r}"

    # (b) semantic change on a frozen record -> drift (detection NOT disabled)
    edited_b = [dict(m) for m in chat]
    edited_b[_last_user_idx(edited_b)]["content"] = "SEMANTIC CHANGE "
    res_b = _drift(eng, edited_b, native=True)
    assert res_b.get("reason") == "host_drift", \
        f"semantic change MUST drift, got {res_b.get('reason')!r}"
    _shutdown(eng)