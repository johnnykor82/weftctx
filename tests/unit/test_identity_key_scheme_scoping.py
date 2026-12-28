"""SPEC-WEFTCTX-05 A-7: select()-level identity-format epoch migration, restart,
rollback, and negative controls (AC-05-07a..d).

Drives ``SawtoothAssembler.select()`` directly (WeftCore + real SQLite store) with
controlled ``native_request_path`` so the legacy<->native format transition, the
pre-A-7 missing-marker default, unknown-marker safety, restart continuity, rollback,
and the drift/negative controls are exercised end-to-end. The trusted-adapter
binding is asserted at class level (WeftCore -> LEGACY, Hermes adapter ->
HERMES_NATIVE_MODEL, SPEC-WEFTCTX-09 REQ-09-02).

Grounding: A7-DESIGN-DECISION (explicit versioned epoch, one legitimate rebuild on
transition, UID/overrides/history preserved, rollback = one legitimate cycle).
"""
from __future__ import annotations

import json
import sqlite3

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.sawtooth import IdentityFormat
from weftctx_plugin.observability import Observability

SID = "scope-session"
# Small, valid watermarks (0 < L < H <= hard <= window) so a cycle forms offline.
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
        # Simulate the trusted Hermes-native adapter binding (instance override):
        # SPEC-WEFTCTX-09 REQ-09-02 — the adapter now binds HERMES_NATIVE_MODEL (3).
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


def _msg(i, words=60, uid=None, pmid=None):
    m = {"role": "user", "content": f"question {i} " + "lorem " * words}
    if uid is not None:
        m["message_uid"] = uid
    if pmid is not None:
        m["platform_message_id"] = pmid
    return m


def _reply(i, words=60):
    return {"role": "assistant", "content": f"answer {i} " + "ipsum " * words}


def _call(eng, chat, native):
    current = next((m["content"] for m in reversed(chat)
                    if m["role"] == "user" and str(m.get("content", "")).strip()), "")
    return eng.sawtooth.select(host_messages=chat, conversation=chat, request_prefix=[],
                               system_prompt="SYSTEM PROMPT", current_user_message=current,
                               native_request_path=native)


def _next_turn(eng, chat, clock, native, i):
    """Append user turn i (+pmid/uid), one select(), then the assistant reply."""
    chat.append(_msg(i, uid=f"u{i}", pmid=f"pm-{i}"))
    clock.t += 30
    out = _call(eng, chat, native)
    chat.append(_reply(i))
    clock.t += 1
    return out


def _grow_until_cycle(eng, chat, clock, native, max_turns=80):
    """Grow the chat until a cycle exists (deterministic regardless of token sizes).
    Returns the next turn index."""
    i = len(chat) // 2
    while eng.sawtooth.cycle is None and i < max_turns:
        _next_turn(eng, chat, clock, native, i)
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed within max_turns"
    return i


def _calls(eng):
    try:
        with open(eng.observability.trace_path, encoding="utf-8") as f:
            return [r for r in (json.loads(l) for l in f if l.strip()) if r.get("kind") == "call"]
    except FileNotFoundError:
        return []


def _last(eng):
    c = _calls(eng)
    return c[-1] if c else {}


def _marker(eng):
    return eng.sawtooth.cycle["snapshot"].get("key_scheme")


def _cycles(db, sid=SID):
    conn = sqlite3.connect(str(db))
    try:
        return [r[0] for r in conn.execute(
            "SELECT cycle_id FROM assembly_state WHERE session_id=? ORDER BY cycle_id", (sid,))]
    finally:
        conn.close()


def _set_raw_marker(db, cid, value):
    """Overwrite the stored snapshot key_scheme marker (simulate stored formats)."""
    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute("SELECT snapshot_json FROM assembly_state WHERE session_id=? AND cycle_id=?",
                           (SID, cid)).fetchone()
        snap = json.loads(row[0])
        if value is None:
            snap.pop("key_scheme", None)
        else:
            snap["key_scheme"] = value
        conn.execute("UPDATE assembly_state SET snapshot_json=? WHERE session_id=? AND cycle_id=?",
                     (json.dumps(snap, ensure_ascii=False, sort_keys=True), SID, cid))
        conn.commit()
    finally:
        conn.close()


# --- trusted-adapter binding (class level) ---------------------------------

def test_adapter_binding_formats():
    assert WeftCore._identity_key_scheme(None) == IdentityFormat.LEGACY
    from weftctx_plugin.engine import CustomRouterContextEngine
    assert CustomRouterContextEngine._identity_key_scheme(None) == IdentityFormat.HERMES_NATIVE_MODEL


# --- migration: legacy cycle -> native -------------------------------------

def test_legacy_cycle_migrates_once_to_native(tmp_path):
    db = tmp_path / "m.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    assert _marker(eng) == int(IdentityFormat.LEGACY)
    cid1 = eng.sawtooth.cycle["cycle_id"]
    _shutdown(eng)

    # Upgrade: trusted native adapter meets the legacy cycle -> ONE migration rebuild.
    eng2 = _engine(db, clock, native=True)
    _next_turn(eng2, chat, clock, native=True, i=i)
    assert _last(eng2).get("reason") == "key_scheme_migration"
    assert _last(eng2).get("call_mode") == "sawtooth_rebuild"
    cid2 = eng2.sawtooth.cycle["cycle_id"]
    assert cid2 == cid1 + 1
    assert _marker(eng2) == int(IdentityFormat.HERMES_NATIVE_MODEL)
    # Old cycle history NOT deleted (UID/overrides preserved by design).
    assert cid1 in _cycles(db) and cid2 in _cycles(db)
    _shutdown(eng2)


def test_missing_marker_defaults_legacy_then_migrates(tmp_path):
    # Pre-A-7 cycle: no key_scheme marker at all -> defaults to LEGACY -> native migrates.
    db = tmp_path / "mm.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    cid1 = eng.sawtooth.cycle["cycle_id"]
    _set_raw_marker(db, cid1, None)  # strip marker (simulate pre-A-7 storage)
    _shutdown(eng)

    eng2 = _engine(db, clock, native=True)
    _next_turn(eng2, chat, clock, native=True, i=i)
    assert _last(eng2).get("reason") == "key_scheme_migration"
    assert _marker(eng2) == int(IdentityFormat.HERMES_NATIVE_MODEL)
    _shutdown(eng2)


def test_unknown_marker_migrates_safely_to_current(tmp_path):
    db = tmp_path / "um.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    cid1 = eng.sawtooth.cycle["cycle_id"]
    _set_raw_marker(db, cid1, 99)  # unrecognized future/unknown marker
    _shutdown(eng)

    eng2 = _engine(db, clock, native=True)
    _next_turn(eng2, chat, clock, native=True, i=i)
    assert _last(eng2).get("reason") == "key_scheme_migration"
    assert _marker(eng2) == int(IdentityFormat.HERMES_NATIVE_MODEL)  # safe move to current format
    _shutdown(eng2)


# --- restart: no re-migration ----------------------------------------------

def test_restart_after_migration_does_not_re_migrate(tmp_path):
    db = tmp_path / "r.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    _shutdown(eng)
    eng2 = _engine(db, clock, native=True)
    _next_turn(eng2, chat, clock, native=True, i=i)   # migrate -> marker 2
    cid_mig = eng2.sawtooth.cycle["cycle_id"]
    assert _marker(eng2) == int(IdentityFormat.HERMES_NATIVE_MODEL)
    _shutdown(eng2)

    # Restart (same DB, native): stored==current -> NO migration, cycle continues.
    eng3 = _engine(db, clock, native=True)
    _next_turn(eng3, chat, clock, native=True, i=i + 1)
    assert _last(eng3).get("reason") != "key_scheme_migration"
    assert eng3.sawtooth.cycle["cycle_id"] == cid_mig
    _shutdown(eng3)


# --- rollback: native cycle -> legacy is one legitimate cycle --------------

def test_rollback_to_legacy_is_one_legitimate_cycle(tmp_path):
    db = tmp_path / "rb.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    _shutdown(eng)
    eng2 = _engine(db, clock, native=True)
    _next_turn(eng2, chat, clock, native=True, i=i)   # migrate to native (marker 2)
    cid_native = eng2.sawtooth.cycle["cycle_id"]
    _shutdown(eng2)

    # Rollback: generic/legacy host meets the native cycle -> ONE migration back to LEGACY.
    eng3 = _engine(db, clock, native=False)
    _next_turn(eng3, chat, clock, native=False, i=i + 1)
    assert _last(eng3).get("reason") == "key_scheme_migration"
    assert _marker(eng3) == int(IdentityFormat.LEGACY)
    # Native-era history preserved (not deleted by the rollback).
    assert cid_native in _cycles(db)
    _shutdown(eng3)


# --- negative controls ------------------------------------------------------

def test_unaffected_legacy_host_never_migrates(tmp_path):
    db = tmp_path / "u.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    cid = eng.sawtooth.cycle["cycle_id"]
    assert _marker(eng) == int(IdentityFormat.LEGACY)
    # Another legacy call (stored==current): no migration rebuild.
    _next_turn(eng, chat, clock, native=False, i=i)
    assert _last(eng).get("reason") != "key_scheme_migration"
    assert eng.sawtooth.cycle["cycle_id"] == cid
    _shutdown(eng)


def test_legacy_transport_variance_still_drifts(tmp_path):
    # LEGACY keeps OLD DISTINCT semantics: re-delivering a sent message without its
    # platform_message_id changes the key -> host_drift rebuild (no false reuse).
    db = tmp_path / "ld.db"
    clock = Clock()
    eng = _engine(db, clock, native=False)
    chat = []
    i = _grow_until_cycle(eng, chat, clock, native=False)
    edited = [dict(m) for m in chat]
    # Edit the LAST user message — it is inside the frozen sent_keys window (the
    # current turn is always seeded), so a key change here is real drift.
    idx = max(k for k, m in enumerate(edited) if m["role"] == "user")
    edited[idx].pop("platform_message_id", None)  # transport-only variance
    edited.append({"role": "user", "content": "next " + "lorem " * 20, "message_uid": "un"})
    clock.t += 30
    _call(eng, edited, native=False)
    assert _last(eng).get("reason") == "host_drift"
    _shutdown(eng)


def test_native_transport_variance_reuses_no_drift(tmp_path):
    # HERMES_NATIVE + trusted uid: the 69-case fix at select level — re-delivering a
    # sent (frozen-window) message with/without platform_message_id keeps the key ->
    # no false drift. Editing the LAST user message (inside sent_keys) proves it.
    db = tmp_path / "nv.db"
    clock = Clock()
    eng = _engine(db, clock, native=True)
    chat = []
    _grow_until_cycle(eng, chat, clock, native=True)
    assert _marker(eng) == int(IdentityFormat.HERMES_NATIVE_MODEL)
    edited = [dict(m) for m in chat]
    idx = max(k for k, m in enumerate(edited) if m["role"] == "user")
    edited[idx].pop("platform_message_id", None)  # transport-only variance (frozen msg)
    edited.append({"role": "user", "content": "next " + "lorem " * 20, "message_uid": "un"})
    clock.t += 30
    _call(eng, edited, native=True)
    assert _last(eng).get("reason") != "host_drift"  # transport field alone is not drift
    _shutdown(eng)


def test_native_real_content_drift_still_rebuilds(tmp_path):
    # HERMES_NATIVE does NOT hide real semantic drift: changing the content of a
    # frozen-window (last) user message -> host_drift rebuild.
    db = tmp_path / "nd.db"
    clock = Clock()
    eng = _engine(db, clock, native=True)
    chat = []
    _grow_until_cycle(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = max(k for k, m in enumerate(edited) if m["role"] == "user")
    edited[idx]["content"] = "REWRITTEN BY HOST " + edited[idx]["content"]
    edited.append({"role": "user", "content": "next " + "lorem " * 20, "message_uid": "un"})
    clock.t += 30
    _call(eng, edited, native=True)
    assert _last(eng).get("reason") == "host_drift"
    _shutdown(eng)