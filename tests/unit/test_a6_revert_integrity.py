"""SPEC-WEFTCTX-05 A-6: revert-integrity + select negative tool controls with TRUSTED
UID+pmid (review addendum Astra No.12) + epoch-migration data integrity (AC-05-05, AC-05-07).

Two things this file adds beyond A-3/A-7:
  1. A-3 proves tool-field drift on the CONSERVATIVE path (tool messages without a trusted
     UID -> projection never applies). A-7 covers key-format hash coverage. MISSING piece
     (Astra No.12): tool-field negative controls on the NATIVE path where the tool message
     CARRIES a trusted message_uid + platform_message_id — proving the transport-only
     projection (which drops pmid/message_id from the identity key) still does NOT hide a
     real semantic tool change, and that a pmid-only variance on a trusted-UID tool message
     does NOT drift (the fix works for tool messages too).
  2. Epoch-migration data integrity: a key_scheme migration (legacy<->native) must preserve
     the OLD cycle's history, its sent_keys/seed_keys byte-for-byte, and persisted override
     keys+hashes — NOT only the cycle id. Event/override identity is immutable across the
     epoch transition (old baseline code reading the new epoch is covered separately by the
     disposable revert == adbf41e byte-identical check + stable schema: key_scheme is an
     additive snapshot field an old reader ignores).

Synthetic lorem/tool content only — no real data, no production UIDs. Same harness as
tests/unit/test_a3_negative_drift.py / test_identity_key_scheme_scoping.py.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.sawtooth import IdentityFormat, message_key
from weftctx_plugin.observability import Observability

SID = "a6-integrity-session"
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
        eng._identity_key_scheme = lambda: int(IdentityFormat.HERMES_NATIVE)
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


def _tool_msg(i, uid, pmid, content=None, arguments=None, call_id=None, name="terminal"):
    """assistant tool_call message CARRYING a trusted UID + platform_message_id."""
    return {"role": "assistant", "content": "", "message_uid": uid, "platform_message_id": pmid,
            "tool_calls": [{"id": call_id or f"c{i}", "type": "function",
                            "function": {"name": name,
                                         "arguments": arguments or json.dumps({"i": i})}}]}


def _tool_result_msg(i, uid, pmid, content=None, call_id=None, name="terminal"):
    """tool result message CARRYING a trusted UID + platform_message_id."""
    return {"role": "tool", "tool_call_id": call_id or f"c{i}", "name": name,
            "message_uid": uid, "platform_message_id": pmid,
            "content": content if content is not None else "out " * 40}


def _grow_tools_with_uid(eng, chat, clock, native, max_turns=80):
    """user(uid,pmid) -> assistant tool_call(uid,pmid) -> tool result(uid,pmid) -> assistant done."""
    i = len(chat) // 2
    while eng.sawtooth.cycle is None and i < max_turns:
        chat.append({"role": "user", "content": f"question {i} " + "lorem " * 60,
                     "message_uid": f"u{i}", "platform_message_id": f"pm-u{i}"})
        clock.t += 30
        _call(eng, chat, native)
        chat.append(_tool_msg(i, f"tu{i}", f"pm-t{i}"))
        chat.append(_tool_result_msg(i, f"tr{i}", f"pm-r{i}"))
        clock.t += 5
        _call(eng, chat, native)
        chat.append({"role": "assistant", "content": f"done {i} " + "ipsum " * 20})
        clock.t += 1
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed (tools+uid)"
    return i


def _frozen_idx(chat, eng, native, pred):
    """Index of the LAST message satisfying pred whose key is in the frozen sent_keys window."""
    prog = (eng.sawtooth.cycle.get("progress") or {}) if eng.sawtooth.cycle else {}
    sent = prog.get("sent_keys") or []
    scheme = int(IdentityFormat.HERMES_NATIVE) if native else int(IdentityFormat.LEGACY)
    best = None
    for k, m in enumerate(chat):
        if not pred(m):
            continue
        uid = m.get("message_uid")
        key = message_key(m, uid if isinstance(uid, str) else None,
                          int(IdentityFormat.HERMES_NATIVE) if native else int(IdentityFormat.LEGACY))
        if key in sent:
            best = k
    return best


def _assert_native_drift(eng, edited, native=True):
    before_cycle = eng.sawtooth.cycle["cycle_id"]
    _call(eng, edited, native)
    rec = _last(eng)
    assert rec.get("reason") == "host_drift", f"expected host_drift, got {rec.get('reason')}"
    assert rec.get("call_mode") == "sawtooth_rebuild"
    assert eng.sawtooth.cycle["cycle_id"] == before_cycle + 1


# --- 1. select negative tool controls with TRUSTED UID+pmid (NATIVE path) --------

def test_native_tool_result_content_drift_with_trusted_uid_pmid(tmp_path):
    db = tmp_path / "t1.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_tools_with_uid(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_idx(edited, eng, True, lambda m: m["role"] == "tool")
    assert idx is not None, "no frozen tool result (trusted uid) in sent_keys"
    assert edited[idx].get("message_uid") and edited[idx].get("platform_message_id")
    edited[idx]["content"] = "TAMPERED " + edited[idx]["content"]
    _assert_native_drift(eng, edited)
    _shutdown(eng)


def test_native_tool_call_arguments_drift_with_trusted_uid_pmid(tmp_path):
    db = tmp_path / "t2.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_tools_with_uid(eng, chat, clock, native=True)
    edited = [dict(m) for m in chat]
    idx = _frozen_idx(edited, eng, True,
                      lambda m: m["role"] == "assistant" and m.get("tool_calls"))
    assert idx is not None, "no frozen assistant tool_call (trusted uid) in sent_keys"
    assert edited[idx].get("message_uid") and edited[idx].get("platform_message_id")
    edited[idx]["tool_calls"][0]["function"]["arguments"] = json.dumps({"tampered": 1})
    _assert_native_drift(eng, edited)
    _shutdown(eng)


def test_native_tool_pmid_only_variance_does_not_drift_with_trusted_uid(tmp_path):
    """Positive control (AC-05-02c) on the NATIVE path: a tool message carrying a trusted
    UID whose platform_message_id alone varies must NOT drift (projection drops pmid)."""
    db = tmp_path / "t3.db"; clock = Clock()
    eng = _engine(db, clock, native=True); chat = []
    _grow_tools_with_uid(eng, chat, clock, native=True)
    # re-present with the tool result's pmid CHANGED only (semantic content untouched)
    edited = [dict(m) for m in chat]
    idx = _frozen_idx(edited, eng, True, lambda m: m["role"] == "tool")
    assert idx is not None
    edited[idx]["platform_message_id"] = "pm-RID-CHANGED"
    before_cycle = eng.sawtooth.cycle["cycle_id"]
    _call(eng, edited, native=True)
    rec = _last(eng)
    assert rec.get("reason") != "host_drift", f"pmid-only variance must not drift, got {rec.get('reason')}"
    assert rec.get("call_mode") == "sawtooth_reuse"
    assert eng.sawtooth.cycle["cycle_id"] == before_cycle  # cycle unchanged (reuse)
    _shutdown(eng)


# --- 2. epoch-migration data integrity (UID/override/hash immutable) ------------

def _cycles(db):
    c = sqlite3.connect(str(db))
    try:
        return {r[0] for r in c.execute("SELECT cycle_id FROM assembly_state WHERE session_id=?", (SID,))}
    finally:
        c.close()


def _cycle_keys(db, cid):
    c = sqlite3.connect(str(db))
    try:
        row = c.execute("SELECT progress_json, snapshot_json FROM assembly_state "
                        "WHERE session_id=? AND cycle_id=?", (SID, cid)).fetchone()
    finally:
        c.close()
    prog = json.loads(row[0]) if row and row[0] else {}
    snap = json.loads(row[1]) if row and row[1] else {}
    return (tuple(prog.get("sent_keys") or []), tuple(snap.get("seed_keys") or []))


def _override_fingerprint(db, cid):
    """{message_key: sha256(canonical(message))} for a cycle — key+hash identity, no payload."""
    c = sqlite3.connect(str(db))
    try:
        rows = c.execute("SELECT message_key, message_json FROM message_overrides "
                         "WHERE session_id=? AND cycle_id=?", (SID, cid)).fetchall()
    finally:
        c.close()
    fp = {}
    for key, mjson in rows:
        try:
            msg = json.loads(mjson)
        except Exception:
            msg = mjson
        fp[key] = hashlib.sha256(json.dumps(msg, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    return fp


def _set_raw_marker(db, cid, value):
    c = sqlite3.connect(str(db))
    try:
        row = c.execute("SELECT snapshot_json FROM assembly_state WHERE session_id=? AND cycle_id=?",
                        (SID, cid)).fetchone()
        snap = json.loads(row[0]) if row and row[0] else {}
        if value is None:
            snap.pop("key_scheme", None)
        else:
            snap["key_scheme"] = value
        c.execute("UPDATE assembly_state SET snapshot_json=? WHERE session_id=? AND cycle_id=?",
                  (json.dumps(snap), SID, cid))
        c.commit()
    finally:
        c.close()


def test_migration_preserves_cycle_history_keys_and_override_identity(tmp_path):
    db = tmp_path / "mig.db"; clock = Clock()
    # LEGACY cycle with tool messages (trusted uid) -> overrides get persisted
    eng = _engine(db, clock, native=False); chat = []
    i = _grow_tools_with_uid(eng, chat, clock, native=False)
    cid1 = eng.sawtooth.cycle["cycle_id"]
    # persist a known override on cid1 (turn_header kind) with a stable key+message
    ovr_key = f"u{ i-1 }:deadbeef"
    eng.sawtooth._store_override(ovr_key, "turn_header", {"role": "user", "content": "HEADER"})
    sent1, seed1 = _cycle_keys(db, cid1)
    ovr1 = _override_fingerprint(db, cid1)
    assert ovr_key in ovr1, "test precondition: override persisted on cid1"
    _shutdown(eng)

    # UPGRADE to native -> ONE key_scheme_migration rebuild (new cycle cid2)
    eng2 = _engine(db, clock, native=True)
    chat.append({"role": "user", "content": "next " + "lorem " * 20,
                 "message_uid": f"u{i}", "platform_message_id": f"pm-u{i}"})
    clock.t += 30
    _call(eng2, chat, native=True)
    rec = _last(eng2)
    assert rec.get("reason") == "key_scheme_migration"
    cid2 = eng2.sawtooth.cycle["cycle_id"]
    assert cid2 == cid1 + 1

    # INTEGRITY: old cycle history preserved; cid1 sent_keys/seed_keys byte-identical;
    # cid1 override key+hash identity UNCHANGED (not rewritten to the native scheme).
    assert cid1 in _cycles(db) and cid2 in _cycles(db), "old cycle history must survive migration"
    sent1b, seed1b = _cycle_keys(db, cid1)
    assert (sent1b, seed1b) == (sent1, seed1), "cid1 sent_keys/seed_keys must be immutable"
    ovr1b = _override_fingerprint(db, cid1)
    assert ovr1b == ovr1, "cid1 override key+hash identity must be immutable across the epoch"
    assert ovr1b.get(ovr_key) == ovr1[ovr_key], "specific old override key+hash unchanged"
    _shutdown(eng2)


def test_rollback_to_legacy_preserves_native_cycle_identity(tmp_path):
    db = tmp_path / "rb.db"; clock = Clock()
    eng = _engine(db, clock, native=False); chat = []
    i = _grow_tools_with_uid(eng, chat, clock, native=False)
    _shutdown(eng)
    eng2 = _engine(db, clock, native=True)
    chat.append({"role": "user", "content": "m " + "lorem " * 20,
                 "message_uid": f"u{i}", "platform_message_id": f"pm-m"})
    clock.t += 30
    _call(eng2, chat, native=True)   # migrate legacy -> native
    cid_native = eng2.sawtooth.cycle["cycle_id"]
    sent_n, seed_n = _cycle_keys(db, cid_native)
    _shutdown(eng2)

    # ROLLBACK: legacy host meets the native cycle -> ONE migration back; native-era
    # cycle identity (sent_keys/seed_keys) must be preserved, not rewritten.
    eng3 = _engine(db, clock, native=False)
    chat.append({"role": "user", "content": "back " + "lorem " * 20,
                 "message_uid": f"u{i+1}", "platform_message_id": f"pm-b"})
    clock.t += 30
    _call(eng3, chat, native=False)
    assert _last(eng3).get("reason") == "key_scheme_migration"
    assert cid_native in _cycles(db), "native-era cycle history must survive rollback"
    sent_nb, seed_nb = _cycle_keys(db, cid_native)
    assert (sent_nb, seed_nb) == (sent_n, seed_n), "native cycle keys immutable across rollback"
    _shutdown(eng3)