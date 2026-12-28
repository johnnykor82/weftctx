"""SPEC-WEFTCTX-09 REQ-09-03 / AC-09-03: native / legacy_compress key-scheme boundary.

A host ``engine.compress()`` call (``caller="legacy_compress"``, non-native request
path) inside a session with an ACTIVE native cycle (stored snapshot ``key_scheme``
2 or 3) must NOT trigger ``key_scheme_migration``, must NOT rewrite the stored
snapshot to LEGACY=1 and must NOT change the epoch. Compaction stays a legitimate
rebuild boundary: changed history/prefix rebuilds once under the active native
scheme; the next native ``select_context`` does not run ``key_scheme_migration``.
Genuine LEGACY/generic sessions (stored scheme LEGACY, no native cycle) keep the
current LEGACY behavior.
"""
from __future__ import annotations

import json
import sqlite3

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.observability import Observability
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.sawtooth import IdentityFormat

V1 = IdentityFormat.LEGACY
V2 = IdentityFormat.HERMES_NATIVE
V3 = IdentityFormat.HERMES_NATIVE_MODEL

SID = "nl-boundary-session"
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


def _call(eng, chat, native, caller=None, system_prompt="SYSTEM PROMPT"):
    current = next((m["content"] for m in reversed(chat)
                    if m["role"] == "user" and str(m.get("content", "")).strip()), "")
    kwargs = {"caller": caller} if caller is not None else {}
    return eng.sawtooth.select(host_messages=chat, conversation=chat, request_prefix=[],
                               system_prompt=system_prompt, current_user_message=current,
                               native_request_path=native, **kwargs)


def _grow_until_cycle(eng, chat, clock, max_turns=80):
    i = len(chat) // 2
    while eng.sawtooth.cycle is None and i < max_turns:
        chat.append(_msg(i, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat, native=True)
        chat.append(_reply(i))
        clock.t += 1
        i += 1
    assert eng.sawtooth.cycle is not None, "no cycle formed"
    return i


def _calls(eng):
    try:
        with open(eng.observability.trace_path, encoding="utf-8") as f:
            return [r for r in (json.loads(l) for l in f if l.strip()) if r.get("kind") == "call"]
    except FileNotFoundError:
        return []


def _last(eng):
    calls = _calls(eng)
    return calls[-1] if calls else {}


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
    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute("SELECT snapshot_json FROM assembly_state WHERE session_id=? AND cycle_id=?",
                           (SID, cid)).fetchone()
        snap = json.loads(row[0])
        snap["key_scheme"] = value
        conn.execute("UPDATE assembly_state SET snapshot_json=? WHERE session_id=? AND cycle_id=?",
                     (json.dumps(snap, ensure_ascii=False, sort_keys=True), SID, cid))
        conn.commit()
    finally:
        conn.close()


# --- scheme 3 active native cycle ------------------------------------------

def test_legacy_compress_scheme3_keeps_epoch_and_reuse(tmp_path):
    db = tmp_path / "s3.db"
    clock = Clock()
    eng = _engine(db, clock, V3)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        cid = eng.sawtooth.cycle["cycle_id"]
        assert _marker(eng) == int(V3)

        # Unchanged conversation through the legacy_compress caller: no migration,
        # no LEGACY snapshot, no rebuild at all (cycle continues under scheme 3).
        _call(eng, chat, native=False, caller="legacy_compress")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert rec.get("call_mode") == "sawtooth_reuse", rec
        assert _marker(eng) == int(V3)
        assert eng.sawtooth.cycle["cycle_id"] == cid

        # Next native select_context continues under scheme 3 without migration.
        chat.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat, native=True, caller="select_context")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V3)
        assert eng.sawtooth.cycle["cycle_id"] == cid
    finally:
        _shutdown(eng)


def test_legacy_compress_scheme3_changed_history_rebuilds_once_under_v3(tmp_path):
    db = tmp_path / "s3c.db"
    clock = Clock()
    eng = _engine(db, clock, V3)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        cid = eng.sawtooth.cycle["cycle_id"]
        assert _marker(eng) == int(V3)

        # Compaction changed the history/prefix (older turns replaced by a summary).
        compacted = [m for m in chat if m["role"] != "assistant"] + [
            {"role": "assistant", "content": "compacted summary of earlier turns"}]
        compacted.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        before = len(_calls(eng))
        clock.t += 30
        _call(eng, compacted, native=False, caller="legacy_compress")
        new_calls = _calls(eng)[before:]
        rebuilds = [c for c in new_calls if c.get("call_mode") == "sawtooth_rebuild"]
        assert len(rebuilds) == 1, new_calls
        assert rebuilds[0].get("reason") == "host_drift", rebuilds[0]
        assert rebuilds[0].get("reason") != "key_scheme_migration"
        assert _marker(eng) == int(V3)
        cid2 = eng.sawtooth.cycle["cycle_id"]
        assert cid2 == cid + 1

        # Next native select_context: no key_scheme_migration, epoch still 3.
        compacted.append(_reply(i))
        compacted.append(_msg(i + 1, words=20, uid=f"u{i + 1}", pmid=f"pm-{i + 1}"))
        clock.t += 30
        _call(eng, compacted, native=True, caller="select_context")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V3)
    finally:
        _shutdown(eng)


def test_legacy_compress_scheme3_real_model_change_still_drifts(tmp_path):
    db = tmp_path / "s3d.db"
    clock = Clock()
    eng = _engine(db, clock, V3)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        assert _marker(eng) == int(V3)
        # Real model-visible content change is NOT masked by the boundary.
        edited = [dict(m) for m in chat]
        idx = max(k for k, m in enumerate(edited) if m["role"] == "user")
        edited[idx]["content"] = edited[idx]["content"] + " edited model text"
        edited.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, edited, native=False, caller="legacy_compress")
        rec = _last(eng)
        assert rec.get("reason") == "host_drift", rec
        assert rec.get("call_mode") == "sawtooth_rebuild", rec
        assert _marker(eng) == int(V3)
    finally:
        _shutdown(eng)


def test_legacy_compress_integration_via_process_context_callers(tmp_path):
    """core._process_context_messages must forward caller so the boundary applies
    on the real engine.compress() -> select() path."""
    db = tmp_path / "int.db"
    clock = Clock()
    eng = _engine(db, clock, V3)
    chat = []
    try:
        _grow_until_cycle(eng, chat, clock)
        assert _marker(eng) == int(V3)
        eng._process_context_messages(
            [dict(m) for m in chat], current_tokens=None, assemble=True,
            caller="legacy_compress")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V3)
    finally:
        _shutdown(eng)


# --- stored scheme 2 (compatibility with 2 -> 3 upgrade) -------------------

def test_legacy_compress_scheme2_keeps_v2_then_native_migrates_2_to_3_once(tmp_path):
    db = tmp_path / "s2.db"
    clock = Clock()
    eng = _engine(db, clock, V2)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        assert _marker(eng) == int(V2)
        eng.sawtooth.clock = clock
    finally:
        _shutdown(eng)

    # Adapter now declares scheme 3, stored cycle is v2: legacy_compress keeps v2
    # (no migration to LEGACY=1, snapshot not rewritten).
    eng3 = _engine(db, clock, V3)
    try:
        _call(eng3, chat, native=False, caller="legacy_compress")
        rec = _last(eng3)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng3) == int(V2)

        # Next native select_context performs the ONE legitimate 2 -> 3 upgrade.
        chat.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng3, chat, native=True, caller="select_context")
        rec = _last(eng3)
        assert rec.get("reason") == "key_scheme_migration", rec
        assert rec.get("detail") == {"from": int(V2), "to": int(V3)}
        assert _marker(eng3) == int(V3)

        # Following native call: no migration, cycle continues under v3.
        chat.append(_reply(i))
        chat.append(_msg(i + 1, words=20, uid=f"u{i + 1}", pmid=f"pm-{i + 1}"))
        clock.t += 30
        _call(eng3, chat, native=True, caller="select_context")
        rec = _last(eng3)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng3) == int(V3)
    finally:
        _shutdown(eng3)


def test_legacy_compress_scheme2_under_v2_adapter_continues_without_migration(tmp_path):
    db = tmp_path / "s2b.db"
    clock = Clock()
    eng = _engine(db, clock, V2)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        cid = eng.sawtooth.cycle["cycle_id"]
        assert _marker(eng) == int(V2)
        _call(eng, chat, native=False, caller="legacy_compress")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V2)
        assert eng.sawtooth.cycle["cycle_id"] == cid
        chat.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat, native=True, caller="select_context")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V2)
        assert eng.sawtooth.cycle["cycle_id"] == cid
    finally:
        _shutdown(eng)


# --- generic / LEGACY sessions unchanged -----------------------------------

def test_generic_legacy_session_behavior_unchanged(tmp_path):
    db = tmp_path / "leg.db"
    clock = Clock()
    eng = _engine(db, clock, V1)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        cid = eng.sawtooth.cycle["cycle_id"]
        assert _marker(eng) == int(V1)
        _call(eng, chat, native=False, caller="legacy_compress")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V1)
        assert eng.sawtooth.cycle["cycle_id"] == cid
        # The generic (LEGACY-declaring) host stays on LEGACY on subsequent calls.
        chat.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng, chat, native=True, caller="select_context")
        rec = _last(eng)
        assert rec.get("reason") != "key_scheme_migration", rec
        assert _marker(eng) == int(V1)
        assert eng.sawtooth.cycle["cycle_id"] == cid
    finally:
        _shutdown(eng)


def test_rollback_without_legacy_compress_caller_still_migrates(tmp_path):
    # Generic host rollback (not engine.compress): non-native select without the
    # legacy_compress caller keeps the existing one-cycle migration to LEGACY.
    db = tmp_path / "rb.db"
    clock = Clock()
    eng = _engine(db, clock, V3)
    chat = []
    try:
        i = _grow_until_cycle(eng, chat, clock)
        assert _marker(eng) == int(V3)
    finally:
        _shutdown(eng)

    eng2 = _engine(db, clock, V1)
    try:
        chat.append(_msg(i, words=20, uid=f"u{i}", pmid=f"pm-{i}"))
        clock.t += 30
        _call(eng2, chat, native=False, caller=None)
        rec = _last(eng2)
        assert rec.get("reason") == "key_scheme_migration", rec
        assert rec.get("detail") == {"from": int(V3), "to": int(V1)}
        assert _marker(eng2) == int(V1)
    finally:
        _shutdown(eng2)
