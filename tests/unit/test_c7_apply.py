"""SPEC-WEFTCTX-05 C7: applying the prepared packet through the real engine path.

Native entry points (DummyHost -> select_context -> sawtooth.select), NOT pure
helper tests. C7 is the ONE point where the packet is applied: after a passing
FULL/PARTIAL decision the refs are resolved with ONE batched store query,
materialized, and durably committed (CAS by generation) -- ONLY a confirmed
commit renders the ephemeral block (``canonical_attached: True``). Covers
AC-05-33b (missing id -> partial apply without error), AC-05-33c (ACL/forget
fail closed on prepare AND attach), AC-05-33e (policy limits; no retroactive
rewrite of a committed override), AC-05-33f (render ephemeral after rights;
voice overflow/rebuild -> safe fallback), AC-05-24a (mode-switch packet rejected
through the real _prefetch_consult) and AC-05-54a (the packet applies only to
the exactly-next admitted user turn; n->n+2 rejected; late attach forbidden at
the admission freeze moment -- the freeze tests live in test_c7_store.py).

Boundary: the production producer of ``_trusted_turn_context`` /
``_prepared_packet`` is the OPEN C10 gate (host adapter) -- these tests inject
the trusted typed context exactly like the C6a suite does.
"""
import dataclasses
import json
import time

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
# ONE consistent module family: the engine (and its sawtooth isinstance checks)
# live under the weftctx_plugin alias -- mixing in the plain weftctx package
# would create a SECOND TurnContext class and silently break the trust check.
from weftctx_plugin.weftctx.admission import StoreBackedGate, TurnOutcome, attach_at_admission
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.prepare_attach import (
    REVISION_UNKNOWN, AttachStatus, PolicyConfig, SourceMode, TurnContext, prepare,
)

WINDOW = 20_000
WM = {"assembly_high_watermark_tokens": 800, "assembly_low_watermark_tokens": 600,
      "assembly_hard_max_tokens": 1800}
PROF, SCOPE = "prof1", "gui"


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def _engine(db, clock=None, **overrides):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **WM, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.observability.trace_path = str(db) + ".trace.jsonl"
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _host(db, clock=None, session="saw", **overrides):
    host = DummyHost(_engine(db, clock, **overrides), context_window=WINDOW,
                     system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start(session)
    return host


def _shutdown(*hosts):
    for host in hosts:
        for attr in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(host.engine, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


def _big_user(i, words=800, uid=None):
    msg = {"role": "user", "content": f"question {i} " + "lorem " * words}
    if uid is not None:
        msg["message_uid"] = uid
    return msg


def _spy_gather(engine):
    calls = []
    orig = engine._gather_retrieval

    def wrapper(msg):
        calls.append(msg)
        return orig(msg)

    engine._gather_retrieval = wrapper
    return calls


def _records(engine):
    with open(engine.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _prefetch_traces(engine):
    return [r for r in _records(engine) if r.get("kind") == "c6a_prefetch_decision"]


def _tc(session="saw", uid="u1", ordinal=1, pred=None,
        source_mode=SourceMode.EXPLICIT_TEXT, **kw):
    base = dict(profile_id=PROF, host_scope=SCOPE, session_id=session,
                durable_uid=uid, predecessor_uid=pred, admission_ordinal=ordinal,
                source_mode=source_mode, cycle_id=0, anchor_key="anchor",
                prefix_keys=("k1",), model="m1", route="r1",
                acl_revision=3, forget_revision=2,
                watermark_high=400, watermark_low=300, hard_max=600,
                turn_id=f"t{ordinal}")
    base.update(kw)
    return TurnContext(**base)


def _config():
    return PolicyConfig(voice_enabled=False, mode_text="prefetch", mode_voice="off")


def _seed_event(store, session, event_id, content):
    store.add_event(session, f"seg_{session}_1", "user_message", "user", content,
                    event_id=event_id)


def _admit_committed(host, uid="u0", ordinal=1):
    """Admit + COMMITTED a turn so a packet has a real committed head."""
    gate = StoreBackedGate.restore(host.engine.store, profile_id=PROF,
                                   host_scope=SCOPE, session_id=host.engine.session_id)
    assert gate.admit(uid=uid, ordinal=ordinal, predecessor_uid=None,
                      turn_id=f"t{ordinal}", source_mode=SourceMode.EXPLICIT_TEXT).admitted
    assert gate.complete(ordinal, TurnOutcome.COMMITTED)
    return gate


def _bind_next(host, gate, packet, status=AttachStatus.FULL):
    """Admission-time attach of the ready packet at the next ordinal."""
    live = _tc(uid="u_next", ordinal=packet.source.source_ordinal + 1,
               pred=packet.source.source_uid,
               prefix_keys=packet.source.prefix_keys + ("k2",))
    res = attach_at_admission(gate, packet, live, _config(), [], 200, time.monotonic())
    assert res.status is status and res.generation
    return live, res


def _run(host, clock, turns, step=30.0):
    chat, sent = [], []
    for i in range(turns):
        chat.append(_big_user(i, words=800 if i == 0 else 20))
        clock.t += step
        sent.append(host.call(list(chat)))
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
    return sent


def _gen_rows(store):
    import sqlite3
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute(
            "SELECT generation_id, status, acl_revision, forget_revision, override_json "
            "FROM admission_generations").fetchall()
    finally:
        conn.close()


# --- AC-05-54a: the packet applies to the exactly-next admitted turn ---------------------

def test_c7_apply_refs_enter_prompt_after_admission(cleanup, tmp_path):
    """The FULLY admitted flow: committed head -> packet bound at the NEXT
    admission -> the real sawtooth path applies it. Refs enter the prompt (the
    rebuild site renders them; the reuse site renders the ephemeral recall),
    the durable commit exists exactly once, and the candidate refs themselves
    are NEVER persisted as canonical content (refs-only, ephemeral render)."""
    clock = Clock()
    host = _host(tmp_path / "apply.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    sid = host.engine.session_id
    _seed_event(store, sid, "ev1", "MEMORY-MARKER-EV1 alpha content")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live, res = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    sent = _run(host, clock, 2)
    traces = _prefetch_traces(host.engine)
    # the rebuild-site consult applied it; the reuse-site consult re-committed
    # idempotently (same generation, no duplicate)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "already_committed"
               for t in traces)
    # refs entered the prompt: rebuild rendered them, reuse rendered the recall
    joined = [json.dumps(m, ensure_ascii=False) for prompt in sent for m in prompt]
    assert any("MEMORY-MARKER-EV1" in j for j in joined)
    assert any("[RETRIEVED CONTEXT]" in j for j in joined)     # rebuild site
    assert any("[WEFTCTX RECALL]" in j and "MEMORY-MARKER-EV1" in j for j in joined)
    # exactly ONE durable confirmed commit under the bound generation
    rows = _gen_rows(store)
    assert [r[0] for r in rows] == [res.generation] and rows[0][1] == "full"
    # refs-only: the candidate ref created NO canonical event row of its own
    conn_events = store.fetch_events_by_ids(["ev1"])
    assert len(conn_events) == 1 and conn_events["ev1"]["content"].startswith("MEMORY-MARKER")


def test_c7_apply_missing_id_partial_without_error(cleanup, tmp_path):
    """AC-05-33b: a ref whose id is absent from the store (revoked/deleted)
    drops out -- the attach stays PARTIAL and NEVER fails; only the resolved
    ref is materialized, committed and rendered."""
    clock = Clock()
    host = _host(tmp_path / "partial.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    sid = host.engine.session_id
    _seed_event(store, sid, "ev1", "MEMORY-MARKER-EV1 present")
    _seed_event(store, sid, "ev3", "MEMORY-MARKER-EV3 present")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    # ev2 exists as a ref but NOT in the store; ev9 is flagged missing at prepare
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"},
                           {"event_id": "ev2", "message_key": "mk2"},
                           {"message_key": "mk9"}], "hint", limit=5)
    live, res = _bind_next(host, gate, packet, status=AttachStatus.PARTIAL)
    # ev9 missing -> PARTIAL at the admission bind, no error
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    sent = _run(host, clock, 1)                      # the rebuild-site consult applies
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    rows = _gen_rows(store)
    assert len(rows) == 1 and rows[0][1] == "partial"
    override = json.loads(rows[0][4])
    assert [r["event_id"] for r in override["refs"]] == ["ev1"]   # ev2 dropped (absent)
    joined = json.dumps(sent, ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined and "ev2" not in joined


def test_c7_apply_n_plus_2_rejected_never_late(cleanup, tmp_path):
    """AC-05-54a: with the admission in place, a packet whose successor is two
    ordinals away is still rejected by the claim -- never n->n+2, nothing
    applied, no durable commit."""
    clock = Clock()
    host = _host(tmp_path / "n2.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"}], "hint", limit=5)
    live = _tc(uid="u_next", ordinal=src.admission_ordinal + 2, pred="u0",
               prefix_keys=("k1", "k2"))
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    _run(host, clock, 2)
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "not_immediate_successor"
                          and t.get("canonical_attached") is False for t in traces)
    assert _gen_rows(store) == []


# --- AC-05-24a: mode-switch packet rejected through the real consult ---------------------

def test_c7_mode_switch_packet_rejected_via_consult(cleanup, tmp_path):
    """A packet prepared in TEXT whose live admission arrived as VOICE is
    rejected in the REAL integration (trace ``source_mode_changed``) -- the
    one-shot packet of the previous mode never applies."""
    clock = Clock()
    host = _host(tmp_path / "modeswitch.db", clock, context_prepare_mode_text="prefetch",
                 context_prepare_voice_enabled=True, context_prepare_mode_voice="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1")
    src = _tc(uid="u0", ordinal=1)                      # TEXT prepare
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"}], "hint", limit=5)
    live = _tc(uid="u_next", ordinal=2, pred="u0", source_mode=SourceMode.VOICE,
               prefix_keys=("k1", "k2"))                # VOICE admission
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    _run(host, clock, 2)
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "source_mode_changed"
                          and t.get("canonical_attached") is False for t in traces)
    assert _gen_rows(store) == []


# --- AC-05-33c: ACL/forget fail closed on prepare AND attach -----------------------------

def test_c7_acl_attach_revision_change_fail_closed(cleanup, tmp_path):
    """A rights change between the admission bind and the consult: the attach
    fails closed (tail-only), the bound generation never commits."""
    clock = Clock()
    host = _host(tmp_path / "acl_attach.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"}], "hint", limit=5)
    live, res = _bind_next(host, gate, packet)
    revoked = dataclasses.replace(live, acl_revision=4)   # ACL moved after the bind
    host.engine._trusted_turn_context = revoked
    host.engine._prepared_packet = packet
    _run(host, clock, 2)
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "acl_forget_revision_changed_fail_closed"
                          and t.get("canonical_attached") is False for t in traces)
    assert _gen_rows(store) == []


def test_c7_acl_prepare_invalid_revision_fail_closed(cleanup, tmp_path):
    """A packet prepared with an unknown/invalid ACL revision (the prepare side
    was not trustworthy) fails closed at the attach -- nothing is read or applied."""
    clock = Clock()
    host = _host(tmp_path / "acl_prep.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1")
    src = _tc(uid="u0", ordinal=1, acl_revision=REVISION_UNKNOWN)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"}], "hint", limit=5)
    live = _tc(uid="u_next", ordinal=2, pred="u0", prefix_keys=("k1", "k2"))
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    _run(host, clock, 2)
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "acl_forget_revision_invalid_fail_closed"
                          and t.get("canonical_attached") is False for t in traces)
    assert _gen_rows(store) == []


# --- AC-05-33e: policy limits; no retroactive rewrite of a committed override ------------

def test_c7_no_retroactive_rewrite_after_commit(cleanup, tmp_path):
    """After a confirmed commit, a later rights change makes the NEXT consult
    fail closed -- but the already-committed generation and its materialization
    are NOT retroactively rewritten (no retro rewrite of committed state)."""
    clock = Clock()
    host = _host(tmp_path / "retro.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    sid = host.engine.session_id
    _seed_event(store, sid, "ev1", "MEMORY-MARKER-EV1")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"}], "hint", limit=5)
    live, res = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    host.call(list(chat))                               # rebuild consult -> commit
    chat.append({"role": "assistant", "content": "answer 0 " + "ipsum " * 20})
    before = _gen_rows(store)
    assert len(before) == 1 and before[0][2] == 3 and before[0][3] == 2
    # a rights change afterwards: the next consult fails closed ...
    host.engine._trusted_turn_context = dataclasses.replace(live, forget_revision=5)
    chat.append(_big_user(1, words=20))
    clock.t += 30.0
    host.call(list(chat))                               # a new user turn -> reuse consult
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is False
               and t.get("outcome") == "acl_forget_revision_changed_fail_closed"
               for t in traces)
    # ... and the committed generation is intact (not rewritten, not revoked retroactively)
    assert _gen_rows(store) == before


# --- AC-05-33f: voice overflow/rebuild -> safe fallback (no synchronous heavy) ------------

def test_c7_voice_overflow_safe_fallback(cleanup, tmp_path):
    """A VOICE admission whose message overflows forces the rebuild in the voice
    prefetch mode: NO synchronous heavy retrieve runs, the fallback is the
    mandatory tail-only content, and nothing attaches (packet absent)."""
    clock = Clock()
    host = _host(tmp_path / "voice.db", clock, context_prepare_mode_text="prefetch",
                 context_prepare_voice_enabled=True, context_prepare_mode_voice="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1")
    spy = _spy_gather(host.engine)
    live = _tc(uid="u1", ordinal=1, source_mode=SourceMode.VOICE)
    host.engine._trusted_turn_context = live
    # one VOICE message far beyond the hard cap -> the overflow rebuild shape
    sent = host.call([_big_user(0, words=2500)])
    assert spy == []                                    # no synchronous heavy retrieve
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "packet_absent_tail_only"
                          and t.get("canonical_attached") is False for t in traces)
    joined = json.dumps(sent, ensure_ascii=False)
    assert "[WEFTCTX MEMORY]" in joined                 # mandatory memory block intact
    assert "[RETRIEVED CONTEXT]" not in joined         # tail-only fallback
    assert "[WEFTCTX RECALL]" not in joined
    assert _gen_rows(store) == []


def test_c7_policy_off_suppresses_apply(cleanup, tmp_path):
    """The policy limit holds end to end: with mode off, even a fully admitted
    bound packet is never consulted nor applied (deliberate suppression)."""
    clock = Clock()
    host = _host(tmp_path / "off.db", clock, context_prepare_mode_text="off")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1"}], "hint", limit=5)
    live, _ = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    spy = _spy_gather(host.engine)
    sent = _run(host, clock, 2)
    assert spy == []
    assert _prefetch_traces(host.engine) == []         # no consult under off at all
    assert _gen_rows(store) == []
    joined = [json.dumps(m, ensure_ascii=False) for prompt in sent for m in prompt]
    assert not any("MEMORY-MARKER-EV1" in j for j in joined)