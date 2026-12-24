"""C6a: shared reuse/rebuild policy routing + safe mandatory-tail fallback
(REQ-05-34, AC-05-34a..d).

Native engine/sawtooth entry points (real select via DummyHost -> select_context ->
sawtooth.select), NOT pure helper tests. Covers both actual optional-retrieval
sites: reuse (new user header -> _turn_recall) and rebuild (_rebuild -> _retrieve).

C6a boundaries (gates): prepared refs are candidate ONLY -- no canonical optional
attach (C7 owns the confirmed atomic materialization); no new queue/background job;
no real heavy dispatch; absent/unknown/untrusted metadata -> exact legacy inline.
"""
import json

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceMode, SourceSnapshot, TurnContext, prepare,
)

WINDOW = 20_000
# watermarks tuned to this harness: the FIRST (800-word) call rebuilds (estimate
# ~820 >= high), rebuild total stays under hard, later small turns exercise reuse
WM = {"assembly_high_watermark_tokens": 800, "assembly_low_watermark_tokens": 600,
      "assembly_hard_max_tokens": 1800}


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
    # the default trace log is a global PLUGIN_DIR file shared across tests;
    # isolate it per test DB so trace assertions are clean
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
    """Count synchronous _gather_retrieval calls (the optional heavy gather)."""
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
    base = dict(profile_id="prof1", host_scope="gui", session_id=session,
                durable_uid=uid, predecessor_uid=pred, admission_ordinal=ordinal,
                source_mode=source_mode, cycle_id=0, anchor_key="anchor",
                prefix_keys=("k1",), model="m1", route="r1",
                acl_revision=3, forget_revision=2,
                watermark_high=400, watermark_low=300, hard_max=600,
                turn_id=f"t{ordinal}")
    base.update(kw)
    return TurnContext(**base)


def _ready_packet(session="saw", **kw):
    src = _tc(session=session, uid="u0", ordinal=1, **kw)
    events = [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}]
    return prepare(src, events, "hint", limit=5)


def _live_for(packet, session="saw", ordinal=None, **kw):
    """A live TurnContext that is the packet's immediate successor (claim-valid)."""
    src = packet.source
    return _tc(session=session, uid="u_next",
               ordinal=src.source_ordinal + 1 if ordinal is None else ordinal,
               pred=src.source_uid, source_mode=src.source_mode,
               cycle_id=src.cycle_id, anchor_key=src.anchor_key,
               prefix_keys=src.prefix_keys + ("k2",), model=src.model, route=src.route,
               acl_revision=src.acl_revision, forget_revision=src.forget_revision, **kw)


def _run(host, clock, turns, step=30.0):
    """One model call per user message; grows the chat (first message big enough
    to rebuild, later ones small so the reuse path fires). Returns sent prompts."""
    chat, sent = [], []
    for i in range(turns):
        chat.append(_big_user(i, words=800 if i == 0 else 20))
        clock.t += step
        sent.append(host.call(list(chat)))
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
    return sent


# --- 1. absent / unknown / untrusted metadata -> exact legacy inline -------------------

def test_no_trusted_context_legacy_inline(cleanup, tmp_path):
    """Absent metadata (no injected typed context) -> UNKNOWN -> legacy inline:
    the synchronous legacy gather still runs (exact old behavior)."""
    clock = Clock()
    host = _host(tmp_path / "a.db", clock)
    cleanup(host)
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert len(spy) >= 1  # legacy synchronous retrieval preserved


def test_explicit_inline_mode_legacy_unchanged(cleanup, tmp_path):
    """Trusted text context + mode_text=inline -> legacy inline path."""
    clock = Clock()
    host = _host(tmp_path / "b.db", clock, context_prepare_mode_text="inline")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert len(spy) >= 1


def test_unknown_source_mode_legacy_inline(cleanup, tmp_path):
    """Trusted context but source_mode=UNKNOWN -> legacy inline even with prefetch."""
    clock = Clock()
    host = _host(tmp_path / "c.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc(source_mode=SourceMode.UNKNOWN)
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert len(spy) >= 1
    assert _prefetch_traces(host.engine) == []  # no optional consult at all


def test_voice_opt_in_false_legacy_inline(cleanup, tmp_path):
    """Voice with the opt-in boolean false -> legacy inline regardless of mode_voice."""
    clock = Clock()
    host = _host(tmp_path / "d.db", clock,
                 context_prepare_mode_voice="prefetch")  # voice_enabled default False
    cleanup(host)
    host.engine._trusted_turn_context = _tc(source_mode=SourceMode.VOICE)
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert len(spy) >= 1
    assert _prefetch_traces(host.engine) == []


# --- 2. shadow = the same canonical bytes/state as inline -------------------------------

def test_shadow_canonical_identical_to_inline(cleanup, tmp_path):
    clock_a, clock_b = Clock(), Clock()
    host_a = _host(tmp_path / "e_inline.db", clock_a, context_prepare_mode_text="inline")
    host_b = _host(tmp_path / "e_shadow.db", clock_b, context_prepare_mode_text="shadow")
    cleanup(host_a, host_b)
    host_a.engine._trusted_turn_context = _tc()
    host_b.engine._trusted_turn_context = _tc()
    spy_a, spy_b = _spy_gather(host_a.engine), _spy_gather(host_b.engine)
    sent_a = _run(host_a, clock_a, 3)
    sent_b = _run(host_b, clock_b, 3)
    # shadow runs the SAME legacy synchronous recall (not a second path, no experiment)
    assert len(spy_a) == len(spy_b) and len(spy_a) >= 1
    # canonical bytes identical
    assert sent_a == sent_b
    # canonical store state identical (overrides)
    sid = host_a.engine.session_id
    ov_a = host_a.engine.store.load_message_overrides(sid, host_a.engine.sawtooth.cycle["cycle_id"])
    ov_b = host_b.engine.store.load_message_overrides(sid, host_b.engine.sawtooth.cycle["cycle_id"])
    assert ov_a == ov_b
    # no optional-mode consult under shadow (it is the legacy path)
    assert _prefetch_traces(host_b.engine) == []


# --- 3. explicit off suppresses optional auto retrieval ONLY ----------------------------

def test_off_suppresses_auto_gather_mandatory_intact(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "f.db", clock, context_prepare_mode_text="off")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    sent = _run(host, clock, 2)
    # NO synchronous optional heavy gather anywhere (reuse + rebuild)
    assert spy == []
    # mandatory content intact: rebuild happened, memory block + state present,
    # current user text present, NO recall/retrieved blocks
    joined = [json.dumps(m, ensure_ascii=False) for prompt in sent for m in prompt]
    assert any("[WEFTCTX MEMORY]" in j for j in joined)
    assert not any("[WEFTCTX RECALL]" in j for j in joined)
    assert not any("[RETRIEVED CONTEXT]" in j for j in joined)
    assert any("question 1" in j for j in joined)
    # sawtooth state writes still happen (cycle persisted, progress updated)
    row = host.engine.store.load_latest_assembly_cycle(host.engine.session_id)
    assert row is not None
    assert int(row["progress"].get("calls", 0)) >= 1
    # no prefetch consult under off (deliberate suppression, not a fallback)
    assert _prefetch_traces(host.engine) == []


def test_off_preserves_writes_and_manual_recall(cleanup, tmp_path):
    """Off suppresses optional AUTO retrieval only: ingestion/writes and the
    manual recall path (store queries) remain fully functional."""
    clock = Clock()
    host = _host(tmp_path / "g.db", clock, context_prepare_mode_text="off")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    transcript = [_big_user(0), {"role": "assistant", "content": "ok " + "lorem " * 30}]
    host.replay(transcript)
    assert spy == []
    # ordinary recall/write: the turn was ingested into the store
    assert host.engine.store.count_events(host.engine.session_id) > 0
    # manual tools: the recall tool surface still answers from the store
    res = host.engine.tools.handle_tool_call("recall_recent", {"turns": 1},
                                             host.engine.session_id)
    assert isinstance(res, str)


def test_off_preserves_b_execution_state_header(cleanup, tmp_path):
    """Trusted enabled explicit off keeps the B execution-state header (layout only);
    only the optional recall inside the header is suppressed."""
    clock = Clock()
    host = _host(tmp_path / "h.db", clock, context_prepare_mode_text="off",
                 layout_tail_state=True)
    cleanup(host)
    host.engine._trusted_turn_context = _tc(uid="u1")
    spy = _spy_gather(host.engine)
    chat = [_big_user(0, uid="u1")]
    clock.t += 30.0
    sent1 = host.call(list(chat))
    chat.append({"role": "assistant", "content": "answer " + "ipsum " * 20})
    chat.append(_big_user(1, words=20, uid="u2"))
    clock.t += 30.0
    sent2 = host.call(list(chat))
    joined = json.dumps(sent2[-1], ensure_ascii=False) + json.dumps(sent2[0], ensure_ascii=False)
    assert "[WEFTCTX TURN STATE" in joined  # B header preserved
    assert "[WEFTCTX RECALL]" not in joined  # optional recall suppressed
    assert spy == []


# --- 4. prefetch: no synchronous heavy gather; typed candidate-only consult -------------

def test_prefetch_no_packet_safe_fallback(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "i.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    sent = _run(host, clock, 2)
    # NO synchronous optional heavy gather (reuse + rebuild)
    assert spy == []
    joined = [json.dumps(m, ensure_ascii=False) for prompt in sent for m in prompt]
    assert not any("[WEFTCTX RECALL]" in j for j in joined)
    assert not any("[RETRIEVED CONTEXT]" in j for j in joined)
    # mandatory fallback intact: current user text + memory state present
    assert any("question 1" in j for j in joined)
    assert any("[WEFTCTX MEMORY]" in j for j in joined)
    # explicit typed fallback decision, candidate only, never canonical
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "packet_absent_tail_only" for t in traces)
    assert all(t.get("canonical_attached") is False for t in traces)


def test_prefetch_ready_packet_candidate_only_no_canonical(cleanup, tmp_path):
    """A claim-valid ready packet yields a FULL candidate decision in the trace, but
    C6a never materializes canonical state (C7): no override, no recall block."""
    clock = Clock()
    host = _host(tmp_path / "j.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    spy = _spy_gather(host.engine)
    sent = _run(host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and any(t.get("status") == "full" and t.get("outcome") == "ok"
                          for t in traces)
    assert all(t.get("canonical_attached") is False for t in traces)
    # no canonical attach: no recall/retrieved blocks, no materialized override
    joined = [json.dumps(m, ensure_ascii=False) for prompt in sent for m in prompt]
    assert not any("[WEFTCTX RECALL]" in j for j in joined)
    assert not any("[RETRIEVED CONTEXT]" in j for j in joined)
    for ov in host.engine.sawtooth.overrides.values():
        assert "generation_id" not in ov and "durable_uid" not in ov


def test_prefetch_n_plus_2_rejected_never_late(cleanup, tmp_path):
    """A packet whose immediate successor is two ordinals away is rejected (never
    n->n+2, never late); the mandatory-tail fallback still holds."""
    clock = Clock()
    host = _host(tmp_path / "k.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet, ordinal=packet.source.source_ordinal + 2)
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("status") == "none"
                          and t.get("outcome") == "not_immediate_successor" for t in traces)
    assert all(t.get("canonical_attached") is False for t in traces)


def test_prefetch_not_ready_packet_tail_only(cleanup, tmp_path):
    """An unready heavy prepare (heavy_done=False) -> typed tail-only fallback,
    never waits on the previous package."""
    clock = Clock()
    host = _host(tmp_path / "l.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    src = _tc(uid="u0", ordinal=1)
    unready = PreparedPacket(source=SourceSnapshot.from_context(src), refs=(),
                             heavy_done=False, created_at=0.0)
    host.engine._prepared_packet = unready
    host.engine._trusted_turn_context = _live_for(unready)
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and any(t.get("status") == "tail_only"
                          and t.get("outcome") == "prepare_not_ready_tail_only" for t in traces)


def test_same_turn_tool_loop_no_gather_groups_intact(cleanup, tmp_path):
    """Same-turn tool progression (assistant call + tool result) fires NO new header
    and NO gather; the mandatory user/tool groups stay in the prompt."""
    clock = Clock()
    host = _host(tmp_path / "m.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = [_big_user(0)]
    clock.t += 30.0
    sent1 = host.call(list(chat))  # rebuild
    chat.append({"role": "assistant", "content": "",
                 "tool_calls": [{"id": "call_1", "type": "function",
                                 "function": {"name": "memory", "arguments": "{}"}}]})
    chat.append({"role": "tool", "tool_call_id": "call_1", "content": "tool result " + "x" * 50})
    clock.t += 30.0
    sent2 = host.call(list(chat))  # same-turn tool step: no new user occurrence
    assert spy == []
    roles = [m.get("role") for m in sent2 if isinstance(m, dict)]
    assert "tool" in roles and "user" in roles  # mandatory groups intact
    assert any("question 0" in json.dumps(m, ensure_ascii=False) for m in sent2)


def test_rebuild_prefetch_no_retrieve_no_retrieved_block(cleanup, tmp_path):
    """A legitimate rebuild (H crossing) in prefetch performs NO synchronous
    _retrieve and keeps the mandatory tail-only memory block."""
    clock = Clock()
    host = _host(tmp_path / "n.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    sent = host.call([_big_user(0, words=800)])  # first call -> rebuild
    assert spy == []
    joined = json.dumps(sent, ensure_ascii=False)
    assert "[WEFTCTX MEMORY]" in joined       # mandatory memory block
    assert "[RETRIEVED CONTEXT]" not in joined  # tail-only fallback
    assert "question 0" in joined             # current user preserved
    modes = [r.get("call_mode") for r in _records(host.engine) if r.get("kind") == "call"]
    assert "sawtooth_rebuild" in modes


def test_rebuild_inline_still_retrieves(cleanup, tmp_path):
    """Control: the SAME rebuild in the legacy inline mode still runs the
    synchronous retrieval (exact old behavior)."""
    clock = Clock()
    host = _host(tmp_path / "o.db", clock, context_prepare_mode_text="inline")
    cleanup(host)
    spy = _spy_gather(host.engine)
    host.call([_big_user(0, words=800)])
    assert len(spy) >= 1


# --- 5. rollback to the old mode: no effects --------------------------------------------

def test_rollback_to_inline_after_prefetch(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "p.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat, sent = [], []
    sent += _run_to(chat, host, clock, 1)
    assert spy == []  # prefetch: no gather
    snapshot = [json.dumps(p, ensure_ascii=False, sort_keys=True) for p in sent]
    # rollback: config back to inline -> legacy synchronous retrieval resumes
    host.engine.config._config["context_prepare_mode_text"] = "inline"
    sent += _run_to(chat, host, clock, 1, start=1)
    assert len(spy) >= 1
    # previously sent prompts are NOT retroactively changed
    assert [json.dumps(p, ensure_ascii=False, sort_keys=True) for p in sent[:1]] == snapshot


def _run_to(chat, host, clock, turns, start=0):
    sent = []
    for i in range(start, start + turns):
        chat.append(_big_user(i, words=800 if i == 0 else 20))
        clock.t += 30.0
        sent.append(host.call(list(chat)))
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
    return sent