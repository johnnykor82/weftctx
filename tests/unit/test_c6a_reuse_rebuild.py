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
import time

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceMode, SourceSnapshot, TurnContext, prepare,
)
from weftctx_plugin.weftctx.prompt_builder import PromptBudgetExceeded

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


# --- 6. review fix1: the CONFIGURED deadline bounds try_attach and gates the publish ----

class _SteppingMono:
    """Deterministic monotonic source: EVERY time.monotonic() call advances by `step`
    seconds. Injected via monkeypatch so the try_attach operation duration is a known
    constant (no wall-clock race); AttachDeadline and sawtooth both read time.monotonic."""

    def __init__(self, step=0.05, t0=1000.0):
        self.t = t0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t


def test_prefetch_tight_deadline_gates_publish(cleanup, tmp_path, monkeypatch):
    """Blocker 1 (8d): the coerce-validated configured deadline IS the try_attach
    budget. With context_prepare_attach_deadline_ms=1 and a stepping clock (50 ms
    between op_start and op_now), the operation exceeds the budget INSIDE try_attach
    (TAIL_ONLY), and the expired deadline gates the PUBLISH: the trace is tail-only
    WITHOUT status/candidate_refs -- a late result is never published."""
    clock = Clock()
    host = _host(tmp_path / "q.db", clock, context_prepare_mode_text="prefetch",
                 context_prepare_attach_deadline_ms=1)
    cleanup(host)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    monkeypatch.setattr(time, "monotonic", _SteppingMono(step=0.05))
    spy = _spy_gather(host.engine)
    sent = _run(host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("status") == "none"
                          and t.get("outcome") == "deadline_exceeded_tail_only"
                          and "candidate_refs" not in t for t in traces)
    assert all(t.get("canonical_attached") is False for t in traces)
    joined = [json.dumps(m, ensure_ascii=False) for prompt in sent for m in prompt]
    assert not any("[WEFTCTX RECALL]" in j for j in joined)
    assert not any("[RETRIEVED CONTEXT]" in j for j in joined)


def test_prefetch_default_deadline_publishes_under_same_clock(cleanup, tmp_path, monkeypatch):
    """Control for blocker 1: with the SAME stepping clock (100 ms total operation)
    but the DEFAULT 200 ms deadline, the operation fits and the FULL candidate
    decision publishes as before -- the gating above is caused by the CONFIGURED
    deadline, not by the clock patch itself."""
    clock = Clock()
    host = _host(tmp_path / "r.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    monkeypatch.setattr(time, "monotonic", _SteppingMono(step=0.05))
    spy = _spy_gather(host.engine)
    _run(host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and any(t.get("status") == "full" and t.get("outcome") == "ok"
                          and t.get("candidate_refs") == 1 for t in traces)


# --- 7. review fix1: tail64 + transitive group closure in the optional fallback ---------

def _long_tool_dialogue(turns=45):
    """A >64-message dialogue: user/assistant turns with transitive tool groups
    (assistant call + its tool result, TWO chained groups per tool turn) woven in."""
    chat = []
    for i in range(turns):
        chat.append({"role": "user", "content": f"UM{i:03d} " + "lorem " * 10})
        if i % 5 == 4:
            for cid in (f"ca{i:03d}", f"cb{i:03d}"):
                chat.append({"role": "assistant", "content": "",
                             "tool_calls": [{"id": cid, "type": "function",
                                             "function": {"name": "memory",
                                                          "arguments": "{}"}}]})
                chat.append({"role": "tool", "tool_call_id": cid,
                             "content": f"TM{cid} " + "ipsum " * 10})
        chat.append({"role": "assistant", "content": f"AM{i:03d} " + "dolor " * 10})
    return chat


@pytest.mark.parametrize("mode", ["off", "prefetch"])
def test_optional_fallback_tail64_group_closure(cleanup, tmp_path, mode):
    """Blocker 2 (8b): in the optional mandatory-only fallback (off AND prefetch) the
    rebuild keeps the protected tail (>= the last 64 messages verbatim, contiguous,
    no duplicates) and every kept group closes transitively: no orphan tool result,
    the seed never starts on a tool, and the cut lands on a group boundary -- the
    mandatory part is never truncated for the sake of the tail."""
    assert len(_long_tool_dialogue()) > 64
    clock = Clock()
    # watermarks calibrated to this dialogue (measured: ~21 tokens/message, system+
    # memory ~600): low leaves a seed budget that comfortably covers the last 64
    # messages (~1350 tokens) while still cutting the older part of the dialogue.
    host = _host(tmp_path / f"tail64_{mode}.db", clock, context_prepare_mode_text=mode,
                 assembly_high_watermark_tokens=2500, assembly_low_watermark_tokens=2400,
                 assembly_hard_max_tokens=4500)
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = _long_tool_dialogue()
    clock.t += 30.0
    sent = host.call(list(chat))
    assert spy == []  # NO synchronous optional heavy gather in either mode

    def _same(m, c):  # exact message identity (tool_calls/tool_call_id included)
        return (m.get("role") == c["role"] and m.get("content") == c.get("content")
                and [t["id"] for t in (m.get("tool_calls") or [])]
                == [t["id"] for t in (c.get("tool_calls") or [])]
                and m.get("tool_call_id") == c.get("tool_call_id"))

    # map every sent message back to its (unique) dialogue occurrence
    idx = []
    for m in sent:
        if not isinstance(m, dict):
            continue
        for ci, c in enumerate(chat):
            if _same(m, c):
                idx.append(ci)
                break
    assert idx, "no dialogue messages survived the fallback"
    # contiguous tail, strictly increasing, no duplicates
    assert idx == list(range(idx[0], idx[0] + len(idx)))
    # protected tail: the LAST 64 messages are all kept verbatim ...
    assert len(chat) - idx[0] >= 64
    # ... and a real cut happened (the fallback is not "keep everything")
    assert idx[0] > 0
    # the cut never lands on a tool result: the seed starts on a non-tool message
    assert chat[idx[0]]["role"] != "tool"
    # transitive group closure: every kept tool result has its assistant call kept
    kept = set(idx)
    calls_seen = set()
    for ci in idx:
        m = chat[ci]
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls_seen.update(tc["id"] for tc in m["tool_calls"])
        elif m["role"] == "tool":
            assert m["tool_call_id"] in calls_seen and (ci - 1) in kept, \
                "orphan tool result: group not closed"
    # the mandatory part is intact: current user text + memory block, no recall/
    # retrieved injection (optional retrieval suppressed, tail-only fallback)
    joined = json.dumps(sent, ensure_ascii=False)
    assert chat[-2]["content"] in joined          # last user message verbatim
    assert "[WEFTCTX MEMORY]" in joined
    assert "[WEFTCTX RECALL]" not in joined
    assert "[RETRIEVED CONTEXT]" not in joined


# --- 8. review fix1: hard_cap typed refusal for the mandatory-only fallback -------------

@pytest.mark.parametrize("mode", ["off", "prefetch"])
def test_optional_fallback_hard_cap_typed_refusal(cleanup, tmp_path, mode):
    """Blocker 3 (8c): driving the optional mandatory-only fallback past hard_max
    raises the TYPED PromptBudgetExceeded BEFORE anything is sent or persisted
    (the host falls back to its own messages). In optional mode the cap measures the
    ACTUAL serialized token count of the exact prompt, not the calibrated estimate."""
    clock = Clock()
    hard = 600
    eng = _engine(tmp_path / f"cap_{mode}.db", clock, context_prepare_mode_text=mode,
                  assembly_high_watermark_tokens=400, assembly_low_watermark_tokens=300,
                  assembly_hard_max_tokens=hard)
    host = DummyHost(eng, context_window=WINDOW, system_prompt="OVERHEAD " * 1500)
    host.start("saw")
    cleanup(host)
    eng._trusted_turn_context = _tc()
    spy = _spy_gather(eng)
    clock.t += 30.0
    # mandatory content (system prompt alone >> hard_max) cannot fit even after
    # truncation: the typed refusal must fire before the request goes out
    with pytest.raises(PromptBudgetExceeded) as ei:
        host.call([_big_user(0, words=20)])
    assert ei.value.budget_tokens == hard
    assert ei.value.actual_tokens > hard
    assert host.sent == []          # nothing was sent to the model
    assert spy == []                # and no heavy gather ran on the way
    # the core recorded the typed overflow (raised to host -> host-side fallback)
    assert eng._last_budget_overflow is not None
    assert eng._last_budget_overflow["budget_tokens"] == hard