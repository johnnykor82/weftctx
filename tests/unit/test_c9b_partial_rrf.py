"""SPEC-WEFTCTX-05 C-9b: the partial RRF rung behind context_prepare_partial_rrf
(REQ-05-32; AC-05-32a/b; C-DETAIL C-9).

Consumer gates (orchestrator decisions 2026-12-26):
- flag true + the deep packet did NOT assemble (packet absent / prepare not
  ready): ONE bounded Index.search_hybrid (semantic+FTS5 fused RRF, NO
  reranker, current session+segment only, live-tail ids excluded) renders the
  ephemeral recall block on BOTH optional-retrieval sites; the typed outcome is
  partial_rrf_attached / partial_rrf_empty_tail_only, ALWAYS
  canonical_attached: False; NO durable commit/materialize; the tail-only hint
  is ABSENT on a successful partial (the partial is a rung ABOVE tail-only).
- flag true + confirmed deep attach: deep wins, the partial rung never fires.
- flag true + deadline exceeded / decision error / ACL-forget fail-closed:
  NO partial, the ordinary tail-only hint stays.
- flag true + empty (or failing) search_hybrid: ordinary tail-only (hint),
  no recall block, the request never fails.
- flag false: the rung is UNREACHABLE and behaviour is byte-identical (the
  locked AC-05-32b tests in test_c9_fallback_ladder stay green).

Native entry points (DummyHost -> select_context -> sawtooth.select), harnesses
reused from test_c6a_reuse_rebuild / test_c7_apply, never reimplemented.
"""
import dataclasses
import json
import time

import pytest

# Foundation harnesses (accepted suites): reuse their helpers, never reimplement.
from test_c6a_reuse_rebuild import (
    Clock,
    _big_user,
    _host,
    _live_for,
    _prefetch_traces,
    _ready_packet,
    _shutdown,
    _spy_gather,
    _SteppingMono,
    _tc,
)
from test_c7_apply import (
    _admit_committed,
    _bind_next,
    _gen_rows,
    _seed_event,
)
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket,
    SourceSnapshot,
    prepare,
)
from weftctx_plugin.weftctx.sawtooth import PARTIAL_RRF_TOP_K
from weftctx_plugin.weftctx.sawtooth import TAIL_ONLY_FALLBACK_HINT as HINT

MARKER = "MEMORY-MARKER-RRF"


@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


def _turns(chat, host, clock, turns, step=30.0):
    """Same shape as test_c6a `_run`: the first (big) turn rebuilds, later
    small turns exercise the reuse site."""
    sent = []
    for i in range(turns):
        chat.append(_big_user(i, words=800 if i == 0 else 20))
        clock.t += step
        sent.append(host.call(list(chat)))
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
    return sent


def _joined(prompt):
    return json.dumps(prompt, ensure_ascii=False)


def _seed_rrf_event(host, event_id="evQ"):
    """A memory event whose text lexically matches the turn queries
    ('question N lorem ...'), inside the engine's CURRENT segment."""
    _seed_event(host.engine.store, host.engine.session_id, event_id,
                f"{MARKER} question lorem целевой факт")


def _spy_hybrid(engine):
    """Record search_hybrid calls: the partial rung must use it with the
    bounded top-K and the CURRENT session+segment scope only."""
    calls = []
    orig = engine.indexer.search_hybrid

    def wrapper(*a, **k):
        calls.append((a, k))
        return orig(*a, **k)

    engine.indexer.search_hybrid = wrapper
    return calls


def _spy_reranker(engine):
    """The partial rung must NEVER touch the reranker stage."""
    calls = []
    router = engine.context_router
    orig_rerank, orig_search = router._rerank, router.rerank_search
    router._rerank = lambda *a, **k: (calls.append("_rerank"), orig_rerank(*a, **k))[1]
    router.rerank_search = lambda *a, **k: (calls.append("rerank_search"), orig_search(*a, **k))[1]
    return calls


# --- the partial rung fires when the deep packet did NOT assemble -------------------------

def test_partial_rrf_true_packet_absent_rebuild_and_reuse(cleanup, tmp_path):
    """Flag true + prefetch + NO packet (packet_absent_tail_only): the bounded
    partial RRF pool renders on BOTH sites (rebuild P1 candidates, reuse recall
    block), scoped to the current session+segment with the bounded top-K, NO
    reranker, NO heavy gather, NO durable commit -- and the tail-only hint is
    ABSENT (a successful partial is a rung ABOVE tail-only)."""
    clock = Clock()
    host = _host(tmp_path / "c9b_absent.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)
    _seed_rrf_event(host)
    hybrid = _spy_hybrid(host.engine)
    rerank = _spy_reranker(host.engine)
    spy = _spy_gather(host.engine)
    host.engine._trusted_turn_context = _tc()      # no packet -> packet_absent
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []                               # never the synchronous heavy gather
    assert rerank == []                            # the partial rung NEVER reranks
    sid, seg = host.engine.session_id, host.engine.current_segment_id
    assert hybrid, "the partial rung must consult search_hybrid"
    for _, k in hybrid:
        assert k.get("top_k") == PARTIAL_RRF_TOP_K          # bounded top-K
        assert k.get("session_ids") == [sid]                # current session only
        assert k.get("segment_id") == seg                   # current segment only
    joined_all = _joined(sent)
    assert MARKER in joined_all                            # the partial pool rendered
    assert "[WEFTCTX RECALL]" in _joined(sent[1])          # reuse-site recall block
    assert HINT not in joined_all                          # successful partial: NO hint
    traces = _prefetch_traces(host.engine)
    assert any(t.get("outcome") == "partial_rrf_attached"
               and t.get("canonical_attached") is False for t in traces)
    assert _gen_rows(host.engine.store) == []              # NO durable commit/materialize


def test_partial_rrf_true_not_ready_fires_partial(cleanup, tmp_path):
    """prepare_not_ready_tail_only (heavy_done=False) is the SECOND eligible
    outcome: the partial rung fires there too (typed outcome, no canonical
    state, no hint)."""
    clock = Clock()
    host = _host(tmp_path / "c9b_notready.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)
    _seed_rrf_event(host)
    src = _tc(uid="u0", ordinal=1)
    unready = PreparedPacket(source=SourceSnapshot.from_context(src), refs=(),
                             heavy_done=False, created_at=0.0)
    host.engine._prepared_packet = unready
    host.engine._trusted_turn_context = _live_for(unready)
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    joined_all = _joined(sent)
    assert MARKER in joined_all
    assert HINT not in joined_all
    traces = _prefetch_traces(host.engine)
    assert any(t.get("outcome") == "prepare_not_ready_tail_only" for t in traces)
    assert any(t.get("outcome") == "partial_rrf_attached"
               and t.get("canonical_attached") is False for t in traces)
    assert _gen_rows(host.engine.store) == []


# --- deep attach wins: the partial rung never fires ---------------------------------------

def test_partial_rrf_true_deep_attach_wins(cleanup, tmp_path):
    """Flag true + a CONFIRMED deep attach: deep has priority, the partial pool
    is never consulted/rendered, no hint."""
    clock = Clock()
    host = _host(tmp_path / "c9b_deep.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-DEEP alpha content")
    _seed_rrf_event(host)                    # a partial-eligible hit EXISTS, unused
    hybrid = _spy_hybrid(host.engine)
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live, _res = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    chat = []
    sent = _turns(chat, host, clock, 2)
    joined_all = _joined(sent)
    assert "MEMORY-MARKER-DEEP" in joined_all         # the deep attach rendered
    assert MARKER not in joined_all                   # the partial pool never rendered
    assert hybrid == []                               # search_hybrid never consulted
    assert HINT not in joined_all
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is True for t in traces)
    assert all(not str(t.get("outcome", "")).startswith("partial_rrf") for t in traces)


# --- fail-closed / broken outcomes: NO partial, ordinary tail-only hint -------------------

def test_partial_rrf_true_deadline_exceeded_no_partial(cleanup, tmp_path, monkeypatch):
    """deadline_exceeded_tail_only: NO partial (the deadline already expired),
    the ordinary tail-only hint stays, no recall block."""
    clock = Clock()
    host = _host(tmp_path / "c9b_deadline.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True,
                 context_prepare_attach_deadline_ms=1)
    cleanup(host)
    _seed_rrf_event(host)
    hybrid = _spy_hybrid(host.engine)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    monkeypatch.setattr(time, "monotonic", _SteppingMono(step=0.05))
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    assert hybrid == []                               # the partial rung never ran
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "deadline_exceeded_tail_only"
                          for t in traces)
    joined = _joined(sent[-1])
    assert HINT in joined
    assert MARKER not in joined
    assert "[WEFTCTX RECALL]" not in joined


def test_partial_rrf_true_decision_error_no_partial(cleanup, tmp_path, monkeypatch):
    """decision_error_tail_only (the consult itself raised): NO partial, the
    request is never failed, the ordinary hint stays."""
    clock = Clock()
    host = _host(tmp_path / "c9b_err.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)
    _seed_rrf_event(host)
    import weftctx_plugin.weftctx.sawtooth as saw_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("injected consult failure")

    monkeypatch.setattr(saw_mod, "try_attach", _boom)
    hybrid = _spy_hybrid(host.engine)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    assert hybrid == []
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "decision_error_tail_only"
                          and t.get("canonical_attached") is False for t in traces)
    joined = _joined(sent[-1])
    assert HINT in joined
    assert MARKER not in joined


def test_partial_rrf_true_acl_forget_fail_closed_no_partial(cleanup, tmp_path):
    """acl_forget_revision_changed_fail_closed (rights change after the bind):
    NO partial, the ordinary hint stays as the reuse header copy."""
    clock = Clock()
    host = _host(tmp_path / "c9b_acl.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-DEEP alpha content")
    _seed_rrf_event(host)                    # a partial-eligible hit EXISTS, unused
    hybrid = _spy_hybrid(host.engine)
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live, _res = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    sent0 = host.call(list(chat))             # rebuild: deep attach, commit
    assert HINT not in _joined(sent0)         # deep rebuild: no hint in P1
    chat.append({"role": "assistant", "content": "answer 0 " + "ipsum " * 20})
    # a rights change after the bind: the NEXT reuse consult fails closed
    host.engine._trusted_turn_context = dataclasses.replace(live, forget_revision=5)
    chat.append(_big_user(1, words=20))
    clock.t += 30.0
    sent1 = host.call(list(chat))             # reuse: tail-only -> header hint
    assert hybrid == []                               # the partial rung never ran
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is False
               and t.get("outcome") == "acl_forget_revision_changed_fail_closed"
               for t in traces)
    assert HINT in _joined(sent1)
    assert _joined(sent1).count(HINT) == 1
    assert MARKER not in _joined(sent1)
    assert "[WEFTCTX RECALL]" not in _joined(sent1)


# --- empty / failing search_hybrid: fail-safe back to ordinary tail-only ------------------

def test_partial_rrf_true_empty_search_tail_only(cleanup, tmp_path, monkeypatch):
    """Flag true + an EMPTY search_hybrid result: ordinary tail-only (the hint,
    no recall block) and the typed partial_rrf_empty_tail_only outcome."""
    clock = Clock()
    host = _host(tmp_path / "c9b_empty.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)
    monkeypatch.setattr(host.engine.indexer, "search_hybrid", lambda *a, **k: [])
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert any(t.get("outcome") == "partial_rrf_empty_tail_only"
               and t.get("canonical_attached") is False for t in traces)
    joined = _joined(sent[-1])
    assert HINT in joined
    assert joined.count(HINT) == 1
    assert "[WEFTCTX RECALL]" not in joined


def test_partial_rrf_true_search_error_fails_safe(cleanup, tmp_path):
    """A RAISING search_hybrid never fails the request: ordinary tail-only
    (the hint) and the typed partial_rrf_empty_tail_only outcome."""
    clock = Clock()
    host = _host(tmp_path / "c9b_errhybrid.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_partial_rrf=True)
    cleanup(host)

    def _boom(*a, **k):
        raise RuntimeError("injected hybrid failure")

    host.engine.indexer.search_hybrid = _boom
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert any(t.get("outcome") == "partial_rrf_empty_tail_only"
               and t.get("canonical_attached") is False for t in traces)
    joined = _joined(sent[-1])
    assert HINT in joined
    assert "[WEFTCTX RECALL]" not in joined