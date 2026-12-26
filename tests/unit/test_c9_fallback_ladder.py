"""SPEC-WEFTCTX-05 C-9a: fallback ladder rungs + the visible static tail-only hint
(REQ-05-32; AC-05-32a/b).

Integration acceptance on top of the ALREADY ACCEPTED C6a/C7 foundation (the
harnesses are reused from test_c6a_reuse_rebuild / test_c7_apply, not
reimplemented). One explicit ladder table (AC-05-32a):

1. deep rung     — prefetch + admitted ready packet: the C7 confirmed durable
                   attach renders the recall; the fallback hint is ABSENT.
2. partial rung  — LOCKED (C-9b owns it): the config key
                   ``context_prepare_partial_rrf`` stays default False with NO
                   consumer; these tests only prove the rung is unreachable
                   while the key is false (AC-05-32b).
3. tail-only rung — prefetch + every typed tail-only outcome (packet absent /
                   deadline exceeded / decision error / not ready): the ONE
                   static hint (TAIL_ONLY_FALLBACK_HINT) is visible to the agent
                   in the assembled prompt on BOTH optional-retrieval sites —
                   the rebuild site carries it in the frozen memory block (P1),
                   the reuse site adds the turn-header copy only while the
                   prompt does not carry it yet (at most ONE copy per assembled
                   prompt) — idempotent on reuse passes; no synchronous heavy
                   gather.
4. none rung     — off: no consult, no hint, auto retrieval suppressed, manual
                   memory tools keep working.

Inline and shadow never see the hint (their bytes stay exactly as before; the
C5/C8 golden baselines are untouched). AC-05-32c (own WeftCtx gold gate) is
deliberately NOT asserted here — it is a separate artifact/experiment owned by
C-9b, not a unit-test row.

Native entry points (DummyHost -> select_context -> sawtooth.select), NOT pure
helper tests. The production-side ``_trusted_turn_context`` / ``_prepared_packet``
stay injected mocks exactly like the C6a/C7 suites (the producer is the open C10
gate).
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
    _records,
    _shutdown,
    _spy_gather,
    _SteppingMono,
    _tc,
)
from test_c7_apply import (
    _admit_committed,
    _bind_next,
    _seed_event,
)
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket,
    SourceSnapshot,
    prepare,
)
from weftctx_plugin.weftctx.sawtooth import TAIL_ONLY_FALLBACK_HINT as HINT

PROF_HINT_FREE = ("[WEFTCTX RECALL]", "[RETRIEVED CONTEXT]")


@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


def _turns(chat, host, clock, turns, step=30.0):
    """Same shape as test_c6a `_run`, but the chat is returned so a reuse pass can
    re-send the exact same conversation (idempotency check)."""
    sent = []
    for i in range(turns):
        chat.append(_big_user(i, words=800 if i == 0 else 20))
        clock.t += step
        sent.append(host.call(list(chat)))
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
    return sent


def _joined(prompt):
    return json.dumps(prompt, ensure_ascii=False)


# --- rung 1: deep — confirmed attach renders the recall, NO hint -------------------------

def test_ladder_rung1_deep_attach_renders_recall_no_hint(cleanup, tmp_path):
    """The FULLY admitted flow (as in test_c7_apply): committed head -> packet
    bound at the NEXT admission -> the real sawtooth path applies it. The refs
    enter the prompt as the rendered recall and the fallback hint is ABSENT —
    a valid packet attached means no degradation to announce."""
    clock = Clock()
    host = _host(tmp_path / "c9_deep.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    sid = host.engine.session_id
    _seed_event(store, sid, "ev1", "MEMORY-MARKER-EV1 alpha content")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live, _res = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    chat = []
    sent = _turns(chat, host, clock, 2)
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    joined_all = _joined(sent)
    assert "MEMORY-MARKER-EV1" in joined_all        # the attached ref rendered
    assert "[WEFTCTX RECALL]" in joined_all         # the ephemeral recall block
    assert HINT not in joined_all                   # deep/full attach: NO hint
    assert HINT not in _joined(sent[0])             # the deep REBUILD prompt: NO hint


# --- rung 3: tail-only — the static hint is visible, once, idempotent ---------------------

def test_ladder_rung3_rebuild_first_turn_shows_hint_once(cleanup, tmp_path):
    """REVIEW fix1: the FIRST turn of a session is the rebuild. Prefetch with NO
    packet: the rebuild-site tail-only fallback surfaces the ONE static hint in
    the assembled prompt EXACTLY ONCE (frozen memory block P1) — the agent
    learns about the degradation already on the first turn, not only at the
    next reuse header. No recall/retrieved block, no synchronous heavy gather."""
    clock = Clock()
    host = _host(tmp_path / "c9_rebuild.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    clock.t += 30.0
    sent = host.call([_big_user(0, words=800)])     # first call -> rebuild
    assert spy == []
    recs = [r for r in _records(host.engine) if r.get("kind") == "call"]
    assert recs and recs[-1]["call_mode"] == "sawtooth_rebuild"
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "packet_absent_tail_only"
                          and t.get("canonical_attached") is False for t in traces)
    joined = _joined(sent)
    assert joined.count(HINT) == 1                  # visible on the rebuild, exactly once
    assert "[WEFTCTX MEMORY]" in joined             # mandatory memory block intact
    for marker in PROF_HINT_FREE:
        assert marker not in joined


def test_ladder_rung3_tail_only_hint_visible_once_and_idempotent(cleanup, tmp_path):
    """Prefetch with NO packet: every consult is the typed packet_absent_tail_only
    fallback; the ONE static hint is visible to the agent in the assembled prompt
    exactly once (the rebuild-site P1 copy; the reuse header adds none while the
    prompt already carries it), no recall/retrieved block, no synchronous heavy
    gather -- and re-sending the SAME conversation (a reuse pass / retry) re-sends
    identical bytes with the hint still exactly once (no duplication)."""
    clock = Clock()
    host = _host(tmp_path / "c9_tail.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []                                # no synchronous heavy gather
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "packet_absent_tail_only"
                          and t.get("canonical_attached") is False for t in traces)
    assert HINT in _joined(sent[-1])                # hint visible in the assembled prompt
    assert _joined(sent[-1]).count(HINT) == 1       # exactly once, static text
    for marker in PROF_HINT_FREE:
        assert marker not in _joined(sent[-1])
    # idempotent on reuse passes: the SAME conversation as of the last user turn
    # re-sent (a retry/resume reuse pass) -> identical bytes, hint still once
    sent_again = host.call(list(chat[:-1]))
    assert _joined(sent_again) == _joined(sent[-1])
    assert _joined(sent_again).count(HINT) == 1


def test_ladder_reuse_header_hint_when_p1_carries_none(cleanup, tmp_path):
    """REVIEW fix1 (both sites, one copy): a cycle whose rebuild was a CONFIRMED
    deep attach carries NO hint in the frozen P1; when a LATER reuse consult
    fails closed (rights change) that reuse tail-only outcome surfaces the hint
    as the turn-header copy -- exactly once, and still never twice in the same
    prompt."""
    clock = Clock()
    host = _host(tmp_path / "c9_deep_then_tail.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    _seed_event(store, host.engine.session_id, "ev1", "MEMORY-MARKER-EV1 alpha content")
    gate = _admit_committed(host)
    src = _tc(uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live, _res = _bind_next(host, gate, packet)
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    sent0 = host.call(list(chat))                    # rebuild: deep attach, commit
    chat.append({"role": "assistant", "content": "answer 0 " + "ipsum " * 20})
    assert HINT not in _joined(sent0)                # deep rebuild: no hint in P1
    # a rights change after the bind: the NEXT reuse consult fails closed
    host.engine._trusted_turn_context = dataclasses.replace(live, forget_revision=5)
    chat.append(_big_user(1, words=20))
    clock.t += 30.0
    sent1 = host.call(list(chat))                    # reuse: tail-only -> header copy
    traces = _prefetch_traces(host.engine)
    assert any(t.get("canonical_attached") is False
               and t.get("outcome") == "acl_forget_revision_changed_fail_closed"
               for t in traces)
    assert HINT in _joined(sent1)
    assert _joined(sent1).count(HINT) == 1           # header copy, still exactly once


def test_ladder_rung3_deadline_exceeded_still_shows_hint(cleanup, tmp_path, monkeypatch):
    """deadline_exceeded_tail_only (the configured deadline gates the publish) is
    still a tail-only fallback: the hint is visible, no recall block."""
    clock = Clock()
    host = _host(tmp_path / "c9_deadline.db", clock,
                 context_prepare_mode_text="prefetch",
                 context_prepare_attach_deadline_ms=1)
    cleanup(host)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    monkeypatch.setattr(time, "monotonic", _SteppingMono(step=0.05))
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("status") == "none"
                          and t.get("outcome") == "deadline_exceeded_tail_only"
                          for t in traces)
    assert HINT in _joined(sent[-1])
    assert _joined(sent[-1]).count(HINT) == 1
    assert "[WEFTCTX RECALL]" not in _joined(sent[-1])


def test_ladder_rung3_not_ready_still_shows_hint(cleanup, tmp_path):
    """prepare_not_ready_tail_only (heavy_done=False) is a tail-only fallback:
    the hint is visible, nothing waits on the previous package."""
    clock = Clock()
    host = _host(tmp_path / "c9_notready.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    src = _tc(uid="u0", ordinal=1)
    unready = PreparedPacket(source=SourceSnapshot.from_context(src), refs=(),
                             heavy_done=False, created_at=0.0)
    host.engine._prepared_packet = unready
    host.engine._trusted_turn_context = _live_for(unready)
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and any(t.get("status") == "tail_only"
                          and t.get("outcome") == "prepare_not_ready_tail_only"
                          for t in traces)
    assert HINT in _joined(sent[-1])
    assert _joined(sent[-1]).count(HINT) == 1


def test_ladder_rung3_decision_error_still_shows_hint(cleanup, tmp_path, monkeypatch):
    """decision_error_tail_only (the consult itself raised) is a tail-only
    fallback: the hint is visible and the request is never failed by it."""
    clock = Clock()
    host = _host(tmp_path / "c9_err.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    import weftctx_plugin.weftctx.sawtooth as saw_mod

    def _boom(*args, **kwargs):
        raise RuntimeError("injected consult failure")

    monkeypatch.setattr(saw_mod, "try_attach", _boom)
    packet = _ready_packet()
    host.engine._prepared_packet = packet
    host.engine._trusted_turn_context = _live_for(packet)
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    traces = _prefetch_traces(host.engine)
    assert traces and all(t.get("outcome") == "decision_error_tail_only"
                          and t.get("canonical_attached") is False for t in traces)
    assert HINT in _joined(sent[-1])
    assert _joined(sent[-1]).count(HINT) == 1


# --- rung 4: none (manual) — off: no consult, no hint, manual tools alive ----------------

def test_ladder_rung4_off_manual_no_hint(cleanup, tmp_path):
    """Off (the manual-search rung): NO prefetch consult, NO fallback hint
    (deliberate suppression, not a fallback), auto retrieval suppressed, and
    the manual memory tools keep answering."""
    clock = Clock()
    host = _host(tmp_path / "c9_off.db", clock, context_prepare_mode_text="off")
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert spy == []
    assert _prefetch_traces(host.engine) == []
    joined_all = _joined(sent)
    assert HINT not in joined_all                   # off: no fallback hint
    assert "[WEFTCTX RECALL]" not in joined_all
    assert "question 1" in joined_all               # mandatory tail intact
    assert isinstance(host.engine.tools.handle_tool_call(
        "recall_recent", {"turns": 1}, host.engine.session_id), str)


# --- inline / shadow: the hint NEVER appears (legacy bytes unchanged) ---------------------

@pytest.mark.parametrize("mode", ["inline", "shadow"])
def test_hint_absent_inline_and_shadow(cleanup, tmp_path, mode):
    """Inline (legacy) and shadow (= the same canonical bytes as inline) keep
    the exact legacy synchronous path: the synchronous gather still runs and
    the fallback hint is NEVER injected (golden baselines stay valid)."""
    clock = Clock()
    host = _host(tmp_path / f"c9_{mode}.db", clock, context_prepare_mode_text=mode)
    cleanup(host)
    host.engine._trusted_turn_context = _tc()
    spy = _spy_gather(host.engine)
    chat = []
    sent = _turns(chat, host, clock, 2)
    assert len(spy) >= 1                            # legacy synchronous retrieval preserved
    assert _prefetch_traces(host.engine) == []
    assert HINT not in _joined(sent)


# --- rung 2: partial RRF LOCKED — default off, unreachable while false (C-9b owns it) ----

def test_partial_rrf_key_default_off(cleanup, tmp_path):
    """AC-05-32b: the partial rung stays behind a default-FALSE config key."""
    clock = Clock()
    host = _host(tmp_path / "c9_cfg.db", clock)
    cleanup(host)
    assert host.engine.config.get("context_prepare_partial_rrf") is False


def test_partial_rrf_false_rung_unreachable(cleanup, tmp_path):
    """With the key explicitly false (== the default) the partial rung is
    UNREACHABLE: a prefetch fallback run is byte-identical to a run without the
    key (no consumer exists; the ladder outcomes are unchanged), so nothing
    behind the false key can activate. The rung itself is C-9b's scope."""
    clock_a, clock_b = Clock(), Clock()
    host_a = _host(tmp_path / "c9_prrf_default.db", clock_a,
                   context_prepare_mode_text="prefetch")
    host_b = _host(tmp_path / "c9_prrf_false.db", clock_b,
                   context_prepare_mode_text="prefetch",
                   context_prepare_partial_rrf=False)
    cleanup(host_a, host_b)
    for h in (host_a, host_b):
        h.engine._trusted_turn_context = _tc()
    chat_a, chat_b = [], []
    sent_a = _turns(chat_a, host_a, clock_a, 2)
    sent_b = _turns(chat_b, host_b, clock_b, 2)
    # the key changes NOTHING while false: identical prompts, identical typed outcomes
    assert [_joined(p) for p in sent_a] == [_joined(p) for p in sent_b]
    outcomes_a = [t.get("outcome") for t in _prefetch_traces(host_a.engine)]
    outcomes_b = [t.get("outcome") for t in _prefetch_traces(host_b.engine)]
    assert outcomes_a and outcomes_a == outcomes_b
    assert all(o == "packet_absent_tail_only" for o in outcomes_b)