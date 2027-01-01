"""Minimal-scheme contract tests (owner decision 2026-12-26 19:25 MSK,
TASK 2026-12-26-weftctx05-minimal-impl1).

The owner's minimal scheme for PREFETCH:
  - the packet is prepared AFTER the previous turn's answer (off the request
    path -- WeftCtx must never delay the core/LLM);
  - it is handed over immediately on the NEXT turn (n+1);
  - if the packet is not ready, do NOT wait: the old build is cancelled and a
    new one is built for the new turn (WEFTCTX-08: the query is the CURRENT
    message only -- the uncovered-turn catch-up window is removed);
  - the attached recall block must be HONEST about the one-turn lag (n+1 note)
    and must tell the agent to use memory search when data is insufficient;
  - inline (flag off) stays byte-for-byte the legacy behaviour (C-8).

Covers:
  (a) the n+1 staleness note in the PREFETCH attached recall;
  (b) inline byte-for-byte: no note, legacy recall untouched;
  (c) the prepare-job is non-blocking: on_turn_complete does not hold the
      lifecycle lock during retrieval and the next select_context does not
      queue behind the job (tail-only, then the packet lands and applies);
  (d) cancellation/rebuild: a new admission invalidates the in-flight job --
      the old result is never published (no overwrite, no N+2 packet) and the
      new build runs for the new turn;
  (e) WEFTCTX-08: the build query is the CURRENT message only (the combined
     uncovered-turn window is removed from the route);
  (f) rebuild boundary: the strict cycle/anchor mechanism is preserved -- a
      rebuild between prepare and the next admission invalidates the ready
      packet (tail-only, no durable commit). WEFTCTX-08 REQ-08-03: the rebuild
      site NO LONGER consumes the packet at all (no consult, no commit, no P1
      refs) -- [RETRIEVED CONTEXT] is the full retrieval of the current message;
      the confirmed apply lives at the reuse site only.
  (g) ACL/forget accepted risk: an event deleted between prepare and attach
      drops out of the attach (PARTIAL / tail-only); the deleted content is
      NEVER resurrected (fresh fetch at attach). No revision machinery added.
"""
import copy
import json
import threading
import time

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx import sawtooth as sawtooth_module
from weftctx_plugin.weftctx.admission import StoreBackedGate, TurnOutcome, attach_at_admission
from weftctx_plugin.weftctx.core import WeftCore  # noqa: E402
from weftctx_plugin.weftctx.prepare_attach import (
    AttachStatus, PolicyConfig, PreparedPacket, SourceMode, TurnContext, prepare,
)
from weftctx_plugin.weftctx import strings

PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
TAIL_ONLY_FALLBACK_HINT = strings.t("sawtooth.tail_only_fallback_hint", "en")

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
              "assembly_token_calibration": False,
              # keep the seeded marker OUT of the protected recent tail so the
              # REAL retrieval can surface it (dedup drops tail-protected ids)
              "protected_tail_turns": 2,
              "context_prepare_mode_text": "prefetch",
              # legacy anchor baseline pinned explicitly: this test is about the
              # prepare/attach lifecycle, not the query anchor (the 0.9.0 default
              # anchor-on adds a background-gather timing dependency)
              "query_anchor_user_messages": 0, "query_user_weight": 0.0,
              **WM, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.observability.trace_path = str(db) + ".trace.jsonl"
    # DETERMINISTIC embeddings: the real retrieval path runs unmodified; only
    # the embedding FUNCTION is deterministic.
    vec = [1.0] + [0.0] * (eng.indexer.embedding_dim - 1)
    eng.indexer.get_embedding = lambda text, **kw: list(vec)
    eng.indexer.get_embeddings_batch = lambda texts, **kw: [list(vec) for _ in texts]
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _host(db, clock=None, session="mp", **overrides):
    host = DummyHost(_engine(db, clock, **overrides), context_window=WINDOW,
                     system_prompt="HOST SYSTEM PROMPT: be helpful.")
    host.start(session)
    return host


def _shutdown(*hosts):
    for host in hosts:
        for attr in ("_embed_executor", "_enrichment_executor", "_prepare_executor"):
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


def _user(i, words=20, uid=None):
    msg = {"role": "user", "content": f"question {i} " + "lorem " * words}
    if uid is not None:
        msg["message_uid"] = uid
    return msg


def _admission(mode="explicit_text", turn_id="t1"):
    return {"source_mode": mode, "turn_id": turn_id}


def _select(host, history, incoming, admission=None):
    request = [host.system] + copy.deepcopy(history)
    return host.engine.select_context(
        request, conversation_messages=copy.deepcopy(history),
        incoming_message=copy.deepcopy(incoming), budget_tokens=host.context_window,
        trusted_admission=admission)


def _complete(host, history, status=None, saved=False):
    messages = copy.deepcopy(history) + [{"role": "assistant", "content": "answer"}]
    if status is None:
        host.engine.on_turn_complete(messages)
    else:
        host.engine.on_turn_complete(messages, turn_status=status, turn_saved=saved)


def _records(engine):
    with open(engine.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _prefetch_traces(engine):
    return [r for r in _records(engine) if r.get("kind") == "c6a_prefetch_decision"]


def _joined(prompt):
    return json.dumps(prompt, ensure_ascii=False)


def _gen_rows(store):
    import sqlite3
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute(
            "SELECT generation_id, status, override_json FROM admission_generations").fetchall()
    finally:
        conn.close()


def _seed_indexed(eng, session, event_id, content):
    seg = f"seg_{session}_1"
    eng.store.add_event(session, seg, "user_message", "user", content, event_id=event_id)
    eng.indexer.add_embedding(event_id, seg, content, eng.indexer.model_id, 10,
                              "user_message")


def _delete_event(eng, event_id):
    """Simulate forget/ACL removal: drop the event row between prepare and
    attach (the store has no delete API in the first release -- the accepted
    risk is that no revision is bumped; the fresh fetch at attach must drop
    the ref, never resurrect the content)."""
    import sqlite3
    conn = sqlite3.connect(eng.store.db_path)
    try:
        conn.execute("DELETE FROM events WHERE id=?", (event_id,))
        conn.commit()
    finally:
        conn.close()


def _block_gather(eng, event):
    """Make the BACKGROUND prepare-job _gather_retrieval calls wait on `event`
    (bounded), then run the real retrieval. WEFTCTX-08 REQ-08-03: the rebuild
    site now gathers synchronously on the REQUEST thread too -- those calls are
    NOT blocked (the request path must never queue behind the job)."""
    calls = []
    orig = eng._gather_retrieval

    def wrapper(msg, **kw):
        calls.append(msg)
        background = threading.current_thread() is not threading.main_thread()
        if background and not event.is_set():
            event.wait(timeout=15)
        return orig(msg, **kw)

    eng._gather_retrieval = wrapper
    return calls


def _run_in_thread(fn, timeout=8.0):
    """Run fn in a helper thread; return (thread, done_event). The test joins
    with the timeout -- a blocked engine fails the join instead of hanging."""
    done = threading.Event()
    box = {}

    def run():
        try:
            box["result"] = fn()
        finally:
            done.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, done, box


# --- (a) the n+1 staleness note in the PREFETCH attached recall --------------------------

def test_prefetch_attached_recall_carries_n_plus_1_note(cleanup, tmp_path):
    """The producer chain: turn 1 committed -> packet -> turn 2 admits and the
    CONFIRMED apply renders the recall block. The block must carry the note
    that the context was assembled from the PREVIOUS user turn (one-turn lag,
    n+1) and that the agent MUST use memory search when data is lacking."""
    clock = Clock()
    # r_budget = 0: the turn-1 rebuild renders NO [RETRIEVED CONTEXT] (REQ-08-03:
    # the rebuild now runs the full retrieval), so the marker is NOT already in
    # the N+1 prompt and the attached block is its only carrier (no dedup drop).
    host = _host(tmp_path / "note.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert isinstance(eng._prepared_packet, PreparedPacket)
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    assert any(t.get("canonical_attached") is True for t in _prefetch_traces(eng))
    joined = _joined(sent2 or [])
    assert "MEMORY-MARKER-EV1" in joined
    # the note itself, verbatim, exactly once
    assert joined.count(PREFETCH_STALENESS_NOTE) == 1
    # the required semantics/words are locked (task wording, not just the constant)
    for phrase in ("previous user message", "lags by 1 turn", "n+1", "memory search"):
        assert phrase in PREFETCH_STALENESS_NOTE, phrase
    u2_msg = next(m for m in (sent2 or [])
                  if isinstance(m, dict) and m.get("message_uid") == "u2")
    assert PREFETCH_STALENESS_NOTE in (u2_msg.get("content") or "")


# --- (b) inline byte-for-byte: no note, legacy recall untouched --------------------------

def test_inline_mode_recall_has_no_staleness_note(cleanup, tmp_path):
    """context_prepare_mode_text=inline: the producer stays out, the legacy
    synchronous recall runs, and the new note appears NOWHERE (C-8 invariance:
    the old mode is byte-for-byte the current behaviour)."""
    clock = Clock()
    host = _host(tmp_path / "inline.db", clock, context_prepare_mode_text="inline")
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    # the producer never engaged in inline mode
    assert eng._trusted_turn_context is None
    assert eng._prepared_packet is None
    # WEFTCTX-08: the combined-query machinery is gone from the route entirely
    assert not hasattr(eng, "_recent_user_queries")
    assert not hasattr(eng, "_combined_job_query")
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    joined = _joined(sent2 or [])
    assert PREFETCH_STALENESS_NOTE not in joined
    assert "lags by 1 turn" not in joined
    # the legacy synchronous retrieval still delivers the memory (via the P1
    # memory block and/or the turn recall -- whatever the legacy path renders;
    # nothing was removed by the minimal scheme)
    assert "MEMORY-MARKER-EV1" in joined


# --- (c) non-blocking: on_turn_complete + next select never queue behind the job ----------

def test_prepare_job_non_blocking_next_turn_proceeds(cleanup, tmp_path):
    """The job waits on a controlled event INSIDE retrieval. on_turn_complete
    must return while the job is still blocked (the lock is NOT held during
    retrieval), and the next turn's admission+select_context must proceed and
    return tail-only without waiting for the job. After the event is released
    the packet lands and is applied on the following turn."""
    clock = Clock()
    # r_budget = 0 (the test-(a) shape): the rebuild site renders NO
    # [RETRIEVED CONTEXT], so the seeded marker is NOT already in the prompt /
    # cycle ledger when the packet publishes. Without this the turn-2 rebuild
    # dedup-drops the marker at publish time and the attach outcome races the
    # indexing of unrelated events (the packet sometimes carries only an
    # assistant "answer" event, sometimes nothing at all).
    host = _host(tmp_path / "nonblock.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    ev = threading.Event()
    _block_gather(eng, ev)
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    # on_turn_complete returns while the job is blocked inside retrieval
    t, done, _box = _run_in_thread(lambda: _complete(host, [u1], status="completed",
                                                     saved=True))
    assert done.wait(timeout=8), "on_turn_complete blocked on the prepare-job"
    t.join(timeout=8)
    assert not ev.is_set()               # the job is still waiting inside retrieval
    # the next turn's admission + select proceed WITHOUT waiting for the job
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    t2, done2, box2 = _run_in_thread(lambda: _select(host, hist2, u2,
                                                     admission=_admission(turn_id="t2")))
    assert done2.wait(timeout=8), "select_context queued behind the prepare-job"
    t2.join(timeout=8)
    assert any(t.get("outcome") == "packet_absent_tail_only"
               for t in _prefetch_traces(eng))
    # release: the in-flight job's result is superseded (the admission above
    # advanced the generation), the NEW build for turn 2 publishes, and the
    # packet is applied on the next turn.
    ev.set()
    assert eng.wait_for_prepare_job(timeout=15)
    _complete(host, hist2, status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=15)
    assert isinstance(eng._prepared_packet, PreparedPacket)
    assert eng._prepared_packet.source.source_ordinal == 2
    u3 = _user(2, uid="u3")
    hist3 = hist2 + [{"role": "assistant", "content": "answer 1"}, u3]
    _select(host, hist3, u3, admission=_admission(turn_id="t3"))
    # the landed packet is applied: CONFIRMED durable commit at turn 3.
    # (Where the refs render in the FINAL prompt depends on the assembly site
    # and token budget of that turn -- a reuse->overflow rebuild drops the
    # reuse header by the pre-existing sawtooth mechanism; the rendered
    # note+recall contract is covered by test (a) on the clean reuse shape.)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in _prefetch_traces(eng))
    assert len(_gen_rows(eng.store)) == 1


# --- (d) cancellation: a new admission invalidates the in-flight job ----------------------

def test_new_admission_cancels_inflight_job_no_overwrite(cleanup, tmp_path):
    """Turn 2 is admitted while turn 1's job is still running. When the job
    finally lands, its result is DISCARDED: `_prepared_packet` is NOT
    overwritten/published and the ordinal is NOT mark_prepared (the head stays
    uncovered for the new build). No N+2 packet exists; the turn stayed
    tail-only. The new build (turn 2's commit) produces the packet for the
    committed head -- claimable only by the exactly-next turn."""
    clock = Clock()
    host = _host(tmp_path / "cancel.db", clock)
    cleanup(host)
    eng = host.engine
    ev = threading.Event()
    calls = _block_gather(eng, ev)
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)          # job 1 starts (blocked)
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    _select(host, hist2, u2, admission=_admission(turn_id="t2"))   # new admission -> cancel
    ev.set()
    assert eng.wait_for_prepare_job(timeout=15)                    # job 1 lands: discarded
    # the old result was NOT published and NOT durably marked
    assert eng._prepared_packet is None
    snap = eng.store.load_admission_state(profile_id=eng.agent, host_scope="native",
                                          session_id=eng.session_id)
    assert "1" not in (snap.get("prepared") or {})
    # the new build runs for the new turn and covers the uncovered turn 1
    _complete(host, hist2, status="completed", saved=True)         # job 2
    assert eng.wait_for_prepare_job(timeout=15)
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket)
    assert packet.source.source_ordinal == 2 and packet.source.source_uid == "u2"
    # WEFTCTX-08: job 2's retrieval query is the CURRENT message of turn 2 ONLY
    # (the combined uncovered-turn catch-up query is removed from the route)
    assert "question 1" in calls[-1] and "question 0" not in calls[-1]
    # tail-only happened at turn 2 (packet absent at its admission)
    assert any(t.get("outcome") == "packet_absent_tail_only"
               for t in _prefetch_traces(eng))


# --- (e) WEFTCTX-08: the build query is the CURRENT message ONLY --------------------

def test_build_query_is_current_message_only(cleanup, tmp_path):
    """WEFTCTX-08 REQ-08-01.2: the combined uncovered-turn catch-up query is
    REMOVED from the route -- every build's retrieval query is exactly the
    CURRENT turn's user message. Three turns commit while every job is
    cancelled by the next admission: each job's query carries only its own
    turn's text, never an earlier turn's (an uncovered turn is simply not
    covered -- its text is never re-queried, never guessed)."""
    clock = Clock()
    host = _host(tmp_path / "window.db", clock)
    cleanup(host)
    eng = host.engine
    ev = threading.Event()
    calls = _block_gather(eng, ev)
    hist = []
    turn_texts = []
    for i in range(3):
        u = _user(i, words=800 if i == 0 else 20, uid=f"u{i+1}")
        turn_texts.append(u["content"])
        hist.append(u)
        _select(host, list(hist), u, admission=_admission(turn_id=f"t{i+1}"))
        _complete(host, list(hist), status="completed", saved=True)
        hist.append({"role": "assistant", "content": f"answer {i}"})
    ev.set()
    assert eng.wait_for_prepare_job(timeout=15)
    # WEFTCTX-08 REQ-08-03: the turn-1 REBUILD also gathers synchronously.
    # The blocked speculative build unblocks only at ev.set(), so at every
    # COMMITTED turn the cache is NOT ready and the post-commit fallback job
    # gathers too -- 7 gathers total. The producer order across the two
    # threads (speculative vs rebuild) is NOT assumed; what is pinned is the
    # MULTIPLICITY per turn: turn 1 has three producers (speculative build,
    # rebuild, post-commit job), turns 2-3 have two (speculative + job).
    # Dot FIX-1: EQUALITY with the original turn texts (not substrings) --
    # every query is exactly its own turn's message, never another turn's.
    # The only documented variant: the rebuild site passes
    # `content.strip()` (core `_process_context_messages`), the admission
    # capture passes the raw content. Per-turn multiplicity: turn 1 has
    # three producers (2 raw + 1 stripped), turns 2-3 have two (raw).
    pairs = [(t, t.strip()) for t in turn_texts]
    per_turn = [0, 0, 0]
    for q in calls:
        hits = [i for i, (raw, stripped) in enumerate(pairs)
                if q == raw or q == stripped]
        assert len(hits) == 1          # exact own-turn text, no other turn
        per_turn[hits[0]] += 1
    assert per_turn == [3, 2, 2]
    packet = eng._prepared_packet
    assert packet is not None and packet.source.source_ordinal == 3


# --- (f) rebuild boundary: the strict cycle/anchor mechanism is preserved -----------------

def _tc(session="saw", uid="u1", ordinal=1, pred=None, cycle_id=0, anchor_key="anchor",
        prefix_keys=("k1",), **kw):
    base = dict(profile_id=PROF, host_scope=SCOPE, session_id=session,
                durable_uid=uid, predecessor_uid=pred, admission_ordinal=ordinal,
                source_mode=SourceMode.EXPLICIT_TEXT,
                prefix_keys=prefix_keys, cycle_id=cycle_id, anchor_key=anchor_key,
                model="m1", route="r1",
                acl_revision=0, forget_revision=0,
                watermark_high=400, watermark_low=300, hard_max=600,
                turn_id=f"t{ordinal}")
    base.update(kw)
    return TurnContext(**base)


def _config():
    return PolicyConfig(mode_text="prefetch")


def test_rebuild_boundary_ready_packet_invalidated_strict(cleanup, tmp_path):
    """A rebuild between prepare and the next admission advances cycle/anchor;
    the READY packet is invalidated by the strict claim (cycle_changed) --
    tail-only, the fallback hint stays visible, NO durable commit happens.
    The strict mechanism is kept as-is (owner: 'оставляем текущий строгий
    механизм'). A rebuild INSIDE turn N+1 after the admission (both claim
    sides see the pre-rebuild cycle) still consumes the packet at the rebuild
    site -- locked-in C-7/C-9 behaviour, deliberately unchanged here."""
    clock = Clock()
    host = _host(tmp_path / "boundary.db", clock, context_prepare_mode_text="prefetch")
    cleanup(host)
    store = host.engine.store
    sid = host.engine.session_id
    store.add_event(sid, f"seg_{sid}_1", "user_message", "user",
                    "MEMORY-MARKER-EV1 alpha content", event_id="ev1")
    gate = StoreBackedGate.restore(store, profile_id=PROF, host_scope=SCOPE, session_id=sid)
    assert gate.admit(uid="u0", ordinal=1, predecessor_uid=None, turn_id="t1",
                      source_mode=SourceMode.EXPLICIT_TEXT).admitted
    assert gate.complete(1, TurnOutcome.COMMITTED)
    src = _tc(session=sid, uid="u0", ordinal=1, cycle_id=0, anchor_key="anchor")
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    # the rebuild advanced the cycle+anchor between prepare and the admission
    live = _tc(session=sid, uid="u_next", ordinal=2, pred="u0", cycle_id=1,
               anchor_key="anchor2", prefix_keys=src.prefix_keys + ("k2",))
    res = attach_at_admission(gate, packet, live, _config(), [], 200, time.monotonic())
    # a rebuild changes anchor AND cycle; the strict claim fails closed on the
    # first violated guard (anchor is checked before cycle -- prepare_attach.py)
    assert res.status is AttachStatus.NONE
    assert res.reason in ("anchor_changed", "cycle_changed")
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    # no message_uid: the injected context is the ONLY turn source here; a
    # uid-bearing message would trigger the C10 producer's own synthesis
    u = _user(0, words=800)
    sent = _select(host, [u], u, admission=None)   # first call -> rebuild site
    # WEFTCTX-08 REQ-08-03: the rebuild site no longer consults the packet at
    # all -- the strict claim above (attach_at_admission -> NONE) is the
    # invalidation guard; the engine-level rebuild leaves the packet untouched.
    assert _prefetch_traces(host.engine) == []
    joined = _joined(sent or [])
    assert "MEMORY-MARKER-EV1" not in joined       # the untouched packet attached nothing
    assert _gen_rows(store) == []                  # NO durable commit


def test_rebuild_site_no_longer_consumes_packet(cleanup, tmp_path):
    """WEFTCTX-08 REQ-08-03: the rebuild site NO LONGER consults/consumes the
    prepared packet -- [RETRIEVED CONTEXT] is built from the FULL retrieval of
    the current message (the same pipeline as inline). A ready FULL packet
    sitting at a rebuild turn stays untouched: no consult trace, no durable
    commit, no staleness note in P1. The confirmed apply + note at the REUSE
    site are covered producer-driven in (a) above and test_weftctx08_phase01."""
    clock = Clock()
    host = _host(tmp_path / "rebuildnopacket.db", clock)
    cleanup(host)
    store = host.engine.store
    sid = host.engine.session_id
    _seed_indexed(host.engine, sid, "ev1", "MEMORY-MARKER-EV1 alpha content")
    gate = StoreBackedGate.restore(store, profile_id=PROF, host_scope=SCOPE, session_id=sid)
    assert gate.admit(uid="u0", ordinal=1, predecessor_uid=None, turn_id="t1",
                      source_mode=SourceMode.EXPLICIT_TEXT).admitted
    assert gate.complete(1, TurnOutcome.COMMITTED)
    src = _tc(session=sid, uid="u0", ordinal=1)
    packet = prepare(src, [{"event_id": "ev1", "message_key": "mk1", "score": 0.9}],
                     "hint", limit=5)
    live = _tc(session=sid, uid="u_next", ordinal=2, pred="u0",
               prefix_keys=src.prefix_keys + ("k2",))
    res = attach_at_admission(gate, packet, live, _config(), [], 200, time.monotonic())
    assert res.status is AttachStatus.FULL and res.generation
    host.engine._trusted_turn_context = live
    host.engine._prepared_packet = packet
    # no message_uid: the injected context is the ONLY turn source here; a
    # uid-bearing message would trigger the C10 producer's own synthesis
    u = _user(0, words=800)
    sent = _select(host, [u], u, admission=None)   # first call -> rebuild site
    assert _prefetch_traces(host.engine) == []     # the rebuild site does NOT consult
    joined = _joined(sent or [])
    # [RETRIEVED CONTEXT] comes from the FULL retrieval of the current message
    assert "[RETRIEVED CONTEXT]" in joined
    assert "MEMORY-MARKER-EV1" in joined
    # no packet consumption at the rebuild site: no commit, no staleness note
    assert _gen_rows(store) == []
    assert PREFETCH_STALENESS_NOTE not in joined


# --- (g) ACL/forget accepted risk: deleted events never resurrect -------------------------

def test_deleted_event_drops_from_attach_partial(cleanup, tmp_path):
    """Two refs prepared; one event deleted between prepare and attach. The
    attach stays PARTIAL on the survivor, the deleted ref drops out and its
    content NEVER appears (fresh fetch at attach; no revision machinery)."""
    clock = Clock()
    # r_budget = 0: the turn-1 rebuild renders NO [RETRIEVED CONTEXT] (REQ-08-03),
    # so the deleted content can never leak through the frozen P1 snapshot.
    host = _host(tmp_path / "forget1.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_gone", "MEMORY-GONE-secret content")
    _seed_indexed(eng, eng.session_id, "ev_keep", "MEMORY-KEEP-visible content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    packet = eng._prepared_packet
    refs = {r.event_id for r in packet.refs}
    assert {"ev_gone", "ev_keep"} <= refs
    _delete_event(eng, "ev_gone")                   # forget between prepare and attach
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    traces = _prefetch_traces(eng)
    # the attach proceeds on the survivor; the deleted ref drops out of it
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    joined = _joined(sent2 or [])
    assert "MEMORY-KEEP-visible" in joined          # the survivor rendered
    assert "MEMORY-GONE-secret" not in joined       # the deleted content never resurrects
    rows = _gen_rows(eng.store)
    assert len(rows) == 1
    # the deleted ref DROPS OUT of the materialized override (the attach status
    # itself keeps the prepare-time decision; the drop happens at the batched
    # resolution -- AC-05-33b: missing never silently dropped, never blocks)
    override = json.loads(rows[0][2])
    assert [r["event_id"] for r in override["refs"]] == ["ev_keep"]


def test_all_refs_deleted_tail_only_no_resurrection(cleanup, tmp_path):
    """Every ref deleted between prepare and attach -> refs unresolved ->
    tail-only: nothing attaches, the hint stays visible, no commit."""
    clock = Clock()
    # r_budget = 0: the turn-1 rebuild renders NO [RETRIEVED CONTEXT] (REQ-08-03),
    # so the deleted content can never leak through the frozen P1 snapshot.
    host = _host(tmp_path / "forget2.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_gone", "MEMORY-GONE-secret content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    _delete_event(eng, "ev_gone")
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    joined = _joined(sent2 or [])
    assert "MEMORY-GONE-secret" not in joined
    assert TAIL_ONLY_FALLBACK_HINT in joined
    assert any(t.get("commit") == "refs_unresolved_tail_only"
               for t in _prefetch_traces(eng))
    assert _gen_rows(eng.store) == []