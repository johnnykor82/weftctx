"""SPEC-WEFTCTX-07 phase 01: the SPECULATIVE prepare of the prefetch packet.

The heavy build (combined query + real retrieval -> events) starts at the
admission capture (inside `select_context`, while the LLM generates the
answer), on the same single-slot background executor; the result is an
in-memory per-ordinal cache ONLY. The durable publish (`mark_prepared` +
`_prepared_packet`) stays post-COMMITTED: from the cache when ready (no
second retrieval), via the legacy post-commit job otherwise. A non-committed
turn discards the speculative result. Covers REQ-07-01...REQ-07-04 /
AC-07-01...AC-07-03; the producer/consumer suites (test_c10_producer,
test_c6a_reuse_rebuild) keep proving the unchanged invariants.

Native entry points only (select_context + on_turn_complete) -- NO fixture
assignment of the trusted state, same discipline as test_c10_producer.
"""
import copy
import json
import threading
import time

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.prepare_attach import (
    AssemblyMode, PreparedPacket, TurnContext,
)

WINDOW = 20_000
WM = {"assembly_high_watermark_tokens": 800, "assembly_low_watermark_tokens": 600,
      "assembly_hard_max_tokens": 1800}


class Clock:
    def __init__(self, t=1_700_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


from weftctx_plugin.weftctx.core import WeftCore  # noqa: E402


def _engine(db, clock=None, **overrides):
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False,
              "protected_tail_turns": 2,
              "context_prepare_mode_text": "prefetch", **WM, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.observability.trace_path = str(db) + ".trace.jsonl"
    # DETERMINISTIC embeddings: the real retrieval path runs unmodified;
    # only the embedding FUNCTION is deterministic (test_c10_producer style).
    vec = [1.0] + [0.0] * (eng.indexer.embedding_dim - 1)
    eng.indexer.get_embedding = lambda text, **kw: list(vec)
    eng.indexer.get_embeddings_batch = lambda texts, **kw: [list(vec) for _ in texts]
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _host(db, clock=None, session="spec", **overrides):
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


def _user(i, words=20, uid=None):
    msg = {"role": "user", "content": f"question {i} " + "lorem " * words}
    if uid is not None:
        msg["message_uid"] = uid
    return msg


def _admission(mode="explicit_text", turn_id="t1"):
    return {"source_mode": mode, "turn_id": turn_id}


def _select(host, history, incoming, admission=None, chat_voice_mode=None):
    request = [host.system] + copy.deepcopy(history)
    return host.engine.select_context(
        request, conversation_messages=copy.deepcopy(history),
        incoming_message=copy.deepcopy(incoming), budget_tokens=host.context_window,
        trusted_admission=admission, chat_voice_mode=chat_voice_mode)


def _complete(host, history, status=None, saved=False):
    messages = copy.deepcopy(history) + [{"role": "assistant", "content": "answer"}]
    if status is None:
        host.engine.on_turn_complete(messages)          # legacy host: no signal
    else:
        host.engine.on_turn_complete(messages, turn_status=status, turn_saved=saved)


def _records(engine):
    with open(engine.observability.trace_path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _prefetch_traces(engine):
    return [r for r in _records(engine) if r.get("kind") == "c6a_prefetch_decision"]


def _admission_rows(store, session="spec"):
    import sqlite3
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute(
            "SELECT ordinal, uid, source_mode, opportunity, bound_json, outcome "
            "FROM admission_records WHERE session_id=? ORDER BY ordinal",
            (session,)).fetchall()
    finally:
        conn.close()


def _prepared_map(eng):
    snap = eng.store.load_admission_state(profile_id=eng.agent, host_scope="native",
                                          session_id=eng.session_id) or {}
    return snap.get("prepared") or {}


def _seed_indexed(eng, session, event_id, content):
    seg = f"seg_{session}_1"
    eng.store.add_event(session, seg, "user_message", "user", content, event_id=event_id)
    eng.indexer.add_embedding(event_id, seg, content, eng.indexer.model_id, 10,
                              "user_message")


def _spy_retrieval(eng):
    """Count + optionally block the REAL retrieval (the heavy half); the
    original path runs unmodified (deterministic embeddings)."""
    calls = []
    orig = eng._gather_retrieval

    def spy(query, **kw):
        calls.append((query, kw))
        return orig(query, **kw)

    eng._gather_retrieval = spy
    return calls


def _blocking_retrieval(eng):
    """Spy whose BACKGROUND calls block on `release` (the speculative build's
    gather must never run before the test says so); `started` signals the first
    background entry. WEFTCTX-08 REQ-08-03: the rebuild site now gathers
    synchronously on the REQUEST thread -- those calls are NOT blocked (the
    request path must never queue behind the background build)."""
    calls = []
    started = threading.Event()
    release = threading.Event()
    orig = eng._gather_retrieval

    def spy(query, **kw):
        calls.append((query, kw))
        if threading.current_thread() is not threading.main_thread():
            started.set()
            release.wait(5)
        return orig(query, **kw)

    eng._gather_retrieval = spy
    return calls, started, release


# --- REQ-07-01 / AC-07-01: the build starts at capture; select_context does not wait ----

def test_speculative_build_starts_at_capture_select_does_not_wait(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "start.db", clock)
    cleanup(host)
    eng = host.engine
    calls, started, release = _blocking_retrieval(eng)
    u = _user(0, words=800, uid="u1")
    t0 = time.monotonic()
    _select(host, [u], u, admission=_admission())
    elapsed = time.monotonic() - t0
    # select_context returned WHILE the heavy build is blocked in retrieval:
    # it never waits for it (a wait would take >= the 5s block timeout).
    assert elapsed < 2.0
    assert started.wait(2)                               # the build IS running
    assert eng._trusted_turn_context is not None          # admitted, typed context set
    release.set()
    assert eng.wait_for_prepare_job(timeout=10)
    # ONE speculative build for the ordinal, from the REAL path, tail-dedup
    # deferred to publish time (the admission window is one turn stale); PLUS
    # the rebuild site's own synchronous retrieval (REQ-08-03)
    assert len(calls) == 2
    builds = [c for c in calls if c[1].get("skip_tail_dedup") is True]
    assert len(builds) == 1
    # the result is the in-memory cache ONLY -- nothing durable, nothing published
    assert eng._speculative_build is not None
    assert eng._speculative_build.ordinal == 1
    assert eng._speculative_build.generation == eng._prepare_generation
    assert eng._prepared_packet is None
    assert _prepared_map(eng) == {}                      # no mark_prepared pre-COMMIT


# --- REQ-07-02 / AC-07-02: publish post-COMMITTED from the cache, no 2nd retrieval -------

def test_publish_after_committed_from_cache_without_second_retrieval(cleanup, tmp_path):
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "publish.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    calls = _spy_retrieval(eng)
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission())
    assert eng.wait_for_prepare_job(timeout=10)          # the speculative build done
    # BEFORE the commit: nothing durable, nothing published
    assert eng._prepared_packet is None
    assert _prepared_map(eng) == {}
    _complete(host, [u], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    # the publish came from the cache: NO retrieval for it -- the only two are
    # the rebuild site's own (REQ-08-03) and the one speculative build
    assert len(calls) == 2
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket)
    assert packet.source.source_uid == "u1" and packet.source.source_ordinal == 1
    assert packet.heavy_done and packet.refs
    assert [r.event_id for r in packet.refs] == ["ev_marker"]
    # the durable once-per-committed-head marker exists; the cache is consumed
    assert "1" in _prepared_map(eng)
    assert eng._speculative_build is None


def test_next_turn_gets_attach_full_from_speculative_packet(cleanup, tmp_path):
    """The full chain: capture -> speculative build -> COMMITTED publish from
    the cache -> the NEXT turn's admission binds it -> the real C7 consult
    applies it (canonical_attached)."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "attach.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    calls = _spy_retrieval(eng)
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    assert eng.wait_for_prepare_job(timeout=10)
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    u2 = _user(1, uid="u2")
    hist = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist, u2, admission=_admission(turn_id="t2"))
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in _prefetch_traces(eng))
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined
    # turn 1: the rebuild site's own retrieval (REQ-08-03) + ONE speculative
    # build; turn 2's own speculative build is a separate ordinal (no rebuild)
    assert len(calls) == 3
    assert [c[1].get("skip_tail_dedup") for c in calls
            if "skip_tail_dedup" in c[1]] == [True, True]


# --- REQ-07-02.3 / AC-07-02: fallback -- cache not ready at COMMITTED -> old path --------

def test_fallback_to_post_commit_job_when_cache_not_ready(cleanup, tmp_path):
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "fallback.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    calls, started, release = _blocking_retrieval(eng)
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission())
    assert started.wait(2)                               # the speculative build is stuck
    # COMMITTED arrives while the cache is NOT ready: nothing published yet
    # (the fallback job queues behind the blocked build on the 1-slot executor)
    _complete(host, [u], status="completed", saved=True)
    assert eng._prepared_packet is None
    assert _prepared_map(eng) == {}
    release.set()
    assert eng.wait_for_prepare_job(timeout=10)
    # the OLD path ran (its own retrieval) and produced the SAME result;
    # the three calls: rebuild site (REQ-08-03) + speculative + fallback job
    assert len(calls) == 3
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket)
    assert packet.source.source_uid == "u1" and packet.source.source_ordinal == 1
    assert packet.heavy_done and [r.event_id for r in packet.refs] == ["ev_marker"]
    assert "1" in _prepared_map(eng)


# --- REQ-07-02.4 / AC-07-03: a non-COMMITTED turn discards the speculative result --------

def test_non_committed_turn_discards_speculative_result(cleanup, tmp_path):
    for n, (status, saved) in enumerate([("failed", True), (None, False),
                                         ("cancelled", True), ("interrupted", True)]):
        clock = Clock()
        host = _host(tmp_path / f"discard{n}.db", clock)
        cleanup(host)
        eng = host.engine
        _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
        u = _user(0, uid="u1")
        _select(host, [u], u, admission=_admission())
        assert eng.wait_for_prepare_job(timeout=10)      # the build finished, cached
        assert eng._speculative_build is not None
        _complete(host, [u], status=status, saved=saved)
        # the speculative result is DISCARDED: no publish, no durable claim
        assert eng._speculative_build is None
        assert eng._prepared_packet is None
        assert _prepared_map(eng) == {}
        rows = _admission_rows(eng.store)
        assert len(rows) == 1 and rows[0][5] is not None and rows[0][5] != "committed"


# --- REQ-07-01.4 / AC-07-03: idempotence + generation-bump invalidation ------------------

def test_repeat_capture_does_not_launch_a_second_build(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "recapture.db", clock)
    cleanup(host)
    eng = host.engine
    calls = _spy_retrieval(eng)
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission())
    # the tool-loop re-presents the SAME incoming_message (same durable uid)
    grown = [u, {"role": "assistant", "content": "tool iteration"}]
    _select(host, grown, u, admission=_admission())
    _select(host, grown, u, admission=_admission())
    assert eng.wait_for_prepare_job(timeout=10)
    # exactly ONE speculative build for the ordinal (re-captures are no-ops);
    # the extra call is the rebuild site's own retrieval (REQ-08-03)
    assert len(calls) == 2
    assert len([c for c in calls if c[1].get("skip_tail_dedup") is True]) == 1
    assert eng._speculative_build is not None
    assert eng._speculative_build.ordinal == 1


def test_generation_bump_discards_in_flight_speculative_result(cleanup, tmp_path, caplog):
    import logging
    clock = Clock()
    host = _host(tmp_path / "bump.db", clock)
    cleanup(host)
    eng = host.engine
    calls, started, release = _blocking_retrieval(eng)
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    assert started.wait(2)                               # build for ordinal 1 in flight
    # a genuinely NEW uid mid-turn: the new admission bumps the generation
    u2 = _user(1, uid="u2")
    _select(host, [u1, u2], u2, admission=_admission(turn_id="t2"))
    release.set()
    with caplog.at_level(logging.INFO, logger="weftctx_plugin.weftctx.core"):
        assert eng.wait_for_prepare_job(timeout=10)
    # the in-flight ordinal-1 result was discarded (never cached), the
    # ordinal-2 build (same generation as the current admission) is cached
    assert "superseded during retrieval" in caplog.text
    # rebuild site (REQ-08-03) + the two speculative builds (ordinal 1, 2)
    assert len(calls) == 3
    assert eng._speculative_build is not None
    assert eng._speculative_build.ordinal == 2


# --- REQ-07-01.5 / AC-07-01: non-PREFETCH policies and hosts without a uid ---------------

@pytest.mark.parametrize("mode", ["inline", "shadow", "off"])
def test_non_prefetch_policies_never_launch_speculative(cleanup, tmp_path, mode):
    clock = Clock()
    host = _host(tmp_path / f"policy_{mode}.db", clock,
                 context_prepare_mode_text=mode)
    cleanup(host)
    eng = host.engine
    calls = _spy_retrieval(eng)
    u = _user(0, uid="u1")
    _select(host, [u], u, admission=_admission())
    _complete(host, [u], status="completed", saved=True)
    eng.wait_for_prepare_job(timeout=10)
    # the producer stays out entirely: no capture, no speculative slot
    assert eng._trusted_turn_context is None
    assert eng._speculative_ordinal is None
    assert eng._speculative_build is None
    assert eng._prepared_packet is None


def test_chat_voice_mode_true_forces_speculative_despite_inline_text(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "cvm.db", clock, context_prepare_mode_text="inline")
    cleanup(host)
    eng = host.engine
    calls = _spy_retrieval(eng)
    u = _user(0, uid="u1")
    _select(host, [u], u, admission=None, chat_voice_mode=True)
    assert eng._trusted_turn_context is not None          # cvm=True -> PREFETCH
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._speculative_build is not None
    assert eng._speculative_build.ordinal == 1
    # the cvm turn publishes post-COMMITTED like any prefetch turn (FIX-1
    # blocker 1: the cached publish finalize runs on the prepare executor --
    # wait for the job barrier)
    _complete(host, [u], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    assert eng._prepared_packet.source.source_uid == "u1"


def test_host_without_durable_uid_never_launches_speculative(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "noudid.db", clock)          # prefetch config
    cleanup(host)
    eng = host.engine
    u = _user(0)                                         # NO message_uid
    _select(host, [u], u, admission=_admission())
    _complete(host, [u], status="completed", saved=True)
    eng.wait_for_prepare_job(timeout=10)
    # nothing synthesized -> the producer (and the speculative slot) stay out
    assert eng._trusted_turn_context is None
    assert eng._trusted_turn is None
    assert eng._speculative_ordinal is None
    assert eng._speculative_build is None
    assert _admission_rows(eng.store) == []