"""SPEC-WEFTCTX-05 C10a (часть A): the WeftCtx PRODUCER in WeftCore.

Native entry points (select_context with the host's trusted admission metadata,
on_turn_complete with the host's durable-success signal) -- NOT fixture
assignment: this suite NEVER writes ``host.engine._trusted_turn_context`` /
``host.engine._prepared_packet`` directly (the C6a/C7 suites did; that pattern
proved the CONSUMER, this suite proves the PRODUCER that feeds it).

Covers AC-05-21c (no job without a true committed success; late attach
forbidden), AC-05-50a (absent/unknown metadata -> legacy inline), AC-05-50b
(trust never from text/profile/env; no global cross-turn flag), AC-05-50c
(voice->text->voice per-turn classification), AC-05-53a (background does not
start on failed/interrupted/unknown turns), AC-05-53b (producer lifecycle:
admission capture -> committed outcome -> one prepare-job -> admission-time
bind -> C7 consult/apply), plus the end-to-end chain producer ->
_prefetch_consult (C7) -> apply -> refs in the prompt.
"""
import copy
import json
import logging

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.prepare_attach import (
    AssemblyMode, PreparedPacket, TurnContext, prepare,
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
              # keep the seeded marker OUT of the protected recent tail so the
              # REAL retrieval can surface it (dedup drops tail-protected ids)
              "protected_tail_turns": 2,
              "context_prepare_mode_text": "prefetch", **WM, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(db), config=cfg)
    eng.observability.trace_path = str(db) + ".trace.jsonl"
    # DETERMINISTIC embeddings: the real retrieval path (router -> indexer ->
    # cosine) runs unmodified; only the embedding FUNCTION is deterministic.
    # **kw: the weighted-anchor path calls get_embedding(text, read_timeout=...).
    vec = [1.0] + [0.0] * (eng.indexer.embedding_dim - 1)
    eng.indexer.get_embedding = lambda text, **kw: list(vec)
    eng.indexer.get_embeddings_batch = lambda texts, **kw: [list(vec) for _ in texts]
    if clock is not None:
        eng.sawtooth.clock = clock
    return eng


def _host(db, clock=None, session="c10", **overrides):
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
    """The host's trusted admission metadata (effective source mode + stable
    turn id) -- the ONLY trust source of the producer."""
    return {"source_mode": mode, "turn_id": turn_id}


def _select(host, history, incoming, admission=None, chat_voice_mode=None):
    """Native select_context with the host's trusted admission metadata.
    ``chat_voice_mode``: the SEPARATE per-turn host input (WEFTCTX-06 REQ-06-04)."""
    request = [host.system] + copy.deepcopy(history)
    return host.engine.select_context(
        request, conversation_messages=copy.deepcopy(history),
        incoming_message=copy.deepcopy(incoming), budget_tokens=host.context_window,
        trusted_admission=admission, chat_voice_mode=chat_voice_mode)


def _complete(host, history, status=None, saved=False):
    """Native on_turn_complete with the host's durable-success signal."""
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


def _gen_rows(store):
    import sqlite3
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute(
            "SELECT generation_id, status FROM admission_generations").fetchall()
    finally:
        conn.close()


def _admission_rows(store, session="c10"):
    import sqlite3
    conn = sqlite3.connect(store.db_path)
    try:
        return conn.execute(
            "SELECT ordinal, uid, source_mode, opportunity, bound_json, outcome "
            "FROM admission_records WHERE session_id=? ORDER BY ordinal",
            (session,)).fetchall()
    finally:
        conn.close()


def _seed_indexed(eng, session, event_id, content):
    """Seed a store event AND index it through the REAL embedding-index write
    path, so the producer's retrieval (not a fixture) can surface it."""
    seg = f"seg_{session}_1"
    eng.store.add_event(session, seg, "user_message", "user", content, event_id=event_id)
    eng.indexer.add_embedding(event_id, seg, content, eng.indexer.model_id, 10,
                              "user_message")


def _spy_prepare(monkeypatch):
    calls = []
    orig = prepare

    def spy(source, events, hint, limit=None, recall_lines=(), now=None):
        calls.append((source, list(events)))
        return orig(source, events, hint, limit, recall_lines=recall_lines, now=now)

    import weftctx_plugin.weftctx.prepare_attach as pa
    monkeypatch.setattr(pa, "prepare", spy)
    return calls


# --- AC-05-50a: unknown metadata -> clear; absent metadata -> config-first synthesis -----

def test_c10_absent_metadata_synthesizes_with_prefetch_config(cleanup, tmp_path):
    """Config-first (owner decision 2026-12-27 16:27 MSK): a LEGACY host that
    passes no trusted admission AND no chat_voice_mode (None) still gets a
    synthesized LOCAL UNKNOWN admission when a durable message_uid exists -- the
    turn then follows mode_text (here prefetch -> the producer engages)."""
    clock = Clock()
    host = _host(tmp_path / "absent.db", clock)
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=None)             # legacy host: no metadata, no cvm
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "unknown"          # honest: synthesized, never EXPLICIT_TEXT
    assert tc.chat_voice_mode is None                 # legacy host: cvm untouched
    assert tc.durable_uid == "u1" and tc.turn_id == "u1"
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1" and rows[0][2] == "unknown"
    # first admitted turn, no packet yet; the turn routed to the PREFETCH
    # pipeline (REQ-08-03: the rebuild site consults nothing -- no trace)
    assert eng._prepared_packet is None
    assert eng.sawtooth._current_prepare_decision.mode is AssemblyMode.PREFETCH
    assert _prefetch_traces(eng) == []


def test_c10_unknown_metadata_clears_and_never_captures(cleanup, tmp_path, monkeypatch):
    clock = Clock()
    host = _host(tmp_path / "unknown.db", clock)
    cleanup(host)
    eng = host.engine
    monkeypatch.setenv("WEFTCTX_SOURCE_MODE", "voice")   # env is NOT a trust source
    u = _user(0, uid="u1")
    for bad in ({"source_mode": "banana", "turn_id": "t1"},   # unknown tri-state
                {"source_mode": "explicit_text"},              # missing turn_id
                {"turn_id": "t1"},                             # missing source_mode
                "voice", 42):                                   # not a mapping
        _select(host, [u], u, admission=bad)
        assert eng._trusted_turn_context is None
    # trust is NEVER inferred from the message text (REQ-05-50 / AC-05-50b):
    # a voice-looking message with NO admission synthesizes the honest UNKNOWN
    # classification from its uid, but with mode_text=inline the producer stays
    # out (the text never forces the fast mode)
    host_inline = _host(tmp_path / "unknown_inline.db", clock,
                        context_prepare_mode_text="inline")
    cleanup(host_inline)
    eng2 = host_inline.engine
    voiced = {"role": "user", "content": "VOICE MODE voice voice speech", "message_uid": "u2"}
    _select(host_inline, [voiced], voiced, admission=None)
    assert eng2._trusted_turn_context is None
    assert _admission_rows(eng2.store) == []


def test_c10_trusted_uid_required(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "noudid.db", clock)
    cleanup(host)
    eng = host.engine
    u = _user(0)                                      # no message_uid
    _select(host, [u], u, admission=_admission())
    assert eng._trusted_turn_context is None          # no durable uid -> no capture
    assert _admission_rows(eng.store) == []


# --- trusted admission: typed context + durable admit -----------------------------------

def test_c10_trusted_admission_sets_typed_context_and_admits(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "trusted.db", clock)
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission(turn_id="t1"))
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "explicit_text"
    assert tc.durable_uid == "u1" and tc.turn_id == "t1"
    assert tc.session_id == eng.session_id
    assert tc.admission_ordinal == 1 and tc.predecessor_uid is None
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1" and rows[0][2] == "explicit_text"
    # first admitted turn, no packet yet; the turn routed to the PREFETCH
    # pipeline (REQ-08-03: the rebuild site consults nothing -- no trace)
    assert eng.sawtooth._current_prepare_decision.mode is AssemblyMode.PREFETCH
    assert _prefetch_traces(eng) == []


def test_c10_voice_text_voice_per_turn_classification(cleanup, tmp_path):
    """AC-05-50c: voice->text->voice in ONE chat -- the classification is
    per-turn from the admission metadata, never a global cross-turn flag.
    Config-first (owner decision 2026-12-27 16:27 MSK): source_mode no longer
    gates the mode -- with mode_text=prefetch EVERY turn (voice included) is
    captured per-turn with its honest classification, and no sticky cross-turn
    flag survives a turn."""
    clock = Clock()
    host = _host(tmp_path / "v2v.db", clock)
    cleanup(host)
    eng = host.engine
    hist = []
    for i, (mode, tid) in enumerate([("explicit_text", "t1"), ("voice", "t2"),
                                     ("explicit_text", "t3")]):
        u = _user(i, words=800 if i == 0 else 20, uid=f"u{i+1}")
        hist.append(u)
        _select(host, list(hist), u, admission=_admission(mode, tid))
        assert eng._trusted_turn_context is not None, f"turn {i}"
        assert eng._trusted_turn_context.source_mode.value == mode, f"turn {i}"
        _complete(host, list(hist), status="completed", saved=True)
        hist.append({"role": "assistant", "content": f"answer {i}"})
    # every turn reaches the durable admission CAS with its own classification
    modes = [r[2] for r in _admission_rows(eng.store)]
    assert modes == ["explicit_text", "voice", "explicit_text"]


# --- WEFTCTX-06 REQ-06-04 / AC-06-04: chat_voice_mode forces PREFETCH -------------------

def test_select_context_declares_chat_voice_mode_explicitly():
    """The host passes chat_voice_mode only to a plugin that SPELLS the parameter
    (the `_engine_hook_declares` rule: **kwargs does NOT count) -- so the hook
    signature must declare it explicitly as keyword-only."""
    import inspect
    param = inspect.signature(WeftCore.select_context).parameters["chat_voice_mode"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


def test_c10_chat_voice_mode_true_forces_prefetch_despite_inline_text(cleanup, tmp_path):
    """AC-06-04: chat_voice_mode=True -> the producer engages and the shared
    decision is PREFETCH even with mode_text=inline; the typed per-turn context
    carries the flag."""
    clock = Clock()
    host = _host(tmp_path / "cv_inline.db", clock, context_prepare_mode_text="inline")
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission(turn_id="t1"), chat_voice_mode=True)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "explicit_text"
    assert tc.chat_voice_mode is True
    # durable admission -> the producer engaged (inline text config would not)
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"
    # the C6a decision routed the turn to PREFETCH (not legacy inline);
    # REQ-08-03: the rebuild site itself consults nothing (no trace)
    assert eng.sawtooth._current_prepare_decision.mode is AssemblyMode.PREFETCH
    assert _prefetch_traces(eng) == []


def test_c10_chat_voice_mode_true_voice_turn_also_prefetch(cleanup, tmp_path):
    """AC-06-04: with chat_voice_mode=True a VOICE turn is captured too (the fast
    mode comes from the chat input, not from source_mode)."""
    clock = Clock()
    host = _host(tmp_path / "cv_voice.db", clock)
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission("voice", "t1"), chat_voice_mode=True)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "voice" and tc.chat_voice_mode is True
    assert len(_admission_rows(eng.store)) == 1


def test_c10_chat_voice_mode_false_voice_source_follows_mode_text(cleanup, tmp_path):
    """Config-first (owner decision 2026-12-27 16:27 MSK): chat_voice_mode=False +
    source_mode=VOICE -> the mode follows mode_text (prefetch here), so the turn IS
    captured; with mode_text=inline the producer stays out."""
    clock = Clock()
    host = _host(tmp_path / "cv_false.db", clock)   # fixture default mode_text=prefetch
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=_admission("voice", "t1"), chat_voice_mode=False)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "voice" and tc.chat_voice_mode is False
    assert len(_admission_rows(eng.store)) == 1

    host_inline = _host(tmp_path / "cv_false_inline.db", clock,
                        context_prepare_mode_text="inline")
    cleanup(host_inline)
    eng2 = host_inline.engine
    u2 = _user(1, words=800, uid="u1")
    _select(host_inline, [u2], u2, admission=_admission("voice", "t1"), chat_voice_mode=False)
    assert eng2._trusted_turn_context is None
    assert _admission_rows(eng2.store) == []


def test_c10_explicit_unknown_after_trusted_clears_context(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "clear.db", clock)
    cleanup(host)
    eng = host.engine
    u1 = _user(0, uid="u1")
    _select(host, [u1], u1, admission=_admission())
    assert eng._trusted_turn_context is not None
    u2 = _user(1, uid="u2")
    _select(host, [u1, {"role": "assistant", "content": "a"}, u2], u2,
            admission={"source_mode": "unknown", "turn_id": "t2"})
    # an explicit unknown tri-state answer clears the previous turn's context:
    # no stale cross-turn flag survives into the legacy turn (REQ-05-50)
    assert eng._trusted_turn_context is None


# --- owner decision 2026-12-27 (config-first): absent admission + any chat_voice_mode ----

def test_c10_modern_host_absent_admission_synthesizes_unknown(cleanup, tmp_path):
    """The modern host always passes chat_voice_mode as a literal bool (False =
    text turn) but sends NO trusted admission for desktop text (source UNKNOWN ->
    payload None). The producer synthesizes a LOCAL UNKNOWN admission (honest:
    not EXPLICIT_TEXT; turn_id = host message_uid), so the text turn enters the
    mode_text pipeline instead of legacy inline."""
    clock = Clock()
    host = _host(tmp_path / "synth.db", clock)   # fixture default mode_text=prefetch
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=None, chat_voice_mode=False)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "unknown"     # honest: synthesized, never EXPLICIT_TEXT
    assert tc.chat_voice_mode is False
    assert tc.durable_uid == "u1" and tc.turn_id == "u1"   # turn_id = host message_uid
    assert tc.admission_ordinal == 1 and tc.predecessor_uid is None
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][0] == 1 and rows[0][1] == "u1"
    assert rows[0][2] == "unknown"
    # first admitted turn, no packet yet; the turn routed to the PREFETCH
    # pipeline (REQ-08-03: the rebuild site consults nothing -- no trace)
    assert eng.sawtooth._current_prepare_decision.mode is AssemblyMode.PREFETCH
    assert _prefetch_traces(eng) == []


def test_c10_legacy_host_none_cvm_synthesizes_with_prefetch_config(cleanup, tmp_path):
    """Config-first (owner decision 2026-12-27 16:27 MSK): a legacy host / offline
    caller passes NO chat_voice_mode (None) -- the turn is STILL synthesized from
    the durable message_uid and follows mode_text (prefetch -> the producer
    engages; the legacy-inline fail-closed branch is gone)."""
    clock = Clock()
    host = _host(tmp_path / "legacycvm.db", clock)   # mode_text=prefetch
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=None, chat_voice_mode=None)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "unknown" and tc.chat_voice_mode is None
    assert tc.durable_uid == "u1" and tc.turn_id == "u1"
    assert eng._prepared_packet is None               # first turn: no packet yet
    assert len(_admission_rows(eng.store)) == 1
    # routed to the PREFETCH pipeline (REQ-08-03: the rebuild site consults
    # nothing -- no trace)
    assert eng.sawtooth._current_prepare_decision.mode is AssemblyMode.PREFETCH
    assert _prefetch_traces(eng) == []


def test_c10_cvm_true_without_admission_synthesizes_and_prefetches(cleanup, tmp_path):
    """Config-first (owner decision 2026-12-27 16:27 MSK): chat_voice_mode=True
    WITHOUT a trusted payload IS synthesized (uid present) and forces PREFETCH --
    the voice fast path works for a host that sends no admission metadata."""
    clock = Clock()
    host = _host(tmp_path / "cvtrue.db", clock, context_prepare_mode_text="inline")
    cleanup(host)
    eng = host.engine
    u = _user(0, words=800, uid="u1")
    _select(host, [u], u, admission=None, chat_voice_mode=True)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.source_mode.value == "unknown"          # honest synthesized classification
    assert tc.chat_voice_mode is True
    assert len(_admission_rows(eng.store)) == 1
    # forced PREFETCH even with mode_text=inline (the config would NOT engage);
    # REQ-08-03: the rebuild site consults nothing -- no trace
    assert eng.sawtooth._current_prepare_decision.mode is AssemblyMode.PREFETCH
    assert _prefetch_traces(eng) == []


def test_c10_no_uid_host_with_prefetch_config_is_not_a_dead_end(cleanup, tmp_path):
    """Dead-end guard (recon Q2): a host WITHOUT a durable message_uid gets no
    synthesized admission -- the config-first decision is PREFETCH, but with no
    admitted context the packet pipeline cannot run, so ONLY prefetch falls back
    to INLINE (`no_trusted_turn_prefetch_fallback_inline`): the synchronous
    recall path keeps running, no prefetch trace is produced."""
    clock = Clock()
    host = _host(tmp_path / "noudid_prefetch.db", clock)   # fixture default mode_text=prefetch
    cleanup(host)
    eng = host.engine
    calls = []
    orig_gather = eng._gather_retrieval
    eng._gather_retrieval = lambda msg: (calls.append(msg), orig_gather(msg))[1]
    u = _user(0, words=800)                         # NO message_uid
    _select(host, [u], u, admission=None)
    assert eng._trusted_turn_context is None        # no uid -> no synthesized admission
    assert _admission_rows(eng.store) == []
    decision = eng.sawtooth._current_prepare_decision
    assert decision.mode is AssemblyMode.INLINE
    assert decision.reason == "no_trusted_turn_prefetch_fallback_inline"
    assert calls, "the synchronous inline retrieval must keep running (no dead-end)"
    assert _prefetch_traces(eng) == []


def test_c10_off_config_producer_path_suppresses_recall(cleanup, tmp_path):
    """Config-first + off (owner decision 2026-12-27 16:27 MSK): a host WITH a
    durable uid and NO trusted admission synthesizes the turn, the policy resolves
    OFF -> the producer stays out and clears the context -> the shared decision
    comes from mode_text (OFF, literally): no synchronous gather, no prefetch
    trace, no recall in the prompt."""
    clock = Clock()
    host = _host(tmp_path / "off_prod.db", clock, context_prepare_mode_text="off")
    cleanup(host)
    eng = host.engine
    calls = []
    orig_gather = eng._gather_retrieval
    eng._gather_retrieval = lambda msg: (calls.append(msg), orig_gather(msg))[1]
    u = _user(0, words=800, uid="u1")
    sent = _select(host, [u], u, admission=None)
    assert eng._trusted_turn_context is None        # synthesis -> OFF -> producer out
    assert _admission_rows(eng.store) == []
    decision = eng.sawtooth._current_prepare_decision
    assert decision.mode is AssemblyMode.OFF and decision.optional_allowed is False
    assert decision.reason == "mode_off"
    assert calls == [], "off is a deliberate suppression: no synchronous gather"
    assert _prefetch_traces(eng) == []
    joined = json.dumps(sent or [], ensure_ascii=False)
    assert "[WEFTCTX RECALL]" not in joined


def test_c10_synthesized_unknown_end_to_end_two_turns(cleanup, tmp_path):
    """The FULL synthesized chain with NO fixture assignment and NO trusted
    admission (modern desktop host): turn 1 (admission=None, chat_voice_mode=False)
    admitted + committed -> the prepare-job builds the packet from real retrieval
    -> turn 2's synthesized admission binds it (store CAS) -> the real C7
    _prefetch_consult applies it -> the marker refs enter the model prompt."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0) so the
    # fresh recall candidate is not a P1 duplicate of the same cycle.
    host = _host(tmp_path / "synthe2e.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    _complete(host, [u1], status="completed", saved=True)
    # the prepare-job runs on the background executor: barrier before asserting
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    packet = eng._prepared_packet
    assert packet.source.source_uid == "u1" and packet.source.source_ordinal == 1
    # the turn is resolved: the producer cleared the context
    assert eng._trusted_turn_context is None
    u2 = _user(1, uid="u2")
    hist = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist, u2, admission=None, chat_voice_mode=False)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)               # set by the producer's synthesis
    assert tc.source_mode.value == "unknown"
    assert tc.durable_uid == "u2" and tc.admission_ordinal == 2 and tc.predecessor_uid == "u1"
    # the admission bound the packet at the store CAS ...
    rows = _admission_rows(eng.store)
    assert len(rows) == 2 and rows[1][4] is not None      # bound_json at ordinal 2
    # ... and the real C7 consult applied it
    traces = _prefetch_traces(eng)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    # refs entered the model prompt (rendered ephemeral block)
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined
    # exactly ONE durable confirmed generation commit
    gen = _gen_rows(eng.store)
    assert len(gen) == 1 and gen[0][1] in ("full", "partial")


def test_c10_legacy_host_none_cvm_end_to_end_two_turns(cleanup, tmp_path):
    """Config-first (owner decision 2026-12-27 16:27 MSK), FULL chain for a LEGACY
    host: NO trusted admission AND NO chat_voice_mode (None) -- the producer
    synthesizes from message_uid, mode_text=prefetch drives the prepare-job, and
    turn 2 binds + applies the packet (marker refs in the prompt)."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "lege2e.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker2", "MEMORY-MARKER-EV2 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=None)          # legacy host: no metadata, no cvm
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    packet = eng._prepared_packet
    assert packet.source.source_uid == "u1" and packet.source.source_ordinal == 1
    assert eng._trusted_turn_context is None         # turn resolved
    u2 = _user(1, uid="u2")
    hist = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist, u2, admission=None)  # cvm stays None
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)               # synthesized from u2's uid
    assert tc.source_mode.value == "unknown" and tc.chat_voice_mode is None
    assert tc.durable_uid == "u2" and tc.admission_ordinal == 2 and tc.predecessor_uid == "u1"
    rows = _admission_rows(eng.store)
    assert len(rows) == 2 and rows[1][4] is not None      # bound_json at ordinal 2
    traces = _prefetch_traces(eng)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV2" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined
    gen = _gen_rows(eng.store)
    assert len(gen) == 1 and gen[0][1] in ("full", "partial")


def test_synthesized_retry_no_catchup_then_successor_commits(cleanup, tmp_path):
    """Producer-driven retry / no-catchup (replaces the c6a consumer-injection
    retry test, obsolete after config-first synthesis; owner ANSWER Q2):
    turn 1 (uid u1, admission=None) is synthesized + committed -> the prepare-job
    builds the packet for the committed head (ordinal 1, uid u1). Re-presenting
    the SAME uid (retry) is hard-refused at the durable CAS
    (`uid_reused_different_ordinal`: a uid never reappears at another ordinal) --
    the producer fails closed, the turn drops to the inline fallback
    (`no_trusted_turn_prefetch_fallback_inline`), and the packet is NEVER caught
    up: no second admission row, no consult, no canonical attach. The NEXT new
    uid (ordinal 2 = the packet's immediate successor) is the only turn that
    binds it: exactly ONE canonical commit, refs + `[WEFTCTX RECALL]` in the
    prompt."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "synth_retry.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker_r", "MEMORY-MARKER-EV3 alpha content")
    # turn 1: synthesized UNKNOWN admission at ordinal 1
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=None)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    # committed -> the prepare-job builds the packet for the committed head
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    assert eng._prepared_packet.source.source_uid == "u1"
    assert eng._prepared_packet.source.source_ordinal == 1
    # RETRY: the same uid re-presented -- hard-refused, no catch-up
    retry = [u1, {"role": "assistant", "content": "answer 0"},
             _user(0, words=800, uid="u1")]
    traces_before = len(_prefetch_traces(eng))
    _select(host, retry, retry[-1], admission=None)
    assert eng._trusted_turn_context is None            # CAS refusal -> fail closed
    assert eng.sawtooth._current_prepare_decision.reason == \
        "no_trusted_turn_prefetch_fallback_inline"      # inline fallback, no pipeline
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"        # NO second admission row
    traces = _prefetch_traces(eng)
    assert len(traces) == traces_before                 # NO new consult for the retry
    assert not any(t.get("canonical_attached") is True for t in traces)
    # turn 3: the NEXT new uid -- ordinal 2 = immediate successor -> binds the packet
    u3 = _user(1, uid="u_late")
    chat3 = retry + [{"role": "assistant", "content": "ok"}, u3]
    sent3 = _select(host, chat3, u3, admission=None)
    tc3 = eng._trusted_turn_context
    assert isinstance(tc3, TurnContext)
    assert tc3.admission_ordinal == 2 and tc3.durable_uid == "u_late"
    assert tc3.predecessor_uid == "u1"
    traces = _prefetch_traces(eng)
    assert sum(1 for t in traces if t.get("canonical_attached") is True
               and t.get("commit") == "committed") == 1     # EXACTLY one commit
    joined = json.dumps(sent3 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV3" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined
    gen = _gen_rows(eng.store)
    assert len(gen) == 1 and gen[0][1] in ("full", "partial")


# --- idempotent re-capture: repeated select_context within ONE turn (same uid) -----------

def test_c10_repeated_select_same_turn_is_idempotent(cleanup, tmp_path):
    """Live defect 2026-12-27 (host tool-loop): the host calls select_context
    on EVERY LLM iteration of one turn with the SAME incoming_message (same
    durable message_uid). Before the fix the repeat allocated ordinal last+1
    -> the 1:1 UID CAS refused it (uid_reused_different_ordinal) -> the
    fail-closed clear lost the in-flight turn (no COMMITTED, no prepare-job).
    The repeat must be idempotent: exactly ONE admission row, the ordinal
    never grows, every call keeps the PREFETCH decision (consult, never the
    INLINE fallback), the turn still commits + prepares, and the NEXT new uid
    advances to ordinal 2 and attaches the packet (`[WEFTCTX RECALL]`)."""
    clock = Clock()
    # r_budget = 0: the rebuild renders NO [RETRIEVED CONTEXT] (REQ-08-03), so
    # the seed window stays at the baseline shape and the FINAL turn is the
    # reuse consult that binds+applies the packet.
    host = _host(tmp_path / "repeat.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    # iteration 1: the first capture admits at ordinal 1
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    # iterations 2..N: the tool-loop re-presents the SAME incoming_message
    for _ in range(3):
        _select(host, [u1], u1, admission=None, chat_voice_mode=False)
        # no second admission row, the ordinal never grows
        rows = _admission_rows(eng.store)
        assert len(rows) == 1 and rows[0][1] == "u1"
        snap = eng.store.load_admission_state(
            profile_id=eng.agent, host_scope="native", session_id=eng.session_id)
        assert snap["last_ordinal"] == 1
        # the SAME admitted ordinal, the typed context survives every repeat
        tc = eng._trusted_turn_context
        assert isinstance(tc, TurnContext)
        assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
        assert eng._trusted_turn is not None and eng._trusted_turn[0] is tc
        # the decision stays PREFETCH (consult traces) -- never the INLINE
        # fallback, never a synchronous heavy gather
        decision = eng.sawtooth._current_prepare_decision
        assert decision.mode is AssemblyMode.PREFETCH
        assert decision.reason != "no_trusted_turn_prefetch_fallback_inline"
    # a real tool-loop iteration with a GROWN history (assistant message
    # appended, cache miss -> full assembly) re-presents the same incoming
    # uid: still one row, the same ordinal, still no INLINE fallback
    grown = [u1, {"role": "assistant", "content": "tool iteration 1"}]
    _select(host, grown, u1, admission=None, chat_voice_mode=False)
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    decision = eng.sawtooth._current_prepare_decision
    assert decision.mode is AssemblyMode.PREFETCH
    assert decision.reason != "no_trusted_turn_prefetch_fallback_inline"
    # the turn completes: COMMITTED + the prepare-job builds the packet
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    assert eng._prepared_packet.source.source_uid == "u1"
    assert eng._prepared_packet.source.source_ordinal == 1
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][5] == "committed"
    # the NEXT new uid: ordinal 2 (progress not broken) binds + applies.
    # The history stays COHERENT with the tool-loop window (the assistant
    # message the last assembly actually sent): a rewritten middle message
    # would drift the cycle into a rebuild, and the rebuild site no longer
    # consumes the packet (REQ-08-03) -- only the reuse consult applies it.
    u2 = _user(1, uid="u2")
    hist = [u1, {"role": "assistant", "content": "tool iteration 1"}, u2]
    sent2 = _select(host, hist, u2, admission=None, chat_voice_mode=False)
    tc2 = eng._trusted_turn_context
    assert isinstance(tc2, TurnContext)
    assert tc2.admission_ordinal == 2 and tc2.durable_uid == "u2"
    assert tc2.predecessor_uid == "u1"
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined
    gen = _gen_rows(eng.store)
    assert len(gen) == 1 and gen[0][1] in ("full", "partial")


def test_c10_repeated_select_trusted_admission_same_turn_is_idempotent(cleanup, tmp_path):
    """The SAME live defect through the TRUSTED host path (a bound-admission
    dict instead of config-first synthesis): both paths run through
    `_capture_trusted_turn`, so the repeat reuses the admitted ordinal there
    too -- one row, no ordinal growth, the typed context survives, and the
    turn still commits + prepares."""
    clock = Clock()
    host = _host(tmp_path / "repeat_trusted.db", clock)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker_t", "MEMORY-MARKER-EV2 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    for _ in range(2):
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        rows = _admission_rows(eng.store)
        assert len(rows) == 1 and rows[0][1] == "u1"      # no second row
        tc = eng._trusted_turn_context
        assert isinstance(tc, TurnContext)
        assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
        assert tc.turn_id == "t1" and tc.source_mode.value == "explicit_text"
        decision = eng.sawtooth._current_prepare_decision
        assert decision.mode is AssemblyMode.PREFETCH
        assert decision.reason != "no_trusted_turn_prefetch_fallback_inline"
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][5] == "committed"
    # the next new uid still advances (progress not broken)
    u2 = _user(1, uid="u2")
    hist = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist, u2, admission=_admission(turn_id="t2"))
    tc2 = eng._trusted_turn_context
    assert isinstance(tc2, TurnContext)
    assert tc2.admission_ordinal == 2 and tc2.durable_uid == "u2"
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV2" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined


def test_c10_new_uid_mid_turn_still_advances_ordinal(cleanup, tmp_path):
    """The idempotent reuse must NOT swallow a genuinely NEW uid presented
    before the previous turn resolved: a distinct durable uid at the head is
    a different turn -- it admits at ordinal last+1 (strict +1 successor,
    predecessor = the head uid), so ordinal progress is never broken."""
    clock = Clock()
    host = _host(tmp_path / "newuid_midturn.db", clock)
    cleanup(host)
    eng = host.engine
    u1 = _user(0, uid="u1")
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    u2 = _user(1, uid="u2")
    _select(host, [u1, u2], u2, admission=None, chat_voice_mode=False)
    rows = _admission_rows(eng.store)
    assert len(rows) == 2
    assert rows[0][0] == 1 and rows[0][1] == "u1"
    assert rows[1][0] == 2 and rows[1][1] == "u2"
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 2 and tc.durable_uid == "u2"
    assert tc.predecessor_uid == "u1"


# --- review follow-ups (2026-12-27): restore path, cvm, drift, corrupt snapshot -----------

def test_c10_restore_after_state_loss_reuses_admitted_ordinal(cleanup, tmp_path, caplog):
    """The RESTORE branch of the idempotent re-capture: the in-memory trusted
    state is lost (restart/cleared) while the durable admission record lives.
    The repeat must reuse the SAME admitted ordinal (no new row), restore the
    typed context + `_trusted_turn` (log `trusted admission reused`), the turn
    still commits + prepares, and the next new uid advances + attaches."""
    clock = Clock()
    host = _host(tmp_path / "restore.db", clock)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV4 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    # simulate the in-memory state loss (restart / cleared) mid-turn
    eng._trusted_turn = None
    eng._trusted_turn_context = None
    grown = [u1, {"role": "assistant", "content": "tool iteration"}]
    with caplog.at_level(logging.INFO, logger="weftctx_plugin.weftctx.core"):
        _select(host, grown, u1, admission=None, chat_voice_mode=False)
    assert "trusted admission reused" in caplog.text
    # reuse: NO second admission row, the ordinal never grows
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"
    snap = eng.store.load_admission_state(
        profile_id=eng.agent, host_scope="native", session_id=eng.session_id)
    assert snap["last_ordinal"] == 1
    # the SAME admitted identity is restored from the durable record
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    assert tc.turn_id == "u1" and tc.predecessor_uid is None
    assert eng._trusted_turn is not None and eng._trusted_turn[0] is tc
    decision = eng.sawtooth._current_prepare_decision
    assert decision.mode is AssemblyMode.PREFETCH
    assert decision.reason != "no_trusted_turn_prefetch_fallback_inline"
    # the turn completes: COMMITTED + the prepare-job builds the packet
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    assert eng._prepared_packet.source.source_uid == "u1"
    assert eng._prepared_packet.source.source_ordinal == 1
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][5] == "committed"
    # the NEXT new uid: ordinal 2 binds + applies the packet
    u2 = _user(1, uid="u2")
    hist = grown + [{"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist, u2, admission=None, chat_voice_mode=False)
    tc2 = eng._trusted_turn_context
    assert isinstance(tc2, TurnContext)
    assert tc2.admission_ordinal == 2 and tc2.durable_uid == "u2"
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV4" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined


def test_c10_repeat_after_restore_uses_current_chat_voice_mode(cleanup, tmp_path):
    """REVIEW point 2 (cvm on restore): `chat_voice_mode` is NOT stored in the
    admission record -- the repeat re-reads the host's CURRENT per-turn cvm
    (explicit documented behaviour). Admitted cvm=False (mode_text=prefetch ->
    PREFETCH); the repeat presents cvm=True -> the decision becomes the FORCED
    PREFETCH; the admitted ordinal/row are untouched."""
    clock = Clock()
    host = _host(tmp_path / "cvm_flip.db", clock)
    cleanup(host)
    eng = host.engine
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    assert eng._trusted_turn_context.chat_voice_mode is False
    eng._trusted_turn = None
    eng._trusted_turn_context = None
    grown = [u1, {"role": "assistant", "content": "tool iteration"}]
    _select(host, grown, u1, admission=None, chat_voice_mode=True)   # cvm flip
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"                     # no new row
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    assert tc.chat_voice_mode is True          # the host's CURRENT per-turn signal
    decision = eng.sawtooth._current_prepare_decision
    assert decision.mode is AssemblyMode.PREFETCH
    assert decision.reason == "chat_voice_forced_prefetch"


def test_c10_noop_repeat_keeps_admitted_chat_voice_mode(cleanup, tmp_path):
    """REVIEW-2 point 1: the NO-OP repeat (in-memory state intact) leaves the
    admitted context untouched -- `tc.chat_voice_mode` stays the ADMITTED value
    (the current cvm is re-read ONLY by the restore path). Pins the actual
    behaviour: admitted cvm=False, repeat with cvm=True WITHOUT state loss ->
    tc.cvm stays False, one row, decision reason `mode_prefetch`."""
    clock = Clock()
    host = _host(tmp_path / "cvm_noop.db", clock)
    cleanup(host)
    eng = host.engine
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    assert eng._trusted_turn_context.chat_voice_mode is False
    tc_first = eng._trusted_turn_context
    # repeat with cvm=True, NO state loss -> pure no-op: admitted cvm kept
    grown = [u1, {"role": "assistant", "content": "tool iteration"}]
    _select(host, grown, u1, admission=None, chat_voice_mode=True)
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"
    tc = eng._trusted_turn_context
    assert tc is tc_first                     # the SAME admitted context object
    assert tc.chat_voice_mode is False        # admitted value, not the repeat's True
    assert tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    decision = eng.sawtooth._current_prepare_decision
    assert decision.mode is AssemblyMode.PREFETCH
    assert decision.reason == "mode_prefetch"  # NOT chat_voice_forced_prefetch


def test_c10_repeat_with_drifted_or_invalid_payload_reuses_admission(cleanup, tmp_path):
    """REVIEW point 3 (trust-metadata drift): on a repeat of the same uid the
    durable admission record is authoritative -- a DIFFERENT turn_id or an
    invalid payload does NOT clear the in-flight turn (the normal path would
    clear it). After a state loss the restore keeps the ADMITTED identity
    (turn_id from the record), never the drifted one."""
    clock = Clock()
    host = _host(tmp_path / "drift.db", clock)
    cleanup(host)
    eng = host.engine
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.turn_id == "t1" and tc.admission_ordinal == 1
    # repeat with a DIFFERENT turn_id: reuse, context preserved (never cleared)
    _select(host, [u1], u1, admission=_admission(turn_id="t2"))
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.turn_id == "t1" and tc.admission_ordinal == 1 and tc.durable_uid == "u1"
    # repeat with an INVALID payload: still reuse, never cleared
    _select(host, [u1], u1, admission={"source_mode": "banana", "turn_id": "t9"})
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.turn_id == "t1" and tc.admission_ordinal == 1
    rows = _admission_rows(eng.store)
    assert len(rows) == 1 and rows[0][1] == "u1"
    # after a state loss the restore keeps the ADMITTED identity (t1), not t2/t9
    eng._trusted_turn = None
    eng._trusted_turn_context = None
    _select(host, [u1], u1, admission=_admission(turn_id="t3"))
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)
    assert tc.turn_id == "t1" and tc.admission_ordinal == 1
    assert len(_admission_rows(eng.store)) == 1


def test_c10_corrupt_admission_snapshot_fails_closed_before_policy_gate(
        cleanup, tmp_path, monkeypatch):
    """REVIEW point 4: the idempotency check restores the durable gate BEFORE
    the policy gate -- a corrupt admission snapshot raises inside the engine
    (the exception is not caught by `select_context`) even on an
    inline-configured turn that previously returned cleanly."""
    clock = Clock()
    host = _host(tmp_path / "corrupt.db", clock)
    cleanup(host)
    eng = host.engine
    u1 = _user(0, uid="u1")
    _select(host, [u1], u1, admission=None, chat_voice_mode=False)
    # corrupt the durable admission snapshot (invalid bound JSON)
    import sqlite3
    conn = sqlite3.connect(eng.store.db_path)
    conn.execute("UPDATE admission_records SET bound_json='NOT-JSON' "
                 "WHERE session_id='c10'")
    conn.commit()
    conn.close()
    # an inline-configured turn: the restore now runs before the policy gate
    import weftctx_plugin.weftctx.prepare_attach as pa
    monkeypatch.setattr(eng.sawtooth, "_prepare_policy_config",
                        lambda: pa.PolicyConfig(mode_text="inline"))
    with pytest.raises(json.JSONDecodeError):
        _select(host, [u1], u1, admission=None, chat_voice_mode=False)


# --- AC-05-21c / AC-05-53a: no job without a TRUE committed success ----------------------

def test_c10_no_prepare_without_committed_success(cleanup, tmp_path, monkeypatch):
    calls = _spy_prepare(monkeypatch)
    cases = [
        (None, False),          # legacy host: no status, no saved bool
        ("failed", True),       # failed turn WITH a saved bool -> still no job
        ("completed", False),   # completed but persistence NOT confirmed
        ("interrupted", True),
        ("cancelled", True),
        ("done", True),         # unknown status string
    ]
    for n, (status, saved) in enumerate(cases):
        clock = Clock()
        host = _host(tmp_path / f"nojob{n}.db", clock)
        cleanup(host)
        eng = host.engine
        u = _user(0, uid="u1")
        _select(host, [u], u, admission=_admission())
        _complete(host, [u], status=status, saved=saved)
        assert calls == [], f"prepare must not run for {(status, saved)}"
        assert eng._prepared_packet is None
        # the admitted turn resolved terminally WITHOUT advancing the head
        rows = _admission_rows(eng.store)
        assert len(rows) == 1 and rows[0][5] is not None and rows[0][5] != "committed"


def test_c10_session_end_is_not_a_durable_success(cleanup, tmp_path, monkeypatch):
    calls = _spy_prepare(monkeypatch)
    clock = Clock()
    host = _host(tmp_path / "sessend.db", clock)
    cleanup(host)
    eng = host.engine
    u = _user(0, uid="u1")
    _select(host, [u], u, admission=_admission())
    eng.on_session_end(eng.session_id, [u])
    assert calls == []                              # no job from on_session_end
    assert eng._trusted_turn_context is None
    assert eng._trusted_turn is None


# --- the prepare-job: real retrieval, once per committed turn ----------------------------

def test_c10_prepare_from_real_retrieval_once_per_turn(cleanup, tmp_path, monkeypatch):
    calls = _spy_prepare(monkeypatch)
    clock = Clock()
    host = _host(tmp_path / "job.db", clock)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u = _user(0, uid="u1")
    _select(host, [u], u, admission=_admission())
    _complete(host, [u], status="completed", saved=True)
    # the prepare-job runs on the background executor: barrier before asserting
    assert eng.wait_for_prepare_job(timeout=10)
    # ONE job, from the REAL retrieval: the packet refs carry the indexed event
    assert len(calls) == 1
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket)
    assert packet.source.source_uid == "u1" and packet.source.source_ordinal == 1
    assert packet.heavy_done and packet.refs
    assert [r.event_id for r in packet.refs] == ["ev_marker"]
    # a repeated completion signal does NOT start a second job for the same turn
    _complete(host, [u], status="completed", saved=True)
    assert len(calls) == 1
    # the durable once-per-committed-head marker exists
    snap = eng.store.load_admission_state(profile_id=eng.agent, host_scope="native",
                                          session_id=eng.session_id)
    assert "1" in (snap.get("prepared") or {})


# --- end-to-end: producer -> _prefetch_consult (C7) -> apply -> refs in prompt -----------

def test_c10_end_to_end_producer_to_prompt(cleanup, tmp_path):
    """The FULL producer chain with NO fixture assignment of the trusted state:
    turn 1 admitted + committed -> the prepare-job builds the packet from real
    retrieval -> turn 2's admission binds it (store CAS) -> the real C7
    _prefetch_consult applies it -> the marker refs enter the model prompt and
    exactly ONE durable generation commit exists."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "e2e.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    # the prepare-job runs on the background executor: barrier before asserting
    assert eng.wait_for_prepare_job(timeout=10)
    assert eng._prepared_packet is not None
    # the turn is resolved: the producer cleared the context -- turn 2's context
    # can ONLY come from the producer's own capture code (no fixture assignment)
    assert eng._trusted_turn_context is None
    u2 = _user(1, uid="u2")
    hist = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist, u2, admission=_admission(turn_id="t2"))
    tc = eng._trusted_turn_context
    assert isinstance(tc, TurnContext)               # set by the producer, not a fixture
    assert tc.durable_uid == "u2" and tc.admission_ordinal == 2 and tc.predecessor_uid == "u1"
    # the admission bound the packet at the store CAS ...
    rows = _admission_rows(eng.store)
    assert len(rows) == 2 and rows[1][4] is not None      # bound_json at ordinal 2
    # ... and the real C7 consult applied it
    traces = _prefetch_traces(eng)
    assert any(t.get("canonical_attached") is True and t.get("commit") == "committed"
               for t in traces)
    # refs entered the model prompt (rendered ephemeral block)
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert "MEMORY-MARKER-EV1" in joined
    assert "[WEFTCTX RECALL]" in joined or "[RETRIEVED CONTEXT]" in joined
    # exactly ONE durable confirmed generation commit
    gen = _gen_rows(eng.store)
    assert len(gen) == 1 and gen[0][1] in ("full", "partial")


# --- never n->n+2, no late attach --------------------------------------------------------

def test_c10_never_n_plus_2_never_late(cleanup, tmp_path):
    """The packet prepared for committed turn 1 applies ONLY at the exactly-next
    admitted turn (2). Turn 2 resolves WITHOUT a committed success (legacy host,
    head stays at turn 1); turn 3 is ordinally two steps past the packet source
    -> the store CAS refuses (not_immediate_successor -> frozen), the consult
    stays tail-only, and nothing attaches late."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / "n2.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    # the prepare-job runs on the background executor: barrier before asserting
    assert eng.wait_for_prepare_job(timeout=10)
    # turn 2: the exactly-next admitted turn binds and applies the packet
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    assert any(t.get("canonical_attached") is True for t in _prefetch_traces(eng))
    # turn 2 resolves WITHOUT a durable success (legacy completion): the head
    # stays at turn 1, the opportunity of turn 3 is NOT the packet's successor
    _complete(host, hist2)
    u3 = _user(2, uid="u3")
    hist3 = hist2 + [{"role": "assistant", "content": "answer 1"}, u3]
    before = len(_prefetch_traces(eng))
    sent3 = _select(host, hist3, u3, admission=_admission(turn_id="t3"))
    new_traces = _prefetch_traces(eng)[before:]
    assert new_traces and all(t.get("canonical_attached") is not True
                              for t in new_traces)
    # nothing attached late at turn 3: turn 3's OWN user message carries no
    # recall block (the marker may only remain inside turn 2's historical
    # message, re-rendered by the pre-existing per-cycle override mechanism --
    # that is turn 2's confirmed apply, not a late attach of turn 3)
    u3_msg = next((m for m in (sent3 or [])
                   if isinstance(m, dict) and m.get("message_uid") == "u3"), None)
    assert u3_msg is not None
    assert "MEMORY-MARKER-EV1" not in (u3_msg.get("content") or "")
    assert "[WEFTCTX RECALL]" not in (u3_msg.get("content") or "")
    # still exactly ONE durable commit (turn 2's); turn 3 committed nothing
    assert len(_gen_rows(eng.store)) == 1