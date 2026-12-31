"""SPEC-WEFTCTX-08 phase 03 (REQ-08-05 variant A, REQ-08-01.7; AC-08-05):
the PREFETCH rebuild at the WATERMARK threshold is DEFERRED -- the heavy
retrieval of turn N's message is prepared in the background (the LLM never
waits), turn N keeps the old snapshot (reuse), and the prepared rebuild is
applied at turn N+1 with the `PREFETCH_STALENESS_NOTE` next to
`[RETRIEVED CONTEXT]`. Overflow and the first cycle stay SYNCHRONOUS in every
mode (the reuse path has no hard-cap check; the first cycle has no old
snapshot). Topic-aware seed and [TOPIC HISTORY] run in prefetch exactly like
in inline; OFF stays suppressed.

Harnesses reused: test_c6a_reuse_rebuild (native host integration),
test_f4_topic (topic dialogue + embeddings), test_recall_tool_truncation (_cand).
"""
import json

import pytest

from test_c6a_reuse_rebuild import (
    Clock, _big_user, _host, _records, _shutdown, _tc,
)
from test_f4_topic import _host as _topic_f4_host, _turns
from test_recall_tool_truncation import _cand
from weftctx_plugin.weftctx import strings

PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
TAIL_ONLY_FALLBACK_HINT = strings.t("sawtooth.tail_only_fallback_hint", "en")

@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


def _deterministic(eng):
    vec = [1.0] + [0.0] * (eng.indexer.embedding_dim - 1)
    eng.indexer.get_embedding = lambda text, **kw: list(vec)
    eng.indexer.get_embeddings_batch = lambda texts, **kw: [list(vec) for _ in texts]
    return eng


def _calls(engine):
    return [r for r in _records(engine) if r.get("kind") == "call"]


def _wait_prepare(engine, timeout=10.0):
    """Barrier on the single prepare executor: every job submitted BEFORE this
    call (the deferred rebuild retrieval included) has finished by the time
    the barrier returns (FIFO, max_workers=1)."""
    engine._prepare_executor.submit(lambda: None).result(timeout=timeout)


def _grow_to_watermark(host, clock, max_turns=40):
    """First turn: the FIRST-CYCLE rebuild (synchronous in every mode).
    Then grow one turn at a time until the reuse-path watermark trigger
    populates the deferred slot (prefetch) -- or a sync rebuild fires
    (inline/off). Returns (chat, trigger_index, sent_at_trigger)."""
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    host.call(list(chat))
    for i in range(1, max_turns):
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
        chat.append(_big_user(i, words=20))
        clock.t += 30.0
        sent = host.call(list(chat))
        saw = host.engine.sawtooth
        last = _calls(host.engine)[-1]
        if last["call_mode"] == "sawtooth_rebuild":
            return chat, i, sent, "sync"
        if saw._deferred_rebuild is not None:
            return chat, i, sent, "deferred"
    raise AssertionError("watermark trigger not reached")


# --- 1. variant A: defer at the watermark, apply at N+1 -----------------------------------

class _RouterResult:
    candidates_selected = []


def test_prefetch_watermark_defers_and_applies_at_n_plus_1(cleanup, tmp_path):
    """REQ-08-05.1/.2: the watermark turn (N) does NOT rebuild synchronously --
    it reuses the old snapshot while the retrieval of N's message runs in the
    background; the NEXT turn (N+1) applies the prepared rebuild: reason
    "watermark", deferred_apply detail, [RETRIEVED CONTEXT] from the prepared
    retrieval + PREFETCH_STALENESS_NOTE next to it; P0/P1/seed intact."""
    clock = Clock()
    host = _host(tmp_path / "defer.db", clock, context_prepare_mode_text="prefetch",
                 protected_tail_turns=2)
    cleanup(host)
    eng = host.engine
    # CONTROLLED retrieval pool: the marker carries a fragment of the QUERY, so
    # the background retrieval of turn N's message is distinguishable from the
    # first-cycle rebuild's retrieval of turn 0's message.
    eng._gather_retrieval = lambda q, **kw: (
        _RouterResult(),
        [_cand("user_message", "ev_p03", "MEMORY-MARKER-P03 query=" + (q or "")[:12])],
        set())
    host.engine._trusted_turn_context = _tc()
    chat, n, sent_n, kind = _grow_to_watermark(host, clock)
    assert kind == "deferred", "the prefetch watermark must defer, not rebuild"
    # turn N: the LLM got the OLD snapshot -- reuse, no rebuild, no note yet
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_reuse"
    joined_n = json.dumps(sent_n, ensure_ascii=False)
    assert PREFETCH_STALENESS_NOTE not in joined_n
    marker_n = "MEMORY-MARKER-P03 query=" + chat[-1]["content"][:12]
    assert marker_n not in joined_n          # turn N's retrieval is NOT applied yet
    cycle_at_n = eng.sawtooth.cycle["cycle_id"]
    # the background retrieval finished and carries turn N's marker
    _wait_prepare(eng)
    slot = eng.sawtooth._deferred_rebuild
    assert slot is not None and slot["done"] and slot["reason"] == "watermark"
    assert any(marker_n in (c.content or "") for c in slot["result"])
    # turn N+1: the prepared rebuild is applied
    chat.append({"role": "assistant", "content": "answer n " + "ipsum " * 20})
    chat.append(_big_user(n + 1, words=20))
    clock.t += 30.0
    sent = host.call(list(chat))
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_rebuild"
    assert last["reason"] == "watermark"
    assert last.get("detail", {}).get("deferred_apply") is True
    assert eng.sawtooth.cycle["cycle_id"] > cycle_at_n
    assert eng.sawtooth._deferred_rebuild is None      # consumed
    joined = json.dumps(sent, ensure_ascii=False)
    assert "[RETRIEVED CONTEXT]" in joined             # prepared retrieval rendered
    assert PREFETCH_STALENESS_NOTE in joined           # the lag note, verbatim
    assert joined.index("[RETRIEVED CONTEXT]") < joined.index(PREFETCH_STALENESS_NOTE) \
        < joined.index(marker_n)                       # the note sits next to the block
    assert "[WEFTCTX MEMORY]" in joined                # P1 intact
    assert "[MEMORY ACCESS]" in joined                 # P0 hint intact
    assert f"question {n + 1} " in joined              # the current turn is in the seed


def test_deferred_slot_dies_with_the_session_reset(cleanup, tmp_path):
    """REQ-08-05 fallback: a session reset clears the pending preparation --
    a late result can never be applied to a new session."""
    clock = Clock()
    host = _host(tmp_path / "reset.db", clock, context_prepare_mode_text="prefetch",
                 protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc()
    chat, n, _sent, kind = _grow_to_watermark(host, clock)
    assert kind == "deferred"
    assert eng.sawtooth._deferred_rebuild is not None
    eng.on_session_reset()
    assert eng.sawtooth._deferred_rebuild is None
    _wait_prepare(eng)
    # a fresh session works normally: no crash, no stale apply
    eng.on_session_start("fresh")
    host.engine._trusted_turn_context = _tc(session="fresh")
    sent = host.call([_big_user(0, words=800)])
    assert sent is not None


# --- 2. fallback: not ready / stale / error -> safe reuse, never a crash -------------------

def test_not_ready_slot_keeps_reuse_and_applies_when_done(cleanup, tmp_path):
    """A pending (not-done) slot keeps the turn on the old snapshot (reuse,
    the LLM never waits); once the result lands, the NEXT turn applies it."""
    clock = Clock()
    host = _host(tmp_path / "pending.db", clock, context_prepare_mode_text="prefetch",
                 protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc()
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    host.call(list(chat))                     # first-cycle rebuild
    # a hand-made NOT-DONE slot (same session + cycle): reuse must continue
    saw = eng.sawtooth
    saw._deferred_rebuild = {"query": "q", "reason": "watermark",
                             "session_id": eng.session_id,
                             "cycle_id": saw.cycle["cycle_id"],
                             "done": False, "result": None}
    chat.append({"role": "assistant", "content": "answer 0 " + "ipsum " * 20})
    chat.append(_big_user(1, words=20))
    clock.t += 30.0
    host.call(list(chat))
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_reuse"          # no waiting, no rebuild
    assert saw._deferred_rebuild is not None              # the slot survives
    # the result lands -> the next turn applies it (empty retrieval: safe fallback)
    saw._deferred_rebuild["done"] = True
    saw._deferred_rebuild["result"] = []
    chat.append({"role": "assistant", "content": "answer 1 " + "ipsum " * 20})
    chat.append(_big_user(2, words=20))
    clock.t += 30.0
    sent = host.call(list(chat))
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_rebuild"
    assert last["reason"] == "watermark"
    joined = json.dumps(sent, ensure_ascii=False)
    assert TAIL_ONLY_FALLBACK_HINT in joined              # empty retrieval: the hint
    assert "[RETRIEVED CONTEXT]" not in joined


def test_stale_slot_is_discarded_without_applying(cleanup, tmp_path):
    """A slot from another session (or cycle) is discarded silently: the turn
    stays on the normal reuse path, nothing is applied, nothing crashes."""
    clock = Clock()
    host = _host(tmp_path / "stale.db", clock, context_prepare_mode_text="prefetch",
                 protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc()
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    host.call(list(chat))
    saw = eng.sawtooth
    saw._deferred_rebuild = {"query": "q", "reason": "watermark",
                             "session_id": "OTHER-SESSION",
                             "cycle_id": saw.cycle["cycle_id"],
                             "done": True, "result": []}
    chat.append({"role": "assistant", "content": "answer 0 " + "ipsum " * 20})
    chat.append(_big_user(1, words=20))
    clock.t += 30.0
    host.call(list(chat))
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_reuse"
    assert saw._deferred_rebuild is None                  # discarded


def test_retrieval_error_in_background_is_safe(cleanup, tmp_path, monkeypatch):
    """A failing background retrieval yields an empty result: the applied
    rebuild falls back safely (the tail-only hint), no exception escapes."""
    clock = Clock()
    host = _host(tmp_path / "err.db", clock, context_prepare_mode_text="prefetch",
                 protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc()
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    host.call(list(chat))                     # first cycle: REAL retrieval runs here
    # only the BACKGROUND job sees the failure from here on
    monkeypatch.setattr(eng.sawtooth, "_retrieve",
                        lambda q, now: (_ for _ in ()).throw(RuntimeError("boom")))
    saw = eng.sawtooth
    # grow until the real watermark trigger arms the deferred slot
    for i in range(1, 40):
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
        chat.append(_big_user(i, words=20))
        clock.t += 30.0
        host.call(list(chat))
        if saw._deferred_rebuild is not None:
            break
    else:
        raise AssertionError("watermark trigger not reached")
    _wait_prepare(eng)
    slot = saw._deferred_rebuild
    assert slot["done"] and slot["result"] == []         # the error became []
    chat.append({"role": "assistant", "content": "answer n " + "ipsum " * 20})
    chat.append(_big_user(99, words=20))
    clock.t += 30.0
    sent = host.call(list(chat))
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_rebuild"
    joined = json.dumps(sent, ensure_ascii=False)
    assert TAIL_ONLY_FALLBACK_HINT in joined


# --- 3. overflow and the first cycle stay synchronous --------------------------------------

def test_overflow_rebuild_stays_synchronous_in_prefetch(cleanup, tmp_path):
    """The hard overflow (effective > hard) rebuilds SYNCHRONOUSLY in prefetch:
    the reuse path has no hard-cap check, so deferring it would silently send
    a past-hard prompt. min-steps blocks the watermark branch, overflow fires."""
    clock = Clock()
    host = _host(tmp_path / "ovf.db", clock, context_prepare_mode_text="prefetch",
                 assembly_min_steps_between_rebuilds=100, protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc()
    chat = [_big_user(0, words=800)]
    clock.t += 30.0
    host.call(list(chat))                     # first cycle: sync watermark rebuild
    assert _calls(eng)[-1]["reason"] == "watermark"
    fired = False
    for i in range(1, 30):
        chat.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * 20})
        chat.append(_big_user(i, words=20))
        clock.t += 30.0
        host.call(list(chat))
        last = _calls(eng)[-1]
        if last["call_mode"] == "sawtooth_rebuild":
            assert last["reason"] == "overflow"          # EXACT: never deferred
            assert eng.sawtooth._deferred_rebuild is None
            fired = True
            break
        assert last["call_mode"] == "sawtooth_reuse"
    assert fired, "the overflow trigger never fired"


def test_inline_watermark_rebuild_stays_synchronous(cleanup, tmp_path):
    """REQ-08-05.3: in INLINE the watermark rebuild stays synchronous on the
    trigger turn itself -- no deferred slot is ever created."""
    clock = Clock()
    host = _host(tmp_path / "inline.db", clock)      # default mode: inline
    cleanup(host)
    eng = host.engine
    _deterministic(eng)
    chat, n, sent, kind = _grow_to_watermark(host, clock)
    assert kind == "sync"
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_rebuild"
    assert last["reason"] == "watermark"
    assert eng.sawtooth._deferred_rebuild is None
    joined = json.dumps(sent, ensure_ascii=False)
    assert PREFETCH_STALENESS_NOTE not in joined      # the note is prefetch-only


# --- 4. off: no [RETRIEVED CONTEXT], no deferral -------------------------------------------

def test_off_mode_has_no_retrieved_context_and_no_deferral(cleanup, tmp_path):
    clock = Clock()
    host = _host(tmp_path / "off.db", clock, context_prepare_mode_text="off",
                 protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc()
    chat, n, sent, kind = _grow_to_watermark(host, clock)
    assert kind == "sync"                            # off never defers
    assert eng.sawtooth._deferred_rebuild is None
    joined = json.dumps(sent, ensure_ascii=False)
    assert "[RETRIEVED CONTEXT]" not in joined
    assert "[WEFTCTX MEMORY]" in joined              # P0/P1 state/goals/seed remain


# --- 5. chat_voice_mode=True -> the prefetch deferred path ---------------------------------

def test_chat_voice_mode_true_uses_the_deferred_path(cleanup, tmp_path):
    """AC-08-06/REQ-08-06: cvm=True forces PREFETCH under mode_text=inline --
    the watermark deferral engages through the voice-forced decision."""
    clock = Clock()
    host = _host(tmp_path / "cvm.db", clock, context_prepare_mode_text="inline",
                 protected_tail_turns=2)
    cleanup(host)
    eng = _deterministic(host.engine)
    host.engine._trusted_turn_context = _tc(chat_voice_mode=True)
    chat, n, sent, kind = _grow_to_watermark(host, clock)
    assert kind == "deferred"
    _wait_prepare(eng)
    chat.append({"role": "assistant", "content": "answer n " + "ipsum " * 20})
    chat.append(_big_user(n + 1, words=20))
    clock.t += 30.0
    host.call(list(chat))
    last = _calls(eng)[-1]
    assert last["call_mode"] == "sawtooth_rebuild"
    assert last["reason"] == "watermark"


# --- 6. topic parity: prefetch == inline (AC-08-05) ----------------------------------------

def _topic_host(tmp_path, name, mode):
    # f4 harness: watermarks sized for the topic dialogue + deterministic
    # topic embeddings (the c6a harness starves the topic-history budget).
    host = _topic_f4_host(tmp_path / name, context_prepare_mode_text=mode,
                          topic_min_seed_ratio=0.05)
    host.engine._trusted_turn_context = _tc(session=host.engine.session_id)
    return host


def test_topic_history_and_seed_parity_between_inline_and_prefetch(cleanup, tmp_path):
    """The SAME topic-shift-then-return dialogue, forced through a resume
    rebuild in INLINE and in PREFETCH: the [TOPIC HISTORY] block and the
    topic-aware seed are IDENTICAL -- they are not disabled for prefetch
    (AC-08-05). Per-run identifiers elsewhere in P1 (retrieved event ids,
    segment counters) are not part of the parity contract."""
    prompts = {}
    for mode in ("inline", "prefetch"):
        host = _topic_host(tmp_path / mode, f"topic.db", mode)
        cleanup(host)
        chat = _turns("рыбалку", 0, 8) + _turns("микроконтроллеры", 8, 30) \
            + _turns("рыбалку", 38, 8)
        for i in range(0, len(chat) - 2, 2):
            host.call(chat[: i + 1])
        host.engine.config._config["assembly_resume_rebuild"] = "always"
        host.engine.sawtooth.mark_resume()
        prompt = host.call(chat[:-1])
        rec = _calls(host.engine)[-1]
        assert rec["call_mode"] == "sawtooth_rebuild"
        prompts[mode] = prompt
    # The TOPIC MECHANISMS are compared directly: the [TOPIC HISTORY] block and
    # the topic trace fields must be IDENTICAL between the two modes. (The rest
    # of P1 carries per-run identifiers -- retrieved event ids, cross-session
    # and segment counters -- which are not part of the parity contract.)
    def _topic_history_block(p):
        c = p[1]["content"]
        if "[TOPIC HISTORY]" not in c:
            return None
        block = c.split("[TOPIC HISTORY]", 1)[1]
        return "[TOPIC HISTORY]" + block.split("[RETRIEVED CONTEXT]")[0].split("[CROSS-SESSION")[0]
    assert _topic_history_block(prompts["inline"]) == _topic_history_block(prompts["prefetch"])
    assert _topic_history_block(prompts["prefetch"]) is not None
    memory = prompts["prefetch"][1]["content"]
    assert "Вопрос 0 про рыбалку" in memory
    # the topic-aware seed: the off-topic stretch is not verbatim
    seed_users = [m["content"] for m in prompts["prefetch"][2:] if m.get("role") == "user"]
    assert seed_users and all("микроконтроллер" not in t for t in seed_users)


def test_off_mode_stays_topic_suppressed(cleanup, tmp_path):
    """Invariant 11: OFF keeps the topic mechanisms suppressed (the parity is
    prefetch-only)."""
    host = _topic_host(tmp_path / "off", "topic.db", "off")
    cleanup(host)
    chat = _turns("рыбалку", 0, 8) + _turns("микроконтроллеры", 8, 30) \
        + _turns("рыбалку", 38, 8)
    for i in range(0, len(chat) - 2, 2):
        host.call(chat[: i + 1])
    host.engine.config._config["assembly_resume_rebuild"] = "always"
    host.engine.sawtooth.mark_resume()
    prompt = host.call(chat[:-1])
    rec = _calls(host.engine)[-1]
    assert rec["call_mode"] == "sawtooth_rebuild"
    assert rec["topic"] == {"enabled": False}
    assert "[TOPIC HISTORY]" not in prompt[1]["content"]