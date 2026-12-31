"""SPEC-WEFTCTX-08 phase 02 (REQ-08-03, REQ-08-04; AC-08-03, AC-08-04):
`[RETRIEVED CONTEXT]` — ONE pipeline + the tool cap.

1. The rebuild site (`_rebuild_retrieve`) builds `[RETRIEVED CONTEXT]` from the
   FULL retrieval of the current message in EVERY active mode (inline / shadow /
   prefetch — identical pool, identical rendered block); the prefetch path uses
   NO prepared-packet refs and runs NO packet consult at the rebuild site.
   OFF -> no retrieval at all (no `[RETRIEVED CONTEXT]`).
2. The tool cap (`context_tool_output_max_chars`, the ONE `_truncate_tool_content`
   helper shared with `[WEFTCTX RECALL]`) applies inside `[RETRIEVED CONTEXT]`:
   N>0 -> first N chars + the verbatim note with the event id; N=0 ->
   byte-identical; boundary N/N+1; user/assistant and other types untouched;
   several tool candidates capped separately; tail/seed untouched.

Harnesses are reused (test_recall_tool_truncation for the engine-level unit
shape, test_c6a_reuse_rebuild for the native DummyHost integration).
"""
import json
import re

import pytest

from test_c6a_reuse_rebuild import (
    Clock, _big_user, _host, _prefetch_traces, _shutdown, _tc,
)
from test_c10_producer import _seed_indexed
from test_recall_tool_truncation import NOTE_TPL, _cand, _engine
from weftctx_plugin.weftctx.prepare_attach import (
    AssemblyMode, PolicyDecision, PreparedPacket, SourceMode, SourceSnapshot,
    prepare,
)

MODES = (AssemblyMode.INLINE, AssemblyMode.SHADOW, AssemblyMode.PREFETCH)


@pytest.fixture
def cleanup():
    engines = []

    def add(*es):
        engines.extend(es)
        return es[0] if len(es) == 1 else es

    yield add
    for eng in engines:
        for attr in ("_embed_executor", "_enrichment_executor", "_prepare_executor"):
            ex = getattr(eng, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


class _RouterResult:
    candidates_selected = []


def _pool_engine(add, tmp_path, pool, **overrides):
    """An engine whose retrieval returns a CONTROLLED pool (the unit shape)."""
    eng = add(_engine(tmp_path, **overrides))
    eng._gather_retrieval = lambda q, **kw: (_RouterResult(), list(pool), set())
    return eng


def _decision(mode):
    return PolicyDecision(mode=mode, optional_allowed=mode is not AssemblyMode.OFF,
                          reason="phase02-test")


# --- 1. ONE pipeline: inline / shadow / prefetch give the SAME pool (AC-08-03) ------------

def test_rebuild_retrieve_same_pool_in_every_active_mode(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 300),
             _cand("tool_output", "ev_t", "T" * 300)]
    pools = {}
    for mode in MODES:
        eng = _pool_engine(cleanup, tmp_path / mode.value, cands)
        eng.sawtooth._current_prepare_decision = _decision(mode)
        pools[mode] = eng.sawtooth._rebuild_retrieve("вопрос", 1_700_000_000.0)
    assert pools[AssemblyMode.INLINE] == pools[AssemblyMode.SHADOW] \
        == pools[AssemblyMode.PREFETCH]
    # retrieval order (the pool is sorted later, inside _fill_chunks)
    assert [c.event_id for c in pools[AssemblyMode.INLINE]] == ["ev_u", "ev_t"]


def test_rebuild_retrieve_off_returns_empty(cleanup, tmp_path):
    eng = _pool_engine(cleanup, tmp_path, [_cand("user_message", "ev_u", "U")])
    eng.sawtooth._current_prepare_decision = _decision(AssemblyMode.OFF)
    assert eng.sawtooth._rebuild_retrieve("вопрос", 1_700_000_000.0) == []


def test_rebuild_retrieve_prefetch_never_uses_packet_refs(cleanup, tmp_path, monkeypatch):
    """The prefetch rebuild path neither consults the prepared packet nor
    builds candidates from packet refs (`_candidate_for_event` is gone from
    this site): a ready packet with a ref the retrieval would NEVER return
    stays out of the pool, and no consult is traced."""
    cands = [_cand("user_message", "ev_u", "U" * 300)]
    eng = _pool_engine(cleanup, tmp_path, cands)
    saw = eng.sawtooth
    saw._current_prepare_decision = _decision(AssemblyMode.PREFETCH)

    def _boom(*a, **kw):
        raise AssertionError("the rebuild site must NOT consult the packet")

    monkeypatch.setattr(saw, "_prefetch_consult", _boom)
    monkeypatch.setattr(saw, "_candidate_for_event", _boom)
    src = _tc()
    packet = prepare(src, [{"event_id": "ev_packet_only", "message_key": "mk1",
                            "score": 0.99}], "hint", limit=5)
    eng._prepared_packet = packet
    out = saw._rebuild_retrieve("вопрос", 1_700_000_000.0)
    assert [c.event_id for c in out] == ["ev_u"]        # the packet ref is absent
    import os
    assert not os.path.exists(eng.observability.trace_path) \
        or _prefetch_traces(eng) == []                  # no consult was traced


def test_memory_block_identical_across_modes(cleanup, tmp_path):
    """Same pool + same budget -> the SAME rendered [RETRIEVED CONTEXT] block
    in every active mode (the render itself is one function; the modes only
    feed it the same pool)."""
    cands = [_cand("user_message", "ev_u", "U" * 300),
             _cand("assistant_message", "ev_a", "A" * 300)]
    blocks = {}
    for mode in MODES:
        eng = _pool_engine(cleanup, tmp_path / f"mb_{mode.value}", cands)
        eng.sawtooth._current_prepare_decision = _decision(mode)
        pool = eng.sawtooth._rebuild_retrieve("вопрос", 1_700_000_000.0)
        blocks[mode] = eng.sawtooth._memory_block(["[WEFTCTX MEMORY]"], pool, [], 100_000)[0]
    assert blocks[AssemblyMode.INLINE] == blocks[AssemblyMode.SHADOW] \
        == blocks[AssemblyMode.PREFETCH]
    assert "[RETRIEVED CONTEXT]" in blocks[AssemblyMode.INLINE]["content"]


# --- 2. the tool cap inside [RETRIEVED CONTEXT] (AC-08-04) --------------------------------

def _block(add, tmp_path, cands, name="mb", **overrides):
    eng = add(_engine(tmp_path / name, **overrides))
    msg, _loss = eng.sawtooth._memory_block(["[WEFTCTX MEMORY]"], cands, [], 100_000)
    return msg["content"]


def test_cap_zero_byte_identical(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("assistant_message", "ev_a", "A" * 1200),
             _cand("tool_call", "ev_c", "C" * 1200),
             _cand("tool_output", "ev_o", "O" * 1200)]
    # explicit 0 pinned: the built-in default is the production cap since 0.9.0
    out = _block(cleanup, tmp_path, cands, context_tool_output_max_chars=0)
    assert "content truncated" not in out
    for c in cands:
        assert f"[{c.type} id={c.event_id}] {c.content}" in out


def test_cap_n_caps_tool_types_only(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("assistant_message", "ev_a", "A" * 1200),
             _cand("tool_call", "ev_c", "C" * 1200),
             _cand("tool_output", "ev_o", "O" * 1200)]
    out = _block(cleanup, tmp_path, cands, context_tool_output_max_chars=500)
    # several tool candidates -- each capped separately, verbatim note + event id
    assert "[tool_call id=ev_c] " + "C" * 500 + "\n" + NOTE_TPL.format("ev_c") in out
    assert "[tool_output id=ev_o] " + "O" * 500 + "\n" + NOTE_TPL.format("ev_o") in out
    assert out.count("content truncated") == 2
    assert "C" * 501 not in out and "O" * 501 not in out
    # user/assistant stay full
    assert "U" * 1200 in out and "A" * 1200 in out


@pytest.mark.parametrize("length,has_note", [(499, False), (500, False), (501, True)])
def test_cap_boundary_around_n(cleanup, tmp_path, length, has_note):
    out = _block(cleanup, tmp_path, [_cand("tool_output", "ev_t", "T" * length)],
                 name=f"b{length}", context_tool_output_max_chars=500)
    assert ("content truncated" in out) is has_note
    if has_note:
        assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") in out
    else:
        assert "[tool_output id=ev_t] " + "T" * length in out


def test_cap_other_types_never_capped(cleanup, tmp_path):
    # a non-tool, non-chat type (whatever the store carries) is not capped either
    out = _block(cleanup, tmp_path, [_cand("summary", "ev_s", "S" * 1200)],
                 context_tool_output_max_chars=500)
    assert "S" * 1200 in out and "content truncated" not in out


def test_cap_tail_seed_untouched(cleanup, tmp_path):
    """The seed filter runs BEFORE the cap: a candidate already in the seed is
    dropped as a duplicate (never rendered, never capped), and the seed
    messages themselves are not part of the block at all."""
    eng = cleanup(_engine(tmp_path / "seed", context_tool_output_max_chars=500))
    seed = [{"role": "user", "content": "S" * 1200}]
    cands = [_cand("user_message", "ev_dup", "S" * 1200),     # == the seed event
             _cand("tool_output", "ev_t", "T" * 1200)]
    msg, _loss = eng.sawtooth._memory_block(["[WEFTCTX MEMORY]"], cands, seed, 100_000)
    content = msg["content"]
    assert "S" * 1200 not in content                # the seed duplicate is dropped
    assert "ev_dup" not in content
    assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") in content
    assert seed[0]["content"] == "S" * 1200         # the seed message itself is untouched


def test_cap_zero_budget_renders_no_block(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path / "zb", context_tool_output_max_chars=500))
    msg, _loss = eng.sawtooth._memory_block(["[WEFTCTX MEMORY]"],
                                            [_cand("tool_output", "ev_t", "T" * 1200)],
                                            [], 0)
    assert "[RETRIEVED CONTEXT]" not in msg["content"]


# --- 3. integration: the native rebuild prompt is ONE pipeline across modes ---------------

def _deterministic(host):
    eng = host.engine
    vec = [1.0] + [0.0] * (eng.indexer.embedding_dim - 1)
    eng.indexer.get_embedding = lambda text, **kw: list(vec)
    eng.indexer.get_embeddings_batch = lambda texts, **kw: [list(vec) for _ in texts]


def _p1_block(sent):
    return next((m for m in sent if isinstance(m, dict) and m.get("role") == "user"
                 and "[WEFTCTX MEMORY]" in (m.get("content") or "")), None)


def test_rebuild_retrieved_context_identical_across_modes(cleanup, tmp_path):
    """The SAME conversation over the SAME seeded memory renders a byte-identical
    P1 memory block (with [RETRIEVED CONTEXT]) in inline / shadow / prefetch:
    the prefetch rebuild runs the full retrieval, NOT the packet refs (no
    consult is traced at the rebuild site)."""
    retrieved = {}
    for mode in ("inline", "shadow", "prefetch"):
        clock = Clock()
        host = _host(tmp_path / f"uni_{mode}.db", clock, context_prepare_mode_text=mode)
        cleanup(host)
        _deterministic(host)
        _seed_indexed(host.engine, host.engine.session_id, "ev_marker",
                      "MEMORY-MARKER-EV1 alpha content")
        host.engine._trusted_turn_context = _tc()
        clock.t += 30.0
        sent = host.call([_big_user(0, words=800)])     # first call -> rebuild
        p1 = _p1_block(sent)
        assert p1 is not None, mode
        assert "[RETRIEVED CONTEXT]" in p1["content"], mode
        assert "MEMORY-MARKER-EV1" in p1["content"], mode  # the retrieval surfaced it
        if mode == "prefetch":
            # the rebuild site consulted NOTHING (the packet path is gone from it)
            assert _prefetch_traces(host.engine) == []
        # A host-message event id is a random per-engine nonce (make_event_id
        # identity), so it is normalised out of the comparison — the seeded
        # ev_marker id stays verbatim. Without this the blocks can never be
        # equal once the user message itself is a rendered chunk.
        retrieved[mode] = re.sub(r"id=[0-9a-f]{64}", "id=<nonce>",
                                 p1["content"].split("[RETRIEVED CONTEXT]", 1)[1])
    assert retrieved["shadow"] == retrieved["inline"] == retrieved["prefetch"]


def test_off_rebuild_has_no_retrieved_context(cleanup, tmp_path):
    """off: no retrieval at all -> no [RETRIEVED CONTEXT] in the rebuild prompt."""
    clock = Clock()
    host = _host(tmp_path / "off_rc.db", clock, context_prepare_mode_text="off")
    cleanup(host)
    _deterministic(host)
    _seed_indexed(host.engine, host.engine.session_id, "ev_marker",
                  "MEMORY-MARKER-EV1 alpha content")
    host.engine._trusted_turn_context = _tc()
    clock.t += 30.0
    sent = host.call([_big_user(0, words=800)])
    joined = json.dumps(sent, ensure_ascii=False)
    assert "[WEFTCTX MEMORY]" in joined             # the mandatory block stays
    assert "[RETRIEVED CONTEXT]" not in joined