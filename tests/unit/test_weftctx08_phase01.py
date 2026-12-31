"""SPEC-WEFTCTX-08 phase 01 (REQ-08-01, REQ-08-02; AC-08-01 recall part, AC-08-02):
the PREFETCH assembly IS the inline turn-recall operation.

The background build (started at the capture of turn N, while the LLM generates)
runs the SAME pipeline as the inline `_turn_recall` over the SAME input -- the
CURRENT user message (the combined query is gone): full retrieval ->
prompt-present filter -> tool cap -> recall budget -> the same rendered block.
The packet artifact is the FULL operation result (`recall_lines`: the budgeted
rendered lines -- no ref-count limit); the N+1 apply renders those lines with
the `PREFETCH_STALENESS_NOTE` and re-filters against the N+1 prompt. The
durable boundary (admission -> COMMITTED -> generation CAS) is unchanged.

Producer-driven harness (no fixture assignment of the trusted state) -- the
helpers are reused from test_c10_producer, not reimplemented.
"""
import json

import pytest

from test_c10_producer import (
    Clock, _admission, _complete, _host, _prefetch_traces, _select,
    _seed_indexed, _shutdown, _user,
)
from weftctx_plugin.weftctx.prepare_attach import PreparedPacket
from weftctx_plugin.weftctx import strings

PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
RECALL_HEADER = strings.t("sawtooth.recall_header", "en")
TAIL_ONLY_FALLBACK_HINT = strings.t("sawtooth.tail_only_fallback_hint", "en")
NOTE_TPL = "content truncated; request the full version by event id {}"
# watermarks with room for a >8-candidate block inside the recall budget
# (budget = min(max(0.05*H, 4000), (H-L)//2) = 2000 tokens here; the host
# window is 20000 -- hard_max must stay <= window)
WM_BIG = {"assembly_high_watermark_tokens": 12000,
          "assembly_low_watermark_tokens": 8000,
          "assembly_hard_max_tokens": 17000}


@pytest.fixture
def cleanup():
    hosts = []

    def add(*hs):
        hosts.extend(hs)

    yield add
    _shutdown(*hosts)


def _block_from_lines(lines):
    return RECALL_HEADER + "\n" + "\n".join(line for _, line in lines)


def _u2_msg(sent):
    return next(m for m in (sent or [])
                if isinstance(m, dict) and m.get("message_uid") == "u2")


# --- (a) AC-08-01: the prefetch build == the inline _turn_recall --------------------------

def test_prefetch_build_equals_inline_turn_recall(cleanup, tmp_path):
    """For the SAME state and the SAME message the block assembled by the
    prefetch build path (`_run_recall_build` -- the background operation) is
    BYTE-IDENTICAL to the inline `_turn_recall` block: same budget, same
    tool-cap, same header and lines. The only prefetch difference is the moment
    of application (N+1 + the staleness note -- tested in (d))."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0) so the
    # fresh-recall candidate is not a P1 duplicate of the same cycle.
    host = _host(tmp_path / "equiv.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    # the producer chain delivered the assembled block through the packet
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket) and packet.recall_lines
    assert "MEMORY-MARKER-EV1" in "".join(line for _, line in packet.recall_lines)
    # settle the store: the turn's embedding batch is async -- drain it (and the
    # prepare slot) so BOTH re-runs below see the IDENTICAL indexed state
    # (otherwise a candidate may get indexed between the two calls: flake)
    eng._embed_executor.submit(lambda: None).result(timeout=10)
    assert eng.wait_for_prepare_job(timeout=10)
    # SAME state, SAME message: the prefetch build path vs the inline site
    pool, _scope = eng._run_recall_build(u1["content"], skip_tail_dedup=False)
    assert pool is not None
    lines, _events, _stop = eng.sawtooth._recall_finalize(pool)
    prefetch_block = _block_from_lines(lines)
    marks = eng.sawtooth.watermarks()
    inline_block = eng.sawtooth._turn_recall([], u1["content"], marks, clock.t)
    assert prefetch_block == inline_block
    assert "MEMORY-MARKER-EV1" in prefetch_block


# --- (b) no ref-count limit: >8 candidates inside the budget ------------------------------

def test_more_than_eight_candidates_inside_budget(cleanup, tmp_path):
    """AC-08-01: the block volume is bounded ONLY by the recall budget -- the
    `_C10_PREPARE_REF_LIMIT = 8` cap is gone from the route: 12 candidates that
    fit the budget ALL land in the packet (refs and rendered lines)."""
    clock = Clock()
    host = _host(tmp_path / "many.db", clock, **WM_BIG)
    cleanup(host)
    eng = host.engine
    for i in range(12):
        _seed_indexed(eng, eng.session_id, f"ev_{i:02d}", f"MEMORY-EV{i:02d} alpha content")
    u1 = _user(0, words=20, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket)
    assert len(packet.refs) > 8, "the 8-ref cap must be gone"
    assert len(packet.recall_lines) == len(packet.refs) > 8
    assert sum(1 for _, line in packet.recall_lines if "MEMORY-EV" in line) > 8
    # the constant itself is removed from the module
    import weftctx_plugin.weftctx.core as core_module
    assert not hasattr(core_module, "_C10_PREPARE_REF_LIMIT")
    assert not hasattr(eng, "_combined_job_query")


# --- (c) AC-08-02: the build starts at the CAPTURE, not after the answer ------------------

def test_build_starts_at_capture_before_the_answer(cleanup, tmp_path):
    """The heavy build runs at the admission of turn N (the capture inside
    select_context), WHILE the LLM generates: after the select and BEFORE any
    completion signal the speculative slot is already filled; the durable
    publish stays post-COMMITTED (no packet yet)."""
    clock = Clock()
    host = _host(tmp_path / "capture.db", clock)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    gathers = []
    orig = eng._gather_retrieval

    def spy(msg, **kw):
        gathers.append((msg, kw.get("skip_tail_dedup", False)))
        return orig(msg, **kw)

    eng._gather_retrieval = spy
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    # NO completion signal yet: the build slot still fills (started at capture)
    assert eng.wait_for_prepare_job(timeout=10)
    assert gathers, "the retrieval must run at the capture, before the answer"
    assert gathers[0][1] is True            # the speculative gather (stale tail window)
    assert gathers[0][0] == u1["content"]   # query = the CURRENT message only
    assert eng._speculative_build is not None
    assert eng._speculative_build.ordinal == 1
    assert eng._prepared_packet is None     # the publish stays post-COMMITTED


# --- (d) AC-08-02: the N+1 apply renders the assembled block + the note -------------------

def test_apply_at_n_plus_1_renders_block_with_staleness_note(cleanup, tmp_path):
    """Turn N+1 attaches the packet's assembled block (byte-identical lines to
    the build result) under the `PREFETCH_STALENESS_NOTE`; the marker enters
    the N+1 prompt exactly through that block."""
    clock = Clock()
    # r_budget = 0: the turn-1 rebuild renders NO [RETRIEVED CONTEXT] (REQ-08-03:
    # the rebuild now runs the full retrieval), so the marker is NOT already in
    # the N+1 prompt and the attached block is its only carrier (no dedup drop).
    host = _host(tmp_path / "nplus1.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    packet = eng._prepared_packet
    assert packet is not None and packet.recall_lines
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    assert any(t.get("canonical_attached") is True for t in _prefetch_traces(eng))
    content = _u2_msg(sent2).get("content") or ""
    # the note, verbatim, and the assembled block under it
    assert PREFETCH_STALENESS_NOTE in content
    assert _block_from_lines(packet.recall_lines) in content
    assert content.index(PREFETCH_STALENESS_NOTE) < content.index(RECALL_HEADER)
    assert "MEMORY-MARKER-EV1" in content


# --- (e) nothing ready -> the tail-only fallback hint, no waiting -------------------------

def test_nothing_ready_surfaces_fallback_hint(cleanup, tmp_path):
    """REQ-08-02.5: with no usable assembly for the turn (nothing recalled ->
    the packet is not ready), the N+1 turn shows the ONE static fallback hint
    and the LLM never waits."""
    clock = Clock()
    host = _host(tmp_path / "fallback.db", clock)
    cleanup(host)
    eng = host.engine
    # nothing seeded: the build finds nothing -> the packet is not ready
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    u2 = _user(1, uid="u2")
    hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
    sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
    joined = json.dumps(sent2 or [], ensure_ascii=False)
    assert TAIL_ONLY_FALLBACK_HINT in joined
    assert not any(t.get("canonical_attached") is True for t in _prefetch_traces(eng))
    assert RECALL_HEADER not in joined


# --- (f) chat_voice_mode=True -> prefetch under ANY mode_text -----------------------------

@pytest.mark.parametrize("mode_text", ["inline", "off", "shadow"])
def test_chat_voice_mode_true_builds_prefetch_under_any_mode_text(cleanup, tmp_path,
                                                                  mode_text):
    """AC-08-06/REQ-08-06: chat_voice_mode=True forces PREFETCH regardless of
    the text config -- the producer engages AND the background build assembles
    the recall block (the admission/consult routing itself is covered by
    test_c10_producer's cvm suite)."""
    clock = Clock()
    # SPEC-WEFTCTX-10: keep the marker OUT of frozen P1 (budget 0).
    host = _host(tmp_path / f"cvm_{mode_text}.db", clock,
                 context_prepare_mode_text=mode_text,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    cleanup(host)
    eng = host.engine
    _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
    u1 = _user(0, words=800, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"), chat_voice_mode=True)
    assert eng._trusted_turn_context is not None      # the producer engaged
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    packet = eng._prepared_packet
    assert isinstance(packet, PreparedPacket)
    assert packet.recall_lines                        # the build assembled the block
    assert "MEMORY-MARKER-EV1" in "".join(line for _, line in packet.recall_lines)


# --- the tool cap applies to the prefetch-assembled block (same pipeline) -----------------

def test_prefetch_block_tool_cap_applied_at_build(cleanup, tmp_path):
    """REQ-08-01.1/06-03: the tool candidates in the prefetch-assembled block
    are capped by the SAME `_truncate_tool_content` step of the shared
    pipeline (build time; the N+1 render uses the capped lines verbatim)."""
    clock = Clock()
    host = _host(tmp_path / "toolcap.db", clock, **WM_BIG,
                 context_tool_output_max_chars=500)
    cleanup(host)
    eng = host.engine
    sid = eng.session_id
    eng.store.add_event(sid, f"seg_{sid}_1", "tool_output", "tool", "T" * 1200,
                        event_id="ev_tool")
    eng.indexer.add_embedding("ev_tool", f"seg_{sid}_1", "T" * 1200,
                              eng.indexer.model_id, 10, "tool_output")
    u1 = _user(0, words=20, uid="u1")
    _select(host, [u1], u1, admission=_admission(turn_id="t1"))
    _complete(host, [u1], status="completed", saved=True)
    assert eng.wait_for_prepare_job(timeout=10)
    packet = eng._prepared_packet
    assert packet is not None and packet.recall_lines
    block = _block_from_lines(packet.recall_lines)
    assert "[tool_output id=ev_tool] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_tool") in block
    assert "T" * 501 not in block