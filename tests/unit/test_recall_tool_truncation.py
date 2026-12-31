"""WEFTCTX-06 phase 04 / REQ-06-03 (AC-06-03): managed truncation of tool
candidates (tool_call/tool_output) inside the [WEFTCTX RECALL] block.
WEFTCTX-08 REQ-08-04 extends the SAME helper to [RETRIEVED CONTEXT] (the
block-level contract is pinned in section 5; the full matrix lives in
test_weftctx08_phase02).

`context_tool_output_max_chars` (0 = no truncation, byte-identical; the 0.9.0
built-in default is the production cap 500) —
N > 0 caps the tool-candidate content at N chars + one note line carrying the
event id usable with fetch_event. user/assistant replies are never truncated;
tail/seed outside the memory blocks (and the existing oversized-message cap)
stay untouched.
"""
import pytest

from weftctx_plugin.config import DEFAULT_CONFIG, PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.router import RetrievalCandidate
from weftctx_plugin.weftctx import strings

NOTE_TPL = "content truncated; request the full version by event id {}"
PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
RECALL_HEADER = strings.t("sawtooth.recall_header", "en")


def _engine(tmp_path, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    values = {"assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              "assembly_token_calibration": False, **overrides}
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / "t.db"), config=cfg)
    eng.observability.trace_path = str(tmp_path / "t.db") + ".trace.jsonl"
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    return eng


@pytest.fixture
def cleanup():
    engines = []

    def add(*es):
        engines.extend(es)
        return es[0] if len(es) == 1 else es

    yield add
    for eng in engines:
        for attr in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(eng, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


def _cand(etype, eid, content, score=0.5):
    return RetrievalCandidate(event_id=eid, score=score, content=content,
                              type=etype, timestamp="2026-12-27 10:00:00")


def _turn_recall(cleanup, tmp_path, cands, **overrides):
    """_turn_recall over a controlled pool with a generous budget (the recall
    site of the reuse path, sawtooth `_turn_recall`)."""
    eng = cleanup(_engine(tmp_path, **overrides))
    saw = eng.sawtooth
    saw._turn_recall_budget = lambda marks: 100_000

    # _gather_retrieval returns (router_result, deduped_candidates, protected_ids);
    # the recall pool is built from the DEDUPED list (the router_result is only
    # consulted for tail-protected ids inside _with_tail_dropped).
    class _RouterResult:
        candidates_selected = []

    eng._gather_retrieval = lambda q, **kw: (_RouterResult(), cands, set())
    return saw._turn_recall([], "вопрос", {"high": 800, "low": 600}, 1_700_000_000.0)


# --- 1. explicit 0: the RECALL output stays byte-identical (AC-06-03) -------------------

def test_zero_recall_output_unchanged(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("assistant_message", "ev_a", "A" * 1200),
             _cand("tool_output", "ev_t", "T" * 1200)]
    # explicit 0 pinned: the built-in default is the production cap since 0.9.0
    out = _turn_recall(cleanup, tmp_path, cands, context_tool_output_max_chars=0)
    # golden: the exact legacy format -- header + one "[type id=event_id] content" line
    # per candidate, sorted by (-score, event_id), nothing truncated
    expected = RECALL_HEADER + "\n" + "\n".join(
        f"[{c.type} id={c.event_id}] {c.content}"
        for c in sorted(cands, key=lambda c: (-c.score, c.event_id)))
    assert out == expected
    assert "content truncated" not in out


def test_default_cap_truncates_like_explicit_500(cleanup, tmp_path):
    # 0.9.0: the built-in default is the production cap; it truncates exactly
    # like an explicit 500 (and unlike explicit 0, which keeps the legacy text).
    cands = [_cand("tool_call", "ev_t", "T" * 1200)]
    default = _turn_recall(cleanup, tmp_path / "d", cands)
    explicit = _turn_recall(cleanup, tmp_path / "e", cands,
                            context_tool_output_max_chars=500)
    legacy = _turn_recall(cleanup, tmp_path / "z", cands,
                          context_tool_output_max_chars=0)
    assert default == explicit
    assert "T" * 1200 in legacy and "content truncated" not in legacy


# --- 2. N > 0: only tool candidates are capped -----------------------------------------

def test_n500_truncates_tool_only(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("assistant_message", "ev_a", "A" * 1200),
             _cand("tool_output", "ev_t", "T" * 1200)]
    out = _turn_recall(cleanup, tmp_path, cands, context_tool_output_max_chars=500)
    assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") in out
    assert "T" * 501 not in out                       # nothing beyond the cap
    assert "U" * 1200 in out and "A" * 1200 in out   # user/assistant stay full
    assert out.count("content truncated") == 1


def test_tool_call_and_tool_output_both_capped(cleanup, tmp_path):
    cands = [_cand("tool_call", "ev_c", "C" * 1200),
             _cand("tool_output", "ev_o", "O" * 1200)]
    out = _turn_recall(cleanup, tmp_path, cands, context_tool_output_max_chars=500)
    # several tool candidates in ONE recall block -- each truncated separately
    assert "[tool_call id=ev_c] " + "C" * 500 + "\n" + NOTE_TPL.format("ev_c") in out
    assert "[tool_output id=ev_o] " + "O" * 500 + "\n" + NOTE_TPL.format("ev_o") in out
    assert out.count("content truncated") == 2


# --- 3. the boundary around N ----------------------------------------------------------

@pytest.mark.parametrize("length,has_note", [(499, False), (500, False), (501, True)])
def test_boundary_around_limit(cleanup, tmp_path, length, has_note):
    out = _turn_recall(cleanup, tmp_path, [_cand("tool_output", "ev_t", "T" * length)],
                       context_tool_output_max_chars=500)
    assert ("content truncated" in out) is has_note
    if has_note:
        assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") in out
    else:
        assert "[tool_output id=ev_t] " + "T" * length in out


# --- 4. the attached (PREFETCH confirmed-apply) recall site ------------------------------
# WEFTCTX-08: the attached block IS the packet's assembled result -- the recall
# operation's budgeted, tool-capped lines (`recall_lines`). The unbudgeted
# attached render is gone; the tool cap for the prefetch block is applied by the
# SAME pipeline at build time (sections 1-3 cover that pipeline -- the prefetch
# build runs it verbatim; the producer-driven cap check lives in
# test_weftctx08_phase01). The render itself prepends the staleness note and
# drops lines that are unresolved (rights) or already in the N+1 prompt.

from weftctx_plugin.weftctx.prepare_attach import (  # noqa: E402
    PreparedPacket, SourceMode, SourceSnapshot,
)


def _packet(lines):
    snap = SourceSnapshot(profile_id="p", host_scope="gui", session_id="s",
                          source_uid="u0", source_ordinal=1,
                          source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=0,
                          anchor_key="a", prefix_keys=("k1",), model="m", route="r",
                          acl_revision=0, forget_revision=0)
    return PreparedPacket(source=snap, refs=(), heavy_done=True, created_at=0.0,
                          recall_lines=tuple(lines))


def test_attached_recall_default_zero_byte_identical(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    lines = (("ev1", f"[user_message id=ev1] {'U' * 700}"),
             ("ev2", f"[tool_output id=ev2] {'T' * 700}"))
    out = eng.sawtooth._render_attached_recall(_packet(lines), ["ev1", "ev2"], "")
    # golden: the note + the SAME header/lines the operation assembled (default
    # limit 0: nothing truncated -- byte-identical)
    legacy = (PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER + "\n"
              + "\n".join(line for _, line in lines))
    assert out == legacy


def test_attached_recall_lines_carry_the_build_time_tool_cap(cleanup, tmp_path):
    """The block content is the assembled (already capped) lines verbatim: the
    tool cap happened in the recall operation at build time, the render never
    re-caps and never drops the cap note."""
    eng = cleanup(_engine(tmp_path, context_tool_output_max_chars=500))
    capped = "T" * 500 + "\n" + NOTE_TPL.format("ev2")
    lines = (("ev1", f"[user_message id=ev1] {'U' * 700}"),
             ("ev2", f"[tool_output id=ev2] {capped}"))
    out = eng.sawtooth._render_attached_recall(_packet(lines), ["ev1", "ev2"], "")
    assert f"[tool_output id=ev2] {capped}" in out
    assert "U" * 700 in out                      # user stays full
    assert out.count("content truncated") == 1
    assert out.startswith(PREFETCH_STALENESS_NOTE)


def test_attached_recall_drops_lines_already_in_prompt(cleanup, tmp_path):
    """WEFTCTX-08 REQ-08-02: the N+1 apply re-filters -- a line whose event is
    ALREADY in the prompt (an earlier insert / retrieved block, `id=<eid>]`) or
    whose event no longer resolves (rights) is not shown again; when nothing is
    left the block is empty (no note-only block)."""
    eng = cleanup(_engine(tmp_path))
    packet = _packet((("ev1", "[user_message id=ev1] first content"),
                      ("ev2", "[user_message id=ev2] second content")))
    out = eng.sawtooth._render_attached_recall(
        packet, ["ev1", "ev2"], "... [user_message id=ev1] first content ...")
    assert "first content" not in out and "second content" in out
    out = eng.sawtooth._render_attached_recall(packet, ["ev2"], "")   # ev1 unresolved
    assert "first content" not in out and "second content" in out
    assert eng.sawtooth._render_attached_recall(packet, [], "") == ""


# --- 5. [RETRIEVED CONTEXT] + the existing oversized cap ---------------------------------
# WEFTCTX-08 REQ-08-04: the tool cap applies INSIDE [RETRIEVED CONTEXT] too --
# the same ONE helper as [WEFTCTX RECALL] (the full per-case matrix lives in
# test_weftctx08_phase02; here the block-level contract is pinned).

def test_retrieved_context_block_tool_capped(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, context_tool_output_max_chars=500))
    saw = eng.sawtooth
    msg, _loss = saw._memory_block(["[WEFTCTX MEMORY]"], [_cand("tool_output", "ev_t", "T" * 1200)],
                                   [], 100_000)
    assert "[RETRIEVED CONTEXT]" in msg["content"]
    assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") \
        in msg["content"]
    assert "T" * 501 not in msg["content"]
    assert msg["content"].count("content truncated") == 1


def test_retrieved_context_block_zero_byte_identical(cleanup, tmp_path):
    # explicit 0 pinned: the built-in default is the production cap since 0.9.0
    eng = cleanup(_engine(tmp_path, context_tool_output_max_chars=0))
    saw = eng.sawtooth
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("tool_output", "ev_t", "T" * 1200)]
    msg, _loss = saw._memory_block(["[WEFTCTX MEMORY]"], cands, [], 100_000)
    # golden legacy format: header + one "[type id=event_id] content" line per
    # candidate, nothing truncated
    expected = ("[WEFTCTX MEMORY]\n\n[RETRIEVED CONTEXT]\n"
                + "\n".join(f"[{c.type} id={c.event_id}] {c.content}"
                            for c in sorted(cands, key=lambda c: (-c.score, c.event_id))))
    assert msg["content"] == expected
    assert "content truncated" not in msg["content"]


def test_existing_oversized_cap_unchanged(cleanup, tmp_path):
    msg = {"role": "tool", "content": "z" * 5000}
    saw0 = cleanup(_engine(tmp_path / "s0")).sawtooth
    sawN = cleanup(_engine(tmp_path / "sN", context_tool_output_max_chars=500)).sawtooth
    # _shrunk (the last oversized-message cap, non-RECALL) is independent of the new key
    assert saw0._shrunk(msg, 200) == sawN._shrunk(msg, 200)
    shrunk = sawN._shrunk(msg, 200)
    assert shrunk is not None
    assert "[WEFTCTX: message truncated to ~600 characters of 5000" in shrunk["content"]


# --- 6. config validation: safe fallback 0, project style (warning + default) ------------

@pytest.mark.parametrize("value,expected", [
    (-5, DEFAULT_CONFIG["context_tool_output_max_chars"]),          # negative -> fallback
    ("abc", DEFAULT_CONFIG["context_tool_output_max_chars"]),       # non-numeric -> fallback
    (5.5, DEFAULT_CONFIG["context_tool_output_max_chars"]),         # non-integer float -> fallback
    (True, DEFAULT_CONFIG["context_tool_output_max_chars"]),        # bool is not an int here -> fallback
    (None, DEFAULT_CONFIG["context_tool_output_max_chars"]),        # None -> fallback (active_window_tokens-style None is not this key)
    (0, 0),
    (500, 500),
    ("500", 500),     # env-style numeric string coerces like the other int keys
])
def test_config_validation(value, expected):
    cfg = PluginConfig({"context_tool_output_max_chars": value})
    assert cfg.get("context_tool_output_max_chars") == expected


def test_default_is_production_cap():
    # 0.9.0: the built-in default is the production cap.
    assert PluginConfig().get("context_tool_output_max_chars") == 500