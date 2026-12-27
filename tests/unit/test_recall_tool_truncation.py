"""WEFTCTX-06 phase 04 / REQ-06-03 (AC-06-03): managed truncation of tool
candidates (tool_call/tool_output) ONLY inside the [WEFTCTX RECALL] block.

`context_tool_output_max_chars` (default 0) = no truncation (byte-identical);
N > 0 caps the tool-candidate content at N chars + one note line carrying the
event id usable with fetch_event. user/assistant replies are never truncated;
tail/seed outside [WEFTCTX RECALL] (and the existing oversized-message cap)
stay untouched.
"""
import pytest

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.router import RetrievalCandidate
from weftctx_plugin.weftctx.sawtooth import PREFETCH_STALENESS_NOTE

NOTE_TPL = "ответ обрезан; полную версию запроси по идентификатору события {}"
RECALL_HEADER = ("[WEFTCTX RECALL] Найдено в памяти по этому сообщению "
                 "(это память, не слова пользователя):")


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

    eng._gather_retrieval = lambda q: (_RouterResult(), cands, set())
    return saw._turn_recall([], "вопрос", {"high": 800, "low": 600}, 1_700_000_000.0)


# --- 1. default 0: the RECALL output stays byte-identical (AC-06-03) -------------------

def test_default_zero_recall_output_unchanged(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("assistant_message", "ev_a", "A" * 1200),
             _cand("tool_output", "ev_t", "T" * 1200)]
    out = _turn_recall(cleanup, tmp_path, cands)
    # golden: the exact legacy format -- header + one "[type id=event_id] content" line
    # per candidate, sorted by (-score, event_id), nothing truncated
    expected = RECALL_HEADER + "\n" + "\n".join(
        f"[{c.type} id={c.event_id}] {c.content}"
        for c in sorted(cands, key=lambda c: (-c.score, c.event_id)))
    assert out == expected
    assert "ответ обрезан" not in out


def test_explicit_zero_same_as_default(cleanup, tmp_path):
    cands = [_cand("tool_call", "ev_t", "T" * 1200)]
    default = _turn_recall(cleanup, tmp_path / "d", cands)
    explicit = _turn_recall(cleanup, tmp_path / "e", cands,
                            context_tool_output_max_chars=0)
    assert explicit == default


# --- 2. N > 0: only tool candidates are capped -----------------------------------------

def test_n500_truncates_tool_only(cleanup, tmp_path):
    cands = [_cand("user_message", "ev_u", "U" * 1200),
             _cand("assistant_message", "ev_a", "A" * 1200),
             _cand("tool_output", "ev_t", "T" * 1200)]
    out = _turn_recall(cleanup, tmp_path, cands, context_tool_output_max_chars=500)
    assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") in out
    assert "T" * 501 not in out                       # nothing beyond the cap
    assert "U" * 1200 in out and "A" * 1200 in out   # user/assistant stay full
    assert out.count("ответ обрезан") == 1


def test_tool_call_and_tool_output_both_capped(cleanup, tmp_path):
    cands = [_cand("tool_call", "ev_c", "C" * 1200),
             _cand("tool_output", "ev_o", "O" * 1200)]
    out = _turn_recall(cleanup, tmp_path, cands, context_tool_output_max_chars=500)
    # several tool candidates in ONE recall block -- each truncated separately
    assert "[tool_call id=ev_c] " + "C" * 500 + "\n" + NOTE_TPL.format("ev_c") in out
    assert "[tool_output id=ev_o] " + "O" * 500 + "\n" + NOTE_TPL.format("ev_o") in out
    assert out.count("ответ обрезан") == 2


# --- 3. the boundary around N ----------------------------------------------------------

@pytest.mark.parametrize("length,has_note", [(499, False), (500, False), (501, True)])
def test_boundary_around_limit(cleanup, tmp_path, length, has_note):
    out = _turn_recall(cleanup, tmp_path, [_cand("tool_output", "ev_t", "T" * length)],
                       context_tool_output_max_chars=500)
    assert ("ответ обрезан" in out) is has_note
    if has_note:
        assert "[tool_output id=ev_t] " + "T" * 500 + "\n" + NOTE_TPL.format("ev_t") in out
    else:
        assert "[tool_output id=ev_t] " + "T" * length in out


# --- 4. the attached (PREFETCH confirmed-apply) recall site ------------------------------

def _resolved():
    return {
        "ev1": {"type": "user_message", "content": "U" * 700, "event_id": "ev1"},
        "ev2": {"type": "tool_output", "content": "T" * 700, "event_id": "ev2"},
    }


def test_attached_recall_default_zero_byte_identical(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    legacy = (PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER + "\n"
              + "\n".join(f"[{_resolved()[eid]['type']} id={eid}] {_resolved()[eid]['content']}"
                          for eid in ("ev1", "ev2")))
    assert eng.sawtooth._render_attached_recall(_resolved(), ["ev1", "ev2"]) == legacy


def test_attached_recall_truncates_tool_only(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, context_tool_output_max_chars=500))
    out = eng.sawtooth._render_attached_recall(_resolved(), ["ev1", "ev2"])
    assert "[tool_output id=ev2] " + "T" * 500 + "\n" + NOTE_TPL.format("ev2") in out
    assert "U" * 700 in out
    assert out.count("ответ обрезан") == 1
    assert out.startswith(PREFETCH_STALENESS_NOTE)


# --- 5. outside [WEFTCTX RECALL]: retrieved block + the existing oversized cap -----------

def test_retrieved_context_block_not_truncated(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, context_tool_output_max_chars=500))
    saw = eng.sawtooth
    msg, _loss = saw._memory_block(["[WEFTCTX MEMORY]"], [_cand("tool_output", "ev_t", "T" * 1200)],
                                   [], 100_000)
    assert "T" * 1200 in msg["content"]        # [RETRIEVED CONTEXT] keeps the full content
    assert "ответ обрезан" not in msg["content"]


def test_existing_oversized_cap_unchanged(cleanup, tmp_path):
    msg = {"role": "tool", "content": "z" * 5000}
    saw0 = cleanup(_engine(tmp_path / "s0")).sawtooth
    sawN = cleanup(_engine(tmp_path / "sN", context_tool_output_max_chars=500)).sawtooth
    # _shrunk (the last oversized-message cap, non-RECALL) is independent of the new key
    assert saw0._shrunk(msg, 200) == sawN._shrunk(msg, 200)
    shrunk = sawN._shrunk(msg, 200)
    assert shrunk is not None
    assert "[WEFTCTX: сообщение обрезано до ~600 символов из 5000" in shrunk["content"]


# --- 6. config validation: safe fallback 0, project style (warning + default) ------------

@pytest.mark.parametrize("value,expected", [
    (-5, 0),          # negative -> fallback
    ("abc", 0),       # non-numeric -> fallback
    (5.5, 0),         # non-integer float -> fallback
    (True, 0),        # bool is not an int here -> fallback
    (None, 0),        # None -> fallback (active_window_tokens-style None is not this key)
    (0, 0),
    (500, 500),
    ("500", 500),     # env-style numeric string coerces like the other int keys
])
def test_config_validation(value, expected):
    cfg = PluginConfig({"context_tool_output_max_chars": value})
    assert cfg.get("context_tool_output_max_chars") == expected


def test_default_is_zero():
    assert PluginConfig().get("context_tool_output_max_chars") == 0