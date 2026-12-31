"""SPEC-WEFTCTX-10 Phase 02 (REQ-10-04/05; AC-10-R01..R10; R-T01..R-T14):
absolute cap `layout_turn_recall_max_tokens` for the fresh turn recall.

Synthetic fixtures only: no real model, gateway, conversation or live DB.
"""
import logging
import pathlib

import pytest

from weftctx_plugin import config as C
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceMode, SourceSnapshot,
)
from weftctx_plugin.weftctx.router import RetrievalCandidate
from weftctx_plugin.weftctx import strings

PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
RECALL_HEADER = strings.t("sawtooth.recall_header", "en")

WINDOW = 500000
MARKS = {"window": WINDOW, "high": 400000, "low": 160000, "hard": 425000}
T = 1_700_000_000.0
PROFILE, SCOPE = "hermes", "native"


def _engine(tmp_path, name="recall_cap.db", session="sess1", **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    values = {
        "assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
        "llm_enrichment_enabled": False, "reranker_enabled": False,
        "assembly_token_calibration": False, "protected_tail_turns": 0,
        "recall_dedup_same_text": False, "context_prepare_mode_text": "inline",
        "layout_turn_recall_ratio": 0.05,
        "layout_turn_recall_min_tokens": 4000,
        "layout_turn_recall_max_tokens": 20000,
        "assembly_context_window_tokens": WINDOW,
        "assembly_high_watermark_tokens": MARKS["high"],
        "assembly_low_watermark_tokens": MARKS["low"],
        "assembly_hard_max_tokens": MARKS["hard"],
        **overrides,
    }
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / name), config=cfg)
    eng.observability.trace_path = str(tmp_path / name) + ".trace.jsonl"
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng.context_length = WINDOW
    eng.session_id = session
    return eng


@pytest.fixture
def cleanup():
    engines = []

    def add(eng):
        engines.append(eng)
        return eng

    yield add
    for eng in engines:
        for attr in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(eng, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


class _RouterResult:
    def __init__(self, cands):
        self.candidates_selected = list(cands)


def _stub_gather(eng, candidates):
    cands = list(candidates)

    def gather(query, **kw):
        return _RouterResult(cands), list(cands), set()

    eng._gather_retrieval = gather


def _cand(etype, eid, content, score=0.9):
    return RetrievalCandidate(event_id=eid, score=score, content=content,
                              type=etype, timestamp="2026-12-28 10:00:00")


def _budget(eng, high, low):
    return eng.sawtooth._turn_recall_budget(
        {"window": max(high, WINDOW), "high": high, "low": low, "hard": high})


def _do_rebuild(eng, host_messages, retrieved=(), marks=None):
    saw = eng.sawtooth
    _stub_gather(eng, retrieved)
    keys = [f"key{i}" for i in range(len(host_messages))]
    return saw._rebuild("watermark", list(host_messages), keys, "SYS", [], "head",
                        "current question", marks or dict(MARKS), now=T)


def _inline(eng, query, candidates, prompt=(), marks=None):
    _stub_gather(eng, candidates)
    return eng.sawtooth._turn_recall(list(prompt), query, marks or dict(MARKS), T)


def _build(eng, query, candidates, skip_tail_dedup=False):
    """The capture half (fix3): the candidates exist as store events (the
    publish-time selection reads content by `event_id`); the retained pool is
    the ranked candidate METADATA only (the read scope is captured with it)."""
    sid = eng.session_id
    for c in candidates:
        eng.store.add_event(sid, f"seg_{sid}_1", c.type, "user",
                            c.content or "", event_id=c.event_id)
    _stub_gather(eng, candidates)
    built = eng._run_recall_build(query, skip_tail_dedup)
    assert built is not None
    pool, _scope = built
    return pool


def _finalize(eng, pool):
    """The ONE publish-time selection (fix3): sawtooth `_recall_finalize`
    (streaming store reads over the ranked candidate metadata)."""
    lines, events, _stop = eng.sawtooth._recall_finalize(pool)
    return lines, events


def _packet(lines):
    snap = SourceSnapshot(profile_id=PROFILE, host_scope=SCOPE, session_id="sess1",
                          source_uid="u0", source_ordinal=1,
                          source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=0,
                          anchor_key="anchor", prefix_keys=(), model="m", route="r",
                          acl_revision=0, forget_revision=0)
    return PreparedPacket(source=snap, refs=(), heavy_done=True, created_at=0.0,
                          recall_lines=tuple(lines))


# --- REQ-10-04: config key, validation, documentation ------------------------------

def test_config_default_and_key_path():
    # 0.9.0: the built-in default is the production cap (20000).
    assert C.DEFAULT_CONFIG["layout_turn_recall_max_tokens"] == 20000
    assert C.KEY_PATHS["layout_turn_recall_max_tokens"] == "layout.turn_header.recall_max_tokens"


def test_valid_max_tokens_accepted():
    cfg = PluginConfig({"layout_turn_recall_max_tokens": 20000})
    assert cfg.get("layout_turn_recall_max_tokens") == 20000
    assert PluginConfig({"layout_turn_recall_max_tokens": 0}).get(
        "layout_turn_recall_max_tokens") == 0


@pytest.mark.parametrize("bad", [-1, -20000, 1.5, "abc", "12.5", True, False])
def test_invalid_max_tokens_falls_back_to_default_with_warning(bad, caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"layout_turn_recall_max_tokens": bad})
    assert cfg.get("layout_turn_recall_max_tokens") == \
        C.DEFAULT_CONFIG["layout_turn_recall_max_tokens"]
    msgs = " ".join(r.getMessage() for r in caplog.records)
    assert "layout_turn_recall_max_tokens" in msgs


def test_docs_place_max_tokens_next_to_ratio_and_min():
    root = pathlib.Path(__file__).resolve().parents[2]
    docs = (root / "docs" / "configuration.md").read_text(encoding="utf-8")
    i_ratio = docs.index("recall_ratio")
    i_min = docs.index("recall_min_tokens")
    i_max = docs.index("recall_max_tokens")
    assert max(i_ratio, i_min, i_max) - min(i_ratio, i_min, i_max) < 2500


# --- REQ-10-05: budget formula, examples, cap --------------------------------------

@pytest.mark.parametrize("high,low,cap,expected", [
    (700000, 280000, 20000, 20000),   # R-T01
    (734003, 293601, 20000, 20000),   # R-T02
    (400000, 160000, 20000, 20000),   # R-T03: exactly the boundary
    (280000, 112000, 20000, 14000),   # R-T04
    (179200, 71680, 20000, 8960),     # R-T04
    (40000, 16000, 20000, 4000),      # R-T05: floor F=4000 preserved
    (10000, 9000, 20000, 500),        # R-T06: (H-L)//2=500 is stronger
    (40000, 16000, 2000, 2000),       # R-T08: M below the floor F
])
def test_budget_table(cleanup, tmp_path, high, low, cap, expected):
    eng = cleanup(_engine(tmp_path, name=f"b_{high}_{low}_{cap}.db",
                          layout_turn_recall_max_tokens=cap))
    assert _budget(eng, high, low) == expected


def test_rt07_ratio_zero_disables_recall_regardless_of_cap(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="r0.db", layout_turn_recall_ratio=0.0,
                          layout_turn_recall_max_tokens=20000))
    assert _budget(eng, 400000, 160000) == 0
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "SHOULD-NOT-APPEAR")]
    assert _inline(eng, "q", cands) == ""
    lines, events = _finalize(eng, _build(eng, "q", cands))
    assert events == [] and lines == ()


def test_rt07_zero_and_absent_cap_keep_previous_budget(cleanup, tmp_path):
    eng0 = cleanup(_engine(tmp_path, name="m0.db", layout_turn_recall_max_tokens=0))
    assert _budget(eng0, 700000, 280000) == 35000
    eng_abs = cleanup(_engine(tmp_path, name="mabs.db"))
    eng_abs.config._config.pop("layout_turn_recall_max_tokens")
    assert _budget(eng_abs, 700000, 280000) == 35000


# --- REQ-10-05.3/6: final rendered block fits M (formatting included) ---------------

def test_rt09_final_block_with_formatting_fits_cap(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="fit.db", layout_turn_recall_max_tokens=20000))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i:02d}",
                   f"C{i:02d} " + "lorem ipsum dolor sit amet " * 40,
                   score=1.0 - i * 0.001) for i in range(80)]
    block = _inline(eng, "q", cands)
    tok = eng.prompt_builder.tokenizer
    assert block.startswith(RECALL_HEADER)
    assert tok(block) <= 20000
    assert tok(block) > 15000  # the budget is actually used
    # prefetch render of the same pipeline also fits M including the note
    eng2 = cleanup(_engine(tmp_path, name="fit_p.db", layout_turn_recall_max_tokens=20000))
    _do_rebuild(eng2, [{"role": "user", "content": "current question"}])
    lines, _events = _finalize(eng2, _build(eng2, "q", cands))
    text = eng2.sawtooth._render_attached_recall(
        _packet(lines), [eid for eid, _ in lines], "")
    assert text.startswith(PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER)
    assert eng2.prompt_builder.tokenizer(text) <= 20000


def test_cap_includes_prefetch_staleness_note(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="note.db", layout_turn_recall_max_tokens=400))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i}",
                   f"NOTE-{i} " + "alpha beta gamma delta " * 10,
                   score=1.0 - i * 0.1) for i in range(5)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    assert lines
    text = eng.sawtooth._render_attached_recall(
        _packet(lines), [eid for eid, _ in lines], "")
    assert text.startswith(PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER)
    assert eng.prompt_builder.tokenizer(text) <= 400


def test_rt10_one_large_candidate_partial_then_small(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="partial.db", layout_turn_recall_max_tokens=2000))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [
        _cand("user_message", "ev_big", "BIGSTART " + "word " * 4000, score=1.0),
        _cand("user_message", "ev_s1", "SMALL-ONE", score=0.9),
        _cand("user_message", "ev_s2", "SMALL-TWO", score=0.8),
    ]
    block = _inline(eng, "q", cands)
    tok = eng.prompt_builder.tokenizer
    assert tok(block) <= 2000
    assert "BIGSTART" in block
    assert "word " * 4000 not in block  # partial slice, not the whole candidate
    assert "[user_message id=ev_big]" in block


def test_rt11_inline_and_prefetch_same_cap_and_lines(cleanup, tmp_path):
    cands = [_cand("user_message", f"ev{i}",
                   f"PAYLOAD-{i} " + "alpha beta gamma delta " * 80,
                   score=1.0 - i * 0.05) for i in range(25)]
    eng_inline = cleanup(_engine(tmp_path, name="eq_i.db", layout_turn_recall_max_tokens=6000))
    eng_pref = cleanup(_engine(tmp_path, name="eq_p.db", layout_turn_recall_max_tokens=6000))
    msgs = [{"role": "user", "content": "current question"}]
    _do_rebuild(eng_inline, msgs)
    _do_rebuild(eng_pref, msgs)
    inline_block = _inline(eng_inline, "q", cands)
    lines, _events = _finalize(eng_pref, _build(eng_pref, "q", cands))
    prefetch_block = eng_pref.sawtooth._render_attached_recall(
        _packet(lines), [eid for eid, _ in lines], "")
    assert inline_block == RECALL_HEADER + "\n" + "\n".join(l for _, l in lines)
    assert prefetch_block == PREFETCH_STALENESS_NOTE + "\n" + inline_block
    tok = eng_inline.prompt_builder.tokenizer
    assert tok(inline_block) <= 6000
    assert tok(prefetch_block) <= 6000


def test_rt12_prepared_packet_above_cap_is_trimmed_at_render(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="bigpacket.db", layout_turn_recall_max_tokens=0))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i}",
                   f"PAYLOAD-{i} " + "alpha beta gamma delta " * 80,
                   score=1.0 - i * 0.05) for i in range(10)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    assert lines
    packet = _packet(lines)
    tok = eng.prompt_builder.tokenizer
    full = PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER + "\n" + "\n".join(
        line for _, line in lines)
    assert tok(full) > 2000
    # the active cap is lowered (e.g. restart with a smaller value) after the packet
    eng.config._config["layout_turn_recall_max_tokens"] = 2000
    text = eng.sawtooth._render_attached_recall(
        packet, [eid for eid, _ in lines], "")
    assert text
    assert tok(text) <= 2000
    assert len(text) < len(full)
    assert packet.recall_lines == tuple(lines)  # the prepared packet itself is unchanged
    # trimmed lines are not recorded as shown in the cycle ledger
    ledger = eng.store.load_cycle_context_events(
        PROFILE, SCOPE, eng.session_id, eng.sawtooth.cycle["cycle_id"])
    shown = [eid for eid, _ in lines if f"id={eid}]" in text]
    assert shown and ledger["event_ids"] == set(shown)
    # a cap smaller than the framing yields no insertion at all
    eng.config._config["layout_turn_recall_max_tokens"] = 50
    assert eng.sawtooth._render_attached_recall(
        packet, [eid for eid, _ in lines], "") == ""


# --- REQ-10-05.5: rebuild / P0 / P1 / tail are not affected -------------------------

def test_rt13_rebuild_p0_p1_and_tail_not_affected(cleanup, tmp_path):
    msgs = [
        {"role": "user", "content": "old question about alpha"},
        {"role": "assistant", "content": "old answer about alpha"},
        {"role": "user", "content": "current question"},
    ]
    retrieved = [_cand("user_message", "r1", "RETRIEVED-MEMORY " + "x" * 500)]
    eng0 = cleanup(_engine(tmp_path, name="rb0.db", layout_turn_recall_max_tokens=0))
    eng1 = cleanup(_engine(tmp_path, name="rb1.db", layout_turn_recall_max_tokens=50))
    out0 = _do_rebuild(eng0, msgs, retrieved)
    out1 = _do_rebuild(eng1, msgs, retrieved)
    assert out0 == out1
    joined = "\n".join(m.get("content", "") for m in out1)
    assert "[RETRIEVED CONTEXT]" in joined and "RETRIEVED-MEMORY" in joined
    assert "current question" in joined


# --- R-T14: backward compatibility of old configuration ----------------------------

def test_rt14_backward_compat_zero_and_absent_key(cleanup, tmp_path):
    cands = [_cand("user_message", f"ev{i}", f"OLD-{i} " + "lorem ipsum " * 30,
                   score=1.0 - i * 0.1) for i in range(5)]
    eng_zero = cleanup(_engine(tmp_path, name="bc0.db", layout_turn_recall_max_tokens=0))
    eng_abs = cleanup(_engine(tmp_path, name="bc1.db"))
    eng_abs.config._config.pop("layout_turn_recall_max_tokens")
    msgs = [{"role": "user", "content": "current question"}]
    _do_rebuild(eng_zero, msgs)
    _do_rebuild(eng_abs, msgs)
    block_zero = _inline(eng_zero, "q", cands)
    block_abs = _inline(eng_abs, "q", cands)
    assert block_zero == block_abs
    assert block_zero.startswith(RECALL_HEADER)
    assert "OLD-0" in block_zero and "OLD-4" in block_zero
    assert _budget(eng_zero, 400000, 160000) == 20000
    assert _budget(eng_abs, 400000, 160000) == 20000


def test_rt08_cap_below_floor_bounds_block(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="belowf.db", layout_turn_recall_max_tokens=2000))
    assert _budget(eng, 40000, 16000) == 2000
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i}",
                   f"C{i} " + "lorem ipsum dolor sit amet " * 40,
                   score=1.0 - i * 0.05) for i in range(20)]
    small_marks = {"window": 50000, "high": 40000, "low": 16000, "hard": 42500}
    block = _inline(eng, "q", cands, marks=small_marks)
    tok = eng.prompt_builder.tokenizer
    assert block
    assert tok(block) <= 2000
