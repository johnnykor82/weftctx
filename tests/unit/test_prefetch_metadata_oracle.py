"""BUGFIX prefetch-recall-visibility-prefilter (fix3, PLAN-FIX3-r3 §3.3) --
the byte-for-byte equivalence golden suite: the publish-time streaming
selection over the retained candidate METADATA (store reads, shared stateful
fill) must produce output BYTE-FOR-BYTE equal to the ORIGINAL inline
implementation at base 37e0e8b9 on the same fixed input.

The oracle below is a VERBATIM copy of `_select_fill` + `_fill_chunks` at base
`37e0e8b9bcfe1e34cb90ab1c2451dee1e6351db6` -- an independent golden reference,
NOT a comparison of two fix3 calls. It only leans on helpers fix3 did not
touch (`_cycle_filter_candidates`, `_truncate_tool_content`,
`_recall_budget_reserve`, `_recall_max_tokens`).

Synthetic fixtures only (harness reused from test_dedup_context_cycle): no
real model, gateway, conversation or live DB."""
from dataclasses import replace as _dc_replace

import pytest

from test_dedup_context_cycle import (
    PROFILE, SCOPE, _build, _cand, _do_rebuild, _engine, _finalize, cleanup,
)
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx import router as _router
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx import strings

RECALL_HEADER = strings.t("sawtooth.recall_header", "en")

WINDOW_BIG = 850_000
MARKS_BIG = {"window": WINDOW_BIG, "high": 700_000, "low": 280_000, "hard": 800_000}


# --- the golden oracle: VERBATIM from base 37e0e8b9 ----------------------------------

def _oracle_fill_chunks(saw, pool, budget, line_overhead):
    """VERBATIM copy of `_fill_chunks` at base 37e0e8b9 (golden oracle)."""
    engine = saw.engine
    pool = sorted(pool, key=lambda c: (-c.score, c.event_id))
    chunks, used, lost, pairs = [], 0, [], []
    min_partial = int(engine.config.get("retrieved_min_partial_tokens") or 0)
    tok = engine.prompt_builder.tokenizer
    for cand in pool:
        header = f"[{cand.type} id={cand.event_id}] "
        text = header + (cand.content or "")
        cost = tok(text) + line_overhead
        if used + cost <= budget:
            chunks.append(text)
            used += cost
            pairs.append(cand)
            continue
        room = budget - used
        if room - line_overhead >= min_partial:
            sliced = (cand.content or "")[: room * 3]
            while sliced and tok(header + sliced) + line_overhead > room:
                sliced = sliced[: int(len(sliced) * 0.9)]
            if sliced:
                chunks.append(header + sliced)
                used += tok(header + sliced) + line_overhead
                pairs.append(cand)
                continue
        lost.append({"event_id": cand.event_id, "reason": "retrieved_budget"})
    return chunks, lost, pairs


def _oracle_select_fill(saw, candidates, prompt, budget, line_overhead,
                        exclude_ids=frozenset()):
    """VERBATIM copy of `_select_fill` at base 37e0e8b9 (golden oracle)."""
    engine = saw.engine
    present = engine._tail_event_keys(prompt)
    text_in_prompt = "".join(m["content"] for m in prompt if isinstance(m.get("content"), str))
    pool = [c for c in candidates
            if c.event_id not in exclude_ids
            and (c.type, c.content or "") not in present
            and f"id={c.event_id}]" not in text_in_prompt]
    pool = saw._cycle_filter_candidates(pool, prompt_messages=prompt)
    if saw._cfg("recall_dedup_same_text"):
        prompt_key = _router.text_key(text_in_prompt)

        def _shown(c):
            k = _router.text_key(str(c.content or ""))
            return len(k) >= 80 and k in prompt_key  # short texts match by accident
        pool = [c for c in pool if not _shown(c)]
    pool = [_dc_replace(c, content=saw._truncate_tool_content(c.type, c.content, c.event_id))
            for c in pool]
    chunks, _lost, pairs = _oracle_fill_chunks(saw, pool, budget, line_overhead)
    if not chunks:
        return (), []
    cap = saw._recall_max_tokens()
    if cap > 0:
        tok = engine.prompt_builder.tokenizer
        prefix = RECALL_HEADER + "\n"
        while chunks and tok(prefix + "\n".join(chunks)) > cap:
            chunks.pop()
            pairs.pop()
        if not chunks:
            return (), []
    lines = tuple((c.event_id, text) for c, text in zip(pairs, chunks))
    events = [{"event_id": c.event_id, "score": c.score} for c in pairs]
    return lines, events


def _assert_golden(eng, cands, exclude_ids=frozenset()):
    """The fix3 publish-time selection (metadata + streaming store reads) must
    equal the base-37e0e8b9 oracle byte-for-byte on the same fixed input."""
    saw = eng.sawtooth
    pool = _build(eng, "q", cands)              # seeds the store + captures metadata
    marks = saw.watermarks()
    budget, line_overhead = saw._recall_budget_reserve(marks)
    view = saw._publish_visibility_view()
    new_lines, new_events = _finalize(eng, pool, exclude_ids=exclude_ids)
    old_lines, old_events = _oracle_select_fill(saw, cands, view, budget,
                                                line_overhead, exclude_ids)
    assert new_lines == old_lines               # byte-for-byte rendered lines
    assert new_events == old_events             # same ids, same order, same scores
    return pool


# --- partial / skip / ties / same-text / tool-cap / id-marker / ledger ----------------

def test_golden_partial_skip_and_ties(cleanup, tmp_path):
    """Ties (equal scores, `event_id` order), a partial slice, a budget-skipped
    candidate, a same-text duplicate, an `id=`-marker visible candidate, a
    ledger id and a huge tool candidate: the streaming selection equals the
    base oracle byte-for-byte (`retrieved_min_partial_tokens=2`)."""
    eng = cleanup(_engine(tmp_path, name="gold_partial.db",
                          retrieved_min_partial_tokens=2,
                          recall_dedup_same_text=True,
                          context_tool_output_max_chars=500))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    dup_text = "OVERRIDE-TEXT " + "z" * 120
    eng.sawtooth.overrides["k_ov"] = {
        "role": "user",
        "content": ("[WEFTCTX RECALL]\n"
                    + "[user_message id=ev_marker] MARKER-VISIBLE in the view\n"
                    + dup_text),
    }
    eng.store.append_cycle_context_events(PROFILE, SCOPE, eng.session_id, 0,
                                          event_ids=["ev_ledger"],
                                          source="inline_recall")
    saw = eng.sawtooth
    tok = eng.prompt_builder.tokenizer
    a_line = "[user_message id=ev_aaa] " + "A" * 900
    # budget: A partial, B partially, C skipped, D/E/F whatever fits
    saw._turn_recall_budget = lambda marks: tok(a_line) - 20
    cands = [
        _cand("user_message", "ev_aaa", "A" * 900, score=1.0),          # tie top
        _cand("user_message", "ev_bbb", "B" * 500, score=1.0),          # tie -> id order
        _cand("user_message", "ev_ccc", "C" * 300, score=0.9),
        _cand("tool_output", "ev_ttt", "T" * 700, score=0.8),           # tool cap
        _cand("user_message", "ev_dup", dup_text, score=0.7),           # same-text >=80
        _cand("user_message", "ev_marker", "MARKER-VISIBLE in the view",
              score=0.6),                                               # id= marker
        _cand("user_message", "ev_ledger", "LEDGER-SUPPRESSED id", score=0.5),
        _cand("user_message", "ev_last", "LAST-ONE still selectable", score=0.1),
    ]
    _assert_golden(eng, cands)


def test_golden_boundary_budget_exact_fit(cleanup, tmp_path):
    """Boundary budgets (exact fit of N lines, one token short, one token over;
    config `retrieved_min_partial_tokens=200` default): identical bytes."""
    eng = cleanup(_engine(tmp_path, name="gold_boundary.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    tok = eng.prompt_builder.tokenizer
    c1 = _cand("user_message", "ev_one", "ONE small line", score=1.0)
    c2 = _cand("user_message", "ev_two", "TWO small line", score=0.9)
    c3 = _cand("user_message", "ev_three", "THREE small line", score=0.8)
    l1 = tok("[user_message id=ev_one] ONE small line")
    l2 = tok("[user_message id=ev_two] TWO small line")
    for delta in (0, -1, 1):
        eng_fit = cleanup(_engine(tmp_path, name=f"gold_boundary_{delta}.db"))
        _do_rebuild(eng_fit, [{"role": "user", "content": "current question"}])
        eng_fit.sawtooth._turn_recall_budget = lambda marks, d=delta: l1 + l2 + d
        _assert_golden(eng_fit, [c1, c2, c3])


def test_golden_m20000_large_window(cleanup, tmp_path):
    """M=20000 with H=700000 / L=280000 / ratio=0.05 (live shape) and >20k
    tokens of available lines: the streaming selection equals the base oracle
    and the final block honours the cap."""
    values = {
        "assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
        "llm_enrichment_enabled": False, "reranker_enabled": False,
        "assembly_token_calibration": False, "protected_tail_turns": 0,
        "recall_dedup_same_text": False, "context_prepare_mode_text": "inline",
        "layout_turn_recall_ratio": 0.05,
        "layout_turn_recall_min_tokens": 4000,
        "layout_turn_recall_max_tokens": 20000,
        "assembly_context_window_tokens": WINDOW_BIG,
        "assembly_high_watermark_tokens": MARKS_BIG["high"],
        "assembly_low_watermark_tokens": MARKS_BIG["low"],
        "assembly_hard_max_tokens": MARKS_BIG["hard"],
    }
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = cleanup(WeftCore(db_path=str(tmp_path / "gold_m20k.db"), config=cfg))
    eng.observability.trace_path = str(tmp_path / "gold_m20k.db") + ".trace.jsonl"
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng.context_length = WINDOW_BIG
    eng.session_id = "sess1"
    _do_rebuild(eng, [{"role": "user", "content": "current question"}],
                marks=dict(MARKS_BIG))
    # >20k tokens of available lines: 40 candidates x ~2000 chars
    cands = [_cand("user_message", f"ev{i:02d}",
                   f"PAYLOAD-{i:02d} " + "lorem ipsum dolor sit amet " * 160,
                   score=1.0 - i * 0.01) for i in range(40)]
    pool = _assert_golden(eng, cands)
    assert len(pool) == 40
    lines, _events = _finalize(eng, pool)
    tok = eng.prompt_builder.tokenizer
    assert tok(RECALL_HEADER + "\n" + "\n".join(line for _, line in lines)) <= 20000
    assert len(lines) > 8                       # the budget is actually used


def test_golden_m0_with_nonzero_recall_budget(cleanup, tmp_path):
    """M=0 (cap off) with a NONZERO recall budget: no cap trimming, no framing
    reserve -- still byte-for-byte equal to the base oracle."""
    eng = cleanup(_engine(tmp_path, name="gold_m0.db",
                          layout_turn_recall_max_tokens=0))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    tok = eng.prompt_builder.tokenizer
    # budget smaller than the cap-free default: force partial behavior
    saw._turn_recall_budget = lambda marks: tok(
        "[user_message id=ev_big] " + "W" * 2000) - 30
    cands = [_cand("user_message", "ev_big", "W" * 2000, score=1.0),
             _cand("user_message", "ev_small", "SMALL tail after the big one",
                   score=0.5)]
    _assert_golden(eng, cands)


def test_golden_db64_exclusion_equal_to_oracle(cleanup, tmp_path):
    """The DB64 exclusion applied to the ranked metadata list equals the base
    oracle with the same `exclude_ids` (the excluded id never returns)."""
    eng = cleanup(_engine(tmp_path, name="gold_db64.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev_a", "ALPHA top excluded", score=1.0),
             _cand("user_message", "ev_b", "BRAVO takes the budget", score=0.9),
             _cand("user_message", "ev_c", "CHARLIE third", score=0.8)]
    _assert_golden(eng, cands, exclude_ids={"ev_a"})