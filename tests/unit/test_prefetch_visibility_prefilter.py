"""BUGFIX prefetch-recall-visibility-prefilter (SPEC-WEFTCTX-08 r2
REQ-08-01.1, REQ-08-01.5, REQ-08-02.4; AC-08-01) -- fix3 (PLAN-FIX3-r3,
owner decision 2026-12-29): the selection/filtering/budget fill run ONCE at
publish (after COMMITTED turn N, BEFORE prepare/CAS), but the capture retains
ONLY compact candidate METADATA (`(event_id, score, type, size)`, the WHOLE
ranked list -- no content in memory, no prefix cut, no 200/800000 cache keys);
the publish-time selection reads the content from the store in small
ranked-order batches and applies the SAME shared filter+fill semantics as the
inline path. The packet carries ONLY the final confirmed set and the N+1
render only filters/trims the confirmed lines -- no refill after the CAS, no
second retrieval/rerank/LLM, the DB64 window excludes from the whole ranked
list before the fill and its read is fail-closed.

Synthetic fixtures only (harness reused from test_dedup_context_cycle /
test_c10_producer): no real model, gateway, conversation or live DB."""
import re
import sqlite3

from test_c10_producer import (
    Clock, _admission, _complete, _gen_rows, _host, _prefetch_traces,
    _seed_indexed, _select, _shutdown, _user,
)
from test_dedup_context_cycle import (
    PROFILE, SCOPE, _build, _cand, _do_rebuild, _engine, _finalize, _inline,
    _line, _publish, _seed_candidates, _stub_gather, cleanup,
)
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceSnapshot, SourceMode,
)
from weftctx_plugin.weftctx import strings

PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
RECALL_HEADER = strings.t("sawtooth.recall_header", "en")

_ID_RE = re.compile(r"\[(?:user_message|assistant_message|tool_call|tool_output) id=([A-Za-z0-9_]+)\]")


def _seed_event(eng, etype, eid, content):
    sid = eng.session_id
    eng.store.add_event(sid, f"seg_{sid}_1", etype, "user", content, event_id=eid)


def _db64_layout(eng, kept, excluded, fillers=5):
    """fix3 store layout for the DB64 tests: `kept` (eid, content) is seeded
    FIRST -- an OLD event outside the recent window -- `excluded` LAST -- the
    NEWEST event inside the `protected_tail_turns` window -- with filler
    events between so the window (limit=protected_tail_turns) holds only the
    fillers + `excluded`. As in a real session: the DB64-excluded candidate is
    a very recent event, the valid successor is older (but still a store
    event -- fix3 reads every candidate's content from the store)."""
    _seed_event(eng, "user_message", kept[0], kept[1])
    for i in range(fillers):
        _seed_event(eng, "user_message", f"ev_fill{i}", "filler context")
    _seed_event(eng, "user_message", excluded[0], excluded[1])


def _packet(lines):
    snap = SourceSnapshot(profile_id=PROFILE, host_scope=SCOPE, session_id="sess1",
                          source_uid="u0", source_ordinal=1,
                          source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=0,
                          anchor_key="anchor", prefix_keys=(), model="m", route="r",
                          acl_revision=0, forget_revision=0)
    return PreparedPacket(source=snap, refs=(), heavy_done=True, created_at=0.0,
                          recall_lines=tuple(lines))


def _visible_setup(eng):
    """Cycle-92 shape: P1 carries two big user events (id markers) and a shown
    override carries a third -- all three must be filtered by the PUBLISH-TIME
    view before the budget fill."""
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    eng.sawtooth.cycle["snapshot"]["p1"] = {
        "role": "user",
        "content": ("[RETRIEVED CONTEXT]\n"
                    + _line("user_message", "ev_big1", "BIG-ONE " + "p" * 900) + "\n"
                    + _line("user_message", "ev_big2", "BIG-TWO " + "q" * 900)),
    }
    eng.sawtooth._store_override("k_ov", "turn_state", {
        "role": "user",
        "content": ("[WEFTCTX TURN 1]\n[WEFTCTX RECALL]\n"
                    + _line("user_message", "ev_ov", "OV-SHOWN " + "r" * 300)),
    })


def _cycle92_cands():
    return [
        _cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
        _cand("user_message", "ev_big2", "BIG-TWO " + "q" * 900, score=0.98),
        _cand("user_message", "ev_ov", "OV-SHOWN " + "r" * 300, score=0.97),
    ] + [_cand("user_message", f"ev_new{i:02d}", f"NEW-{i:02d} alpha content",
               score=0.9 - i * 0.01) for i in range(12)]


# --- regression 102->103: the publish-time selection never spends the budget on
# --- candidates the N context already shows ---------------------------------------

def test_regression_cycle92_visible_candidates_never_spend_budget(cleanup, tmp_path):
    """The cycle-92 shape through the fix2 path: the capture retains the ranked
    pool untouched; the publish-time selection filters the three visible
    candidates (P1 x2 + shown override) over the WHOLE pool BEFORE the fill --
    the packet fills with >8 NEW candidates only (no ref-count limit) and the
    refs == the rendered lines."""
    eng = cleanup(_engine(tmp_path, name="regression.db"))
    _visible_setup(eng)
    pool = _build(eng, "q", _cycle92_cands())
    # capture keeps the WHOLE ranked list as metadata (no content, no cut)
    assert {m[0] for m in pool} >= {"ev_big1", "ev_big2", "ev_ov"}
    assert all(len(m) == 4 for m in pool)                   # (event_id, score, type, size)
    packet = _publish(eng, pool)
    ids = [eid for eid, _ in packet.recall_lines]
    assert "ev_big1" not in ids and "ev_big2" not in ids and "ev_ov" not in ids
    text = "\n".join(line for _, line in packet.recall_lines)
    assert "BIG-ONE" not in text and "BIG-TWO" not in text and "OV-SHOWN" not in text
    assert len(ids) > 8, "the block fills with NEW candidates, no 8-ref limit"
    assert all(eid.startswith("ev_new") for eid in ids)
    assert {r.event_id for r in packet.refs} == set(ids)   # refs == the final lines


def test_no_eight_ref_limit_in_publish_selection(cleanup, tmp_path):
    """>8 short events all land in the final selection (AC-08-01: the volume is
    bounded only by the budget -- the visibility filter must not shrink it)."""
    eng = cleanup(_engine(tmp_path, name="manyref.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev_{i:02d}", f"MEMORY-EV{i:02d} alpha content",
                   score=0.95 - i * 0.01) for i in range(12)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    assert len(lines) > 8


# --- real path: capture N -> override N -> publish -> claim/CAS -> N+1 header -----

def test_real_path_capture_override_publish_cas_render(tmp_path):
    """The FULL chain with a PINNED order (no capture race): turn N admitted
    (the speculative pool is captured) -> turn N's override written -> COMMITTED
    -> publish (the ONE selection sees N's OWN override: a candidate whose text
    sits inside N's message never enters the packet) -> N+1 admission binds the
    packet -> the real C7 CAS commit -> the N+1 header. Every displayed id is a
    subset of the confirmed refs; the trace reports the factual display next to
    the confirmed candidates; the ledger records the actually shown rows."""
    clock = Clock()
    # retrieved ratios 0: the marker stays OUT of frozen P1 (the post-rebuild
    # ledger seeds P1's retrieved ids and would filter it at publish)
    host = _host(tmp_path / "realpath.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    try:
        eng = host.engine
        _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
        u1 = _user(0, words=800, uid="u1")
        # a candidate whose (>=80 char) text sits INSIDE turn N's own message:
        # only the publish-time view (P1 + shown overrides INCLUDING N's own)
        # can see it -- the same-text filter drops it at the ONE selection
        _seed_indexed(eng, eng.session_id, "ev_dup", "lorem " * 30)
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        # ORDER pinned: turn N's override exists BEFORE the committed publish
        assert eng.sawtooth.overrides, "turn N's override must precede the publish"
        assert eng.wait_for_prepare_job(timeout=10)   # the speculative build settled
        # E2E (fix3): the duplicate IS in the captured ranked metadata --
        # gone only after the publish-time selection filters it
        assert "ev_dup" in {m[0] for m in eng._speculative_build.pool}
        _complete(host, [u1], status="completed", saved=True)
        assert eng.wait_for_prepare_job(timeout=10)
        packet = eng._prepared_packet
        assert packet is not None and packet.recall_lines
        confirmed = {r.event_id for r in packet.refs}
        assert "ev_dup" not in confirmed                    # N's own override was seen
        assert "ev_dup" not in {eid for eid, _ in packet.recall_lines}
        assert "ev_marker" in confirmed
        # N+1: the admission binds the packet, the real C7 consult commits + renders
        u2 = _user(1, uid="u2")
        hist = [u1, {"role": "assistant", "content": "answer 0"}, u2]
        sent2 = _select(host, hist, u2, admission=_admission(turn_id="t2"))
        traces = [t for t in _prefetch_traces(eng) if t.get("canonical_attached") is True]
        assert traces, "the N+1 consult must apply the packet"
        tr = traces[-1]
        joined = "\n".join(m.get("content", "") for m in (sent2 or [])
                           if isinstance(m, dict) and isinstance(m.get("content"), str))
        displayed = set(_ID_RE.findall(joined))
        assert displayed and displayed <= confirmed         # subset of the confirmed set
        assert "ev_dup" not in displayed
        assert tr["displayed_refs"] == len(displayed)       # trace = factual display
        assert tr["candidate_refs"] >= tr["displayed_refs"]
        # the ledger records the actually shown rows
        ledger = eng.store.load_cycle_context_events(
            PROFILE, SCOPE, eng.session_id, eng.sawtooth.cycle["cycle_id"])
        assert displayed <= set(ledger["event_ids"])
        # exactly ONE durable confirmed commit; refs-only (no canonical content rows)
        assert len(_gen_rows(eng.store)) == 1
    finally:
        _shutdown(host)


# --- DB64 (Dot blocker 1): the window excludes from the WHOLE pool before the fill --

def test_db64_excluded_top_does_not_return_next_takes_budget(cleanup, tmp_path):
    """The DB64 window (get_recent_events(limit=protected_tail_turns)) excludes
    the top candidate A from the WHOLE ranked metadata list BEFORE any store
    read; the next valid B (an older store event) takes the budget and is
    published -- A cannot return at any later point (there is no later
    selection)."""
    eng = cleanup(_engine(tmp_path, name="db64.db", protected_tail_turns=5))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _db64_layout(eng, ("ev_b", "BRAVO takes the budget"),
                 ("ev_a", "ALPHA top excluded by DB64"))
    cands = [_cand("user_message", "ev_a", "ALPHA top excluded by DB64", score=1.0),
             _cand("user_message", "ev_b", "BRAVO takes the budget", score=0.9)]
    pool = _build(eng, "q", cands)
    assert {m[0] for m in pool} == {"ev_a", "ev_b"}    # the capture keeps both
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev_b"]
    assert [eid for eid, _ in packet.recall_lines] == ["ev_b"]


def test_db64_drops_all_primary_valid_successor_still_published(cleanup, tmp_path):
    """Dot blocker 3: the budget fits A or B (not both); A is the top and DB64
    excludes ALL primaries -- the valid B takes the budget, `heavy_done` is set
    on the FINAL events and the packet is attachable (not tail-only empty)."""
    eng = cleanup(_engine(tmp_path, name="db64b.db", protected_tail_turns=5))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _db64_layout(eng, ("ev_b", "BRAVO second"),
                 ("ev_a", "ALPHA top excluded by DB64"))
    saw = eng.sawtooth
    tok = eng.prompt_builder.tokenizer
    a_line = _line("user_message", "ev_a", "ALPHA top excluded by DB64")
    # budget = exactly one A line: A alone fills it, B does not fit after A
    saw._turn_recall_budget = lambda marks: tok(a_line)
    cands = [_cand("user_message", "ev_a", "ALPHA top excluded by DB64", score=1.0),
             _cand("user_message", "ev_b", "BRAVO second", score=0.9)]
    pool = _build(eng, "q", cands)
    # without the exclusion the budget holds A alone (A or B, not both)
    lines_a, _events = _finalize(eng, pool)
    assert [eid for eid, _ in lines_a] == ["ev_a"]
    # DB64 excludes A: B takes the WHOLE budget and is published
    packet = _publish(eng, pool)
    assert packet.heavy_done
    assert [r.event_id for r in packet.refs] == ["ev_b"]
    assert "BRAVO second" in "".join(line for _, line in packet.recall_lines)


def test_db64_excluded_id_never_returns_inactive_ledger_no_marker(cleanup, tmp_path):
    """Dot blocker 1 (worst case): the DB64-excluded id does not return even
    with an INACTIVE ledger (nothing else suppresses it) and NO `id=` marker in
    the N+1 prompt -- the exclusion happened on the whole ranked list at the
    ONE selection (before any store read)."""
    eng = cleanup(_engine(tmp_path, name="db64c.db", protected_tail_turns=5))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    # simulate a cycle that predates the ledger: no rows -> it suppresses NOTHING
    conn = sqlite3.connect(eng.store.db_path)
    try:
        conn.execute("DELETE FROM cycle_context_events WHERE session_id=?",
                     (eng.session_id,))
        conn.commit()
    finally:
        conn.close()
    _db64_layout(eng, ("ev_b", "BRAVO stays"),
                 ("ev_a", "ALPHA excluded by DB64 only"))
    cands = [_cand("user_message", "ev_a", "ALPHA excluded by DB64 only", score=1.0),
             _cand("user_message", "ev_b", "BRAVO stays", score=0.9)]
    packet = _publish(eng, _build(eng, "q", cands))
    assert [r.event_id for r in packet.refs] == ["ev_b"]
    # the N+1 render (no markers at all) shows only the confirmed line
    text = eng.sawtooth._render_attached_recall(packet, ["ev_b"], "")
    assert "ALPHA excluded by DB64 only" not in text
    assert "BRAVO stays" in text


# --- order/truncation as inline (Dot Q3): the fill runs ONCE from the head ---------

def test_after_top_excluded_next_fills_whole_from_head(cleanup, tmp_path):
    """Dot Q3: there is no 'keep the old sliced rows and append new ones at the
    end' -- the fill runs once from the HEAD of the ranked list. A (top)
    partially fitted the budget and B only partially fit after A's slice; with
    A excluded, B rebuilds WHOLE from the head -- byte-identical to the
    reference inline fill over the same pool with A invisible (the same shared
    `_select_fill`)."""
    eng = cleanup(_engine(tmp_path, name="fill_order.db",
                          retrieved_min_partial_tokens=2))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    tok = eng.prompt_builder.tokenizer
    a_content = "A-TEXT " + "x" * 600
    b_content = "B-TEXT " + "y" * 150
    a_line = _line("user_message", "ev_a", a_content)
    b_line = _line("user_message", "ev_b", b_content)
    # budget: A alone gets a partial slice; B alone fits whole; B does NOT fit
    # whole after A's slice (the remainder is too small)
    saw._turn_recall_budget = lambda marks: tok(a_line) - 20
    assert tok(a_line) > tok(a_line) - 20 >= tok(b_line)
    cands = [_cand("user_message", "ev_a", a_content, score=1.0),
             _cand("user_message", "ev_b", b_content, score=0.9)]
    pool = _build(eng, "q", cands)
    # with A present: A first as a PARTIAL slice, B never whole (truncated tail)
    lines_full, _events = _finalize(eng, pool)
    assert [eid for eid, _ in lines_full][0] == "ev_a"
    assert lines_full[0][1] != a_line                 # A: partial slice
    assert b_line not in [line for _, line in lines_full]
    # with A excluded: B WHOLE from the head (not appended after a slice of A)
    lines_ex, _events = _finalize(eng, pool, exclude_ids={"ev_a"})
    assert [eid for eid, _ in lines_ex] == ["ev_b"]
    assert lines_ex[0][1] == b_line
    # the reference inline fill over the same pool with A invisible (id marker
    # in the prompt): the SAME bytes -- the shared selection+fill helper
    inline_block = _inline(eng, "q", cands,
                           prompt=[{"role": "user", "content": "x " + a_line + " x"}])
    assert inline_block == RECALL_HEADER + "\n" + b_line


# --- rights: shown == confirmed AND resolved; an N+1 change only removes ----------

def test_render_shows_only_confirmed_and_resolved_ids(cleanup, tmp_path):
    """A candidate that no longer resolves at confirm (absent from live_refs)
    is not shown; every displayed id is a subset of the confirmed packet ids;
    a rights/visibility change at N+1 can only REMOVE ids, never add. (Each
    render gets a fresh engine: a real render records the shown rows in the
    cycle ledger, which would suppress the next render.)"""
    lines = (("ev1", _line("user_message", "ev1", "ALPHA one")),
             ("ev2", _line("user_message", "ev2", "BRAVO two")),
             ("ev3", _line("user_message", "ev3", "CHARLIE three")))
    packet = _packet(lines)
    confirmed = {eid for eid, _ in packet.recall_lines}
    # unresolved ev2 (revoked at confirm): not shown
    eng1 = cleanup(_engine(tmp_path, name="rights1.db"))
    text = eng1.sawtooth._render_attached_recall(packet, ["ev1", "ev3"], "")
    shown = set(_ID_RE.findall(text))
    assert shown == {"ev1", "ev3"}
    assert shown <= confirmed
    # ev1 became visible at N+1: only removal, no new ids appear
    eng2 = cleanup(_engine(tmp_path, name="rights2.db"))
    text2 = eng2.sawtooth._render_attached_recall(
        packet, ["ev1", "ev3"], _line("user_message", "ev1", "ALPHA one"))
    shown2 = set(_ID_RE.findall(text2))
    assert shown2 == {"ev3"} and shown2 < shown
    # nothing resolves -> the empty block, never new ids
    eng3 = cleanup(_engine(tmp_path, name="rights3.db"))
    assert eng3.sawtooth._render_attached_recall(packet, [], "") == ""


# --- inline == the publish-time selection on the same input ------------------------

def test_inline_and_publish_selection_same_composition(cleanup, tmp_path):
    """Same ranked pool, same visibility view (P1 + shown overrides), same
    marks: the publish-time selection (fix2) produces the SAME ids/lines as
    the inline block -- the staleness note is the only allowed prefetch
    difference and it belongs to the N+1 render."""
    eng = cleanup(_engine(tmp_path, name="equiv.db"))
    _visible_setup(eng)
    cands = [
        _cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
        _cand("user_message", "ev_big2", "BIG-TWO " + "q" * 900, score=0.98),
        _cand("user_message", "ev_ov", "OV-SHOWN " + "r" * 300, score=0.97),
        _cand("user_message", "ev_new1", "NEW-1 allowed candidate", score=0.8),
        _cand("user_message", "ev_new2", "NEW-2 allowed candidate", score=0.7),
    ]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    prefetch_block = RECALL_HEADER + "\n" + "\n".join(line for _, line in lines)
    marks = eng.sawtooth.watermarks()
    view = eng.sawtooth._publish_visibility_view()
    inline_block = eng.sawtooth._turn_recall(view, "q", marks, 1_700_000_000.0)
    assert inline_block == prefetch_block
    assert "ev_new1" in prefetch_block and "ev_new2" in prefetch_block
    assert "BIG-ONE" not in prefetch_block and "OV-SHOWN" not in prefetch_block


# --- M cap: 20000 and 0 on the full path (final block incl. note) ------------------

def test_publish_selection_and_render_respect_cap_20000(cleanup, tmp_path):
    """M=20000 (live value): the publish-time selection honours the cap and the
    FINAL rendered block (staleness note + header included) never exceeds M;
    the visible prefilter still runs before the fill."""
    eng = cleanup(_engine(tmp_path, name="cap20k.db",
                          layout_turn_recall_max_tokens=20000))
    _visible_setup(eng)
    cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99)] + [
        _cand("user_message", f"ev_new{i:02d}", f"NEW-{i:02d} " + "lorem ipsum " * 40,
              score=0.9 - i * 0.01) for i in range(30)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    ids = [eid for eid, _ in lines]
    assert "ev_big1" not in ids
    assert len(ids) > 8
    text = eng.sawtooth._render_attached_recall(_packet(lines), ids, "")
    assert text.startswith(PREFETCH_STALENESS_NOTE + "\n" + RECALL_HEADER)
    assert eng.prompt_builder.tokenizer(text) <= 20000


def test_publish_selection_cap_zero(cleanup, tmp_path):
    """M=0 (cap off): the visibility filter still runs before the fill
    (budget-only) and the render adds no cap trimming."""
    eng = cleanup(_engine(tmp_path, name="cap0.db", layout_turn_recall_max_tokens=0))
    _visible_setup(eng)
    cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
             _cand("user_message", "ev_new1", "NEW-1 allowed candidate", score=0.8)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    assert [eid for eid, _ in lines] == ["ev_new1"]


# --- tool cap 500 and same-text 79/80 in the publish-time selection ----------------

def test_tool_cap_applied_in_publish_selection(cleanup, tmp_path):
    """REQ-06-03: the tool cap runs inside the shared selection (once): the
    published line is capped with the id note; user content stays full."""
    eng = cleanup(_engine(tmp_path, name="toolcap.db",
                          context_tool_output_max_chars=500))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("tool_output", "ev_tool", "T" * 1200, score=1.0),
             _cand("user_message", "ev_user", "U" * 700, score=0.9)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    by_id = dict(lines)
    assert "T" * 501 not in by_id["ev_tool"]
    assert "content truncated" in by_id["ev_tool"] and "ev_tool" in by_id["ev_tool"]
    assert "U" * 700 in by_id["ev_user"]


def test_same_text_boundary_79_80_in_publish_view(cleanup, tmp_path):
    """The shared same-text dedup boundary (key >= 80) applies identically to
    the publish-time view: an 80-char duplicate is dropped, a 79-char one kept."""
    eng = cleanup(_engine(tmp_path, name="sametext.db", recall_dedup_same_text=True))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    dup80 = "A" * 80
    keep79 = "B" * 79
    eng.sawtooth.overrides["k_ov"] = {"role": "user",
                                      "content": "plain history " + dup80 + " " + keep79}
    cands = [_cand("user_message", "ev_dup", dup80, score=0.99),
             _cand("user_message", "ev_keep", keep79, score=0.98),
             _cand("user_message", "ev_new", "brand new content", score=0.5)]
    lines, _events = _finalize(eng, _build(eng, "q", cands))
    ids = [eid for eid, _ in lines]
    assert "ev_dup" not in ids                         # key len 80 -> duplicate
    assert "ev_keep" in ids                            # key len 79 -> kept
    assert "ev_new" in ids


# --- ledger active / inactive -------------------------------------------------------

def test_publish_selection_suppresses_active_ledger_ids(cleanup, tmp_path):
    """ACTIVE ledger: a candidate whose id entered the ledger between capture
    and publish is suppressed by the ONE selection (REQ-10-02 equivalence)."""
    eng = cleanup(_engine(tmp_path, name="ledger_active.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0),
             _cand("user_message", "ev2", "BRAVO two", score=0.9),
             _cand("user_message", "ev3", "CHARLIE three", score=0.8)]
    pool = _build(eng, "q", cands)
    eng.store.append_cycle_context_events(PROFILE, SCOPE, eng.session_id, 0,
                                          event_ids=["ev2"], source="inline_recall")
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev1", "ev3"]
    assert [eid for eid, _ in packet.recall_lines] == ["ev1", "ev3"]


def test_publish_view_filters_without_cycle_ledger(cleanup, tmp_path):
    """Cycle-92 shape with an INACTIVE ledger (a cycle without ledger rows --
    it suppresses NOTHING): the publish-time view (shown overrides) alone
    filters the candidate."""
    eng = cleanup(_engine(tmp_path, name="nolegder.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    conn = sqlite3.connect(eng.store.db_path)
    try:
        conn.execute("DELETE FROM cycle_context_events WHERE session_id=?",
                     (eng.session_id,))
        conn.commit()
    finally:
        conn.close()
    eng.sawtooth._store_override("k_ov", "turn_state", {
        "role": "user",
        "content": "[WEFTCTX RECALL]\n" + _line("user_message", "ev_ov", "OV-SHOWN text"),
    })
    cands = [_cand("user_message", "ev_ov", "OV-SHOWN text", score=0.99),
             _cand("user_message", "ev_new", "NEW after no-ledger filter", score=0.5)]
    packet = _publish(eng, _build(eng, "q", cands))
    assert [r.event_id for r in packet.refs] == ["ev_new"]


def test_publish_view_cold_restore_ensure_loaded(cleanup, tmp_path):
    """Cold restore: a recreated engine (cycle/overrides NOT in memory) -- the
    publish-time selection restores P1/overrides via `_ensure_loaded` before
    filtering the pool (Dot Q1: the restore must be accounted for)."""
    eng1 = cleanup(_engine(tmp_path, name="cold.db"))
    _do_rebuild(eng1, [{"role": "user", "content": "current question"}])
    eng1.sawtooth._store_override("k_ov", "turn_state", {
        "role": "user",
        "content": "[WEFTCTX RECALL]\n" + _line("user_message", "ev_ov", "OV-SHOWN cold"),
    })
    cands = [_cand("user_message", "ev_ov", "OV-SHOWN cold", score=0.99),
             _cand("user_message", "ev_new", "NEW after cold restore", score=0.5)]
    pool = _build(eng1, "q", cands)
    eng2 = cleanup(_engine(tmp_path, name="cold.db"))     # same DB, empty memory
    assert eng2.sawtooth.cycle is None and not eng2.sawtooth.overrides
    lines, _events = _finalize(eng2, pool)
    assert [eid for eid, _ in lines] == ["ev_new"]        # the restored override filtered


# --- empty after dedup removal is normal ---------------------------------------------

def test_all_visible_empty_selection_is_normal(cleanup, tmp_path):
    """Every candidate already visible in the N context: the final selection is
    empty (no crash, no forced rebuild), the packet is empty (heavy_done False)
    and the empty render is ""."""
    eng = cleanup(_engine(tmp_path, name="allvis.db"))
    _visible_setup(eng)
    cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
             _cand("user_message", "ev_big2", "BIG-TWO " + "q" * 900, score=0.98),
             _cand("user_message", "ev_ov", "OV-SHOWN " + "r" * 300, score=0.97)]
    pool = _build(eng, "q", cands)
    lines, events = _finalize(eng, pool)
    assert events == [] and lines == ()
    packet = _publish(eng, pool)
    assert not packet.refs and not packet.heavy_done     # empty is normal
    assert eng.sawtooth._render_attached_recall(_packet(()), [], "") == ""
    assert eng.sawtooth.cycle["cycle_id"] == 0          # no forced rebuild


# --- speculative and post-commit publish paths carry the FINAL set only --------------

def test_speculative_and_fallback_publish_final_set(cleanup, tmp_path):
    """Both build variants (speculative skip_tail_dedup=True at capture; the
    post-commit fallback skip_tail_dedup=False) retain the ranked candidate
    METADATA; the publish produces the final set from store reads -- and the
    packet carries NO content/refill pool anywhere."""
    for skip in (True, False):
        eng = cleanup(_engine(tmp_path, name=f"paths_{skip}.db"))
        _visible_setup(eng)
        cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
                 _cand("user_message", "ev_new", "NEW via " + ("speculative" if skip
                                                              else "fallback"),
                       score=0.8)]
        pool = _build(eng, "q", cands, skip_tail_dedup=skip)
        assert {m[0] for m in pool} == {"ev_big1", "ev_new"}
        packet = _publish(eng, pool)
        assert [eid for eid, _ in packet.recall_lines] == ["ev_new"]
        assert not hasattr(packet, "refill_pool")


def test_producer_fallback_publishes_final_set(tmp_path, monkeypatch):
    """REQ-07-02.3 fallback: with the speculative slot disabled the post-commit
    prepare-job runs and publishes the FINAL selection (no refill pool)."""
    clock = Clock()
    host = _host(tmp_path / "fallback.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    try:
        eng = host.engine
        monkeypatch.setattr(eng, "_submit_speculative_prepare",
                            lambda *a, **k: None)
        _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
        u1 = _user(0, words=800, uid="u1")
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        _complete(host, [u1], status="completed", saved=True)
        assert eng.wait_for_prepare_job(timeout=10)
        packet = eng._prepared_packet
        assert packet is not None and packet.recall_lines
        assert not hasattr(packet, "refill_pool")
        line_ids = {eid for eid, _ in packet.recall_lines}
        assert line_ids <= {r.event_id for r in packet.refs}
        assert "ev_marker" in line_ids
    finally:
        _shutdown(host)


# --- no second retrieval/rerank/gather after the capture; the pool is bounded --------

def test_no_second_retrieval_after_capture(cleanup, tmp_path):
    """The spy stands on the USED path -- installed AFTER `_stub_gather`, so it
    WRAPS the stub instead of being replaced by it: the capture gathers ONCE;
    the publish (the ONE selection) and the N+1 render perform ZERO further
    gather/rerank/LLM calls."""
    eng = cleanup(_engine(tmp_path, name="noretrieval.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    for eid, content in [("ev1", "ALPHA one"), ("ev2", "BRAVO two"),
                         ("ev3", "CHARLIE three")]:
        _seed_event(eng, "user_message", eid, content)
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0),
             _cand("user_message", "ev2", "BRAVO two", score=0.9),
             _cand("user_message", "ev3", "CHARLIE three", score=0.8)]
    _stub_gather(eng, cands)
    calls = []
    stubbed = eng._gather_retrieval

    def spy(msg, **kw):
        calls.append(msg)
        return stubbed(msg, **kw)

    eng._gather_retrieval = spy
    pool, _scope = eng._run_recall_build("q", skip_tail_dedup=True)
    assert len(calls) == 1                              # the capture gathered once
    packet = _publish(eng, pool)
    text = eng.sawtooth._render_attached_recall(
        packet, [r.event_id for r in packet.refs], "some N+1 prompt text")
    assert "ALPHA one" in text
    assert len(calls) == 1                              # publish + render: zero more


# --- fix3 retention: compact metadata only, the WHOLE ranked list, no prefix cut -----

def test_pool_retains_full_ranked_metadata_without_content(cleanup, tmp_path):
    """Owner decision 2026-12-29 (PLAN-FIX3-r3 §2): the retained pool between
    capture and publish is compact METADATA only -- `(event_id, score, type,
    size)` tuples in ranked order, the WHOLE list (NO prefix cut by count or
    volume; the fix2 200/800000 cache keys are gone): huge events do not
    truncate the retention and no content survives the capture."""
    eng = cleanup(_engine(tmp_path, name="meta.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i:03d}", f"C{i:03d} content",
                   score=1.0 - i * 0.001) for i in range(250)]
    pool = _build(eng, "q", cands)
    expected = sorted(cands, key=lambda c: (-c.score, c.event_id))
    assert len(pool) == 250                            # NO prefix cut
    assert [(m[0], m[1], m[2], m[3]) for m in pool] == [
        (c.event_id, c.score, c.type, len(c.content)) for c in expected]
    assert all(isinstance(m, tuple) and len(m) == 4 for m in pool)
    # huge events: retained as (id, score, type, size) metadata, never cut
    eng2 = cleanup(_engine(tmp_path, name="meta_big.db"))
    _do_rebuild(eng2, [{"role": "user", "content": "current question"}])
    big = [_cand("user_message", f"ev_h{i}", "H" * 300_000, score=1.0 - i * 0.1)
           for i in range(3)]
    pool2 = _build(eng2, "q", big)
    assert len(pool2) == 3                             # the third one is NOT cut
    assert [m[3] for m in pool2] == [300_000] * 3      # size only -- no content
    assert sum(len(m) for m in pool2) == 12            # compact tuples


def test_rank201_candidate_reaches_recall_without_extra_gather(cleanup, tmp_path):
    """No prefix cut: with the top-200 excluded at publish, a VALID rank-201+
    candidate still enters the recall (fix2 cut it at capture) -- and the
    publish performs ZERO further gather/rerank calls."""
    eng = cleanup(_engine(tmp_path, name="rank201.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i:03d}", f"C{i:03d} content",
                   score=1.0 - i * 0.001) for i in range(210)]
    # spy installed AFTER `_stub_gather` (it wraps the stub, same pattern as
    # `test_no_second_retrieval_after_capture`; `_build` would re-stub, so the
    # capture is driven directly here)
    _seed_candidates(eng, cands)
    _stub_gather(eng, cands)
    calls = []
    stubbed = eng._gather_retrieval

    def spy(msg, **kw):
        calls.append(msg)
        return stubbed(msg, **kw)

    eng._gather_retrieval = spy
    pool, _scope = eng._run_recall_build("q", skip_tail_dedup=True)
    assert pool is not None
    assert len(calls) == 1                             # the capture gathered once
    top200 = {m[0] for m in sorted(pool, key=lambda m: (-m[1], m[0]))[:200]}
    lines, _events = _finalize(eng, pool, exclude_ids=top200)
    ids = [eid for eid, _ in lines]
    assert "ev200" in ids and "ev209" in ids           # rank 201..210 selectable
    assert not (top200 & set(ids))
    assert len(calls) == 1                             # publish: no second gather


def test_huge_tool_output_capped_and_tail_not_blocked(cleanup, tmp_path):
    """A >500k raw `tool_output` passes visibility/ledger/same-text on the
    FULL original text and is THEN capped at `context_tool_output_max_chars`
    (500) with the id note -- it neither blocks the ranked tail nor enters the
    packet uncapped."""
    eng = cleanup(_engine(tmp_path, name="huge_tool.db",
                          context_tool_output_max_chars=500))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("tool_output", "ev_huge", "T" * 600_000, score=1.0),
             _cand("user_message", "ev_tail1", "TAIL-ONE after the huge event",
                   score=0.9),
             _cand("user_message", "ev_tail2", "TAIL-TWO after the huge event",
                   score=0.8)]
    pool = _build(eng, "q", cands)
    lines, _events = _finalize(eng, pool)
    by_id = dict(lines)
    assert by_id["ev_huge"].startswith("[tool_output id=ev_huge] " + "T" * 500)
    assert "content truncated" in by_id["ev_huge"] and "ev_huge" in by_id["ev_huge"]
    assert "T" * 501 not in by_id["ev_huge"]
    # the tail is NOT blocked by the huge candidate
    assert "TAIL-ONE" in by_id["ev_tail1"]
    assert "TAIL-TWO" in by_id["ev_tail2"]


# --- DB64 fail-closed on BOTH producer paths (PLAN-FIX3-r3 §5) ------------------------

def _publish_traces(eng):
    import json
    with open(eng.observability.trace_path, encoding="utf-8") as f:
        return [r for r in (json.loads(line) for line in f if line.strip())
                if r.get("kind") == "c6a_prefetch_publish"]


def _fail_publish_db64(eng, monkeypatch):
    """Fail ONLY the publish-side `get_recent_events` read (the caller frame is
    `_capture_publish_state` -- shared by both producer paths); the retrieval
    path keeps working, so the fail-closed assertion is about the publish, not
    about a broken gather."""
    import sys
    orig = eng.store.get_recent_events

    def flaky(*a, **k):
        if sys._getframe(1).f_code.co_name == "_capture_publish_state":
            raise sqlite3.OperationalError("db64 read error")
        return orig(*a, **k)

    monkeypatch.setattr(eng.store, "get_recent_events", flaky)


def test_db64_read_error_speculative_publish_fail_closed(tmp_path, monkeypatch):
    """The speculative-cache publish branch: a failed `get_recent_events` read
    is NOT an empty exclusion set -- no publish, no `mark_prepared`, no CAS,
    tail-only (the post-commit retry/fallback fails the same way)."""
    clock = Clock()
    host = _host(tmp_path / "db64err_spec.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    try:
        eng = host.engine
        _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
        u1 = _user(0, words=800, uid="u1")
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        assert eng.wait_for_prepare_job(timeout=10)    # speculative build cached
        assert eng._speculative_build is not None
        # the duplicate IS in the captured ranked metadata (fix3: E2E below --
        # present at capture, gone after the publish filters it)
        assert "ev_marker" in {m[0] for m in eng._speculative_build.pool}
        _fail_publish_db64(eng, monkeypatch)
        _complete(host, [u1], status="completed", saved=True)
        assert eng.wait_for_prepare_job(timeout=10)    # the fallback retried
        assert eng._prepared_packet is None            # no publish
        assert _gen_rows(eng.store) == []              # no CAS generation
        traces = _publish_traces(eng)
        assert traces and all(t.get("stop_reason") == "failure" for t in traces)
        # N+1: tail-only fallback, no attached block
        u2 = _user(1, uid="u2")
        hist2 = [u1, {"role": "assistant", "content": "answer 0"}, u2]
        sent2 = _select(host, hist2, u2, admission=_admission(turn_id="t2"))
        joined = "\n".join(m.get("content", "") for m in (sent2 or [])
                           if isinstance(m, dict) and isinstance(m.get("content"), str))
        assert "[WEFTCTX FALLBACK]" in joined
        assert not any(t.get("canonical_attached") is True for t in _prefetch_traces(eng))
    finally:
        _shutdown(host)


def test_db64_read_error_post_commit_fallback_fail_closed(tmp_path, monkeypatch):
    """The post-commit fallback branch (no speculative cache): the same
    fail-closed rule -- no publish, no `mark_prepared`, no CAS, tail-only."""
    clock = Clock()
    host = _host(tmp_path / "db64err_fallback.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    try:
        eng = host.engine
        monkeypatch.setattr(eng, "_submit_speculative_prepare",
                            lambda *a, **k: None)
        _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
        u1 = _user(0, words=800, uid="u1")
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        _fail_publish_db64(eng, monkeypatch)
        _complete(host, [u1], status="completed", saved=True)
        assert eng.wait_for_prepare_job(timeout=10)
        assert eng._prepared_packet is None
        assert _gen_rows(eng.store) == []
        traces = _publish_traces(eng)
        assert traces and all(t.get("stop_reason") == "failure" for t in traces)
    finally:
        _shutdown(host)


def test_ratio_zero_background_does_not_gather(cleanup, tmp_path):
    """PLAN-FIX3-r3 §4: ratio=0 / budget<=0 -- the cheap guard runs BEFORE the
    capture retrieval: the background never does the heavy gather."""
    eng = cleanup(_engine(tmp_path, name="ratio0.db",
                          layout_turn_recall_ratio=0.0,
                          layout_turn_recall_min_tokens=0))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _stub_gather(eng, [_cand("user_message", "ev1", "SHOULD-NOT-BE-GATHERED")])
    calls = []
    stubbed = eng._gather_retrieval

    def spy(msg, **kw):
        calls.append(msg)
        return stubbed(msg, **kw)

    eng._gather_retrieval = spy
    pool, _scope = eng._run_recall_build("q", skip_tail_dedup=True)
    assert pool == () and calls == []                  # no heavy gather
    lines, events, stop = eng.sawtooth._recall_finalize(pool)
    assert lines == () and events == []
    assert stop == "budget_disabled"


def test_stop_reason_normal_paths(cleanup, tmp_path):
    """Trace honesty (PLAN-FIX3-r3 §8 / FIX-1): the stop reason comes from
    THIS finalize result (not a global field); `budget_filled` ONLY when the
    walk actually stopped on the used-up budget with candidates left -- a
    naturally finished list (even with room < min_partial) is
    `source_exhausted`; defensive/error stops are separate."""
    eng = cleanup(_engine(tmp_path, name="stopreason.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i}", f"C{i} small line",
                   score=1.0 - i * 0.01) for i in range(3)]
    pool = _build(eng, "q", cands)
    _lines, _events, stop = eng.sawtooth._recall_finalize(pool)
    assert stop == "source_exhausted"
    # budget = exactly two 11-token lines, more candidates left beyond the
    # batch: the walk stops on the used-up budget -> budget_filled
    many = [_cand("user_message", f"ev{i}", f"C{i} small line",
                  score=1.0 - i * 0.01) for i in range(12)]
    pool_many = _build(eng, "q", many)
    eng.sawtooth._turn_recall_budget = lambda marks: 22
    _lines, _events, stop = eng.sawtooth._recall_finalize(pool_many)
    assert stop == "budget_filled"
    # a room below min_partial with the list finished is NOT budget_filled
    eng.sawtooth._turn_recall_budget = lambda marks: 15
    _lines, _events, stop = eng.sawtooth._recall_finalize(pool)
    assert stop == "source_exhausted"


# --- store read outcomes at publish: skip vs fail (PLAN-FIX3-r3 §3.5) ----------------

def test_missing_or_deleted_row_is_skipped_and_selection_continues(cleanup, tmp_path):
    """A candidate revoked/deleted between capture and publish (row absent at
    the streaming read) is EXCLUDED and the walk continues to the next."""
    eng = cleanup(_engine(tmp_path, name="deleted.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0),
             _cand("user_message", "ev2", "BRAVO two", score=0.9),
             _cand("user_message", "ev3", "CHARLIE three", score=0.8)]
    pool = _build(eng, "q", cands)
    conn = sqlite3.connect(eng.store.db_path)
    try:
        conn.execute("DELETE FROM events WHERE id='ev2'")
        conn.commit()
    finally:
        conn.close()
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev1", "ev3"]


def test_type_or_size_mismatch_row_is_skipped(cleanup, tmp_path):
    """A row whose `type`/`size` no longer matches the capture snapshot is
    excluded and the walk continues (the invariant breach is never published)."""
    eng = cleanup(_engine(tmp_path, name="mismatch.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0),
             _cand("user_message", "ev2", "BRAVO two", score=0.9),
             _cand("user_message", "ev3", "CHARLIE three", score=0.8)]
    pool = _build(eng, "q", cands)
    conn = sqlite3.connect(eng.store.db_path)
    try:
        # ev2: content changed (size mismatch) AND type changed
        conn.execute("UPDATE events SET content='BRAVO-two-changed', "
                     "type='assistant_message' WHERE id='ev2'")
        conn.commit()
    finally:
        conn.close()
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev1", "ev3"]


def test_fetch_error_fails_publish_not_empty(cleanup, tmp_path):
    """A store fetch I/O error during the streaming selection is NOT an empty
    result: `_publish_prepared` returns False (fail publish, tail-only) and is
    traced as `failure`, never as an exhaustion."""
    from test_dedup_context_cycle import _Gate, _turn_context
    eng = cleanup(_engine(tmp_path, name="fetcherr.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0),
             _cand("user_message", "ev2", "BRAVO two", score=0.9)]
    pool = _build(eng, "q", cands)

    def boom(_ids):
        raise sqlite3.OperationalError("disk I/O error")

    eng.store.fetch_events_by_ids = boom
    ok = eng._publish_prepared(_Gate(), _turn_context(eng), "query",
                               pool, eng._prepare_generation)
    assert ok is False
    assert eng._prepared_packet is None
    assert all(t.get("stop_reason") == "failure" for t in _publish_traces(eng))


def test_generation_mismatch_discards_stale_selection(cleanup, tmp_path):
    """A generation bump (new admission / reset) between capture and publish
    discards the old selection: no publish, no packet, nothing late."""
    from test_dedup_context_cycle import _Gate, _turn_context
    eng = cleanup(_engine(tmp_path, name="genmm.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0)]
    pool = _build(eng, "q", cands)
    generation = eng._prepare_generation
    eng._prepare_generation += 1                       # superseded admission
    ok = eng._publish_prepared(_Gate(), _turn_context(eng), "query",
                               pool, generation)
    assert ok is False
    assert eng._prepared_packet is None

# --- FIX-1 blocker 1: the cached publish finalize runs OFF the lifecycle lock -----

def test_cache_publish_finalize_runs_off_request_thread(tmp_path):
    """FIX-1 blocker 1: `on_turn_complete` holds the engine lifecycle lock for
    its whole body -- with a READY speculative cache the heavy finalize must
    NOT run there: the metadata pool + the short-lock snapshot go to the
    prepare executor; the worker runs `_recall_finalize` off the request
    thread (and off the lock) and the packet lands after the job barrier --
    with NO second gather/rerank."""
    import threading
    clock = Clock()
    host = _host(tmp_path / "offlock.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    try:
        eng = host.engine
        _seed_indexed(eng, eng.session_id, "ev_marker",
                      "MEMORY-MARKER-EV1 alpha content")
        u1 = _user(0, words=800, uid="u1")
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        assert eng.wait_for_prepare_job(timeout=10)    # speculative build cached
        assert eng._speculative_build is not None
        calls = []
        gathers = []
        orig_finalize = eng.sawtooth._recall_finalize
        orig_gather = eng._gather_retrieval

        def spy_finalize(*a, **k):
            calls.append(threading.current_thread().name)
            return orig_finalize(*a, **k)

        def spy_gather(msg, **kw):
            gathers.append(msg)
            return orig_gather(msg, **kw)

        eng.sawtooth._recall_finalize = spy_finalize
        eng._gather_retrieval = spy_gather
        _complete(host, [u1], status="completed", saved=True)
        assert eng.wait_for_prepare_job(timeout=10)
        assert calls, "the publish finalize must run"
        # the finalize ran on the prepare-executor worker, NOT the request
        # thread that holds the lifecycle lock
        assert calls[0] != threading.main_thread().name
        packet = eng._prepared_packet
        assert packet is not None and packet.recall_lines
        assert len(gathers) == 0                       # no second retrieval
    finally:
        _shutdown(host)


def test_snapshot_pins_selector_inputs(cleanup, tmp_path):
    """FIX-1 blocker 1: the snapshot pins every selector input (tool cap,
    same-text, min_partial, cap M) for the whole background finalize -- a
    config change AFTER the snapshot cannot alter the in-flight selection."""
    eng = cleanup(_engine(tmp_path, name="pinned.db",
                          context_tool_output_max_chars=500))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("tool_output", "ev_tool", "T" * 1200, score=1.0)]
    pool = _build(eng, "q", cands)
    snap = eng.sawtooth._publish_snapshot()
    assert snap["tool_cap"] == 500
    # the config changes while the finalize is in flight
    eng.config._config["context_tool_output_max_chars"] = 0
    lines, _events, _stop = eng.sawtooth._recall_finalize(pool, snapshot=snap)
    by_id = dict(lines)
    # the PINNED cap 500 applied, not the live 0
    assert "content truncated" in by_id["ev_tool"]
    assert "T" * 501 not in by_id["ev_tool"]


# --- FIX-1 blocker 2: the streaming fill state keeps no raw content ---------------

def test_streaming_fill_state_holds_no_raw_content(cleanup, tmp_path):
    """FIX-1 blocker 2: after a partial/head-slice selection the streaming
    fill state keeps NO raw objects and NO full text of the selected
    user/assistant event -- pairs are light `(event_id, score)` refs and the
    batch rows are released; the result carries only the rendered (sliced)
    line + compact events."""
    eng = cleanup(_engine(tmp_path, name="noraw.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    tok = eng.prompt_builder.tokenizer
    huge = "U" * 200_000                     # user_message -- NOT tool-capped
    full_line = _line("user_message", "ev_huge", huge)
    # budget: a head-slice partial only (min_partial 200 default)
    saw._turn_recall_budget = lambda marks: tok("[user_message id=ev_huge] ") + 250
    cands = [_cand("user_message", "ev_huge", huge, score=1.0),
             _cand("user_message", "ev_tail", "TAIL after the huge one",
                   score=0.5)]
    pool = _build(eng, "q", cands)
    states = []
    orig_fill_one = saw._fill_one

    def spy_fill(st, cand):
        states.append(st)
        return orig_fill_one(st, cand)

    saw._fill_one = spy_fill
    try:
        lines, events, _stop = saw._recall_finalize(pool)
    finally:
        saw._fill_one = orig_fill_one
    assert lines and lines[0][0] == "ev_huge"
    assert lines[0][1] != full_line          # head-slice only, not the whole text
    st = states[-1]
    assert st["light"] is True
    for p in st["pairs"]:
        # light refs only -- no raw candidate objects, no content attribute
        assert isinstance(p, tuple) and len(p) == 2
        assert not hasattr(p, "content")
    assert "U" * 1000 not in repr(st["pairs"])
    assert "U" * 1000 not in repr(st["lost"])
    assert events[0] == {"event_id": "ev_huge", "score": 1.0}


# --- FIX-1 blocker 3: lazy reads are authorized by the capture scope -------------

def test_lazy_read_foreign_session_row_is_skipped(cleanup, tmp_path):
    """FIX-1 blocker 3: a row that lives in ANOTHER session (misrouted/moved
    id) is excluded at the lazy read and the walk continues with the
    in-scope candidate."""
    eng = cleanup(_engine(tmp_path, name="scope.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    # ev_foreign exists ONLY under another session id (events.id is the PK:
    # the _build seeding of the same id is INSERT OR IGNORE -- a no-op)
    eng.store.add_event("sess_other", "seg_sess_other_1", "user_message",
                        "user", "FOREIGN session row", event_id="ev_foreign")
    cands = [_cand("user_message", "ev_foreign", "FOREIGN session row",
                   score=1.0),
             _cand("user_message", "ev_ok", "OK in-scope row", score=0.9)]
    pool = _build(eng, "q", cands)
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev_ok"]


def test_unknown_read_scope_fails_publish_closed(cleanup, tmp_path):
    """FIX-1 blocker 3: an UNKNOWN authority (scope=None) is NOT an empty
    result -- the publish fails closed: False, no packet, no mark_prepared/CAS,
    traced `failure` (never as an exhaustion). An EMPTY pool needs no read and
    stays the normal empty publish."""
    from test_dedup_context_cycle import _Gate, _turn_context
    eng = cleanup(_engine(tmp_path, name="noscope.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0)]
    pool = _build(eng, "q", cands)
    ok = eng._publish_prepared(_Gate(), _turn_context(eng), "query", pool,
                               eng._prepare_generation, scope=None)
    assert ok is False
    assert eng._prepared_packet is None
    traces = _publish_traces(eng)
    assert traces and all(t.get("stop_reason") == "failure" for t in traces)
    # the empty pool: no read happens, the empty publish stays normal
    ok2 = eng._publish_prepared(_Gate(), _turn_context(eng), "query", (),
                                eng._prepare_generation, scope=None)
    assert ok2 is True
    assert eng._prepared_packet is not None and not eng._prepared_packet.refs


def test_legit_rebind_row_stays_publishable(cleanup, tmp_path):
    """FIX-1 blocker 3: the legitimate compression rebind is NOT broken --
    after `reassign_session` the row lives under the new session; the resumed
    engine (new session) captures and publishes it: the row's session matches
    the capture scope."""
    eng = cleanup(_engine(tmp_path, name="rebind.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _seed_event(eng, "user_message", "ev_r", "REBIND row content")
    moved = eng.store.reassign_session("sess1", "sess2")
    assert moved > 0
    eng.session_id = "sess2"                 # the resumed engine: new session
    cands = [_cand("user_message", "ev_r", "REBIND row content", score=1.0)]
    pool = _build(eng, "q", cands)           # seeding: no-op, the row is sess2
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev_r"]
