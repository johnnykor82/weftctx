"""BUGFIX prefetch-recall-visibility-prefilter (SPEC-WEFTCTX-08 r2
REQ-08-01.1, REQ-08-01.5, REQ-08-02.4; AC-08-01) -- fix2 rework per the Dot
verdict (CHANGES_REQUIRED on bef83290): the selection/filtering/budget fill
run ONCE at publish (after COMMITTED turn N, BEFORE prepare/CAS) over the
WHOLE retained ranked pool; the packet carries ONLY the final confirmed set
and the N+1 render only filters/trims the confirmed lines -- no refill after
the CAS, no second retrieval/rerank/LLM, the DB64 window excludes from the
whole pool before the fill.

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
    _line, _publish, _stub_gather, cleanup,
)
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceSnapshot, SourceMode,
)
from weftctx_plugin.weftctx.sawtooth import (
    PREFETCH_STALENESS_NOTE, RECALL_HEADER, _PREFETCH_POOL_MAX_CANDIDATES,
    _PREFETCH_POOL_MAX_CHARS,
)

_ID_RE = re.compile(r"\[(?:user_message|assistant_message|tool_call|tool_output) id=([A-Za-z0-9_]+)\]")


def _seed_event(eng, etype, eid, content):
    sid = eng.session_id
    eng.store.add_event(sid, f"seg_{sid}_1", etype, "user", content, event_id=eid)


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
    assert {c.event_id for c in pool} >= {"ev_big1", "ev_big2", "ev_ov"}  # capture keeps all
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
    the top candidate A from the whole pool BEFORE the single fill; the next
    valid B takes the budget and is published -- A cannot return at any later
    point (there is no later selection)."""
    eng = cleanup(_engine(tmp_path, name="db64.db", protected_tail_turns=5))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _seed_event(eng, "user_message", "ev_a", "ALPHA top excluded by DB64")
    cands = [_cand("user_message", "ev_a", "ALPHA top excluded by DB64", score=1.0),
             _cand("user_message", "ev_b", "BRAVO takes the budget", score=0.9)]
    pool = _build(eng, "q", cands)
    assert {c.event_id for c in pool} == {"ev_a", "ev_b"}    # the capture keeps both
    packet = _publish(eng, pool)
    assert [r.event_id for r in packet.refs] == ["ev_b"]
    assert [eid for eid, _ in packet.recall_lines] == ["ev_b"]


def test_db64_drops_all_primary_valid_successor_still_published(cleanup, tmp_path):
    """Dot blocker 3: the budget fits A or B (not both); A is the top and DB64
    excludes ALL primaries -- the valid B takes the budget, `heavy_done` is set
    on the FINAL events and the packet is attachable (not tail-only empty)."""
    eng = cleanup(_engine(tmp_path, name="db64b.db", protected_tail_turns=5))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _seed_event(eng, "user_message", "ev_a", "ALPHA top excluded by DB64")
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
    the N+1 prompt -- the exclusion happened on the whole pool at the ONE
    selection."""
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
    _seed_event(eng, "user_message", "ev_a", "ALPHA excluded by DB64 only")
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
    assert "ответ обрезан" in by_id["ev_tool"] and "ev_tool" in by_id["ev_tool"]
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
    post-commit fallback skip_tail_dedup=False) retain the pool; the publish
    produces the final set -- and the packet carries NO refill pool anywhere."""
    for skip in (True, False):
        eng = cleanup(_engine(tmp_path, name=f"paths_{skip}.db"))
        _visible_setup(eng)
        cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
                 _cand("user_message", "ev_new", "NEW via " + ("speculative" if skip
                                                              else "fallback"),
                       score=0.8)]
        pool = _build(eng, "q", cands, skip_tail_dedup=skip)
        assert {c.event_id for c in pool} == {"ev_big1", "ev_new"}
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
    pool = eng._run_recall_build("q", skip_tail_dedup=True)
    assert len(calls) == 1                              # the capture gathered once
    packet = _publish(eng, pool)
    text = eng.sawtooth._render_attached_recall(
        packet, [r.event_id for r in packet.refs], "some N+1 prompt text")
    assert "ALPHA one" in text
    assert len(calls) == 1                              # publish + render: zero more


def test_pool_is_bounded(cleanup, tmp_path):
    """The retained pool (capture -> publish, in-memory only) is bounded by
    candidate count AND total chars, in ranked order -- the tail is cut first."""
    eng = cleanup(_engine(tmp_path, name="bounded.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev{i:03d}", f"C{i:03d} content",
                   score=1.0 - i * 0.001) for i in range(250)]
    pool = _build(eng, "q", cands)
    assert len(pool) == _PREFETCH_POOL_MAX_CANDIDATES
    expected_top = {c.event_id for c in
                    sorted(cands, key=lambda c: (-c.score, c.event_id))
                    [:_PREFETCH_POOL_MAX_CANDIDATES]}
    assert {c.event_id for c in pool} == expected_top   # the ranked head is kept
    # the chars cap: huge user/assistant events stop the retention
    eng2 = cleanup(_engine(tmp_path, name="bounded2.db"))
    _do_rebuild(eng2, [{"role": "user", "content": "current question"}])
    big = [_cand("user_message", "ev_h1", "H" * 300_000, score=1.0),
           _cand("user_message", "ev_h2", "H" * 300_000, score=0.9),
           _cand("user_message", "ev_h3", "H" * 300_000, score=0.8)]
    pool2 = _build(eng2, "q", big)
    assert len(pool2) == 2                              # 300k + 300k kept, the third cut
    assert sum(len(c.content or "") for c in pool2) <= _PREFETCH_POOL_MAX_CHARS