"""BUGFIX prefetch-recall-visibility-prefilter (SPEC-WEFTCTX-08 r2
REQ-08-01.1, REQ-08-01.5, REQ-08-02.4; AC-08-01): the prefetch build applies
the SAME visibility filter as inline BEFORE the budget fill (capture view =
frozen P1 + shown overrides; the cycle ledger is read fresh), and the N+1
render refills rows dropped by the publish/apply filters from the packet's
retained ranked pool -- no second retrieval/rerank/LLM.

Synthetic fixtures only (harness reused from test_dedup_context_cycle /
test_c10_producer): no real model, gateway, conversation or live DB."""
import pytest

from test_c10_producer import (
    Clock, _admission, _complete, _host, _seed_indexed, _select, _shutdown,
    _user,
)
from test_dedup_context_cycle import (
    PROFILE, SCOPE, T, _cand, _do_rebuild, _engine, _line, _stub_gather,
    _turn_context, cleanup,
)
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceSnapshot, SourceMode,
)
from weftctx_plugin.weftctx.sawtooth import RECALL_HEADER


def _seed_event(eng, etype, eid, content):
    sid = eng.session_id
    eng.store.add_event(sid, f"seg_{sid}_1", etype, "user", content, event_id=eid)


def _packet(lines, pool=()):
    snap = SourceSnapshot(profile_id=PROFILE, host_scope=SCOPE, session_id="sess1",
                          source_uid="u0", source_ordinal=1,
                          source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=0,
                          anchor_key="anchor", prefix_keys=(), model="m", route="r",
                          acl_revision=0, forget_revision=0)
    return PreparedPacket(source=snap, refs=(), heavy_done=True, created_at=0.0,
                          recall_lines=tuple(lines), refill_pool=tuple(pool))


def _publish_pool(eng, events, lines, pool, cycle_id=0):
    class _Gate:
        def mark_prepared(self, ordinal, fingerprint, uid=None):
            return True

    ok = eng._publish_prepared(_Gate(), _turn_context(eng, cycle_id), "query",
                               list(events), tuple(lines),
                               eng._prepare_generation, tuple(pool))
    assert ok
    return eng._prepared_packet


def _visible_setup(eng):
    """Cycle-92 shape: the ledger stays empty of the visible ids (its contribution
    is zero there); P1 carries two big user events (id markers) and a shown
    override carries a third -- all three must be filtered by the CAPTURE VIEW
    before the budget fill, not by the ledger."""
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    eng.sawtooth.cycle["snapshot"]["p1"] = {
        "role": "user",
        "content": ("[RETRIEVED CONTEXT]\n"
                    + _line("user_message", "ev_big1", "BIG-ONE " + "p" * 900) + "\n"
                    + _line("user_message", "ev_big2", "BIG-TWO " + "q" * 900)),
    }
    eng.sawtooth.overrides["k_ov"] = {
        "role": "user",
        "content": ("[WEFTCTX TURN 1]\n[WEFTCTX RECALL]\n"
                    + _line("user_message", "ev_ov", "OV-SHOWN " + "r" * 300)),
    }


# --- regression 102->103: visible candidates never spend the budget ---------------

def test_regression_visible_candidates_prefiltered_before_fill(cleanup, tmp_path):
    """The cycle-92 shape: two big user events already in P1 + one shown in a
    past override + 12 short new candidates. The build must NOT spend the recall
    budget on the three visible ones (they would be dropped at publish/apply):
    the block fills with NEW candidates only, >8 of them (no ref-count limit),
    and the retained pool excludes the visible ids."""
    eng = cleanup(_engine(tmp_path, name="regression.db"))
    _visible_setup(eng)
    cands = [
        _cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
        _cand("user_message", "ev_big2", "BIG-TWO " + "q" * 900, score=0.98),
        _cand("user_message", "ev_ov", "OV-SHOWN " + "r" * 300, score=0.97),
    ] + [_cand("user_message", f"ev_new{i:02d}", f"NEW-{i:02d} alpha content",
               score=0.9 - i * 0.01) for i in range(12)]
    _stub_gather(eng, cands)
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    assert events is not None
    ids = [eid for eid, _ in lines]
    assert "ev_big1" not in ids and "ev_big2" not in ids and "ev_ov" not in ids
    text = "\n".join(line for _, line in lines)
    assert "BIG-ONE" not in text and "BIG-TWO" not in text and "OV-SHOWN" not in text
    assert len(lines) > 8, "the block fills with NEW candidates, no 8-ref limit"
    assert all(eid.startswith("ev_new") for eid in ids)
    # the retained refill pool excludes the visible ids too
    assert {c[0] for c in pool} == set(ids)


def test_no_eight_ref_limit_in_prefetch_block(cleanup, tmp_path):
    """>8 short events all land in the prefetch block (AC-08-01: the volume is
    bounded only by the budget -- the visible prefilter must not shrink it)."""
    eng = cleanup(_engine(tmp_path, name="manyref.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", f"ev_{i:02d}", f"MEMORY-EV{i:02d} alpha content",
                   score=0.95 - i * 0.01) for i in range(12)]
    _stub_gather(eng, cands)
    _events, lines, _pool = eng._run_recall_build("q", skip_tail_dedup=True)
    assert len(lines) > 8


# --- inline == prefetch for the same input -----------------------------------------

def test_inline_and_prefetch_same_composition(cleanup, tmp_path):
    """Same ranked pool, same P1/override view, same marks: the inline block and
    the prefetch build produce the SAME ids/lines (the staleness note is the
    only allowed prefetch difference -- it belongs to the N+1 render)."""
    eng = cleanup(_engine(tmp_path, name="equiv.db"))
    _visible_setup(eng)
    cands = [
        _cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
        _cand("user_message", "ev_big2", "BIG-TWO " + "q" * 900, score=0.98),
        _cand("user_message", "ev_ov", "OV-SHOWN " + "r" * 300, score=0.97),
        _cand("user_message", "ev_new1", "NEW-1 allowed candidate", score=0.8),
        _cand("user_message", "ev_new2", "NEW-2 allowed candidate", score=0.7),
    ]
    _stub_gather(eng, cands)
    _events, lines, _pool = eng._run_recall_build("q", skip_tail_dedup=True)
    prefetch_block = RECALL_HEADER + "\n" + "\n".join(line for _, line in lines)
    marks = eng.sawtooth.watermarks()
    view = eng.sawtooth._capture_visibility_view()
    _stub_gather(eng, cands)
    inline_block = eng.sawtooth._turn_recall(view, "q", marks, T)
    assert inline_block == prefetch_block
    assert "ev_new1" in prefetch_block and "ev_new2" in prefetch_block
    assert "BIG-ONE" not in prefetch_block and "OV-SHOWN" not in prefetch_block


# --- N+1 drop -> refill from the retained pool -------------------------------------

def test_render_refills_dropped_rows_from_pool_without_retrieval(cleanup, tmp_path):
    """A tight budget leaves the pool with leftovers; at the N+1 render one kept
    row becomes visible (id marker in the prompt) -- only that row disappears and
    the next suitable NEW candidate tops the block up to the budget. The
    retrieval counter must not grow (no second gather/rerank/LLM)."""
    eng = cleanup(_engine(tmp_path, name="refill.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    for eid, content in [("ev1", "ALPHA one visible soon"), ("ev2", "BRAVO stays"),
                         ("ev3", "CHARLIE refills the gap"), ("ev4", "DELTA spare")]:
        _seed_event(eng, "user_message", eid, content)
    cands = [_cand("user_message", "ev1", "ALPHA one visible soon", score=1.0),
             _cand("user_message", "ev2", "BRAVO stays", score=0.9),
             _cand("user_message", "ev3", "CHARLIE refills the gap", score=0.8),
             _cand("user_message", "ev4", "DELTA spare", score=0.7)]
    eng.sawtooth._turn_recall_budget = lambda marks: 40
    gathers = []
    orig = eng._gather_retrieval

    def spy(msg, **kw):
        gathers.append(msg)
        return orig(msg, **kw)

    eng._gather_retrieval = spy
    _stub_gather(eng, cands)
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    kept_ids = [eid for eid, _ in lines]
    assert "ev1" in kept_ids and len(kept_ids) < 4     # budget leaves leftovers
    assert {c[0] for c in pool} == {"ev1", "ev2", "ev3", "ev4"}
    packet = _publish_pool(eng, events, lines, pool)
    assert packet.refill_pool == tuple(pool)
    gathers.clear()
    # ev1 became visible in the N+1 prompt before the attach
    prompt_text = "x\n" + _line("user_message", "ev1", "ALPHA one visible soon")
    text = eng.sawtooth._render_attached_recall(packet, ["ev1", "ev2", "ev3", "ev4"],
                                                prompt_text)
    assert gathers == []                               # no second retrieval
    assert "ALPHA one visible soon" not in text        # only the affected row drops
    assert "BRAVO stays" in text
    assert "CHARLIE refills the gap" in text           # topped up from the pool
    assert text.startswith("собран по предыдущей реплике") or \
        text.startswith("[WEFTCTX")                    # staleness note first


def test_refill_skips_unresolved_and_ledger_ids(cleanup, tmp_path):
    """Refill rights + ledger: a pool candidate revoked (absent from the store)
    or added to the cycle ledger between build and render is NOT shown; the
    remaining new candidate still tops up."""
    eng = cleanup(_engine(tmp_path, name="refill_ledger.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _seed_event(eng, "user_message", "ev1", "ALPHA one visible soon")
    _seed_event(eng, "user_message", "ev2", "BRAVO stays")
    _seed_event(eng, "user_message", "ev4", "DELTA stays new")
    # ev3 deliberately NOT seeded (revoked/deleted) -- must not be shown
    cands = [_cand("user_message", "ev1", "ALPHA one visible soon", score=1.0),
             _cand("user_message", "ev2", "BRAVO stays", score=0.9),
             _cand("user_message", "ev3", "CHARLIE revoked", score=0.8),
             _cand("user_message", "ev4", "DELTA stays new", score=0.7)]
    eng.sawtooth._turn_recall_budget = lambda marks: 25
    _stub_gather(eng, cands)
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    packet = _publish_pool(eng, events, lines, pool)
    # ev1 visible at N+1; ev2 joins the ledger before the render
    eng.store.append_cycle_context_events(PROFILE, SCOPE, eng.session_id, 0,
                                          event_ids=["ev2"], source="inline_recall")
    prompt_text = _line("user_message", "ev1", "ALPHA one visible soon")
    text = eng.sawtooth._render_attached_recall(packet, ["ev1", "ev2"], prompt_text)
    assert "ALPHA one visible soon" not in text
    assert "BRAVO stays" not in text                   # ledger: suppressed
    assert "CHARLIE revoked" not in text               # unresolved: suppressed
    assert "DELTA stays new" in text                   # the rest still tops up


# --- ledger inactive / active -------------------------------------------------------

def test_visibility_filter_without_cycle_ledger(cleanup, tmp_path):
    """Cycle-92 shape with an INACTIVE ledger (no rebuild at all): the capture
    view (shown overrides) alone filters the candidate before the fill."""
    eng = cleanup(_engine(tmp_path, name="nolegder.db"))
    assert eng.sawtooth.cycle is None
    eng.sawtooth.overrides["k_ov"] = {
        "role": "user",
        "content": "[WEFTCTX RECALL]\n" + _line("user_message", "ev_ov", "OV-SHOWN text"),
    }
    cands = [_cand("user_message", "ev_ov", "OV-SHOWN text", score=0.99),
             _cand("user_message", "ev_new", "NEW after no-ledger filter", score=0.5)]
    _stub_gather(eng, cands)
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    ids = [eid for eid, _ in lines]
    assert ids == ["ev_new"]
    assert {c[0] for c in pool} == {"ev_new"}


def test_refill_suppresses_active_ledger_ids(cleanup, tmp_path):
    """ACTIVE ledger: a pool candidate whose id entered the ledger between build
    and render is suppressed by the refill (REQ-10-02 equivalence)."""
    eng = cleanup(_engine(tmp_path, name="ledger_active.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _seed_event(eng, "user_message", "ev1", "ALPHA one")
    _seed_event(eng, "user_message", "ev2", "BRAVO two")
    _seed_event(eng, "user_message", "ev3", "CHARLIE three new")
    cands = [_cand("user_message", "ev1", "ALPHA one", score=1.0),
             _cand("user_message", "ev2", "BRAVO two", score=0.9),
             _cand("user_message", "ev3", "CHARLIE three new", score=0.8)]
    eng.sawtooth._turn_recall_budget = lambda marks: 25
    _stub_gather(eng, cands)
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    packet = _publish_pool(eng, events, lines, pool)
    eng.store.append_cycle_context_events(PROFILE, SCOPE, eng.session_id, 0,
                                          event_ids=["ev3"], source="inline_recall")
    prompt_text = _line("user_message", "ev1", "ALPHA one")
    text = eng.sawtooth._render_attached_recall(packet, ["ev1", "ev2", "ev3"],
                                                prompt_text)
    assert "ALPHA one" not in text
    assert "CHARLIE three new" not in text             # ledger: suppressed
    assert "BRAVO two" in text


# --- M cap: 0 and 20000 --------------------------------------------------------------

def test_prefilter_and_refill_with_cap_20000(cleanup, tmp_path):
    """M=20000 (live value): the capture-view prefilter and the pool refill both
    honour the absolute cap (budget = min(budget, M - overhead))."""
    eng = cleanup(_engine(tmp_path, name="cap20k.db",
                          layout_turn_recall_max_tokens=20000))
    _visible_setup(eng)
    cands = [
        _cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
        _cand("user_message", "ev_new1", "NEW-1 allowed candidate", score=0.8),
        _cand("user_message", "ev_new2", "NEW-2 allowed candidate", score=0.7),
    ]
    _stub_gather(eng, cands)
    _events, lines, _pool = eng._run_recall_build("q", skip_tail_dedup=True)
    ids = [eid for eid, _ in lines]
    assert "ev_big1" not in ids
    assert ids == ["ev_new1", "ev_new2"]


def test_prefilter_with_cap_zero(cleanup, tmp_path):
    """M=0 (cap off): the prefilter still runs before the fill (budget-only)."""
    eng = cleanup(_engine(tmp_path, name="cap0.db", layout_turn_recall_max_tokens=0))
    _visible_setup(eng)
    cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
             _cand("user_message", "ev_new1", "NEW-1 allowed candidate", score=0.8)]
    _stub_gather(eng, cands)
    _events, lines, _pool = eng._run_recall_build("q", skip_tail_dedup=True)
    assert [eid for eid, _ in lines] == ["ev_new1"]


# --- same-text boundary 79/80 --------------------------------------------------------

def test_same_text_boundary_79_80_in_view_filter(cleanup, tmp_path):
    """The shared same-text dedup boundary (key >= 80) applies to the capture
    view identically for inline and prefetch: an 80-char duplicate is dropped,
    a 79-char one is kept."""
    eng = cleanup(_engine(tmp_path, name="sametext.db", recall_dedup_same_text=True))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    dup80 = "A" * 80
    keep79 = "B" * 79
    eng.sawtooth.overrides["k_ov"] = {"role": "user",
                                      "content": "plain history " + dup80 + " " + keep79}
    cands = [_cand("user_message", "ev_dup", dup80, score=0.99),
             _cand("user_message", "ev_keep", keep79, score=0.98),
             _cand("user_message", "ev_new", "brand new content", score=0.5)]
    _stub_gather(eng, cands)
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    ids = [eid for eid, _ in lines]
    assert "ev_dup" not in ids                         # key len 80 -> duplicate
    assert "ev_keep" in ids                            # key len 79 -> kept
    assert "ev_new" in ids
    assert {c[0] for c in pool} == set(ids)


# --- empty recall after dedup removal is normal --------------------------------------

def test_all_visible_empty_build_is_normal(cleanup, tmp_path):
    """Every candidate already visible in the N context: the build result is
    empty (no crash, no forced rebuild) and the empty packet renders ""."""
    eng = cleanup(_engine(tmp_path, name="allvis.db"))
    _visible_setup(eng)
    cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
             _cand("user_message", "ev_big2", "BIG-TWO " + "q" * 900, score=0.98),
             _cand("user_message", "ev_ov", "OV-SHOWN " + "r" * 300, score=0.97)]
    events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=True)
    assert events == [] and lines == () and pool == ()
    assert eng.sawtooth._render_attached_recall(_packet(()), [], "") == ""
    assert eng.sawtooth.cycle["cycle_id"] == 0         # no forced rebuild


# --- speculative path and post-commit fallback carry the pool ------------------------

def test_speculative_and_fallback_paths_publish_pool(cleanup, tmp_path):
    """Both build variants (speculative skip_tail_dedup=True at capture; the
    post-commit fallback skip_tail_dedup=False) return the filtered ranked pool,
    and the durable publish carries it into the packet (refill_pool)."""
    for skip in (True, False):
        eng = cleanup(_engine(tmp_path, name=f"paths_{skip}.db"))
        _visible_setup(eng)
        cands = [_cand("user_message", "ev_big1", "BIG-ONE " + "p" * 900, score=0.99),
                 _cand("user_message", "ev_new", "NEW via " + ("speculative" if skip
                                                              else "fallback"),
                       score=0.8)]
        _stub_gather(eng, cands)
        events, lines, pool = eng._run_recall_build("q", skip_tail_dedup=skip)
        assert [eid for eid, _ in lines] == ["ev_new"]
        assert {c[0] for c in pool} == {"ev_new"}
        packet = _publish_pool(eng, events, lines, pool)
        assert packet.refill_pool == tuple(pool)
        assert [eid for eid, _ in packet.recall_lines] == ["ev_new"]


# --- end-to-end producer: the packet keeps the pool through capture -> COMMITTED -----

def test_producer_packet_carries_refill_pool(tmp_path):
    clock = Clock()
    # retrieved ratios 0: the marker stays OUT of frozen P1 (the post-rebuild
    # ledger seeds P1's retrieved ids and would filter it at publish)
    host = _host(tmp_path / "pool_e2e.db", clock,
                 assembly_retrieved_min_ratio=0, assembly_retrieved_max_ratio=0)
    try:
        eng = host.engine
        _seed_indexed(eng, eng.session_id, "ev_marker", "MEMORY-MARKER-EV1 alpha content")
        u1 = _user(0, words=800, uid="u1")
        _select(host, [u1], u1, admission=_admission(turn_id="t1"))
        _complete(host, [u1], status="completed", saved=True)
        assert eng.wait_for_prepare_job(timeout=10)
        packet = eng._prepared_packet
        assert packet is not None and packet.recall_lines
        # the speculative build ran at capture; the pool survived to the packet
        pool_ids = {c[0] for c in packet.refill_pool}
        line_ids = {eid for eid, _ in packet.recall_lines}
        assert line_ids <= pool_ids
        assert "ev_marker" in pool_ids
    finally:
        _shutdown(host)


def test_producer_fallback_publishes_pool_without_speculative(tmp_path, monkeypatch):
    """REQ-07-02.3 fallback: with the speculative slot disabled the post-commit
    prepare-job runs (skip_tail_dedup=False) and still publishes the pool."""
    clock = Clock()
    host = _host(tmp_path / "pool_fallback.db", clock,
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
        assert {c[0] for c in packet.refill_pool} >= {eid for eid, _ in packet.recall_lines}
    finally:
        _shutdown(host)