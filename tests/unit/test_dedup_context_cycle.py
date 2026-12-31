"""SPEC-WEFTCTX-10 Phase 01 (REQ-10-01/02/03; AC-10-D01..D11; D-T01..D-T15):
dedup fresh recall against the cycle-scoped `context_event_ids` ledger in
plugin.db, identically for inline and prefetch.

Synthetic fixtures only: no real model, gateway, conversation or live DB.
"""
import copy
import sqlite3

import pytest

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceSnapshot, SourceMode, TurnContext,
)
from weftctx_plugin.weftctx.router import RetrievalCandidate
from weftctx_plugin.weftctx import strings
from weftctx_plugin.weftctx.sawtooth import _prefix_key_hash

PREFETCH_STALENESS_NOTE = strings.t("sawtooth.prefetch_staleness_note", "en")
RECALL_HEADER = strings.t("sawtooth.recall_header", "en")

WINDOW = 20000
MARKS = {"window": WINDOW, "high": 12000, "low": 8000, "hard": 17000}
T = 1_700_000_000.0
PROFILE, SCOPE = "hermes", "native"


def _engine(tmp_path, name="dedup.db", session="sess1", **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    values = {
        "assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
        "llm_enrichment_enabled": False, "reranker_enabled": False,
        "assembly_token_calibration": False, "protected_tail_turns": 0,
        "recall_dedup_same_text": False, "context_prepare_mode_text": "inline",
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
        rr = _RouterResult(cands)
        return rr, list(cands), set()

    eng._gather_retrieval = gather


def _cand(etype, eid, content, score=0.9):
    return RetrievalCandidate(event_id=eid, score=score, content=content,
                              type=etype, timestamp="2026-12-28 10:00:00")


def _do_rebuild(eng, host_messages, retrieved=(), marks=None):
    saw = eng.sawtooth
    _stub_gather(eng, retrieved)
    keys = [f"key{i}" for i in range(len(host_messages))]
    return saw._rebuild("watermark", list(host_messages), keys, "SYS", [], "head",
                        "current question", marks or dict(MARKS), now=T)


def _inline(eng, query, candidates, prompt=(), marks=None):
    _stub_gather(eng, candidates)
    return eng.sawtooth._turn_recall(list(prompt), query, marks or dict(MARKS), T)


def _seed_candidates(eng, candidates):
    """fix3: the publish-time selection reads content from the store by
    `event_id` -- the capture candidates exist as store events (as on the real
    path, where retrieval surfaces store rows)."""
    sid = eng.session_id
    for c in candidates:
        eng.store.add_event(sid, f"seg_{sid}_1", c.type, "user",
                            c.content or "", event_id=c.event_id)


def _build(eng, query, candidates, skip_tail_dedup=False):
    """The capture half of the prefetch build (fix3): retrieval + ranking ONLY
    -- the retained ranked candidate METADATA `((event_id, score, type, size),
    ...)`, NO content, no filtering and no budget fill at capture. The
    authorized read scope (FIX-1 blocker 3) is captured with it; the helpers
    here drive the pool only (the publish path derives the scope from the
    engine session, which the harness seeds match)."""
    _seed_candidates(eng, candidates)
    _stub_gather(eng, candidates)
    built = eng._run_recall_build(query, skip_tail_dedup)
    assert built is not None
    pool, _scope = built
    assert _scope == frozenset({eng.session_id})
    return pool


def _finalize(eng, pool, exclude_ids=frozenset()):
    """The ONE publish-time selection (fix3): sawtooth `_recall_finalize` --
    the shared inline filter+fill semantics over the ranked candidate METADATA
    with small ranked-order store reads (the DB64 window is the caller's
    `exclude_ids`). Returns `(lines, events)`; the per-call stop_reason is
    available from `_recall_finalize` directly."""
    lines, events, _stop = eng.sawtooth._recall_finalize(pool,
                                                         exclude_ids=exclude_ids)
    return lines, events


def _ledger(eng, cycle_id=None):
    cid = eng.sawtooth.cycle["cycle_id"] if cycle_id is None else cycle_id
    return eng.store.load_cycle_context_events(PROFILE, SCOPE, eng.session_id, cid)


def _line(etype, eid, content):
    return f"[{etype} id={eid}] {content}"


def _packet(lines):
    snap = SourceSnapshot(profile_id=PROFILE, host_scope=SCOPE, session_id="sess1",
                          source_uid="u0", source_ordinal=1,
                          source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=0,
                          anchor_key="anchor", prefix_keys=(), model="m", route="r",
                          acl_revision=0, forget_revision=0)
    return PreparedPacket(source=snap, refs=(), heavy_done=True, created_at=0.0,
                          recall_lines=tuple(lines))


class _Gate:
    def __init__(self):
        self.calls = []

    def mark_prepared(self, ordinal, fingerprint, uid=None):
        self.calls.append((ordinal, uid))
        return True


def _turn_context(eng, cycle_id=0):
    return TurnContext(profile_id=PROFILE, host_scope=SCOPE, session_id=eng.session_id,
                       durable_uid="u1", predecessor_uid=None, admission_ordinal=1,
                       source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=cycle_id,
                       anchor_key="anchor", prefix_keys=(), model="m", route="r",
                       acl_revision=0, forget_revision=0,
                       watermark_high=12000, watermark_low=8000, hard_max=17000,
                       turn_id="t1")


def _publish(eng, pool, cycle_id=0):
    """The durable publish (fix2): the ONE final selection runs INSIDE
    `_publish_prepared` from the retained ranked pool."""
    gate = _Gate()
    ok = eng._publish_prepared(gate, _turn_context(eng, cycle_id), "query",
                               tuple(pool), eng._prepare_generation)
    assert ok
    return eng._prepared_packet


# --- D-T01 / AC-10-D01: repeat after leaving protected tail (inline + prefetch) ---------

def test_dt01_inline_repeat_after_protected_tail_exit(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    _do_rebuild(eng, [{"role": "user", "content": "current question for cycle"}])
    assert _ledger(eng)["active"]
    first = _inline(eng, "q", [
        _cand("user_message", "ev1", "E1-already-shown-in-this-cycle"),
        _cand("user_message", "ev2", "E2-also-shown-in-this-cycle", score=0.8),
    ])
    assert "E1-already-shown" in first and "E2-also-shown" in first
    # E1/E2 left the protected tail; a fresh search returns them again + E3
    second = _inline(eng, "q", [
        _cand("user_message", "ev1", "E1-already-shown-in-this-cycle"),
        _cand("user_message", "ev2", "E2-also-shown-in-this-cycle", score=0.8),
        _cand("user_message", "ev3", "E3-new-candidate", score=0.7),
    ])
    assert "E3-new-candidate" in second
    assert "E1-already-shown" not in second and "E2-also-shown" not in second


def test_dt01_prefetch_repeat_after_protected_tail_exit(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    _do_rebuild(eng, [{"role": "user", "content": "current question for cycle"}])
    # the capture retains the WHOLE ranked metadata list untouched (fix3: no
    # filtering, no prefix cut at capture)
    pool = _build(eng, "q", [
        _cand("user_message", "ev1", "E1-already-shown-in-this-cycle"),
        _cand("user_message", "ev2", "E2-also-shown-in-this-cycle", score=0.8),
    ])
    assert {m[0] for m in pool} == {"ev1", "ev2"}
    packet = _publish(eng, pool)
    assert {r.event_id for r in packet.refs} == {"ev1", "ev2"}
    text = eng.sawtooth._render_attached_recall(
        _packet(packet.recall_lines), [r.event_id for r in packet.refs], "")
    assert text.startswith(PREFETCH_STALENESS_NOTE) and "E1-already-shown" in text
    # ev1/ev2 are now in the cycle ledger: the next publish-time selection drops
    # them and the freed budget goes to the new candidate
    pool2 = _build(eng, "q", [
        _cand("user_message", "ev1", "E1-already-shown-in-this-cycle"),
        _cand("user_message", "ev2", "E2-also-shown-in-this-cycle", score=0.8),
        _cand("user_message", "ev3", "E3-new-candidate", score=0.7),
    ])
    packet2 = _publish(eng, pool2)
    assert [r.event_id for r in packet2.refs] == ["ev3"]
    assert "E3-new-candidate" in "\n".join(line for _, line in packet2.recall_lines)


# --- D-T02 / AC-10-D02: snapshot P1, seed and ordinary history ---------------------------

def test_dt02_snapshot_p1_seed_and_ordinary_history(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    e1_content = "E1-P1-RETRIEVED snapshot content"
    e2_content = "E2-SEED ordinary seed message content"
    e3_base = "E3-ORDINARY history " + "b" * 520
    e3_ctx = e3_base[:500] + " ORIGINAL-TAIL"
    e3_cand = e3_base[:500] + " CHANGED-TAIL"
    _do_rebuild(eng, [
        {"role": "user", "content": e2_content},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "current question"},
    ], retrieved=[_cand("user_message", "ev1", e1_content)])
    ledger = _ledger(eng)
    assert "ev1" in ledger["event_ids"]                       # snapshot P1 retrieved
    assert _prefix_key_hash("user", e2_content) in ledger["prefix_keys"]  # seed message
    block = _inline(eng, "q", [
        _cand("user_message", "ev1", e1_content),
        _cand("user_message", "ev2", e2_content),
        _cand("user_message", "ev3", e3_cand),
        _cand("user_message", "ev4", "E4-new-allowed", score=0.1),
    ], prompt=[{"role": "user", "content": e3_ctx}])
    assert "E4-new-allowed" in block
    assert "E1-P1-RETRIEVED" not in block
    assert "E2-SEED" not in block
    assert "E3-ORDINARY" not in block


def test_tail_ordinary_messages_recorded_for_prefetch(cleanup, tmp_path):
    """REQ-10-02.2 (tail): ordinary messages rendered into the current prompt
    are recorded in the cycle ledger (prefix keys), so the background prefetch
    build -- which has no prompt yet -- filters the same context."""
    eng = cleanup(_engine(tmp_path))
    _do_rebuild(eng, [{"role": "user", "content": "seed question"}])
    tail_msg = {"role": "user", "content": "TAIL-ORDINARY question text"}
    snap = eng.sawtooth.cycle["snapshot"]
    _stub_gather(eng, [])
    out = eng.sawtooth._render(snap, [tail_msg], ["k_tail"], set(), [],
                               tail_msg["content"], dict(MARKS), T)
    assert out
    assert _prefix_key_hash("user", tail_msg["content"]) in _ledger(eng)["prefix_keys"]


# --- D-T03 / AC-10-D03: completed rebuild resets; absent is allowed again ---------------

def test_dt03_completed_rebuild_resets_and_seeds_new_context(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    msgs = [{"role": "user", "content": "current question"}]
    _do_rebuild(eng, msgs, retrieved=[_cand("user_message", "ev1", "E1-old-snapshot")])
    _inline(eng, "q", [_cand("user_message", "ev_old_inj", "E_OLD-INJECTED")])
    assert {"ev1", "ev_old_inj"} <= _ledger(eng)["event_ids"]
    # new completed rebuild: E1 is gone from the new context, E2 remains in P1
    _do_rebuild(eng, msgs, retrieved=[_cand("user_message", "ev2", "E2-kept-in-new-P1")])
    assert eng.sawtooth.cycle["cycle_id"] == 1
    ledger = _ledger(eng)
    assert "ev2" in ledger["event_ids"]
    assert "ev1" not in ledger["event_ids"] and "ev_old_inj" not in ledger["event_ids"]
    block = _inline(eng, "q", [
        _cand("user_message", "ev1", "E1-old-snapshot"),
        _cand("user_message", "ev2", "E2-kept-in-new-P1"),
        _cand("user_message", "ev3", "E3-new"),
    ])
    assert "E1-old-snapshot" in block and "E3-new" in block
    assert "E2-kept-in-new-P1" not in block


# --- D-T04 / AC-10-D04: isolation of sessions, cycles, profiles, host scope -------------

def test_dt04_isolation_sessions_profiles_hosts_cycles(cleanup, tmp_path):
    eng_a = cleanup(_engine(tmp_path, session="sessA"))
    eng_b = cleanup(_engine(tmp_path, name="isob.db", session="sessB"))
    text = "SAME-SYNTHETIC-MARKER across contexts"
    _do_rebuild(eng_a, [{"role": "user", "content": text}])
    _do_rebuild(eng_b, [{"role": "user", "content": "OTHER B CONTEXT"}])
    assert _inline(eng_a, "q", [_cand("user_message", "ev_same", text)]) == ""
    block_b = _inline(eng_b, "q", [_cand("user_message", "ev_same", text)])
    assert "SAME-SYNTHETIC-MARKER" in block_b
    # store-level scope isolation
    store = eng_a.store
    store.append_cycle_context_events(PROFILE, SCOPE, "sessA", 0,
                                      event_ids=["ev_only_a"], source="test")
    assert "ev_only_a" in store.load_cycle_context_events(PROFILE, SCOPE, "sessA", 0)["event_ids"]
    assert "ev_only_a" not in store.load_cycle_context_events(PROFILE, SCOPE, "sessB", 0)["event_ids"]
    assert "ev_only_a" not in store.load_cycle_context_events("other_profile", SCOPE, "sessA", 0)["event_ids"]
    assert "ev_only_a" not in store.load_cycle_context_events(PROFILE, "gui", "sessA", 0)["event_ids"]
    assert "ev_only_a" not in store.load_cycle_context_events(PROFILE, SCOPE, "sessA", 1)["event_ids"]
    # uniqueness: appending the same key twice keeps one row per cycle
    store.append_cycle_context_events(PROFILE, SCOPE, "sessA", 0,
                                      event_ids=["ev_only_a"], source="test")
    conn = sqlite3.connect(store.db_path)
    try:
        n = conn.execute(
            "SELECT COUNT(*) FROM cycle_context_events WHERE profile_id=? AND host_scope=? "
            "AND session_id=? AND cycle_id=? AND kind='event' AND ledger_key=?",
            (PROFILE, SCOPE, "sessA", 0, "ev_only_a")).fetchone()[0]
    finally:
        conn.close()
    assert n == 1


# --- D-T05 / AC-10-D05: recreated engine / restart keeps the decision --------------------

def test_dt05_engine_recreation_keeps_cycle_ledger(cleanup, tmp_path):
    eng1 = cleanup(_engine(tmp_path, name="restart.db"))
    _do_rebuild(eng1, [{"role": "user", "content": "question before restart"}])
    assert "E1-before-restart" in _inline(eng1, "q", [
        _cand("user_message", "ev1", "E1-before-restart")])
    # new engine instance on the same plugin.db + same session, same cycle
    eng2 = cleanup(_engine(tmp_path, name="restart.db"))
    eng2.sawtooth._ensure_loaded()
    assert eng2.sawtooth.cycle is not None
    assert eng2.sawtooth.cycle["cycle_id"] == 0
    block = _inline(eng2, "q", [
        _cand("user_message", "ev1", "E1-before-restart"),
        _cand("user_message", "ev2", "E2-new-after-restart"),
    ])
    assert "E2-new-after-restart" in block
    assert "E1-before-restart" not in block


# --- D-T06 / AC-10-D06: inline and prefetch give the same result -------------------------

def test_dt06_inline_and_prefetch_same_allowed_set(cleanup, tmp_path):
    seed_text = "SEED-MESSAGE identical in both contexts"
    msgs = [
        {"role": "user", "content": seed_text},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "current question"},
    ]
    cands = [
        _cand("user_message", "ev_seed", seed_text, score=0.9),
        _cand("user_message", "ev_new1", "NEW-1 allowed candidate", score=0.8),
        _cand("user_message", "ev_new2", "NEW-2 allowed candidate", score=0.7),
    ]
    eng_inline = cleanup(_engine(tmp_path, name="eq_inline.db"))
    eng_pref = cleanup(_engine(tmp_path, name="eq_pref.db"))
    _do_rebuild(eng_inline, msgs)
    _do_rebuild(eng_pref, msgs)
    inline_block = _inline(eng_inline, "q", cands)
    lines, _events = _finalize(eng_pref, _build(eng_pref, "q", cands))
    prefetch_block = RECALL_HEADER + "\n" + "\n".join(line for _, line in lines)
    assert inline_block == prefetch_block
    assert "ev_new1" in inline_block and "ev_new2" in inline_block
    assert "SEED-MESSAGE" not in inline_block


# --- D-T07 / AC-10-D07: a not-shown candidate is not suppressed later -------------------

def test_dt07_budget_lost_and_unapplied_not_recorded(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="budget.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    short = _cand("user_message", "ev_short", "short E1", score=1.0)
    long_ = _cand("user_message", "ev_long", "LONG-E2 " + "x" * 3000, score=0.9)
    saw._turn_recall_budget = lambda marks: 30
    block = _inline(eng, "q", [short, long_])
    assert "short E1" in block and "LONG-E2" not in block
    ledger = _ledger(eng)
    assert "ev_short" in ledger["event_ids"]
    assert "ev_long" not in ledger["event_ids"]          # lost to budget: not recorded
    saw._turn_recall_budget = lambda marks: 2000
    block2 = _inline(eng, "q", [short, long_])
    assert "LONG-E2" in block2 and "short E1" not in block2
    # a background build is NOT an injection: nothing is recorded until attach
    eng2 = cleanup(_engine(tmp_path, name="build.db"))
    _do_rebuild(eng2, [{"role": "user", "content": "current question"}])
    eng2.sawtooth._turn_recall_budget = lambda marks: 30
    lines, _events = _finalize(eng2, _build(eng2, "q", [short, long_]))
    assert [eid for eid, _ in lines] == ["ev_short"]
    assert _ledger(eng2)["event_ids"] == set()
    eng2.sawtooth._turn_recall_budget = lambda marks: 2000


# --- D-T08 / AC-10-D07: race between preparation and apply; publish re-check ------------

def test_dt08_publish_and_render_recheck_against_current_ledger(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="race.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    lines, _events = _finalize(eng, _build(eng, "q", [
        _cand("user_message", "ev1", "E1 appeared between prepare and apply", score=0.9),
        _cand("user_message", "ev2", "E2 must still be shown", score=0.8),
    ]))
    assert [eid for eid, _ in lines] == ["ev1", "ev2"]
    assert _ledger(eng)["event_ids"] == set()             # build recorded nothing
    # E1 already became visible in this cycle before the N+1 attach
    eng.store.append_cycle_context_events(PROFILE, SCOPE, eng.session_id, 0,
                                         event_ids=["ev1"], source="inline_recall")
    text = eng.sawtooth._render_attached_recall(_packet(lines), ["ev1", "ev2"], "")
    assert "E2 must still be shown" in text
    assert "E1 appeared" not in text
    assert "ev2" in _ledger(eng)["event_ids"]
    # the publish-time selection re-checks the CURRENT ledger over the whole pool
    eng2 = cleanup(_engine(tmp_path, name="publish_race.db"))
    _do_rebuild(eng2, [{"role": "user", "content": "current question"}])
    eng2.store.append_cycle_context_events(PROFILE, SCOPE, eng2.session_id, 0,
                                           event_ids=["ev1"], source="inline_recall")
    packet = _publish(eng2, _build(eng2, "q", [
        _cand("user_message", "ev1", "E1 appeared between prepare and apply", score=0.9),
        _cand("user_message", "ev2", "E2 must still be shown", score=0.8),
    ]))
    assert [r.event_id for r in packet.refs] == ["ev2"]
    assert [eid for eid, _ in packet.recall_lines] == ["ev2"]


# --- D-T09 / AC-10-D08: all duplicates -> empty recall, no crash / forced rebuild -------

def test_dt09_all_duplicates_empty_recall_is_normal(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="empty.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    cands = [_cand("user_message", "ev1", "E1-dup"), _cand("user_message", "ev2", "E2-dup", score=0.8)]
    assert "E1-dup" in _inline(eng, "q", cands)
    snap_before = copy.deepcopy(eng.sawtooth.cycle["snapshot"])
    assert _inline(eng, "q", cands) == ""
    assert eng.sawtooth.cycle["snapshot"] == snap_before
    assert eng.sawtooth.cycle["cycle_id"] == 0
    assert eng.sawtooth._deferred_rebuild is None
    # a new relevant candidate still lands (freed budget)
    block = _inline(eng, "q", cands + [_cand("user_message", "ev3", "E3-new", score=0.7)])
    assert "E3-new" in block and "E1-dup" not in block
    # prefetch: all duplicates -> the first render records them, the next
    # publish-time selection is empty, no crash
    eng2 = cleanup(_engine(tmp_path, name="empty_pref.db"))
    _do_rebuild(eng2, [{"role": "user", "content": "current question"}])
    lines, _events = _finalize(eng2, _build(eng2, "q", cands))
    eng2.sawtooth._render_attached_recall(_packet(lines), ["ev1", "ev2"], "")
    lines2, events2 = _finalize(eng2, _build(eng2, "q", cands))
    assert events2 == [] and lines2 == ()
    assert eng2.sawtooth._render_attached_recall(_packet(()), [], "") == ""
    assert eng2.sawtooth.cycle["cycle_id"] == 0


# --- D-T10 / AC-10-D10: conservative on incomplete matching ------------------------------

def test_dt10_no_exact_match_is_not_suppressed(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="conserv.db"))
    ctx_text = "PREFIX-SHARED " + "y" * 300 + " OLD-TAIL"
    _do_rebuild(eng, [{"role": "user", "content": ctx_text}])
    block = _inline(eng, "q", [
        _cand("user_message", "", "NO-ID brand new information"),
        _cand("user_message", "ev_changed", "PREFIX-SHARED " + "y" * 300 + " NEW-TAIL", score=0.8),
        _cand("user_message", "ev_new", "COMPLETELY-UNRELATED new info", score=0.7),
    ])
    assert "NO-ID brand new information" in block
    assert "NEW-TAIL" in block
    assert "COMPLETELY-UNRELATED" in block


# --- D-T11: partially shown event counts as present -------------------------------------

def test_dt11_partial_chunk_counts_as_present(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="partial.db", retrieved_min_partial_tokens=2))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    content = "PARTIAL-E1 " + " ".join(f"word{i}" for i in range(200))
    header = "[user_message id=ev_partial] "
    room = eng.prompt_builder.tokenizer(header) + 20
    saw._turn_recall_budget = lambda marks: room
    block = _inline(eng, "q", [_cand("user_message", "ev_partial", content)])
    assert "id=ev_partial]" in block
    assert len(block) < len(content)                       # only a slice was shown
    assert "ev_partial" in _ledger(eng)["event_ids"]
    saw._turn_recall_budget = lambda marks: 2000
    assert _inline(eng, "q", [_cand("user_message", "ev_partial", content)]) == ""


# --- D-T12: scheduled / failed rebuild does not clear ------------------------------------

def test_dt12_incomplete_or_deferred_rebuild_keeps_ledger(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="incomplete.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    _inline(eng, "q", [_cand("user_message", "ev1", "E1-covered-in-cycle")])
    before = _ledger(eng)
    assert "ev1" in before["event_ids"]
    # prepared retrieval only (background _defer_prefetch_rebuild path)
    _stub_gather(eng, [_cand("user_message", "ev2", "E2-prepared-only")])
    eng.sawtooth._defer_prefetch_rebuild("q", "watermark")
    eng._prepare_executor.submit(lambda: None).result(timeout=5)
    assert _ledger(eng) == before
    # a rebuild that fails before the durable save does not reset the ledger
    from weftctx_plugin.weftctx.prompt_builder import PromptBudgetExceeded
    with pytest.raises(PromptBudgetExceeded):
        _do_rebuild(eng, [{"role": "user", "content": "current question"}],
                    marks={"window": WINDOW, "high": 12000, "low": 8000, "hard": 1})
    assert eng.sawtooth.cycle["cycle_id"] == 0
    assert _ledger(eng) == before


# --- D-T13: dedup frees the recall budget (independent of future recall_max_tokens) ------

def test_dt13_dedup_frees_budget_for_new_candidates(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="budget_freed.db"))
    _do_rebuild(eng, [{"role": "user", "content": "current question"}])
    saw = eng.sawtooth
    big_dup = _cand("user_message", "ev_dup", "DUP-E1 " + "q " * 400, score=1.0)
    new = _cand("user_message", "ev_new", "NEW-E2 after dedup", score=0.1)
    assert "DUP-E1" in _inline(eng, "q", [big_dup])
    # small budget: without dedup the large duplicate would eat it all
    saw._turn_recall_budget = lambda marks: eng.prompt_builder.tokenizer(
        "[user_message id=ev_new] ") + 12
    block = _inline(eng, "q", [big_dup, new])
    assert "NEW-E2 after dedup" in block and "DUP-E1" not in block


# --- D-T14 / AC-10-D09: frozen prefix / mandatory messages untouched; real changes kept --

def test_dt14_prefix_unchanged_and_new_content_not_hidden(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="prefix.db"))
    old_short = "OLD-SHORT message"
    _do_rebuild(eng, [
        {"role": "user", "content": old_short},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "MANDATORY current turn question"},
    ])
    snap = copy.deepcopy(eng.sawtooth.cycle["snapshot"])
    overrides = copy.deepcopy(eng.sawtooth.overrides)
    prompt = [{"role": "user", "content": "MANDATORY current turn question"},
              {"role": "assistant", "content": "answer"}]
    prompt_before = copy.deepcopy(prompt)
    block = _inline(eng, "q", [
        _cand("user_message", "ev_dup", old_short, score=0.9),
        _cand("user_message", "ev_changed", old_short + " PLUS-NEW-IMPORTANT-INFO", score=0.8),
    ], prompt=prompt)
    assert "ev_dup" not in block
    assert eng.sawtooth.cycle["snapshot"] == snap
    assert eng.sawtooth.cycle["cycle_id"] == 0
    assert eng.sawtooth.overrides == overrides
    assert prompt == prompt_before
    # the changed/expanded message is NEW information -> not suppressed
    assert "PLUS-NEW-IMPORTANT-INFO" in block


# --- D-T15 / AC-10-D11: old cycle without ledger stays conservative, tail barrier kept --

def test_dt15_old_cycle_without_ledger_conservative_and_tail_kept(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, name="oldcycle.db", protected_tail_turns=1))
    protected_text = "PROTECTED-TAIL message"
    _do_rebuild(eng, [
        {"role": "user", "content": protected_text},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "current question"},
    ])
    # simulate a cycle accumulated BEFORE the ledger existed: no ledger rows
    conn = sqlite3.connect(eng.store.db_path)
    try:
        conn.execute("DELETE FROM cycle_context_events WHERE session_id=?",
                     (eng.session_id,))
        conn.commit()
    finally:
        conn.close()
    assert _ledger(eng)["active"] is False
    block = _inline(eng, "q", [
        _cand("user_message", "ev_prot", protected_text),
        _cand("user_message", "ev_allowed", "E_ALLOWED-new-information"),
    ], prompt=[{"role": "user", "content": protected_text}])
    assert "E_ALLOWED-new-information" in block
    assert "PROTECTED-TAIL" not in block
    assert _ledger(eng)["active"] is False              # old cycle: nothing recorded
    # the publish-side protected-tail barrier (DB64 window) still applies when
    # the ledger is absent -- and it excludes from the WHOLE pool before the
    # fill. fix3: both candidates are store events (the publish reads content
    # by id); the window (limit=protected_tail_turns=1) holds the NEWEST event:
    # ev_other is seeded OLD, ev_tail is the recent tail.
    seg = f"seg_{eng.session_id}_1"
    eng.store.add_event(eng.session_id, seg, "user_message",
                        "user", "E_OTHER visible", event_id="ev_other")
    eng.store.add_event(eng.session_id, seg, "user_message",
                        "user", "E_TAIL recent event", event_id="ev_tail")
    packet = _publish(eng, _build(eng, "q", [
        _cand("user_message", "ev_tail", "E_TAIL recent event"),
        _cand("user_message", "ev_other", "E_OTHER visible"),
    ]))
    assert [r.event_id for r in packet.refs] == ["ev_other"]