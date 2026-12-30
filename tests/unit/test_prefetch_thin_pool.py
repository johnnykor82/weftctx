"""BUGFIX prefetch-thin-pool (PLAN-PREFETCH-THIN-POOL-r3, AC-1..AC-5):
the fallback triggers (wide router pass / clean-query) in `_gather_retrieval`
measure the EFFECTIVE FRESH pool -- candidates minus the protected tail and,
when the P1 callers pass it, minus the active cycle ledger event IDs
(`fresh_ledger_ids`) -- independently of `skip_tail_dedup`. Visible
tail/ledger candidates must not make a thin fresh pool look thick and
suppress the refill; the returned pool and the publish filters are unchanged.

Synthetic fixtures only: no real model, gateway, conversation or live DB."""
import pytest

from weftctx_plugin.config import PluginConfig
from weftctx_plugin.weftctx.core import WeftCore
from weftctx_plugin.weftctx.prepare_attach import (
    PreparedPacket, SourceSnapshot, SourceMode, TurnContext,
)
from weftctx_plugin.weftctx.router import RetrievalCandidate

WINDOW = 20000
MARKS = {"window": WINDOW, "high": 12000, "low": 8000, "hard": 17000}
T = 1_700_000_000.0
PROFILE, SCOPE = "hermes", "native"
CYCLE_ID = 7

# Engine budget 1000 tokens (set in _engine): retrieved budget estimate
# = 1000 * 0.30 = 300; thin threshold = int(300 * 0.2) = 60 fresh tokens;
# still-thin threshold = int(300 * 0.5) = 150 fresh tokens. The tokenizer is
# stubbed to len//4, so content sizes are exact.
THIN = 60
STILL = 150
OLD_TS = "2026-12-28 10:00:00"


def _engine(tmp_path, name="thin.db", session="sess1", budget=1000, **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    values = {
        "assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
        "llm_enrichment_enabled": False, "reranker_enabled": False,
        "assembly_token_calibration": False, "protected_tail_turns": 3,
        "recall_dedup_same_text": False, "context_prepare_mode_text": "inline",
        "assembly_context_window_tokens": WINDOW,
        "assembly_high_watermark_tokens": MARKS["high"],
        "assembly_low_watermark_tokens": MARKS["low"],
        "assembly_hard_max_tokens": MARKS["hard"],
        "bootstrap_probe_enabled": False,       # keep the call counters clean
        "router_min_candidates": 0,             # isolate the token reason
        # legacy fallback/anchor baseline pinned explicitly: the built-in
        # defaults are the production setup (fallbacks off, anchor on) since 0.9.0
        "fallback_wide_segment_enabled": True,
        "fallback_clean_query_enabled": True,
        "fallback_thin_pool_ratio": 0.2,
        "fallback_still_thin_ratio": 0.5,
        "query_anchor_user_messages": 0,
        "query_user_weight": 0.0,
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
    eng._budget_tokens = budget
    eng.prompt_builder.tokenizer = lambda text: len(text) // 4
    return eng


@pytest.fixture
def cleanup():
    engines = []

    def add(eng):
        engines.append(eng)
        return eng

    yield add
    for eng in engines:
        for attr in ("_embed_executor", "_enrichment_executor", "_prepare_executor"):
            ex = getattr(eng, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


# --- helpers ----------------------------------------------------------------------

class _RouterResult:
    def __init__(self, cands):
        self.candidates_selected = list(cands)


def _cand(eid, chars=16, score=0.9, etype="user_message", ts=OLD_TS):
    return RetrievalCandidate(event_id=eid, score=score, content="x" * chars,
                              type=etype, timestamp=ts)


def _stub_router(eng, primary, wide=(), clean=()):
    """Scripted router with call counters. The wide pass is the SECOND router
    run (segment_id='all'); the clean-query fallback is a THIRD router run
    with anchor_only=True (the normal pipeline, never a direct indexer
    search -- the stubbed search counts any such call and must stay 0)."""
    calls = {"router": 0, "search": 0, "clean": 0, "segments": []}

    def run(inp):
        calls["router"] += 1
        calls["segments"].append(inp.segment_id)
        if getattr(inp, "anchor_only", False):
            calls["clean"] += 1
            return _RouterResult(clean)
        return _RouterResult(primary if calls["router"] == 1 else wide)

    def search(*_a, **_k):
        calls["search"] += 1
        return []

    eng.context_router.run = run
    eng.context_router.indexer.search = search
    return calls


def _seed_events(eng, cands):
    """Store rows for the candidates (the publish lazy-read needs them)."""
    sid = eng.session_id
    for c in cands:
        eng.store.add_event(sid, f"seg_{sid}_1", c.type, "user",
                            c.content or "", event_id=c.event_id,
                            timestamp=c.timestamp)


def _seed_filler_tail(eng):
    """Three NEWER non-candidate events: `get_recent_events(limit=3)` then
    returns the fillers, keeping the candidates out of the protected tail."""
    for i in range(3):
        eng.store.add_event(eng.session_id, f"seg_{eng.session_id}_1",
                            "user_message", "user", f"tail {i} " + "y" * 200,
                            event_id=f"tail{i}", timestamp=f"2026-12-30 09:00:0{i}")


def _set_cycle(eng, cycle_id=CYCLE_ID, session=None):
    eng.sawtooth.cycle = {
        "cycle_id": cycle_id,
        "session_id": session if session is not None else eng.session_id,
        "snapshot": {"anchor_key": "anchor", "p1": None},
        "progress": {},
    }


def _set_ledger(eng, event_ids, cycle_id=CYCLE_ID):
    eng.store.replace_cycle_context_events(
        PROFILE, SCOPE, eng.session_id, cycle_id,
        event_ids=event_ids, source="test")




def _spec_pool(eng, query="q", skip_tail_dedup=True):
    built = eng._run_recall_build(query, skip_tail_dedup=skip_tail_dedup)
    assert built is not None
    return built[0]


class _Gate:
    def __init__(self):
        self.calls = []

    def mark_prepared(self, ordinal, fingerprint, uid=None):
        self.calls.append((ordinal, uid))
        return True


def _turn_context(eng):
    return TurnContext(profile_id=PROFILE, host_scope=SCOPE, session_id=eng.session_id,
                       durable_uid="u1", predecessor_uid=None, admission_ordinal=1,
                       source_mode=SourceMode.EXPLICIT_TEXT, cycle_id=CYCLE_ID,
                       anchor_key="anchor", prefix_keys=(), model="m", route="r",
                       acl_revision=0, forget_revision=0,
                       watermark_high=MARKS["high"], watermark_low=MARKS["low"],
                       hard_max=MARKS["hard"], turn_id="t1")


# --- AC-1: repro ce5c -- visible/tail-dominated pool, thin fresh -> wide runs -----

def test_ce5c_repro_speculative_thin_fresh_triggers_wide_and_publish(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng)
    # the protected tail candidates carry the NEWEST timestamps -> they are
    # exactly the get_recent_events(limit=3) window
    protected = [_cand(p, chars=400, score=0.95, ts=f"2026-12-29 09:00:0{i}")
                 for i, p in enumerate(["p1", "p2", "p3"])]
    ledger_ids = [f"l{i}" for i in range(37)]
    fresh = [_cand("f1"), _cand("f2")]          # 4 tokens each -> 8 fresh tokens
    wide_c = [_cand(f"w{i}", chars=400, score=0.8) for i in range(5)]
    primary = protected + [_cand(eid, score=0.9) for eid in ledger_ids] + fresh
    _seed_events(eng, primary + wide_c)
    _set_ledger(eng, ledger_ids)
    calls = _stub_router(eng, primary, wide=wide_c)

    # The OLD evaluation (full pool) would see 42 * 100 = 4200 tokens --
    # thick, no fallback. The fresh evaluation sees 8 tokens -> wide runs.
    assert len(primary) * 100 >= THIN

    pool = _spec_pool(eng)
    assert calls["router"] == 2 and calls["segments"] == ["seg_unbound", "all"]
    assert calls["search"] == 0                  # fresh after wide is thick enough
    pool_ids = {eid for eid, _s, _t, _n in pool}
    assert {"f1", "f2", "w0", "w1", "w2", "w3", "w4"} <= pool_ids
    assert {"p1", "p2", "p3"} <= pool_ids        # skip_tail_dedup keeps the tail
    assert set(ledger_ids) <= pool_ids           # the returned pool is UNFILTERED

    # The publish selects the fresh candidates; the ledger and the DB64 tail
    # stay filtered, and NOTHING new is retrieved after the CAS.
    before = dict(calls, segments=list(calls["segments"]))
    ok = eng._publish_prepared(_Gate(), _turn_context(eng), "q", pool,
                               eng._prepare_generation)
    assert ok
    packet = eng._prepared_packet
    assert {r.event_id for r in packet.refs} == {"f1", "f2", "w0", "w1", "w2", "w3", "w4"}
    assert calls == before                        # no new retrieval after publish


# --- AC-3: thick fresh pool -> zero extra router/indexer calls --------------------

@pytest.mark.parametrize("skip_tail_dedup", [True, False])
def test_thick_fresh_zero_extra_calls(cleanup, tmp_path, skip_tail_dedup):
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng)
    thick = [_cand(f"f{i}", chars=400) for i in range(2)]   # 200 fresh tokens
    _seed_events(eng, thick)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, thick)
    _spec_pool(eng, skip_tail_dedup=skip_tail_dedup)
    assert calls == {"router": 1, "clean": 0, "search": 0, "segments": ["seg_unbound"]}


# --- threshold boundaries: fresh tokens -1 / == / +1 (strict <) -------------------

@pytest.mark.parametrize("chars,triggered", [(236, True), (240, False), (244, False)])
def test_fresh_tokens_threshold_is_strict_less(cleanup, tmp_path, chars, triggered):
    eng = cleanup(_engine(tmp_path, fallback_clean_query_enabled=False))
    one = [_cand("f1", chars=chars)]
    assert chars // 4 in (THIN - 1, THIN, THIN + 1)      # 59 / 60 / 61
    _seed_events(eng, one)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, one)
    _spec_pool(eng)
    assert (calls["router"] == 2) is triggered
    assert calls["search"] == 0


# --- threshold boundaries: min_candidates -1 / == / +1 (token reason off) ---------

@pytest.mark.parametrize("n,triggered", [(2, True), (3, False), (4, False)])
def test_min_candidates_boundary_strict_less(cleanup, tmp_path, n, triggered):
    eng = cleanup(_engine(tmp_path, router_min_candidates=3,
                          retrieved_budget_ratio=0.0,     # disable the token reason
                          fallback_clean_query_enabled=False))
    cands = [_cand(f"f{i}", chars=400) for i in range(n)]
    _seed_events(eng, cands)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, cands)
    _spec_pool(eng)
    assert (calls["router"] == 2) is triggered


# --- wide disabled / segment=all ---------------------------------------------------

def test_wide_disabled_means_single_router_pass(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, fallback_wide_segment_enabled=False,
                          fallback_clean_query_enabled=False))
    _seed_events(eng, [_cand("f1")])
    _seed_filler_tail(eng)
    calls = _stub_router(eng, [_cand("f1")])
    _spec_pool(eng)
    assert calls == {"router": 1, "clean": 0, "search": 0, "segments": ["seg_unbound"]}


def test_segment_all_skips_wide_pass(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, fallback_clean_query_enabled=False))
    eng.current_segment_id = "all"
    _seed_events(eng, [_cand("f1")])
    _seed_filler_tail(eng)
    calls = _stub_router(eng, [_cand("f1")])
    _spec_pool(eng)
    assert calls == {"router": 1, "clean": 0, "search": 0, "segments": ["all"]}


# --- clean-query runs only while fresh is still thin ------------------------------

def test_clean_query_skipped_when_fresh_already_thick(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    primary = [_cand("f1", chars=800)]           # 200 tokens: thick
    _seed_events(eng, primary)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, primary)
    _spec_pool(eng)
    assert calls["router"] == 1 and calls["clean"] == 0 and calls["search"] == 0


def test_clean_query_skipped_when_wide_makes_fresh_thick(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    small = [_cand("f1", chars=160)]             # 40 tokens < THIN
    lift = [_cand(f"w{i}", chars=400, score=0.8) for i in range(2)]
    _seed_events(eng, small + lift)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, small, wide=lift)
    _spec_pool(eng)
    assert calls["router"] == 2 and calls["clean"] == 0 and calls["search"] == 0


def test_clean_query_runs_when_fresh_still_thin_after_wide(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    small = [_cand("f1", chars=160)]             # 40 tokens < THIN
    _seed_events(eng, small + [_cand("c1", chars=200), _cand("c2", chars=200)])
    _seed_filler_tail(eng)
    calls = _stub_router(eng, small, wide=(),
                          clean=[_cand("c1", chars=200), _cand("c2", chars=200)])
    pool = _spec_pool(eng)
    # primary + wide + one anchor_only clean pass; never a direct search
    assert calls["router"] == 3 and calls["clean"] == 1 and calls["search"] == 0
    assert {"c1", "c2"} <= {eid for eid, _s, _t, _n in pool}


def test_clean_query_disabled(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, fallback_clean_query_enabled=False))
    small = [_cand("f1", chars=160)]
    _seed_events(eng, small)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, small)
    _spec_pool(eng)
    assert calls["router"] == 2 and calls["clean"] == 0 and calls["search"] == 0


def test_clean_query_without_wide_when_wide_disabled(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, fallback_wide_segment_enabled=False))
    small = [_cand("f1", chars=160)]             # 40 < STILL -> clean-query
    _seed_events(eng, small + [_cand("c1", chars=200)])
    _seed_filler_tail(eng)
    calls = _stub_router(eng, small, clean=[_cand("c1", chars=200)])
    _spec_pool(eng)
    assert calls["router"] == 2 and calls["clean"] == 1 and calls["search"] == 0


# --- threshold boundary: still_thin fresh tokens 149/150/151 AFTER the wide pass ---

@pytest.mark.parametrize("wide_chars,clean_called", [(436, True), (440, False), (444, False)])
def test_still_thin_threshold_after_wide_is_strict_less(cleanup, tmp_path,
                                                        wide_chars, clean_called):
    eng = cleanup(_engine(tmp_path))
    small = [_cand("f1", chars=160)]             # 40 fresh tokens < THIN -> wide
    # the wide pass lifts fresh to 40 + wide_chars//4 = 149 / 150 / 151;
    # STILL = 150 -> the clean-query runs ONLY at 149 (strict <)
    assert 40 + wide_chars // 4 in (STILL - 1, STILL, STILL + 1)
    lift = [_cand("w1", chars=wide_chars, score=0.8)]
    _seed_events(eng, small + lift)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, small, wide=lift, clean=[_cand("c1")])
    _spec_pool(eng)
    # primary + wide, plus the clean pass ONLY at 149 -- never more
    assert calls["router"] == (3 if clean_called else 2)
    assert (calls["clean"] == 1) is clean_called
    assert calls["search"] == 0


# --- call caps: at most one wide + one clean-query per gather ---------------------

def test_at_most_one_wide_and_one_clean_per_gather(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    small = [_cand("f1", chars=160)]
    _seed_events(eng, small)
    _seed_filler_tail(eng)
    # the wide pass returns only protected-tail ids (already in seen_ids)
    # -> no additions; the clean pass returns nothing
    calls = _stub_router(eng, small, wide=[_cand("tail0", chars=400, score=0.99)])
    _spec_pool(eng)
    assert calls["router"] == 3 and calls["clean"] == 1   # never more
    assert calls["search"] == 0


# --- AC-2: inline vs prefetch make the SAME fallback decision ---------------------

@pytest.mark.parametrize("mode", ["inline", "prefetch"])
def test_inline_prefetch_fallback_decision_symmetry(cleanup, tmp_path, mode):
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng)
    protected = [_cand(p, score=0.95, ts=f"2026-12-29 09:00:0{i}")
                 for i, p in enumerate(["p1", "p2", "p3"])]
    ledger_ids = [f"l{i}" for i in range(5)]
    primary = (protected
               + [_cand(eid, score=0.9) for eid in ledger_ids]
               + [_cand("f1"), _cand("f2")])
    _seed_events(eng, primary)
    _set_ledger(eng, ledger_ids)
    calls = _stub_router(eng, primary,
                          wide=[_cand(f"w{i}", chars=160, score=0.8) for i in range(3)],
                          clean=[_cand("c1", chars=200), _cand("c2", chars=200)])
    _seed_events(eng, [_cand(f"w{i}", chars=160, score=0.8) for i in range(3)]
                + [_cand("c1", chars=200), _cand("c2", chars=200)])

    if mode == "inline":
        eng.sawtooth._turn_recall([], "q", dict(MARKS), T)
    else:
        _spec_pool(eng)
    # fresh = 8 tokens -> wide; still < STILL after wide -> clean-query once
    assert calls["router"] == 3 and calls["clean"] == 1 and calls["search"] == 0


def test_inline_and_publish_select_same_fresh_ids(cleanup, tmp_path):
    """Controlled fixture: identical visibility, no conflicting duplicates --
    the inline selection and the publish selection keep the SAME fresh ids."""
    def run(mode, name):
        # fallbacks off: the decision is trivially equal; the fixture compares
        # the SELECTIONS, not the triggers
        eng = cleanup(_engine(tmp_path, name=name,
                              fallback_wide_segment_enabled=False,
                              fallback_clean_query_enabled=False))
        _set_cycle(eng)
        ledger_ids = ["l1", "l2", "l3"]
        cands = ([_cand(eid, score=0.9) for eid in ledger_ids]
                 + [_cand("f1", chars=400, score=0.85), _cand("f2", chars=400, score=0.8)])
        _seed_events(eng, cands)
        _seed_filler_tail(eng)
        _set_ledger(eng, ledger_ids)
        _stub_router(eng, cands)
        if mode == "inline":
            _text, lines, _events = eng.sawtooth._recall_operation(
                "q", [], dict(MARKS), T)
            return {eid for eid, _line in lines}
        pool = _spec_pool(eng)
        recent = {ev["id"] for ev in eng.store.get_recent_events(eng.session_id, 3)}
        sel_lines, _ev, _stop = eng.sawtooth._recall_finalize(pool, exclude_ids=recent)
        return {eid for eid, _line in sel_lines}

    inline_ids = run("inline", "sym-i.db")
    publish_ids = run("prefetch", "sym-p.db")
    assert inline_ids == publish_ids == {"f1", "f2"}


def test_same_text_conflict_boundary_protected_id_wins(cleanup, tmp_path):
    """Boundary (pinned, NOT an equality promise): two identical texts, one id
    in the protected tail -- same-text dedup keeps the newest copy, so the
    protected id survives and the fresh twin is dropped."""
    eng = cleanup(_engine(tmp_path, recall_dedup_same_text=True,
                          fallback_wide_segment_enabled=False,
                          fallback_clean_query_enabled=False))
    a = _cand("a1", chars=40, score=0.9, ts="2026-12-29 10:00:00")   # newest
    b = _cand("b1", chars=40, score=0.9, ts=OLD_TS)
    b.content = a.content
    _seed_events(eng, [a, b])
    # two fillers newer than a1 -> the tail window is {tail0, tail1, a1}
    for i in range(2):
        eng.store.add_event(eng.session_id, "seg_sess1_1", "user_message", "user",
                            f"tail {i} " + "y" * 200, event_id=f"tail{i}",
                            timestamp=f"2026-12-30 09:00:0{i}")
    _stub_router(eng, [a, b])
    _rr, deduped, protected_ids = eng._gather_retrieval(
        "q", skip_tail_dedup=True, fresh_ledger_ids=set())
    assert "a1" in protected_ids and "b1" not in protected_ids
    assert [c.event_id for c in deduped] == ["a1"]   # the fresh twin was deduped


# --- ledger hint: active / inactive / error / changed cycle / cold ----------------

def test_fresh_hint_active_ledger(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng)
    _set_ledger(eng, ["l1", "l2"])
    assert eng.sawtooth._fresh_hint_event_ids() == {"l1", "l2"}


def test_fresh_hint_cold_and_identity_mismatch(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    assert eng.sawtooth._fresh_hint_event_ids() == set()   # cold: no cycle
    _set_cycle(eng, session="other-session")
    assert eng.sawtooth._fresh_hint_event_ids() == set()   # session mismatch
    _set_cycle(eng)
    assert eng.sawtooth._fresh_hint_event_ids() == set()   # no ledger rows


def test_fresh_hint_new_cycle_old_ledger_is_empty(cleanup, tmp_path):
    """Dot FIX-1 (static case): the current cycle advanced in the SAME
    session -- the hint reads the NEW cycle's ledger (no rows) and must NOT
    leak the old cycle's ledger ids."""
    eng = cleanup(_engine(tmp_path))
    _set_ledger(eng, ["l1", "l2"], cycle_id=7)
    _set_cycle(eng, cycle_id=8)
    assert eng.sawtooth._fresh_hint_event_ids() == set()


def test_fresh_hint_cycle_changes_mid_read_is_conservative(cleanup, tmp_path, monkeypatch):
    """Dot FIX-1 blocker 1 (race): a foreground rebuild advances `self.cycle`
    (same session) WHILE the hint's loader read is in flight -- the loader
    returns the pinned (old) cycle's rows, but the post-read identity check
    must invalidate the snapshot: empty hint, protected-only decision."""
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng, cycle_id=7)
    _set_ledger(eng, ["l1", "l2"], cycle_id=7)
    orig_loader = eng.store.load_cycle_context_events

    def loader_then_cycle_swap(*args, **kwargs):
        row = orig_loader(*args, **kwargs)        # the OLD cycle's rows
        _set_cycle(eng, cycle_id=8)               # rebuild advanced the cycle
        return row

    monkeypatch.setattr(eng.store, "load_cycle_context_events", loader_then_cycle_swap)
    assert eng.sawtooth._fresh_hint_event_ids() == set()
    # and the gather decision with the invalidated hint is protected-only:
    # a ledger-dominated pool is evaluated WITHOUT the stale ledger ids
    pool = [_cand("l1", chars=800), _cand("f1", chars=16)]
    _seed_events(eng, pool)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, pool)
    _rr, _d, _p = eng._gather_retrieval("q", skip_tail_dedup=True,
                                        fresh_ledger_ids=eng.sawtooth._fresh_hint_event_ids())
    assert calls["router"] == 1                   # pool 204 tokens: thick, no wide


def test_fresh_hint_read_error_is_conservative(cleanup, tmp_path, monkeypatch):
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng)
    _set_ledger(eng, ["l1"])

    def boom(*_a, **_k):
        raise RuntimeError("db down")

    monkeypatch.setattr(eng.store, "load_cycle_context_events", boom)
    assert eng.sawtooth._fresh_hint_event_ids() == set()


def test_hint_excludes_ledger_ids_from_fresh_evaluation(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path, fallback_clean_query_enabled=False))
    pool = [_cand("l1", chars=800, score=0.9), _cand("f1", chars=16)]
    _seed_events(eng, pool)
    _seed_filler_tail(eng)
    calls = _stub_router(eng, pool)
    # no hint: the evaluated pool is 204 tokens (thick) -> no wide
    eng._gather_retrieval("q", skip_tail_dedup=True)
    assert calls["router"] == 1
    # hint: l1 excluded -> fresh 4 tokens -> wide triggers
    eng._gather_retrieval("q", skip_tail_dedup=True, fresh_ledger_ids={"l1"})
    assert calls["segments"] == ["seg_unbound", "seg_unbound", "all"]


# --- hint passing from the P1 callers ----------------------------------------------

def test_recall_build_passes_ledger_hint(cleanup, tmp_path):
    eng = cleanup(_engine(tmp_path))
    _set_cycle(eng)
    _set_ledger(eng, ["l1", "l2"])
    _stub_router(eng, [])
    recorded = []
    orig = eng._gather_retrieval

    def spy(msg, **kw):
        recorded.append(kw.get("fresh_ledger_ids"))
        return orig(msg, **kw)

    eng._gather_retrieval = spy
    _spec_pool(eng, skip_tail_dedup=True)
    _spec_pool(eng, skip_tail_dedup=False)
    assert recorded == [{"l1", "l2"}, {"l1", "l2"}]


def test_legacy_gather_without_hint_ignores_ledger(cleanup, tmp_path):
    """The legacy compress caller passes NO hint: an active ledger covering the
    whole pool does NOT thin its evaluation (unchanged behavior)."""
    eng = cleanup(_engine(tmp_path, fallback_clean_query_enabled=False))
    _set_cycle(eng)
    ledger_ids = [f"l{i}" for i in range(20)]
    pool = [_cand(eid, chars=40) for eid in ledger_ids]   # 20 * 10 = 200 tokens
    _seed_events(eng, pool)
    _seed_filler_tail(eng)
    _set_ledger(eng, ledger_ids)
    calls = _stub_router(eng, pool)
    # legacy call (no hint): pool is thick (200 >= THIN) -> no wide
    eng._gather_retrieval("q")
    assert calls["router"] == 1 and calls["search"] == 0
    # P1 call (hint): fresh = 0 -> wide triggers
    calls.update(router=0, search=0)
    calls["segments"].clear()
    eng._gather_retrieval("q", skip_tail_dedup=True,
                          fresh_ledger_ids=set(ledger_ids))
    assert calls["router"] == 2 and calls["segments"][-1] == "all"


# --- diagnostics -------------------------------------------------------------------

def test_pool_diagnostics_logged(cleanup, tmp_path, caplog):
    import logging
    eng = cleanup(_engine(tmp_path, fallback_clean_query_enabled=False))
    _set_cycle(eng)
    ledger_ids = ["l1"]
    primary = [_cand("l1", chars=800), _cand("f1", chars=16)]
    _seed_events(eng, primary)
    _seed_filler_tail(eng)
    _set_ledger(eng, ledger_ids)
    _stub_router(eng, primary)
    with caplog.at_level(logging.INFO, logger="weftctx_plugin.weftctx.core"):
        eng._gather_retrieval("q", skip_tail_dedup=True,
                              fresh_ledger_ids=set(ledger_ids))
    text = caplog.text
    assert "candidate_refs_total=2" in text
    # initial / post-wide / post-clean are separate, unambiguous columns
    # (Dot FIX-1): '-' marks a stage that did not run (clean-query off here)
    assert "fresh_refs=1, fresh_tokens=4," in text
    assert "fresh_refs_post_wide=1" in text
    assert "fresh_tokens_post_wide=4" in text
    assert "fresh_refs_post_clean=-" in text
    assert "fresh_tokens_post_clean=-" in text
    assert "fallback_wide_triggered=True" in text
    assert "fallback_clean_query_triggered=False" in text