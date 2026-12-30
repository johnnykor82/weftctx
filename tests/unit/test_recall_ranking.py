"""Ranking of found memory: relevance gate, recency by rank, same-text dedup, reranker pool."""
import pytest

from weftctx_plugin import router as R


def _cand(eid, score=0.5, ts="2026-11-01T00:00:00", content=None, sim=0.5, recency=0.0, type_weight=0.6):
    return R.RetrievalCandidate(
        event_id=eid, score=score, content=content if content is not None else f"text {eid}",
        type="tool_output", timestamp=ts, similarity=sim, recency=recency, type_weight=type_weight,
        weights=dict(R.MODE_WEIGHTS["general"]))


def _router(**config):
    router = object.__new__(R.ContextRouter)
    router.config = dict(config)
    return router


# --- recency by rank -----------------------------------------------------------------

def _items(n, step_seconds):
    import datetime as dt
    t0 = dt.datetime(2026, 1, 1)
    return [(f"e{i:04d}", (t0 + dt.timedelta(seconds=i * step_seconds)).isoformat()) for i in range(n)]


def test_rank_recency_has_plateau_mid_and_floor():
    n = 1001
    rec = R.rank_recency_scores(_items(n, 60), plateau=0.05, mid=0.25, floor=0.05)
    newest_first = [f"e{i:04d}" for i in range(n - 1, -1, -1)]
    assert all(rec[e] == 1.0 for e in newest_first[:50])
    assert rec[newest_first[500]] == pytest.approx(0.25, abs=0.01)
    assert rec[newest_first[-1]] >= 0.05
    values = [rec[e] for e in newest_first]
    assert values == sorted(values, reverse=True)


def test_rank_recency_ignores_clock_gaps():
    """A month-long pause must not age anything: only the order matters."""
    dense = R.rank_recency_scores(_items(200, 60))
    sparse = R.rank_recency_scores(_items(200, 30 * 86400))
    assert dense == sparse


def test_power_shape_keeps_a_heavier_tail_than_exp():
    exp = R.rank_recency_scores(_items(1000, 60), shape="exp", floor=0.0)
    power = R.rank_recency_scores(_items(1000, 60), shape="power", floor=0.0)
    oldest = "e0000"
    assert power[oldest] > exp[oldest]


# --- relevance gate ------------------------------------------------------------------

def test_gate_off_keeps_everything():
    # 0.9.0: the built-in default is the production threshold (0.6); the gate-off
    # case is now an explicit 0.
    raw = [{"event_id": str(i), "similarity": i / 10} for i in range(10)]
    assert _router(relevance_min_similarity=0.0)._relevance_gate(raw) == raw


def test_gate_keeps_threshold_and_min_pool():
    raw = [{"event_id": str(i), "similarity": i / 100} for i in range(100)]
    kept = _router(relevance_min_similarity=0.9, relevance_min_pool=20)._relevance_gate(raw)
    assert len(kept) == 20  # only 10 pass the threshold, the floor keeps the best 20
    kept = _router(relevance_min_similarity=0.5, relevance_min_pool=20)._relevance_gate(raw)
    assert {r["event_id"] for r in kept} == {str(i) for i in range(50, 100)}


# --- combining relevance and recency -------------------------------------------------

def test_product_lets_old_exact_match_beat_fresh_off_topic():
    router = _router(score_combine="product", score_product_base=0.5)
    old_exact = _cand("old", sim=0.9, recency=0.05)
    fresh_off = _cand("fresh", sim=0.2, recency=1.0)
    assert router._combine(old_exact, old_exact.similarity) > router._combine(fresh_off, fresh_off.similarity)


def test_recency_weight_override_moves_weight_from_similarity():
    w = _router(score_recency_weight=0.1)._weights("general")
    base = R.MODE_WEIGHTS["general"]
    assert w["recency"] == pytest.approx(0.1)
    assert w["similarity"] + w["recency"] == pytest.approx(base["similarity"] + base["recency"])
    assert _router()._weights("general") == base


# --- same-text dedup -----------------------------------------------------------------

def test_dedup_keeps_newest_copy_with_best_score():
    a = _cand("a", score=0.9, ts="2026-11-01T00:00:00", content="[Thu 2026-11-12 19:32:07 MSK] same  text proc_abc123")
    b = _cand("b", score=0.4, ts="2026-11-05T00:00:00", content="[Fri 2026-11-13 08:00:00 MSK] same text proc_ffff00")
    c = _cand("c", score=0.7, content="other")
    out = R.dedup_same_text([a, b, c])
    assert [x.event_id for x in out] == ["b", "c"]
    assert out[0].score == 0.9


def test_different_edits_of_one_file_are_not_duplicates():
    a = _cand("a", content='{"diff": "--- a/spec.md\\n+one"}')
    b = _cand("b", content='{"diff": "--- a/spec.md\\n+two"}')
    assert len(R.dedup_same_text([a, b])) == 2


# --- reranker ------------------------------------------------------------------------

class _Resp:
    def __init__(self, scores):
        self.scores = scores

    def raise_for_status(self):
        pass

    def json(self):
        return {"results": [{"index": i, "relevance_score": s} for i, s in enumerate(self.scores)]}


def _rerank_router(**config):
    return _router(reranker_enabled=True, reranker_endpoint="http://example.test/rerank", **config)


def test_rerank_pool_limit_sends_only_best_and_keeps_rest_below(monkeypatch):
    sent = []
    monkeypatch.setattr(R.requests, "post", lambda url, **kw: sent.append(kw) or _Resp([1.0, 3.0, 2.0]))
    router = _rerank_router(reranker_max_docs=3, reranker_replaces_score=False)
    cands = [_cand(f"c{i}", score=1.0 - i / 10, recency=1.0) for i in range(6)]
    out = router._rerank("q", cands)
    assert len(sent[0]["json"]["documents"]) == 3
    assert [c.event_id for c in out[:3]] == ["c1", "c2", "c0"]
    assert {c.event_id for c in out[3:]} == {"c3", "c4", "c5"}
    assert min(c.score for c in out[:3]) > max(c.score for c in out[3:])


def test_rerank_keeps_recency_when_not_replacing(monkeypatch):
    monkeypatch.setattr(R.requests, "post", lambda url, **kw: _Resp([1.0, 1.0]))
    router = _rerank_router(reranker_replaces_score=False)
    fresh, old = _cand("fresh", recency=1.0), _cand("old", recency=0.0)
    out = router._rerank("q", [old, fresh])
    assert [c.event_id for c in out] == ["fresh", "old"]


def test_rerank_legacy_replaces_score(monkeypatch):
    # Inside 0..1 the score is the reranker's own (§22.1 normalises only logits).
    monkeypatch.setattr(R.requests, "post", lambda url, **kw: _Resp([0.9, 0.2]))
    out = _rerank_router(reranker_replaces_score=True)._rerank("q", [_cand("a"), _cand("b")])
    assert [(c.event_id, c.score) for c in out] == [("a", 0.9), ("b", 0.2)]


def test_rerank_failure_returns_all_candidates(monkeypatch):
    def boom(url, **kw):
        raise TimeoutError("slow")
    monkeypatch.setattr(R.requests, "post", boom)
    cands = [_cand(f"c{i}") for i in range(5)]
    out = _rerank_router(reranker_max_docs=2)._rerank("q", cands)
    assert [c.event_id for c in out] == [c.event_id for c in cands]


def test_rerank_per_request_budget_caps_total_wait(monkeypatch):
    timeouts = []
    clock = [0.0]

    def slow(url, **kw):
        timeouts.append(kw["timeout"])
        clock[0] += kw["timeout"][1]    # the request waits its whole read timeout
        raise TimeoutError("slow")
    monkeypatch.setattr(R.requests, "post", slow)
    monkeypatch.setattr(R.time, "monotonic", lambda: clock[0])
    router = _rerank_router(reranker_timeout_seconds=45, reranker_turn_budget_seconds=60)
    router.begin_turn()
    cands = [_cand("a"), _cand("b")]
    router._rerank("q", cands)      # waits the full 45 s
    router._rerank("q", cands)      # only 15 s of the budget left
    router._rerank("q", cands)      # budget spent: skipped without a request
    assert timeouts == [(3.0, 45), (3.0, 15)]
    router.begin_turn()
    router._rerank("q", cands)
    assert timeouts[-1] == (3.0, 45)
