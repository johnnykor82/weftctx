"""Query anchor + weighted embeddings + clean-query pipeline rework
(DRAFT-QUERY-ANCHOR-EMBEDDING-WEIGHT, AC-Q1..AC-Q6).

Covers: config keys and validation, the user-anchor builder (last N user
messages, truncation, dedup, [RETRIEVED CONTEXT] stripping), the legacy
w=0/N=0 path (unchanged combined query), the weighted-vector mix (numerical),
the reranker text per mode, and the clean-query fallback going through the
normal router pipeline (gate + reranker, no direct indexer.search).

Synthetic fixtures only: no real model, gateway or live DB."""
import logging

import pytest

from weftctx_plugin.config import DEFAULT_CONFIG, PluginConfig, flatten_yaml
from weftctx_plugin.weftctx import router as R
from weftctx_plugin.weftctx.core import WeftCore


# --- config ----------------------------------------------------------------------

def test_query_anchor_defaults_are_legacy():
    assert DEFAULT_CONFIG["query_anchor_user_messages"] == 0
    assert DEFAULT_CONFIG["query_user_weight"] == 0.0


@pytest.mark.parametrize("bad", [True, False, -1, "abc", 2.5, None])
def test_invalid_anchor_messages_falls_back_to_default(bad, caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"query_anchor_user_messages": bad})
    assert cfg.get("query_anchor_user_messages") == 0
    assert any("query_anchor_user_messages" in r.message for r in caplog.records)


@pytest.mark.parametrize("bad", [True, False, "abc", 1.5, -0.1, float("nan")])
def test_invalid_user_weight_falls_back_to_default(bad, caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"query_user_weight": bad})
    assert cfg.get("query_user_weight") == 0.0
    assert any("query_user_weight" in r.message for r in caplog.records)


def test_valid_query_anchor_values_are_kept():
    cfg = PluginConfig({"query_anchor_user_messages": 3, "query_user_weight": 0.7})
    assert cfg.get("query_anchor_user_messages") == 3
    assert cfg.get("query_user_weight") == pytest.approx(0.7)
    assert PluginConfig({"query_user_weight": 1.0}).get("query_user_weight") == 1.0


def test_grouped_yaml_paths_map_to_registry_keys():
    flat = flatten_yaml({"retrieval": {"query_anchor_user_messages": 3,
                                       "query_user_weight": 0.7}})
    assert flat["query_anchor_user_messages"] == 3
    assert flat["query_user_weight"] == 0.7


# --- router harness ----------------------------------------------------------------

class _FakeIndexer:
    """Records every search/embed call; returns `results` rows, else nothing."""

    def __init__(self, embeddings=None, results=None):
        self.text_searches = []      # (query_text, segment_id)
        self.vector_searches = []    # (vector, segment_id)
        self.embed_batches = []      # lists of texts per batch call
        self._embeddings = embeddings or {}
        self._results = results or []

    def search(self, query_text, session_id, segment_id=None, top_k=None, agents=None):
        self.text_searches.append((query_text, segment_id))
        return [dict(r) for r in self._results]

    def search_vector(self, vec, session_id, segment_id=None, top_k=None, agents=None):
        self.vector_searches.append((list(vec), segment_id))
        return [dict(r) for r in self._results]

    def get_embeddings_batch(self, texts, read_timeout=None):
        self.embed_batches.append(list(texts))
        return [self._embeddings.get(t) for t in texts]


def _router(indexer=None, **config):
    router = object.__new__(R.ContextRouter)
    base = {"router_min_candidates": 0, "reranker_enabled": False}
    base.update(config)
    router.config = base
    router.indexer = indexer if indexer is not None else _FakeIndexer()
    router.store = None
    router.segmenter = None
    router._rerank_spent = 0.0
    return router


def _inp(message="now", state=None, recent=(), anchor_only=False):
    return R.RouterInput(
        message=message,
        execution_state=state or {},
        segment_id="seg1",
        recent_events=list(recent),
        token_budget=1000,
        session_id="s1",
        anchor_only=anchor_only,
    )


def _uevent(eid, content):
    return {"id": eid, "role": "user", "type": "user_message",
            "content": content, "timestamp": "2026-12-29 10:00:00"}


# --- anchor builder ------------------------------------------------------------------

def test_anchor_takes_last_n_user_messages_chronological():
    router = _router()
    recent = [   # chronological, as the store returns them
        _uevent("e1", "oldest"),
        _uevent("e2", "first old"),
        _uevent("e3", "second old"),
        {"id": "e4", "role": "assistant", "type": "assistant_message", "content": "noise"},
        _uevent("e5", "third old"),
    ]
    anchor = router._build_user_anchor(_inp("now", recent=recent), 3)
    assert anchor == "second old\nthird old\nnow"


def test_anchor_current_message_entered_exactly_once():
    router = _router()
    recent = [_uevent("e8", "older topic"), _uevent("e9", "ping now")]
    anchor = router._build_user_anchor(_inp("ping now", recent=recent), 3)
    assert anchor.count("ping now") == 1
    assert "older topic" in anchor


def test_anchor_strips_retrieved_context_blocks():
    router = _router()
    dirty = "[RETRIEVED CONTEXT]\nstale retrieved block\n\nreal question"
    recent = [_uevent("e7", "[RETRIEVED CONTEXT]\nold block\n\nolder real")]  # only event
    anchor = router._build_user_anchor(_inp(dirty, recent=recent), 2)
    assert anchor == "older real\nreal question"


def test_anchor_truncates_previous_but_keeps_current_whole():
    router = _router()
    recent = [_uevent("e6", "x" * 800)]
    anchor = router._build_user_anchor(_inp("y" * 900, recent=recent), 2)
    first, current = anchor.splitlines()
    assert first == "x" * R.ANCHOR_PREVIOUS_MESSAGE_MAX_CHARS
    assert current == "y" * 900


def test_anchor_zero_messages_is_empty():
    assert _router()._build_user_anchor(_inp("now"), 0) == ""


def test_anchor_empty_current_message_falls_back_to_latest_user_event():
    router = _router()
    recent = [_uevent("e4", "older user"), _uevent("e5", "newest user")]
    anchor = router._build_user_anchor(_inp("", recent=recent), 2)
    assert anchor == "older user\nnewest user"


def test_anchor_no_user_events_and_empty_message_is_empty():
    router = _router()
    assert router._build_user_anchor(_inp("", recent=[]), 3) == ""


# --- weighted vector math -------------------------------------------------------------

def test_weighted_vector_mixes_normalized_embeddings():
    idx = _FakeIndexer(embeddings={"u": [3.0, 0.0], "s": [0.0, 4.0]})
    router = _router(idx)
    vec = router._weighted_query_vector("u", "s", 0.7)
    # u=[1,0], s=[0,1] -> v proportional to [0.7, 0.3], renormalized
    norm = (0.7 ** 2 + 0.3 ** 2) ** 0.5
    assert vec == pytest.approx([0.7 / norm, 0.3 / norm])


def test_weight_one_ignores_state_vector():
    idx = _FakeIndexer(embeddings={"u": [3.0, 0.0], "s": [0.0, 4.0]})
    assert _router(idx)._weighted_query_vector("u", "s", 1.0) == pytest.approx([1.0, 0.0])


def test_weighted_vector_falls_back_to_present_component():
    idx = _FakeIndexer(embeddings={"s": [0.0, 5.0]})   # user embedding missing
    assert _router(idx)._weighted_query_vector("u", "s", 0.7) == pytest.approx([0.0, 1.0])
    idx = _FakeIndexer(embeddings={"u": [2.0, 0.0]})   # state embedding missing
    assert _router(idx)._weighted_query_vector("u", "s", 0.7) == pytest.approx([1.0, 0.0])


def test_weighted_vector_zero_norm_counts_as_absent():
    idx = _FakeIndexer(embeddings={"u": [0.0, 0.0], "s": [0.0, 2.0]})
    assert _router(idx)._weighted_query_vector("u", "s", 0.7) == pytest.approx([0.0, 1.0])


def test_weighted_vector_both_absent_is_none():
    assert _router(_FakeIndexer())._weighted_query_vector("u", "s", 0.7) is None


# --- router.run: legacy mode (w=0 / N=0) ----------------------------------------------

def test_legacy_mode_searches_by_combined_query_text():
    idx = _FakeIndexer()
    router = _router(idx)   # defaults: anchor 0, weight 0
    result = router.run(_inp("now", state={"goal": "old goal", "current_step": "step"}))
    assert idx.text_searches == [("old goal step now", "seg1")]
    assert idx.vector_searches == []
    assert idx.embed_batches == []
    assert result.query == "old goal step now"


def test_legacy_mode_reranker_gets_combined_query(monkeypatch):
    idx = _FakeIndexer(results=[{"event_id": "e1", "similarity": 0.9,
                                 "embedding_model_id": "", "segment_id": "seg1"}])
    router = _router(idx, reranker_enabled=True)
    monkeypatch.setattr(router, "_build_dependency_bonuses", lambda inp: {})
    cand = R.RetrievalCandidate(event_id="e1", score=0.5, content="c",
                                type="user_message", timestamp="2026-12-29 10:00:00")
    monkeypatch.setattr(router, "_score_candidates",
                        lambda raw, inp, mode="general", dep_bonuses=None: [cand])
    seen = []
    monkeypatch.setattr(router, "_rerank",
                        lambda q, cands: (seen.append(q), cands)[1])
    router.run(_inp("now", state={"goal": "old goal"}))
    assert seen == ["old goal now"]


# --- router.run: weighted mode -----------------------------------------------------------

def _weighted_setup(idx, recent=(), state=None, message="now"):
    router = _router(idx, query_anchor_user_messages=3, query_user_weight=0.7,
                     reranker_enabled=True)
    monkey_seen = []
    router._build_dependency_bonuses = lambda inp: {}
    cand = R.RetrievalCandidate(event_id="e1", score=0.5, content="c",
                                type="user_message", timestamp="2026-12-29 10:00:00")
    router._score_candidates = \
        lambda raw, inp, mode="general", dep_bonuses=None: [cand]
    router._rerank = lambda q, cands: (monkey_seen.append(q), cands)[1]
    result = router.run(_inp(message, state=state, recent=recent))
    return router, result, monkey_seen


def test_weighted_mode_searches_by_mixed_vector_and_reranks_anchor():
    idx = _FakeIndexer(embeddings={"now": [3.0, 0.0], "g1 s1 sum1": [0.0, 4.0]},
                       results=[{"event_id": "e1", "similarity": 0.9}])
    state = {"goal": "g1", "current_step": "s1", "last_tool_output_summary": "sum1"}
    router, result, rerank_queries = _weighted_setup(idx, state=state)
    # one batched embedding call, one vector search, no text search
    assert len(idx.embed_batches) == 1
    assert idx.embed_batches[0] == ["now", "g1 s1 sum1"]
    assert idx.text_searches == []
    assert len(idx.vector_searches) == 1
    vec, segment = idx.vector_searches[0]
    assert segment == "seg1"
    norm = (0.7 ** 2 + 0.3 ** 2) ** 0.5
    assert vec == pytest.approx([0.7 / norm, 0.3 / norm])
    # reranker sees the user anchor only -- the old goal stays out
    assert rerank_queries == ["now"]
    assert "g1" not in rerank_queries[0]
    assert result.query == "now"


def test_weighted_mode_with_anchor_messages():
    idx = _FakeIndexer(embeddings={"older topic\nnow": [1.0, 0.0],
                                   "g": [0.0, 1.0]},
                       results=[{"event_id": "e1", "similarity": 0.9}])
    state = {"goal": "g"}
    router, result, rerank_queries = _weighted_setup(
        idx, state=state, recent=[_uevent("e8", "older topic")])
    assert idx.embed_batches[0] == ["older topic\nnow", "g"]
    assert idx.vector_searches and not idx.text_searches
    assert rerank_queries == ["older topic\nnow"]


def test_weighted_mode_empty_user_anchor_uses_state_vector_only():
    idx = _FakeIndexer(embeddings={"g": [0.0, 5.0]},   # anchor text -> None
                       results=[{"event_id": "e1", "similarity": 0.9}])
    router, result, rerank_queries = _weighted_setup(
        idx, state={"goal": "g"}, message="")
    assert idx.embed_batches[0] == ["", "g"]
    assert idx.vector_searches[0][0] == pytest.approx([0.0, 1.0])
    # no anchor: the reranker text is the state text
    assert rerank_queries == ["g"]


def test_weighted_mode_both_components_empty_skips_retrieval():
    idx = _FakeIndexer()
    router, result, rerank_queries = _weighted_setup(idx, state={}, message="")
    assert idx.vector_searches == [] and idx.text_searches == []
    assert rerank_queries == []
    assert result.candidates_retrieved == 0 and result.query == ""


def test_weighted_mode_embedding_failure_skips_retrieval():
    idx = _FakeIndexer()   # no embeddings configured -> both None
    router, result, _q = _weighted_setup(idx, state={"goal": "g"}, message="now")
    assert idx.vector_searches == [] and idx.text_searches == []
    assert result.candidates_retrieved == 0


# --- router.run: anchor_only (clean-query fallback pass) -----------------------------------

def test_anchor_only_pass_uses_user_anchor_without_state():
    idx = _FakeIndexer()
    router = _router(idx)   # legacy weights: the clean pass does not depend on w
    result = router.run(_inp("now", state={"goal": "OLD GOAL", "current_step": "st"},
                             recent=[_uevent("e8", "older topic")], anchor_only=True))
    # N=0 -> current message only; the state never enters the query
    assert idx.text_searches == [("now", "seg1")]
    assert idx.vector_searches == []
    assert result.query == "now"


def test_anchor_only_pass_with_n_messages():
    idx = _FakeIndexer()
    router = _router(idx, query_anchor_user_messages=2)
    router.run(_inp("now", state={"goal": "OLD GOAL"},
                    recent=[_uevent("e8", "older topic")], anchor_only=True))
    assert idx.text_searches == [("older topic\nnow", "seg1")]


# --- core: clean-query fallback through the normal pipeline ---------------------------------

WINDOW = 20000
T = 1_700_000_000.0


def _engine(tmp_path, **overrides):
    values = {
        "assembly_mode": "sawtooth", "pass_through_overhead_initial": 0,
        "llm_enrichment_enabled": False, "reranker_enabled": True,
        "assembly_token_calibration": False, "protected_tail_turns": 3,
        "recall_dedup_same_text": False, "context_prepare_mode_text": "inline",
        "assembly_context_window_tokens": WINDOW,
        "bootstrap_probe_enabled": False,
        "router_min_candidates": 0,             # isolate the token reason
        "fallback_wide_segment_enabled": False,  # clean pass runs right after primary
        "fallback_clean_query_enabled": True,
        "relevance_min_similarity": 0.5,
        "relevance_min_pool": 0,
        "dependency_max_depth": 0,
        **overrides,
    }
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / "anchor.db"), config=cfg)
    eng.observability.trace_path = str(tmp_path / "anchor.db") + ".trace.jsonl"
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng.context_length = WINDOW
    eng.session_id = "sess1"
    eng._budget_tokens = 1000
    eng.prompt_builder.tokenizer = lambda text: len(text) // 4
    return eng


def _seed(eng, eid, chars=200, ts="2026-12-28 10:00:00"):
    eng.store.add_event(eng.session_id, f"seg_{eng.session_id}_1", "user_message",
                        "user", "x" * chars, event_id=eid, timestamp=ts)


def _tail(eng):
    for i in range(3):
        eng.store.add_event(eng.session_id, f"seg_{eng.session_id}_1",
                            "user_message", "user", f"tail {i} " + "y" * 200,
                            event_id=f"tail{i}", timestamp=f"2026-12-30 09:00:0{i}")


def test_clean_query_fallback_runs_gate_and_reranker(monkeypatch, tmp_path):
    """The clean pass is a normal router pass: its candidates go through the
    relevance gate (the low-similarity row is not added) and the reranker
    runs with the user anchor as its query text."""
    eng = _engine(tmp_path)
    for eid in ("p_high", "p_mid", "c_high", "c_low"):
        _seed(eng, eid)
    _tail(eng)
    eng._current_state = {"goal": "OLD GOAL", "current_step": "step"}
    # primary pass: thick-ish but still under the still-thin threshold
    # (100 fresh tokens < 150); clean pass: one kept + one gated-out row
    rows = {
        1: [{"event_id": "p_high", "similarity": 0.9}, {"event_id": "p_mid", "similarity": 0.6}],
        2: [{"event_id": "c_high", "similarity": 0.95}, {"event_id": "c_low", "similarity": 0.1}],
    }
    calls = {"search": 0}

    def search(text, session_id, segment_id=None, top_k=None, agents=None):
        calls["search"] += 1
        return [dict(r) for r in rows[min(calls["search"], 2)]]

    monkeypatch.setattr(eng.indexer, "search", search)
    monkeypatch.setattr(eng.indexer, "search_vector",
                        lambda *a, **k: pytest.fail("weighted search must not run here"))
    rerank_queries = []
    monkeypatch.setattr(eng.context_router, "_rerank",
                        lambda q, cands: (rerank_queries.append(q), cands)[1])
    inputs = []
    orig_run = eng.context_router.run

    def spy_run(inp):
        inputs.append(inp)
        return orig_run(inp)

    monkeypatch.setattr(eng.context_router, "run", spy_run)

    _rr, deduped, _protected = eng._gather_retrieval("q", skip_tail_dedup=True)

    # exactly two router passes: primary + ONE anchor_only clean pass
    assert len(inputs) == 2
    assert inputs[0].anchor_only is False
    assert inputs[1].anchor_only is True and inputs[1].segment_id == "all"
    ids = {c.event_id for c in deduped}
    assert {"p_high", "p_mid"} <= ids           # primary kept by the gate
    assert "c_high" in ids                      # clean pass addition
    assert "c_low" not in ids                   # below min_similarity: never added
    # the reranker ran on both passes; the clean query is the user anchor
    # (current message; N=0 here), without the stale goal
    assert len(rerank_queries) == 2
    assert "OLD GOAL" in rerank_queries[0]
    assert rerank_queries[1] == "q"
    assert "OLD GOAL" not in rerank_queries[1]


def test_clean_query_fallback_anchor_uses_n_user_messages(monkeypatch, tmp_path):
    """With query_anchor_user_messages=2 the clean pass queries the last user
    messages (the recent tail here), not the state."""
    eng = _engine(tmp_path, query_anchor_user_messages=2)
    _seed(eng, "p_high", chars=400)
    _seed(eng, "c_high")
    _tail(eng)
    eng._current_state = {"goal": "OLD GOAL", "current_step": "step"}
    rows = {
        1: [{"event_id": "p_high", "similarity": 0.9}],            # 100 < 150 -> clean
        2: [{"event_id": "c_high", "similarity": 0.95}],
    }
    calls = {"search": 0}

    def search(text, session_id, segment_id=None, top_k=None, agents=None):
        calls["search"] += 1
        return [dict(r) for r in rows[min(calls["search"], 2)]]

    monkeypatch.setattr(eng.indexer, "search", search)
    rerank_queries = []
    monkeypatch.setattr(eng.context_router, "_rerank",
                        lambda q, cands: (rerank_queries.append(q), cands)[1])

    _rr, deduped, _protected = eng._gather_retrieval("q", skip_tail_dedup=True)

    assert calls["search"] == 2                   # primary + clean, one each
    assert "c_high" in {c.event_id for c in deduped}
    clean_query = rerank_queries[1]
    assert clean_query.startswith("tail 2 ")      # the most recent user message
    assert clean_query.endswith("\nq")            # the current message, whole
    assert "OLD GOAL" not in clean_query


def test_clean_query_disabled_means_no_second_pass(monkeypatch, tmp_path):
    eng = _engine(tmp_path, fallback_clean_query_enabled=False)
    _seed(eng, "p_high", chars=400)
    _tail(eng)
    eng._current_state = {"goal": "OLD GOAL"}
    calls = {"search": 0}

    def search(text, session_id, segment_id=None, top_k=None, agents=None):
        calls["search"] += 1
        return [{"event_id": "p_high", "similarity": 0.9}]

    monkeypatch.setattr(eng.indexer, "search", search)
    rerank_queries = []
    monkeypatch.setattr(eng.context_router, "_rerank",
                        lambda q, cands: (rerank_queries.append(q), cands)[1])
    _rr, _deduped, _protected = eng._gather_retrieval("q", skip_tail_dedup=True)
    assert calls["search"] == 1                   # primary only
    assert len(rerank_queries) == 1               # the pipeline still reranks