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

def test_query_anchor_defaults_are_production():
    # 0.9.0: the built-in defaults are the production setup (anchor on).
    assert DEFAULT_CONFIG["query_anchor_user_messages"] == 3
    assert DEFAULT_CONFIG["query_user_weight"] == 0.7


@pytest.mark.parametrize("bad", [True, False, -1, "abc", 2.5, None])
def test_invalid_anchor_messages_falls_back_to_default(bad, caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"query_anchor_user_messages": bad})
    assert cfg.get("query_anchor_user_messages") == DEFAULT_CONFIG["query_anchor_user_messages"]
    assert any("query_anchor_user_messages" in r.message for r in caplog.records)


@pytest.mark.parametrize("bad", [True, False, "abc", 1.5, -0.1, float("nan")])
def test_invalid_user_weight_falls_back_to_default(bad, caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"query_user_weight": bad})
    assert cfg.get("query_user_weight") == DEFAULT_CONFIG["query_user_weight"]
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


def test_anchor_keeps_distinct_history_events_with_same_text():
    """FIX-1: distinct historical events with identical text are real prior
    utterances -- the router never dedups them by text. Removing the current
    message's own event is the core's identity-based job (post-ingest stage),
    covered at the core level below."""
    router = _router()
    recent = [_uevent("u1", "older topic"), _uevent("u2", "Да"), _uevent("u3", "Да")]
    anchor = router._build_user_anchor(_inp("now", recent=recent), 3)
    assert anchor == "Да\nДа\nnow"


def test_anchor_prefers_core_snapshot_over_recent_events():
    router = _router()
    inp = _inp("now", recent=[_uevent("x9", "tail noise")])
    inp.anchor_events = [{"id": "a1", "role": "user", "content": "hist1"},
                         {"id": "a2", "role": "user", "content": "hist2"}]
    assert router._build_user_anchor(inp, 3) == "hist1\nhist2\nnow"


def test_state_text_skips_none_fields():
    """FIX-1: str(None)=="None" must never reach the state vector."""
    router = _router()
    cold = {"goal": "", "current_step": "", "last_tool_output_summary": None}
    assert router._build_state_text(_inp(state=cold)) == ""
    assert router._build_state_text(
        _inp(state={"goal": "g", "last_tool_output_summary": None})) == "g"
    full = {"goal": "g", "current_step": "s", "last_tool_output_summary": "sum"}
    assert router._build_state_text(_inp(state=full)) == "g s sum"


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


class _RejectingSecondTextIndexer(_FakeIndexer):
    """Provider that answers a single-text request but rejects any batch
    carrying a second text (a rejected second input sinks the whole list)."""

    def get_embeddings_batch(self, texts, read_timeout=None):
        self.embed_batches.append(list(texts))
        if len(texts) > 1:
            return [None] * len(texts)
        return [self._embeddings.get(texts[0])]


def test_w1_does_not_send_state_to_provider():
    """FIX-1: at w=1 the state must not reach the provider at all -- a
    provider rejecting the second text cannot sink the valid user vector."""
    idx = _RejectingSecondTextIndexer(embeddings={"now": [3.0, 0.0]})
    vec = _router(idx)._weighted_query_vector("now", "OLD STATE", 1.0)
    assert vec == pytest.approx([1.0, 0.0])
    assert idx.embed_batches == [["now"]]        # state never in a request


def test_w1_falls_back_to_state_only_when_user_component_absent():
    idx = _RejectingSecondTextIndexer(embeddings={"s": [0.0, 2.0]})   # "now" -> None
    vec = _router(idx)._weighted_query_vector("now", "s", 1.0)
    assert vec == pytest.approx([0.0, 1.0])
    assert idx.embed_batches == [["now"], ["s"]]  # one call per present component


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
    # legacy mode pinned explicitly: the built-in default is anchor-on since 0.9.0
    router = _router(idx, query_anchor_user_messages=0, query_user_weight=0.0)
    result = router.run(_inp("now", state={"goal": "old goal", "current_step": "step"}))
    assert idx.text_searches == [("old goal step now", "seg1")]
    assert idx.vector_searches == []
    assert idx.embed_batches == []
    assert result.query == "old goal step now"


def test_legacy_mode_reranker_gets_combined_query(monkeypatch):
    idx = _FakeIndexer(results=[{"event_id": "e1", "similarity": 0.9,
                                 "embedding_model_id": "", "segment_id": "seg1"}])
    # legacy mode pinned explicitly: the built-in default is anchor-on since 0.9.0
    router = _router(idx, reranker_enabled=True,
                     query_anchor_user_messages=0, query_user_weight=0.0)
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


def test_weighted_mode_cold_state_has_no_none_text():
    """FIX-1: the default cold state (summary=None) must produce an EMPTY
    state text, not the literal "None": the vector is the user anchor alone."""
    idx = _FakeIndexer(embeddings={"now": [1.0, 0.0]},
                       results=[{"event_id": "e1", "similarity": 0.9}])
    cold = {"goal": "", "current_step": "", "last_tool_output_summary": None}
    router, result, rerank_queries = _weighted_setup(idx, state=cold, message="now")
    assert idx.embed_batches[0] == ["now", ""]     # state text is empty, not "None"
    assert idx.vector_searches[0][0] == pytest.approx([1.0, 0.0])
    assert rerank_queries == ["now"]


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
    # legacy weights pinned explicitly: the clean pass does not depend on w
    router = _router(idx, query_anchor_user_messages=0, query_user_weight=0.0)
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


def _engine(tmp_path, name="anchor.db", **overrides):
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
        # legacy anchor/fallback baseline pinned explicitly: the built-in
        # defaults are the production setup (anchor on, fallbacks off) since 0.9.0
        "query_anchor_user_messages": 0,
        "query_user_weight": 0.0,
        "fallback_still_thin_ratio": 0.5,
        "relevance_min_similarity": 0.5,
        "relevance_min_pool": 0,
        "dependency_max_depth": 0,
        **overrides,
    }
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = WeftCore(db_path=str(tmp_path / name), config=cfg)
    eng.observability.trace_path = str(tmp_path / name) + ".trace.jsonl"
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

# --- core: FIX-1 anchor snapshot (real store) -------------------------------------------

def _user_event(eng, eid, content, ts):
    eng.store.add_event(eng.session_id, f"seg_{eng.session_id}_1", "user_message",
                        "user", content, event_id=eid, timestamp=ts)


def _record_inputs(monkeypatch, eng, result=None):
    """Spy on context_router.run; records every RouterInput."""
    from weftctx_plugin.weftctx.router import RouterResult
    inputs = []

    def run(inp):
        inputs.append(inp)
        if result is not None:
            return result
        return RouterResult(intent="general", signals={}, query="",
                            candidates_retrieved=0, candidates_selected=[])

    monkeypatch.setattr(eng.context_router, "run", run)
    return inputs


def test_anchor_snapshot_sees_user_messages_beyond_tail_window(monkeypatch, tmp_path):
    """FIX-1 counterexample: `first topic`, `second topic`, then 70 tool/
    assistant events, current `now`, N=3 -- the anchor still finds the user
    replies (the protected_tail window is all tool events there)."""
    eng = _engine(tmp_path, name="beyond.db",
                  query_anchor_user_messages=3, query_user_weight=0.7)
    _user_event(eng, "u1", "first topic", "2026-12-29 09:00:00")
    _user_event(eng, "u2", "second topic", "2026-12-29 09:00:01")
    _user_event(eng, "u3", "third topic", "2026-12-29 09:00:02")
    for i in range(70):
        eng.store.add_event(eng.session_id, f"seg_{eng.session_id}_1",
                            "tool_output", "tool", f"tool {i} " + "z" * 40,
                            event_id=f"t{i}", timestamp=f"2026-12-29 10:00:{i:02d}")
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("now", skip_tail_dedup=True)
    anchor = inputs[0].anchor_events
    # exactly the last 3 user events, chronological, no tool events
    assert [ev["id"] for ev in anchor] == ["u1", "u2", "u3"]
    assert all(ev["role"] == "user" for ev in anchor)
    # the router builds the anchor text from the snapshot (pure history here):
    # last N-1 history + current
    text = eng.context_router._build_user_anchor(inputs[0], 3)
    assert text == "second topic\nthird topic\nnow"


def test_anchor_snapshot_is_session_scoped(monkeypatch, tmp_path):
    eng = _engine(tmp_path, name="scope.db", query_anchor_user_messages=2)
    _user_event(eng, "u1", "mine one", "2026-12-29 09:00:00")
    _user_event(eng, "u2", "mine two", "2026-12-29 09:00:01")
    eng.store.add_event("other-session", "seg_other_1", "user_message", "user",
                        "foreign", event_id="f1", timestamp="2026-12-29 09:00:02")
    snapshot = eng._anchor_user_snapshot(5)
    assert [ev["id"] for ev in snapshot] == ["u1", "u2"]


def test_gather_excludes_current_event_by_identity_post_ingest(monkeypatch, tmp_path):
    """Post-ingest stage: the current message was just stored (its id is
    tracked for the active native turn) -- the snapshot drops THAT event by
    identity; identical-text history (u2/u3 "Да") is kept."""
    eng = _engine(tmp_path, name="post.db",
                  query_anchor_user_messages=3, query_user_weight=0.7)
    _user_event(eng, "u1", "older topic", "2026-12-29 09:00:00")
    _user_event(eng, "u2", "Да", "2026-12-29 09:00:01")
    _user_event(eng, "u3", "Да", "2026-12-29 09:00:02")
    _user_event(eng, "cur", "now", "2026-12-29 09:00:03")   # just ingested
    eng._active_turn_event_ids = {"cur"}
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("now", skip_tail_dedup=True)
    anchor = inputs[0].anchor_events
    # FIX-3: the window is bounded STRICTLY BEFORE "cur" -- the last 3 user
    # events preceding it are u1, u2, u3 ("cur" itself never enters).
    assert [ev["id"] for ev in anchor] == ["u1", "u2", "u3"]
    text = eng.context_router._build_user_anchor(inputs[0], 3)
    assert text == "Да\nДа\nnow"          # identical history kept, current once


def test_gather_anchor_pre_ingest_keeps_all_history(monkeypatch, tmp_path):
    """Pre-ingest (speculative) stage: the current message is NOT in the DB
    and its identity is unknown -- no event is dropped, identical texts stay,
    the anchor is the last N-1 history + current."""
    eng = _engine(tmp_path, name="pre.db",
                  query_anchor_user_messages=3, query_user_weight=0.7)
    _user_event(eng, "u1", "older topic", "2026-12-29 09:00:00")
    _user_event(eng, "u2", "Да", "2026-12-29 09:00:01")
    _user_event(eng, "u3", "Да", "2026-12-29 09:00:02")
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("now", skip_tail_dedup=True)
    anchor = inputs[0].anchor_events
    assert [ev["id"] for ev in anchor] == ["u1", "u2", "u3"]
    text = eng.context_router._build_user_anchor(inputs[0], 3)
    assert text == "Да\nДа\nnow"


def test_gather_anchor_current_missing_from_db(monkeypatch, tmp_path):
    """Current message absent from the DB entirely (fresh host message): the
    anchor is the full history window + current, no identity to exclude."""
    eng = _engine(tmp_path, name="missing.db",
                  query_anchor_user_messages=2, query_user_weight=0.7)
    _user_event(eng, "u1", "only history", "2026-12-29 09:00:00")
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("now", skip_tail_dedup=True)
    assert [ev["id"] for ev in inputs[0].anchor_events] == ["u1"]
    text = eng.context_router._build_user_anchor(inputs[0], 2)
    assert text == "only history\nnow"


def test_gather_anchor_snapshot_only_when_used(monkeypatch, tmp_path):
    """Legacy main (w=0 AND N=0) -- and w=0/N=3 with the clean fallback off:
    the anchor is not used anywhere, so no history query runs."""
    eng = _engine(tmp_path, name="legacy.db")
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("q", skip_tail_dedup=True)
    assert inputs[0].anchor_events is None

    eng = _engine(tmp_path, name="noanchor.db", query_anchor_user_messages=3,
                  fallback_clean_query_enabled=False)
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("q", skip_tail_dedup=True)
    assert inputs[0].anchor_events is None

    # clean enabled + N=3: the clean pass uses the anchor -> snapshot taken
    eng = _engine(tmp_path, name="clean.db", query_anchor_user_messages=3)
    _user_event(eng, "u1", "hist", "2026-12-29 09:00:00")
    inputs = _record_inputs(monkeypatch, eng)
    eng._gather_retrieval("q", skip_tail_dedup=True)
    assert [ev["id"] for ev in inputs[0].anchor_events] == ["u1"]


# --- core: FIX-2 pinned identity through the native producer lifecycle -------------------

import copy


class _ManualPrepareExecutor:
    """Queues prepare/speculative tasks instead of running them -- the test
    decides WHEN the background half runs (deterministic lifecycle, no
    executor races)."""

    def __init__(self):
        self.tasks = []

    def submit(self, fn, *args, **kwargs):
        self.tasks.append((fn, args, kwargs))
        return None

    def shutdown(self, wait=False, cancel_futures=False):
        pass


def _native_engine(tmp_path, name, **overrides):
    eng = _engine(tmp_path, name=name, query_anchor_user_messages=3,
                  protected_tail_turns=0,
                  context_prepare_mode_text="prefetch",
                  assembly_high_watermark_tokens=800,
                  assembly_low_watermark_tokens=600,
                  assembly_hard_max_tokens=1800,
                  **overrides)
    eng.on_session_start(name.replace(".db", "") + "-sess")
    executor = _ManualPrepareExecutor()
    eng._prepare_executor = executor
    eng._publish_prepared = lambda *a, **k: None      # publish is out of scope
    return eng, executor


def _latest_user_event_id(eng):
    conn = eng.store._get_connection()
    try:
        row = conn.execute(
            "SELECT id FROM events WHERE session_id=? AND role='user'"
            " ORDER BY timestamp DESC, rowid DESC LIMIT 1",
            (eng.session_id,)).fetchone()
    finally:
        conn.close()
    return row["id"] if row else None


def _admit_and_record(eng):
    """Native select_context (admission + ingest) and a RouterInput recorder."""
    from weftctx_plugin.weftctx.router import RouterResult
    history = [
        {"role": "user", "content": "first topic"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "second topic"},
        {"role": "user", "content": "now", "message_uid": "u-now"},
    ]
    request = [{"role": "system", "content": "sys"}] + copy.deepcopy(history)
    eng.select_context(request, conversation_messages=copy.deepcopy(history),
                       incoming_message=copy.deepcopy(history[-1]),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    inputs = []

    def run(inp):
        inputs.append(inp)
        return RouterResult(intent="general", signals={}, query="",
                            candidates_retrieved=0, candidates_selected=[])

    eng.context_router.run = run
    return history, inputs


def test_post_commit_job_anchor_excludes_current_by_pinned_identity(tmp_path):
    """Dot's counterexample end-to-end: native admission ingests the current
    message, 70 tool events follow, then the REAL on_turn_complete(completed,
    saved) clears the active-turn tracking BEFORE the outcome -- the
    post-commit prepare-job gather still excludes the current message from
    the anchor snapshot, by the id pinned at ingest."""
    eng, executor = _native_engine(tmp_path, "job.db")
    history, inputs = _admit_and_record(eng)
    for i in range(70):
        eng.store.add_event(eng.session_id, eng.current_segment_id,
                            "tool_output", "tool", f"tool {i} " + "z" * 40,
                            event_id=f"t{i}", timestamp=f"2026-12-30 10:00:{i:02d}")
    cur_id = _latest_user_event_id(eng)

    eng.on_turn_complete(history + [{"role": "assistant", "content": "answer 2"}],
                         turn_status="completed", turn_saved=True)
    # admission queued the speculative build (never ready); the committed
    # outcome queued the post-commit prepare-job -- run it like the executor.
    assert len(executor.tasks) == 2
    fn, args, _kwargs = executor.tasks[-1]
    assert fn == eng._run_prepare_job
    fn(*args)

    assert inputs, "the job gather must run"
    primary = inputs[0]
    assert primary.anchor_events is not None          # snapshot present
    assert cur_id not in {ev["id"] for ev in primary.anchor_events}
    assert [ev["content"] for ev in primary.anchor_events] == ["first topic", "second topic"]
    text = eng.context_router._build_user_anchor(primary, 3)
    assert text == "first topic\nsecond topic\nnow"   # current exactly once


def test_delayed_speculative_after_ingest_excludes_current(tmp_path):
    """A queued speculative build that STARTS after the ingest (executor
    delay, before the outcome) reads the pinned id at build start: its gather
    excludes the current message too."""
    eng, executor = _native_engine(tmp_path, "spec.db")
    _history, inputs = _admit_and_record(eng)
    cur_id = _latest_user_event_id(eng)
    # the admission-time speculative task is still queued -- run it LATE,
    # after the ingest, exactly like a delayed executor would
    fn, args, _kwargs = executor.tasks[-1]
    assert fn == eng._run_speculative_build
    fn(*args)

    assert eng._speculative_build is not None
    primary = inputs[0]
    assert cur_id not in {ev["id"] for ev in primary.anchor_events}
    assert [ev["content"] for ev in primary.anchor_events] == ["first topic", "second topic"]


def test_post_commit_job_excludes_current_only_by_identity(tmp_path):
    """The current message repeats a historical text under a different id:
    the historical event stays (no text dedup); only the pinned id is
    removed."""
    eng, executor = _native_engine(tmp_path, "ident.db")
    history = [
        {"role": "user", "content": "topic"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "Да"},
        {"role": "user", "content": "Да", "message_uid": "u-current"},
    ]
    request = [{"role": "system", "content": "sys"}] + copy.deepcopy(history)
    eng.select_context(request, conversation_messages=copy.deepcopy(history),
                       incoming_message=copy.deepcopy(history[-1]),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    from weftctx_plugin.weftctx.router import RouterResult
    inputs = []

    def run(inp):
        inputs.append(inp)
        return RouterResult(intent="general", signals={}, query="",
                            candidates_retrieved=0, candidates_selected=[])

    eng.context_router.run = run
    cur_id = _latest_user_event_id(eng)
    eng.on_turn_complete(history + [{"role": "assistant", "content": "answer 2"}],
                         turn_status="completed", turn_saved=True)
    fn, args, _kwargs = executor.tasks[-1]
    fn(*args)

    primary = inputs[0]
    assert cur_id not in {ev["id"] for ev in primary.anchor_events}
    # the historical "Да" (different id) survived; current enters once
    assert [ev["content"] for ev in primary.anchor_events] == ["topic", "Да"]
    text = eng.context_router._build_user_anchor(primary, 3)
    assert text == "topic\nДа\nДа"


# --- core: FIX-3 the pin is the ADMITTED occurrence, not the newest user event ----------

def _continuation_buffer(history, continuation_uid):
    """The host-generated synthetic continuation shape pinned by
    tests/unit/test_native_turn_exclusion.py: assistant tool_calls + tool
    result + a synthetic user line appended to the SAME logical turn."""
    return history + [
        {"role": "assistant", "tool_calls": [
            {"id": "c1", "function": {"name": "context_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "retrieved result"},
        {"role": "user", "content": "host-generated continuation",
         "message_uid": continuation_uid},
    ]


def _run_queued(executor, index=-1):
    fn, args, _kwargs = executor.tasks[index]
    fn(*args)


def test_native_continuation_keeps_admitted_pin_and_excludes_it_from_anchor(tmp_path):
    """Dot's blocker: a second native select_context of the SAME turn (same
    incoming uid) with a synthetic user continuation appended must NOT move
    the pin -- it stays the admitted "now" event; the post-commit job's
    snapshot excludes the admitted occurrence AND the continuation."""
    eng, executor = _native_engine(tmp_path, "cont.db")
    history = [
        {"role": "user", "content": "first topic"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "second topic"},
        {"role": "user", "content": "now", "message_uid": "u-now"},
    ]
    incoming = copy.deepcopy(history[-1])
    request = [{"role": "system", "content": "sys"}] + copy.deepcopy(history)
    eng.select_context(request, conversation_messages=copy.deepcopy(history),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    admitted_id = _latest_user_event_id(eng)
    assert eng._trusted_turn_anchor_event_id == admitted_id

    # the same logical turn continues: same incoming uid, buffer extended
    messages = _continuation_buffer(history, "synthetic")
    request2 = [{"role": "system", "content": "sys"}] + copy.deepcopy(messages)
    eng.select_context(request2, conversation_messages=copy.deepcopy(messages),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    # the synthetic continuation must NOT overwrite the admitted pin
    assert eng._trusted_turn_anchor_event_id == admitted_id

    from weftctx_plugin.weftctx.router import RouterResult
    inputs = []

    def run(inp):
        inputs.append(inp)
        return RouterResult(intent="general", signals={}, query="",
                            candidates_retrieved=0, candidates_selected=[])

    eng.context_router.run = run
    eng.on_turn_complete(messages + [{"role": "assistant", "content": "answer 2"}],
                         turn_status="completed", turn_saved=True)
    # speculative (queued at admission, never ready) + the post-commit job
    assert len(executor.tasks) == 2
    assert executor.tasks[-1][0] == eng._run_prepare_job
    _run_queued(executor)

    primary = inputs[0]
    ids = {ev["id"] for ev in primary.anchor_events}
    assert admitted_id not in ids                    # current excluded by identity
    assert [ev["content"] for ev in primary.anchor_events] == ["first topic", "second topic"]
    text = eng.context_router._build_user_anchor(primary, 3)
    assert text == "first topic\nsecond topic\nnow"  # current once, no continuation
    assert "host-generated continuation" not in text


def test_delayed_speculative_with_continuation_keeps_admitted_pin(tmp_path):
    """The queued speculative build starting after the continuation ingest
    still reads the admitted pin: the same anchor, current exactly once."""
    eng, executor = _native_engine(tmp_path, "spec2.db")
    history = [
        {"role": "user", "content": "first topic"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "second topic"},
        {"role": "user", "content": "now", "message_uid": "u-now"},
    ]
    incoming = copy.deepcopy(history[-1])
    request = [{"role": "system", "content": "sys"}] + copy.deepcopy(history)
    eng.select_context(request, conversation_messages=copy.deepcopy(history),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    admitted_id = _latest_user_event_id(eng)
    messages = _continuation_buffer(history, "synthetic")
    request2 = [{"role": "system", "content": "sys"}] + copy.deepcopy(messages)
    eng.select_context(request2, conversation_messages=copy.deepcopy(messages),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    assert eng._trusted_turn_anchor_event_id == admitted_id

    from weftctx_plugin.weftctx.router import RouterResult
    inputs = []

    def run(inp):
        inputs.append(inp)
        return RouterResult(intent="general", signals={}, query="",
                            candidates_retrieved=0, candidates_selected=[])

    eng.context_router.run = run
    # the admission-time speculative task runs LATE -- after the continuation
    _run_queued(executor, 0)
    assert eng._speculative_build is not None
    primary = inputs[0]
    assert admitted_id not in {ev["id"] for ev in primary.anchor_events}
    assert [ev["content"] for ev in primary.anchor_events] == ["first topic", "second topic"]
    assert eng.context_router._build_user_anchor(primary, 3) == \
        "first topic\nsecond topic\nnow"


def test_continuation_with_same_uid_as_incoming_does_not_move_pin(tmp_path):
    """Two user events in one turn where the continuation reuses the incoming
    uid: the position match still pins the admitted occurrence (the FIRST
    match of _bind_native_turn), the continuation never replaces it."""
    eng, executor = _native_engine(tmp_path, "sameuid.db")
    history = [
        {"role": "user", "content": "first topic"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "second topic"},
        {"role": "user", "content": "now", "message_uid": "u-now"},
    ]
    incoming = copy.deepcopy(history[-1])
    request = [{"role": "system", "content": "sys"}] + copy.deepcopy(history)
    eng.select_context(request, conversation_messages=copy.deepcopy(history),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    admitted_id = _latest_user_event_id(eng)
    messages = _continuation_buffer(history, "u-now")   # SAME uid
    request2 = [{"role": "system", "content": "sys"}] + copy.deepcopy(messages)
    eng.select_context(request2, conversation_messages=copy.deepcopy(messages),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    assert eng._trusted_turn_anchor_event_id == admitted_id


# --- core: FIX-4 the pin is strictly a trusted-producer field (no stale leaks) -----------

def _router_result_recorder(eng):
    from weftctx_plugin.weftctx.router import RouterResult
    inputs = []

    def run(inp):
        inputs.append(inp)
        return RouterResult(intent="general", signals={}, query="",
                            candidates_retrieved=0, candidates_selected=[])

    eng.context_router.run = run
    return inputs


def test_uidless_native_turns_resolve_identity_live_not_stale_pin(tmp_path):
    """Dot's counterexample: two UID-less native turns (no message_uid, no
    trusted_admission) with a real on_turn_complete between them. The pin is
    never set without a matching trusted producer; the second turn's gather
    resolves identity through the live active-turn tracking and keeps the
    previous reply in the anchor."""
    eng = _engine(tmp_path, name="uidless.db", query_anchor_user_messages=3,
                  query_user_weight=0.7, protected_tail_turns=0)
    eng.on_session_start("uid-sess")
    sysmsg = {"role": "system", "content": "sys"}

    def native_select(messages, incoming):
        eng.select_context([sysmsg] + copy.deepcopy(messages),
                           conversation_messages=copy.deepcopy(messages),
                           incoming_message=copy.deepcopy(incoming),
                           budget_tokens=WINDOW)   # no trusted_admission, no uid

    m1 = [{"role": "user", "content": "first topic"}]
    native_select(m1, m1[-1])
    assert eng._trusted_turn_anchor_event_id is None    # UID-less: never pinned
    eng.on_turn_complete(m1 + [{"role": "assistant", "content": "a1"}],
                         turn_status="completed", turn_saved=True)
    assert eng._trusted_turn_anchor_event_id is None    # nothing survives the turn

    m2 = m1 + [{"role": "assistant", "content": "a1"},
               {"role": "user", "content": "second topic"}]
    native_select(m2, m2[-1])
    assert eng._trusted_turn_anchor_event_id is None

    inputs = _router_result_recorder(eng)
    eng._gather_retrieval("second topic", skip_tail_dedup=True)
    primary = inputs[0]
    assert [ev["content"] for ev in primary.anchor_events] == ["first topic"]
    text = eng.context_router._build_user_anchor(primary, 3)
    assert text == "first topic\nsecond topic"          # history kept, not dropped


def test_trusted_turn_pin_does_not_leak_into_uidless_followup(tmp_path):
    """Trusted turn (uid admitted, never completed) followed by a UID-less
    native turn: the key change clears the stale trusted pin; the UID-less
    gather resolves the live identity and neither message is excluded."""
    eng, _executor = _native_engine(tmp_path, "tr2uid.db")
    history = [
        {"role": "user", "content": "first topic"},
        {"role": "assistant", "content": "answer 1"},
        {"role": "user", "content": "now", "message_uid": "u-now"},
    ]
    incoming = copy.deepcopy(history[-1])
    request = [{"role": "system", "content": "sys"}] + copy.deepcopy(history)
    eng.select_context(request, conversation_messages=copy.deepcopy(history),
                       incoming_message=copy.deepcopy(incoming),
                       budget_tokens=WINDOW,
                       trusted_admission={"source_mode": "explicit_text", "turn_id": "t1"})
    assert eng._trusted_turn_anchor_event_id is not None    # trusted turn pinned
    # no on_turn_complete for the trusted turn; a UID-less turn follows
    m2 = history + [{"role": "assistant", "content": "answer 2"},
                    {"role": "user", "content": "second topic"}]
    incoming2 = copy.deepcopy(m2[-1])
    request2 = [{"role": "system", "content": "sys"}] + copy.deepcopy(m2)
    eng.select_context(request2, conversation_messages=copy.deepcopy(m2),
                       incoming_message=copy.deepcopy(incoming2),
                       budget_tokens=WINDOW)                # no admission, no uid
    # the active-key change cleared the stale trusted pin
    assert eng._trusted_turn_anchor_event_id is None

    inputs = _router_result_recorder(eng)
    eng._gather_retrieval("second topic", skip_tail_dedup=True)
    primary = inputs[0]
    # both earlier user messages are before the live current identity
    assert [ev["content"] for ev in primary.anchor_events] == ["first topic", "now"]
    text = eng.context_router._build_user_anchor(primary, 3)
    assert text == "first topic\nnow\nsecond topic"
