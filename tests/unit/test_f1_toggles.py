"""Ф1 (#13, #21, #22, #23): toggles and registry-backed numbers.

Every new key defaults to the literal it replaced; these tests prove that
switching a key changes behavior, and that defaults do not depend on the path
(engine-built vs. directly constructed objects).
"""
import logging
import sqlite3
import struct
from types import SimpleNamespace

import pytest

from weftctx_plugin import router as R
from weftctx_plugin.config import DEFAULT_CONFIG, PluginConfig
from weftctx_plugin.engine import CustomRouterContextEngine
from weftctx_plugin.observability import Observability
from weftctx_plugin.prompt_builder import PromptBuilder
from weftctx_plugin.segmenter import SessionSegmenter


# --- helpers ----------------------------------------------------------------------

def _engine(tmp_path, budget=100_000, **overrides):
    values = {"active_window_tokens": budget, "pass_through_overhead_initial": 0,
              "llm_enrichment_enabled": False, "reranker_enabled": False,
              # legacy fallback/anchor baseline pinned explicitly: the 0.9.0
              # built-in defaults are the production setup (fallbacks off, anchor on)
              "fallback_wide_segment_enabled": True,
              "fallback_clean_query_enabled": True,
              "fallback_thin_pool_ratio": 0.2,
              "fallback_still_thin_ratio": 0.5,
              "query_anchor_user_messages": 0,
              "query_user_weight": 0.0}
    values.update(overrides)
    cfg = PluginConfig(values)
    cfg._config.update(values)
    eng = CustomRouterContextEngine(db_path=str(tmp_path / "plugin.db"), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng.observability = Observability(trace_path=str(tmp_path / "trace.jsonl"))
    eng.on_session_start("f1-toggles")
    return eng


def _shutdown(engine):
    for attr in ("_embed_executor", "_enrichment_executor"):
        executor = getattr(engine, attr, None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


def _history(turns, words=60):
    msgs = [{"role": "system", "content": "HOST SYSTEM PROMPT"}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"question {i} " + "lorem " * words})
        msgs.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * words})
    msgs.append({"role": "user", "content": "final question about the plan"})
    return msgs


def _short_history(turns):
    msgs = []
    for i in range(turns):
        msgs.append({"role": "user", "content": f"q{i} short"})
        msgs.append({"role": "assistant", "content": f"a{i} short"})
    return msgs


def _build(builder, **kwargs):
    defaults = dict(execution_state={"goal": "g"}, retrieved_candidates=[],
                    recent_messages=_short_history(30), current_user_message="now",
                    system_prompt_override="sys")
    defaults.update(kwargs)
    return builder.build(**defaults)


def _counting_engine(tmp_path, **overrides):
    """Engine whose router passes report every call; the pool is always empty.
    The clean-query fallback is an anchor_only router pass, never a direct
    indexer search -- the stubbed search counts any such call and stays 0."""
    eng = _engine(tmp_path, budget=3_000, **overrides)
    calls = {"router": 0, "clean": 0, "search": 0}

    def run(inp):
        calls["router"] += 1
        if getattr(inp, "anchor_only", False):
            calls["clean"] += 1
        return R.RouterResult(intent="general", signals={}, query="q",
                              candidates_retrieved=0, candidates_selected=[])

    def search(*_a, **_k):
        calls["search"] += 1
        return []

    eng.context_router.run = run
    eng.context_router.indexer.search = search
    eng.store.get_recent_events = lambda *a, **k: []
    return eng, calls


def _assemble(eng):
    msgs = _history(40)  # larger than the 3k budget: assembled, not passed through
    return eng.select_context(msgs, conversation_messages=msgs[1:])


# --- (a) toggles remove their stage ------------------------------------------------

def test_tail_extension_toggle_removes_extension_step():
    on = _build(PromptBuilder(total_budget=100_000, protected_tail_turns=2))
    off = _build(PromptBuilder(total_budget=100_000, protected_tail_turns=2,
                               tail_extension_enabled=False))
    assert len(on) > len(off)
    # floor of 2 turns + system + current message only
    assert len(off) == 1 + 2 + 1


def test_tail_extension_safety_margin_changes_how_much_is_added():
    base = dict(total_budget=400, protected_tail_turns=2)
    tight = _build(PromptBuilder(**base, tail_extension_safety_margin=0))
    roomy = _build(PromptBuilder(**base, tail_extension_safety_margin=300))
    assert len(roomy) < len(tight)


def test_engine_passes_tail_extension_toggle_to_prompt_builder(tmp_path):
    eng = _engine(tmp_path, tail_extension_enabled=False,
                  tail_extension_safety_margin_tokens=7, state_cap_tokens=11,
                  retrieved_min_partial_tokens=13)
    try:
        pb = eng.prompt_builder
        assert (pb.tail_extension_enabled, pb.tail_extension_safety_margin,
                pb.state_cap_tokens, pb.min_partial_tokens) == (False, 7, 11, 13)
        eng.update_model("m", 50_000)  # rebuilds the builder
        pb = eng.prompt_builder
        assert (pb.tail_extension_enabled, pb.tail_extension_safety_margin,
                pb.state_cap_tokens, pb.min_partial_tokens) == (False, 7, 11, 13)
    finally:
        _shutdown(eng)


def test_fallback_ladder_runs_when_enabled(tmp_path):
    # the _engine baseline pins the fallbacks on (the 0.9.0 production defaults
    # turn them off; the toggle tests below switch each one off explicitly)
    eng, calls = _counting_engine(tmp_path)
    try:
        _assemble(eng)
        assert calls["router"] == 3, "primary pass + wide-segment + clean-query"
        assert calls["clean"] == 1, "clean-query fallback (anchor_only pass)"
        assert calls["search"] == 0, "no direct indexer.search around the gate"
    finally:
        _shutdown(eng)


def test_wide_fallback_toggle_removes_second_router_pass(tmp_path):
    eng, calls = _counting_engine(tmp_path, fallback_wide_segment_enabled=False)
    try:
        _assemble(eng)
        assert calls["router"] == 2   # primary + clean-query
        assert calls["clean"] == 1
        assert calls["search"] == 0
    finally:
        _shutdown(eng)


def test_clean_query_toggle_removes_raw_search(tmp_path):
    eng, calls = _counting_engine(tmp_path, fallback_clean_query_enabled=False)
    try:
        _assemble(eng)
        assert calls["router"] == 2   # primary + wide
        assert calls["clean"] == 0
        assert calls["search"] == 0
    finally:
        _shutdown(eng)


def test_both_fallbacks_off_means_single_router_pass(tmp_path):
    eng, calls = _counting_engine(tmp_path, fallback_wide_segment_enabled=False,
                                  fallback_clean_query_enabled=False)
    try:
        _assemble(eng)
        assert calls == {"router": 1, "clean": 0, "search": 0}
    finally:
        _shutdown(eng)


def test_fallback_ratios_are_configurable(tmp_path):
    # Empty pool is "thin" for any positive ratio, so use min_candidates=0 and
    # a pool that fills the retrieved budget estimate: ratio 0 disables both checks.
    eng, calls = _counting_engine(tmp_path, router_min_candidates=0,
                                  fallback_thin_pool_ratio=0.0,
                                  fallback_still_thin_ratio=0.0)
    try:
        _assemble(eng)
        assert calls == {"router": 1, "clean": 0, "search": 0}
    finally:
        _shutdown(eng)


def test_existing_toggles_really_disable_their_stage(tmp_path):
    # dependency_max_depth=0: graph bonus off, no graph traversal at all
    router = R.ContextRouter.__new__(R.ContextRouter)
    router.config = {"dependency_max_depth": 0}
    router.graph = SimpleNamespace(get_neighbors=lambda *a, **k: pytest.fail("graph walked"))
    inp = SimpleNamespace(recent_events=[{"type": "tool_output", "event_id": "t"}])
    assert router._build_dependency_bonuses(inp) == {}

    # reranker_enabled=False: neither rerank path is entered
    router.config = {"reranker_enabled": False, "reranker_endpoint": "http://example.test"}
    router.indexer = SimpleNamespace(search=lambda *a, **k: [])
    rows = [{"event_id": "1", "content": "x"}]
    assert router.rerank_search("q", rows) is rows

    # bootstrap probe, enrichment, hint, checkpoint, segmentation
    eng = _engine(tmp_path, bootstrap_probe_enabled=False, memory_access_hint_enabled=False,
                  checkpoint_after_n_memory_calls=0, segmentation_enabled=False)
    try:
        eng.indexer.search_global = lambda *a, **k: pytest.fail("bootstrap probe ran")
        eng.on_session_start("f1-toggles")
        msgs = _history(3)
        eng.select_context(msgs, conversation_messages=msgs[1:])
        assert eng._cross_session_candidates == []
        assert eng._build_memory_access_hint() in (None, "")
        before = eng.segmenter.current_segment_id
        assert eng.segmenter.handle_new_message(eng.session_id or "f1-toggles", "start a new task now",
                                                {"last_tool": None}) == before
        # llm_enrichment_enabled=False: the enricher is never consulted
        eng.config._config["llm_enrichment_enabled"] = False
        eng.enricher = SimpleNamespace(is_ready=lambda: pytest.fail("enricher consulted"))
        eng._maybe_enrich(segment_changed=True)
        # checkpoint_after_n_memory_calls=0: never schedules a [CHECKPOINT]
        eng.tools.handle_tool_call = lambda *a, **k: "{}"
        for _ in range(20):
            eng.handle_tool_call("context_search", {"query": "x"})
        assert eng._consume_pending_checkpoint() in (None, "")
    finally:
        _shutdown(eng)


# --- (b) reranker limit parameter --------------------------------------------------

class _Response:
    def raise_for_status(self):
        pass

    def json(self):
        return {"results": [{"index": 1, "relevance_score": 9}, {"index": 0, "relevance_score": 1}]}


def _router(**config):
    router = object.__new__(R.ContextRouter)
    router.config = dict({"reranker_enabled": True, "reranker_endpoint": "http://example.test/rerank"},
                         **config)
    return router


def _run_rerank(router, method, monkeypatch):
    sent = []

    def post(url, **kwargs):
        sent.append(kwargs)
        return _Response()

    monkeypatch.setattr(R.requests, "post", post)
    if method == "_rerank":
        rows = [R.RetrievalCandidate(str(i), 0, text, "user_message", "")
                for i, text in enumerate(["first", "second"])]
        router._rerank("query", rows)
    else:
        router.rerank_search("query", [{"event_id": str(i), "content": text}
                                       for i, text in enumerate(["first", "second"])])
    assert len(sent) == 1
    return sent[0]


@pytest.mark.parametrize("method", ["_rerank", "rerank_search"])
@pytest.mark.parametrize("param", ["top_n", "top_k"])
def test_request_limit_param_is_added_to_payload(monkeypatch, method, param):
    sent = _run_rerank(_router(reranker_request_limit_param=param, reranker_top_k=5), method, monkeypatch)
    assert sent["json"][param] == 5
    assert {"model", "query", "documents"} <= set(sent["json"])


@pytest.mark.parametrize("method", ["_rerank", "rerank_search"])
@pytest.mark.parametrize("config", [
    {"reranker_top_k": 5},
    {"reranker_request_limit_param": "", "reranker_top_k": 5},
    {"reranker_request_limit_param": "top_n", "reranker_top_k": 0},
])
def test_request_limit_param_adds_nothing_unless_configured(monkeypatch, method, config):
    sent = _run_rerank(_router(**config), method, monkeypatch)
    assert set(sent["json"]) == {"model", "query", "documents"}


def test_request_limit_param_validation_ignores_and_never_echoes(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = PluginConfig({"reranker_request_limit_param": "secret-bogus"})
    assert cfg.get("reranker_request_limit_param") == ""
    assert "secret-bogus" not in caplog.text
    assert PluginConfig({"reranker_request_limit_param": "top_n"}).get("reranker_request_limit_param") == "top_n"


# --- (c) moved magic numbers change behavior ---------------------------------------

def _big_state():
    return {"goal": "g", "enrichment": {"decision_summary": "keepme " * 1500,
                                        "intent_label": "i", "topic_tags": []}}


def test_state_cap_tokens_changes_state_compression():
    roomy = _build(PromptBuilder(total_budget=100_000, state_cap_tokens=1_000_000),
                   execution_state=_big_state())
    tight = _build(PromptBuilder(total_budget=100_000, state_cap_tokens=10),
                   execution_state=_big_state())
    assert "keepme" in roomy[0]["content"]
    assert "keepme" not in tight[0]["content"]


def test_default_state_cap_is_the_old_literal():
    # ~2400 tokens of enrichment: over the default 1000-token cap, so compressed.
    out = _build(PromptBuilder(total_budget=100_000), execution_state=_big_state())
    assert "keepme" not in out[0]["content"]


def test_retrieved_min_partial_tokens_changes_partial_slice():
    cand = SimpleNamespace(content="word " * 5000, type="user_message", event_id="e1")
    kwargs = dict(retrieved_candidates=[cand], recent_messages=[])
    default = _build(PromptBuilder(total_budget=2000), **kwargs)
    strict = _build(PromptBuilder(total_budget=2000, min_partial_tokens=10_000), **kwargs)
    assert any(m["content"].startswith("[RETRIEVED CONTEXT]") for m in default)
    assert not any(m["content"].startswith("[RETRIEVED CONTEXT]") for m in strict)


def test_trace_log_max_mb_triggers_rotation(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text("x" * 5000)
    Observability(trace_path=str(path)).rotate_log_if_needed()
    assert path.exists() and not (tmp_path / "trace.jsonl.1").exists()
    Observability(trace_path=str(path), max_mb=0.001, rotations=2).rotate_log_if_needed()
    assert (tmp_path / "trace.jsonl.1").exists() and not path.exists()


def test_trace_log_rotation_count_is_configurable(tmp_path):
    path = tmp_path / "trace.jsonl"
    obs = Observability(trace_path=str(path), max_mb=0.0001, rotations=1)
    for generation in range(3):
        path.write_text(f"{generation}" * 500)
        obs.rotate_log_if_needed()
    # only .1 is kept with rotations=1; .2 is never created
    assert (tmp_path / "trace.jsonl.1").exists() and not (tmp_path / "trace.jsonl.2").exists()


def test_engine_passes_trace_rotation_config(tmp_path):
    eng = CustomRouterContextEngine(
        db_path=str(tmp_path / "plugin.db"),
        config=PluginConfig({"trace_log_max_mb": 2, "trace_log_max_rotations": 7,
                             "llm_enrichment_enabled": False}))
    try:
        assert (eng.observability.max_mb, eng.observability.rotations) == (2, 7)
    finally:
        _shutdown(eng)


def test_reranker_pool_doc_chars_and_timeout_are_configurable(monkeypatch):
    router = _router(reranker_search_pool=2, reranker_doc_chars=5, reranker_timeout_seconds=3)
    sent = []
    monkeypatch.setattr(R.requests, "post", lambda url, **kw: sent.append(kw) or _Response())
    rows = [{"event_id": str(i), "content": "abcdefghij"} for i in range(5)]
    router.rerank_search("q", rows)
    router._rerank("q", [R.RetrievalCandidate(str(i), 0, "abcdefghij", "user_message", "") for i in range(2)])
    assert [len(kw["json"]["documents"]) for kw in sent] == [2, 2]
    assert all(doc == "abcde" for kw in sent for doc in kw["json"]["documents"])
    assert all(kw["timeout"] == (3.0, 3) for kw in sent)  # (connect, read): fast fail when down


def test_reranker_defaults_are_production_literals(monkeypatch):
    sent = []
    monkeypatch.setattr(R.requests, "post", lambda url, **kw: sent.append(kw) or _Response())
    router = _router()
    router.rerank_search("q", [{"event_id": str(i), "content": "x" * 2500} for i in range(65)])
    # 0.9.0 production defaults: search_pool 300 (all 65 rows), doc_chars 8000
    # (no truncation of a 2500-char doc), max_request_chars 8000 (the pool splits
    # into parts of at most 8000 chars -> 3 docs per part)
    assert len(sent[0]["json"]["documents"]) == 3
    assert len(sent[0]["json"]["documents"][0]) == 2500
    assert sent[0]["timeout"] == (3.0, 45)  # owner decision 2026-11-14: slow rerankers must not be cut off


@pytest.fixture
def segmenter_factory(tmp_path):
    path = tmp_path / "segments.db"
    conn = sqlite3.connect(path)
    conn.executescript('''CREATE TABLE events(id TEXT PRIMARY KEY, session_id TEXT, segment_id TEXT, timestamp INTEGER, type TEXT DEFAULT 'user_message');
    CREATE TABLE embedding_index(event_id TEXT, embedding_model_id TEXT, embedding BLOB);''')
    for i in range(3):
        conn.execute("INSERT INTO events(id,session_id,segment_id,timestamp) VALUES(?,?,?,?)", (f"e{i}", "A", "seg_A_1", i))
        conn.execute("INSERT INTO embedding_index VALUES(?,?,?)", (f"e{i}", "model", struct.pack("2f", 1, 0)))
    conn.commit()
    conn.close()
    store = SimpleNamespace(_get_connection=lambda: sqlite3.connect(path, check_same_thread=False))
    indexer = SimpleNamespace(model_id="model", embedding_dim=2)

    def make(**config):
        seg = SessionSegmenter(store, indexer, "seg_A_1", config=dict({"embedding_model": "model"}, **config))
        seg.bind_session("A", "seg_A_1")
        return seg
    return make


def test_segmentation_cold_start_min_events_is_configurable(segmenter_factory):
    assert segmenter_factory().get_centroid("seg_A_1") == [1.0, 0.0]
    assert segmenter_factory(segmentation_cold_start_min_events=4).get_centroid("seg_A_1") is None


def test_segmentation_large_warn_events_is_configurable(segmenter_factory, caplog):
    # SPEC-WEFTCTX-11 (issue #9a): below the threshold — no note; at the
    # threshold with a computed centroid — one INFO diagnostic per segment.
    with caplog.at_level(logging.INFO):
        segmenter_factory().get_centroid("seg_A_1")
    assert "large-segment threshold" not in caplog.text
    with caplog.at_level(logging.INFO):
        segmenter_factory(segmentation_large_warn_events=2).get_centroid("seg_A_1")
    assert "large-segment threshold" in caplog.text
    assert "centroid computed, drift measured" in caplog.text


def test_segmenter_reads_configured_drift_values():
    seg = SessionSegmenter(None, None, "seg", config={"drift_threshold": 0.9, "drift_weights": [1, 0, 0]})
    assert seg._cfg("drift_threshold") == 0.9
    assert SessionSegmenter(None, None, "seg", config={})._cfg("drift_threshold") == DEFAULT_CONFIG["drift_threshold"]


# --- (d) defaults are path-independent ---------------------------------------------

def test_engine_built_prompt_builder_equals_default_constructed(tmp_path):
    eng = CustomRouterContextEngine(db_path=str(tmp_path / "plugin.db"), config=PluginConfig())
    try:
        built, bare = eng.prompt_builder, PromptBuilder()
        for attr in ("protected_tail_turns", "state_budget_ratio", "retrieved_budget_ratio",
                     "protected_tail_ratio", "state_cap_tokens", "min_partial_tokens",
                     "tail_extension_safety_margin", "tail_extension_enabled", "tokenizer_model"):
            assert getattr(built, attr) == getattr(bare, attr), attr
        assert built.protected_tail_turns == DEFAULT_CONFIG["protected_tail_turns"]
        assert built.retrieved_budget_ratio == DEFAULT_CONFIG["retrieved_budget_ratio"]
    finally:
        _shutdown(eng)


def test_router_module_defaults_come_from_registry():
    assert R.DEFAULT_PROTECTED_TAIL == DEFAULT_CONFIG["protected_tail_turns"]
    assert R.DEFAULT_RETRIEVED_BUDGET_RATIO == DEFAULT_CONFIG["retrieved_budget_ratio"]
    assert R.DEFAULT_STATE_BUDGET_RATIO == DEFAULT_CONFIG["state_budget_ratio"]


def test_new_keys_default_to_production_literals():
    # 0.9.0: the built-in defaults are the production setup.
    expected = {
        "state_cap_tokens": 1000, "retrieved_min_partial_tokens": 200,
        "tail_extension_safety_margin_tokens": 256, "tail_extension_enabled": True,
        "fallback_thin_pool_ratio": 0.0, "fallback_still_thin_ratio": 0.0,
        "fallback_wide_segment_enabled": False, "fallback_clean_query_enabled": False,
        "segmentation_cold_start_min_events": 3, "segmentation_large_warn_events": 300,
        "reranker_search_pool": 300, "reranker_doc_chars": 8000, "reranker_timeout_seconds": 45,
        "reranker_request_limit_param": "",
    }
    assert {k: DEFAULT_CONFIG[k] for k in expected} == expected
    assert (DEFAULT_CONFIG["trace_log_max_mb"], DEFAULT_CONFIG["trace_log_max_rotations"]) == (10, 3)


def test_non_registry_config_falls_back_to_registry_defaults():
    router = object.__new__(R.ContextRouter)
    router.config = None
    assert router._cfg("router_min_candidates") == DEFAULT_CONFIG["router_min_candidates"]
    router.config = {"router_min_candidates": 3}
    assert router._cfg("router_min_candidates") == 3
