"""Ф0: cache metrics, final composition, token estimates (#12, #16-18)."""
import json

from weftctx_plugin import composition, parser


def _tok(text):
    return len(text.split())


def _count(message):
    return _tok(message.get("content") or "") + 4


# --- extract_cache_metrics ------------------------------------------------------

def test_hermes_canonical_usage():
    m = composition.extract_cache_metrics({
        "prompt_tokens": 400_000, "input_tokens": 394_624,
        "cache_read_tokens": 5_376, "cache_write_tokens": 0,
    })
    assert m["available"] is True
    assert m["cache_read_tokens"] == 5_376
    assert m["uncached_tokens"] == 394_624
    assert m["hit_rate"] == round(5_376 / 400_000, 4)


def test_openrouter_raw_usage():
    m = composition.extract_cache_metrics({
        "prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 900},
    })
    assert (m["cache_read_tokens"], m["hit_rate"]) == (900, 0.9)


def test_deepseek_native_usage():
    m = composition.extract_cache_metrics({"prompt_tokens": 200, "prompt_cache_hit_tokens": 128})
    assert m["cache_read_tokens"] == 128


def test_anthropic_usage_counts_cache_into_prompt():
    m = composition.extract_cache_metrics({
        "input_tokens": 100, "cache_read_input_tokens": 800, "cache_creation_input_tokens": 100,
    })
    assert m["prompt_tokens"] == 1000
    assert (m["cache_read_tokens"], m["cache_write_tokens"], m["uncached_tokens"]) == (800, 100, 100)


def test_missing_cache_fields_are_not_a_miss():
    m = composition.extract_cache_metrics({"prompt_tokens": 50})
    assert m["available"] is False and m["hit_rate"] is None
    assert composition.extract_cache_metrics(None)["prompt_tokens"] == 0


# --- compose --------------------------------------------------------------------

def _prompt(goal="g1", first_tail="hello"):
    system = "HOST PROMPT\n\n[MEMORY ACCESS]\nuse tools\n\n[GOAL TRAIL]\n" + goal + "\n\n[EXECUTION STATE]\n{}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "[RETRIEVED CONTEXT]\nold fact one"},
        {"role": "user", "content": first_tail},
        {"role": "assistant", "content": "answer two words"},
        {"role": "user", "content": "current question"},
    ]


def test_zones_sum_to_total_and_match_messages():
    c = composition.compose(_prompt(), _count, _tok)
    z = c["zones"]
    assert z["memory"] == _count({"content": "[RETRIEVED CONTEXT]\nold fact one"})
    assert z["tail"] == _count({"content": "hello"}) + _count({"content": "answer two words"})
    assert z["current"] == _count({"content": "current question"})
    assert z["total"] == z["system"] + z["memory"] + z["tail"] + z["current"]
    assert set(c["system_blocks"]) == {"host", "memory_access", "goal_trail", "execution_state"}
    assert c["messages"] == 5


def test_hashes_localize_the_change():
    a = composition.compose(_prompt(goal="g1"), _count, _tok)["hashes"]
    b = composition.compose(_prompt(goal="g2"), _count, _tok)["hashes"]
    changed = {k for k in a if a[k] != b.get(k)}
    assert changed == {"system", "system.goal_trail"}

    c = composition.compose(_prompt(first_tail="shifted window"), _count, _tok)["hashes"]
    assert {k for k in a if a[k] != c.get(k)} == {"tail.first"}


def test_compose_handles_empty_and_systemless():
    assert composition.compose([], _count, _tok)["messages"] == 0
    c = composition.compose([{"role": "user", "content": "only"}], _count, _tok)
    assert c["zones"]["current"] == _count({"content": "only"}) and "system" not in c["hashes"]


# --- parser token estimates -----------------------------------------------------

def test_tool_call_events_get_nonzero_estimate():
    msg = {"role": "assistant", "content": "", "tool_calls": [
        {"id": "a", "function": {"name": "terminal", "arguments": json.dumps({"command": "ls -la /tmp"})}},
        {"id": "b", "function": {"name": "read_file", "arguments": json.dumps({"path": "/etc/hosts"})}},
    ]}
    events = parser.parse_message_to_event(msg, "s", "seg")
    assert len(events) == 2
    for ev in events:
        assert ev["type"] == "tool_call"
        assert ev["token_estimate"] == len(ev["content"]) // 4 > 0


# --- engine trace = fact (#12, #16, #17) ----------------------------------------

def _engine(tmp_path, budget):
    from weftctx_plugin.config import PluginConfig
    from weftctx_plugin.engine import CustomRouterContextEngine
    from weftctx_plugin.observability import Observability

    cfg_values = {"active_window_tokens": budget, "pass_through_overhead_initial": 0,
                  "llm_enrichment_enabled": False, "reranker_enabled": False}
    cfg = PluginConfig(cfg_values)
    cfg._config.update(cfg_values)
    eng = CustomRouterContextEngine(db_path=str(tmp_path / "plugin.db"), config=cfg)
    eng.indexer.get_embedding = lambda text: None
    eng.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
    eng.observability = Observability(trace_path=str(tmp_path / "trace.jsonl"))
    eng.on_session_start("f0-session")
    return eng


def _shutdown(engine):
    for attr in ("_embed_executor", "_enrichment_executor"):
        executor = getattr(engine, attr, None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)


def _records(tmp_path):
    with open(tmp_path / "trace.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _history(turns, words=60):
    msgs = [{"role": "system", "content": "HOST SYSTEM PROMPT"}]
    for i in range(turns):
        msgs.append({"role": "user", "content": f"question {i} " + "lorem " * words})
        msgs.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * words})
    msgs.append({"role": "user", "content": "final question about the plan"})
    return msgs


def test_assembled_trace_matches_returned_messages(tmp_path):
    eng = _engine(tmp_path, budget=3_000)
    try:
        msgs = _history(40)
        out = eng.select_context(msgs, conversation_messages=msgs[1:])
        assert out is not None and len(out) < len(msgs)
        rec = [r for r in _records(tmp_path) if r.get("call_mode") == "assembled"][-1]
        fact = eng._compose(out)
        assert rec["final_composition"]["zones"] == fact["zones"]
        assert rec["final_composition"]["hashes"] == fact["hashes"]
        assert rec["budget"]["protected_tail"] == fact["zones"]["tail"] + fact["zones"]["current"]
        assert rec["budget"]["retrieved"] == fact["zones"]["memory"]
        assert rec["budget_pool"]["own_messages"] >= rec["budget"]["protected_tail"] - fact["zones"]["current"]
    finally:
        _shutdown(eng)


def test_pass_through_writes_call_record(tmp_path):
    eng = _engine(tmp_path, budget=100_000)
    try:
        msgs = _history(2)
        out = eng.select_context(msgs, conversation_messages=msgs[1:])
        assert out is None or out == msgs
        rec = [r for r in _records(tmp_path) if r.get("kind") == "call"][-1]
        assert rec["call_mode"] == "pass"
        assert rec["final_composition"]["messages"] == len(msgs)
        assert rec["final_composition"]["token_method"] == "chars/4"
    finally:
        _shutdown(eng)


def test_usage_record_written_per_call(tmp_path):
    eng = _engine(tmp_path, budget=100_000)
    try:
        eng.update_from_response({"prompt_tokens": 1000, "completion_tokens": 10, "total_tokens": 1010,
                                  "input_tokens": 100, "cache_read_tokens": 900, "cache_write_tokens": 0})
        rec = [r for r in _records(tmp_path) if r.get("kind") == "usage"][-1]
        assert rec["cache"]["hit_rate"] == 0.9 and rec["session_id"] == "f0-session"
    finally:
        _shutdown(eng)
