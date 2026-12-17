"""Host-independent conformance suite (ТЗ §5.3): every scenario runs through the
Hermes adapter and through the dummy host on the bare core."""
import json
import pathlib
import re

import pytest

from weftctx_plugin.adapters.dummy import DummyHost
from weftctx_plugin.config import PluginConfig
from weftctx_plugin.prompt_builder import PromptBudgetExceeded

REPO = pathlib.Path(__file__).resolve().parents[2]


def _engine_cls(kind):
    if kind == "hermes":
        from weftctx_plugin.engine import CustomRouterContextEngine
        return CustomRouterContextEngine
    from weftctx_plugin.weftctx.core import WeftCore
    return WeftCore


@pytest.fixture(params=[("hermes", "legacy"), ("dummy", "legacy"), ("hermes", "sawtooth"), ("dummy", "sawtooth")],
                ids=lambda p: f"{p[0]}-{p[1]}")
def make_host(request, tmp_path):
    kind, mode = request.param
    hosts = []

    def make(context_window=40_000, **overrides):
        values = {"pass_through_overhead_initial": 0, "llm_enrichment_enabled": False,
                  "reranker_enabled": False, "assembly_mode": mode, **overrides}
        cfg = PluginConfig(values)
        cfg._config.update(values)
        engine = _engine_cls(kind)(db_path=str(tmp_path / f"plugin{len(hosts)}.db"), config=cfg)
        engine.indexer.get_embedding = lambda text: None
        engine.indexer.get_embeddings_batch = lambda texts: [None] * len(texts)
        host = DummyHost(engine, context_window=context_window)
        host.start("conf-session")
        hosts.append(host)
        return host

    yield make
    for host in hosts:
        for attr in ("_embed_executor", "_enrichment_executor"):
            ex = getattr(host.engine, attr, None)
            if ex is not None:
                ex.shutdown(wait=False, cancel_futures=True)


def _chat(turns, words=60, fact_at=None, fact="The staging DB port is 54329."):
    msgs = []
    for i in range(turns):
        text = f"question {i} " + "lorem " * words
        if i == fact_at:
            text += " " + fact
        msgs.append({"role": "user", "content": text})
        msgs.append({"role": "assistant", "content": f"answer {i} " + "ipsum " * words})
    return msgs


def _tool_chat(turns):
    msgs = []
    for i in range(turns):
        msgs.append({"role": "user", "content": f"run step {i} " + "lorem " * 40})
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": "terminal", "arguments": json.dumps({"command": f"ls /tmp/{i}"})}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "name": "terminal",
                     "content": "output " + "x " * 80})
        msgs.append({"role": "assistant", "content": f"done {i}"})
    return msgs


def test_small_session_passes_host_messages_through(make_host):
    host = make_host(context_window=100_000)
    chat = _chat(4)
    sent = host.replay(chat)
    assert sent[-1] == [host.system] + chat[:-1]  # the host's own request, untouched
    assert host.engine.store.count_events("conf-session") == len(chat)


def test_large_session_is_assembled_and_current_message_is_last(make_host):
    host = make_host(context_window=6_000)
    chat = _chat(60)
    prompt = host.ask(chat, "what is the plan now?")
    assert len(prompt) < len(chat) + 2
    assert prompt[0]["role"] == "system"
    assert prompt[-1]["role"] == "user"
    assert prompt[-1]["content"].endswith("what is the plan now?")  # INV-5 (sawtooth may prepend a turn header)


def test_tool_continuation_keeps_request_tail_and_groups(make_host):
    host = make_host(context_window=6_000)
    chat = _tool_chat(30)
    history = chat[:-1]  # ends with a tool result: a continuation call
    prompt = host.call(history)
    assert prompt[-1] == history[-1]
    calls = {tc["id"] for m in prompt if m.get("role") == "assistant" for tc in m.get("tool_calls") or []}
    results = {m["tool_call_id"] for m in prompt if m.get("role") == "tool"}
    assert results <= calls  # INV-7: no tool result without its call


def test_memory_only_host_never_rewrites_but_remembers(make_host):
    host = make_host(context_window=6_000, adapter_capabilities=["memory"])
    chat = _chat(60, fact_at=3)
    for prompt in host.replay(chat):
        assert prompt[0] == host.system and prompt[1:] == chat[:len(prompt) - 1]
    assert host.engine.store.count_events("conf-session") == len(chat)
    names = {t.get("name") or t.get("function", {}).get("name") for t in host.engine.get_tool_schemas()}
    assert "context_search" in names
    found = host.engine.handle_tool_call("context_search", {"query": "54329"})
    assert "54329" in found


def test_mandatory_overflow_is_explicit(make_host):
    host = make_host(context_window=100_000)
    huge = [{"role": "user", "content": "huge mandatory request " * 500}]
    with pytest.raises(PromptBudgetExceeded):
        host.engine.select_context([host.system] + huge, conversation_messages=huge, budget_tokens=50)


def test_core_has_no_hermes_imports():
    pattern = re.compile(r"^\s*(from|import)\s+(agent|hermes_\w+|hermes_cli|run_agent)\b", re.M)
    offenders = [p.name for p in (REPO / "weftctx").glob("*.py") if pattern.search(p.read_text())]
    assert offenders == []
